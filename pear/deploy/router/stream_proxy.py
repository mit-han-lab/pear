import asyncio
import hashlib
import json
import math
from collections.abc import AsyncIterator, Awaitable, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

import aiohttp
from aiohttp import web
from aiohttp.abc import AbstractStreamWriter
from aiohttp.http_exceptions import HttpProcessingError
from aiohttp.web_protocol import RequestPayloadError
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from pear.deploy.router.router import PrefixAwareRouter, RouteDecision


@dataclass(frozen=True)
class ProxyConfig:
    """Transport limits independent of the model and routing policy."""

    MAX_REQUEST_BYTES = 16 * 1024 * 1024  # bounded JSON input retained for prefix selection
    CONNECTIONS_PER_REPLICA = 512  # concurrent generation connections to each backend
    CONNECT_TIMEOUT_S = 5.0  # includes time waiting for a pooled connection
    READ_TIMEOUT_S = 300.0  # maximum silence between upstream chunks
    WRITE_TIMEOUT_S = 30.0  # maximum wait for an upstream body upload or each downstream write
    KEEPALIVE_TIMEOUT_S = 60.0  # reuse idle backend connections
    REQUEST_TIMEOUT_S = 30.0  # total time allowed to receive the incoming JSON body

    max_request_bytes: int = MAX_REQUEST_BYTES
    connections_per_replica: int = CONNECTIONS_PER_REPLICA
    connect_timeout_s: float = CONNECT_TIMEOUT_S
    read_timeout_s: float = READ_TIMEOUT_S
    keepalive_timeout_s: float = KEEPALIVE_TIMEOUT_S
    write_timeout_s: float = WRITE_TIMEOUT_S
    request_timeout_s: float = REQUEST_TIMEOUT_S

    def __post_init__(self) -> None:
        for name in ("max_request_bytes", "connections_per_replica"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        for name in (
            "connect_timeout_s",
            "read_timeout_s",
            "write_timeout_s",
            "keepalive_timeout_s",
            "request_timeout_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


class RequestBody(aiohttp.BytesPayload):
    """A sized request payload bounding upload backpressure independently of generation."""

    def __init__(self, body: bytes, write_timeout_s: float) -> None:
        super().__init__(body)
        self.write_timeout_s = write_timeout_s

    async def write(self, writer: AbstractStreamWriter) -> None:
        """Writes the complete payload through the bounded upload path."""
        await self.write_with_length(writer, None)

    async def write_with_length(self, writer: AbstractStreamWriter, content_length: int | None) -> None:
        """Bounds writing and draining the payload and aborts incomplete uploads."""
        try:
            async with asyncio.timeout(self.write_timeout_s):
                await writer.write(self._value if content_length is None else self._value[:content_length])
                await writer.drain()
        except (OSError, asyncio.CancelledError):
            if writer.transport is not None:
                writer.transport.abort()
            raise


class StreamingProxy:
    """A pooled HTTP proxy forwarding available bytes with downstream backpressure."""

    DEFAULT_CONFIG = ProxyConfig()  # immutable transport defaults shared by standalone callers
    GENERATION_PATHS = ("/v1/completions", "/v1/chat/completions", "/v1/messages")  # the routes it forwards
    HOP_HEADERS = frozenset(
        {
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade",
        }
    )  # connection-specific fields must not cross either proxy boundary
    # the request fields beside the prompt that decide the tokens an engine caches for it: they scope its prefix key
    PROMPT_CONTEXT = (
        "model",
        "tools",
        "tool_choice",
        "chat_template",
        "chat_template_kwargs",
        "system",
        "cache_salt",
        "documents",
        "reasoning_effort",
        "add_generation_prompt",
        "continue_final_message",
        "add_special_tokens",
        "truncate_prompt_tokens",
        "truncation_side",
    )
    JSON_SEPARATORS = (",", ":")  # stable compact keys without rewriting the forwarded request

    def __init__(
        self, router: PrefixAwareRouter, replica_urls: Sequence[str], config: ProxyConfig = DEFAULT_CONFIG
    ) -> None:
        if not replica_urls:
            raise ValueError("At least one replica URL is required")

        self.router = router
        self.replica_urls = tuple(self._base_url(value) for value in replica_urls)
        self.config = config
        self.session: aiohttp.ClientSession | None = None  # of pooled connections to the replicas, while it serves

    def application(self) -> web.Application:
        """Builds the HTTP application with a session owned by its cleanup context."""
        app = web.Application(
            client_max_size=self.config.max_request_bytes,
            handler_args={"auto_decompress": False},
        )
        app.cleanup_ctx.append(self._session_context)
        app.router.add_get("/health", self.health)
        app.router.add_get("/ready", self.ready)

        for path in self.GENERATION_PATHS:
            app.router.add_post(path, self.forward, expect_handler=self._expect)

        return app

    async def health(self, request: web.Request) -> web.Response:
        """Reports liveness independently of request admission."""
        return web.json_response({"status": "alive"})

    async def ready(self, request: web.Request) -> web.Response:
        """Reports whether the proxy admits requests: while its session of connections to the replicas is open."""
        is_ready = self.session is not None
        status = HTTPStatus.OK if is_ready else HTTPStatus.SERVICE_UNAVAILABLE

        return web.json_response({"is_ready": is_ready}, status=status)

    async def forward(self, request: web.Request) -> web.StreamResponse:
        """Forwards one generation and releases its reservation on every exit path."""
        self._admit(request)

        try:
            async with asyncio.timeout(self.config.request_timeout_s):
                body = await request.read()
        except web.HTTPRequestEntityTooLarge as response:
            response.force_close()
            raise
        except TimeoutError as error:
            response = web.HTTPRequestTimeout(text="The generation request body timed out")
            response.force_close()
            raise response from error
        except (HttpProcessingError, RequestPayloadError) as error:
            response = web.HTTPBadRequest(text="Malformed generation request body")
            response.force_close()
            raise response from error

        try:
            payload = json.loads(
                body,
                object_pairs_hook=self._json_object,
                parse_float=self._finite_float,
                parse_constant=self._reject_constant,
            )
            prompt = self.prompt_key(payload, endpoint=request.path)
        except (ValueError, UnicodeError, TypeError, RecursionError) as error:
            raise web.HTTPBadRequest(text="A JSON object with a prompt or messages is required") from error

        decision = self.router.select(prompt)
        response = web.StreamResponse()
        try:
            return await self._relay(request, body, decision, response)
        except (aiohttp.ClientError, OSError, TimeoutError) as error:
            if response.prepared:
                response.force_close()
                if request.transport is not None:
                    request.transport.abort()
                raise ConnectionResetError("The generation stream ended before completion") from error
            decision.is_failed = True
            if isinstance(error, TimeoutError):
                raise web.HTTPGatewayTimeout(text="The replica timed out") from error
            raise web.HTTPBadGateway(text="The replica connection failed") from error
        finally:
            self.router.release(decision)

    @classmethod
    def prompt_key(cls, payload: Any, *, endpoint: str) -> str:
        """Scopes deterministic prefix keys by the endpoint, model and prompt formatting inputs."""
        if not isinstance(payload, dict) or not ({"prompt", "messages"} & payload.keys()):
            raise ValueError("Missing prompt")

        context = {name: payload[name] for name in cls.PROMPT_CONTEXT if name in payload}
        context_json = json.dumps([endpoint, context], sort_keys=True, separators=cls.JSON_SEPARATORS, allow_nan=False)
        namespace = {"digest": hashlib.sha256(context_json.encode()).hexdigest(), "fields": context}
        prompt = {name: payload[name] for name in ("prompt", "messages") if name in payload}

        return json.dumps([namespace, prompt], sort_keys=True, separators=cls.JSON_SEPARATORS, allow_nan=False)

    @classmethod
    def end_to_end_headers(cls, headers: CIMultiDictProxy[str], *, is_request: bool) -> CIMultiDict[str]:
        """Removes hop headers and every field named by a Connection header."""
        exclusions = cls.HOP_HEADERS | {
            token.strip().lower() for value in headers.getall("Connection", []) for token in value.split(",")
        }
        if is_request:
            exclusions |= {"host", "content-length", "expect"}

        return CIMultiDict((name, value) for name, value in headers.items() if name.lower() not in exclusions)

    async def _expect(self, request: web.Request) -> None:
        """Answers the Expect header of an admitted request before its body, in place of aiohttp's own handler."""
        self._admit(request)
        if request.version != aiohttp.HttpVersion11:
            return
        if any(value.lower() != "100-continue" for value in request.headers.getall("Expect", [])):
            response = web.HTTPExpectationFailed(text="Generation requests only support 100-continue")
            response.force_close()
            raise response

        try:
            async with asyncio.timeout(self.config.write_timeout_s):
                await request.writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                await request.writer.drain()

            # interim output must not mark the final response as started
            request.writer.output_size = 0
        except (OSError, asyncio.CancelledError):
            if request.transport is not None:
                request.transport.abort()
            raise

    async def _session_context(self, app: web.Application) -> AsyncIterator[None]:
        """Owns the session of pooled connections to the replicas while the application runs."""
        connector = aiohttp.TCPConnector(
            limit=self.config.connections_per_replica * len(self.replica_urls),
            limit_per_host=self.config.connections_per_replica,
            keepalive_timeout=self.config.keepalive_timeout_s,
        )
        timeout = aiohttp.ClientTimeout(
            total=None, connect=self.config.connect_timeout_s, sock_read=self.config.read_timeout_s
        )
        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            auto_decompress=False,
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
            skip_auto_headers={"Accept-Encoding"},
        ) as session:
            self.session = session
            try:
                yield
            finally:
                self.session = None

    async def _relay(
        self, request: web.Request, body: bytes, decision: RouteDecision, response: web.StreamResponse
    ) -> web.StreamResponse:
        """Sends a request to its replica and streams the replica's answer to the client as it arrives."""
        url = URL(self.replica_urls[decision.replica] + request.rel_url.raw_path_qs, encoded=True)
        headers = self.end_to_end_headers(request.headers, is_request=True)
        async with self.session.request(
            request.method,
            url,
            data=RequestBody(body, self.config.write_timeout_s),
            headers=headers,
            allow_redirects=False,
        ) as upstream:
            if upstream.status == HTTPStatus.SWITCHING_PROTOCOLS:
                raise web.HTTPBadGateway(text="Replica protocol upgrades are not supported")

            response.set_status(upstream.status, upstream.reason)
            response.headers.update(self.end_to_end_headers(upstream.headers, is_request=False))
            response.headers["X-Accel-Buffering"] = "no"
            await self._write(response.prepare(request))
            has_output = False

            async for chunk in upstream.content.iter_any():
                if not has_output and HTTPStatus.OK <= upstream.status < HTTPStatus.MULTIPLE_CHOICES:
                    self.router.first_output(decision)
                    has_output = True
                await self._write(response.write(chunk))

            await self._write(response.write_eof())

        return response

    async def _write(self, operation: Awaitable[Any]) -> None:
        """Awaits one write to the client within the write timeout."""
        async with asyncio.timeout(self.config.write_timeout_s):
            await operation

    def _admit(self, request: web.Request) -> None:
        """Refuses a request with a compressed or an oversized body."""
        try:
            if any(value.lower() != "identity" for value in request.headers.getall("Content-Encoding", [])):
                raise web.HTTPUnsupportedMediaType(text="Generation requests must use uncompressed JSON")
            if request.content_length is not None and request.content_length > self.config.max_request_bytes:
                raise web.HTTPRequestEntityTooLarge(
                    max_size=self.config.max_request_bytes, actual_size=request.content_length
                )
        except web.HTTPException as response:
            response.force_close()
            raise

    @staticmethod
    def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Builds a JSON object and refuses one that repeats a key."""
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("JSON object keys must be unique")

        return value

    @staticmethod
    def _finite_float(text: str) -> float:
        """Parses a JSON number and refuses one that overflows to an infinity."""
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("JSON numbers must remain finite")

        return value

    @staticmethod
    def _reject_constant(text: str) -> None:
        """Refuses the NaN and infinity constants Python's JSON reader would accept."""
        raise ValueError(f"Nonfinite JSON constant: {text}")

    @staticmethod
    def _base_url(value: str) -> str:
        """Normalizes a replica URL and refuses one that is more than an HTTP origin."""
        url = URL(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.host
            or url.user is not None
            or url.query_string
            or url.fragment
            or url.path != "/"
        ):
            raise ValueError("Replica URLs must be HTTP origins without credentials, paths or queries")

        return str(url).rstrip("/")
