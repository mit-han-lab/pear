import asyncio
from collections.abc import AsyncIterator

import aiohttp
from aiohttp import web

from pear.deploy.router.engine_metrics import EngineMetrics
from pear.deploy.router.stream_proxy import StreamingProxy
from pear.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ProxyMonitor:
    """Polls the replicas' engine metrics for the router, outside the generation forwarding loop."""

    INTERVAL_S = 1.0  # interval between completed monitoring passes
    TIMEOUT_S = 2.0  # bounded duration of a metrics request
    METRIC_LIMIT_BYTES = 4 * 1024 * 1024  # maximum metrics response retained for parsing

    def __init__(self, proxy: StreamingProxy, interval_s: float = INTERVAL_S) -> None:
        self.proxy = proxy
        self.interval_s = interval_s

    async def lifecycle(self, app: web.Application) -> AsyncIterator[None]:
        """Owns a separate metrics connection pool and its cancellable polling task."""
        timeout = aiohttp.ClientTimeout(total=self.TIMEOUT_S)
        async with aiohttp.ClientSession(timeout=timeout, cookie_jar=aiohttp.DummyCookieJar()) as session:
            task = asyncio.create_task(self._follow(session))

            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _follow(self, session: aiohttp.ClientSession) -> None:
        """Samples every replica's metrics at once, pass after pass."""
        while True:
            await asyncio.gather(*(self._sample(session, replica) for replica in range(len(self.proxy.replica_urls))))
            await asyncio.sleep(self.interval_s)

    async def _sample(self, session: aiohttp.ClientSession, replica: int) -> None:
        """Gives the router one replica's metrics, or logs why it has none."""
        try:
            async with (
                asyncio.timeout(self.TIMEOUT_S),
                session.get(
                    self.proxy.replica_urls[replica] + EngineMetrics.PATH,
                    allow_redirects=False,
                    auto_decompress=False,
                    headers={"Accept-Encoding": "identity"},
                ) as response,
            ):
                if response.status != web.HTTPOk.status_code:
                    raise ValueError("Replica metrics are unavailable")
                if any(value.lower() != "identity" for value in response.headers.getall("Content-Encoding", [])):
                    raise ValueError("Replica metrics must be uncompressed")

                body = bytearray()
                async for chunk in response.content.iter_any():
                    body.extend(chunk)
                    if len(body) > self.METRIC_LIMIT_BYTES:
                        raise ValueError("Replica metrics exceed the response limit")

            readings = EngineMetrics(body.decode()).load()
        except (aiohttp.ClientError, OSError, TimeoutError, ValueError) as error:
            logger.warning("Replica %s metrics unavailable: %s", replica, error)
            return

        self.proxy.router.observe(replica, *readings)
