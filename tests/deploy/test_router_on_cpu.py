import asyncio
import json
import math
import os
import sys
from collections.abc import Callable
from contextlib import AsyncExitStack
from http import HTTPStatus
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from omegaconf import DictConfig, OmegaConf
from yarl import URL

from pear.deploy.router.engine_metrics import EngineMetrics
from pear.deploy.router.main import RouterCommand
from pear.deploy.router.prefix_shadow import ReplicaPrefixShadow
from pear.deploy.router.proxy_monitor import ProxyMonitor
from pear.deploy.router.router import PrefixAwareRouter
from pear.deploy.router.stream_proxy import StreamingProxy

ROUTER_DEFAULTS = OmegaConf.load(PrefixAwareRouter.ROUTER_CONFIG)  # the shipped router config: what a launcher fills
REPLICA_COUNT = 4  # the replicas of a node
BLOCK_UNITS = 4  # units of a prefix block: small, so that a short prompt spans many blocks
KV_USAGE = 0.5  # the fraction of its KV cache an engine reports in use
PATH = "/v1/completions"  # the generation route the tests post to
QUERY = "?key=a%2Fb&key=%252F"  # a query whose escapes a decoded and encoded target would change
PAYLOAD = b'{ "model": "model", "prompt": "prefix", "stream": true }'  # spaced as no JSON writer of the proxy would
# an engine's SSE answer in two parts: the first ends inside a UTF-8 character and an event
FIRST = b'data: {"token":"\xe2'
LAST = b'\x82\xac"}\n\ndata: [DONE]\n\n'
# an engine's response headers: a cookie for the client, and a field its Connection header keeps to its own hop
ENGINE_HEADERS = {"Set-Cookie": "one=1", "Connection": "X-Upstream-Only", "X-Upstream-Only": "private"}
TIMEOUT_S = 10.0  # past this a scenario hangs: each of its waits ends on an event
INTERVAL_S = 0.001  # seconds between two looks of the monitor: a scenario waits for what a look finds, not for the time
# an engine's metrics: two series of its running requests and of its KV cache usage, one of its waiting requests, and
# its cache config's sizes among that gauge's labels
METRICS = (
    'vllm:num_requests_running{engine="0"} 2\nvllm:num_requests_running{engine="1"} 3\nvllm:num_requests_waiting 1\n'
    'vllm:kv_cache_usage_perc{engine="0"} 0.4\nvllm:kv_cache_usage_perc{engine="1"} 0.8\n'
    'vllm:cache_config_info{block_size="1664",cache_dtype="fp8_e4m3",kv_cache_size_tokens="1331200"} 1.0\n'
)
READING = (5.0, 1.0, 0.8)  # the load read of them: each queue summed, the fullest KV cache
CACHE_TOKENS = 1331200  # and the tokens of the engine's KV cache
# metrics without a load, each with the reason: a series twice, a gauge below zero or missing, a usage past the whole
UNREADABLE_LOADS = [
    (METRICS + 'vllm:num_requests_running{engine="0"} 2\n', "Duplicate replica metric series"),
    (METRICS.replace("vllm:num_requests_waiting 1", "vllm:num_requests_waiting -1"), "Invalid replica gauge"),
    (METRICS.replace("vllm:num_requests_waiting 1", "vllm:num_requests_waiting NaN"), "Invalid replica gauge"),
    (METRICS.replace("vllm:num_requests_waiting 1\n", ""), "Incomplete or out-of-range replica metrics"),
    (METRICS.replace("0.8", "1.5"), "Incomplete or out-of-range replica metrics"),
]


class RecordingRouter:
    """The proxy's routing contract: every request to the first replica, each step of its reservation recorded."""

    def __init__(self) -> None:
        self.decisions, self.outputs = [], []
        self.releases, self.observations = asyncio.Queue(), asyncio.Queue()  # a scenario waits for the next of each

    def select(self, prompt: str) -> SimpleNamespace:
        self.decisions.append(SimpleNamespace(replica=0, prompt=prompt, request=len(self.decisions)))
        return self.decisions[-1]

    def first_output(self, decision: SimpleNamespace) -> None:
        self.outputs.append(decision)

    def release(self, decision: SimpleNamespace) -> None:
        self.releases.put_nowait(decision)

    def observe(self, *reading: float) -> None:
        self.observations.put_nowait(reading)


class Engine:
    """A stand-in replica engine: an SSE answer in two parts, the second held until a test lets it go, and metrics."""

    def __init__(self) -> None:
        self.mode = "stream"  # where its answer stops: "prefill" before its start, "cut" before its end
        self.metrics_text = METRICS
        self.requests = []  # each generation's body, headers and raw target
        self.arrival, self.finish, self.cancellation = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.app = web.Application()
        self.app.add_routes([web.post(PATH, self.generate), web.get(EngineMetrics.PATH, self.metrics)])

    async def generate(self, request: web.Request) -> web.StreamResponse:
        self.requests.append((await request.read(), request.headers.copy(), request.raw_path))
        self.arrival.set()
        try:
            if self.mode == "prefill":
                await self.finish.wait()
            response = web.StreamResponse(headers=ENGINE_HEADERS)
            await response.prepare(request)
            await response.write(FIRST)
            await self.finish.wait()
            if self.mode == "cut":
                request.transport.abort()
            else:
                await response.write(LAST)
            return response
        except asyncio.CancelledError:
            self.cancellation.set()
            raise

    async def metrics(self, request: web.Request) -> web.Response:
        return web.Response(text=self.metrics_text)


class Rig:
    """The proxy in front of stand-in engines, each on a loopback port of the kernel's choice, with a test's client."""

    def __init__(self, engine_count: int = 1, is_monitored: bool = False) -> None:
        self.router = RecordingRouter()
        self.engines = [Engine() for _ in range(engine_count)]
        self.is_monitored = is_monitored  # whether a monitor gives the router the engines' metrics

    async def run(self, scenario: Callable) -> None:
        """Runs a test's scenario on the started rig, then stops it."""
        async with AsyncExitStack() as stack:
            self.servers = [
                await stack.enter_async_context(TestServer(engine.app, handler_cancellation=True))
                for engine in self.engines
            ]
            self.proxy = StreamingProxy(self.router, [str(server.make_url("/")) for server in self.servers])
            app = self.proxy.application()
            if self.is_monitored:
                app.cleanup_ctx.append(ProxyMonitor(self.proxy, INTERVAL_S).lifecycle)
            self.client = await stack.enter_async_context(TestClient(TestServer(app, handler_cancellation=True)))
            stack.callback(lambda: [engine.finish.set() for engine in self.engines])  # no engine holds the exit

            await asyncio.wait_for(scenario(self), TIMEOUT_S)

    def router_config(self) -> DictConfig:
        """The router's config as a launcher of the rig's engines writes it: the defaults with their addresses."""
        replica_urls = [str(server.make_url("/")) for server in self.servers]

        return OmegaConf.merge(ROUTER_DEFAULTS, {"replica_urls": replica_urls})


class ServingReplica:
    """A replica as the router tells its shadow of the requests it serves, one after another."""

    @staticmethod
    def serve(shadow: ReplicaPrefixShadow, *prompts: list[int]) -> None:
        """Routes each prompt's blocks to the replica, streams and releases them, one request after another."""
        for digests in prompts:
            shadow.place(digests)
            shadow.stream(digests)
            shadow.release(digests)


class ShippedRouter:
    """A router of the shipped policy, with small blocks and a test's other numbers."""

    @staticmethod
    def of(replica_count: int, **overrides: float) -> PrefixAwareRouter:
        policy = OmegaConf.merge(ROUTER_DEFAULTS.policy, {"block_units": BLOCK_UNITS, **overrides})
        return PrefixAwareRouter(policy, replica_count)


# a case: the blocks of HBM and of the host tier, the prompts served in turn, then prompts with their hot and warm
# blocks; the host tier of one block remembers its latest four drops
@pytest.mark.parametrize(
    ("hbm_blocks", "host_blocks", "prompts", "matches"),
    [
        pytest.param(2, 8, ([1, 2], [3, 4]), {(1, 2): (0, 2), (3, 4): (2, 2)}, id="hbm_overflow_stays_warm"),
        pytest.param(3, 0, ([1, 2, 3], [7]), {(1, 2, 3): (2, 2)}, id="hbm_prefix_outlives_its_extension"),
        pytest.param(0, 3, ([1, 2, 3], [7]), {(1, 2, 3): (0, 2)}, id="host_prefix_outlives_its_extension"),
        pytest.param(0, 2, ([1], [1], [2], [3]), {(1,): (0, 1), (2,): (0, 0)}, id="block_found_again_stays"),
        pytest.param(0, 1, ([1], [5], [6], [7], [8], [1], [2]), {(1,): (0, 1), (2,): (0, 0)}, id="recent_drop"),
        pytest.param(0, 1, ([1], [5], [6], [7], [8], [9], [1], [2]), {(1,): (0, 0), (2,): (0, 1)}, id="old_drop"),
    ],
)
def test_each_tier_keeps_the_blocks_most_likely_asked_for_again(hbm_blocks, host_blocks, prompts, matches):
    shadow = ReplicaPrefixShadow(hbm_blocks, host_blocks)

    ServingReplica.serve(shadow, *prompts)

    assert {prompt: shadow.match(list(prompt)) for prompt in matches} == matches


def test_hbm_drops_released_blocks_alone_down_to_the_size_its_engine_s_usage_gives_it():
    shadow = ReplicaPrefixShadow(hbm_blocks=4, host_blocks=0)
    prompts = ([1, 2], [3], [5], [6])
    shadow.place([1, 2])  # a long request, running while the others come
    ServingReplica.serve(shadow, [5], [6])
    shadow.place([3])
    shadow.stream([3])
    hot_prompts = [[prompt for prompt in prompts if shadow.match(prompt)[0]]]

    # the one streaming block fills half the engine's KV cache: past the floor, that sizes HBM at two blocks
    for calibration_kv_usage in (KV_USAGE, KV_USAGE / 2):
        shadow.calibrate(KV_USAGE, calibration_kv_usage)
        hot_prompts.append([prompt for prompt in prompts if shadow.match(prompt)[0]])

    assert hot_prompts == [[[1, 2], [3], [6]], [[1, 2], [3], [6]], [[1, 2], [3]]]


def test_a_prefix_returns_to_the_replica_whose_tiers_hold_it_until_that_replica_is_full():
    prefix = "p" * 8 * BLOCK_UNITS
    router = ShippedRouter.of(2, hbm_blocks=8, host_blocks=64, max_pending_prefill_units=2 * len(prefix))
    opener = router.select(prefix)
    load = router.loads[opener.replica]
    routed_load = (load.routed_requests, load.pending_prefill_units)
    router.first_output(opener)
    router.release(opener)

    hit = router.select(prefix + "a" * 2 * BLOCK_UNITS)
    router.release(hit)  # without a first output
    router.release(router.select("x" * 8 * BLOCK_UNITS))  # on the same replica, whose HBM drops the prefix for it
    router.observe(opener.replica, running_requests=1, waiting_requests=0, kv_usage=0.0)
    promotion = router.select(prefix)
    router.observe(opener.replica, running_requests=1, waiting_requests=0, kv_usage=router.config.max_kv_usage)
    spill = router.select(prefix)

    assert routed_load == (1, len(prefix))
    assert (hit.replica, hit.hot_units, hit.pending_units) == (opener.replica, len(prefix), 2 * BLOCK_UNITS)
    assert (promotion.replica, promotion.hot_units, promotion.warm_units) == (opener.replica, 0, len(prefix))
    assert (spill.replica, spill.warm_units) == (1 - opener.replica, 0)
    # the request the host tier serves alone is left, and it queues no prefill
    assert (load.routed_requests, load.pending_prefill_units) == (1, 0)


def test_requests_of_one_prefix_spread_once_its_replica_is_max_request_spread_ahead():
    prefix = "s" * 64 * BLOCK_UNITS
    # the prefix's prefill outweighs the requests a replica runs
    router = ShippedRouter.of(REPLICA_COUNT, max_pending_prefill_units=2 * len(prefix))
    spread = router.config.max_request_spread

    replicas = []
    for index in range(REPLICA_COUNT * spread):
        decision = router.select(prefix + str(index).zfill(BLOCK_UNITS))  # a block of its own after the prefix
        router.first_output(decision)
        replicas.append(decision.replica)

    assert replicas[:spread] == [replicas[0]] * spread
    assert [replicas.count(replica) for replica in range(REPLICA_COUNT)] == [spread] * REPLICA_COUNT


def test_a_later_chat_turn_s_key_extends_the_earlier_one_and_returns_to_its_replica():
    router = ShippedRouter.of(REPLICA_COUNT)
    turn = [{"role": "system", "content": "s" * 64}, {"role": "user", "content": "u" * 64}]
    reply = [{"role": "assistant", "content": "a" * 64}, {"role": "user", "content": "v" * 64}]
    earlier_key = StreamingProxy.prompt_key({"model": "m", "messages": turn}, endpoint=PATH)
    later_key = StreamingProxy.prompt_key({"model": "m", "messages": turn + reply}, endpoint=PATH)
    cold_replicas = {router.select(seed * 8 * BLOCK_UNITS).replica for seed in "xyz"}
    earlier_turn = router.select(earlier_key)
    router.release(earlier_turn)

    later_turn = router.select(later_key)

    # the whole blocks the keys share: all of the earlier key but the end of its message list
    shared_units = len(os.path.commonprefix([earlier_key, later_key])) // BLOCK_UNITS * BLOCK_UNITS
    assert cold_replicas | {earlier_turn.replica} == set(range(REPLICA_COUNT))
    assert (later_turn.replica, later_turn.hot_units) == (earlier_turn.replica, shared_units)
    assert shared_units > len(earlier_key) - 2 * BLOCK_UNITS


def test_a_stream_reaches_the_client_as_the_engine_writes_it():
    async def play(rig):
        headers = {"Connection": "x-private", "X-Private": "local", "Authorization": "Bearer opaque"}
        async with rig.client.post(URL(PATH + QUERY, encoded=True), data=PAYLOAD, headers=headers) as response:
            # the first part, cut inside a character, arrives while the engine still holds the second
            assert await response.content.readexactly(len(FIRST)) == FIRST
            assert rig.router.outputs == rig.router.decisions and rig.router.releases.empty()
            assert response.headers["Set-Cookie"] == "one=1" and "X-Upstream-Only" not in response.headers
            rig.engines[0].finish.set()
            assert await response.read() == LAST

        body, engine_headers, target = rig.engines[0].requests[0]
        assert (body, target) == (PAYLOAD, PATH + QUERY)
        assert "X-Private" not in engine_headers and engine_headers["Authorization"] == "Bearer opaque"
        assert [await rig.router.releases.get()] == rig.router.decisions
        assert rig.router.decisions[0].prompt == StreamingProxy.prompt_key(json.loads(PAYLOAD), endpoint=PATH)

    asyncio.run(Rig().run(play))


@pytest.mark.parametrize("mode", ["prefill", "stream"])
def test_a_client_that_disconnects_frees_its_replica_and_cancels_the_engine(mode):
    async def play(rig):
        engine = rig.engines[0]
        engine.mode = mode
        request = asyncio.create_task(rig.client.post(PATH, data=PAYLOAD))
        await engine.arrival.wait()
        if mode == "stream":
            response = await request
            await response.content.readexactly(len(FIRST))
            response.close()
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)

        assert [await rig.router.releases.get()] == rig.router.decisions
        await engine.cancellation.wait()
        # only a request that streamed has its blocks counted as allocated on its replica
        assert rig.router.outputs == (rig.router.decisions if mode == "stream" else [])

    asyncio.run(Rig().run(play))


def test_the_router_s_listener_cancels_the_generation_of_a_client_that_disconnects(monkeypatch):
    config = OmegaConf.merge(ROUTER_DEFAULTS, {"host": "0.0.0.0", "port": 9000, "replica_urls": []})
    listener = {}
    monkeypatch.setattr(web, "run_app", lambda application, **options: listener.update(options, app=application))

    RouterCommand(config).run()
    listener.pop("app").close()  # the application's coroutine and the event loop, which nothing ran
    listener.pop("loop").close()

    # the config's listener, the node's own over the defaults
    address = {"host": "0.0.0.0", "port": 9000, "backlog": ROUTER_DEFAULTS.backlog}
    assert listener == {**address, "handler_cancellation": True, "access_log": None}


@pytest.mark.parametrize("backlog", [0, -1, 2.5, "2048"])
def test_a_listener_s_backlog_is_a_count_above_zero(monkeypatch, backlog):
    monkeypatch.setattr(web, "run_app", lambda application, **options: application.close())

    with pytest.raises(ValueError, match="backlog must be a positive integer"):
        RouterCommand(OmegaConf.merge(ROUTER_DEFAULTS, {"backlog": backlog, "replica_urls": []})).run()


def test_a_request_that_fails_ends_alone_and_the_next_one_streams_whole():
    async def play(rig):
        engine, router = rig.engines[0], rig.router
        async with rig.client.post(PATH, data=b'{"prompt": "first", "prompt": "second"}') as response:
            ambiguous_status = response.status
        engine.mode = "cut"
        async with rig.client.post(PATH, data=PAYLOAD) as response:
            assert await response.content.readexactly(len(FIRST)) == FIRST
            engine.finish.set()
            with pytest.raises(aiohttp.ClientPayloadError):
                await response.read()
        engine.mode = "stream"
        async with rig.client.post(PATH, data=PAYLOAD) as response:
            answer = (response.status, await response.read())
        await rig.servers[0].close()
        async with rig.client.post(PATH, data=PAYLOAD) as response:
            absence = (response.status, await response.read())

        # no replica for a body with a key twice; a reservation for each of the others, the last not tried again
        assert ambiguous_status == HTTPStatus.BAD_REQUEST and len(engine.requests) == 2
        assert answer == (HTTPStatus.OK, FIRST + LAST)
        assert absence == (HTTPStatus.BAD_GATEWAY, b"The replica connection failed")
        assert [await router.releases.get() for _ in router.decisions] == router.decisions
        assert router.outputs == router.decisions[:2]  # the two answers that began

    asyncio.run(Rig().run(play))


def test_a_prompt_s_key_is_scoped_by_what_renders_it_and_not_by_how_it_is_sampled():
    payload = {"model": "one", "messages": [{"role": "user", "content": "hello"}]}
    key = StreamingProxy.prompt_key(payload, endpoint=PATH)

    for scope in ({"model": "two"}, {"tools": [{"name": "tool"}]}, {"cache_salt": "tenant"}):
        assert StreamingProxy.prompt_key({**payload, **scope}, endpoint=PATH) != key
    assert StreamingProxy.prompt_key(payload, endpoint="/v1/messages") != key
    assert StreamingProxy.prompt_key({"temperature": 1, "stream": True, **payload}, endpoint=PATH) == key
    with pytest.raises(ValueError):
        StreamingProxy.prompt_key({**payload, "cache_salt": math.inf}, endpoint=PATH)


def test_a_router_serves_from_the_one_config_its_launcher_wrote(tmp_path, monkeypatch):
    async def play(rig):
        config_path = tmp_path / "router_config.yaml"
        config_path.write_text(OmegaConf.to_yaml(rig.router_config()))
        monkeypatch.setattr(sys, "argv", ["router", "--config", str(config_path)])
        app = await RouterCommand.from_cli().application()
        async with TestClient(TestServer(app)) as client:
            async with client.get("/ready") as response:
                readiness = (response.status, await response.json())
            rig.engines[0].finish.set()
            async with client.post(PATH, data=PAYLOAD) as response:
                answer = (response.status, await response.read())

        # it admits generations from its start, and sends them to the replica the config names
        assert readiness == (HTTPStatus.OK, {"is_ready": True})
        assert answer == (HTTPStatus.OK, FIRST + LAST) and len(rig.engines[0].requests) == 1

    asyncio.run(Rig().run(play))


def test_the_proxy_is_ready_while_its_session_to_the_replicas_is_open():
    async def play(rig):
        async with rig.client.get("/ready") as response:
            assert (response.status, await response.json()) == (HTTPStatus.OK, {"is_ready": True})

    rig = Rig()
    asyncio.run(rig.run(play))
    readiness = asyncio.run(rig.proxy.ready(None))  # after the application's cleanup closed the session

    assert (readiness.status, json.loads(readiness.body)) == (HTTPStatus.SERVICE_UNAVAILABLE, {"is_ready": False})


def test_the_router_hears_each_replica_that_reports():
    node = Rig(engine_count=2, is_monitored=True)
    node.engines[0].metrics_text = "vllm:num_requests_running 0\n"  # no reading: the other gauges are missing

    async def play(rig):
        observations = rig.router.observations
        readings = [await observations.get() for _ in range(3)]
        rig.engines[0].metrics_text = METRICS
        while (0, *READING) not in readings:
            readings.append(await observations.get())

        # the replica without a reading holds none of the other's, and is heard once it reports
        assert readings[:3] == [(1, *READING)] * 3 and set(readings) == {(0, *READING), (1, *READING)}

    asyncio.run(node.run(play))


def test_an_engine_s_metrics_give_its_load_and_the_size_of_its_kv_cache():
    metrics = EngineMetrics(METRICS)

    assert metrics.load() == READING
    assert metrics.cache_tokens() == CACHE_TOKENS


@pytest.mark.parametrize(("text", "reason"), UNREADABLE_LOADS)
def test_metrics_without_a_whole_load_give_none(text, reason):
    with pytest.raises(ValueError, match=reason):
        EngineMetrics(text).load()


@pytest.mark.parametrize(
    "cache_info",
    [
        "",
        'vllm:cache_config_info{block_size="1664"} 1.0\n',
        'vllm:cache_config_info{block_size="1664",kv_cache_size_tokens="None"} 1.0\n',
    ],
    ids=["no_gauge", "no_cache_size", "no_number"],
)
def test_metrics_without_the_cache_config_s_size_give_none(cache_info):
    with pytest.raises(ValueError, match="report no KV cache size"):
        EngineMetrics(cache_info).cache_tokens()


def test_failed_prefill_requests_evict_their_unseen_blocks_and_release_trims_overflow():
    router = ShippedRouter.of(2, hbm_blocks=2, host_blocks=4)
    failed = router.select("a" * 2 * BLOCK_UNITS)
    failed.is_failed = True
    router.release(failed)

    assert router.shadows[failed.replica].match(failed.digests) == (0, 0)

    # releasing over-capacity active blocks trims HBM back to capacity immediately
    first = router.select("b" * 2 * BLOCK_UNITS)
    second = router.select("c" * 2 * BLOCK_UNITS)
    router.first_output(first)
    router.first_output(second)
    router.release(first)
    router.release(second)

    assert len(router.shadows[first.replica].hbm) <= 2


def test_router_policy_rejects_float_block_units():
    with pytest.raises(ValueError, match="block_units.*integer"):
        ShippedRouter.of(2, block_units=256.0)
