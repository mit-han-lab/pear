from __future__ import annotations

import asyncio
import pickle

import pytest
import ray

from pear.sim import client as client_module
from pear.sim.client import StatelessClient
from pear.sim.server import ServerLending


class TestServerLending:
    """The pool's free servers and waiting calls: a call with a key takes a free server warm on it first, else the one
    free longest; a freed server goes to the oldest waiting call; nothing waits forever and nothing is lost."""

    CONTENDER_N = 50  # calls at once on two servers
    ROUND_N = 5  # calls each contender makes in turn
    SETTLE_S = 10.0  # far past what the event loop needs for every call

    def test_a_key_takes_a_free_server_warm_on_it_first(self):
        async def scenario():
            lending = ServerLending()
            lending.put("a", ("suite_a", 1))
            lending.put("b", ("suite_a", 7))
            return await lending.acquire(("suite_a", 7))

        server = asyncio.run(scenario())

        assert server == "b"

    def test_a_key_no_free_server_is_warm_on_takes_the_one_free_longest(self):
        async def scenario():
            lending = ServerLending()
            lending.put("a", ("suite_a", 1))
            lending.put("b", ("suite_a", 7))
            return await lending.acquire(("suite_b", 3))

        server = asyncio.run(scenario())

        assert server == "a"

    def test_without_a_key_the_one_free_longest_is_taken_as_before(self):
        async def scenario():
            lending = ServerLending()
            lending.put("a", None)
            lending.put("b", ("suite_a", 7))
            return [await lending.acquire(), await lending.acquire()]

        servers = asyncio.run(scenario())

        assert servers == ["a", "b"]

    def test_calls_waiting_on_an_empty_pool_get_servers_in_their_order_and_all_end(self):
        async def contender(lending, index, served):
            for _ in range(self.ROUND_N):
                server = await lending.acquire(("suite_a", index % 3))
                served.append(index)
                await asyncio.sleep(0)
                lending.put(server, ("suite_a", index % 3))

        async def scenario():
            lending, served = ServerLending(), []
            lending.put("a")
            lending.put("b")
            tasks = [asyncio.create_task(contender(lending, index, served)) for index in range(self.CONTENDER_N)]
            await asyncio.wait_for(asyncio.gather(*tasks), self.SETTLE_S)
            return lending, served

        lending, served = asyncio.run(scenario())

        assert len(served) == self.CONTENDER_N * self.ROUND_N  # every call served: no deadlock, no starvation
        assert (
            sorted(server for server, _ in lending.free_servers) == ["a", "b"] and not lending.waiters
        )  # nothing lost
        first_round = served[: self.CONTENDER_N]
        assert first_round[2:] == sorted(first_round[2:])  # the waiting calls served in the order they came

    def test_a_server_freed_while_the_oldest_waiting_call_was_cancelled_goes_to_the_next(self):
        async def scenario():
            lending = ServerLending()
            first = asyncio.create_task(lending.acquire())
            second = asyncio.create_task(lending.acquire())
            await asyncio.sleep(0)
            first.cancel()
            await asyncio.sleep(0)
            lending.put("a")
            return await asyncio.wait_for(second, self.SETTLE_S), lending

        server, lending = asyncio.run(scenario())

        assert server == "a" and not lending.free_servers and not lending.waiters

    def test_a_call_cancelled_after_it_was_given_a_server_but_before_it_resumed_gives_the_server_back(self):
        async def scenario():
            lending = ServerLending()
            waiter_task = asyncio.create_task(lending.acquire())
            await asyncio.sleep(0)  # it waits: no server free
            lending.put("a")  # given the server ...
            waiter_task.cancel()  # ... and cancelled before it resumed
            with pytest.raises(asyncio.CancelledError):
                await waiter_task
            return lending, await asyncio.wait_for(lending.acquire(), self.SETTLE_S)

        lending, server = asyncio.run(scenario())

        assert server == "a" and not lending.waiters  # the server came back and lends again


class FakeMethod:
    """A Ray actor method's stand-in: .remote(...) runs the function, awaitable as Ray's object refs are."""

    def __init__(self, function) -> None:
        self.function = function

    def remote(self, *args):
        async def call():
            return self.function(*args)

        return call()


class FakePool:
    def __init__(self, server) -> None:
        self.server = server
        self.acquired_keys: list = []
        self.released: list = []
        self.acquire = FakeMethod(lambda key=None: self.acquired_keys.append(key) or self.server)
        self.release = FakeMethod(lambda server, key=None: self.released.append((server, key)))


class FakeServer:
    """A server whose process replies as an env does: a snapshot per call if it takes snapshots, the episode done at
    ``done_at``."""

    def __init__(self, done_at: int, error_at: int | None = None, has_snapshots: bool = True) -> None:
        self.requests: list[dict] = []
        self.done_at, self.error_at, self.has_snapshots = done_at, error_at, has_snapshots
        self.rollout = FakeMethod(self.reply)

    def reply(self, request: dict) -> bytes:
        self.requests.append(request)
        call_n = len(self.requests)
        if call_n == self.error_at:
            return pickle.dumps({"error": "Traceback: the env raised"})
        done = call_n >= self.done_at
        result = {"actions": [[0.0] * 7], "done": done}
        if self.has_snapshots:
            result["snapshot"] = None if done else f"scene after call {call_n}".encode()
        return pickle.dumps(result)


class SnapshottingEnv:
    SNAPSHOTS = True

    @classmethod
    def affinity_key(cls, env_args):
        return (env_args["suite"], env_args["task_id"])


class ReplayingEnv(SnapshottingEnv):
    SNAPSHOTS = False

    @classmethod
    def affinity_key(cls, env_args):
        return None


class TestClientSnapshots:
    """The stateless client keeps an episode's snapshot for its next call, never in a result, and drops it once the
    episode is done or closed; it brings the episode's affinity key to the pool, and to the release once a call
    succeeded."""

    ENV_ARGS = {"suite": "suite_a", "task_id": 7, "trial_id": 3}
    KEY = ("suite_a", 7)

    def client(self, monkeypatch, env_class, server) -> tuple[StatelessClient, FakePool]:
        pool = FakePool(server)
        monkeypatch.setattr(ray, "get_actor", lambda *args, **kwargs: pool)
        monkeypatch.setattr(client_module.ray, "get_actor", lambda *args, **kwargs: pool)
        return StatelessClient(env_class), pool

    def test_each_call_brings_the_last_one_s_snapshot_and_the_done_episode_s_is_dropped(self, monkeypatch):
        server = FakeServer(done_at=3)
        client, pool = self.client(monkeypatch, SnapshottingEnv, server)

        async def episode():
            results = [await client.open("u", self.ENV_ARGS)]
            results.append(await client.step("u", {"move": 1}))
            results.append(await client.step("u", {"move": 2}))
            return results

        results = asyncio.run(episode())

        assert [request["snapshot"] for request in server.requests] == [
            None,
            b"scene after call 1",
            b"scene after call 2",
        ]
        assert all("snapshot" not in result for result in results)
        assert "u" not in client.snapshot_by_uid  # done: nothing kept
        assert pool.acquired_keys == [self.KEY] * 3 and pool.released == [(server, self.KEY)] * 3

    def test_a_closed_episode_s_snapshot_is_dropped(self, monkeypatch):
        client, _ = self.client(monkeypatch, SnapshottingEnv, FakeServer(done_at=10))

        async def episode():
            await client.open("u", self.ENV_ARGS)
            open_snapshots = dict(client.snapshot_by_uid)
            await client.close("u")
            return open_snapshots

        open_snapshots = asyncio.run(episode())

        assert open_snapshots == {"u": b"scene after call 1"} and client.snapshot_by_uid == {}

    def test_a_failed_call_releases_its_server_warm_on_nothing(self, monkeypatch):
        server = FakeServer(done_at=10, error_at=2)
        client, pool = self.client(monkeypatch, SnapshottingEnv, server)

        async def episode():
            await client.open("u", self.ENV_ARGS)
            await client.step("u", {"move": 1})

        with pytest.raises(RuntimeError, match="the env raised"):
            asyncio.run(episode())

        assert pool.released == [(server, self.KEY), (server, None)]

    def test_an_env_without_snapshots_gets_the_requests_it_always_got(self, monkeypatch):
        server = FakeServer(done_at=10, has_snapshots=False)
        client, pool = self.client(monkeypatch, ReplayingEnv, server)

        async def episode():
            await client.open("u", self.ENV_ARGS)
            await client.step("u", {"move": 1})

        asyncio.run(episode())

        assert all(set(request) == {"env_args", "history", "action"} for request in server.requests)
        assert pool.acquired_keys == [None, None] and client.snapshot_by_uid == {}
