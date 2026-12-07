from __future__ import annotations

import asyncio
import os
import pickle
import signal
import threading
import time
import types

import pytest
import ray

from pear.sim import server as server_module
from pear.sim.server import ProcessState, Server


class StandInProcess:
    """A simulator process's stand-in whose ends a test controls: each start is a generation that records whether its
    pipe was closed and whether it was killed; it ends when its pipe closes (unless it lingers), when it is killed
    (unless it outlives the kill) or when a timed wait on it fails (if it fails its waits)."""

    def __init__(self, lingers: bool, outlives_kill: bool, fails_wait: bool) -> None:
        self.name, self.start_n, self.log_path = "sim", 0, None
        self.lingers, self.outlives_kill, self.fails_wait = lingers, outlives_kill, fails_wait
        self.generations: list[dict] = []
        self.popen = types.SimpleNamespace(pid=os.getpid())  # this process's memory: past any tiny limit

    @property
    def current(self) -> dict:
        return self.generations[-1]

    def start(self) -> None:
        self.start_n += 1
        self.generations.append({"closed": False, "killed": False, "ended": threading.Event()})

    def wait_ready(self, timeout: float | None) -> bool:
        return True

    def call(self, request, timeout: float | None) -> bytes:
        return pickle.dumps({"start": self.start_n})

    def close(self) -> None:
        self.current["closed"] = True
        if not self.lingers:
            self.current["ended"].set()

    def wait_or_kill(self, timeout: float | None) -> None:
        generation = self.current
        if self.fails_wait and timeout is not None:  # the recycle's timed wait, never the daemon's
            generation["ended"].set()
            raise OSError("the wait failed")
        if generation["ended"].wait(timeout):
            return
        generation["killed"] = True
        if not self.outlives_kill:
            generation["ended"].set()

    def poll(self) -> int | None:
        generation = self.current
        if not generation["ended"].is_set():
            return None
        return -signal.SIGKILL if generation["killed"] else 0


class TestRecycleOrder:
    """A recycle ends its own process, on a thread of its own, before the daemon may start the next one."""

    EXIT_S = 1.0  # the recycled process's limit to end in these tests
    SETTLE_S = 5.0  # how long a test waits for what takes the server's threads milliseconds
    POLL_S = 0.01  # how often it looks again
    TINY_GB = 1e-6  # every process passes it with its first call

    @pytest.fixture
    def exits(self, monkeypatch) -> list:
        """The exit statuses the server's threads asked for: an in-process stand-in records them, never exits."""
        statuses: list = []
        monkeypatch.setattr(server_module.os, "_exit", statuses.append)
        return statuses

    @pytest.fixture
    def server(self, tmp_path, monkeypatch, exits):
        monkeypatch.setattr(ray, "get_gpu_ids", lambda: [])
        monkeypatch.setattr(Server, "MIN_CALLS_BEFORE_RECYCLE", 1)
        monkeypatch.setattr(Server, "RECYCLE_EXIT_TIMEOUT_S", self.EXIT_S)

        def make(lingers: bool, outlives_kill: bool = False, fails_wait: bool = False) -> tuple[Server, StandInProcess]:
            process = StandInProcess(lingers, outlives_kill, fails_wait)

            class StandInEnv:
                START_TIMEOUT_S = ROLLOUT_TIMEOUT_S = 10.0

                @classmethod
                def setup_env(cls, context):
                    return [process], 1

            return Server(StandInEnv, {"log_dir": str(tmp_path), "max_process_rss_gb": self.TINY_GB}), process

        return make

    def wait_until(self, condition) -> None:
        deadline = time.monotonic() + self.SETTLE_S
        while not condition():
            assert time.monotonic() < deadline, "the server's threads did not get there"
            time.sleep(self.POLL_S)

    def test_the_next_process_starts_only_once_the_recycled_one_ended_and_is_never_touched_by_it(self, server, exits):
        server, process = server(lingers=True)

        reply = pickle.loads(asyncio.run(server.rollout({"history": [], "action": None})))

        # the reply came back at once; the recycled process lingers within its limit: still in use, no next start
        assert reply == {"start": 1}
        assert process.start_n == 1 and server.states[0] == ProcessState.IN_USE
        self.wait_until(lambda: process.start_n == 2 and server.states[0] == ProcessState.IDLE)
        first, second = process.generations
        assert first["closed"] and first["killed"] and first["ended"].is_set()
        assert not second["closed"] and not second["killed"]  # the next generation untouched by the recycle
        assert exits == []

    def test_a_process_that_outlives_the_kill_keeps_its_slot_unavailable_and_says_so(self, server, tmp_path):
        server, process = server(lingers=True, outlives_kill=True)

        asyncio.run(server.rollout({"history": [], "action": None}))

        self.wait_until(lambda: server.states[0] == ProcessState.UNAVAILABLE)
        time.sleep(2 * self.EXIT_S)  # the daemon waits on the process that never ends: no next start
        assert process.start_n == 1 and server.states[0] == ProcessState.UNAVAILABLE
        log = "".join(path.read_text() for path in tmp_path.glob("**/server.log"))
        assert "outlived the kill of its recycle" in log

    def test_a_log_that_cannot_be_written_and_a_killed_process_lose_no_slot(self, server, tmp_path, exits):
        server, process = server(lingers=True)
        for log in tmp_path.glob("**/server.log"):
            log.chmod(0o444)  # neither the recycle's line nor the daemon's exit status can be written

        try:
            asyncio.run(server.rollout({"history": [], "action": None}))
            self.wait_until(lambda: process.start_n == 2 and server.states[0] == ProcessState.IDLE)
        finally:
            for log in tmp_path.glob("**/server.log"):
                log.chmod(0o644)

        assert process.generations[0]["killed"] and exits == []

    def test_a_recycle_whose_wait_fails_still_restarts_the_slot_and_says_so(self, server, tmp_path, exits):
        server, process = server(lingers=True, fails_wait=True)

        asyncio.run(server.rollout({"history": [], "action": None}))

        self.wait_until(lambda: process.start_n == 2 and server.states[0] == ProcessState.IDLE)
        log = "".join(path.read_text() for path in tmp_path.glob("**/server.log"))
        assert "recycle failed" in log and "OSError: the wait failed" in log
        assert exits == []
