import asyncio
import json
import os
import pickle
import signal
import time
from pathlib import Path

import pytest
import tinker
from omegaconf import DictConfig, OmegaConf

from fake_sampling import (
    ANSWER,
    BAD_REQUEST,
    BLOCK,
    CANCEL,
    CRASH,
    FAIL,
    FAILURE,
    GATE_CLOSED,
    HANG,
    REFUSAL,
    REFUSE,
    SLOW,
    FakeSampler,
)
from pear.tinker.async_trainer import AsyncTrainer
from pear.tinker.exceptions import GroupFailures, SamplingRequestFailed, SamplingSessionRefused, SamplingWorkerLost
from pear.tinker.metrics_logger import MetricsLogger
from pear.tinker.rollout import SamplingWeights
from pear.tinker.sampling_workers import (
    PipeMessages,
    SamplingRequestTimeout,
    SamplingWorker,
    SamplingWorkers,
    SamplingWorkersBroken,
    SamplingWorkersClosed,
    _SendBudget,
)
from pear.tinker.trainer import Trainer
from pear.tinker.update import ReinforceUpdate
from pear.utils.system_utils import BYTES_PER_MB
from tinker_rigs import WORKER_SETTINGS, RecordingServiceClient, StandIns

WITH_SIGNAL, WITHOUT_SIGNAL = [True, False], [False, False]


class Rig:
    """Sampling workers of the fake sampler (real processes), their requests and what the tests read of them."""

    FACTORY = "fake_sampling:FakeSampler.from_handle"
    SEND_MB = 64  # a worker's send budget
    # a stalled worker shows within a second
    SETTINGS = {
        "max_restarts": 3,
        "heartbeat_s": 0.2,
        "stall_s": 1.0,
        "request_timeout_s": 600.0,
        "send_budget_bytes": SEND_MB * BYTES_PER_MB,
    }
    SETTLE_S = 0.5  # for a request to reach its worker, or anything else under way to settle
    PROMPT_S = 10.0  # what should happen at once happens within this
    WAIT_S = 30.0  # the longest a test waits for what should come within seconds
    RUN_TIMEOUT_S = 30.0  # for a run of a test to end
    CLOSE_TIMEOUT_S = 2.0  # a close's limit for its workers
    STALL_HEARTBEATS = 5  # the heartbeats past the stall limit a stalled worker is found within
    SEND_ATTEMPTS = 10  # the requests a test sends into failing pipes, at most

    @classmethod
    def workers(cls, worker_n: int, **settings) -> SamplingWorkers:
        return SamplingWorkers(worker_n, **{**cls.SETTINGS, **settings}, client_factory=cls.FACTORY)

    @staticmethod
    def pids(workers: SamplingWorkers) -> list[int]:
        """The pids of the workers' processes that started."""
        return [worker.process.pid for worker in workers._workers if worker.process is not None]

    @staticmethod
    async def sample(workers: SamplingWorkers, lane: int, command: int = ANSWER, version: int | None = None):
        """A request on ``lane`` for the weights of ``version``, None for the newest published."""
        return await workers.lane(lane, workers.version if version is None else version).sample(
            prompt=tinker.ModelInput.from_ints([command, 1, 2]),
            num_samples=1,
            sampling_params=tinker.SamplingParams(max_tokens=3),
        )

    @staticmethod
    async def acknowledged(workers: SamplingWorkers, version: int) -> list[dict]:
        """Waits until every live worker has taken the handle of ``version`` and returns what each said of it."""
        infos = (workers._handle_info(w, w.process, version) for w in workers._workers if w.alive())
        return list(await asyncio.wait_for(asyncio.gather(*infos), workers.START_TIMEOUT_S))

    @staticmethod
    def gone(pid: int) -> bool:
        """Whether no process has the id: an ended child, reaped."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    @staticmethod
    def pid_of(response) -> int:
        return int(response.sequences[0].sequence_id.split(":")[2])

    @staticmethod
    def weights_of(response) -> tuple[int, str]:
        """The version a response was sampled on and the name of the weights its sampler served."""
        return response.weights_version, response.sequences[0].sequence_id.split(":")[1]


@pytest.fixture(autouse=True)
def importable(monkeypatch):
    """A worker process imports fake_sampling from this directory, and the trainer makes workers of it."""
    here = str(Path(__file__).parent)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [here, os.environ.get("PYTHONPATH")])))
    monkeypatch.setattr(Trainer, "SAMPLING_CLIENT_FACTORY", Rig.FACTORY)


def test_after_a_publish_new_requests_sample_on_the_new_weights_those_under_way_finish_on_theirs():
    async def scenario():
        workers = Rig.workers(3)
        infos = await workers.start(FakeSampler.handle("session-1", "w0"), 0)
        try:
            slow_requests = [asyncio.create_task(Rig.sample(workers, lane, SLOW)) for lane in range(3)]
            await asyncio.sleep(Rig.SETTLE_S)  # under way in their workers
            workers.publish(FakeSampler.handle("session-1", "w1"), 1)
            fresh_answers = await asyncio.gather(*(Rig.sample(workers, lane) for lane in range(3)))
            slow_done_at_publish = [task.done() for task in slow_requests]
            acks = await Rig.acknowledged(workers, 1)
            return (
                infos,
                fresh_answers,
                slow_done_at_publish,
                await asyncio.gather(*slow_requests),
                acks,
                Rig.pids(workers),
            )
        finally:
            await workers.close()

    infos, fresh_answers, slow_done_at_publish, old_answers, acks, pids = asyncio.run(scenario())

    assert [info["session_id"] for info in infos] == ["session-1"] * 3 and all(
        i["record_stability_info"] for i in infos
    )
    # every worker took the new handle: each request sent after it sampled on the new weights, each lane in its worker
    assert [Rig.weights_of(r) for r in fresh_answers] == [(1, "w1")] * 3
    assert sorted(Rig.pid_of(r) for r in fresh_answers) == sorted(pids) and {a["pid"] for a in acks} == set(pids)
    # the requests under way before it finished afterwards, on the weights they started with
    assert slow_done_at_publish == [False] * 3
    assert [Rig.weights_of(r) for r in old_answers] == [(0, "w0")] * 3
    assert all(Rig.gone(pid) for pid in pids)


def test_a_pinned_lane_samples_on_its_version_after_newer_ones_until_it_is_retired():
    async def scenario():
        workers = Rig.workers(2)
        await workers.start(FakeSampler.handle("session-1", "w0"), 0)
        try:
            workers.publish(FakeSampler.handle("session-1", "w1"), 1)
            workers.publish(FakeSampler.handle("session-1", "w2"), 2)
            pinned_answers = [await Rig.sample(workers, lane, version=version) for lane, version in ((0, 0), (1, 1))]
            newest_answer = await Rig.sample(workers, 0)
            workers.retire(1)  # no group samples on version 0 any more
            kept_answer = await Rig.sample(workers, 1, version=1)
            retired_outcomes = await asyncio.gather(Rig.sample(workers, 0, version=0), return_exceptions=True)
            return pinned_answers, newest_answer, kept_answer, retired_outcomes, sorted(workers.handles)
        finally:
            await workers.close()

    pinned_answers, newest_answer, kept_answer, retired_outcomes, handles = asyncio.run(scenario())

    assert [Rig.weights_of(r) for r in pinned_answers] == [(0, "w0"), (1, "w1")]
    assert Rig.weights_of(newest_answer) == (2, "w2")  # a request for the newest published
    assert Rig.weights_of(kept_answer) == (1, "w1") and handles == [1, 2]
    assert isinstance(retired_outcomes[0], SamplingRequestFailed) and "retired" in str(retired_outcomes[0])


def test_a_worker_started_again_takes_every_version_not_retired():
    async def scenario():
        workers = Rig.workers(1, max_restarts=1)
        await workers.start(FakeSampler.handle("session-1", "w0"), 0)
        workers.publish(FakeSampler.handle("session-1", "w1"), 1)
        try:
            first_pid = Rig.pids(workers)[0]
            await asyncio.gather(Rig.sample(workers, 0, CRASH), return_exceptions=True)
            answer = await asyncio.wait_for(Rig.sample(workers, 0, version=0), Rig.WAIT_S)  # once started again
            return first_pid, answer
        finally:
            await workers.close()

    first_pid, answer = asyncio.run(scenario())

    assert Rig.pid_of(answer) != first_pid and Rig.weights_of(answer) == (0, "w0")


def test_a_worker_that_dies_fails_its_requests_at_once_and_starts_again_on_the_newest_weights():
    async def scenario():
        workers = Rig.workers(2, max_restarts=1)
        await workers.start(FakeSampler.handle("session-1", "w0"), 0)
        workers.publish(FakeSampler.handle("session-1", "w1"), 1)

        try:
            first_pid = Rig.pids(workers)[0]
            hanging_request = asyncio.create_task(Rig.sample(workers, 0, HANG))
            await asyncio.sleep(Rig.SETTLE_S)
            started_at = time.monotonic()
            failures = await asyncio.wait_for(
                asyncio.gather(Rig.sample(workers, 0, CRASH), hanging_request, return_exceptions=True), Rig.WAIT_S
            )
            failure_s = time.monotonic() - started_at
            answer_after = await asyncio.wait_for(Rig.sample(workers, 0), Rig.WAIT_S)  # once it has started again
            return first_pid, failures, failure_s, answer_after, workers.restart_n, Rig.pids(workers)
        finally:
            await workers.close()

    first_pid, failures, failure_s, answer_after, restart_n, pids = asyncio.run(scenario())

    assert [type(f) for f in failures] == [SamplingWorkerLost, SamplingWorkerLost] and failure_s < Rig.PROMPT_S
    assert not any(GroupFailures.ends_run(f) for f in failures)  # a group's failure, not the run's
    # a new process on the newest handle
    assert restart_n == 1 and Rig.pid_of(answer_after) != first_pid and Rig.weights_of(answer_after) == (1, "w1")
    assert all(Rig.gone(pid) for pid in pids + [first_pid])


def test_workers_lost_past_their_restarts_end_the_run():
    async def scenario():
        workers = Rig.workers(2, max_restarts=0)
        await workers.start(FakeSampler.handle("session-1", "w0"), 0)

        try:
            losses = await asyncio.gather(Rig.sample(workers, 0, CRASH), return_exceptions=True)
            await asyncio.sleep(Rig.SETTLE_S)
            later_failures = await asyncio.gather(
                Rig.sample(workers, 0), Rig.sample(workers, 1), return_exceptions=True
            )
            return losses, later_failures, Rig.pids(workers)
        finally:
            await workers.close()

    [loss], later_failures, pids = asyncio.run(scenario())

    assert isinstance(loss, SamplingWorkerLost)
    assert [type(f) for f in later_failures] == [SamplingWorkersBroken] * 2 and all(
        GroupFailures.ends_run(f) for f in later_failures
    )
    assert all(Rig.gone(pid) for pid in pids)


def test_the_close_ends_every_request_and_worker_within_its_limit():
    async def scenario():
        workers = Rig.workers(3)
        await workers.start(FakeSampler.handle("session-1", "w0"), 0)
        pids = Rig.pids(workers)
        # two workers with requests that never end; the third stuck, deaf to the close
        requests = [asyncio.create_task(Rig.sample(workers, lane, HANG)) for lane in (0, 0, 1)]
        requests.append(asyncio.create_task(Rig.sample(workers, 2, BLOCK)))
        await asyncio.sleep(Rig.SETTLE_S)
        started_at = time.monotonic()
        await workers.close(timeout_s=Rig.CLOSE_TIMEOUT_S)
        closed_s = time.monotonic() - started_at
        # every request has ended by the close: none left waiting
        return pids, await asyncio.wait_for(asyncio.gather(*requests, return_exceptions=True), Rig.SETTLE_S), closed_s

    pids, outcomes, closed_s = asyncio.run(scenario())

    assert closed_s < Rig.CLOSE_TIMEOUT_S + SamplingWorkers.KILL_AFTER_S + Rig.SETTLE_S
    assert [type(outcome) for outcome in outcomes] == [SamplingWorkersClosed] * 4
    assert all(Rig.gone(pid) for pid in pids)


def test_a_cancelled_request_leaves_its_worker_sampling():
    async def scenario():
        workers = Rig.workers(1)
        await workers.start(FakeSampler.handle("session-1", "w0"), 0)

        try:
            hanging_request = asyncio.create_task(Rig.sample(workers, 0, HANG))
            await asyncio.sleep(Rig.SETTLE_S)
            hanging_request.cancel()
            await asyncio.gather(hanging_request, return_exceptions=True)
            return hanging_request.cancelled(), await Rig.sample(workers, 0), dict(workers._workers[0].requests)
        finally:
            await workers.close()

    is_cancelled, answer_after, requests = asyncio.run(scenario())

    assert is_cancelled and answer_after.weights_version == 0 and requests == {}


def test_workers_that_cannot_make_a_client_of_the_handle_fail_the_start_and_leave_no_process():
    workers = Rig.workers(2)

    with pytest.raises(SamplingWorkersBroken, match="did not start"):
        asyncio.run(workers.start("not a handle", 0))

    assert Rig.pids(workers) and all(Rig.gone(pid) for pid in Rig.pids(workers))


class TestWorkerLoss:
    def test_a_worker_stalled_with_requests_is_lost_and_started_again(self):
        async def scenario():
            workers = Rig.workers(2)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                stuck_pid = Rig.pids(workers)[0]
                started_at = time.monotonic()
                # its event loop held: no answer and no heartbeat
                [stall_failure] = await asyncio.wait_for(
                    asyncio.gather(Rig.sample(workers, 0, BLOCK), return_exceptions=True), Rig.WAIT_S
                )
                stall_s = time.monotonic() - started_at
                return (
                    stuck_pid,
                    stall_failure,
                    stall_s,
                    await asyncio.wait_for(Rig.sample(workers, 0), Rig.WAIT_S),
                    workers.restart_n,
                )
            finally:
                await workers.close()

        stuck_pid, stall_failure, stall_s, answer_after, restart_n = asyncio.run(scenario())

        assert isinstance(stall_failure, SamplingWorkerLost) and "silent" in str(stall_failure)
        # found within the stall limit and a heartbeat or two
        assert stall_s < Rig.SETTINGS["stall_s"] + Rig.STALL_HEARTBEATS * Rig.SETTINGS["heartbeat_s"]
        assert restart_n == 1 and Rig.pid_of(answer_after) != stuck_pid and Rig.gone(stuck_pid)

    def test_a_pipe_that_keeps_failing_ends_in_restarts_then_the_run(self, monkeypatch):
        async def broken_pipe(writer):
            raise ConnectionResetError("the pipe failed")

        async def scenario():
            workers = Rig.workers(2, max_restarts=2)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)
            pids = list(Rig.pids(workers))
            monkeypatch.setattr(asyncio.StreamWriter, "drain", broken_pipe)  # every send, its process alive
            outcomes = []

            try:
                for _ in range(Rig.SEND_ATTEMPTS):
                    try:
                        await asyncio.wait_for(Rig.sample(workers, 0), Rig.WAIT_S)
                    except Exception as failure:
                        outcomes.append(type(failure))
                        if isinstance(failure, SamplingWorkersBroken):
                            break
                return outcomes, workers.restart_n, pids + Rig.pids(workers)
            finally:
                await workers.close()

        outcomes, restart_n, pids = asyncio.run(scenario())

        # each failed send ends its worker, which starts again, counted; past the restarts the run ends
        assert outcomes == [SamplingWorkerLost] * 3 + [SamplingWorkersBroken] and restart_n == 2
        assert all(Rig.gone(pid) for pid in pids)


class TestRunEnd:
    def test_a_worker_lost_once_the_run_ends_fails_its_requests_and_is_not_started_again(self):
        async def scenario():
            workers = Rig.workers(2)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                hanging_request = asyncio.create_task(Rig.sample(workers, 0, HANG))
                await asyncio.sleep(Rig.SETTLE_S)  # under way in its worker
                workers.end_restarts()
                lost_pid = Rig.pids(workers)[0]
                os.kill(lost_pid, signal.SIGTERM)  # the job's signal reaches the worker too
                [loss] = await asyncio.wait_for(asyncio.gather(hanging_request, return_exceptions=True), Rig.WAIT_S)
                await asyncio.sleep(Rig.SETTLE_S)  # a restart, were there one, under way
                return loss, workers.restart_n, workers._workers[0].process.pid, lost_pid
            finally:
                await workers.close()

        loss, restart_n, pid_after, lost_pid = asyncio.run(scenario())

        assert isinstance(loss, SamplingWorkerLost) and restart_n == 0 and pid_after == lost_pid

    @staticmethod
    def spawns_of(monkeypatch, spawn_s: float) -> list[int]:
        """The workers each spawn from now on is for, a spawn taking ``spawn_s`` before its process starts."""
        spawns = []
        spawn = SamplingWorkers._spawn

        async def recording_spawn(workers, worker):
            spawns.append(worker.index)
            await asyncio.sleep(spawn_s)
            return await spawn(workers, worker)

        monkeypatch.setattr(SamplingWorkers, "_spawn", recording_spawn)
        return spawns

    @pytest.mark.parametrize("is_under_way", [False, True])
    def test_a_restart_queued_or_under_way_as_the_run_ends_starts_no_worker(self, monkeypatch, is_under_way):
        async def scenario():
            workers = Rig.workers(2)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)
            pids = list(Rig.pids(workers))
            spawns = self.spawns_of(monkeypatch, Rig.WAIT_S)
            worker = workers._workers[0]

            try:
                # the worker's loss as its reader files it; the SIGTERM's handling before the restart runs, or as
                # it starts the worker's new process
                workers._lost(worker, -signal.SIGTERM)
                if is_under_way:
                    await asyncio.sleep(Rig.SETTLE_S)
                workers.end_restarts()
                await asyncio.sleep(Rig.SETTLE_S)
                return spawns, worker.restart_task.done(), Rig.pids(workers), pids
            finally:
                await workers.close()

        spawns, is_restart_done, pids_after, pids = asyncio.run(scenario())

        assert spawns == ([0] if is_under_way else []) and is_restart_done
        assert pids_after == pids  # no new process


class Gate:
    """The gate a worker process waits at after it takes its handle (fake_sampling.GATE_CLOSED), unacknowledged."""

    POLL_S = 0.05

    @classmethod
    async def waiting_pid(cls, gate_dir: Path) -> int:
        """The pid of the first worker process waiting at the gate, once one is."""
        deadline = time.monotonic() + Rig.WAIT_S
        while time.monotonic() < deadline:
            waiting_files = sorted(gate_dir.glob("*.waiting"))
            if waiting_files:
                return int(waiting_files[0].name.split(".")[0])
            await asyncio.sleep(cls.POLL_S)
        raise TimeoutError(f"no worker process waited at the gate within {Rig.WAIT_S} s")


class TestRestartsAtTheRunEnd:
    def test_a_restart_whose_new_process_waits_for_its_handle_as_the_run_ends_ends_that_process(self, tmp_path):
        async def scenario():
            workers = Rig.workers(2)
            await workers.start(FakeSampler.handle("session-1", "w0", gate_dir=str(tmp_path)), 0)
            worker = workers._workers[0]

            try:
                (tmp_path / GATE_CLOSED).touch()  # a new process from now on takes its handle, then waits
                os.kill(worker.process.pid, signal.SIGTERM)  # lost: its reader starts it again
                waiting_pid = await Gate.waiting_pid(tmp_path)
                restart_task = worker.restart_task
                workers.end_restarts()
                await asyncio.sleep(Rig.SETTLE_S)  # the restart's cancellation kills the process it started
                return restart_task.cancelled(), Rig.gone(waiting_pid)
            finally:
                await workers.close()

        is_cancelled, is_gone = asyncio.run(scenario())

        assert is_cancelled and is_gone


class TestRequestFailures:
    REQUEST_TIMEOUT_S = 0.5  # far below a test's wait

    def test_a_request_past_its_time_limit_fails_alone_its_worker_left_serving(self):
        async def scenario():
            workers = Rig.workers(1, request_timeout_s=self.REQUEST_TIMEOUT_S)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                [timeout_failure] = await asyncio.wait_for(
                    asyncio.gather(Rig.sample(workers, 0, HANG), return_exceptions=True), Rig.WAIT_S
                )
                return timeout_failure, await Rig.sample(workers, 0), workers.restart_n
            finally:
                await workers.close()

        timeout_failure, answer_after, restart_n = asyncio.run(scenario())

        # a live worker that beats: its request fails, not the worker
        assert isinstance(timeout_failure, SamplingRequestTimeout) and not GroupFailures.ends_run(timeout_failure)
        assert restart_n == 0 and answer_after.weights_version == 0

    def test_a_request_the_sdk_cancels_in_its_worker_fails_rather_than_waits(self):
        async def scenario():
            workers = Rig.workers(1)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                [cancellation] = await asyncio.wait_for(
                    asyncio.gather(Rig.sample(workers, 0, CANCEL), return_exceptions=True), Rig.WAIT_S
                )
                return cancellation, await Rig.sample(workers, 0), workers.restart_n
            finally:
                await workers.close()

        cancellation, answer_after, restart_n = asyncio.run(scenario())

        assert isinstance(cancellation, SamplingRequestFailed) and cancellation.kind == "CancelledError"
        assert not GroupFailures.ends_run(cancellation) and restart_n == 0 and answer_after.weights_version == 0

    def test_a_refusal_that_ends_the_session_ends_the_run_another_fails_its_request_alone(self):
        async def scenario():
            workers = Rig.workers(1)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                return await asyncio.gather(
                    Rig.sample(workers, 0, REFUSE), Rig.sample(workers, 0, FAIL), return_exceptions=True
                )
            finally:
                await workers.close()

        refusal, failure = asyncio.run(scenario())

        # what the SDK raised, by name, status code and message
        assert isinstance(refusal, SamplingSessionRefused) and GroupFailures.ends_run(refusal)
        assert (refusal.kind, refusal.status_code, refusal.message) == ("FakeServiceError", BAD_REQUEST, REFUSAL)
        assert (
            type(failure) is SamplingRequestFailed
            and not GroupFailures.ends_run(failure)
            and failure.message == FAILURE
        )

    @pytest.mark.parametrize(
        "status_code, message, is_refusal",
        [
            (410, "the session has finished", True),
            (BAD_REQUEST, "This ServiceClient is poisoned.", True),
            (BAD_REQUEST, "a prompt too long", False),
            (500, "an internal error", False),
        ],
    )
    def test_a_refusal_is_told_by_its_status_code_or_its_words(self, status_code, message, is_refusal):
        error = {"kind": "APIStatusError", "status_code": status_code, "message": message}

        assert SamplingSessionRefused.says(error) == is_refusal


class TestWatchdog:
    REQUEST_TIMEOUT_S = 2.0  # past a request's settling: a test acts on a request before the watchdog does

    def test_a_request_cancelled_as_it_times_out_ends_once_and_the_watchdog_goes_on(self):
        async def scenario():
            workers = Rig.workers(1, request_timeout_s=self.REQUEST_TIMEOUT_S)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                cancelled_request = asyncio.create_task(Rig.sample(workers, 0, HANG))
                await asyncio.sleep(Rig.SETTLE_S)  # under way in its worker
                worker = workers._workers[0]
                [request] = worker.requests.values()
                # its trajectory cancelled, its task not yet run, as a watchdog pass finds it past its limit
                request.future.cancel()
                request.sent_at -= self.REQUEST_TIMEOUT_S
                workers._watch(time.monotonic())
                requests_left = dict(worker.requests)
                [cancellation] = await asyncio.gather(cancelled_request, return_exceptions=True)

                # the watchdog's next passes time out a later request
                [timeout_failure] = await asyncio.wait_for(
                    asyncio.gather(Rig.sample(workers, 0, HANG), return_exceptions=True), Rig.WAIT_S
                )
                return requests_left, cancellation, timeout_failure, await Rig.sample(workers, 0), workers.restart_n
            finally:
                await workers.close()

        requests_left, cancellation, timeout_failure, answer_after, restart_n = asyncio.run(scenario())

        assert requests_left == {} and isinstance(cancellation, asyncio.CancelledError)
        assert isinstance(timeout_failure, SamplingRequestTimeout)
        assert restart_n == 0 and answer_after.weights_version == 0

    def test_a_watchdog_pass_that_fails_leaves_the_watchdog_watching(self, monkeypatch):
        passes = []
        watch = SamplingWorkers._watch

        def failing_first(workers, now):
            passes.append(now)
            if len(passes) == 1:
                raise RuntimeError("a watchdog pass failed")
            watch(workers, now)

        monkeypatch.setattr(SamplingWorkers, "_watch", failing_first)

        async def scenario():
            workers = Rig.workers(1, request_timeout_s=self.REQUEST_TIMEOUT_S)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                return await asyncio.wait_for(
                    asyncio.gather(Rig.sample(workers, 0, HANG), return_exceptions=True), Rig.WAIT_S
                )
            finally:
                await workers.close()

        [timeout_failure] = asyncio.run(scenario())

        assert isinstance(timeout_failure, SamplingRequestTimeout) and len(passes) > 1

    def test_a_cancel_whose_pipe_fails_ends_the_worker_which_starts_again(self, monkeypatch):
        def broken_write(data):
            raise BrokenPipeError("the pipe failed")

        async def scenario():
            workers = Rig.workers(1)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                hanging_request = asyncio.create_task(Rig.sample(workers, 0, HANG))
                await asyncio.sleep(Rig.SETTLE_S)  # under way in its worker
                process = workers._workers[0].process
                with monkeypatch.context() as patch:
                    patch.setattr(process.stdin, "write", broken_write)
                    hanging_request.cancel()  # its cancel cannot be sent
                    await asyncio.gather(hanging_request, return_exceptions=True)
                answer_after = await asyncio.wait_for(Rig.sample(workers, 0), Rig.WAIT_S)
                return process.pid, answer_after, workers.restart_n
            finally:
                await workers.close()

        dropped_pid, answer_after, restart_n = asyncio.run(scenario())

        assert restart_n == 1 and Rig.pid_of(answer_after) != dropped_pid and Rig.gone(dropped_pid)


class RecordingWriter:
    """A worker's pipe to the driver that keeps the messages written to it."""

    def __init__(self) -> None:
        self.messages: list[tuple] = []

    def write(self, data: bytes) -> None:
        self.messages.append(pickle.loads(data[PipeMessages.HEADER.size :]))

    async def drain(self) -> None:
        pass

    def is_closing(self) -> bool:
        return False


class TestWorkerProcess:
    LOOP_TURNS = 5  # of the event loop: what is under way in the worker settles within them
    HEARTBEAT_S = 60.0  # no heartbeat within a test
    HOLDER_CLOSE_S = 1.0

    def test_a_request_cancelled_before_it_first_runs_leaves_nothing_in_the_worker_s_tables(self):
        kwargs = {
            "prompt": tinker.ModelInput.from_ints([HANG, 1, 2]),
            "num_samples": 1,
            "sampling_params": tinker.SamplingParams(max_tokens=3),
        }
        # the driver's cancel read right after its request: the request's task is cancelled before it first runs
        messages = [("publish", 0, FakeSampler.handle("session-1", "w0")), ("sample", 1, 0, kwargs), ("cancel", 1)]

        async def scenario():
            reader = asyncio.StreamReader()
            for message in messages:
                reader.feed_data(PipeMessages.frame(message))
            writer = RecordingWriter()
            worker = SamplingWorker(FakeSampler.from_handle, writer, self.HEARTBEAT_S, self.HOLDER_CLOSE_S)
            serving_task = asyncio.create_task(worker.serve(reader))

            for _ in range(self.LOOP_TURNS):
                await asyncio.sleep(0)
            tables = (dict(worker.request_tasks), set(worker.cancelled_requests))
            reader.feed_eof()
            await asyncio.wait_for(serving_task, Rig.WAIT_S)
            return tables, [message[0] for message in writer.messages]

        tables, sent_kinds = asyncio.run(scenario())

        assert tables == ({}, set())
        assert sent_kinds == ["published"]  # no answer to the cancelled request


class TestWorkerEnd:
    HOLDER_CLOSE_S = 1.0  # a worker's limit for its holders' cleanup
    QUICK_CLEANUP_S = 0.3  # within it
    SLOW_CLEANUP_S = 60.0  # far past it

    @pytest.mark.parametrize("cleanup_s, is_waited", [(QUICK_CLEANUP_S, True), (SLOW_CLEANUP_S, False)])
    def test_a_worker_waits_for_its_holders_cleanup_before_it_exits_at_most_its_limit(
        self, tmp_path, monkeypatch, cleanup_s, is_waited
    ):
        monkeypatch.setattr(SamplingWorkers, "HOLDER_CLOSE_S", self.HOLDER_CLOSE_S)

        async def scenario():
            workers = Rig.workers(2)
            await workers.start(FakeSampler.handle("session-1", "w0", close_s=cleanup_s, closed_dir=str(tmp_path)), 0)
            pids = Rig.pids(workers)
            started_at = time.monotonic()
            await workers.close()
            return pids, time.monotonic() - started_at

        pids, closed_s = asyncio.run(scenario())

        # a cleanup within the limit is done before the worker exits; a longer one is given up at the limit
        assert sorted(path.name for path in tmp_path.iterdir()) == (sorted(map(str, pids)) if is_waited else [])
        assert closed_s < SamplingWorkers.HOLDER_CLOSE_S + Rig.PROMPT_S and all(Rig.gone(pid) for pid in pids)


class TestSendBudgetAndMetrics:
    BUDGET_BYTES = 100
    REQUEST_BYTES = 60  # two of them more than the budget
    LARGE_BYTES = 150  # more than the budget alone

    def test_the_send_budget_holds_a_request_until_its_bytes_fit_one_larger_than_it_goes_alone(self):
        async def scenario():
            budget = _SendBudget(self.BUDGET_BYTES)
            await budget.acquire(self.REQUEST_BYTES)
            second_acquire = asyncio.create_task(budget.acquire(self.REQUEST_BYTES))
            await asyncio.sleep(0)
            state_while_full = (second_acquire.done(), budget.held_bytes)
            budget.release(self.REQUEST_BYTES)
            await second_acquire
            budget.release(self.REQUEST_BYTES)
            await budget.acquire(self.LARGE_BYTES)  # with nothing held
            return state_while_full, budget.held_bytes, budget.peak_bytes

        assert asyncio.run(scenario()) == ((False, self.REQUEST_BYTES), self.LARGE_BYTES, self.LARGE_BYTES)

    def test_the_metrics_show_each_worker_s_requests_groups_and_memory(self):
        async def scenario():
            workers = Rig.workers(2)
            await workers.start(FakeSampler.handle("session-1", "w0"), 0)

            try:
                lane = workers.acquire_lane()
                hanging_requests = [asyncio.create_task(Rig.sample(workers, lane, HANG)) for _ in range(2)]
                await asyncio.sleep(SamplingWorkers.LAG_INTERVAL_S + Rig.SETTLE_S)  # past a timing of the loop
                metrics = workers.metrics(resets_peaks=True)
                for task in hanging_requests:
                    task.cancel()
                return metrics
            finally:
                await workers.close()

        metrics = asyncio.run(scenario())

        assert (metrics["ipc/requests"], metrics["ipc/requests_by_worker"]) == (2, {"0": 2, "1": 0})
        assert metrics["ipc/groups_by_worker"] == {"0": 1, "1": 0} and metrics["ipc/worker_restarts"] == 0
        assert metrics["ipc/send_mb"] == 0 and metrics["ipc/send_mb_peak"] > 0
        assert metrics["ipc/loop_lag_s_max"] >= metrics["ipc/loop_lag_s_mean"] >= 0
        assert metrics["process/workers_rss_gb"] > 0


# ---- an async run over the workers ----


@pytest.fixture
def config(tmp_path) -> DictConfig:
    """An async training over three sampling workers: two groups with signal a step, groups of two, four slots."""
    episode_file = tmp_path / "episodes.json"
    episode_file.write_text(
        json.dumps(
            {"env_class": "tinker_rigs.ToyEnv", "data_source": "task", "env": {"task": ["push"], "seed": "0-99"}}
        )
    )
    return OmegaConf.create(
        {
            "run_dir": str(tmp_path / "run"),
            "model": {"name": "a/model", "lora_rank": 16, "max_context": 65536, "checkpoint": None},
            "data": {"train_files": [str(episode_file)], "train_batch_size": 2, "seed": 0, "suite_weights": None},
            "rollout": {
                "n": 2,
                "max_inflight_sessions": 8,
                "sampling_clients": 3,
                "sampling_worker_restarts": Rig.SETTINGS["max_restarts"],
                "sampling_worker_heartbeat_s": Rig.SETTINGS["heartbeat_s"],
                "sampling_worker_stall_s": Rig.SETTINGS["stall_s"],
                "sampling_request_timeout_s": Rig.SETTINGS["request_timeout_s"],
                "sampling_worker_send_mb": Rig.SEND_MB,
                "sampler_weights_ttl_seconds": 3600,
            },
            "algorithm": {
                "filter_groups": True,
                "max_sample_age_s": 12 * 3600,
                "adv_estimator": "grpo",
                "length_penalty_coeff": None,
            },
            "trainer": {
                "logger": ["console", "file"],
                "project_name": "pear",
                "experiment_name": None,
                "total_training_steps": 2,
                "keep_every": 0,
                "keep_early_every": 0,
                "keep_early_until": 0,
                "max_update_interval_s": None,
            },
            "async_rollout": {"max_staleness": 4, "max_waiting_groups": 64},
        }
    )


class WorkerRollout:
    """A rollout whose groups sample every turn through the run's weights, the sampling workers, on their lanes."""

    TURNS = 2  # of a trajectory, a request a turn
    TRAJECTORY_N = 2  # of a group, as a run's rollout.n

    def __init__(self, script: list[int], signal_lane: int | None = None) -> None:
        # an entry is the command of a group's first trajectory's first request; past the script, groups hang
        self.script = script
        # with a signal lane, only its groups have signal, the others none and a slow first turn
        self.signal_lane = signal_lane
        self.episodes: list[tuple] = []
        self.sequences: dict[str, list[list[str]]] = {}  # by group uid, each trajectory's turns' sequence ids
        self.versions: dict[str, list[list[int]]] = {}  # by group uid, the weights' version each turn sampled on
        self.lanes: list[int] = []  # by group index, its lane (its worker)
        self.failures: dict[int, Exception] = {}  # by group index, what the groups that failed raised

    def group_caps(self) -> dict[str, int]:
        return {}  # no family capped

    async def group(self, sampling, env_class, env_args, data_source, step, usage=None):
        index = len(self.episodes)
        self.episodes.append((env_class, env_args, data_source, step))
        weights = SamplingWeights.of(sampling, step)
        lane = weights.acquire_lane()  # the group's: every trajectory of it on one worker
        self.lanes.append(lane)
        command = self.script[index] if index < len(self.script) else HANG
        if self.signal_lane is not None and lane != self.signal_lane and command == ANSWER:
            command = SLOW

        async def trajectory(first_command: int) -> list:
            turns = []
            for turn in range(self.TURNS):
                client = weights.at(lane)
                response = await client.sample(
                    prompt=tinker.ModelInput.from_ints([first_command if turn == 0 else ANSWER, 5]),
                    num_samples=1,
                    sampling_params=tinker.SamplingParams(max_tokens=2),
                )
                turns.append((response.weights_version, response.sequences[0].sequence_id))
            return turns

        try:
            async with asyncio.TaskGroup() as task_group:
                tasks = [
                    task_group.create_task(trajectory(command if i == 0 else ANSWER)) for i in range(self.TRAJECTORY_N)
                ]
        except Exception as failure:  # not a cancellation: the run's end cancels the groups under way
            self.failures[index] = failure
            raise
        finally:
            weights.release_lane(lane)

        successes = WITH_SIGNAL if self.signal_lane is None or lane == self.signal_lane else WITHOUT_SIGNAL
        group = StandIns.group(successes, f"group-{index + 1}", data_source, sampled_at=time.monotonic())
        self.versions[group[0].uid] = [[version for version, _ in task.result()] for task in tasks]
        self.sequences[group[0].uid] = [[sequence for _, sequence in task.result()] for task in tasks]
        return group


class WorkerRun:
    """An async run on recording clients over real sampling workers, its update recording what it trains."""

    def __init__(self, config: DictConfig, monkeypatch, script: list[int], signal_lane: int | None = None) -> None:
        self.service_client = RecordingServiceClient()
        self.rollout = WorkerRollout(script, signal_lane)
        self.trainer = AsyncTrainer(config)
        self.trainer.metrics_logger = MetricsLogger(config, self.trainer.run_dir)  # as _play opens it
        self.updates: list[list] = []  # each update's groups
        self.pids: list[int] = []
        self.close_s = 0.0
        monkeypatch.setattr(ReinforceUpdate, "__init__", lambda update, config: None)
        monkeypatch.setattr(ReinforceUpdate, "apply", lambda update, client, groups, staleness: self.apply(groups))

    def play(self) -> tuple[list[int], float]:
        """Plays the run within RUN_TIMEOUT_S, ends it as the driver does, and returns the pids and the end's time."""

        async def go():
            try:
                await asyncio.wait_for(self.trainer.play(self.service_client, self.rollout), Rig.RUN_TIMEOUT_S)
                if self.trainer._workers is not None:
                    await Rig.acknowledged(self.trainer._workers, self.trainer.step)
            finally:
                self.pids = Rig.pids(self.trainer._workers) if self.trainer._workers is not None else []
                started_at = time.monotonic()
                await self.trainer._close(self.service_client, "success")
                self.close_s = time.monotonic() - started_at

        asyncio.run(go())
        return self.pids, self.close_s

    async def apply(self, groups: list) -> dict:
        self.updates.append(groups)
        return {"update/pg_loss": 0.5}


def test_an_async_run_samples_through_its_workers_every_update_published_to_all(config, monkeypatch):
    # groups 1 and 2 train first; 3 and 4 have a slow first turn, under way as the first update publishes: their next
    # turns sample on the weights they were issued on all the same; the groups after them never end
    run = WorkerRun(config, monkeypatch, [ANSWER, ANSWER, SLOW, SLOW])

    pids, close_s = run.play()

    assert len(pids) == 3 and all(Rig.gone(pid) for pid in pids) and close_s < Rig.WAIT_S
    assert run.service_client.close_statuses == ["success"]

    second_update = sorted(run.updates[1], key=lambda group: group[0].uid)  # the two slow groups end in either order
    assert len(run.updates) == 2 and [group[0].uid for group in second_update] == ["group-3", "group-4"]

    for group in second_update:
        # every turn of both trajectories on the weights the group was issued on, the first update's published
        versions = run.rollout.versions[group[0].uid]
        assert versions == [[0, 0], [0, 0]]
        # each turn sampled on the sampler of the version it reports, on the group's one worker
        for trajectory_versions, turns in zip(versions, run.rollout.sequences[group[0].uid], strict=True):
            names = [sequence.split(":")[1] for sequence in turns]
            assert [name.split("_")[1] for name in names] == [str(v) for v in trajectory_versions]
        assert len({turn.split(":")[2] for turns in run.rollout.sequences[group[0].uid] for turn in turns}) == 1

    # every worker took every version's handle, the second update's (2) the last
    for worker in run.trainer._workers._workers:
        assert {0, 1, 2} <= set(worker.handle_infos)

    # the sequences are of the training's session
    assert {s.split(":")[0] for turns in run.rollout.sequences.values() for t in turns for s in t} == {"session-1"}


def test_stable_reinforce_starts_only_on_workers_sampling_in_the_training_s_session(config, monkeypatch):
    run = WorkerRun(config, monkeypatch, [])
    run.service_client.training_client.session_id = "another-session"  # its samplers' handles name another session

    with pytest.raises(RuntimeError, match="samples in session another-session"):
        run.play()

    assert all(Rig.gone(pid) for pid in Rig.pids(run.trainer._workers)) and run.trainer._workers.is_closing


def test_stable_reinforce_starts_only_on_workers_that_record_stability_info(config, monkeypatch):
    run = WorkerRun(config, monkeypatch, [])
    training_client = run.service_client.training_client
    create_sampler = training_client.create_sampling_client
    # a sampler that records nothing, whatever it is asked
    monkeypatch.setattr(
        training_client, "create_sampling_client", lambda path, record_stability_info: create_sampler(path)
    )

    with pytest.raises(RuntimeError, match="does not record them"):
        run.play()


def test_stable_reinforce_starts_only_on_an_own_sampler_of_the_training_s_session(config, monkeypatch):
    config.rollout.sampling_clients = 1
    run = WorkerRun(config, monkeypatch, [])
    run.service_client.training_client.session_id = "another-session"

    with pytest.raises(RuntimeError, match="the sampler samples in session another-session"):
        run.play()


class TestWorkersInARun:
    def test_a_worker_that_crashes_fails_its_own_groups_alone_and_the_run_goes_on(self, config, monkeypatch, tmp_path):
        config.trainer.total_training_steps = 1
        # groups 1 to 4 on workers 0, 1, 2 and 0: group 1 crashes worker 0 at once, while the others' first turns
        # are slow
        run = WorkerRun(config, monkeypatch, [CRASH, SLOW, SLOW, SLOW] + [ANSWER] * 8)

        pids, _ = run.play()

        assert run.rollout.lanes[:4] == [0, 1, 2, 0]
        # the groups on worker 0 failed, its loss theirs alone; the update trained others
        assert set(run.rollout.failures) == {0, 3}
        for failure in run.rollout.failures.values():
            assert all(isinstance(each, SamplingWorkerLost) for each in failure.exceptions)
        assert not {group[0].uid for group in run.updates[0]} & {"group-1", "group-4"}
        [metrics] = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
        assert metrics["rollout/failed_groups"] == 2 and run.trainer._workers.restart_n == 1
        assert all(Rig.gone(pid) for pid in pids)

    def test_a_worker_stalled_in_a_run_is_lost_and_the_run_goes_on(self, config, monkeypatch):
        config.trainer.total_training_steps = 1
        config.rollout.sampling_clients = 2
        config.rollout.max_inflight_sessions = 4  # two slots
        # only worker 0's groups have signal; its first group holds its event loop: no update until the worker is
        # found stalled, killed and started again
        run = WorkerRun(config, monkeypatch, [BLOCK] + [ANSWER] * 30, signal_lane=0)

        started_at = time.monotonic()
        pids, _ = run.play()

        assert time.monotonic() - started_at < Rig.RUN_TIMEOUT_S and len(run.updates) == 1
        # both its trajectories, on the stalled worker, lost to the watchdog
        losses = run.rollout.failures[0].exceptions
        assert len(losses) == 2 and all(
            isinstance(each, SamplingWorkerLost) and "silent" in str(each) for each in losses
        )
        assert run.trainer._workers.restart_n == 1 and all(Rig.gone(pid) for pid in pids)


class TestSamplingLanes:
    def test_a_group_takes_the_worker_with_the_fewest_groups_and_keeps_it_across_versions(self):
        # not started: its lanes only
        workers = SamplingWorkers(3, **WORKER_SETTINGS)
        weights = SamplingWeights(workers, version=0)
        lanes = [weights.acquire_lane() for _ in range(5)]
        assert lanes == [0, 1, 2, 0, 1]

        # the third group ends: its worker has the fewest groups, and takes the next
        weights.release_lane(lanes[2])
        assert weights.acquire_lane() == 2
        weights.release_lane(lanes[0])
        assert weights.acquire_lane() == 0

        # a group of a newer version keeps its worker, and its turns are of its own version
        newer_weights = SamplingWeights(workers, version=1)
        assert [(newer_weights.at(lane).index, newer_weights.at(lane).version) for lane in lanes[:2]] == [
            (0, 1),
            (1, 1),
        ]
        assert [(weights.at(lane).index, weights.at(lane).version) for lane in lanes[:2]] == [(0, 0), (1, 0)]
