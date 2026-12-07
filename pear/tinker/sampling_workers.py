from __future__ import annotations

import argparse
import asyncio
import faulthandler
import functools
import itertools
import os
import pickle
import pkgutil
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pear.tinker.exceptions import RunEnding, SamplingRequestFailed, SamplingSessionRefused, SamplingWorkerLost
from pear.utils.logging_utils import get_logger
from pear.utils.system_utils import BYTES_PER_GB, BYTES_PER_MB, die_with_parent, resident_bytes

logger = get_logger(__name__, default_level="INFO")

DEFAULT_CLIENT_FACTORY = "tinker:SamplingClient.from_sampler_handle"


@dataclass
class WorkerSequence:
    """A sampled sequence as a worker returns it: what the rollout reads of the SDK's SampledSequence."""

    tokens: list[int]
    logprobs: list[float] | None
    stop_reason: Any
    sequence_id: str | None


@dataclass
class WorkerResponse:
    """A sample request's answer as a worker returns it, with the version of the weights it sampled on."""

    sequences: list[WorkerSequence]
    prompt_cache_hit_tokens: int
    weights_version: int


class PipeMessages:
    """The messages between the driver and a worker over a pipe: each a pickle after its length."""

    HEADER = struct.Struct("!Q")  # a message's length, before its pickle

    @classmethod
    def frame(cls, message: tuple) -> bytes:
        """The bytes of ``message`` on the pipe."""
        payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        return cls.HEADER.pack(len(payload)) + payload

    @classmethod
    async def read(cls, reader: asyncio.StreamReader) -> tuple | None:
        """The next message, None once the other end has closed its side."""
        try:
            header = await reader.readexactly(cls.HEADER.size)
            return pickle.loads(await reader.readexactly(cls.HEADER.unpack(header)[0]))
        except asyncio.IncompleteReadError:
            return None


class _SendBudget:
    """The bytes of a worker's requests on their way into its pipe, at most ``limit`` at once."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.held_bytes = 0
        self.peak_bytes = 0
        self._release_event = asyncio.Event()

    async def acquire(self, size: int) -> None:
        """Waits until ``size`` more bytes fit, or until none are held: a request larger than the limit goes alone."""
        while self.held_bytes and self.held_bytes + size > self.limit:
            self._release_event.clear()
            await self._release_event.wait()

        self.held_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.held_bytes)

    def release(self, size: int) -> None:
        self.held_bytes -= size
        self._release_event.set()


@dataclass
class _Request:
    """A request sent to a worker and not answered yet."""

    future: asyncio.Future
    version: int  # the weights it was sent for: the worker's last handle when it read it
    sent_at: float  # monotonic


@dataclass
class _Worker:
    """One worker process as the driver sees it."""

    index: int
    budget: _SendBudget
    process: asyncio.subprocess.Process | None = None
    has_started: bool = False  # whether its process took its first handle: one that dies before is the spawner's
    reader: asyncio.Task | None = None
    requests: dict[int, _Request] = field(default_factory=dict)
    # set while it takes requests, and when the workers break or close: a request waits on it, then looks again
    takes_requests: asyncio.Event = field(default_factory=asyncio.Event)
    handle_infos: dict[int, dict[str, Any]] = field(default_factory=dict)  # by version, what its process said of it
    # set as its process takes a handle and as it ends: what a wait for a handle looks again on
    handle_event: asyncio.Event = field(default_factory=asyncio.Event)
    restart_task: asyncio.Task | None = None
    last_heard_at: float = 0.0  # monotonic: its last message, an answer or a heartbeat
    drop_reason: str | None = None  # why the driver ended its process, when it did
    group_n: int = 0  # the groups whose lane it is now

    def alive(self) -> bool:
        return self.process is not None and self.process.returncode is None and not self.process.stdin.is_closing()


class SamplingLane:
    """The sampling client a trajectory sees: its group's worker, on its group's weights."""

    def __init__(self, workers: SamplingWorkers, index: int, version: int) -> None:
        self.workers, self.index, self.version = workers, index, version

    async def sample(self, prompt: Any, num_samples: int, sampling_params: Any) -> WorkerResponse:
        kwargs = {"prompt": prompt, "num_samples": num_samples, "sampling_params": sampling_params}
        return await self.workers.request(self.index, kwargs, self.version)


class SamplingWorkers:
    """Worker processes that sample on the training session's samplers, each a lane of the rollout."""

    START_TIMEOUT_S = 120.0  # for a worker to start and take its first handle
    CLOSE_TIMEOUT_S = 60.0  # for a worker to end its requests and its holders' cleanup and exit, terminated past it
    KILL_AFTER_S = 5.0  # a worker that has not ended this long after a terminate is killed
    HOLDER_CLOSE_S = 10.0  # a worker's wait for its SDK holders' cleanup at its end
    LAG_INTERVAL_S = 0.5  # how often the driver's event loop is timed
    REQUEST_OVERHEAD_BYTES = 1024  # a request's pickle beside its frames and tokens: its parameters and framing
    MIN_STALL_HEARTBEATS = 3  # the heartbeats a healthy worker sends within the stall limit, at least
    TOKEN_BYTES = 8  # a prompt token in a request's pickle, at most

    def __init__(
        self,
        worker_n: int,
        max_restarts: int,
        heartbeat_s: float,
        stall_s: float,
        request_timeout_s: float,
        send_budget_bytes: int,
        client_factory: str = DEFAULT_CLIENT_FACTORY,
    ) -> None:
        if not stall_s > self.MIN_STALL_HEARTBEATS * heartbeat_s:
            raise ValueError(
                f"a worker's stall limit ({stall_s} s) must be more than {self.MIN_STALL_HEARTBEATS} heartbeats "
                f"({heartbeat_s} s)"
            )

        self.max_restarts = max_restarts  # in all, over the run
        self.heartbeat_s, self.stall_s, self.request_timeout_s = heartbeat_s, stall_s, request_timeout_s
        self.client_factory = client_factory
        self.restart_n = 0
        self.handles: dict[int, str] = {}  # by version, the handles a request may still be sent for
        self.version = -1  # of the handle published last: a worker started again takes it last
        self.is_closing = False
        self.are_restarts_ended = False  # the run is ending: a worker lost now is not started again
        self.broken_error: SamplingWorkersBroken | None = None
        self._workers = [_Worker(index, _SendBudget(send_budget_bytes)) for index in range(worker_n)]
        self._request_ids = itertools.count()
        self._watchdog_task: asyncio.Task | None = None
        self._lag_task: asyncio.Task | None = None
        self._lag_max_s, self._lag_sum_s, self._lag_n = 0.0, 0.0, 0

    def lane(self, index: int, version: int) -> SamplingLane:
        return SamplingLane(self, index, version)

    def acquire_lane(self) -> int:
        """A new group's lane: the worker with the fewest groups now."""
        worker = min(self._workers, key=lambda each: (each.group_n, each.index))
        worker.group_n += 1
        return worker.index

    def release_lane(self, index: int) -> None:
        self._workers[index].group_n -= 1

    async def start(self, handle: str, version: int) -> list[dict[str, Any]]:
        """Starts every worker on ``handle`` and returns what each said of its client, or SamplingWorkersBroken."""
        self.handles, self.version = {version: handle}, version

        # every spawn settles (started, or failed and its process ended) before any close: none starts a process after
        outcomes = await asyncio.gather(*(self._spawn(worker) for worker in self._workers), return_exceptions=True)
        failures = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
        if not failures:
            self._watchdog_task = asyncio.create_task(self._watchdog())
            self._lag_task = asyncio.create_task(self._time_the_loop())
            return list(outcomes)

        await self.close()
        if all(isinstance(failure, Exception) for failure in failures):
            raise SamplingWorkersBroken(f"the sampling workers did not start: {failures[0]!r}") from failures[0]
        raise next(failure for failure in failures if not isinstance(failure, Exception))

    def publish(self, handle: str, version: int) -> None:
        """Adds ``handle`` as the weights of ``version``, written to every worker before any request for it."""
        self.handles[version], self.version = handle, version  # the earlier versions' stay until retired
        for worker in self._workers:
            if worker.alive():
                worker.process.stdin.write(PipeMessages.frame(("publish", version, handle)))

    def retire(self, oldest: int) -> None:
        """Lets go of the versions before ``oldest`` (never the newest): no request is sent for them any more."""
        self.handles = {version: h for version, h in self.handles.items() if version >= min(oldest, self.version)}
        for worker in self._workers:
            if worker.alive():
                worker.process.stdin.write(PipeMessages.frame(("retire", min(oldest, self.version))))

    def metrics(self, resets_peaks: bool) -> dict[str, Any]:
        """The pipes, the driver's event loop and the workers now, the peaks since the last reset."""
        requests = {str(w.index): len(w.requests) for w in self._workers}
        live_pids = [w.process.pid for w in self._workers if w.process is not None and w.process.returncode is None]
        metrics = {
            "ipc/requests": sum(requests.values()),
            "ipc/requests_by_worker": requests,
            "ipc/groups_by_worker": {str(w.index): w.group_n for w in self._workers},
            "ipc/send_mb": sum(w.budget.held_bytes for w in self._workers) / BYTES_PER_MB,
            "ipc/send_mb_peak": sum(w.budget.peak_bytes for w in self._workers) / BYTES_PER_MB,
            "ipc/loop_lag_s_max": self._lag_max_s,
            "ipc/loop_lag_s_mean": self._lag_sum_s / self._lag_n if self._lag_n else 0.0,
            "ipc/worker_restarts": self.restart_n,
            "process/workers_rss_gb": sum(resident_bytes(pid) for pid in live_pids) / BYTES_PER_GB,
        }

        if resets_peaks:
            self._lag_max_s, self._lag_sum_s, self._lag_n = 0.0, 0.0, 0

            for worker in self._workers:
                worker.budget.peak_bytes = worker.budget.held_bytes
        return metrics

    def end_restarts(self) -> None:
        """Starts no lost worker again from now on, a restart queued or under way stopped, as the run is ending."""
        self.are_restarts_ended = True

        for worker in self._workers:
            if worker.restart_task is not None and not worker.restart_task.done():
                worker.restart_task.cancel()  # a process it started already ends with the workers' close

    async def close(self, timeout_s: float = CLOSE_TIMEOUT_S) -> None:
        """Ends every worker, killed past ``timeout_s``, and fails the requests left: no worker process outlives it."""
        if self.is_closing:
            return

        self.is_closing = True
        tasks = [task for task in (self._watchdog_task, self._lag_task) if task is not None]
        tasks += [worker.restart_task for worker in self._workers if worker.restart_task is not None]
        for worker in self._workers:
            worker.takes_requests.set()  # the requests waiting for a worker look again, and fail
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        await asyncio.gather(*(self._end(worker, timeout_s) for worker in self._workers))

    async def _spawn(self, worker: _Worker) -> dict[str, Any]:
        """Starts the worker's process on every handle not retired and returns what it said of the newest's client."""
        root = str(Path(__file__).resolve().parents[2])  # the tree whose pear the worker imports
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])))
        argv = [sys.executable, "-m", "pear.tinker.sampling_workers", "--client-factory", self.client_factory]
        argv += ["--heartbeat-s", str(self.heartbeat_s), "--holder-close-s", str(self.HOLDER_CLOSE_S)]
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env=env,
            preexec_fn=die_with_parent,  # gone with the driver, even with its own event loop stuck
        )

        worker.process, worker.has_started, worker.drop_reason = process, False, None
        worker.handle_infos = {}  # a new process's: it has taken none yet
        worker.last_heard_at = time.monotonic()
        worker.reader = asyncio.create_task(self._read_loop(worker, process))
        version = self.version
        for each_version, handle in sorted(self.handles.items()):  # the newest last
            process.stdin.write(PipeMessages.frame(("publish", each_version, handle)))

        try:
            await asyncio.wait_for(self._handle_info(worker, process, version), self.START_TIMEOUT_S)
        except BaseException:
            if process.returncode is None:
                process.kill()
            raise

        logger.info("SAMPLING_WORKER %d started: pid %d, version %d", worker.index, process.pid, version)
        worker.has_started = True
        worker.takes_requests.set()
        return worker.handle_infos[version]

    async def _read_loop(self, worker: _Worker, process: asyncio.subprocess.Process) -> None:
        """Hands each of the worker's messages to its waiter, then, once the process has ended, fails what is left."""
        try:
            while (message := await PipeMessages.read(process.stdout)) is not None:
                if worker.process is process:
                    worker.last_heard_at = time.monotonic()
                self._answer(worker, message)
        except Exception as failure:
            self._drop(worker, process, f"an answer that cannot be read: {failure!r}")

        code = await process.wait()
        worker.handle_event.set()  # a wait for its handles ends
        if worker.process is process:
            self._lost(worker, code)

    async def _handle_info(self, worker: _Worker, process: asyncio.subprocess.Process, version: int) -> dict[str, Any]:
        """What a worker's process said of the handle of ``version`` once it took it, or SamplingWorkerLost."""
        while version not in worker.handle_infos:
            if worker.process is not process or process.returncode is not None:
                raise SamplingWorkerLost(f"sampling worker {worker.index} ended before it took version {version}")
            worker.handle_event.clear()
            await worker.handle_event.wait()
        return worker.handle_infos[version]

    @staticmethod
    def _answer(worker: _Worker, message: tuple) -> None:
        """Hands one of the worker's messages to its waiter: a handle's acknowledgment, an answer, its counters."""
        kind = message[0]
        if kind == "published":
            _, version, info = message
            worker.handle_infos[version] = info
            worker.handle_event.set()
        elif kind in ("result", "error"):
            request = worker.requests.pop(message[1], None)
            if request is None or request.future.done():  # cancelled by its trajectory, or timed out, meanwhile
                return
            if kind == "error":
                failure_class = (
                    SamplingSessionRefused if SamplingSessionRefused.says(message[2]) else SamplingRequestFailed
                )
                request.future.set_exception(failure_class(worker.index, message[2]))
            elif message[2].weights_version != request.version:
                request.future.set_exception(
                    RuntimeError(
                        f"sampling worker {worker.index} sampled on version {message[2].weights_version}, the "
                        f"request was sent for {request.version}"
                    )
                )
            else:
                request.future.set_result(message[2])

    async def request(self, index: int, kwargs: dict[str, Any], version: int) -> WorkerResponse:
        """Sends worker ``index`` a request for the weights of ``version`` and returns its answer."""
        worker = self._workers[index]
        size = self.REQUEST_OVERHEAD_BYTES

        for chunk in kwargs["prompt"].chunks:  # a frame's bytes, else its tokens
            data = getattr(chunk, "data", None)
            size += len(data) if isinstance(data, bytes) else self.TOKEN_BYTES * chunk.length

        # the budget is taken before the pickle: at most its bytes are on their way into the pipe
        await worker.budget.acquire(size)

        try:
            process = await self._ready(worker)
            request = next(self._request_ids)
            if version not in self.handles:
                raise SamplingRequestFailed(
                    index, {"kind": "RetiredVersion", "status_code": None, "message": f"version {version} is retired"}
                )
            future = asyncio.get_running_loop().create_future()
            worker.requests[request] = _Request(future, version, time.monotonic())

            try:
                # written at once, after every handle published so far: the worker samples it on this version
                process.stdin.write(PipeMessages.frame(("sample", request, version, kwargs)))
                await process.stdin.drain()
            except (ConnectionError, OSError) as failure:  # its pipe failed: the worker is lost, and starts again
                worker.requests.pop(request, None)
                self._drop(worker, process, f"its pipe failed: {failure!r}")
                raise SamplingWorkerLost(
                    f"sampling worker {index}: the request could not be sent: {failure!r}"
                ) from None
            except asyncio.CancelledError:
                self._cancel(worker, process, request)
                raise
        finally:
            worker.budget.release(size)

        try:
            return await future
        except asyncio.CancelledError:  # its trajectory was cancelled: so is the request
            self._cancel(worker, process, request)
            raise

    async def _ready(self, worker: _Worker) -> asyncio.subprocess.Process:
        """The worker's process once it takes requests; raises when the workers are broken or closing."""
        while True:
            if self.broken_error is not None:  # every lane's: the run ends
                raise self.broken_error
            if self.is_closing:
                raise SamplingWorkersClosed("the sampling workers are closing")
            if not worker.takes_requests.is_set():
                await worker.takes_requests.wait()
                continue
            if worker.alive():
                return worker.process

            # it was taking requests, but its process or its pipe is gone: ended for sure, its reader starts it again
            self._drop(worker, worker.process, "its pipe closed")
            worker.takes_requests.clear()

    def _cancel(self, worker: _Worker, process: asyncio.subprocess.Process, request: int) -> None:
        """Takes a request off its worker's and asks the worker to cancel it, which answers nothing."""
        if worker.requests.pop(request, None) is None or process.returncode is not None or process.stdin.is_closing():
            return

        try:
            process.stdin.write(PipeMessages.frame(("cancel", request)))
        except (ConnectionError, OSError, RuntimeError) as failure:  # its pipe failed: the worker is lost
            self._drop(worker, process, f"its pipe failed: {failure!r}")

    def _drop(self, worker: _Worker, process: asyncio.subprocess.Process | None, reason: str) -> None:
        """Kills a worker process the driver can no longer use: its reader then fails its requests and restarts it."""
        if process is None or worker.process is not process:
            return

        worker.takes_requests.clear()
        if process.returncode is None:
            worker.drop_reason = reason
            logger.warning("SAMPLING_WORKER %d (pid %d) ended: %s", worker.index, process.pid, reason)
            process.kill()

    def _lost(self, worker: _Worker, code: int) -> None:
        """Fails the requests of a worker whose process ended and starts it again, while restarts are left."""
        if self.is_closing:
            return

        worker.takes_requests.clear()
        loss = SamplingWorkerLost(
            f"sampling worker {worker.index} (pid {worker.process.pid}) lost: {worker.drop_reason or f'exit {code}'}"
        )
        logger.warning("SAMPLING_WORKER_LOST %s: %d requests failed", loss, len(worker.requests))
        self._fail(worker, loss)

        if not worker.has_started or self.are_restarts_ended:  # its spawner fails (start or restart), or the run ends
            return
        if self.restart_n >= self.max_restarts:
            self._break(SamplingWorkersBroken(f"{loss}, after {self.restart_n} restarts of the sampling workers"))
            return
        self.restart_n += 1
        worker.restart_task = asyncio.create_task(self._restart(worker))

    async def _restart(self, worker: _Worker) -> None:
        try:
            await self._spawn(worker)
        except Exception as failure:
            self._break(SamplingWorkersBroken(f"sampling worker {worker.index} did not start again: {failure!r}"))

    async def _watchdog(self) -> None:
        """Every heartbeat, drops the workers stalled with requests and fails the requests past their time limit."""
        while not self.is_closing:
            await asyncio.sleep(self.heartbeat_s)

            try:
                self._watch(time.monotonic())
            except Exception as failure:  # a watchdog that stopped would leave every worker unwatched
                logger.warning("SAMPLING_WORKERS a watchdog pass failed: %r", failure)

    def _watch(self, now: float) -> None:
        """One pass of the watchdog at ``now`` (monotonic)."""
        for worker in self._workers:
            process = worker.process
            if not worker.has_started or process is None or process.returncode is not None:
                continue
            silence_s = now - worker.last_heard_at
            if worker.requests and silence_s > self.stall_s:
                self._drop(worker, process, f"silent {silence_s:.0f} s with {len(worker.requests)} requests")
                continue

            for request_id, request in list(worker.requests.items()):
                if now - request.sent_at <= self.request_timeout_s:
                    continue
                self._cancel(worker, process, request_id)
                # one its trajectory cancelled meanwhile, its task not yet run, ends as that cancellation
                if not request.future.done():
                    request.future.set_exception(
                        SamplingRequestTimeout(
                            f"sampling worker {worker.index}: no answer in {self.request_timeout_s} s"
                        )
                    )

    async def _time_the_loop(self) -> None:
        """Times the driver's event loop: how late a short sleep wakes is how long something held the loop."""
        while True:
            sleep_start = time.monotonic()
            await asyncio.sleep(self.LAG_INTERVAL_S)

            lag_s = max(0.0, time.monotonic() - sleep_start - self.LAG_INTERVAL_S)
            self._lag_max_s = max(self._lag_max_s, lag_s)
            self._lag_sum_s += lag_s
            self._lag_n += 1

    async def _end(self, worker: _Worker, timeout_s: float) -> None:
        """Asks a worker to end, terminates and then kills it past ``timeout_s``, and fails its requests left."""
        process = worker.process
        if process is not None and process.returncode is None:
            try:
                if not process.stdin.is_closing():
                    process.stdin.write(PipeMessages.frame(("close",)))
                    process.stdin.close()
                await asyncio.wait_for(process.wait(), timeout_s)
            except (TimeoutError, ConnectionError, OSError):
                logger.warning(
                    "SAMPLING_WORKER %d (pid %d) did not exit in %.0f s", worker.index, process.pid, timeout_s
                )
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), self.KILL_AFTER_S)
                except TimeoutError:
                    process.kill()
                    await process.wait()

        if worker.reader is not None:
            await asyncio.gather(worker.reader, return_exceptions=True)
        self._fail(worker, SamplingWorkersClosed("the sampling workers closed"))

    def _break(self, failure: SamplingWorkersBroken) -> None:
        """Marks the workers broken: every request from now on, waiting ones included, raises ``failure``."""
        self.broken_error = failure

        for worker in self._workers:
            worker.takes_requests.set()

    @staticmethod
    def _fail(worker: _Worker, failure: Exception) -> None:
        requests, worker.requests = worker.requests, {}

        for request in requests.values():
            if not request.future.done():
                request.future.set_exception(failure)


class SamplingWorker:
    """A worker process: a sampling client of each handle not retired, a task per request, and a heartbeat."""

    CANCEL_WAIT_S = 5.0  # at its end, for its requests to end once cancelled

    def __init__(self, factory: Any, writer: asyncio.StreamWriter, heartbeat_s: float, holder_close_s: float) -> None:
        self.factory = factory
        self.writer = writer
        self.heartbeat_s, self.holder_close_s = heartbeat_s, holder_close_s
        self.clients: dict[int, Any] = {}  # by version, of every handle the driver has not retired
        self.request_tasks: dict[int, asyncio.Task] = {}
        self.cancelled_requests: set[int] = set()  # the driver's cancellations, which it wants no answer for
        self.is_ending = False
        self.holders: dict[int, Any] = {}  # the SDK holders of its clients, closed at its end

    @classmethod
    def main(cls) -> None:
        """A worker process's entry point: its arguments, then its pipes served until the driver closes them."""
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument("--client-factory", required=True)
        parser.add_argument("--heartbeat-s", type=float, required=True)
        parser.add_argument("--holder-close-s", type=float, required=True)
        args = parser.parse_args()
        faulthandler.enable(all_threads=True)  # a crash or an abort prints every thread's stack to stderr

        asyncio.run(cls.serve_pipes(args))

        # its holders' cleanup is done or given up on; the SDK's threads are not waited for: the session is the driver's
        sys.stderr.flush()
        os._exit(0)

    @classmethod
    async def serve_pipes(cls, args: argparse.Namespace) -> None:
        """Serves the driver over stdin and a duplicate of stdout, whatever else prints to stdout going to stderr."""
        loop = asyncio.get_running_loop()
        protocol_fd = os.dup(1)
        os.dup2(2, 1)
        reader = asyncio.StreamReader()
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer)
        transport, protocol = await loop.connect_write_pipe(
            asyncio.streams.FlowControlMixin, os.fdopen(protocol_fd, "wb", buffering=0)
        )
        writer = asyncio.StreamWriter(transport, protocol, None, loop)

        worker = cls(pkgutil.resolve_name(args.client_factory), writer, args.heartbeat_s, args.holder_close_s)
        await worker.serve(reader)

    async def serve(self, reader: asyncio.StreamReader) -> None:
        """Takes the driver's messages in order until it closes, then ends."""
        heartbeat = asyncio.create_task(self._beat())

        try:
            while (message := await PipeMessages.read(reader)) is not None:
                kind = message[0]
                if kind == "publish":
                    _, version, handle = message
                    client = self.clients[version] = self.factory(handle)  # before any request read after it
                    holder = getattr(client, "holder", None)
                    if holder is not None:
                        self.holders[id(holder)] = holder
                    self._send(("published", version, self._describe(client)))
                elif kind == "retire":
                    self.clients = {
                        version: client for version, client in self.clients.items() if version >= message[1]
                    }
                elif kind == "sample":
                    _, request, version, kwargs = message
                    task = asyncio.create_task(self._sample(request, self.clients.get(version), version, kwargs))
                    # a task cancelled before it first runs never reaches its own cleanup
                    task.add_done_callback(functools.partial(self._forget, request))
                    self.request_tasks[request] = task
                elif kind == "cancel" and message[1] in self.request_tasks:
                    self.cancelled_requests.add(message[1])
                    self.request_tasks[message[1]].cancel()
                elif kind == "close":
                    break
                await self.writer.drain()
        finally:
            heartbeat.cancel()

        await self.end()

    async def end(self) -> None:
        """Cancels its requests, then closes its clients' holders, waiting for their cleanup at most holder_close_s."""
        self.is_ending = True
        tasks = list(self.request_tasks.values())

        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=self.CANCEL_WAIT_S)

        for holder in self.holders.values():
            try:
                # the SDK's close only schedules the cleanup on the holder's own loop: its aclose there is awaited
                await asyncio.wait_for(holder.run_coroutine_threadsafe(holder.aclose()), self.holder_close_s)
            except Exception as failure:
                print(f"sampling worker: a holder's cleanup did not finish: {failure!r}", file=sys.stderr, flush=True)

        try:
            await self.writer.drain()
        except (ConnectionError, OSError):
            pass

    async def _beat(self) -> None:
        """Tells the driver it lives every heartbeat_s, answers due or not: a worker whose loop is stuck stops."""
        while True:
            await asyncio.sleep(self.heartbeat_s)
            self._send(("alive",))

    async def _sample(self, request: int, client: Any, version: int, kwargs: dict[str, Any]) -> None:
        """Samples one request on ``client`` and sends its answer, or its failure, to the driver."""
        try:
            if client is None:  # a request for a version the driver retired: none is sent so
                raise RuntimeError(f"no client of version {version}: it was retired")
            response = await client.sample(**kwargs)
            answer = WorkerResponse(
                sequences=[self._sequence(sequence) for sequence in response.sequences],
                prompt_cache_hit_tokens=getattr(response, "prompt_cache_hit_tokens", 0) or 0,
                weights_version=version,
            )
            self._send(("result", request, answer))
        except asyncio.CancelledError:
            # the driver's cancellation, or the worker's end, wants no answer; any other (the SDK's own) is a failure
            # the driver must hear of, or its request waits for ever
            if request not in self.cancelled_requests and not self.is_ending:
                self._send(("error", request, {"kind": "CancelledError", "status_code": None, "message": "cancelled"}))
        except Exception as failure:
            error = {"kind": type(failure).__name__, "status_code": getattr(failure, "status_code", None)}
            self._send(("error", request, {**error, "message": str(failure)}))

    def _forget(self, request: int, task: asyncio.Task) -> None:
        """Takes an ended request off the worker's tables."""
        self.request_tasks.pop(request, None)
        self.cancelled_requests.discard(request)

    def _send(self, message: tuple) -> None:
        if not self.writer.is_closing():
            self.writer.write(PipeMessages.frame(message))

    @staticmethod
    def _sequence(sequence: Any) -> WorkerSequence:
        logprobs = getattr(sequence, "logprobs", None)
        return WorkerSequence(
            tokens=list(sequence.tokens),
            logprobs=None if logprobs is None else list(logprobs),
            stop_reason=sequence.stop_reason,
            sequence_id=getattr(sequence, "sequence_id", None),
        )

    @staticmethod
    def _describe(client: Any) -> dict[str, Any]:
        """What the driver checks of a worker's client: its process, its session, whether it records stability info."""
        return {
            "pid": os.getpid(),
            "session_id": client.holder.get_session_id(),
            "record_stability_info": bool(client._record_stability_info),  # the SDK has no public reader of it
        }


class SamplingWorkersBroken(RunEnding):
    """The sampling workers cannot sample: one never started, or they were lost more times than allowed."""


class SamplingWorkersClosed(RuntimeError):
    """A request to sampling workers that are closing or closed."""


class SamplingRequestTimeout(RuntimeError):
    """A request its worker did not answer within the request time limit."""


if __name__ == "__main__":
    # run as the module the driver imports, not as __main__: the answers it pickles are of that module's classes
    from pear.tinker.sampling_workers import SamplingWorker

    SamplingWorker.main()
