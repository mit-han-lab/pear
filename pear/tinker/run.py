from __future__ import annotations

import asyncio
import faulthandler
import signal
import time
from abc import ABC, abstractmethod
from typing import Any

import ray
import tinker
from omegaconf import DictConfig, OmegaConf
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from pear.tinker.rollout import Rollout
from pear.tinker.sampling_workers import DEFAULT_CLIENT_FACTORY, SamplingWorkers
from pear.utils.logging_utils import get_logger
from pear.utils.system_utils import BYTES_PER_GB, BYTES_PER_MIB, resident_bytes

logger = get_logger(__name__, default_level="INFO")  # the run's EXIT and TERMINATED lines belong to its log


class TinkerRun(ABC):
    """A run whose model Tinker serves and trains, from its composed config, this process its driver on Ray."""

    SESSION_CLOSE_TIMEOUT_S = 60.0  # for the service to close the session
    # a SIGTERM (a preemption or a cancel, a SIGKILL following within the scheduler's grace time) ends the process
    # within TERMINATE_EXIT_S of its arrival, each part of the end (groups, workers, session) given TERMINATE_CLOSE_S
    TERMINATE_EXIT_S = 50.0
    TERMINATE_CLOSE_S = 10.0
    LIMIT_FLOOR_S = 0.1  # a limit already past ends the process at once (faulthandler takes none of 0 or less)
    # the exit status after a SIGTERM: 143 (as a shell reports a TERM) when the quick end finishes, 1 (faulthandler's)
    # when the hard limit cuts it; a requeue depends on neither
    TERMINATED_STATUS = 128 + signal.SIGTERM
    # the sampling workers' client of a handle (module:function): the SDK's; a test's fake in its place
    SAMPLING_CLIENT_FACTORY = DEFAULT_CLIENT_FACTORY

    def __init__(self, config: DictConfig) -> None:
        self.config = config
        self._workers: SamplingWorkers | None = None  # the sampling workers, once the run starts them
        self._sampler: Any = None  # the sampler whose handle the workers sample on, held for the run's life
        self._has_exit_watchdog = False  # whether the run's end is timed: the driver's, not a test's process
        self._is_exiting = False
        self._is_terminating = False  # a SIGTERM came: the run's end is a quick one
        self._play_task: asyncio.Task | None = None  # the run's play, while it plays: what a SIGTERM cancels
        self._terminate_deadline: float | None = None  # monotonic: when a SIGTERM's end must be done

    def run(self) -> None:
        """Joins the Ray cluster, starts the rollout's servers and plays the run to its end."""
        # a crash or an abort, of the run or at its exit, prints every thread's stack to stderr (the run's log)
        faulthandler.enable(all_threads=True)
        self._has_exit_watchdog = True
        signal.signal(signal.SIGTERM, self._on_sigterm)  # not the event loop's: it may be blocked as the signal comes

        # after a SIGTERM, whatever fails in the run's end (its play, its workers, its session, Ray) is logged, and the
        # status is a SIGTERM's; without one, it is raised
        try:
            try:
                OmegaConf.resolve(self.config)
                ray.init(**OmegaConf.to_container(self.config.ray_init))
                asyncio.run(self._play())
            finally:
                self._begin_exit()
                ray.shutdown()
        except BaseException as failure:
            if not self._is_terminating:
                raise
            if not isinstance(failure, asyncio.CancelledError):
                logger.warning("the run's end after a SIGTERM failed: %r", failure)

        if self._is_terminating:
            raise SystemExit(self.TERMINATED_STATUS)

    @abstractmethod
    async def play(self, service_client: tinker.ServiceClient, rollout: Rollout) -> None:
        """Plays the run on the service and the rollout."""

    async def _play(self) -> None:
        """Plays the run on the service and its rollout, then ends the sampling workers and the session."""
        self._play_task = asyncio.current_task()
        self._stop_if_terminating()  # a SIGTERM as the run starts starts nothing more
        model = self.config.model
        renderer_name = model.renderer or model_info.get_recommended_renderer_name(model.name)
        renderer = renderers.get_renderer(renderer_name, get_tokenizer(model.name))
        self._stop_if_terminating()

        service_client = tinker.ServiceClient()
        status = "errored"
        try:
            self._stop_if_terminating()  # the session made, it is closed below
            await self.play(service_client, Rollout(self.config, renderer))
            status = "success"
        except asyncio.CancelledError:
            status = "interrupted"
            raise
        finally:
            self._begin_exit()
            try:
                await self._close(service_client, status)
            finally:
                self._play_task = None

    async def _start_workers(self, handle: str, version: int) -> list[dict[str, Any]]:
        """Starts the run's sampling workers on a sampler's ``handle`` and returns what each reports of its client."""
        rollout = self.config.rollout
        self._workers = SamplingWorkers(
            rollout.sampling_clients,
            max_restarts=rollout.sampling_worker_restarts,
            heartbeat_s=rollout.sampling_worker_heartbeat_s,
            stall_s=rollout.sampling_worker_stall_s,
            request_timeout_s=rollout.sampling_request_timeout_s,
            send_budget_bytes=int(rollout.sampling_worker_send_mb * BYTES_PER_MIB),  # the key counts MiB
            client_factory=self.SAMPLING_CLIENT_FACTORY,
        )

        return await self._workers.start(handle, version)

    async def _close(self, service_client: tinker.ServiceClient, status: str) -> None:
        """Ends the sampling workers, then the session whatever the workers' end."""
        try:
            if self._workers is not None:
                await self._workers.close(
                    self.TERMINATE_CLOSE_S if self._is_terminating else SamplingWorkers.CLOSE_TIMEOUT_S
                )
        finally:
            session_close_s = self.TERMINATE_CLOSE_S if self._is_terminating else self.SESSION_CLOSE_TIMEOUT_S
            try:
                await asyncio.wait_for(service_client.close(status), session_close_s)
            except Exception as failure:  # the run's outcome stands: its checkpoint is written
                logger.warning("the session's close failed: %r", failure)

    def _on_sigterm(self, signum: int, frame: Any) -> None:
        """The SIGTERM handler: the process ends within TERMINATE_EXIT_S, and the event loop ends the run."""
        # run as the signal comes, between two bytecodes of the main thread, its event loop blocked or not
        if self._is_terminating:
            return

        self._is_terminating = True
        self._terminate_deadline = time.monotonic() + self.TERMINATE_EXIT_S
        if self._has_exit_watchdog:
            self._is_exiting = True  # this limit, not the longer one of an ordinary end
            self._limit_exit(self._terminate_deadline)
        play_task = self._play_task
        if play_task is not None and not play_task.get_loop().is_closed():
            play_task.get_loop().call_soon_threadsafe(self._terminate, play_task)

    def _terminate(self, play_task: asyncio.Task) -> None:
        """On a SIGTERM, in the event loop: starts no sampling worker again and cancels the run's play."""
        logger.warning(
            "TERMINATED by a SIGTERM: the run is cancelled; the process ends within %d s", self.TERMINATE_EXIT_S
        )
        if self._workers is not None:
            self._workers.end_restarts()  # the job's signal reaches the workers too: lost now, none starts again
        play_task.cancel()

    def _stop_if_terminating(self) -> None:
        """Raises the cancellation a SIGTERM that came before the run's play could be cancelled asks for."""
        if self._is_terminating:
            raise asyncio.CancelledError

    def _runtime_metrics(self) -> dict[str, Any]:
        """The sampling workers' pipes since the last call and the processes' memory."""
        driver_gb = resident_bytes() / BYTES_PER_GB
        metrics: dict[str, Any] = {"process/rss_gb": driver_gb, "process/rss_total_gb": driver_gb}
        if self._workers is not None:
            metrics.update(self._workers.metrics(resets_peaks=True))
            metrics["process/rss_total_gb"] += metrics["process/workers_rss_gb"]
        return metrics

    def _begin_exit(self) -> None:
        """Gives the driver's process trainer.exit_timeout_s to end, past which its stacks are dumped and it exits."""
        if self._is_exiting or not self._has_exit_watchdog:
            return

        # its groups, its workers, its session, Ray and the interpreter's own exit all count; status 1 past it
        timeout_s = self.config.trainer.exit_timeout_s
        self._is_exiting = True
        logger.info(
            "EXIT the run is ending: the process ends within %d s, or its stacks are dumped and it exits", timeout_s
        )
        self._limit_exit(time.monotonic() + timeout_s)

    def _limit_exit(self, deadline: float) -> None:
        """Ends the process at ``deadline`` (monotonic) at the latest, its stacks dumped."""
        # a SIGTERM's earlier deadline stands: set, then looked at, one handled before the look has its deadline set
        # again here; one handled after sets its own, last
        faulthandler.dump_traceback_later(max(deadline - time.monotonic(), self.LIMIT_FLOOR_S), exit=True)
        terminate_deadline = self._terminate_deadline
        if terminate_deadline is not None and terminate_deadline < deadline:
            remaining_s = max(terminate_deadline - time.monotonic(), self.LIMIT_FLOOR_S)
            faulthandler.dump_traceback_later(remaining_s, exit=True)
