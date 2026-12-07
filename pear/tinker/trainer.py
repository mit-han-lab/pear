from __future__ import annotations

import asyncio
import json
import resource
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import tinker
from omegaconf import DictConfig, OmegaConf

from pear.monitor.driver_log import DriverLog
from pear.tinker.exceptions import RunEnding
from pear.tinker.metrics_logger import MetricsLogger
from pear.tinker.rollout import TokenUsage, TrajectoryRecord
from pear.tinker.run import TinkerRun
from pear.tinker.sampling_workers import SamplingWorkers
from pear.tinker.schedule import EpisodeSchedule
from pear.utils.file_utils import append_line, write_text_durably
from pear.utils.logging_utils import get_logger
from pear.utils.system_utils import BYTES_PER_GB

logger = get_logger(__name__, default_level="INFO")  # a run's steps belong to its log


class Trainer(TinkerRun):
    """RL on Tinker, what a trainer's steps rest on: the training client, the checkpoints and the metrics."""

    CHECKPOINT_DIR_NAME = "ckpt"  # under the run directory
    STATE_FILE_NAME = "state.json"  # where the run is: its step, its schedule and the checkpoint to resume from
    KEPT_FILE_NAME = "kept.jsonl"  # the checkpoints the run keeps, a line each
    KEPT_NAME_PREFIX = "keep_step_"  # a checkpoint that stays: keep_step_<step>, a name apart from the rolling pair's
    METRICS_FILE_NAME = DriverLog.RUN_METRICS_NAME  # a line per step, under the run directory
    RUSAGE_BYTES_PER_UNIT = 1024  # getrusage's ru_maxrss counts KiB on Linux
    # two checkpoints written in turn: the one before the latest is whole while the latest is being written
    ROLLING_CHECKPOINT_N = 2

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)
        self.run_dir = Path(config.run_dir)
        self.checkpoint_dir = self.run_dir / self.CHECKPOINT_DIR_NAME
        self.step = 0  # the updates taken
        suite_weights = OmegaConf.to_container(config.data.suite_weights) if config.data.suite_weights else None
        self.schedule = EpisodeSchedule(list(config.data.train_files), config.data.seed, suite_weights)
        self.session_id: str | None = None  # the training's session, this process's
        self.checkpoint_session_id: str | None = None  # a resumed run's: the session its checkpoint was written in
        self.rest_client: Any = None  # the service's checkpoint listing: the sizes of the checkpoints that stay
        self.kept_metrics: dict[str, float] = {}  # the step's checkpoint that stays, for its metrics
        self.metrics_logger: MetricsLogger | None = (
            None  # trainer.logger's backends of a step's metrics, while it plays
        )
        # the loss reads the sampled sequences' records on the service: no group older than this is trained on
        self.max_sample_age_s = config.algorithm.max_sample_age_s
        if self.max_sample_age_s is not None and not self.max_sample_age_s > 0:
            raise ValueError(f"algorithm.max_sample_age_s={self.max_sample_age_s}: seconds, more than 0")

        # past this without an update the run ends rather than sample on: longer than the age limit, so that a batch can
        # fill within it at least once
        self.max_update_interval_s = config.trainer.max_update_interval_s
        if self.max_update_interval_s is not None and not self.max_update_interval_s > (self.max_sample_age_s or 0):
            raise ValueError(
                f"trainer.max_update_interval_s={self.max_update_interval_s}: seconds, more than 0 and than "
                f"algorithm.max_sample_age_s={self.max_sample_age_s}"
            )

    async def _training_client(self, service_client: tinker.ServiceClient) -> tinker.TrainingClient:
        """Returns the run's training client: its last checkpoint's, the config's weights' or a new adapter's."""
        model = self.config.model
        state_file = self.checkpoint_dir / self.STATE_FILE_NAME
        self.session_id = service_client.holder.get_session_id()
        self.rest_client = service_client.create_rest_client()

        if state_file.exists():
            state = json.loads(state_file.read_text())
            self.step = state["step"]
            self.schedule.restore(state["schedule"])
            # a run resumes in a session of its own: what the checkpoint's session sampled is not this one's
            self.checkpoint_session_id = state["session_id"]
            self._restore(state)
            logger.info(
                "resuming from step %d in session %s (the checkpoint's: %s): %s",
                self.step,
                self.session_id,
                self.checkpoint_session_id,
                state["path"],
            )
            training_client = await service_client.create_training_client_from_state_with_optimizer(state["path"])
            await self._complete_kept(training_client, state)
            return training_client
        if model.checkpoint is not None:
            # the config's model, not the checkpoint's: a stage may train the weights on a model of a longer context
            return await service_client.create_training_client_from_state(model.checkpoint, base_model=model.name)

        return await service_client.create_lora_training_client(base_model=model.name, rank=model.lora_rank)

    async def _sampling_client(self, training_client: tinker.TrainingClient) -> tinker.SamplingClient | SamplingWorkers:
        """The step's weights to sample in the training's own session: its own sampler, or published to its workers."""
        # the loss reads the sampled sequences' records (stable_reinforce): every sampler records them, which the
        # first weights check in the training's session
        rollout = self.config.rollout
        if rollout.sampling_clients <= 1:
            sampler = await training_client.save_weights_and_get_sampling_client(record_stability_info=True)
            # the SDK has no public reader of the flag
            self._check_sampler(sampler.holder.get_session_id(), sampler._record_stability_info, "the sampler")
            return sampler

        # a step sampled again after a restart saves its weights anew: the name must not exist yet
        name = f"rollout_{self.step}_{int(time.time())}"
        sampler_weights = await training_client.save_weights_for_sampler(
            name, ttl_seconds=rollout.sampler_weights_ttl_seconds
        )
        self._sampler = await training_client.create_sampling_client(sampler_weights.path, record_stability_info=True)
        handle = self._sampler.get_sampler_handle()
        if self._workers is not None:
            self._workers.publish(handle, self.step)
            return self._workers

        for info in await self._start_workers(handle, self.step):
            self._check_sampler(info["session_id"], info["record_stability_info"], f"sampling worker {info['pid']}")
        return self._workers

    def _check_sampler(self, session_id: str | None, record_stability_info: bool, sampler_name: str) -> None:
        """Raises unless ``sampler_name`` records stability info in the training's session: what stable_reinforce reads."""
        if not record_stability_info:
            raise RuntimeError(
                f"stable_reinforce reads each sampled sequence's record on the service: {sampler_name} does "
                "not record them (record_stability_info)"
            )
        if session_id != self.session_id:
            raise RuntimeError(
                f"stable_reinforce reads each sampled sequence's record in the training's session "
                f"{self.session_id}: {sampler_name} samples in session {session_id}, whose sequences the training cannot "
                "read (a training request naming one ends the session)"
            )

    def _deadline(self, last_update_time: float) -> float | None:
        """When, without an update since ``last_update_time`` (monotonic), the run ends with NoProgress; None: never."""
        return None if self.max_update_interval_s is None else last_update_time + self.max_update_interval_s

    async def _within(self, awaitable: Awaitable[Any], deadline: float | None, description: Callable[[], str]) -> Any:
        """Awaits ``awaitable`` until ``deadline``, past which the run ends with NoProgress."""
        try:
            async with asyncio.timeout_at(deadline) as scope:
                return await awaitable
        except TimeoutError:
            if not scope.expired():  # the awaitable's own
                raise
            raise NoProgress(
                f"no update in trainer.max_update_interval_s={self.max_update_interval_s:.0f} s: {description()}"
            ) from None

    def _state(self) -> dict[str, Any]:
        """What a trainer keeps of its own in a checkpoint's state, beside the step and the schedule."""
        return {}

    def _restore(self, state: dict[str, Any]) -> None:
        """Takes back what ``_state`` kept."""

    async def _save(self, training_client: tinker.TrainingClient) -> None:
        """Checkpoints the run after a step: a rolling checkpoint, and at the steps the config names one that stays."""
        rolling_name = f"rolling_{self.step % self.ROLLING_CHECKPOINT_N}"
        saved = await training_client.save_state(rolling_name, overwrite=True)
        state = {
            "step": self.step,
            "schedule": self.schedule.state(),
            "path": saved.path,
            "session_id": self.session_id,
            **self._state(),
        }
        write_text_durably(self.checkpoint_dir / self.STATE_FILE_NAME, json.dumps(state))

        if self._keeps_step():
            await self._keep(training_client, f"{self.KEPT_NAME_PREFIX}{self.step}", state)

    def _keeps_step(self) -> bool:
        """Whether the run keeps a checkpoint of its step."""
        # every trainer.keep_early_every steps up to trainer.keep_early_until, every trainer.keep_every after it
        trainer = self.config.trainer
        every = trainer.keep_early_every if self.step <= trainer.keep_early_until else trainer.keep_every
        return bool(every) and self.step % every == 0

    async def _keep(self, training_client: tinker.TrainingClient, name: str, state: dict[str, Any]) -> None:
        """Saves the step's checkpoint that stays and its sampler weights under ``name``, and lists them."""
        kept = await training_client.save_state(name)
        sampler = await training_client.save_weights_for_sampler(name)
        sizes = await self._checkpoint_bytes([kept.path, sampler.path])
        record = {
            "step": self.step,
            # the checkpoint the step's weights were saved from: which branch of the run this one stays for
            "from_path": state["path"],
            "state_path": kept.path,
            "sampler_path": sampler.path,
            "state_bytes": sizes.get(kept.path),
            "sampler_bytes": sizes.get(sampler.path),
            # ckpt/state.json for a run to go back to this checkpoint
            "state": {**state, "path": kept.path, "session_id": self.session_id},
        }
        records = self._kept_records() + [record]

        # the whole list written anew and replaced at once: a kill leaves the old list or the new one
        lines = "".join(json.dumps(record) + "\n" for record in records)
        write_text_durably(self.checkpoint_dir / self.KEPT_FILE_NAME, lines)
        logger.info(
            "KEPT step %d: %s (%s bytes), %s (%s bytes)",
            self.step,
            kept.path,
            record["state_bytes"],
            sampler.path,
            record["sampler_bytes"],
        )
        self.kept_metrics = {
            f"ckpt/keep_{kind}_gb": size / BYTES_PER_GB
            for kind, size in (("state", record["state_bytes"]), ("sampler", record["sampler_bytes"]))
            if size is not None
        }

    async def _checkpoint_bytes(self, paths: list[str]) -> dict[str, int]:
        """The service's sizes of checkpoints of one training run, by path, the unknown ones left out."""
        sizes: dict[str, int] = {}
        try:
            run_id = paths[0].removeprefix("tinker://").split("/", 1)[0]
            listed = await self.rest_client.list_checkpoints_async(run_id)
            sizes = {checkpoint.tinker_path: checkpoint.size_bytes for checkpoint in listed.checkpoints}
        except Exception as failure:  # a size is a record's, never the run's end
            logger.warning("KEPT_SIZE_UNKNOWN %s: %r", paths, failure)
        missing = [path for path in paths if sizes.get(path) is None]
        if missing:
            logger.warning("KEPT_SIZE_UNKNOWN %s: not in the run's checkpoint list", missing)

        return {path: size for path, size in sizes.items() if size is not None}

    def _kept_records(self) -> list[dict[str, Any]]:
        """The run's list of checkpoints that stay: written whole each time, so every line is a record."""
        kept_file = self.checkpoint_dir / self.KEPT_FILE_NAME
        lines = kept_file.read_text().splitlines() if kept_file.exists() else []

        return [json.loads(line) for line in lines]

    async def _complete_kept(self, training_client: tinker.TrainingClient, state: dict[str, Any]) -> None:
        """Saves the checkpoint that stays of the step a run resumes from, when the run ended before it."""
        # cut short: the run ended between its step's state and the keep; a record counts only of this step and this
        # branch, kept from the checkpoint resumed or that one itself
        pointer = state["path"]
        if not self._keeps_step() or any(
            record["step"] == self.step and pointer in (record["from_path"], record["state_path"])
            for record in self._kept_records()
        ):
            return

        name = f"{self.KEPT_NAME_PREFIX}{self.step}_resumed_{int(time.time())}"
        logger.warning("KEPT_COMPLETED step %d's checkpoint that stays was cut short: saved as %s", self.step, name)
        await self._keep(training_client, name, state)

    def _record(self, metrics: dict[str, Any]) -> None:
        """Appends a step's metrics to the run's metrics file and sends them to trainer.logger's backends."""
        metrics["step"] = self.step
        metrics.update(self.kept_metrics)
        self.kept_metrics = {}
        # the driver's peak resident memory so far, which neither the simulators' processes nor the sampling workers
        # count in
        max_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * self.RUSAGE_BYTES_PER_UNIT
        metrics["process/max_rss_gb"] = max_rss_bytes / BYTES_PER_GB
        append_line(self.run_dir / self.METRICS_FILE_NAME, json.dumps(metrics))
        self.metrics_logger.log(metrics, self.step)

    async def _play(self) -> None:
        """Plays the run as every run on Tinker, its metrics' backends opened first and closed however it ends."""
        # opened once the run's SIGTERM handler and exit limit are in place, so that every end closes them
        self.metrics_logger = MetricsLogger(self.config, self.run_dir)
        exit_code = 1  # wandb marks a run that did not succeed failed
        try:
            await super()._play()
            exit_code = 0
        finally:
            self.metrics_logger.close(exit_code)

    @staticmethod
    def _rollout_metrics(
        judged_groups: list[list[TrajectoryRecord]], kept_uids: set[str], failed_group_n: int
    ) -> dict[str, Any]:
        """A rollout's metrics from its judged groups' records, ``kept_uids`` the ones with signal."""
        trajectories = [trajectory for group in judged_groups for trajectory in group]
        trajectory_n = max(len(trajectories), 1)  # a step may train groups judged before the last update
        usage, discarded_usage = TokenUsage(), TokenUsage()
        for trajectory in trajectories:
            (usage if trajectory.uid in kept_uids else discarded_usage).add(trajectory.usage)

        # each task's groups, its groups with signal and the share of its trajectories that succeeded: the run's
        # progress task by task
        by_task: dict[str, dict[str, float]] = defaultdict(lambda: {"groups": 0, "kept": 0, "successes": 0, "n": 0})
        for group in judged_groups:
            task = by_task[group[0].task]
            task["groups"] += 1
            task["kept"] += group[0].uid in kept_uids
            task["successes"] += sum(trajectory.success for trajectory in group)
            task["n"] += len(group)

        return {
            # of the groups judged: with signal (an async update trains the first ones to finish, not these)
            "rollout/kept_groups": sum(group[0].uid in kept_uids for group in judged_groups),
            "rollout/judged_groups": len(judged_groups),
            "rollout/failed_groups": failed_group_n,
            # over every judged group, the ones the filter drops included
            "rollout/success": sum(trajectory.success for trajectory in trajectories) / trajectory_n,
            "rollout/end_reason": dict(Counter(trajectory.end_reason.value for trajectory in trajectories)),
            "rollout/response_tokens_mean": sum(t.response_token_n for t in trajectories) / trajectory_n,
            "rollout/turns_mean": sum(t.turn_n for t in trajectories) / trajectory_n,
            "rollout/by_task": {
                name: {"groups": task["groups"], "kept": task["kept"], "success": task["successes"] / task["n"]}
                for name, task in sorted(by_task.items())
            },
            "tokens/sampled": usage.sampled,
            "tokens/prefill": usage.prefill,
            "tokens/cached_prefill": usage.cached_prefill,
            # of the groups without signal: sampled and paid for, trained on by no step
            "tokens/discarded_sampled": discarded_usage.sampled,
            "tokens/discarded_prefill": discarded_usage.prefill,
            "tokens/discarded_cached_prefill": discarded_usage.cached_prefill,
        }

    @staticmethod
    def _expired_metrics(group_n: int, usage: TokenUsage) -> dict[str, Any]:
        """The groups with signal dropped as too old to train on (algorithm.max_sample_age_s), and their tokens."""
        return {
            "rollout/expired_groups": group_n,
            **{f"tokens/expired_{kind}": getattr(usage, kind) for kind in ("sampled", "prefill", "cached_prefill")},
        }


class NoProgress(RunEnding):
    """No update within trainer.max_update_interval_s: the groups with signal come too slowly, or not at all."""
