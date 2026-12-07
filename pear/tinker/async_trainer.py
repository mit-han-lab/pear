from __future__ import annotations

import asyncio
import json
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

import tinker
from omegaconf import DictConfig

from pear.monitor.driver_log import DriverLog
from pear.tinker.exceptions import GroupFailures
from pear.tinker.rollout import (
    Rollout,
    SampledTrajectory,
    SamplingWeights,
    TokenUsage,
    TrajectoryRecord,
)
from pear.tinker.sampling_workers import SamplingWorkers
from pear.tinker.schedule import EpisodeSchedule, ScheduledEpisode
from pear.tinker.trainer import Trainer
from pear.tinker.update import GroupAdvantage, GroupsExpired, ReinforceUpdate
from pear.utils.logging_utils import get_logger

logger = get_logger(__name__, default_level="INFO")


@dataclass
class _Slot:
    """A group under way: its episode, its issue version, the weights it samples on and the tokens billed so far."""

    episode: ScheduledEpisode
    version: int
    weights: SamplingWeights
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass
class SinceUpdate:
    """What the buffer saw since the last update: its groups judged, failed, and lost to staleness or age."""

    judged_groups: list[list[TrajectoryRecord]] = field(default_factory=list)
    kept_uids: set[str] = field(default_factory=set)
    failed_n: int = 0
    restarted_n: int = 0  # under way past the staleness limit: started over
    dropped_n: int = 0  # finished, past it when the update would take them
    expired_n: int = 0  # with signal, too old to train on when the update would take them (max_age_s)
    cap_skipped_n: int = 0  # the schedule's episodes skipped: their family had no room and enough deferred
    # the tokens they were billed: a group's usage counts each sampling request once its answer is back, so a
    # restarted group's is what it had been billed when it was cancelled, its requests in flight then not counted
    restarted_usage: TokenUsage = field(default_factory=TokenUsage)
    dropped_usage: TokenUsage = field(default_factory=TokenUsage)
    expired_usage: TokenUsage = field(default_factory=TokenUsage)


class GroupBuffer:
    """The async trainer's replay buffer: ``slot_n`` groups sample at all times, an ended group's slot refilled."""

    CLOSE_TIMEOUT_S = 300.0  # for the groups cancelled at the end to wind down (their episodes closing)
    # the new episodes a refill looks at for one whose family has room: past them the slot waits for room
    MAX_REFILL_SCAN = 16

    def __init__(
        self,
        rollout: Rollout,
        schedule: EpisodeSchedule,
        algorithm: DictConfig,
        slot_n: int,
        max_staleness: int | None,
        max_waiting: int | None,
        max_age_s: float | None,
        group_caps: dict[str, int],
    ) -> None:
        self.rollout = rollout
        self.schedule = schedule
        self.algorithm = algorithm
        self.advantage = GroupAdvantage(algorithm)
        self.slot_n = slot_n
        # counted from a group's issue version, as PEAR's max_off_policy_threshold: a group under way past it starts
        # over on the newest weights, a finished one is dropped
        self.max_staleness = max_staleness
        self.max_waiting = max_waiting  # of the groups with signal waiting and under way together: past it a slot waits
        # of a group's oldest turn: the service keeps a sampled sequence's record only so long
        self.max_age_s = max_age_s
        # the groups with signal, in the order they finished: (the version issued on, the episode, the group)
        self.waiting_groups: deque[tuple[int, ScheduledEpisode, list[SampledTrajectory]]] = deque()
        # what ends the run: the next take raises it before any group that waits
        self.run_end: BaseException | None = None
        self._arrival = asyncio.Event()
        self.weights: SamplingWeights | None = None
        # by env class, the groups of a family under way and winding down at once at most: its session cap over
        # rollout.n; a family it does not name has no cap
        self.group_caps = group_caps
        self.tasks: dict[asyncio.Task, _Slot] = {}  # the groups under way
        # cancelled, still winding down (their sessions closing), each with its episode's env class
        self.retiring_tasks: dict[asyncio.Task, str] = {}
        self.reissue_episodes: deque[ScheduledEpisode] = deque()  # a resumed run's, started before the schedule's next
        # the episodes whose family had no room under its cap, started first once it has
        self.deferred_episodes: deque[ScheduledEpisode] = deque()
        self.paused_n = 0  # freed slots left empty: the groups waiting and under way are max_waiting
        self.capped_n = 0  # freed slots left empty: no episode looked at had room under its family's cap
        self.is_closing = False
        self.window = SinceUpdate()
        self.failures_in_a_row = 0

    def publish(self, sampler: tinker.SamplingClient | SamplingWorkers, version: int) -> None:
        """Makes ``sampler`` the weights new groups sample on, and restarts the groups past the staleness limit."""
        is_first = self.weights is None
        self.weights = SamplingWeights(sampler, version)
        if is_first:
            return
        # the versions no group under way samples on any more: a group's is its issue version's
        self.weights.retire(min((slot.version for slot in self.tasks.values()), default=version))
        if self.max_staleness is None:
            return
        for task, slot in list(self.tasks.items()):
            if version - slot.version > self.max_staleness:
                self._retire(task)
                self.window.restarted_n += 1
                self.window.restarted_usage.add(slot.usage)
                # started over first, once its family has room: its retired group counts until it has wound down
                self.deferred_episodes.appendleft(slot.episode)
                self.fill()

    def start(self) -> None:
        """Starts a group in every slot, as far as max_waiting allows."""
        for _ in range(self.slot_n):
            self._refill()

    def reissue(self, episodes: list[ScheduledEpisode]) -> None:
        """Starts ``episodes`` before the schedule's next ones: a resumed run's groups that were under way or waited."""
        self.reissue_episodes.extend(episodes)

    def fill(self) -> None:
        """Starts a group in a freed slot: a deferred episode first, then one to reissue, then the schedule's next, its
        family within its cap."""
        if self.is_closing:
            return

        episode = self._next_episode()
        if episode is None:
            self.capped_n += 1
        else:
            self._start(episode)

    async def take(self, step: int) -> tuple[int, list[SampledTrajectory]]:
        """Waits for the next group with signal that can train at ``step``, with the version it was issued on."""
        # the ones past the staleness limit are dropped; what ends the run is raised
        while True:
            while self.run_end is None and not self.waiting_groups:
                self._arrival.clear()
                await self._arrival.wait()
            if self.run_end is not None:
                raise self.run_end

            version, _, group = self.waiting_groups.popleft()
            self._resume()
            if self.max_staleness is not None and step - version > self.max_staleness:
                self._drop(group)
                del group  # not held while the next is awaited
                continue
            return version, group

    def drop_expired(
        self, batch: list[tuple[int, list[SampledTrajectory]]], window: SinceUpdate
    ) -> list[tuple[int, list[SampledTrajectory]]]:
        """Returns the groups of a batch within max_age_s, the others dropped and counted in ``window``."""
        entries_within_age = []
        for version, group in batch:
            if not SampledTrajectory.expired(group, self.max_age_s):
                entries_within_age.append((version, group))
                continue
            window.expired_n += 1

            for trajectory in group:
                window.expired_usage.add(trajectory.usage)

        if len(entries_within_age) < len(batch):
            logger.warning(
                "GROUPS_EXPIRED %d groups older than %.0f s dropped",
                len(batch) - len(entries_within_age),
                self.max_age_s,
            )
        return entries_within_age

    def since_update(self) -> SinceUpdate:
        """Returns what the buffer saw since the last call, and starts anew: the update's batch is complete."""
        window, self.window = self.window, SinceUpdate()
        return window

    def pending_episodes(self) -> list[ScheduledEpisode]:
        """The episodes of the groups under way and waiting: what a resumed run reissues."""
        waiting_episodes = [episode for _, episode, _ in self.waiting_groups]
        return [
            *(slot.episode for slot in self.tasks.values()),
            *waiting_episodes,
            *self.deferred_episodes,
            *self.reissue_episodes,
        ]

    async def close(self, timeout_s: float | None = None) -> None:
        """Starts no group from now on and waits at most ``timeout_s`` for the groups in flight to wind down."""
        self.is_closing = True
        for task in list(self.tasks):
            self._retire(task)
        deadline = time.monotonic() + (self.CLOSE_TIMEOUT_S if timeout_s is None else timeout_s)
        pending_tasks = set(self.retiring_tasks)
        while pending_tasks:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                logger.warning("GROUPS_LEFT %d groups had not wound down when the run ended", len(pending_tasks))
                return
            await asyncio.wait(pending_tasks, timeout=remaining_s)
            pending_tasks = {task for task in self.retiring_tasks if not task.done()}

    def _start(self, episode: ScheduledEpisode) -> None:
        # every turn of the group on the weights as the group starts, whatever is published later, so that no turn's
        # prompt loses its prefill cache to a change of weights
        slot = _Slot(episode, self.weights.version, self.weights)
        task = asyncio.create_task(self._group(slot))
        self.tasks[task] = slot

    async def _group(self, slot: _Slot) -> None:
        """Samples one group of the slot's episode and files it, its slot freed."""
        episode = slot.episode
        try:
            group = await self.rollout.group(
                slot.weights, episode.env_class, episode.env_args, episode.data_source, slot.version, slot.usage
            )
        except asyncio.CancelledError:
            # the buffer marks a group retiring before it cancels it (an update's restart, the run's end): only that
            # cancellation is the buffer's. Any other (a request cancelled under the rollout, a cancel() of the task
            # from within) fails the group, its slot free, as any failure
            if self._retired():
                raise
            task = asyncio.current_task()

            while task.cancelling():
                task.uncancel()
            self._failed(slot, RuntimeError("the group's rollout was cancelled, not by the buffer"))
            return
        except Exception as failure:
            if self._retired():  # cancelled, and its winding down failed (an episode's close): no failure of a slot
                logger.warning("GROUP_RETIRED version=%d: %r", slot.version, failure)
                return
            self._failed(slot, failure)
            return
        if self._retired():
            return

        self._end()
        self.failures_in_a_row = 0
        self.window.judged_groups.append([trajectory.record() for trajectory in group])
        if not self.algorithm.filter_groups or self.advantage.has_signal(group):
            self.window.kept_uids.add(group[0].uid)
            self.waiting_groups.append((slot.version, slot.episode, group))
            self._arrival.set()
        self._refill()  # the slot's next group, kept or not: sampling never waits for an update
        self._refill_capped()

    def _retired(self) -> bool:
        """Whether the running group was retired: whatever it ends with, it files nothing and frees no slot."""
        return asyncio.current_task() in self.retiring_tasks

    def _end(self) -> None:
        """Frees the slot of the group that is ending (the running task)."""
        self.tasks.pop(asyncio.current_task(), None)

    def _failed(self, slot: _Slot, failure: BaseException) -> None:
        """Files a group that failed and refills its slot, unless the failure ends the run."""
        self._end()
        logger.warning("GROUP_FAILED version=%d: %r", slot.version, failure)
        self.window.failed_n += 1
        if GroupFailures.ends_run(failure):
            self._end_run(failure)
            return

        # a lost sampling worker fails every group with a trajectory on it, which may be every group under way: it
        # says nothing of the next group's, the worker starting again (its restarts are limited apart)
        if not GroupFailures.is_worker_lost(failure):
            self.failures_in_a_row += 1

        # every slot's group failing in a row: the service or the servers, which the next would meet again
        if self.failures_in_a_row >= self.slot_n:
            self._end_run(RuntimeError(f"{self.failures_in_a_row} groups in a row failed: {failure!r}"))
            return
        self._refill()
        self._refill_capped()

    def _end_run(self, failure: BaseException) -> None:
        """Ends the run with ``failure``, the first one, ahead of every group that waits."""
        if self.run_end is None:
            self.run_end = failure
        self._arrival.set()

    def _refill(self) -> None:
        """Refills a freed slot, or leaves it empty while there is no room."""
        if self._room():
            self.fill()
        else:
            self.paused_n += 1

    def _room(self) -> bool:
        """Whether a group may start: the groups waiting and under way are fewer than max_waiting."""
        # counting the ones under way: however they end, at most max_waiting ever wait
        return self.max_waiting is None or len(self.waiting_groups) + len(self.tasks) < self.max_waiting

    def _resume(self) -> None:
        """Refills the slots left empty, as far as there is room."""
        while self.paused_n and not self.is_closing and self._room():
            self.paused_n -= 1
            self.fill()

    def _refill_capped(self) -> None:
        """Refills the slots left empty for the caps, as far as the caps and max_waiting allow."""
        if self.is_closing:
            return
        capped_n, self.capped_n = self.capped_n, 0
        for _ in range(capped_n):
            self._refill()

    def _next_episode(self) -> ScheduledEpisode | None:
        """The next episode whose family has room: a deferred one first, else a new one; None when none has."""
        # every deferred episode, then at most MAX_REFILL_SCAN new ones: an all-capped schedule is never looped over
        for episode in self.deferred_episodes:
            if self._has_room(episode.env_class):
                self.deferred_episodes.remove(episode)
                return episode

        for _ in range(self.MAX_REFILL_SCAN):
            is_reissued = bool(self.reissue_episodes)
            [episode] = [self.reissue_episodes.popleft()] if is_reissued else self.schedule.take(1)
            env_class = episode.env_class
            if self._has_room(env_class):
                return episode
            # a family's deferred episodes refill all of its room at once: past that many, a schedule's episode is
            # skipped (drawn again in a later pass), a reissued one never
            deferred_n = sum(deferred_episode.env_class == env_class for deferred_episode in self.deferred_episodes)
            if is_reissued or deferred_n < self.group_caps[env_class]:
                self.deferred_episodes.append(episode)
            else:
                self.window.cap_skipped_n += 1

        return None

    def _has_room(self, env_class: str) -> bool:
        """Whether a group of the env class may start: its family's groups under way and winding down are under its
        cap."""
        cap = self.group_caps.get(env_class)
        if cap is None:
            return True
        active_n = sum(slot.episode.env_class == env_class for slot in self.tasks.values())
        return active_n + sum(family == env_class for family in self.retiring_tasks.values()) < cap

    def _retire(self, task: asyncio.Task) -> None:
        """Cancels a group under way, which winds down among the retiring, its slot no longer its own."""
        slot = self.tasks.pop(task)
        self.retiring_tasks[task] = slot.episode.env_class
        task.add_done_callback(self._wound_down)
        task.cancel()

    def _wound_down(self, task: asyncio.Task) -> None:
        """A retired group has wound down: its family's room is free again."""
        self.retiring_tasks.pop(task, None)
        self._refill_capped()

    def _drop(self, group: list[SampledTrajectory]) -> None:
        """Counts a finished group dropped for staleness, and the tokens it was billed."""
        # in a frame of its own: no trajectory of the group outlives it in take's
        self.window.dropped_n += 1
        for trajectory in group:
            self.window.dropped_usage.add(trajectory.usage)


class AsyncTrainer(Trainer):
    """PEAR's fully async RL on Tinker: sampling never stops, and each update trains the first groups with signal."""

    DEFAULT_WAITING_BATCHES = 2  # async_rollout.max_waiting_groups when null: this many updates' groups

    POLL_LOG_INTERVAL_S = 60.0  # between two logs of the buffer's groups while the trainer waits (the progress panel)

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)
        rollout, async_rollout = config.rollout, config.async_rollout
        self.slot_n = max(rollout.max_inflight_sessions // rollout.n, 1)  # the groups that sample at once
        self.max_staleness = async_rollout.max_staleness
        if self.max_staleness is not None and self.max_staleness < 0:
            raise ValueError(f"async_rollout.max_staleness={self.max_staleness}: 0 or more, or null for no limit")
        # the groups waiting for an update and under way together, at most: by default DEFAULT_WAITING_BATCHES updates'
        self.max_waiting = self._setting(
            async_rollout, "max_waiting_groups", self.DEFAULT_WAITING_BATCHES * config.data.train_batch_size
        )
        if self.max_waiting < self.slot_n:
            logger.warning(
                "async_rollout.max_waiting_groups=%d is under the %d group slots: at most that many groups sample",
                self.max_waiting,
                self.slot_n,
            )
        self.pending_episodes: list[ScheduledEpisode] = []  # a resumed run's, to reissue first
        self.resume_metrics: dict[str, Any] = {}  # a resumed run's, of its first step
        self._buffer: GroupBuffer | None = None
        self._last_poll_time = float("-inf")  # monotonic: of the last log of the buffer's groups

    async def play(self, service_client: tinker.ServiceClient, rollout: Rollout) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        training_client = await self._training_client(service_client)
        update = ReinforceUpdate(self.config)
        buffer = GroupBuffer(
            rollout,
            self.schedule,
            self.config.algorithm,
            self.slot_n,
            self.max_staleness,
            self.max_waiting,
            self.max_sample_age_s,
            rollout.group_caps(),
        )
        self._buffer = buffer
        buffer.reissue(self.pending_episodes)
        buffer.publish(await self._sampling_client(training_client), self.step)
        buffer.start()

        try:
            last_update_time = time.monotonic()

            while self.step < self.config.trainer.total_training_steps:
                start_time = time.monotonic()
                # an update must come within max_update_interval_s of the last one (or of the run's start)
                deadline = self._deadline(last_update_time)
                # the progress panel's phases, at WARNING as EPISODE_END: a quieter PEAR_LOGGING_LEVEL keeps them
                logger.warning(DriverLog.PHASE_FORMAT, DriverLog.GEN_PHASE)  # the trainer waits for its batch
                batch = await self._fill(buffer, [], deadline, buffer.window)
                collected_time = time.monotonic()
                window = buffer.since_update()
                groups = [group for _, group in batch]

                submit_expired_n = 0

                # the slots keep sampling, on the last weights, while the update runs
                while True:
                    logger.warning(DriverLog.PHASE_FORMAT, DriverLog.UPDATE_PHASE)
                    try:
                        update_metrics = await self._within(
                            update.apply(training_client, groups, [self.step - version for version, _ in batch]),
                            deadline,
                            lambda: "the update had not ended",
                        )
                        break
                    except GroupsExpired as expiry:  # grown too old as the request was built: none sent
                        submit_expired_n += len(expiry.indices)

                    # out of the except, the update's data are gone before their replacements are awaited
                    groups = []
                    batch = buffer.drop_expired(batch, window)
                    logger.warning(DriverLog.PHASE_FORMAT, DriverLog.GEN_PHASE)
                    batch = await self._fill(buffer, batch, deadline, window)
                    groups = [group for _, group in batch]
                    collected_time = time.monotonic()

                # the rollout since the last update: its groups with signal are this update's and the ones that wait
                # for the next; the staleness is the submitted batch's, at the step it trained
                metrics = self._rollout_metrics(window.judged_groups, window.kept_uids, window.failed_n)
                metrics.update(self._staleness_metrics(batch, window))
                metrics.update(self._expired_metrics(window.expired_n, window.expired_usage))
                metrics.update(update_metrics)
                metrics["update/expired_at_submit"] = submit_expired_n
                metrics.update(self.resume_metrics)
                self.resume_metrics = {}

                self.step += 1
                last_update_time = time.monotonic()
                deadline = self._deadline(last_update_time)
                sampler = await self._within(
                    self._sampling_client(training_client), deadline, lambda: "the new weights were not published"
                )
                buffer.publish(sampler, self.step)
                update_end_time = time.monotonic()
                logger.warning(DriverLog.PHASE_FORMAT, DriverLog.SAVE_PHASE)
                await self._within(self._save(training_client), deadline, lambda: "the checkpoint was not saved")

                metrics.update(
                    {
                        "async/groups_in_flight": len(buffer.tasks),
                        "async/groups_waiting": len(buffer.waiting_groups),
                        "async/slots_paused": buffer.paused_n,
                        "async/slots_capped": buffer.capped_n,
                        "async/groups_deferred": len(buffer.deferred_episodes),
                        "async/cap_skipped": window.cap_skipped_n,
                        DriverLog.WAIT_TIME_KEY: collected_time - start_time,
                        "time/update_s": update_end_time - collected_time,
                        DriverLog.STEP_TIME_KEY: time.monotonic() - start_time,
                    }
                )
                metrics.update(self._runtime_metrics())  # the step's, from its start
                self._record(metrics)
                # the step's groups and their turns are not held while the next step's are awaited
                del batch, groups, window, metrics, update_metrics, sampler
        finally:
            self._begin_exit()  # from here the process ends within trainer.exit_timeout_s
            await buffer.close(self.TERMINATE_CLOSE_S if self._is_terminating else None)

    async def _fill(
        self,
        buffer: GroupBuffer,
        batch: list[tuple[int, list[SampledTrajectory]]],
        deadline: float | None,
        window: SinceUpdate,
    ) -> list[tuple[int, list[SampledTrajectory]]]:
        """Takes groups until the batch is full within the age limit, or raises NoProgress past ``deadline``."""
        batch_size = self.config.data.train_batch_size
        poll_task = asyncio.create_task(self._poll(buffer))

        try:
            while len(batch) < batch_size:
                for _ in range(batch_size - len(batch)):
                    # no name holds the group taken: one dropped as too old is not held while the next is awaited
                    batch.append(
                        await self._within(buffer.take(self.step), deadline, lambda: self._collection_state(buffer))
                    )
                batch = buffer.drop_expired(batch, window)  # none too old to train on, the dropped counted in window
        finally:
            poll_task.cancel()
        return batch

    async def _poll(self, buffer: GroupBuffer) -> None:
        """Logs the buffer's groups at most once every POLL_LOG_INTERVAL_S, until cancelled."""
        # pending: the slots left empty; running: the groups under way; finished: the groups with signal that wait
        while True:
            await asyncio.sleep(max(self._last_poll_time + self.POLL_LOG_INTERVAL_S - time.monotonic(), 0.0))
            self._last_poll_time = time.monotonic()
            # read by the progress panel, at WARNING as the phases
            logger.warning(
                DriverLog.POLL_FORMAT,
                buffer.paused_n + buffer.capped_n,
                len(buffer.tasks),
                len(buffer.waiting_groups),
            )

    def _collection_state(self, buffer: GroupBuffer) -> str:
        """How the groups since the last update fared, for a NoProgress."""
        window = buffer.window
        return (
            f"since the last one {len(window.judged_groups)} groups judged, {len(window.kept_uids)} of them with signal, "
            f"{window.expired_n} dropped as older than algorithm.max_sample_age_s={self.max_sample_age_s}, "
            f"{window.failed_n} failed. The groups with signal come too slowly to fill a batch of "
            f"{self.config.data.train_batch_size} within the age limit, or the sampling is stalled"
        )

    def _staleness_metrics(
        self, batch: list[tuple[int, list[SampledTrajectory]]], window: SinceUpdate
    ) -> dict[str, Any]:
        """The trained groups' staleness, and the groups restarted or dropped for staleness with their tokens."""
        staleness = [self.step - version for version, _ in batch]
        lost_usages = {"restarted": window.restarted_usage, "stale_dropped": window.dropped_usage}
        return {
            "async/staleness_mean": sum(staleness) / len(staleness),
            "async/staleness_max": max(staleness),
            "async/staleness": {str(k): n for k, n in sorted(Counter(staleness).items())},
            "async/stale_restarted": window.restarted_n,
            "async/stale_dropped": window.dropped_n,
            **{
                f"tokens/{name}_{kind}": getattr(usage, kind)
                for name, usage in lost_usages.items()
                for kind in ("sampled", "prefill", "cached_prefill")
            },
        }

    def _restore(self, state: dict[str, Any]) -> None:
        """Takes back the checkpoint's episodes to reissue, those among the run's episodes alone."""
        run_episodes = {json.dumps(list(episode), sort_keys=True) for episode in self.schedule.episodes}
        checkpoint_episodes = [ScheduledEpisode(*episode) for episode in state["pending_episodes"]]
        self.pending_episodes = [
            episode for episode in checkpoint_episodes if json.dumps(list(episode), sort_keys=True) in run_episodes
        ]
        if len(self.pending_episodes) < len(checkpoint_episodes):
            logger.warning(
                "%d of the checkpoint's %d pending episodes are not of the run's episodes: not reissued",
                len(checkpoint_episodes) - len(self.pending_episodes),
                len(checkpoint_episodes),
            )
        # the groups under way and waiting at the checkpoint were sampled in its session, never this process's: their
        # sequences are not this session's to train on (an update that names them would end the session), and their
        # trajectories were never kept. Dropped, their episodes are sampled anew, first
        logger.warning(
            "RESUME_NEW_SESSION %s (the checkpoint's: %s): the %d groups it had under way or waiting are dropped and "
            "sampled anew",
            self.session_id,
            self.checkpoint_session_id,
            len(checkpoint_episodes),
        )
        self.resume_metrics = {"resume/old_session_groups_dropped": len(checkpoint_episodes)}

    def _state(self) -> dict[str, Any]:
        return {"pending_episodes": self._buffer.pending_episodes() if self._buffer is not None else []}

    @staticmethod
    def _setting(section: DictConfig, key: str, default: int) -> int:
        """A positive count of the section, ``default`` where it is null."""
        value = section[key]
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"async_rollout.{key}={value}: a positive integer, or null for {default}")
        return value
