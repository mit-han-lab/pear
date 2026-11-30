from __future__ import annotations

import asyncio
from collections import Counter

from .state import Group


class RolloutPool:
    """Keep bounded simulator sessions running while training consumes complete, nonconstant groups."""

    def __init__(self, config, tasks, rollout, sampler, caps, state) -> None:
        self.config, self.tasks, self.rollout, self.sampler = config, tasks, rollout, sampler
        self.caps, self.state = caps, state
        self.jobs = {}
        self.changed, self.wake = asyncio.Event(), asyncio.Event()
        self.task = None
        self.limit = config.data.train_batch_size + max(
            1, config.tinker.max_sessions // config.actor_rollout_ref.rollout.n
        )
        self.held_groups, self.finished = 0, False
        for name in {task.env_class for task in tasks}:
            if caps[name] < 1:
                raise ValueError(f"{name} has no session slots")

    def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    def _discard_stale(self) -> None:
        active = {uid for uid, _ in self.jobs.values()}
        for group in list(self.state.groups):
            if not any(t is not None for t in group.trajectories):
                continue
            if group.uid not in active and self.state.step - group.dispatch_step > (
                self.config.trainer.v1.sampler.max_off_policy_threshold - 1
            ):
                if group.complete:
                    self.state.groups.remove(group)
                else:
                    # A resumed partial group keeps its task but cannot mix fresh samples with stale members.
                    group.trajectories = [None] * self.config.actor_rollout_ref.rollout.n
                    group.dispatch_step = self.state.step
                self.state.counters["stale"] += 1

    def _fill(self) -> None:
        if self.finished:
            return
        self._discard_stale()
        capacity = self.limit - self.held_groups
        reserved = set(self.jobs.values())
        by_uid = {group.uid: group for group in self.state.groups}
        usage = Counter(self.tasks[by_uid[uid].task_index].env_class for uid, _ in self.jobs.values())

        def schedule(group):
            task = self.tasks[group.task_index]
            if not any(t is not None for t in group.trajectories) and not any(uid == group.uid for uid, _ in reserved):
                group.dispatch_step = self.state.step
            for member, trajectory in enumerate(group.trajectories):
                if trajectory is not None or (group.uid, member) in reserved:
                    continue
                if (
                    len(self.jobs) >= self.config.tinker.max_sessions
                    or usage[task.env_class] >= self.caps[task.env_class]
                ):
                    return
                job = asyncio.create_task(self.rollout.run(task, self.sampler, group.uid, member))
                self.jobs[job] = group.uid, member
                reserved.add((group.uid, member))
                usage[task.env_class] += 1

        # A resumed checkpoint can contain more queued groups than the new prefetch limit. Keep their
        # tasks, but acquire sampling slots only for the admitted prefix.
        for group in self.state.groups[:capacity]:
            if not group.complete:
                schedule(group)
        # Queue tasks in dataset order even when a family is busy. Each group acquires individual slots;
        # statistical group size is independent of the number of simultaneously running simulator Apps.
        while (
            len(self.jobs) < self.config.tinker.max_sessions
            and len(self.state.groups) < capacity
            and self.state.epoch < self.config.trainer.total_epochs
        ):
            index = self.state.next_task(len(self.tasks), self.config.data.seed, self.config.data.shuffle)
            group = Group(
                f"g{self.state.next_group:012d}",
                index,
                self.state.step,
                [None] * self.config.actor_rollout_ref.rollout.n,
            )
            self.state.next_group += 1
            self.state.groups.append(group)
            schedule(group)

    async def _run(self) -> None:
        try:
            while True:
                self.wake.clear()
                self._fill()
                if (
                    not self.jobs
                    and self.state.epoch >= self.config.trainer.total_epochs
                    and all(group.complete for group in self.state.groups)
                ):
                    return
                waiter = asyncio.create_task(self.wake.wait())
                try:
                    done, _ = await asyncio.wait([*self.jobs, waiter], return_when=asyncio.FIRST_COMPLETED)
                finally:
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)
                done.discard(waiter)
                by_uid = {group.uid: group for group in self.state.groups}
                for job in done:
                    uid, member = self.jobs.pop(job)
                    group = by_uid[uid]
                    group.trajectories[member] = job.result()
                    if group.complete:
                        self.state.counters["completed"] += 1
                        self.state.counters["episodes"] += len(group.trajectories)
                        self.state.counters["successes"] += sum(int(t.reward) for t in group.trajectories)
                        if (
                            self.config.algorithm.filter_groups.enable
                            and len({t.reward for t in group.trajectories}) == 1
                        ):
                            self.state.groups.remove(group)
                            self.state.counters["filtered"] += 1
                if done:
                    self.changed.set()
        finally:
            for job in self.jobs:
                job.cancel()
            await asyncio.gather(*self.jobs, return_exceptions=True)
            self.jobs.clear()
            self.changed.set()

    async def take_batch(self, *, final=False):
        while True:
            if self.task.done():
                await self.task
            self._discard_stale()
            groups = [group for group in self.state.groups if group.complete]
            if len(groups) >= self.config.data.train_batch_size:
                selected = groups[: self.config.data.train_batch_size]
                self.state.groups = [group for group in self.state.groups if group not in selected]
                self.held_groups = len(selected)
                self.finished = final
                self.wake.set()
                return selected
            if self.task.done():
                await self.task
                return None  # the recipe's epoch budget ended without another complete statistical batch
            self.changed.clear()
            waiter = asyncio.create_task(self.changed.wait())
            try:
                await asyncio.wait([waiter, self.task], return_when=asyncio.FIRST_COMPLETED)
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)

    def update_completed(self):
        self.held_groups = 0
        self.wake.set()

    async def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
