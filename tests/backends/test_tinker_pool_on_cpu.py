from __future__ import annotations

import asyncio
from collections import Counter
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from pear.agent_loop.tasks import EpisodeTask
from pear.backends.tinker.pool import RolloutPool
from pear.backends.tinker.state import Group, RunState


class Rollout:
    def __init__(self):
        self.active, self.maximum = Counter(), Counter()
        self.calls = []

    async def run(self, task, sampler, uid, member):
        self.calls.append((uid, member))
        self.active[task.env_class] += 1
        self.maximum[task.env_class] = max(self.maximum[task.env_class], self.active[task.env_class])
        try:
            await asyncio.sleep(0.001)
            return SimpleNamespace(reward=0.0 if uid == "g000000000000" else float(member), generated_tokens=1)
        finally:
            self.active[task.env_class] -= 1


def pool_for(*, state=None, batch_groups=2):
    config = OmegaConf.create(
        {
            "data": {"train_batch_size": batch_groups, "seed": 1, "shuffle": True},
            "actor_rollout_ref": {"rollout": {"n": 2}},
            "algorithm": {"filter_groups": {"enable": True}},
            "trainer": {"total_epochs": 20, "v1": {"sampler": {"max_off_policy_threshold": 5}}},
            "tinker": {"max_sessions": 4},
        }
    )
    tasks = [EpisodeTask("test.Env", {}, "test", 0)]
    pool = RolloutPool(config, tasks, Rollout(), object(), {"test.Env": 4}, state or RunState())
    return pool


@pytest.mark.asyncio
async def test_constant_groups_are_replaced_until_a_full_batch_exists():
    pool = pool_for()
    pool.start()
    try:
        batch = await asyncio.wait_for(pool.take_batch(), 2)
        assert len(batch) == 2 and all(group.uid != "g000000000000" for group in batch)
        assert pool.state.counters["filtered"] == 1
        assert pool.rollout.maximum["test.Env"] <= 4
    finally:
        await pool.close()
    assert pool.rollout.active["test.Env"] == 0


@pytest.mark.asyncio
async def test_resume_runs_only_missing_members():
    completed = SimpleNamespace(reward=0.0, generated_tokens=1)
    group = Group("restored", 0, 2, [completed, None])
    pool = pool_for(state=RunState(step=3, groups=[group]), batch_groups=1)
    pool.start()
    try:
        [batch] = await asyncio.wait_for(pool.take_batch(), 2)
        assert batch.uid == "restored" and batch.trajectories[0] is completed
        assert [(uid, member) for uid, member in pool.rollout.calls if uid == "restored"] == [("restored", 1)]
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("slots", [1, 2])
async def test_eight_members_share_fewer_sessions(slots):
    pool = pool_for(batch_groups=1)
    pool.config.actor_rollout_ref.rollout.n, pool.config.tinker.max_sessions = 8, slots
    pool = RolloutPool(pool.config, pool.tasks, pool.rollout, pool.sampler, {"test.Env": slots}, RunState())
    pool.start()
    try:
        [group] = await asyncio.wait_for(pool.take_batch(), 2)
        assert group.complete and len(group.trajectories) == 8
        assert [member for uid, member in pool.rollout.calls if uid == group.uid] == list(range(8))
        assert pool.rollout.maximum["test.Env"] <= slots
        assert pool.state.counters["filtered"] == 1
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_busy_families_do_not_drop_tasks_from_the_mixture():
    pool = pool_for(batch_groups=3)
    pool.config.actor_rollout_ref.rollout.n, pool.config.tinker.max_sessions, pool.config.data.shuffle = 8, 3, False
    tasks = [EpisodeTask(name, {}, name, i) for i, name in enumerate(["isaac", "isaac", "cpu"])]
    pool = RolloutPool(pool.config, tasks, pool.rollout, pool.sampler, {"isaac": 1, "cpu": 2}, RunState())
    pool.state.next_group = 1  # this fixture's group zero deliberately has constant rewards
    pool.start()
    try:
        groups = await asyncio.wait_for(pool.take_batch(), 2)
        assert sorted(group.task_index for group in groups) == [0, 1, 2]
        assert all(group.complete and len(group.trajectories) == 8 for group in groups)
        assert pool.rollout.maximum["isaac"] == 1 and pool.rollout.maximum["cpu"] <= 2
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_update_admits_more_work_while_prefetched_rollouts_are_running():
    started, release = asyncio.Queue(), asyncio.Event()

    async def run(task, sampler, uid, member):
        if uid != "g000000000001":
            await started.put((uid, member, sampler))
            await release.wait()
        return SimpleNamespace(reward=float(member), generated_tokens=1)

    original = pool_for(batch_groups=1)
    config = original.config
    pool = RolloutPool(
        config, original.tasks, SimpleNamespace(run=run), object(), {"test.Env": 4}, RunState(next_group=1)
    )
    pool.limit = 2
    pool.start()
    try:
        running = [await asyncio.wait_for(started.get(), 2) for _ in range(2)]
        assert {(uid, member) for uid, member, _ in running} == {("g000000000002", 0), ("g000000000002", 1)}
        [batch] = await asyncio.wait_for(pool.take_batch(), 2)
        assert batch.uid == "g000000000001" and pool.held_groups == 1

        pool.sampler = updated_sampler = object()
        pool.state.step += 1
        pool.update_completed()

        admitted = [await asyncio.wait_for(started.get(), 2) for _ in range(2)]
        assert {(uid, member) for uid, member, _ in admitted} == {("g000000000003", 0), ("g000000000003", 1)}
        assert all(sampler is updated_sampler for _, _, sampler in admitted)
        assert pool.state.groups[-1].dispatch_step == 1
        assert pool.state.counters["completed"] == 1 and len(pool.jobs) == 4
    finally:
        await pool.close()
