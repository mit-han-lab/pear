import asyncio

import pytest

from pear.agent_loop.trajectory import TrajectoryShell
from pear.sim.env import EpisodeLost
from pear.sim.server import ServerPool
from pear.tinker.rollout import Rollout, SamplingWeights
from pear.tinker.sampling_workers import SamplingWorkers
from tinker_rigs import WORKER_SETTINGS, Answers, ScriptedEnvClient, ScriptedSampler, ToyEnv

ENV_CLASS = f"{ToyEnv.__module__}.{ToyEnv.__qualname__}"
ENV_ARGS = {"task": "push_cube"}


class SharedSampler:
    """A sampling client every trajectory of a group samples from: each call gets the same answer."""

    def __init__(self, answer: list[int]) -> None:
        self.answer = answer
        self.call_n = 0

    async def sample(self, prompt, num_samples, sampling_params):
        self.call_n += 1

        return await ScriptedSampler([self.answer]).sample(prompt, num_samples, sampling_params)


@pytest.fixture
def rollout(config, renderer, tmp_path, monkeypatch) -> Rollout:
    """A rollout of the toy env's family, its servers' start recorded instead of made."""
    monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path))
    for name, value in ScriptedEnvClient.DEFAULTS.items():
        monkeypatch.setattr(ScriptedEnvClient, name, value)
    monkeypatch.setattr(ServerPool, "start", classmethod(lambda cls, env_class, config: (env_class, config)))
    tool_config = tmp_path / "tool_config.yaml"
    tool_config.write_text(
        "tools:\n  - class_name: pear.envs.tool.EnvironmentTool\n    config:\n"
        f"      env_class: {ENV_CLASS}\n      log_dir: {tmp_path}\n"
    )
    config.rollout.tool_config_path = str(tool_config)

    return Rollout(config, renderer)


def test_a_rollout_starts_the_servers_of_each_family_of_its_tool_config_and_holds_them(rollout, tmp_path):
    assert rollout.server_pools == [(ToyEnv, {"env_class": ENV_CLASS, "log_dir": str(tmp_path)})]
    assert list(rollout.conversations) == [ENV_CLASS]


def test_a_group_is_the_run_s_number_of_trajectories_of_one_episode_under_one_uid(rollout, renderer):
    sampler = SharedSampler(Answers(renderer).action())

    group = asyncio.run(rollout.group(sampler, ENV_CLASS, ENV_ARGS, "push_cube", 7))

    assert len(group) == rollout.config.rollout.n == 4
    assert len({trajectory.uid for trajectory in group}) == 1
    assert len({trajectory.episode.uid for trajectory in group}) == 4  # an episode of its own each
    assert all(
        trajectory.episode.env_args == ENV_ARGS and trajectory.data_source == "push_cube" for trajectory in group
    )


def test_another_group_has_another_uid(rollout, renderer):
    sampler = SharedSampler(Answers(renderer).action())

    async def two_groups():
        return await asyncio.gather(
            rollout.group(sampler, ENV_CLASS, ENV_ARGS, "push_cube", 0),
            rollout.group(sampler, ENV_CLASS, ENV_ARGS, "push_cube", 0),
        )

    first_group, second_group = asyncio.run(two_groups())

    assert first_group[0].uid != second_group[0].uid


def test_no_more_trajectories_run_at_once_than_the_run_s_sessions(config, renderer, request):
    config.rollout.max_inflight_sessions = 2
    rollout = request.getfixturevalue("rollout")
    sampler = SharedSampler(Answers(renderer).action())

    asyncio.run(rollout.group(sampler, ENV_CLASS, ENV_ARGS, "push_cube", 0))

    assert rollout.conversations[ENV_CLASS].client.max_open_n == 2


def test_a_trajectory_that_fails_fails_its_group(rollout, renderer, monkeypatch):
    # every step loses its episode: each trajectory gives up after its restarts
    monkeypatch.setattr(ScriptedEnvClient, "lost_step_n", 1000)
    sampler = SharedSampler(Answers(renderer).action())

    with pytest.raises(Exception) as failure:  # the group of its trajectories' failures
        asyncio.run(rollout.group(sampler, ENV_CLASS, ENV_ARGS, "push_cube", 0))

    assert any(isinstance(exception, EpisodeLost) for exception in failure.value.exceptions)
    # every episode the group opened is closed
    client = rollout.conversations[ENV_CLASS].client
    assert not client.open_uids
    assert sampler.call_n <= rollout.config.rollout.n * (TrajectoryShell.MAX_RESTARTS + 1)


class TestGroupLane:
    def test_a_group_s_trajectories_all_sample_on_one_worker_the_one_with_fewest_groups(
        self, rollout, renderer, monkeypatch
    ):
        answer = Answers(renderer).action()
        lanes = []

        async def sample(workers, index, kwargs, version):  # a worker's answer, its lane recorded
            lanes.append(index)
            return await ScriptedSampler([answer]).sample(
                kwargs["prompt"], kwargs["num_samples"], kwargs["sampling_params"]
            )

        monkeypatch.setattr(SamplingWorkers, "request", sample)
        workers = SamplingWorkers(2, **WORKER_SETTINGS)
        weights = SamplingWeights(workers, 0)

        asyncio.run(rollout.group(weights, ENV_CLASS, ENV_ARGS, "push_cube", 0))
        first_lanes = set(lanes)
        lanes.clear()
        workers.acquire_lane()  # a group under way on worker 0
        asyncio.run(rollout.group(weights, ENV_CLASS, ENV_ARGS, "push_cube", 0))

        # every turn of every trajectory of a group on one worker, the least busy; its lane freed as it ends
        assert first_lanes == {0} and set(lanes) == {1}
        assert [worker.group_n for worker in workers._workers] == [1, 0]
