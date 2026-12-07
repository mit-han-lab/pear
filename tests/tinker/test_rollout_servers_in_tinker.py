import asyncio
import contextlib
import json
import os
import pkgutil
import sys

import pytest
import ray

from pear.agent_loop.episode import EndReason
from pear.sim.server import ServerPool
from pear.tinker.rollout import Rollout
from repository import REPO
from tinker_rigs import Answers, ScriptedSampler

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform != "linux", reason="a process dies with its server through prctl (Linux)"),
]
SERVER_N = 2  # the servers of the test's Ray cluster, a simulator process each
SUM_ENV = "sum_env.SumEnv"  # the servers' env class, of the module the rollout fixture writes
WAITING_S = 2.0  # for a group's trajectories to be waiting for a server
NEXT_GROUP_S = 60.0  # for a group on free servers: a bound, not a delay
# The servers' env class: an episode's state is the sum of its native actions, a step's native action is the arm's
# change, and the episode ends, the task done, once the sum reaches DONE_AT
ENV = r"""
import os, sys
from pathlib import Path

from PIL import Image

import pear
from pear.sim.env import StatelessEnv
from pear.sim.process import SimulatorProcess

REPO = str(Path(pear.__file__).resolve().parents[1])


class SumEnv(StatelessEnv):
    SERVER_RESOURCES = {"num_cpus": 0, "resources": {"sim": 1}}
    START_TIMEOUT_S = 120.0  # far past a child's import of Python and pear
    ROLLOUT_TIMEOUT_S = 60.0
    SCHEMA = {"arm": ("x",)}
    CAMERAS = ("front",)
    ENVIRONMENT_PROMPT = ""
    DONE_AT = 3.0
    FRAME_SIZE = (32, 32)

    @classmethod
    def setup_env(cls, context):
        return [SimulatorProcess("sim", cls, sys.executable, [], dict(os.environ), REPO, context.log_dir)], 1

    @classmethod
    def task_name(cls, env_args):
        return env_args["task"]

    def __init__(self, task):
        self.task = task

    def rollout(self, history, action):
        actions = [] if action is None else [action["arm"]["x"]]
        total = float(sum(history) + sum(actions))
        is_done = total >= self.DONE_AT
        return {
            "images": None if is_done else [Image.new("RGB", self.FRAME_SIZE)],
            "state": {"arm": {"x": total}},
            "actions": actions,
            "rewards": [float(is_done)] * len(actions),
            "done": is_done,
            "executed": len(actions),
            "outcome": None if action is None else "reached",
            "instruction": f"reach {self.DONE_AT}",
        }
"""


class StepSampler:
    """A sampling client whose every answer moves the arm by one."""

    def __init__(self, answer: list[int]) -> None:
        self.answer = answer

    async def sample(self, prompt, num_samples, sampling_params):
        return await ScriptedSampler([self.answer]).sample(prompt, num_samples, sampling_params)


@pytest.fixture
def rollout(config, renderer, tmp_path, monkeypatch, local_ray_cluster):
    """A rollout on SumEnv's servers in a Ray cluster of the test's own, which ends with the test."""
    (tmp_path / "sum_env.py").write_text(ENV)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "sum_env", raising=False)
    monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path / "logs"))
    tool_config = tmp_path / "tool_config.yaml"
    tool_config.write_text(
        "tools:\n  - class_name: pear.envs.tool.EnvironmentTool\n    config:\n"
        f"      env_class: sum_env.SumEnv\n      server_n: {SERVER_N}\n      log_dir: {tmp_path / 'logs'}\n"
    )
    config.rollout.tool_config_path = str(tool_config)
    path = os.pathsep.join([str(REPO), str(tmp_path)])  # pear and SumEnv's module, for the servers and processes

    with local_ray_cluster(num_cpus=1, resources={"sim": SERVER_N}, runtime_env={"env_vars": {"PYTHONPATH": path}}):
        yield Rollout(config, renderer)


def test_a_group_plays_its_episodes_on_the_family_s_servers(rollout, renderer, tmp_path):
    sampler = StepSampler(Answers(renderer).action({"arm": {"x": 1.0}}))

    group = asyncio.run(rollout.group(sampler, "sum_env.SumEnv", {"task": "sum"}, "sum", 0))

    assert len(group) == rollout.config.rollout.n
    for trajectory in group:
        assert trajectory.end_reason is EndReason.ENV and trajectory.episode.success
        assert trajectory.episode.actions == [1.0, 1.0, 1.0]  # each call replayed the actions before it
        assert len(trajectory.trajectory.transitions) == 3
    # every call of every episode is in the family's call log
    [log] = (tmp_path / "logs").glob("actions_*.jsonl")
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == rollout.config.rollout.n * 4  # an open and three steps each
    assert {call["uid"] for call in calls} == {trajectory.episode.uid for trajectory in group}


def test_a_group_retired_while_its_trajectories_wait_for_a_server_leaves_every_server_to_the_next(rollout, renderer):
    # Ray goes on with an acquire whose caller was cancelled (a group the buffer retires, the rest of a failed group):
    # the server it is handed later goes back to the pool (pear.sim.client.BaseClient._acquire), never to no one
    sampler = StepSampler(Answers(renderer).action({"arm": {"x": 1.0}}))
    pool = ray.get_actor(ServerPool.name_of(pkgutil.resolve_name(SUM_ENV)), namespace=ServerPool.NAMESPACE)

    async def scenario() -> list:
        held_servers = [await pool.acquire.remote() for _ in range(SERVER_N)]  # every server busy
        retired_group = asyncio.ensure_future(rollout.group(sampler, SUM_ENV, {"task": "sum"}, "sum", 0))
        await asyncio.sleep(WAITING_S)  # its trajectories wait for a server
        retired_group.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await retired_group
        for server in held_servers:
            await pool.release.remote(server)

        return await asyncio.wait_for(rollout.group(sampler, SUM_ENV, {"task": "sum"}, "sum", 0), NEXT_GROUP_S)

    group = asyncio.run(scenario())

    assert len(group) == rollout.config.rollout.n and all(trajectory.episode.success for trajectory in group)
