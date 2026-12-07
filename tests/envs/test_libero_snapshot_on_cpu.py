import pickle
import sys
import types

import numpy as np
import pytest

from pear.envs.libero.env import LiberoEnv, SnapshotCodec

ENV_ARGS = {"suite": "libero_goal", "task_id": 3, "trial_id": 1}


def test_a_snapshot_s_values_come_back_as_they_went_in_through_pickle():
    value = {
        "qpos": np.arange(6, dtype=np.float64).reshape(2, 3),
        "flags": np.array([True, False]),
        "step": np.int32(7),
        "nested": [np.float32(0.5), (np.zeros(0, dtype=np.int16), "text")],
        "plain": 3,
    }

    decoded = SnapshotCodec.decode(pickle.loads(pickle.dumps(SnapshotCodec.encode(value))))

    assert decoded["qpos"].dtype == np.float64 and decoded["qpos"].tolist() == value["qpos"].tolist()
    assert decoded["flags"].tolist() == [True, False] and decoded["qpos"].flags.writeable
    assert type(decoded["step"]) is np.int32 and decoded["step"] == 7
    assert type(decoded["nested"][0]) is np.float32 and isinstance(decoded["nested"][1], tuple)
    assert decoded["nested"][1][0].dtype == np.int16 and decoded["plain"] == 3


@pytest.mark.parametrize(
    "change",
    [{"version": -1}, {"env_args": {**ENV_ARGS, "trial_id": 2}}, {"step_n": 4}],
    ids=["version", "episode", "step"],
)
def test_a_snapshot_of_another_episode_step_or_version_is_refused(monkeypatch, change):
    # refused before MuJoCo is touched: the call then replays the episode
    monkeypatch.setitem(sys.modules, "mujoco", types.ModuleType("mujoco"))
    env = object.__new__(LiberoEnv)
    env.suite, env.task_id, env.trial_id = ENV_ARGS["suite"], ENV_ARGS["task_id"], ENV_ARGS["trial_id"]
    state = {"version": LiberoEnv.SNAPSHOT_VERSION, "env_args": ENV_ARGS, "step_n": 3, **change}

    with pytest.raises(ValueError, match="a snapshot of"):
        env._restore(pickle.dumps(SnapshotCodec.encode(state)), history_n=3)
