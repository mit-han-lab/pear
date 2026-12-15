import hashlib
import json
import os
import pickle

import numpy as np
import pytest

from pear.envs.libero.env import LiberoEnv
from pear.sim.schemas import ServerContext

# simulator processes as a LIBERO server starts them (LiberoEnv.setup_env), from the variables of a LIBERO run's nodes
pytestmark = pytest.mark.skipif(
    not {"LIBERO_PYTHON", "LIBERO_MESA_DIR"} <= os.environ.keys(),
    reason="needs the LIBERO simulator environment (LIBERO_PYTHON, LIBERO_MESA_DIR)",
)
EPISODES = [  # two trials of one task in turn (a restore across trials into the task's warm scene), then another task
    {"suite": "libero_goal", "task_id": 3, "trial_id": 0},
    {"suite": "libero_goal", "task_id": 3, "trial_id": 1},
    {"suite": "libero_spatial", "task_id": 5, "trial_id": 2},
]
MOVES = [  # the model's kind of action, cycled through for each episode's calls
    {"arm": {"x": 6, "y": -4, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}},
    {"arm": {"x": 0, "y": 0, "z": -6, "roll": 0, "pitch": 0, "yaw": 10}, "gripper": {"width": 4}},
    {"arm": {"x": -3, "y": 5, "z": 0, "roll": 0, "pitch": 5, "yaw": 0}, "gripper": {"width": 0}},
    {"arm": {"x": 0, "y": 0, "z": 8, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": 0}},
]
CALLS_PER_EPISODE = 6  # the open and five moves
CORRUPT_CALL = (0, 3)  # (episode, call) whose snapshot is replaced by bytes that are not one: the call replays
FIELDS = ("images", "state", "actions", "rewards", "done", "executed", "outcome", "instruction", "snapshot")


class SimulatorPair:
    """Two simulator processes of LiberoEnv: one replays every episode's native actions, one restores its snapshots."""

    def __init__(self, tmp_path) -> None:
        context = ServerContext({}, tmp_path, [], print)
        self.processes = [LiberoEnv.setup_env(context)[0][0] for _ in range(2)]
        for process in self.processes:
            process.start()
            assert process.wait_ready(LiberoEnv.START_TIMEOUT_S), f"the process ended in its start: {process.log_path}"

    def call(self, index: int, request: dict) -> dict:
        reply = pickle.loads(self.processes[index].call(request, LiberoEnv.ROLLOUT_TIMEOUT_S))
        assert "error" not in reply, reply["error"]
        return reply

    def close(self) -> None:
        for process in self.processes:
            process.close()

    @staticmethod
    def fingerprint(reply: dict) -> dict[str, str]:
        """Each field of a reply as a sha256: an image's pixels, the snapshot's bytes, the rest's JSON."""
        digests = {}
        for field in FIELDS:
            digest = hashlib.sha256()
            if field == "images":
                for image in reply.get("images") or []:
                    digest.update(np.asarray(image).tobytes())
            elif field == "snapshot":
                digest.update(reply.get("snapshot") or b"")
            else:
                digest.update(json.dumps(reply.get(field), sort_keys=True, default=float).encode())
            digests[field] = digest.hexdigest()

        return digests


def test_a_restored_snapshot_gives_every_field_the_replay_gives(tmp_path):
    pair = SimulatorPair(tmp_path)
    kept = [{"history": [], "snapshot": None, "done": False} for _ in EPISODES]
    differences = []

    try:
        for call_index in range(CALLS_PER_EPISODE):
            for episode_index, episode in enumerate(EPISODES):
                state = kept[episode_index]
                if state["done"]:
                    continue
                action = None if call_index == 0 else MOVES[(call_index - 1) % len(MOVES)]
                snapshot = b"not a snapshot" if (episode_index, call_index) == CORRUPT_CALL else state["snapshot"]
                request = {"env_args": episode, "history": state["history"], "action": action}
                replayed = pair.call(0, request)
                restored = pair.call(1, {**request, "snapshot": snapshot})

                replayed_prints, restored_prints = pair.fingerprint(replayed), pair.fingerprint(restored)
                differences += [
                    (episode_index, call_index, field)
                    for field in FIELDS
                    if replayed_prints[field] != restored_prints[field]
                ]
                state["history"] = state["history"] + [list(map(float, native)) for native in replayed["actions"]]
                state["snapshot"], state["done"] = restored["snapshot"], bool(replayed["done"])
    finally:
        pair.close()

    assert differences == []
