from __future__ import annotations

import json
import logging
import os
import pickle
import random
from dataclasses import dataclass, field, replace
from pathlib import Path

import tinker

from pear.utils.file_utils import write_text_atomically

from .config import signature
from .rollout import Trajectory

logger = logging.getLogger(__name__)


@dataclass
class Group:
    uid: str
    task_index: int
    dispatch_step: int
    trajectories: list[Trajectory | None]

    @property
    def complete(self) -> bool:
        return all(t is not None for t in self.trajectories)


@dataclass
class RunState:
    seed: int = field(default_factory=lambda: random.SystemRandom().randrange(2**31))
    step: int = 0
    epoch: int = 0
    cursor: int = 0
    next_group: int = 0
    groups: list[Group] = field(default_factory=list)
    counters: dict[str, int] = field(
        default_factory=lambda: {"completed": 0, "filtered": 0, "stale": 0, "episodes": 0, "successes": 0}
    )

    def next_task(self, task_count: int, seed: int | None, shuffle: bool) -> int:
        order = list(range(task_count))
        if shuffle:
            random.Random((self.seed if seed is None else seed) + self.epoch).shuffle(order)
        index = order[self.cursor]
        self.cursor += 1
        if self.cursor == task_count:
            self.cursor, self.epoch = 0, self.epoch + 1
        return index


class Checkpoints:
    """Pair Tinker's optimizer checkpoint with an atomic snapshot of the coordinator's own state."""

    VERSION = 1

    def __init__(self, config) -> None:
        self.config = config
        self.root = Path(config.trainer.default_local_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def load(self) -> tuple[RunState, str] | None:
        meta = self.reference()
        if meta is None:
            return None
        if meta["signature"] != signature(self.config):
            raise ValueError(
                "checkpoint recipe differs from this run; use a new RUN with MODEL set to this checkpoint to start a new stage"
            )
        # Only checkpoints written in this run directory are loaded; never accept a pickle from the model service.
        path = self.root / f"step_{int(meta['step']):08d}.pkl"
        with path.open("rb") as file:
            state = pickle.load(file)
        if not isinstance(state, RunState) or state.step != meta["step"]:
            raise ValueError("checkpoint state and manifest disagree")
        return state, meta["model_path"]

    def reference(self) -> dict | None:
        """Evaluation needs only the model reference, independent of training data and coordinator state."""
        manifest = self.root / "latest.json"
        if not manifest.exists():
            return None
        meta = json.loads(manifest.read_text())
        if meta["version"] != self.VERSION:
            raise ValueError("unsupported coordinator checkpoint version")
        return meta

    async def save(self, client, state: RunState) -> str:
        # Sampling exports are ephemeral; save_state persists model weights and optimizer state.
        saved = await client.save_state(f"step_{state.step:08d}")
        self._write_state(state)
        metadata = json.dumps(
            {
                "version": self.VERSION,
                "step": state.step,
                "model_path": saved.path,
                "signature": signature(self.config),
            },
            indent=2,
        )
        # Keep the exact remote path: a resumed client can save under a different Tinker run.
        write_text_atomically(self.root / f"step_{state.step:08d}.json", metadata)
        write_text_atomically(self.root / "latest.json", metadata)
        old = sorted(self.root.glob("step_*.pkl"))[: -self.config.trainer.max_actor_ckpt_to_keep]
        for checkpoint in old:
            reference = checkpoint.with_suffix(".json")
            if reference.exists():
                model_path = json.loads(reference.read_text())["model_path"]
                try:
                    await tinker.RestClient().delete_checkpoint_from_tinker_path(model_path)
                except tinker.NotFoundError:
                    pass  # A previous cleanup may have deleted it before the process stopped.
                except Exception:
                    logger.warning(
                        "Could not delete checkpoint %s; will retry at the next save", model_path, exc_info=True
                    )
                    continue
            checkpoint.unlink()
            reference.unlink(missing_ok=True)
        return saved.path

    def save_pending(self, state: RunState, groups: list[Group]) -> None:
        """Save pending tasks, and replayable trajectories, against the preceding saved optimizer."""
        meta = self.reference()
        if meta is not None and meta["step"] == state.step:
            self._write_state(replace(state, groups=[*groups, *state.groups]))

    def _write_state(self, state: RunState) -> None:
        if self.config.tinker.objective == "stable_reinforce":
            # Native stability records cannot cross service sessions. Keep task order and counts without
            # serializing prompts, camera frames or tokens that must be sampled again on resume.
            pending = [t for group in state.groups for t in group.trajectories if t is not None]
            counters = dict(state.counters)
            counters["pending_episodes"] = len(pending)
            counters["pending_generated_tokens"] = sum(t.generated_tokens for t in pending)
            state = replace(
                state,
                groups=[replace(g, trajectories=[None] * len(g.trajectories)) for g in state.groups],
                counters=counters,
            )
        self._write_pickle(self.root / f"step_{state.step:08d}.pkl", state)

    @staticmethod
    def _write_pickle(path: Path, value) -> None:
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
