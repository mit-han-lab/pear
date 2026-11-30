from __future__ import annotations

import json
import os
from pathlib import Path

from omegaconf import OmegaConf


def load_config(mode: str, overrides: list[str]):
    if mode not in ("training", "embodied"):
        raise ValueError("select Tinker through an existing training or evaluation recipe with BACKEND=tinker")
    root = Path(__file__).resolve().parents[2]
    layers = [OmegaConf.load(root / "configs" / f"{name}.yaml") for name in ("base", mode)]
    options = OmegaConf.from_dotlist([arg.lstrip("+") for arg in overrides])
    layers.append(OmegaConf.load(options.tinker.model_config))
    for layer in layers:
        layer.pop("defaults", None)
        layer.pop("hydra", None)
    config = OmegaConf.merge(*layers, options)
    config.tinker = OmegaConf.merge(
        {"rank": 32, "max_sessions": 64, "sampling_steps_ahead": 1},
        config.tinker,
    )
    if config.trainer.v1.sampler.max_inflight_sessions is not None:
        config.tinker.max_sessions = config.trainer.v1.sampler.max_inflight_sessions
    if not config.tinker.get("model_revision") or not config.tinker.get("renderer"):
        raise ValueError("the model recipe must supply Tinker's model revision and renderer")
    rollout = config.actor_rollout_ref.rollout
    if rollout.max_model_len < config.data.max_prompt_length + config.data.max_response_length:
        raise ValueError("max_model_len must accommodate the prompt and response budgets")
    if min(config.tinker.rank, config.tinker.max_sessions, rollout.n) < 1:
        raise ValueError("Tinker rank, session capacity and group size must be positive")
    if mode == "training" and config.data.train_batch_size < 1:
        raise ValueError("train_batch_size must be positive")
    os.environ.update(OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True))
    return config


def checkpoint_reference(path: str) -> tuple[str, Path | None]:
    """Resolve a Cookbook run or a previous PEAR manifest for initialization and export."""
    from tinker_cookbook.checkpoint_utils import get_last_checkpoint

    if path.startswith("tinker://"):
        return path, None
    root = Path(path)
    if root.is_file():
        root = root.parent
    for directory in (root, root / "ckpt"):
        checkpoint = get_last_checkpoint(str(directory))
        manifest = directory / "latest.json"
        if checkpoint is not None or manifest.is_file():
            model = checkpoint.state_path if checkpoint is not None else json.loads(manifest.read_text())["model_path"]
            config = directory / "training.yaml"
            return model, config if config.is_file() else directory.parent / "training.yaml"
    raise ValueError(f"no Tinker checkpoint found in {path}")
