"""Internal entry point selected by the existing recipes' BACKEND=tinker branch."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import closing
from pathlib import Path

from omegaconf import OmegaConf

from pear.utils.file_lock import FileLock
from pear.utils.file_utils import write_text_atomically

from .config import load_config


def model_reference(model: str, base_model: str) -> str | None:
    if model in (base_model, base_model.split(":")[0]):
        return None
    if model.startswith("tinker://"):
        return model
    root = Path(model)
    manifest = root / "latest.json" if (root / "latest.json").exists() else root / "ckpt/latest.json"
    if not manifest.is_file():
        raise ValueError(
            "MODEL must be the service base model, a Tinker checkpoint, or a Tinker run/ckpt directory; "
            "Tinker cannot load local full-model PEAR weights"
        )
    return json.loads(manifest.read_text())["model_path"]


def main():
    mode, *overrides = sys.argv[1:]
    config = load_config(mode, overrides)
    resuming = mode == "training" and (Path(config.trainer.default_local_dir) / "latest.json").is_file()
    model = None if resuming else model_reference(config.actor_rollout_ref.model.path, config.tinker.base_model)
    import tinker

    from .runtime import PearDataset, SimulatorRuntime, make_renderer
    from .train import evaluate, train

    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with closing(FileLock(run_dir / "run.lock")):
        write_text_atomically(run_dir / f"{mode}.yaml", OmegaConf.to_yaml(config))
        renderer = make_renderer(config)
        runtime = SimulatorRuntime(config)
        dataset = PearDataset(config, runtime.tool_configs, evaluation=mode == "embodied")
        # The SDK uses TINKER_API_KEY or the credential saved by tinker auth login.
        with tinker.ServiceClient() as service, runtime:
            run = train if mode == "training" else evaluate
            asyncio.run(run(config, runtime, dataset, renderer, service, model))


if __name__ == "__main__":
    main()
