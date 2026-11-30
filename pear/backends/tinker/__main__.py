"""Internal entry point selected by the existing recipes' BACKEND=tinker branch."""

from __future__ import annotations

import asyncio
import sys
from contextlib import closing
from pathlib import Path

import tinker
from omegaconf import OmegaConf
from tinker_cookbook.checkpoint_utils import get_last_checkpoint

from pear.utils.file_lock import FileLock
from pear.utils.file_utils import write_text_atomically

from .config import checkpoint_reference, load_config
from .runtime import PearDataset, SimulatorRuntime, make_renderer
from .train import evaluate, train


def model_reference(model: str, base_model: str) -> str | None:
    return None if model in (base_model, base_model.split(":")[0]) else checkpoint_reference(model)[0]


def main():
    mode, *overrides = sys.argv[1:]
    config = load_config(mode, overrides)
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with closing(FileLock(run_dir / "run.lock")):
        resuming = mode == "training" and get_last_checkpoint(config.trainer.default_local_dir) is not None
        if mode == "training" and not resuming and (Path(config.trainer.default_local_dir) / "latest.json").is_file():
            raise ValueError("this run uses the previous checkpoint format; start a new RUN with MODEL set to this run")
        model = None if resuming else model_reference(config.actor_rollout_ref.model.path, config.tinker.base_model)
        write_text_atomically(run_dir / f"{mode}.yaml", OmegaConf.to_yaml(config))
        with SimulatorRuntime(config) as runtime:
            if mode == "training":
                asyncio.run(train(config, runtime.tool_configs, model))
            else:
                dataset = PearDataset(config, runtime.tool_configs, make_renderer(config), evaluation=True)
                with tinker.ServiceClient() as service:
                    asyncio.run(evaluate(config, dataset, service, model))


if __name__ == "__main__":
    main()
