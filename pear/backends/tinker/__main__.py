"""Train PEAR episodes through Tinker Cookbook."""

from __future__ import annotations

import asyncio
import sys
from contextlib import closing
from pathlib import Path

from omegaconf import OmegaConf

from pear.utils.file_lock import FileLock
from pear.utils.file_utils import write_text_atomically

from .config import load_config
from .runtime import SimulatorRuntime
from .train import train


def main():
    config = load_config(sys.argv[1:])
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with closing(FileLock(run_dir / "run.lock")):
        write_text_atomically(run_dir / "training.yaml", OmegaConf.to_yaml(config))
        with SimulatorRuntime(config) as runtime:
            asyncio.run(train(config, runtime.tool_configs))


if __name__ == "__main__":
    main()
