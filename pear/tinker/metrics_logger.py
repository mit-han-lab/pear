from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

from pear.utils.file_utils import write_text_durably
from pear.utils.logging_utils import get_logger

logger = get_logger(__name__, default_level="INFO")  # a run's steps belong to its log


class MetricsLogger:
    """A step's metrics sent to the backends trainer.logger names, as verl's trainer.logger does."""

    # "file" names metrics.jsonl, which the trainer writes whatever the list: a run resumes and is monitored from it
    BACKENDS = ("console", "file", "tensorboard", "wandb")
    # an optional backend's module, and the package that brings it
    MODULES = {"tensorboard": ("torch.utils.tensorboard", "tensorboard"), "wandb": ("wandb", "wandb")}
    TENSORBOARD_DIR_NAME = "tensorboard"  # under the run directory, a directory per experiment
    WANDB_ID_FILE_NAME = "wandb_id"  # under the run directory: the wandb run a resumed run continues

    def __init__(self, config: DictConfig, run_dir: Path) -> None:
        trainer = config.trainer
        self.backends = list(trainer.logger)
        unknown = [backend for backend in self.backends if backend not in self.BACKENDS]
        if unknown:
            raise ValueError(f"trainer.logger={self.backends}: {unknown} unknown, the backends are {self.BACKENDS}")
        modules = {backend: self._import(backend) for backend in self.MODULES if backend in self.backends}
        experiment_name = trainer.experiment_name or run_dir.name

        self._writer: Any = None  # tensorboard's SummaryWriter
        self._wandb: Any = None
        self._closers: list[Callable[[int], None]] = []  # the backends' ends, of the run's exit code, called once
        if "tensorboard" in modules:
            writer = modules["tensorboard"].SummaryWriter(str(run_dir / self.TENSORBOARD_DIR_NAME / experiment_name))
            self._writer = writer
            self._closers.append(lambda exit_code: writer.close())
        if "wandb" in modules:
            wandb = modules["wandb"]
            self._wandb = wandb
            wandb.init(
                project=trainer.project_name,
                name=experiment_name,
                dir=str(run_dir),
                config=OmegaConf.to_container(config, resolve=True),
                id=self._wandb_id(run_dir),
                resume="allow",
            )
            self._closers.append(lambda exit_code: wandb.finish(exit_code=exit_code))

    def log(self, metrics: dict[str, Any], step: int) -> None:
        """Sends a step's metrics to the backends: all of them to the console, their scalars to tensorboard and wandb."""
        if "console" in self.backends:
            logger.info("STEP %s", metrics)

        # nested values (rollout/by_task, rollout/end_reason) are skipped: metrics.jsonl keeps them whole
        scalars = {
            key: int(value) if isinstance(value, bool) else value
            for key, value in metrics.items()
            if isinstance(value, int | float) and math.isfinite(value)
        }
        try:
            if self._writer is not None:
                for key, value in scalars.items():
                    self._writer.add_scalar(key, value, step)
                self._writer.flush()
            if self._wandb is not None:
                self._wandb.log(scalars, step=step)
        except Exception as failure:  # a backend's failure is the backend's, never the run's end
            logger.warning("METRICS_BACKEND_FAILED step %d: %r", step, failure)

    def close(self, exit_code: int) -> None:
        """Flushes and closes the backends once, ``exit_code`` wandb's; a failure is logged, never raised."""
        closers, self._closers = self._closers, []
        self._writer = self._wandb = None

        for close in closers:
            try:
                close(exit_code)
            except Exception as failure:  # the run's outcome stands: its metrics.jsonl is written
                logger.warning("METRICS_BACKEND_CLOSE_FAILED: %r", failure)

    def _import(self, backend: str) -> Any:
        """The module of an optional backend, or an ImportError naming the package to install."""
        module_name, package = self.MODULES[backend]
        try:
            return importlib.import_module(module_name)
        except ImportError as failure:
            raise ImportError(
                f"trainer.logger has {backend}, which needs the {package} package of the tinker environment "
                f"(scripts/install.sh tinker), or drop {backend} from trainer.logger ({failure})"
            ) from None

    def _wandb_id(self, run_dir: Path) -> str:
        """The run directory's wandb run id: the one it was first given, so that a resumed run continues it."""
        id_file = run_dir / self.WANDB_ID_FILE_NAME
        if id_file.exists():
            return id_file.read_text().strip()

        run_id = uuid4().hex
        run_dir.mkdir(parents=True, exist_ok=True)
        write_text_durably(id_file, run_id)
        return run_id
