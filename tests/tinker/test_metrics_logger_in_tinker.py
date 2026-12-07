import asyncio
import contextlib
import json
import math
import sys
import types
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ConfigAttributeError

from pear.tinker.async_trainer import AsyncTrainer
from pear.tinker.metrics_logger import MetricsLogger
from pear.tinker.run import TinkerRun

# a step's metrics as a trainer records them: scalars, a flag, a value not finite and nested counts
METRICS = {
    "step": 3,
    "rollout/success": 0.25,
    "rollout/kept_groups": 2,
    "async/is_resumed": True,
    "update/grad_norm": math.nan,
    "rollout/end_reason": {"done": 4},
    "rollout/by_task": {"push": {"groups": 2, "kept": 1, "success": 0.5}},
    "schedule/suite_counts": [1, 2],
}
SCALARS = {"step": 3, "rollout/success": 0.25, "rollout/kept_groups": 2, "async/is_resumed": 1}


class FakeSummaryWriter:
    """torch.utils.tensorboard's SummaryWriter, recording what it is given."""

    def __init__(self, log_dir: str) -> None:
        self.log_dir = log_dir
        self.scalars: list[tuple[str, Any, int]] = []
        self.close_n = 0

    def add_scalar(self, key: str, value: Any, step: int) -> None:
        self.scalars.append((key, value, step))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.close_n += 1


class FakeWandb(types.ModuleType):
    """The wandb module, recording its runs' starts, logs and ends."""

    def __init__(self) -> None:
        super().__init__("wandb")
        self.inits: list[dict[str, Any]] = []
        self.logs: list[tuple[dict[str, Any], int]] = []
        self.exit_codes: list[int] = []

    def init(self, **arguments: Any) -> None:
        self.inits.append(arguments)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        self.logs.append((metrics, step))

    def finish(self, exit_code: int) -> None:
        self.exit_codes.append(exit_code)


class Backends:
    """Fake tensorboard and wandb modules in sys.modules, and the writers made of them."""

    def __init__(self, monkeypatch) -> None:
        self.writers: list[FakeSummaryWriter] = []
        self.wandb = FakeWandb()
        tensorboard = types.ModuleType("torch.utils.tensorboard")
        tensorboard.SummaryWriter = self._writer
        monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", tensorboard)
        monkeypatch.setitem(sys.modules, "wandb", self.wandb)

    def _writer(self, log_dir: str) -> FakeSummaryWriter:
        writer = FakeSummaryWriter(log_dir)
        self.writers.append(writer)
        return writer


@pytest.fixture
def backends(monkeypatch) -> Backends:
    return Backends(monkeypatch)


class LoggerConfig:
    """What a MetricsLogger reads of a run's config, one value interpolated."""

    @staticmethod
    def of(backends: list[str], experiment_name: str | None = None) -> DictConfig:
        return OmegaConf.create(
            {
                "model": {"name": "a/model"},
                "base_model": "${model.name}",
                "trainer": {"logger": backends, "project_name": "pear", "experiment_name": experiment_name},
            }
        )


@pytest.fixture
def config(tmp_path) -> DictConfig:
    """A training's config, as the async trainer's tests have it."""
    episode_file = tmp_path / "episodes.json"
    episode_file.write_text(
        json.dumps(
            {"env_class": "tinker_rigs.ToyEnv", "data_source": "task", "env": {"task": ["push"], "seed": "0-99"}}
        )
    )

    return OmegaConf.create(
        {
            "run_dir": str(tmp_path / "run"),
            "model": {"name": "a/model", "lora_rank": 16, "max_context": 65536, "checkpoint": None},
            "data": {"train_files": [str(episode_file)], "train_batch_size": 2, "seed": 0, "suite_weights": None},
            "rollout": {"n": 2, "max_inflight_sessions": 4, "sampling_clients": 1},
            "algorithm": {
                "filter_groups": True,
                "max_sample_age_s": 12 * 3600,
                "adv_estimator": "grpo",
                "length_penalty_coeff": None,
            },
            "trainer": {
                "total_training_steps": 2,
                "keep_every": 0,
                "keep_early_every": 0,
                "keep_early_until": 0,
                "max_update_interval_s": None,
                "logger": ["console", "file"],
                "project_name": "pear",
                "experiment_name": None,
            },
            "async_rollout": {"max_staleness": 4, "max_waiting_groups": None},
        }
    )


def test_an_unknown_backend_is_refused_at_the_start(tmp_path, backends):
    with pytest.raises(ValueError, match="mlflow"):
        MetricsLogger(LoggerConfig.of(["console", "mlflow"]), tmp_path / "run")


def test_a_config_without_trainer_logger_is_refused(tmp_path, backends):
    with pytest.raises(ConfigAttributeError):
        MetricsLogger(OmegaConf.create({"trainer": {}}), tmp_path / "run")


def test_the_experiment_is_named_after_the_run_directory_by_default(tmp_path, backends):
    MetricsLogger(LoggerConfig.of(["tensorboard", "wandb"]), tmp_path / "run_a")
    MetricsLogger(LoggerConfig.of(["tensorboard", "wandb"], experiment_name="named"), tmp_path / "run_b")

    assert [writer.log_dir for writer in backends.writers] == [
        str(tmp_path / "run_a" / "tensorboard" / "run_a"),
        str(tmp_path / "run_b" / "tensorboard" / "named"),
    ]
    assert [init["name"] for init in backends.wandb.inits] == ["run_a", "named"]


def test_tensorboard_and_wandb_get_the_finite_scalars_only_nested_values_skipped(tmp_path, backends):
    metrics_logger = MetricsLogger(LoggerConfig.of(["tensorboard", "wandb"]), tmp_path / "run")

    metrics_logger.log(dict(METRICS), 3)

    [writer] = backends.writers
    assert writer.scalars == [(key, value, 3) for key, value in SCALARS.items()]
    assert backends.wandb.logs == [(SCALARS, 3)]
    assert type(backends.wandb.logs[0][0]["async/is_resumed"]) is int


def test_wandb_starts_with_the_resolved_config_and_a_run_id_a_resume_keeps(tmp_path, backends):
    config = LoggerConfig.of(["wandb"])

    MetricsLogger(config, tmp_path / "run")
    MetricsLogger(config, tmp_path / "run")  # the run resumed in its directory
    MetricsLogger(config, tmp_path / "other_run")

    first, resumed, other = backends.wandb.inits
    assert {key: first[key] for key in ("project", "name", "dir", "resume")} == {
        "project": "pear",
        "name": "run",
        "dir": str(tmp_path / "run"),
        "resume": "allow",
    }
    assert first["config"]["base_model"] == "a/model"
    assert resumed["id"] == first["id"] != other["id"]


def test_close_ends_each_backend_once_and_a_failing_end_does_not_raise(tmp_path, backends, monkeypatch):
    metrics_logger = MetricsLogger(LoggerConfig.of(["tensorboard", "wandb"]), tmp_path / "run")

    def finish(exit_code: int) -> None:
        backends.wandb.exit_codes.append(exit_code)
        raise ConnectionError("the wandb service is gone")

    monkeypatch.setattr(backends.wandb, "finish", finish)

    metrics_logger.close(1)
    metrics_logger.close(0)

    assert (backends.writers[0].close_n, backends.wandb.exit_codes) == (1, [1])


@pytest.mark.parametrize(("backend", "module"), [("tensorboard", "torch.utils.tensorboard"), ("wandb", "wandb")])
def test_a_backend_whose_package_is_missing_fails_at_the_start_naming_it(tmp_path, monkeypatch, backend, module):
    monkeypatch.setitem(sys.modules, module, None)  # an import of it raises ImportError

    with pytest.raises(ImportError, match=rf"needs the {backend} package .*\(scripts/install.sh tinker\)"):
        MetricsLogger(LoggerConfig.of(["console", backend]), tmp_path / "run")


def test_metrics_jsonl_is_the_same_with_tensorboard_and_wandb_on(config, tmp_path, backends):
    lines = []
    for backend_names in (["console", "file"], ["console", "file", "tensorboard", "wandb"]):
        config.trainer.logger = backend_names
        config.run_dir = str(tmp_path / f"run_{len(backend_names)}")
        trainer = AsyncTrainer(config)
        trainer.run_dir.mkdir(exist_ok=True)  # wandb's run id is written in it at the start
        trainer.metrics_logger = MetricsLogger(config, trainer.run_dir)  # as _play opens it
        trainer.step = 3

        trainer._record(dict(METRICS, step=None))

        [line] = (trainer.run_dir / "metrics.jsonl").read_text().splitlines()
        lines.append({key: value for key, value in json.loads(line).items() if key != "process/max_rss_gb"})

    assert lines[0] == lines[1]
    assert lines[0]["rollout/by_task"] == METRICS["rollout/by_task"]
    assert backends.wandb.logs[0][1] == 3


@pytest.mark.parametrize(
    ("end", "exit_code"), [(None, 0), (RuntimeError("the run failed"), 1), (asyncio.CancelledError(), 1)]
)
def test_the_run_s_play_opens_the_backends_and_closes_them_after_the_session_however_it_ends(
    config, backends, monkeypatch, end, exit_code
):
    config.trainer.logger = ["wandb"]
    trainer = AsyncTrainer(config)
    backend_states = []  # the backends' closes as the run's play (and its session's close) ends

    async def play(run) -> None:
        backend_states.append(list(backends.wandb.exit_codes))
        if end is not None:
            raise end

    monkeypatch.setattr(TinkerRun, "_play", play)

    with contextlib.suppress(RuntimeError, asyncio.CancelledError):
        asyncio.run(trainer._play())

    assert (backend_states, backends.wandb.exit_codes) == ([[]], [exit_code])
