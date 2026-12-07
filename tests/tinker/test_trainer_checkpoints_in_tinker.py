import asyncio
import json
import types
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from pear.tinker import trainer as trainer_module
from pear.tinker.async_trainer import AsyncTrainer
from pear.tinker.metrics_logger import MetricsLogger
from pear.tinker.update import ReinforceUpdate
from pear.utils.system_utils import BYTES_PER_GB
from tinker_rigs import RecordingRestClient, RecordingServiceClient, RecordingTrainingClient, ScriptedRollout

MIXED = [True, False]  # a group with signal


@pytest.fixture
def config(tmp_path) -> DictConfig:
    """A training's config: two groups with signal a step, groups of two, on an episode file of 100 episodes."""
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
                "logger": ["console", "file"],
                "project_name": "pear",
                "experiment_name": None,
                "total_training_steps": 2,
                "keep_every": 0,
                "keep_early_every": 0,
                "keep_early_until": 0,
                "max_update_interval_s": None,
            },
            "async_rollout": {"max_staleness": 4, "max_waiting_groups": None},
        }
    )


class Run:
    """A training on recording clients, a scripted rollout and an update that only counts its calls."""

    def __init__(self, config: DictConfig, monkeypatch, script: list) -> None:
        self.service_client = RecordingServiceClient()
        self.training_client = self.service_client.training_client
        self.rollout = ScriptedRollout(script)
        self.updated_group_ns: list[int] = []
        self.trainer = AsyncTrainer(config)
        self.trainer.metrics_logger = MetricsLogger(config, self.trainer.run_dir)  # as _play opens it
        monkeypatch.setattr(ReinforceUpdate, "__init__", lambda update, config: None)
        monkeypatch.setattr(ReinforceUpdate, "apply", self.apply)

    async def apply(self, training_client: RecordingTrainingClient, groups: list, staleness: list) -> dict:
        self.updated_group_ns.append(len(groups))
        return {"update/pg_loss": 0.5}

    def play(self) -> None:
        asyncio.run(self.trainer.play(self.service_client, self.rollout))

    def saves(self) -> list[tuple]:
        return [arguments for request, arguments in self.training_client.requests if request == "save_state"]


def test_a_new_run_trains_a_new_adapter_of_the_base_model_step_by_step(config, monkeypatch, tmp_path):
    run = Run(config, monkeypatch, [MIXED] * 4)

    run.play()

    assert run.service_client.requests == [("create_lora_training_client", {"base_model": "a/model", "rank": 16})]
    assert run.updated_group_ns == [2, 2]
    # the weights of the start and of each update, saved for sampling
    assert run.training_client.sampling_client_n == 3
    metrics = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [(line["step"], line["rollout/kept_groups"], line["update/pg_loss"]) for line in metrics] == [
        (1, 2, 0.5),
        (2, 2, 0.5),
    ]


def test_a_run_starts_from_the_weights_its_config_names_on_the_config_s_model(config, monkeypatch):
    config.model.checkpoint = "tinker://earlier/weights/step_100"
    run = Run(config, monkeypatch, [MIXED] * 4)

    run.play()

    assert run.service_client.requests == [
        ("create_training_client_from_state", {"path": "tinker://earlier/weights/step_100", "base_model": "a/model"})
    ]


def test_a_run_starts_a_longer_context_model_from_a_shorter_one_s_weights(config, monkeypatch):
    # a later stage: the earlier stage's weights, trained on with the config's model (its longer context)
    config.model.checkpoint = "tinker://stage1/weights/keep_step_100"
    config.model.name = "a/model:peft:262144"
    run = Run(config, monkeypatch, [MIXED] * 4)

    run.play()

    assert run.service_client.requests == [
        (
            "create_training_client_from_state",
            {"path": "tinker://stage1/weights/keep_step_100", "base_model": "a/model:peft:262144"},
        )
    ]


def test_every_step_is_checkpointed_in_turn_into_one_of_two_rolling_checkpoints(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 3
    run = Run(config, monkeypatch, [MIXED] * 6)

    run.play()

    assert run.saves() == [("rolling_1", None, True), ("rolling_0", None, True), ("rolling_1", None, True)]
    state = json.loads((tmp_path / "run" / "ckpt" / "state.json").read_text())
    assert (state["step"], state["path"], state["schedule"]["fingerprint"]) == (
        3,
        "tinker://run/weights/rolling_1",
        run.trainer.schedule.fingerprint,
    )
    assert state["session_id"] == "session-1"  # the session it was written in: a resumed run's own is another


def test_a_checkpoint_that_stays_is_saved_with_the_weights_an_evaluation_samples_from(config, monkeypatch, tmp_path):
    config.trainer.keep_every = 2
    run = Run(config, monkeypatch, [MIXED] * 4)

    run.play()

    assert run.saves() == [("rolling_1", None, True), ("rolling_0", None, True), ("keep_step_2", None, False)]
    assert ("save_weights_for_sampler", ("keep_step_2", None)) in run.training_client.requests
    [kept] = [json.loads(line) for line in (tmp_path / "run" / "ckpt" / "kept.jsonl").read_text().splitlines()]
    state = json.loads((tmp_path / "run" / "ckpt" / "state.json").read_text())
    assert kept == {
        "step": 2,
        "from_path": "tinker://run/weights/rolling_0",  # the step's rolling checkpoint: its branch
        "state_path": "tinker://run/weights/keep_step_2",
        "sampler_path": "tinker://run/sampler_weights/keep_step_2",
        "state_bytes": RecordingRestClient.STATE_BYTES,
        "sampler_bytes": RecordingRestClient.SAMPLER_BYTES,
        # the run's state at the step on the kept weights: what a rollback writes to ckpt/state.json
        "state": {**state, "path": "tinker://run/weights/keep_step_2"},
    }
    # the kept step's metrics carry the checkpoint's sizes; the other step's none
    steps = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert steps[1]["ckpt/keep_state_gb"] == RecordingRestClient.STATE_BYTES / BYTES_PER_GB
    assert steps[1]["ckpt/keep_sampler_gb"] == RecordingRestClient.SAMPLER_BYTES / BYTES_PER_GB
    assert not any(key.startswith("ckpt/") for key in steps[0])


def test_a_step_reports_the_driver_s_peak_memory_in_gb(config, monkeypatch, tmp_path):
    # Linux reports the peak in KiB
    monkeypatch.setattr(trainer_module.resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=2_000_000))

    Run(config, monkeypatch, [MIXED] * 4).play()

    metrics = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert [step["process/max_rss_gb"] for step in metrics] == [pytest.approx(2.048)] * 2


class InterruptedTrainingClient(RecordingTrainingClient):
    """A training client whose ``cut_at``-th save (from 1; None: none) never answers: the run is killed there."""

    def __init__(self, cut_at: int | None, run_id: str = "run") -> None:
        super().__init__(run_id=run_id)
        self.cut_at = cut_at
        self.save_n = 0

    def save_state(self, name: str, ttl_seconds: int | None = None, overwrite: bool = False) -> Any:
        self._cut()
        return super().save_state(name, ttl_seconds, overwrite)

    def save_weights_for_sampler(self, name: str, ttl_seconds: int | None = None) -> Any:
        self._cut()
        return super().save_weights_for_sampler(name, ttl_seconds)

    def _cut(self) -> None:
        self.save_n += 1
        if self.save_n == self.cut_at:
            raise asyncio.CancelledError  # the kill, as this save is under way


class TestCheckpointInterruption:
    KEEP_EVERY = 2  # a checkpoint that stays every this many steps: the run's trainer.keep_every
    KEPT_STEP = 2  # a step that keeps its checkpoint
    LATER_KEPT_STEP = 4
    # a kept step's saves, in order: its rolling state (then state.json), its kept state, its kept sampler weights
    ROLLING_SAVE, KEPT_STATE_SAVE, KEPT_SAMPLER_SAVE = 1, 2, 3
    KEPT_STEPS_TO_40 = [2, 4, 6, 8, 10, 15, 20, 25, 30, 35, 40]  # every 2 steps up to 10, every 5 after

    @pytest.fixture
    def trainer(self, config):
        config.trainer.keep_every = self.KEEP_EVERY

        return lambda: AsyncTrainer(config)

    def kept_lines(self, tmp_path) -> list[str]:
        kept_file = tmp_path / "run" / "ckpt" / AsyncTrainer.KEPT_FILE_NAME
        return kept_file.read_text().splitlines() if kept_file.exists() else []

    def kept(self, tmp_path) -> list[dict]:
        return [json.loads(line) for line in self.kept_lines(tmp_path)]  # every line whole, or this fails

    @staticmethod
    def resume(trainer) -> tuple[AsyncTrainer, RecordingServiceClient]:
        resumed_trainer = trainer()
        service_client = RecordingServiceClient()
        asyncio.run(resumed_trainer._training_client(service_client))
        return resumed_trainer, service_client

    def save_then_resume(self, trainer, cut_at: int | None) -> tuple[AsyncTrainer, RecordingServiceClient]:
        """Saves the step before the kept one whole, the kept one cut at its ``cut_at``-th save, then resumes."""
        killed_trainer = trainer()
        killed_trainer.checkpoint_dir.mkdir(parents=True)  # as the run's play makes it
        killed_trainer.step = self.KEPT_STEP - 1
        asyncio.run(killed_trainer._save(RecordingTrainingClient()))
        killed_trainer.step = self.KEPT_STEP

        if cut_at is None:
            asyncio.run(killed_trainer._save(InterruptedTrainingClient(cut_at)))
        else:
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(killed_trainer._save(InterruptedTrainingClient(cut_at)))

        return self.resume(trainer)

    def test_a_run_killed_before_its_step_s_state_resumes_from_the_step_before(self, trainer, tmp_path):
        resumed_trainer, service_client = self.save_then_resume(trainer, self.ROLLING_SAVE)

        assert resumed_trainer.step == self.KEPT_STEP - 1  # the kept step is taken again, and keeps its checkpoint
        assert self.kept(tmp_path) == [] and service_client.training_client.requests == []

    @pytest.mark.parametrize("cut_at", [KEPT_STATE_SAVE, KEPT_SAMPLER_SAVE])
    def test_a_run_killed_before_its_kept_checkpoint_is_listed_completes_it_as_it_resumes(
        self, trainer, tmp_path, cut_at
    ):
        resumed_trainer, service_client = self.save_then_resume(trainer, cut_at)

        assert resumed_trainer.step == self.KEPT_STEP
        [kept] = self.kept(tmp_path)
        assert kept["step"] == self.KEPT_STEP
        # of the resumed weights, which are the step's, under a name of its own
        name = kept["state_path"].rsplit("/", 1)[1]
        assert name.startswith(f"keep_step_{self.KEPT_STEP}_resumed_")
        assert kept["sampler_path"] == f"tinker://run/sampler_weights/{name}"
        # its state goes back to the kept weights, written in the resumed run's session
        assert kept["state"]["path"] == kept["state_path"] and kept["state"]["step"] == self.KEPT_STEP
        assert kept["state"]["session_id"] == resumed_trainer.session_id
        assert [request for request, _ in service_client.training_client.requests] == [
            "save_state",
            "save_weights_for_sampler",
        ]

    def test_a_run_whose_kept_checkpoint_is_listed_resumes_without_saving_it_again(self, trainer, tmp_path):
        resumed_trainer, service_client = self.save_then_resume(trainer, None)

        assert resumed_trainer.step == self.KEPT_STEP
        assert [kept["state_path"] for kept in self.kept(tmp_path)] == [
            f"tinker://run/weights/keep_step_{self.KEPT_STEP}"
        ]
        assert service_client.training_client.requests == []

    def test_a_whole_last_line_without_its_newline_counts_and_the_next_one_is_a_line_of_its_own(
        self, trainer, tmp_path
    ):
        self.save_then_resume(trainer, None)
        kept_file = tmp_path / "run" / "ckpt" / AsyncTrainer.KEPT_FILE_NAME
        kept_file.write_text(kept_file.read_text().rstrip("\n"))

        later_trainer, service_client = self.resume(trainer)  # listed: nothing saved again
        later_trainer.step = self.LATER_KEPT_STEP
        asyncio.run(later_trainer._save(RecordingTrainingClient()))

        assert service_client.training_client.requests == []
        assert [kept["step"] for kept in self.kept(tmp_path)] == [self.KEPT_STEP, self.LATER_KEPT_STEP]

    @pytest.mark.parametrize(
        ("keep_every", "keep_early_every", "keep_early_until", "kept_steps"),
        [
            (5, 2, 10, KEPT_STEPS_TO_40),
            (2, 0, 0, list(range(2, 41, 2))),  # a smoke run's: every 2 steps
            (0, 0, 0, []),
        ],
    )
    def test_the_steps_a_run_keeps_follow_its_early_and_later_intervals(
        self, config, keep_every, keep_early_every, keep_early_until, kept_steps
    ):
        config.trainer.keep_every = keep_every
        config.trainer.keep_early_every = keep_early_every
        config.trainer.keep_early_until = keep_early_until
        trainer = AsyncTrainer(config)

        steps = []
        for step in range(1, 41):
            trainer.step = step
            if trainer._keeps_step():
                steps.append(step)

        assert steps == kept_steps

    def rolled_back_to(self, trainer, tmp_path, step: int) -> None:
        """An old branch (run "old") saved steps 1 to 4, keeping 2 and 4; then the run goes back to its keep of
        ``step`` by writing that keep's recorded state as ckpt/state.json."""
        old_branch = trainer()
        old_branch.checkpoint_dir.mkdir(parents=True)
        for old_step in range(1, self.LATER_KEPT_STEP + 1):
            old_branch.step = old_step
            asyncio.run(old_branch._save(RecordingTrainingClient(run_id="old")))
        [kept] = [record for record in self.kept(tmp_path) if record["step"] == step]
        (tmp_path / "run" / "ckpt" / AsyncTrainer.STATE_FILE_NAME).write_text(json.dumps(kept["state"]))

    def test_a_rolled_back_branch_completes_its_own_keep_though_an_older_branch_kept_the_step(self, trainer, tmp_path):
        self.rolled_back_to(trainer, tmp_path, self.KEPT_STEP)
        new_branch = trainer()
        new_branch.step = self.LATER_KEPT_STEP - 1
        asyncio.run(new_branch._save(RecordingTrainingClient(run_id="new")))
        new_branch.step = self.LATER_KEPT_STEP
        with pytest.raises(asyncio.CancelledError):  # killed after the step's state, before its keep
            asyncio.run(new_branch._save(InterruptedTrainingClient(self.KEPT_STATE_SAVE, run_id="new")))

        resumed_trainer, service_client = self.resume(trainer)

        assert resumed_trainer.step == self.LATER_KEPT_STEP
        assert [request for request, _ in service_client.training_client.requests] == [
            "save_state",
            "save_weights_for_sampler",
        ]
        kept = [record for record in self.kept(tmp_path) if record["step"] == self.LATER_KEPT_STEP]
        assert [record["from_path"] for record in kept] == [
            "tinker://old/weights/rolling_0",
            "tinker://new/weights/rolling_0",
        ]

    def test_a_run_resumed_from_a_keep_saves_that_keep_no_second_time(self, trainer, tmp_path):
        self.rolled_back_to(trainer, tmp_path, self.KEPT_STEP)

        resumed_trainer, service_client = self.resume(trainer)

        assert resumed_trainer.step == self.KEPT_STEP
        assert service_client.requests == [
            ("create_training_client_from_state_with_optimizer", {"path": "tinker://old/weights/keep_step_2"})
        ]
        assert service_client.training_client.requests == []

    def test_a_kept_save_the_service_refuses_ends_the_run_and_the_resumed_run_completes_it(self, trainer, tmp_path):
        class RefusingKeep(RecordingTrainingClient):
            def save_weights_for_sampler(self, name: str, ttl_seconds: int | None = None) -> Any:
                return self._refuse(RuntimeError("the service refused the save"))

        refused_trainer = trainer()
        refused_trainer.checkpoint_dir.mkdir(parents=True)
        refused_trainer.step = self.KEPT_STEP

        with pytest.raises(RuntimeError, match="refused the save"):  # not skipped: the run ends on it
            asyncio.run(refused_trainer._save(RefusingKeep()))
        assert self.kept(tmp_path) == []
        resumed_trainer, service_client = self.resume(trainer)

        [kept] = self.kept(tmp_path)
        assert kept["step"] == self.KEPT_STEP and resumed_trainer.step == self.KEPT_STEP
        assert [request for request, _ in service_client.training_client.requests] == [
            "save_state",
            "save_weights_for_sampler",
        ]

    def test_a_size_the_service_does_not_tell_is_logged_and_the_checkpoint_still_listed(
        self, trainer, tmp_path, caplog
    ):
        class Unlisting:
            async def list_checkpoints_async(self, training_run_id: str) -> Any:
                raise ConnectionError("the listing is down")

        kept_trainer = trainer()
        kept_trainer.checkpoint_dir.mkdir(parents=True)
        kept_trainer.rest_client = Unlisting()
        kept_trainer.step = self.KEPT_STEP

        asyncio.run(kept_trainer._save(RecordingTrainingClient()))

        [kept] = self.kept(tmp_path)
        assert kept["state_path"] == f"tinker://run/weights/keep_step_{self.KEPT_STEP}"
        assert (kept["state_bytes"], kept["sampler_bytes"], kept_trainer.kept_metrics) == (None, None, {})
        assert "KEPT_SIZE_UNKNOWN" in caplog.text
