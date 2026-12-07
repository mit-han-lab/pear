import asyncio
import contextlib
import json
import types
from pathlib import Path
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from pear.tinker.evaluation import EmbodiedEvaluation
from pear.utils.system_utils import BYTES_PER_MIB
from tinker_rigs import RecordingServiceClient, RecordingTrainingClient, ScriptedRollout

EVAL_STEP = 40
# pear/eval/embodied.py's keys but its texts (input, output) and its num_turns (user turns too), then Tinker's own
RECORD_KEYS = {"step", "uid", "data_source", "score", "extra_fields", "task", "sampled_turns", "end_reason"} | {
    "response_tokens",
    "sampled_tokens",
    "prefill_tokens",
    "cached_prefill_tokens",
}


@pytest.fixture
def config(tmp_path) -> DictConfig:
    """An evaluation's config: one trajectory an episode, on an episode file of two tasks with two trials each."""
    episode_file = tmp_path / "episodes.json"
    episode_file.write_text(
        json.dumps(
            {
                "env_class": "tinker_rigs.ToyEnv",
                "data_source": "task",
                "env": {"task": ["push", "pull"], "trial": "0-1"},
            }
        )
    )

    return OmegaConf.create(
        {
            "run_dir": str(tmp_path / "run"),
            "model": {"name": "a/model", "checkpoint": None},
            "data": {"val_files": [str(episode_file)]},
            "rollout": {
                "n": 1,
                "sampling_clients": 1,
                "sampling_worker_restarts": 3,
                "sampling_worker_heartbeat_s": 10,
                "sampling_worker_stall_s": 300,
                "sampling_request_timeout_s": 2700,
                "sampling_worker_send_mb": 64,
            },
            "trainer": {"eval_step": EVAL_STEP},
        }
    )


class EvaluationRig:
    """An evaluation on a recording service client and a scripted rollout."""

    def __init__(self, config: DictConfig, script: list, service_client: Any = None) -> None:
        self.service_client = service_client or RecordingServiceClient()
        self.rollout = ScriptedRollout(script)
        self.evaluation = EmbodiedEvaluation(config)
        self.dump_dir = f"{config.run_dir}/{EmbodiedEvaluation.DUMP_DIR_NAME}"

    def play(self) -> None:
        asyncio.run(self.evaluation.play(self.service_client, self.rollout))

    def close(self) -> None:
        asyncio.run(self.evaluation._close(self.service_client, "success"))

    def records(self) -> list[dict]:
        with open(f"{self.dump_dir}/eval_{EVAL_STEP}.jsonl") as records_file:
            return [json.loads(line) for line in records_file]


def test_an_evaluation_records_every_episode_once_and_summarizes_them_by_data_source(config):
    evaluation_rig = EvaluationRig(config, [[True], [False], [True], [True]])

    evaluation_rig.play()

    records = evaluation_rig.records()
    assert len(records) == 4 and {record["step"] for record in records} == {EVAL_STEP}
    assert sorted(record["score"] for record in records) == [0.0, 1.0, 1.0, 1.0]
    # the record's keys exactly, and the reward's extra info as the agent loop fills it
    assert all(set(record) == RECORD_KEYS for record in records)
    assert all(set(record["extra_fields"]["reward_extra_info"]) == {"success", "done"} for record in records)
    assert all(
        record["extra_fields"]["episode"]["success"] == bool(record["score"]) and record["end_reason"] == "env"
        for record in records
    )
    with open(f"{evaluation_rig.dump_dir}/eval_{EVAL_STEP}_summary.json") as summary_file:
        summary = json.load(summary_file)
    assert (summary["step"], summary["episodes"], summary["score"]) == (EVAL_STEP, 4, 0.75)
    assert {source: by_source["episodes"] for source, by_source in summary["by_data_source"].items()} == {
        "pull": 2,
        "push": 2,
    }
    assert summary["end_reason"] == {"env": 4}


def test_an_evaluation_cancelled_under_way_winds_its_groups_down_before_it_ends(config):
    # past the script a group never ends: one episode recorded, three under way as the evaluation is cancelled
    evaluation_rig = EvaluationRig(config, [[True]])

    async def cancelled_play() -> list[int]:
        play = asyncio.ensure_future(
            evaluation_rig.evaluation.play(evaluation_rig.service_client, evaluation_rig.rollout)
        )
        records_path = Path(evaluation_rig.dump_dir) / f"eval_{EVAL_STEP}.jsonl"
        while not (records_path.exists() and records_path.read_text()):  # the first group recorded
            await asyncio.sleep(0)
        play.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await play
        return list(evaluation_rig.rollout.ended_indices)  # as the play ends, before asyncio.run cancels what is left

    ended_indices = asyncio.run(cancelled_play())

    assert sorted(ended_indices) == [0, 1, 2, 3] and sorted(evaluation_rig.rollout.cancelled_indices) == [1, 2, 3]
    assert len(evaluation_rig.records()) == 1


def test_the_base_model_s_weights_are_evaluated_without_a_checkpoint(config):
    evaluation_rig = EvaluationRig(config, [[True]] * 4)

    evaluation_rig.play()

    assert evaluation_rig.service_client.requests == [("create_sampling_client", {"base_model": "a/model"})]


def test_a_checkpoint_s_weights_are_evaluated_when_the_config_names_one(config):
    config.model.checkpoint = "tinker://run/sampler_weights/step_40"
    evaluation_rig = EvaluationRig(config, [[True]] * 4)

    evaluation_rig.play()

    assert evaluation_rig.service_client.requests == [
        ("create_sampling_client", {"model_path": "tinker://run/sampler_weights/step_40"})
    ]


def test_an_evaluation_with_a_failed_episode_keeps_its_records_and_writes_no_summary(config, tmp_path):
    summary_path = tmp_path / "run" / EmbodiedEvaluation.DUMP_DIR_NAME / f"eval_{EVAL_STEP}_summary.json"
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text("{}")  # of an earlier evaluation at the step
    evaluation_rig = EvaluationRig(config, [[True], RuntimeError("the service gave up"), [False], [True]])

    with pytest.raises(RuntimeError, match="3 of 4 trajectories finished"):
        evaluation_rig.play()

    assert len(evaluation_rig.records()) == 3
    assert not summary_path.exists()


HANDLE = "a sampler's handle"


class HandleServiceClient(RecordingServiceClient):
    """A recording service client whose sampling client has a handle."""

    def create_sampling_client(self, **arguments: Any) -> Any:
        self.requests.append(("create_sampling_client", arguments))

        return RecordingTrainingClient._answer(types.SimpleNamespace(get_sampler_handle=lambda: HANDLE))


class RecordingWorkers:
    """Sampling workers that record what they were made with, started on and closed with."""

    CLOSE_TIMEOUT_S = 5.0
    made: list["RecordingWorkers"] = []

    def __init__(self, n: int, **options: Any) -> None:
        self.n = n
        self.options = options
        self.starts: list[tuple[str, int]] = []
        self.close_timeouts: list[float] = []
        RecordingWorkers.made.append(self)

    async def start(self, handle: str, version: int) -> list[dict[str, Any]]:
        self.starts.append((handle, version))

        return []

    async def close(self, timeout_s: float) -> None:
        self.close_timeouts.append(timeout_s)


@pytest.fixture
def workers(monkeypatch) -> list[RecordingWorkers]:
    """The sampling workers a run makes, recorded in place of real ones."""
    RecordingWorkers.made = []
    monkeypatch.setattr("pear.tinker.run.SamplingWorkers", RecordingWorkers)

    return RecordingWorkers.made


def test_one_sampling_client_samples_every_group_in_the_evaluation_s_process(config, workers):
    evaluation_rig = EvaluationRig(config, [[True]] * 4)

    evaluation_rig.play()
    evaluation_rig.close()

    assert workers == [] and evaluation_rig.rollout.weights == ["a sampling client"] * 4
    assert evaluation_rig.service_client.close_statuses == ["success"]


def test_sampling_workers_sample_every_group_on_the_checkpoint_s_handle_and_end_with_the_run(config, workers):
    config.rollout.sampling_clients = 4
    config.model.checkpoint = "tinker://run/sampler_weights/step_40"
    evaluation_rig = EvaluationRig(config, [[True]] * 4, HandleServiceClient())

    evaluation_rig.play()

    assert len(workers) == 1 and workers[0].n == 4 and workers[0].starts == [(HANDLE, EVAL_STEP)]
    assert workers[0].options["send_budget_bytes"] == 64 * BYTES_PER_MIB
    assert evaluation_rig.rollout.weights == [workers[0]] * 4
    assert evaluation_rig.evaluation._sampler.get_sampler_handle() == HANDLE
    assert evaluation_rig.service_client.requests == [
        ("create_sampling_client", {"model_path": "tinker://run/sampler_weights/step_40"})
    ]
    evaluation_rig.close()
    assert workers[0].close_timeouts == [RecordingWorkers.CLOSE_TIMEOUT_S]
    assert evaluation_rig.service_client.close_statuses == ["success"]
