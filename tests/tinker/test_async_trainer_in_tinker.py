import asyncio
import gc
import json
import logging
import signal
import time
import weakref

import pytest
from omegaconf import DictConfig, OmegaConf

from fake_sampling import BAD_REQUEST
from pear.monitor.driver_log import DriverLog
from pear.tinker.async_trainer import AsyncTrainer, GroupBuffer, _Slot
from pear.tinker.exceptions import SamplingSessionRefused, SamplingWorkerLost
from pear.tinker.metrics_logger import MetricsLogger
from pear.tinker.rollout import SamplingWeights
from pear.tinker.run import TinkerRun
from pear.tinker.sampling_workers import SamplingWorkersBroken
from pear.tinker.schedule import ScheduledEpisode
from pear.tinker.trainer import NoProgress
from pear.tinker.update import ReinforceUpdate
from tinker_rigs import (
    PLAY_TIMEOUT_S,
    SELF_CANCEL,
    RecordingServiceClient,
    RecordingTrainingClient,
    ScriptedRollout,
    StandIns,
)

MIXED, FAILED, DONE = [True, False], [False, False], [True, True]  # a group with signal, and the two without
TICK = 0.01  # seconds: a scripted group that takes k ticks finishes after the ones that take fewer
NEVER = 1000 * TICK  # a group still sampling when the run ends


@pytest.fixture
def config(tmp_path) -> DictConfig:
    """An async training's config: two groups with signal a step, groups of two, eight sessions (four group slots)."""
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
            "rollout": {"n": 2, "max_inflight_sessions": 8, "sampling_clients": 1},
            "algorithm": {
                "filter_groups": True,
                "max_sample_age_s": 12 * 3600,
                "loss_agg_mode": "token-mean",
                "adv_estimator": "grpo",
                "length_penalty_coeff": None,
            },
            "optim": {"learning_rate": 2e-5},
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
            # the waiting groups' limit far above the four slots: the tests of the limit set their own
            "async_rollout": {"max_staleness": 4, "max_waiting_groups": 64},
        }
    )


class Run:
    """An async training on recording clients, a scripted rollout and an update that records what it trains."""

    def __init__(
        self, config: DictConfig, monkeypatch, script: list, update_s: float = 0.0, session_id: str = "session-1"
    ) -> None:
        self.service_client = RecordingServiceClient(session_id)
        self.training_client = self.service_client.training_client
        self.rollout = ScriptedRollout(script)
        self.update_s = update_s  # how long an update takes, while the slots keep sampling
        self.updates: list[list[str]] = []  # the uids of each update's groups
        self.staleness: list[list[int]] = []  # each update's groups' staleness, as the trainer gave it
        self.episodes_at_update: list[int] = []  # the groups started by the time of each update
        self.trainer = AsyncTrainer(config)
        self.trainer.metrics_logger = MetricsLogger(config, self.trainer.run_dir)  # as _play opens it
        monkeypatch.setattr(ReinforceUpdate, "apply", self.apply)

    async def apply(self, training_client: RecordingTrainingClient, groups: list, staleness: list) -> dict:
        self.updates.append([group[0].uid for group in groups])
        self.staleness.append(staleness)
        await asyncio.sleep(0)  # the groups started for the slots freed so far begin to sample
        self.episodes_at_update.append(len(self.rollout.episodes))
        await asyncio.sleep(self.update_s)
        return {"update/pg_loss": 0.5}

    def play(self, timeout_s: float | None = None) -> None:
        asyncio.run(asyncio.wait_for(self.trainer.play(self.service_client, self.rollout), timeout_s))

    def metrics(self, tmp_path) -> list[dict]:
        return [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]


def test_as_many_groups_sample_at_once_as_the_sessions_take(config):
    assert AsyncTrainer(config).slot_n == 8 // 2


def test_sampling_never_waits_a_finished_group_frees_its_slot_at_once_kept_or_not(config, monkeypatch, tmp_path):
    # four slots; the fourth group finishes first, the second without signal, the third next
    script = [(MIXED, 3 * TICK), (FAILED, TICK), (MIXED, 2 * TICK), (MIXED, 0)]
    run = Run(config, monkeypatch, script)
    config.trainer.total_training_steps = 1

    run.play()

    assert run.rollout.max_inflight_n == 4
    # the update takes the first two groups with signal to finish
    assert run.updates == [["group-4", "group-3"]]
    # by then each of the three groups that ended (two kept, one not) had freed its slot for a new group
    assert run.episodes_at_update == [4 + 3]
    [metrics] = run.metrics(tmp_path)
    assert (metrics["step"], metrics["async/staleness_mean"], metrics["async/staleness"]) == (1, 0.0, {"0": 2})


def test_a_step_s_metrics_have_each_task_s_groups_kept_groups_and_success(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 1
    run = Run(config, monkeypatch, [(MIXED, 0), (FAILED, 0), (MIXED, 0), (FAILED, 0)] + [(MIXED, NEVER)] * 8)

    run.play()

    # the scripted rollout files every group of the file's task under push/task_0
    [metrics] = run.metrics(tmp_path)
    assert metrics["rollout/by_task"] == {"push/task_0": {"groups": 4, "kept": 2, "success": pytest.approx(2 / 8)}}


def test_a_publish_retires_the_versions_no_group_under_way_samples_on(config, monkeypatch):
    retired = []
    monkeypatch.setattr(SamplingWeights, "retire", lambda weights, oldest: retired.append(oldest))
    buffer = GroupBuffer(None, None, config.algorithm, 0, None, None, None, {})
    episode = ScheduledEpisode("an.Env", {}, "source")

    buffer.publish("weights-0", 0)  # the first: nothing to retire
    buffer.tasks = {
        "group-a": _Slot(episode, 1, SamplingWeights("weights-1", 1)),
        "group-b": _Slot(episode, 2, SamplingWeights("weights-2", 2)),
    }
    buffer.publish("weights-3", 3)
    buffer.tasks = {}
    buffer.publish("weights-4", 4)

    assert retired == [1, 4]


def test_a_group_samples_on_the_version_it_was_issued_on_though_one_was_published_before_it_ran(config):
    rollout = ScriptedRollout([(MIXED, 0)])
    buffer = GroupBuffer(rollout, AsyncTrainer(config).schedule, config.algorithm, 1, None, None, None, {})

    async def scenario() -> None:
        buffer.publish("weights-0", 0)
        buffer.start()  # the group's task made, not yet run
        [first] = buffer.tasks
        buffer.publish("weights-1", 1)  # an update's weights published before it first runs
        await first
        for task in list(buffer.tasks):  # the next group, on version 1, is not this test's
            task.cancel()
        await asyncio.gather(*buffer.tasks, return_exceptions=True)

    asyncio.run(scenario())

    handed, (_, _, _, issued_on) = rollout.weights[0], rollout.episodes[0]
    assert (handed.version, handed.sampler) == (0, "weights-0") and issued_on == 0
    # the registered version is the one the group samples on
    [(version, _, _)] = buffer.waiting_groups
    assert version == 0


def test_groups_sampled_before_an_update_train_in_the_next_one_with_their_staleness(config, monkeypatch, tmp_path):
    # the third and the first group finish while the first update runs, issued on the first weights
    script = [(MIXED, 4 * TICK), (MIXED, 0), (MIXED, 4 * TICK), (MIXED, 0), *[(MIXED, NEVER)] * 8]
    run = Run(config, monkeypatch, script, update_s=8 * TICK)

    run.play()

    assert run.updates == [["group-2", "group-4"], ["group-1", "group-3"]]
    # the update hears each group's staleness, for the sampler's gap by staleness
    assert run.staleness == [[0, 0], [1, 1]]
    [first, second] = run.metrics(tmp_path)
    assert second["async/staleness_mean"] == 1.0 and second["async/staleness"] == {"1": 2}
    # every group so far was issued on the first weights: the slots refill as groups end, before the update publishes
    assert [step for *_, step in run.rollout.episodes[:6]] == [0] * 6
    assert first["time/update_s"] >= 8 * TICK


def test_a_finished_group_past_the_staleness_limit_is_dropped_one_under_way_starts_over(config, monkeypatch, tmp_path):
    config.async_rollout.max_staleness = 0  # a group trains only on the update after the one it was issued on
    # the first update takes groups 1 and 2; group 3 waits, finished; group 4 and the three groups that refilled
    # the ended slots are under way, all issued on the first weights
    script = [(MIXED, 0), (MIXED, 0), (MIXED, 0), (MIXED, NEVER), *[(MIXED, NEVER)] * 3, *[(MIXED, TICK)] * 8]
    run = Run(config, monkeypatch, script)

    run.play()

    [first, second] = run.metrics(tmp_path)
    assert run.updates[0] == ["group-1", "group-2"]
    # group 3, finished on the first weights, was too stale for the second update; the four under way started over
    # once the first update published, on its weights, the same episodes anew
    assert (second["async/stale_dropped"], second["async/stale_restarted"]) == (1, 4)
    restarted = run.rollout.episodes[7:11]
    assert [args for _, args, *_ in restarted] == [args for _, args, *_ in run.rollout.episodes[3:7]]
    assert [step for *_, step in restarted] == [1] * 4
    assert "group-3" not in run.updates[1]
    assert second["async/staleness"] == {"0": 2}


def test_a_failed_group_frees_its_slot_and_the_run_goes_on(config, monkeypatch, tmp_path):
    # the other slots' groups never end: only the failed group's slot, refilled, can sample the batch
    script = [RuntimeError("the service gave up")] + [(MIXED, NEVER)] * 3 + [(MIXED, 0)] * 2
    run = Run(config, monkeypatch, script)
    config.trainer.total_training_steps = 1

    run.play(timeout_s=PLAY_TIMEOUT_S)

    [metrics] = run.metrics(tmp_path)
    assert metrics["rollout/failed_groups"] == 1
    assert run.updates == [["group-5", "group-6"]]  # the failed group-1's slot, refilled twice


def test_every_slot_failing_in_a_row_ends_the_run(config, monkeypatch):
    run = Run(config, monkeypatch, [RuntimeError("no servers")] * 8)

    with pytest.raises(RuntimeError, match="4 groups in a row failed"):
        run.play()


def test_the_groups_in_flight_at_the_end_are_ended(config, monkeypatch):
    config.trainer.total_training_steps = 1
    run = Run(config, monkeypatch, [(MIXED, 0), (MIXED, 0)])  # the other slots' groups never finish

    run.play()

    assert run.updates == [["group-1", "group-2"]]
    # the two ended groups' slots refilled; the run ended every group under way rather than wait for it
    assert len(run.rollout.episodes) == 4 + 2


def test_an_async_run_checkpoints_every_step_and_resumes_from_its_last(config, monkeypatch, tmp_path):
    Run(config, monkeypatch, [(MIXED, 0)] * 4).play()
    config.trainer.total_training_steps = 3
    resumed_run = Run(config, monkeypatch, [(MIXED, 0)] * 2)

    resumed_run.play()

    assert resumed_run.service_client.requests == [
        ("create_training_client_from_state_with_optimizer", {"path": "tinker://run/weights/rolling_0"})
    ]
    assert len(resumed_run.updates) == 1
    # the resumed run's first groups are of the step it resumes at
    assert {step for *_, step in resumed_run.rollout.episodes[:2]} == {2}


class Schedule:
    """The schedule a buffer draws its episodes from: episode k is of env class "env", env args {"k": k}, data source
    "task"."""

    def __init__(self) -> None:
        self.taken = 0

    def take(self, n: int) -> list[ScheduledEpisode]:
        episodes = [ScheduledEpisode("env", {"k": self.taken + i}, "task") for i in range(n)]
        self.taken += n
        return episodes


class BufferRig:
    """A group buffer of a test's own, outside a trainer, and the event loop's turns it takes."""

    SLOT_N = 4
    SETTLE_TICKS = 5  # of the event loop: the groups started run up to their first wait

    @classmethod
    def of(cls, config, rollout, max_staleness=4, max_waiting=None) -> GroupBuffer:
        """A buffer of SLOT_N slots on a Schedule's episodes."""
        return GroupBuffer(rollout, Schedule(), config.algorithm, cls.SLOT_N, max_staleness, max_waiting, None, {})

    @classmethod
    async def settle(cls, ticks: int = SETTLE_TICKS) -> None:
        """Lets the event loop run ``ticks`` turns."""
        for _ in range(ticks):
            await asyncio.sleep(0)


def test_a_retired_group_whose_winding_down_fails_frees_no_second_slot_and_the_close_waits_for_it(config):
    # four groups under way, each failing as it is cancelled (its episodes' close raising)
    rollout = ScriptedRollout([(MIXED, NEVER)] * 4, fails_on_cancel=True)
    buffer = BufferRig.of(config, rollout, max_staleness=0)

    async def scenario():
        buffer.publish("weights 0", 0)
        for _ in range(4):
            buffer.fill()
        await BufferRig.settle()
        buffer.publish("weights 1", 1)  # all four too stale now: retired, and started anew
        await BufferRig.settle()
        under_way, retiring, failed = len(buffer.tasks), len(buffer.retiring_tasks), buffer.window.failed_n
        await buffer.close()
        # as the close returns: every group started has ended, the ones it cancelled included
        ended = sorted(rollout.ended_indices)
        return under_way, retiring, failed, ended

    under_way, retiring, failed, ended = asyncio.run(scenario())

    assert (under_way, retiring, failed) == (4, 0, 0)  # four slots still, no failure counted, the old ones ended
    assert rollout.cancelled_indices[:4] == [0, 1, 2, 3]
    assert len(rollout.episodes) == 4 + 4  # the restarts only: no slot refilled twice, not even by the close
    assert ended == list(range(8))
    assert not buffer.retiring_tasks and buffer.window.failed_n == 0


def test_at_most_max_waiting_groups_ever_wait_the_groups_under_way_counted_with_them(config):
    # four slots, at most two groups waiting and under way together; every group ends at once with signal
    seen = []
    rollout = ScriptedRollout(
        [(MIXED, 0)] * 12, on_return=lambda index: seen.append(len(buffer.waiting_groups) + len(buffer.tasks))
    )
    buffer = BufferRig.of(config, rollout, max_waiting=2)

    async def scenario():
        buffer.publish("weights 0", 0)
        buffer.start()
        await BufferRig.settle()
        full = (len(buffer.waiting_groups), len(buffer.tasks), buffer.paused_n)
        await buffer.take(0)  # the update takes one: a slot refills
        await BufferRig.settle()
        after_take = (len(buffer.waiting_groups), len(buffer.tasks), buffer.paused_n)
        await buffer.close()
        return full, after_take

    full, after_take = asyncio.run(scenario())

    # two started, ended and wait; the other two slots stay empty, and so do the two the ended ones freed
    assert full == (2, 0, 4)
    assert after_take == (2, 0, 4)  # the refilled slot's group ended at once and waits too
    assert seen and max(seen) <= 2  # never more than two waiting and under way, however the groups ended
    assert len(rollout.episodes) == 3


def test_the_groups_under_way_fill_the_room_before_any_waits(config):
    rollout = ScriptedRollout([(MIXED, NEVER)] * 8)
    buffer = BufferRig.of(config, rollout, max_waiting=3)

    async def scenario():
        buffer.publish("weights 0", 0)
        buffer.start()
        await BufferRig.settle()
        counts = (len(buffer.tasks), buffer.paused_n)
        await buffer.close()
        return counts

    assert asyncio.run(scenario()) == (3, 1)  # of four slots, three sample: the room of three


@pytest.mark.parametrize(
    "key, value",
    [
        ("max_waiting_groups", 0),
        ("max_waiting_groups", -2),
        ("max_staleness", -1),
        # a count, not a fraction: 0.5 is no slot rather than half of one
        ("max_waiting_groups", 0.5),
    ],
)
def test_an_async_run_takes_no_count_it_cannot_mean(config, key, value):
    config.async_rollout[key] = value

    with pytest.raises(ValueError, match=f"async_rollout.{key}={value}"):
        AsyncTrainer(config)


def test_the_tokens_of_groups_lost_to_staleness_are_counted(config, monkeypatch, tmp_path):
    config.async_rollout.max_staleness = 0
    script = [(MIXED, 0), (MIXED, 0), (MIXED, 0), (MIXED, NEVER), *[(MIXED, NEVER)] * 3, *[(MIXED, TICK)] * 8]
    run = Run(config, monkeypatch, script)

    run.play()

    [_, second] = run.metrics(tmp_path)
    sampled_per_group = 2 * StandIns.USAGE[0]  # two trajectories, billed as they start
    assert second["tokens/restarted_sampled"] == 4 * sampled_per_group
    assert second["tokens/restarted_prefill"] == 4 * 2 * StandIns.USAGE[1]
    assert second["tokens/stale_dropped_sampled"] == 1 * sampled_per_group


def test_a_resumed_run_samples_the_groups_under_way_and_waiting_again_first(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 1
    # groups 1 and 2 train; group 3 waits with signal; group 4 and the refills of 1 to 3 are under way at the end
    run = Run(config, monkeypatch, [(MIXED, 0), (MIXED, 0), (MIXED, 0), (MIXED, NEVER)])
    run.play()
    state = json.loads((tmp_path / "run" / "ckpt" / "state.json").read_text())
    started = [tuple(episode[:3]) for episode in run.rollout.episodes]
    pending = [tuple(episode) for episode in state["pending_episodes"]]

    assert len(pending) == 4 + 1  # four under way, one waiting
    assert sorted(map(str, pending)) == sorted(map(str, [started[i] for i in (3, 4, 5, 6, 2)]))

    config.trainer.total_training_steps = 2
    resumed_run = Run(config, monkeypatch, [(MIXED, 0)] * 8)
    resumed_run.play()

    first = [tuple(episode[:3]) for episode in resumed_run.rollout.episodes[:4]]
    assert first == pending[:4]  # reissued before the schedule's next, issued on the resumed step
    assert {step for *_, step in resumed_run.rollout.episodes[:4]} == {1}


def test_a_step_s_groups_are_not_held_while_the_next_step_s_are_awaited(config, monkeypatch):
    # the first update trains groups 1 and 2; group 5, a refill, ends while the second step waits for its groups
    script = [(MIXED, 0), (MIXED, 0), (MIXED, 3 * TICK), (MIXED, 3 * TICK), (FAILED, 2 * TICK), *[(MIXED, NEVER)] * 8]
    run = Run(config, monkeypatch, script)
    seen = {}

    def on_return(index):
        if index == 4:
            gc.collect()
            seen["first_batch"] = [ref() is not None for i in (0, 1) for ref in run.rollout.group_refs[i]]

    run.rollout.on_return = on_return
    run.play()

    assert run.updates[0] == ["group-1", "group-2"]
    assert seen["first_batch"] == [False] * 4


def test_a_group_dropped_for_staleness_is_not_held_while_the_next_is_awaited(config):
    rollout = ScriptedRollout([(MIXED, 0)] * 3 + [(MIXED, NEVER)] * 8)
    buffer = BufferRig.of(config, rollout, max_staleness=0)

    async def scenario():
        buffer.publish("weights 0", 0)
        for _ in range(3):
            buffer.fill()
        await BufferRig.settle()
        buffer.publish("weights 1", 1)
        waiting = [weakref.ref(trajectory) for item in buffer.waiting_groups for trajectory in item[2]]
        taking = asyncio.create_task(buffer.take(1))  # all three too stale: dropped, and the next awaited
        await BufferRig.settle()
        gc.collect()
        alive = [ref() is not None for ref in waiting]
        done = taking.done()
        taking.cancel()
        await buffer.close()
        return alive, done

    alive, done = asyncio.run(scenario())

    assert len(alive) == 3 * 2 and not done
    assert not any(alive)
    assert buffer.window.dropped_n == 3


def test_the_close_waits_for_the_groups_still_winding_down(config):
    # four groups retired by an update, each a while winding down (its episodes closing) as the run closes, longer
    # than the four under way then take to end
    rollout = ScriptedRollout([(MIXED, NEVER)] * 4, wind_down_s=lambda index: 10 * TICK if index < 4 else 0)
    buffer = BufferRig.of(config, rollout, max_staleness=0)

    async def scenario():
        buffer.publish("weights 0", 0)
        for _ in range(4):
            buffer.fill()
        await BufferRig.settle()
        buffer.publish("weights 1", 1)
        await BufferRig.settle()
        winding_down = len(buffer.retiring_tasks)
        await buffer.close()
        return winding_down, sorted(rollout.ended_indices), len(buffer.retiring_tasks)

    winding_down, ended, retiring = asyncio.run(scenario())

    assert winding_down == 4  # still winding down when the close began
    assert ended == list(range(8)) and retiring == 0  # the close returned once all eight had ended


def test_a_resumed_run_on_other_episodes_reissues_none_of_the_old_ones(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 1
    run = Run(config, monkeypatch, [(MIXED, 0), (MIXED, 0), (MIXED, 0), (MIXED, NEVER)])
    run.play()
    assert json.loads((tmp_path / "run" / "ckpt" / "state.json").read_text())["pending_episodes"]

    # a run resumed on other episode files
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps({"env_class": "tinker_rigs.ToyEnv", "data_source": "task", "env": {"task": ["pull"], "seed": "0-9"}})
    )
    config.data.train_files = [str(other)]
    config.trainer.total_training_steps = 2
    resumed_run = Run(config, monkeypatch, [(MIXED, 0)] * 8)
    resumed_run.play()

    assert resumed_run.trainer.pending_episodes == []
    assert {args["task"] for _, args, *_ in resumed_run.rollout.episodes} == {"pull"}


def test_a_group_whose_rollout_is_cancelled_from_within_fails_and_frees_its_slot(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 1
    # three of the four slots' groups cancelled by something under them (not by the buffer): each fails and its slot
    # takes the next group
    script = [asyncio.CancelledError()] * 3 + [(MIXED, 2 * TICK)] * 4 + [(MIXED, NEVER)] * 8
    run = Run(config, monkeypatch, script)

    run.play(timeout_s=PLAY_TIMEOUT_S)

    [metrics] = run.metrics(tmp_path)
    assert metrics["rollout/failed_groups"] == 3 and len(run.updates) == 1
    assert len(run.rollout.episodes) >= 4 + 3  # the three slots refilled


def test_every_slot_s_group_cancelled_from_within_ends_the_run_rather_than_waits(config, monkeypatch):
    run = Run(config, monkeypatch, [asyncio.CancelledError()] * 8)

    with pytest.raises(RuntimeError, match="4 groups in a row failed"):
        run.play(timeout_s=PLAY_TIMEOUT_S)


def test_groups_a_lost_sampling_worker_failed_end_no_run_a_broken_one_does(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 1
    # a worker's loss fails every group with a trajectory on it, every slot's here: it starts again, the run goes on
    loss = SamplingWorkerLost("sampling worker 0 (pid 1) exited with -9")
    run = Run(config, monkeypatch, [loss] * 6 + [(MIXED, 0)] * 8)
    run.play(timeout_s=PLAY_TIMEOUT_S)
    [metrics] = run.metrics(tmp_path)
    assert metrics["rollout/failed_groups"] == 6 and len(run.updates) == 1

    # past its restarts the workers are broken: the first group it fails ends the run
    config.run_dir = str(tmp_path / "broken")
    broken_run = Run(config, monkeypatch, [SamplingWorkersBroken("after 3 restarts")] + [(MIXED, 4 * TICK)] * 8)
    with pytest.raises(SamplingWorkersBroken):
        broken_run.play(timeout_s=PLAY_TIMEOUT_S)
    assert broken_run.updates == []


def test_a_group_older_than_the_sample_age_limit_is_dropped_before_the_update(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 1
    run = Run(config, monkeypatch, [(MIXED, 0)] * 3 + [(MIXED, NEVER)] * 8)
    # the first group's first turn sampled twice the age limit ago
    too_old_s = 2 * config.algorithm.max_sample_age_s
    run.rollout.sampled_at = lambda index: time.monotonic() - too_old_s if index == 0 else time.monotonic()

    run.play()

    assert run.trainer.max_sample_age_s == 12 * 3600
    assert run.updates == [["group-2", "group-3"]]
    [metrics] = run.metrics(tmp_path)
    assert metrics["rollout/expired_groups"] == 1
    assert metrics["tokens/expired_sampled"] == 2 * StandIns.USAGE[0]  # its two trajectories' tokens
    assert metrics["tokens/expired_prefill"] == 2 * StandIns.USAGE[1]


def test_a_group_that_ages_past_the_limit_while_its_batch_fills_is_dropped_right_before_the_update(
    config, monkeypatch, tmp_path
):
    config.algorithm.max_sample_age_s = 5 * TICK
    config.trainer.total_training_steps = 1
    # group 1 is young when the update takes it, past the limit by the time groups 2 and 3 end
    run = Run(config, monkeypatch, [(MIXED, 0), (MIXED, 10 * TICK), (MIXED, 10 * TICK)] + [(MIXED, NEVER)] * 8)

    run.play()

    assert run.updates == [["group-2", "group-3"]]
    [metrics] = run.metrics(tmp_path)
    assert metrics["rollout/expired_groups"] == 1


def test_a_sample_age_limit_is_seconds_more_than_0(config):
    config.algorithm.max_sample_age_s = 0
    with pytest.raises(ValueError, match="algorithm.max_sample_age_s=0"):
        AsyncTrainer(config)


def test_a_run_resumed_in_a_new_session_samples_the_old_session_s_groups_anew(config, monkeypatch, tmp_path):
    config.trainer.total_training_steps = 1
    # groups 1 and 2 train; group 3 waits with signal; group 4 and the refills of 1 to 3 are under way at the end
    Run(config, monkeypatch, [(MIXED, 0), (MIXED, 0), (MIXED, 0), (MIXED, NEVER)]).play()
    state = json.loads((tmp_path / "run" / "ckpt" / "state.json").read_text())
    assert state["session_id"] == "session-1"
    pending = [tuple(episode) for episode in state["pending_episodes"]]
    assert len(pending) == 5

    config.trainer.total_training_steps = 2
    resumed = Run(config, monkeypatch, [(MIXED, 0)] * 8, session_id="session-2")
    resumed.play()

    # none of what the first session sampled trains: its five groups are counted as dropped, and their episodes are
    # sampled anew, first, in the new session (the checkpoint now names it)
    [_, second] = resumed.metrics(tmp_path)
    assert second["resume/old_session_groups_dropped"] == 5
    assert [tuple(episode[:3]) for episode in resumed.rollout.episodes[:4]] == pending[:4]
    assert json.loads((tmp_path / "run" / "ckpt" / "state.json").read_text())["session_id"] == "session-2"


def test_the_close_waits_no_longer_than_its_limit_for_a_group_that_never_winds_down(config):
    # four groups under way; the first, once cancelled, never winds down (its episode's close hangs)
    rollout = ScriptedRollout([(MIXED, NEVER)] * 4, wind_down_s=lambda index: NEVER if index == 0 else 0.0)
    buffer = BufferRig.of(config, rollout)
    close_timeout_s = 20 * TICK

    async def scenario():
        buffer.publish("weights 0", 0)
        for _ in range(4):
            buffer.fill()
        await BufferRig.settle()
        started_at = time.monotonic()
        await asyncio.wait_for(buffer.close(timeout_s=close_timeout_s), PLAY_TIMEOUT_S)
        return time.monotonic() - started_at, len(buffer.retiring_tasks)

    closed_s, retiring_n = asyncio.run(scenario())

    assert closed_s < close_timeout_s + 10 * TICK  # its limit, not the stuck group's time
    assert retiring_n == 1 and sorted(rollout.ended_indices[:3]) == [
        1,
        2,
        3,
    ]  # the three others wound down; the stuck one is left


POISONED = {"kind": "BadRequestError", "status_code": BAD_REQUEST, "message": "This ServiceClient is poisoned."}


class Datum:
    """A stand-in of an update's datum, built of its groups, that a test can hold a weak reference to."""


class TestGroupFailures:
    def test_a_group_that_cancels_its_own_task_fails_and_frees_its_slot(self, config, monkeypatch, tmp_path):
        config.trainer.total_training_steps = 1
        # three of the four slots' groups cancel their own tasks: not the buffer's cancellation, so each fails
        script = [SELF_CANCEL] * 3 + [(MIXED, 2 * TICK)] * 4 + [(MIXED, NEVER)] * 8
        run = Run(config, monkeypatch, script)

        run.play(timeout_s=PLAY_TIMEOUT_S)

        [metrics] = run.metrics(tmp_path)
        assert metrics["rollout/failed_groups"] == 3 and len(run.updates) == 1
        assert len(run.rollout.episodes) >= 4 + 3  # the three slots refilled


class TestRunEnding:
    INTERVAL_S = 20 * TICK  # the most a test's run may go without an update
    AGE_LIMIT_S = 5 * TICK  # of a group a test's update trains
    WITHOUT_SIGNAL_N = 400  # groups without signal: far more than the interval sees end
    GROUP_SPACING_S = 7 * TICK  # between the ends of groups one after another: more than the age limit
    SPACED_GROUP_N = 40

    def test_a_sampling_refusal_that_ends_the_session_ends_the_run_at_once(self, config, monkeypatch):
        run = Run(config, monkeypatch, [SamplingSessionRefused(0, POISONED)] + [(MIXED, 4 * TICK)] * 8)

        with pytest.raises(SamplingSessionRefused):
            run.play(timeout_s=PLAY_TIMEOUT_S)

        assert run.updates == []  # the first refusal, not four failures in a row

    def test_a_refusal_ends_the_run_ahead_of_the_groups_that_wait(self, config):
        # three groups end with signal at once and wait; the first slot's next group meets the refusal
        rollout = ScriptedRollout([(MIXED, 0)] * 3 + [SamplingSessionRefused(0, POISONED)])
        buffer = BufferRig.of(config, rollout)

        async def scenario():
            buffer.publish("weights 0", 0)
            for _ in range(3):
                buffer.fill()
            await BufferRig.settle()
            waiting_n = len(buffer.waiting_groups)
            try:
                await asyncio.wait_for(buffer.take(0), PLAY_TIMEOUT_S)
            finally:
                await buffer.close()
            return waiting_n

        with pytest.raises(SamplingSessionRefused):
            asyncio.run(scenario())

        assert len(buffer.waiting_groups) == 3  # none of them taken: the refusal first

    def test_a_run_without_an_update_within_its_interval_ends_and_says_why(self, config, monkeypatch):
        config.algorithm.max_sample_age_s = self.AGE_LIMIT_S  # under the interval, as a run's must be
        config.trainer.max_update_interval_s = self.INTERVAL_S
        run = Run(config, monkeypatch, [(FAILED, TICK)] * self.WITHOUT_SIGNAL_N)  # no group with signal, ever

        with pytest.raises(NoProgress, match=r"groups judged, 0 of them with signal"):
            run.play(timeout_s=PLAY_TIMEOUT_S)

    def test_an_update_that_never_ends_ends_the_run_within_the_interval(self, config, monkeypatch):
        config.algorithm.max_sample_age_s = self.AGE_LIMIT_S  # under the interval, as a run's must be
        config.trainer.max_update_interval_s = self.INTERVAL_S
        run = Run(config, monkeypatch, [(MIXED, 0)] * 2)

        async def stuck_apply(update, training_client, groups, staleness):
            await asyncio.Event().wait()  # the service never answers

        monkeypatch.setattr(ReinforceUpdate, "apply", stuck_apply)
        started_at = time.monotonic()
        with pytest.raises(NoProgress, match="the update had not ended"):
            run.play(timeout_s=PLAY_TIMEOUT_S)

        assert time.monotonic() - started_at < PLAY_TIMEOUT_S / 2

    def test_a_batch_whose_groups_keep_growing_too_old_ends_the_run_rather_than_resamples_for_ever(
        self, config, monkeypatch
    ):
        config.algorithm.max_sample_age_s = self.AGE_LIMIT_S
        config.trainer.max_update_interval_s = 2 * self.INTERVAL_S
        # each of the first four groups ends GROUP_SPACING_S after the one before: none within the age limit of another
        spaced = [(MIXED, k * self.GROUP_SPACING_S) for k in range(1, self.SPACED_GROUP_N)]
        run = Run(config, monkeypatch, spaced)

        with pytest.raises(NoProgress, match="3 dropped as older than algorithm.max_sample_age_s"):
            run.play(timeout_s=PLAY_TIMEOUT_S)

        assert run.updates == []


class TestSubmitExpiry:
    AGE_LIMIT_S = 5 * TICK  # of a group a test's update trains
    BUILD_S = 10 * TICK  # how long the update's data take to build, the first time: past the age limit
    LATE_S = 12 * TICK  # when the replacements end: after the first update's data are built
    LATER_S = 20 * TICK  # when the replacements of the second step end: well into its refill's wait

    @pytest.fixture
    def run(self, config, monkeypatch):
        config.algorithm.max_sample_age_s = self.AGE_LIMIT_S
        config.trainer.total_training_steps = 1

        return lambda script: Run(config, monkeypatch, script)

    @staticmethod
    def expiring_apply(slow_calls: set[int], calls: list, data_refs: list):
        """An update that builds a datum of each group, slowly on the calls numbered ``slow_calls`` (from 1), then
        checks its groups' ages as the update does right before its request goes."""

        async def apply(update, training_client, groups, staleness):
            data = [Datum() for _ in groups]
            data_refs.extend(weakref.ref(datum) for datum in data)
            await asyncio.sleep(0)  # a request's round trip: the run's loop goes on meanwhile
            calls.append(sorted(group[0].uid for group in groups))
            if len(calls) in slow_calls:
                await asyncio.sleep(TestSubmitExpiry.BUILD_S)  # its groups ageing
            update.check_ages(groups)
            return {}

        return apply

    def test_groups_grown_too_old_as_the_update_is_built_are_replaced_before_it_is_sent(
        self, run, monkeypatch, tmp_path
    ):
        # groups 1 and 2 young as the batch fills; 3 and 4 end LATE_S on
        run = run([(MIXED, 0)] * 2 + [(MIXED, self.LATE_S)] * 2 + [(MIXED, NEVER)] * 8)
        calls = []
        monkeypatch.setattr(ReinforceUpdate, "apply", self.expiring_apply({1}, calls, []))

        run.play(timeout_s=PLAY_TIMEOUT_S)

        assert calls == [["group-1", "group-2"], ["group-3", "group-4"]]
        [metrics] = run.metrics(tmp_path)
        assert metrics["update/expired_at_submit"] == 2

    def test_the_expired_groups_and_the_update_s_data_are_not_held_while_their_replacements_are_awaited(
        self, run, monkeypatch
    ):
        run = run([(MIXED, 0)] * 2 + [(MIXED, self.LATE_S)] * 2 + [(MIXED, NEVER)] * 8)
        data_refs = []
        monkeypatch.setattr(ReinforceUpdate, "apply", self.expiring_apply({1}, [], data_refs))
        seen = {}

        def on_return(index):
            if index == 2:  # the first replacement, while the refill waits
                gc.collect()
                seen["expired"] = [ref() is not None for i in (0, 1) for ref in run.rollout.group_refs[i]]
                seen["data"] = [ref() is not None for ref in data_refs]

        run.rollout.on_return = on_return
        # the objects before the run frozen: the callback's collection then scans only the run's own, within the age limit
        gc.freeze()
        try:
            run.play(timeout_s=PLAY_TIMEOUT_S)
        finally:
            gc.unfreeze()

        assert seen == {"expired": [False] * 4, "data": [False] * 2}

    def test_a_step_s_metrics_are_of_the_batch_it_submitted_after_a_refill(self, config, run, monkeypatch, tmp_path):
        config.trainer.total_training_steps = 2
        # step 1 trains groups 1 and 2; step 2 takes 3 and 4, issued on version 0, which grow too old as its update is
        # built; 5 and 6 (version 0) never end; 7 and 8, issued on version 1, replace 3 and 4
        script = [(MIXED, 0)] * 2 + [(MIXED, 2 * TICK)] * 2 + [(MIXED, NEVER)] * 2 + [(MIXED, self.LATER_S)] * 2
        run = run(script + [(MIXED, NEVER)] * 8)
        calls = []
        monkeypatch.setattr(ReinforceUpdate, "apply", self.expiring_apply({2}, calls, []))

        run.play(timeout_s=PLAY_TIMEOUT_S)

        assert calls == [["group-1", "group-2"], ["group-3", "group-4"], ["group-7", "group-8"]]
        _, second = run.metrics(tmp_path)
        assert second["async/staleness"] == {"0": 2}  # 7 and 8's, not 3 and 4's
        assert (second["update/expired_at_submit"], second["rollout/expired_groups"]) == (2, 2)
        assert second["tokens/expired_sampled"] == 2 * ScriptedRollout.TRAJECTORY_N * StandIns.USAGE[0]
        # the refill's wait is the step's collection, not its update
        assert second["time/update_s"] < self.LATER_S - self.LATE_S
        assert second["time/wait_s"] > self.LATER_S


class TestFill:
    AGE_LIMIT_S = 20 * TICK  # of a group a test's update trains: the young ones stay within it as the batch fills
    REPLACEMENT_S = 3 * TICK  # when the replacement of a group dropped as too old ends

    def test_a_group_dropped_as_too_old_as_the_batch_fills_is_not_held_while_its_replacement_is_awaited(
        self, config, monkeypatch
    ):
        config.algorithm.max_sample_age_s = self.AGE_LIMIT_S
        config.trainer.total_training_steps = 1
        # group 1 ends at once; group 2 a tick later, the last taken, its first turn sampled long ago; group 3
        # replaces it
        script = [(MIXED, 0), (MIXED, TICK), (MIXED, self.REPLACEMENT_S)] + [(MIXED, NEVER)] * 8
        run = Run(config, monkeypatch, script)
        too_old_s = 2 * self.AGE_LIMIT_S
        run.rollout.sampled_at = lambda index: time.monotonic() - too_old_s if index == 1 else time.monotonic()
        seen = {}

        def on_return(index):
            if index == 2:  # the replacement, while the batch waits for it
                gc.collect()
                seen["dropped"] = [ref() is not None for ref in run.rollout.group_refs[1]]

        run.rollout.on_return = on_return
        # the objects before the run frozen: a full collection of them would take about the age limit, and group 1
        # would grow too old while the replacement's collection runs
        gc.freeze()
        try:
            run.play(timeout_s=PLAY_TIMEOUT_S)
        finally:
            gc.unfreeze()

        assert run.updates == [["group-1", "group-3"]]
        assert seen == {"dropped": [False, False]}


class TestTermination:
    SETTLE_TICKS = 20  # of the event loop: the run's slots started

    def test_a_sigterm_s_end_waits_for_the_groups_at_most_its_short_limit(self, config, monkeypatch):
        run = Run(config, monkeypatch, [])  # groups that never end
        limits = []
        close = GroupBuffer.close

        async def recording_close(buffer, timeout_s=None):
            limits.append(timeout_s)
            await close(buffer, timeout_s)

        monkeypatch.setattr(GroupBuffer, "close", recording_close)

        async def scenario():
            playing = asyncio.create_task(run.trainer.play(run.service_client, run.rollout))
            run.trainer._play_task = playing  # as the driver's play sets it
            await BufferRig.settle(self.SETTLE_TICKS)
            run.trainer._on_sigterm(signal.SIGTERM, None)  # the handler, as the signal comes
            await asyncio.gather(playing, return_exceptions=True)
            return playing.cancelled()

        is_cancelled = asyncio.run(asyncio.wait_for(scenario(), PLAY_TIMEOUT_S))

        assert is_cancelled and limits == [TinkerRun.TERMINATE_CLOSE_S]
        assert len(run.rollout.cancelled_indices) == 4  # every slot's group cancelled


def test_a_step_logs_the_progress_panel_s_phases_and_the_buffer_s_groups_as_it_waits(config, monkeypatch):
    config.trainer.total_training_steps = 1
    run = Run(config, monkeypatch, [(MIXED, 2 * TICK)] * 2 + [(MIXED, NEVER)] * 8)
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    driver_logger = logging.getLogger("pear.tinker.async_trainer")
    driver_logger.addHandler(handler)

    try:
        run.play()
    finally:
        driver_logger.removeHandler(handler)

    lines = [
        record.getMessage()
        for record in records
        if record.getMessage().startswith(("phase ", "pending: ")) and record.levelno == logging.WARNING
    ]
    # the four slots' groups under way as the trainer waits, once: the next poll is a minute away
    phases = [DriverLog.PHASE_FORMAT % name for name in (DriverLog.UPDATE_PHASE, DriverLog.SAVE_PHASE)]
    assert lines == [DriverLog.PHASE_FORMAT % DriverLog.GEN_PHASE, DriverLog.POLL_FORMAT % (0, 4, 0), *phases]


@pytest.mark.parametrize("level", ["INFO", "WARNING"])
def test_the_progress_panel_reads_the_trainer_s_own_lines(config, monkeypatch, tmp_path, level):
    config.trainer.total_training_steps = 1
    run = Run(config, monkeypatch, [(MIXED, 2 * TICK)] * 2 + [(MIXED, NEVER)] * 8)
    log_path = tmp_path / "train.log"
    driver_logger = logging.getLogger("pear.tinker.async_trainer")
    handler = logging.FileHandler(log_path)
    handler.setFormatter(driver_logger.handlers[0].formatter)  # the line get_logger's own handler writes
    driver_logger.addHandler(handler)
    # the driver's logger as PEAR_LOGGING_LEVEL sets it (get_logger reads the variable once, as the module loads);
    # setLevel, not the attribute: it clears the logger's cache of which levels are enabled
    module_level = driver_logger.level
    driver_logger.setLevel(level)
    launch_time = time.time() - 1  # the log's stamps are to the second

    try:
        run.play()
    finally:
        driver_logger.removeHandler(handler)
        handler.close()
        driver_logger.setLevel(module_level)

    state = DriverLog.read(str(log_path), batch_groups=2, launch_time=launch_time)
    # the batch taken after the poll that saw the four slots' groups under way, none of them finished yet
    assert state.phase == DriverLog.SAVE_PHASE and state.is_training
    assert (state.available_group_n, state.inflight_group_n) == (0, 4)
