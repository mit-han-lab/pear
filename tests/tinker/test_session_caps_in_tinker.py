import asyncio
import json
import logging
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf

from pear.sim.server import ServerPool
from pear.tinker.async_trainer import AsyncTrainer, GroupBuffer
from pear.tinker.evaluation import EmbodiedEvaluation
from pear.tinker.rollout import Rollout
from pear.tinker.schedule import ScheduledEpisode
from tinker_rigs import RecordingServiceClient, ScriptedRollout, ToyEnv

MIXED = [True, False]
TICK = 0.01  # seconds
NEVER = 1000 * TICK  # a group still sampling when the test ends
SETTLE_TICKS = 5  # of the event loop: the groups started run up to their first wait
CAPPED, FREE = "capped.Env", "free.Env"  # the env classes of a capped family and of one without a cap


class CappedToyEnv(ToyEnv):
    """ToyEnv whose servers take the tool config's ``sessions`` at once."""

    @classmethod
    def session_cap(cls, config: dict[str, Any]) -> int:
        return int(config["sessions"])


class FamilySchedule:
    """A schedule whose k-th episode is of the env class ``pattern[k % len(pattern)]``, with args {"k": k}."""

    def __init__(self, pattern: list[str]) -> None:
        self.pattern = pattern
        self.taken = 0

    def take(self, n: int) -> list:
        episodes = [
            ScheduledEpisode(self.pattern[k % len(self.pattern)], {"k": k}, "task")
            for k in range(self.taken, self.taken + n)
        ]
        self.taken += n
        return episodes

    @staticmethod
    async def settle() -> None:
        """Lets the event loop run SETTLE_TICKS turns."""
        for _ in range(SETTLE_TICKS):
            await asyncio.sleep(0)


@pytest.fixture
def buffer_config() -> DictConfig:
    return OmegaConf.create({"filter_groups": True, "adv_estimator": "grpo", "length_penalty_coeff": None})


class TestSessionCaps:
    @staticmethod
    def rollout(config, renderer, tmp_path, monkeypatch, sessions: int) -> Rollout:
        """A rollout of an uncapped and a capped family, its servers' start recorded instead of made."""
        monkeypatch.setenv("PEAR_LOG_DIR", str(tmp_path))
        monkeypatch.setattr(ServerPool, "start", classmethod(lambda cls, env_class, config: (env_class, config)))
        tool_config = tmp_path / "tool_config.yaml"
        tools = [
            f"      env_class: {ToyEnv.__module__}.{ToyEnv.__qualname__}\n      log_dir: {tmp_path}\n",
            f"      env_class: {__name__}.{CappedToyEnv.__qualname__}\n      log_dir: {tmp_path}\n"
            f"      sessions: {sessions}\n",
        ]
        tool_config.write_text(
            "tools:\n" + "".join(f"  - class_name: pear.envs.tool.EnvironmentTool\n    config:\n{t}" for t in tools)
        )
        config.rollout.tool_config_path = str(tool_config)
        return Rollout(config, renderer)

    def test_a_rollout_s_caps_are_its_capped_families_by_env_class(self, config, renderer, tmp_path, monkeypatch):
        rollout = self.rollout(config, renderer, tmp_path, monkeypatch, sessions=9)
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        logging.getLogger("pear.tinker.rollout").addHandler(handler)

        try:
            session_caps, group_caps = rollout.session_caps(), rollout.group_caps()
        finally:
            logging.getLogger("pear.tinker.rollout").removeHandler(handler)

        capped = f"{__name__}.CappedToyEnv"
        assert session_caps == {capped: 9}
        assert group_caps == {capped: 9 // config.rollout.n}
        assert any(record.getMessage() == f"Session caps by tool: {{'{capped}': 9}}" for record in records)

    def test_a_cap_under_a_group_s_sessions_is_refused(self, config, renderer, tmp_path, monkeypatch):
        rollout = self.rollout(config, renderer, tmp_path, monkeypatch, sessions=config.rollout.n - 1)

        with pytest.raises(ValueError, match="under rollout.n"):
            rollout.session_caps()


class TestCappedBuffer:
    def test_an_uncapped_family_fills_the_slots_a_capped_one_has_no_room_for(self, buffer_config):
        # five capped episodes for every free one; the capped family takes one group at a time, and its first ends
        rollout = ScriptedRollout([(MIXED, 2 * TICK)] + [(MIXED, NEVER)] * 8)
        buffer = GroupBuffer(
            rollout, FamilySchedule([CAPPED] * 5 + [FREE]), buffer_config, 4, None, None, None, {CAPPED: 1}
        )

        async def scenario():
            buffer.publish("weights 0", 0)
            buffer.start()
            await FamilySchedule.settle()
            started = [(env_class, args["k"]) for env_class, args, *_ in rollout.episodes]
            deferred = [(env_class, args["k"]) for env_class, args, _ in buffer.deferred_episodes]
            skipped_n = buffer.window.cap_skipped_n
            await asyncio.sleep(4 * TICK)  # the capped group ends: its family's deferred episode starts first
            after_end = [(env_class, args["k"]) for env_class, args, *_ in rollout.episodes[4:]]
            await buffer.close()
            return started, deferred, skipped_n, after_end

        started, deferred, skipped_n, after_end = asyncio.run(scenario())

        assert started == [(CAPPED, 0), (FREE, 5), (FREE, 11), (FREE, 17)]
        # one capped episode deferred (its family's room), the others skipped to a later pass
        assert deferred == [(CAPPED, 1)] and skipped_n == 3 + 5 + 5
        assert after_end[0] == (CAPPED, 1)
        assert rollout.max_inflight_by_env[CAPPED] == 1

    def test_a_retired_group_counts_against_its_cap_until_it_has_wound_down(self, buffer_config):
        # every episode capped, one group at a time; the retired group winds down for a while
        rollout = ScriptedRollout([(MIXED, NEVER)] * 4, wind_down_s=lambda index: 5 * TICK if index == 0 else 0)
        buffer = GroupBuffer(rollout, FamilySchedule([CAPPED]), buffer_config, 2, 0, None, None, {CAPPED: 1})

        async def scenario():
            buffer.publish("weights 0", 0)
            buffer.start()
            await FamilySchedule.settle()
            first = (len(buffer.tasks), buffer.capped_n)
            slot_counts = [len(buffer.tasks) + buffer.paused_n + buffer.capped_n]
            buffer.publish("weights 1", 1)  # too stale: retired, its episode started over once its family has room
            await FamilySchedule.settle()
            while_retiring = (len(buffer.tasks), len(buffer.retiring_tasks), buffer.capped_n)
            slot_counts.append(len(buffer.tasks) + buffer.paused_n + buffer.capped_n)
            await asyncio.sleep(10 * TICK)
            wound_down = (len(buffer.tasks), buffer.capped_n)
            slot_counts.append(len(buffer.tasks) + buffer.paused_n + buffer.capped_n)
            await buffer.close()
            return first, while_retiring, wound_down, slot_counts

        first, while_retiring, wound_down, slot_counts = asyncio.run(scenario())

        assert slot_counts == [2, 2, 2]  # every slot under way, paused or capped, through the retire
        assert first == (1, 1)  # the second slot waits for room
        assert while_retiring == (0, 1, 2)  # no group starts while the retired one winds down
        assert wound_down == (1, 1)
        assert rollout.max_inflight_by_env[CAPPED] == 1
        (env_class, args, _, version) = rollout.episodes[1]
        assert (env_class, args, version) == (CAPPED, {"k": 0}, 1)  # the retired episode, on the new weights

    def test_a_reissued_episode_waits_for_its_family_s_room_and_is_never_skipped(self, buffer_config):
        # one capped group at a time: the first reissued episode starts, the next fills its family's deferred room,
        # and the one after is deferred all the same (a schedule's would be skipped to a later pass)
        rollout = ScriptedRollout([(MIXED, NEVER)] * 4)
        buffer = GroupBuffer(rollout, FamilySchedule([CAPPED]), buffer_config, 2, None, None, None, {CAPPED: 1})
        reissued = [ScheduledEpisode(CAPPED, {"k": f"reissued-{i}"}, "task") for i in range(3)]

        async def scenario():
            buffer.reissue(reissued)
            buffer.publish("weights 0", 0)
            buffer.start()
            await FamilySchedule.settle()
            state = (list(buffer.deferred_episodes), buffer.pending_episodes())
            await buffer.close()
            return state

        deferred, pending = asyncio.run(scenario())

        assert deferred == reissued[1:]
        assert all(episode in pending for episode in reissued[1:])

    def test_a_refill_looks_at_most_max_refill_scan_new_episodes_and_every_slot_stays_counted(self, buffer_config):
        # every episode capped, one group at a time: the second slot's refill finds no room in its scan
        rollout = ScriptedRollout([(MIXED, NEVER)] * 4)
        schedule = FamilySchedule([CAPPED])
        buffer = GroupBuffer(rollout, schedule, buffer_config, 2, None, None, None, {CAPPED: 1})

        async def scenario():
            buffer.publish("weights 0", 0)
            buffer.start()
            await FamilySchedule.settle()
            state = (schedule.taken, len(buffer.tasks) + buffer.paused_n + buffer.capped_n)
            await buffer.close()
            return state

        taken_n, counted_slot_n = asyncio.run(scenario())

        assert taken_n == 1 + GroupBuffer.MAX_REFILL_SCAN  # the first slot's episode, then one scan
        assert counted_slot_n == 2  # under way, paused or capped: every slot is one of them

    def test_a_buffer_without_caps_never_defers(self, buffer_config):
        rollout = ScriptedRollout([(MIXED, NEVER)] * 4)
        buffer = GroupBuffer(rollout, FamilySchedule([CAPPED]), buffer_config, 4, None, None, None, {})

        async def scenario():
            buffer.publish("weights 0", 0)
            buffer.start()
            await FamilySchedule.settle()
            state = (len(buffer.tasks), len(buffer.deferred_episodes), buffer.capped_n)
            await buffer.close()
            return state

        assert asyncio.run(scenario()) == (4, 0, 0)


class TestCappedResume:
    @pytest.fixture
    def trainer_config(self, tmp_path) -> DictConfig:
        """An async training on a hundred capped episodes and two free ones, four group slots."""
        files = []
        for env_class, seeds in ((CAPPED, "0-99"), (FREE, "0-1")):
            episode_file = tmp_path / f"{env_class}.json"
            episode_file.write_text(
                json.dumps({"env_class": env_class, "data_source": "task", "env": {"task": ["push"], "seed": seeds}})
            )
            files.append(str(episode_file))

        return OmegaConf.create(
            {
                "run_dir": str(tmp_path / "run"),
                "model": {"name": "a/model", "lora_rank": 16, "max_context": 65536, "checkpoint": None},
                "data": {"train_files": files, "train_batch_size": 2, "seed": 0, "suite_weights": None},
                "rollout": {"n": 2, "max_inflight_sessions": 8, "sampling_clients": 1},
                "algorithm": {
                    "filter_groups": True,
                    "max_sample_age_s": 3600,
                    "loss_agg_mode": "token-mean",
                    "adv_estimator": "grpo",
                    "length_penalty_coeff": None,
                },
                "optim": {"learning_rate": 2e-5},
                "trainer": {
                    "logger": ["console", "file"],
                    "project_name": "pear",
                    "experiment_name": None,
                    "total_training_steps": 1,
                    "keep_every": 0,
                    "keep_early_every": 0,
                    "keep_early_until": 0,
                    "max_update_interval_s": None,
                },
                "async_rollout": {"max_staleness": 4, "max_waiting_groups": 64},
            }
        )

    @staticmethod
    def buffer(trainer: AsyncTrainer, rollout: ScriptedRollout) -> GroupBuffer:
        return GroupBuffer(
            rollout,
            trainer.schedule,
            trainer.config.algorithm,
            trainer.slot_n,
            None,
            None,
            None,
            {CAPPED: 2},
        )

    def test_the_deferred_episodes_are_checkpointed_and_reissued(self, trainer_config):
        trainer = AsyncTrainer(trainer_config)
        rollout = ScriptedRollout([(MIXED, NEVER)] * 8)
        buffer = self.buffer(trainer, rollout)

        async def first_run():
            buffer.publish("weights 0", 0)
            buffer.start()
            await FamilySchedule.settle()
            deferred = list(buffer.deferred_episodes)
            trainer._buffer = buffer
            state = json.loads(json.dumps(trainer._state()))  # as the checkpoint keeps it
            await buffer.close()
            return deferred, state

        deferred, state = asyncio.run(first_run())
        assert len(deferred) == 2  # the capped family's room, deferred

        resumed = AsyncTrainer(trainer_config)
        resumed._restore(state)
        assert set(map(str, deferred)) <= set(map(str, resumed.pending_episodes))

        resumed_rollout = ScriptedRollout([(MIXED, NEVER)] * 8)
        resumed_buffer = self.buffer(resumed, resumed_rollout)

        async def second_run():
            resumed_buffer.reissue(resumed.pending_episodes)
            resumed_buffer.publish("weights 0", 0)
            resumed_buffer.start()
            await FamilySchedule.settle()
            kept = [episode[:3] for episode in resumed_rollout.episodes] + list(resumed_buffer.deferred_episodes)
            await resumed_buffer.close()
            return kept

        # every reissued episode was started or deferred again: none lost
        kept = asyncio.run(second_run())
        assert set(map(str, map(tuple, resumed.pending_episodes))) <= set(map(str, map(tuple, kept)))
        assert resumed_rollout.max_inflight_by_env[CAPPED] <= 2


class TestCappedEvaluation:
    def test_an_evaluation_runs_at_most_a_capped_family_s_groups_at_once(self, tmp_path):
        files = []
        for env_class in (CAPPED, FREE):
            episode_file = tmp_path / f"{env_class}.json"
            episode_file.write_text(
                json.dumps({"env_class": env_class, "data_source": "task", "env": {"task": ["push"], "trial": "0-3"}})
            )
            files.append(str(episode_file))
        config = OmegaConf.create(
            {
                "run_dir": str(tmp_path / "run"),
                "model": {"name": "a/model", "checkpoint": None},
                "data": {"val_files": files},
                "rollout": {"n": 1, "sampling_clients": 1},
                "trainer": {"eval_step": 0},
            }
        )
        rollout = ScriptedRollout([([True], 2 * TICK)] * 8, caps={CAPPED: 2})

        asyncio.run(EmbodiedEvaluation(config).play(RecordingServiceClient(), rollout))

        assert len(rollout.episodes) == 8
        assert rollout.max_inflight_by_env == {CAPPED: 2, FREE: 4}
