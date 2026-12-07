import io
import json
from collections import Counter

import pytest

from pear.tinker import schedule as schedule_module
from pear.tinker.schedule import EpisodeSchedule
from repository import REPO

ENV_CLASS = "tinker_rigs.ToyEnv"
SEED = 3


@pytest.fixture
def episode_file(tmp_path) -> str:
    """An episode file of six episodes: two tasks, three trials each."""
    path = tmp_path / "episodes.json"
    path.write_text(
        json.dumps(
            {"env_class": ENV_CLASS, "data_source": "task", "env": {"task": ["push", "pull"], "trial_id": "0-2"}}
        )
    )

    return str(path)


def test_a_pass_draws_every_episode_once_with_its_family_and_its_data_source(episode_file):
    episodes = EpisodeSchedule([episode_file], SEED).take(6)

    assert sorted((episode.env_args["task"], episode.env_args["trial_id"]) for episode in episodes) == [
        (task, trial_id) for task in ("pull", "push") for trial_id in range(3)
    ]
    assert all(
        episode.env_class == ENV_CLASS and episode.data_source == episode.env_args["task"] for episode in episodes
    )


def test_every_pass_is_a_shuffle_of_its_own_the_same_for_the_same_seed(episode_file):
    schedule = EpisodeSchedule([episode_file], SEED)
    first_pass, second_pass = schedule.take(6), schedule.take(6)

    assert first_pass != second_pass
    assert EpisodeSchedule([episode_file], SEED).take(12) == first_pass + second_pass
    assert EpisodeSchedule([episode_file], SEED + 1).take(6) != first_pass


def test_a_draw_goes_on_into_the_next_pass(episode_file):
    schedule = EpisodeSchedule([episode_file], SEED)
    schedule.take(4)

    episodes = schedule.take(4)

    assert episodes == EpisodeSchedule([episode_file], SEED).take(8)[4:]
    assert schedule.state() == {"epoch": 1, "cursor": 2, "fingerprint": schedule.fingerprint}


def test_a_restored_schedule_goes_on_where_the_checkpoint_left_it(episode_file):
    schedule = EpisodeSchedule([episode_file], SEED)
    schedule.take(8)
    restored_schedule = EpisodeSchedule([episode_file], SEED)

    restored_schedule.restore(schedule.state())

    assert restored_schedule.take(5) == schedule.take(5)


def test_a_file_listed_twice_weighs_twice(episode_file, other_file):
    # one pass over the pool: each of the first file's six episodes twice, each of the other file's two once
    episodes = EpisodeSchedule([episode_file, episode_file, other_file], SEED).take(14)

    draws = Counter((episode.env_args["task"], episode.env_args["trial_id"]) for episode in episodes)
    assert {episode: n for episode, n in draws.items() if episode[0] == "lift"} == {("lift", 0): 1, ("lift", 1): 1}
    assert sorted(n for episode, n in draws.items() if episode[0] != "lift") == [2] * 6


@pytest.fixture
def other_file(tmp_path) -> str:
    """An episode file of two episodes of a third task: the files a run is resumed on."""
    path = tmp_path / "other.json"
    path.write_text(
        json.dumps({"env_class": ENV_CLASS, "data_source": "task", "env": {"task": ["lift"], "trial_id": "0-1"}})
    )

    return str(path)


def test_the_fingerprint_is_of_the_episodes_and_their_weights(episode_file, other_file):
    fingerprint = EpisodeSchedule([episode_file], SEED).fingerprint

    assert EpisodeSchedule([episode_file], SEED + 1).fingerprint == fingerprint
    assert EpisodeSchedule([episode_file, episode_file], SEED).fingerprint != fingerprint
    assert EpisodeSchedule([other_file], SEED).fingerprint != fingerprint


def test_a_checkpoint_of_other_episodes_restores_into_a_new_pass_over_the_schedule_s_own(episode_file, other_file):
    schedule = EpisodeSchedule([episode_file], SEED)
    schedule.take(5)  # a cursor past the other file's two episodes
    restored_schedule = EpisodeSchedule([other_file], SEED)

    restored_schedule.restore(schedule.state())

    assert (restored_schedule.epoch, restored_schedule.cursor) == (1, 0)
    assert sorted(episode.env_args["trial_id"] for episode in restored_schedule.take(2)) == [0, 1]


def test_the_weights_are_by_each_episode_s_data_source_the_value_of_its_file_s_data_source_key(episode_file):
    episodes = EpisodeSchedule([episode_file], SEED, {"push": 2, "pull": 0}).take(6)

    assert Counter(episode.data_source for episode in episodes) == {"push": 6}
    assert Counter(episode.env_args["trial_id"] for episode in episodes) == {0: 2, 1: 2, 2: 2}


class TestSuiteWeights:
    """data.suite_weights on a LIBERO pool (libero_gso_all): which suites a pass draws, how many times each, and where a
    resumed run goes on when its checkpoint's pool had other weights."""

    POOL = str(REPO / "pear" / "envs" / "libero" / "configs" / "libero_gso_all.json")
    SUITE_EPISODE_N = 500  # a suite's ten tasks of fifty trials each
    PASS_N = 3
    DRAWN_BEFORE_THE_CHECKPOINT = 1234  # into the second pass of the unweighted pool
    RESUMED_DRAW_N = 600
    WITHOUT_SPATIAL = {"libero_spatial": 0}

    @staticmethod
    def suite_counts(episodes: list) -> Counter:
        return Counter(episode.env_args["suite"] for episode in episodes)

    def test_without_weights_a_pass_draws_every_suite_alike(self):
        schedule = EpisodeSchedule([self.POOL], SEED)

        episodes = schedule.take(3 * self.SUITE_EPISODE_N * self.PASS_N)

        assert self.suite_counts(episodes) == {
            suite: self.SUITE_EPISODE_N * self.PASS_N for suite in ("libero_goal", "libero_object", "libero_spatial")
        }

    def test_a_suite_of_weight_0_is_never_drawn_and_the_others_keep_1_to_1(self):
        schedule = EpisodeSchedule([self.POOL], SEED, self.WITHOUT_SPATIAL)

        episodes = schedule.take(2 * self.SUITE_EPISODE_N * self.PASS_N)

        assert self.suite_counts(episodes) == {
            "libero_goal": self.SUITE_EPISODE_N * self.PASS_N,
            "libero_object": self.SUITE_EPISODE_N * self.PASS_N,
        }
        # each pass is every goal and object episode once: the same trials as without weights, spatial's left out
        first_pass = episodes[: 2 * self.SUITE_EPISODE_N]
        assert len({json.dumps(episode.env_args, sort_keys=True) for episode in first_pass}) == 2 * self.SUITE_EPISODE_N

    def test_a_weight_of_2_draws_its_suite_twice_a_pass(self):
        schedule = EpisodeSchedule([self.POOL], SEED, {"libero_goal": 2, "libero_spatial": 0})

        episodes = schedule.take(3 * self.SUITE_EPISODE_N)

        assert self.suite_counts(episodes) == {
            "libero_goal": 2 * self.SUITE_EPISODE_N,
            "libero_object": self.SUITE_EPISODE_N,
        }

    def test_the_weights_are_in_the_fingerprint_and_without_them_it_is_the_unweighted_one(self):
        unweighted_schedule = EpisodeSchedule([self.POOL], SEED)

        assert EpisodeSchedule([self.POOL], SEED, {}).fingerprint == unweighted_schedule.fingerprint
        assert EpisodeSchedule([self.POOL], SEED, None).fingerprint == unweighted_schedule.fingerprint
        assert EpisodeSchedule([self.POOL], SEED, self.WITHOUT_SPATIAL).fingerprint != unweighted_schedule.fingerprint

    def test_a_run_resumed_with_new_weights_starts_the_next_pass_of_its_new_pool_the_same_every_time(self):
        checkpointed_schedule = EpisodeSchedule([self.POOL], SEED)
        checkpointed_schedule.take(self.DRAWN_BEFORE_THE_CHECKPOINT)
        checkpoint = checkpointed_schedule.state()

        draws = []
        for _ in range(2):  # two restarts from the same checkpoint
            resumed_schedule = EpisodeSchedule([self.POOL], SEED, self.WITHOUT_SPATIAL)
            resumed_schedule.restore(checkpoint)
            assert (
                resumed_schedule.state()["epoch"] == checkpoint["epoch"] + 1 and resumed_schedule.state()["cursor"] == 0
            )
            draws.append(resumed_schedule.take(self.RESUMED_DRAW_N))

        assert draws[0] == draws[1]
        assert "libero_spatial" not in self.suite_counts(draws[0])
        # the pass is the new pool's own shuffle for that epoch: the one a fresh weighted schedule draws then
        fresh_schedule = EpisodeSchedule([self.POOL], SEED, self.WITHOUT_SPATIAL)
        fresh_schedule.epoch = checkpoint["epoch"] + 1
        fresh_schedule.order = fresh_schedule._order()
        assert fresh_schedule.take(self.RESUMED_DRAW_N) == draws[0]

    @pytest.mark.parametrize(
        "weights",
        [{"libero_10": 0}, {"libero_spatial": -1}, {"libero_spatial": 0.125}, {"libero_spatial": True}],
    )
    def test_a_weight_of_no_suite_of_the_pool_or_not_a_whole_number_is_refused(self, weights):
        with pytest.raises(ValueError, match="data.suite_weights"):
            EpisodeSchedule([self.POOL], SEED, weights)

    def test_weights_that_leave_no_episode_are_refused(self):
        with pytest.raises(ValueError, match="no episode left"):
            EpisodeSchedule([self.POOL], SEED, {"libero_goal": 0, "libero_object": 0, "libero_spatial": 0})

    def test_the_pool_and_its_weights_are_written_to_the_run_s_log_at_its_default_level(self):
        handler = schedule_module.logger.handlers[0]  # the logger's own, bound to stderr when it was made
        stream = io.StringIO()
        previous_stream = handler.setStream(stream)
        try:
            EpisodeSchedule([self.POOL], SEED, self.WITHOUT_SPATIAL)
        finally:
            handler.setStream(previous_stream)

        line = next(line for line in stream.getvalue().splitlines() if "EPISODE_POOL" in line)
        assert line.startswith("WARNING:")
        assert "{'libero_spatial': 0}" in line and "{'libero_goal': 500, 'libero_object': 500}" in line
