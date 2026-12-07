import asyncio
import math

import pytest
import tinker
from omegaconf import OmegaConf
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.types import Trajectory, Transition

from pear.tinker.async_trainer import GroupBuffer
from pear.tinker.rollout import SampledTrajectory, SamplingWeights, TrajectoryRollout
from pear.tinker.schedule import ScheduledEpisode
from pear.tinker.update import GroupAdvantage, ReinforceUpdate
from tinker_rigs import Answers, RecordingTrainingClient, ScriptedEnvClient, ScriptedSampler, StandIns, UpdateConfig

PENALTY = {"adv_estimator": "grpo_length_penalty", "length_penalty_coeff": 1.0}
OPTIM = {"learning_rate": 2e-5}
SETTLE_TICKS = 5  # of the event loop: the buffer's groups run up to their first wait


class Lengths:
    """Groups of trajectories whose turns sampled the given numbers of tokens."""

    @staticmethod
    def group(successes: list[bool], lengths: list[list[int]]) -> list[SampledTrajectory]:
        """Returns a group whose k-th trajectory ended with ``successes[k]``, its turns sampling ``lengths[k]``."""
        group = StandIns.group(successes, uid="group")
        for trajectory, turn_lengths in zip(group, lengths, strict=True):
            transitions = [
                Transition(
                    ob=tinker.ModelInput.empty(),
                    ac=TokensWithLogprobs(tokens=[0] * length, maybe_logprobs=None),
                    reward=0.0,
                    episode_done=False,
                )
                for length in turn_lengths
            ]
            trajectory.trajectory = Trajectory(transitions=transitions, final_ob=tinker.ModelInput.empty())
        return group

    @staticmethod
    def advantage(**algorithm) -> GroupAdvantage:
        """The advantage of an algorithm config of ``algorithm``."""
        return GroupAdvantage(OmegaConf.create({"adv_estimator": "grpo", "length_penalty_coeff": None, **algorithm}))


def test_a_success_s_reward_falls_with_its_length_over_the_group_s_shortest_success():
    # shaped 1, 0.5, 2/3 and 0 (the failure, though the shortest, keeps its reward and is no reference); with a
    # failure the group is divided by its standard deviation
    advantages = GroupAdvantage.length_penalized([1.0, 1.0, 1.0, 0.0], [100, 200, 150, 50], 1.0)

    shaped = [1.0, 0.5, 2 / 3, 0.0]
    mean = sum(shaped) / 4
    std = math.sqrt(sum((value - mean) ** 2 for value in shaped) / 3)  # by n - 1, as GRPO's
    assert advantages == pytest.approx([(value - mean) / (std + GroupAdvantage.EPSILON) for value in shaped])


def test_a_group_with_a_failure_is_divided_by_its_std_and_a_group_of_successes_only_centred():
    # mixed: shaped 1, 0.5 and 0, mean 0.5, std 0.5; solved: shaped 1 and 0.5, mean 0.75
    mixed = GroupAdvantage.length_penalized([1.0, 1.0, 0.0], [100, 200, 100], 1.0)
    solved = GroupAdvantage.length_penalized([1.0, 1.0], [100, 200], 1.0)

    assert mixed == pytest.approx([1.0, 0.0, -1.0], abs=1e-5)
    assert solved == pytest.approx([0.25, -0.25])


def test_a_group_without_a_success_is_grpo_s():
    assert GroupAdvantage.length_penalized([0.0, 0.5], [10, 20], 1.0) == pytest.approx(GroupAdvantage.of([0.0, 0.5]))


def test_a_group_of_one_keeps_its_shaped_reward():
    assert GroupAdvantage.length_penalized([1.0], [100], 1.0) == [1.0]
    assert GroupAdvantage.length_penalized([0.0], [100], 1.0) == [0.0]


def test_a_coefficient_of_0_shapes_nothing_the_advantages_are_grpo_s():
    for rewards, lengths in (([1.0, 0.0, 1.0], [10, 30, 20]), ([1.0, 1.0], [40, 50]), ([0.0, 0.0], [60, 70])):
        assert GroupAdvantage.length_penalized(rewards, lengths, 0.0) == pytest.approx(GroupAdvantage.of(rewards))


def test_the_coefficient_is_the_exponent_of_the_length_ratio():
    # shaped 1 and 2 ** -0.5, centred on their mean
    shaped = [1.0, 2**-0.5]
    mean = sum(shaped) / 2

    assert GroupAdvantage.length_penalized([1.0, 1.0], [10, 20], 0.5) == pytest.approx([v - mean for v in shaped])


def test_a_trajectory_s_length_is_the_tokens_its_turns_sampled():
    group = Lengths.group([True, True], [[30, 70], [40]])

    assert [GroupAdvantage.generated_token_n(trajectory) for trajectory in group] == [100, 40]
    # the second is the shortest success: shaped 0.4 and 1
    assert Lengths.advantage(**PENALTY).advantages(group) == pytest.approx([-0.3, 0.3])


def test_plain_grpo_ignores_the_lengths():
    group = Lengths.group([True, True, False], [[100], [200], [50]])

    assert Lengths.advantage().advantages(group) == pytest.approx(GroupAdvantage.of([1.0, 1.0, 0.0]))
    assert Lengths.advantage(adv_estimator="grpo", length_penalty_coeff=None).advantages(group) == pytest.approx(
        GroupAdvantage.of([1.0, 1.0, 0.0])
    )


@pytest.mark.parametrize(
    ("successes", "lengths", "has_signal"),
    [
        ([True, True], [[100], [200]], True),  # successes the lengths set apart
        ([True, True], [[100], [60, 40]], False),  # successes of the same generated tokens
        ([False, False], [[100], [200]], False),
        ([True, False], [[100], [100]], True),
        ([True], [[100]], False),
    ],
)
def test_dapo_keeps_a_group_of_successes_whose_lengths_differ_under_the_penalty_alone(successes, lengths, has_signal):
    group = Lengths.group(successes, lengths)

    assert Lengths.advantage(**PENALTY).has_signal(group) is has_signal
    assert Lengths.advantage().has_signal(group) is (len(set(successes)) > 1)  # grpo: unchanged
    # without a penalty the lengths set nothing apart
    assert Lengths.advantage(adv_estimator="grpo_length_penalty", length_penalty_coeff=0.0).has_signal(group) is (
        len(set(successes)) > 1
    )


@pytest.mark.parametrize("coeff", [None, -0.1, math.inf, math.nan, True])
def test_the_penalty_refuses_a_missing_negative_or_infinite_coefficient(coeff):
    with pytest.raises(ValueError, match="length_penalty_coeff"):
        Lengths.advantage(adv_estimator="grpo_length_penalty", length_penalty_coeff=coeff)


def test_the_penalty_refuses_a_config_without_its_coefficient():
    with pytest.raises(ValueError, match="length_penalty_coeff"):
        Lengths.advantage(adv_estimator="grpo_length_penalty")


def test_an_unknown_estimator_is_refused():
    with pytest.raises(ValueError, match="adv_estimator='gae'"):
        Lengths.advantage(adv_estimator="gae")


def test_an_update_trains_on_the_penalized_advantages(config, conversation, renderer, monkeypatch):
    # two successes, of one turn and of two: generated tokens L and 2L, shaped 1 and 0.5, centred: 0.25 and -0.25
    answer = Answers(renderer).action()
    group = []
    for turn_n in (1, 2):
        monkeypatch.setattr(ScriptedEnvClient, "done_at", turn_n)
        weights = SamplingWeights(ScriptedSampler([answer] * turn_n), 0)
        rollout = TrajectoryRollout(config, conversation, renderer, weights, {"task": "push_cube"}, 0, None)
        group.append(asyncio.run(rollout.run("uid", "push_cube", 0)))
    update = ReinforceUpdate(UpdateConfig.of(OPTIM, {"loss_agg_mode": "token-mean", **PENALTY}))
    training_client = RecordingTrainingClient()

    asyncio.run(update.apply(training_client, [group], [0]))

    [(_, (data, _, _)), _] = training_client.requests
    response_token_n = 3 * len(answer)
    for datum, expected in zip(data, [0.25, -0.25], strict=True):
        submitted = datum.loss_fn_inputs["advantages"].to_torch()
        assert submitted[submitted != 0].tolist() == pytest.approx(
            [expected / response_token_n] * int((submitted != 0).sum())
        )


class OneGroup:
    """A rollout whose every group is the same ``group``, and a schedule of one episode over and over."""

    def __init__(self, group: list[SampledTrajectory]) -> None:
        self.returned_group = group

    async def group(self, sampler, env_class, env_args, data_source, step, usage) -> list[SampledTrajectory]:
        return self.returned_group

    @staticmethod
    def take(n: int) -> list[ScheduledEpisode]:
        return [ScheduledEpisode("toy.Env", {}, "push_cube")] * n


@pytest.mark.parametrize(("algorithm", "is_kept"), [(PENALTY, True), ({}, False)])
def test_the_buffer_keeps_a_group_of_successes_the_penalty_sets_apart_by_length(algorithm, is_kept):
    group = Lengths.group([True, True], [[100], [200]])
    config = OmegaConf.create(
        {"filter_groups": True, "adv_estimator": "grpo", "length_penalty_coeff": None, **algorithm}
    )
    rollout = OneGroup(group)
    buffer = GroupBuffer(rollout, rollout, config, 1, None, 1, None, {})  # one group waits at most

    async def scenario() -> tuple[int, int]:
        buffer.publish("weights 0", 0)
        buffer.start()
        for _ in range(SETTLE_TICKS):
            await asyncio.sleep(0)
        state = (len(buffer.window.judged_groups), len(buffer.waiting_groups))
        await buffer.close()
        return state

    judged_n, waiting_n = asyncio.run(scenario())

    assert judged_n >= 1 and waiting_n == int(is_kept)
