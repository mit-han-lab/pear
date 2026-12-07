import asyncio
import math

import pytest
import tinker
import torch
from tinker.lib.public_interfaces.training_client import _estimate_datum_bytes_count_proto

from pear.tinker.rollout import SampledTrajectory, SamplingWeights, TrajectoryRollout
from pear.tinker.update import ContextOverflow, GroupAdvantage, ReinforceUpdate
from pear.utils.system_utils import BYTES_PER_MB
from tinker_rigs import Answers, RecordingTrainingClient, ScriptedEnvClient, ScriptedSampler, StandIns, UpdateConfig

RECENT_S = 60  # an age that is of a group just played
ALGORITHM = {"loss_agg_mode": "token-mean"}  # each trajectory's advantage over the batch's response tokens
OPTIM = {
    "learning_rate": 2e-5,
    "beta1": 0.9,
    "beta2": 0.999,
    "eps": 1e-8,
    "weight_decay": 0.0,
    "grad_clip_norm": 0.0,
}


class Groups:
    """Groups of played trajectories of the toy env, each episode done or failed as a test says."""

    TURNS = 2  # of a trajectory a test gives no number of turns

    def __init__(self, config, conversation, renderer, monkeypatch) -> None:
        self.config, self.conversation, self.renderer, self.monkeypatch = config, conversation, renderer, monkeypatch
        self.answer = Answers(renderer).action()

    def play(self, successes: list[bool], turns: list[int] | None = None) -> list[SampledTrajectory]:
        """Returns a group whose episodes end with ``successes``, each after its number of ``turns``."""
        group = []
        for success, turn_n in zip(successes, turns or [self.TURNS] * len(successes), strict=True):
            self.monkeypatch.setattr(ScriptedEnvClient, "succeeds", success)
            self.monkeypatch.setattr(ScriptedEnvClient, "done_at", turn_n)
            rollout = TrajectoryRollout(
                self.config,
                self.conversation,
                self.renderer,
                SamplingWeights(ScriptedSampler([self.answer] * turn_n), 0),
                {"task": "push_cube"},
                0,
                None,
            )
            group.append(asyncio.run(rollout.run("uid", "push_cube", 0)))

        return group


@pytest.fixture
def groups(config, conversation, renderer, monkeypatch) -> Groups:
    return Groups(config, conversation, renderer, monkeypatch)


@pytest.fixture
def update() -> ReinforceUpdate:
    return ReinforceUpdate(UpdateConfig.of(OPTIM, ALGORITHM))


def test_an_advantage_is_the_reward_against_its_group_s_mean_in_standard_deviations():
    # two of eight succeed: the mean 0.25, the standard deviation of the eight, by n - 1, 0.4629
    advantages = GroupAdvantage.of([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    assert advantages == pytest.approx([1.62018, *[-0.54006] * 6, 1.62018], abs=1e-4)
    assert sum(advantages) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("rewards", [[0.0] * 8, [1.0] * 8])
def test_a_group_of_equal_rewards_has_no_advantage(rewards):
    assert GroupAdvantage.of(rewards) == [0.0] * 8


def test_a_group_of_one_keeps_its_reward():
    assert GroupAdvantage.of([1.0]) == pytest.approx([1.0], abs=1e-5)


@pytest.mark.parametrize(
    ("successes", "has_signal"),
    [([True, False, False], True), ([False] * 3, False), ([True] * 3, False), ([True], False)],
)
def test_a_group_has_signal_when_its_trajectories_differ_in_success(successes, has_signal):
    assert (
        GroupAdvantage(UpdateConfig.of({}).algorithm).has_signal(StandIns.group(successes, uid="group")) is has_signal
    )


def test_an_update_is_stable_reinforce_on_the_advantages_at_token_mean_then_one_optimizer_step(groups, update):
    training_client = RecordingTrainingClient()
    played_groups = [groups.play([True, False]), groups.play([False, True, False])]

    asyncio.run(update.apply(training_client, played_groups, [0] * len(played_groups)))

    [(first_request, (data, loss, loss_config)), (second_request, adam)] = training_client.requests
    assert (first_request, loss, loss_config, second_request) == (
        "forward_backward",
        "stable_reinforce",
        {"kl_coeff": 0.0},
        "optim_step",
    )
    assert adam == tinker.AdamParams(**OPTIM)
    # every trajectory is one sequence; its advantages are its advantage over the batch's response tokens on its
    # answers and zero on every other token, beside the sampler's log-probs of the targets and each turn's provenance
    response_token_n = 5 * 2 * len(groups.answer)
    advantages = [*GroupAdvantage.of([1.0, 0.0]), *GroupAdvantage.of([0.0, 1.0, 0.0])]
    assert len(data) == 5
    for datum, advantage in zip(data, advantages, strict=True):
        submitted = datum.loss_fn_inputs["advantages"].to_torch()
        logprobs = datum.loss_fn_inputs["logprobs"].to_torch()
        assert set(datum.loss_fn_inputs) == {"target_tokens", "logprobs", "advantages"}
        assert datum.model_input_spans and datum.loss_fn_input_spans
        assert int((submitted != 0).sum()) == 2 * len(groups.answer)
        assert submitted[submitted != 0].tolist() == pytest.approx(
            [advantage / response_token_n] * 2 * len(groups.answer)
        )
        assert submitted.shape == (datum.model_input.length,)
        # the scripted sampler's log-prob on every response token
        assert logprobs[submitted != 0].tolist() == pytest.approx([ScriptedSampler.LOGPROB] * 2 * len(groups.answer))
        # the last answer is the sequence's last targets: the input ends one token before it
        assert datum.loss_fn_inputs["target_tokens"].to_torch().tolist()[-len(groups.answer) :] == groups.answer


class TestLossAggregation:
    """How the batch's response tokens weigh under algorithm.loss_agg_mode."""

    BATCH_RESPONSE_TOKENS = 30  # of a batch of three trajectories: 4, 6 and 20 response tokens
    TRAJECTORY_TOKENS = (4, 6, 20)

    def test_token_mean_divides_every_trajectory_by_the_batch_s_response_tokens(self):
        update = ReinforceUpdate(UpdateConfig.of(OPTIM, {"loss_agg_mode": "token-mean"}))

        divisors = [
            update._token_divisor(torch.ones(n), self.BATCH_RESPONSE_TOKENS, len(self.TRAJECTORY_TOKENS))
            for n in self.TRAJECTORY_TOKENS
        ]

        assert divisors == [self.BATCH_RESPONSE_TOKENS] * len(self.TRAJECTORY_TOKENS)

    def test_seq_mean_token_mean_divides_a_trajectory_by_its_own_tokens_times_the_trajectories(self):
        update = ReinforceUpdate(UpdateConfig.of(OPTIM, {"loss_agg_mode": "seq-mean-token-mean"}))
        masks = [torch.cat([torch.zeros(3), torch.ones(n), torch.zeros(2)]) for n in self.TRAJECTORY_TOKENS]

        divisors = [
            update._token_divisor(mask, self.BATCH_RESPONSE_TOKENS, len(self.TRAJECTORY_TOKENS)) for mask in masks
        ]

        assert divisors == [n * len(self.TRAJECTORY_TOKENS) for n in self.TRAJECTORY_TOKENS]
        # every trajectory's tokens together weigh 1 / trajectories of its advantage
        assert [n / divisor for n, divisor in zip(self.TRAJECTORY_TOKENS, divisors, strict=True)] == pytest.approx(
            [1 / len(self.TRAJECTORY_TOKENS)] * len(self.TRAJECTORY_TOKENS)
        )

    @pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-mean"])
    def test_an_update_submits_each_trajectory_s_advantage_over_its_mode_s_divisor(self, groups, loss_agg_mode):
        update = ReinforceUpdate(UpdateConfig.of(OPTIM, {"loss_agg_mode": loss_agg_mode}))
        training_client = RecordingTrainingClient()
        # trajectories of one, two and three turns: their response tokens differ
        played_groups = [groups.play([True, False], turns=[1, 3]), groups.play([False, True, False], turns=[2, 3, 1])]

        asyncio.run(update.apply(training_client, played_groups, [0] * len(played_groups)))

        [(_, (data, _, _)), _] = training_client.requests
        advantages = [*GroupAdvantage.of([1.0, 0.0]), *GroupAdvantage.of([0.0, 1.0, 0.0])]
        token_ns = [turn_n * len(groups.answer) for turn_n in (1, 3, 2, 3, 1)]
        for datum, advantage, token_n in zip(data, advantages, token_ns, strict=True):
            submitted = datum.loss_fn_inputs["advantages"].to_torch()
            assert int((submitted != 0).sum()) == token_n
            divisor = sum(token_ns) if loss_agg_mode == "token-mean" else token_n * len(token_ns)
            assert submitted[submitted != 0].tolist() == pytest.approx([advantage / divisor] * token_n)

    def test_an_unknown_aggregation_is_refused(self):
        with pytest.raises(ValueError, match="loss_agg_mode"):
            ReinforceUpdate(UpdateConfig.of(OPTIM, {"loss_agg_mode": "seq-mean-token-sum"}))


def test_an_update_reports_its_loss_its_tokens_and_how_far_the_trainer_is_from_the_sampler(groups, update):
    training_client = RecordingTrainingClient()
    played_groups = [groups.play([True, False])]

    metrics = asyncio.run(update.apply(training_client, played_groups, [0] * len(played_groups)))

    [(_, (data, _, _)), _] = training_client.requests
    # how long the data took to build, the forward-backward and the whole update, and the SDK's estimate of the
    # request's bytes
    assert metrics.pop("update/build_s") >= 0
    assert metrics.pop("update/forward_backward_s") <= metrics.pop("update/s")
    assert metrics.pop("update/request_mb") == pytest.approx(
        sum(_estimate_datum_bytes_count_proto(datum) for datum in data) / BYTES_PER_MB
    )
    # how long before the request its oldest group's first turn was sampled: these groups just now
    assert 0 <= metrics.pop("update/oldest_group_age_s") < RECENT_S
    assert metrics == {
        "optimizer/grad_norm": RecordingTrainingClient.OPTIMIZER_METRICS["grad_norm"],  # the optimizer's own
        "update/pg_loss": 1.5,
        "update/groups": 1,
        "update/trajectories": 2,
        "update/response_tokens": 2 * 2 * len(groups.answer),
        "update/trained_tokens": sum(datum.model_input.length for datum in data),
        # the sampler's log-probs minus the trainer's, on the response tokens
        "update/sampler_kl": pytest.approx(RecordingTrainingClient.LOGPROB_SHIFT),
        "update/sampler_abs_gap": pytest.approx(RecordingTrainingClient.LOGPROB_SHIFT),
        # the trainer's probability of a response token over the sampler's
        "update/ratio_mean": pytest.approx(math.exp(-RecordingTrainingClient.LOGPROB_SHIFT)),
        "update/ratio_max": pytest.approx(math.exp(-RecordingTrainingClient.LOGPROB_SHIFT)),
        # the sampler's mean negative log-prob of its tokens: the trainer's plus the shift under it
        "update/sampled_token_nll": pytest.approx(
            -(RecordingTrainingClient.SAMPLED_LOGPROB + RecordingTrainingClient.LOGPROB_SHIFT)
        ),
        # by staleness, an update without any its groups' all 0: every response token's gap in bucket 0
        "update/sampler_tokens_s0": 2 * 2 * len(groups.answer),
        "update/sampler_kl_s0": pytest.approx(RecordingTrainingClient.LOGPROB_SHIFT),
        "update/sampler_abs_gap_s0": pytest.approx(RecordingTrainingClient.LOGPROB_SHIFT),
        **{
            f"update/sampler_{kind}_{bucket}": 0
            for bucket in ("s1", "s2", "s3+")
            for kind in ("tokens", "kl", "abs_gap")
        },
    }


def test_the_sampler_s_gap_is_told_apart_by_each_group_s_staleness(groups, update):
    played_groups = [groups.play([True, False], turns=[1, 1]), groups.play([False, True], turns=[2, 2])]

    metrics = asyncio.run(update.apply(RecordingTrainingClient(), played_groups, staleness=[0, 2]))

    answer_n = len(groups.answer)
    assert (metrics["update/sampler_tokens_s0"], metrics["update/sampler_tokens_s2"]) == (2 * answer_n, 4 * answer_n)
    assert metrics["update/sampler_tokens_s1"] == metrics["update/sampler_tokens_s3+"] == 0
    assert metrics["update/sampler_abs_gap_s0"] == pytest.approx(RecordingTrainingClient.LOGPROB_SHIFT)
    assert metrics["update/sampler_abs_gap_s1"] == 0.0


def test_an_update_with_a_sequence_past_the_model_s_context_sends_nothing(groups):
    update = ReinforceUpdate(UpdateConfig.of(OPTIM, ALGORITHM, {"max_context": 10}))
    training_client = RecordingTrainingClient()

    with pytest.raises(ContextOverflow, match="past model.max_context=10"):
        asyncio.run(update.apply(training_client, [groups.play([True, False])], [0]))

    assert training_client.requests == []
