import asyncio
import hashlib
import json
import time

import pytest
import tinker

from pear.tinker.rollout import SamplingWeights, TrajectoryRollout
from pear.tinker.update import GroupAdvantage, GroupsExpired, ReinforceUpdate, SessionRefused
from tinker_rigs import ZERO_ACTION, Answers, RecordingTrainingClient, ScriptedEnvClient, ScriptedSampler, UpdateConfig

OPTIM = {"learning_rate": 2e-5, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.0, "grad_clip_norm": 0.0}
TURNS = 3


class Played:
    """A trajectory of the toy env over ``turns`` turns, on a sampler that records each turn's request: its prompt,
    and the sequence it sampled (sequence-1, sequence-2, ...)."""

    def __init__(self, config, conversation, renderer, monkeypatch, success: bool = True, turns: int = TURNS) -> None:
        monkeypatch.setattr(ScriptedEnvClient, "done_at", turns)
        monkeypatch.setattr(ScriptedEnvClient, "succeeds", success)
        # answers of different lengths, so that a span off by a turn shows
        answers = Answers(renderer)
        action = json.dumps(ZERO_ACTION)
        self.answers = [answers.of(f"Moving {'far ' * i}.\n\n```json\n{action}\n```") for i in range(turns)]
        self.sampler = ScriptedSampler(self.answers)
        rollout = TrajectoryRollout(
            config, conversation, renderer, SamplingWeights(self.sampler, 0), {"task": "push_cube"}, 0, None
        )
        self.trajectory = asyncio.run(rollout.run("uid", "push_cube", 0))

    def prompt(self, sequence_id: str) -> list:
        return self.positions(self.sampler.prompts[int(sequence_id.removeprefix("sequence-")) - 1])

    def sampled(self, sequence_id: str) -> list[int]:
        return self.answers[int(sequence_id.removeprefix("sequence-")) - 1]

    @classmethod
    def group(cls, config, conversation, renderer, monkeypatch) -> list:
        """A group of two played trajectories, the first a success."""
        return [cls(config, conversation, renderer, monkeypatch, success).trajectory for success in (True, False)]

    @staticmethod
    def update(**algorithm) -> ReinforceUpdate:
        """A stable_reinforce update at token-mean, ``algorithm`` over it."""
        return ReinforceUpdate(UpdateConfig.of(OPTIM, {"loss_agg_mode": "token-mean", **algorithm}))

    @staticmethod
    def positions(model_input: tinker.ModelInput) -> list:
        """A model input position by position: a token, or a frame's position as (its bytes' digest, its index)."""
        positions: list = []
        for chunk in model_input.chunks:
            if isinstance(chunk, tinker.EncodedTextChunk):
                positions += list(chunk.tokens)
            else:
                digest = hashlib.sha1(chunk.data).hexdigest()
                positions += [(digest, i) for i in range(chunk.length)]
        return positions


def test_each_turn_s_spans_name_its_own_sequence_on_its_own_tokens(config, conversation, renderer, monkeypatch):
    played = Played(config, conversation, renderer, monkeypatch)
    assert len(played.trajectory.trajectory.transitions) == TURNS

    sequence = ReinforceUpdate._sequence(played.trajectory, 1.0)
    datum = ReinforceUpdate._datum(sequence, token_divisor=100)

    inputs = Played.positions(datum.model_input)
    targets = datum.loss_fn_inputs["target_tokens"].to_torch().tolist()
    # the spans tile the input and the targets, each position named once
    assert sum(span.length for span in datum.model_input_spans) == len(inputs)
    assert sum(span.length for span in datum.loss_fn_input_spans) == len(targets)

    # over the input: a turn's new prompt tokens are those positions of its own request's prompt (the first turn's
    # whole prompt, then each user turn after the answer before it); its answer is what its own request sampled
    position, span_names = 0, []
    for span in datum.model_input_spans:
        span_inputs = inputs[position : position + span.length]
        if isinstance(span, tinker.PromptProvenanceSpan):
            assert span_inputs == played.prompt(span.sequence_id)[span.offset : span.offset + span.length]
            # a user turn starts where the request's prompt had the turns before it
            assert span.offset == position
        else:
            assert span_inputs == played.sampled(span.sequence_id)[span.offset : span.offset + span.length]
        span_names.append((type(span).__name__, span.sequence_id))
        position += span.length
    assert span_names == [
        (kind, f"sequence-{turn + 1}")
        for turn in range(TURNS)
        for kind in ("PromptProvenanceSpan", "SampledProvenanceSpan")
    ]

    # over the targets (the sequence after its first token): every answer token's row is named by its own sequence,
    # whole, at the rows the answer's tokens are the targets of
    position = 0
    for span in datum.loss_fn_input_spans:
        if isinstance(span, tinker.SampledProvenanceSpan):
            assert targets[position : position + span.length] == played.sampled(span.sequence_id)
            assert (span.offset, span.length) == (0, len(played.sampled(span.sequence_id)))
        position += span.length
    sampled_spans = [span for span in datum.loss_fn_input_spans if isinstance(span, tinker.SampledProvenanceSpan)]
    assert [span.sequence_id for span in sampled_spans] == [f"sequence-{turn + 1}" for turn in range(TURNS)]


def test_a_turn_without_a_sequence_id_has_no_stable_reinforce_datum(config, conversation, renderer, monkeypatch):
    played = Played(config, conversation, renderer, monkeypatch)
    played.trajectory.trajectory.transitions[1].ac.sequence_id = None

    with pytest.raises(RuntimeError, match="has no sequence_id"):
        ReinforceUpdate._sequence(played.trajectory, 1.0)


def test_stable_reinforce_trains_with_kl_coeff_0_and_its_optimizer_step_waits_for_the_gradient(
    config, conversation, renderer, monkeypatch
):
    group = Played.group(config, conversation, renderer, monkeypatch)
    training_client = RecordingTrainingClient()

    metrics = asyncio.run(Played.update().apply(training_client, [group], [0]))

    [(kind, (data, loss, loss_config)), (step, _)] = training_client.requests
    assert (kind, loss, loss_config, step) == ("forward_backward", "stable_reinforce", {"kl_coeff": 0.0}, "optim_step")
    for datum in data:
        # what the loss reads: the targets, the sampler's log-probs and the advantage, with each turn's provenance
        assert set(datum.loss_fn_inputs) == {"target_tokens", "logprobs", "advantages"}
        assert datum.model_input_spans and datum.loss_fn_input_spans
    # token-mean: each trajectory's advantage over the batch's response tokens
    advantages = [datum.loss_fn_inputs["advantages"].to_torch() for datum in data]
    response_tokens = metrics["update/response_tokens"]
    assert {round(float(a[a != 0][0]) * response_tokens, 4) for a in advantages} == {0.7071, -0.7071}


def test_stable_reinforce_at_seq_mean_token_mean_submits_each_advantage_over_its_own_tokens_times_the_trajectories(
    config, conversation, renderer, monkeypatch
):
    # a trajectory of one turn and one of three: their response tokens differ
    group = [
        Played(config, conversation, renderer, monkeypatch, success, turns).trajectory
        for success, turns in ((True, 1), (False, TURNS))
    ]
    training_client = RecordingTrainingClient()

    asyncio.run(Played.update(loss_agg_mode="seq-mean-token-mean").apply(training_client, [group], [0]))

    [(_, (data, _, _)), _] = training_client.requests
    token_ns = [sum(len(t.ac.tokens) for t in trajectory.trajectory.transitions) for trajectory in group]
    assert token_ns[0] != token_ns[1]
    for datum, advantage, token_n in zip(data, GroupAdvantage.of([1.0, 0.0]), token_ns, strict=True):
        submitted = datum.loss_fn_inputs["advantages"].to_torch()
        assert int((submitted != 0).sum()) == token_n
        assert submitted[submitted != 0].tolist() == pytest.approx([advantage / (token_n * 2)] * token_n)


def test_a_refused_stable_reinforce_update_ends_the_run_before_any_optimizer_step(
    config, conversation, renderer, monkeypatch
):
    group = Played.group(config, conversation, renderer, monkeypatch)
    training_client = RecordingTrainingClient()
    training_client.forward_backward_refusal = RuntimeError("400 - sampled sequence not found or expired for session")

    with pytest.raises(SessionRefused, match="retries nothing") as raised:
        asyncio.run(Played.update().apply(training_client, [group], [0]))

    # one request, refused: no optimizer step, no second try on the client
    assert [kind for kind, _ in training_client.requests] == ["forward_backward"]
    assert "not found or expired" in str(raised.value.__cause__)


class TestAgeLimit:
    """An update's age limit is checked once its data are built."""

    DATUM_S = 0.1  # how long a slow datum takes to build
    AGE_LIMIT_S = 0.15  # past a young group's age after two slow data, within it after two quick ones

    @pytest.mark.parametrize("datum_s, is_expired", [(0.0, False), (DATUM_S, True)])
    def test_the_age_limit_is_checked_once_the_update_s_data_are_built_right_before_its_request(
        self, config, conversation, renderer, monkeypatch, datum_s, is_expired
    ):
        group = Played.group(config, conversation, renderer, monkeypatch)
        original_datum = ReinforceUpdate._datum

        def slow_datum(*arguments):
            time.sleep(datum_s)  # building a datum takes a while
            return original_datum(*arguments)

        monkeypatch.setattr(ReinforceUpdate, "_datum", staticmethod(slow_datum))
        update = Played.update(max_sample_age_s=self.AGE_LIMIT_S)  # the group young when the update starts
        for trajectory in group:
            trajectory.sampled_at = time.monotonic()
        training_client = RecordingTrainingClient()

        if is_expired:
            with pytest.raises(GroupsExpired) as expiry_info:
                asyncio.run(update.apply(training_client, [group], [0]))
            assert expiry_info.value.indices == [0] and training_client.requests == []  # nothing sent
        else:
            metrics = asyncio.run(update.apply(training_client, [group], [0]))
            assert 0 <= metrics["update/oldest_group_age_s"] < update.max_age_s
