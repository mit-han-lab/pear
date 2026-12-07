import asyncio
import json
import os

import pytest
from tinker_cookbook.rl.data_processing import trajectory_to_data

from pear.agent_loop.episode import EndReason
from pear.agent_loop.trajectory import TrajectoryShell
from pear.sim.env import EpisodeLost
from pear.tinker.context import TokenContext
from pear.tinker.rollout import SampledTrajectory, SamplingWeights, TrajectoryRollout
from tinker_rigs import ZERO_ACTION, Answers, ScriptedEnvClient, ScriptedSampler

ENV_ARGS = {"task": "push_cube", "trial_id": 3}
UID = "group-uid"
STEP = 5


class Play:
    """One trajectory on a scripted sampler and the toy env's scripted client."""

    def __init__(self, config, conversation, renderer, answers: list[list[int]]) -> None:
        self.sampler = ScriptedSampler(answers)
        self.client = conversation.client
        self.earlier_call_n = len(self.client.calls)  # of the plays before it on the same conversation
        self.rollout = TrajectoryRollout(
            config, conversation, renderer, SamplingWeights(self.sampler, STEP), ENV_ARGS, 0, None
        )

    def run(self) -> SampledTrajectory:
        return asyncio.run(self.rollout.run(UID, "push_cube", STEP))

    def calls(self) -> list[str]:
        """The calls the conversation's client got from this play, in order."""
        return [call for call, _ in self.client.calls[self.earlier_call_n :]]


@pytest.fixture
def answers(renderer) -> Answers:
    return Answers(renderer)


def test_a_trajectory_plays_until_the_environment_ends_its_episode(
    config, conversation, renderer, answers, trajectory_records
):
    play = Play(config, conversation, renderer, [answers.action(), answers.action()])

    trajectory = play.run()

    assert play.calls() == ["open", "step", "step", "close"]
    assert trajectory.end_reason is EndReason.ENV and trajectory.episode.success and trajectory.episode.num_chunks == 2
    assert (trajectory.uid, trajectory.data_source) == (UID, "push_cube")
    # the reward is the environment's success, on the turn that ended the episode
    assert [(turn.reward, turn.episode_done) for turn in trajectory.trajectory.transitions] == [
        (0.0, False),
        (1.0, True),
    ]
    # the second prompt is the first, the first answer and the user turn after it
    first_prompt, second_prompt = (TokenContext._flat(turn.ob) for turn in trajectory.trajectory.transitions)
    assert second_prompt[: len(first_prompt) + len(answers.action())] == first_prompt + answers.action()
    assert trajectory_records == [
        {
            "env": ENV_ARGS,
            "task": "push_cube",
            "success": True,
            "done": True,
            "end_reason": "env",
            "num_chunks": 2,
            "executed_steps": 2,
            "uid": UID,
            "step": STEP,
        }
    ]


def test_a_trajectory_s_turns_are_one_sequence_with_the_answers_as_its_response(
    config, conversation, renderer, answers
):
    trajectory = Play(config, conversation, renderer, [answers.action(), answers.action()]).run()

    [sequence] = trajectory_to_data(trajectory.trajectory, 1.0, include_provenance=False)

    answer_n = len(answers.action())
    assert int(sequence.loss_fn_inputs["mask"].to_torch().sum()) == 2 * answer_n
    # the last turn's answer ends the sequence: no user turn follows it
    assert (
        trajectory.response_token_n == sequence.model_input.length + 1 - trajectory.trajectory.transitions[0].ob.length
    )
    assert sequence.loss_fn_inputs["target_tokens"].to_torch().tolist()[-answer_n:] == answers.action()


def test_an_episode_that_fails_is_a_trajectory_without_reward(config, conversation, renderer, answers, monkeypatch):
    monkeypatch.setattr(ScriptedEnvClient, "succeeds", False)

    trajectory = Play(config, conversation, renderer, [answers.action(), answers.action()]).run()

    assert trajectory.end_reason is EndReason.ENV and not trajectory.episode.success
    assert trajectory.trajectory.transitions[-1].reward == 0.0


@pytest.mark.parametrize(
    ("text", "thinking"),
    [
        ("I am done.", "think"),  # no json block
        ("```json\n{'arm': 1}\n```", "think"),  # a block that is no JSON
        ('```json\n{"arm": {"x": 0.0}}\n```', "think"),  # JSON that is no action of the family: a part is missing
        ("I am done.", f"```json\n{json.dumps(ZERO_ACTION)}\n```"),  # an action only in the thinking
    ],
)
def test_an_answer_without_a_usable_action_ends_the_episode(config, conversation, renderer, answers, text, thinking):
    play = Play(config, conversation, renderer, [answers.of(text, thinking)])

    trajectory = play.run()

    assert trajectory.end_reason is EndReason.PARSE and not trajectory.episode.success
    assert play.calls() == ["open", "close"]  # nothing of it reaches the environment
    assert len(trajectory.trajectory.transitions) == 1


def test_an_answer_that_does_not_end_its_turn_has_no_action(config, conversation, renderer, answers):
    play = Play(config, conversation, renderer, [answers.action()[:-1]])  # without the token that ends the turn

    trajectory = play.run()

    assert trajectory.end_reason is EndReason.PARSE
    assert play.calls() == ["open", "close"]


def test_a_turn_may_use_what_is_left_of_the_budget_and_the_turn_that_uses_it_up_ends_the_episode(
    config, conversation, renderer, answers, monkeypatch
):
    answer = answers.action()
    # an episode of two answers has one user turn between them
    user_turn_n = Play(config, conversation, renderer, [answer, answer]).run().response_token_n - 2 * len(answer)
    monkeypatch.setattr(ScriptedEnvClient, "done_at", 10)
    monkeypatch.setattr(TrajectoryRollout, "MIN_TURN_TOKENS", 1)  # half an answer is room enough here
    # room for one answer, the user turn after it and half an answer
    config.rollout.max_response_tokens = len(answer) + user_turn_n + len(answer) // 2
    play = Play(config, conversation, renderer, [answer, answer])

    trajectory = play.run()

    assert [params.max_tokens for params in play.sampler.sampling_params] == [
        config.rollout.max_response_tokens,
        len(answer) // 2,
    ]
    assert trajectory.end_reason is EndReason.BUDGET
    assert trajectory.response_token_n == config.rollout.max_response_tokens
    assert play.calls() == ["open", "step", "close"]  # the cut answer has no action for the environment


def test_a_user_turn_that_does_not_fit_the_budget_ends_the_episode_and_no_turn_reads_it(
    config, conversation, renderer, answers, monkeypatch
):
    monkeypatch.setattr(ScriptedEnvClient, "done_at", 10)
    answer = answers.action()
    config.rollout.max_response_tokens = len(answer) + 1  # the answer fits, the user turn after it does not
    play = Play(config, conversation, renderer, [answer, answer])

    trajectory = play.run()

    assert trajectory.end_reason is EndReason.BUDGET
    assert len(play.sampler.prompts) == len(trajectory.trajectory.transitions) == 1


def test_an_episode_ends_within_the_sequence_the_model_s_training_takes(
    config, conversation, renderer, answers, monkeypatch
):
    answer = answers.action()
    prompt_n = Play(config, conversation, renderer, [answer, answer]).run().trajectory.transitions[0].ob.length
    monkeypatch.setattr(ScriptedEnvClient, "done_at", 10)
    config.model.max_context = prompt_n + len(answer) // 2
    play = Play(config, conversation, renderer, [answer])

    trajectory = play.run()

    assert play.sampler.sampling_params[0].max_tokens == len(answer) // 2
    assert trajectory.end_reason is EndReason.BUDGET


def test_a_family_s_response_budget_goes_before_the_run_s(config, conversation, renderer, answers):
    conversation.config["response_budget"] = 9

    play = Play(config, conversation, renderer, [answers.action()])
    play.run()

    assert play.sampler.sampling_params[0].max_tokens == 9


def test_a_sampling_call_carries_the_run_s_sampling_and_the_renderer_s_stop(config, conversation, renderer, answers):
    config.rollout.sampling = {"temperature": 0.7, "top_p": 0.9, "top_k": 50}
    play = Play(config, conversation, renderer, [answers.action(), answers.action()])

    play.run()

    params = play.sampler.sampling_params[0]
    assert (params.temperature, params.top_p, params.top_k) == (0.7, 0.9, 50)
    assert params.stop == renderer.get_stop_sequences()


def test_a_trajectory_counts_the_tokens_its_sampling_calls_took(config, conversation, renderer, answers):
    play = Play(config, conversation, renderer, [answers.action(), answers.action()])

    trajectory = play.run()

    assert trajectory.usage.sampled == 2 * len(answers.action())
    assert trajectory.usage.prefill == sum(prompt.length for prompt in play.sampler.prompts)
    assert trajectory.usage.cached_prefill == 2 * ScriptedSampler.CACHE_HIT_TOKENS


def test_a_lost_episode_starts_the_trajectory_over_in_a_new_episode(
    config, conversation, renderer, answers, monkeypatch
):
    monkeypatch.setattr(ScriptedEnvClient, "lost_step_n", 1)
    play = Play(config, conversation, renderer, [answers.action()] * 3)

    trajectory = play.run()

    assert play.calls() == ["open", "step", "close", "open", "step", "step", "close"]
    assert len({uid for _, uid in conversation.client.calls}) == 2  # an episode of its own each run
    # the lost run's turn is discarded, its tokens were billed all the same
    assert len(trajectory.trajectory.transitions) == 2
    assert trajectory.usage.sampled == 3 * len(answers.action())


def test_a_trajectory_whose_episode_is_lost_three_times_in_a_row_fails(
    config, conversation, renderer, answers, monkeypatch
):
    monkeypatch.setattr(ScriptedEnvClient, "lost_step_n", TrajectoryShell.MAX_RESTARTS + 1)
    play = Play(config, conversation, renderer, [answers.action()] * (TrajectoryShell.MAX_RESTARTS + 1))

    with pytest.raises(EpisodeLost):
        play.run()

    assert play.calls() == ["open", "step", "close"] * (TrajectoryShell.MAX_RESTARTS + 1)


def test_every_turn_the_model_generates_is_logged_with_its_episode(
    config, conversation, renderer, answers, tmp_path, monkeypatch
):
    trajectory = Play(config, conversation, renderer, [answers.action(), answers.action()]).run()

    turns = [json.loads(line) for line in (tmp_path / f"turns_{os.getpid()}.jsonl").read_text().splitlines()]
    assert [(turn["uid"], turn["env"], turn["turn"]) for turn in turns] == [
        (trajectory.episode.uid, ENV_ARGS, 0),
        (trajectory.episode.uid, ENV_ARGS, 1),
    ]
    assert all("```json" in turn["text"] for turn in turns)


def test_the_turn_log_is_off_with_the_variable_that_turns_it_off(
    config, conversation, renderer, answers, tmp_path, monkeypatch
):
    monkeypatch.setenv("PEAR_LOG_TURNS", "0")

    Play(config, conversation, renderer, [answers.action(), answers.action()]).run()

    assert not (tmp_path / f"turns_{os.getpid()}.jsonl").exists()


def test_a_user_turn_that_leaves_an_answer_too_little_room_ends_the_episode_unsampled(
    config, conversation, renderer, answers, monkeypatch
):
    monkeypatch.setattr(TrajectoryRollout, "MIN_TURN_TOKENS", config.rollout.max_response_tokens)
    play = Play(config, conversation, renderer, [answers.action(), answers.action()])

    trajectory = play.run()

    assert trajectory.end_reason is EndReason.BUDGET and len(play.sampler.prompts) == 1
