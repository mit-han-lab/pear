import types

import pytest
import tinker
from PIL import Image

from pear.tinker.context import TokenContext
from tinker_rigs import FRAME_SIZE, Answers

SYSTEM_PROMPT = "You are controlling a robot."
EFFORT = 0.5  # the renderer's thinking effort, in every rendering of a test


class Turns:
    """The user turns of a test's conversation, as an environment's conversation writes them."""

    @staticmethod
    def content(turn: int) -> list[dict]:
        """Returns the content of a user turn: its text, then a label and a frame per camera."""
        return [
            {"type": "text", "text": f'{{"arm": {{"x": {turn}.0}}}}\n\nThe current camera frames follow.'},
            {"type": "text", "text": "[front]"},
            {"type": "image", "image": Image.new("RGB", FRAME_SIZE, color=(turn, 0, 0))},
            {"type": "text", "text": "[wrist]"},
            {"type": "image", "image": Image.new("RGB", FRAME_SIZE, color=(0, turn, 0))},
        ]

    @staticmethod
    def frames(prompt: tinker.ModelInput) -> list[tinker.types.ImageChunk]:
        return [chunk for chunk in prompt.chunks if isinstance(chunk, tinker.types.ImageChunk)]


@pytest.fixture
def context(renderer) -> TokenContext:
    return TokenContext(renderer, {"effort": EFFORT})


def test_the_initial_prompt_is_the_rendering_of_the_system_prompt_and_the_first_user_turn(context, renderer):
    prompt = context.open(SYSTEM_PROMPT, Turns.content(0))

    text = renderer.tokenizer.decode(prompt.chunks[0].tokens)
    assert SYSTEM_PROMPT in text and f"Thinking effort level: {EFFORT}" in text and '{"arm": {"x": 0.0}}' in text
    assert [frame.format for frame in Turns.frames(prompt)] == ["png", "png"]
    # nothing of it is a response yet
    assert context.prompt_token_n == context.token_n == prompt.length
    assert context.response_token_n == 0


def test_the_next_prompt_is_the_prompt_before_the_answer_as_sampled_and_the_user_turn(context, renderer):
    first_prompt = context.open(SYSTEM_PROMPT, Turns.content(0))
    answer = Answers(renderer).action()
    message, _ = renderer.parse_response(answer)

    context.add_answer(answer)
    next_prompt = context.resume(message, Turns.content(1))

    first_tokens, next_tokens = TokenContext._flat(first_prompt), TokenContext._flat(next_prompt)
    assert next_tokens[: len(first_tokens) + len(answer)] == first_tokens + answer
    user_turn = next_tokens[len(first_tokens) + len(answer) :]
    assert '{"arm": {"x": 1.0}}' in renderer.tokenizer.decode([token for token in user_turn if isinstance(token, int)])
    assert len(Turns.frames(next_prompt)) == 4
    # the response is the answer and the user turn after it, a frame at its count of tokens
    assert context.token_n == next_prompt.length
    assert context.response_token_n == next_prompt.length - first_prompt.length


def test_a_frame_is_encoded_once_and_every_prompt_after_reads_the_same_bytes(context, renderer):
    first_prompt = context.open(SYSTEM_PROMPT, Turns.content(0))
    answer = Answers(renderer).action()
    context.add_answer(answer)

    next_prompt = context.resume(renderer.parse_response(answer)[0], Turns.content(1))

    assert [frame.data for frame in Turns.frames(next_prompt)[:2]] == [
        frame.data for frame in Turns.frames(first_prompt)
    ]


def test_an_answer_that_renders_otherwise_than_it_was_sampled_stays_as_it_was_sampled(context, renderer):
    context.open(SYSTEM_PROMPT, Turns.content(0))
    answer = Answers(renderer).action()
    # one token more before the end of its turn than the renderer writes for the message it parses to
    sampled_answer = answer[:-2] + renderer.tokenizer.encode(" ") + answer[-2:]
    message, _ = renderer.parse_response(sampled_answer)
    context.add_answer(sampled_answer)
    sequence_before = list(context.sequence)

    context.resume(message, Turns.content(1))

    assert context.sequence[: len(sequence_before)] == sequence_before
    # and the user turn after it is the one a rendering of the conversation ends with
    rendering = TokenContext._flat(renderer.build_generation_prompt(context.messages, effort=EFFORT))
    user_turn = context.sequence[len(sequence_before) :]
    assert user_turn == rendering[-len(user_turn) :]


def test_every_frame_is_encoded_as_png(renderer):
    context = TokenContext(renderer, {})

    prompt = context.open(SYSTEM_PROMPT, Turns.content(0))

    assert [frame.format for frame in Turns.frames(prompt)] == ["png", "png"]


def test_a_renderer_that_rewrites_earlier_turns_is_refused():
    rewriting_renderer = types.SimpleNamespace(has_extension_property=False)

    with pytest.raises(ValueError, match="rewrites a conversation's earlier turns"):
        TokenContext(rewriting_renderer, {})
