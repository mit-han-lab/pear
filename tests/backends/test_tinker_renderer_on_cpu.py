# ruff: noqa: E402 -- skip the optional backend before importing its modules
from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer, models
from transformers import AutoImageProcessor, AutoTokenizer, PreTrainedTokenizerFast, Qwen2VLImageProcessor

tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

from pear.backends.tinker.rollout import Conversation
from pear.backends.tinker.runtime import make_renderer


@pytest.fixture
def renderer(monkeypatch):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]})
    tokenizer.add_tokens(["<|endoftext|>", "\n"])
    # The actual processor and Cookbook renderer; only the asset download is substituted.
    processor = Qwen2VLImageProcessor(
        patch_size=16, merge_size=2, size={"shortest_edge": 65536, "longest_edge": 16777216}
    )
    loads = [
        Mock(return_value=tokenizer),
        Mock(side_effect=lambda *a, **kw: processor.__class__(**processor.to_dict())),
    ]
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", loads[0])
    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", loads[1])
    config = SimpleNamespace(
        tinker=SimpleNamespace(
            base_model="Qwen/Qwen3.8-27B",
            model_revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
            renderer="qwen3_8_xhigh_reasoning",
        )
    )
    renderer = make_renderer(config)
    for loader in loads:
        loader.assert_called_once_with(config.tinker.base_model, revision=config.tinker.model_revision)
    return renderer


@pytest.mark.parametrize("stop,separator", [("<|im_end|>", "\n"), ("<|endoftext|>", "")])
def test_qwen_stop_tokens_and_next_observation_header(renderer, stop, separator):
    encode = renderer.tokenizer.encode
    assert renderer.get_stop_sequences() == [encode("<|im_end|>")[0], encode("<|endoftext|>")[0]]
    content = [{"type": "text", "text": "State"}]
    conversation = Conversation(renderer, "Observe.", content)
    conversation.append_answer(encode(stop), stop)
    prefix = conversation.prompt.chunks
    prompt = conversation.next_prompt(content)
    assert prompt.chunks[: len(prefix)] == prefix
    assert prompt.chunks[len(prefix)].tokens == encode(separator + "<|im_start|>user\n")


def test_production_renderer_preserves_camera_pixels_order_and_token_positions(renderer):
    rng = np.random.default_rng(7)
    frames = [Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)) for size in [(64, 96), (320, 256)] * 2]

    def observation(images):
        return [{"type": "text", "text": "front and wrist cameras"}, *[{"type": "image", "image": im} for im in images]]

    actual = Conversation(renderer, "Observe the scene.", observation(frames[:2]))
    original = Conversation(renderer.renderer, "Observe the scene.", observation(frames[:2]))

    def check(left, right, expected_frames):
        assert left.length == right.length
        images = []
        for a, b in zip(left.chunks, right.chunks, strict=True):
            assert type(a) is type(b)
            assert a.length == b.length
            if isinstance(a, tinker.types.ImageChunk):
                assert a.format == "png"
                assert a.expected_tokens == b.expected_tokens
                frame = expected_frames[len(images)]
                np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(a.data))), np.asarray(frame))
                # These detailed frames expose the production JPEG bug that solid-color fixtures missed.
                assert not np.array_equal(np.asarray(Image.open(io.BytesIO(b.data))), np.asarray(frame))
                images.append(a)
            else:
                assert a.tokens == b.tokens
        assert len(images) == len(expected_frames)

    check(actual.prompt, original.prompt, frames[:2])
    for conversation in (actual, original):
        conversation.append_answer([1, 3, 0, 4, 2], "<think>move</think>")
    check(actual.next_prompt(observation(frames[2:])), original.next_prompt(observation(frames[2:])), frames)
