from __future__ import annotations

import base64
import io
from typing import Any

import tinker
from PIL import Image
from tinker_cookbook.renderers import Message, Renderer


class TokenContext:
    """The conversation of one episode as the tokens the model reads: each turn's prompt is the prompt before it, the
    answer as it was sampled and the next user turn, so that the episode is one sequence."""

    IMAGE_FORMAT = "png"  # a frame's encoding, which the service takes in place of pixels: the simulator's pixels kept

    def __init__(self, renderer: Renderer, render_kwargs: dict[str, Any]) -> None:
        # only a renderer whose prompts extend each other gives every turn the answers before it as they were sampled
        if not renderer.has_extension_property:
            raise ValueError(f"the renderer {type(renderer).__name__} rewrites a conversation's earlier turns")

        self.renderer = renderer
        self.render_kwargs = render_kwargs  # of every rendering: what the model's renderer takes beside the messages
        self.messages: list[Message] = []  # the conversation, each answer as the renderer parsed it
        self.sequence: list[int | tinker.ModelInputChunk] = []  # its tokens, a frame as its chunk
        self.token_n = 0  # the sequence's length in tokens, a frame at its count
        self.prompt_token_n = 0  # the initial prompt's: the response is every token after it

    @property
    def response_token_n(self) -> int:
        """The tokens after the initial prompt: the answers and the user turns between them."""
        return self.token_n - self.prompt_token_n

    def open(self, system_prompt: str, content: list[dict[str, Any]]) -> tinker.ModelInput:
        """Starts the conversation with the system prompt and the first user turn and returns its prompt."""
        self.messages = [{"role": "system", "content": system_prompt}, self._user_message(content)]
        self.sequence = self._flat(self.renderer.build_generation_prompt(self.messages, **self.render_kwargs))
        self.token_n = self.prompt_token_n = self._token_n(self.sequence)

        return self.prompt()

    def add_answer(self, tokens: list[int]) -> None:
        """Appends the answer the model sampled after the last prompt."""
        self.sequence += tokens
        self.token_n += len(tokens)

    def resume(self, answer: Message, content: list[dict[str, Any]]) -> tinker.ModelInput:
        """Appends the next user turn after the last answer, which ``answer`` is as the renderer parsed it, and returns
        the next prompt."""
        user_message = self._user_message(content)
        rendering = self._flat(
            self.renderer.build_generation_prompt([*self.messages, answer, user_message], **self.render_kwargs)
        )

        # the user turn is what the rendering has after the answer: after the sequence where the answer renders as it
        # was sampled, else after the rendering's own answer
        answer_end = len(self.sequence)
        if rendering[:answer_end] != self.sequence:
            rendered_answer, _ = self.renderer.build_supervised_example([*self.messages, answer], **self.render_kwargs)
            answer_end = len(self._flat(rendered_answer))
        user_turn = rendering[answer_end:]

        self.messages += [answer, user_message]
        self.sequence += user_turn
        self.token_n += self._token_n(user_turn)

        return self.prompt()

    def prompt(self) -> tinker.ModelInput:
        """Returns the sequence as a model input: its runs of tokens as text chunks between its frames."""
        chunks: list[tinker.ModelInputChunk] = []
        tokens: list[int] = []

        for element in self.sequence:
            if isinstance(element, int):
                tokens.append(element)
                continue
            if tokens:
                chunks.append(tinker.EncodedTextChunk(tokens=tokens))
                tokens = []
            chunks.append(element)
        if tokens:
            chunks.append(tinker.EncodedTextChunk(tokens=tokens))

        return tinker.ModelInput(chunks=chunks)

    def _user_message(self, content: list[dict[str, Any]]) -> Message:
        """Returns a user turn's message, each frame encoded once: a rendering reads its bytes as they are."""
        return {
            "role": "user",
            "content": [
                {"type": "image", "image": self._data_uri(block["image"])} if block["type"] == "image" else block
                for block in content
            ],
        }

    def _data_uri(self, image: Image.Image) -> str:
        """Returns a frame as a PNG data URI."""
        buffer = io.BytesIO()
        image.save(buffer, format=self.IMAGE_FORMAT)

        return f"data:image/{self.IMAGE_FORMAT};base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"

    @staticmethod
    def _flat(model_input: tinker.ModelInput) -> list[int | tinker.ModelInputChunk]:
        """Returns a model input as one list: the tokens of its text chunks, every other chunk as it is."""
        elements: list[int | tinker.ModelInputChunk] = []
        for chunk in model_input.chunks:
            if isinstance(chunk, tinker.EncodedTextChunk):
                elements.extend(chunk.tokens)
            else:
                elements.append(chunk)

        return elements

    @staticmethod
    def _token_n(elements: list[int | tinker.ModelInputChunk]) -> int:
        """Returns the length of a flat list in tokens."""
        return sum(1 if isinstance(element, int) else element.length for element in elements)
