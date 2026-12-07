from __future__ import annotations

import asyncio
import json
import os
import time
import types
from pathlib import Path
from typing import Any

import tinker  # loaded with the worker, as the SDK's client would be: a request's prompt unpickles into it

# what a request does, by its prompt's first token
ANSWER, HANG, CRASH, SLOW, BLOCK, CANCEL, REFUSE, FAIL = range(8)
SLOW_S = 1.0  # a SLOW request's time
CRASH_STATUS = 3  # a CRASH request's worker's exit status
BAD_REQUEST = 400  # the status code of a request the service refuses
BLOCK_S = 120.0  # a BLOCK request stops its worker's event loop this long: a worker that cannot answer nor beat
GATE_CLOSED = "closed"  # a file in a handle's gate_dir: a worker that takes the handle then waits there, unacknowledged
GATE_WAIT_S = 120.0  # how long it waits: past any test
REFUSAL = "Error code: 400 - This ServiceClient is poisoned. We cannot run further operations against it."
FAILURE = "Error code: 400 - the prompt is longer than the model's context"


class FakeServiceError(Exception):
    """An error of the service as the SDK raises it: a status code and a message."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeHolder:
    """A worker's SDK holder: its session, and a cleanup that takes ``close_s`` and leaves a mark in ``closed_dir``."""

    def __init__(self, fields: dict[str, Any]) -> None:
        self.fields = fields

    def get_session_id(self) -> str:
        return self.fields["session_id"]

    def run_coroutine_threadsafe(self, coroutine: Any) -> asyncio.Future:
        return asyncio.ensure_future(coroutine)

    async def aclose(self) -> None:
        await asyncio.sleep(self.fields["close_s"])
        if self.fields["closed_dir"]:
            (Path(self.fields["closed_dir"]) / str(os.getpid())).write_text("closed")


class FakeSampler:
    """The sampling client a worker makes of a fake handle (the SDK's from_sampler_handle in a test)."""

    FIRST_TOKEN = 100  # an answer's tokens count up from it
    LOGPROB = -0.5  # of every answer token

    def __init__(self, fields: dict[str, Any]) -> None:
        self.fields = fields
        self._record_stability_info = fields["record"]
        self.holder = FakeHolder(fields)
        self.answer_n = 0

    @classmethod
    def handle(
        cls,
        session_id: str,
        weights: str,
        record_stability_info: bool = True,
        close_s: float = 0.0,
        closed_dir: str | None = None,
        gate_dir: str | None = None,
    ) -> str:
        """A fake handle: the session, whether it records stability info, its weights' name, its holder's cleanup and
        the gate a worker taking it waits at while GATE_CLOSED is in ``gate_dir``."""
        fields = {"session_id": session_id, "record": record_stability_info, "weights": weights}
        return json.dumps({**fields, "close_s": close_s, "closed_dir": closed_dir, "gate_dir": gate_dir})

    @classmethod
    def from_handle(cls, handle: str) -> FakeSampler:
        fields = json.loads(handle)  # a handle that is not JSON fails, as one the SDK cannot read
        gate_dir = fields.get("gate_dir")
        if gate_dir is not None and (Path(gate_dir) / GATE_CLOSED).exists():
            (Path(gate_dir) / f"{os.getpid()}.waiting").write_text("waiting")  # the process is up, its handle not taken
            time.sleep(GATE_WAIT_S)

        return cls(fields)

    async def sample(self, prompt: tinker.ModelInput, num_samples: int, sampling_params: Any) -> types.SimpleNamespace:
        command = prompt.to_ints()[0]
        if command == CRASH:
            os._exit(CRASH_STATUS)
        if command == HANG:
            await asyncio.Event().wait()
        if command == BLOCK:
            time.sleep(BLOCK_S)
        if command == CANCEL:  # the SDK cancelling its own request
            raise asyncio.CancelledError()
        if command in (REFUSE, FAIL):
            raise FakeServiceError(BAD_REQUEST, REFUSAL if command == REFUSE else FAILURE)
        if command == SLOW:
            await asyncio.sleep(SLOW_S)

        self.answer_n += 1
        token_n = sampling_params.max_tokens
        sequence = types.SimpleNamespace(
            tokens=list(range(self.FIRST_TOKEN, self.FIRST_TOKEN + token_n)),
            logprobs=[self.LOGPROB] * token_n,
            stop_reason="stop",
            sequence_id=f"{self.fields['session_id']}:{self.fields['weights']}:{os.getpid()}:{self.answer_n}",
        )
        return types.SimpleNamespace(sequences=[sequence] * num_samples, prompt_cache_hit_tokens=0)
