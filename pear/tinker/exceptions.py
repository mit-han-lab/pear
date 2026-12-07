from __future__ import annotations

from typing import Any


class RunEnding(RuntimeError):
    """An error that ends the run where it is raised, a group's failure included."""


class SamplingWorkerLost(RuntimeError):
    """The worker a request was sent to was lost before it answered."""


class SamplingRequestFailed(RuntimeError):
    """A request the SDK failed in its worker, with the error's name, status code and message."""

    def __init__(self, worker: int, error: dict[str, Any]) -> None:
        self.kind = error["kind"]
        self.status_code = error["status_code"]
        self.message = error["message"]
        super().__init__(f"sampling worker {worker}: {self.kind} ({self.status_code}): {self.message}")


class SamplingSessionRefused(SamplingRequestFailed, RunEnding):
    """A request the service refused because the session is over or the account may not go on."""

    # the service's words for a poisoned client and for a sequence the session no longer has
    PHRASES = ("serviceclient is poisoned", "not found or expired for session")
    STATUS_CODES = (401, 402, 403, 410)  # not signed in, not paying, not allowed; gone: the session has finished

    @classmethod
    def says(cls, error: dict[str, Any]) -> bool:
        """Whether a worker's error says the session is over or refused."""
        message = error["message"].lower()
        return error["status_code"] in cls.STATUS_CODES or any(phrase in message for phrase in cls.PHRASES)


class GroupFailures:
    """What a group's failure, or each failure an exception group of it holds, says of the run."""

    @classmethod
    def ends_run(cls, failure: BaseException) -> bool:
        """Whether ``failure``, or any failure an exception group of it holds, ends the run (RunEnding)."""
        inner = cls._grouped(failure)
        if inner is not None:
            return any(cls.ends_run(each) for each in inner)
        return isinstance(failure, RunEnding)

    @classmethod
    def is_worker_lost(cls, failure: BaseException) -> bool:
        """Whether ``failure`` is only a lost worker's, which the next group does not meet again."""
        inner = cls._grouped(failure)
        if inner is not None:
            return all(cls.is_worker_lost(each) for each in inner)
        return isinstance(failure, SamplingWorkerLost)

    @staticmethod
    def _grouped(failure: BaseException) -> tuple[BaseException, ...] | None:
        """The failures an exception group holds (a TaskGroup's), None for a single failure."""
        # by the attribute, not the type: the repository's lint targets Python 3.10, which has no BaseExceptionGroup
        inner = getattr(failure, "exceptions", None)
        return inner if isinstance(inner, tuple) else None
