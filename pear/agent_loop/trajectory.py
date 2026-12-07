from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from pear.agent_loop.episode import EndReason, Episode
from pear.monitor.progress_tracker import ProgressTracker
from pear.sim.env import EpisodeLost
from pear.utils.file_utils import append_line

Played = TypeVar("Played")


class TrajectoryShell:
    """What an agent loop does around a trajectory's turns, on any backend: a lost episode's restarts, the turn log,
    the PARSE_FAILURE lines and the EPISODE_END record, each written to the loop's own ``logger``."""

    LOG_TAIL_CHARS = 300  # of the answer, logged when it has no usable json block
    # restarts of a trajectory whose environment state was lost (its environment process crashed): a third lost run
    # in a row fails the trajectory (and so its group)
    MAX_RESTARTS = 2

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger

    async def play(
        self,
        env_args: dict[str, Any],
        run: Callable[[Episode], Awaitable[Played]],
        close: Callable[[Episode], Awaitable[None]],
    ) -> tuple[Episode, Played]:
        """Returns the episode of the trajectory's run that was not lost and what ``run`` returned of it, every run's
        episode closed however the run ended."""
        # each run of the trajectory is an episode of its own; a run whose episode was lost (a stateful one) cannot go
        # on: the trajectory starts over in a new episode, the lost run discarded
        for restart in range(self.MAX_RESTARTS + 1):
            episode = Episode(env_args)
            try:
                return episode, await run(episode)
            except EpisodeLost as exc:
                if restart == self.MAX_RESTARTS:
                    raise
                self.logger.warning(
                    "TRAJECTORY_RESTART env=%s uid=%s restart=%d: %s", episode.env_args, episode.uid, restart + 1, exc
                )
            finally:
                await close(episode)

    def end(self, episode: Episode, end_reason: EndReason, task: str, uid: str, step: int) -> dict[str, Any]:
        """Logs the EPISODE_END record of a trajectory's episode under its group's ``uid`` and ``step``, reports it to
        the progress tracker and returns it."""
        record = {
            "env": episode.env_args,
            "task": task,
            "success": episode.success,
            "done": episode.done,
            "end_reason": end_reason.value,
            "num_chunks": episode.num_chunks,
            "executed_steps": len(episode.actions),
            "uid": uid,
            "step": step,
        }
        self.logger.warning("EPISODE_END %s", record)
        ProgressTracker.report_trajectory(record)

        return record

    def parse_failure(self, episode: Episode, reason: str, answer: str | None = None) -> None:
        """Logs why an answer gave no action, with the tail of the ``answer`` when there is one to show."""
        if answer is None:
            self.logger.warning("PARSE_FAILURE env=%s error=%r", episode.env_args, reason)
        else:
            self.logger.warning(
                "PARSE_FAILURE env=%s error=%r answer_tail=%r",
                episode.env_args,
                reason,
                answer[-self.LOG_TAIL_CHARS :],
            )

    def log_turn(self, episode: Episode, text: Callable[[], str]) -> None:
        """Writes the turn just generated, whose ``text`` it decodes, as one JSON line in
        $PEAR_LOG_DIR/turns_<pid>.jsonl: its caller looks at logs_turns() first."""
        # the reasoning can be read while the episodes run
        try:  # a diagnostic: it never ends an episode
            record = {
                "time": round(time.time(), 1),
                "uid": episode.uid,
                "env": episode.env_args,
                "turn": episode.num_chunks,
                "text": text(),
            }
            append_line(os.path.join(os.environ["PEAR_LOG_DIR"], f"turns_{os.getpid()}.jsonl"), json.dumps(record))
        except Exception as exc:
            self.logger.warning("turn log failed: %r", exc)

    @staticmethod
    def logs_turns() -> bool:
        """Whether turns are logged: PEAR_LOG_TURNS='0' in the process's environment turns it off."""
        return os.environ.get("PEAR_LOG_TURNS") != "0"
