from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any, NamedTuple

from pear.agent_loop.episode import EpisodeFile
from pear.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ScheduledEpisode(NamedTuple):
    """An episode of a run's schedule: its family's env class, its env args and its data source."""

    env_class: str
    env_args: dict[str, Any]
    data_source: str


class EpisodeSchedule:
    """The episodes of a run's episode files in the order the run draws them: pass after pass over them all, each pass
    shuffled anew from the run's seed."""

    FINGERPRINT_CHARS = 16  # of the episodes' sha256, in hex

    def __init__(self, episode_files: list[str], seed: int, suite_weights: dict[str, int] | None = None) -> None:
        # (the family's env class, the env args, the data source) of every episode; a file listed k times weighs k, and
        # an episode of a data source data.suite_weights names k times as much (0: never drawn; one it does not name: 1)
        self.suite_weights = dict(suite_weights or {})
        files = list(map(EpisodeFile, episode_files))
        sources = {episode_file.data_source(env_args) for episode_file in files for env_args in episode_file.episodes()}
        for source, weight in self.suite_weights.items():
            if source not in sources or not isinstance(weight, int) or isinstance(weight, bool) or weight < 0:
                raise ValueError(
                    f"data.suite_weights: {source}={weight!r} is not a whole weight of a data source of {sources}"
                )
        self.episodes: list[ScheduledEpisode] = [
            ScheduledEpisode(episode_file.env_class, env_args, data_source)
            for episode_file in files
            for env_args in episode_file.episodes()
            for data_source in [episode_file.data_source(env_args)]
            for _ in range(self.suite_weights.get(data_source, 1))
        ]
        if not self.episodes:
            raise ValueError(f"no episode left to draw of {episode_files} with data.suite_weights {self.suite_weights}")
        by_source = Counter(episode.data_source for episode in self.episodes)
        logger.warning(  # a run's mark, as EPISODE_END: the logger's default level keeps it in the run's log
            "EPISODE_POOL %d episodes of %s, data.suite_weights %s: by data source %s",
            len(self.episodes),
            episode_files,
            self.suite_weights or None,
            dict(sorted(by_source.items())),
        )
        # which episodes, in which order and how many times: a checkpoint's position means something only for these
        self.fingerprint = hashlib.sha256(json.dumps(self.episodes, sort_keys=True).encode()).hexdigest()[
            : self.FINGERPRINT_CHARS
        ]
        self.seed = seed
        self.epoch = 0  # the pass over the episodes
        self.cursor = 0  # the episodes drawn of it
        self.order = self._order()

    def take(self, episode_n: int) -> list[ScheduledEpisode]:
        """Draws the next ``episode_n`` episodes, going on into the next passes where a pass runs out."""
        episodes = []
        while len(episodes) < episode_n:
            if self.cursor == len(self.order):
                self.epoch, self.cursor = self.epoch + 1, 0
                self.order = self._order()
            episodes.append(self.episodes[self.order[self.cursor]])
            self.cursor += 1

        return episodes

    def state(self) -> dict[str, Any]:
        """Returns where the schedule is, for a checkpoint."""
        return {"epoch": self.epoch, "cursor": self.cursor, "fingerprint": self.fingerprint}

    def restore(self, state: dict[str, Any]) -> None:
        """Puts the schedule where a checkpoint of its episodes left it, else at the start of a new pass over its own."""
        if state["fingerprint"] == self.fingerprint:
            self.epoch, self.cursor = state["epoch"], state["cursor"]
        else:
            logger.warning(
                "the checkpoint's schedule is of other episodes: a new pass over the %d episodes", len(self.episodes)
            )
            self.epoch, self.cursor = state["epoch"] + 1, 0
        self.order = self._order()

    def _order(self) -> list[int]:
        """Returns the order of the episodes in the current pass."""
        order = list(range(len(self.episodes)))
        random.Random(f"{self.seed}/{self.epoch}").shuffle(order)

        return order
