from __future__ import annotations

import asyncio
import contextlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import hydra
import tinker
from omegaconf import DictConfig

from pear.agent_loop.episode import EpisodeFile
from pear.tinker.rollout import Rollout, SampledTrajectory
from pear.tinker.run import TinkerRun
from pear.tinker.sampling_workers import SamplingWorkers
from pear.tinker.schedule import ScheduledEpisode
from pear.utils.logging_utils import get_logger

logger = get_logger(__name__, default_level="INFO")  # an evaluation's summary belongs to its log


class EmbodiedEvaluation(TinkerRun):
    """An evaluation on Tinker: one pass over the episodes of the episode files on the model's weights, every finished
    trajectory recorded."""

    DUMP_DIR_NAME = "val_dumps"  # under the run directory

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)
        self._family_slots: dict[str, asyncio.Semaphore] = {}  # by capped env class, the room of its groups

    async def play(self, service_client: tinker.ServiceClient, rollout: Rollout) -> None:
        model, step = self.config.model, self.config.trainer.eval_step
        output_dir = Path(self.config.run_dir) / self.DUMP_DIR_NAME
        records_path, summary_path = output_dir / f"eval_{step}.jsonl", output_dir / f"eval_{step}_summary.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        # the summary stands for an evaluation that recorded every episode: an earlier evaluation's is removed first
        summary_path.unlink(missing_ok=True)
        # the weights a training kept for sampling, else the base model's: sampled by this process, or by the run's
        # sampling workers on its handle (rollout.sampling_clients), each with its own SDK upload window
        sampling_client = await service_client.create_sampling_client(
            **({"base_model": model.name} if model.checkpoint is None else {"model_path": model.checkpoint})
        )
        sampler: tinker.SamplingClient | SamplingWorkers = sampling_client
        if self.config.rollout.sampling_clients > 1:
            self._sampler = sampling_client
            await self._start_workers(sampling_client.get_sampler_handle(), step)
            sampler = self._workers

        episodes = [
            ScheduledEpisode(episode_file.env_class, env_args, episode_file.data_source(env_args))
            for episode_file in map(EpisodeFile, self.config.data.val_files)
            for env_args in episode_file.episodes()
        ]

        # a capped family's groups run at most so many at once, the others' unhindered
        self._family_slots = {env_class: asyncio.Semaphore(n) for env_class, n in rollout.group_caps().items()}
        records = []
        # a group at a time, as they finish: an evaluation that is ended early keeps the episodes it finished
        groups = [asyncio.ensure_future(self._group(rollout, sampler, episode, step)) for episode in episodes]
        try:
            with records_path.open("w") as records_file:
                for finished_group in asyncio.as_completed(groups):
                    try:
                        group_records = [self._record(step, trajectory) for trajectory in await finished_group]
                    except Exception as failure:  # its episode is missing from the records: no summary is written
                        logger.warning("GROUP_FAILED %r", failure)
                        continue
                    records_file.writelines(json.dumps(record) + "\n" for record in group_records)
                    records_file.flush()
                    records.extend(group_records)
        finally:
            # ended early (a SIGTERM, a failure): its groups wind down before the workers and the session close
            await self._cancel(groups)

        if len(records) != len(episodes) * self.config.rollout.n:
            raise RuntimeError(f"{len(records)} of {len(episodes) * self.config.rollout.n} trajectories finished")
        summary = self.summarize(step, records)
        summary_path.write_text(json.dumps(summary, indent=1))
        logger.info("EVALUATION %s", json.dumps(summary))

    @staticmethod
    def summarize(step: int, records: list[dict[str, Any]]) -> dict[str, Any]:
        """pear/eval/embodied.py's summary, the mean score overall and per data source, with how and how long."""
        scores = defaultdict(list)
        for record in records:
            scores[record["data_source"]].append(record["score"])

        return {
            "step": step,
            "episodes": len(records),
            "score": sum(record["score"] for record in records) / len(records),
            "by_data_source": {
                source: {"episodes": len(source_scores), "score": sum(source_scores) / len(source_scores)}
                for source, source_scores in sorted(scores.items())
            },
            "end_reason": {
                reason: sum(record["end_reason"] == reason for record in records)
                for reason in sorted({record["end_reason"] for record in records})
            },
            "response_tokens_mean": sum(record["response_tokens"] for record in records) / len(records),
            "sampled_turns_mean": sum(record["sampled_turns"] for record in records) / len(records),
        }

    async def _group(
        self,
        rollout: Rollout,
        sampler: tinker.SamplingClient | SamplingWorkers,
        episode: ScheduledEpisode,
        step: int,
    ) -> list[SampledTrajectory]:
        """Returns the group of one episode, run once its family has room."""
        async with self._family_slots.get(episode.env_class, contextlib.nullcontext()):
            return await rollout.group(sampler, episode.env_class, episode.env_args, episode.data_source, step)

    async def _cancel(self, groups: list[asyncio.Future]) -> None:
        """Cancels the groups still under way and waits at most TERMINATE_CLOSE_S for them to wind down."""
        unfinished_groups = [group for group in groups if not group.done()]
        for group in unfinished_groups:
            group.cancel()

        if unfinished_groups:
            await asyncio.wait(unfinished_groups, timeout=self.TERMINATE_CLOSE_S)

    @staticmethod
    def _record(step: int, trajectory: SampledTrajectory) -> dict[str, Any]:
        """Returns one trajectory's record: pear/eval/embodied.py's keys but its texts, then Tinker's own."""
        # no input/output: an episode's prompts carry its frames, and its turns' texts are in the turn log
        # ($PEAR_LOG_DIR/turns_<pid>.jsonl); verl's num_turns counts user turns too, so the sampled ones are named apart
        episode = trajectory.episode
        return {
            "step": step,
            "uid": trajectory.uid,
            "data_source": trajectory.data_source,
            "score": float(episode.success),
            # as the agent loop fills verl's: the episode's record and the reward's extra info
            "extra_fields": {
                "episode": episode.record(),
                "reward_extra_info": {"success": float(episode.success), "done": float(episode.done)},
            },
            "task": trajectory.task,
            "sampled_turns": len(trajectory.trajectory.transitions),
            "end_reason": trajectory.end_reason.value,
            "response_tokens": trajectory.response_token_n,
            "sampled_tokens": trajectory.usage.sampled,
            "prefill_tokens": trajectory.usage.prefill,
            "cached_prefill_tokens": trajectory.usage.cached_prefill,
        }


@hydra.main(config_path="../configs/tinker", config_name="embodied", version_base=None)
def main(config: DictConfig) -> None:
    EmbodiedEvaluation(config).run()


if __name__ == "__main__":
    main()
