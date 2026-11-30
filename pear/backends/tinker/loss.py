from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import tinker
import torch
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.data_processing import trajectory_to_data
from tinker_cookbook.rl.types import Trajectory as CookbookTrajectory
from tinker_cookbook.rl.types import Transition

from .rollout import Trajectory


def group_advantages(rewards: list[float], normalize: bool = True) -> list[float]:
    scores = torch.tensor(rewards, dtype=torch.float32)
    if len(scores) < 2:
        raise ValueError("GRPO training requires at least two trajectories per group")
    advantages = scores - scores.mean()
    if normalize:
        advantages /= scores.std() + 1e-6
    return advantages.tolist()


def stable_reinforce_data(trajectory: Trajectory, advantage: float, normalizer: int) -> list[tinker.Datum]:
    """Use Cookbook's multimodal shifts and provenance, with PEAR's batch-wide token weighting."""
    transitions = []
    for index, turn in enumerate(trajectory.turns):
        if not turn.sequence_id:
            raise ValueError("stable_reinforce requires a recorded sequence_id for every sampled turn")
        if len(turn.logprobs) != len(turn.tokens) or not np.isfinite(turn.logprobs).all():
            raise ValueError("missing or non-finite sampled log probabilities")
        last = index == len(trajectory.turns) - 1
        transitions.append(
            Transition(
                ob=turn.prompt,
                ac=TokensWithLogprobs(tokens=turn.tokens, maybe_logprobs=turn.logprobs, sequence_id=turn.sequence_id),
                reward=trajectory.reward if last else 0.0,
                episode_done=last,
            )
        )
    data = trajectory_to_data(
        CookbookTrajectory(transitions=transitions, final_ob=tinker.ModelInput.from_ints([])),
        traj_advantage=advantage / normalizer,
        include_provenance=True,
    )
    for datum in data:
        # Native loss accepts three tensors. Observation masking is already encoded in zero advantages
        # and provenance spans; Cookbook's additional diagnostic mask is not a loss input.
        datum.loss_fn_inputs.pop("mask")
    return data


def training_batches(groups, config) -> tuple[int, Iterator[list[tinker.Datum]]]:
    trajectories = [trajectory for group in groups for trajectory in group.trajectories]
    normalizer = sum(t.generated_tokens for t in trajectories)
    if normalizer == 0:
        raise ValueError("the selected batch contains no generated tokens")

    def batches():
        batch, tokens = [], 0
        for group in groups:
            advantages = group_advantages(
                [t.reward for t in group.trajectories], config.algorithm.norm_adv_by_std_in_grpo
            )
            for trajectory, advantage in zip(group.trajectories, advantages, strict=True):
                for datum in stable_reinforce_data(trajectory, advantage, normalizer):
                    if batch and tokens + datum.model_input.length > config.tinker.train_request_tokens:
                        yield batch
                        batch, tokens = [], 0
                    batch.append(datum)
                    tokens += datum.model_input.length
        if batch:
            yield batch

    return normalizer, batches()
