from __future__ import annotations

import math
import time
from typing import Any

import tinker
import torch
from omegaconf import DictConfig, OmegaConf
from tinker_cookbook.rl.data_processing import trajectory_to_data

from pear.tinker.exceptions import RunEnding, SamplingSessionRefused
from pear.tinker.rollout import SampledTrajectory
from pear.utils.logging_utils import get_logger
from pear.utils.system_utils import BYTES_PER_MB

logger = get_logger(__name__, default_level="INFO")


class GroupAdvantage:
    """A group's advantages by algorithm.adv_estimator: GRPO's, or GRPO's on rewards shaped by the length penalty."""

    EPSILON = 1e-6  # added to the standard deviation: a group of equal rewards has advantage 0
    ESTIMATORS = ("grpo", "grpo_length_penalty")
    SUCCESS_REWARD = 1.0  # the reward the length penalty shapes: a success's, exactly

    def __init__(self, algorithm: DictConfig) -> None:
        self.estimator = algorithm.adv_estimator
        if self.estimator not in self.ESTIMATORS:
            raise ValueError(f"algorithm.adv_estimator={self.estimator!r}: one of {self.ESTIMATORS}")
        # the exponent of a success's generated tokens over its group's shortest success's
        self.length_penalty_coeff: float | None = algorithm.length_penalty_coeff
        if self.estimator == "grpo_length_penalty":
            coeff = self.length_penalty_coeff
            if coeff is None or isinstance(coeff, bool) or not (math.isfinite(coeff) and coeff >= 0):
                raise ValueError(
                    f"algorithm.length_penalty_coeff={coeff}: grpo_length_penalty needs it finite and 0 or more"
                )

    def advantages(self, group: list[SampledTrajectory]) -> list[float]:
        """Returns the advantage of each trajectory of a group."""
        rewards = [float(trajectory.episode.success) for trajectory in group]
        if self.estimator == "grpo":
            return self.of(rewards)

        return self.length_penalized(
            rewards, [self.generated_token_n(trajectory) for trajectory in group], self.length_penalty_coeff
        )

    def has_signal(self, group: list[SampledTrajectory]) -> bool:
        """Whether a group has an advantage to train on: its trajectories differ in success, or under the length
        penalty its successes' advantages differ by their lengths."""
        if len({trajectory.episode.success for trajectory in group}) > 1:
            return True
        if self.estimator == "grpo" or len(group) == 1:
            return False

        return any(advantage != 0.0 for advantage in self.advantages(group))

    @classmethod
    def of(cls, rewards: list[float]) -> list[float]:
        """Returns GRPO's advantage of each reward within its group."""
        scores = torch.tensor(rewards, dtype=torch.float32)
        # a group of one has nothing to compare with: its reward stands
        mean, std = (scores.mean(), scores.std()) if len(rewards) > 1 else (torch.tensor(0.0), torch.tensor(1.0))

        return ((scores - mean) / (std + cls.EPSILON)).tolist()

    @classmethod
    def length_penalized(cls, rewards: list[float], lengths: list[int], coeff: float) -> list[float]:
        """Returns the advantages of a group's rewards whose successes are shaped into max(1, L / L_min) ** -coeff."""
        scores = torch.tensor(rewards, dtype=torch.float32)
        successes = scores == cls.SUCCESS_REWARD
        shaped = scores
        if successes.any():
            token_ns = torch.tensor(lengths, dtype=torch.float32)
            shortest = token_ns[successes].min()
            shaped = torch.where(successes, (token_ns / shortest).clamp(min=1.0) ** -coeff, scores)
        if len(rewards) == 1:  # a group of one keeps its shaped reward
            return shaped.tolist()

        # a group of successes differs by length alone: only centred, else a small difference in length would weigh
        # as much as a success against a failure
        centred = shaped - shaped.mean()
        if not bool(successes.all()):
            centred = centred / (shaped.std() + cls.EPSILON)

        return centred.tolist()

    @staticmethod
    def generated_token_n(trajectory: SampledTrajectory) -> int:
        """The tokens a trajectory's turns sampled: its answers, without the user turns between them."""
        return sum(len(transition.ac.tokens) for transition in trajectory.trajectory.transitions)


class ReinforceUpdate:
    """One update of the policy on a step's groups: Tinker's stable_reinforce on its groups' advantages."""

    # Tinker's: each datum names, span by span, the sampled sequences its tokens are (their records on the service,
    # which the sampler kept with record_stability_info), so the sampling and the training must share a session
    LOSS = "stable_reinforce"
    LOSS_CONFIG = {"kl_coeff": 0.0}  # no KL term, which the service takes
    # how a batch's response tokens weigh: token-mean, each the same (a trajectory by its tokens); seq-mean-token-mean,
    # each trajectory the same, its tokens sharing its weight
    LOSS_AGG_MODES = ("token-mean", "seq-mean-token-mean")
    # the staleness buckets the sampler's gap is told apart by: a group's update minus its weights' version, the last
    # bucket every staleness from it up
    STALENESS_BUCKETS = (0, 1, 2, 3)

    def __init__(self, config: DictConfig) -> None:
        # the longest sequence the model's ID trains (the service refuses longer ones)
        self.max_context: int = config.model.max_context
        self.adam = tinker.AdamParams(**OmegaConf.to_container(config.optim))
        self.loss_agg_mode = config.algorithm.loss_agg_mode
        if self.loss_agg_mode not in self.LOSS_AGG_MODES:
            raise ValueError(f"algorithm.loss_agg_mode={self.loss_agg_mode!r}: one of {self.LOSS_AGG_MODES}")
        # a request naming a sampled sequence whose record expired ends the session: no group older than this goes
        # into one; None: no limit
        self.max_age_s: float | None = config.algorithm.max_sample_age_s
        self.advantage = GroupAdvantage(config.algorithm)

    async def apply(
        self,
        training_client: tinker.TrainingClient,
        groups: list[list[SampledTrajectory]],
        staleness: list[int],
    ) -> dict[str, float]:
        """Takes one optimizer step on the groups and returns its metrics, or raises GroupsExpired with none sent."""
        # each trajectory as one sequence: its turns' targets, the sampler's log-probs and its advantage on the
        # response tokens, which the mask marks
        build_start = time.monotonic()  # the data are built synchronously: the driver's event loop waits meanwhile
        sequences = []
        for group in groups:
            advantages = self.advantage.advantages(group)
            for trajectory, advantage in zip(group, advantages, strict=True):
                sequences.append(self._sequence(trajectory, advantage))
        masks = [sequence.loss_fn_inputs["mask"].to_torch() for sequence in sequences]
        response_token_n = int(sum(mask.sum() for mask in masks))
        data = [
            self._datum(sequence, self._token_divisor(mask, response_token_n, len(sequences)))
            for sequence, mask in zip(sequences, masks, strict=True)
        ]

        # the last moment before the request goes: its data are built, a group's age is what the service will see
        oldest_age_s = self.check_ages(groups)
        trained_token_n = sum(sequence.model_input.length for sequence in sequences)
        longest_token_n = max(sequence.model_input.length for sequence in sequences)
        # a datum past the model's context fails the request, and with it the session: the rollout's token budget
        # keeps every sequence within it, which this checks before the paid request goes
        if longest_token_n > self.max_context:
            raise ContextOverflow(
                f"a sequence of {longest_token_n} tokens is past model.max_context={self.max_context}: not sent"
            )
        start = time.monotonic()
        build_s = start - build_start
        output, optimizer_output, forward_backward_time = await self._step(training_client, data)

        # how far the trainer's log-probs of the response tokens are from the sampler's: on the same weights the
        # numerics' gap, on earlier ones the policies' too
        gaps = []
        for sequence, trained, mask in zip(sequences, output.loss_fn_outputs, masks, strict=True):
            gaps.append((sequence.loss_fn_inputs["logprobs"].to_torch() - trained["logprobs"].to_torch())[mask > 0])
        differences = torch.cat(gaps)
        ratios = torch.exp(-differences)  # the trainer's probability of a token over the sampler's
        # the sampler's negative log-prob of the tokens it sampled, on average: an estimate of its entropy a token
        sampled_logprobs = torch.cat(
            [
                sequence.loss_fn_inputs["logprobs"].to_torch()[mask > 0]
                for sequence, mask in zip(sequences, masks, strict=True)
            ]
        )

        metrics = {
            "update/pg_loss": output.metrics["loss:sum"],
            "update/groups": len(groups),
            "update/trajectories": len(sequences),
            "update/response_tokens": response_token_n,
            "update/trained_tokens": trained_token_n,
            "update/sampler_kl": differences.mean().item(),
            "update/sampler_abs_gap": differences.abs().mean().item(),
            "update/ratio_mean": ratios.mean().item(),
            "update/ratio_max": ratios.max().item(),
            "update/sampled_token_nll": -sampled_logprobs.mean().item(),
            "update/forward_backward_s": forward_backward_time - start,
            "update/s": time.monotonic() - start,
            "update/build_s": build_s,
            "update/request_mb": self._request_bytes(data) / BYTES_PER_MB,
            # how long before the request its oldest group's first turn was sampled
            "update/oldest_group_age_s": oldest_age_s,
        }
        # each group's update minus its weights' version
        trajectory_staleness = [
            group_staleness for group, group_staleness in zip(groups, staleness, strict=True) for _ in group
        ]
        metrics.update(self._staleness_gaps(gaps, trajectory_staleness))
        # the optimizer's own numbers, the gradient's norm before any clipping among them
        metrics.update(
            {f"optimizer/{key}": value for key, value in (getattr(optimizer_output, "metrics", None) or {}).items()}
        )
        return metrics

    def check_ages(self, groups: list[list[SampledTrajectory]]) -> float:
        """The oldest group's age, or GroupsExpired when groups are older than max_age_s."""
        ages = [SampledTrajectory.group_age_s(group) for group in groups]
        if self.max_age_s is not None:
            expired_indices = [i for i, age in enumerate(ages) if age is not None and age > self.max_age_s]
            if expired_indices:
                raise GroupsExpired(expired_indices, self.max_age_s)

        return max((age for age in ages if age is not None), default=float("nan"))

    @staticmethod
    def _sequence(trajectory: SampledTrajectory, advantage: float) -> tinker.Datum:
        """Returns a trajectory as the one sequence its turns extend, with spans naming each turn's sampled sequence."""
        sequences = trajectory_to_data(trajectory.trajectory, advantage, include_provenance=True)
        if len(sequences) != 1:
            raise RuntimeError(
                f"the turns of a trajectory make {len(sequences)} sequences: every prompt must extend the turn before"
            )
        if sequences[0].model_input_spans is None:
            raise RuntimeError("a turn of the trajectory has no sequence_id: its datum names no sampled sequence")

        return sequences[0]

    def _token_divisor(self, mask: torch.Tensor, response_token_n: int, trajectory_n: int) -> float:
        """What a trajectory's advantage is divided by on each of its response tokens, by algorithm.loss_agg_mode."""
        # token-mean: the batch's response tokens; seq-mean-token-mean: its own response tokens times the batch's
        # trajectories, the mean over the trajectories of each one's mean over its tokens
        if self.loss_agg_mode == "token-mean":
            return float(response_token_n)
        # a trajectory without a response token has no token to weigh: its divisor is never used
        return float(max(int(mask.sum()), 1) * trajectory_n)

    @staticmethod
    def _datum(sequence: tinker.Datum, token_divisor: float) -> tinker.Datum:
        """Returns a sequence as the loss takes it: its advantage over ``token_divisor`` on each response token."""
        advantages = sequence.loss_fn_inputs["advantages"].to_torch() / token_divisor
        # an RL loss takes exactly these: the prompt tokens' advantage is 0, so their ratio weighs nothing
        inputs = {
            "target_tokens": sequence.loss_fn_inputs["target_tokens"],
            "logprobs": sequence.loss_fn_inputs["logprobs"],
            "advantages": tinker.TensorData.from_torch(advantages),
        }
        datum = tinker.Datum(model_input=sequence.model_input, loss_fn_inputs=inputs)

        return datum.with_provenance(
            model_input=sequence.model_input_spans, loss_fn_inputs=sequence.loss_fn_input_spans
        )

    async def _step(self, training_client: tinker.TrainingClient, data: list[tinker.Datum]) -> tuple[Any, Any, float]:
        """The loss's forward-backward and the optimizer's step: their outputs and when the gradient was back."""
        # the optimizer step waits for the gradient: a refusal (a sequence the service no longer has, or one of
        # another session, ends the session: its client refuses everything after) leaves the weights as they were
        try:
            output = await training_client.forward_backward(data, self.LOSS, dict(self.LOSS_CONFIG))
        except Exception as failure:
            status_code = failure.status_code if isinstance(failure, tinker.APIStatusError) else None
            if not SamplingSessionRefused.says({"status_code": status_code, "message": str(failure)}):
                raise
            raise SessionRefused(
                "the service refused stable_reinforce's forward_backward. A sampled sequence it cannot find (its "
                "record expired, or it is of another session) ends the training's session, whose client refuses "
                "every request after: the run ends here, before any optimizer step, and retries nothing on it. A "
                "resubmission resumes from the last checkpoint in a new session and samples its groups anew."
            ) from failure
        forward_backward_time = time.monotonic()
        optimizer_output = await training_client.optim_step(self.adam)

        return output, optimizer_output, forward_backward_time

    @staticmethod
    def _request_bytes(data: list[tinker.Datum]) -> int:
        """The bytes the SDK estimates the update's data take on the wire."""
        # the SDK's private estimate, imported here: a rename of it fails this metric's step, not the module's import
        from tinker.lib.public_interfaces.training_client import _estimate_datum_bytes_count_proto

        return sum(_estimate_datum_bytes_count_proto(datum) for datum in data)

    def _staleness_gaps(self, gaps: list[torch.Tensor], staleness: list[int]) -> dict[str, float]:
        """The sampler's mean gap, mean absolute gap and response tokens by the trajectories' staleness bucket."""
        metrics: dict[str, float] = {}
        last_bucket = self.STALENESS_BUCKETS[-1]
        for bucket in self.STALENESS_BUCKETS:
            name = f"s{bucket}+" if bucket == last_bucket else f"s{bucket}"
            bucket_gaps = [
                gap
                for gap, trajectory_staleness in zip(gaps, staleness, strict=True)
                if trajectory_staleness == bucket or (bucket == last_bucket and trajectory_staleness > last_bucket)
            ]
            bucket_gap = torch.cat(bucket_gaps) if bucket_gaps else torch.zeros(0)
            metrics[f"update/sampler_tokens_{name}"] = int(bucket_gap.numel())
            metrics[f"update/sampler_kl_{name}"] = bucket_gap.mean().item() if bucket_gap.numel() else 0.0
            metrics[f"update/sampler_abs_gap_{name}"] = bucket_gap.abs().mean().item() if bucket_gap.numel() else 0.0
        return metrics


class ContextOverflow(RunEnding):
    """A request past model.max_context, refused before it is sent: the run's own bound failed."""


class SessionRefused(RunEnding):
    """The service refused a training request that names sampled sequences: the session may be over, so the run ends."""


class GroupsExpired(Exception):
    """An update's groups, by their ``indices``, older than its age limit as it was about to be submitted."""

    def __init__(self, indices: list[int], max_age_s: float) -> None:
        super().__init__(f"{len(indices)} groups older than {max_age_s:.0f} s at the update's submission")
        self.indices = indices
