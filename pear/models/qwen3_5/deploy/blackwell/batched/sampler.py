import numpy as np
import torch
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from pear.models.qwen3_5.rollout.nonfinite_logits import NonfiniteLogits
from pear.models.qwen3_5.rollout.sampler import RolloutRejectionSampler, RolloutSampler


class Tp1Sampler(RolloutSampler):
    """vLLM's sampler of a TP=1 Blackwell replica: one fused kernel returning int64 token IDs directly."""

    ROW_CTAS = 16  # CTAs cooperating on each row of logits (csrc/sampler.cu)

    def draw(
        self, logits: torch.Tensor, temperature: torch.Tensor, num_logprobs: int
    ) -> tuple[torch.Tensor, LogprobsTensors, torch.Tensor]:
        q = torch.empty_like(logits)
        q.exponential_()
        sampled, ids, logprobs, ranks, nonfinite = torch.ops.pear_deploy_blackwell_tp1.fused_sample(
            logits, q, temperature, num_logprobs, self.ROW_CTAS, long_ids=True
        )

        return sampled, LogprobsTensors(ids, logprobs, ranks), nonfinite


class Tp1VerifyStatus(NonfiniteLogits):
    """The TP=1 verify operators' status of each request of a step (csrc/verify_sampler_tp1.cu), copied to the host as
    NonfiniteLogits' counts and raised on by the step's output."""

    def raise_if_any(self, step: int) -> None:
        statuses = self.host_counts.numpy()
        failed_requests = np.flatnonzero(statuses)
        if failed_requests.size == 0:
            return

        listed = [(self.req_ids[request], int(statuses[request])) for request in failed_requests[: self.LISTED_ROWS]]
        more = (
            f"; and {failed_requests.size - self.LISTED_ROWS} more" if failed_requests.size > self.LISTED_ROWS else ""
        )
        raise RuntimeError(
            f"step {step} {self.kernel} request status {listed}{more} (1 nonfinite, 2 empty, 4 metadata)"
        )


class Tp1GreedyRejectionSampler(RejectionSampler):
    """vLLM's rejection sampling of a TP=1 replica's verify steps of greedy drafts at each request's temperature, as
    one fused operator over the target's dense rows (csrc/verify_sampler_tp1.cu); vLLM's RejectionSampler for every
    other step."""

    MAX_VOCABULARY = 248320  # the widest logits row the operators take: the target head's vocabulary
    MAX_WIDTH = 8  # the most verify rows of a request the operators take, its bonus row included
    STATUS_KERNEL = "TP1 verify"  # the operators, as an error about their requests names them

    def __init__(self, sampler: RolloutSampler, spec_config, device: torch.device):
        super().__init__(sampler, spec_config, device)
        self.is_served = (
            spec_config.rejection_sample_method in RolloutRejectionSampler.METHODS
            and spec_config.draft_sample_method == "greedy"
            and not self.enable_adaptive_verification
            and not self.fly_window_size
        )

    def __call__(self, logits: torch.Tensor, input_batch: InputBatch, draft_logits=None) -> SamplerOutput:
        slots = input_batch.idx_mapping_np
        width = self.num_speculative_steps + 1
        # the operators verify greedy drafts by the lossless rule on contiguous fp32 or bf16 rows, for requests whose
        # logits vLLM neither masks, constrains nor returns log-probs of
        if (
            not self.is_served
            or self.synthetic_conditional_rates is not None
            or draft_logits is not None
            or self.sampler.compute_nans
            or input_batch.has_structured_output_reqs
            or not 1 <= width <= self.MAX_WIDTH
            or logits.dtype not in (torch.float32, torch.bfloat16)
            or logits.ndim != 2
            or not logits.is_contiguous()
            or not logits.shape[0]
            or not 1 <= logits.shape[1] <= self.MAX_VOCABULARY
            or self.sampler.may_mask_logits[slots].any()
            or self.sampler.get_logprobs_dims(slots) is not None
        ):
            return super().__call__(logits, input_batch, draft_logits)

        batch = (
            logits,
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            input_batch.seq_lens,
            self.sampler.req_states.prefill_len.gpu,
        )

        # every request greedy: the argmax operator; else each request at its temperature and seed
        sampling_states = self.sampler.sampling_states
        if sampling_states.temperature.np[slots].any():
            sampled, counts, rejected, status = torch.ops.pear_deploy_blackwell_tp1.verify_tp1_sample(
                *batch, sampling_states.temperature.gpu, sampling_states.seeds.gpu, width
            )
        else:
            sampled, counts, rejected, status = torch.ops.pear_deploy_blackwell_tp1.verify_tp1_greedy(*batch, width)
        Tp1VerifyStatus.report(self.STATUS_KERNEL, status, input_batch.req_ids)

        return SamplerOutput(sampled, None, None, counts, rejected)
