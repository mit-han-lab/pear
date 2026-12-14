from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states

from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.step import (
    Q4,
    Qwen4Abi,
    Qwen4DecodeStep,
    Qwen4DraftBinder,
    Qwen4ModelView,
)
from pear.utils.logging_utils import get_logger

if TYPE_CHECKING:  # annotations only
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.gpu.sample.sampler import Sampler

logger = get_logger(__name__, default_level="INFO")


class Qwen4SpecSampler:
    """The launch's rejection sampler (PH_SS_SCAN, PH_SS_VERIFY) of one request's verify step: greedy at temperature 0,
    else at its temperature with top-k and top-p, by block or standard verification."""

    MIN_ROWS = 2  # a verify step: the token and at least one draft

    @classmethod
    def is_applicable(cls, runner: GPUModelRunner, num_tokens: int, req_idx: int) -> bool:
        """Whether the launch samples the request's step: a DFlash2 draft's fp32 logits, no logits processing but
        temperature, top-k and top-p, no log-probs."""
        rejection_sampler, speculator = runner.rejection_sampler, runner.speculator
        if rejection_sampler is None or speculator is None:
            return False
        if rejection_sampler.synthetic_conditional_rates is not None or rejection_sampler.fly_window_size:
            return False
        if runner.adaptive_verification is not None or not cls.MIN_ROWS <= num_tokens <= Q4.TMAX:
            return False

        sampler = rejection_sampler.sampler
        draft_logits = getattr(speculator, "draft_logits", None)
        candidate_sampler = getattr(speculator, "candidate_sampler", None)

        return (
            cls.is_plain(sampler, req_idx)
            and sampler.sampling_states.max_num_logprobs(np.array([req_idx])) == NO_LOGPROBS
            and not sampler.compute_nans
            and candidate_sampler is not None
            and draft_logits is not None
            and draft_logits.row_mapping is None
            and draft_logits.values.dtype == torch.float32
            and draft_logits.values.shape[-1] == Q4.VOCAB
        )

    @staticmethod
    def is_plain(sampler: Sampler, req_idx: int) -> bool:
        """Whether the request's logits go to sampling as they are but temperature, top-k and top-p (no bias,
        penalties, bad words, min-p, thinking budget, custom processor or trace replay)."""
        states, budget = sampler.sampling_states, sampler.thinking_budget_state
        for processor in sampler.logits_processors:
            if hasattr(processor, "use_logit_bias"):
                is_active = processor.use_logit_bias[req_idx]
            elif hasattr(processor, "use_penalty"):
                is_active = processor.use_penalty[req_idx]
            elif hasattr(processor, "num_bad_words"):
                is_active = processor.num_bad_words.np[req_idx] > 0
            else:
                is_active = True
            if is_active:
                return False

        return not (
            states.min_p.np[req_idx] != 0.0
            or (budget.enabled and budget.use_thinking_budget[req_idx])
            or sampler.trace_replay_state is not None
        )

    @staticmethod
    def inputs(runner: GPUModelRunner, req_idx: int) -> dict[str, Any]:
        """The StepIn fields of the request's sampling: its draft's logits, candidates and scores, the draft output
        row, the seed, temperature, top-k, top-p and the verification rule."""
        rejection_sampler, speculator = runner.rejection_sampler, runner.speculator
        states = rejection_sampler.sampler.sampling_states
        candidates = speculator.candidate_sampler

        # the draft logits and cached candidates by request row, the realized scores and drafts by batch row (row 0)
        return dict(
            draft_logits_req=speculator.draft_logits.values[req_idx].data_ptr(),
            cached_cand_req=candidates.cached_candidate_ids[req_idx].data_ptr(),
            realized_scores_req=candidates.scores[0].data_ptr(),
            draft_tokens_out=speculator.draft_tokens[0].data_ptr(),
            seed_ptr=states.seeds.gpu[req_idx : req_idx + 1].data_ptr(),
            temperature=float(states.temperature.np[req_idx]),
            top_p=float(states.top_p.np[req_idx]),
            top_k=int(states.top_k.np[req_idx]),
            use_block_verif=int(rejection_sampler.use_block_verification),
        )

    @staticmethod
    def output(step: Qwen4DecodeStep, slot: int, num_tokens: int) -> SamplerOutput:
        """vLLM's rejection sampler output of the step, from its ring slot."""
        ring = step.ring

        return SamplerOutput(
            sampled_token_ids=ring["sampled"][slot, :num_tokens].view(1, num_tokens),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=ring["num_sampled"][slot : slot + 1],
            num_rejected=ring["num_rejected"][slot : slot + 1],
        )


class Qwen4LaunchedOutput(AsyncOutput):
    """V2's AsyncOutput of a launched step whose sampled tokens the next launch's PH_PREV copies into the host ring,
    else get_output copies its ring slot itself; get_output raises if the launch failed, before its tokens leave."""

    WAIT_US = 30_000_000  # get_output's wait for PH_PREV of the launch that took the slot (a hung launch: a copy)

    def __init__(
        self, model_runner_output: ModelRunnerOutput, sampler_output: SamplerOutput, step: Qwen4DecodeStep, slot: int
    ) -> None:
        # AsyncOutput's fields without its constructor, whose copies of the sampled tokens the host ring replaces
        num_tokens = sampler_output.sampled_token_ids.shape[1]
        self.model_runner_output, self.sampler_output = model_runner_output, sampler_output
        self.num_sampled_tokens, self.pending_aux_output = sampler_output.num_sampled, None
        self._has_fault, self._has_fault_gpu = None, None
        # no KV transfer's results to take: a step with a KV connector's work is not launched. No drafted and verified
        # counts either: the scheduler counts a launched step's scheduled drafts
        self.take_kv_transfer_results = None
        self.num_drafted_tokens_per_req_np, self.num_verified_tokens_per_req_np = None, None
        self.step, self.slot, self.seq, self.is_copied = step, slot, None, False
        self.num_launches = step.launch_count  # the launches up to the step's own, the last

        # the outputs on the host: the ring's rows PH_PREV fills, and vLLM's prompt log-probs
        self.sampled_token_ids = step.host_ring["sampled"][slot, :num_tokens].view(1, num_tokens).numpy()
        self.num_sampled_tokens_np = step.host_ring["num_sampled"][slot : slot + 1].numpy()
        self.logprobs_tensors, self.num_nans, self.sampling_mask_tensors = None, None, None
        self.prompt_logprobs_dict = {
            req_id: None if logprobs is None else logprobs.to_cpu_nonblocking()
            for req_id, logprobs in model_runner_output.prompt_logprobs_dict.items()
        }
        self.prompt_token_id_logprobs_dict = {
            req_id: logprobs.to("cpu", non_blocking=True)
            for req_id, logprobs in model_runner_output.prompt_token_id_logprobs_dict.items()
        }
        self.copy_event = torch.cuda.Event(blocking=True)  # recorded by copy_slot only

    def get_output(self) -> ModelRunnerOutput:
        if self.seq is None or not self.step.extension.ops().wait_flag(
            self.step.host_flags, self.slot, self.seq, self.WAIT_US
        ):
            self.copy_slot()

        output = super().get_output()
        # the launch's health words are on the host by now: they follow it on the stream, before the copies
        self.step.check(is_blocking=True, num_launches=self.num_launches)

        return output

    def copy_slot(self) -> None:
        """Copy the ring slot's outputs into the host ring on the current stream."""
        for name, host_tensor in self.step.host_ring.items():
            host_tensor[self.slot].copy_(self.step.ring[name][self.slot], non_blocking=True)
        self.is_copied = True
        self.copy_event.record()


class Qwen4DecodeLaunch:
    """vLLM's V2 model runner with every eligible verify step of a single request run as one megakernel launch."""

    SEQ_MASK = 0x7FFFFFFF  # the host ring flags' sequence wraps within non-negative int32 (wait_flag's)
    # the evaluation stack slots (8 bytes each) of through_ballast's frame: CPython opens one data stack chunk for it
    # and fits every deeper frame after it, where a hot call crossing a chunk boundary maps and unmaps a chunk each time
    STACK_BALLAST_SLOTS = 1 << 16
    # one model runner per process (TP1): the build that runs its step, and the step once its KV caches exist
    extension: type[Qwen4MegakernelExtension] | None = None
    step: Qwen4DecodeStep | None = None
    # the step just launched: its spec sampler's outputs (launch sampled), else its logits for vLLM's samplers
    pending_sampler_output: SamplerOutput | None = None
    pending_logits: torch.Tensor | None = None
    is_own_sample = False  # sample_tokens of the launched step is the launch's own (launched_sample_tokens)
    is_draft_launch = False  # the step just launched proposed its next drafts
    ring_slot: int | None = None  # the ring slot of the last own-sample launch
    # the last own-sample launch whose outputs the next launch's PH_PREV copies into the host ring, the flags' sequence
    pending_launch: dict[str, Any] | None = None
    seq = 0
    # the replay bank of each request's next launch (GDN records); a request without one starts from vLLM's states
    banks: dict[str, int] = {}
    const_inputs: dict[tuple[int, int], dict[str, torch.Tensor]] = {}  # (request row, T) -> own_inputs' index tensors

    @classmethod
    def install(cls, extension: type[Qwen4MegakernelExtension]) -> None:
        """Patch the worker's KV cache initialization and the V2 runner's step and sampling."""
        cls.extension = extension
        cls.through_ballast.__code__ = cls.through_ballast.__code__.replace(co_stacksize=cls.STACK_BALLAST_SLOTS)

        vllm_load_model = GPUModelRunner.load_model
        vllm_initialize = gpu_worker.Worker.initialize_from_config
        vllm_extend = gpu_worker.Worker.extend_kv_cache
        vllm_execute = GPUModelRunner.execute_model
        vllm_sample = GPUModelRunner.sample
        vllm_sample_tokens = GPUModelRunner.sample_tokens

        def load_model(self: Any, *args: Any, **kwargs: Any) -> None:
            vllm_load_model(self, *args, **kwargs)
            # before vLLM measures the memory beside its KV pool; the recipe's draft format, which the step checks
            # against the library's before any launch
            Qwen4DraftBinder.prepare(self.speculator.model, extension.draft_format(), is_sm103=extension.IS_SM103)
            torch.cuda.empty_cache()  # the SM103 experts unpacked from the arena: their converted blocks are free

        def initialize_from_config(self: Any, kv_cache_config: Any) -> None:
            vllm_initialize(self, kv_cache_config)
            cls.bind(self.model_runner)

        def extend_kv_cache(self: Any, num_blocks: int) -> None:
            torch.cuda.empty_cache()  # the warmup's freed blocks back to the device before the pool grows
            vllm_extend(self, num_blocks)
            cls.bind(self.model_runner)  # vLLM rebuilt its cache views over the committed blocks

        @torch.inference_mode()
        def execute_model(
            self: Any, scheduler_output: SchedulerOutput, intermediate_tensors: Any = None, dummy_run: bool = False,
            *args: Any, **kwargs: Any,
        ) -> Any:  # fmt: skip
            if not dummy_run and cls.step is not None:
                cls.step.check(is_blocking=False)
                for req_id in scheduler_output.finished_req_ids:
                    cls.banks.pop(req_id, None)
                reason = "intermediate tensors (pipeline parallelism)"
                if intermediate_tensors is None:
                    req_id, reason = cls.request_to_launch(self, scheduler_output)
                    if req_id is not None:
                        cls.launch(self, scheduler_output, req_id)
                        return None
                cls.refuse_vllm_step_after_launches(scheduler_output, reason)
            if cls.step is not None:  # vLLM's step follows every launch on the stream: the host does not wait
                cls.pending_launch = None

            # the wrapper's own frame would move the prefill's hot calls onto a data stack chunk boundary
            return cls.through_ballast(
                vllm_execute, self, scheduler_output, intermediate_tensors, dummy_run, *args, **kwargs
            )

        def sample(self: Any, hidden_states: torch.Tensor, input_batch: InputBatch, grammar_output: Any) -> Any:
            if cls.step is None or hidden_states.data_ptr() != cls.step.act["y"].data_ptr():
                return vllm_sample(self, hidden_states, input_batch, grammar_output)
            if cls.pending_sampler_output is not None:  # the launch sampled its step
                sampler_output, cls.pending_sampler_output = cls.pending_sampler_output, None
                return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

            logits, cls.pending_logits = cls.pending_logits, None
            if input_batch.num_draft_tokens == 0:
                sampler_output = self.sampler(logits, input_batch)
            else:
                sampler_output = self.rejection_sampler(logits, input_batch, self.speculator.draft_logits)

            return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

        def sample_tokens(self: Any, grammar_output: GrammarOutput | None) -> Any:
            if not cls.is_own_sample:
                return vllm_sample_tokens(self, grammar_output)

            cls.is_own_sample = False

            return cls.launched_sample_tokens(self)

        GPUModelRunner.load_model = load_model
        gpu_worker.Worker.initialize_from_config = initialize_from_config
        gpu_worker.Worker.extend_kv_cache = extend_kv_cache
        GPUModelRunner.execute_model = execute_model
        GPUModelRunner.sample = sample
        GPUModelRunner.sample_tokens = sample_tokens

    @classmethod
    def bind(cls, runner: GPUModelRunner) -> None:
        """The step over the runner's model and its caches' current views, after the last launch is done."""
        if cls.step is not None:
            cls.step.check(is_blocking=True)
            cls.step, cls.pending_launch, cls.ring_slot = None, None, None
            cls.banks.clear()
            logger.info("the decode megakernel rebinds to the KV cache's committed views")

        view = Qwen4ModelView.from_runner(runner, cls.extension)
        cls.step = Qwen4DecodeStep(view, cls.extension, runner.device)

    @classmethod
    def request_to_launch(cls, runner: GPUModelRunner, scheduler_output: SchedulerOutput) -> tuple[str | None, str]:
        """The request id of a verify step the megakernel runs (one request past its prompt), else None and why."""
        if len(scheduler_output.num_scheduled_tokens) != 1:
            return None, f"{len(scheduler_output.num_scheduled_tokens)} requests in one step"
        if scheduler_output.scheduled_new_reqs or scheduler_output.scheduled_encoder_inputs:
            return None, "a new request or encoder inputs in the step"
        if scheduler_output.kv_cache_block_copies or scheduler_output.kv_connector_metadata is not None:
            return None, "KV cache block copies or a KV connector"
        if scheduler_output.has_structured_output_requests:
            return None, "structured output"

        ((req_id, num_tokens),) = scheduler_output.num_scheduled_tokens.items()
        num_drafts = len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ()))
        # a request's verify steps of fewer drafts, near the model's length, are launched too: its GDN states are the
        # launches' from its first launch on
        if num_tokens != 1 + num_drafts or num_tokens > 1 + runner.num_speculative_steps:
            return None, f"{num_tokens} tokens (a verify step: 1 + up to {runner.num_speculative_steps} drafts)"
        cached_reqs = scheduler_output.scheduled_cached_reqs
        if req_id not in cached_reqs.req_ids:  # a resumed request is sent again in full, as a new one
            return None, "not a running request"
        req_idx = runner.req_states.req_id_to_index[req_id]
        if (
            cached_reqs.num_computed_tokens[cached_reqs.req_ids.index(req_id)]
            < runner.req_states.prefill_len.np[req_idx]
        ):
            return None, "a prompt token"

        return req_id, ""

    @classmethod
    def launch(cls, runner: GPUModelRunner, scheduler_output: SchedulerOutput, req_id: str) -> None:
        """Run vLLM's bookkeeping of the step, then its launch, and leave the runner's state for sample_tokens."""
        runner.draft_tokens_handler.begin_step(scheduler_output)
        runner.update_pp_decode_requests()
        runner.finish_requests(scheduler_output)
        runner.free_states(scheduler_output)
        runner.add_requests(scheduler_output)
        runner.update_requests(scheduler_output)
        runner.block_tables.apply_staged_writes()
        batch_req_state, _ = runner.gather_batch_req_state(scheduler_output, False)
        num_tokens = batch_req_state.num_tokens
        req_idx = runner.req_states.req_id_to_index[req_id]
        step = cls.step

        has_sampler = Qwen4SpecSampler.is_applicable(runner, num_tokens, req_idx)
        has_book = has_sampler and cls.can_book(runner, batch_req_state)
        # the fused draft proposes from the launch's own verdict of a full block, the next step's inputs on the device
        has_draft = has_book and num_tokens == Q4.TMAX
        if has_book:  # PH_BOOK writes the step's inputs on the device: V2's host-side batch only
            input_batch = cls.own_inputs(runner, scheduler_output, batch_req_state, req_idx)
        else:
            batch_desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=1)
            input_batch = runner.prepare_inputs(scheduler_output, batch_req_state, batch_desc, 0)

        # the GDN layers' accepted count, taken before vLLM moves the request's Mamba state to its current block
        # (prefix caching) and resets its own count; then the request's block-table rows for the drafter
        gdn_committed_ptr = cls.gdn_committed_ptr(runner, req_id, req_idx)
        block_tables = runner.block_tables.gather_block_tables(input_batch.idx_mapping, num_reqs_padded=1)
        runner.model_state.preprocess_state(
            input_batch, block_tables, runner.kv_cache_config, runner.req_states.num_computed_tokens.gpu
        )

        inputs = cls.host_inputs(runner, req_id, req_idx, num_tokens, has_book)
        inputs["gdn_committed_ptr"] = gdn_committed_ptr
        device_inputs = {"mamba_slots": cls.mamba_slots(runner, req_idx)}
        if not has_book:
            device_inputs.update(cls.prepared_inputs(runner, input_batch, req_idx, num_tokens))
        slot = None
        if has_sampler:
            slot = 0 if cls.ring_slot is None else (cls.ring_slot + 1) % Q4.RING  # the one after the last
            inputs.update(Qwen4SpecSampler.inputs(runner, req_idx), ring_slot=slot)
            inputs["flags"] |= Qwen4Abi.FLAG_SAMPLE
        if has_draft:
            inputs["flags"] |= Qwen4Abi.FLAG_DRAFT
        if has_book:
            inputs.update(cls.take_pending())
        step.launch(inputs, device_inputs, has_book=has_book, has_sampler=has_sampler, has_draft=has_draft)

        if has_sampler:
            cls.pending_sampler_output = Qwen4SpecSampler.output(step, slot, num_tokens)
        else:
            cls.pending_logits = step.act["logits"][:num_tokens]
        cls.is_own_sample = has_book
        cls.is_draft_launch = has_draft
        cls.ring_slot = slot
        runner.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=step.act["y"][:num_tokens],
            aux_hidden_states=[tap[:num_tokens] for tap in step.act["aux"]],
            dp_sync_state=None,
            finished_req_ids=scheduler_output.finished_req_ids,
            ec_connector_output=None,
            cudagraph_stats=None,
            num_spec_tokens_to_schedule=scheduler_output.num_spec_tokens_to_schedule,
        )

    @classmethod
    def can_book(cls, runner: GPUModelRunner, state: BatchReqState) -> bool:
        """Whether PH_BOOK writes the step's inputs, V2's prepare_inputs writing nothing else."""
        return (
            runner.adaptive_verification is None
            and not state.has_prefill
            and not runner.use_dcp
            and not runner.use_pp
            and runner.pcp_manager is None
        )

    @classmethod
    def own_inputs(
        cls, runner: GPUModelRunner, scheduler_output: SchedulerOutput, state: BatchReqState, req_idx: int
    ) -> InputBatch:
        """V2's InputBatch of the step over the buffers PH_BOOK writes, with no kernel launched."""
        num_tokens = state.num_tokens
        constants = cls.const_inputs.get((req_idx, num_tokens))
        if constants is None:
            device = runner.device
            constants = dict(
                idx_mapping=torch.tensor([req_idx], dtype=torch.int64, device=device),
                expanded_idx_mapping=torch.full((num_tokens,), req_idx, dtype=torch.int64, device=device),
                expanded_local_pos=torch.arange(num_tokens, dtype=torch.int32, device=device),
                query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32, device=device),
                logits_indices=torch.arange(num_tokens, dtype=torch.int64, device=device),
                cu_num_logits=torch.tensor([0, num_tokens], dtype=torch.int32, device=device),
            )
            cls.const_inputs[(req_idx, num_tokens)] = constants

        input_buffers = runner.input_buffers
        num_computed = runner.req_states.num_computed_tokens_np[state.idx_mapping_np]
        bounds = np.array([0, num_tokens], dtype=np.int32)

        return InputBatch(
            req_ids=state.req_ids, num_reqs=1, num_reqs_after_padding=1, idx_mapping=constants["idx_mapping"],
            idx_mapping_np=state.idx_mapping_np, expanded_idx_mapping=constants["expanded_idx_mapping"],
            expanded_local_pos=constants["expanded_local_pos"], num_scheduled_tokens=state.num_scheduled_tokens,
            num_tokens=num_tokens, num_tokens_after_padding=num_tokens, num_draft_tokens=num_tokens - 1,
            num_draft_tokens_per_req=np.array([num_tokens - 1], dtype=np.int32),
            query_start_loc=constants["query_start_loc"], query_start_loc_np=bounds,
            seq_lens=input_buffers.seq_lens[:1],
            seq_lens_cpu_upper_bound=torch.from_numpy((num_computed + num_tokens).astype(np.int32)),
            dcp_local_seq_lens=None, num_computed_tokens_np=num_computed, prefill_len_np=state.prefill_len_np,
            num_computed_prefill_tokens_np=state.num_computed_prefill_tokens_np,
            is_prefilling_np=state.is_prefilling_np, has_prefill=False, decode_graph_eligible=True,
            input_ids=input_buffers.input_ids[:num_tokens], positions=input_buffers.positions[:num_tokens],
            is_padding=input_buffers.is_padding[:num_tokens], logits_indices=constants["logits_indices"],
            cu_num_logits=constants["cu_num_logits"], cu_num_logits_np=bounds,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests, prompt_lens=None,
        )  # fmt: skip

    @classmethod
    def gdn_committed_ptr(cls, runner: GPUModelRunner, req_id: str, req_idx: int) -> int:
        """StepIn.gdn_committed_ptr: the address of the previous step's accepted count as it was sampled, which vLLM's
        preprocess_state resets to 1 at a Mamba block boundary (0 for a request's first launch, which reads none)."""
        if req_id not in cls.banks:
            return 0
        if cls.ring_slot is not None:  # the previous launch sampled its step: the count is in its ring slot
            return cls.step.ring["num_sampled"][cls.ring_slot].data_ptr()

        # vLLM's samplers took the previous launch's logits: vLLM's count, copied while it is still the sampled one
        num_accepted = runner.model_state.num_accepted_tokens_gpu
        cls.step.gdn_committed.copy_(num_accepted[req_idx : req_idx + 1])

        return cls.step.gdn_committed.data_ptr()

    @classmethod
    def host_inputs(
        cls, runner: GPUModelRunner, req_id: str, req_idx: int, num_tokens: int, has_book: bool
    ) -> dict[str, Any]:
        """The StepIn fields the host knows: the step's size, the request row, its M-RoPE delta, the replay bank, the
        Mamba states' block size, the address of vLLM's accepted count and the block-table rows."""
        bank = cls.banks.get(req_id)
        cls.banks[req_id] = 0 if bank is None else 1 - bank
        rope_state = runner.model_state.rope_state
        num_accepted = runner.model_state.num_accepted_tokens_gpu

        return dict(
            T=num_tokens,
            bank=cls.banks[req_id],
            flags=Qwen4Abi.FLAG_FIRST if bank is None else 0,
            req_idx=req_idx,
            mrope_delta=int(rope_state.prefill_delta.np[req_idx]) if rope_state is not None else 0,
            mamba_block_size=cls.step.view.mamba_block_size,
            committed_ptr=num_accepted.data_ptr() + num_accepted.element_size() * req_idx,
            **cls.step.block_table_rows(req_idx, [table.gpu for table in runner.block_tables.block_tables]),
            book_on=int(has_book),
        )

    @classmethod
    def mamba_slots(cls, runner: GPUModelRunner, req_idx: int) -> torch.Tensor:
        """StepIn.mamba_slots on the device: each Mamba group's state slot at the request's current block column
        (prefix caching's aligned slots), read and written in place."""
        # a one-element index gathers on the device: a 0-dim one would be read on the host, waiting for the GPU
        column = runner.model_state._mamba_state_idx_gpu[req_idx : req_idx + 1].long()
        rows = torch.stack(
            [runner.block_tables.block_tables[group].gpu[req_idx] for group in cls.step.view.groups.mamba]
        )

        return rows.index_select(1, column).expand(-1, 2)  # a group's [read, write] slots: the one block

    @classmethod
    def prepared_inputs(
        cls, runner: GPUModelRunner, input_batch: InputBatch, req_idx: int, num_tokens: int
    ) -> dict[str, torch.Tensor]:
        """The StepIn fields V2's prepare_inputs computed on the device: the tokens, the M-RoPE positions, the n-gram
        context, the committed tokens and the sequence length."""
        model_inputs = runner.model_state.prepare_inputs(input_batch, runner.req_states)
        positions = model_inputs.get("positions", input_batch.positions)
        if positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(len(Q4.MROPE_SECTION), -1)

        return dict(
            ids=input_batch.input_ids[:num_tokens],
            positions=positions[:, :num_tokens],
            ngram_ctx=model_inputs["ngram_context"][0],
            ctx=runner.req_states.num_computed_tokens.gpu[req_idx : req_idx + 1],
            L=input_batch.seq_lens[:1],
        )

    @classmethod
    def take_pending(cls) -> dict[str, int]:
        """The StepIn fields of PH_PREV: the last own-sample launch's ring slot to copy into the host ring, if its
        output has not copied it."""
        pending_launch, cls.pending_launch = cls.pending_launch, None
        if pending_launch is None or pending_launch["output"].is_copied:
            return dict(prev_pack=0, prev_seq=0)

        cls.seq = (cls.seq + 1) & cls.SEQ_MASK
        pending_launch["output"].seq = cls.seq

        return dict(prev_pack=Qwen4DecodeStep.prev_pack(pending_launch["slot"]), prev_seq=cls.seq)

    @classmethod
    def refuse_vllm_step_after_launches(cls, scheduler_output: SchedulerOutput, reason: str) -> None:
        """Raise if vLLM's kernels would run a step of a request whose earlier steps were launches (the Gated DeltaNet
        state in its current slot follows a launch's rows, rejected drafts included); a resumed request, sent again in
        full, starts over."""
        resumed_req_ids = {request.req_id for request in scheduler_output.scheduled_new_reqs}
        launched_req_ids = [req_id for req_id in scheduler_output.num_scheduled_tokens if req_id in cls.banks]
        for req_id in launched_req_ids:
            if req_id not in resumed_req_ids:
                raise RuntimeError(
                    f"request {req_id}'s step would run on vLLM's kernels after megakernel launches ({reason}): its "
                    "Gated DeltaNet states are the launches'"
                )
            cls.banks.pop(req_id)

    @classmethod
    def launched_sample_tokens(cls, runner: GPUModelRunner) -> Qwen4LaunchedOutput | None:
        """V2's sample_tokens of an own-sample launch, its outputs read from the host ring PH_PREV fills."""
        execute_state = runner.execute_model_state
        if execute_state is None:
            return None

        input_batch, hidden_states = execute_state.input_batch, execute_state.hidden_states
        runner.execute_model_state = None
        sampler_output, num_sampled, num_rejected = runner.sample(hidden_states, input_batch, None)
        prompt_logprobs_dict = runner.prompt_logprobs_worker.compute_prompt_logprobs(
            runner.model.compute_logits,
            hidden_states,
            input_batch,
            runner.req_states.all_token_ids.gpu,
            runner.req_states.num_computed_tokens.gpu,
            runner.req_states.prompt_len.np,
        )
        prompt_token_id_logprobs_dict = runner.prompt_logprobs_worker.compute_prompt_token_id_logprobs(
            runner.model.compute_logits, hidden_states, input_batch, runner.req_states.prompt_len.np
        )
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=None,
            prompt_logprobs_dict=prompt_logprobs_dict,
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
        )
        async_output = Qwen4LaunchedOutput(model_runner_output, sampler_output, cls.step, cls.ring_slot)
        cls.pending_launch = dict(slot=cls.ring_slot, output=async_output)
        model_runner_output.kv_connector_output = runner.kv_connector.post_forward(
            execute_state.finished_req_ids, defer_finalize=True
        )

        runner.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
        num_spec_tokens = execute_state.num_spec_tokens_to_schedule
        if cls.is_draft_launch:  # the launch's PH_DF_WALK wrote them, with the draft's caches and logits
            draft_tokens = runner.speculator.draft_tokens[: input_batch.num_reqs]
        else:
            states = runner.sampler.sampling_states
            with runner.draft_context():
                draft_tokens = runner.speculator.propose(
                    input_batch,
                    None,
                    None,
                    get_drafter_hidden_states(runner.model, hidden_states),
                    execute_state.aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    runner.req_states.last_sampled_tokens,
                    runner.req_states.next_prefill_tokens,
                    states.temperature.gpu,
                    states.seeds.gpu,
                    num_speculative_tokens=num_spec_tokens,
                )
        runner.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
        runner.draft_tokens_handler.set_draft_tokens(input_batch, draft_tokens[:, :num_spec_tokens])
        runner.kv_connector.finalize_step()

        return async_output

    @staticmethod
    def through_ballast(fn: Any, *args: Any, **kwargs: Any) -> Any:
        """fn(*args, **kwargs) above a frame of STACK_BALLAST_SLOTS evaluation stack slots."""
        return fn(*args, **kwargs)
