from contextvars import ContextVar
from inspect import signature

import torch
from vllm import envs
from vllm.forward_context import get_forward_context
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
from vllm.v1.attention.backends import flashinfer as vllm_flashinfer
from vllm.v1.attention.backends.flashinfer import (
    FlashInferDecodeKernel,
    FlashInferImpl,
    FlashInferMetadataBuilder,
    FlashInferTrtllmAPIDecode,
)

from pear.models.qwen3_5.rollout.blackwell.attention import (
    AttentionStep,
    BlackwellFlashInferBackend,
    BlackwellFlashInferImpl,
    VerifyAttention,
)
from pear.models.qwen3_5.rollout.blackwell.flashinfer_launchers import TrtllmContextArguments, TrtllmDecodeArguments


class Tp1DecodeSplit:
    """vLLM's TRT-LLM decode launch of a replica on one GPU, each request given a share of the decode grid through
    FlashInfer's SM count, the same share in every batch under batch invariance."""

    DECODE_SMS = 32  # the grid budget of a single-token request in a batch that may leave SMs idle
    # the grid budget of a single-token request of a replica whose single-token batches all fill the device: one CTA per
    # KV head, the split vLLM's own launch takes there
    DRAFTING_DECODE_SMS = 4
    VERIFY_SMS = 16  # the grid budget of a multi-token request
    MAX_REQUESTS = 512  # the largest packed batch the workspace budget covers
    MAX_QUERY_TOKENS = 8  # the longest speculative block the workspace budget covers
    WORKSPACE_BYTES = 394 * 1024**2  # FlashInfer's scratch that the split grids need
    SEMAPHORE_GROUP = 8  # FlashInfer rounds its semaphores, one int32 per SM, up to a multiple of this

    def __init__(self, vllm_decode, flashinfer_sm_count, request_capacity, decode_sms):
        self.vllm_decode = vllm_decode
        self.decode_signature = signature(vllm_decode)
        self.flashinfer_sm_count = flashinfer_sm_count
        self.request_capacity = request_capacity
        self.decode_sms = decode_sms
        self.launch_sms = ContextVar("tp1_decode_sms", default=None)  # the budget of the launch in this thread

    @classmethod
    def install(cls, request_capacity: int, decode_sms: int) -> "Tp1DecodeSplit":
        """Wrap vLLM's decode launch and FlashInfer's SM count once in the process, with this engine's budget."""
        import flashinfer.decode as flashinfer_decode

        decode = vllm_flashinfer.trtllm_batch_decode_with_kv_cache
        if isinstance(decode, cls):
            decode.request_capacity, decode.decode_sms = request_capacity, decode_sms
            return decode

        split = cls(decode, flashinfer_decode.get_device_sm_count, request_capacity, decode_sms)
        flashinfer_decode.get_device_sm_count = split.device_sm_count
        vllm_flashinfer.trtllm_batch_decode_with_kv_cache = split

        return split

    def __call__(self, *args, **kwargs):
        arguments = self.decode_signature.bind(*args, **kwargs).arguments if args else kwargs
        if arguments.get("backend") != FlashInferDecodeKernel.TRTLLM_GEN.value:
            return self.vllm_decode(*args, **kwargs)

        query_len = arguments.get("q_len_per_req", 1) or arguments["max_q_len"]
        count = self.sm_count(
            arguments["seq_lens"].numel(),
            query_len,
            arguments["workspace_buffer"],
            arguments.get("multi_ctas_kv_counter_buffer"),
        )
        token = self.launch_sms.set(count)

        try:
            return self.vllm_decode(*args, **kwargs)
        finally:
            self.launch_sms.reset(token)

    def sm_count(self, requests: int, query_len: int, workspace: torch.Tensor, counter: torch.Tensor | None) -> int:
        """The SM count a launch of requests sizes its split from: each request's budget at the worker's capacity
        under batch invariance, so that the live batch does not change its share of the grid, and else at least the
        device's SMs over the live batch."""
        if (
            self.request_capacity > self.MAX_REQUESTS
            or query_len > self.MAX_QUERY_TOKENS
            or workspace.nbytes < self.WORKSPACE_BYTES
        ):
            return requests

        request_sms = self.decode_sms if query_len == 1 else self.VERIFY_SMS
        sharing_requests = self.request_capacity
        if not envs.VLLM_BATCH_INVARIANT:
            # a served replica's small batch spreads over the whole device, as vLLM's own launch does
            sharing_requests = max(1, requests)
            request_sms = max(request_sms, self.flashinfer_sm_count(workspace.device) // sharing_requests)

        if counter is not None:
            # the buffer's whole groups: FlashInfer's rounding of a count within them stays inside the buffer
            semaphores = counter.nbytes // torch.int32.itemsize // self.SEMAPHORE_GROUP * self.SEMAPHORE_GROUP
            request_sms = min(request_sms, max(1, semaphores // sharing_requests))

        return requests * request_sms

    def device_sm_count(self, device):
        """The launch's budget inside vLLM's decode in this thread, the device's SM count everywhere else."""
        count = self.launch_sms.get()
        return self.flashinfer_sm_count(device) if count is None else count


class Tp1VerifyAttention(VerifyAttention):
    """VerifyAttention of a replica on one GPU: the kernel on a grid of CTAs per request, CTAS_PER_HEAD a KV head as far
    as the model's context fills them, and the workspace of the fused verifier's partial heads
    (csrc/verify_attn_tp1.cu)."""

    CTAS_PER_HEAD = 32  # CTAs per KV head of a request
    TOKENS_PER_UNIT = 2 * VerifyAttention.PAGE  # two attention tiles form one scheduling unit
    SPLITS = 8  # slots per query head of the fused verifier's workspace
    STATS = 2  # the maximum and the sum after a partial head

    def __init__(
        self, device: torch.device, num_kv_heads: int, max_model_len: int, workspace_shape: tuple[int, int] | None
    ):
        # no partial buffers of the process's: on a grid per request the kernel takes a step's own
        pieces = min(self.CTAS_PER_HEAD, cdiv(max_model_len, self.TOKENS_PER_UNIT))
        # a request's CTAs; None: a piece per KV head of the layer it runs, a draft layer's too
        self.ctas = pieces * num_kv_heads if pieces > 1 else None

        # the fused verifier's partial heads [rows, query heads, SPLITS, head | STATS]; None: its own in every call
        self.partials = None
        if workspace_shape is not None:
            self.partials = torch.empty(
                *workspace_shape, self.SPLITS, self.HEAD_SIZE + self.STATS, dtype=torch.float32, device=device
            )

    @classmethod
    def create(
        cls, device: torch.device, num_kv_heads: int, max_model_len: int, workspace_shape: tuple[int, int] | None
    ) -> None:
        """Make the process's verifier, once, before CUDA-graph capture."""
        if VerifyAttention.instance is None:
            VerifyAttention.instance = cls(device, num_kv_heads, max_model_len, workspace_shape)

    def run(
        self, query, key, value, slot_mapping, cache, block_tables, seq_lens, num_requests, query_len, scale, output
    ) -> None:
        # a grid of whole heads also serves a layer whose KV head count differs from the target's
        ctas = self.ctas if self.ctas is not None else cache.size(1)
        torch.ops.pear_deploy_blackwell_tp1.verify_attention(
            query, key, value, slot_mapping, cache, block_tables, seq_lens, output, None, None,
            num_requests, query_len, scale, ctas, True,
        )  # fmt: skip


class Tp1AttentionStep:
    """The attention arguments of one TP=1 step, shared by its layers; single-token decode rows stay in place."""

    def __init__(self, md):
        self.num_decode_tokens = md.num_decode_tokens
        self.num_decodes = md.num_decodes
        self.q_len = md.decode.q_len_per_req if md.decode is not None else 1
        self.num_tokens = md.num_actual_tokens
        self.num_prefills = md.num_prefills
        workspace = vllm_flashinfer._get_trtllm_workspace_buffer()
        self.workspace = workspace
        self.workspace_bytes = workspace.numel() * workspace.element_size()

        if md.prefill is not None:
            prefill = md.prefill
            self.prefill_args = (
                prefill.block_tables,
                prefill.seq_lens,
                prefill.max_q_len,
                prefill.max_seq_len,
                prefill.cum_seq_lens_q,
                prefill.cum_seq_lens_kv,
            )

        self.order = None
        if md.decode is not None:
            decode = md.decode
            if self.num_decodes >= AttentionStep.SORT_MIN_ROWS and self.q_len > 1:
                self.order = torch.argsort(decode.seq_lens, descending=True)
                self.decode_args = (
                    decode.block_tables.index_select(0, self.order),
                    decode.seq_lens.index_select(0, self.order),
                    decode.max_seq_len,
                )
            else:
                self.decode_args = (decode.block_tables, decode.seq_lens, decode.max_seq_len)


class Tp1FlashInferImpl(BlackwellFlashInferImpl):
    """BlackwellFlashInferImpl of a replica on one GPU: Tp1DecodeSplit's grid for each request on the direct launcher
    too, the target's keys and values written by its page writer (csrc/draft_context.cu) and its verify blocks read by
    the fused verifier (csrc/verify_attn_tp1.cu)."""

    decode_split: Tp1DecodeSplit  # the process's, set as the GPU backend installs
    VERIFY_ROWS = 8  # causal query rows of a request's tile in the fused verifier
    # the storage dtype of the pages the target's writer takes, by the configured KV cache format
    TARGET_PAGE_DTYPES = {
        "auto": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp8": torch.uint8,
        "fp8_e4m3": torch.uint8,
    }

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None
    ):
        slot_mapping = get_forward_context().slot_mapping.get(layer.layer_name)
        if self.kv_sharing_target_layer_name is not None or key is None or value is None:
            slot_mapping = None

        if (
            slot_mapping is not None
            and attn_metadata is not None
            and VerifyAttention.eligible(attn_metadata, self.num_heads, self.num_kv_heads)
        ):
            verify_output = self.verify_step(
                layer,
                query,
                key,
                value,
                slot_mapping,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
            if verify_output is not None:
                return verify_output

        if slot_mapping is not None:
            self.do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

        if layer.is_draft_layer or not self.eligible(attn_metadata, kv_cache, output_scale):
            return FlashInferImpl.forward(
                self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )

        return self.attend(query, kv_cache, attn_metadata, output)

    def verify_step(self, layer, query, key, value, slots, cache, md, output, output_scale, output_block_scale):
        if (
            not layer.is_draft_layer
            and md.decode.q_len_per_req == self.VERIFY_ROWS
            # a BF16 cache only: an FP8 cache's verify rows take vLLM's TRT-LLM decode kernel at Tp1DecodeSplit's
            # per-request verify budget, which reads FP8 pages natively where this verifier widens them
            and cache.dtype == query.dtype == output.dtype == torch.bfloat16
            and self.has_target_cache(key, value, cache)
            and self.dcp_world_size == 1
            and self.sinks is None
            and self.window_left == -1
            and self.o_sf_scale is output_scale is output_block_scale is None
            and cache.stride(-1) == query.stride(-1) == output.stride(-1) == 1
        ):
            rows = md.num_decode_tokens
            torch.ops.pear_deploy_blackwell_tp1.target_cache_store(
                key[:rows], value[:rows], cache, slots[:rows], layer._k_scale, layer._v_scale
            )
            self.verify_from_cache(query, cache, md, output)

            return output

        if self.has_plain_cache(md, cache, output_scale):
            return self.attend_verify(query, key, value, slots, cache, md, output)

        return None

    def attend(self, query, kv_cache, md, output):
        """Launch TRT-LLM's context and decode kernels directly with TP=1's decode split budget."""
        if BlackwellFlashInferImpl.module is None:
            from flashinfer.decode import get_device_sm_count, get_trtllm_gen_fmha_module

            BlackwellFlashInferImpl.module = get_trtllm_gen_fmha_module()
            BlackwellFlashInferImpl.sm_count = get_device_sm_count(torch.device("cuda", torch.cuda.current_device()))
        module, sm_count = BlackwellFlashInferImpl.module, BlackwellFlashInferImpl.sm_count

        step = getattr(md, "_pear_attention_step", None)
        if step is None:
            step = md._pear_attention_step = Tp1AttentionStep(md)

        k_cache, v_cache = self.views.of(
            kv_cache,
            lambda cache: canonicalize_singleton_dim_strides(cache.permute(*md.kv_cache_layout.layer_view_order)).split(
                self.head_size, dim=-1
            ),
        )

        num_decode_tokens, num_tokens = step.num_decode_tokens, step.num_tokens
        if not query.is_contiguous():
            query = query.contiguous()
        counter = self._multi_ctas_kv_counter_buffer

        if num_tokens > num_decode_tokens:
            tables, lens, max_q, max_kv, cum_q, cum_kv = step.prefill_args
            context_arguments = TrtllmContextArguments(
                **self.FIXED_CONTEXT_ARGUMENTS,
                out=output[num_decode_tokens:num_tokens],
                query=query[num_decode_tokens:num_tokens],
                key_cache=k_cache,
                value_cache=v_cache,
                workspace_buffer=step.workspace,
                multi_ctas_kv_counter_buffer=counter,
                block_tables=tables,
                seq_lens=lens,
                max_q_len=max_q,
                max_kv_len=max_kv,
                bmm1_scale=self.bmm1_scale,
                bmm2_scale=self.bmm2_scale,
                batch_size=step.num_prefills,
                cum_seq_lens_q=cum_q,
                cum_seq_lens_kv=cum_kv,
                sm_count=sm_count,
                workspace_size=step.workspace_bytes,
            )
            module.trtllm_paged_attention_context(*context_arguments)

        if num_decode_tokens > 0:
            tables, lens, max_seq = step.decode_args
            request_queries = (step.num_decodes, step.q_len, *query.shape[1:])
            if step.order is not None:
                decode_queries = query[:num_decode_tokens].view(request_queries).index_select(0, step.order)
                decode_queries = decode_queries.flatten(0, 1)
                decode_output = torch.empty_like(output[:num_decode_tokens])
            else:
                decode_queries, decode_output = query[:num_decode_tokens], output[:num_decode_tokens]
            decode_arguments = TrtllmDecodeArguments(
                **self.FIXED_DECODE_ARGUMENTS,
                out=decode_output,
                query=decode_queries,
                key_cache=k_cache,
                value_cache=v_cache,
                workspace_buffer=step.workspace,
                multi_ctas_kv_counter_buffer=counter,
                block_tables=tables,
                seq_lens=lens,
                max_q_len=step.q_len,
                max_kv_len=max_seq,
                bmm1_scale=self.bmm1_scale,
                bmm2_scale=self.bmm2_scale,
                batch_size=step.num_decodes,
                sm_count=self.decode_sm_count(step),
                workspace_size=step.workspace_bytes,
            )
            module.trtllm_paged_attention_decode(*decode_arguments)
            if step.order is not None:
                request_outputs = (step.num_decodes, step.q_len, *output.shape[1:])
                output[:num_decode_tokens].view(request_outputs).index_copy_(
                    0, step.order, decode_output.view(request_outputs)
                )

        return output

    def attend_verify(self, query, key, value, slot_mapping, kv_cache, md, output):
        """The step's keys and values into the cache and every request's T query tokens, by TP=1's verify kernel."""
        block_tokens = kv_cache.size(2)
        if query.size(-1) != VerifyAttention.HEAD_SIZE or (
            block_tokens < VerifyAttention.PAGE or block_tokens & (block_tokens - 1)
        ):
            return None

        cache = self.cache_views.of(kv_cache, canonicalize_singleton_dim_strides)
        if not query.is_contiguous():
            query = query.contiguous()

        VerifyAttention.instance.run(
            query,
            key,
            value,
            slot_mapping,
            cache,
            md.decode.block_tables,
            md.decode.seq_lens,
            md.num_decodes,
            md.decode.q_len_per_req,
            self.scale,
            output,
        )

        return output

    def verify_from_cache(self, query, cache, md, output):
        """The fused verifier over the pages that hold the step's keys and values, into the step's rows of output."""
        rows = md.num_decode_tokens
        # the process's workspace when it holds the step's rows and the layer's heads, else the kernel's own
        verifier = VerifyAttention.instance
        scratch = verifier.partials if isinstance(verifier, Tp1VerifyAttention) else None
        partials = None
        if scratch is not None and scratch.device == query.device and scratch.shape[1] == query.shape[1]:
            if rows <= scratch.size(0):
                partials = scratch[:rows]

        torch.ops.pear_deploy_blackwell_tp1.verify_attn_tp1(
            query[:rows],
            cache,
            md.decode.block_tables,
            md.decode.seq_lens[: md.num_decodes],
            output[:rows],
            partials,
            self.scale,
        )

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if self.has_target_cache(key, value, kv_cache):
            torch.ops.pear_deploy_blackwell_tp1.target_cache_store(
                key, value, kv_cache, slot_mapping, layer._k_scale, layer._v_scale
            )
        else:
            super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)

    def decode_sm_count(self, step: AttentionStep) -> int:
        return self.decode_split.sm_count(
            step.num_decodes, step.q_len, step.workspace, self._multi_ctas_kv_counter_buffer
        )

    def has_target_cache(self, key, value, cache) -> bool:
        """Whether the target's page writer takes the layer's cache: its own pages of the target's head size, in the
        storage dtype of the configured format, under bf16 keys and values."""
        return (
            self.kv_sharing_target_layer_name is None
            and self.head_size == VerifyAttention.HEAD_SIZE
            and cache.dtype == self.TARGET_PAGE_DTYPES.get(self.cache_dtype)
            and key.dtype == value.dtype == torch.bfloat16
        )


class Tp1FlashInferMetadataBuilder(FlashInferMetadataBuilder):
    """vLLM's FlashInfer metadata builder of a replica on one GPU: a batch of prompt rows alone planned at the target's
    ordinary decode threshold though a drafter is active, and under batch invariance every decode step at the model's
    context length."""

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        threshold = self.reorder_batch_threshold
        is_prefilling = common_attn_metadata.is_prefilling
        if (
            threshold > 1
            and common_attn_metadata.max_query_len > 1
            and is_prefilling is not None
            and is_prefilling.device.type == "cpu"
        ):
            prompt_rows = is_prefilling.numpy()[: common_attn_metadata.num_reqs]
            if prompt_rows.any():
                offsets = common_attn_metadata.query_start_loc_cpu.numpy()[: common_attn_metadata.num_reqs + 1]
                if (prompt_rows | (offsets[1:] == offsets[:-1])).all():
                    self.reorder_batch_threshold = 1

        # vLLM gives each concurrent microbatch its own builder and planning buffers: the threshold is this call's
        try:
            metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        finally:
            self.reorder_batch_threshold = threshold

        decode = metadata.decode
        if (
            envs.VLLM_BATCH_INVARIANT
            and isinstance(decode, FlashInferTrtllmAPIDecode)
            and decode.kernel == FlashInferDecodeKernel.TRTLLM_GEN
        ):
            # TRT-LLM also sizes its KV split from this bound in eager and mixed prefill steps: batch invariant, they
            # take the bound vLLM captures its FULL graphs with; a served replica keeps the step's longest context
            decode.max_seq_len = self.model_config.max_model_len

        return metadata


class Tp1FlashInferBackend(BlackwellFlashInferBackend):
    """BlackwellFlashInferBackend of a replica on one GPU: Tp1FlashInferImpl with Tp1FlashInferMetadataBuilder's plans
    (registered in place of FLASHINFER)."""

    @staticmethod
    def get_impl_cls() -> type[Tp1FlashInferImpl]:
        return Tp1FlashInferImpl

    @staticmethod
    def get_builder_cls() -> type[FlashInferMetadataBuilder]:
        return Tp1FlashInferMetadataBuilder
