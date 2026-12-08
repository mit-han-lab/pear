import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton

from pear.models.qwen3_5.gdn_constants import L2_NORM_EPS
from pear.models.qwen3_5.rollout.blackwell.flashinfer_launchers import FlashInferChunk
from pear.models.qwen3_5.rollout.blackwell.gdn.core import GDNCore, GDNLayout, SideStream
from pear.models.qwen3_5.rollout.blackwell.gdn.kernels import (
    CONV_CHANNELS,
    CONV_TOKENS,
    DECODE_V_ROWS,
    PREP_NORM_TOKENS,
    STATE_ELEMENTS,
    GDNLaunchers,
)
from pear.models.qwen3_5.rollout.blackwell.gdn.replay import ReplayRecord, ReplayState, ReplayStep
from pear.models.qwen3_5.rollout.gdn_dims import GDNDims
from pear.models.qwen3_5.rollout.staged_buffer import StagedBuffer
from pear.models.qwen3_5.rollout.triton_launcher import TritonLauncher


class ScaledGatedNorm:
    """Write the mixed GDN heads directly in the output projection's static E4M3 format."""

    @triton.jit(do_not_specialize=["T", "D", "stride_z", "eps", "stride_y"])
    def _kernel(
        XP,
        O32,
        Z,
        W,
        Y,
        T,
        D,
        stride_z,
        eps,
        SCALE,
        stride_y,
        ZOFF: tl.constexpr,
        HEADS: tl.constexpr,
        N: tl.constexpr,
        BT: tl.constexpr,
    ):
        rows = tl.program_id(0) * BT + tl.arange(0, BT)
        head = tl.program_id(1)
        features = head * N + tl.arange(0, N)
        tokens = rows[:, None]
        mask = tokens < T
        decode = tl.load(O32 + tokens * HEADS * N + features[None, :], mask=mask & (tokens < D), other=0.0)
        prefill = tl.load(XP + (tokens - D) * HEADS * N + features[None, :], mask=mask & (tokens >= D), other=0.0)
        values = decode + prefill.to(tl.float32)

        rstd = tl.rsqrt(tl.sum(values * values, 1) / N + eps)
        weight = tl.load(W + tl.arange(0, N)).to(tl.float32)
        gate = tl.load(Z + tokens * stride_z + ZOFF + features[None, :], mask=mask, other=0.0).to(tl.float32)
        heads = (values * rstd[:, None] * weight[None, :] * (gate * tl.sigmoid(gate))).to(tl.bfloat16)

        divisor = tl.load(SCALE)
        gain = tl.where(divisor == 0.0, 0.0, tl.div_rn(1.0, divisor))
        codes = (heads.to(tl.float32) * gain).to(tl.float8e4nv)
        tl.store(Y + tokens * stride_y + features[None, :], codes, mask=mask)

    launch = TritonLauncher(_kernel)


class Tp1FusedGDN:
    """The unsharded Gated DeltaNet core for packed decode and eight-token verification."""

    DIMS = GDNDims(H=16, HV=48, K=128, V=128)  # the unsharded projection's heads
    VERIFY_STEPS = 8  # a replay record's tokens
    CAPABILITY = (10, 3)  # the architecture the register tile targets

    @classmethod
    def eligible(cls, layer, qkvz, ba, out, output_scale=None) -> bool:
        """Whether the packed layer and its bound caches match the fused kernel."""
        return (
            qkvz.is_cuda
            and layer.tp_size == 1
            and GDNDims.of_layer(layer) == cls.DIMS
            and not layer.gqa_interleaved_layout
            and layer.norm.activation == "silu"
            and qkvz.dtype == ba.dtype == torch.bfloat16
            and out.dtype == (torch.bfloat16 if output_scale is None else torch.float8_e4m3fn)
            and layer.kv_cache[0].dtype == torch.bfloat16
            and layer.kv_cache[1].dtype == torch.float32
            and torch.cuda.get_device_capability(qkvz.device) == cls.CAPABILITY
        )

    @staticmethod
    def run(
        layer,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        out: torch.Tensor,
        slots: torch.Tensor,
        accepted_len: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
    ) -> None:
        """Write BF16 or statically scaled E4M3 outputs and commit one decode token or each accepted verify prefix."""
        torch.ops.pear_deploy_blackwell_tp1.gdn_tp1(
            qkvz, ba, out, *Tp1FusedGDN._parameters(layer), slots, accepted_len, layer.norm.eps, output_scale
        )

    @staticmethod
    def preview(layer, qkvz: torch.Tensor, ba: torch.Tensor, out: torch.Tensor, slots: torch.Tensor) -> None:
        """Write eight speculative outputs per sequence from read-only cache slots, which requests may share."""
        torch.ops.pear_deploy_blackwell_tp1.gdn_tp1_preview(
            qkvz, ba, out, *Tp1FusedGDN._parameters(layer), slots, layer.norm.eps
        )

    @staticmethod
    def replay(layer, qkv: torch.Tensor, ba: torch.Tensor, slots: torch.Tensor, accepted_len: torch.Tensor) -> None:
        """Commit each accepted prefix from eight packed Q/K/V and b/a rows per sequence to its private slot."""
        torch.ops.pear_deploy_blackwell_tp1.gdn_tp1_replay(
            qkv,
            ba,
            layer.conv1d.weight,
            layer.A_log,
            layer.dt_bias,
            layer.kv_cache[1],
            layer.kv_cache[0],
            slots,
            accepted_len,
        )

    @staticmethod
    def recorded(layer, qkvz, ba, out, step, num_rows: int, output_scale=None) -> None:
        """Replay accepted tokens and write the current outputs, next records and boundary candidates."""
        torch.ops.pear_deploy_blackwell_tp1.gdn_tp1_recorded(
            qkvz,
            ba,
            out,
            *Tp1FusedGDN._parameters(layer),
            layer.replay_record,
            step.rows[:num_rows],
            step.slots[layer.replay_group, :num_rows],
            step.replay,
            step.parity,
            step.block_size,
            layer.norm.eps,
            output_scale,
        )

    @staticmethod
    def _parameters(layer):
        """The layer's weights, then its state and conv pools, in the kernels' argument order."""
        return (
            layer.conv1d.weight,
            layer.A_log,
            layer.dt_bias,
            layer.norm.weight,
            layer.kv_cache[1],
            layer.kv_cache[0],
        )


class Tp1GDNCore(GDNCore):
    """GDNCore for a TP=1 Blackwell replica: dispatches eligible decode rows to Tp1FusedGDN, caches FlashInfer chunk
    kernels per head/device/dtype, and writes static E4M3 heads directly when out_proj consumes FP8."""

    chunks: dict[tuple[GDNDims, torch.device, torch.dtype], FlashInferChunk] = {}

    @classmethod
    def chunk_for(cls, dims: GDNDims, device: torch.device, offset_dtype: torch.dtype) -> FlashInferChunk:
        """The cached FlashInferChunk specialized for a layer's head counts, device and row-offset dtype."""
        key = (dims, device, offset_dtype)
        chunk = cls.chunks.get(key)
        if chunk is None:
            chunk = cls.chunks[key] = FlashInferChunk()
        return chunk

    @classmethod
    def mixed_step(cls, layer, mixed_qkvz, ba, core_attn_out, layout: GDNLayout) -> None:
        """A step with prefill rows: conv, decode rows' recurrent step, prefill rows' chunked delta rule, norm."""
        constants = cls.constants(layer)
        output_scale = layer.out_proj.input_scale if core_attn_out.dtype == torch.float8_e4m3fn else None
        dims = constants.dims
        if layout.dims != dims:
            layout.bind(dims, mixed_qkvz.device)
        scratch = layout.scratch
        T, D, P = layout.T, layout.D, layout.P
        stride_x = mixed_qkvz.stride(0)
        stride_ab = ba.stride(0)
        fused_rows = D if D and Tp1FusedGDN.eligible(layer, mixed_qkvz, ba, core_attn_out, output_scale) else 0
        if fused_rows and P == 0:
            return Tp1FusedGDN.run(
                layer, mixed_qkvz[:D], ba[:D], core_attn_out[:D], layout.idx[:D], output_scale=output_scale
            )

        # the program map begins with one conv per decode row; the fused core owns those rows' taps and norm
        GDNLaunchers.conv(
            (mixed_qkvz.dtype, dims),
            (layout.conv_programs - fused_rows, dims.C // CONV_CHANNELS),
            mixed_qkvz,
            constants.conv_weight,
            constants.conv_state,
            layout.idx,
            layout.has_initial_state,
            layout.qsl,
            layout.batch_ptr[fused_rows:],
            layout.chunk_ptr[fused_rows:],
            scratch.conv_out,
            stride_x,
            constants.stride_sb,
            constants.stride_sc,
            constants.stride_sk,
            C=dims.C,
            BM=CONV_TOKENS,
            BC=CONV_CHANNELS,
            num_warps=cls.CONV_WARPS,
        )

        # the decode rows' recurrent step runs on the side stream beside the prefill rows' kernels (the chunked kernel
        # fills a few SMs: one sequence's heads); their states and outputs are disjoint
        side_stream = SideStream.of_process() if P > 0 and D > 0 else None
        if side_stream is not None:
            # the side stream may start after the work queued on the current stream so far
            main_stream = torch.cuda.current_stream()
            side_stream.fork_event.record(main_stream)

        if P > 0:
            GDNLaunchers.prep(
                (ba.dtype, dims),
                layout.grid_prep,
                scratch.conv_out,
                ba,
                constants.a_log,
                constants.dt_bias,
                scratch.q,
                scratch.k,
                scratch.v,
                scratch.g,
                scratch.beta,
                P,
                D,
                stride_ab,
                H=dims.H,
                HV=dims.HV,
                K=dims.K,
                V=dims.V,
                BT=PREP_NORM_TOKENS,
                EPS=L2_NORM_EPS,
                THRESHOLD=cls.SOFTPLUS_THRESHOLD,
            )
            GDNLaunchers.gather(
                (dims,),
                layout.grid_state,
                constants.state_pool,
                layout.pf_idx,
                layout.pf_has_initial_state,
                scratch.s_in,
                constants.stride_pool,
                N=dims.state_size,
                BLOCK=STATE_ELEMENTS,
            )
            cls.chunk_for(dims, mixed_qkvz.device, layout.pf_qsl.dtype)(
                scratch.q,
                scratch.k,
                scratch.v,
                scratch.g,
                scratch.beta,
                scratch.prefill_out,
                layout.pf_qsl,
                scratch.s_in,
                scratch.s_out,
                constants.scale,
            )
            GDNLaunchers.scatter(
                (dims,),
                layout.grid_state,
                scratch.s_out,
                layout.pf_idx,
                constants.state_pool,
                constants.stride_pool,
                N=dims.state_size,
                BLOCK=STATE_ELEMENTS,
            )

        if D > 0:
            if side_stream is not None:
                side_stream.stream.wait_event(side_stream.fork_event)
                torch.cuda.set_stream(side_stream.stream)
            try:
                if fused_rows:
                    Tp1FusedGDN.run(
                        layer, mixed_qkvz[:D], ba[:D], core_attn_out[:D], layout.idx[:D], output_scale=output_scale
                    )
                else:
                    GDNLaunchers.decode(
                        (ba.dtype, dims),
                        layout.grid_decode,
                        scratch.conv_out,
                        ba,
                        constants.a_log,
                        constants.dt_bias,
                        constants.state_pool,
                        layout.idx,
                        scratch.o32,
                        stride_ab,
                        constants.stride_pool,
                        constants.scale,
                        H=dims.H,
                        HV=dims.HV,
                        K=dims.K,
                        V=dims.V,
                        BV=DECODE_V_ROWS,
                        EPS=L2_NORM_EPS,
                        THRESHOLD=cls.SOFTPLUS_THRESHOLD,
                        num_warps=cls.DECODE_WARPS,
                    )
                if side_stream is not None:
                    # back to the main stream, which continues after the side stream's work
                    side_stream.join_event.record(side_stream.stream)
            finally:
                if side_stream is not None:
                    torch.cuda.set_stream(main_stream)
            if side_stream is not None:
                main_stream.wait_event(side_stream.join_event)

        if output_scale is not None and getattr(getattr(layer, "norm", None), "activation", "silu") != "silu":
            raise NotImplementedError(f"ScaledGatedNorm only supports silu activation, not {layer.norm.activation}")
        norm = GDNLaunchers.norm if output_scale is None else ScaledGatedNorm.launch
        scale_args = () if output_scale is None else (output_scale, core_attn_out.stride(0))
        norm(
            (mixed_qkvz.dtype, constants.norm_weight.dtype, dims),
            (triton.cdiv(T - fused_rows, PREP_NORM_TOKENS), dims.HV),
            scratch.prefill_out,
            scratch.o32,
            mixed_qkvz[fused_rows:],
            constants.norm_weight,
            core_attn_out[fused_rows:],
            T - fused_rows,
            D - fused_rows,
            stride_x,
            constants.norm_eps,
            *scale_args,
            ZOFF=dims.C,
            HEADS=dims.HV,
            N=dims.V,
            BT=PREP_NORM_TOKENS,
        )


class Tp1GDNVerifyCore:
    """TP=1 Blackwell GDN verify core using pear_deploy_blackwell_tp1 (with Tp1FusedGDN fast path and FP8 output)."""

    @staticmethod
    def run(layer, mixed_qkvz, ba, core_attn_out, step: ReplayStep, num_rows: int, output_scale=None) -> None:
        """The core of the step's first num_rows rows in the layer's group."""
        if output_scale is None and core_attn_out.dtype == torch.float8_e4m3fn:
            output_scale = layer.out_proj.input_scale

        if step.max_tokens == Tp1FusedGDN.VERIFY_STEPS and Tp1FusedGDN.eligible(
            layer, mixed_qkvz, ba, core_attn_out, output_scale
        ):
            return Tp1FusedGDN.recorded(layer, mixed_qkvz, ba, core_attn_out, step, num_rows, output_scale)

        constants = GDNCore.constants(layer)
        dims = constants.dims
        torch.ops.pear_deploy_blackwell_tp1.gdn_verify(
            mixed_qkvz,
            ba,
            core_attn_out,
            constants.conv_weight,
            constants.a_log,
            constants.dt_bias,
            constants.norm_weight,
            constants.state_pool,
            constants.conv_state,
            layer.replay_record,
            step.rows,
            step.slots,
            step.replay,
            step.parity,
            step.scratch,
            layer.replay_group,
            num_rows,
            dims.H,
            step.block_size,
            step.max_tokens,
            ReplayRecord.ba_offset(dims, step.max_tokens),
            constants.scale,
            constants.norm_eps,
            layer.norm.activation == "sigmoid",
            is_conv_state_dim_first(),
            output_scale,
        )


class Tp1ReplayState(ReplayState):
    """ReplayState for a TP=1 Blackwell deploy replica using pear_deploy_blackwell_tp1 operators."""

    def __init__(self, groups: list[list], max_num_reqs: int, max_tokens: int, block_size: int, device: torch.device):
        layers = [layer for group_layers in groups for layer in group_layers]
        self.dims = GDNDims.of_layer(layers[0])
        self.max_tokens, self.block_size = max_tokens, block_size
        self.may_flush = True
        self.replay = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.parity = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.rows = torch.zeros(max_num_reqs, self.ROW_INTS, dtype=torch.int32, device=device)
        self.slots = torch.full((len(groups), max_num_reqs, self.SLOT_INTS), -1, dtype=torch.int32, device=device)
        dims = self.dims
        scratch_bytes = torch.ops.pear_deploy_blackwell_tp1.gdn_verify_scratch_bytes(
            max_num_reqs, dims.H, dims.HV, max_tokens
        )
        self.verify_scratch = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
        self.verify_rows = StagedBuffer(max_num_reqs, device, torch.uint8)

        group_ids = []
        for group_id, group_layers in enumerate(groups):
            for layer in group_layers:
                layer.replay_group = group_id
                group_ids.append(group_id)
        constants = [GDNCore.constants(layer) for layer in layers]
        self.scale = constants[0].scale
        self.layer_table = torch.ops.pear_deploy_blackwell_tp1.gdn_layer_table(
            [c.state_pool for c in constants],
            [c.conv_state for c in constants],
            [layer.replay_record for layer in layers],
            [c.conv_weight for c in constants],
            [c.a_log for c in constants],
            [c.dt_bias for c in constants],
            [c.norm_weight for c in constants],
            group_ids,
            is_conv_state_dim_first(),
        )

    def preprocess(self, model_state, input_batch, num_computed_tokens: torch.Tensor, is_verify) -> None:
        ctx = model_state._mamba_ctx
        verify_rows = None
        if is_verify is not None:
            num_rows = is_verify.shape[0]
            self.verify_rows.next_stage()[:num_rows] = is_verify
            self.verify_rows.upload(num_rows)
            verify_rows = self.verify_rows.device_buffer[:num_rows]

        torch.ops.pear_deploy_blackwell_tp1.gdn_replay_meta(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            num_computed_tokens,
            verify_rows,
            model_state._mamba_state_idx_gpu,
            model_state._mamba_src_col_gpu,
            model_state._mamba_src_off_gpu,
            model_state.num_accepted_tokens_gpu,
            ctx.aligned_index_block_table_ptrs,
            ctx.block_table_stride_req,
            input_batch.num_reqs,
            input_batch.num_reqs_after_padding,
            self.block_size,
            self.rows,
            self.slots,
        )
        if is_verify is not None:
            ctx.run_fused_precopy(
                input_batch.num_reqs,
                model_state._mamba_state_idx_gpu,
                model_state._mamba_src_col_gpu,
                model_state._mamba_src_off_gpu,
                input_batch.idx_mapping,
            )

        num_reqs = input_batch.num_reqs
        max_seq_len = int(input_batch.seq_lens_cpu_upper_bound.numpy()[:num_reqs].max()) if num_reqs > 0 else 0
        self.may_flush = bool((is_verify is None or is_verify.any()) and max_seq_len >= self.block_size)

    def postprocess(self, model_state, idx_mapping: torch.Tensor, num_sampled: torch.Tensor) -> None:
        may_flush = self.may_flush
        self.may_flush = True
        if num_sampled.dtype not in (torch.int32, torch.int64):
            num_sampled = num_sampled.to(torch.int32)

        torch.ops.pear_deploy_blackwell_tp1.gdn_commit(
            self.layer_table,
            self.rows,
            self.slots,
            self.replay,
            self.parity,
            model_state.num_accepted_tokens_gpu,
            idx_mapping,
            num_sampled,
            self.dims.H,
            self.dims.HV,
            self.block_size,
            self.max_tokens,
            ReplayRecord.ba_offset(self.dims, self.max_tokens),
            self.scale,
            may_flush,
        )
