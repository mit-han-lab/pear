import math
from functools import partial

import torch
from vllm import envs, ir
from vllm._custom_ops import scaled_fp4_quant
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod, VocabParallelEmbedding
from vllm.model_executor.models import qwen3_dflash2
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention
from vllm.model_executor.models.qwen3_dflash2 import (
    CandidateSelector,
    DFlash2Qwen3DecoderLayer,
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
    _dflash2_score_edges_kernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm, has_flashinfer
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

from pear.models.qwen3_5.deploy.blackwell.batched.extension import ActivationFormat
from pear.models.qwen3_5.deploy.blackwell.batched.norm_quant import StaticQueryQuantization, Tp1CutlassNormKernel


class Tp1TokenEmbedding(VocabParallelEmbedding):
    """vLLM's token embedding of a replica on one GPU: BF16 vocabulary rows read by one kernel (csrc/embedding.cu), at
    the drafter's input scale where its lookup shares the target's table."""

    def forward(self, input_ids, scale: float | None = None):
        if (
            type(self.quant_method) is UnquantizedEmbeddingMethod
            and input_ids.is_cuda
            and input_ids.ndim == 1
            and input_ids.dtype in (torch.int32, torch.int64)
            and self.weight.dtype == torch.bfloat16
        ):
            return torch.ops.pear_deploy_blackwell_tp1.token_embedding(input_ids, self.weight, scale)

        rows = super().forward(input_ids)

        return rows if scale is None else rows * scale

    @classmethod
    def bind_draft(cls, draft: torch.nn.Module) -> None:
        """Bind the drafter's input scale to its lookup of the shared vocabulary."""
        model = getattr(draft, "model", None)
        if (
            type(model) is DFlash2Qwen3Model
            and type(model.embed_tokens) is cls
            and not model.has_separate_mask_embedding
        ):
            model.embed_input_ids = partial(model.embed_tokens, scale=model.input_embedding_scale)


class Tp1DraftFinalNorm:
    """The DFlash2 drafter's residual norms on one kernel (csrc/draft_norm.cu) that gives every request of a batch the
    values vLLM's fused add and norm gives the request alone."""

    WIDTH = 5120  # channels of a residual row the kernel takes: the drafter's hidden size

    @classmethod
    def bind(cls, draft: torch.nn.Module) -> None:
        """Bind the final norm and each decoder layer's residual norms, once the worker has loaded the weights."""
        model = getattr(draft, "model", None)
        if (
            type(model) is not DFlash2Qwen3Model
            or envs.VLLM_BATCH_INVARIANT
            or ir.ops.fused_add_rms_norm.get_priority()[:1] != ["vllm_c"]
        ):
            return

        cls.bind_norm(model.norm)
        for layer in model.layers:
            if type(layer) is DFlash2Qwen3DecoderLayer:
                cls.bind_norm(layer.input_layernorm)
                cls.bind_norm(layer.post_attention_layernorm)

    @classmethod
    def bind_norm(cls, norm) -> None:
        """Bind a norm of contiguous BF16 weights that vLLM computes as its fused add and norm."""
        if (
            type(norm) is RMSNorm
            and norm.variance_size_override is None
            and norm.pass_weight_add
            and norm.weight.shape == (cls.WIDTH,)
            and norm.weight.is_cuda
            and norm.weight.dtype == torch.bfloat16
            and norm.weight.is_contiguous()
            and norm._forward_method in (norm.forward_cuda, norm.forward_native)
        ):
            norm._forward_method = partial(cls.forward, norm, norm._forward_method)

    @staticmethod
    def forward(norm, fallback, x, residual=None):
        """The norm of x + residual and the sum, in place for contiguous BF16 rows of the drafter's width, else by
        the norm's own forward."""
        if (
            residual is not None
            and x.device == norm.weight.device == residual.device
            and x.dtype == residual.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape == residual.shape
            and x.shape[1] == Tp1DraftFinalNorm.WIDTH
            and x.is_contiguous()
            and residual.is_contiguous()
        ):
            torch.ops.pear_deploy_blackwell_tp1.draft_residual_norm_(x, residual, norm.weight, norm.variance_epsilon)

            return x, residual

        return fallback(x, residual)


class Tp1DraftAttention:
    """The DFlash2 drafter's attention layers with their query and key heads' weighted norms and full-width NeoX
    rotation as one kernel on the PDL chain (csrc/draft_qk.cu)."""

    CACHE_VECTOR = 8  # BF16 channels of a vector the cache writer loads: values it reads in place are aligned to it
    HEAD_WIDTH = 128  # channels of a draft head the kernel takes

    @classmethod
    def bind(cls, model: torch.nn.Module) -> None:
        """Bind the model's draft attention layers that run vLLM's CUDA head norms on its BF16 NeoX rotary cache."""
        # vLLM's own C kernels of both, the first provider of each of its operators
        providers = [operator.get_priority()[:1] for operator in (ir.ops.rms_norm, ir.ops.rotary_embedding)]
        if envs.VLLM_BATCH_INVARIANT or providers != [["vllm_c"], ["vllm_c"]]:
            return

        for layer in model.modules():
            if type(layer) is not DFlashQwen3Attention or layer.head_dim != cls.HEAD_WIDTH or layer.v_scale is not None:
                continue

            rope = layer.rotary_emb
            if (
                type(rope) is RotaryEmbedding
                and rope._forward_method == rope.forward_cuda
                and rope.is_neox_style
                and rope.rotary_dim == cls.HEAD_WIDTH
                and not rope.use_flashinfer
                and rope.cos_sin_cache.dtype == torch.bfloat16
                and layer.q_norm.variance_epsilon == layer.k_norm.variance_epsilon
                and all(
                    type(norm) is RMSNorm
                    and norm.pass_weight
                    and norm.variance_size_override is None
                    and norm.weight.dtype == torch.bfloat16
                    for norm in (layer.q_norm, layer.k_norm)
                )
            ):
                uses_fp8_query = StaticQueryQuantization.applies(layer.attn, layer.q_size, layer.num_kv_heads)
                layer.forward = partial(cls.forward, layer, uses_fp8_query)

    @staticmethod
    def forward(layer, uses_fp8_query: bool, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """The layer's attention output from its projection's normed and rotated heads, by vLLM's forward for inputs
        the kernel does not take."""
        if (
            not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or positions.ndim != 1
            or positions.dtype != torch.int64
        ):
            return DFlashQwen3Attention.forward(layer, positions, hidden_states)

        qkv, _ = layer.qkv_proj(hidden_states)
        rotate = torch.ops.pear_deploy_blackwell_tp1.draft_qk_rope
        args = (
            qkv,
            positions,
            layer.q_norm.weight,
            layer.k_norm.weight,
            layer.rotary_emb.cos_sin_cache,
            layer.num_heads,
            layer.q_norm.variance_epsilon,
            layer.attn._q_scale if uses_fp8_query else None,
        )
        value = qkv[:, layer.q_size + layer.kv_size :]
        # the values in place where the cache writer loads them as aligned vectors, else the kernel's copy of them; a
        # compiled graph cannot read their address
        if (
            not torch.compiler.is_compiling()
            and value.stride(1) == 1
            and value.stride(0) % Tp1DraftAttention.CACHE_VECTOR == 0
            and value.data_ptr() % (Tp1DraftAttention.CACHE_VECTOR * value.element_size()) == 0
        ):
            query, key = rotate.default(*args)
        else:
            query, key, value = rotate.with_value(*args)

        output, _ = layer.o_proj(layer.attn(query, key, value, output_dtype=qkv.dtype))

        return output


class Tp1DraftContext:
    """The DFlash2 drafter's context K/V: its grouped projection normed, rotated and stored into every layer's BF16 or
    E4M3 FlashAttention cache by one kernel on the PDL chain (csrc/draft_context.cu)."""

    E4M3_FORMATS = frozenset({"fp8", "fp8_e4m3"})  # vLLM's names of an E4M3 KV cache

    @classmethod
    def bind(cls, draft: torch.nn.Module) -> None:
        """Bind the context path, once vLLM has assembled its grouped projection and rotary weights."""
        model = getattr(draft, "model", None)
        if type(model) is not DFlash2Qwen3Model:
            return

        if not all(
            type(layer.impl) is FlashAttentionImpl and layer.impl.attn_type == AttentionType.DECODER
            for layer in model._attn_layers
        ):
            return

        formats = {layer.impl.kv_cache_dtype for layer in model._attn_layers}
        uses_fp8 = formats <= cls.E4M3_FORMATS
        if (
            (uses_fp8 or formats <= {"auto", "bfloat16"})
            and model._head_dim == model._rope_head_size == Tp1DraftAttention.HEAD_WIDTH
            and model._rope_is_neox
            and model._rope_cos_sin_cache.shape[1] == model._head_dim
            and model._rope_cos_sin_cache.dtype == model._k_norm_weights.dtype == torch.bfloat16
            and model.layers[0].self_attn.v_scale is None
        ):
            model.precompute_and_store_context_kv = partial(cls.store, model, uses_fp8)

    @staticmethod
    def store(model, uses_fp8, context_states, context_positions, context_slot_mapping=None) -> None:
        """Store the context states' keys and values at their slots in every draft layer's cache, by vLLM's own path
        for inputs the kernel does not take."""
        slots = context_slot_mapping
        if not isinstance(slots, (list, tuple)):
            slots = [slots] * model._num_attn_layers
        if (
            not context_states.is_cuda
            or context_states.dtype != torch.bfloat16
            or context_positions.ndim != 1
            or context_positions.dtype != torch.int64
            or any(slot is None for slot in slots)
        ):
            return DFlash2Qwen3Model.precompute_and_store_context_kv(
                model, context_states, context_positions, context_slot_mapping
            )

        kv = model._project_context_kv_token_major(
            context_states, context_states.shape[0], model._num_attn_layers, model._num_kv_heads, model._head_dim
        )
        args = (
            kv,
            context_positions,
            model._k_norm_weights,
            model._rope_cos_sin_cache,
            [layer.kv_cache for layer in model._attn_layers],
            slots,
            model._rms_norm_eps,
        )
        if uses_fp8:
            torch.ops.pear_deploy_blackwell_tp1.draft_context_store_fp8(
                *args,
                [layer._k_scale for layer in model._attn_layers],
                [layer._v_scale for layer in model._attn_layers],
            )
        else:
            torch.ops.pear_deploy_blackwell_tp1.draft_context_store(*args)


class Tp1DraftCache:
    """The DFlash2 drafter's query steps' keys and values written into its layers' interleaved FlashAttention caches by
    one kernel on the PDL chain (csrc/draft_context.cu)."""

    @classmethod
    def bind(cls, draft: torch.nn.Module) -> None:
        """Bind the cache update of the draft layers whose caches the kernel takes, once their format is set."""
        model = getattr(draft, "model", None)
        if type(model) is not DFlash2Qwen3Model:
            return

        for layer in model._attn_layers:
            impl = layer.impl
            if (
                type(impl) is FlashAttentionImpl
                and impl.attn_type == AttentionType.DECODER
                and impl.head_size == Tp1DraftAttention.HEAD_WIDTH
                and impl.kv_cache_dtype in {"auto", "bfloat16", *Tp1DraftContext.E4M3_FORMATS}
            ):
                impl.do_kv_cache_update = partial(cls.store, impl)

    @staticmethod
    def store(impl, layer, key, value, kv_cache, slot_mapping) -> None:
        """Write a layer's keys and values at their slots into its BF16 or E4M3 pages, by vLLM's own update for other
        dtypes."""
        page_dtype = torch.uint8 if impl.kv_cache_dtype in Tp1DraftContext.E4M3_FORMATS else torch.bfloat16
        if key.dtype != torch.bfloat16 or value.dtype != key.dtype or kv_cache.dtype != page_dtype:
            return FlashAttentionImpl.do_kv_cache_update(
                impl, layer, key.contiguous(), value.contiguous(), kv_cache, slot_mapping.contiguous()
            )

        torch.ops.pear_deploy_blackwell_tp1.draft_cache_store(
            key, value, kv_cache, slot_mapping, layer._k_scale, layer._v_scale
        )


class Tp1DraftConvolution:
    """The DFlash2 drafter's two-tap grouped convolutions as Triton kernels on the PDL chain."""

    TAPS = 2  # the current token and its predecessor in the request's query block
    GROUP_SIZE = 16  # channels that share a projected tap
    CHANNEL_TILE = 1024  # channels of a program
    MAX_DENSE_ELEMENTS = (1 << 31) - 1  # the largest row offset vLLM's fused kernel addresses: a signed 32-bit one
    WEIGHT_ROWS = 16  # rows of a program over strided base weights
    WEIGHT_CHANNELS = 256  # channels of a program over strided base weights
    WARPS = 4  # warps of a program

    @classmethod
    def bind(cls, model: torch.nn.Module) -> None:
        """Bind the model's BF16 convolution layers of TAPS taps over groups of GROUP_SIZE channels."""
        if not hasattr(qwen3_dflash2, "_dflash2_grouped_conv_kernel"):
            return

        for layer in model.modules():
            if (
                isinstance(layer, qwen3_dflash2.DFlashGroupedConv)
                and layer.taps == cls.TAPS
                and layer.group_size == cls.GROUP_SIZE
                and layer.base_kernel.dtype == torch.bfloat16
            ):
                layer._convolve = partial(cls.convolve, layer)

    @staticmethod
    @torch.library.custom_op("pear_deploy_blackwell_tp1::draft_conv", mutates_args=(), device_types="cuda")
    def apply(input: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int) -> torch.Tensor:
        """The grouped convolution of input within each request's block of block_size rows, on the PDL chain."""
        rows, channels = input.shape
        if (
            block_size < 1
            or base.shape != (Tp1DraftConvolution.TAPS, channels)
            or channels % Tp1DraftConvolution.GROUP_SIZE
            or delta.shape != (rows, Tp1DraftConvolution.TAPS, channels // Tp1DraftConvolution.GROUP_SIZE)
        ):
            raise ValueError("incompatible draft convolution shapes")
        if (
            input.device != base.device
            or input.device != delta.device
            or not (input.dtype == base.dtype == delta.dtype == torch.bfloat16)
        ):
            raise ValueError("expected BF16 draft convolution inputs on the same device")

        output = input.new_empty(input.shape)
        if not output.numel():
            return output

        # vLLM's fused kernel addresses contiguous channels by signed 32-bit row offsets
        row_extent = rows * max(input.stride(0), delta.stride(0), channels)
        if (
            input.stride(1) == delta.stride(2) == base.stride(1) == 1
            and row_extent <= Tp1DraftConvolution.MAX_DENSE_ELEMENTS
        ):
            tile = Tp1DraftConvolution.CHANNEL_TILE
            grid = (rows * triton.cdiv(channels, tile),)
            strides = (input.stride(0), delta.stride(0), delta.stride(1), base.stride(0), channels)
            layout = (channels, block_size, Tp1DraftConvolution.GROUP_SIZE, Tp1DraftConvolution.TAPS, tile)
            with torch.cuda.device(input.device):
                Tp1DraftConvolution._dense_kernel[grid](
                    input, delta, base, output, strides, layout, num_warps=Tp1DraftConvolution.WARPS, launch_pdl=True
                )

            return output

        # every other layout on the strided kernel, over tiles of rows where the base weights are strided
        row_tile, channel_tile = 1, Tp1DraftConvolution.CHANNEL_TILE
        if base.stride(1) != 1:
            row_tile, channel_tile = Tp1DraftConvolution.WEIGHT_ROWS, Tp1DraftConvolution.WEIGHT_CHANNELS
        grid = (triton.cdiv(rows, row_tile) * triton.cdiv(channels, channel_tile),)
        strides = (input.stride(), delta.stride(), base.stride())
        layout = (channels, block_size, Tp1DraftConvolution.GROUP_SIZE, row_tile, channel_tile)

        with torch.cuda.device(input.device):
            Tp1DraftConvolution._kernel[grid](
                input,
                delta,
                base,
                output,
                rows,
                *strides,
                *layout,
                num_warps=Tp1DraftConvolution.WARPS,
                launch_pdl=True,
            )

        return output

    @staticmethod
    def convolve(layer, hidden_states: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        """One side's convolution of a layer, by vLLM's own for inputs that are not BF16 on the GPU."""
        if hidden_states.is_cuda and hidden_states.dtype == delta.dtype == torch.bfloat16:
            return Tp1DraftConvolution.apply(hidden_states, delta, layer.base_kernel[side], layer.block_size)

        return qwen3_dflash2.DFlashGroupedConv._convolve(layer, hidden_states, delta, side)

    @staticmethod
    @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_conv")
    def fake(input, delta, base, block_size):
        return input.new_empty(input.shape)

    @staticmethod
    @triton.jit
    def _dense_kernel(x, delta, base, out, strides: tl.constexpr, layout: tl.constexpr):
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        qwen3_dflash2._dflash2_grouped_conv_kernel(x, delta, base, out, *strides, *layout)

    @staticmethod
    @triton.jit
    def _kernel(
        x,
        delta,
        base,
        out,
        rows,
        x_pitch: tl.constexpr,
        delta_pitch: tl.constexpr,
        base_pitch: tl.constexpr,
        width: tl.constexpr,
        block_size: tl.constexpr,
        group_size: tl.constexpr,
        row_tile: tl.constexpr,
        channel_tile: tl.constexpr,
    ):
        channel_tiles = triton.cdiv(width, channel_tile)
        tile = tl.program_id(0).to(tl.int64)
        row = tile // channel_tiles
        channel = tile % channel_tiles * channel_tile + tl.arange(0, channel_tile)
        if row_tile == 1:
            mask = channel < width
        else:
            row = (row * row_tile + tl.arange(0, row_tile))[:, None]
            channel = channel[None, :]
            mask = (row < rows) & (channel < width)

        has_previous = row % block_size != 0
        previous_mask = mask & has_previous
        hidden = x + row * x_pitch[0] + channel * x_pitch[1]
        groups = delta + row * delta_pitch[0] + (channel // group_size) * delta_pitch[2]

        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        first = tl.load(base + channel * base_pitch[1], channel < width, 0).to(tl.float32)
        second = tl.load(base + base_pitch[0] + channel * base_pitch[1], channel < width, 0).to(tl.float32)
        alpha = first + tl.load(groups, mask, 0).to(tl.float32)
        beta = second + tl.load(groups + delta_pitch[1], previous_mask, 0).to(tl.float32)
        current = tl.load(hidden, mask, 0).to(tl.float32)
        previous = tl.load(hidden - x_pitch[0], previous_mask, 0).to(tl.float32)

        # the previous tap's product rounded before the current tap's FMA, and no tap from the request before
        values = tl.fma(alpha, current, tl.where(has_previous, beta * previous, 0.0))
        tl.store(out + row * width + channel, values, mask)


class Tp1DraftSwiGlu:
    """The DFlash2 drafter's SwiGLU, its BF16 gate's SiLU times the up projection, as one kernel on the PDL chain
    (csrc/draft_swiglu.cu)."""

    @classmethod
    def bind(cls, model: torch.nn.Module) -> None:
        """Bind the model's activations that vLLM computes by its CUDA kernel, whose rounding the kernel keeps."""
        for layer in model.modules():
            if type(layer) is SiluAndMul and layer._forward_method == layer.forward_cuda:
                layer._forward_method = partial(cls.forward, layer)

    @staticmethod
    def forward(layer, x: torch.Tensor) -> torch.Tensor:
        """The activation of a BF16 row of gate and up projections, by vLLM's kernel for other inputs."""
        if x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % 2 == 0:
            return torch.ops.pear_deploy_blackwell_tp1.draft_swiglu(x)

        return layer.forward_cuda(x.contiguous())


class Tp1DraftNvfp4Method(QuantizeMethodBase):
    """Online-quantized NVFP4 projection for the DFlash2 drafter's anchor projection and MLPs on Blackwell."""

    def __init__(self, out_features: int, native_rows: frozenset[int] = frozenset()) -> None:
        self.out_features = out_features
        self.native_rows = native_rows

    def create_weights(self, *args, **kwargs):
        raise NotImplementedError("Tp1DraftNvfp4Method quantizes loaded BF16 weights in place")

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """Quantize BF16 activations to swizzled NVFP4 and project through the quantized weights."""
        orig_shape = x.shape
        x2d = x.reshape(-1, x.shape[-1])
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        codes, scales = scaled_fp4_quant(x2d, layer.nvfp4_act_gs, is_sf_swizzled_layout=True, backend="cutlass")

        return self.apply_prequantized(layer, codes, scales, orig_shape, bias)

    def apply_prequantized(
        self,
        layer: torch.nn.Module,
        codes: torch.Tensor,
        scales: torch.Tensor,
        orig_shape: tuple[int, ...],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project swizzled CUTLASS-format NVFP4 activations to BF16 using CuTeDSL or nvfp4_gemm_out."""
        rows = codes.shape[0]
        if rows in self.native_rows:
            out = codes.new_empty((rows, layer.nvfp4_w.shape[0]), dtype=torch.bfloat16)
            torch.ops.pear_deploy_blackwell_tp1.nvfp4_gemm_out(
                codes,
                layer.nvfp4_w,
                scales.view(torch.uint8),
                layer.nvfp4_ws.view(torch.uint8),
                layer.nvfp4_alpha,
                out,
            )
        else:
            out = flashinfer_scaled_fp4_mm(
                codes,
                layer.nvfp4_w,
                scales.view(torch.float8_e4m3fn),
                layer.nvfp4_ws.view(torch.float8_e4m3fn),
                layer.nvfp4_alpha,
                torch.bfloat16,
                backend="cute-dsl",
            )
        out = out[:, : self.out_features]
        if bias is not None:
            out = out + bias

        return out.reshape(*orig_shape[:-1], self.out_features)


class Tp1DraftNvfp4:
    """Quantize the DFlash2 drafter's anchor projection (`fc`) and five MLPs from BF16 to NVFP4 at load time,
    fusing SwiGLU with NVFP4 input quantization (`swiglu_quant_tp1`) while keeping attention QKV/O and context KV in
    BF16."""

    E2M1_MAX = 6.0  # largest representable E2M1 magnitude
    E4M3_MAX = 448.0  # largest finite E4M3 block-scale magnitude
    ROW_ALIGNMENT = 128  # swizzled scale-atom row alignment
    K_ALIGNMENT = 64  # block-scaled tensor-core K alignment
    MIN_CAPABILITY = (10, 0)  # Blackwell native NVFP4 tensor-core floor
    # Row buckets where native PDL nvfp4_gemm_out beats FlashInfer CuTeDSL on GB300 by weight shape (N, K)
    NATIVE_ROWS = {
        (Tp1CutlassNormKernel.HIDDEN, Tp1CutlassNormKernel.INTERMEDIATE): frozenset({8, 16, 32, 48, 64, 96, 128}),
        (Tp1CutlassNormKernel.HIDDEN, 5 * Tp1CutlassNormKernel.HIDDEN): frozenset({8, 16, 32, 48, 64, 96, 128, 256}),
    }

    @classmethod
    def bind(cls, draft: torch.nn.Module) -> None:
        """Quantize compatible unquantized BF16 `fc` and MLP weights in place on Blackwell GPUs."""
        model = getattr(draft, "model", None)
        if type(model) is not DFlash2Qwen3Model or envs.VLLM_BATCH_INVARIANT or not has_flashinfer():
            return

        converted = False
        fc = getattr(model, "fc", None)
        if fc is not None:
            converted |= cls.convert_linear(fc)

        for layer in getattr(model, "layers", ()):
            if type(layer) is not DFlash2Qwen3DecoderLayer:
                continue
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            gate_up = getattr(mlp, "gate_up_proj", None)
            down = getattr(mlp, "down_proj", None)
            gate_up_ok = gate_up is not None and cls.convert_linear(gate_up)
            down_ok = down is not None and cls.convert_linear(down)
            converted |= gate_up_ok or down_ok
            if gate_up_ok and down_ok and type(getattr(mlp, "act_fn", None)) is SiluAndMul:
                mlp.forward = partial(cls.mlp_forward, mlp)

        if converted:
            torch.cuda.empty_cache()

    @classmethod
    def convert_linear(cls, linear: torch.nn.Module) -> bool:
        """Replace an unquantized CUDA BF16 linear layer's weight parameter with swizzled NVFP4 buffers."""
        weight = getattr(linear, "weight", None)
        if (
            not isinstance(getattr(linear, "quant_method", None), UnquantizedLinearMethod)
            or not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or torch.cuda.get_device_capability(weight.device) < cls.MIN_CAPABILITY
        ):
            return False

        out_features, in_features = weight.shape
        if out_features % cls.ROW_ALIGNMENT or in_features % cls.K_ALIGNMENT:
            return False

        device = weight.device
        amax = float(weight.data.abs().amax())
        weight_gs = 2.0 ** math.floor(math.log2(cls.E4M3_MAX * cls.E2M1_MAX / amax)) if amax > 0 else 1.0
        weight_gs_tensor = torch.tensor([weight_gs], dtype=torch.float32, device=device)
        act_gs_tensor = torch.tensor([1.0], dtype=torch.float32, device=device)
        w_codes, w_scales = scaled_fp4_quant(
            weight.data.contiguous(), weight_gs_tensor, is_sf_swizzled_layout=True, backend="cutlass"
        )
        alpha = torch.tensor([1.0 / weight_gs], dtype=torch.float32, device=device)
        del linear._parameters["weight"]
        linear.register_buffer("nvfp4_w", w_codes)
        linear.register_buffer("nvfp4_ws", w_scales.view(torch.float8_e4m3fn))
        linear.register_buffer("nvfp4_alpha", alpha)
        linear.register_buffer("nvfp4_act_gs", act_gs_tensor)
        native_rows = cls.NATIVE_ROWS.get((out_features, in_features), frozenset())
        linear.quant_method = Tp1DraftNvfp4Method(out_features, native_rows=native_rows)

        return True

    @staticmethod
    def mlp_forward(mlp: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Run gate/up NVFP4 projection, fused SwiGLU+NVFP4 quantization, and down NVFP4 projection."""
        gate_up, _ = mlp.gate_up_proj(x)
        down = mlp.down_proj
        codes, scales = torch.ops.pear_deploy_blackwell_tp1.swiglu_quant_tp1(
            gate_up, ActivationFormat.CUTLASS_NVFP4.value, down.nvfp4_act_gs
        )
        bias = getattr(down, "bias", None) if not getattr(down, "skip_bias_add", False) else None
        out_shape = (*gate_up.shape[:-1], down.nvfp4_w.shape[0])

        return down.quant_method.apply_prequantized(down, codes, scales, out_shape, bias)


class Tp1DraftSampler(CandidateSampler):
    """vLLM's DFlash2 candidate sampler with the greedy walk of a step's proposals as one kernel on the PDL chain
    (csrc/draft_walk.cu), into the sampler's persistent buffers."""

    CANDIDATES = 16  # candidates of a proposal position the kernel walks

    @classmethod
    def bind(cls, sampler: CandidateSampler) -> None:
        """Make the worker's sampler this class where it keeps the candidates the kernel walks."""
        if sampler.top_k == cls.CANDIDATES:
            sampler.__class__ = cls

    def sample(
        self,
        candidate_ids,
        scores,
        num_reqs,
        sample_pos,
        idx_mapping,
        temperature,
        seeds,
        draft_tokens,
        draft_logits,
        use_fp64,
    ):
        if draft_logits is not None or use_fp64 or candidate_ids.dtype != torch.int64 or scores.dtype != torch.float32:
            return super().sample(
                candidate_ids,
                scores,
                num_reqs,
                sample_pos,
                idx_mapping,
                temperature,
                seeds,
                draft_tokens,
                draft_logits,
                use_fp64,
            )

        mapping = idx_mapping[: num_reqs * self.num_steps]
        torch.ops.pear_deploy_blackwell_tp1.draft_walk(
            candidate_ids,
            scores,
            mapping,
            draft_tokens[:num_reqs],
            self.scores[:num_reqs],
        )


class Tp1DraftCandidates:
    """The DFlash2 drafter's candidates in a captured step: each proposal row's top scores and their vocabulary ids in
    a stable order, by FlashInfer's radix top-k and one finishing kernel (csrc/draft_topk.cu)."""

    ROW_STATE_BYTES = 1 << 20  # FlashInfer's histograms and counters between the CTAs of one radix launch

    def __init__(self, draft: torch.nn.Module, device: torch.device) -> None:
        self.draft = draft
        # one workspace: the worker replays its step graphs one at a time, on the same input and sampling buffers
        self.workspace = torch.zeros(self.ROW_STATE_BYTES, dtype=torch.uint8, device=device)

    @classmethod
    def for_worker(cls, draft: torch.nn.Module, device: torch.device):
        """The worker's candidates of a draft: this class's where its head is one unpadded shard of untransformed
        scores, else vLLM's."""
        if not isinstance(draft, DFlash2Qwen3ForCausalLM):
            return draft.compute_candidates

        head = draft.lm_head
        processor = draft.candidate_logits_processor
        if (
            draft.model.candidate_selector.top_k == Tp1DraftSampler.CANDIDATES
            and head.tp_size == 1
            and getattr(head, "bias", None) is None
            and head.shard_indices.num_org_vocab_padding == 0
            and head.shard_indices.org_vocab_start_index == 0
            and head.output_size_per_partition == processor.org_vocab_size
            and processor.head_dtype in (torch.bfloat16, torch.float32)
            and processor.scale == 1.0
            and processor.soft_cap is None
            and has_flashinfer()
        ):
            return cls(draft, device)

        return draft.compute_candidates

    def __call__(self, hidden_states):
        draft = self.draft
        if not hidden_states.is_cuda or not torch.cuda.is_current_stream_capturing():
            return draft.compute_candidates(hidden_states)

        from flashinfer.topk import get_topk_module

        logits = draft.candidate_logits_processor._apply_head(draft.lm_head, hidden_states, None)
        scores = logits.new_empty((logits.shape[0], Tp1DraftSampler.CANDIDATES))
        # FlashInfer's deterministic selection, unsorted and without a tie-break: the finishing kernel orders the rows
        ids = get_topk_module().radix_topk(logits, Tp1DraftSampler.CANDIDATES, False, True, 0, self.workspace, scores)

        return torch.ops.pear_deploy_blackwell_tp1.finish_draft_candidates(ids, scores)


class Tp1DraftSelector:
    """The DFlash2 drafter's candidate selector with its edge scores, between the hidden projection and the sampling
    walk, as vLLM's Triton kernel on the PDL chain."""

    WARPS = 4  # warps of the program that scores a proposal position
    MMA_TILE = 16  # the smallest block of the kernel's BF16 dot product, in candidates and in rank

    @classmethod
    def bind(cls, draft: torch.nn.Module) -> None:
        """Bind the draft's candidate selectors of contiguous BF16 vocabulary codebooks."""
        for selector in draft.modules():
            # vLLM owns the forward of a selector it has compiled
            if type(selector) is not CandidateSelector or not selector.do_not_compile:
                continue

            if all(
                table.dtype == torch.bfloat16 and table.is_contiguous()
                for table in (selector.predecessor_codebook, selector.successor_codebook)
            ):
                selector.forward = partial(cls.forward, selector)

    @staticmethod
    def forward(selector, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        """The candidates' edge scores from BF16 hidden states on the GPU, by vLLM's forward for other inputs."""
        if not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
            return CandidateSelector.forward(selector, candidate_ids, unary_logits, hidden_states, anchor_token_ids)

        return Tp1DraftSelector.score(
            selector.predecessor_codebook,
            selector.successor_codebook,
            candidate_ids,
            unary_logits,
            selector.hidden_projection(hidden_states),
            anchor_token_ids,
        )

    @staticmethod
    @torch.library.custom_op("pear_deploy_blackwell_tp1::draft_score_edges", mutates_args=(), device_types="cuda")
    def score(
        predecessors: torch.Tensor,
        successors: torch.Tensor,
        ids: torch.Tensor,
        unary: torch.Tensor,
        hidden: torch.Tensor,
        anchors: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the codebook score to every predecessor and successor of each proposal position."""
        requests, steps, candidates = ids.shape
        vocab, rank = predecessors.shape
        if (
            not vocab
            or not rank
            or not candidates
            or successors.shape != predecessors.shape
            or unary.shape != ids.shape
            or hidden.shape != (requests, steps, rank)
            or anchors.shape != (requests,)
            or not predecessors.is_contiguous()
            or not successors.is_contiguous()
        ):
            raise ValueError("incompatible draft candidate codebook shapes or layout")
        if (
            not (predecessors.dtype == successors.dtype == hidden.dtype == torch.bfloat16)
            or unary.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or ids.dtype not in (torch.int32, torch.int64)
            or anchors.dtype not in (torch.int32, torch.int64)
            or any(t.device != ids.device for t in (predecessors, successors, unary, hidden, anchors))
        ):
            raise ValueError("incompatible draft candidate score operands")

        scores = Tp1DraftSelector.fake(predecessors, successors, ids, unary, hidden, anchors)
        if not scores.numel():
            return scores

        block_k = max(Tp1DraftSelector.MMA_TILE, triton.next_power_of_2(candidates))
        block_r = max(Tp1DraftSelector.MMA_TILE, triton.next_power_of_2(rank))
        with torch.cuda.device(ids.device):
            Tp1DraftSelector._kernel[(requests * steps,)](
                predecessors,
                successors,
                ids.contiguous(),
                unary.contiguous(),
                hidden.contiguous(),
                anchors,
                scores,
                anchors.stride(0),
                vocab,
                steps,
                candidates,
                rank,
                block_k,
                block_r,
                num_warps=Tp1DraftSelector.WARPS,
                launch_pdl=True,
            )

        return scores

    @staticmethod
    @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_score_edges")
    def fake(predecessors, successors, ids, unary, hidden, anchors):
        return ids.new_empty((*ids.shape, ids.shape[-1]), dtype=torch.float32)

    @staticmethod
    @triton.jit
    def _kernel(
        pred,
        succ,
        ids,
        unary,
        hidden,
        anchors,
        output,
        anchor_stride,
        vocab,
        STEPS: tl.constexpr,
        K: tl.constexpr,
        RANK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        _dflash2_score_edges_kernel(
            pred, succ, ids, unary, hidden, anchors, output, anchor_stride, vocab, STEPS, K, RANK, BLOCK_K, BLOCK_R
        )
