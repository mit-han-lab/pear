import weakref
from collections.abc import Callable

import torch
from vllm import _custom_ops as ops
from vllm import envs
from vllm._custom_ops import cutlass_scaled_fp4_mm, scaled_fp4_quant
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.cutlass import CutlassNvFp4LinearKernel
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import FlashInferCuteDslNvFp4LinearKernel
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.kv_transfer_utils import maybe_transfer_kv_layer
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    expose_input_quant_key,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import slice_nvfp4_output
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import LayerNameType, _encode_layer_name, _resolve_layer_name, direct_register_custom_op

from pear.models.qwen3_5.deploy.blackwell.batched.attention import Tp1FlashInferImpl
from pear.models.qwen3_5.deploy.blackwell.batched.extension import ActivationFormat
from pear.models.qwen3_5.deploy.blackwell.batched.gdn import Tp1FusedGDN, Tp1GDNCore, Tp1GDNVerifyCore
from pear.models.qwen3_5.rollout.blackwell.attention import VerifyAttention
from pear.models.qwen3_5.rollout.blackwell.gdn.layer import BlackwellGDNAttention
from pear.models.qwen3_5.rollout.blackwell.gdn.replay import ReplayMetadata, ReplayState
from pear.models.qwen3_5.rollout.blackwell.model import BlackwellQwen3_5Attention
from pear.models.qwen3_5.rollout.gdn import GDNProjection
from pear.models.qwen3_5.rollout.mlp import Qwen3_5RolloutMLP
from pear.models.qwen3_5.rollout.model import Qwen3_5RolloutDecoderLayer


class StaticQueryQuantization:
    """The worker query quantizer whose BF16 input can be encoded directly by a rotary kernel."""

    @staticmethod
    def applies(attention, query_width, kv_heads) -> bool:
        quant = attention.query_quant
        return (
            type(quant) is QuantFP8
            and quant._forward_method == quant.forward_cuda
            and quant.static
            and quant.num_token_padding is None
            and attention.impl.supports_quant_query_input
            and attention.kv_cache_dtype in {"fp8", "fp8_e4m3"}
            and attention._q_scale.dtype == torch.float32
            and attention._q_scale.is_contiguous()
            and (
                (attention._q_scale.numel() == 1 and quant.group_shape == GroupShape.PER_TENSOR)
                or (
                    attention._q_scale.numel() == kv_heads
                    and quant.group_shape == GroupShape(-1, query_width // kv_heads)
                )
            )
        )


class Tp1CutlassNormKernel(CutlassNvFp4LinearKernel):
    """Consume swizzled NVFP4 activations directly from the fused MLP producers."""

    HIDDEN = 5120  # channels on the residual stream
    INTERMEDIATE = 17408  # channels in each half of the gate and up projection
    # packed weight shapes [N, K / 2] of the gate and up projection and of the down projection
    PACKED_MLP_SHAPES = ((2 * INTERMEDIATE, HIDDEN // 2), (HIDDEN, INTERMEDIATE // 2))

    @classmethod
    def bind(cls, layer: torch.nn.Module) -> None:
        """Expose packed input when the selected CUTLASS kernel needs no extra input columns."""
        method = layer.quant_method
        kernel = getattr(method, "kernel", None)
        if type(kernel) not in (CutlassNvFp4LinearKernel, FlashInferCuteDslNvFp4LinearKernel):
            return
        if layer.weight.shape[1] * 2 != layer.input_size_per_partition:
            # vLLM's CUTLASS kernel takes a packed input itself and pads it to such a weight's extra columns, which
            # the fused producers do not write: the layer takes bf16 rows
            if type(kernel) is CutlassNvFp4LinearKernel:
                layer.requires_unquantized_input = True
            return

        if type(kernel) is CutlassNvFp4LinearKernel:
            method.kernel = cls(kernel.config)
        elif (
            not envs.VLLM_BATCH_INVARIANT
            and kernel.input_quant_key() == kNvfp4Dynamic
            and (layer.weight.shape[0], layer.input_size_per_partition) in Tp1CuteDslNormKernel.NATIVE_ROWS
        ):
            method.kernel = Tp1CuteDslNormKernel(kernel.config)
        else:
            return
        expose_input_quant_key(layer, method.kernel)

    def input_quant_key(self):
        return kNvfp4Dynamic

    def apply_weights(self, layer, x, bias=None):
        activation = as_quantized_activation(x, self.input_quant_key())
        if activation is None:
            return super().apply_weights(layer, x, bias)

        rows = activation.data.shape[0]
        if rows and activation.orig_dtype == torch.bfloat16 and layer.weight.shape in self.PACKED_MLP_SHAPES:
            return self.apply_native(layer, activation, bias)

        output = cutlass_scaled_fp4_mm(
            activation.data, layer.weight, activation.scale, layer.weight_scale, layer.alpha, activation.orig_dtype
        )
        return self.projection_output(layer, activation, output, bias)

    @classmethod
    def apply_native(cls, layer, activation, bias):
        """Project the swizzled activation against the resident checkpoint weights."""
        output = torch.ops.pear_deploy_blackwell_tp1.nvfp4_cutlass_gemm(
            activation.data,
            layer.weight,
            activation.scale.view(torch.uint8),
            layer.weight_scale.view(torch.uint8),
            layer.alpha,
            weights_ready=True,
        )
        return cls.projection_output(layer, activation, output, bias)

    @staticmethod
    def projection_output(layer, activation, output, bias):
        output = slice_nvfp4_output(output, layer.output_size_per_partition)
        if bias is not None:
            output = output + bias

        return output.view(*activation.orig_shape[:-1], layer.output_size_per_partition)


class Tp1CuteDslNormKernel(FlashInferCuteDslNvFp4LinearKernel):
    """Keep the CuTe DSL producer and send the MLP row counts of NATIVE_ROWS to the native GEMM."""

    # activation rows the native GEMM serves by weight shape (N, K) of an MLP projection
    NATIVE_ROWS = {
        (2 * Tp1CutlassNormKernel.INTERMEDIATE, Tp1CutlassNormKernel.HIDDEN): (3328, 4096),
        (Tp1CutlassNormKernel.HIDDEN, Tp1CutlassNormKernel.INTERMEDIATE): (8, 16, 32, 48, 64, 96, 128),
    }

    def apply_weights(self, layer, x, bias=None):
        activation = as_quantized_activation(x, self.input_quant_key())
        if activation is not None and activation.orig_dtype == torch.bfloat16:
            rows = self.NATIVE_ROWS[(layer.weight.shape[0], layer.input_size_per_partition)]
            if activation.data.shape[0] in rows:
                return self.apply_native(layer, activation, bias)

        return super().apply_weights(layer, x, bias)

    @staticmethod
    def apply_native(layer, activation, bias):
        """Write a BF16 product using the split-K schedule for the selected CuTe DSL row bucket."""
        output = activation.data.new_empty((activation.data.shape[0], layer.weight.shape[0]), dtype=torch.bfloat16)
        torch.ops.pear_deploy_blackwell_tp1.nvfp4_gemm_out(
            activation.data,
            layer.weight,
            activation.scale.view(torch.uint8),
            layer.weight_scale.view(torch.uint8),
            layer.alpha,
            output,
        )
        return Tp1CutlassNormKernel.projection_output(layer, activation, output, bias)


class Tp1Nvfp4Head:
    """The single-rank ModelOpt vocabulary projection with FP32 accumulation and output."""

    K_STEP = 64  # hidden channels per block-scaled tensor-core step

    @classmethod
    def bind(cls, model) -> None:
        """Select the packed weight layout before loading an FP32 ModelOpt head."""
        head = model.lm_head
        method = head.quant_method
        if (
            model.logits_processor.head_dtype != torch.float32
            or not isinstance(method, ModelOptLinearMethod)
            or method.spec.weight != kNvfp4Static
            or method.spec.activation != kNvfp4Dynamic
            or head.input_size_per_partition % cls.K_STEP
        ):
            return

        if not isinstance(method.kernel, CutlassNvFp4LinearKernel):
            if is_weights_pre_processed():
                raise ValueError("the preprocessed NVFP4 vocabulary head requires the CUTLASS weight layout")
            method.kernel = CutlassNvFp4LinearKernel(NvFp4LinearLayerConfig())
        model.logits_processor._apply_head = cls.project

    @staticmethod
    def project(head, hidden_states, embedding_bias):
        """Quantize the hidden rows and project through the vocabulary weights into an FP32 tensor."""
        width = head.output_size_per_partition
        if hidden_states.numel() == 0:
            return hidden_states.new_empty((*hidden_states.shape[:-1], width), dtype=torch.float32)

        codes, scales = scaled_fp4_quant(
            hidden_states.reshape(-1, hidden_states.shape[-1]).bfloat16().contiguous(),
            head.input_global_scale_inv,
            backend="cutlass",
        )
        logits = torch.ops.pear_deploy_blackwell_tp1.nvfp4_gemm(
            codes, head.weight, scales.view(torch.uint8), head.weight_scale.view(torch.uint8), head.alpha
        )[:, :width].reshape(*hidden_states.shape[:-1], width)
        if embedding_bias is not None:
            logits = logits + embedding_bias.float()

        return logits


class LinearInput:
    """A linear layer's input as one TP=1 fused kernel writes it (an RMSNorm's or a SwiGLU's): in the format the layer's
    GEMM consumes pre-quantized (vLLM's QuantizedActivation), else in bf16."""

    # vLLM's keys of the pre-quantized activations its GEMMs consume, and the formats the fused kernels write them in:
    # NVFP4 in the bits of vLLM's converter, which every GEMM that takes the key runs on a bf16 input
    KEY_FORMATS = {kFp8StaticTensorSym: ActivationFormat.FP8, kNvfp4Dynamic: ActivationFormat.CUTLASS_NVFP4}
    NORM_FORMATS = (ActivationFormat.FP8, ActivationFormat.CUTLASS_NVFP4)  # quantized formats the fused norm writes
    SWIGLU_FORMATS = (ActivationFormat.CUTLASS_NVFP4,)  # quantized formats the fused SwiGLU writes

    def __init__(self, layer: LinearBase | None) -> None:
        # without a layer, the input of several layers: bf16, which each quantizes itself. Made at each call: vLLM
        # exposes a layer's key with its kernel, and a LoRA wrapper hides it
        self.layer = layer
        self.key = get_input_quant_key(layer) if layer is not None else None

    def normed(
        self, x, residual, norm, anchor=None, residual_dtype=None
    ) -> tuple[torch.Tensor | QuantizedActivation, torch.Tensor]:
        """The (1 + w) RMSNorm of residual + x as this input, and the new residual in its stream's dtype; without a
        residual (the first layer) x starts a stream in residual_dtype (default FP32)."""
        activation_format = self.format(self.NORM_FORMATS)
        quant_scale = self.quant_scale(activation_format)
        args = (x, residual, norm.weight, norm.variance_epsilon, activation_format.value, quant_scale)
        if anchor is None:
            activation, residual, scales = torch.ops.pear_deploy_blackwell_tp1.norm_quant_tp1(*args, residual_dtype)
        else:
            activation, residual, scales = torch.ops.pear_deploy_blackwell_tp1.norm_quant_anchor_tp1(
                *args, anchor[: x.shape[-2]]
            )

        return self.activation(activation, scales, activation_format), residual

    def normed_with_bf16(
        self, x, residual, norm, anchor=None, residual_dtype=None
    ) -> tuple[QuantizedActivation, torch.Tensor, torch.Tensor]:
        """Write the FP8 and BF16 projections' inputs and the new residual in one normalization pass."""
        args = (x, residual, norm.weight, norm.variance_epsilon, self.layer.input_scale)
        if anchor is None:
            codes, residual, activation = torch.ops.pear_deploy_blackwell_tp1.norm_quant_fp8_bf16_tp1(
                *args, residual_dtype
            )
        else:
            codes, residual, activation = torch.ops.pear_deploy_blackwell_tp1.norm_quant_fp8_bf16_anchor_tp1(
                *args, anchor[: x.shape[-2]]
            )

        return self.activation(codes, None, ActivationFormat.FP8), activation, residual

    def swiglu(self, gate_up) -> torch.Tensor | QuantizedActivation:
        """silu(gate) * up of the gate_up projection's [M, 2K] bf16 output as this input."""
        activation_format = self.format(self.SWIGLU_FORMATS)
        activation, scales = torch.ops.pear_deploy_blackwell_tp1.swiglu_quant_tp1(
            gate_up, activation_format.value, self.quant_scale(activation_format)
        )

        return self.activation(activation, scales, activation_format)

    def format(self, formats: tuple[ActivationFormat, ...]) -> ActivationFormat:
        """The format a kernel that writes the given quantized formats writes this input in: the one the layer's GEMM
        consumes, else bf16."""
        activation_format = self.KEY_FORMATS.get(self.key, ActivationFormat.BF16)

        return activation_format if activation_format in formats else ActivationFormat.BF16

    def quant_scale(self, activation_format: ActivationFormat) -> torch.Tensor | None:
        """The layer's scale the kernel quantizes with: FP8's static input scale (a divisor), NVFP4's global scale (a
        multiplier); read at each call, since every weight load replaces it."""
        if activation_format is ActivationFormat.FP8:
            return self.layer.input_scale
        if activation_format is ActivationFormat.CUTLASS_NVFP4:
            return self.layer.input_global_scale_inv

        return None

    def activation(self, data, scales, activation_format: ActivationFormat) -> torch.Tensor | QuantizedActivation:
        """The kernel's output as the layer takes it: bf16 as is, FP8 with the layer's input scale, NVFP4 with its
        group scales as e4m3."""
        if activation_format is ActivationFormat.BF16:
            return data
        if activation_format is ActivationFormat.FP8:
            return QuantizedActivation(data, self.layer.input_scale, torch.bfloat16, data.shape, self.key)

        # the codes' bytes hold two values each
        values_shape = torch.Size((data.shape[0], 2 * data.shape[1]))

        return QuantizedActivation(data, scales.view(torch.float8_e4m3fn), torch.bfloat16, values_shape, self.key)


class Tp1GDNAttention(BlackwellGDNAttention):
    """An unsharded Gated DeltaNet layer: its qkvz projection on pre-quantized rows, its decode rows on the fused step
    of the unsharded core, and its outputs in the format the output projection consumes."""

    def forward(self, hidden_states, qkvz_input=None):
        # vLLM's forward takes the bf16 activations alone: with pre-quantized rows, straight to the CUDA path
        if qkvz_input is None:
            return super().forward(hidden_states)

        return self.forward_cuda(hidden_states, qkvz_input)

    def forward_merged(self, hidden_states):
        """A merged qkvzba weight: one GEMM on bf16 rows through pear_deploy_blackwell_tp1."""
        out = torch.ops.pear_deploy_blackwell_tp1.lt_mm(hidden_states, self.qkvzba_weight)
        mixed_qkvz, ba = out[:, : self.qkvz_out], out[:, self.qkvz_out :]
        shape = (hidden_states.size(0), self.num_v_heads // self.tp_size, self.head_v_dim)

        return self.project_core(mixed_qkvz, ba, shape)

    def forward_cuda(self, hidden_states, qkvz_input=None):
        # a merged weight: one GEMM on bf16 rows through pear_deploy_blackwell_tp1
        if GDNProjection.eligible(self, hidden_states):
            return self.forward_merged(hidden_states)
        # no core of the backend's (computes_core): vLLM's own layer
        if self.gqa_interleaved_layout or not self.computes_core(hidden_states):
            return QwenGatedDeltaNetAttention.forward_cuda(self, hidden_states, qkvz_input)

        # an unsharded layer's two GEMMs: only in_proj_qkvz consumes pre-quantized rows, in_proj_ba bf16 ones
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states if qkvz_input is None else qkvz_input)
        ba, _ = self.in_proj_ba(hidden_states)
        shape = (hidden_states.size(0), self.num_v_heads // self.tp_size, self.head_v_dim)

        return self.project_core(mixed_qkvz, ba, shape)

    def project_core(self, mixed_qkvz, ba, shape):
        projection = LinearInput(self.out_proj)
        if projection.key != kFp8StaticTensorSym:
            return self.fused_core(mixed_qkvz, ba, ba.new_empty(shape, dtype=torch.bfloat16))

        codes = ba.new_empty(shape, dtype=torch.float8_e4m3fn)
        torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
            mixed_qkvz, ba, codes, layer_name=_encode_layer_name(self.prefix)
        )
        output, _ = self.out_proj(projection.activation(codes.flatten(1), None, ActivationFormat.FP8))

        return output

    def _forward_core_fused_norm_packed(self, mixed_qkvz, ba, core_attn_out):
        metadata = get_forward_context().attn_metadata
        step = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        if isinstance(step, ReplayMetadata):
            return self.replay_core(mixed_qkvz, ba, core_attn_out, step)
        if step is not None:
            layout = step.__dict__.get("_pear_layout")
            if layout is not None:
                return Tp1GDNCore.mixed_step(self, mixed_qkvz, ba, core_attn_out, layout)

        # a decode step on the fused step of the unsharded core, in bf16 or encoded at the output projection's scale
        is_encoded = core_attn_out.dtype == torch.float8_e4m3fn
        scale = self.out_proj.input_scale if is_encoded else None
        if step is not None and step.num_prefills == 0 and step.num_decodes > 0 and step.spec_sequence_masks is None:
            if Tp1FusedGDN.eligible(self, mixed_qkvz, ba, core_attn_out, scale):
                tokens = step.num_actual_tokens
                slots = step.non_spec_state_indices_tensor[:tokens]
                return Tp1FusedGDN.run(
                    self, mixed_qkvz[:tokens], ba[:tokens], core_attn_out[:tokens], slots, output_scale=scale
                )

        # the base's other steps write bf16 heads, which an encoded output quantizes
        if not is_encoded:
            return super()._forward_core_fused_norm_packed(mixed_qkvz, ba, core_attn_out)

        heads = torch.empty_like(core_attn_out, dtype=torch.bfloat16)
        super()._forward_core_fused_norm_packed(mixed_qkvz, ba, heads)
        ops.scaled_fp8_quant(heads.flatten(1), scale, output=core_attn_out.flatten(1))

    def replay_core(self, mixed_qkvz, ba, core_attn_out, md: ReplayMetadata) -> None:
        """A speculative replica's step: its verify rows on Tp1GDNVerifyCore, then its prefill rows on Tp1GDNCore."""
        if md.num_rows > 0:
            Tp1GDNVerifyCore.run(self, mixed_qkvz, ba, core_attn_out, ReplayState.instance.step(), md.num_rows)
        if md.prefill is None:
            return

        tokens, layout = md.prefill_tokens, md.prefill._pear_layout
        if isinstance(tokens, slice):
            Tp1GDNCore.mixed_step(self, mixed_qkvz[tokens], ba[tokens], core_attn_out[tokens], layout)
            return
        out = core_attn_out.new_empty((tokens.numel(), *core_attn_out.shape[1:]))
        Tp1GDNCore.mixed_step(self, mixed_qkvz.index_select(0, tokens), ba.index_select(0, tokens), out, layout)
        if out.dtype == torch.float8_e4m3fn:
            core_attn_out, out = core_attn_out.view(torch.uint8), out.view(torch.uint8)
        core_attn_out.index_copy_(0, tokens, out)


class Tp1Qwen3_5MLP(Qwen3_5RolloutMLP):
    """The TP1 MLP applies SwiGLU to the rounded gate and up projections at every batch size."""

    def forward(self, x):
        # x: the post-attention norm's activation, quantized for a gate_up_proj that consumes it so
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(LinearInput(self.down_proj).swiglu(gate_up))

        return out


class Tp1Qwen3_5Attention(BlackwellQwen3_5Attention):
    """Full attention whose output gate reads the interleaved QKV projection in place."""

    uses_rope_writer = False  # bound to a supported target page format after weight loading
    uses_fp8_query = False  # set after the worker attaches its query scales

    @classmethod
    def install(cls, compilation_config) -> None:
        """Give the fused attention the worker's KV transfer and piecewise capture boundaries."""
        name = "pear_rope_attention_out"
        if not hasattr(torch.ops.vllm, name):
            direct_register_custom_op(
                op_name=name, op_func=cls.rope_attention_out, mutates_args=["output"], fake_impl=cls.fake_attention
            )
        split = compilation_config.splitting_ops
        if split is not None and "vllm::unified_attention_with_output" in split and f"vllm::{name}" not in split:
            split.append(f"vllm::{name}")

    def process_weights_after_loading(self) -> None:
        """Select the rotary epilogue for the loaded attention quantizer."""
        self.uses_fp8_query = StaticQueryQuantization.applies(self.attn, self.q_size, self.num_kv_heads)
        self.uses_rope_writer = (
            isinstance(self.attn.impl, Tp1FlashInferImpl)
            and self.attn.impl.dcp_world_size == 1
            and self.q_norm.weight.dtype == torch.bfloat16
            and (
                (self.attn.kv_cache_dtype in ("auto", "bfloat16") and self.attn.query_quant is None)
                or self.uses_fp8_query
            )
            and self.head_dim == VerifyAttention.HEAD_SIZE
            and self.attn.kv_sharing_target_layer_name is None
        )
        if self.uses_rope_writer:
            self.attn.impl.rope_projection = weakref.ref(self)

    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        if self.uses_rope_writer:
            tokens = qkv.size(0)
            heads = qkv.new_empty(tokens, self.num_heads, self.head_dim)
            torch.ops.vllm.pear_rope_attention_out(qkv, positions, heads, _encode_layer_name(self.attn.layer_name))
            gate = qkv[:, : 2 * self.q_size].view(tokens, self.num_heads, 2 * self.head_dim)[:, :, self.head_dim :]
            heads = heads.view(tokens, self.q_size)
        elif self.uses_fp8_query:
            q, k, v, gate = self._project_qkv_gate(qkv, positions, self.attn._q_scale)
            heads = self.attn(q, k, v, output_dtype=qkv.dtype)
        else:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            heads = self.attn(q, k, v)

        projection = LinearInput(self.o_proj)
        if projection.key == kFp8StaticTensorSym:
            codes = torch.ops.pear_deploy_blackwell_tp1.output_gate(heads, gate, self.o_proj.input_scale)
            activation = projection.activation(codes, None, ActivationFormat.FP8)
        else:
            activation = torch.ops.pear_deploy_blackwell_tp1.output_gate(heads, gate)
        output, _ = self.o_proj(activation)

        return output

    @staticmethod
    @eager_break_during_capture
    @maybe_transfer_kv_layer
    def rope_attention_out(
        qkv: torch.Tensor, positions: torch.Tensor, output: torch.Tensor, layer_name: LayerNameType
    ) -> None:
        """Rotate the packed projection into the active pages before the attention reads them."""
        md, layer, cache, slots = get_attention_context(_resolve_layer_name(layer_name))
        if md is None:
            output.zero_()
            return

        impl = layer.impl
        owner = impl.rope_projection()
        page_dtype = torch.uint8 if owner.uses_fp8_query else torch.bfloat16
        if slots is None or cache.dtype != page_dtype or cache.ndim != 4 or cache.stride(-1) != 1:
            scale = layer._q_scale if owner.uses_fp8_query else None
            q, k, v, _ = owner._project_qkv_gate(qkv, positions, scale)
            kv_shape = (-1, owner.num_kv_heads, owner.head_dim)
            impl.forward(layer, q.view_as(output), k.view(kv_shape), v.view(kv_shape), cache, md, output)
            return

        rope = owner.rotary_emb
        query = torch.empty_like(output, dtype=torch.float8_e4m3fn if owner.uses_fp8_query else output.dtype)
        page = cache.view(torch.float8_e4m3fn) if owner.uses_fp8_query else cache
        scales = (layer._q_scale, layer._k_scale, layer._v_scale) if owner.uses_fp8_query else ()
        torch.ops.pear_deploy_blackwell_tp1.rope_kv_write(
            qkv,
            owner.q_norm.weight,
            owner.k_norm.weight,
            rope.cos_sin_cache,
            positions,
            slots,
            page,
            query,
            None,
            owner.q_norm.variance_epsilon,
            rope.mrope_section[1],
            rope.mrope_section[2],
            *scales,
        )

        if (
            not owner.uses_fp8_query
            and VerifyAttention.eligible(md, impl.num_heads, impl.num_kv_heads)
            and md.decode.q_len_per_req == impl.VERIFY_ROWS
            and impl.has_plain_cache(md, cache, None)
        ):
            impl.verify_from_cache(query, cache, md, output)
        else:
            impl.forward(layer, query, None, None, cache, md, output)

    @staticmethod
    def fake_attention(qkv, positions, output, layer_name) -> None:
        return None

    def _project_qkv_gate(self, qkv, positions, query_scale=None):
        # the rollout's q / k kernel as a programmatic dependent launch, its q heads encoded in e4m3 under a query scale
        # (one, or one per KV head), and no copy of the gate: the output gate reads it in the projected row
        tokens = qkv.shape[0]
        q = qkv.new_empty((tokens, self.q_size), dtype=qkv.dtype if query_scale is None else torch.float8_e4m3fn)
        k = qkv.new_empty(tokens, self.kv_size)

        self._qk_norm_rope_gate_kernel[(tokens, self.num_heads + self.num_kv_heads)](
            qkv,
            q,
            k,
            self.q_norm.weight,
            self.k_norm.weight,
            self.rotary_emb.cos_sin_cache,
            positions,
            qkv.stride(0),
            *positions.stride(),
            Q_HEADS=self.num_heads,
            KV_HEADS=self.num_kv_heads,
            HEAD=self.head_dim,
            HALF_ROTARY=self.rotary_emb.rotary_dim // 2,
            SECTION_H=self.rotary_emb.mrope_section[1],
            SECTION_W=self.rotary_emb.mrope_section[2],
            EPS=self.q_norm.variance_epsilon,
            NORM_BIAS=self.NORM_BIAS,
            QUERY_SCALE=query_scale,
            PER_KV_HEAD=query_scale is not None and query_scale.numel() > 1,
            num_warps=self.WARPS,
            launch_pdl=True,
        )
        heads = qkv[:, : 2 * self.q_size].view(tokens, self.num_heads, 2 * self.head_dim)

        return q, k, qkv[:, 2 * self.q_size + self.kv_size :], heads[:, :, self.head_dim :]

    @staticmethod
    @triton.jit
    def _qk_norm_rope_gate_kernel(
        QKV,
        Q,
        K,
        Q_WEIGHT,
        K_WEIGHT,
        COS_SIN,
        POSITIONS,
        qkv_stride,
        positions_row_stride,
        positions_token_stride,
        Q_HEADS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        HEAD: tl.constexpr,
        HALF_ROTARY: tl.constexpr,
        SECTION_H: tl.constexpr,
        SECTION_W: tl.constexpr,
        EPS: tl.constexpr,
        NORM_BIAS: tl.constexpr,
        QUERY_SCALE=None,
        PER_KV_HEAD: tl.constexpr = False,
    ):
        # one (token, head) per program, the q heads first; a q head's input is [q | gate] in the projected row, where
        # the output gate reads its gate in place
        token = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        is_k = head >= Q_HEADS
        # a programmatic dependent launch: it waits for the projection's rows, and the next kernel may start behind it
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

        if is_k:
            x_row = QKV + token * qkv_stride + 2 * Q_HEADS * HEAD + (head - Q_HEADS) * HEAD
            weight = K_WEIGHT
        else:
            x_row = QKV + token * qkv_stride + head * 2 * HEAD
            weight = Q_WEIGHT

        # the (1 + w) RMSNorm over the head in fp32; the channels past the rotary ones stored from it
        channels = tl.arange(0, HEAD)
        x = tl.load(x_row + channels).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD + EPS)
        w = tl.load(weight + channels).to(tl.float32) + NORM_BIAS
        normed = x * rstd * w

        # the rotary channels' pairs (i, HALF_ROTARY + i), normed again from the input: Triton cannot slice x
        pairs = tl.arange(0, HALF_ROTARY)
        w1 = tl.load(weight + pairs).to(tl.float32) + NORM_BIAS
        w2 = tl.load(weight + HALF_ROTARY + pairs).to(tl.float32) + NORM_BIAS
        x1 = tl.load(x_row + pairs).to(tl.float32) * rstd * w1
        x2 = tl.load(x_row + HALF_ROTARY + pairs).to(tl.float32) * rstd * w2

        # interleaved mRoPE: frequency i takes the H position if i % 3 == 1 and the W position if i % 3 == 2 within
        # their sections, the T position otherwise (vLLM's layout); NeoX rotation of the pair on the fp32 cos / sin
        # cache
        token_positions = POSITIONS + token * positions_token_stride
        t_position = tl.load(token_positions)
        h_position = tl.load(token_positions + positions_row_stride)
        w_position = tl.load(token_positions + 2 * positions_row_stride)
        is_h = (pairs % 3 == 1) & (pairs < 3 * SECTION_H)
        is_w = (pairs % 3 == 2) & (pairs < 3 * SECTION_W)
        position = tl.where(is_h, h_position, tl.where(is_w, w_position, t_position)).to(tl.int64)
        cos = tl.load(COS_SIN + position * 2 * HALF_ROTARY + pairs)
        sin = tl.load(COS_SIN + position * 2 * HALF_ROTARY + HALF_ROTARY + pairs)
        low = x1 * cos - x2 * sin
        high = x2 * cos + x1 * sin

        if is_k:
            key_row = K + (token * KV_HEADS + head - Q_HEADS) * HEAD
            tl.store(key_row + channels, normed, mask=channels >= 2 * HALF_ROTARY)
            tl.store(key_row + pairs, low)
            tl.store(key_row + HALF_ROTARY + pairs, high)
        else:
            if QUERY_SCALE is not None:
                scale = tl.load(QUERY_SCALE + (head // (Q_HEADS // KV_HEADS) if PER_KV_HEAD else 0))
                gain = tl.where(scale == 0, 0.0, tl.div_rn(1.0, scale))
                normed = normed.to(tl.bfloat16).to(tl.float32) * gain
                low = low.to(tl.bfloat16).to(tl.float32) * gain
                high = high.to(tl.bfloat16).to(tl.float32) * gain
            query_row = Q + (token * Q_HEADS + head) * HEAD
            tl.store(query_row + channels, normed, mask=channels >= 2 * HALF_ROTARY)
            tl.store(query_row + pairs, low)
            tl.store(query_row + HALF_ROTARY + pairs, high)


class Tp1Qwen3_5DecoderLayer(Qwen3_5RolloutDecoderLayer):
    """A dense decoder layer of a TP=1 replica on a residual stream in its head's dtype: each norm one fused kernel that
    adds the previous output (bf16, or the stream GEMM's fp32 split-K partial sums) into the residual and writes its
    activation in the format of the GEMM after it."""

    input_anchor: torch.Tensor | None = None  # the drafter's columns at this layer entrance
    residual_dtype = torch.float32  # the residual stream's dtype, the first layer's norm starts it in
    mlp_cls = Tp1Qwen3_5MLP
    attention_cls = Tp1Qwen3_5Attention

    def __init__(self, vllm_config, layer_type: str, prefix: str = "") -> None:
        super().__init__(vllm_config, layer_type, prefix)
        # an fp32 head (hf_overrides head_dtype) keeps the fp32 stream; a head in the model's bf16 takes a bf16 one
        self.residual_dtype = vllm_config.model_config.head_dtype

    def forward(self, hidden_states, residual, positions=None, **kwargs):
        if self.layer_type == "linear_attention":
            hidden_states, residual = self.gated_delta_net(hidden_states, residual)
        else:
            mixer_input = LinearInput(self.self_attn.qkv_proj)
            normed_states, residual = mixer_input.normed(
                hidden_states, residual, self.input_layernorm, self.input_anchor, self.residual_dtype
            )
            hidden_states = self.self_attn(hidden_states=normed_states, positions=positions)

        mlp_input = LinearInput(self.mlp.gate_up_proj)
        normed_states, residual = mlp_input.normed(
            hidden_states, residual, self.post_attention_layernorm, residual_dtype=self.residual_dtype
        )

        return self.mlp(normed_states), residual

    def gated_delta_net(self, hidden_states, residual) -> tuple[torch.Tensor, torch.Tensor]:
        """Feed the GDN projections their normalized inputs and retain the residual."""
        qkvz_input = LinearInput(self.linear_attn.in_proj_qkvz)
        if qkvz_input.key != kFp8StaticTensorSym:
            normed_states, residual = LinearInput(None).normed(
                hidden_states, residual, self.input_layernorm, self.input_anchor, self.residual_dtype
            )

            return self.linear_attn(hidden_states=normed_states), residual

        qkvz_activation, normed_states, residual = qkvz_input.normed_with_bf16(
            hidden_states, residual, self.input_layernorm, self.input_anchor, self.residual_dtype
        )
        hidden_states = self.linear_attn(hidden_states=normed_states, qkvz_input=qkvz_activation)

        return hidden_states, residual


class Tp1FinalNorm(GemmaRMSNorm):
    """The last residual addition and BF16 normalization of the single-rank decoder."""

    capture_destination: Callable[[], torch.Tensor | None] | None = None  # vLLM allocates it on the first warmup

    def forward(self, x, residual):
        if self.capture_destination is not None and (buffer := self.capture_destination()) is not None:
            output = buffer[: x.shape[-2]]
            residual_out = torch.ops.pear_deploy_blackwell_tp1.final_norm_out(
                x, residual, self.weight, self.variance_epsilon, output
            )
            return output, residual_out

        output, residual_out, _ = torch.ops.pear_deploy_blackwell_tp1.norm_quant_tp1(
            x, residual, self.weight, self.variance_epsilon, ActivationFormat.BF16.value
        )

        return output, residual_out
