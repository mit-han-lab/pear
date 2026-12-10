import enum
from pathlib import Path

import torch
from vllm.utils.math_utils import round_up

from pear.models.qwen3_5.cuda_extension import CudaExtension


class ActivationFormat(enum.IntEnum):
    """The format a TP=1 fused norm or SwiGLU writes its activation in: the kernels' mode argument."""

    BF16 = 0
    FP8 = 1  # e4m3 at the consumer's static per-tensor input scale
    NVFP4 = 2  # e2m1 codes, two per byte, an e4m3 scale per group of 16 values in the tensor cores' swizzled layout
    CUTLASS_NVFP4 = 5  # NVFP4 whose group scales take the CUTLASS converter's maximum over the numeric lanes


class NormQuantOps:
    """The fake implementations of the TP=1 fused norm (csrc/norm_quant_tp1.cu) and SwiGLU (csrc/swiglu_quant_tp1.cu)
    ops that compiled graphs trace."""

    NVFP4_GROUP = 16  # values per e4m3 group scale
    SCALE_ATOM_ROWS = 128  # rows of a tensor-core scale atom: the scales' rows are padded to whole atoms
    SCALE_ATOM_GROUPS = 4  # groups of a tensor-core scale atom: the scales' columns are padded to whole atoms

    @classmethod
    def register_fakes(cls) -> None:
        """Register the activation shapes after the extension defines the operators."""

        @torch.library.register_fake("pear_deploy_blackwell_tp1::norm_quant_tp1")
        def _(x, residual, weight, eps, mode, quant_scale=None, residual_dtype=None):
            rows, width = x.shape[-2:]
            activation, scales = cls.fake_activation(x, rows, width, mode, quant_scale)

            return activation, cls.fake_residual(x, residual, residual_dtype), scales

        @torch.library.register_fake("pear_deploy_blackwell_tp1::final_norm_out")
        def _(x, residual, weight, eps, output):
            return cls.fake_residual(x, residual, None)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::norm_quant_anchor_tp1")
        def _(x, residual, weight, eps, mode, quant_scale, anchor):
            return torch.ops.pear_deploy_blackwell_tp1.norm_quant_tp1(x, residual, weight, eps, mode, quant_scale)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::norm_quant_anchor_tp1.functional")
        def _(x, residual, weight, eps, mode, quant_scale):
            outputs = torch.ops.pear_deploy_blackwell_tp1.norm_quant_tp1(x, residual, weight, eps, mode, quant_scale)
            return (*outputs, weight.new_empty(residual.shape))

        # the optional scales output needs an explicit functional update of the anchor view
        @torch.library.impl("pear_deploy_blackwell_tp1::norm_quant_anchor_tp1", "Functionalize")
        def _(x, residual, weight, eps, mode, quant_scale, anchor):
            activation, skip, scales, columns = torch.ops.pear_deploy_blackwell_tp1.norm_quant_anchor_tp1.functional(
                x, residual, weight, eps, mode, quant_scale
            )
            anchor.copy_(columns)

            return activation, skip, scales

        @torch.library.register_fake("pear_deploy_blackwell_tp1::swiglu_quant_tp1")
        def _(gate_up, mode, quant_scale=None):
            return cls.fake_activation(gate_up, gate_up.shape[0], gate_up.shape[1] // 2, mode, quant_scale)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::norm_quant_fp8_bf16_tp1")
        def _(x, residual, weight, eps, quant_scale, residual_dtype=None):
            shape = x.shape[-2:]

            return (
                x.new_empty(shape, dtype=torch.float8_e4m3fn),
                cls.fake_residual(x, residual, residual_dtype),
                x.new_empty(shape, dtype=torch.bfloat16),
            )

        @torch.library.register_fake("pear_deploy_blackwell_tp1::norm_quant_fp8_bf16_anchor_tp1")
        def _(x, residual, weight, eps, quant_scale, anchor):
            return torch.ops.pear_deploy_blackwell_tp1.norm_quant_fp8_bf16_tp1(x, residual, weight, eps, quant_scale)

    @classmethod
    def fake_activation(cls, x, rows, width, mode, quant_scale) -> tuple[torch.Tensor, torch.Tensor | None]:
        """An empty activation [rows, width] in the mode's format and its scales, on x's device: none for bf16 and
        static FP8, one fp32 per row for dynamic FP8, swizzled e4m3 bytes in whole atoms for NVFP4."""
        if mode in (ActivationFormat.NVFP4, ActivationFormat.CUTLASS_NVFP4):
            scale_rows = round_up(rows, cls.SCALE_ATOM_ROWS)
            scale_columns = round_up(width // cls.NVFP4_GROUP, cls.SCALE_ATOM_GROUPS)
            activation = x.new_empty((rows, width // 2), dtype=torch.uint8)

            return activation, x.new_empty((scale_rows, scale_columns), dtype=torch.uint8)

        if mode == ActivationFormat.FP8:
            scales = None if quant_scale is not None else x.new_empty((rows, 1), dtype=torch.float32)

            return x.new_empty((rows, width), dtype=torch.float8_e4m3fn), scales

        return x.new_empty((rows, width), dtype=torch.bfloat16), None

    @staticmethod
    def fake_residual(x, residual, residual_dtype) -> torch.Tensor:
        """An empty new residual [M, H] on x's device in the kernel's storage dtype: residual_dtype if given, else the
        supplied residual's, else FP32."""
        if residual is not None and residual_dtype not in (None, residual.dtype):
            raise ValueError("a supplied residual and the residual dtype must agree")
        if residual_dtype is None:
            residual_dtype = residual.dtype if residual is not None else torch.float32

        return x.new_empty(x.shape[-2:], dtype=residual_dtype)


class BlackwellTp1Extension(CudaExtension):
    """The batched datacenter Blackwell deploy kernels of blackwell/batched/csrc/ as
    torch.ops.pear_deploy_blackwell_tp1, built at first use."""

    OP_NAMESPACE = "pear_deploy_blackwell_tp1"
    CUDA_FLAGS = ("-O3", "--use_fast_math", "-lineinfo")
    LINK_FLAGS = ("-lcublasLt",)
    INCLUDE_DIRS = (Path(__file__).resolve().parents[3] / "rollout" / "blackwell" / "csrc",)

    @staticmethod
    def register_fakes() -> None:
        NormQuantOps.register_fakes()

        # the KV page writers and the drafter's residual norm, which only write in place
        @torch.library.register_fake("pear_deploy_blackwell_tp1::target_cache_store")
        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_cache_store")
        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_residual_norm_")
        def _(*args, **kwargs):
            return None

        # the NVFP4 GEMMs and the embedding lookup
        @torch.library.register_fake("pear_deploy_blackwell_tp1::nvfp4_cutlass_gemm")
        def _(x, w, x_scales, w_scales, alpha, weights_ready=False):
            return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::nvfp4_gemm_out")
        def _(x, w, x_scales, w_scales, alpha, out, use_pdl=True):
            return None

        @torch.library.register_fake("pear_deploy_blackwell_tp1::nvfp4_gemm")
        def _(x, w, x_scales, w_scales, alpha):
            return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::token_embedding")
        def _(ids, weight, scale=None):
            return weight.new_empty((ids.shape[0], weight.shape[1]))

        # the DFlash2 drafter's kernels: its context K/V, rotated heads, candidates, walk, SwiGLU and anchors
        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_context_store_fp8")
        def _(kv, positions, weights, rotary, pages, slots, epsilon, key_scales, value_scales):
            return None

        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_context_store")
        def _(kv, positions, weights, rotary, pages, slots, epsilon):
            return None

        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_qk_rope")
        def draft_heads(qkv, positions, query_weight, key_weight, cache, query_heads, epsilon, query_scale=None):
            query_width = query_heads * query_weight.shape[0]
            key_width = (qkv.shape[1] - query_width) // 2
            query_dtype = torch.float8_e4m3fn if query_scale is not None else qkv.dtype
            return qkv.new_empty((qkv.shape[0], query_width), dtype=query_dtype), qkv.new_empty(
                (qkv.shape[0], key_width)
            )

        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_qk_rope.with_value")
        def _(qkv, positions, query_weight, key_weight, cache, query_heads, epsilon, query_scale=None):
            query, key = draft_heads(qkv, positions, query_weight, key_weight, cache, query_heads, epsilon, query_scale)
            return query, key, torch.empty_like(key)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::finish_draft_candidates")
        def _(ids, scores):
            return torch.empty_like(ids, dtype=torch.int64), torch.empty_like(scores, dtype=torch.float32)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_walk")
        def _(ids, scores, mapping, tokens, realized):
            return None

        @torch.library.register_fake("pear_deploy_blackwell_tp1::draft_swiglu")
        def _(input):
            return input.new_empty((input.shape[0], input.shape[1] // 2))

        @torch.library.register_fake("pear_deploy_blackwell_tp1::store_split_anchor")
        @torch.library.register_fake("pear_deploy_blackwell_tp1::store_anchor")
        def _(hidden, residual, columns):
            return None

        # the Gated DeltaNet verify steps, fused sampler, GEMMs, output gate and verify attention
        @torch.library.register_fake("pear_deploy_blackwell_tp1::gdn_replay_meta")
        @torch.library.register_fake("pear_deploy_blackwell_tp1::gdn_commit")
        @torch.library.register_fake("pear_deploy_blackwell_tp1::gdn_verify")
        def _(*args, **kwargs):
            return None

        @torch.library.register_fake("pear_deploy_blackwell_tp1::fused_sample")
        def _(logits, q, temperature, K, chunks, long_ids=False):
            rows = logits.shape[0]
            scores_shape = (rows, K + 1)
            return [
                logits.new_empty((rows,), dtype=torch.int64 if long_ids else torch.int32),
                logits.new_empty(scores_shape, dtype=torch.int32),
                logits.new_empty(scores_shape),
                logits.new_empty((rows,), dtype=torch.int64),
                logits.new_empty((rows,), dtype=torch.int32),
            ]

        @torch.library.register_fake("pear_deploy_blackwell_tp1::lt_mm")
        def _(x, w):
            return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::dg_mm")
        def _(x, w, is_fp32):
            return x.new_empty((x.shape[0], w.shape[0]), dtype=torch.float32 if is_fp32 else torch.bfloat16)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::sg_swiglu")
        def _(x, w):
            return x.new_empty((x.shape[0], w.shape[0] // 2), dtype=torch.bfloat16)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::sg_partials")
        def _(x, w, splits):
            return x.new_empty((splits, x.shape[0], w.shape[0]), dtype=torch.float32)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::output_gate")
        def _(x, gate, scale=None):
            return torch.empty_like(x, dtype=x.dtype if scale is None else torch.float8_e4m3fn)

        @torch.library.register_fake("pear_deploy_blackwell_tp1::verify_attention")
        def _(
            q,
            key,
            value,
            slot_mapping,
            kv,
            block_table,
            seq_lens,
            out,
            part_o,
            part_ml,
            num_requests,
            query_len,
            scale,
            ctas,
            per_request=False,
        ):
            return None
