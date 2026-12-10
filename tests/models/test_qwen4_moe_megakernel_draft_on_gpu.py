import copy
import ctypes
import math
import shutil
import subprocess
import types
from pathlib import Path

import pytest
import torch
from vllm.model_executor.models.qwen3_dflash2 import dflash2_score_edges_impl
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    apply_temperature,
    murmur3_uniform32,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.quant import Nvfp4Quantizer, Nvfp4Weight
from pear.models.qwen4_moe.deploy.common.step import Q4, Phase, Qwen4Abi, Qwen4DecodeStep, Qwen4DraftBinder
from pear.models.qwen4_moe.deploy.deploy_kernels import Qwen4MoeDeployKernels
from repository import REPO

# the megakernel's own tests run on the GPUs its builds target, with the builds of this process's GPU
CAPABILITY = current_platform.get_device_capability()
DEVICE_NAME = current_platform.get_device_name() if CAPABILITY is not None else ""
BACKENDS = [backend for backend in Qwen4MoeDeployKernels.GPU_BACKENDS if backend.supports_gpu(CAPABILITY, DEVICE_NAME)]
pytestmark = pytest.mark.skipif(
    not BACKENDS or shutil.which("nvcc") is None, reason="the Qwen4 MoE megakernel's builds and nvcc"
)

# the sources the megakernel's generations share, which the harness includes
CSRC = REPO / "pear/models/qwen4_moe/deploy/common/csrc"
DEVICE = torch.device("cuda")
NQH = 16  # the draft's query heads (dims.cuh DF_NQH)
NGRP = 128  # the groups of a draft layer's grouped convolution (dims.cuh DF_NGRP)
Q_ROWS = NQH * Q4.DF_HD  # the rows of a draft layer's query projection
KV_ROWS = Q4.DF_NKVH * Q4.DF_HD  # the rows of its key projection, and of its value projection
WIN_LEFT = Q4.DF_WINDOW - 1  # the positions before a row's own that its attention sees (dims.cuh DF_WIN_LEFT)
NORM_EPS = 1e-6  # the draft's rms_norm_eps (head_draft.cuh EPS)
PLE_EOS = 248044  # the n-gram context's token where a request has none before (dims.cuh PLE_EOS)
E4M3_MAX = Nvfp4Quantizer.E4M3_MAX  # the largest e4m3 magnitude: an FP8 cache's rows saturate there
HEAD_TOLERANCE = 1e-3  # a BF16 head's logits against the fp32 product rounded to bf16: the order of the fp32 sums
# (seed, position, step) of the noise's cases: small values, a negative seed, values past 32 bits
NOISE_CASES = ((1234567, 17, 0), (-98765432123, 3000, 3), (2**62 + 11, 2**33 + 5, 6))
TRITON_BLOCK = 1024  # the elements of a program of the reference Triton kernel
E4M3_VALUES = 1 << 16  # the codec's random values per scale
E4M3_SCALES = (1e-3, 0.02, 1.0, 30.0, 300.0)  # of those values: below e4m3's smallest code up to its largest
# zeros, e4m3's largest value and values past it, a half and three quarters of its smallest code
E4M3_EDGES = (0.0, -0.0, E4M3_MAX, -E4M3_MAX, 1e9, -1e9, 2.0**-10, 3 * 2.0**-11)
LM_HEAD_SEED, TIE_SEED, NONFINITE_SEED, NAN_ROW_SEED = 11, 5, 21, 31  # of the tests' random hidden states and cases
SAMPLER_TRIALS = 24  # verify steps per sampling configuration
SEED_BOUND = 2**62  # the sampler trials' request seeds are drawn below it, of either sign
BOUNDED_TOP_K = 32  # the largest top-k whose rows are held to vLLM's own top-k / top-p kernels
TIED_TOKENS, TIED_LOGIT = 40, 9.0  # the tokens that share a row's largest logit, and that logit
TIE_SAMPLING = (1.0, 20, 0.9)  # temperature, top-k, top-p: the top-k cuts through the tied tokens
TIE_STEPS = 12  # the tied case's steps, a seed each
NAN_ROW, NAN_TOKEN, NAN_STEPS = 1, 777, 8  # the target row and token of a NaN logit, its steps (a seed each)
STAGE_BONUS, STAGE_SEED = 1234, 99  # a stage case's first token and seed: each plus its last position
# a block's first value (the others zero): zero, magnitudes whose block scale rounds to zero, a large post-SiLU one
POST_SILU_VALUES = (0.0, 2.0**-11, -(2.0**-9), 2.0**-8, 2160.0)


class Status:
    """The bits of the step's status word (head_draft.cuh ST_*)."""

    TARGET_NONFINITE = 1  # the target's final hidden states hold a NaN or an infinity
    DRAFT_NONFINITE = 2  # the aux hidden states the draft reads hold one
    SAMPLER_NONFINITE = 4  # a target row's or a draft row's sum of exp is not a number
    DRAFT_CACHE_LAYOUT = 8  # a draft cache's head stride holds no k | v row
    DRAFT_CACHE_MISSING = 16  # a committed row or a key of the window lies in vLLM's null block


class DraftPhases:
    """The phase lists (phase, layer, arg) of a step's sampler and of a proposal, in the megakernel's order."""

    SAMPLER = (
        (Phase.SS_SCAN, 0, 0), (Phase.SS_SCAN, 0, 1), (Phase.SS_VERIFY, 0, 0), (Phase.SS_VERIFY, 0, 1),
        (Phase.SS_VERIFY, 0, 2),
    )  # fmt: skip
    CONTEXT = (
        (Phase.DF_FC, 0, 1), (Phase.DF_FC, 0, 0), (Phase.DF_CTXN, 0, 0), (Phase.DF_CTXKV, 0, 0),
        (Phase.DF_CTXPOST, 0, 0),
    )  # fmt: skip
    TAIL = (
        (Phase.DF_FINAL, 0, 0), (Phase.DF_HSEL, 0, 0), (Phase.DF_LMHEAD, 0, 0), (Phase.DF_TOPK, 0, 0),
        (Phase.DF_WALK, 0, 0),
    )  # fmt: skip

    @classmethod
    def draft(cls) -> tuple:
        """Every phase of a proposal."""
        return cls.CONTEXT + sum((cls.layer(index) for index in range(Q4.DF_NL)), ()) + cls.TAIL

    @classmethod
    def layer(cls, index: int) -> tuple:
        """The phases of draft layer index, in order."""
        return tuple((phase, index, arg) for phase, arg in Qwen4DecodeStep.DRAFT_LAYER_PHASES)


class KernelLibrary:
    """The megakernel's head and draft phases behind the step kernel as a shared library with C entry points."""

    # q4t_size's entries past the scratch offsets: the draft's format (0 its bf16 weights, 1 NVFP4) and the offset of
    # the MLP's activation rows
    DRAFT_FORMAT, ACTIVATION_OFFSET = 21, 23
    # q4t_probe's values: the Gumbel noise, the sampler's acceptance uniforms, an e4m3 round trip, and the block scale
    # and first code of an NVFP4 block
    PROBE_GUMBEL, PROBE_UNIFORM, PROBE_E4M3, PROBE_NVFP4 = range(4)
    SOURCE = r"""
#include "head_draft.cuh"
using namespace q4;
struct Dispatch {
  __device__ static void run(int id, const StepArgs& a, int layer, int arg, PhaseSmem ps) {
    q4_head::run_phase(id, a, layer, arg, ps);
    // as the megakernel's dispatcher: a proxy fence in every thread after each phase, before the hand-off
    fence_proxy_async();
  }
};
static Nvfp4Mat mat(void* const* p, const float* f) { return Nvfp4Mat{(uint8_t*)p[0], (uint8_t*)p[1], (bf16*)p[2], f[0], f[1]}; }
extern "C" size_t q4t_size(int what) {
  enum DraftFormat : size_t { BF16_DRAFT, NVFP4_DRAFT };
  constexpr auto draft_format = Q4_DRAFT_NVFP4 ? NVFP4_DRAFT : BF16_DRAFT;
  const size_t sizes[] = {sizeof(StepArgs), sizeof(StepIn), q4_head::SCR_HEAD_BYTES, q4_head::HS_STATUS, q4_head::HS_KEYS,
                          q4_head::HD_FC32, q4_head::HD_KV32, q4_head::HD_QKV32, q4_head::HD_O32, q4_head::HD_GU32,
                          q4_head::HD_DN32, q4_head::HD_COEF, q4_head::HD_HSEL32, q4_head::HD_CTXN, q4_head::HD_HN,
                          q4_head::HD_RES, q4_head::HD_ATTN, q4_head::HD_HFIN, q4_head::HD_QN, q4_head::HD_BK,
                          q4_head::HD_DLOGITS, draft_format, (size_t)SMEM_TOTAL, q4_head::HD_ACT};
  return sizes[what];
}
extern "C" int q4t_bind(void* args_dev, void* const* p, const long long* n, const float* f) {
  StepArgs a{};
  a.in = (StepIn*)p[0];
  a.phases = (PhaseDesc*)p[1];
  a.scratch[SCR_HEAD] = p[2];
  a.act.y = (bf16*)p[3];
  a.act.logits = (bf16*)p[4];
  a.act.aux = (bf16*)p[5];
  a.g.lm_head = (bf16*)p[6];
  a.g.embed_tokens = (bf16*)p[7];
  BookTable& b = a.book;
  b.ring_sampled = (int64_t*)p[8], b.ring_num_sampled = (int32_t*)p[9], b.ring_num_rejected = (int32_t*)p[10];
  b.host_sampled = (int64_t*)p[11], b.host_num_sampled = (int32_t*)p[12], b.host_flags = (int32_t*)p[13];
  b.vllm_input_ids = (int32_t*)p[14], b.vllm_positions = (int64_t*)p[15], b.vllm_seq_lens = (int32_t*)p[16];
  b.vllm_is_padding = (bool*)p[17], b.last_sampled = (int64_t*)p[18], b.draft_tokens_state = (int64_t*)p[19];
  b.num_computed = (int32_t*)p[20], b.all_token_ids = (int32_t*)p[21], b.ngram_context_buf = (int32_t*)p[22];
  b.all_tok_stride = n[0];
  DraftTable& d = a.draft;
  d.hsel_w = (bf16*)p[23], d.hidden_norm = (bf16*)p[24], d.final_norm = (bf16*)p[25];
  d.pred_cb = (bf16*)p[26], d.succ_cb = (bf16*)p[27], d.cos_sin = (bf16*)p[28];
  d.fc = mat(p + 29, f), d.ctx_kv = mat(p + 32, f + 2), d.draft_lm_head = mat(p + 35, f + 4);
  d.block_size = (int32_t)n[1], d.kv_group = (int32_t)n[2];
  for (int l = 0; l < DF_NL; ++l) {
    void* const* q = p + 38 + 21 * l;
    const float* g = f + 6 + 8 * l;
    const long long* m = n + 3 + 4 * l;
    DraftLayerW& w = d.layers[l];
    w.in_norm = (bf16*)q[0], w.post_norm = (bf16*)q[1], w.q_norm = (bf16*)q[2], w.k_norm = (bf16*)q[3];
    w.base_a = (bf16*)q[4], w.base_m = (bf16*)q[5], w.kp_a = (bf16*)q[6], w.kp_m = (bf16*)q[7];
    w.qkv = mat(q + 8, g), w.o_proj = mat(q + 11, g + 2), w.gate_up = mat(q + 14, g + 4), w.down = mat(q + 17, g + 6);
    w.cache_base = (uint8_t*)q[20];
    w.cache_stride_blk = m[0], w.cache_stride_tok = m[1], w.cache_stride_head = m[2], w.cache_is_fp8 = (int32_t)m[3];
  }
  return cudaMemcpy(args_dev, &a, sizeof(a), cudaMemcpyHostToDevice);
}
extern "C" int q4t_set_in(void* in_dev, const int* iv, const long long* lv, const float* fv, void* const* pv) {
  StepIn in{};
  in.T = iv[0], in.L = iv[1], in.ctx = iv[2], in.mamba_block_size = iv[3], in.bank = iv[4], in.flags = iv[5];
  in.req_idx = iv[6], in.mrope_delta = iv[7];
  for (int t = 0; t < TMAX; ++t) in.ids[t] = iv[8 + t];
  for (int i = 0; i < 4; ++i) in.ngram_ctx[i] = iv[16 + i];
  in.top_k = iv[20], in.use_block_verif = iv[21], in.ring_slot = iv[22], in.book_on = iv[23];
  in.prev_pack = (uint32_t)iv[24], in.prev_seq = iv[25];
  for (int i = 0; i < 3 * TMAX; ++i) in.positions[i / TMAX][i % TMAX] = lv[i];
  in.temperature = fv[0], in.top_p = fv[1];
  for (int g = 0; g < MAX_KV_GROUPS; ++g) in.block_tables[g] = (const int32_t*)pv[g];
  in.draft_logits_req = (float*)pv[8], in.cached_cand_req = (int64_t*)pv[9], in.realized_scores_req = (float*)pv[10];
  in.draft_tokens_out = (int64_t*)pv[11], in.seed_ptr = (const int64_t*)pv[12];
  return cudaMemcpy(in_dev, &in, sizeof(in), cudaMemcpyHostToDevice);
}
extern "C" int q4t_get_in(void* in_dev, int* iv, long long* lv) {
  StepIn in;
  const int err = cudaMemcpy(&in, in_dev, sizeof(in), cudaMemcpyDeviceToHost);
  iv[0] = in.T, iv[1] = in.L, iv[2] = in.ctx;
  for (int t = 0; t < TMAX; ++t) iv[8 + t] = in.ids[t];
  for (int i = 0; i < 4; ++i) iv[16 + i] = in.ngram_ctx[i];
  for (int i = 0; i < 3 * TMAX; ++i) lv[i] = in.positions[i / TMAX][i % TMAX];
  return err;
}
__global__ void error_kernel(uint32_t* out) { *out = g_q4_sync.error; }
extern "C" int q4t_launch(void* args_dev, void* phases_dev, const unsigned short* phases, int nphase, int grid,
                          unsigned* error_dev) {
  int err = cudaMemcpy(phases_dev, phases, nphase * sizeof(PhaseDesc), cudaMemcpyHostToDevice);
  if (!err) err = cudaMemcpy((char*)args_dev + offsetof(StepArgs, nphase), &nphase, sizeof(int), cudaMemcpyHostToDevice);
  if (!err) err = cudaFuncSetAttribute(q4_step_kernel<Dispatch>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_TOTAL);
  if (err) return err;
  q4_step_kernel<Dispatch><<<grid, NTHREADS, SMEM_TOTAL>>>((const StepArgs*)args_dev);
  error_kernel<<<1, 1>>>(error_dev);
  err = cudaGetLastError();
  return err ? err : cudaDeviceSynchronize();
}
__global__ void probe_kernel(int what, int n, const long long* a, const float* x, float* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (what == 0) out[i] = q4_head::gumbel32((unsigned long long)a[0], (unsigned long long)a[1], (uint32_t)i);
  if (what == 1) out[i] = q4_head::tl_rand32(q4_head::step_seed((unsigned long long)a[0], (int)a[2]), (unsigned long long)(a[1] + i));
  if (what == 2) out[i] = q4_head::e4m3_decode(q4_head::e4m3_encode(x[i]));
#if Q4_DRAFT_NVFP4
  if (what == 3) {
    float block[16] = {x[i]};
    uint32_t codes[2];
    uint8_t scale;
    q4_gemv::quant_nvfp4_16(block, 1.f, codes, scale);
    out[2 * i] = q4_head::e4m3_decode(scale);
    out[2 * i + 1] = codes[0] & 15u;
  }
#endif
}
extern "C" int q4t_probe(int what, int n, const long long* a, const float* x, float* out) {
  probe_kernel<<<(n + 255) / 256, 256>>>(what, n, a, x, out);
  const int err = cudaGetLastError();
  return err ? err : cudaDeviceSynchronize();
}
"""

    def __init__(self, library_path: Path) -> None:
        self.lib = ctypes.CDLL(str(library_path))
        self.lib.q4t_size.restype = ctypes.c_size_t

    @classmethod
    def build(cls, directory: Path, extension: type[Qwen4MegakernelExtension]) -> Path:
        """The harness compiled with a megakernel build's flags for this process's GPU, as a library in directory."""
        major, minor = torch.cuda.get_device_capability()
        source, library = directory / "harness.cu", directory / "harness.so"
        source.write_text(cls.SOURCE)
        command = ["nvcc", "-shared", "-std=c++17", "-Xcompiler", "-fPIC", *extension.CUDA_FLAGS]
        command += ["-gencode", f"arch=compute_{major}{minor}a,code=sm_{major}{minor}a", f"-I{CSRC}"]
        subprocess.run([*command, str(source), "-o", str(library)], check=True)

        return library

    def size(self, entry: int) -> int:
        """An entry of the harness's table of sizes and scratch offsets."""
        return int(self.lib.q4t_size(entry))


class Nvfp4Reference:
    """The fp32 values that NVFP4 codes and block scales in Nvfp4Quantizer's layout stand for."""

    E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # by an e2m1 code's magnitude index

    @classmethod
    def dequantize(cls, nvfp4_weight: Nvfp4Weight) -> torch.Tensor:
        """The fp32 values [rows, K] an NVFP4 weight stands for."""
        rows, k_dim = nvfp4_weight.codes.shape[0], 2 * nvfp4_weight.codes.shape[1]
        codes = torch.stack((nvfp4_weight.codes & 0xF, nvfp4_weight.codes >> 4), dim=-1).view(rows, k_dim).long()
        magnitude_index = codes & ((1 << Nvfp4Quantizer.SIGN_SHIFT) - 1)
        magnitudes = torch.tensor(cls.E2M1_MAGNITUDES, device=codes.device)[magnitude_index]
        values = torch.where((codes >> Nvfp4Quantizer.SIGN_SHIFT) > 0, -magnitudes, magnitudes)
        scales = cls.unswizzle(nvfp4_weight.scales, rows).view(torch.float8_e4m3fn).float()
        block_scales = scales.repeat_interleave(Nvfp4Quantizer.BLOCK, dim=-1)

        return values * block_scales * (nvfp4_weight.alpha * nvfp4_weight.inv_in_scale)

    @classmethod
    def unswizzle(cls, scales: torch.Tensor, rows: int) -> torch.Tensor:
        """Swizzled atoms back as block scales [rows, K / 16]."""
        atoms = scales.view(
            rows // Nvfp4Quantizer.ATOM_ROWS,
            -1,
            Nvfp4Quantizer.ATOM_ROW_GROUP,
            Nvfp4Quantizer.ATOM_ROWS // Nvfp4Quantizer.ATOM_ROW_GROUP,
            Nvfp4Quantizer.ATOM_BLOCKS,
        )

        return atoms.permute(0, 3, 2, 1, 4).contiguous().view(rows, -1)


class DraftWeights:
    """Random weights of the draft and of the target's head and embedding on the GPU, the draft's projections in NVFP4
    as well for a build that reads them so."""

    COS_SIN_ROWS = 16384  # rotation rows of the tests' positions: past 8,192, four of the draft's windows
    ROPE_THETA = 1e7  # the base of the rotation's frequencies
    RANDOM_STD = 0.02  # the scale of the random projections, codebooks, head and embedding
    NORM_STD = 0.1  # the spread of the random norm weights around 1
    SEED = 4  # of the random weights

    def __init__(self, has_nvfp4: bool) -> None:
        generator = torch.Generator(device="cpu").manual_seed(self.SEED)

        def draw(name: str, *shape: int) -> torch.Tensor:
            scale = 1.0 if name.endswith(("norm.weight", "base_kernel")) else self.RANDOM_STD
            offset = 1.0 if name.endswith("norm.weight") else 0.0
            tensor = torch.randn(*shape, generator=generator) * (self.NORM_STD if offset else scale) + offset
            return tensor.to(device=DEVICE, dtype=torch.bfloat16)

        self.lm_head = draw("lm_head", Q4.VOCAB, Q4.HID)
        self.embed = draw("embed", Q4.VOCAB, Q4.HID)
        self.fc = draw("fc.weight", Q4.HID, Q4.DF_NL * Q4.HID)
        self.hidden_norm, self.final_norm = draw("hidden_norm.weight", Q4.HID), draw("norm.weight", Q4.HID)
        self.hsel = draw("candidate_selector.hidden_projection.weight", Q4.DF_RANK, Q4.HID)
        self.pred_cb = draw("candidate_selector.predecessor_codebook", Q4.VOCAB, Q4.DF_RANK)
        self.succ_cb = draw("candidate_selector.successor_codebook", Q4.VOCAB, Q4.DF_RANK)
        self.layers = []
        for index in range(Q4.DF_NL):
            prefix = f"layers.{index}."
            attention = prefix + "self_attn."
            self.layers.append(types.SimpleNamespace(
                in_norm=draw(prefix + "input_layernorm.weight", Q4.HID),
                post_norm=draw(prefix + "post_attention_layernorm.weight", Q4.HID),
                q_norm=draw(attention + "q_norm.weight", Q4.DF_HD), k_norm=draw(attention + "k_norm.weight", Q4.DF_HD),
                base_a=draw(prefix + "attention_conv.base_kernel", 2, 2, Q4.HID),
                base_m=draw(prefix + "mlp_conv.base_kernel", 2, 2, Q4.HID),
                kp_a=draw(prefix + "attention_conv.kernel_projection.weight", Q4.DF_KP_ROWS, Q4.HID),
                kp_m=draw(prefix + "mlp_conv.kernel_projection.weight", Q4.DF_KP_ROWS, Q4.HID),
                qkv=torch.cat([draw(attention + "q_proj.weight", Q_ROWS, Q4.HID),
                               draw(attention + "k_proj.weight", KV_ROWS, Q4.HID),
                               draw(attention + "v_proj.weight", KV_ROWS, Q4.HID)]).contiguous(),
                o_proj=draw(attention + "o_proj.weight", Q4.HID, Q_ROWS),
                gate_up=torch.cat([draw(prefix + "mlp.gate_proj.weight", Q4.DF_INTER, Q4.HID),
                                   draw(prefix + "mlp.up_proj.weight", Q4.DF_INTER, Q4.HID)]).contiguous(),
                down=draw(prefix + "mlp.down_proj.weight", Q4.HID, Q4.DF_INTER),
            ))  # fmt: skip
        self.ctx_kv = Nvfp4Quantizer.fuse_context_kv([layer.qkv for layer in self.layers])

        frequencies = 1.0 / self.ROPE_THETA ** (torch.arange(0, Q4.DF_HD, 2, dtype=torch.float32) / Q4.DF_HD)
        angles = torch.arange(self.COS_SIN_ROWS, dtype=torch.float32)[:, None] * frequencies[None, :]
        self.cos_sin = torch.cat([angles.cos(), angles.sin()], -1).to(device=DEVICE, dtype=torch.bfloat16)

        # the projections the megakernel reads in NVFP4 where its build's draft is NVFP4, their bf16 values otherwise
        self.projections = {"fc": self.fc, "ctx_kv": self.ctx_kv, "lm_head": self.lm_head}
        for index, layer in enumerate(self.layers):
            for name in ("qkv", "o_proj", "gate_up", "down"):
                self.projections[f"{index}.{name}"] = getattr(layer, name)
        self.nvfp4 = {name: Nvfp4Quantizer.quantize(weight) for name, weight in self.projections.items() if has_nvfp4}
        self.fp8: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def with_bf16_head(self) -> "DraftWeights":
        """These weights with the draft's head read in bf16 on every build: its NVFP4 copy left out."""
        bf16_head_weights = copy.copy(self)
        bf16_head_weights.nvfp4 = {name: weight for name, weight in self.nvfp4.items() if name != "lm_head"}
        bf16_head_weights.fp8 = dict(self.fp8)
        return bf16_head_weights

    def with_sm103_fp8_layers(self) -> "DraftWeights":
        """These weights with SM103 per-row FP8 E4M3FN copies for transformer projections and a BF16 draft LM head."""
        fp8_weights = copy.copy(self)
        fp8_weights.nvfp4 = {}
        fp8_weights.fp8 = {
            name: Qwen4DraftBinder.quantize_per_row_fp8(weight)
            for name, weight in self.projections.items()
            if name != "lm_head"
        }
        return fp8_weights

    def effective_weight(self, name: str) -> torch.Tensor:
        """The fp32 values of projection name as the megakernel's build reads them."""
        if name in self.nvfp4:
            return Nvfp4Reference.dequantize(self.nvfp4[name])
        if name in self.fp8:
            codes, scales = self.fp8[name]
            return codes.view(torch.float8_e4m3fn).float() * scales[:, None]
        return self.projections[name].float()


class StepHarness:
    """One request's buffers and tables around the head's and the draft's phases, and the launches of phase lists
    over them."""

    BLOCK_TOKENS = 64  # the draft cache's kernel block
    PAGE_SLOTS = 3  # head slots of a block's stride in vLLM's layout: its page holds more than this layer's 2 heads
    # keys at the window's left edge whose scores weigh on the rows that see them, without hiding the other keys
    EDGE_KEYS, EDGE_SCALE = 10, 3.0
    CACHE_BLOCKS = 144  # the null block and the blocks of a request's positions past 8,192
    CACHE_SEED = 7  # of the order of the request's blocks
    KV_GROUP = 3  # the draft cache's block table among the step's (DraftTable.kv_group)
    REQUESTS = 4  # the request rows of vLLM's state
    ALL_TOKENS = 4096  # a request's token ids in vLLM's state (BookTable.all_tok_stride)
    INPUT_TOKENS = 64  # the tokens of vLLM's input buffers
    PHASE_WORDS = 4096  # the phase table's uint16 words: 4 per phase
    # StepIn's int words through q4t_set_in: 8 scalars, the ids, 4 n-gram tokens, 6 of the sampler and the bookkeeping
    STEP_INTS = 26

    def __init__(self, library: KernelLibrary, weights: DraftWeights, is_fp8: bool) -> None:
        self.library, self.weights, self.is_fp8 = library, weights, is_fp8
        self.has_nvfp4 = bool(library.size(KernelLibrary.DRAFT_FORMAT))
        self.grid = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        names = ("args", "step_in", "scratch", "status", "keys", "fc32", "kv32", "qkv32", "o32", "gu32", "dn32", "coef",
                 "hsel32", "ctxn", "hn", "res", "attn", "hfin", "qn", "bk", "dlogits")  # fmt: skip
        self.offset = {name: library.size(index) for index, name in enumerate(names)}
        self.offset["act"] = library.size(KernelLibrary.ACTIVATION_OFFSET)

        def zeros(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return torch.zeros(*shape, dtype=dtype, device=DEVICE)

        self.args, self.step_in = (
            zeros(self.offset["args"], dtype=torch.uint8),
            zeros(self.offset["step_in"], dtype=torch.uint8),
        )
        self.phases, self.error = zeros(self.PHASE_WORDS, dtype=torch.int16), zeros(1, dtype=torch.int32)
        self.scratch = zeros(self.offset["scratch"], dtype=torch.uint8)
        self.y, self.logits = zeros(Q4.TMAX, Q4.HID), zeros(Q4.TMAX, Q4.VOCAB)
        self.aux = zeros(Q4.DF_NL, Q4.TMAX, Q4.HID)

        # the sampler's ring on the device, and the copy of it PH_PREV writes for the host
        self.ring_sampled, self.ring_ns, self.ring_nr = (
            zeros(Q4.RING, Q4.TMAX, dtype=torch.int64),
            zeros(Q4.RING, dtype=torch.int32),
            zeros(Q4.RING, dtype=torch.int32),
        )
        self.host_sampled, self.host_ns, self.host_flags = (
            zeros(Q4.RING, Q4.TMAX, dtype=torch.int64),
            zeros(Q4.RING, dtype=torch.int32),
            zeros(Q4.RING, dtype=torch.int32),
        )

        # vLLM's input buffers (the runner's 1-D positions) and its state of the requests
        self.vllm_ids = zeros(self.INPUT_TOKENS, dtype=torch.int32)
        self.vllm_pos = zeros(self.INPUT_TOKENS, dtype=torch.int64)
        self.vllm_seq_lens, self.vllm_padding = (
            zeros(self.REQUESTS, dtype=torch.int32),
            torch.ones(self.INPUT_TOKENS, dtype=torch.bool, device=DEVICE),
        )
        self.last_sampled = zeros(self.REQUESTS, dtype=torch.int64)
        self.draft_state = zeros(1, Q4.DF_NSTEP, dtype=torch.int64)
        self.num_computed = zeros(self.REQUESTS, dtype=torch.int32)
        self.all_tokens = zeros(self.REQUESTS, self.ALL_TOKENS, dtype=torch.int32)
        self.ngram_buf = zeros(self.REQUESTS, 2, dtype=torch.int32)

        # the request's draft logits, candidates, realized scores, drafted tokens and seed
        self.draft_logits = torch.full((Q4.DF_NSTEP, Q4.VOCAB), -math.inf, device=DEVICE)
        self.cached_cand = zeros(Q4.DF_NSTEP, Q4.DF_TOPK, dtype=torch.int64)
        self.realized_scores = zeros(Q4.DF_NSTEP, Q4.DF_TOPK, dtype=torch.float32)
        self.draft_tokens, self.seed = zeros(Q4.DF_NSTEP, dtype=torch.int64), zeros(1, dtype=torch.int64)

        # the draft's paged cache: block 0 the null block, the request's blocks in a shuffled order; vLLM's layout
        # [blocks][heads][tokens][k 128 | v 128], in pages wider than the layer
        self.row_bytes = Q4.DF_HD * (1 if is_fp8 else 2)
        token_bytes = 2 * self.row_bytes
        shape = (self.CACHE_BLOCKS, self.PAGE_SLOTS, self.BLOCK_TOKENS, token_bytes)
        self.cache_strides = [
            self.PAGE_SLOTS * self.BLOCK_TOKENS * token_bytes,
            token_bytes,
            self.BLOCK_TOKENS * token_bytes,
        ]
        self.caches = [zeros(*shape, dtype=torch.uint8) for _ in range(Q4.DF_NL)]
        order = torch.randperm(self.CACHE_BLOCKS - 1, generator=torch.Generator().manual_seed(self.CACHE_SEED)) + 1
        self.block_table = order.to(device=DEVICE, dtype=torch.int32)
        self.bind()

    def bind(self) -> None:
        """Write the StepArgs of the buffers."""
        # the target head and the split draft projections read whole 16-byte vectors from these buffers
        for tensor in (self.y, self.aux, self.scratch):
            assert tensor.data_ptr() % 16 == 0

        weights = self.weights
        pointers = [
            self.step_in, self.phases, self.scratch, self.y, self.logits, self.aux, weights.lm_head, weights.embed,
            self.ring_sampled, self.ring_ns, self.ring_nr, self.host_sampled, self.host_ns, self.host_flags,
            self.vllm_ids, self.vllm_pos, self.vllm_seq_lens, self.vllm_padding, self.last_sampled, self.draft_state,
            self.num_computed, self.all_tokens, self.ngram_buf, weights.hsel, weights.hidden_norm,
            weights.final_norm, weights.pred_cb, weights.succ_cb, weights.cos_sin,
        ]  # fmt: skip
        # all_tok_stride, then the draft's block_size and kv_group
        floats, numbers = [], [self.ALL_TOKENS, self.BLOCK_TOKENS, self.KV_GROUP]

        def add_projection(name: str) -> None:
            nvfp4 = weights.nvfp4.get(name)
            fp8 = weights.fp8.get(name)
            if nvfp4 is not None:
                pointers.extend([nvfp4.codes, nvfp4.scales, weights.projections[name]])
                floats.extend([nvfp4.alpha, nvfp4.inv_in_scale])
            elif fp8 is not None:
                pointers.extend([fp8[0], fp8[1], weights.projections[name]])
                floats.extend([1.0, 1.0])
            else:
                pointers.extend([None, None, weights.projections[name]])
                floats.extend([1.0, 1.0])

        for name in ("fc", "ctx_kv", "lm_head"):
            add_projection(name)
        for index, layer in enumerate(weights.layers):
            pointers.extend(
                [
                    layer.in_norm,
                    layer.post_norm,
                    layer.q_norm,
                    layer.k_norm,
                    layer.base_a,
                    layer.base_m,
                    layer.kp_a,
                    layer.kp_m,
                ]
            )
            for name in ("qkv", "o_proj", "gate_up", "down"):
                add_projection(f"{index}.{name}")
            pointers.append(self.caches[index])
            numbers.extend([*self.cache_strides, int(self.is_fp8)])

        addresses = [None if tensor is None else tensor.data_ptr() for tensor in pointers]
        error = self.library.lib.q4t_bind(
            ctypes.c_void_p(self.args.data_ptr()), (ctypes.c_void_p * len(addresses))(*addresses),
            (ctypes.c_longlong * len(numbers))(*numbers), (ctypes.c_float * len(floats))(*floats),
        )  # fmt: skip
        assert error == 0, error

    def set_step(self, *, T: int, flags: int, ids=(), positions=(), temperature: float = 0.0, top_k: int = 0,
                 top_p: float = 1.0, use_block_verif: int = 1, ring_slot: int = 0, book_on: int = 0,
                 prev_pack: int = 0, prev_seq: int = 0, req_idx: int = 0, mrope_delta: int = 0) -> None:  # fmt: skip
        """Write the StepIn of a step."""
        ints = [T, 0, 0, 0, 0, flags, req_idx, mrope_delta] + list(ids) + [0] * (Q4.TMAX - len(ids)) + [0] * 4
        ints += [top_k, use_block_verif, ring_slot, book_on, prev_pack, prev_seq]
        longs = (list(positions) + [0] * (Q4.TMAX - len(positions))) * 3
        tables = [None] * Q4.MAX_KV_GROUPS
        tables[self.KV_GROUP] = self.block_table
        pointers = tables + [self.draft_logits, self.cached_cand, self.realized_scores, self.draft_tokens, self.seed]
        addresses = [None if tensor is None else tensor.data_ptr() for tensor in pointers]

        error = self.library.lib.q4t_set_in(
            ctypes.c_void_p(self.step_in.data_ptr()), (ctypes.c_int * len(ints))(*ints),
            (ctypes.c_longlong * len(longs))(*longs), (ctypes.c_float * 2)(temperature, top_p),
            (ctypes.c_void_p * len(addresses))(*addresses),
        )  # fmt: skip
        assert error == 0, error

    def get_step(self) -> tuple[list[int], list[int]]:
        """The StepIn's int words (T, L, ctx, .., ids at 8, ngram at 16) and its positions."""
        ints, longs = (ctypes.c_int * self.STEP_INTS)(), (ctypes.c_longlong * (3 * Q4.TMAX))()
        assert self.library.lib.q4t_get_in(ctypes.c_void_p(self.step_in.data_ptr()), ints, longs) == 0
        return list(ints), list(longs)

    def launch(self, phases, nosync_phases: tuple[int, ...] = ()) -> None:
        """Run the phases in one launch, a hand-off after each but those at the places nosync_phases."""
        words = []
        for index, (phase, layer, arg) in enumerate(phases):
            words.extend([int(phase), layer, Qwen4Abi.PF_NOSYNC if index in nosync_phases else 0, arg])

        error = self.library.lib.q4t_launch(
            ctypes.c_void_p(self.args.data_ptr()), ctypes.c_void_p(self.phases.data_ptr()),
            (ctypes.c_ushort * len(words))(*words), len(words) // 4, self.grid,
            ctypes.c_void_p(self.error.data_ptr()),
        )  # fmt: skip
        assert error == 0, error
        assert int(self.error.item()) == 0, "the step kernel's hand-off timed out"

    def view(self, name: str, dtype: torch.dtype, *shape: int) -> torch.Tensor:
        """A tensor of the scratch at the named offset."""
        count = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        return self.scratch[self.offset[name] : self.offset[name] + count].view(dtype).view(*shape)

    def set_logits(self, logits: torch.Tensor) -> None:
        """Target logits rows and the LM head's argmax keys of them."""
        rows = logits.shape[0]
        self.logits[:rows] = logits

        # a row's key: its largest logit's order among bf16 values, then the lowest index of that logit
        bits = self.logits[:rows].cpu().view(torch.int16).long() & 0xFFFF
        order = torch.where(bits >= 0x8000, ~bits & 0xFFFF, bits | 0x8000)
        keys = (order << 32) | (0xFFFFFFFF - torch.arange(Q4.VOCAB))
        best_keys = keys.max(dim=1).values
        table = self.view("keys", torch.int64, Q4.TMAX * self.grid)
        table.zero_()
        table.view(Q4.TMAX, self.grid)[:rows, 0] = best_keys

    def cache_rows(self, layer: int, positions: torch.Tensor) -> torch.Tensor:
        """The cache's [positions][2 heads][k 128 | v 128] values of a layer as fp32."""
        blocks, tokens = self.block_table[positions // self.BLOCK_TOKENS].long(), positions % self.BLOCK_TOKENS
        cache = self.caches[layer]
        rows = torch.stack([cache[blocks, head, tokens] for head in range(Q4.DF_NKVH)], 1)
        return rows.view(torch.float8_e4m3fn if self.is_fp8 else torch.bfloat16).float()

    def write_cache(self, layer: int, positions: torch.Tensor, values: torch.Tensor) -> None:
        """Write a layer's [positions][2 heads][k 128 | v 128] values into its cache."""
        blocks, tokens = self.block_table[positions // self.BLOCK_TOKENS].long(), positions % self.BLOCK_TOKENS
        encoded_rows = values.to(torch.float8_e4m3fn if self.is_fp8 else torch.bfloat16).view(torch.uint8)
        encoded_rows = encoded_rows.view(len(positions), Q4.DF_NKVH, 2 * self.row_bytes)
        for head in range(Q4.DF_NKVH):
            self.caches[layer][blocks, head, tokens] = encoded_rows[:, head]

    def fill_cache(self, last_position: int, edge_position: int, generator: torch.Generator) -> None:
        """Random keys and values at positions 0..last_position of every layer, the keys from edge_position on large."""
        positions = torch.arange(last_position + 1, device=DEVICE)
        for layer in range(Q4.DF_NL):
            values = torch.randn(last_position + 1, Q4.DF_NKVH, 2 * Q4.DF_HD, generator=generator).to(DEVICE)
            values[edge_position : edge_position + self.EDGE_KEYS, :, : Q4.DF_HD] *= self.EDGE_SCALE
            self.write_cache(layer, positions, values)


class DraftReference:
    """The DFlash2 draft's stages in PyTorch, with the roundings of vLLM's eager kernels, on the megakernel's
    weights."""

    def __init__(self, weights: DraftWeights, has_nvfp4: bool, is_fp8: bool) -> None:
        self.weights, self.has_nvfp4, self.is_fp8 = weights, has_nvfp4, is_fp8

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """x W^T of projection name in fp32, the operand quantized where the megakernel quantizes it."""
        if self.has_nvfp4 and name in self.weights.nvfp4:
            x = self.quantized(x, self.weights.nvfp4[name].inv_in_scale)
        return x @ self.weights.effective_weight(name).T

    def quantized(self, x: torch.Tensor, inv_in_scale: float) -> torch.Tensor:
        """The fp32 values the megakernel's NVFP4 activation quantization keeps of x."""
        blocks = x.reshape(x.shape[0], -1, Nvfp4Quantizer.BLOCK)
        scales = (blocks.abs().amax(-1) * (inv_in_scale / Nvfp4Quantizer.E2M1_MAX)).clamp(max=Nvfp4Quantizer.E4M3_MAX)
        scales = scales.to(torch.float8_e4m3fn).float().unsqueeze(-1)
        codes = Nvfp4Quantizer.e2m1_codes(blocks * torch.where(scales > 0, inv_in_scale / scales, 0.0)).long()
        magnitudes = torch.tensor(Nvfp4Reference.E2M1_MAGNITUDES, device=x.device)[codes & 7]
        return (torch.where(codes > 7, -magnitudes, magnitudes) * scales / inv_in_scale).reshape(x.shape)

    def norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The RMS norm of rows x under a weight, rounded to bf16."""
        return self.bf(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS) * weight.float())

    def rotate(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The neox rotation of head rows [..., 128] at positions (one per leading row), rounded once."""
        cos_sin = self.weights.cos_sin[positions].float()
        cos, sin = cos_sin[:, : Q4.DF_HD // 2], cos_sin[:, Q4.DF_HD // 2 :]
        shape = [-1] + [1] * (x.dim() - 2) + [Q4.DF_HD // 2]
        cos, sin = cos.view(shape), sin.view(shape)
        x1, x2 = x[..., : Q4.DF_HD // 2], x[..., Q4.DF_HD // 2 :]
        return torch.cat([self.bf(x1 * cos - x2 * sin), self.bf(x2 * cos + x1 * sin)], -1)

    def conv(self, x: torch.Tensor, coef: torch.Tensor, base: torch.Tensor, side: int) -> torch.Tensor:
        """The grouped 2-tap convolution of a block's rows with the kernel coefficients of a side."""
        delta = self.bf(coef).view(-1, 2, 2, NGRP)[:, side].repeat_interleave(Q4.HID // NGRP, dim=-1)
        kernel = base[side].float()[None] + delta
        previous_rows = torch.cat([torch.zeros_like(x[:1]), x[:-1]])
        return self.bf(kernel[:, 0] * x + kernel[:, 1] * previous_rows)

    def attention(self, q: torch.Tensor, block_k: torch.Tensor, block_v: torch.Tensor, cache: torch.Tensor,
                  last_position: int, window_start: int) -> torch.Tensor:  # fmt: skip
        """The causal sliding-window attention of the block: q [8][16][128], block k / v [8][2][128], cache rows of
        positions window_start..last_position [n][2][256]; the bf16 output [8][2048]."""
        n = cache.shape[0]
        keys = torch.cat([cache[:, :, : Q4.DF_HD], block_k]).permute(1, 0, 2)
        values = torch.cat([cache[:, :, Q4.DF_HD :], block_v]).permute(1, 0, 2)
        tokens = torch.arange(Q4.TMAX, device=q.device)[:, None]
        key_index = torch.arange(n + Q4.TMAX, device=q.device)[None, :]
        is_visible = torch.where(
            key_index < n, window_start + key_index >= last_position + 1 + tokens - WIN_LEFT, key_index - n <= tokens
        )
        queries = q.view(Q4.TMAX, Q4.DF_NKVH, NQH // Q4.DF_NKVH, Q4.DF_HD).permute(1, 2, 0, 3)
        scores = torch.einsum("hgtd,hkd->hgtk", queries, keys) * Q4.DF_HD**-0.5
        scores = scores.masked_fill(~is_visible[None, None], -math.inf)
        output = torch.einsum("hgtk,hkd->hgtd", scores.softmax(-1), values)
        return self.bf(output.permute(2, 0, 1, 3).reshape(Q4.TMAX, Q_ROWS))

    def fp8(self, x: torch.Tensor) -> torch.Tensor:
        """x as an FP8 cache holds it, as it is for a bf16 cache."""
        return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() if self.is_fp8 else x

    @staticmethod
    def bf(x: torch.Tensor) -> torch.Tensor:
        """x rounded to bf16, as fp32."""
        return x.to(torch.bfloat16).float()


class SamplerCase:
    """A verify step's sampler inputs: target logits, a draft's realized candidates and tokens, the request's
    sampling."""

    LOGIT_STD = 2.0  # the scale of the random target logits
    HOT_TOKENS = 64  # the tokens of a row that a random share of the peak raises
    SCORE_NOISE = 1.5  # of the draft's candidate scores around the target's logits
    FLIP_SHARE = 0.25  # of a greedy case's drafts moved off the candidate the target ranks first
    FIRST_POSITION = 1000  # of the step's rows
    RING_SLOT = 1  # the ring slot the step's tokens go to
    RING_FILL = -7  # the ring's tokens before the step: no token's id

    def __init__(self, generator: torch.Generator, T: int, temperature: float, peak: float) -> None:
        self.T = T
        logits = torch.randn(T, Q4.VOCAB, generator=generator) * self.LOGIT_STD
        hot_tokens = torch.randint(0, Q4.VOCAB, (T, self.HOT_TOKENS), generator=generator)
        logits.scatter_add_(1, hot_tokens, torch.rand(T, self.HOT_TOKENS, generator=generator) * peak)
        self.logits = logits.to(device=DEVICE, dtype=torch.bfloat16)

        # the draft's candidates: the top 16 of a noised copy of each target row, their noised scores
        noise = torch.randn(T - 1, Q4.VOCAB, generator=generator).to(DEVICE) * self.SCORE_NOISE
        scores, candidates = (self.logits[: T - 1].float() + noise).topk(Q4.DF_TOPK, dim=-1)
        self.candidates = torch.zeros(Q4.DF_NSTEP, Q4.DF_TOPK, dtype=torch.int64, device=DEVICE)
        self.candidates[: T - 1] = candidates
        self.draft_logits = torch.full((Q4.DF_NSTEP, Q4.VOCAB), -math.inf, device=DEVICE)
        self.draft_logits[: T - 1].scatter_(1, candidates, scores)

        # the drafts: a greedy case's are the candidates the target ranks first, a share of them moved to the next
        # candidate; the others are drawn from the candidates' scores
        picks = torch.zeros(T - 1, dtype=torch.int64, device=DEVICE)
        if T > 1 and temperature == 0.0:
            picks = self.logits[: T - 1].gather(1, candidates).cpu().float().argmax(-1).to(DEVICE)
            flips = torch.rand(T - 1, generator=generator).to(DEVICE) < self.FLIP_SHARE
            picks = torch.where(flips, (picks + 1) % Q4.DF_TOPK, picks)
        elif T > 1:
            picks = torch.multinomial((scores / temperature).softmax(-1).cpu(), 1, generator=generator).to(DEVICE)[:, 0]
        first_token = int(torch.randint(0, Q4.VOCAB, (1,), generator=generator))
        self.ids = [first_token] + candidates.gather(1, picks[:, None])[:, 0].tolist()
        self.positions = list(range(self.FIRST_POSITION, self.FIRST_POSITION + T))

    def kernel(
        self, harness: StepHarness, temperature: float, top_k: int, top_p: float, seed: int, is_block: bool
    ) -> tuple[list[int], int]:
        """The tokens the megakernel's sampler phases give the case."""
        harness.view("status", torch.int32, 1).zero_()
        harness.set_logits(self.logits)
        harness.draft_logits.copy_(self.draft_logits)
        harness.cached_cand.copy_(self.candidates)
        harness.seed.fill_(seed)
        harness.ring_sampled.fill_(self.RING_FILL)
        harness.set_step(T=self.T, ids=self.ids, positions=self.positions, flags=Qwen4Abi.FLAG_SAMPLE,
                         temperature=temperature, top_k=top_k, top_p=top_p, use_block_verif=int(is_block),
                         ring_slot=self.RING_SLOT)  # fmt: skip

        harness.launch(DraftPhases.SAMPLER)

        count = int(harness.ring_ns[self.RING_SLOT])
        assert int(harness.ring_nr[self.RING_SLOT]) == self.T - count
        return harness.ring_sampled[self.RING_SLOT, :count].tolist(), count

    def vllm(
        self, temperature: float, top_k: int, top_p: float, seed: int, is_block: bool, is_exact: bool = False
    ) -> tuple[list[int], int]:
        """The tokens vLLM's rejection sampler gives the case, the nucleus by vLLM's kernels or by exact_nucleus."""
        T = self.T
        rows = torch.zeros(T, dtype=torch.int64, device=DEVICE)
        temperatures = torch.tensor([temperature], dtype=torch.float32, device=DEVICE)
        has_k, has_p = 0 < top_k < Q4.VOCAB, top_p < 1.0
        logits = self.logits
        if temperature != 0.0 and (temperature != 1.0 or has_k or has_p):
            logits = self.logits.float().clone()
            if temperature != 1.0:
                apply_temperature(logits, rows, temperatures)
            if is_exact:
                logits = self.exact_nucleus(logits, top_k if has_k else None, top_p if has_p else None)
            else:
                logits = apply_top_k_top_p(
                    logits,
                    torch.full((T,), top_k, dtype=torch.int32, device=DEVICE) if has_k else None,
                    torch.full((T,), top_p, dtype=torch.float32, device=DEVICE) if has_p else None,
                )

        sampled_tokens, num_sampled = rejection_sample(
            logits,
            types.SimpleNamespace(values=self.draft_logits[None], row_mapping=None),
            torch.tensor(self.ids, dtype=torch.int32, device=DEVICE),
            torch.tensor([0, T], dtype=torch.int32, device=DEVICE),
            torch.tensor(self.positions, dtype=torch.int64, device=DEVICE),
            torch.zeros(1, dtype=torch.int64, device=DEVICE),
            rows,
            torch.arange(T, dtype=torch.int32, device=DEVICE),
            temperatures,
            torch.tensor([seed], dtype=torch.int64, device=DEVICE),
            Q4.DF_NSTEP,
            use_block_verification=is_block,
            skip_masked_vocab_blocks=temperature != 0.0 and (has_k or has_p),
        )
        count = int(num_sampled[0])

        return sampled_tokens[0, :count].tolist(), count

    @staticmethod
    def exact_nucleus(logits: torch.Tensor, top_k: int | None, top_p: float | None) -> torch.Tensor:
        """Top-k then top-p as vLLM defines them, by a sort: the k largest logits, then the fewest of them whose
        probability reaches top_p, of equal logits the lower indices."""
        order = torch.argsort(logits, dim=-1, descending=True, stable=True)
        ranked_logits = logits.gather(1, order).double()
        is_kept = torch.ones_like(ranked_logits, dtype=torch.bool)
        if top_k is not None:
            is_kept[:, top_k:] = False
        if top_p is not None:
            mass = torch.exp(ranked_logits - ranked_logits[:, :1]) * is_kept
            cumulative_mass = mass.cumsum(-1)
            goal = float(torch.tensor(top_p, dtype=torch.float32)) * cumulative_mass[:, -1:]
            is_kept &= (cumulative_mass - mass) < goal
        kept_logits = torch.where(is_kept, ranked_logits.float(), -math.inf)
        return torch.full_like(logits, -math.inf).scatter_(1, order, kept_logits)


class DraftStages:
    """A proposal run stage by stage, every stage against the reference fed the megakernel's own inputs of it."""

    # one bf16 rounding is at most 2^-8 of a value: a stage that rounds where the reference rounds differs from it
    # by the order of its fp32 sums alone, a few flipped roundings at most
    TOLERANCE = 5e-3
    AUX_STD = 2.0  # the scale of the random aux hidden states
    MIN_NORM = 1e-30  # the least norm an error is taken relative to: a reference of zeros

    def __init__(self, harness: StepHarness) -> None:
        self.harness = harness

    def prepare(self, T: int, n_valid: int, last_position: int, bonus: int, temperature: float, seed: int) -> list[int]:
        """The harness before a proposal after a verify step that committed n_valid of its T rows up to last_position:
        the rows' positions."""
        h = self.harness
        generator = torch.Generator().manual_seed(seed)
        h.view("status", torch.int32, 1).zero_()
        first = last_position - n_valid + 1
        positions = list(range(first, first + T))
        h.aux.copy_(torch.randn(Q4.DF_NL, Q4.TMAX, Q4.HID, generator=generator).to(DEVICE) * self.AUX_STD)
        h.fill_cache(first - 1, max(0, last_position - WIN_LEFT), generator)
        h.ring_ns[0], h.ring_nr[0] = 1, T - n_valid
        h.ring_sampled[0, 0] = bonus
        h.seed.fill_(seed)
        h.cached_cand.copy_(torch.randint(0, Q4.VOCAB, (Q4.DF_NSTEP, Q4.DF_TOPK), generator=generator).to(DEVICE))
        h.draft_logits.fill_(-math.inf)
        h.draft_logits.scatter_(1, h.cached_cand, 1.0)
        h.set_step(T=T, positions=positions, flags=Qwen4Abi.FLAG_DRAFT, temperature=temperature)

        return positions

    def run(self, T: int, n_valid: int, last_position: int, bonus: int, temperature: float, seed: int) -> dict:
        """A proposal after a verify step that committed n_valid of its T rows up to last_position: every stage's
        error against the reference fed the megakernel's own inputs of the stage, and the proposal's outputs."""
        h = self.harness
        w = h.weights
        ref = DraftReference(w, h.has_nvfp4, h.is_fp8)
        positions = self.prepare(T, n_valid, last_position, bonus, temperature, seed)
        first = positions[0]
        errors = {}

        def check(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
            errors[name] = self.relative_error(actual, expected)

        # the context: fc over the aux states, hidden_norm, the layers' K / V, the committed rows into the caches
        step_positions = torch.arange(first, first + T, device=DEVICE)
        rows_before = [h.cache_rows(layer, step_positions).clone() for layer in range(Q4.DF_NL)]
        h.launch(DraftPhases.CONTEXT)
        aux = h.aux.float().permute(1, 0, 2).reshape(Q4.TMAX, Q4.DF_NL * Q4.HID)[:T]
        fc = h.view("fc32", torch.float32, Q4.TMAX, Q4.HID)[:T]
        check("fc", fc, ref.linear("fc", aux))
        ctxn = h.view("ctxn", torch.bfloat16, Q4.TMAX, Q4.HID)[:T].float()
        check("ctxn", ctxn, ref.norm(ref.bf(fc), w.hidden_norm))
        kv = h.view("kv32", torch.float32, Q4.TMAX, Q4.DF_NL * 2 * KV_ROWS)[:T]
        check("ctx_kv", kv, ref.linear("ctx_kv", ctxn))
        committed_positions = torch.tensor(positions[:n_valid], device=DEVICE)
        for layer in range(Q4.DF_NL):
            rows = ref.bf(kv).view(T, Q4.DF_NL, 2, Q4.DF_NKVH, Q4.DF_HD)[:n_valid, layer]
            keys = ref.rotate(ref.norm(rows[:, 0], w.layers[layer].k_norm), committed_positions)
            expected = ref.fp8(torch.cat([keys, rows[:, 1]], -1))
            rows_after = h.cache_rows(layer, step_positions)
            check(f"ctx_cache.{layer}", rows_after[:n_valid], expected)
            assert torch.equal(rows_after[n_valid:], rows_before[layer][n_valid:]), "a rejected row wrote the cache"

        block_positions = torch.arange(last_position + 1, last_position + 1 + Q4.TMAX, device=DEVICE)
        window_start = max(0, last_position - (WIN_LEFT - 1))
        residual = None
        for index, layer in enumerate(w.layers):
            phases = DraftPhases.layer(index)

            # the input rows
            down_before = h.view("dn32", torch.float32, 2, Q4.TMAX, Q4.HID)[(index - 1) & 1].clone()
            coef_before = h.view("coef", torch.float32, Q4.TMAX, Q4.DF_KP_ROWS).clone()
            h.launch(phases[:1])
            if index == 0:
                residual = w.embed[[bonus] + [Q4.DF_MASK_TOKEN] * Q4.DF_NSTEP].float()
            else:
                previous_layer = w.layers[index - 1]
                residual = ref.bf(ref.conv(ref.bf(down_before), coef_before, previous_layer.base_m, 1) + residual)
            hn = h.view("hn", torch.bfloat16, Q4.TMAX, Q4.HID).float().clone()
            check(f"{index}.input_norm", hn, ref.norm(residual, layer.in_norm))
            check(f"{index}.residual_a", h.view("res", torch.bfloat16, Q4.TMAX, Q4.HID), residual)
            residual = h.view("res", torch.bfloat16, Q4.TMAX, Q4.HID).float().clone()

            # the attention's convolution and projection
            h.launch(phases[1:3])
            coef = h.view("coef", torch.float32, Q4.TMAX, Q4.DF_KP_ROWS).clone()
            check(f"{index}.kp_a", coef, hn @ layer.kp_a.float().T)
            qkv = h.view("qkv32", torch.float32, Q4.TMAX, Q_ROWS + 2 * KV_ROWS).clone()
            check(f"{index}.qkv", qkv, ref.linear(f"{index}.qkv", ref.conv(hn, coef, layer.base_a, 0)))

            # the block's queries, keys and values
            h.launch(phases[3:4])
            rows = ref.bf(qkv)
            queries = ref.rotate(ref.norm(rows[:, :Q_ROWS].view(Q4.TMAX, NQH, Q4.DF_HD), layer.q_norm), block_positions)
            block_k = ref.fp8(
                ref.rotate(
                    ref.norm(rows[:, Q_ROWS : Q_ROWS + KV_ROWS].view(Q4.TMAX, Q4.DF_NKVH, Q4.DF_HD), layer.k_norm),
                    block_positions,
                )
            )
            block_v = ref.fp8(rows[:, Q_ROWS + KV_ROWS :].view(Q4.TMAX, Q4.DF_NKVH, Q4.DF_HD))
            qn = (
                h.view("qn", torch.bfloat16, Q4.DF_NKVH, NQH // Q4.DF_NKVH, Q4.TMAX, Q4.DF_HD)
                .float()
                .permute(2, 0, 1, 3)
                .reshape(Q4.TMAX, NQH, Q4.DF_HD)
            )
            bk = h.view("bk", torch.bfloat16, Q4.DF_NKVH, Q4.TMAX, 2 * Q4.DF_HD).float().permute(1, 0, 2)
            check(f"{index}.queries", qn, queries)
            check(f"{index}.block_kv", bk, torch.cat([block_k, block_v], -1))
            check(f"{index}.block_cache", h.cache_rows(index, block_positions), bk)

            # the attention over the cache's window and the block
            h.launch(phases[4:6])
            cache = h.cache_rows(index, torch.arange(window_start, last_position + 1, device=DEVICE))
            attn = h.view("attn", torch.bfloat16, Q4.TMAX, Q_ROWS).float().clone()
            attention = ref.attention(qn, bk[..., : Q4.DF_HD], bk[..., Q4.DF_HD :], cache, last_position, window_start)
            check(f"{index}.attention", attn, attention)

            # o_proj, the finish convolution, the MLP
            h.launch(phases[6:8])
            o32 = h.view("o32", torch.float32, Q4.TMAX, Q4.HID).clone()
            check(f"{index}.o_proj", o32, ref.linear(f"{index}.o_proj", attn))
            residual = ref.bf(ref.conv(ref.bf(o32), coef, layer.base_a, 1) + residual)
            hn = h.view("hn", torch.bfloat16, Q4.TMAX, Q4.HID).float().clone()
            check(f"{index}.post_norm", hn, ref.norm(residual, layer.post_norm))
            residual = h.view("res", torch.bfloat16, Q4.TMAX, Q4.HID).float().clone()
            h.launch(phases[8:])
            coef = h.view("coef", torch.float32, Q4.TMAX, Q4.DF_KP_ROWS).clone()
            check(f"{index}.kp_m", coef, hn @ layer.kp_m.float().T)
            gate_up = h.view("gu32", torch.float32, Q4.TMAX, 2 * Q4.DF_INTER).clone()
            check(f"{index}.gate_up", gate_up, ref.linear(f"{index}.gate_up", ref.conv(hn, coef, layer.base_m, 0)))
            gate, up = ref.bf(gate_up[:, : Q4.DF_INTER]), ref.bf(gate_up[:, Q4.DF_INTER :])
            activation = ref.bf(ref.bf(gate * torch.sigmoid(gate)) * up)
            # the rows the gate | up phase leaves for the down projection's CTAs
            check(f"{index}.activation", h.view("act", torch.bfloat16, Q4.TMAX, Q4.DF_INTER), activation)
            check(
                f"{index}.down",
                h.view("dn32", torch.float32, 2, Q4.TMAX, Q4.HID)[index & 1],
                ref.linear(f"{index}.down", activation),
            )

        # the final norm, the selector's projection, the drafted rows' logits
        down = h.view("dn32", torch.float32, 2, Q4.TMAX, Q4.HID)[(Q4.DF_NL - 1) & 1].clone()
        coef = h.view("coef", torch.float32, Q4.TMAX, Q4.DF_KP_ROWS).clone()
        h.launch(DraftPhases.TAIL[:3])
        residual = ref.bf(ref.conv(ref.bf(down), coef, w.layers[-1].base_m, 1) + residual)
        hfin = h.view("hfin", torch.bfloat16, Q4.TMAX, Q4.HID).float().clone()
        check("final_norm", hfin, ref.norm(residual, w.final_norm))
        hsel = h.view("hsel32", torch.float32, Q4.TMAX, Q4.DF_RANK)[: Q4.DF_NSTEP].clone()
        check("selector_projection", hsel, hfin[1:] @ w.hsel.float().T)
        logits = h.view("dlogits", torch.bfloat16, Q4.DF_NSTEP, Q4.VOCAB).clone()
        check("draft_logits", logits, ref.linear("lm_head", hfin[1:]))
        old_candidates = h.cached_cand.clone()
        h.launch(DraftPhases.TAIL[3:])

        return dict(errors=errors, logits=logits, hsel=ref.bf(hsel).to(torch.bfloat16), old_candidates=old_candidates,
                    last_position=last_position, bonus=bonus, temperature=temperature, seed=seed)  # fmt: skip

    def check_walk_against_vllm(self, stages: dict) -> None:
        """The candidates, the walk and the cached draft logits against vLLM's selector kernels on the stage's
        logits."""
        h = self.harness
        logits = stages["logits"]
        # the top 16 by (logit, lower index first)
        order = torch.argsort(logits.float(), dim=-1, descending=True, stable=True)[:, : Q4.DF_TOPK]
        unary_scores = logits.float().gather(1, order)
        assert torch.equal(h.cached_cand, order)

        anchor = torch.tensor([stages["bonus"]], dtype=torch.int32, device=DEVICE)
        scores = dflash2_score_edges_impl(
            h.weights.pred_cb, h.weights.succ_cb, order[None], unary_scores[None], stages["hsel"][None], anchor
        )
        sampler = CandidateSampler(1, Q4.DF_NSTEP, Q4.DF_TOPK, DEVICE)
        sampler.cached_candidate_ids[0] = stages["old_candidates"]
        values = torch.full((1, Q4.DF_NSTEP, Q4.VOCAB), -math.inf, device=DEVICE)
        values[0].scatter_(1, stages["old_candidates"], 1.0)
        tokens = torch.zeros(1, Q4.DF_NSTEP, dtype=torch.int64, device=DEVICE)
        sample_pos = (stages["last_position"] + 2 + torch.arange(Q4.DF_NSTEP, device=DEVICE)).to(torch.int64)
        sampler.sample(
            order[None], scores, 1, sample_pos, torch.zeros(Q4.DF_NSTEP, dtype=torch.int64, device=DEVICE),
            torch.tensor([stages["temperature"]], device=DEVICE), torch.tensor([stages["seed"]], device=DEVICE), tokens,
            types.SimpleNamespace(values=values, row_mapping=None), False,
        )  # fmt: skip

        assert torch.equal(h.draft_tokens, tokens[0])
        assert DraftStages.relative_error(h.realized_scores, sampler.scores[0]) < DraftStages.TOLERANCE
        assert torch.equal(torch.isinf(h.draft_logits), torch.isinf(values[0]))
        assert (
            DraftStages.relative_error(h.draft_logits.nan_to_num(neginf=0.0), values[0].nan_to_num(neginf=0.0))
            < DraftStages.TOLERANCE
        )

    @classmethod
    def relative_error(cls, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """The norm of actual's difference from expected, relative to expected's norm."""
        return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(cls.MIN_NORM))


class LongContext:
    """Proposals whose context is past the draft's window, over a block table as vLLM's sliding-window manager
    leaves it: the blocks wholly left of the window freed."""

    # what a freed block's rows hold once another request has it: a NaN, or e4m3's largest value in an FP8 cache
    POISON = {False: math.nan, True: E4M3_MAX}
    # of a proposal, compared across tables
    OUTPUTS = ("logits", "candidates", "tokens", "scores", "final_rows", "cache_rows")
    BONUS = 4321  # the token the proposals' query blocks start with

    def __init__(self, harness: StepHarness) -> None:
        self.harness = harness

    def propose(self, T: int, n_valid: int, last_position: int, entries: str) -> dict:
        """A proposal in one launch with the table's freed entries "kept", "null" or "reused" (another request's
        block, its rows poison): the proposal's outputs and status."""
        h = self.harness
        positions = DraftStages(h).prepare(
            T, n_valid, last_position, bonus=self.BONUS, temperature=0.0, seed=last_position
        )
        # the table entries wholly left of the step's window: vLLM's worker gathers them as the null block, and its
        # manager has freed their blocks
        freed_count = max(positions[0] - WIN_LEFT, 0) // h.BLOCK_TOKENS
        table = h.block_table.clone()
        if entries == "null":
            h.block_table[:freed_count] = 0
        elif entries == "reused":
            # the table's last block: past every position of the proposal
            spare_block = int(h.block_table[-1])
            dtype = torch.float8_e4m3fn if h.is_fp8 else torch.bfloat16
            for cache in h.caches:
                values = torch.full((h.PAGE_SLOTS, h.BLOCK_TOKENS, 2 * Q4.DF_HD), self.POISON[h.is_fp8], device=DEVICE)
                cache[spare_block] = values.to(dtype).view(torch.uint8).view(cache[spare_block].shape)
            h.block_table[:freed_count] = spare_block

        h.launch(DraftPhases.draft())
        h.block_table.copy_(table)
        step_positions = torch.arange(positions[0], last_position + 1 + Q4.TMAX, device=DEVICE)

        return dict(
            logits=h.view("dlogits", torch.bfloat16, Q4.DF_NSTEP, Q4.VOCAB).clone(),
            candidates=h.cached_cand.clone(),
            tokens=h.draft_tokens.clone(),
            scores=h.realized_scores.clone(),
            final_rows=h.view("hfin", torch.bfloat16, Q4.TMAX, Q4.HID).clone(),
            cache_rows=torch.stack([h.cache_rows(layer, step_positions) for layer in range(Q4.DF_NL)]),
            status=int(h.view("status", torch.int32, 1)),
            freed_entries=freed_count,
        )


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> KernelLibrary:
    return KernelLibrary(KernelLibrary.build(tmp_path_factory.mktemp("harness"), BACKENDS[0].extension))


@pytest.fixture(scope="module")
def weights(library) -> DraftWeights:
    return DraftWeights(has_nvfp4=bool(library.size(KernelLibrary.DRAFT_FORMAT)))


@pytest.fixture(scope="module", params=[False, True], ids=["bf16", "fp8"])
def harness(request, library, weights) -> StepHarness:
    return StepHarness(library, weights, is_fp8=request.param)


@pytest.fixture(scope="module")
def head_harness(library, weights) -> StepHarness:
    """The harness of the tests that never read the draft's cache."""
    return StepHarness(library, weights, is_fp8=False)


def test_noise_matches_vllm_triton_kernels(library):
    @triton.jit
    def reference_kernel(out_ptr, uniform_ptr, seed_ptr, pos_ptr, step, n, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        seed = tl.load(seed_ptr)
        pos = tl.load(pos_ptr)
        uniform = murmur3_uniform32(seed, pos, offsets)
        tl.store(out_ptr + offsets, -tl.log(-_log1p_neg_stable(uniform)), mask=mask)
        accept = tl_rand32(spec_step_seed(seed, step), pos + offsets, includes_zero=False)
        tl.store(uniform_ptr + offsets, accept, mask=mask)

    n = Q4.VOCAB
    for seed, pos, step in NOISE_CASES:
        seeds, positions = torch.tensor([seed], device=DEVICE), torch.tensor([pos], device=DEVICE)
        gumbel, uniform = torch.empty(n, device=DEVICE), torch.empty(n, device=DEVICE)
        reference_kernel[(triton.cdiv(n, TRITON_BLOCK),)](
            gumbel, uniform, seeds, positions, step, n, BLOCK=TRITON_BLOCK
        )
        words = torch.tensor([seed, pos, step], dtype=torch.int64, device=DEVICE)
        for probe, expected in ((KernelLibrary.PROBE_GUMBEL, gumbel), (KernelLibrary.PROBE_UNIFORM, uniform)):
            actual = torch.empty(n, device=DEVICE)
            assert (
                library.lib.q4t_probe(
                    probe, n, ctypes.c_void_p(words.data_ptr()), None, ctypes.c_void_p(actual.data_ptr())
                )
                == 0
            )
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), (probe, seed, pos)


def test_e4m3_codec_matches_torch(library):
    values = torch.cat([torch.randn(E4M3_VALUES) * scale for scale in E4M3_SCALES]).to(DEVICE)
    values = torch.cat([values, torch.tensor(E4M3_EDGES, device=DEVICE)])
    # every finite bf16 value: what a cache row holds before its codes, a 32nd of them halfway between two codes
    every_bf16 = torch.arange(1 << 16, dtype=torch.int32, device=DEVICE).to(torch.int16).view(torch.bfloat16).float()
    values = torch.cat([values, every_bf16[torch.isfinite(every_bf16)]])
    actual = torch.empty_like(values)

    words = (ctypes.c_longlong * 3)(0, 0, 0)
    assert (
        library.lib.q4t_probe(
            KernelLibrary.PROBE_E4M3,
            values.numel(),
            words,
            ctypes.c_void_p(values.data_ptr()),
            ctypes.c_void_p(actual.data_ptr()),
        )
        == 0
    )

    expected = values.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()
    assert torch.equal(actual, expected)


def test_prev_and_book_write_the_step_inputs(head_harness):
    h = head_harness
    request, slot, sampled_count = 2, 3, 3
    tokens = [1111, 2222, 3333]
    context_len, sequence, mrope_delta = 50, 77, 5  # the request's computed tokens, the host flag, its M-RoPE delta
    first_id, first_draft, last_token = 100, 7000, 42  # of its token ids and of its drafts, and its last token
    h.ring_sampled[slot, :sampled_count] = torch.tensor(tokens, device=DEVICE)
    h.ring_ns[slot] = sampled_count
    h.num_computed[request] = context_len
    h.all_tokens[request, :context_len] = torch.arange(first_id, first_id + context_len, device=DEVICE)
    h.draft_state[0] = torch.arange(first_draft, first_draft + Q4.DF_NSTEP, device=DEVICE)
    h.last_sampled[request] = last_token
    h.host_flags.zero_()
    h.set_step(T=Q4.TMAX, flags=0, book_on=1, prev_pack=Qwen4DecodeStep.prev_pack(slot), prev_seq=sequence,
               req_idx=request, mrope_delta=mrope_delta)  # fmt: skip

    h.launch(((Phase.PREV, 0, 0), (Phase.BOOK, 0, 0)))

    # PH_PREV: the previous step's ring slot in the host ring, its flag released
    assert h.host_sampled[slot, :sampled_count].tolist() == tokens and int(h.host_ns[slot]) == sampled_count
    assert int(h.host_flags[slot]) == sequence
    # PH_BOOK: the step's inputs from vLLM's state of the request, which it leaves as vLLM's post-processing wrote it
    assert int(h.num_computed[request]) == context_len and int(h.last_sampled[request]) == last_token
    ints, positions = h.get_step()
    ids = [last_token] + list(range(first_draft, first_draft + Q4.DF_NSTEP))
    assert ints[8:16] == ids and ints[2] == context_len and ints[1] == context_len + Q4.TMAX
    assert positions == [context_len + mrope_delta + t for t in range(Q4.TMAX)] * 3
    ngram = h.all_tokens[request, context_len - 2 : context_len].tolist()
    assert ints[16:20] == ngram + [0, 0] and h.ngram_buf[request].tolist() == ngram
    assert h.vllm_ids[: Q4.TMAX].tolist() == ids and int(h.vllm_seq_lens[0]) == context_len + Q4.TMAX
    assert h.vllm_pos[: Q4.TMAX].tolist() == positions[: Q4.TMAX] and not h.vllm_padding[: Q4.TMAX].any()

    # a request's first step: no token before it, and no previous step's slot to copy
    first_token = 9
    h.num_computed[request], h.last_sampled[request] = 1, first_token
    h.host_flags.zero_()
    h.set_step(T=1, flags=0, book_on=1, req_idx=request)
    h.launch(((Phase.PREV, 0, 0), (Phase.BOOK, 0, 0)))
    ints, _ = h.get_step()
    assert ints[8] == first_token and ints[16:18] == [PLE_EOS, int(h.all_tokens[request, 0])]
    assert not h.host_flags.any()


def test_lm_head_writes_the_logits_and_the_argmax_keys(head_harness):
    h = head_harness
    generator = torch.Generator().manual_seed(LM_HEAD_SEED)
    h.y.copy_(torch.randn(Q4.TMAX, Q4.HID, generator=generator).to(DEVICE))
    h.set_step(T=Q4.TMAX, flags=0)

    h.launch(((Phase.LM_HEAD, 0, 0),))

    weight = h.weights.lm_head.float()
    expected = (h.y.float() @ weight.T).to(torch.bfloat16)
    # two fp32 sums of the same K products in any order differ by at most 2 K 2^-24 of the products' magnitudes
    # (the dot product's forward error bound), and each rounds to bf16: one more unit in the last place of the logit
    products = h.y.float().abs() @ weight.abs().T
    error_bound = 2 * Q4.HID * 2.0**-24 * products + expected.float().abs() * 2.0**-7 + 2.0**-126
    excess = (h.logits.float() - expected.float()).abs() - error_bound
    assert float(excess.max()) <= 0.0, (int((excess > 0).sum()), float(excess.max()))
    assert DraftStages.relative_error(h.logits, expected) < HEAD_TOLERANCE
    # a row's largest key over the CTAs is the key of its largest logit
    keys = h.view("keys", torch.int64, Q4.TMAX, h.grid).cpu().max(dim=1).values
    h.set_logits(h.logits.clone())
    assert torch.equal(keys, h.view("keys", torch.int64, Q4.TMAX, h.grid)[:, 0].cpu())
    assert int(h.view("status", torch.int32, 1)) == 0


@pytest.mark.parametrize("is_block", [True, False], ids=["block", "standard"])
@pytest.mark.parametrize(
    ("temperature", "top_k", "top_p"),
    [(0.0, 0, 1.0), (1.0, 0, 1.0), (0.7, 0, 1.0), (0.7, 20, 0.95), (1.0, 20, 1.0), (0.8, 0, 0.95), (1.3, 300, 0.9)],
)
def test_sampler_matches_vllm_rejection_sampler(head_harness, temperature, top_k, top_p, is_block):
    harness = head_harness
    generator = torch.Generator().manual_seed(int(temperature * 100) + top_k + int(is_block))
    lengths, vllm_matches = [], 0
    for trial in range(SAMPLER_TRIALS):
        # every sixth step is a short one of up to 5 rows, and the rows' peaks go from 4 to 19
        case = SamplerCase(
            generator,
            T=Q4.TMAX if trial % 6 else 1 + trial % 5,
            temperature=temperature,
            peak=4.0 + 2.5 * (trial % 7),
        )
        seed = int(torch.randint(-SEED_BOUND, SEED_BOUND, (1,), generator=generator))
        actual = case.kernel(harness, temperature, top_k, top_p, seed, is_block)
        assert actual == case.vllm(temperature, top_k, top_p, seed, is_block, is_exact=True), (trial, case.ids)
        vllm_matches += actual == case.vllm(temperature, top_k, top_p, seed, is_block)
        lengths.append(actual[1])

    # the cases cover rejections and full acceptances
    assert min(lengths) < max(lengths)
    # vLLM's own kernel keeps the same nucleus but sums a row's mass in another order, so over the whole vocabulary
    # its cut may fall a token apart where the mass meets top_p within a rounding: only the rows without top-p and
    # the bounded top-k rows are held to it
    if top_p == 1.0 or 0 < top_k <= BOUNDED_TOP_K:
        assert vllm_matches == SAMPLER_TRIALS


def test_sampler_keeps_the_lower_indices_of_equal_logits(head_harness):
    harness = head_harness
    temperature, top_k, top_p = TIE_SAMPLING
    # the tied tokens share the largest logit: the top-k keeps the lowest indices among them, as vLLM's kernel does
    generator = torch.Generator().manual_seed(TIE_SEED)
    case = SamplerCase(generator, T=Q4.TMAX, temperature=temperature, peak=0.0)
    tied_tokens = torch.randperm(Q4.VOCAB, generator=generator)[:TIED_TOKENS].to(DEVICE)
    case.logits[:, tied_tokens] = TIED_LOGIT

    for seed in range(TIE_STEPS):
        actual = case.kernel(harness, temperature, top_k, top_p, seed, True)
        assert actual == case.vllm(temperature, top_k, top_p, seed, True, is_exact=True)
        assert actual == case.vllm(temperature, top_k, top_p, seed, True)


@pytest.mark.parametrize(
    ("T", "n_valid", "last_position", "temperature"),
    [(8, 3, 40, 0.0), (8, 8, 3000, 0.8), (1, 1, 2046, 1.0), (5, 2, 2300, 0.0), (8, 8, 4103, 0.0), (8, 3, 8194, 0.8),
     (5, 2, 8300, 0.0)],
    ids=["short_greedy", "long_window", "window_edge", "partial_rows", "past_4096", "across_8192", "past_8192"],
)  # fmt: skip
def test_draft_stages_match_the_reference_and_vllm_selector(harness, T, n_valid, last_position, temperature):
    bonus, seed = STAGE_BONUS + last_position, STAGE_SEED + last_position

    stages = DraftStages(harness).run(T, n_valid, last_position, bonus=bonus, temperature=temperature, seed=seed)

    failed_stages = {name: error for name, error in stages["errors"].items() if not error < DraftStages.TOLERANCE}
    assert failed_stages == {}, failed_stages
    assert int(harness.view("status", torch.int32, 1)) & Status.DRAFT_NONFINITE == 0
    DraftStages(harness).check_walk_against_vllm(stages)


@pytest.mark.parametrize("is_selector_nosync", [False, True])
def test_draft_proposal_is_the_same_in_one_launch(harness, is_selector_nosync):
    stages = DraftStages(harness).run(T=Q4.TMAX, n_valid=5, last_position=2500, bonus=77, temperature=0.9, seed=3)
    assert max(stages["errors"].values()) < DraftStages.TOLERANCE
    stage_outputs = (
        harness.view("dlogits", torch.bfloat16, Q4.DF_NSTEP, Q4.VOCAB).clone(),
        harness.cached_cand.clone(),
        harness.draft_tokens.clone(),
    )
    harness.cached_cand.copy_(stages["old_candidates"])
    harness.draft_logits.fill_(-math.inf)
    harness.draft_logits.scatter_(1, harness.cached_cand, 1.0)
    phases = DraftPhases.draft()
    hsel_phase = phases.index((Phase.DF_HSEL, 0, 0))

    harness.launch(phases, nosync_phases=(hsel_phase,) if is_selector_nosync else ())

    logits = harness.view("dlogits", torch.bfloat16, Q4.DF_NSTEP, Q4.VOCAB).clone()
    launch_outputs = (logits, harness.cached_cand, harness.draft_tokens)
    assert all(torch.equal(a, b) for a, b in zip(launch_outputs, stage_outputs))


def test_small_post_silu_blocks_match_vllm_scale(library):
    values = torch.tensor(POST_SILU_VALUES, device=DEVICE)
    scales = (values.abs() / Nvfp4Quantizer.E2M1_MAX).to(torch.float8_e4m3fn).float()
    assert scales.tolist() == [0.0, 0.0, 0.0, 0.0, 352.0]
    ones = torch.ones((Nvfp4Quantizer.ATOM_ROWS, Q4.DF_INTER), dtype=torch.bfloat16, device=DEVICE)
    assert Nvfp4Quantizer.quantize(ones).inv_in_scale == 1.0
    if library.size(KernelLibrary.DRAFT_FORMAT):
        result = torch.empty((len(values), 2), device=DEVICE)
        assert (
            library.lib.q4t_probe(
                KernelLibrary.PROBE_NVFP4,
                len(values),
                None,
                ctypes.c_void_p(values.data_ptr()),
                ctypes.c_void_p(result.data_ptr()),
            )
            == 0
        )
        assert torch.equal(result[:, 0], scales)
        assert result[:, 1].tolist() == [0, 0, 8, 0, 7]


def test_a_step_s_head_sampler_and_draft_are_the_same_in_one_launch(harness):
    h = harness
    T, first = Q4.TMAX, 900  # a full block of rows, at positions inside the window
    sampling_settings = dict(temperature=0.8, top_k=20, top_p=0.95)
    score_noise = 1.5  # of the draft's candidate scores around the target's logits
    low_score = 20.0  # how far below its other candidates the draft scores the target's argmax
    last_token = 5  # the token the step's first row holds
    edge_gap = 30  # how far before the step's rows the cache's large keys start
    input_seed, cache_seed, request_seed = 41, 42, 9  # of the hidden states and scores, the cache's rows, the request
    generator = torch.Generator().manual_seed(input_seed)
    y = torch.randn(Q4.TMAX, Q4.HID, generator=generator).to(DEVICE)
    aux = torch.randn(Q4.DF_NL, Q4.TMAX, Q4.HID, generator=generator).to(DEVICE) * DraftStages.AUX_STD
    h.y.copy_(y)
    h.set_step(T=T, flags=0)
    h.launch(((Phase.LM_HEAD, 0, 0),))

    # the draft's candidates: the top 15 of a noised copy of each target row, and the target's argmax with a score so
    # low that a draft of it is accepted; drafts: two such, then row 2's least likely token, which top-k leaves out
    best_tokens = h.logits[: T - 1].cpu().float().argmax(-1).to(DEVICE)
    noise = torch.randn(T - 1, Q4.VOCAB, generator=generator).to(DEVICE) * score_noise
    noised_logits = h.logits[: T - 1].float() + noise
    scores, candidates = noised_logits.scatter(1, best_tokens[:, None], -math.inf).topk(Q4.DF_TOPK - 1, dim=-1)
    candidates = torch.cat([candidates, best_tokens[:, None]], 1)
    scores = torch.cat([scores, scores[:, -1:] - low_score], 1)
    candidates[2, 0] = int(h.logits[2].cpu().float().argmin())
    drafts = best_tokens[:2].tolist() + candidates[2:, 0].tolist()

    # the step's head, sampler and draft phases as the megakernel runs them, in one launch, then each in a launch of
    # its own
    step = ((Phase.LM_HEAD, 0, 0),) + DraftPhases.SAMPLER + DraftPhases.draft()
    outcomes = []
    for launches in ([step], [(phase,) for phase in step]):
        h.view("status", torch.int32, 1).zero_()
        h.y.copy_(y)
        h.aux.copy_(aux)
        h.fill_cache(first + T + Q4.TMAX, first - edge_gap, torch.Generator().manual_seed(cache_seed))
        h.cached_cand.zero_()
        h.cached_cand[: T - 1] = candidates
        h.draft_logits.fill_(-math.inf)
        h.draft_logits[: T - 1].scatter_(1, candidates, scores)
        h.seed.fill_(request_seed)
        h.ring_sampled.fill_(SamplerCase.RING_FILL)
        h.set_step(T=T, ids=[last_token] + drafts, positions=list(range(first, first + T)),
                   flags=Qwen4Abi.FLAG_SAMPLE | Qwen4Abi.FLAG_DRAFT, **sampling_settings)  # fmt: skip
        for phases in launches:
            h.launch(phases)
        outcomes.append(
            (
                h.logits.clone(),
                h.ring_sampled[0].clone(),
                h.ring_ns[:1].clone(),
                h.ring_nr[:1].clone(),
                h.view("dlogits", torch.bfloat16, Q4.DF_NSTEP, Q4.VOCAB).clone(),
                h.cached_cand.clone(),
                h.draft_tokens.clone(),
                h.view("status", torch.int32, 1).clone(),
            )
        )

    joint_outcome, separate_outcome = outcomes
    count = int(joint_outcome[2])
    # two drafts accepted, the third rejected and resampled
    assert count == 3 and joint_outcome[1][:2].tolist() == drafts[:2]
    assert int(joint_outcome[3]) == T - count and int(joint_outcome[7]) == 0
    assert bool(((joint_outcome[6] >= 0) & (joint_outcome[6] < Q4.VOCAB)).all())
    # the head's logits and the sampler's outcome, then every output of the step
    assert all(torch.equal(a, b) for a, b in zip(joint_outcome[:4], separate_outcome[:4]))
    assert all(torch.equal(a, b) for a, b in zip(joint_outcome, separate_outcome))


def test_nonfinite_inputs_raise_the_status_and_are_not_zeroed(harness):
    h = harness
    generator = torch.Generator().manual_seed(NONFINITE_SEED)
    h.y.copy_(torch.randn(Q4.TMAX, Q4.HID, generator=generator).to(DEVICE))
    h.set_step(T=Q4.TMAX, flags=0)
    h.launch(((Phase.LM_HEAD, 0, 0),))
    assert int(h.view("status", torch.int32, 1)) == 0
    keys = h.view("keys", torch.int64, Q4.TMAX, h.grid).cpu().max(dim=1).values
    best_tokens = (0xFFFFFFFF - (keys & 0xFFFFFFFF)).tolist()

    # the drafts of rows 0 and 1 are their argmax; row 2 is not a number, so its draft is never accepted
    h.y[2, 100] = math.nan
    h.y[5, 7] = math.inf
    ids = [1, best_tokens[0], best_tokens[1], 12345, 6, 7, 8, 9]
    h.set_step(T=Q4.TMAX, ids=ids, positions=list(range(10, 10 + Q4.TMAX)), flags=Qwen4Abi.FLAG_SAMPLE)
    h.launch(((Phase.LM_HEAD, 0, 0),) + DraftPhases.SAMPLER)
    assert int(h.view("status", torch.int32, 1)) & Status.TARGET_NONFINITE
    assert bool(torch.isnan(h.logits[2]).all()) and not bool(torch.isfinite(h.logits[5]).any())
    assert bool(torch.isfinite(h.logits[[0, 1, 3, 4, 6, 7]]).all())
    assert int(h.ring_ns[0]) == 3 and h.ring_sampled[0, :2].tolist() == best_tokens[:2]

    stages = DraftStages(h).run(T=Q4.TMAX, n_valid=4, last_position=500, bonus=5, temperature=0.8, seed=1)
    assert max(stages["errors"].values()) < DraftStages.TOLERANCE
    h.aux[3, 1, 9] = math.nan
    h.launch(DraftPhases.draft())
    assert int(h.view("status", torch.int32, 1)) & Status.DRAFT_NONFINITE
    assert h.has_nvfp4 or bool(torch.isnan(h.view("fc32", torch.float32, Q4.TMAX, Q4.HID)[1]).any())
    assert bool(((h.draft_tokens >= 0) & (h.draft_tokens < Q4.VOCAB)).all())


@pytest.mark.parametrize(
    ("T", "n_valid", "last_position"),
    [(8, 8, 4103), (8, 1, 8191), (5, 3, 8300)],
    ids=["past_4096", "one_row_at_8191", "past_8192"],
)
def test_a_proposal_past_the_window_reads_no_block_left_of_it(harness, T, n_valid, last_position):
    # a harness of its own: the freed blocks' rows are overwritten
    case = LongContext(StepHarness(harness.library, harness.weights, harness.is_fp8))
    kept_proposal = case.propose(T, n_valid, last_position, "kept")
    assert kept_proposal["status"] == 0 and kept_proposal["freed_entries"] > 0
    assert bool(torch.isfinite(kept_proposal["final_rows"].float()).all())
    for entries in ("null", "reused"):
        other_proposal = case.propose(T, n_valid, last_position, entries)
        # a key read from the null block would raise the status, one read from a freed block would change the rows
        assert other_proposal["status"] == 0, entries
        unequal_outputs = [
            name for name in LongContext.OUTPUTS if not torch.equal(other_proposal[name], kept_proposal[name])
        ]
        assert unequal_outputs == [], (entries, unequal_outputs)


@pytest.mark.parametrize("is_block", [True, False], ids=["block", "standard"])
def test_sampler_rejects_at_a_row_that_is_not_a_number(head_harness, is_block):
    harness = head_harness
    generator = torch.Generator().manual_seed(NAN_ROW_SEED)
    case = SamplerCase(generator, T=Q4.TMAX, temperature=1.0, peak=6.0)
    case.logits[NAN_ROW, NAN_TOKEN] = math.nan
    for seed in range(NAN_STEPS):
        _, count = case.kernel(harness, 1.0, 0, 1.0, seed, is_block)
        # the draft that row verifies is never accepted, and the step tells
        assert count <= NAN_ROW + 1
        assert int(harness.view("status", torch.int32, 1)) & Status.SAMPLER_NONFINITE


def test_a_draft_cache_of_another_layout_raises_the_status(library, weights):
    harness = StepHarness(library, weights, is_fp8=False)
    # a head's stride of one row: k and v are not side by side, as in a cache that holds the keys apart from the values
    harness.cache_strides[2] = harness.row_bytes
    harness.bind()
    harness.view("status", torch.int32, 1).zero_()
    harness.set_step(T=Q4.TMAX, positions=list(range(Q4.TMAX)), flags=Qwen4Abi.FLAG_DRAFT)
    harness.launch(DraftPhases.CONTEXT[:1])
    assert int(harness.view("status", torch.int32, 1)) & Status.DRAFT_CACHE_LAYOUT


def test_a_draft_head_without_an_nvfp4_copy_is_the_bf16_head(library, weights):
    # the target's own BF16 head serves the draft where the megakernel is given no NVFP4 copy of it
    harness = StepHarness(library, weights.with_bf16_head(), is_fp8=False)
    stages = DraftStages(harness).run(T=Q4.TMAX, n_valid=5, last_position=300, bonus=77, temperature=0.0, seed=5)
    failed_stages = {name: error for name, error in stages["errors"].items() if not error < DraftStages.TOLERANCE}
    assert failed_stages == {}, failed_stages
    # the logits are the BF16 head's of the final rows, as the target's are, to the order of the fp32 sums: the
    # reference is the fp32 product rounded to bf16, as the kernel rounds
    final_rows = harness.view("hfin", torch.bfloat16, Q4.TMAX, Q4.HID)[1:].float()
    expected = (final_rows @ weights.lm_head.float().T).to(torch.bfloat16)
    logits = harness.view("dlogits", torch.bfloat16, Q4.DF_NSTEP, Q4.VOCAB)
    assert DraftStages.relative_error(logits, expected) < HEAD_TOLERANCE


def test_a_window_key_in_the_null_block_raises_the_status(library, weights):
    harness = StepHarness(library, weights, is_fp8=False)
    window_position = 2000  # of a key the proposal's window holds
    stages = DraftStages(harness).run(T=Q4.TMAX, n_valid=8, last_position=3000, bonus=5, temperature=0.0, seed=2)
    assert max(stages["errors"].values()) < DraftStages.TOLERANCE
    assert int(harness.view("status", torch.int32, 1)) == 0
    # a block of the window's keys left out of the table, as vLLM's null block 0: the draft reads it and tells
    harness.block_table[window_position // harness.BLOCK_TOKENS] = 0
    harness.launch(DraftPhases.draft())
    assert int(harness.view("status", torch.int32, 1)) & Status.DRAFT_CACHE_MISSING


@pytest.mark.parametrize("grid", [None, 32], ids=["full_grid", "small_grid_32"])
def test_sm103_per_row_fp8_draft_layers_with_bf16_head_match_reference(library, weights, grid):
    if torch.cuda.get_device_capability(DEVICE) != (10, 3) or library.size(KernelLibrary.DRAFT_FORMAT) != 0:
        pytest.skip("SM103 per-row FP8 draft path only")
    harness = StepHarness(library, weights.with_sm103_fp8_layers(), is_fp8=False)
    if grid is not None:
        harness.grid = grid
    stages = DraftStages(harness).run(T=Q4.TMAX, n_valid=5, last_position=300, bonus=77, temperature=0.0, seed=5)
    failed_stages = {name: error for name, error in stages["errors"].items() if not error < DraftStages.TOLERANCE}
    assert failed_stages == {}, failed_stages
    final_rows = harness.view("hfin", torch.bfloat16, Q4.TMAX, Q4.HID)[1:].float()
    expected = (final_rows @ weights.lm_head.float().T).to(torch.bfloat16)
    logits = harness.view("dlogits", torch.bfloat16, Q4.DF_NSTEP, Q4.VOCAB)
    assert DraftStages.relative_error(logits, expected) < HEAD_TOLERANCE
