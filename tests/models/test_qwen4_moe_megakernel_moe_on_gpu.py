import ctypes
import inspect
import shutil
import subprocess
from copy import copy as shallow_copy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from vllm.platforms import current_platform

from pear.models.qwen4_moe.deploy.blackwell.nvfp4.moe_pack import MoePack
from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.step import Q4, Phase
from pear.models.qwen4_moe.deploy.deploy_kernels import Qwen4MoeDeployKernels
from repository import REPO

# the megakernel's own tests run on the GPUs its builds target, with the builds of this process's GPU
CAPABILITY = current_platform.get_device_capability()
DEVICE_NAME = current_platform.get_device_name() if CAPABILITY is not None else ""
BACKENDS = [backend for backend in Qwen4MoeDeployKernels.GPU_BACKENDS if backend.supports_gpu(CAPABILITY, DEVICE_NAME)]
pytestmark = pytest.mark.skipif(
    not BACKENDS or shutil.which("nvcc") is None, reason="the Qwen4 MoE megakernel's builds and nvcc"
)

# the sources the megakernel's generations share: the harness includes them beside a generation's own MoE block
COMMON_CSRC = REPO / "pear/models/qwen4_moe/deploy/common/csrc"
TOPK = 8  # the experts a token routes to (dims.cuh TOPK)
# the block's output against the exact W4A4 reference: the two differ by the fp32 accumulation order only, which moves
# an activation onto the other side of an NVFP4 rounding boundary now and then
REL_TOLERANCE = 5e-3
BF16_EXACT_SHARE = 0.98  # shared-expert outputs bit-equal to the reference's bf16 chain (the rest: one rounding)
LAYER_SEEDS = (0, 1)  # of the tests' two random layers
INPUT_STD = 0.5  # of the tests' random inputs
SMALL_GRID = 16  # a grid that exercises ring wrap and repeated jobs within each CTA
INPUT_SCALE_SEED = 11  # of the per-expert input scales test's input
ODD_EXPERT_SCALE = 1.5  # the odd experts' activation scale over the even experts' in that test
TIE_SEED = 5  # of the router ties test's input
FAVOURITE_EXPERTS = (3, 40, 77, 101, 150, 199, 230)  # seven clear winners: the eighth place is a tie of the others
# each router weight of a favourite: over a positive input its logit clears the tie at 0 by so little that the tied
# expert keeps a share of the softmax
FAVOURITE_WEIGHT = 2**-11
# the routed outputs of the tie's lowest and highest expert ids differ by at least this (relative): the experts' own
# weights tell the two apart far past REL_TOLERANCE
TIE_DISTANCE = 10 * REL_TOLERANCE
NON_FINITE_SEED = 13  # of the non-finite input test's input
NAN_POSITION = (2, 100)  # that input's NaN entry: its row and column
INF_POSITION = (5, 7)  # that input's Inf entry
CONSECUTIVE_SEED = 8  # of the consecutive layers test's input, the same for either grid and layer order


class Harness:
    """The MoE phases inside runtime.cuh's step kernel, built as a shared library with C entry points."""

    SOURCE = r"""
#include "moe.cuh"
using namespace q4;

struct MoeDispatch {
  __device__ __forceinline__ static void run(uint16_t id, const StepArgs& a, int layer, int arg, PhaseSmem& ps) {
    Q4_MOE_PHASE(id, a, layer, arg, ps);
  }
};

constexpr int SLOTS = 8;
static LayerTable h_layers[SLOTS];
static StepArgs* d_args = nullptr;
static StepIn* d_in = nullptr;
static LayerTable* d_layers = nullptr;
static PhaseDesc* d_phases = nullptr;
static int phase_capacity = 0;

extern "C" int set_layer(int slot, const void* const* p, int up_first) {
  MoeW& m = h_layers[slot].moe;
  m.router = static_cast<const bf16*>(p[0]);
  m.sg = static_cast<const bf16*>(p[1]);
  m.se_gate_up = static_cast<const bf16*>(p[2]);
  m.se_down = static_cast<const bf16*>(p[3]);
  m.w13_weight = static_cast<const uint8_t*>(p[4]);
  m.w13_scale = static_cast<const uint8_t*>(p[5]);
  m.w2_weight = static_cast<const uint8_t*>(p[6]);
  m.w2_scale = static_cast<const uint8_t*>(p[7]);
  m.w13_scale_2 = static_cast<const float*>(p[8]);
  m.w2_scale_2 = static_cast<const float*>(p[9]);
  m.a13_scale = static_cast<const float*>(p[10]);
  m.a2_scale = static_cast<const float*>(p[11]);
  m.packed_experts = static_cast<const uint8_t*>(p[12]);
  m.scales2_sm103 = static_cast<const float*>(p[13]);
  m.w13_up_first = up_first;
  return 0;
}

extern "C" int max_grid() {
  int dev = 0, sms = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaFuncSetAttribute(q4_step_kernel<MoeDispatch>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_TOTAL);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q4_step_kernel<MoeDispatch>, NTHREADS, SMEM_TOTAL);
  return sms * per_sm;
}

extern "C" size_t scratch_bytes() { return q4_moe::SCRATCH_BYTES; }

extern "C" void scratch_offsets(long long* o) {
  o[0] = offsetof(q4_moe::Scratch, logit);
  o[1] = offsetof(q4_moe::Scratch, y32);
  o[2] = offsetof(q4_moe::Scratch, shared32);
  o[3] = offsetof(q4_moe::Scratch, whole);
}

extern "C" int run(int T, int grid, int nphase, const uint16_t* phases, void* u_moe, void* b_moe, void* scratch) {
  if (d_args == nullptr) {
    cudaMalloc(&d_args, sizeof(StepArgs));
    cudaMalloc(&d_in, sizeof(StepIn));
    cudaMalloc(&d_layers, sizeof(h_layers));
  }
  if (nphase > phase_capacity) {
    cudaFree(d_phases);
    cudaMalloc(&d_phases, nphase * sizeof(PhaseDesc));
    phase_capacity = nphase;
  }
  static StepIn in;
  static StepArgs args;
  in = StepIn{};
  in.T = T;
  in.L = T;
  args = StepArgs{};
  args.in = d_in;
  args.nphase = nphase;
  args.phases = d_phases;
  args.layers = d_layers;
  args.act.u_moe = static_cast<bf16*>(u_moe);
  args.act.B_moe = static_cast<bf16*>(b_moe);
  args.scratch[SCR_MOE] = scratch;
  cudaMemcpy(d_in, &in, sizeof(in), cudaMemcpyHostToDevice);
  cudaMemcpy(d_layers, h_layers, sizeof(h_layers), cudaMemcpyHostToDevice);
  cudaMemcpy(d_phases, phases, nphase * sizeof(PhaseDesc), cudaMemcpyHostToDevice);
  cudaMemcpy(d_args, &args, sizeof(args), cudaMemcpyHostToDevice);
  cudaFuncSetAttribute(q4_step_kernel<MoeDispatch>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_TOTAL);
  void* params[] = {&d_args};
  cudaError_t err = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(q4_step_kernel<MoeDispatch>), dim3(grid),
                                                dim3(NTHREADS), params, SMEM_TOTAL, 0);
  cudaError_t sync = cudaDeviceSynchronize();
  if (err != cudaSuccess) return static_cast<int>(err);
  if (sync != cudaSuccess) return static_cast<int>(sync);
  SyncState st;
  cudaMemcpyFromSymbol(&st, g_q4_sync, sizeof(st));
  if (st.error != 0u) {
    st.error = 0u;
    cudaMemcpyToSymbol(g_q4_sync, &st, sizeof(st));
    return -1;
  }
  return 0;
}

extern "C" int reset_sync() {
  const SyncState initial{};
  return static_cast<int>(cudaMemcpyToSymbol(g_q4_sync, &initial, sizeof(initial)));
}
extern "C" int observe_partials(void* args, void* scratch, int grid, int* count, float* terms);
extern "C" int observe_last(void* scratch, int grid, int* count, float* terms) {
  return observe_partials(d_args, scratch, grid, count, terms);
}
"""
    # a second translation unit that replays the experts phase of the last launch, on the same inputs and tile ranges,
    # with its routed reductions intercepted: every partial an accumulator received
    OBSERVER = r"""
#define q4 observed_rt
#define q4_moe observed_moe
#include "runtime.cuh"

struct PartialLog {
  const float* routed;
  int* count;
  float* terms;
};
__device__ PartialLog log_partials;
constexpr int MAX_TERMS = q4::TOPK * q4::MOE_NCHUNK;

__device__ void record_component(int i, float value) {
  if (value == 0.f) return;
  const int slot = atomicAdd(log_partials.count + i, 1);
  if (slot < MAX_TERMS) log_partials.terms[slot * q4::HID * q4::TMAX + i] = value;
}

__device__ void observed_add(float* address, float value) {
  const int offset = address - log_partials.routed;
  record_component((offset % q4::HID) * q4::TMAX + offset / q4::HID, value);
}

__device__ void observed_add(float4* address, float4 value) {
  const int i = reinterpret_cast<float*>(address) - log_partials.routed;
  record_component(i, value.x);
  record_component(i + 1, value.y);
  record_component(i + 2, value.z);
  record_component(i + 3, value.w);
}

__device__ unsigned observed_add(unsigned* address, unsigned value) {
  return atomicAdd(address, value);
}

#define atomicAdd observed_add
#include "moe.cuh"
#undef atomicAdd

__global__ void observe_experts(const q4::StepArgs* args) {
  q4::PhaseSmem ps{q4::g_q4_smem + q4::PHASE_BEGIN};
  q4_moe::phase_experts(*args, 0, ps);
}

extern "C" int max_terms() { return MAX_TERMS; }

extern "C" int observe_partials(void* args, void* scratch, int grid, int* count, float* terms) {
  auto* s = static_cast<q4_moe::Scratch*>(scratch);
  const PartialLog log{s->y32, count, terms};
  cudaError_t rc = cudaMemcpyToSymbol(log_partials, &log, sizeof(log));
  if (rc == cudaSuccess) rc = cudaMemset(&s->work, 0, sizeof(s->work));
#if Q4_ARCH_SM103
  if (rc == cudaSuccess) rc = cudaMemset(&s->alternate_ready, 0, sizeof(s->alternate_ready));
#endif
  if (rc == cudaSuccess)
    rc = cudaFuncSetAttribute(observe_experts, cudaFuncAttributeMaxDynamicSharedMemorySize, q4::SMEM_TOTAL);
  void* params[] = {&args};
  if (rc == cudaSuccess)
    rc = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(observe_experts), dim3(grid),
                                     dim3(q4::NTHREADS), params, q4::SMEM_TOTAL, 0);
  return static_cast<int>(rc == cudaSuccess ? cudaDeviceSynchronize() : rc);
}
"""

    @classmethod
    def build(cls, directory: Path, extension: type[Qwen4MegakernelExtension]) -> Path:
        """The harness compiled with a megakernel build's flags for this process's GPU, as a library in directory."""
        major, minor = torch.cuda.get_device_capability()
        source, observer, library = directory / "harness.cu", directory / "observer.cu", directory / "harness.so"
        source.write_text(cls.SOURCE)
        observer.write_text(cls.OBSERVER)
        # moe.cuh: the MoE block of the build's generation, in the csrc/ beside the build's module
        generation_csrc = Path(inspect.getfile(extension)).resolve().parent / "csrc"
        command = ["nvcc", "-shared", "-std=c++17", "-Xcompiler", "-fPIC", *extension.CUDA_FLAGS]
        command += ["-gencode", f"arch=compute_{major}{minor}a,code=sm_{major}{minor}a"]
        command += [f"-I{generation_csrc}", f"-I{COMMON_CSRC}"]
        subprocess.run([*command, str(observer), str(source), "-o", str(library)], check=True)

        return library


class Nvfp4:
    """NVFP4's e2m1 values and vLLM's quantisation recipes, in torch."""

    E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # the magnitudes of the eight e2m1 codes
    MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # between neighbouring magnitudes: the rounding boundaries
    E4M3_MAX = 448.0  # the largest e4m3 block scale
    BLOCK = Q4.NVFP4_BLOCK  # values per block scale

    @classmethod
    def quantize_weight(cls, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(uint8 codes [E, R, K / 2], uint8 e4m3 scales [E, R, K / 16], fp32 global scales [E]) of fp32 w [E, R, K]."""
        experts, rows, k = w.shape
        scale_2 = w.abs().amax(dim=(1, 2)) / (6 * cls.E4M3_MAX)
        blocks = w.reshape(experts, rows, k // cls.BLOCK, cls.BLOCK)
        sf = (blocks.abs().amax(-1) / 6 / scale_2[:, None, None]).clamp(max=cls.E4M3_MAX).to(torch.float8_e4m3fn)
        block_scale = sf.float() * scale_2[:, None, None]
        block_scale = torch.where(block_scale == 0, torch.ones_like(block_scale), block_scale)
        codes, _ = cls.round_e2m1(blocks / block_scale[..., None])
        codes = codes.reshape(experts, rows, k // 2, 2)

        return codes[..., 0] | (codes[..., 1] << 4), sf.view(torch.uint8), scale_2

    @classmethod
    def quantize_activation(cls, x: torch.Tensor, input_scale: float) -> torch.Tensor:
        """x dequantised after vLLM's NVFP4 quantisation (cvt_warp_fp16_to_fp4) with a static input scale."""
        blocks = x.float().reshape(-1, cls.BLOCK)
        one = torch.ones((), device=x.device)
        gscale = one / torch.tensor(input_scale, device=x.device)
        amax = blocks.abs().amax(-1, keepdim=True)
        stored_scale = (gscale * (amax * (one / 6))).clamp(max=cls.E4M3_MAX).to(torch.float8_e4m3fn).float()
        out_scale = torch.where(
            stored_scale != 0, one / (stored_scale * (one / gscale)), torch.zeros_like(stored_scale)
        )
        _, value = cls.round_e2m1(blocks * out_scale)

        return (value * stored_scale * torch.tensor(input_scale, device=x.device)).reshape(x.shape)

    @classmethod
    def dequantize(cls, codes: torch.Tensor, scales: torch.Tensor, scale_2: torch.Tensor) -> torch.Tensor:
        """fp32 [R, K] of one matrix: e2m1 x e4m3 block scale x global scale."""
        rows = codes.shape[0]
        lut = torch.tensor(cls.E2M1, device=codes.device)
        nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).reshape(rows, -1).long()
        val = lut[nib & 7] * torch.where((nib & 8) != 0, -1.0, 1.0)
        sf = scales.view(torch.float8_e4m3fn).float()

        return (val.reshape(rows, -1, cls.BLOCK) * sf[..., None]).reshape(rows, -1) * scale_2

    @staticmethod
    def swizzle_blockscale(scale: torch.Tensor) -> torch.Tensor:
        """vLLM's swizzle_blockscale of uint8 [E, M, K / 16] (M a multiple of 128): [E, M / 128, K / 64, 32, 4, 4]."""
        experts, m, k = scale.shape
        swizzled_scale = scale.reshape(experts, m // 128, 4, 32, k // 4, 4).permute(0, 1, 4, 3, 2, 5)

        return swizzled_scale.contiguous().reshape(experts, m, k)

    @classmethod
    def round_e2m1(cls, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(4-bit codes, values) of x rounded to e2m1: nearest, ties to the even code, saturating at 6."""
        mids = torch.tensor(cls.MIDPOINTS, device=x.device)
        mag = x.abs()
        code = torch.bucketize(mag, mids)  # the midpoints below the magnitude
        is_odd_tie = (mids[code.clamp(max=len(cls.MIDPOINTS) - 1)] == mag) & (code % 2 == 1)
        code = code + is_odd_tie.long()
        value = torch.tensor(cls.E2M1, device=x.device)[code] * torch.where(x < 0, -1.0, 1.0)

        return (code | ((x < 0).long() << 3)).to(torch.uint8), value


class LayerWeights:
    """One MoE layer: the dense bf16 weights, the experts as stored, vLLM's in-place layout and the SM103 arena."""

    def __init__(
        self, dense_weights: dict, weight: dict, weight_scale: dict, weight_scale_2: dict, input_scale: dict
    ) -> None:
        self.router = dense_weights["router"]  # bf16 [256, 2048]
        self.sg = dense_weights["sg"]  # bf16 [2048]
        # bf16 [1024, 2048]: the shared expert's gate rows, then its up rows
        self.se_gate_up = torch.cat([dense_weights["se_gate"], dense_weights["se_up"]]).contiguous()
        self.se_down = dense_weights["se_down"]  # bf16 [2048, 512]
        self.weight, self.weight_scale, self.weight_scale_2 = weight, weight_scale, weight_scale_2
        # vLLM's FlashInfer NVFP4 backends: one activation scale per matrix for every expert, the max
        self.a13 = torch.maximum(input_scale["gate_proj"], input_scale["up_proj"]).max().expand(Q4.NEXP).contiguous()
        self.a2 = input_scale["down_proj"].max().expand(Q4.NEXP).contiguous()
        self.w13_scale_2 = weight_scale_2["gate_proj"].contiguous()
        self.w2_scale_2 = weight_scale_2["down_proj"].contiguous()
        self.cache = {}

    def vllm_tensors(self, w13_up_first: int) -> dict:
        """vLLM's post-loading NVFP4 tensors (SM120/SM121): w13 [up | gate] or [gate | up], swizzled block scales."""
        if ("vllm", w13_up_first) not in self.cache:
            order = ("up_proj", "gate_proj") if w13_up_first else ("gate_proj", "up_proj")
            w13 = torch.cat([self.weight[name] for name in order], dim=1).contiguous()
            w13_scale = Nvfp4.swizzle_blockscale(torch.cat([self.weight_scale[name] for name in order], dim=1))
            w2_scale = Nvfp4.swizzle_blockscale(self.weight_scale["down_proj"])
            self.cache.clear()
            self.cache[("vllm", w13_up_first)] = {"w13": w13, "w13_scale": w13_scale, "w2_scale": w2_scale}

        return self.cache[("vllm", w13_up_first)]

    def arena(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The SM103 tile arena and its global-scale table (moe_pack.py)."""
        if "arena" not in self.cache:
            self.cache["arena"] = (
                MoePack.arena(self.weight, self.weight_scale),
                MoePack.global_scales(self.weight_scale_2),
            )

        return self.cache["arena"]

    def clone(self) -> "LayerWeights":
        """A copy of the layer in memory of its own: the same values at other addresses."""
        copy = LayerWeights.__new__(LayerWeights)
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(copy, name, value.clone())
            elif isinstance(value, dict) and name != "cache":
                setattr(copy, name, {k: v.clone() for k, v in value.items()})
            else:
                setattr(copy, name, value)
        copy.cache = {}

        return copy


class Layers:
    """Random MoE layers with the model's shapes and its NVFP4 numerics."""

    WEIGHT_STD = 0.02  # of the random dense and expert weights
    EXPERT_BATCH = 32  # random experts quantised at a time
    INPUT_SCALE_13 = 0.0017  # the random layer's static activation scales, of the order of a calibrated checkpoint's
    INPUT_SCALE_2 = 0.002

    @classmethod
    def random(cls, seed: int) -> LayerWeights:
        """A random layer: normal weights quantised to NVFP4 with a global scale per expert matrix."""
        generator = torch.Generator("cuda").manual_seed(seed)

        def normal(*shape):
            return torch.randn(*shape, generator=generator, device="cuda") * cls.WEIGHT_STD

        dense_weights = {
            "router": normal(Q4.NEXP, Q4.HID),
            "sg": normal(Q4.HID),
            "se_gate": normal(Q4.MOE_INTER, Q4.HID),
            "se_up": normal(Q4.MOE_INTER, Q4.HID),
            "se_down": normal(Q4.HID, Q4.MOE_INTER),
        }
        dense_weights = {name: value.bfloat16().contiguous() for name, value in dense_weights.items()}

        weight, weight_scale, weight_scale_2, input_scale = {}, {}, {}, {}
        # gate and up share an expert's global scale, as a checkpoint's do (vLLM keeps one w13 scale per expert)
        for names, rows, cols in (
            (("gate_proj", "up_proj"), 2 * Q4.MOE_INTER, Q4.HID),
            (("down_proj",), Q4.HID, Q4.MOE_INTER),
        ):
            parts = [
                Nvfp4.quantize_weight(normal(cls.EXPERT_BATCH, rows, cols)) for _ in range(Q4.NEXP // cls.EXPERT_BATCH)
            ]
            codes, scales, scale_2 = (torch.cat(p) for p in zip(*parts))
            for i, name in enumerate(names):
                part = slice(i * rows // len(names), (i + 1) * rows // len(names))
                weight[name], weight_scale[name] = codes[:, part].contiguous(), scales[:, part].contiguous()
                weight_scale_2[name] = scale_2
                scale = cls.INPUT_SCALE_2 if name == "down_proj" else cls.INPUT_SCALE_13
                input_scale[name] = torch.full((Q4.NEXP,), scale, device="cuda")

        return LayerWeights(dense_weights, weight, weight_scale, weight_scale_2, input_scale)


class Reference:
    """vLLM's MoE block on exactly dequantised NVFP4 weights: bf16 routing, W4A4 routed experts, bf16 shared expert."""

    @staticmethod
    def logits(x: torch.Tensor, layer: LayerWeights) -> torch.Tensor:
        """The router's bf16 logits (fp64 dot products rounded once), as fp32."""
        return (x.double() @ layer.router.double().t()).bfloat16().float()

    @staticmethod
    def routing(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-8 ids (ties to the lowest id) and their renormalised softmax weights."""
        ids = torch.argsort(-logits, dim=-1, stable=True)[:, :TOPK]

        return ids, torch.softmax(torch.gather(logits, 1, ids), dim=-1)

    @staticmethod
    def routed_experts(
        x: torch.Tensor, layer: LayerWeights, ids: torch.Tensor, weights: torch.Tensor, a13: torch.Tensor
    ) -> torch.Tensor:
        """The routed experts' fp32 sum: x and the SwiGLU output quantised to NVFP4 (per-expert input scales a13)."""
        out = torch.zeros(x.shape[0], Q4.HID, device=x.device)
        a2 = float(layer.a2[0])
        for e in sorted(set(ids.flatten().tolist())):
            toks = (ids == e).any(dim=-1).nonzero().flatten()
            wg, wu, wd = (
                Nvfp4.dequantize(layer.weight[name][e], layer.weight_scale[name][e], layer.weight_scale_2[name][e])
                for name in MoePack.PROJECTIONS
            )
            xq = Nvfp4.quantize_activation(x[toks].float(), float(a13[e]))
            h = F.silu(xq @ wg.t()) * (xq @ wu.t())
            hq = Nvfp4.quantize_activation(h, a2)
            weight = (weights * (ids == e)).sum(dim=-1)[toks]
            out[toks] += weight[:, None] * (hq @ wd.t())

        return out

    @staticmethod
    def shared_expert(x: torch.Tensor, layer: LayerWeights) -> torch.Tensor:
        """The gated shared expert in vLLM's bf16 chain, as fp32."""
        xd = x.double()
        gate_output = (xd @ layer.se_gate_up[: Q4.MOE_INTER].double().t()).bfloat16().float()
        up_output = (xd @ layer.se_gate_up[Q4.MOE_INTER :].double().t()).bfloat16().float()
        activation = (F.silu(gate_output).bfloat16().float() * up_output).bfloat16()
        down_output = (activation.double() @ layer.se_down.double().t()).bfloat16().float()
        sg = torch.sigmoid((xd @ layer.sg.double()).bfloat16().float()).bfloat16().float()

        return (sg[:, None] * down_output).bfloat16().float()

    @staticmethod
    def output(routed_sum: torch.Tensor, shared_output: torch.Tensor) -> torch.Tensor:
        """vLLM's block output: the routed and the shared outputs are bf16 each, added in bf16."""
        return (routed_sum.bfloat16().float() + shared_output).bfloat16()


class MoeKernel:
    """A built harness: binds layers to slots, runs phase lists and reads the MoE scratch."""

    POINTERS = 14  # set_layer's pointer array
    OFFSETS = ("logit", "y32", "shared32", "whole")  # scratch_offsets' fields
    WHOLE_COUNTERS = 4  # the words of Scratch::whole: router, experts[2], finished
    SCRATCH_POISON = 0xFF  # NaN in floating scratch and an invalid integer counter

    def __init__(self, library: Path, is_sm103: bool) -> None:
        self.lib = ctypes.CDLL(str(library))
        self.lib.set_layer.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self.lib.run.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
        self.lib.scratch_bytes.restype = ctypes.c_size_t
        self.lib.scratch_offsets.argtypes = [ctypes.c_void_p]
        self.lib.observe_last.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        offsets = (ctypes.c_longlong * len(self.OFFSETS))()
        self.lib.scratch_offsets(offsets)
        self.offset = dict(zip(self.OFFSETS, offsets))
        self.max_grid = self.lib.max_grid()
        self.is_sm103 = is_sm103  # the build's code path: the experts from the arena, y32 by token
        self.scratch = torch.zeros(self.lib.scratch_bytes(), dtype=torch.uint8, device="cuda")
        self.x = torch.zeros(Q4.TMAX, Q4.HID, dtype=torch.bfloat16, device="cuda")
        self.out = torch.zeros_like(self.x)
        self.bound_tensors = {}  # slot -> the tensors its pointers name

    def bind(self, slot: int, layer: LayerWeights, w13_up_first: int = 1, a13: torch.Tensor | None = None) -> None:
        """Points layer slot `slot` at the layer's tensors (vLLM's in place on SM120/SM121, the arena on SM103)."""
        a13 = layer.a13 if a13 is None else a13
        if self.is_sm103:
            packed_experts, scales2 = layer.arena()
            w13 = w13_scale = w2_scale = None
        else:
            packed_experts = scales2 = None
            tensors = layer.vllm_tensors(w13_up_first)
            w13, w13_scale, w2_scale = tensors["w13"], tensors["w13_scale"], tensors["w2_scale"]
        w2 = layer.weight["down_proj"]

        bound_tensors = [layer.router, layer.sg, layer.se_gate_up, layer.se_down, w13, w13_scale, w2, w2_scale]
        bound_tensors += [layer.w13_scale_2, layer.w2_scale_2, a13, layer.a2, packed_experts, scales2]
        pointers = (ctypes.c_void_p * self.POINTERS)(*[t.data_ptr() if t is not None else None for t in bound_tensors])
        self.lib.set_layer(slot, pointers, w13_up_first)
        self.bound_tensors[slot] = bound_tensors

    def run(self, x: torch.Tensor, grid: int | None = None) -> torch.Tensor:
        """The block's output [T, 2048] bf16 for x [T, 2048] through the layer of slot 0."""
        T = x.shape[0]
        self.x.zero_()
        self.x[:T].copy_(x)
        self.out.zero_()
        self.launch(T, [(Phase.MOE_ROUTER, 0), (Phase.MOE_EXPERTS, 0), (Phase.MOE_ROUND, 0)], grid)

        return self.out[:T].clone()

    def launch(self, T: int, phases: list, grid: int | None = None, is_whole_block: bool = False) -> None:
        """Runs the phase list [(id, slot)] in one cooperative launch, a router phase as the whole block if asked."""
        descriptor_words = [
            word
            for phase_id, slot in phases
            for word in (int(phase_id), slot, 0, int(is_whole_block and phase_id == Phase.MOE_ROUTER))
        ]
        descriptors = (ctypes.c_uint16 * len(descriptor_words))(*descriptor_words)
        self.scratch.fill_(self.SCRATCH_POISON)
        if is_whole_block:
            self.view("whole", torch.int32, self.WHOLE_COUNTERS).zero_()
        torch.cuda.synchronize()

        error = self.lib.run(
            T,
            grid or self.max_grid,
            len(phases),
            descriptors,
            self.x.data_ptr(),
            self.out.data_ptr(),
            self.scratch.data_ptr(),
        )
        assert error == 0, f"the launch failed: {error} (-1: a hand-off timed out)"

    def pieces(self, T: int) -> dict:
        """The last run's logits [T, 256], and its routed (y32) and shared outputs [T, 2048]."""
        HID, NEXP, TMAX = Q4.HID, Q4.NEXP, Q4.TMAX
        routed_sum = self.view("y32", torch.float32, HID * TMAX)
        routed_sum = routed_sum.view(TMAX, HID) if self.is_sm103 else routed_sum.view(HID, TMAX).t()

        return {
            "logits": self.view("logit", torch.float32, TMAX * NEXP).view(TMAX, NEXP)[:T].clone(),
            "routed": routed_sum[:T].clone(),
            "shared": self.view("shared32", torch.float32, HID * TMAX).view(HID, TMAX).t()[:T].clone(),
        }

    def view(self, name: str, dtype: torch.dtype, count: int) -> torch.Tensor:
        """`count` elements of the scratch field `name`."""
        start = self.offset[name]

        return self.scratch[start : start + count * torch.empty(0, dtype=dtype).element_size()].view(dtype)


class Checks:
    """The comparisons of a kernel run against the reference, as assertions with readable messages."""

    NORM_FLOOR = 1e-30  # under the norm a relative error divides by: an all-zero expected tensor

    @classmethod
    def block(cls, kernel: MoeKernel, layer: LayerWeights, x: torch.Tensor, a13: torch.Tensor | None = None) -> None:
        """Checks the logits, the routed sum of their routing, the shared output and the output of the kernel's last
        run on x."""
        T = x.shape[0]
        pieces = kernel.pieces(T)
        out = kernel.out[:T]

        ref_logits = Reference.logits(x, layer)
        assert (pieces["logits"] == pieces["logits"].bfloat16().float()).all(), "router logits are not bf16-rounded"
        logit_ulp = (cls.bf16_rank(pieces["logits"]) - cls.bf16_rank(ref_logits)).abs().max().item()
        assert logit_ulp <= 1, f"router logits {logit_ulp} bf16 ulp from the fp64 reference"
        # the routing of the kernel's own logits, which its routed sum is checked against below: other experts or
        # other weights move that sum past the tolerance
        ids, weights = Reference.routing(pieces["logits"])
        ref_ids, _ = Reference.routing(ref_logits)

        a13 = layer.a13 if a13 is None else a13
        routed_sum = Reference.routed_experts(x, layer, ids, weights, a13)
        shared_output = Reference.shared_expert(x, layer)
        expected = Reference.output(routed_sum, shared_output)
        errors = {
            "routed": cls.relative_error(pieces["routed"], routed_sum),
            "shared": cls.relative_error(pieces["shared"], shared_output),
            "out": cls.relative_error(out, expected),
            "shared_exact": float((pieces["shared"] == shared_output).float().mean()),
            "logit_ulp": logit_ulp,
            "ids_vs_fp64_logits": int((ids != ref_ids).any(dim=-1).sum()),
        }
        assert errors["routed"] < REL_TOLERANCE, errors
        assert errors["out"] < REL_TOLERANCE, errors
        assert errors["shared_exact"] >= BF16_EXACT_SHARE, errors
        assert torch.isfinite(out.float()).all(), "non-finite output on finite input"

    @staticmethod
    def bf16_rank(values: torch.Tensor) -> torch.Tensor:
        """Monotone integer rank of bf16-rounded values, where consecutive bf16 numbers differ by 1 (and -0 == +0)."""
        bits = values.bfloat16().view(torch.uint16).to(torch.int32)
        return torch.where((bits & 0x8000) != 0, 0x8000 - bits, bits)

    @classmethod
    def relative_error(cls, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """Relative Frobenius error."""
        return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(cls.NORM_FLOOR))


class Reproducibility:
    """Two launches of one block on the same weights, activations, poisoned scratch and hand-off state, compared."""

    SINGLE_CTA = 1  # guarantees that two CTAs cannot contribute to the same accumulator
    SINGLE_EXPERT = 1  # effective top-1 once one expert's logit dwarfs the others'
    WINNER_LOGIT = 256.0  # exp(-256) rounds to zero for every other selected expert
    ROUNDINGS_PER_PAIR = 2  # each launch adds the same partials in its own order
    HALF = 0.5  # unit roundoff is half a spacing at one, as is the maximum rounding error in a binade

    @staticmethod
    def launch(kernel: MoeKernel, x: torch.Tensor, grid: int | None, active_experts: int) -> tuple[torch.Tensor, dict]:
        """One launch from the initial hand-off state: its output and pieces, active_experts nonzero weights a token."""
        assert kernel.lib.reset_sync() == 0
        output = kernel.run(x, grid=grid)
        pieces = kernel.pieces(x.shape[0])
        _, weights = Reference.routing(pieces["logits"])
        assert (weights.count_nonzero(dim=1) == active_experts).all()

        return output, pieces

    @classmethod
    def assert_routed_bound(cls, kernel: MoeKernel, first_routed: torch.Tensor, second_routed: torch.Tensor) -> None:
        """Checks both launches' routed sums against the FP32 summation error for their actual nonzero terms."""
        capacity = kernel.lib.max_terms()
        counts = torch.zeros((Q4.HID, Q4.TMAX), dtype=torch.int32, device="cuda")
        partials = torch.zeros((capacity, Q4.HID, Q4.TMAX), dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        error = kernel.lib.observe_last(
            kernel.scratch.data_ptr(), kernel.max_grid, counts.data_ptr(), partials.data_ptr()
        )
        assert error == 0
        assert counts.max() <= capacity and counts.max() > 0

        terms = partials.cpu().double()
        assert torch.equal(terms.count_nonzero(dim=0), counts.cpu())
        additions = (counts.cpu().double().t() - 1).clamp_min(0)
        unit_roundoff = cls.HALF * torch.finfo(torch.float32).eps
        scaled_additions = additions * unit_roundoff
        gamma = scaled_additions / (1 - scaled_additions)
        magnitude = terms.abs().sum(dim=0).t()
        reference = terms.sum(dim=0).t()
        allowance = gamma * magnitude

        first_sums, second_sums = (value.cpu().double() for value in (first_routed, second_routed))
        assert ((first_sums - reference).abs() <= allowance).all()
        assert ((second_sums - reference).abs() <= allowance).all()
        assert ((first_sums - second_sums).abs() <= cls.ROUNDINGS_PER_PAIR * allowance).all()

    @staticmethod
    def unequal_words(first: torch.Tensor, second: torch.Tensor, word_type: torch.dtype) -> int:
        """The count of unequal words of two finite tensors."""
        assert torch.isfinite(first).all() and torch.isfinite(second).all()
        first_words, second_words = (tensor.contiguous().view(word_type).long() for tensor in (first, second))

        return int((first_words != second_words).sum())

    @staticmethod
    def bf16_spacing(value: torch.Tensor) -> torch.Tensor:
        """Distance from a BF16 magnitude to its next larger representable value."""
        magnitude = value.abs()

        return torch.nextafter(magnitude, torch.full_like(magnitude, torch.inf)).float() - magnitude.float()


@pytest.fixture(scope="module")
def kernel(tmp_path_factory) -> MoeKernel:
    extension = BACKENDS[0].extension

    return MoeKernel(Harness.build(tmp_path_factory.mktemp("harness"), extension), extension.IS_SM103)


@pytest.fixture(scope="module")
def layer() -> LayerWeights:
    return Layers.random(LAYER_SEEDS[0])


@pytest.fixture(scope="module")
def second_layer() -> LayerWeights:
    return Layers.random(LAYER_SEEDS[1])


@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("grid", ["all", 48, 5])
def test_the_block_matches_the_w4a4_reference(kernel, layer, T, grid):
    grid = kernel.max_grid if grid == "all" else min(grid, kernel.max_grid)
    kernel.bind(0, layer, w13_up_first=T % 2)  # both of vLLM's w13 orders (SM120/SM121; the SM103 arena has one)
    generator = torch.Generator("cuda").manual_seed(T)
    x = torch.randn(T, Q4.HID, generator=generator, device="cuda").bfloat16() * INPUT_STD

    kernel.run(x, grid=grid)

    Checks.block(kernel, layer, x)


@pytest.mark.parametrize("T", [2, 8])
def test_a_second_layer_matches_the_w4a4_reference(kernel, second_layer, T):
    kernel.bind(0, second_layer, w13_up_first=T % 4 // 2)
    generator = torch.Generator("cuda").manual_seed(T + 1)
    x = torch.randn(T, Q4.HID, generator=generator, device="cuda").bfloat16() * INPUT_STD

    kernel.run(x)

    Checks.block(kernel, second_layer, x)


def test_per_expert_input_scales_requantise_the_activation(kernel, layer):
    a13 = layer.a13 * torch.where(torch.arange(Q4.NEXP, device="cuda") % 2 == 0, 1.0, ODD_EXPERT_SCALE)
    kernel.bind(0, layer, a13=a13.contiguous())
    generator = torch.Generator("cuda").manual_seed(INPUT_SCALE_SEED)
    x = torch.randn(Q4.TMAX, Q4.HID, generator=generator, device="cuda").bfloat16() * INPUT_STD

    kernel.run(x)

    ids, _ = Reference.routing(kernel.pieces(Q4.TMAX)["logits"])
    assert (a13[ids] != a13[0]).any(), "the test must route to an expert with its own activation scale"
    Checks.block(kernel, layer, x, a13=a13)


def test_the_router_s_ties_go_to_the_lowest_expert_id(kernel, layer):
    tied_layer = layer.clone()
    favourite_experts = torch.tensor(FAVOURITE_EXPERTS, device="cuda")
    tied_layer.router = torch.zeros_like(layer.router)
    tied_layer.router[favourite_experts] = FAVOURITE_WEIGHT
    kernel.bind(0, tied_layer)
    generator = torch.Generator("cuda").manual_seed(TIE_SEED)
    x = torch.randn(Q4.TMAX, Q4.HID, generator=generator, device="cuda").bfloat16().abs()

    kernel.run(x)

    logits = kernel.pieces(Q4.TMAX)["logits"]
    assert ((logits == 0).sum(dim=-1) == Q4.NEXP - len(FAVOURITE_EXPERTS)).all(), "the other experts' logits tie at 0"
    ids, weights = Reference.routing(logits)
    assert torch.equal(ids[:, : TOPK - 1].sort(dim=-1).values, favourite_experts.expand(Q4.TMAX, -1)), ids
    assert (ids[:, TOPK - 1] == 0).all(), "the reference gives the eighth place to the tie's lowest expert id"
    highest_ids = ids.clone()
    highest_ids[:, TOPK - 1] = Q4.NEXP - 1  # the tie's highest expert id in the eighth place
    lowest_routed_sum, highest_routed_sum = (
        Reference.routed_experts(x, tied_layer, tied_ids, weights, tied_layer.a13) for tied_ids in (ids, highest_ids)
    )
    assert Checks.relative_error(highest_routed_sum, lowest_routed_sum) > TIE_DISTANCE, (
        "the test must tell the tied experts apart by their routed outputs"
    )
    Checks.block(kernel, tied_layer, x)  # the kernel's routed sum is the lowest expert id's


def test_a_non_finite_input_row_stays_non_finite(kernel, layer):
    kernel.bind(0, layer)
    generator = torch.Generator("cuda").manual_seed(NON_FINITE_SEED)
    x = torch.randn(Q4.TMAX, Q4.HID, generator=generator, device="cuda").bfloat16() * INPUT_STD
    x[NAN_POSITION] = float("nan")
    x[INF_POSITION] = float("inf")

    out = kernel.run(x).float()

    assert not torch.isfinite(out[NAN_POSITION[0]]).any(), "a NaN input row must not come out finite"
    assert not torch.isfinite(out[INF_POSITION[0]]).all(), "an Inf input row must not come out all finite"
    finite_rows = [row for row in range(Q4.TMAX) if row not in (NAN_POSITION[0], INF_POSITION[0])]
    finite_x = x[finite_rows]
    reference = Reference.output(
        Reference.routed_experts(finite_x, layer, *Reference.routing(Reference.logits(finite_x, layer)), layer.a13),
        Reference.shared_expert(finite_x, layer),
    )
    assert Checks.relative_error(out[finite_rows], reference) < REL_TOLERANCE, "the other rows are untouched"


@pytest.mark.parametrize("grid", [SMALL_GRID, None], ids=["small-grid", "full-grid"])
@pytest.mark.parametrize("slots", [(0, 1), (1, 0)], ids=["first-layer-first", "second-layer-first"])
def test_consecutive_layers_match_the_reference(kernel, layer, second_layer, grid, slots):
    generator = torch.Generator("cuda").manual_seed(CONSECUTIVE_SEED)
    x = torch.randn(Q4.TMAX, Q4.HID, generator=generator, device="cuda").bfloat16() * INPUT_STD
    kernel.x.copy_(x)
    layers = (layer, second_layer)
    for slot, weights in enumerate(layers):
        kernel.bind(slot, weights)
    kernel.out.fill_(float("nan"))

    # two MoE triples in one cooperative launch: the second reuses the scratch the first left
    phases = [(phase, slot) for slot in slots for phase in (Phase.MOE_ROUTER, Phase.MOE_EXPERTS, Phase.MOE_ROUND)]
    kernel.launch(Q4.TMAX, phases, grid)

    Checks.block(kernel, layers[slots[-1]], x)


@pytest.mark.parametrize("grid", [1, SMALL_GRID, None])
def test_two_whole_block_phases_match_the_reference_and_reset_their_counters(kernel, layer, grid):
    kernel.bind(0, layer)
    x = torch.eye(Q4.TMAX, Q4.HID, dtype=torch.bfloat16, device="cuda")
    kernel.x.copy_(x)

    kernel.launch(Q4.TMAX, [(Phase.MOE_ROUTER, 0)] * 2, grid, is_whole_block=True)

    Checks.block(kernel, layer, x)
    assert kernel.view("whole", torch.int32, MoeKernel.WHOLE_COUNTERS).tolist() == [0] * MoeKernel.WHOLE_COUNTERS


@pytest.mark.parametrize(
    ("grid", "active_experts"),
    [
        (Reproducibility.SINGLE_CTA, Reproducibility.SINGLE_EXPERT),
        (Reproducibility.SINGLE_CTA, TOPK),
        (None, TOPK),
    ],
    ids=["single-cta-top1", "single-cta-top8", "full-grid-top8"],
)
def test_repeated_launches_differ_by_the_summation_order_at_most(kernel, layer, grid, active_experts):
    x = torch.ones(Q4.TMAX, Q4.HID, device="cuda", dtype=torch.bfloat16)
    if active_experts == Reproducibility.SINGLE_EXPERT:
        layer = shallow_copy(layer)
        layer.router = torch.zeros_like(layer.router)
        layer.router[0, 0] = Reproducibility.WINNER_LOGIT
    kernel.bind(0, layer)

    first_output, first_pieces = Reproducibility.launch(kernel, x, grid, active_experts)
    second_output, second_pieces = Reproducibility.launch(kernel, x, grid, active_experts)

    assert torch.equal(first_pieces["logits"], second_pieces["logits"])
    assert torch.equal(first_pieces["shared"], second_pieces["shared"])
    first_branch, second_branch = (pieces["routed"].bfloat16() for pieces in (first_pieces, second_pieces))
    for branch, output in ((first_branch, first_output), (second_branch, second_output)):
        assert torch.equal(output, (branch.float() + first_pieces["shared"]).bfloat16())
    unequal_routed_words = Reproducibility.unequal_words(first_pieces["routed"], second_pieces["routed"], torch.int32)
    unequal_output_words = Reproducibility.unequal_words(first_output, second_output, torch.int16)
    if grid == Reproducibility.SINGLE_CTA:
        assert unequal_routed_words == 0 and unequal_output_words == 0
    else:
        Reproducibility.assert_routed_bound(kernel, first_pieces["routed"], second_pieces["routed"])
        routed_step = (first_branch.float() - second_branch.float()).abs()
        rounded_step = (first_output.float() - second_output.float()).abs()
        spacings = Reproducibility.bf16_spacing(first_output) + Reproducibility.bf16_spacing(second_output)
        rounding_bound = Reproducibility.HALF * spacings
        assert (rounded_step <= routed_step + rounding_bound).all()
