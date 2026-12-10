import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from vllm.platforms import current_platform

from pear.models.qwen4_moe.deploy.common.extension import Qwen4MegakernelExtension
from pear.models.qwen4_moe.deploy.common.step import Q4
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
PLE_EOS = 248044  # dims.cuh PLE_EOS: after this id an n-gram hash takes the id before it as this one too


class KernelLibrary:
    """The megakernel's mixer, PLE and GEMV device functions behind a ctypes harness: its buffers bound to them, its
    phases launched one at a time."""

    # the harness's ops (SOURCE's phase): a mixer's first and second phase, the PLE's projection, gate and convolution
    OP_MIXER_P1, OP_MIXER_P2, OP_PLE_KV, OP_PLE_GATE, OP_PLE_CONV = 0, 1, 2, 3, 4
    MIXER_ATTN, MIXER_MLP, MIXER_FINAL = 0, 1, 2  # a mixer's kind (hc_ple.cuh HC_ATTN, HC_MLP, HC_FINAL)
    BUFFERS = 20  # the pointers SOURCE's bind reads
    READ_SLOT = 1  # the slot of the PLE convolution's state a step reads
    CONV_SLOT_ROWS, CONV_ROWS = 17, 16  # SOURCE's bind: a state slot's stride in rows, the rows a step writes of it
    SCRATCH_BYTES = 2 << 20  # scratch[SCR_HC], as the step's (megakernel_body.cuh Q4_SCR_HC_BYTES)
    # hc_ple.cuh's offsets in the scratch, in KiB: SCR_KV, SCR_GATED, SCR_CONVIN, SCR_GATHER
    PLE_KV_KIB, PLE_GATED_KIB, PLE_CONV_IN_KIB, PLE_GATHER_KIB = 256, 512, 768, 1028
    # hc_ple.cuh SCR_XN: the normalized rows, and a fill
    XN_BYTE, XN_BYTES, POISON = 64 << 10, Q4.TMAX * Q4.HS * 2, 0x7F
    SYNC_BYTE, SYNC_BYTES = 1 << 20, 4096  # counters, consumer flags and the phase-plan word
    SOURCE = r"""
#include <cooperative_groups.h>
__constant__ unsigned long long handoff_timeout_ns = 30000000000ull;
#define Q4_HANDOFF_TIMEOUT_NS handoff_timeout_ns
#include "hc_ple.cuh"
#include "gemv.cuh"
using namespace q4;

template<int K, int PARTS>
__global__ __launch_bounds__(NTHREADS) void dense(const bf16* w, const bf16* x, float* y, int n, int t, int ld) {
  q4_gemv::PlainBf16X loader{x, K};
  if constexpr (PARTS == 1)
    q4_gemv::run_bf16_k2048<K, false>(w, n, t, loader, nullptr, y, ld, g_q4_smem);
  else
    q4_gemv::run_bf16_splitk<K, PARTS>(w, n, t, loader, y, ld, g_q4_smem);
}

__global__ __launch_bounds__(NTHREADS) void logits(const bf16* w, const bf16* x, bf16* y,
                                                    uint64_t* keys, int n, int t) {
  q4_gemv::run_bf16_k2048<2048, true>(w, n, t, q4_gemv::PlainBf16X{x, 2048}, y, nullptr, n, g_q4_smem, keys);
}

extern "C" int run_logits(void* w, void* x, void* y, void* keys, int n, int t, int grid) {
  auto err = cudaFuncSetAttribute(logits, cudaFuncAttributeMaxDynamicSharedMemorySize, PHASE_SMEM_BYTES);
  if (err != cudaSuccess) return err;
  logits<<<grid, NTHREADS, PHASE_SMEM_BYTES>>>((bf16*)w, (bf16*)x, (bf16*)y, (uint64_t*)keys, n, t);
  return cudaGetLastError();
}

#if Q4_HAS_MMA_NVF4
template<int K>
__global__ __launch_bounds__(NTHREADS) void packed(Nvfp4Mat w, const bf16* x, float* y, int n, int t, int ld) {
  q4_gemv::run_nvfp4_gemv<K, false>(w, n, t, q4_gemv::PlainBf16X{x, K}, nullptr, y, ld, g_q4_smem);
}
#endif

extern "C" int gemv(int k, int n, int t, int ld, int grid, void* w, void* x, void* y, void* scales) {
  Nvfp4Mat mat{(uint8_t*)w, (uint8_t*)scales, nullptr, 0.5f, 2.0f};
  auto launch = [&](auto fn, auto weight) {
    auto err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, PHASE_SMEM_BYTES);
    if (err != cudaSuccess) return err;
    fn<<<grid, NTHREADS, PHASE_SMEM_BYTES>>>(weight, (const bf16*)x, (float*)y, n, t, ld);
    return cudaGetLastError();
  };
#if Q4_HAS_MMA_NVF4
  if (scales && k == 2048) return launch(packed<2048>, mat);
  if (scales && k == 10240) return launch(packed<10240>, mat);
#endif
  if (scales) return cudaErrorInvalidValue;
  if (k == 256) return launch(dense<256,1>, (const bf16*)w);
  if (k == 2048) return launch(dense<2048,1>, (const bf16*)w);
  if (k == 10240) return launch(dense<10240,5>, (const bf16*)w);
  return cudaErrorInvalidValue;
}

struct PhaseArgs {
  StepIn in;
  StepArgs args;
  LayerTable layer[NLAYER];
  PhaseDesc phases[(2 * NLAYER + 1) * 3 + 3];
  int32_t committed;  // the tokens the step before committed, which StepIn.committed_ptr points at
};

__global__ __launch_bounds__(NTHREADS) void phase(const StepArgs* a, int op, int layer, int kind) {
  PhaseSmem ps{g_q4_smem};
  switch (op) {
    case 1: q4_hc::hc_p2_run(*a, layer, kind, ps); break;
    case 2: q4_hc::ple_kv_run(*a, ps); break;
    case 3: q4_hc::ple_gate_run(*a, ps); break;
    case 4: q4_hc::ple_conv_run(*a); break;
  }
}

extern "C" int sync_error() {
  uint32_t error = 0;
  auto status = cudaMemcpyFromSymbol(&error, g_q4_sync, sizeof(error), offsetof(SyncState, error));
  return status == cudaSuccess ? int(error) : -int(status);
}

extern "C" size_t arg_bytes() { return sizeof(PhaseArgs); }
// P1's two stages in one cooperative launch, as the step kernel runs them (stage 0 starts stage 1's weight copies)
__global__ __launch_bounds__(NTHREADS) void mixer_p1(const StepArgs* a, int layer, int kind) {
  PhaseSmem ps{g_q4_smem};
  q4_hc::hc_p1_run(*a, layer, kind, q4_hc::HC_NORM, ps);
  cooperative_groups::this_grid().sync();
  q4_hc::hc_p1_run(*a, layer, kind, q4_hc::HC_DOWN, ps);
}

extern "C" int run_p1(PhaseArgs* dev, int layer, int kind, int grid) {
  auto err = cudaFuncSetAttribute(mixer_p1, cudaFuncAttributeMaxDynamicSharedMemorySize, PHASE_SMEM_BYTES);
  if (err != cudaSuccess) return err;
  const StepArgs* args = &dev->args;
  void* params[] = {&args, &layer, &kind};
  err = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(mixer_p1), grid, NTHREADS, params, PHASE_SMEM_BYTES, 0);
  return err != cudaSuccess ? err : cudaGetLastError();
}

// The whole mixer in one phase (its counters in scratch[SCR_HC]), in one cooperative launch
__global__ __launch_bounds__(NTHREADS, 1) void mixer_whole(const StepArgs* a, int layer, int kind) {
  PhaseSmem ps{g_q4_smem};
  q4_hc::hc_p1_run(*a, layer, kind, q4_hc::HC_WHOLE, ps);
}

// The whole mixer without CTA 0, whose rows, items and tiles never arrive: the other CTAs' waits time out
__global__ __launch_bounds__(NTHREADS, 1) void mixer_whole_missing(const StepArgs* a, int layer, int kind) {
  PhaseSmem ps{g_q4_smem};
  if (blockIdx.x != 0) q4_hc::hc_p1_run(*a, layer, kind, q4_hc::HC_WHOLE, ps);
}

extern "C" int run_whole_missing(PhaseArgs* dev, int layer, int kind, int grid) {
  const unsigned long long timeout = 200000000ull;
  auto err = cudaMemcpyToSymbol(handoff_timeout_ns, &timeout, sizeof(timeout));
  if (err != cudaSuccess) return err;
  err = cudaFuncSetAttribute(mixer_whole_missing, cudaFuncAttributeMaxDynamicSharedMemorySize, PHASE_SMEM_BYTES);
  if (err != cudaSuccess) return err;
  const StepArgs* args = &dev->args;
  void* params[] = {&args, &layer, &kind};
  err = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(mixer_whole_missing), grid, NTHREADS, params, PHASE_SMEM_BYTES, 0);
  return err != cudaSuccess ? err : cudaGetLastError();
}

extern "C" int clear_sync_error() {
  const uint32_t none = 0;
  const unsigned long long timeout = 30000000000ull;
  auto err = cudaMemcpyToSymbol(handoff_timeout_ns, &timeout, sizeof(timeout));
  return err == cudaSuccess ? cudaMemcpyToSymbol(g_q4_sync, &none, sizeof(none), offsetof(SyncState, error)) : err;
}

extern "C" int run_whole(PhaseArgs* dev, int layer, int kind, int grid) {
  auto err = cudaFuncSetAttribute(mixer_whole, cudaFuncAttributeMaxDynamicSharedMemorySize, PHASE_SMEM_BYTES);
  if (err != cudaSuccess) return err;
  const StepArgs* args = &dev->args;
  void* params[] = {&args, &layer, &kind};
  err = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(mixer_whole), grid, NTHREADS, params, PHASE_SMEM_BYTES, 0);
  return err != cudaSuccess ? err : cudaGetLastError();
}

extern "C" int run_phase(PhaseArgs* dev, int op, int layer, int kind, int grid) {
  auto err = cudaFuncSetAttribute(phase, cudaFuncAttributeMaxDynamicSharedMemorySize, PHASE_SMEM_BYTES);
  if (err != cudaSuccess) return err;
  if (op == 2) {
    const StepArgs* args = &dev->args;
    void* params[] = {&args, &op, &layer, &kind};
    err = cudaLaunchCooperativeKernel(reinterpret_cast<void*>(phase), grid, NTHREADS, params, PHASE_SMEM_BYTES, 0);
    return err != cudaSuccess ? err : cudaGetLastError();
  }
  phase<<<grid, NTHREADS, PHASE_SMEM_BYTES>>>(&dev->args, op, layer, kind);
  return cudaGetLastError();
}

extern "C" int bind(PhaseArgs* dev, int layer, int kind, const int* meta, void** p, float scale) {
  PhaseArgs host{};
  host.in.T = meta[0];
  host.in.flags = meta[1];
  host.committed = meta[2];
  host.in.committed_ptr = &dev->committed;
  host.in.mamba_slots[2][0] = meta[3];
  host.in.mamba_slots[2][1] = meta[4];
  host.in.ngram_ctx[0] = meta[5];
  host.in.ngram_ctx[1] = meta[6];
  for (int t = 0; t < host.in.T; ++t) host.in.ids[t] = meta[7+t];
  auto& a = host.args;
  a.in = &dev->in;
  a.layers = dev->layer;
  HcW hc{(bf16*)p[0], (bf16*)p[1], (bf16*)p[2], int(kind != 2), 0};
  if (kind == 2) a.g.final_mixer = hc;
  else host.layer[layer].attn_hc = host.layer[layer].mlp_hc = hc;
  a.act.H[0] = (bf16*)p[3];
  a.act.H[1] = (bf16*)p[4];
  a.act.B_attn = a.act.B_moe = (bf16*)p[5];
  a.act.J_attn = (bf16*)p[6];
  a.act.J_moe = (bf16*)p[7];
  a.act.u_attn = a.act.u_moe = a.act.y = (bf16*)p[8];
  a.act.aux = (bf16*)p[9];
  a.scratch[SCR_HC] = p[10];
  a.g.ple_kv = (bf16*)p[11];
  a.g.ngram_table = (uint8_t*)p[12];
  a.g.ngram_consts = (int64_t*)p[13];
  a.g.ngram_weight_scale = scale;
  a.g.ple_norm_key = (bf16*)p[14];
  a.g.ple_norm_query = (bf16*)p[15];
  a.g.ple_norm_conv = (bf16*)p[16];
  a.g.ple_conv1d = (bf16*)p[17];
  a.g.ple_conv_state_base = (bf16*)p[18];
  a.g.ple_conv_rows = 16;
  a.g.ple_conv_slot_stride = 17 * HS;
  a.g.ple_mamba_group = 2;
  a.g.embed_tokens = (bf16*)p[19];
  return cudaMemcpy(dev, &host, sizeof(host), cudaMemcpyHostToDevice);
}

struct ChainDispatch {
  __device__ static void run(uint16_t id, const StepArgs& a, int layer, int arg, PhaseSmem ps) {
    if (id == PH_PLE_KV) q4_hc::ple_kv_run(a, ps);
    else if (id == PH_PLE_GATE) q4_hc::ple_gate_run(a, ps);
    else if (id == PH_PLE_CONV) q4_hc::ple_conv_run(a);
    else {
      const int kind = (id - PH_HC_ATTN_P1) / 2;
      if ((id & 1) == 0) q4_hc::hc_p1_run(a, layer, kind, arg, ps);
      else q4_hc::hc_p2_run(a, layer, kind, ps);
    }
  }
};

// A cropped program exercises both the layer-zero gather and a PLE-only entry on the same scratch.
extern "C" int bind_table_phases(PhaseArgs* dev, int embed) {
  PhaseArgs host;
  auto err = cudaMemcpy(&host, dev, sizeof(host), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) return err;
  int n = 0;
  if (embed) host.phases[n++] = {PH_HC_ATTN_P1, 0, 0, q4_hc::HC_WHOLE};
  host.phases[n++] = {PH_PLE_KV, PLE_LAYER, 0, 0};
  host.args.phases = dev->phases;
  host.args.nphase = n;
  return cudaMemcpy(dev, &host, sizeof(host), cudaMemcpyHostToDevice);
}

extern "C" int run_chain(PhaseArgs* dev, int grid) {
  const StepArgs* args = &dev->args;
  void* params[] = {&args};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(q4_step_kernel<ChainDispatch>), grid, NTHREADS,
                                     params, SMEM_TOTAL, 0);
}
extern "C" int enable_chain() {
  return cudaFuncSetAttribute(q4_step_kernel<ChainDispatch>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_TOTAL);
}

extern "C" int map_table(void** host, void** device, size_t bytes) {
  auto err = cudaHostAlloc(host, bytes, cudaHostAllocMapped);
  if (err != cudaSuccess) return err;
  return cudaHostGetDevicePointer(device, *host, 0);
}
extern "C" int release_table(void* host) { return cudaFreeHost(host); }
"""

    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.lib.gemv.argtypes = [integer] * 5 + [ptr] * 4
        self.lib.run_logits.argtypes = [ptr] * 4 + [integer] * 3
        self.lib.run_phase.argtypes = [ptr] + [integer] * 4
        self.lib.run_p1.argtypes = [ptr] + [integer] * 3
        self.lib.run_whole.argtypes = [ptr] + [integer] * 3
        self.lib.run_whole_missing.argtypes = [ptr] + [integer] * 3
        self.lib.arg_bytes.restype = ctypes.c_size_t
        self.lib.bind.argtypes = [ptr, integer, integer, ctypes.POINTER(integer), ctypes.POINTER(ptr), ctypes.c_float]
        self.lib.bind_table_phases.argtypes = [ptr, integer]
        self.lib.run_chain.argtypes = [ptr, integer]
        self.lib.map_table.argtypes = [ctypes.POINTER(ptr), ctypes.POINTER(ptr), ctypes.c_size_t]
        self.lib.release_table.argtypes = [ptr]

        self.grid = torch.cuda.get_device_properties(0).multi_processor_count  # a launch's CTAs by default: one per SM
        self.args = torch.empty(self.lib.arg_bytes(), dtype=torch.uint8, device="cuda")
        # bind's pointers: 0 norm, 1 down | inject, 2 up, 3 H[0], 4 H[1], 5 B, 6 J_attn, 7 J_moe, 8 u, 9 the taps,
        # 10 the scratch, 11 the PLE's K | V, 12 the n-gram table, 13 the n-gram constants, 14-16 the PLE's key, query
        # and conv norms, 17 its conv1d, 18 its conv state, 19 the embedding
        self.buffers = [None] * self.BUFFERS
        self.tokens = Q4.TMAX
        self.ids = list(range(self.tokens))
        self.context = [130, PLE_EOS]  # the two ids before the step's (StepIn.ngram_ctx)
        self.scratch = torch.zeros(self.SCRATCH_BYTES, dtype=torch.uint8, device="cuda")
        self.buffers[10] = self.scratch
        self.is_mixer_whole = False  # OP_MIXER_P1 runs the whole mixer in one phase, which leaves OP_MIXER_P2 nothing

    @classmethod
    def build(cls, directory: Path, extension: type[Qwen4MegakernelExtension]) -> Path:
        """The harness compiled with a megakernel build's flags for this process's GPU, as a library in directory."""
        major, minor = torch.cuda.get_device_capability()
        source, library = directory / "harness.cu", directory / "harness.so"
        source.write_text(cls.SOURCE)
        command = ["nvcc", "-shared", "-std=c++17", "-Xcompiler", "-fPIC", *extension.CUDA_FLAGS]
        command += ["-gencode", f"arch=compute_{major}{minor}a,code=sm_{major}{minor}a", f"-I{CSRC}"]
        subprocess.run([*command, str(source), "-o", str(library), "-lcuda"], check=True)

        return library

    def bind(
        self,
        layer: int = Q4.PLE_LAYER,
        kind: int = MIXER_ATTN,
        first: int = 1,
        accepted_tokens: int = 1,
        write_slot: int = 0,
        scale: float = 1.0,
    ) -> None:
        """Copy the buffers' addresses and a step's inputs into the harness's device arguments."""
        addresses = (ctypes.c_void_p * len(self.buffers))(
            *(buffer.data_ptr() if hasattr(buffer, "data_ptr") else buffer for buffer in self.buffers)
        )
        fields = [self.tokens, first, accepted_tokens, self.READ_SLOT, write_slot, *self.context, *self.ids]
        meta = (ctypes.c_int * len(fields))(*fields)
        status = self.lib.bind(self.args.data_ptr(), layer, kind, meta, addresses, scale)
        assert status == 0, f"bind returned CUDA error {status}"

    def phase(self, op: int, layer: int = Q4.PLE_LAYER, kind: int = MIXER_ATTN, grid: int | None = None) -> None:
        """Launch one of the harness's ops and wait for it: a mixer's first phase is its two stages in one launch."""
        if op == self.OP_MIXER_P2 and self.is_mixer_whole:
            return

        if op == self.OP_MIXER_P1 and self.is_mixer_whole:
            # stale rows a skipped wait would read
            self.scratch[self.XN_BYTE :][: self.XN_BYTES].fill_(self.POISON)
            status = self.lib.run_whole(self.args.data_ptr(), layer, kind, grid or self.grid)
        elif op == self.OP_MIXER_P1:
            status = self.lib.run_p1(self.args.data_ptr(), layer, kind, grid or self.grid)
        else:
            status = self.lib.run_phase(self.args.data_ptr(), op, layer, kind, grid or self.grid)
        assert status == 0, f"phase {op} returned CUDA error {status}"
        torch.cuda.synchronize()

        if op == self.OP_MIXER_P1 and self.is_mixer_whole:
            error = self.lib.sync_error()
            assert error == 0, (
                f"whole HC layer={layer} kind={kind} T={self.tokens} grid={grid or self.grid} sync error {error}"
            )

    def gemv(
        self, w: torch.Tensor, x: torch.Tensor, y: torch.Tensor, grid: int, scales: torch.Tensor | None = None
    ) -> None:
        """Submit the GEMV of x by w into y on the default stream: BF16 weights, or NVFP4 codes with their scales."""
        status = self.lib.gemv(
            x.size(1),
            w.size(0),
            x.size(0),
            y.stride(0),
            grid,
            w.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            scales.data_ptr() if scales is not None else None,
        )
        assert status == 0, f"GEMV returned CUDA error {status}"

    def view(self, offset: int, width: int) -> torch.Tensor:
        """The scratch's bf16 rows [tokens, width] at an offset in KiB."""
        return self.scratch[offset * 1024 :][: self.tokens * width * 2].view(torch.bfloat16).reshape(self.tokens, width)


class KernelChecks:
    """The harness's GEMVs and phases on synthetic tensors, each against its exact reference."""

    SEED = 731  # of the checks' random tensors, drawn in the order the checks run
    GRID = 48  # the CTAs of a launch whose grid a check sets
    GRIDS = (48, 148, 152, 170, 188)  # the GEMVs' grids of several CTAs: each shares the rows out its own way
    NARROW_K = 256  # the narrowest K the BF16 GEMV takes
    FC_K = Q4.DF_NL * Q4.HID  # the widest K of the GEMVs, the draft's fc input: a BF16 GEMV takes it in slices of HID
    GEMV_ROWS = 1557  # the BF16 GEMVs' output rows: not a multiple of a tile's rows
    GEMV_TOKENS = (1, 3, Q4.TMAX)  # the BF16 GEMVs' tokens, taken by the grid's remainder
    GEMV_GUARD_COLUMNS, GEMV_GUARD = 3, 97  # the columns past a BF16 GEMV's rows and their fill, which it leaves
    SPLIT_TOKENS, SPLIT_ROWS = 3, 513  # the split-K GEMV's tokens and output rows
    LOGIT_TOKENS, LOGIT_ROWS = 3, 19  # the logits GEMV's tokens and rows: two groups of eight rows and a part of one
    LOGIT_GROUP = 8  # the rows whose best key a CTA of the logits GEMV owns together
    UNTAPPED_LAYER = 19  # a layer whose attention mixer the draft does not tap
    TAP_LAYER = Q4.AUX_LAYERS[0]  # a layer whose attention mixer the draft taps
    DOWN_STEP = 31  # the columns between the single ones of a mixer's consecutive down rows
    UP_WEIGHT = 4096  # the magnitude of an up row's single weight: every gate saturates to 0 or 1
    J_WIDTH = 8  # the words of a token's injection logits (runtime.cuh Act.J_attn): one per stream, then padding
    TAP_FILL = 37  # the taps' words before a mixer runs: a mixer writes its own tap's rows only
    SYNC_TIMEOUT = 1  # g_q4_sync.error of a wait that gave up (runtime.cuh)
    HEAD_ROWS = 11  # the rows of each n-gram head in the checks' tables
    TABLE_SHAPE = (Q4.PLE_HEADS * HEAD_ROWS, Q4.PLE_TAB_COLS)  # the checks' n-gram tables
    NGRAM_SCALE = 0.5  # the n-gram table's weight scale
    STALE_FILL = 99  # scratch rows before a launch that must write them
    NORM_EPS = 1e-6  # the RMS norms' epsilon
    GATE_FLOOR = 1e-6  # the least magnitude under the PLE gate's square root
    VOCAB_ROWS = 4  # the rows of the checks' embedding in host memory: a step's ids stay below it
    CONV_SLOTS = 3  # the state slots of the PLE convolution's check
    CONV_DILATION, CONV_HISTORY = 3, 9  # the tokens between the convolution's taps, the state rows a step reads
    # a step's first flag, the tokens the step before it committed, the state slot it writes
    CONV_STEPS = ((1, Q4.TMAX, 0), (0, Q4.TMAX, 1), (0, 3, 2))
    # the NVFP4 GEMVs' K, rows, tokens and CTAs: whole rows on a grid, a row in slices in one CTA
    NVFP4_CASES = ((Q4.HID, 259, 3, GRID), (FC_K, 384, Q4.TMAX, 1))
    NVFP4_TILE_ROWS = 128  # the rows of a tile of an NVFP4 weight's block scales (runtime.cuh Nvfp4Mat.scales)
    NVFP4_GUARD = -17.0  # the column past an NVFP4 GEMV's rows, which it leaves

    def __init__(self, library: KernelLibrary) -> None:
        self.library = library
        torch.manual_seed(self.SEED)
        torch.backends.cuda.matmul.allow_tf32 = False  # the references' fp32 products are exact

    def bf16_gemv(self) -> None:
        """BF16 GEMVs of small integers at each K on each grid: the exact products, the guard columns left."""
        library = self.library
        rows = self.GEMV_ROWS
        for width in (self.NARROW_K, Q4.HID, self.FC_K):
            w = torch.randint(-2, 3, (rows, width), device="cuda").bfloat16()
            for grid in (*self.GRIDS, 1):
                tokens = self.GEMV_TOKENS[grid % len(self.GEMV_TOKENS)]
                x = torch.randint(-2, 3, (tokens, width), device="cuda").bfloat16()
                out = torch.zeros(tokens, rows + self.GEMV_GUARD_COLUMNS, device="cuda")
                out[:, rows:] = self.GEMV_GUARD
                library.gemv(w, x, out, grid)
                self.equal(out[:, :rows], x.float() @ w.float().T)
                assert (out[:, rows:] == self.GEMV_GUARD).all()

    def split_k_gemv(self) -> None:
        """The split-K GEMV added to an initial output on each grid: the bits a single CTA leaves."""
        library = self.library
        x = torch.randn(self.SPLIT_TOKENS, self.FC_K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(self.SPLIT_ROWS, self.FC_K, device="cuda", dtype=torch.bfloat16)
        initial_output = torch.randn(self.SPLIT_TOKENS, self.SPLIT_ROWS, device="cuda")
        reference = initial_output.clone()
        library.gemv(w, x, reference, 1)

        for grid in self.GRIDS:
            actual = initial_output.clone()
            library.gemv(w, x, actual, grid)
            self.equal(actual.view(torch.int32), reference.view(torch.int32))

    def logits_gemv(self) -> None:
        """The GEMV that writes BF16 logits of equal rows: the exact logits, and each CTA's key of its first row."""
        library = self.library
        tokens, rows, grid = self.LOGIT_TOKENS, self.LOGIT_ROWS, self.GRID
        x = torch.ones(tokens, Q4.HID, dtype=torch.bfloat16, device="cuda")
        w = -torch.ones(rows, Q4.HID, dtype=x.dtype, device="cuda")
        y = torch.empty(tokens, rows, dtype=x.dtype, device="cuda")
        keys = torch.full((tokens, grid), -1, dtype=torch.int64, device="cuda")
        status = library.lib.run_logits(w.data_ptr(), x.data_ptr(), y.data_ptr(), keys.data_ptr(), rows, tokens, grid)
        assert status == 0
        self.equal(y, (x.float() @ w.float().T).bfloat16())

        # a CTA's key: the inverted bits of its first row's negative logit, above the complement of the row's index
        expected = torch.zeros_like(keys)
        groups = (rows + self.LOGIT_GROUP - 1) // self.LOGIT_GROUP
        for cta in range(grid):
            begin, end = cta * groups // grid, (cta + 1) * groups // grid
            if begin != end:
                bits = int(y[0, self.LOGIT_GROUP * begin].view(torch.int16)) & 0xFFFF
                expected[:, cta] = ((~bits & 0xFFFF) << 32) | (0xFFFFFFFF - self.LOGIT_GROUP * begin)
        self.equal(keys, expected)

    def mixer(self, grid: int, tokens: int, layers: tuple[int, ...], is_mixer_whole: bool) -> None:
        """The attention mixers of the layers, then an MLP mixer and the final mixer, over down rows of a single one
        and saturating up weights: the exact streams, injection logits, outputs and taps."""
        library = self.library
        library.is_mixer_whole = is_mixer_whole
        library.tokens = tokens
        library.ids = list(range(tokens))
        h = torch.randint(2, (library.tokens, Q4.HS), device="cuda").bfloat16() * 2 - 1
        norm_weight = torch.zeros(Q4.HS, dtype=torch.bfloat16, device="cuda")
        down_weight = torch.zeros(Q4.HC_DI_ROWS, Q4.HS, dtype=torch.bfloat16, device="cuda")
        up_weight = torch.zeros(Q4.HS, Q4.HC_LOW, dtype=torch.bfloat16, device="cuda")
        rows = torch.arange(Q4.HC_LOW + Q4.NHC, device="cuda")
        down_weight[rows, (self.DOWN_STEP * rows) % Q4.HS] = 1
        channels = torch.arange(Q4.HS, device="cuda")
        signs = (1 - 2 * ((channels // Q4.HID) % 2)).bfloat16()
        up_weight[channels, channels % Q4.HC_LOW] = self.UP_WEIGHT * signs
        library.buffers[:10] = [
            norm_weight,
            down_weight,
            up_weight,
            h,
            torch.empty_like(h),
            torch.zeros_like(h[:, : Q4.HID]).contiguous(),
            torch.zeros(library.tokens, self.J_WIDTH, dtype=h.dtype, device="cuda"),
            torch.zeros(library.tokens, self.J_WIDTH, dtype=h.dtype, device="cuda"),
            torch.empty_like(h[:, : Q4.HID]).contiguous(),
            torch.full((len(Q4.AUX_LAYERS), Q4.TMAX, Q4.HID), self.TAP_FILL, dtype=h.dtype, device="cuda"),
        ]
        low_rows = torch.nn.functional.silu(h[:, (self.DOWN_STEP * rows[: Q4.HC_LOW]) % Q4.HS].float() / 4).bfloat16()
        gates = (low_rows.float().repeat(1, Q4.HS // Q4.HC_LOW) * self.UP_WEIGHT * signs).sigmoid()
        u = (gates * h.float()).reshape(library.tokens, Q4.NHC, Q4.HID).mean(1).bfloat16()

        for layer in layers:
            library.bind(layer=layer)
            library.phase(library.OP_MIXER_P1, layer, grid=grid)
            library.phase(library.OP_MIXER_P2, layer, grid=grid)
            self.equal(library.buffers[4], h)
            self.equal(library.buffers[8], u)
            self.equal(library.buffers[6][:, : Q4.NHC], h[:, self.DOWN_STEP * rows[Q4.HC_LOW :] % Q4.HS])
            if layer == self.UNTAPPED_LAYER:
                assert (library.buffers[9] == self.TAP_FILL).all()
            else:
                self.equal(library.buffers[9][Q4.AUX_LAYERS.index(layer), : library.tokens], u)
            assert (library.buffers[9][:, library.tokens :] == self.TAP_FILL).all()

        library.buffers[9].fill_(self.TAP_FILL)
        for layer, kind in ((self.TAP_LAYER, library.MIXER_MLP), (Q4.NLAYER, library.MIXER_FINAL)):
            library.bind(layer=layer, kind=kind)
            library.phase(library.OP_MIXER_P1, layer, kind, grid)
            library.phase(library.OP_MIXER_P2, layer, kind, grid)
            self.equal(library.buffers[8], u)
            assert (library.buffers[9] == self.TAP_FILL).all()

    def missing_cta(self) -> None:
        """A whole mixer launched without CTA 0: the other CTAs' waits give up and set the sync error, none hangs."""
        library = self.library
        self.mixer(self.GRID, Q4.TMAX, (self.TAP_LAYER,), is_mixer_whole=False)
        library.bind(layer=self.TAP_LAYER)  # the mixer check's last binding is the final mixer's
        status = library.lib.run_whole_missing(library.args.data_ptr(), self.TAP_LAYER, library.MIXER_ATTN, self.GRID)
        assert status == 0, f"run_whole_missing returned CUDA error {status}"
        torch.cuda.synchronize()
        assert library.lib.sync_error() == self.SYNC_TIMEOUT, library.lib.sync_error()
        assert library.lib.clear_sync_error() == 0
        library.scratch[library.SYNC_BYTE :][: library.SYNC_BYTES].zero_()  # discard the interrupted mixer

    def ple(self) -> None:
        """The PLE's projection of its n-gram rows, from a table on the device and from one in mapped host memory, and
        its gate: the exact scaled rows, gated values and normalized conv input."""
        library = self.library
        library.ids = [2, PLE_EOS, 7]
        library.tokens = len(library.ids)
        library.context = [1, 2]
        half_heads, kv_copies = Q4.PLE_HEADS // 2, Q4.PLE_KV_ROWS // Q4.HID
        multipliers = torch.tensor([2**62 + 1, 47, 97], dtype=torch.int64)
        sequence = torch.tensor(library.context + library.ids)
        ids_two_back = torch.where(sequence[1:-1] == PLE_EOS, PLE_EOS, sequence[:-2])
        bigram = (sequence[2:] * multipliers[0]) ^ (sequence[1:-1] * multipliers[1])
        trigram = bigram ^ (ids_two_back * multipliers[2])
        hashes = torch.stack([bigram] * half_heads + [trigram] * half_heads, dim=1)
        offsets = torch.arange(Q4.PLE_HEADS) * self.HEAD_ROWS
        ids = hashes.remainder(self.HEAD_ROWS) + offsets
        table = torch.randint(-8, 9, self.TABLE_SHAPE).float().to(torch.float8_e4m3fn).view(torch.uint8)
        library.buffers[13] = torch.cat((multipliers, torch.full((Q4.PLE_HEADS,), self.HEAD_ROWS), offsets)).cuda()
        library.buffers[11] = torch.eye(Q4.HID, device="cuda", dtype=torch.bfloat16).repeat(kv_copies, 1)
        expected = table[ids].view(torch.float8_e4m3fn).float().reshape(library.tokens, Q4.HID).cuda().bfloat16()
        library.buffers[12] = table.cuda()
        library.bind(scale=self.NGRAM_SCALE)
        library.phase(library.OP_PLE_KV)
        self.equal(library.view(library.PLE_KV_KIB, Q4.PLE_KV_ROWS), (expected * self.NGRAM_SCALE).repeat(1, kv_copies))

        host_table, device_table = ctypes.c_void_p(), ctypes.c_void_p()
        assert library.lib.map_table(ctypes.byref(host_table), ctypes.byref(device_table), table.numel()) == 0
        try:
            ctypes.memmove(host_table, table.data_ptr(), table.numel())
            library.buffers[12] = device_table.value
            library.view(library.PLE_KV_KIB, Q4.PLE_KV_ROWS).fill_(self.STALE_FILL)
            library.bind(scale=self.NGRAM_SCALE)
            library.phase(library.OP_PLE_KV)
            self.equal(
                library.view(library.PLE_KV_KIB, Q4.PLE_KV_ROWS), (expected * self.NGRAM_SCALE).repeat(1, kv_copies)
            )
        finally:
            assert library.lib.release_table(host_table) == 0
            library.buffers[12] = None

        h = torch.randint(-2, 3, (library.tokens, Q4.HS), device="cuda").bfloat16()
        library.buffers[3:6] = [h, torch.empty_like(h), torch.zeros_like(expected)]
        library.buffers[7] = torch.zeros(library.tokens, self.J_WIDTH, device="cuda", dtype=h.dtype)
        library.buffers[14:17] = [torch.zeros(Q4.HS, device="cuda", dtype=h.dtype)] * 3
        library.bind()
        library.phase(library.OP_PLE_GATE)
        query = h.reshape(library.tokens, Q4.NHC, Q4.HID)
        key = (expected * self.NGRAM_SCALE).unsqueeze(1)
        dot = (self.rms_norm(key) * self.rms_norm(query)).sum(-1).bfloat16()
        scaled_dot = (dot.float() / (Q4.HID**0.5)).bfloat16().float()
        root = scaled_dot.abs().clamp_min(self.GATE_FLOOR).sqrt().bfloat16().float()
        gate = (scaled_dot.sign() * root).sigmoid().bfloat16()
        gated_values = gate.unsqueeze(-1) * key
        self.equal(library.view(library.PLE_GATED_KIB, Q4.HS), gated_values.flatten(1))
        self.equal(library.view(library.PLE_CONV_IN_KIB, Q4.HS), self.rms_norm(gated_values).flatten(1))

    def repeated_host_rows(self) -> None:
        """Steps whose ids and n-gram rows repeat, over an embedding and a table in pinned host memory, as a program
        with the layer-zero mixer, a PLE-only program and isolated PLE launches: every row as if read on its own."""
        library = self.library
        library.tokens = Q4.TMAX
        library.context = [3, 1]
        dtype = torch.bfloat16
        half_heads, kv_copies = Q4.PLE_HEADS // 2, Q4.PLE_KV_ROWS // Q4.HID
        embedding = torch.empty(self.VOCAB_ROWS, Q4.HID, dtype=dtype, pin_memory=True).bernoulli_(0.5).mul_(2).sub_(1)
        table = torch.randint(0, 64, self.TABLE_SHAPE, dtype=torch.uint8, pin_memory=True)
        library.buffers[0] = torch.zeros(Q4.HS, device="cuda", dtype=dtype)
        library.buffers[1] = torch.zeros(Q4.HC_DI_ROWS, Q4.HS, device="cuda", dtype=dtype)
        library.buffers[2] = torch.zeros(Q4.HS, Q4.HC_LOW, device="cuda", dtype=dtype)
        library.buffers[4] = torch.empty(library.tokens, Q4.HS, device="cuda", dtype=dtype)
        library.buffers[6] = torch.empty(library.tokens, self.J_WIDTH, device="cuda", dtype=dtype)
        library.buffers[8] = torch.empty(library.tokens, Q4.HID, device="cuda", dtype=dtype)
        library.buffers[11] = torch.eye(Q4.HID, device="cuda", dtype=dtype).repeat(kv_copies, 1)
        library.buffers[12], library.buffers[19] = table, embedding
        offsets = self.HEAD_ROWS * (torch.arange(Q4.PLE_HEADS) // 2)  # adjacent heads deliberately share physical rows
        multipliers = (3, 5, 7)
        library.buffers[13] = torch.cat(
            (torch.tensor(multipliers), torch.full((Q4.PLE_HEADS,), self.HEAD_ROWS), offsets)
        ).cuda()
        assert library.lib.enable_chain() == 0

        for has_embedding, ids in [(1, [1, 1, 1, 1, 3, 1, 3, 1]), (0, [2] * Q4.TMAX)]:
            library.ids = ids
            library.bind(layer=0)
            assert library.lib.bind_table_phases(library.args.data_ptr(), has_embedding) == 0
            assert library.lib.run_chain(library.args.data_ptr(), library.grid) == 0
            torch.cuda.synchronize()
            assert library.lib.sync_error() == 0
            if has_embedding:
                expected_embedding = embedding[ids].repeat(1, Q4.NHC).cuda()
                self.equal(library.buffers[4], expected_embedding)
                normalized_rows = library.scratch[library.XN_BYTE :][: library.XN_BYTES].view(dtype)
                normalized_rows = normalized_rows.reshape(library.tokens, Q4.HS)
                self.equal(normalized_rows, expected_embedding)  # each input row has mean square one
            sequence = torch.tensor(library.context + ids)
            bigram = (multipliers[0] * sequence[2:]) ^ (multipliers[1] * sequence[1:-1])
            trigram = bigram ^ (multipliers[2] * sequence[:-2])
            rows = torch.stack([bigram] * half_heads + [trigram] * half_heads, dim=1) % self.HEAD_ROWS + offsets
            expected = table[rows].view(torch.float8_e4m3fn).float().bfloat16().reshape(library.tokens, Q4.HID)
            self.equal(library.view(library.PLE_KV_KIB, Q4.PLE_KV_ROWS), expected.repeat(1, kv_copies).cuda())

            if not has_embedding:
                # No descriptors in an isolated launch. Poison both outputs to detect a bypass of the shared gather.
                library.bind()
                gather_rows = library.view(library.PLE_GATHER_KIB, Q4.HID)
                projected_rows = library.view(library.PLE_KV_KIB, Q4.PLE_KV_ROWS)
                gather_rows.fill_(self.STALE_FILL)
                projected_rows.fill_(self.STALE_FILL)
                library.phase(library.OP_PLE_KV)
                torch.testing.assert_close(gather_rows, expected.cuda(), rtol=0, atol=0, msg="isolated PLE gather")
                torch.testing.assert_close(
                    projected_rows,
                    expected.repeat(1, kv_copies).cuda(),
                    rtol=0,
                    atol=0,
                    msg="isolated PLE projection",
                )

    def conv(self) -> None:
        """The PLE's dilated convolution on a request's first step, after a whole committed step and after a part of
        one: the exact output, and the state it leaves in the step's write slot."""
        library = self.library
        library.tokens = Q4.TMAX
        library.ids = list(range(library.tokens))
        weight = torch.randint(-2, 3, (Q4.HS, Q4.GDN_CONV), device="cuda").bfloat16()
        history = torch.randint(-4, 5, (self.CONV_SLOTS, library.CONV_SLOT_ROWS, Q4.HS), device="cuda").bfloat16()
        x, gated_values, conv_input = [
            torch.randint(-4, 5, (library.tokens, Q4.HS), device="cuda").bfloat16() for _ in range(3)
        ]
        library.buffers[3:5] = [torch.empty_like(x), x]
        library.buffers[17] = weight
        library.view(library.PLE_GATED_KIB, Q4.HS).copy_(gated_values)
        library.view(library.PLE_CONV_IN_KIB, Q4.HS).copy_(conv_input)

        for first, accepted_tokens, write_slot in self.CONV_STEPS:
            library.buffers[18] = history.clone()
            library.bind(first=first, accepted_tokens=accepted_tokens, write_slot=write_slot)
            library.phase(library.OP_PLE_CONV)
            offset = 0 if first else accepted_tokens - 1
            window = torch.cat([history[library.READ_SLOT, offset : offset + self.CONV_HISTORY], conv_input])
            dot = sum(
                window[self.CONV_DILATION * i : self.CONV_DILATION * i + library.tokens].float() * weight[:, i]
                for i in range(Q4.GDN_CONV)
            )
            out = x + (gated_values + torch.nn.functional.silu(dot.bfloat16().float()).bfloat16())
            self.equal(library.buffers[3], out)
            state = history.clone()
            state[write_slot, : library.CONV_ROWS] = window[1:]
            self.equal(library.buffers[18], state)

    def nvfp4(self) -> None:
        """NVFP4 GEMVs of random codes and block scales by operands that quantize exactly: the exact products, the
        guard column left, then NaN for the tokens of a non-finite block and the other tokens' products."""
        library = self.library
        block = Q4.NVFP4_BLOCK
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
        for width, rows, tokens, grid in self.NVFP4_CASES:
            weights = torch.randint(len(levels), (rows, width), dtype=torch.uint8, device="cuda")
            codes = (weights[:, ::2] | (weights[:, 1::2] << 4)).contiguous()
            padded_rows = (rows + self.NVFP4_TILE_ROWS - 1) // self.NVFP4_TILE_ROWS * self.NVFP4_TILE_ROWS
            block_scales = torch.randint(1, 4, (padded_rows, width // block), device="cuda").float()
            scale_bytes = block_scales.to(torch.float8_e4m3fn).view(torch.uint8)
            # the GEMV's layout of the scales: [tiles of rows, K / 64, 512], swizzled
            scales = scale_bytes.view(-1, 4, 32, width // 64, 4).permute(0, 3, 2, 1, 4).contiguous()
            values = levels[torch.randint(len(levels), (tokens, width // block, block), device="cuda")]
            values[:, :, 0] = 6  # a block's largest magnitude is the largest level's: the block quantizes exactly
            x_scales = torch.randint(1, 5, (tokens, width // block, 1), device="cuda").float()
            x = (values * x_scales).reshape(tokens, width).bfloat16()
            y = torch.full((tokens, rows + 1), self.NVFP4_GUARD, device="cuda")
            library.gemv(codes, x, y, grid, scales)
            expected = x.float() @ (levels[weights.long()] * block_scales[:rows].repeat_interleave(block, 1)).T
            self.equal(y[:, :rows], expected)
            assert (y[:, -1] == self.NVFP4_GUARD).all()

        x[0, :block] = float("nan")
        x[1, block : 2 * block] = float("inf")
        library.gemv(codes, x, y, grid, scales)
        assert y[:2, :rows].isnan().all()
        self.equal(y[2:, :rows], expected[2:])

    def rms_norm(self, values: torch.Tensor) -> torch.Tensor:
        """The rows of values over their root mean square, as bf16."""
        x = values.float()
        return (x * (x.square().mean(-1, keepdim=True) + self.NORM_EPS).rsqrt()).bfloat16()

    @staticmethod
    def equal(actual: torch.Tensor, reference: torch.Tensor) -> None:
        """Raise unless actual equals reference in every element."""
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> KernelLibrary:
    return KernelLibrary(KernelLibrary.build(tmp_path_factory.mktemp("harness"), BACKENDS[0].extension))


@pytest.fixture(scope="module")
def checks(library) -> KernelChecks:
    return KernelChecks(library)


@pytest.fixture(autouse=True)
def sync_error(library):
    yield
    # no launch of the test left the megakernel's sync error set
    assert library.lib.sync_error() == 0


def test_a_bf16_gemv_of_small_integers_is_exact_at_each_k_on_each_grid(checks):
    checks.bf16_gemv()


def test_a_split_k_gemv_adds_the_same_bits_to_its_output_on_each_grid(checks):
    checks.split_k_gemv()


def test_the_logits_gemv_gives_each_cta_the_key_of_its_best_row(checks):
    checks.logits_gemv()


# a decode step's projection at each tap and at a layer without one, then the verify steps' split projection on a grid
# of whole sets of ranks, in one CTA and in three
@pytest.mark.parametrize(
    ("grid", "tokens", "layers"),
    [
        pytest.param(KernelChecks.GRID, 3, (KernelChecks.UNTAPPED_LAYER, *Q4.AUX_LAYERS), id="each_tap"),
        pytest.param(KernelChecks.GRID, Q4.TMAX, (KernelChecks.TAP_LAYER,), id="verify_step"),
        pytest.param(1, 5, (KernelChecks.TAP_LAYER,), id="one_cta"),
        pytest.param(3, 7, (KernelChecks.TAP_LAYER,), id="three_ctas"),
    ],
)
@pytest.mark.parametrize("is_mixer_whole", [False, True], ids=["three_phases", "one_phase"])
def test_a_mixer_writes_its_exact_streams_injection_logits_output_and_tap(checks, grid, tokens, layers, is_mixer_whole):
    checks.mixer(grid, tokens, layers, is_mixer_whole)


def test_a_whole_mixer_missing_a_cta_sets_the_sync_error_instead_of_hanging(checks):
    checks.missing_cta()


def test_the_ple_projects_its_n_gram_rows_from_the_device_and_from_mapped_host_memory_and_gates_them(checks):
    checks.ple()


@pytest.mark.skipif(
    not BACKENDS or not BACKENDS[0].extension.IS_HOST_TABLES, reason="a build that reads its tables in host memory"
)
def test_repeated_ids_and_n_gram_rows_in_host_memory_are_each_read_as_if_alone(checks):
    checks.repeated_host_rows()


def test_the_ple_convolution_follows_its_state_from_the_tokens_the_step_before_committed(checks):
    checks.conv()


@pytest.mark.skipif(not BACKENDS or BACKENDS[0].extension.IS_SM103, reason="a build with mma_nvf4")
def test_an_nvfp4_gemv_is_exact_and_gives_nan_for_a_non_finite_block(checks):
    checks.nvfp4()
