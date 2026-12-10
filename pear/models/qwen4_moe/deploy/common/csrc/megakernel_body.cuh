// The Qwen4 MoE decode megakernel's torch ops: one cooperative launch of q4_step_kernel<Qwen4Dispatch> per step.
// (after torch's headers and the phase modules, its own csrc/moe.cuh among them, which a generation's megakernel.cu
// includes first)
#pragma once

#ifndef Q4_OP_NAMESPACE
#error "Q4_OP_NAMESPACE names the build's torch op namespace (extension.py OP_NAMESPACE)"
#endif

// The bytes of scratch[SCR_GEMV] and scratch[SCR_HC]: every other ScratchId's are its phase module's (Q4_SCR_*_BYTES)
#define Q4_SCR_GEMV_BYTES (1u << 20)
#define Q4_SCR_HC_BYTES (2u << 20)

namespace q4_dispatch {

using namespace q4;

// The bindings' check: reads through the packed tables into scratch[SCR_GEMV]. No program of a served step has it.
constexpr uint16_t PH_PROBE = 1;
// PH_PROBE's arg: what it reads
constexpr int PROBE_BARRIER = 0;  // a grid barrier count per phase index (layer field)
constexpr int PROBE_QSA = 1;      // a QSA layer's main K/V, compressed key and raw ring rows at the step's positions
constexpr int PROBE_STATE = 2;    // a GDN layer's conv / ssm state slots and the PLE conv state slot
constexpr int PROBE_GLOBAL = 3;   // the embedding (device or UVA host) and N-gram table rows of the step's tokens
// scratch[SCR_GEMV] byte offsets of the probes' outputs
constexpr size_t PROBE_CTR_OFF = 0;           // uint32 [PROBE_MAX_PHASES] barrier arrivals, then the mismatch count
constexpr int PROBE_MAX_PHASES = 1024;
constexpr size_t PROBE_QSA_OFF = 8192;        // [TMAX][2 heads][K | V][16 B], comp [TMAX][16 B], ring [TMAX][16 + 24 B]
constexpr size_t PROBE_STATE_OFF = 16384;     // conv first / last row, ssm first / last 16 B, PLE first / last row
constexpr size_t PROBE_GLOBAL_OFF = 24576;    // embed [TMAX][16 B], ngram [TMAX][16 B]
constexpr int PROBE_ROW_BYTES = 16;
constexpr int RING_POS_BYTES = 24;            // 3 int64 M-RoPE positions after the 128 raw key values
constexpr int RING_KEY_ELEMS = 128;
constexpr int NGRAM_PROBE_ROWS = 1000;        // the N-gram table row the probe reads: token id modulo this
constexpr uint32_t ERR_UNKNOWN_PHASE = 1u << 16;  // g_q4_sync.error: a phase id the build does not implement

__device__ __forceinline__ void copy16(uint8_t* dst, const uint8_t* src) {
  *reinterpret_cast<uint4*>(dst) = __ldcv(reinterpret_cast<const uint4*>(src));
}

// 16 bytes at an 8-byte aligned address (a raw ring slot: 140 bf16 = 280 B apart)
__device__ __forceinline__ void copy16_a8(uint8_t* dst, const uint8_t* src) {
  reinterpret_cast<uint2*>(dst)[0] = __ldcv(reinterpret_cast<const uint2*>(src));
  reinterpret_cast<uint2*>(dst)[1] = __ldcv(reinterpret_cast<const uint2*>(src) + 1);
}

__device__ __noinline__ void probe_run(const StepArgs& a, int layer, int arg) {
  const StepIn& in = *a.in;
  uint8_t* out = reinterpret_cast<uint8_t*>(a.scratch[SCR_GEMV]);
  const int tid = threadIdx.x;

  if (arg == PROBE_BARRIER) {
    // every CTA arrives once per probe phase; after the hand-off every CTA sees the previous phase's arrivals complete
    uint32_t* ctr = reinterpret_cast<uint32_t*>(out + PROBE_CTR_OFF);
    if (tid == 0 && layer < PROBE_MAX_PHASES) {
      if (layer > 0 && ld_acquire_u32(ctr + layer - 1) != gridDim.x) atomicAdd(ctr + PROBE_MAX_PHASES, 1u);
      atomicAdd(ctr + layer, 1u);
    }
    return;
  }
  if (blockIdx.x != 0) return;

  if (arg == PROBE_QSA) {
    const QsaW& w = a.layers[layer].qsa;
    const int32_t* bt = in.block_tables[w.kv_group];
    const int32_t* bt_c = in.block_tables[w.comp_group];
    const int32_t* bt_r = in.block_tables[w.ring_group];
    const int64_t v_off = static_cast<int64_t>(QSA_HD) * (Q4_KV_FP8 ? 1 : 2);
    uint8_t* o = out + PROBE_QSA_OFF;
    for (int i = tid; i < in.T * QSA_KVH * 2; i += NTHREADS) {
      const int r = i / (QSA_KVH * 2), h = (i / 2) % QSA_KVH, part = i % 2;
      const int64_t pos = in.positions[0][r];
      const uint8_t* src = w.kv_base + static_cast<int64_t>(bt[pos / w.block_size]) * w.kv_stride_blk +
                           (pos % w.block_size) * w.kv_stride_tok + h * w.kv_stride_head + part * v_off;
      copy16(o + i * PROBE_ROW_BYTES, src);
    }
    o += TMAX * QSA_KVH * 2 * PROBE_ROW_BYTES;
    const int rows_per_block = w.block_size / QSA_CR;
    for (int r = tid; r < in.T; r += NTHREADS) {
      const int64_t c = in.positions[0][r] / QSA_CR;
      const bf16* src = w.comp_base + static_cast<int64_t>(bt_c[c / rows_per_block]) * w.comp_stride_blk +
                        (c % rows_per_block) * w.comp_stride_row;
      copy16(o + r * PROBE_ROW_BYTES, reinterpret_cast<const uint8_t*>(src));
    }
    o += TMAX * PROBE_ROW_BYTES;
    for (int r = tid; r < in.T; r += NTHREADS) {
      const int64_t pos = in.positions[0][r];
      const bf16* slot = w.ring_base + static_cast<int64_t>(bt_r[0]) * w.ring_stride_blk + (pos % w.ring_cap) * w.ring_stride_slot;
      uint8_t* dst = o + r * (PROBE_ROW_BYTES + RING_POS_BYTES);
      copy16_a8(dst, reinterpret_cast<const uint8_t*>(slot));
      const int64_t* positions = reinterpret_cast<const int64_t*>(slot + RING_KEY_ELEMS);
      for (int k = 0; k < RING_POS_BYTES / 8; ++k) reinterpret_cast<int64_t*>(dst + PROBE_ROW_BYTES)[k] = positions[k];
    }
    return;
  }

  if (arg == PROBE_STATE) {
    uint8_t* o = out + PROBE_STATE_OFF;
    if (tid == 0) {
      const GdnW& w = a.layers[layer].gdn;
      const int slot = in.mamba_slots[w.mamba_group][0];
      const bf16* conv = w.conv_state_base + static_cast<int64_t>(slot) * w.conv_slot_stride;
      copy16(o, reinterpret_cast<const uint8_t*>(conv));
      copy16(o + 16, reinterpret_cast<const uint8_t*>(conv + static_cast<int64_t>(w.conv_state_len - 1) * GDN_QKV));
      const float* ssm = w.ssm_state_base + static_cast<int64_t>(slot) * w.ssm_slot_stride;
      copy16(o + 32, reinterpret_cast<const uint8_t*>(ssm));
      copy16(o + 48, reinterpret_cast<const uint8_t*>(ssm + GDN_V_HEADS * GDN_HD * GDN_HD - 4));
      const GlobalW& g = a.g;
      const int ple_slot = in.mamba_slots[g.ple_mamba_group][0];
      const bf16* ple = g.ple_conv_state_base + static_cast<int64_t>(ple_slot) * g.ple_conv_slot_stride;
      copy16(o + 64, reinterpret_cast<const uint8_t*>(ple));
      copy16(o + 80, reinterpret_cast<const uint8_t*>(ple + static_cast<int64_t>(g.ple_conv_rows - 1) * HS));
    }
    return;
  }

  if (arg == PROBE_GLOBAL) {
    uint8_t* o = out + PROBE_GLOBAL_OFF;
    const GlobalW& g = a.g;
    for (int r = tid; r < in.T; r += NTHREADS) {
      copy16(o + r * PROBE_ROW_BYTES, reinterpret_cast<const uint8_t*>(g.embed_tokens + static_cast<int64_t>(in.ids[r]) * HID));
      copy16(o + (TMAX + r) * PROBE_ROW_BYTES, g.ngram_table + static_cast<int64_t>(in.ids[r] % NGRAM_PROBE_ROWS) * PLE_TAB_COLS);
    }
  }
}

__device__ __forceinline__ void report_unknown(uint16_t id) {
  if (threadIdx.x == 0) atomicCAS(&g_q4_sync.error, 0u, ERR_UNKNOWN_PHASE | id);
}

// Each module's phases behind a call of its own: its registers are allocated apart from the step kernel's loop,
// which keeps the kernel itself free of a stack frame whatever a module inlines
__device__ __noinline__ void hc_phase(uint16_t id, const StepArgs& a, int layer, int arg) {
  PhaseSmem ps{g_q4_smem + PHASE_BEGIN};
  switch (id) {
    case PH_HC_ATTN_P1: q4_hc::hc_p1_run(a, layer, q4_hc::HC_ATTN, arg, ps); return;
    case PH_HC_ATTN_P2: q4_hc::hc_p2_run(a, layer, q4_hc::HC_ATTN, ps); return;
    case PH_HC_MLP_P1:  q4_hc::hc_p1_run(a, layer, q4_hc::HC_MLP, arg, ps);  return;
    case PH_HC_MLP_P2:  q4_hc::hc_p2_run(a, layer, q4_hc::HC_MLP, ps);  return;
    case PH_HC_FINAL_P1: q4_hc::hc_p1_run(a, layer, q4_hc::HC_FINAL, arg, ps); return;
    case PH_HC_FINAL_P2: q4_hc::hc_p2_run(a, layer, q4_hc::HC_FINAL, ps); return;
    case PH_PLE_KV:     q4_hc::ple_kv_run(a, ps);   return;
    case PH_PLE_GATE:   q4_hc::ple_gate_run(a, ps); return;
    case PH_PLE_CONV:   q4_hc::ple_conv_run(a);     return;
    default: return;
  }
}
__device__ __noinline__ void gdn_phase(uint16_t id, const StepArgs& a, int layer, int arg) {
  PhaseSmem ps{g_q4_smem + PHASE_BEGIN};
  Q4_GDN_PHASE(id, a, layer, arg, ps);
}
__device__ __noinline__ void qsa_phase(uint16_t id, const StepArgs& a, int layer, int arg) {
  PhaseSmem ps{g_q4_smem + PHASE_BEGIN};
  Q4_QSA_PHASE(id, a, layer, arg, ps);
}
__device__ __noinline__ void moe_phase(uint16_t id, const StepArgs& a, int layer, int arg) {
  PhaseSmem ps{g_q4_smem + PHASE_BEGIN};
  Q4_MOE_PHASE(id, a, layer, arg, ps);
}
// (false: the id is none of the head's phases)
__device__ __noinline__ bool head_phase(uint16_t id, const StepArgs& a, int layer, int arg) {
  PhaseSmem ps{g_q4_smem + PHASE_BEGIN};
  return Q4_HEAD_PHASE(id, a, layer, arg, ps);
}

struct Qwen4Dispatch {
  // Each phase ends with a proxy fence in every thread of every CTA, so the hand-off orders its generic shared accesses
  // against the next phase's bulk copies into the same bytes (and the reverse) whatever the module did on its exit.
  __device__ __forceinline__ static void run(uint16_t id, const StepArgs& a, int layer, int arg, PhaseSmem& ps) {
    dispatch(id, a, layer, arg, ps);
    fence_proxy_async();
  }

  __device__ __forceinline__ static void dispatch(uint16_t id, const StepArgs& a, int layer, int arg, PhaseSmem& ps) {
    (void)ps;
    switch (id) {
      case PH_NOP:
        return;
      case PH_PROBE:
        probe_run(a, layer, arg);
        return;
      case PH_HC_ATTN_P1:
      case PH_HC_ATTN_P2:
      case PH_HC_MLP_P1:
      case PH_HC_MLP_P2:
      case PH_HC_FINAL_P1:
      case PH_HC_FINAL_P2:
      case PH_PLE_KV:
      case PH_PLE_GATE:
      case PH_PLE_CONV:
        hc_phase(id, a, layer, arg);
        return;
      case PH_GDN_INPROJ:
      case PH_GDN_CORE:
      case PH_GDN_OUTPROJ:
        gdn_phase(id, a, layer, arg);
        return;
      case PH_QSA_QKV:
      case PH_QSA_SCORE:
      case PH_QSA_SELECT:
      case PH_QSA_ATTEND:
      case PH_QSA_O:
        qsa_phase(id, a, layer, arg);
        return;
      case PH_MOE_ROUTER:
      case PH_MOE_EXPERTS:
      case PH_MOE_ROUND:
        moe_phase(id, a, layer, arg);
        return;
      default:  // the head's phases, else an id no module implements
        if (!head_phase(id, a, layer, arg)) report_unknown(id);
        return;
    }
  }
};

}  // namespace q4_dispatch

namespace q4_unpack {

// (external linkage: a kernel's name, unlike an anonymous namespace's, does not depend on the source's path)
// A gather of fixed-size chunks, the same per expert: out[e][c] = src[e] at byte index[c] (Chunk: 8 or 2 bytes)
template <typename Chunk>
__global__ void unpack_chunks_kernel(const uint8_t* __restrict__ src, int64_t src_stride, const int32_t* __restrict__ index,
                                     int64_t chunks, int64_t experts, uint8_t* __restrict__ out, int64_t out_stride) {
  const int64_t total = experts * chunks, stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t e = i / chunks, c = i - e * chunks;
    const Chunk v = *reinterpret_cast<const Chunk*>(src + e * src_stride + __ldg(index + c));
    *reinterpret_cast<Chunk*>(out + e * out_stride + c * static_cast<int64_t>(sizeof(Chunk))) = v;
  }
}

}  // namespace q4_unpack

// ------------------------------------------------------------------------------------------------ host
namespace {

using q4::StepArgs;

constexpr uint32_t CLOCK_POLLS_MASK = 255u;  // wait_flag reads the clock once per 256 polls
constexpr size_t SYNC_ERROR_OFF = offsetof(q4::SyncState, error);

auto step_kernel = q4::q4_step_kernel<q4_dispatch::Qwen4Dispatch>;

void check_device_bytes(const torch::Tensor& t, size_t bytes, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kUInt8 && t.is_contiguous() &&
                  static_cast<size_t>(t.numel()) == bytes,
              what, ": a contiguous uint8 CUDA tensor of ", bytes, " bytes");
}

int64_t resident_ctas = 0;  // set by max_ctas(), which build_config() runs before any launch or graph capture

// The CTAs a cooperative launch can keep resident: one per SM at NTHREADS threads and SMEM_TOTAL dynamic smem
int64_t max_ctas() {
  int device = 0, sms = 0, per_sm = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  C10_CUDA_CHECK(cudaFuncSetAttribute(step_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, q4::SMEM_TOTAL));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, step_kernel, q4::NTHREADS, q4::SMEM_TOTAL));
  resident_ctas = std::min<int64_t>(static_cast<int64_t>(sms) * per_sm, q4::MAX_CTAS);
  return resident_ctas;
}

// One step: the cooperative launch of num_ctas CTAs on the current stream (capturable into a CUDA graph), over the
// device StepIn its args point at
void launch_step(torch::Tensor args, int64_t num_ctas) {
  check_device_bytes(args, sizeof(StepArgs), "args");
  const at::cuda::CUDAGuard guard(args.device());
  TORCH_CHECK(resident_ctas > 0, "launch_step: build_config() first (it sets the kernel's smem and resident CTAs)");
  TORCH_CHECK(num_ctas >= 1 && num_ctas <= resident_ctas, "num_ctas ", num_ctas, " not in [1, ", resident_ctas, "]");

  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(num_ctas));
  config.blockDim = dim3(q4::NTHREADS);
  config.dynamicSmemBytes = q4::SMEM_TOTAL;
  config.stream = at::cuda::getCurrentCUDAStream();
  config.attrs = &attribute;
  config.numAttrs = 1;
  const StepArgs* args_ptr = reinterpret_cast<const StepArgs*>(args.data_ptr());
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, step_kernel, args_ptr));
}

std::mutex host_registry_mutex;
std::unordered_map<const void*, size_t> host_registry;  // the host ranges this process registered: base -> bytes

// The device address of a host tensor's data: pinned (or already registered) memory's mapped address; on a GPU that
// reads pageable memory through the host's page tables (ATS: GB300, GB10) the host address itself; else its storage
// registered as mapped page-locked memory first (cudaHostRegister), for the kernel to read over UVA
int64_t host_uva_ptr(torch::Tensor t) {
  TORCH_CHECK(t.device().is_cpu(), "host_uva_ptr: a host tensor");
  void* device_ptr = nullptr;
  if (cudaHostGetDevicePointer(&device_ptr, t.data_ptr(), 0) == cudaSuccess) return reinterpret_cast<int64_t>(device_ptr);
  (void)cudaGetLastError();
  int device = 0, uses_host_page_tables = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&uses_host_page_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device));
  if (uses_host_page_tables) return reinterpret_cast<int64_t>(t.data_ptr());

  const void* base = t.storage().data();
  const size_t bytes = t.storage().nbytes();
  {
    const std::lock_guard<std::mutex> lock(host_registry_mutex);
    if (host_registry.find(base) == host_registry.end()) {
      C10_CUDA_CHECK(cudaHostRegister(const_cast<void*>(base), bytes, cudaHostRegisterMapped));
      host_registry.emplace(base, bytes);
    }
  }
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&device_ptr, t.data_ptr(), 0));
  return reinterpret_cast<int64_t>(device_ptr);
}

// A CUDA tensor over a host tensor's data through UVA (host_uva_ptr), holding the host tensor alive
torch::Tensor host_uva_view(torch::Tensor t) {
  TORCH_CHECK(t.is_contiguous(), "host_uva_view: a contiguous host tensor");
  void* device_ptr = reinterpret_cast<void*>(host_uva_ptr(t));
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  auto keep = new torch::Tensor(t);
  // the device given, not inferred: a pageable address read over ATS is no CUDA allocation torch could look up
  const torch::Device cuda(torch::kCUDA, static_cast<c10::DeviceIndex>(device));
  return at::for_blob(device_ptr, t.sizes())
      .options(t.options().device(cuda))
      .target_device(cuda)
      .deleter([keep](void*) { delete keep; })
      .make_tensor();
}

constexpr int UNPACK_THREADS = 256;
constexpr int UNPACK_BLOCKS_PER_SM = 8;

// (device) Rebuild a layer's experts in another layout from a uint8 [experts, bytes] tensor: out [experts, chunks *
// chunk_bytes] uint8 gets, per expert, the chunk at each byte offset of index (int32 [chunks]), on the current stream
void unpack_chunks(torch::Tensor src, torch::Tensor index, int64_t chunk_bytes, torch::Tensor out) {
  TORCH_CHECK(src.is_cuda() && src.scalar_type() == torch::kUInt8 && src.dim() == 2 && src.is_contiguous(),
              "unpack_chunks: src, a contiguous uint8 [experts, bytes] CUDA tensor");
  TORCH_CHECK(index.is_cuda() && index.scalar_type() == torch::kInt32 && index.dim() == 1 && index.is_contiguous(),
              "unpack_chunks: index, a contiguous int32 CUDA vector");
  TORCH_CHECK(chunk_bytes == 8 || chunk_bytes == 2, "unpack_chunks: chunks of 8 or 2 bytes");
  const int64_t experts = src.size(0), chunks = index.size(0);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kUInt8 && out.is_contiguous() &&
                  out.numel() == experts * chunks * chunk_bytes,
              "unpack_chunks: out, a contiguous uint8 CUDA tensor of experts * chunks * chunk_bytes bytes");
  TORCH_CHECK(src.size(1) % chunk_bytes == 0, "unpack_chunks: an expert's bytes, whole chunks");
  if (experts * chunks == 0) return;
  int device = 0, sms = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const int64_t needed = (experts * chunks + UNPACK_THREADS - 1) / UNPACK_THREADS;
  const int blocks = static_cast<int>(std::min<int64_t>(needed, static_cast<int64_t>(sms) * UNPACK_BLOCKS_PER_SM));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto* s = src.data_ptr<uint8_t>();
  const auto* idx = index.data_ptr<int32_t>();
  auto* o = out.data_ptr<uint8_t>();
  if (chunk_bytes == 8) {
    q4_unpack::unpack_chunks_kernel<uint2><<<blocks, UNPACK_THREADS, 0, stream>>>(s, src.size(1), idx, chunks, experts, o,
                                                                        chunks * chunk_bytes);
  } else {
    q4_unpack::unpack_chunks_kernel<uint16_t><<<blocks, UNPACK_THREADS, 0, stream>>>(s, src.size(1), idx, chunks, experts, o,
                                                                           chunks * chunk_bytes);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// (host) Waits until flags[slot] (pinned host memory PH_PREV writes once the ring slot is copied) equals seq, by acquire
// loads; false after wait_us
bool wait_flag(torch::Tensor flags, int64_t slot, int64_t seq, int64_t wait_us) {
  TORCH_CHECK(flags.is_pinned() && flags.scalar_type() == torch::kInt32 && slot >= 0 && slot < flags.numel(), "flags");
  const int32_t* p = flags.data_ptr<int32_t>() + slot;
  const int32_t target = static_cast<int32_t>(seq);
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0;; ++i) {
    if (__atomic_load_n(p, __ATOMIC_ACQUIRE) == target) return true;
    if ((i & CLOCK_POLLS_MASK) == CLOCK_POLLS_MASK) {
      if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(wait_us)) return false;
      std::this_thread::yield();
    }
  }
}

// The grid barrier's error word into out (pinned int32 [>= 1]) on the current stream, after the launches before it
// (capturable): the step checks it without synchronizing the device
void copy_errors(torch::Tensor out) {
  TORCH_CHECK(out.is_pinned() && out.scalar_type() == torch::kInt32 && out.numel() >= 1, "out: pinned int32");
  C10_CUDA_CHECK(cudaMemcpyFromSymbolAsync(out.data_ptr(), q4::g_q4_sync, sizeof(uint32_t), SYNC_ERROR_OFF,
                                           cudaMemcpyDeviceToHost, at::cuda::getCurrentCUDAStream()));
}

// (synchronizing) The grid barrier's state {error, counter, base_goal}; the error is cleared
std::vector<int64_t> sync_errors() {
  q4::SyncState state;
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(&state, q4::g_q4_sync, sizeof(state)));
  const uint32_t no_error = 0;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(q4::g_q4_sync, &no_error, sizeof(no_error), SYNC_ERROR_OFF));
  return {static_cast<int64_t>(state.error), static_cast<int64_t>(state.counter), static_cast<int64_t>(state.base_goal)};
}

// The draft's weight format: 0 bf16, 1 NVFP4 projections and LM head copy; the binder refuses a library of another one
constexpr int64_t DRAFT_FORMAT = Q4_DRAFT_NVFP4 ? 1 : 0;

// The architecture the build targets, as nvcc names its one target: 1030 (sm_103a), 1200 (sm_120a) or 1210 (sm_121a)
constexpr int64_t ARCH_CODE = __CUDA_ARCH_LIST__;

// What the binder checks against its recipe (the SM103 code path, an FP8 KV cache, the draft format, the tables in
// host memory, the target architecture), then the resident CTAs of this GPU
std::vector<int64_t> build_config() {
  return {Q4_ARCH_SM103, Q4_KV_FP8, DRAFT_FORMAT, Q4_HOST_TABLES, ARCH_CODE, max_ctas()};
}

// The bytes of each ScratchId, then of a GDN layer's running state (ssm_run)
std::vector<int64_t> scratch_plan() {
  return {static_cast<int64_t>(Q4_SCR_GEMV_BYTES), static_cast<int64_t>(Q4_SCR_HC_BYTES),
          static_cast<int64_t>(Q4_SCR_GDN_BYTES),  static_cast<int64_t>(Q4_SCR_MOE_BYTES),
          static_cast<int64_t>(Q4_SCR_QSA_BYTES),  static_cast<int64_t>(Q4_SCR_HEAD_BYTES),
          static_cast<int64_t>(Q4_GDN_RUN_BYTES)};
}

#define Q4_FIELD(S, f) s << #S "." #f "=" << offsetof(q4::S, f) << ";"
#define Q4_SIZE(S) s << #S "=" << sizeof(q4::S) << ";"

// The compiler's layout of the ABI structs: "Struct=size;Struct.field=offset;..." for step.py to check its packing
std::string abi_layout() {
  std::ostringstream s;
  Q4_SIZE(HcW);
  Q4_FIELD(HcW, hc_norm); Q4_FIELD(HcW, down_inject); Q4_FIELD(HcW, up); Q4_FIELD(HcW, has_inject);
  Q4_SIZE(GdnW);
  Q4_FIELD(GdnW, in_proj_qkvz); Q4_FIELD(GdnW, in_proj_ba); Q4_FIELD(GdnW, conv1d); Q4_FIELD(GdnW, A_log);
  Q4_FIELD(GdnW, dt_bias); Q4_FIELD(GdnW, norm); Q4_FIELD(GdnW, out_proj); Q4_FIELD(GdnW, ssm_run);
  Q4_FIELD(GdnW, conv_state_base); Q4_FIELD(GdnW, ssm_state_base); Q4_FIELD(GdnW, conv_slot_stride);
  Q4_FIELD(GdnW, ssm_slot_stride); Q4_FIELD(GdnW, conv_state_len); Q4_FIELD(GdnW, mamba_group);
  Q4_SIZE(QsaW);
  Q4_FIELD(QsaW, qkv); Q4_FIELD(QsaW, q_norm); Q4_FIELD(QsaW, k_norm); Q4_FIELD(QsaW, idx_q_norm);
  Q4_FIELD(QsaW, idx_k_norm); Q4_FIELD(QsaW, o_proj); Q4_FIELD(QsaW, kv_base); Q4_FIELD(QsaW, kv_stride_blk);
  Q4_FIELD(QsaW, kv_stride_tok); Q4_FIELD(QsaW, kv_stride_head); Q4_FIELD(QsaW, comp_base);
  Q4_FIELD(QsaW, comp_stride_blk); Q4_FIELD(QsaW, comp_stride_row); Q4_FIELD(QsaW, ring_base);
  Q4_FIELD(QsaW, ring_stride_blk); Q4_FIELD(QsaW, ring_stride_slot); Q4_FIELD(QsaW, block_size);
  Q4_FIELD(QsaW, ring_cap); Q4_FIELD(QsaW, kv_group); Q4_FIELD(QsaW, comp_group); Q4_FIELD(QsaW, ring_group);
  Q4_SIZE(MoeW);
  Q4_FIELD(MoeW, router); Q4_FIELD(MoeW, sg); Q4_FIELD(MoeW, se_gate_up); Q4_FIELD(MoeW, se_down);
  Q4_FIELD(MoeW, w13_weight); Q4_FIELD(MoeW, w13_scale); Q4_FIELD(MoeW, w2_weight); Q4_FIELD(MoeW, w2_scale);
  Q4_FIELD(MoeW, w13_scale_2); Q4_FIELD(MoeW, w2_scale_2); Q4_FIELD(MoeW, a13_scale); Q4_FIELD(MoeW, a2_scale);
  Q4_FIELD(MoeW, w13_up_first); Q4_FIELD(MoeW, packed_experts); Q4_FIELD(MoeW, scales2_sm103);
  Q4_SIZE(LayerTable);
  Q4_FIELD(LayerTable, kind); Q4_FIELD(LayerTable, attn_hc); Q4_FIELD(LayerTable, mlp_hc); Q4_FIELD(LayerTable, gdn);
  Q4_FIELD(LayerTable, qsa); Q4_FIELD(LayerTable, moe);
  Q4_SIZE(GlobalW);
  Q4_FIELD(GlobalW, embed_tokens); Q4_FIELD(GlobalW, lm_head); Q4_FIELD(GlobalW, final_mixer);
  Q4_FIELD(GlobalW, rope_cos_sin); Q4_FIELD(GlobalW, ple_kv); Q4_FIELD(GlobalW, ple_norm_key);
  Q4_FIELD(GlobalW, ple_norm_query); Q4_FIELD(GlobalW, ple_norm_conv); Q4_FIELD(GlobalW, ple_conv1d);
  Q4_FIELD(GlobalW, ple_conv_state_base); Q4_FIELD(GlobalW, ple_conv_slot_stride); Q4_FIELD(GlobalW, ple_conv_rows);
  Q4_FIELD(GlobalW, ple_mamba_group); Q4_FIELD(GlobalW, ngram_table); Q4_FIELD(GlobalW, ngram_consts);
  Q4_FIELD(GlobalW, ngram_weight_scale);
  Q4_SIZE(Nvfp4Mat);
  Q4_FIELD(Nvfp4Mat, codes); Q4_FIELD(Nvfp4Mat, scales); Q4_FIELD(Nvfp4Mat, bf16_w); Q4_FIELD(Nvfp4Mat, alpha);
  Q4_FIELD(Nvfp4Mat, inv_in_scale);
  Q4_SIZE(DraftLayerW);
  Q4_FIELD(DraftLayerW, in_norm); Q4_FIELD(DraftLayerW, post_norm); Q4_FIELD(DraftLayerW, q_norm);
  Q4_FIELD(DraftLayerW, k_norm); Q4_FIELD(DraftLayerW, base_a); Q4_FIELD(DraftLayerW, base_m);
  Q4_FIELD(DraftLayerW, kp_a); Q4_FIELD(DraftLayerW, kp_m); Q4_FIELD(DraftLayerW, qkv); Q4_FIELD(DraftLayerW, o_proj);
  Q4_FIELD(DraftLayerW, gate_up); Q4_FIELD(DraftLayerW, down); Q4_FIELD(DraftLayerW, cache_base);
  Q4_FIELD(DraftLayerW, cache_stride_blk); Q4_FIELD(DraftLayerW, cache_stride_tok);
  Q4_FIELD(DraftLayerW, cache_stride_head); Q4_FIELD(DraftLayerW, cache_is_fp8);
  Q4_SIZE(DraftTable);
  Q4_FIELD(DraftTable, layers); Q4_FIELD(DraftTable, fc); Q4_FIELD(DraftTable, ctx_kv);
  Q4_FIELD(DraftTable, draft_lm_head); Q4_FIELD(DraftTable, hsel_w); Q4_FIELD(DraftTable, hidden_norm);
  Q4_FIELD(DraftTable, final_norm); Q4_FIELD(DraftTable, pred_cb); Q4_FIELD(DraftTable, succ_cb);
  Q4_FIELD(DraftTable, cos_sin); Q4_FIELD(DraftTable, block_size); Q4_FIELD(DraftTable, kv_group);
  Q4_SIZE(Act);
  Q4_FIELD(Act, H); Q4_FIELD(Act, B_attn); Q4_FIELD(Act, B_moe); Q4_FIELD(Act, J_attn); Q4_FIELD(Act, J_moe);
  Q4_FIELD(Act, u_attn); Q4_FIELD(Act, u_moe); Q4_FIELD(Act, y); Q4_FIELD(Act, logits); Q4_FIELD(Act, aux);
  Q4_SIZE(BookTable);
  Q4_FIELD(BookTable, vllm_input_ids); Q4_FIELD(BookTable, vllm_positions); Q4_FIELD(BookTable, vllm_seq_lens);
  Q4_FIELD(BookTable, vllm_is_padding); Q4_FIELD(BookTable, last_sampled); Q4_FIELD(BookTable, draft_tokens_state);
  Q4_FIELD(BookTable, num_computed); Q4_FIELD(BookTable, all_token_ids); Q4_FIELD(BookTable, all_tok_stride);
  Q4_FIELD(BookTable, ngram_context_buf); Q4_FIELD(BookTable, ring_sampled); Q4_FIELD(BookTable, ring_num_sampled);
  Q4_FIELD(BookTable, ring_num_rejected); Q4_FIELD(BookTable, host_sampled); Q4_FIELD(BookTable, host_num_sampled);
  Q4_FIELD(BookTable, host_flags);
  Q4_SIZE(StepIn);
  Q4_FIELD(StepIn, T); Q4_FIELD(StepIn, L); Q4_FIELD(StepIn, ctx); Q4_FIELD(StepIn, mamba_block_size);
  Q4_FIELD(StepIn, bank); Q4_FIELD(StepIn, flags); Q4_FIELD(StepIn, req_idx); Q4_FIELD(StepIn, mrope_delta);
  Q4_FIELD(StepIn, ids); Q4_FIELD(StepIn, positions); Q4_FIELD(StepIn, ngram_ctx); Q4_FIELD(StepIn, block_tables);
  Q4_FIELD(StepIn, mamba_slots); Q4_FIELD(StepIn, mamba_bt); Q4_FIELD(StepIn, committed_ptr);
  Q4_FIELD(StepIn, gdn_committed_ptr); Q4_FIELD(StepIn, draft_logits_req);
  Q4_FIELD(StepIn, cached_cand_req); Q4_FIELD(StepIn, realized_scores_req); Q4_FIELD(StepIn, draft_tokens_out);
  Q4_FIELD(StepIn, seed_ptr); Q4_FIELD(StepIn, temperature); Q4_FIELD(StepIn, top_p); Q4_FIELD(StepIn, top_k);
  Q4_FIELD(StepIn, use_block_verif); Q4_FIELD(StepIn, ring_slot); Q4_FIELD(StepIn, book_on);
  Q4_FIELD(StepIn, prev_pack); Q4_FIELD(StepIn, prev_seq);
  Q4_SIZE(PhaseDesc);
  Q4_FIELD(PhaseDesc, id); Q4_FIELD(PhaseDesc, layer); Q4_FIELD(PhaseDesc, flags); Q4_FIELD(PhaseDesc, arg);
  Q4_SIZE(StepArgs);
  Q4_FIELD(StepArgs, in); Q4_FIELD(StepArgs, nphase); Q4_FIELD(StepArgs, phases); Q4_FIELD(StepArgs, layers);
  Q4_FIELD(StepArgs, g); Q4_FIELD(StepArgs, draft); Q4_FIELD(StepArgs, book); Q4_FIELD(StepArgs, act);
  Q4_FIELD(StepArgs, scratch);
  return s.str();
}

#undef Q4_FIELD
#undef Q4_SIZE

}  // namespace

// TORCH_LIBRARY pastes its namespace argument: this indirection expands Q4_OP_NAMESPACE first
#define Q4_TORCH_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)

Q4_TORCH_LIBRARY(Q4_OP_NAMESPACE, m) {
  m.def("launch_step", &launch_step);
  m.def("host_uva_ptr", &host_uva_ptr);
  m.def("host_uva_view", &host_uva_view);
  m.def("unpack_chunks", &unpack_chunks);
  m.def("wait_flag", &wait_flag);
  m.def("copy_errors", &copy_errors);
  m.def("sync_errors", &sync_errors);
  m.def("build_config", &build_config);
  m.def("scratch_plan", &scratch_plan);
  m.def("abi_layout", &abi_layout);
}
