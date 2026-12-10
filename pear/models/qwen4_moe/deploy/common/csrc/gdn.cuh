#pragma once
#include <cooperative_groups.h>
#include "gemv.cuh"
#include "runtime.cuh"

// Each deployment extension targets one SM. NVCC exposes its target list in both passes.
#ifndef Q4_ARCH_SM121
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1210
#define Q4_ARCH_SM121 1
#else
#define Q4_ARCH_SM121 0
#endif
#endif

namespace q4_attention {
using namespace q4;
constexpr size_t SMEM_LIMIT = 88 * 1024;

// The fused phase runs inside the step's cooperative launch. Publish async shared
// memory users before the next operation reuses the CTA arena.
__device__ __forceinline__ void phase_sync() {
  fence_proxy_async();
  cooperative_groups::this_grid().sync();
}

template <int K, bool FusedGdn = (K == HID)>
struct Projection {
  static constexpr int ROWS = 8, SLICE = HID;
  static constexpr int SLICES = K / SLICE, STAGES = 2;
  static_assert(K == HID || (K == GDN_CORE && K == QSA_OIN));
  // Keep distinct mbarrier addresses as the input and output phases reuse the weight tile.
  static constexpr int BAR_OFFSET = K == HID ? 0 : 1;
  static constexpr int LOCAL_CHANNELS = 1024, LOCAL_STRIDE = LOCAL_CHANNELS + 8;
  static constexpr int LOCAL_BYTES = TMAX * LOCAL_STRIDE * sizeof(bf16);
#if Q4_ARCH_SM103
  struct Ring {
    float red[2][NWARP][4][32];
  };
#else
  struct Ring {
    bf16 weight[STAGES][ROWS][SLICE + 8];
    float2 partial[2][NWARP][32];
    uint64_t barrier[STAGES + BAR_OFFSET];
  };
#endif
  // Every phase in the dispatcher uses the same allocation, including the input GEMV.
  union Storage {
    Ring ring;
    uint8_t phase[PHASE_SMEM_BYTES];
  };
  static_assert(sizeof(Storage) == PHASE_SMEM_BYTES && NWARP == 16 && ROWS == TMAX && (Q4_ARCH_SM103 || STAGES % SLICES == 0));

  static_assert(sizeof(Ring) + LOCAL_BYTES <= PHASE_SMEM_BYTES);
  __device__ static int tile_begin(int block, int tiles) { return block * tiles / gridDim.x; }

  __device__ __forceinline__ static void run(const bf16* x, const bf16* weights, int rows, int tokens,
                                            bf16* output, Storage& s, const bf16* gates = nullptr,
                                            bf16* ba = nullptr, bf16* window = nullptr, bf16* local_qkv = nullptr
#if Q4_ARCH_SM103
                                            , bool wait_u_attn = false
#endif
                                            ) {
    constexpr bool fused = FusedGdn;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int tiles = (rows + (fused ? GDN_BA : 0)) / ROWS;
    const int first = tile_begin(blockIdx.x, tiles), end = tile_begin(blockIdx.x + 1, tiles);
    if (first == end) return;
    // Each CTA convolves the QKV channels it projected. Spread those channels across the grid.
    const int conv_tiles = fused ? GDN_QKV / ROWS : 0;
    const int conv_first = tile_begin(blockIdx.x, conv_tiles);
    const int conv_end = tile_begin(blockIdx.x + 1, conv_tiles);
    auto row_start = [&](int tile) {
      if constexpr (fused) {
        int local = tile - first;
        return ROWS * (local < conv_end - conv_first ? conv_first + local : conv_tiles + tile - conv_end);
      }
      return ROWS * tile;
    };

#if Q4_ARCH_SM103
    static_assert(K == HID && HID == 2048);
    // Exact 8-row balanced partitioning across all 152 SMs (eliminates 20% 16-row tail skew on 12352 rows!)
    // while keeping 16-row MMA tiles with masked 8-row tail + 4 LDG.256 loads in flight per warp!
    const int g = lane >> 2, t = lane & 3;
    const int off0 = warp * 128 + 16 * t;
    const int off1 = off0 + 64;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const u64x4 zero256 = {0ull, 0ull, 0ull, 0ull};
    auto tile_ptr = [&](int r) -> const bf16* {
      return fused && r >= rows ? gates + static_cast<size_t>(r - rows) * K : weights + static_cast<size_t>(r) * K;
    };
    const int total8 = (rows + (fused ? GDN_BA : 0)) / 8;
    const int conv8 = fused ? GDN_QKV / 8 : 0;
    const int f8 = tile_begin(blockIdx.x, total8), e8 = tile_begin(blockIdx.x + 1, total8);
    if (f8 >= e8) return;
    const int cf8 = fused ? tile_begin(blockIdx.x, conv8) : 0;
    const int ce8 = fused ? tile_begin(blockIdx.x + 1, conv8) : 0;
    auto row8 = [&](int t8) -> int {
      if constexpr (fused) {
        const int loc = t8 - f8;
        return 8 * (loc < ce8 - cf8 ? cf8 + loc : conv8 + t8 - ce8);
      }
      return 8 * t8;
    };
    Ring& ring = s.ring;
    int local = 0;
    const int r0_init = row8(f8);
    const bool has1_init = f8 + 1 < e8;
    const int r1_init = has1_init ? row8(f8 + 1) : r0_init;
    // Park first 32 KB/SM (s0, s1 = 4.9 MB across 152 SMs) BEFORE waiting on DAG_U_ATTN,
    // keeping const m0, m1 inside the hot MMA loop (zero loop-carried PHI / schedule penalty!).
    u64x4 s0 = ldg256_ef(tile_ptr(r0_init) + static_cast<size_t>(g) * K + off0);
    u64x4 s1 = has1_init ? ldg256_ef(tile_ptr(r1_init) + static_cast<size_t>(g) * K + off0) : zero256;
    if (wait_u_attn) q4_dag_wait(DAG_U_ATTN);
    const bf16* xrow = x + static_cast<size_t>(g < tokens ? g : 0) * K;
    const uint4 x00 = g < tokens ? __ldcg(reinterpret_cast<const uint4*>(xrow + off0)) : zero4;
    const uint4 x01 = g < tokens ? __ldcg(reinterpret_cast<const uint4*>(xrow + off0 + 8)) : zero4;
    const uint4 x10 = g < tokens ? __ldcg(reinterpret_cast<const uint4*>(xrow + off1)) : zero4;
    const uint4 x11 = g < tokens ? __ldcg(reinterpret_cast<const uint4*>(xrow + off1 + 8)) : zero4;
    for (int t8 = f8; t8 < e8; t8 += 2, ++local) {
      const int ra = row8(t8);
      const bool has_b = t8 + 1 < e8;
      const int rb = has_b ? row8(t8 + 1) : ra;
      const u64x4 m0 = ldg256_ef(tile_ptr(ra) + static_cast<size_t>(g) * K + off1);
      const u64x4 m1 = has_b ? ldg256_ef(tile_ptr(rb) + static_cast<size_t>(g) * K + off1) : zero256;
      float c0[4] = {}, c1[4] = {};
      mma_bf16_k64(c0, c1, s0, s1, x00, x01);
      if (t8 + 2 < e8) {
        const int nra = row8(t8 + 2);
        const bool nhas_b = t8 + 3 < e8;
        const int nrb = nhas_b ? row8(t8 + 3) : nra;
        s0 = ldg256_ef(tile_ptr(nra) + static_cast<size_t>(g) * K + off0);
        s1 = nhas_b ? ldg256_ef(tile_ptr(nrb) + static_cast<size_t>(g) * K + off0) : zero256;
      }
      mma_bf16_k64(c0, c1, m0, m1, x10, x11);
#pragma unroll
      for (int i = 0; i < 4; ++i) ring.red[local & 1][warp][i][lane] = c0[i] + c1[i];
      __syncthreads();
      if (tid < 128) {
        const int i = tid >> 5, l = tid & 31;
        const int half = i >> 1;
        if (!half || has_b) {
          const int tok = 2 * (l & 3) + (i & 1);
          if (tok < tokens) {
            float sum = 0.f;
#pragma unroll
            for (int wp = 0; wp < NWARP; ++wp) sum += ring.red[local & 1][wp][i][l];
            const int r = (half ? rb : ra) + (l >> 2);
            bf16* dst = fused && r >= rows ? ba + static_cast<size_t>(tok) * GDN_BA + (r - rows)
                                           : output + static_cast<size_t>(tok) * rows + r;
            if (r < GDN_QKV) {
              if (local_qkv) dst = local_qkv + static_cast<size_t>(tok) * LOCAL_STRIDE + (r - cf8 * 8);
              else if (window) dst = window + static_cast<size_t>(tok) * GDN_QKV + r;
            }
            *dst = f2b(sum);
          }
        }
      }
    }
    __syncthreads();
    return;
#else
    constexpr int KW = SLICE / NWARP, STEPS = KW / 16;
    const int group = lane / 4, pair = 2 * (lane % 4);
    Ring& ring = s.ring;
    uint32_t bars = smem_u32(ring.barrier + BAR_OFFSET);
    if (!tid) {
#pragma unroll
      for (int i = 0; i < STAGES; ++i) mbar_init(bars + 8 * i, 1);
      mbar_fence_init();
    }
    fence_proxy_async();
    __syncthreads();
    auto issue = [&](int step, int slot) {
      const int r = row_start(first + step / SLICES);
      const bf16* src = fused && r >= rows ? gates + (r - rows) * K : weights + r * K;
      const uint32_t bar = bars + 8 * slot;
      if (!tid) mbar_expect_tx(bar, ROWS * SLICE * sizeof(bf16));
      if (tid < ROWS)
        bulk_g2s_pol(smem_u32(ring.weight[slot][tid]), src + tid * K + (step % SLICES) * SLICE,
                     SLICE * sizeof(bf16), bar, pol_evict_first());
    };
    const int steps = (end - first) * SLICES;
#pragma unroll
    for (int i = 0; i < STAGES; ++i)
      if (i < steps) issue(i, i);

    uint32_t x0[SLICES * STEPS], x1[SLICES * STEPS];
#pragma unroll
    for (int i = 0; i < SLICES * STEPS; ++i) {
      const bf16* v = x + min(group, tokens - 1) * K + (i / STEPS) * SLICE + warp * KW + (i % STEPS) * 16 + pair;
      x0[i] = *reinterpret_cast<const uint32_t*>(v);
      x1[i] = *reinterpret_cast<const uint32_t*>(v + 8);
    }

    for (int tile = first; tile < end; ++tile) {
      float acc[4] = {};
#pragma unroll
      for (int slice = 0; slice < SLICES; ++slice) {
        const int step = (tile - first) * SLICES + slice, slot = step % STAGES;
        mbar_wait(bars + 8 * slot, (step / STAGES) & 1);
        const uint32_t addr = smem_u32(&ring.weight[slot][lane % 8][warp * KW + 8 * ((lane / 8) & 1)]);
#pragma unroll
        for (int k = 0; k < STEPS; ++k) {
          uint32_t w[2];
          ldsm_x2(w, addr + k * 16 * sizeof(bf16));
          mma_bf16(acc, x0[slice * STEPS + k], 0, x1[slice * STEPS + k], 0, w[0], w[1]);
        }
      }
      int local = tile - first;
      ring.partial[local & 1][warp][lane] = make_float2(acc[0], acc[1]);
      fence_proxy_async();
      __syncthreads();
#pragma unroll
      for (int slice = 0; slice < SLICES; ++slice) {
        int step = local * SLICES + slice;
        if (step + STAGES < steps) issue(step + STAGES, step % STAGES);
      }
      if (!warp && group < tokens) {
        float2 sum = {};
#pragma unroll
        for (int w = 0; w < NWARP; ++w)
          sum = __fadd2_rn(sum, ring.partial[local & 1][w][lane]);
        int r = row_start(tile) + pair;
        bf16* dst = fused && r >= rows ? ba + group * GDN_BA + (r - rows) : output + group * rows + r;
        if (r < GDN_QKV) {
          if (local_qkv) dst = local_qkv + group * LOCAL_STRIDE + (r - conv_first * ROWS);
          else if (window) dst = window + group * GDN_QKV + r;
        }
        *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(sum.x, sum.y);
      }
    }
    q4_gemv::retire_stages(reinterpret_cast<uint8_t*>(ring.weight), min(steps, STAGES) * sizeof(ring.weight[0]));
    fence_proxy_async();
    __syncthreads();
    if (!tid) {
#pragma unroll
      for (int i = 0; i < STAGES; ++i) mbar_inval(bars + 8 * i);
    }
#endif
  }
};

// With 2048 output channels, fine-grained LDG.256 + BF16 MMA keeps all 152 SMs balanced on SM103.
template <>
struct Projection<GDN_CORE, false> {
  static constexpr int K = GDN_CORE;
  static constexpr int ROWS = 16, SLICE = HID / 2;
  static constexpr int SLICES = K / SLICE, STAGES = 2;
  static_assert(K == HID || (K == GDN_CORE && K == QSA_OIN));
  // Keep distinct mbarrier addresses as the input and output phases reuse the weight tile.
  static constexpr int BAR_OFFSET = K == HID ? 0 : 1;
#if Q4_ARCH_SM103
  struct Ring {
    bf16 x[TMAX][K + 8];
    float red[2][NWARP][4][32];
  };
#else
  struct Ring {
    bf16 weight[STAGES][ROWS][SLICE + 8];
    float4 partial[NWARP][32];
    uint64_t barrier[STAGES + BAR_OFFSET];
  };
#endif
  // Every phase in the dispatcher uses the same allocation, including the input GEMV.
  union Storage {
    Ring ring;
    uint8_t phase[PHASE_SMEM_BYTES];
  };
  static_assert(sizeof(Storage) == PHASE_SMEM_BYTES && NWARP == ROWS && sizeof(Ring) <= PHASE_SMEM_BYTES);

  __device__ static int tile_begin(int block, int tiles) { return block * tiles / gridDim.x; }

  __device__ __forceinline__ static void run(const bf16* x, const bf16* weights, int rows, int tokens,
                                            bf16* output, Storage& s, const bf16* gates = nullptr,
                                            bf16* ba = nullptr
#if Q4_ARCH_SM103
                                            , bool wait_core = false
#endif
                                            ) {
#if Q4_ARCH_SM103
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int units = rows / 2;
    const int r0 = 2 * tile_begin(blockIdx.x, units), r1 = 2 * tile_begin(blockIdx.x + 1, units);
    if (r0 >= r1) return;
    Ring& ring = s.ring;
    const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int wbase = warp * 256 + 16 * t;
    auto load_chunk = [&](int row, int bi) -> u64x4 {
      return row < r1 ? ldg256_ef(weights + static_cast<size_t>(row) * K + wbase + bi * 64) : zero;
    };
    // Park first 2 weight chunks (64 KB/SM = 50% of entire out_proj!) BEFORE waiting on DAG_ATTN_CORE
    // and staging ring.x so cold HBM weight latency overlaps GDN core / QSA attend tail!
    u64x4 s0 = load_chunk(r0 + g, 0);
    u64x4 s1 = load_chunk(r0 + g + 8, 0);
    u64x4 p0 = load_chunk(r0 + g, 1);
    u64x4 p1 = load_chunk(r0 + g + 8, 1);
    if (wait_core) q4_dag_wait(DAG_ATTN_CORE);
    constexpr int VECS = K / 8;
    for (int idx = tid; idx < tokens * VECS; idx += NTHREADS) {
      const int tok = idx / VECS, c = idx - tok * VECS;
      *reinterpret_cast<uint4*>(&ring.x[tok][c * 8]) = __ldcg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * K) + c);
    }
    __syncthreads();
    int local = 0;
    for (int row = r0; row < r1; row += 16, ++local) {
      if (local > 0) {
        s0 = load_chunk(row + g, 0);
        s1 = load_chunk(row + g + 8, 0);
        p0 = load_chunk(row + g, 1);
        p1 = load_chunk(row + g + 8, 1);
      }
      float c0[4] = {}, c1[4] = {};
      {
        const uint4 x0 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase]) : zero4;
        const uint4 x1 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase + 8]) : zero4;
        const u64x4 q0 = load_chunk(row + g, 2);
        const u64x4 q1 = load_chunk(row + g + 8, 2);
        mma_bf16_k64(c0, c1, s0, s1, x0, x1);
        s0 = q0;
        s1 = q1;
      }
      {
        const uint4 x0 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase + 64]) : zero4;
        const uint4 x1 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase + 72]) : zero4;
        const u64x4 q0 = load_chunk(row + g, 3);
        const u64x4 q1 = load_chunk(row + g + 8, 3);
        mma_bf16_k64(c0, c1, p0, p1, x0, x1);
        p0 = q0;
        p1 = q1;
      }
      {
        const uint4 x0 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase + 128]) : zero4;
        const uint4 x1 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase + 136]) : zero4;
        mma_bf16_k64(c0, c1, s0, s1, x0, x1);
      }
      {
        const uint4 x0 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase + 192]) : zero4;
        const uint4 x1 = g < tokens ? *reinterpret_cast<const uint4*>(&ring.x[g][wbase + 200]) : zero4;
        mma_bf16_k64(c0, c1, p0, p1, x0, x1);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) ring.red[local & 1][warp][i][lane] = c0[i] + c1[i];
      __syncthreads();
      if (tid < 128) {
        const int i = tid >> 5, l = tid & 31;
        const int row_off = (l >> 2) + 8 * (i >> 1), tok = 2 * (l & 3) + (i & 1);
        if (tok < tokens && row + row_off < r1) {
          float sum = 0.f;
#pragma unroll
          for (int wp = 0; wp < NWARP; ++wp) sum += ring.red[local & 1][wp][i][l];
          output[static_cast<size_t>(tok) * rows + row + row_off] = f2b(sum);
        }
      }
    }
    __syncthreads();
    return;
#else
    constexpr bool fused = K == HID;
    constexpr int KW = SLICE / NWARP, STEPS = KW / 16;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int group = lane / 4, pair = 2 * (lane % 4);
    const int tiles = (rows + (fused ? GDN_BA : 0)) / ROWS;
    const int first = tile_begin(blockIdx.x, tiles), end = tile_begin(blockIdx.x + 1, tiles);
    if (first == end) return;

    Ring& ring = s.ring;
    uint32_t bars = smem_u32(ring.barrier + BAR_OFFSET);
    if (!tid) {
#pragma unroll
      for (int i = 0; i < STAGES; ++i) mbar_init(bars + 8 * i, 1);
      mbar_fence_init();
    }
    fence_proxy_async();
    __syncthreads();
    auto issue = [&](int step, int slot) {
      const int r = ROWS * (first + step / SLICES);
      const bf16* src = fused && r >= rows ? gates + (r - rows) * K : weights + r * K;
      const uint32_t bar = bars + 8 * slot;
      if (!tid) mbar_expect_tx(bar, ROWS * SLICE * sizeof(bf16));
      if (!lane)
        bulk_g2s_pol(smem_u32(ring.weight[slot][warp]), src + warp * K + (step % SLICES) * SLICE,
                     SLICE * sizeof(bf16), bar, pol_evict_first());
    };
    const int steps = (end - first) * SLICES;
#pragma unroll
    for (int i = 0; i < STAGES; ++i)
      if (i < steps) issue(i, i);

    uint32_t x0[SLICES * STEPS], x1[SLICES * STEPS];
#pragma unroll
    for (int i = 0; i < SLICES * STEPS; ++i) {
      const bf16* v = x + min(group, tokens - 1) * K + (i / STEPS) * SLICE + warp * KW + (i % STEPS) * 16 + pair;
      x0[i] = *reinterpret_cast<const uint32_t*>(v);
      x1[i] = *reinterpret_cast<const uint32_t*>(v + 8);
    }

    for (int tile = first; tile < end; ++tile) {
      float acc[4] = {};
#pragma unroll
      for (int slice = 0; slice < SLICES; ++slice) {
        const int step = (tile - first) * SLICES + slice, slot = step % STAGES;
        mbar_wait(bars + 8 * slot, (step / STAGES) & 1);
        const uint32_t addr = smem_u32(&ring.weight[slot][lane % 8 + 8 * ((lane / 8) & 1)][warp * KW + 8 * (lane / 16)]);
#pragma unroll
        for (int k = 0; k < STEPS; ++k) {
          uint32_t w[4];
          ldsm_x4(w, addr + k * 16 * sizeof(bf16));
          mma_bf16(acc, w[0], w[1], w[2], w[3], x0[slice * STEPS + k], x1[slice * STEPS + k]);
        }
        if (slice == SLICES - 1) ring.partial[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        fence_proxy_async();
        __syncthreads();
        if (step + STAGES < steps) issue(step + STAGES, slot);
      }

      const int token = pair + (warp & 1);
      if (warp < 4 && token < tokens) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < NWARP; ++w) sum += reinterpret_cast<const float*>(&ring.partial[w][lane])[warp];
        int r = ROWS * tile + group + 8 * (warp / 2);
        if (fused && r >= rows) ba[token * GDN_BA + r - rows] = f2b(sum);
        else output[token * rows + r] = f2b(sum);
      }
      if (tile + 1 == end) {
        q4_gemv::retire_stages(reinterpret_cast<uint8_t*>(ring.weight), min(steps, STAGES) * sizeof(ring.weight[0]));
        fence_proxy_async();
      }
      __syncthreads();
    }
    if (!tid) {
#pragma unroll
      for (int i = 0; i < STAGES; ++i) mbar_inval(bars + 8 * i);
    }
#endif
  }
};

__device__ inline float sigmoid(float x) {
#if Q4_ARCH_SM103
  float e;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
  return __frcp_rn(1.f + e);
#else
  return 1.f / (1.f + expf(-x));
#endif
}
}  // namespace q4_attention

namespace q4_gdn {
using namespace q4;
using q4_attention::Projection;
using q4_attention::sigmoid;

constexpr int QK = GDN_QK_HEADS * GDN_HD;
constexpr int HISTORY = GDN_CONV - 1;
constexpr float EPS = 1.e-6f;
struct Scratch {
  bf16 qkvz[TMAX][GDN_QKVZ];
  bf16 ba[TMAX][GDN_BA];
  bf16 conv[TMAX][GDN_QKV];
  bf16 o[TMAX][GDN_CORE];
  uint32_t arrivals[GDN_V_HEADS];
};
struct Record {
  float delta[TMAX][GDN_CORE];
  float key[TMAX][QK];
  float decay[TMAX][GDN_V_HEADS];
  bf16 window[TMAX + HISTORY][GDN_QKV];
};
struct State {
  float initial[GDN_CORE][GDN_HD];
  Record bank[2];
};
constexpr size_t SCRATCH_BYTES = sizeof(Scratch);
constexpr size_t STATE_BYTES = sizeof(State);

__device__ inline void inproj(const StepArgs& a, int layer, PhaseSmem ps, bool direct
#if Q4_ARCH_SM103
                              , bool wait_u_attn = false
#endif
                              ) {
  const StepIn& in = *a.in;
  const GdnW& w = a.layers[layer].gdn;
  auto& s = *static_cast<Scratch*>(a.scratch[SCR_GDN]);
  auto& state = *reinterpret_cast<State*>(w.ssm_run);
  if (blockIdx.x == 0 && threadIdx.x < GDN_V_HEADS) s.arrivals[threadIdx.x] = 0;
  using P = Projection<HID>;
  // One non-convolution tile per CTA covers independent rounding of both tile ranges.
  static_assert(MAX_CTAS <= (GDN_QKVZ - GDN_QKV + GDN_BA) / P::ROWS);
  auto& record = state.bank[1 - in.bank];
  int first_channel = P::ROWS * P::tile_begin(blockIdx.x, GDN_QKV / P::ROWS);
  int end = P::ROWS * P::tile_begin(blockIdx.x + 1, GDN_QKV / P::ROWS);
  // The tail of the arena holds this CTA's raw QKV until convolution. On a grid of so few CTAs
  // that one owns more channels than the tail holds, the CTA uses the global window instead.
  bf16* local_qkv = end - first_channel <= P::LOCAL_CHANNELS
                        ? reinterpret_cast<bf16*>(ps.base + PHASE_SMEM_BYTES - P::LOCAL_BYTES)
                        : nullptr;
#if Q4_ARCH_SM103
  bool first = in.flags & 1;
  int read_slot = in.mamba_slots[w.mamba_group][0], write_slot = in.mamba_slots[w.mamba_group][1];
  int accepted = first ? 0 : *in.gdn_committed_ptr;
  const bf16* history = first ? w.conv_state_base + read_slot * w.conv_slot_stride
                              : state.bank[in.bank].window[accepted];
  if (threadIdx.x == 0 && end > first_channel) {
    prefetch_l2_pol(w.conv1d + first_channel * GDN_CONV, (end - first_channel) * GDN_CONV * sizeof(bf16), pol_evict_last());
    for (int ht = 0; ht < HISTORY; ++ht)
      prefetch_l2_pol(history + ht * GDN_QKV + first_channel, (end - first_channel) * sizeof(bf16), pol_evict_last());
  }
  P::run(a.act.u_attn, w.in_proj_qkvz, GDN_QKVZ, in.T, s.qkvz[0], *reinterpret_cast<P::Storage*>(ps.base),
         w.in_proj_ba, s.ba[0], direct ? record.window[HISTORY] : nullptr, local_qkv, wait_u_attn);
#else
  P::run(a.act.u_attn, w.in_proj_qkvz, GDN_QKVZ, in.T, s.qkvz[0], *reinterpret_cast<P::Storage*>(ps.base),
         w.in_proj_ba, s.ba[0], direct ? record.window[HISTORY] : nullptr, local_qkv);
#endif
  __syncthreads();
#if !Q4_ARCH_SM103
  bool first = in.flags & 1;
  int read_slot = in.mamba_slots[w.mamba_group][0], write_slot = in.mamba_slots[w.mamba_group][1];
  int accepted = first ? 0 : *in.gdn_committed_ptr;
  const bf16* history = first ? w.conv_state_base + read_slot * w.conv_slot_stride
                              : state.bank[in.bank].window[accepted];
#endif
  bf16* slot = w.conv_state_base + write_slot * w.conv_slot_stride;

  constexpr int WIDTH = 128, VECS = WIDTH / 8;
  struct ConvTile {
    __nv_bfloat162 coeff[GDN_CONV][WIDTH / 2];
    uint4 window[HISTORY + TMAX][VECS];
  };
  static_assert(GDN_CONV == 4 && sizeof(ConvTile) + P::LOCAL_BYTES <= PHASE_SMEM_BYTES);
  auto& tile = *reinterpret_cast<ConvTile*>(ps.base);
  int limit = min(w.conv_state_len, HISTORY + in.T - 1);
  int tid = threadIdx.x;
  for (int base = first_channel; base < end; base += WIDTH) {
    int vecs = min(WIDTH, end - base) / 8;
    if (tid < 4 * vecs) {
      uint4 words = reinterpret_cast<const uint4*>(w.conv1d + base * GDN_CONV)[tid];
      bf16 w[2][GDN_CONV];
      __builtin_memcpy(w, &words, sizeof(w));
#pragma unroll
      for (int j = 0; j < GDN_CONV; ++j) tile.coeff[j][tid] = __halves2bfloat162(w[0][j], w[1][j]);
    }
    if (tid < (HISTORY + in.T) * vecs) {
      int t = tid / vecs, v = tid % vecs, c = base + 8 * v;
      const bf16* src = t < HISTORY ? history + t * GDN_QKV + c : &s.qkvz[t - HISTORY][c];
      if (direct && t >= HISTORY) src = &record.window[t][c];
      uint4 data;
      if (local_qkv && t >= HISTORY) {
        data = *reinterpret_cast<const uint4*>(local_qkv + (t - HISTORY) * P::LOCAL_STRIDE + (c - first_channel));
        if (!direct) *reinterpret_cast<uint4*>(&s.qkvz[t - HISTORY][c]) = data;
      } else if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        data = *reinterpret_cast<const uint4*>(src);
      } else {
        __builtin_memcpy(&data, src, sizeof(data));
      }
      tile.window[t][v] = data;
      if (local_qkv || !direct || t < HISTORY) *reinterpret_cast<uint4*>(&record.window[t][c]) = data;
    }
    __syncthreads();
    if (tid < limit * vecs) {
      int t = tid / vecs, v = tid % vecs;
      bf16* dst = slot + t * GDN_QKV + base + 8 * v;
      uint4 data = tile.window[t + 1][v];
      if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) *reinterpret_cast<uint4*>(dst) = data;
      else __builtin_memcpy(dst, &data, sizeof(data));
    }
    if (tid < in.T * vecs * 4) {
      int t = tid / (vecs * 4), pair = tid % (vecs * 4);
      float2 sum = {};
#pragma unroll
      for (int j = 0; j < GDN_CONV; ++j) {
        __nv_bfloat162 x = reinterpret_cast<const __nv_bfloat162*>(tile.window[t + j])[pair];
        sum = __fadd2_rn(sum, __bfloat1622float2(__hmul2(tile.coeff[j][pair], x)));
      }
      uint32_t y = pack_bf16x2(sum.x * sigmoid(sum.x), sum.y * sigmoid(sum.y));
      unsigned mask = __activemask();
      uint4 y4 = make_uint4(__shfl_sync(mask, y, 0, 4), __shfl_sync(mask, y, 1, 4),
                            __shfl_sync(mask, y, 2, 4), __shfl_sync(mask, y, 3, 4));
      if (pair % 4 == 0) *reinterpret_cast<uint4*>(&s.conv[t][base + 2 * pair]) = y4;
    }
    __syncthreads();
  }
}

// On Spark one warp advances two rows with the same key. Desktop and GB300 warps split a row's columns.
constexpr bool PAIRED_ROWS = Q4_ARCH_SM121;
constexpr int BLOCK_ROWS = 32, ROW_LANES = PAIRED_ROWS ? NTHREADS / NWARP : NTHREADS / BLOCK_ROWS;
constexpr int PAIR_STRIDE = PAIRED_ROWS ? NWARP * GDN_HD : (Q4_ARCH_SM103 ? 4 : GDN_HD / 2);

__device__ inline float2 broadcast(float x) { return make_float2(x, x); }

__device__ inline float2 key_pair(const float* key) {
  if constexpr (PAIRED_ROWS) return broadcast(key[0]);
  return make_float2(key[0], key[PAIR_STRIDE]);
}

__device__ inline float2 state_dot(const float2 (&v)[4], const float2 (&k)[4]) {
  float2 partial = {};
#pragma unroll
  for (int j = 0; j < 4; ++j) partial = __ffma2_rn(v[j], k[j], partial);
  if constexpr (PAIRED_ROWS) {
#pragma unroll
    for (int offset = ROW_LANES / 2; offset; offset /= 2) {
      float2 peer = make_float2(__shfl_xor_sync(0xffffffffu, partial.x, offset),
                                __shfl_xor_sync(0xffffffffu, partial.y, offset));
      partial = __fadd2_rn(partial, peer);
    }
    return partial;
  }
  float sum = partial.x + partial.y;
#pragma unroll
  for (int offset = ROW_LANES / 2; offset; offset /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, offset, ROW_LANES);
  return broadcast(sum);
}

__device__ inline float4 load_state_row(const float* src) {
  if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) return *reinterpret_cast<const float4*>(src);
  return make_float4(src[0], src[1], src[2], src[3]);
}

constexpr int ROW_GROUPS = GDN_HD / BLOCK_ROWS;
constexpr uint32_t HEAD_READY = 2 * ROW_GROUPS;

struct CoreTile {
  float q[TMAX][GDN_HD], k[TMAX][GDN_HD];
  float decay[TMAX], beta[TMAX], history_key[TMAX][GDN_HD], history_decay[TMAX];
  float value[TMAX][BLOCK_ROWS], history_delta[TMAX][BLOCK_ROWS];
  alignas(16) bf16 out[TMAX][BLOCK_ROWS];
  float delta[TMAX][BLOCK_ROWS];
#if Q4_ARCH_SM103
  float kq[TMAX];
#endif
  const float* volatile initial;
  float* volatile result;
  float* volatile boundary;  // the slot of the Mamba block the step completes, when it is not the write slot
  bool last;
};

template <bool Publish = false>
__device__ __noinline__ void core(const StepArgs& a, int layer, PhaseSmem ps
#if Q4_ARCH_SM103
                            , bool wait_inproj = false, bool sig_core = false
#endif
                            ) {
  const StepIn& in = *a.in;
  const GdnW& w = a.layers[layer].gdn;
  auto& s = *static_cast<Scratch*>(a.scratch[SCR_GDN]);
  auto& state = *reinterpret_cast<State*>(w.ssm_run);
  auto& prev = state.bank[in.bank];
  auto& next = state.bank[1 - in.bank];
  bool first = in.flags & 1;
  int count = first ? 0 : *in.gdn_committed_ptr;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  // The token whose state vLLM's slots keep: the last one of the Mamba block the step starts in when the step
  // reaches it (a later request sharing the prefix resumes from that block's slot), else the step's last.
  const int boundary_token = in.mamba_block_size > 0 ? in.mamba_block_size - 1 - in.ctx % in.mamba_block_size : -1;
  const bool has_boundary = boundary_token >= 0 && boundary_token < in.T;
  const int stored_token = has_boundary ? boundary_token : in.T - 1;
  auto& tile = *reinterpret_cast<CoreTile*>(ps.base);
  if (!threadIdx.x) {
    tile.initial = first ? w.ssm_state_base + in.mamba_slots[w.mamba_group][0] * w.ssm_slot_stride
                         : state.initial[0];
    tile.result = w.ssm_state_base + in.mamba_slots[w.mamba_group][1] * w.ssm_slot_stride;
    tile.boundary = nullptr;
    if (has_boundary && in.mamba_bt[w.mamba_group] != nullptr) {
      const int boundary_slot = in.mamba_bt[w.mamba_group][(in.ctx + boundary_token) / in.mamba_block_size];
      if (boundary_slot != in.mamba_slots[w.mamba_group][1])
        tile.boundary = w.ssm_state_base + static_cast<int64_t>(boundary_slot) * w.ssm_slot_stride;
    }
  }
  static_assert(GDN_HD == 4 * 32 && GDN_HD % BLOCK_ROWS == 0 && NWARP == 2 * TMAX);
  if constexpr (!PAIRED_ROWS) __syncthreads();
  for (int base = blockIdx.x * BLOCK_ROWS; base < GDN_CORE; base += gridDim.x * BLOCK_ROWS) {
    int hv = base / GDN_HD, hq = hv >> 1;
    const int row = threadIdx.x / ROW_LANES;
    const int col = (Q4_ARCH_SM103 ? 8 : 4) * (threadIdx.x % ROW_LANES);
    const int second = PAIRED_ROWS ? row + NWARP : row;
    const int offset = (base + row) * GDN_HD + col;
    float2 state_pair[4];
    auto load_initial = [&]() {
      const float* initial = tile.initial + offset;
#if Q4_ARCH_SM103
      float lo[4], hi[4];
      if ((reinterpret_cast<uintptr_t>(initial) & 31) == 0) {
        const u64x4 v = ldg256_el(initial);
        __builtin_memcpy(lo, &v.a, 16);
        __builtin_memcpy(hi, &v.c, 16);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) { lo[j] = initial[j]; hi[j] = initial[4 + j]; }
      }
      state_pair[0] = make_float2(lo[0], hi[0]);
      state_pair[1] = make_float2(lo[1], hi[1]);
      state_pair[2] = make_float2(lo[2], hi[2]);
      state_pair[3] = make_float2(lo[3], hi[3]);
#else
      float4 lo = load_state_row(initial), hi = load_state_row(initial + PAIR_STRIDE);
      state_pair[0] = make_float2(lo.x, hi.x);
      state_pair[1] = make_float2(lo.y, hi.y);
      state_pair[2] = make_float2(lo.z, hi.z);
      state_pair[3] = make_float2(lo.w, hi.w);
#endif
    };
    if constexpr (!PAIRED_ROWS) load_initial();
#if Q4_ARCH_SM103
    // Overlap vectorized float4 previous-step history loads (prev.key / prev.decay / prev.delta) + load_initial()
    // with straggler inproj CTAs BEFORE waiting on DAG_INPROJ_DONE!
    if (count > 0) {
      for (int i = threadIdx.x; i < count * (GDN_HD / 4); i += NTHREADS) {
        const int tok = i / (GDN_HD / 4), v = i % (GDN_HD / 4);
        *reinterpret_cast<float4*>(&tile.history_key[tok][v * 4]) =
            *reinterpret_cast<const float4*>(&prev.key[tok][hq * GDN_HD + v * 4]);
      }
      if (threadIdx.x < count) tile.history_decay[threadIdx.x] = prev.decay[threadIdx.x][hv];
      if (threadIdx.x < count * (BLOCK_ROWS / 4)) {
        const int tok = threadIdx.x / (BLOCK_ROWS / 4), v = threadIdx.x % (BLOCK_ROWS / 4);
        *reinterpret_cast<float4*>(&tile.history_delta[tok][v * 4]) =
            *reinterpret_cast<const float4*>(&prev.delta[tok][base + v * 4]);
      }
    }
    if (wait_inproj && base == blockIdx.x * BLOCK_ROWS) q4_dag_wait(DAG_INPROJ_DONE);

    // Parallel-warp prologue (from Track 2): warps 0..7 normalize BOTH q & k and precompute <q, k> in registers,
    // while warp 8 computes decay/beta and warp 9 loads tile.value via vectorized uint4 simultaneously!
    if (warp < in.T) {
      const int c0 = lane * 4;
      const uint2 qv = *reinterpret_cast<const uint2*>(&s.conv[warp][hq * GDN_HD + c0]);
      const uint2 kv = *reinterpret_cast<const uint2*>(&s.conv[warp][QK + hq * GDN_HD + c0]);
      const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
      const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
      const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
      const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
      const float qsum = fmaf(q01.x, q01.x, fmaf(q01.y, q01.y, fmaf(q23.x, q23.x, q23.y * q23.y)));
      const float ksum = fmaf(k01.x, k01.x, fmaf(k01.y, k01.y, fmaf(k23.x, k23.x, k23.y * k23.y)));
      const float qscale = rsqrtf(warp_sum(qsum) + EPS) * rsqrtf(float(GDN_HD));
      const float kscale = rsqrtf(warp_sum(ksum) + EPS);
      const float4 qo = make_float4(q01.x * qscale, q01.y * qscale, q23.x * qscale, q23.y * qscale);
      const float4 ko = make_float4(k01.x * kscale, k01.y * kscale, k23.x * kscale, k23.y * kscale);
      *reinterpret_cast<float4*>(&tile.q[warp][c0]) = qo;
      *reinterpret_cast<float4*>(&tile.k[warp][c0]) = ko;
      if (base % (2 * GDN_HD) == 0) *reinterpret_cast<float4*>(&next.key[warp][hq * GDN_HD + c0]) = ko;
      const float kqp = fmaf(qo.x, ko.x, fmaf(qo.y, ko.y, fmaf(qo.z, ko.z, qo.w * ko.w)));
      const float kq_tot = warp_sum(kqp);
      if (lane == 0) tile.kq[warp] = kq_tot;
    } else if (warp == 8) {
      if (lane < in.T) {
        const float dt = b2f(s.ba[lane][GDN_V_HEADS + hv]) + b2f(w.dt_bias[hv]);
        const float sp = dt > 20.f ? dt : __logf(1.f + __expf(dt));
        const float decay = __expf(-__expf(w.A_log[hv]) * sp);
        tile.decay[lane] = decay;
        tile.beta[lane] = sigmoid(b2f(s.ba[lane][hv]));
        if (base % GDN_HD == 0) next.decay[lane][hv] = decay;
      }
    } else if (warp == 9) {
      if (lane < in.T * (BLOCK_ROWS / 8)) {
        const int tok = lane / (BLOCK_ROWS / 8), v = lane % (BLOCK_ROWS / 8);
        const uint4 cv = *reinterpret_cast<const uint4*>(&s.conv[tok][2 * QK + base + v * 8]);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.y));
        const float2 f45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.z));
        const float2 f67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv.w));
        *reinterpret_cast<float4*>(&tile.value[tok][v * 8]) = make_float4(f01.x, f01.y, f23.x, f23.y);
        *reinterpret_cast<float4*>(&tile.value[tok][v * 8 + 4]) = make_float4(f45.x, f45.y, f67.x, f67.y);
      }
    }
    __syncthreads();
#else
    int t = warp / 2;
    if (t < in.T) {
      bool key = warp & 1;
      float x[4], sum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[j] = b2f(s.conv[t][int(key) * QK + hq * GDN_HD + j * 32 + lane]);
        sum = fmaf(x[j], x[j], sum);
      }
      float scale = rsqrtf(warp_sum(sum) + EPS);
      if (!key) scale *= rsqrtf(float(GDN_HD));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int col = j * 32 + lane;
        float val = x[j] * scale;
        (key ? tile.k[t] : tile.q[t])[col] = val;
        if (key && base % (2 * GDN_HD) == 0) next.key[t][hq * GDN_HD + col] = val;
      }
    }
    if (threadIdx.x < in.T) {
      int token = threadIdx.x;
      float dt = b2f(s.ba[token][GDN_V_HEADS + hv]) + b2f(w.dt_bias[hv]);
      float decay = expf(-expf(w.A_log[hv]) * (dt > 20.f ? dt : log1pf(expf(dt))));
      tile.decay[token] = decay;
      tile.beta[token] = sigmoid(b2f(s.ba[token][hv]));
      if (base % GDN_HD == 0) next.decay[token][hv] = decay;
    }
    for (int i = threadIdx.x; i < count * GDN_HD; i += NTHREADS)
      tile.history_key[i / GDN_HD][i % GDN_HD] = prev.key[i / GDN_HD][hq * GDN_HD + i % GDN_HD];
    if (threadIdx.x < count) tile.history_decay[threadIdx.x] = prev.decay[threadIdx.x][hv];
    for (int i = threadIdx.x; i < max(in.T, count) * BLOCK_ROWS; i += NTHREADS) {
      int token = i / BLOCK_ROWS, r = i % BLOCK_ROWS;
      if (token < in.T) tile.value[token][r] = b2f(s.conv[token][2 * QK + base + r]);
      if (token < count) tile.history_delta[token][r] = prev.delta[token][base + r];
    }
    __syncthreads();
#endif

    if constexpr (PAIRED_ROWS) load_initial();
    auto store_rows = [&](float* dst, bool streaming) {
#if Q4_ARCH_SM103
      if ((reinterpret_cast<uintptr_t>(dst) & 31) == 0) {
        float lo[4] = {state_pair[0].x, state_pair[1].x, state_pair[2].x, state_pair[3].x};
        float hi[4] = {state_pair[0].y, state_pair[1].y, state_pair[2].y, state_pair[3].y};
        u64x4 v;
        __builtin_memcpy(&v.a, lo, 16);
        __builtin_memcpy(&v.c, hi, 16);
        if (streaming) stg256_ef(dst, v);
        else stg256_el(dst, v);
        return;
      }
#endif
      if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        float4 lo = make_float4(state_pair[0].x, state_pair[1].x, state_pair[2].x, state_pair[3].x);
        float4 hi = make_float4(state_pair[0].y, state_pair[1].y, state_pair[2].y, state_pair[3].y);
        if (streaming) {
          asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" ::
                       "l"(dst), "f"(lo.x), "f"(lo.y), "f"(lo.z), "f"(lo.w) : "memory");
          asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" ::
                       "l"(dst + PAIR_STRIDE), "f"(hi.x), "f"(hi.y), "f"(hi.z), "f"(hi.w) : "memory");
        } else {
          *reinterpret_cast<float4*>(dst) = lo;
          *reinterpret_cast<float4*>(dst + PAIR_STRIDE) = hi;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dst[j] = state_pair[j].x;
          dst[PAIR_STRIDE + j] = state_pair[j].y;
        }
      }
    };
    for (int i = 0; i < count; ++i) {
      float2 decay = broadcast(tile.history_decay[i]);
      float2 delta = make_float2(tile.history_delta[i][row], tile.history_delta[i][second]);
#if Q4_ARCH_SM103
      const float4 hk0 = *reinterpret_cast<const float4*>(&tile.history_key[i][col]);
      const float4 hk1 = *reinterpret_cast<const float4*>(&tile.history_key[i][col + 4]);
      const float2 hk[4] = {make_float2(hk0.x, hk1.x), make_float2(hk0.y, hk1.y),
                            make_float2(hk0.z, hk1.z), make_float2(hk0.w, hk1.w)};
#pragma unroll
      for (int j = 0; j < 4; ++j)
        state_pair[j] = __ffma2_rn(delta, hk[j], __fmul2_rn(state_pair[j], decay));
#else
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 key = key_pair(&tile.history_key[i][col + j]);
        state_pair[j] = __ffma2_rn(delta, key, __fmul2_rn(state_pair[j], decay));
      }
#endif
    }
    // Zero accepted tokens leave the in-place replay snapshot unchanged.
    if (first || count) store_rows(&state.initial[base + row][col], false);

    for (int i = 0; i < in.T; ++i) {
      float2 decay = broadcast(tile.decay[i]);
#if Q4_ARCH_SM103
      // Zero-spill bilinear fused recurrence (from Track 2): compute <S', k> and <S', q> with interleaved shuffles,
      // then out = fmaf(delta, <k, q>, <S', q>)!
      float2 key[4];
      const float4 k0 = *reinterpret_cast<const float4*>(&tile.k[i][col]);
      const float4 k1 = *reinterpret_cast<const float4*>(&tile.k[i][col + 4]);
      key[0] = make_float2(k0.x, k1.x);
      key[1] = make_float2(k0.y, k1.y);
      key[2] = make_float2(k0.z, k1.z);
      key[3] = make_float2(k0.w, k1.w);
      float2 pk = {};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        state_pair[j] = __fmul2_rn(state_pair[j], decay);
        pk = __ffma2_rn(state_pair[j], key[j], pk);
      }
      const float4 q0 = *reinterpret_cast<const float4*>(&tile.q[i][col]);
      const float4 q1 = *reinterpret_cast<const float4*>(&tile.q[i][col + 4]);
      float2 pq = __ffma2_rn(state_pair[0], make_float2(q0.x, q1.x), make_float2(0.f, 0.f));
      pq = __ffma2_rn(state_pair[1], make_float2(q0.y, q1.y), pq);
      pq = __ffma2_rn(state_pair[2], make_float2(q0.z, q1.z), pq);
      pq = __ffma2_rn(state_pair[3], make_float2(q0.w, q1.w), pq);
      float sk = pk.x + pk.y, sq = pq.x + pq.y;
#pragma unroll
      for (int off = ROW_LANES / 2; off; off /= 2) {
        sk += __shfl_xor_sync(0xffffffffu, sk, off, ROW_LANES);
        sq += __shfl_xor_sync(0xffffffffu, sq, off, ROW_LANES);
      }
      const float d = (tile.value[i][row] - sk) * tile.beta[i];
      const float out_x = fmaf(d, tile.kq[i], sq);
      const float2 delta = make_float2(d, d);
#pragma unroll
      for (int j = 0; j < 4; ++j) state_pair[j] = __ffma2_rn(delta, key[j], state_pair[j]);
      if (i == stored_token && has_boundary) {
        store_rows(tile.result + offset, !PAIRED_ROWS);
        float* boundary = tile.boundary;
        if (boundary != nullptr) store_rows(boundary + offset, !PAIRED_ROWS);
      }
      if (threadIdx.x % ROW_LANES == 0) {
        tile.out[i][row] = f2b(out_x);
        tile.delta[i][row] = d;
      }
#else
      float2 key[4], query[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        key[j] = key_pair(&tile.k[i][col + j]);
        state_pair[j] = __fmul2_rn(state_pair[j], decay);
      }
      float2 pred = state_dot(state_pair, key);
      float2 delta = make_float2((tile.value[i][row] - pred.x) * tile.beta[i],
                                 (tile.value[i][second] - pred.y) * tile.beta[i]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        state_pair[j] = __ffma2_rn(delta, key[j], state_pair[j]);
        query[j] = key_pair(&tile.q[i][col + j]);
      }
      if (i == stored_token && has_boundary) {
        store_rows(tile.result + offset, !PAIRED_ROWS);
        float* boundary = tile.boundary;
        if (boundary != nullptr) store_rows(boundary + offset, !PAIRED_ROWS);
      }
      float2 out = state_dot(state_pair, query);
      if (threadIdx.x % ROW_LANES == 0) {
        tile.out[i][row] = f2b(out.x);
        tile.delta[i][row] = delta.x;
        if constexpr (PAIRED_ROWS) {
          tile.out[i][second] = f2b(out.y);
          tile.delta[i][second] = delta.y;
        }
      }
#endif
    }
    __syncthreads();
#if Q4_ARCH_SM103
    if (threadIdx.x < in.T * (BLOCK_ROWS / 8)) {
      const int token = threadIdx.x / (BLOCK_ROWS / 8), v = threadIdx.x % (BLOCK_ROWS / 8);
      *reinterpret_cast<uint4*>(&s.o[token][base + v * 8]) = *reinterpret_cast<const uint4*>(&tile.out[token][v * 8]);
    }
    if (threadIdx.x < in.T * (BLOCK_ROWS / 4)) {
      const int token = threadIdx.x / (BLOCK_ROWS / 4), v = threadIdx.x % (BLOCK_ROWS / 4);
      *reinterpret_cast<float4*>(&next.delta[token][base + v * 4]) =
          *reinterpret_cast<const float4*>(&tile.delta[token][v * 4]);
    }
    __syncthreads();
    if (!threadIdx.x)
      tile.last = atom_add_acqrel(&s.arrivals[hv], 1) % ROW_GROUPS == ROW_GROUPS - 1;
    __syncthreads();
    if (tile.last && warp < in.T) {
#else
    for (int i = threadIdx.x; i < in.T * BLOCK_ROWS; i += NTHREADS) {
      int token = i / BLOCK_ROWS, r = i % BLOCK_ROWS;
      s.o[token][base + r] = tile.out[token][r];
      next.delta[token][base + r] = tile.delta[token][r];
    }
    __syncthreads();
    // The last row group normalizes the complete head for every token.
    if (!threadIdx.x)
      tile.last = atom_add_acqrel(&s.arrivals[hv], 1) % ROW_GROUPS == ROW_GROUPS - 1;
    if (!has_boundary && stored_token >= 0) {
      store_rows(tile.result + offset, !PAIRED_ROWS);
    }
    __syncthreads();
    if (tile.last && warp < in.T) {
#endif
#if Q4_ARCH_SM103
      // Vectorized 8-byte (4x bf16) loads/stores for s.o, s.qkvz, and w.norm (4x fewer memory transactions!)
      const int d0 = lane * 4, c0 = hv * GDN_HD + d0;
      const uint2 ox = *reinterpret_cast<const uint2*>(&s.o[warp][c0]);
      const uint2 qz = *reinterpret_cast<const uint2*>(&s.qkvz[warp][GDN_QKV + c0]);
      const uint2 nw = *reinterpret_cast<const uint2*>(&w.norm[d0]);
      const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ox.x));
      const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ox.y));
      const float sum = fmaf(x01.x, x01.x, fmaf(x01.y, x01.y, fmaf(x23.x, x23.x, x23.y * x23.y)));
      const float scale = rsqrtf(warp_sum(sum) / GDN_HD + EPS);
      const float2 z01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qz.x));
      const float2 z23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qz.y));
      const float2 n01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw.x));
      const float2 n23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw.y));
      const uint2 outv = make_uint2(
          pack_bf16x2(x01.x * scale * n01.x * sigmoid(z01.x), x01.y * scale * n01.y * sigmoid(z01.y)),
          pack_bf16x2(x23.x * scale * n23.x * sigmoid(z23.x), x23.y * scale * n23.y * sigmoid(z23.y)));
      *reinterpret_cast<uint2*>(&s.o[warp][c0]) = outv;
#else
      float x[4], sum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[j] = b2f(s.o[warp][hv * GDN_HD + lane + j * 32]);
        sum = fmaf(x[j], x[j], sum);
      }
      float scale = rsqrtf(warp_sum(sum) / GDN_HD + EPS);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int d = lane + j * 32, c = hv * GDN_HD + d;
        float gate = sigmoid(b2f(s.qkvz[warp][GDN_QKV + c]));
        s.o[warp][c] = f2b(x[j] * scale * b2f(w.norm[d]) * gate);
      }
#endif
      if (!Publish && !threadIdx.x) s.arrivals[hv] = 0;
    }
#if Q4_ARCH_SM103
    __syncthreads();
    // Release normalized s.o to outproj BEFORE fire-and-forget SSM state HBM write (tile.result)!
    if (sig_core && tile.last) q4_dag_signal(DAG_ATTN_CORE);
    if (!has_boundary && stored_token >= 0) {
      store_rows(tile.result + offset, !PAIRED_ROWS);
    }
#endif
    __syncthreads();
    if (Publish && !threadIdx.x && tile.last)
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&s.arrivals[hv]), "r"(HEAD_READY) : "memory");
  }
}

__device__ __noinline__ void outproj(const StepArgs& a, int layer, PhaseSmem ps
#if Q4_ARCH_SM103
                                     , bool wait_core = false
#endif
                                     ) {
  const auto& s = *static_cast<Scratch*>(a.scratch[SCR_GDN]);
  using P = Projection<GDN_CORE>;
  auto& tile = *reinterpret_cast<P::Storage*>(ps.base);
#if Q4_ARCH_SM103
  P::run(s.o[0], a.layers[layer].gdn.out_proj, HID, a.in->T, a.act.B_attn, tile, nullptr, nullptr, wait_core);
#else
  P::run(s.o[0], a.layers[layer].gdn.out_proj, HID, a.in->T, a.act.B_attn, tile);
#endif
}

// Only output CTAs consume the completed heads. Each lane acquires one head
// after all four row groups have published and the final group has normalized it.
__device__ __noinline__ void wait_heads(const StepArgs& a) {
  static_assert(GDN_V_HEADS == 32);
  if (threadIdx.x < GDN_V_HEADS) {
    const auto& s = *static_cast<const Scratch*>(a.scratch[SCR_GDN]);
    uint32_t polls = 0;
    uint64_t start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    while (__any_sync(0xffffffffu, ld_acquire_u32(&s.arrivals[threadIdx.x]) != HEAD_READY)) {
      if (++polls % HANDOFF_ERROR_POLL_INTERVAL == 0) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (!threadIdx.x && now - start >= Q4_HANDOFF_TIMEOUT_NS) atomicCAS(&g_q4_sync.error, 0u, 1u);
        if (__any_sync(0xffffffffu, ld_acquire_u32(&g_q4_sync.error))) break;
      }
    }
  }
  __syncthreads();
}

__device__ __noinline__ void whole(const StepArgs& a, int layer, PhaseSmem ps
#if Q4_ARCH_SM103
                                   , bool wait_u_attn = false, bool sig_b_attn = false
#endif
                                   ) {
#if Q4_ARCH_SM103
  // Chain 7a (30x): ZERO grid.sync() inside GDN!
  //   inproj -> DAG_INPROJ_DONE -> core (parks 2MB SSM load_initial + prev history; 24 idle CTAs skip straight to outproj!)
  //   core   -> DAG_ATTN_CORE   -> outproj (parks 9.7MB = 50% of out_proj weights on idle + non-last CTAs!)
  if (threadIdx.x == 0) {
    *q4_dag_goal_smem(DAG_INPROJ_DONE) += gridDim.x;
    *q4_dag_goal_smem(DAG_ATTN_CORE) += GDN_V_HEADS;
    *q4_dag_used_smem() = 1u;
  }
  __syncthreads();
  inproj(a, layer, ps, true, wait_u_attn);
  fence_proxy_async();
  __syncthreads();
  q4_dag_signal(DAG_INPROJ_DONE);
  core<false>(a, layer, ps, true, true);
  fence_proxy_async();
  __syncthreads();
  outproj(a, layer, ps, true);
  if (sig_b_attn) {
    __syncthreads();
    q4_dag_signal(DAG_B_ATTN);
  }
#else
  inproj(a, layer, ps, true);
  q4_attention::phase_sync();
  core<true>(a, layer, ps);
  using P = Projection<GDN_CORE>;
  constexpr int tiles = HID / P::ROWS;
  if (P::tile_begin(blockIdx.x, tiles) == P::tile_begin(blockIdx.x + 1, tiles)) return;
  wait_heads(a);
  outproj(a, layer, ps);
#endif
}

__device__ inline void run(int id, const StepArgs& a, int layer, PhaseSmem ps, int arg = 0) {
#if Q4_ARCH_SM103
  if (id == PH_GDN_INPROJ && (arg & Q4_ARG_BASE_MASK) == 1) {
    whole(a, layer, ps, (arg & Q4_ARG_DAG_WAIT) != 0, (arg & Q4_ARG_DAG_SIG) != 0);
    return;
  }
#else
  if (id == PH_GDN_INPROJ && arg == 1) {
    whole(a, layer, ps);
    return;
  }
#endif
  switch (id) {
    case PH_GDN_INPROJ: inproj(a, layer, ps, false); break;
    case PH_GDN_CORE: core(a, layer, ps); break;
    case PH_GDN_OUTPROJ: outproj(a, layer, ps); break;
    default: __trap();
  }
}
}  // namespace q4_gdn

#define Q4_GDN_PHASE(id, a, layer, arg, ps) q4_gdn::run(id, a, layer, ps, arg)
#define Q4_SCR_GDN_BYTES q4_gdn::SCRATCH_BYTES
#define Q4_GDN_RUN_BYTES q4_gdn::STATE_BYTES
