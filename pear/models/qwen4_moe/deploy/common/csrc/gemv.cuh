#pragma once
#include <type_traits>
#include "runtime.cuh"

// 1: the draft's projections in NVFP4 through mma_nvf4 (the default where the GPU has it); 0: their BF16 sources
#ifndef Q4_DRAFT_NVFP4
#define Q4_DRAFT_NVFP4 Q4_HAS_MMA_NVF4
#endif

namespace q4_gemv {

using namespace q4;

// Zero a float buffer across all resident CTAs (no barrier; hand-off follows or precedes consumer).
__device__ __forceinline__ void zero_f32(float* dst, size_t count) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * NTHREADS + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * NTHREADS;
  for (size_t i = tid * 4; i + 3 < count; i += stride * 4) {
    *reinterpret_cast<float4*>(dst + i) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  for (size_t i = (count & ~size_t(3)) + tid; i < count; i += stride) {
    dst[i] = 0.f;
  }
}

// End a bulk-copy stage's lifetime with generic stores before invalidating its completion barrier.
// The next GEMV can use the same bytes with a different producer and a fresh barrier.
__device__ __forceinline__ void retire_stages(uint8_t* stage, uint32_t bytes) {
  for (uint32_t i = threadIdx.x * 16; i < bytes; i += NTHREADS * 16) {
    asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};" :: "r"(smem_u32(stage + i)) : "memory");
  }
}

struct PlainBf16X;
struct CollectLogits {};

// Where run_bf16_k2048 leaves its sums. The default stores them as WRITE_BF16 says, over each CTA's
// contiguous share of the row tiles.
struct RowSums {
  static constexpr bool PAIRED = false, CUSTOM = false;
  __device__ __forceinline__ void before_fill() const {}
};

template<int STEPS, bool SINGLE_ACCUMULATOR = false>
__device__ __forceinline__ float2 bf16_dot(const bf16* x, const bf16* w) {
  float acc[2][4] = {};
#pragma unroll
  for (int k = 0; k < STEPS; ++k) {
    const bf16* b = w + k * 16;
    // Load each MMA operand on demand to bound register use in fused callers.
    const volatile uint32_t* a = reinterpret_cast<const volatile uint32_t*>(x + k * 16);
    mma_bf16(acc[SINGLE_ACCUMULATOR ? 0 : (k & 1)], a[0], 0, a[4], 0, *reinterpret_cast<const uint32_t*>(b),
             *reinterpret_cast<const uint32_t*>(b + 8));
  }
  if constexpr (SINGLE_ACCUMULATOR) return make_float2(acc[0][0], acc[0][1]);
  return make_float2(acc[0][0] + acc[1][0], acc[0][1] + acc[1][1]);
}

// The four lanes for each token read 32 consecutive BF16s at a time. Transpose their four words
// per lane into the A operands for two k16 MMA instructions.
template <int STEPS>
__device__ __forceinline__ void load_bf16_fragment(const bf16* row, bool valid,
                                                   uint32_t (&a0)[STEPS], uint32_t (&a2)[STEPS]) {
  static_assert(STEPS % 2 == 0);
  const int tid = threadIdx.x, group_lane = tid & 3;
#pragma unroll
  for (int k = 0; k < STEPS; k += 2) {
    const uint4 v = valid ? __ldcg(reinterpret_cast<const uint4*>(row + 16 * k) + group_lane)
                          : make_uint4(0u, 0u, 0u, 0u);
    // Exchange each pair, then exchange the two lane pairs.
    const bool odd = group_lane & 1, high = group_lane & 2;
    const uint32_t low01 = __shfl_xor_sync(0xffffffffu, odd ? v.x : v.y, 1);
    const uint32_t low23 = __shfl_xor_sync(0xffffffffu, odd ? v.z : v.w, 1);
    const uint32_t w0 = odd ? low01 : v.x, w1 = odd ? v.y : low01;
    const uint32_t w2 = odd ? low23 : v.z, w3 = odd ? v.w : low23;
    const uint32_t high02 = __shfl_xor_sync(0xffffffffu, high ? w0 : w2, 2);
    const uint32_t high13 = __shfl_xor_sync(0xffffffffu, high ? w1 : w3, 2);
    a0[k] = high ? high02 : w0;
    a2[k] = high ? high13 : w1;
    a0[k + 1] = high ? w2 : high02;
    a2[k + 1] = high ? w3 : high13;
  }
}

// One CTA consumes a contiguous range of output tiles. A PAIRED sink takes tile p of the lower half of the rows and tile p of
// the upper half in turn: its emit(token, row, v0, v1, held) sees a row's sum, then the sum of the row N_rows / 2 on.
template <int K_DIM, bool WRITE_BF16, typename XLoader, typename Sink = RowSums>
__device__ __forceinline__ void run_bf16_k2048(
    const bf16* W, int N_rows, int T, const XLoader& xload, bf16* y_bf16,
    float* y_f32, int ldy, uint8_t* smem, uint64_t* best_keys = nullptr,
    const Sink& sink = Sink{}
#if Q4_ARCH_SM103
    , uint32_t wait_dag = DAG_COUNT
#endif
    ) {
  static_assert(K_DIM > 0 && K_DIM % 256 == 0 && K_DIM <= 2048);
  constexpr int KW = K_DIM / NWARP;
  constexpr int KSTEPS = KW / 16;
  constexpr uint32_t ROWB = K_DIM * sizeof(bf16) + 16;
#if Q4_ARCH_SM103
  if constexpr (!WRITE_BF16 && !Sink::CUSTOM && K_DIM == 2048) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int units = (N_rows + 1) / 2;
    const int r0 = 2 * (blockIdx.x * units / static_cast<int>(gridDim.x));
    const int r1 = min(N_rows, 2 * ((blockIdx.x + 1) * units / static_cast<int>(gridDim.x)));
    sink.before_fill();
    if (r0 >= r1) {
      if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
      return;
    }
    constexpr int XSTRIDE_103 = K_DIM + 8;
    bf16* xs = reinterpret_cast<bf16*>(smem);
    float(*red)[NWARP][4][32] =
        reinterpret_cast<float(*)[NWARP][4][32]>(smem + ((TMAX * XSTRIDE_103 * sizeof(bf16) + 127) & ~127));
    const int off0 = warp * 128 + 16 * t;
    const int off1 = off0 + 64;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
    // Park first 32 KB/SM (4.9 MB across 152 SMs) BEFORE waiting on wait_dag & filling SMEM xs!
    u64x4 s0 = (r0 + g < r1) ? ldg256_ef(W + static_cast<size_t>(r0 + g) * K_DIM + off0) : zero;
    u64x4 s1 = (r0 + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(r0 + g + 8) * K_DIM + off0) : zero;
    if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
    xload.fill(xs, XSTRIDE_103, T, 0, K_DIM, tid);
    __syncthreads();
    const uint4 x00 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off0) : zero4;
    const uint4 x01 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off0 + 8) : zero4;
    const uint4 x10 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off1) : zero4;
    const uint4 x11 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off1 + 8) : zero4;
    int local = 0;
    for (int row = r0; row < r1; row += 16, ++local) {
      const u64x4 m0 = (row + g < r1) ? ldg256_ef(W + static_cast<size_t>(row + g) * K_DIM + off1) : zero;
      const u64x4 m1 = (row + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(row + g + 8) * K_DIM + off1) : zero;
      float c0[4] = {}, c1[4] = {};
      mma_bf16_k64(c0, c1, s0, s1, x00, x01);
      if (row + 16 < r1) {
        s0 = (row + 16 + g < r1) ? ldg256_ef(W + static_cast<size_t>(row + 16 + g) * K_DIM + off0) : zero;
        s1 = (row + 16 + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(row + 16 + g + 8) * K_DIM + off0) : zero;
      }
      mma_bf16_k64(c0, c1, m0, m1, x10, x11);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[local & 1][warp][i][lane] = c0[i] + c1[i];
      __syncthreads();
      if (tid < 128) {
        const int i = tid >> 5, l = tid & 31;
        const int row_off = (l >> 2) + 8 * (i >> 1), tok = 2 * (l & 3) + (i & 1);
        if (tok < T && row + row_off < r1) {
          float sum = 0.f;
#pragma unroll
          for (int wp = 0; wp < NWARP; ++wp) sum += red[local & 1][wp][i][l];
          y_f32[static_cast<size_t>(tok) * ldy + row + row_off] = sum;
        }
      }
    }
    __syncthreads();
    return;
  }
#endif
#if !Q4_ARCH_SM103 && !Q4_DRAFT_NVFP4
  constexpr bool stream_x = WRITE_BF16 && std::is_same_v<XLoader, PlainBf16X>;
#else
  constexpr bool stream_x = false;
#endif
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1210 && Q4_DRAFT_NVFP4
  constexpr bool target_head = WRITE_BF16 && std::is_same_v<XLoader, PlainBf16X> && !Sink::CUSTOM;
#else
  constexpr bool target_head = false;
#endif
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1200 && !Q4_DRAFT_NVFP4
  constexpr bool tiled_x = stream_x && KSTEPS % 2 == 0;
#else
  constexpr bool tiled_x = false;
#endif
#if defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ == 1200 || __CUDA_ARCH_LIST__ == 1210) && Q4_DRAFT_NVFP4
  // The kernel and selector projections feed rounded activations to the packed draft.
  constexpr bool single_accumulator = !WRITE_BF16 && std::is_same_v<XLoader, PlainBf16X>;
#else
  constexpr bool single_accumulator = false;
#endif
  constexpr int ROWS = Q4_ARCH_SM103 || stream_x || target_head ? 8 : 4;
  constexpr uint32_t STAGEB = ROWS * ROWB;
  constexpr int NST = Q4_ARCH_SM103 ? 4 : (target_head ? 1 : (stream_x ? 2 : 3));
  constexpr uint32_t BAR_OFF = 0, RING_OFF = 256;
  constexpr uint32_t RED_OFF = RING_OFF + NST * STAGEB;
  constexpr uint32_t X_OFF = RED_OFF + 2 * NTHREADS * sizeof(float2);
  constexpr int XSTRIDE = K_DIM + 8;
  static_assert(NST * sizeof(uint64_t) <= RING_OFF);
  constexpr uint32_t END_OFF = X_OFF + (stream_x ? 0 : TMAX * XSTRIDE * sizeof(bf16));
  static_assert(END_OFF <= PHASE_SMEM_BYTES);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tg = lane & 3;
  const int tiles = (N_rows + ROWS - 1) / ROWS;
  // (a paired sink's unit is a tile of each half)
  const int units = Sink::PAIRED ? tiles / 2 : tiles, per_unit = Sink::PAIRED ? 2 : 1;
  // The argmax table exposes the CTA owner of each eight-row group.
  auto boundary = [&](int cta) {
    if constexpr (ROWS == 4 && WRITE_BF16 && !Sink::CUSTOM) {
      if (best_keys) return min(tiles, 2 * (cta * ((N_rows + 7) / 8) / (int)gridDim.x));
    }
    return cta * units / (int)gridDim.x;
  };
  const int t0 = boundary(blockIdx.x), t1 = boundary(blockIdx.x + 1);
  const int ntiles = (t1 - t0) * per_unit;
  if (ntiles == 0) {
    if (best_keys && tid < T) best_keys[tid * gridDim.x + blockIdx.x] = 0;
    sink.before_fill();
    return;
  }
  auto tile_of = [&](int j) { return Sink::PAIRED ? t0 + (j >> 1) + (j & 1) * units : t0 + j; };

  const uint32_t bar0 = smem_u32(smem + BAR_OFF);
  const uint32_t ring0 = smem_u32(smem + RING_OFF);
  const uint64_t pol = pol_evict_first();
  const bool prod = (tid == 15 * 32);
  auto issue_tile = [&](int j, int slot) {
    const int first = ROWS * tile_of(j), valid = min(ROWS, N_rows - first);
    const uint32_t tile_bar = bar0 + slot * 8;
    mbar_expect_tx(tile_bar, valid * K_DIM * sizeof(bf16));
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (r < valid) {
        bulk_g2s_pol(ring0 + slot * STAGEB + r * ROWB,
            W + static_cast<size_t>(first + r) * K_DIM, K_DIM * 2, tile_bar, pol);
      }
    }
  };

  // Every thread is past whatever ran before (a phase can end without a hand-off) before a copy is issued into the
  // stages. Then the producer starts the first tiles: the weights are in flight while the operand is filled.
  fence_proxy_async();
  __syncthreads();
  if (prod) {
    for (int s = 0; s < NST; ++s) {
      mbar_init(bar0 + 8 * s, 1);
    }
    mbar_fence_init();
    for (int s = 0; s < NST && s < ntiles; ++s) issue_tile(s, s);
  }
  sink.before_fill();
#if Q4_ARCH_SM103
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
#endif

  bf16* xs = reinterpret_cast<bf16*>(smem + X_OFF);
  if constexpr (!stream_x) xload.fill(xs, XSTRIDE, T, 0, K_DIM, tid);
  fence_proxy_async();
  __syncthreads();

  float2* red = reinterpret_cast<float2*>(smem + RED_OFF);
  uint64_t local_best = 0;
  float2 held = make_float2(0.f, 0.f);
  // The plain SM103 GEMV amortizes these loads over every output tile.
  constexpr bool cache_x = stream_x || (Q4_ARCH_SM103 && std::is_same_v<XLoader, PlainBf16X>);
  uint32_t a0[KSTEPS], a2[KSTEPS];
  if constexpr (tiled_x) {
    load_bf16_fragment<KSTEPS>(xload.x + (g < T ? g : 0) * xload.ldx + warp * KW, g < T, a0, a2);
  } else if constexpr (cache_x) {
#pragma unroll
    for (int k = 0; k < KSTEPS; ++k) {
      const int col = warp * KW + k * 16 + 2 * tg;
      if constexpr (stream_x) {
        // Earlier phases write these activations during this launch. Read them through L2.
        const bf16* row = xload.x + (g < T ? g : 0) * xload.ldx;
        a0[k] = g < T ? __ldcg(reinterpret_cast<const uint32_t*>(row + col)) : 0;
        a2[k] = g < T ? __ldcg(reinterpret_cast<const uint32_t*>(row + col + 8)) : 0;
      } else {
        const bf16* x = xs + g * XSTRIDE + col;
        a0[k] = *reinterpret_cast<const uint32_t*>(x);
        a2[k] = *reinterpret_cast<const uint32_t*>(x + 8);
      }
    }
  }

  for (int j = 0; j < ntiles; ++j) {
    const int slot = j % NST;
    const uint32_t par = (j / NST) & 1u;
    const int first_row = ROWS * tile_of(j);
    const int valid = min(ROWS, N_rows - first_row);
    const int wr_row = min(g, valid - 1);
    const uint32_t tile_bar = bar0 + slot * 8;
    mbar_wait(tile_bar, par);

    const uint8_t* wr = smem + RING_OFF + slot * STAGEB + wr_row * ROWB + (warp * KW + 2 * tg) * 2;
    float2 product;
    if constexpr (cache_x) {
      float acc[2][4] = {};
#pragma unroll
      for (int k = 0; k < KSTEPS; ++k) {
        const uint32_t* b = reinterpret_cast<const uint32_t*>(wr) + k * 8;
        mma_bf16(acc[k & 1], a0[k], 0, a2[k], 0, b[0], b[4]);
      }
      product = make_float2(acc[0][0] + acc[1][0], acc[0][1] + acc[1][1]);
    } else {
      product = bf16_dot<KSTEPS, single_accumulator>(xs + g * XSTRIDE + warp * KW + 2 * tg, reinterpret_cast<const bf16*>(wr));
    }
    red[(j & 1) * 512 + tid] = product;
    fence_proxy_async();
    __syncthreads();
    if (prod && j + NST < ntiles) issue_tile(j + NST, slot);
    if (warp == 0 && g < T && 2 * tg < valid) {
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < 16; ++ww) {
        const float2 p = red[(j & 1) * 512 + ww * 32 + lane];
        v0 += p.x;
        v1 += p.y;
      }
      const int r0 = first_row + 2 * tg;
      if constexpr (Sink::CUSTOM) {
        sink.emit(g, r0, v0, v1, held);
      } else if (WRITE_BF16) {
        if (r0 < N_rows) y_bf16[static_cast<size_t>(g) * ldy + r0] = f2b(v0);
        if (r0 + 1 < N_rows) y_bf16[static_cast<size_t>(g) * ldy + r0 + 1] = f2b(v1);
        if (best_keys != nullptr) {
          auto key_of = [](bf16 b, int idx) -> uint64_t {
            const uint32_t bits = __bfloat16_as_ushort(b);
            const uint32_t ord = (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u);
            return (static_cast<uint64_t>(ord) << 32) | (0xFFFFFFFFull - static_cast<uint32_t>(idx));
          };
          if (r0 < N_rows) local_best = max(local_best, key_of(f2b(v0), r0));
          if (r0 + 1 < N_rows) local_best = max(local_best, key_of(f2b(v1), r0 + 1));
        }
      } else {
        if (r0 < N_rows) y_f32[static_cast<size_t>(g) * ldy + r0] = v0;
        if (r0 + 1 < N_rows) y_f32[static_cast<size_t>(g) * ldy + r0 + 1] = v1;
      }
    }
    if constexpr (std::is_base_of_v<CollectLogits, Sink>) {
      static_assert(END_OFF + Sink::BYTES <= PHASE_SMEM_BYTES);
      sink.finish_tile(first_row, ROWS, j == ntiles - 1);
    }
  }
  if (best_keys != nullptr && warp == 0) {
    uint64_t kv = local_best;
    kv = max(kv, __shfl_xor_sync(0xffffffffu, kv, 1));
    kv = max(kv, __shfl_xor_sync(0xffffffffu, kv, 2));
    if (tg == 0 && g < T) {
      best_keys[g * gridDim.x + blockIdx.x] = kv;
    }
  }
  retire_stages(smem + RING_OFF, min(ntiles, NST) * STAGEB);
  __syncthreads();
  if (prod) {
    for (int s = 0; s < NST; ++s) {
      mbar_inval(bar0 + 8 * s);
    }
  }
  fence_proxy_async();
  __syncthreads();
}

struct SplitRows {
  const bf16* x;
  int slice_stride;
  int row_stride;
};

// A weight of K above 2048 in K_PARTS slices: a CTA owns a contiguous share of the output tiles and takes them
// once per slice, so every K slice adds to the initial output in ascending order whatever the grid. The stages hold
// the tiles in consumer order (slice by slice); the first are in flight before the first slice of x is filled.
template <int K_TOTAL, int K_PARTS, typename XLoader, typename Sink = RowSums>
__device__ __forceinline__ void run_bf16_splitk(
    const bf16* W, int N_rows, int T, const XLoader& xload, float* y_f32, int ldy, uint8_t* smem,
    const Sink& sink = Sink{}
#if Q4_ARCH_SM103
    , uint32_t wait_dag = DAG_COUNT
#endif
    ) {
  constexpr int K_SLICE = K_TOTAL / K_PARTS;
  static_assert(K_TOTAL == K_SLICE * K_PARTS && K_SLICE > 0 && K_SLICE % 256 == 0 && K_SLICE <= 2048);
  constexpr bool direct = std::is_same_v<XLoader, SplitRows>;
#if Q4_ARCH_SM103
  if constexpr (!direct && K_SLICE == 2048) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int units = (N_rows + 1) / 2;
    const int r0 = 2 * (blockIdx.x * units / static_cast<int>(gridDim.x));
    const int r1 = min(N_rows, 2 * ((blockIdx.x + 1) * units / static_cast<int>(gridDim.x)));
    sink.before_fill();
    if (r0 >= r1) {
      if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
      return;
    }
    constexpr int XSTRIDE_103 = K_SLICE + 8;
    bf16* xs = reinterpret_cast<bf16*>(smem);
    float(*red)[4][32] = reinterpret_cast<float(*)[4][32]>(smem + ((TMAX * XSTRIDE_103 * sizeof(bf16) + 127) & ~127));
    const int off0 = warp * 128 + 16 * t;
    const int off1 = off0 + 64;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
    for (int row = r0; row < r1; row += 16) {
      float c0[4] = {}, c1[4] = {};
      for (int part = 0; part < K_PARTS; ++part) {
        const size_t kbase = static_cast<size_t>(part) * K_SLICE;
        u64x4 s0 = (row + g < r1) ? ldg256_ef(W + static_cast<size_t>(row + g) * K_TOTAL + kbase + off0) : zero;
        u64x4 s1 = (row + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(row + g + 8) * K_TOTAL + kbase + off0) : zero;
        if (wait_dag != DAG_COUNT && row == r0 && part == 0) q4_dag_wait(wait_dag);
        xload.fill(xs, XSTRIDE_103, T, static_cast<int>(kbase), K_SLICE, tid);
        __syncthreads();
        const u64x4 m0 = (row + g < r1) ? ldg256_ef(W + static_cast<size_t>(row + g) * K_TOTAL + kbase + off1) : zero;
        const u64x4 m1 = (row + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(row + g + 8) * K_TOTAL + kbase + off1) : zero;
        const uint4 x00 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off0) : zero4;
        const uint4 x01 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off0 + 8) : zero4;
        mma_bf16_k64(c0, c1, s0, s1, x00, x01);
        const uint4 x10 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off1) : zero4;
        const uint4 x11 = g < T ? *reinterpret_cast<const uint4*>(xs + g * XSTRIDE_103 + off1 + 8) : zero4;
        mma_bf16_k64(c0, c1, m0, m1, x10, x11);
        __syncthreads();
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][i][lane] = c0[i] + c1[i];
      __syncthreads();
      if (tid < 128) {
        const int i = tid >> 5, l = tid & 31;
        const int row_off = (l >> 2) + 8 * (i >> 1), tok = 2 * (l & 3) + (i & 1);
        if (tok < T && row + row_off < r1) {
          float sum = 0.f;
#pragma unroll
          for (int wp = 0; wp < NWARP; ++wp) sum += red[wp][i][l];
          const size_t out_idx = static_cast<size_t>(tok) * ldy + row + row_off;
          y_f32[out_idx] = __ldcg(&y_f32[out_idx]) + sum;
        }
      }
      __syncthreads();
    }
    return;
  }
#endif
  constexpr int ROWS = Q4_ARCH_SM103 || direct ? 8 : 4, XSTRIDE = K_SLICE + 8;
  constexpr int KW = K_SLICE / NWARP, STEPS = KW / 16;
  constexpr uint32_t TILEB = ROWS * K_SLICE * sizeof(bf16);
  constexpr uint32_t WOFF = 256, XBYTES = TMAX * XSTRIDE * sizeof(bf16), REDBYTES = 2 * NTHREADS * sizeof(float2);
  // SM103 holds every slice of x beside three stages where they fit: one fill, and no tile waits for a slice's
  // fill. Else a slice of x beside as many stages as fit: five on SM103, three on SM120 / SM121.
  constexpr int WHOLE_STAGES = 3;
  constexpr bool X_WHOLE = !direct && Q4_ARCH_SM103 && WOFF + WHOLE_STAGES * TILEB + K_PARTS * XBYTES + REDBYTES <= PHASE_SMEM_BYTES;
  constexpr int NST = X_WHOLE ? WHOLE_STAGES : (direct ? 2 : (Q4_ARCH_SM103 ? 5 : 3));
  constexpr uint32_t XOFF = WOFF + NST * TILEB, REDOFF = XOFF + (direct ? 0 : (X_WHOLE ? K_PARTS : 1)) * XBYTES;
  static_assert(NST * sizeof(uint64_t) <= WOFF && REDOFF + REDBYTES <= PHASE_SMEM_BYTES);

  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, token = lane / 4, col = 2 * (lane & 3);
  const int tiles = (N_rows + ROWS - 1) / ROWS;
  const int t0 = blockIdx.x * tiles / gridDim.x, ntiles = (blockIdx.x + 1) * tiles / gridDim.x - t0;
  if (ntiles == 0) {
    sink.before_fill();
    return;
  }
  const int total = ntiles * K_PARTS;

  const uint32_t bar = smem_u32(smem);
  const uint64_t pol = pol_evict_first();
  bf16* weight = reinterpret_cast<bf16*>(smem + WOFF);
  bf16* xs = reinterpret_cast<bf16*>(smem + XOFF);
  float2* red = reinterpret_cast<float2*>(smem + REDOFF);
  // stage `index` of the CTA: tile index % ntiles of slice index / ntiles
  auto issue = [&](int index) {
    const int part = index / ntiles, first = (t0 + index % ntiles) * ROWS;
    const int rows = min(ROWS, N_rows - first), slot = index % NST;
    const uint32_t mb = bar + 8 * slot;
    mbar_expect_tx(mb, rows * K_SLICE * sizeof(bf16));
    for (int r = 0; r < rows; ++r) {
      bulk_g2s_pol(smem_u32(weight + (slot * ROWS + r) * K_SLICE),
                   W + static_cast<size_t>(first + r) * K_TOTAL + part * K_SLICE,
                   K_SLICE * sizeof(bf16), mb, pol);
    }
  };
  // (every thread is past whatever ran before, as in run_bf16_k2048, before the first copies are issued)
  fence_proxy_async();
  __syncthreads();
  if (tid == 0) {
    for (int i = 0; i < NST; ++i) mbar_init(bar + 8 * i, 1);
    mbar_fence_init();
    for (int index = 0; index < NST && index < total; ++index) issue(index);
  }
  // Direct-input consumers skip the shared x fill that publishes the initialized stage barriers.
  if constexpr (direct) __syncthreads();
  sink.before_fill();
  if constexpr (X_WHOLE) {
    for (int part = 0; part < K_PARTS; ++part) {
      xload.fill(xs + part * TMAX * XSTRIDE, XSTRIDE, T, part * K_SLICE, K_SLICE, tid);
    }
    fence_proxy_async();
    __syncthreads();
  }

  int index = 0;
  for (int part = 0; part < K_PARTS; ++part) {
    if constexpr (!X_WHOLE && !direct) {
      xload.fill(xs, XSTRIDE, T, part * K_SLICE, K_SLICE, tid);
      fence_proxy_async();
      __syncthreads();
    }
    const bf16* x = nullptr;
    uint32_t a0[STEPS], a2[STEPS];
    if constexpr (direct) {
      const bf16* row = xload.x + size_t(part) * xload.slice_stride + (token < T ? token : 0) * xload.row_stride + warp * KW;
      load_bf16_fragment<STEPS>(row, token < T, a0, a2);
    } else {
      x = xs + (X_WHOLE ? part * TMAX * XSTRIDE : 0) + token * XSTRIDE + warp * KW + col;
    }
    for (int tile = 0; tile < ntiles; ++tile, ++index) {
      const int first = (t0 + tile) * ROWS, rows = min(ROWS, N_rows - first);
      const int slot = index % NST;
      // (warp 0 reads the outputs this slice adds to while the tile arrives: the read's latency is not the tile's)
      const size_t output = static_cast<size_t>(token) * ldy + first + col;
      float2 before = make_float2(0.f, 0.f);
      if (warp == 0 && token < T) {
        if (col < rows) before.x = y_f32[output];
        if (col + 1 < rows) before.y = y_f32[output + 1];
      }
      mbar_wait(bar + 8 * slot, (index / NST) & 1);
      const bf16* w = weight + (slot * ROWS + min(token, rows - 1)) * K_SLICE + warp * KW + col;
      float2 product;
      if constexpr (direct) {
        float acc[2][4] = {};
#pragma unroll
        for (int k = 0; k < STEPS; ++k) {
          const uint32_t* b = reinterpret_cast<const uint32_t*>(w + k * 16);
          mma_bf16(acc[k & 1], a0[k], 0, a2[k], 0, b[0], b[4]);
        }
        product = make_float2(acc[0][0] + acc[1][0], acc[0][1] + acc[1][1]);
      } else {
        product = bf16_dot<STEPS>(x, w);
      }
      red[(index & 1) * NTHREADS + tid] = product;
      fence_proxy_async();
      __syncthreads();
      if (tid == 0 && index + NST < total) issue(index + NST);
      if (warp == 0 && token < T) {
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll
        for (int wp = 0; wp < NWARP; ++wp) {
          const float2 p = red[(index & 1) * NTHREADS + 32 * wp + lane];
          sum.x += p.x;
          sum.y += p.y;
        }
        if (col < rows) y_f32[output] = before.x + sum.x;
        if (col + 1 < rows) y_f32[output + 1] = before.y + sum.y;
      }
    }
  }
  // (warp 0 reads the last sums while the others retire the stages: the sums are not the stages' bytes)
  retire_stages(smem + WOFF, min(total, NST) * TILEB);
  __syncthreads();
  if (tid == 0) {
    for (int i = 0; i < NST; ++i) mbar_inval(bar + 8 * i);
  }
  fence_proxy_async();
  __syncthreads();
}

struct PlainBf16X {
  const bf16* x;
  int ldx;
  // (a thread's vectors four at a time: the loads are in flight together, their latency is paid once)
  __device__ __forceinline__ void fill(bf16* dst, int ld, int T, int k0, int kw, int tid) const {
    const int vecs_per_row = kw / 8, count = 8 * vecs_per_row;
    for (int idx = tid; idx < count; idx += 4 * NTHREADS) {
      uint4 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int at = idx + i * NTHREADS, r = at / vecs_per_row, c = at - r * vecs_per_row;
        v[i] = make_uint4(0, 0, 0, 0);
        if (at < count && r < T) v[i] = __ldcg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + k0 + c * 8));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int at = idx + i * NTHREADS, r = at / vecs_per_row, c = at - r * vecs_per_row;
        if (at < count) *reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * ld + c * 8) = v[i];
      }
    }
  }
};

#if Q4_HAS_MMA_NVF4
// Quantize 16 floats into 8 e2m1x2 bytes + 1 ue4m3 block scale (vLLM recipe: gscale = inv_in_scale).
__device__ __forceinline__ void quant_nvfp4_16(const float (&f)[16], float gscale, uint32_t (&qbytes)[2], uint8_t& sf_out) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    asm("max.NaN.f32 %0, %0, %1;" : "+f"(amax) : "f"(fabsf(f[i])));
  }
  float rcp6;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp6) : "f"(6.0f));
  const float sfv = gscale * (amax * rcp6);
  uint16_t e4m3_pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e4m3_pair) : "f"(sfv), "f"(sfv));
  sf_out = isfinite(amax) ? static_cast<uint8_t>(e4m3_pair) : 0x7f;
  uint32_t f16x2_sc;
  asm("{\n .reg .b16 q;\n mov.b16 q, %1;\n cvt.rn.f16x2.e4m3x2 %0, q;\n}" : "=r"(f16x2_sc) : "h"(e4m3_pair));
  const float stored = __half2float(__ushort_as_half(static_cast<unsigned short>(f16x2_sc & 0xffffu)));
  float osc = 0.f;
  if (stored != 0.f) {
    float rcp_gs;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp_gs) : "f"(gscale));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(osc) : "f"(stored * rcp_gs));
  }
  uint8_t bytes[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t b;
    asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;\n cvt.u32.u8 %0, q;\n}"
        : "=r"(b) : "f"(f[2 * i] * osc), "f"(f[2 * i + 1] * osc));
    bytes[i] = static_cast<uint8_t>(b);
  }
  __builtin_memcpy(&qbytes[0], &bytes[0], 4);
  __builtin_memcpy(&qbytes[1], &bytes[4], 4);
}

// The 256-column chunks a stage of 16 code rows holds: the most (a divisor of the row's, at most 8) that two stages
// fit beside the activations' codes and scales.
Q4_HD constexpr int nvfp4_stage_chunks(int row_chunks, uint32_t fixed_bytes) {
  for (int chunks = 8; chunks > 1; chunks /= 2) {
    if (row_chunks % chunks == 0 && fixed_bytes + 2u * 16u * chunks * 128u <= PHASE_SMEM_BYTES) return chunks;
  }
  return 1;
}

// The mma_nvf4 streaming GEMV of a 128-row swizzle_blockscale NVFP4 matrix, a stage of 16 code rows at a time: whole
// rows at K = 2048, else a slice of up to 2048 columns of each row. A PAIRED sink's emit(row, token, v, held) takes
// tile p of the lower half of the rows and tile p of the upper half in turn.
template <int K_DIM, bool WRITE_BF16, typename XLoader, typename Sink = RowSums>
__device__ __forceinline__ void run_nvfp4_gemv(
    const Nvfp4Mat& W,
    int N_rows,
    int T,
    const XLoader& xload,
    bf16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int ldy,
    uint8_t* smem,
    const Sink& sink = Sink{}) {
  static_assert(K_DIM % 256 == 0 && K_DIM <= 10240, "NVFP4 K_DIM");
  constexpr int NCHUNKS = K_DIM / 256;
  constexpr int ROWS = 16;
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1210 && Q4_DRAFT_NVFP4
  // Keep the ordered K sum before rounding each packed draft projection on SM121.
  constexpr int K_WARPS = 1;
#else
  // Keep the down projection's sum in K order before rounding the residual of the next layer on SM120.
  constexpr int K_WARPS = K_DIM == DF_INTER ? 1 : 4;
#endif
  constexpr uint32_t CHUNK_B = 8 * 128;            // 1,024 B (8 token rows * 128 code bytes, swizzled)
  constexpr uint32_t SFB_CHUNK = 8 * 16;           // 128 B (8 token rows * 16 ue4m3 scales)
  constexpr uint32_t BAR_OFF = 0;
  constexpr uint32_t RED_OFF = 256, STG_OFF = RED_OFF + K_WARPS * 32 * sizeof(float4);
  constexpr int STAGES = 2;
  constexpr int CHUNKS = nvfp4_stage_chunks(NCHUNKS, STG_OFF + NCHUNKS * (CHUNK_B + SFB_CHUNK));
  // A row's codes are one run of a stage where the stage holds the whole row.
  constexpr bool FULL_ROWS = CHUNKS == NCHUNKS;
  constexpr int COL_STAGES = NCHUNKS / CHUNKS;
  constexpr uint32_t CODE_STRIDE = CHUNKS * 128;
  constexpr uint32_t STAGE_BYTES = ROWS * CODE_STRIDE;
  constexpr uint32_t B_OFF = STG_OFF + STAGES * STAGE_BYTES;
  constexpr uint32_t SFB_OFF = B_OFF + NCHUNKS * CHUNK_B;
  static_assert(SFB_OFF + NCHUNKS * SFB_CHUNK <= PHASE_SMEM_BYTES, "NVFP4 GEMV smem fits 94 KB");

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int row_tiles = (N_rows + ROWS - 1) / ROWS;
  // (a paired sink's unit is a tile of each half)
  const int units = Sink::PAIRED ? row_tiles / 2 : row_tiles, per_unit = Sink::PAIRED ? 2 : 1;
  const int begin_unit = blockIdx.x * units / gridDim.x;
  const int end_unit = (blockIdx.x + 1) * units / gridDim.x;
  fence_proxy_async();
  __syncthreads();
  sink.before_fill();
  if (begin_unit >= end_unit) return;
  auto tile_of = [&](int j) { return Sink::PAIRED ? begin_unit + (j >> 1) + (j & 1) * units : begin_unit + j; };

  const uint32_t bar0 = smem_u32(smem + BAR_OFF);
  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) mbar_init(bar0 + 8 * i, 1);
    mbar_fence_init();
  }
  fence_proxy_async();
  __syncthreads();

  const uint32_t row_bytes = K_DIM / 2;
  const uint32_t kgroups = K_DIM / 64;
  const uint64_t pol = pol_evict_first();
  const int total_stages = (end_unit - begin_unit) * per_unit * COL_STAGES;

  auto issue_stage = [&](int st, int slot) {
    const int row0 = tile_of(st / COL_STAGES) * ROWS;
    const int valid_r = min(ROWS, N_rows - row0);
    const uint32_t bar = bar0 + 8 * slot;
    const uint32_t d_a = smem_u32(smem + STG_OFF + slot * STAGE_BYTES);
    if (lane == 0) {
      mbar_expect_tx(bar, valid_r * CODE_STRIDE);
      const size_t group = static_cast<size_t>(row0 / 128) * kgroups + (st % COL_STAGES) * CHUNKS * 4;
      prefetch_l2_pol(W.scales + group * 512, CHUNKS * 4 * 512, pol);
    }
    __syncwarp();
    if constexpr (FULL_ROWS) {
      if (lane == 0) bulk_g2s_pol(d_a, W.codes + static_cast<size_t>(row0) * row_bytes, valid_r * CODE_STRIDE, bar, pol);
    } else {
      // (a lane a row: weight rows arrive in linear order, only the activation tile uses an XOR swizzle)
      const uint32_t column = (st % COL_STAGES) * CODE_STRIDE;
      if (lane < valid_r) {
        bulk_g2s_pol(d_a + lane * CODE_STRIDE, W.codes + static_cast<size_t>(row0 + lane) * row_bytes + column, CODE_STRIDE, bar, pol);
      }
    }
  };

  if (warp == 8) issue_stage(0, 0);

  // Quantize activation slices into persistent swizzled code and scale buffers.
  constexpr int QSLICE = STAGE_BYTES / (TMAX * sizeof(bf16));
  for (int kbase = 0; kbase < K_DIM; kbase += QSLICE) {
    const int kw = min(QSLICE, K_DIM - kbase);
    xload.fill(reinterpret_cast<bf16*>(smem + STG_OFF + STAGE_BYTES), kw, T, kbase, kw, tid);
    __syncthreads();
    const int blocks16 = kw / 16;  // <= 128 blocks per token -> <= 1024 items total
    for (int idx = tid; idx < 8 * blocks16; idx += NTHREADS) {
      const int tok = idx / blocks16, b16 = idx - tok * blocks16;
      float fv[16];
      if (tok < T) {
        const bf16* sp = reinterpret_cast<const bf16*>(smem + STG_OFF + STAGE_BYTES) + tok * kw + b16 * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sp + 2 * i));
          fv[2 * i] = p.x;
          fv[2 * i + 1] = p.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) fv[i] = 0.f;
      }
      uint32_t qb[2];
      uint8_t sf;
      quant_nvfp4_16(fv, W.inv_in_scale, qb, sf);
      const int block16 = kbase / 16 + b16;
      const int gchunk = block16 / 16;
      const int in_chunk_b16 = block16 % 16;              // 0..15 (8 bytes each -> 128 bytes total; 2 blocks per 16B unit)
      const int unit16 = in_chunk_b16 >> 1;           // 0..7
      const int half8 = (in_chunk_b16 & 1) * 8;
      const uint32_t swz_off = gchunk * CHUNK_B + tok * 128 + ((unit16 ^ tok) << 4) + half8;
      *reinterpret_cast<uint2*>(smem + B_OFF + swz_off) = make_uint2(qb[0], qb[1]);
      smem[SFB_OFF + gchunk * SFB_CHUNK + tok * 16 + in_chunk_b16] = sf;
    }
    fence_proxy_async();
    __syncthreads();
  }

  if (warp == 8 && total_stages > 1) issue_stage(1, 1);
  float4* partials = reinterpret_cast<float4*>(smem + RED_OFF);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float held[4] = {0.f, 0.f, 0.f, 0.f};
  for (int st = 0; st < total_stages; ++st) {
    const int slot = st % STAGES;
    const uint32_t par = (st / STAGES) & 1u;
    mbar_wait(bar0 + 8 * slot, par);
    const int row0 = tile_of(st / COL_STAGES) * ROWS;
    const bool last_slice = st % COL_STAGES == COL_STAGES - 1;
    if (warp < K_WARPS) {
      if (st % COL_STAGES == 0) acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll 1
      for (int chunk = warp; chunk < CHUNKS; chunk += K_WARPS) {
        const int kc = (st % COL_STAGES) * CHUNKS + chunk;
        const uint32_t sa = smem_u32(smem + STG_OFF + slot * STAGE_BYTES + chunk * 128);
        const uint8_t* sfs = W.scales + (static_cast<size_t>(row0 / 128) * kgroups + kc * 4) * 512;
        const uint32_t bco = smem_u32(smem + B_OFF + kc * CHUNK_B);
        const uint32_t bsc = smem_u32(smem + SFB_OFF + kc * SFB_CHUNK);
        // Each compute warp owns 16 rows across the four K=64 MMA instructions.
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t b[2];
          {
            const uint32_t r = lane & 7, u = 2 * s + ((lane >> 3) & 1);
            ldsm_x2(b, bco + r * 128 + ((u ^ r) << 4));
          }
          uint32_t sfb;
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sfb) : "r"(bsc + g * 16 + s * 4));
          uint32_t a[4];
          {
            const int q = lane >> 3, r8 = lane & 7;
            const int row = min(r8 + 8 * (q & 1), N_rows - row0 - 1), u = 2 * s + (q >> 1);
            ldsm_x4(a, sa + row * CODE_STRIDE + (u << 4));
          }
          const int srow = (row0 & 127) + g + 8 * (t & 1);
          const uint32_t sfa = __ldg(reinterpret_cast<const uint32_t*>(sfs + s * 512 + (srow & 31) * 16 + (srow >> 5) * 4));
          mma_nvf4(acc, a, b, sfa, sfb);
        }
      }
      if (last_slice) partials[tid] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    fence_proxy_async();
    __syncthreads();
    if (warp == 0 && last_slice) {
#pragma unroll
      for (int w = 1; w < K_WARPS; ++w) {
        const float4 other = partials[w * 32 + lane];
        acc[0] += other.x;
        acc[1] += other.y;
        acc[2] += other.z;
        acc[3] += other.w;
      }
      const int r0 = row0 + g;
      const int tk0 = 2 * t;
      const float sc = W.alpha;
      if constexpr (Sink::CUSTOM) {
        const float v[4] = {acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc};
        sink.emit(r0, tk0, v, held);
      } else if (WRITE_BF16) {
        if (r0 < N_rows && tk0 < T) y_bf16[static_cast<size_t>(tk0) * ldy + r0] = f2b(acc[0] * sc);
        if (r0 < N_rows && tk0 + 1 < T) y_bf16[static_cast<size_t>(tk0 + 1) * ldy + r0] = f2b(acc[1] * sc);
        if (r0 + 8 < N_rows && tk0 < T) y_bf16[static_cast<size_t>(tk0) * ldy + r0 + 8] = f2b(acc[2] * sc);
        if (r0 + 8 < N_rows && tk0 + 1 < T) y_bf16[static_cast<size_t>(tk0 + 1) * ldy + r0 + 8] = f2b(acc[3] * sc);
      } else {
        if (r0 < N_rows && tk0 < T) y_f32[static_cast<size_t>(tk0) * ldy + r0] = acc[0] * sc;
        if (r0 < N_rows && tk0 + 1 < T) y_f32[static_cast<size_t>(tk0 + 1) * ldy + r0] = acc[1] * sc;
        if (r0 + 8 < N_rows && tk0 < T) y_f32[static_cast<size_t>(tk0) * ldy + r0 + 8] = acc[2] * sc;
        if (r0 + 8 < N_rows && tk0 + 1 < T) y_f32[static_cast<size_t>(tk0 + 1) * ldy + r0 + 8] = acc[3] * sc;
      }
    }
    if constexpr (std::is_base_of_v<CollectLogits, Sink>) {
      static_assert(SFB_OFF + NCHUNKS * SFB_CHUNK + Sink::BYTES <= PHASE_SMEM_BYTES);
      if (last_slice) sink.finish_tile(row0, ROWS, st + 1 == total_stages);
    }
    // Other warps may reach the next reduction before warp zero has read these sums.
    if (last_slice) __syncthreads();
    if (warp == 8 && st + STAGES < total_stages) issue_stage(st + STAGES, slot);
  }
  __syncthreads();
  retire_stages(smem + STG_OFF, min(STAGES, total_stages) * STAGE_BYTES);
  __syncthreads();
  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) mbar_inval(bar0 + 8 * i);
  }
  fence_proxy_async();
  __syncthreads();
}
#endif

}  // namespace q4_gemv
