#pragma once
#include <math_constants.h>
#include "gemv.cuh"
#include "runtime.cuh"
#include "gdn.cuh"  // The two attention layers share the tiled BF16 projection.

namespace q4_qsa {
using namespace q4;
using q4_attention::Projection;
using q4_attention::sigmoid;

constexpr int WARP = 32, HALF_ROT = QSA_ROT / 2;
constexpr int BUDGET = QSA_KB * QSA_CR;
constexpr int CHUNK = 64, SPLITS = (BUDGET + QSA_CR - 1 + CHUNK - 1) / CHUNK;
struct alignas(16) Partial {
  float maximum, denominator, pad[2];
  float value[QSA_HD];
};
struct Scratch {
  bf16 proj[TMAX][QSA_QKV_ROWS];
  bf16 query[TMAX][QSA_QH][QSA_HD];
  bf16 key[TMAX][QSA_KVH][QSA_HD];
  bf16 gated[TMAX][QSA_OIN];
  int arrivals[TMAX][QSA_QH];
  int selected[TMAX][QSA_KB];
  Partial partial[TMAX][QSA_QH][SPLITS];
  // The allocation continues with TMAX rows of floor(maximum sequence length / CR) float scores.
  __device__ float* scores(int t, int length) { return reinterpret_cast<float*>(this + 1) + t * (length / QSA_CR); }
};
Q4_HD constexpr size_t scratch_bytes(int max_length) {
  return sizeof(Scratch) + sizeof(float) * TMAX * (max_length / QSA_CR);
}

struct Pages {
  const QsaW& w;
  const StepIn& in;
  __device__ uint8_t* kv(int p, int h) const {
    int b = in.block_tables[w.kv_group][p / w.block_size];
    return w.kv_base + b * w.kv_stride_blk + (p % w.block_size) * w.kv_stride_tok + h * w.kv_stride_head;
  }
  __device__ bf16* comp(int c) const {
    int groups = w.block_size / QSA_CR;
    int b = in.block_tables[w.comp_group][c / groups];
    return w.comp_base + b * w.comp_stride_blk + (c % groups) * w.comp_stride_row;
  }
  __device__ bf16* ring(int p) const {
    return w.ring_base + in.block_tables[w.ring_group][0] * w.ring_stride_blk + (p % w.ring_cap) * w.ring_stride_slot;
  }
};

__device__ inline void store_pair(uint8_t* row, int d, float x, float y) {
#if Q4_KV_FP8
  uint16_t bits;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(bits) : "f"(x), "f"(y));
  *reinterpret_cast<uint16_t*>(row + d) = bits;
#else
  *reinterpret_cast<uint32_t*>(reinterpret_cast<bf16*>(row) + d) = pack_bf16x2(x, y);
#endif
}

// Lane i owns elements i, i+32, ... including the two halves of a NeoX pair.
template <int D>
__device__ inline void norm_rope(float (&x)[D / WARP], const bf16* norm, const bf16* rope, int64_t position) {
  int lane = threadIdx.x % WARP;
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < D / WARP; ++j) sum += x[j] * x[j];
  float scale = rsqrtf(warp_sum(sum) / D + 1.e-6f);
#pragma unroll
  for (int j = 0; j < D / WARP; ++j)
    x[j] = bfr(x[j] * scale * (1.f + b2f(norm[j * WARP + lane])));
  const bf16* cs = rope + position * QSA_ROT + lane;
  float c = b2f(cs[0]), s = b2f(cs[HALF_ROT]);
  float lo = x[0], hi = x[1];
  float a = hi * s, b = lo * s;
  if constexpr (D == QSA_ID) { a = bfr(a); b = bfr(b); }
  x[0] = bfr(fmaf(lo, c, -a));
  x[1] = bfr(fmaf(hi, c, b));
}
__device__ inline int axis() {
  int i = threadIdx.x % WARP;
  return i % 3 == 2 && i >= 30 ? 0 : i % 3;
}

__device__ inline void qkv(const StepArgs& a, int layer, PhaseSmem ps
#if Q4_ARCH_SM103
                           , bool wait_u_attn = false
#endif
                           ) {
  auto& s = *static_cast<Scratch*>(a.scratch[SCR_QSA]);
#if Q4_ARCH_SM103
  using P = Projection<HID, false>;
  P::run(a.act.u_attn, a.layers[layer].qsa.qkv, QSA_QKV_ROWS, a.in->T, s.proj[0],
         *reinterpret_cast<P::Storage*>(ps.base), nullptr, nullptr, nullptr, nullptr, wait_u_attn);
#else
  q4_gemv::run_bf16_k2048<HID, true>(a.layers[layer].qsa.qkv, QSA_QKV_ROWS, a.in->T,
                                      q4_gemv::PlainBf16X{a.act.u_attn, HID}, s.proj[0],
                                      nullptr, QSA_QKV_ROWS, ps.base);
#endif
}

__device__ inline void score(const StepArgs& a, int layer, PhaseSmem ps, bool dense_select = false) {
  const auto& w = a.layers[layer].qsa;
  const StepIn& in = *a.in;
  Pages pages{w, in};
  auto& s = *static_cast<Scratch*>(a.scratch[SCR_QSA]);
  static_assert(TMAX * QSA_IH * QSA_ID * sizeof(bf16) <= q4_attention::SMEM_LIMIT);
  auto iq = reinterpret_cast<bf16 (*)[QSA_IH][QSA_ID]>(ps.base);
  int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
  int iw = warp * gridDim.x + blockIdx.x, step = gridDim.x * NWARP;
  int groups = in.L / QSA_CR;
  bool sparse = groups > QSA_KB;
  if (sparse) {
    for (int item = warp; item < in.T * QSA_IH; item += NWARP) {
      int t = item / QSA_IH, h = item % QSA_IH;
      float x[QSA_ID / WARP];
#pragma unroll
      for (int j = 0; j < QSA_ID / WARP; ++j) x[j] = b2f(s.proj[t][QSA_IQCOL + h * QSA_ID + j * WARP + lane]);
      norm_rope<QSA_ID>(x, w.idx_q_norm, a.g.rope_cos_sin, in.positions[axis()][t]);
#pragma unroll
      for (int j = 0; j < QSA_ID / WARP; ++j) iq[t][h][j * WARP + lane] = f2b(x[j]);
    }
    __syncthreads();
  }
  auto load_key = [&](int c, float (&k)[QSA_ID / WARP]) {
    bf16* compressed = pages.comp(c);
    if (c >= in.ctx / QSA_CR) {
      int start = c * QSA_CR;
#pragma unroll
      for (int o = 0; o < QSA_CR; ++o) {
        int p = start + o;
        const bf16* raw = p < in.ctx ? pages.ring(p) : &s.proj[p - in.ctx][QSA_IKCOL];
#pragma unroll
        for (int j = 0; j < QSA_ID / WARP; ++j) k[j] += b2f(raw[j * WARP + lane]);
      }
#pragma unroll
      for (int j = 0; j < QSA_ID / WARP; ++j) k[j] = bfr(k[j] / QSA_CR);
      int64_t pos = start < in.ctx ? reinterpret_cast<const int64_t*>(pages.ring(start) + QSA_ID)[axis()]
                                   : in.positions[axis()][start - in.ctx];
      norm_rope<QSA_ID>(k, w.idx_k_norm, a.g.rope_cos_sin, pos);
#pragma unroll
      for (int j = 0; j < QSA_ID / WARP; ++j) compressed[j * WARP + lane] = f2b(k[j]);
    } else {
#pragma unroll
      for (int j = 0; j < QSA_ID / WARP; ++j) k[j] = b2f(compressed[j * WARP + lane]);
    }
  };
  if (sparse) {
    // Sixteen compressed keys form A. Each warp uses two tokens' four index heads as B.
    constexpr int KEY_STRIDE = QSA_ID + 8, TOKENS_PER_WARP = 8 / QSA_IH;
    static_assert(NWARP == 16 && QSA_IH == 4 && QSA_ID % 16 == 0);
    static_assert((TMAX * QSA_IH * QSA_ID + NWARP * KEY_STRIDE) * sizeof(bf16) <= q4_attention::SMEM_LIMIT);
    auto keys = reinterpret_cast<bf16 (*)[KEY_STRIDE]>(iq + TMAX);
    for (int base = blockIdx.x * NWARP; base < groups; base += gridDim.x * NWARP) {
      float k[QSA_ID / WARP] = {};
      if (base + warp < groups) load_key(base + warp, k);
#pragma unroll
      for (int j = 0; j < QSA_ID / WARP; ++j) keys[warp][j * WARP + lane] = f2b(k[j]);
      __syncthreads();
      if (warp * TOKENS_PER_WARP < in.T) {
        int group = lane / 4, pair = 2 * (lane % 4);
        int q = 8 * warp + group;
        float acc[4] = {};
#pragma unroll
        for (int col = 0; col < QSA_ID; col += 16) {
          uint32_t kfrag[4], q0 = 0, q1 = 0;
          ldsm_x4(kfrag, smem_u32(&keys[lane % 8 + 8 * ((lane / 8) & 1)][col + 8 * (lane / 16)]));
          if (q < in.T * QSA_IH) {
            const bf16* x = &iq[q / QSA_IH][q % QSA_IH][col + pair];
            q0 = *reinterpret_cast<const uint32_t*>(x);
            q1 = *reinterpret_cast<const uint32_t*>(x + 8);
          }
          mma_bf16(acc, kfrag[0], kfrag[1], kfrag[2], kfrag[3], q0, q1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) if (acc[j] < 0.f) acc[j] = 0.f;
        float x = acc[0] + acc[1], y = acc[2] + acc[3];
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        y += __shfl_xor_sync(0xffffffffu, y, 1);
        int t = warp * TOKENS_PER_WARP + pair / QSA_IH;
        if (!(lane & 1) && t < in.T) {
          if (base + group < groups) s.scores(t, in.L)[base + group] = x;
          if (base + group + 8 < groups) s.scores(t, in.L)[base + group + 8] = y;
        }
      }
      __syncthreads();
    }
  } else {
    for (int c = in.ctx / QSA_CR + iw; c < groups; c += step) {
      float k[QSA_ID / WARP] = {};
      load_key(c, k);
    }
  }

  int heads = in.T * (QSA_QH + QSA_KVH);
  for (int head = warp * gridDim.x + blockIdx.x; head < heads; head += step) {
    int t = head / (QSA_QH + QSA_KVH), h = head % (QSA_QH + QSA_KVH);
    bool query = h < QSA_QH;
    int col = query ? h * 2 * QSA_HD : QSA_KCOL + (h - QSA_QH) * QSA_HD;
    float x[QSA_HD / WARP];
#pragma unroll
    for (int j = 0; j < QSA_HD / WARP; ++j) x[j] = b2f(s.proj[t][col + j * WARP + lane]);
    norm_rope<QSA_HD>(x, query ? w.q_norm : w.k_norm, a.g.rope_cos_sin, in.positions[axis()][t]);
    bf16* dest = query ? s.query[t][h] : s.key[t][h - QSA_QH];
#pragma unroll
    for (int j = 0; j < QSA_HD / WARP; ++j) dest[j * WARP + lane] = f2b(x[j]);
    if (dense_select && !query) {
      int hv = h - QSA_QH;
      uint8_t* kv = pages.kv(in.ctx + t, hv);
#pragma unroll
      for (int j = 0; j < QSA_HD / WARP; ++j) {
        int d = j * WARP + lane;
        float other = __shfl_down_sync(0xffffffffu, x[j], 1);
        if (!(lane & 1)) {
          const bf16* v = &s.proj[t][QSA_VCOL + hv * QSA_HD + d];
          store_pair(kv, d, x[j], other);
          store_pair(kv, QSA_HD + d, b2f(v[0]), b2f(v[1]));
        }
      }
    }
  }
  if (dense_select) {
    for (int t = blockIdx.x; t < in.T; t += gridDim.x) {
      int visible = (in.ctx + t + 1) / QSA_CR;
      for (int i = threadIdx.x; i < visible; i += NTHREADS) s.selected[t][i] = i;
      if (threadIdx.x < QSA_KVH) s.arrivals[t][threadIdx.x * QSA_GRP] = 0;
    }
  }
}

struct Histogram {
  int bins[256], prefix_count, remaining;
  uint64_t prefix;
};
__device__ inline uint64_t rank_key(const float* scores, int i) {
  return (uint64_t(__float_as_uint(scores[i])) << 32) | uint32_t(~i);
}
__device__ inline void append_ring(const Pages& pages, const Scratch& s) {
  const auto& in = pages.in;
  const auto& w = pages.w;
  int tid = threadIdx.x;
  for (int i = max(0, in.T - w.ring_cap) * QSA_ID + blockIdx.x * NTHREADS + tid; i < in.T * QSA_ID; i += gridDim.x * NTHREADS) {
    int t = i / QSA_ID, d = i % QSA_ID;
    bf16* row = pages.ring(in.ctx + t);
    row[d] = s.proj[t][QSA_IKCOL + d];
    if (d < 3) reinterpret_cast<int64_t*>(row + QSA_ID)[d] = in.positions[d][t];
  }
}
__device__ inline void select(const StepArgs& a, int layer, PhaseSmem ps) {
  const auto& in = *a.in;
  const auto& w = a.layers[layer].qsa;
  Pages pages{w, in};
  auto& s = *static_cast<Scratch*>(a.scratch[SCR_QSA]);
  int tid = threadIdx.x;
  for (int head = blockIdx.x; head < in.T * QSA_KVH; head += gridDim.x) {
    if (tid < QSA_HD / 2) {
      int t = head / QSA_KVH, h = head % QSA_KVH, d = 2 * tid;
      uint8_t* row = pages.kv(in.ctx + t, h);
      const bf16* v = &s.proj[t][QSA_VCOL + h * QSA_HD + d];
      store_pair(row, d, b2f(s.key[t][h][d]), b2f(s.key[t][h][d + 1]));
      store_pair(row, QSA_HD + d, b2f(v[0]), b2f(v[1]));
    }
  }
  for (int i = blockIdx.x * NTHREADS + tid; i < in.T * QSA_QH; i += gridDim.x * NTHREADS)
    s.arrivals[i / QSA_QH][i % QSA_QH] = 0;
  append_ring(pages, s);
  static_assert(sizeof(Histogram) <= q4_attention::SMEM_LIMIT);
  auto& hist = *reinterpret_cast<Histogram*>(ps.base);
  int teams = min(int(gridDim.x), in.T);
  int team = blockIdx.x % teams, part = blockIdx.x / teams;
  int parts = (gridDim.x - 1 - team) / teams + 1;

  for (int t = team; t < in.T; t += teams) {
    int visible = (in.ctx + t + 1) / QSA_CR;
    if (visible <= QSA_KB) {
      if (!part) {
        for (int i = tid; i < visible; i += NTHREADS) s.selected[t][i] = i;
      }
      continue;
    }
    int begin = int(int64_t(visible) * part / parts), end = int(int64_t(visible) * (part + 1) / parts);
    const float* scores = s.scores(t, in.L);
    if (!tid) { hist.prefix = 0; hist.remaining = QSA_KB; }
    __syncthreads();

    // Each team finds the same cutoff, then compacts a disjoint range in logical block order.
    uint64_t mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
      if (tid < 256) hist.bins[tid] = 0;
      __syncthreads();
      uint64_t prefix = hist.prefix;
      for (int i = tid; i < visible; i += NTHREADS) {
        uint64_t key = rank_key(scores, i);
        if ((key & mask) == prefix) atomicAdd(&hist.bins[(key >> shift) & 255], 1);
      }
      __syncthreads();
      if (tid < WARP) {
        int top = 255 - tid * 8, count = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) count += hist.bins[top - j];
        int prefix_count = count;
#pragma unroll
        for (int off = 1; off < WARP; off *= 2) {
          int earlier = __shfl_up_sync(0xffffffffu, prefix_count, off);
          if (tid >= off) prefix_count += earlier;
        }
        int left = hist.remaining - (prefix_count - count);
        __syncwarp();
        if (left > 0 && left <= count) {
          int digit = top;
          while (left > hist.bins[digit]) left -= hist.bins[digit--];
          hist.prefix |= uint64_t(digit) << shift;
          hist.remaining = left == hist.bins[digit] ? 0 : left;
        }
      }
      mask |= uint64_t(255) << shift;
      __syncthreads();
      if (!hist.remaining) break;
    }
    uint64_t cutoff = hist.prefix;
    if (!tid) hist.prefix_count = 0;
    __syncthreads();
    int previous = 0;
    for (int i = tid; i < begin; i += NTHREADS) previous += rank_key(scores, i) >= cutoff;
    previous = __reduce_add_sync(0xffffffffu, previous);
    if (tid % WARP == 0 && previous) atomicAdd(&hist.prefix_count, previous);
    __syncthreads();
    int base = hist.prefix_count, lane = tid % WARP, warp = tid / WARP;
    for (int i = begin; i < end; i += NTHREADS) {
      bool keep = i + tid < end && rank_key(scores, i + tid) >= cutoff;
      unsigned bits = __ballot_sync(0xffffffffu, keep);
      if (!lane) hist.bins[warp] = __popc(bits);
      __syncthreads();
      int offset = base + __popc(bits & ((1u << lane) - 1));
      for (int j = 0; j < NWARP; ++j) {
        int n = hist.bins[j];
        if (j < warp) offset += n;
        base += n;
      }
      if (keep) s.selected[t][offset] = i + tid;
      __syncthreads();
    }
    __syncthreads();
  }
}

#if Q4_KV_FP8
using AttentionScalar = __half;
#else
using AttentionScalar = bf16;
#endif
struct AttentionTile {
  AttentionScalar key[CHUNK][QSA_HD + 8], value[CHUNK][QSA_HD + 8];
  AttentionScalar query[QSA_GRP][QSA_HD + 8], weight[QSA_GRP][CHUNK + 8];
  float score[4][QSA_GRP][CHUNK + 1];
  const uint8_t* kv[CHUNK];
  float scale[QSA_GRP][SPLITS], denominator[QSA_GRP];
  int last;
};
static_assert(sizeof(AttentionTile) <= q4_attention::SMEM_LIMIT);

__device__ inline void stage_kv(AttentionScalar* dst, const uint8_t* src, int d, bool visible) {
  uint4 group = {};
  if (visible) {
#if Q4_KV_FP8
    uint2 bytes;
    if ((reinterpret_cast<uintptr_t>(src) & 7) == 0) bytes = *reinterpret_cast<const uint2*>(src + d);
    else __builtin_memcpy(&bytes, src + d, sizeof(bytes));
    uint16_t bits[4];
    uint32_t words[4];
    __builtin_memcpy(bits, &bytes, sizeof(bits));
#pragma unroll
    for (int i = 0; i < 4; ++i)
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(words[i]) : "h"(bits[i]));
    __builtin_memcpy(&group, words, sizeof(group));
#else
    const bf16* input = reinterpret_cast<const bf16*>(src) + d;
    if ((reinterpret_cast<uintptr_t>(input) & 15) == 0) {
#if Q4_ARCH_SM121
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::
#else
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
#endif
                   "r"(smem_u32(dst)), "l"(input) : "memory");
      return;
    }
    __builtin_memcpy(&group, input, sizeof(group));
#endif
  }
  *reinterpret_cast<uint4*>(dst) = group;
}

__device__ inline void attend(const StepArgs& a, int layer, PhaseSmem ps
#if Q4_ARCH_SM103
                              , bool sig_core = false
#endif
                              ) {
  const StepIn& in = *a.in;
  Pages pages{a.layers[layer].qsa, in};
  auto& s = *static_cast<Scratch*>(a.scratch[SCR_QSA]);
  auto& tile = *reinterpret_cast<AttentionTile*>(ps.base);
  int capacity = min(in.L, BUDGET + QSA_CR - 1);
  constexpr int chunk = CHUNK;
  int splits = (capacity + chunk - 1) / chunk;
  const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
  const int row = lane % 8, sub = lane / 8, pair = 2 * (lane % 4), group = lane / 4;
  const int heads = in.T * QSA_KVH, items = heads * splits;
  for (int item = blockIdx.x; item < items; item += gridDim.x) {
    int t = item % in.T, hv = item / in.T % QSA_KVH, split = item / heads;
    int length = in.ctx + t + 1, full = min(length / QSA_CR, QSA_KB) * QSA_CR;
    int count = full + length % QSA_CR, active = (count + chunk - 1) / chunk;
    if (split >= active) continue;
    int n = min(chunk, count - split * chunk);
    if (tid < CHUNK) {
      const uint8_t* kv = nullptr;
      if (tid < n) {
        int i = split * chunk + tid;
        int pos = i < full ? s.selected[t][i / QSA_CR] * QSA_CR + i % QSA_CR : length - length % QSA_CR + i - full;
        kv = pages.kv(pos, hv);
      }
      tile.kv[tid] = kv;
    }
    if (warp < QSA_GRP) {
      uint4 group = *reinterpret_cast<const uint4*>(&s.query[t][hv * QSA_GRP + warp][8 * lane]);
#if Q4_KV_FP8
      // A finite RMS-normalized component is at most sqrt(256) in magnitude: scaled by the norm's weight and rotated,
      // the query stays far inside FP16's range, so the conversion keeps it.
      bf16 values[8];
      __half halves[8];
      __builtin_memcpy(values, &group, sizeof(group));
#pragma unroll
      for (int i = 0; i < 8; ++i) halves[i] = __float2half_rn(b2f(values[i]));
      __builtin_memcpy(&group, halves, sizeof(group));
#endif
      *reinterpret_cast<uint4*>(&tile.query[warp][8 * lane]) = group;
    }
    __syncthreads();

    // Each KV vector supplies all eight queries. V can finish staging during QK.
    for (int i = warp; i < CHUNK; i += NWARP) {
      const uint8_t* kv = tile.kv[i];
      stage_kv(&tile.key[i][8 * lane], kv, 8 * lane, i < n);
#if Q4_KV_FP8
      stage_kv(&tile.value[i][8 * lane], kv, QSA_HD + 8 * lane, i < n);
#endif
    }
#if !Q4_KV_FP8
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int i = warp; i < CHUNK; i += NWARP)
      stage_kv(&tile.value[i][8 * lane], tile.kv[i], QSA_HD + 8 * lane, i < n);
    asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
#endif
    __syncthreads();
    const int pos = (warp / 4) * 16, col = (warp % 4) * 64;
    float dots[4] = {};
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      uint32_t keys[4], queries[2];
      ldsm_x4(keys, smem_u32(&tile.key[pos + row + 8 * (sub & 1)][col + k + 8 * (sub / 2)]));
      ldsm_x2(queries, smem_u32(&tile.query[row][col + k + 8 * (sub & 1)]));
      if constexpr (Q4_KV_FP8) mma_f16(dots, keys[0], keys[1], keys[2], keys[3], queries[0], queries[1]);
      else mma_bf16(dots, keys[0], keys[1], keys[2], keys[3], queries[0], queries[1]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) tile.score[warp % 4][pair + (i & 1)][pos + group + 8 * (i / 2)] = dots[i];
    __syncthreads();

    if (warp < QSA_GRP) {
      float score[2], maximum = -CUDART_INF_F;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int i = lane + j * WARP;
        float dot = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) dot += tile.score[k][warp][i];
        score[j] = i < n ? dot * rsqrtf(float(QSA_HD)) : -CUDART_INF_F;
        maximum = fmaxf(maximum, score[j]);
      }
#pragma unroll
      for (int off = WARP / 2; off; off /= 2) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, off));
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float p = lane + j * WARP < n ? expf(score[j] - maximum) : 0.f;
        sum += p;
#if Q4_KV_FP8
        tile.weight[warp][lane + j * WARP] = __float2half_rn(p);
#else
        tile.weight[warp][lane + j * WARP] = f2b(p);
#endif
      }
      sum = warp_sum(sum);
      if (!lane) {
        Partial& part = s.partial[t][hv * QSA_GRP + warp][split];
        part.maximum = maximum;
        part.denominator = sum;
      }
    }
#if !Q4_KV_FP8
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();

    // Transposing V at the matrix load gives sixteen output features by eight heads.
    float values[4] = {};
#pragma unroll
    for (int k = 0; k < CHUNK; k += 16) {
      uint32_t v[4], p[2];
      ldsm_x4_t(v, smem_u32(&tile.value[k + row + 8 * (sub / 2)][warp * 16 + 8 * (sub & 1)]));
      ldsm_x2(p, smem_u32(&tile.weight[row][k + 8 * (sub & 1)]));
      if constexpr (Q4_KV_FP8) mma_f16(values, v[0], v[1], v[2], v[3], p[0], p[1]);
      else mma_bf16(values, v[0], v[1], v[2], v[3], p[0], p[1]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int head = hv * QSA_GRP + pair + (i & 1);
      s.partial[t][head][split].value[warp * 16 + group + 8 * (i / 2)] = values[i];
    }
    __syncthreads();
    if (!tid) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(&s.arrivals[t][hv * QSA_GRP]) : "memory");
      tile.last = old == active - 1;
    }
    __syncthreads();
    if (tile.last) {
      if (warp < QSA_GRP) {
        const Partial* p = s.partial[t][hv * QSA_GRP + warp];
        float m = -CUDART_INF_F;
        for (int k = lane; k < active; k += WARP) m = fmaxf(m, p[k].maximum);
#pragma unroll
        for (int off = WARP / 2; off; off /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        float denom = 0.f;
        for (int k = lane; k < active; k += WARP) {
          float scale = expf(p[k].maximum - m);
          tile.scale[warp][k] = scale;
          denom = fmaf(scale, p[k].denominator, denom);
        }
        denom = warp_sum(denom);
        if (!lane) tile.denominator[warp] = denom;
      }
      __syncthreads();
      int head = tid / (QSA_HD / 4), h = hv * QSA_GRP + head, d = (tid % (QSA_HD / 4)) * 4;
      float sum = tile.denominator[head], out[4] = {};
      const Partial* p = s.partial[t][h];
#if Q4_ARCH_SM103 && !Q4_KV_FP8
#pragma unroll 4
#endif
      for (int k = 0; k < active; ++k) {
        float scale = tile.scale[head][k];
        float4 v = *reinterpret_cast<const float4*>(&p[k].value[d]);
        out[0] = fmaf(scale, v.x, out[0]);
        out[1] = fmaf(scale, v.y, out[1]);
        out[2] = fmaf(scale, v.z, out[2]);
        out[3] = fmaf(scale, v.w, out[3]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float gate = sigmoid(b2f(s.proj[t][(2 * h + 1) * QSA_HD + d + j]));
        s.gated[t][h * QSA_HD + d + j] = f2b(bfr(out[j] / sum) * gate);
      }
      if (!tid) s.arrivals[t][hv * QSA_GRP] = 0;
#if Q4_ARCH_SM103
      __syncthreads();
      if (sig_core) q4_dag_signal(DAG_ATTN_CORE);
#endif
    }
    __syncthreads();
  }
}

__device__ __noinline__ void outproj(const StepArgs& a, int layer, PhaseSmem ps
#if Q4_ARCH_SM103
                                     , bool wait_core = false
#endif
                                     ) {
  const auto& s = *static_cast<Scratch*>(a.scratch[SCR_QSA]);
  using P = Projection<QSA_OIN>;
  auto& tile = *reinterpret_cast<P::Storage*>(ps.base);
#if Q4_ARCH_SM103
  P::run(s.gated[0], a.layers[layer].qsa.o_proj, HID, a.in->T, a.act.B_attn, tile, nullptr, nullptr, wait_core);
#else
  P::run(s.gated[0], a.layers[layer].qsa.o_proj, HID, a.in->T, a.act.B_attn, tile);
#endif
}

__device__ __noinline__ void whole(const StepArgs& a, int layer, PhaseSmem ps
#if Q4_ARCH_SM103
                                   , bool wait_u_attn = false, bool sig_b_attn = false
#endif
                                   ) {
#if Q4_ARCH_SM103
  // Chain 7b (10x): ZERO grid.sync() inside QSA!
  //   attend -> DAG_ATTN_CORE -> o_proj (72 idle CTAs at short ctx / 136 early CTAs at long ctx park 50% of o_proj!)
  qkv(a, layer, ps, wait_u_attn);
  q4_dag_barrier(DAG_INPROJ_DONE);
  bool dense = a.in->L / QSA_CR <= QSA_KB;
  score(a, layer, ps, dense);
  q4_dag_barrier(DAG_INPROJ_DONE);
  if (dense) {
    // Every compressed key has consumed its old ring entries. Appending the
    // new raw keys is independent of attention over the paged K/V cache.
    append_ring({a.layers[layer].qsa, *a.in}, *static_cast<Scratch*>(a.scratch[SCR_QSA]));
  } else {
    select(a, layer, ps);
    q4_dag_barrier(DAG_INPROJ_DONE);
  }
  if (threadIdx.x == 0) {
    *q4_dag_goal_smem(DAG_ATTN_CORE) += static_cast<uint32_t>(a.in->T * QSA_KVH);
    *q4_dag_used_smem() = 1u;
  }
  __syncthreads();
  attend(a, layer, ps, true);
  fence_proxy_async();
  __syncthreads();
  outproj(a, layer, ps, true);
  if (sig_b_attn) {
    __syncthreads();
    q4_dag_signal(DAG_B_ATTN);
  }
#else
  qkv(a, layer, ps);
  q4_attention::phase_sync();
  bool dense = a.in->L / QSA_CR <= QSA_KB;
  score(a, layer, ps, dense);
  q4_attention::phase_sync();
  if (dense) {
    append_ring({a.layers[layer].qsa, *a.in}, *static_cast<Scratch*>(a.scratch[SCR_QSA]));
  } else {
    select(a, layer, ps);
    q4_attention::phase_sync();
  }
  attend(a, layer, ps);
  q4_attention::phase_sync();
  outproj(a, layer, ps);
#endif
}

__device__ inline void run(int id, const StepArgs& a, int layer, PhaseSmem ps, int arg = 0) {
#if Q4_ARCH_SM103
  if (id == PH_QSA_QKV && (arg & Q4_ARG_BASE_MASK) == 1) {
    whole(a, layer, ps, (arg & Q4_ARG_DAG_WAIT) != 0, (arg & Q4_ARG_DAG_SIG) != 0);
    return;
  }
#else
  if (id == PH_QSA_QKV && arg == 1) {
    whole(a, layer, ps);
    return;
  }
#endif
  switch (id) {
    case PH_QSA_QKV: qkv(a, layer, ps); break;
    case PH_QSA_SCORE: score(a, layer, ps); break;
    case PH_QSA_SELECT: select(a, layer, ps); break;
    case PH_QSA_ATTEND: attend(a, layer, ps); break;
    case PH_QSA_O: outproj(a, layer, ps); break;
    default: __trap();
  }
}
constexpr int MAX_POSITIONS = 1 << 20;
}  // namespace q4_qsa

#define Q4_QSA_PHASE(id, a, layer, arg, ps) q4_qsa::run(id, a, layer, ps, arg)
#define Q4_SCR_QSA_BYTES q4_qsa::scratch_bytes(q4_qsa::MAX_POSITIONS)
