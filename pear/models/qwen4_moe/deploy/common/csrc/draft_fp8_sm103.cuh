#pragma once
// Included inside namespace q4_head by head_draft.cuh when Q4_ARCH_SM103 is enabled.
// Per-row FP8 (E4M3FN) Draft GEMV suite on SM103:
// Uses contiguous 1D TMA (bulk_g2s_pol, 32-140 KB bulk transfers at ~6.5+ TB/s) with persistent
// mbarriers in Q4DraftTmaPersistent, coalesced SMEM FP16 activation staging overlapped with weight
// TMA, zero-bank-conflict SMEM FP8 reads, hardware cvt.rn.f16x2.e4m3x2 -> native mma_f16, and
// per-row FP32 scaling in the epilogue.
constexpr int DF_XSTRIDE = DF_HID + 8;
constexpr uint32_t DF_XBYTES = TMAX * DF_XSTRIDE * sizeof(uint16_t);

template <int NST>
__device__ __forceinline__ uint32_t advance_df_par_mask(uint32_t par_mask, int total_stages) {
#pragma unroll
  for (int s = 0; s < NST; ++s) {
    const int uses = total_stages > s ? (total_stages - 1 - s) / NST + 1 : 0;
    if (uses & 1) par_mask ^= (1u << s);
  }
  return par_mask;
}

__device__ __forceinline__ void fill_plain_x_f16(uint16_t* xs, const bf16* x, int ldx, int T, int k0, int tid) {
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * NTHREADS;
    const int tok = idx >> 8;
    const int col = (idx & 255) << 3;
    const uint4 v = (tok < T)
                        ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * ldx + k0 + col)))
                        : zero4;
    *reinterpret_cast<uint4*>(xs + static_cast<size_t>(tok) * DF_XSTRIDE + col) = v;
  }
}

__device__ __forceinline__ void fill_conv_x_f16(uint16_t* xs, const bf16* x, const float* f, const bf16* base,
                                                int T, int tid) {
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * NTHREADS;
    const int tok = idx >> 8;
    const int col = (idx & 255) << 3;
    uint4 out = zero4;
    if (tok < T) {
      float xt[8], xp[8], b0[8], b1[8], o[8];
      unpack8(__ldcg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * DF_HID + col)), xt);
      unpack8(tok > 0 ? __ldcg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok - 1) * DF_HID + col)) : zero4, xp);
      unpack8(__ldg(reinterpret_cast<const uint4*>(base + col)), b0);
      unpack8(__ldg(reinterpret_cast<const uint4*>(base + DF_HID + col)), b1);
      const float d0 = bfr(__ldcg(f + static_cast<size_t>(tok) * DF_KP_ROWS + (col >> 4)));
      const float d1 = bfr(__ldcg(f + static_cast<size_t>(tok) * DF_KP_ROWS + DF_NGRP + (col >> 4)));
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        o[e] = tok > 0 ? fmaf(b1[e] + d1, xp[e], (b0[e] + d0) * xt[e]) : (b0[e] + d0) * xt[e];
      }
      out = make_uint4(f32x2_to_f16x2_fast(o[0], o[1]), f32x2_to_f16x2_fast(o[2], o[3]),
                       f32x2_to_f16x2_fast(o[4], o[5]), f32x2_to_f16x2_fast(o[6], o[7]));
    }
    *reinterpret_cast<uint4*>(xs + static_cast<size_t>(tok) * DF_XSTRIDE + col) = out;
  }
}

__device__ __forceinline__ void read_xs_f16(const uint16_t* xs, int g, int off,
                                            uint4& x0, uint4& x1, uint4& x2, uint4& x3) {
  const uint4* p = reinterpret_cast<const uint4*>(xs + static_cast<size_t>(g) * DF_XSTRIDE + off);
  x0 = p[0];
  x1 = p[1];
  x2 = p[2];
  x3 = p[3];
}

__device__ __forceinline__ void df_prefetch_l2(const void* src, uint32_t bytes) {
  if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u && bytes >= 16u) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes & ~15u) : "memory");
  }
}

__device__ __noinline__ void gemv_fp8_k2048_plain(const Nvfp4Mat& W, int N, int T, const bf16* x, float* y,
                                                  uint8_t* smem, uint32_t wait_dag = DAG_COUNT) {
  // Small plain-activation projections (DF_O, DF_CTXKV): direct LDG.256 with preloaded scales.
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int units = (N + 1) / 2;
  const int r0 = 2 * (static_cast<int>(blockIdx.x) * units / static_cast<int>(gridDim.x));
  const int r1 = min(N, 2 * ((static_cast<int>(blockIdx.x) + 1) * units / static_cast<int>(gridDim.x)));
  if (r0 >= r1) {
    if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
    return;
  }

  const uint8_t* Wc = W.codes;
  const float* scales = reinterpret_cast<const float*>(W.scales);
  const int off = warp * 128 + 32 * t;
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

  u64x4 s0 = (r0 + g < r1) ? ldg256_ef(Wc + static_cast<size_t>(r0 + g) * DF_HID + off) : zero;
  u64x4 s1 = (r0 + g + 8 < r1) ? ldg256_ef(Wc + static_cast<size_t>(r0 + g + 8) * DF_HID + off) : zero;
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);

  const bf16* xr = x + static_cast<size_t>(g < T ? g : 0) * DF_HID + off;
  const uint4 x0 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xr))) : zero4;
  const uint4 x1 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xr + 8))) : zero4;
  const uint4 x2 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xr + 16))) : zero4;
  const uint4 x3 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xr + 24))) : zero4;

  float(*red)[NWARP][4][33] = reinterpret_cast<float(*)[NWARP][4][33]>(smem);
  const int epi_i = tid >> 5, epi_l = tid & 31;
  const int epi_row_off = (epi_l >> 2) + 8 * (epi_i >> 1);
  const int epi_tok = 2 * (epi_l & 3) + (epi_i & 1);
  int local = 0;
  for (int row = r0; row < r1; row += 16, ++local) {
    const int buf = local & 1;
    const float my_scale = (tid < 128 && row + epi_row_off < r1) ? __ldg(scales + row + epi_row_off) : 0.f;
    u64x4 n0 = zero, n1 = zero;
    if (row + 16 < r1) {
      n0 = (row + 16 + g < r1) ? ldg256_ef(Wc + static_cast<size_t>(row + 16 + g) * DF_HID + off) : zero;
      n1 = (row + 16 + g + 8 < r1) ? ldg256_ef(Wc + static_cast<size_t>(row + 16 + g + 8) * DF_HID + off) : zero;
    }
    float c0[4] = {}, c1[4] = {};
    mma_fp8_k128(c0, c1, s0, s1, x0, x1, x2, x3);
    s0 = n0;
    s1 = n1;
#pragma unroll
    for (int i = 0; i < 4; ++i) red[buf][warp][i][lane] = c0[i] + c1[i];
    __syncthreads();
    if (tid < 128 && epi_tok < T && row + epi_row_off < r1) {
      float sum = 0.f;
#pragma unroll
      for (int wp = 0; wp < NWARP; ++wp) sum += red[buf][wp][epi_i][epi_l];
      y[static_cast<size_t>(epi_tok) * N + row + epi_row_off] = sum * my_scale;
    }
  }
  __syncthreads();
}

__device__ __noinline__ void gemv_fp8_k2048_conv(const Nvfp4Mat& W, int N, int T, const bf16* x,
                                                 const float* f, const bf16* base, float* y, uint8_t* smem,
                                                 uint32_t wait_dag = DAG_COUNT) {
  // Convolved-activation projection (DF_QKV): 1D TMA (STAGE_ROWS=32) overlapped with coalesced fill_conv_x_f16
  // and preloaded per-row scales.
  constexpr int STAGE_ROWS = 32;
  constexpr int NST = 2;
  constexpr uint32_t STAGE_BYTES = STAGE_ROWS * DF_HID;
  constexpr uint32_t RED_OFF = NST * STAGE_BYTES;
  constexpr uint32_t RED_BYTES = 2 * NWARP * 4 * 33 * sizeof(float);
  constexpr uint32_t X_OFF = (RED_OFF + RED_BYTES + 127u) & ~127u;
  static_assert(X_OFF + DF_XBYTES <= PHASE_SMEM_BYTES, "gemv_fp8_k2048_conv smem");

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool prod = (tid == (NWARP - 1) * 32);
  const int units = (N + 1) / 2;
  const int r0 = 2 * (static_cast<int>(blockIdx.x) * units / static_cast<int>(gridDim.x));
  const int r1 = min(N, 2 * ((static_cast<int>(blockIdx.x) + 1) * units / static_cast<int>(gridDim.x)));
  if (r0 >= r1) {
    if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
    return;
  }

  const int ntiles = (r1 - r0 + STAGE_ROWS - 1) / STAGE_ROWS;
  const uint8_t* Wc = W.codes;
  const float* scales = reinterpret_cast<const float*>(W.scales);
  Q4DraftTmaPersistent* p = q4_df_persistent();
  const bool persist = (p->magic == Q4_DF_BAR_MAGIC);
  const uint32_t bar0 = smem_u32(&p->bar[0]);
  const uint32_t ring0 = smem_u32(smem);
  const uint64_t pol = pol_evict_first();

  fence_proxy_async();
  __syncthreads();
  if (!persist && tid == 0) {
    q4_df_bars_init(p, false);
  }
  if (!persist) __syncthreads();
  const uint32_t par_mask = persist ? p->par_mask : 0u;

  auto issue_tile = [&](int j, int slot) {
    const int row = r0 + j * STAGE_ROWS;
    const int valid = min(STAGE_ROWS, r1 - row);
    const uint32_t bytes = static_cast<uint32_t>(valid) * DF_HID;
    const uint32_t bar = bar0 + 8u * slot;
    mbar_expect_tx(bar, bytes);
    bulk_g2s_pol(ring0 + slot * STAGE_BYTES, Wc + static_cast<size_t>(row) * DF_HID, bytes, bar, pol);
  };

  if (prod) {
    for (int s = 0; s < NST && s < ntiles; ++s) issue_tile(s, s);
  }
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);

  uint16_t* xs = reinterpret_cast<uint16_t*>(smem + X_OFF);
  fill_conv_x_f16(xs, x, f, base, T, tid);
  __syncthreads();

  const int off = warp * 128 + 32 * t;
  uint4 x0, x1, x2, x3;
  read_xs_f16(xs, g, off, x0, x1, x2, x3);

  float(*red)[NWARP][4][33] = reinterpret_cast<float(*)[NWARP][4][33]>(smem + RED_OFF);
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const int g_odd = g & 1;
  const int epi_sub = tid >> 7, epi_lt = tid & 127;
  const int epi_i = epi_lt >> 5, epi_l = epi_lt & 31;
  const int epi_row_off = epi_sub * 16 + (epi_l >> 2) + 8 * (epi_i >> 1);
  const int epi_tok = 2 * (epi_l & 3) + (epi_i & 1);

  for (int j = 0; j < ntiles; ++j) {
    const int slot = j & 1;
    const uint32_t par = ((par_mask >> slot) ^ static_cast<uint32_t>(j >> 1)) & 1u;
    const int row = r0 + j * STAGE_ROWS;
    const int valid = min(STAGE_ROWS, r1 - row);
    const float my_scale = (tid < 256 && epi_row_off < valid) ? __ldg(scales + row + epi_row_off) : 0.f;
    mbar_wait(bar0 + 8u * slot, par);

    const uint8_t* tile_ptr = smem + slot * STAGE_BYTES;
    {
      const u64x4 s0 = (g < valid) ? load_fp8_smem32_zbc(tile_ptr + static_cast<size_t>(g) * DF_HID + off, g_odd) : zero;
      const u64x4 s1 = (g + 8 < valid) ? load_fp8_smem32_zbc(tile_ptr + static_cast<size_t>(g + 8) * DF_HID + off, g_odd) : zero;
      float c0[4] = {}, c1[4] = {};
      mma_fp8_k128(c0, c1, s0, s1, x0, x1, x2, x3);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[0][warp][i][lane] = c0[i] + c1[i];
    }
    if (valid > 16) {
      const u64x4 s0 = (16 + g < valid)
                           ? load_fp8_smem32_zbc(tile_ptr + static_cast<size_t>(16 + g) * DF_HID + off, g_odd)
                           : zero;
      const u64x4 s1 = (24 + g < valid)
                           ? load_fp8_smem32_zbc(tile_ptr + static_cast<size_t>(24 + g) * DF_HID + off, g_odd)
                           : zero;
      float c0[4] = {}, c1[4] = {};
      mma_fp8_k128(c0, c1, s0, s1, x0, x1, x2, x3);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[1][warp][i][lane] = c0[i] + c1[i];
    }
    if (j + NST < ntiles) fence_proxy_async();
    __syncthreads();
    if (tid < 256 && epi_tok < T && epi_row_off < valid) {
      float sum = 0.f;
#pragma unroll
      for (int wp = 0; wp < NWARP; ++wp) sum += red[epi_sub][wp][epi_i][epi_l];
      y[static_cast<size_t>(epi_tok) * N + row + epi_row_off] = sum * my_scale;
    } else if (prod && j + NST < ntiles) {
      issue_tile(j + NST, slot);
    }
    if (j + 1 < ntiles) __syncthreads();
  }

  if (persist) {
    if (tid == 0) p->par_mask = advance_df_par_mask<NST>(par_mask, ntiles);
  } else {
    __syncthreads();
    if (tid == 0) q4_df_bars_inval(p);
  }
  fence_proxy_async();
  __syncthreads();
}

__device__ __noinline__ void gemv_fp8_fc(const Nvfp4Mat& W, int N, int T, const bf16* x, float* y, uint8_t* smem,
                                         uint32_t wait_dag = DAG_COUNT) {
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
  // DF_FC (K=10240, K_PARTS=5): software-pipelined LDG.256 across 5 slices of a.act.aux with preloaded scales.
  constexpr int K = DF_FCK;
  constexpr int K_PARTS = DF_NL;
  constexpr size_t X_PART_STRIDE = static_cast<size_t>(TMAX) * DF_HID;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int units = (N + 1) / 2;
  const int r0 = 2 * (static_cast<int>(blockIdx.x) * units / static_cast<int>(gridDim.x));
  const int r1 = min(N, 2 * ((static_cast<int>(blockIdx.x) + 1) * units / static_cast<int>(gridDim.x)));
  if (r0 >= r1) return;

  const uint8_t* Wc = W.codes;
  const float* scales = reinterpret_cast<const float*>(W.scales);
  const int off = warp * 128 + 32 * t;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const bf16* x_tok_base = x + static_cast<size_t>(g < T ? g : 0) * DF_HID + off;
  float(*red)[NWARP][4][33] = reinterpret_cast<float(*)[NWARP][4][33]>(smem);
  const int epi_i = tid >> 5, epi_l = tid & 31;
  const int epi_row_off = (epi_l >> 2) + 8 * (epi_i >> 1);
  const int epi_tok = 2 * (epi_l & 3) + (epi_i & 1);

  int local = 0;
  for (int row = r0; row < r1; row += 16, ++local) {
    const int buf = local & 1;
    const float my_scale = (tid < 128 && row + epi_row_off < r1) ? __ldg(scales + row + epi_row_off) : 0.f;
    float c0[4] = {}, c1[4] = {};
    const uint8_t* w0_row = Wc + static_cast<size_t>(row + g) * K + off;
    const uint8_t* w1_row = Wc + static_cast<size_t>(row + g + 8) * K + off;
    const bool v0 = (row + g < r1);
    const bool v1 = (row + g + 8 < r1);
    u64x4 s0 = v0 ? ldg256_ef(w0_row) : zero;
    u64x4 s1 = v1 ? ldg256_ef(w1_row) : zero;
#pragma unroll
    for (int part = 0; part < K_PARTS; ++part) {
      u64x4 n0 = zero, n1 = zero;
      if (part + 1 < K_PARTS) {
        const size_t next_col = static_cast<size_t>(part + 1) * DF_HID;
        n0 = v0 ? ldg256_ef(w0_row + next_col) : zero;
        n1 = v1 ? ldg256_ef(w1_row + next_col) : zero;
      }
      const bf16* xp = x_tok_base + static_cast<size_t>(part) * X_PART_STRIDE;
      const uint4 x0 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xp))) : zero4;
      const uint4 x1 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xp + 8))) : zero4;
      const uint4 x2 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xp + 16))) : zero4;
      const uint4 x3 = (g < T) ? bf16x8_to_f16x8_fast(__ldcg(reinterpret_cast<const uint4*>(xp + 24))) : zero4;
      mma_fp8_k128(c0, c1, s0, s1, x0, x1, x2, x3);
      s0 = n0;
      s1 = n1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[buf][warp][i][lane] = c0[i] + c1[i];
    __syncthreads();
    if (tid < 128 && epi_tok < T && row + epi_row_off < r1) {
      float sum = 0.f;
#pragma unroll
      for (int wp = 0; wp < NWARP; ++wp) sum += red[buf][wp][epi_i][epi_l];
      y[static_cast<size_t>(epi_tok) * N + row + epi_row_off] = sum * my_scale;
    }
  }
  __syncthreads();
}

__device__ __noinline__ void gemv_fp8_down(const Nvfp4Mat& W, int N, int T, const bf16* x, float* y, uint8_t* smem,
                                           uint32_t wait_dag = DAG_COUNT) {
  // DF_DOWN (K=6144, K_PARTS=3): 1D TMA (84 KB/CTA on 152 CTAs) overlapped with coalesced X_WHOLE staging,
  // preloaded scales, and write-only output store.
  constexpr int K = DF_INTER;
  constexpr int K_PARTS = 3;
  constexpr int STAGE_ROWS = 16;
  constexpr int NST = 1;
  constexpr uint32_t STAGE_BYTES = STAGE_ROWS * K;
  constexpr uint32_t X_OFF = STAGE_BYTES;
  constexpr uint32_t X_TOTAL = K_PARTS * DF_XBYTES;
  constexpr uint32_t RED_OFF = (X_OFF + X_TOTAL + 127u) & ~127u;
  constexpr uint32_t RED_BYTES = NWARP * 4 * 33 * sizeof(float);
  static_assert(RED_OFF + RED_BYTES <= PHASE_SMEM_BYTES, "gemv_fp8_down smem");

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool prod = (tid == (NWARP - 1) * 32);
  const int units = (N + 1) / 2;
  const int r0 = 2 * (static_cast<int>(blockIdx.x) * units / static_cast<int>(gridDim.x));
  const int r1 = min(N, 2 * ((static_cast<int>(blockIdx.x) + 1) * units / static_cast<int>(gridDim.x)));
  if (r0 >= r1) {
    if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
    return;
  }

  const int ntiles = (r1 - r0 + STAGE_ROWS - 1) / STAGE_ROWS;
  const uint8_t* Wc = W.codes;
  const float* scales = reinterpret_cast<const float*>(W.scales);
  Q4DraftTmaPersistent* p = q4_df_persistent();
  const bool persist = (p->magic == Q4_DF_BAR_MAGIC);
  const uint32_t bar0 = smem_u32(&p->bar[0]);
  const uint32_t ring0 = smem_u32(smem);
  const uint64_t pol = pol_evict_first();

  fence_proxy_async();
  __syncthreads();
  if (!persist && tid == 0) {
    q4_df_bars_init(p, false);
  }
  if (!persist) __syncthreads();
  const uint32_t par_mask = persist ? p->par_mask : 0u;

  auto issue_tile = [&](int j) {
    const int row = r0 + j * STAGE_ROWS;
    const int valid = min(STAGE_ROWS, r1 - row);
    const uint32_t bytes = static_cast<uint32_t>(valid) * K;
    mbar_expect_tx(bar0, bytes);
    bulk_g2s_pol(ring0, Wc + static_cast<size_t>(row) * K, bytes, bar0, pol);
  };

  if (prod) issue_tile(0);
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);

  uint16_t* xs = reinterpret_cast<uint16_t*>(smem + X_OFF);
#pragma unroll
  for (int part = 0; part < K_PARTS; ++part) {
    fill_plain_x_f16(xs + static_cast<size_t>(part) * TMAX * DF_XSTRIDE, x, K, T, part * DF_HID, tid);
  }
  __syncthreads();

  const int off = warp * 128 + 32 * t;
  float(*red)[4][33] = reinterpret_cast<float(*)[4][33]>(smem + RED_OFF);
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const int g_odd = g & 1;
  const int epi_i = tid >> 5, epi_l = tid & 31;
  const int epi_row_off = (epi_l >> 2) + 8 * (epi_i >> 1);
  const int epi_tok = 2 * (epi_l & 3) + (epi_i & 1);

  for (int j = 0; j < ntiles; ++j) {
    const uint32_t par = ((par_mask & 1u) ^ static_cast<uint32_t>(j)) & 1u;
    const int row = r0 + j * STAGE_ROWS;
    const int valid = min(STAGE_ROWS, r1 - row);
    const float my_scale = (tid < 128 && epi_row_off < valid) ? __ldg(scales + row + epi_row_off) : 0.f;
    mbar_wait(bar0, par);

    float c0[4] = {}, c1[4] = {};
#pragma unroll
    for (int part = 0; part < K_PARTS; ++part) {
      uint4 x0, x1, x2, x3;
      read_xs_f16(xs + static_cast<size_t>(part) * TMAX * DF_XSTRIDE, g, off, x0, x1, x2, x3);
      const size_t col_base = static_cast<size_t>(part) * DF_HID + off;
      const u64x4 s0 = (g < valid) ? load_fp8_smem32_zbc(smem + static_cast<size_t>(g) * K + col_base, g_odd) : zero;
      const u64x4 s1 = (g + 8 < valid) ? load_fp8_smem32_zbc(smem + static_cast<size_t>(g + 8) * K + col_base, g_odd) : zero;
      mma_fp8_k128(c0, c1, s0, s1, x0, x1, x2, x3);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][i][lane] = c0[i] + c1[i];
    if (j + 1 < ntiles) fence_proxy_async();
    __syncthreads();
    if (tid < 128 && epi_tok < T && epi_row_off < valid) {
      float sum = 0.f;
#pragma unroll
      for (int wp = 0; wp < NWARP; ++wp) sum += red[wp][epi_i][epi_l];
      y[static_cast<size_t>(epi_tok) * N + row + epi_row_off] = sum * my_scale;
    } else if (prod && j + 1 < ntiles) {
      issue_tile(j + 1);
    }
    if (j + 1 < ntiles) __syncthreads();
  }

  if (persist) {
    if (tid == 0) p->par_mask = advance_df_par_mask<NST>(par_mask, ntiles);
  } else {
    __syncthreads();
    if (tid == 0) q4_df_bars_inval(p);
  }
  fence_proxy_async();
  __syncthreads();
}

__device__ __noinline__ void gemv_fp8_gate_up_paged(const Nvfp4Mat& W, int r0, int r1, const bf16* x, const float* f,
                                                    const bf16* base, float* sums, bf16* act, uint8_t* smem,
                                                    uint32_t wait_dag = DAG_COUNT) {
  constexpr int STAGE_ROWS = 16;
  constexpr int NST = 4;
  constexpr uint32_t STAGE_BYTES = STAGE_ROWS * DF_HID;
  constexpr uint32_t RED_OFF = NST * STAGE_BYTES;
  constexpr uint32_t RED_BYTES = 2 * 2 * NWARP * 4 * 33 * sizeof(float);
  constexpr uint32_t X_OFF = (RED_OFF + RED_BYTES + 127u) & ~127u;
  static_assert(X_OFF + DF_XBYTES <= PHASE_SMEM_BYTES, "gemv_fp8_gate_up_paged smem");

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool prod = (tid == (NWARP - 1) * 32);
  const int ntiles = (r1 - r0 + STAGE_ROWS - 1) / STAGE_ROWS;
  const int total_stages = 2 * ntiles;
  const uint8_t* Wc = W.codes;
  const float* scales = reinterpret_cast<const float*>(W.scales);
  Q4DraftTmaPersistent* p = q4_df_persistent();
  const bool persist = (p->magic == Q4_DF_BAR_MAGIC);
  const uint32_t bar0 = smem_u32(&p->bar[0]);
  const uint32_t ring0 = smem_u32(smem);
  const uint64_t pol = pol_evict_first();

  fence_proxy_async();
  __syncthreads();
  if (!persist && tid == 0) {
    q4_df_bars_init(p, false);
  }
  if (!persist) __syncthreads();
  const uint32_t par_mask = persist ? p->par_mask : 0u;

  auto issue_stage = [&](int st, int slot) {
    const int k = st >> 1;
    const int is_up = st & 1;
    const int row = r0 + k * STAGE_ROWS;
    const int valid = min(STAGE_ROWS, r1 - row);
    const uint32_t bytes = static_cast<uint32_t>(valid) * DF_HID;
    const uint32_t bar = bar0 + 8u * slot;
    mbar_expect_tx(bar, bytes);
    bulk_g2s_pol(ring0 + slot * STAGE_BYTES,
                 Wc + static_cast<size_t>(is_up * DF_INTER + row) * DF_HID, bytes, bar, pol);
  };

  if (prod) {
    for (int s = 0; s < NST && s < total_stages; ++s) issue_stage(s, s);
  }
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);

  uint16_t* xs = reinterpret_cast<uint16_t*>(smem + X_OFF);
  fill_conv_x_f16(xs, x, f, base, QB, tid);
  __syncthreads();

  const int off = warp * 128 + 32 * t;
  uint4 x0, x1, x2, x3;
  read_xs_f16(xs, g, off, x0, x1, x2, x3);

  float(*red)[2][NWARP][4][33] = reinterpret_cast<float(*)[2][NWARP][4][33]>(smem + RED_OFF);
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const int g_odd = g & 1;

  for (int k = 0; k < ntiles; ++k) {
    const int row = r0 + k * STAGE_ROWS;
    const int valid = min(STAGE_ROWS, r1 - row);
    const int buf = k & 1;
    const int st_g = 2 * k;
    const int st_u = 2 * k + 1;
    const int slot_g = st_g & 3;
    const int slot_u = st_u & 3;

    mbar_wait(bar0 + 8u * slot_g, ((par_mask >> slot_g) ^ static_cast<uint32_t>(st_g >> 2)) & 1u);
    {
      const uint8_t* g_ptr = smem + slot_g * STAGE_BYTES;
      const u64x4 g0 = (g < valid) ? load_fp8_smem32_zbc(g_ptr + static_cast<size_t>(g) * DF_HID + off, g_odd) : zero;
      const u64x4 g1 = (g + 8 < valid) ? load_fp8_smem32_zbc(g_ptr + static_cast<size_t>(g + 8) * DF_HID + off, g_odd) : zero;
      float c0[4] = {}, c1[4] = {};
      mma_fp8_k128(c0, c1, g0, g1, x0, x1, x2, x3);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[buf][0][warp][i][lane] = c0[i] + c1[i];
    }

    mbar_wait(bar0 + 8u * slot_u, ((par_mask >> slot_u) ^ static_cast<uint32_t>(st_u >> 2)) & 1u);
    {
      const uint8_t* u_ptr = smem + slot_u * STAGE_BYTES;
      const u64x4 u0 = (g < valid) ? load_fp8_smem32_zbc(u_ptr + static_cast<size_t>(g) * DF_HID + off, g_odd) : zero;
      const u64x4 u1 = (g + 8 < valid) ? load_fp8_smem32_zbc(u_ptr + static_cast<size_t>(g + 8) * DF_HID + off, g_odd) : zero;
      float c0[4] = {}, c1[4] = {};
      mma_fp8_k128(c0, c1, u0, u1, x0, x1, x2, x3);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[buf][1][warp][i][lane] = c0[i] + c1[i];
    }

    fence_proxy_async();
    __syncthreads();
    if (tid < 128) {
      const int tok = tid >> 4, r16 = tid & 15;
      if (r16 < valid) {
        const int i = ((r16 >> 3) << 1) | (tok & 1);
        const int l = ((r16 & 7) << 2) | (tok >> 1);
        float gsum = 0.f, usum = 0.f;
#pragma unroll
        for (int wp = 0; wp < NWARP; ++wp) {
          gsum += red[buf][0][wp][i][l];
          usum += red[buf][1][wp][i][l];
        }
        const float gate = gsum * __ldg(scales + row + r16);
        const float up = usum * __ldg(scales + DF_INTER + row + r16);
        if (sums) {
          sums[static_cast<size_t>(tok) * 2 * DF_INTER + row + r16] = gate;
          sums[static_cast<size_t>(tok) * 2 * DF_INTER + DF_INTER + row + r16] = up;
        }
        act[static_cast<size_t>(tok) * DF_INTER + row + r16] = f2b(silu_mul(gate, up));
      }
    } else if (prod) {
      if (st_g + NST < total_stages) issue_stage(st_g + NST, slot_g);
      if (st_u + NST < total_stages) issue_stage(st_u + NST, slot_u);
    }
  }

  if (persist) {
    if (tid == 0) p->par_mask = advance_df_par_mask<NST>(par_mask, total_stages);
  } else {
    __syncthreads();
    if (tid == 0) q4_df_bars_inval(p);
  }
  fence_proxy_async();
  __syncthreads();
}

__device__ __noinline__ void gemv_fp8_gate_up(const Nvfp4Mat& W, const bf16* x, const float* f,
                                              const bf16* base, float* sums, bf16* act, uint8_t* smem,
                                              uint32_t wait_dag = DAG_COUNT) {
  constexpr int FAST_MAX_ROWS = 42;
  constexpr uint32_t FAST_HALF_BYTES = FAST_MAX_ROWS * DF_HID;  // 86,016 B (128B-aligned)
  constexpr uint32_t FAST_AUX_OFF = 2 * FAST_HALF_BYTES;        // 172,032 B (55,296 B left for xs -> red)
  constexpr uint32_t FAST_RED_BYTES = 3 * 2 * NWARP * 4 * 33 * sizeof(float);  // 50,688 B
  static_assert(FAST_AUX_OFF + DF_XBYTES <= PHASE_SMEM_BYTES, "gemv_fp8_gate_up fast xs smem");
  static_assert(FAST_AUX_OFF + FAST_RED_BYTES <= PHASE_SMEM_BYTES, "gemv_fp8_gate_up fast red smem");

  constexpr int UNITS = DF_INTER / 2;
  const int r0 = 2 * (static_cast<int>(blockIdx.x) * UNITS / static_cast<int>(gridDim.x));
  const int r1 = 2 * ((static_cast<int>(blockIdx.x) + 1) * UNITS / static_cast<int>(gridDim.x));
  const int nrows = r1 - r0;
  if (nrows <= 0) {
    if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
    return;
  }
  if (nrows > FAST_MAX_ROWS) {
    gemv_fp8_gate_up_paged(W, r0, r1, x, f, base, sums, act, smem, wait_dag);
    return;
  }

  // Fast path (always taken on gridDim.x = 152, nrows = 40 or 42): fire ALL gate (84 KB) + ALL up (84 KB)
  // weights in two 1D TMAs at cycle 0, overlap with fill_conv_x_f16, then reduce all 3 sub-tiles in parallel!
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool prod = (tid == (NWARP - 1) * 32);
  const uint8_t* Wc = W.codes;
  const float* scales = reinterpret_cast<const float*>(W.scales);
  Q4DraftTmaPersistent* p = q4_df_persistent();
  const bool persist = (p->magic == Q4_DF_BAR_MAGIC);
  const uint32_t bar0 = smem_u32(&p->bar[0]);
  const uint32_t bar1 = smem_u32(&p->bar[1]);
  const uint32_t ring0 = smem_u32(smem);
  const uint64_t pol = pol_evict_first();
  const uint32_t bytes = static_cast<uint32_t>(nrows) * DF_HID;

  fence_proxy_async();
  __syncthreads();
  if (!persist && tid == 0) {
    q4_df_bars_init(p, false);
  }
  if (!persist) __syncthreads();
  const uint32_t par_mask = persist ? p->par_mask : 0u;

  if (prod) {
    mbar_expect_tx(bar0, bytes);
    bulk_g2s_pol(ring0, Wc + static_cast<size_t>(r0) * DF_HID, bytes, bar0, pol);
    mbar_expect_tx(bar1, bytes);
    bulk_g2s_pol(ring0 + FAST_HALF_BYTES, Wc + static_cast<size_t>(DF_INTER + r0) * DF_HID, bytes, bar1, pol);
  }
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);

  uint16_t* xs = reinterpret_cast<uint16_t*>(smem + FAST_AUX_OFF);
  fill_conv_x_f16(xs, x, f, base, QB, tid);
  __syncthreads();
  const int off = warp * 128 + 32 * t;
  uint4 x0, x1, x2, x3;
  read_xs_f16(xs, g, off, x0, x1, x2, x3);
  const int epi_sub = tid >> 7;
  const int epi_lt = tid & 127;
  const int epi_tok = epi_lt >> 4, epi_r16 = epi_lt & 15;
  const int epi_row_off = epi_sub * 16 + epi_r16;
  const float my_gscale = (tid < 384 && epi_row_off < nrows) ? __ldg(scales + r0 + epi_row_off) : 0.f;
  const float my_uscale = (tid < 384 && epi_row_off < nrows) ? __ldg(scales + DF_INTER + r0 + epi_row_off) : 0.f;
  __syncthreads();

  float(*red)[2][NWARP][4][33] = reinterpret_cast<float(*)[2][NWARP][4][33]>(smem + FAST_AUX_OFF);
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const int g_odd = g & 1;

  mbar_wait(bar0, par_mask & 1u);
#pragma unroll
  for (int sub = 0; sub < 3; ++sub) {
    const int sub_r = sub * 16;
    if (sub_r < nrows) {
      const u64x4 g0 = (sub_r + g < nrows)
                           ? load_fp8_smem32_zbc(smem + static_cast<size_t>(sub_r + g) * DF_HID + off, g_odd)
                           : zero;
      const u64x4 g1 = (sub_r + g + 8 < nrows)
                           ? load_fp8_smem32_zbc(smem + static_cast<size_t>(sub_r + g + 8) * DF_HID + off, g_odd)
                           : zero;
      float c0[4] = {}, c1[4] = {};
      mma_fp8_k128(c0, c1, g0, g1, x0, x1, x2, x3);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[sub][0][warp][i][lane] = c0[i] + c1[i];
    }
  }

  mbar_wait(bar1, (par_mask >> 1) & 1u);
  const uint8_t* up_base = smem + FAST_HALF_BYTES;
#pragma unroll
  for (int sub = 0; sub < 3; ++sub) {
    const int sub_r = sub * 16;
    if (sub_r < nrows) {
      const u64x4 u0 = (sub_r + g < nrows)
                           ? load_fp8_smem32_zbc(up_base + static_cast<size_t>(sub_r + g) * DF_HID + off, g_odd)
                           : zero;
      const u64x4 u1 = (sub_r + g + 8 < nrows)
                           ? load_fp8_smem32_zbc(up_base + static_cast<size_t>(sub_r + g + 8) * DF_HID + off, g_odd)
                           : zero;
      float c0[4] = {}, c1[4] = {};
      mma_fp8_k128(c0, c1, u0, u1, x0, x1, x2, x3);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[sub][1][warp][i][lane] = c0[i] + c1[i];
    }
  }

  __syncthreads();
  if (tid < 384 && epi_row_off < nrows) {
    const int i = ((epi_r16 >> 3) << 1) | (epi_tok & 1);
    const int l = ((epi_r16 & 7) << 2) | (epi_tok >> 1);
    float gsum = 0.f, usum = 0.f;
#pragma unroll
    for (int wp = 0; wp < NWARP; ++wp) {
      gsum += red[epi_sub][0][wp][i][l];
      usum += red[epi_sub][1][wp][i][l];
    }
    const float gate = gsum * my_gscale;
    const float up = usum * my_uscale;
    if (sums) {
      sums[static_cast<size_t>(epi_tok) * 2 * DF_INTER + r0 + epi_row_off] = gate;
      sums[static_cast<size_t>(epi_tok) * 2 * DF_INTER + DF_INTER + r0 + epi_row_off] = up;
    }
    act[static_cast<size_t>(epi_tok) * DF_INTER + r0 + epi_row_off] = f2b(silu_mul(gate, up));
  }

  if (persist) {
    if (tid == 0) p->par_mask = par_mask ^ 3u;
  } else {
    __syncthreads();
    if (tid == 0) q4_df_bars_inval(p);
  }
  fence_proxy_async();
  __syncthreads();
}

