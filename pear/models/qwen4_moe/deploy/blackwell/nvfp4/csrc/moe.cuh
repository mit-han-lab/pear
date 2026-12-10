#pragma once
#include "../../../common/csrc/moe_common.cuh"

// The MoE block of SM103 as phases of the step kernel, act.u_moe [8][2048] to act.B_moe over scratch[SCR_MOE]'s
// Scratch: the router and the shared expert's SwiGLU (PH_MOE_ROUTER), the top-8 NVFP4 routed experts
// (PH_MOE_EXPERTS), their sum (PH_MOE_ROUND). The experts stream moe_pack.py's tile arena through tcgen05.

namespace q4_moe {

constexpr int ROUTER_ROWS = 8, SE_PAIRS = ROUTER_ROWS / 2;
constexpr int ROUTER_JOBS = NEXP / ROUTER_ROWS;
constexpr int SE_JOBS = MOE_INTER / SE_PAIRS;       // gate and up rows of the same intermediate indices
constexpr int JOBS = ROUTER_JOBS + 1 + SE_JOBS;  // + the shared expert gate's row

struct alignas(16) QuantizedInput {
  uint8_t codes[TMAX * HID / 2];
  uint8_t scales[TMAX][HID / 16];
};

struct alignas(256) Scratch {
  float logit[TMAX * NEXP];        // router logits [token][256] (bf16 values)
  float sg_logit[TMAX];            // shared expert gate logit (bf16 values)
  uint32_t work;                   // (the router phase zeroes it: no SM103 phase reads it)
  uint32_t pad[3];                 // h_se, y32 and shared32 at 16-byte offsets
  uint16_t h_se[TMAX * MOE_INTER]; // the shared expert's SwiGLU output, bf16 bits [token][512]
  float y32[HID * TMAX];           // the routed experts' weighted sum [token][row]
  float shared32[HID * TMAX];      // gated shared expert output (bf16 values) [row][8 tokens]
  struct {
    uint32_t router, experts[2], finished;
  } whole;  // Zeroed with the allocation and reset by the last CTA through each whole phase.
  QuantizedInput input;
  struct alignas(16) {
    uint8_t codes[HID / 2], scales[HID / 16];
  } alternate[MAXU];
  unsigned has_alternate, alternate_ready;
};
static_assert(offsetof(Scratch, h_se) % 16 == 0 && offsetof(Scratch, y32) % 16 == 0, "16-byte vector accesses");
static_assert(offsetof(Scratch, shared32) % 16 == 0 && offsetof(Scratch, logit) % 16 == 0, "16-byte vector accesses");
constexpr size_t SCRATCH_BYTES = sizeof(Scratch);
static_assert(sizeof(QuantizedInput) == TMAX * (HID / 2 + HID / 16));
static_assert(offsetof(Scratch, input) == offsetof(Scratch, whole) + sizeof(Scratch::whole));
static_assert(SCRATCH_BYTES == (offsetof(Scratch, alternate_ready) + sizeof(uint32_t) + alignof(Scratch) - 1)
                                   / alignof(Scratch) * alignof(Scratch));

__device__ __forceinline__ Scratch* scratch_of(const StepArgs& a) { return reinterpret_cast<Scratch*>(a.scratch[SCR_MOE]); }

// ---------------------------------------------------------------------------------------------------- router phase
namespace sm103 {
__device__ __forceinline__ uint32_t sw128(uint32_t r, uint32_t c) {
  return (r >> 3) * 1024u + (r & 7u) * 128u + ((c ^ (r & 7u)) << 4);
}

// Four lanes own one 16-element NVFP4 block. Each lane stores two packed bytes.
template <int Rows = TMAX>
__device__ __forceinline__ void quantize_input(const bf16* row, float scale, int tok, int segment,
                                               uint8_t* codes, uint8_t* scales) {
  const uint2 x = row ? __ldcg(reinterpret_cast<const uint2*>(row) + segment) : make_uint2(0, 0);
  const uint32_t ab = __vmaxu2(x.x & 0x7fff7fffu, x.y & 0x7fff7fffu);
  const unsigned mask = 0xfu << (segment & 28);
  const float am = u16_to_f(__reduce_max_sync(mask, max(ab & 0xffffu, ab >> 16)));
  const float gs = __frcp_rn(scale);
  float factor;
  const uint32_t sf = block_scale(am, gs, rcp_approx(gs), factor);
  const int block = segment / 4;
  auto* dst = codes + (block / 16) * Rows * 128 + sw128(tok, (block % 16) / 2) + (block % 2) * 8;
  const uint32_t lo = f32x2_to_e2m1x2(u16_to_f(x.x & 0xffffu) * factor, u16_to_f(x.x >> 16) * factor);
  const uint32_t hi = f32x2_to_e2m1x2(u16_to_f(x.y & 0xffffu) * factor, u16_to_f(x.y >> 16) * factor);
  reinterpret_cast<uint16_t*>(dst)[segment % 4] = lo | (hi << 8);
  if (!(segment % 4)) *scales = sf;
}
}  // namespace sm103


// 16 bf16 weight rows (row g and g+8 of every lane, nullptr: zeros) over K = 2048 with 4 LDG.256 in flight together.
__device__ __forceinline__ void gemv16_mma(const u64x4& ra00, const u64x4& ra10, const u64x4& ra01, const u64x4& ra11,
                                           const bf16* x, int T, int warp, int g, int t, float (&c)[4]) {
  constexpr int KW = HID / NW;
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const size_t off0 = static_cast<size_t>(KW) * warp + 16 * t;
  const size_t off1 = off0 + 64;
  const u64x4 xv0 = g < T ? ldg256_cg(x + static_cast<size_t>(g) * HID + off0) : zero;
  const u64x4 xv1 = g < T ? ldg256_cg(x + static_cast<size_t>(g) * HID + off1) : zero;
  float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t r0[8], r8[8], xw[8];
  __builtin_memcpy(r0, &ra00, 32);
  __builtin_memcpy(r8, &ra10, 32);
  __builtin_memcpy(xw, &xv0, 32);
  mma_bf16(c0, r0[0], r8[0], r0[1], r8[1], xw[0], xw[1]);
  mma_bf16(c1, r0[2], r8[2], r0[3], r8[3], xw[2], xw[3]);
  mma_bf16(c0, r0[4], r8[4], r0[5], r8[5], xw[4], xw[5]);
  mma_bf16(c1, r0[6], r8[6], r0[7], r8[7], xw[6], xw[7]);
  __builtin_memcpy(r0, &ra01, 32);
  __builtin_memcpy(r8, &ra11, 32);
  __builtin_memcpy(xw, &xv1, 32);
  mma_bf16(c0, r0[0], r8[0], r0[1], r8[1], xw[0], xw[1]);
  mma_bf16(c1, r0[2], r8[2], r0[3], r8[3], xw[2], xw[3]);
  mma_bf16(c0, r0[4], r8[4], r0[5], r8[5], xw[4], xw[5]);
  mma_bf16(c1, r0[6], r8[6], r0[7], r8[7], xw[6], xw[7]);
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = c0[i] + c1[i];
}

__device__ __forceinline__ void gemv16(const bf16* row0, const bf16* row1, const bf16* x, int T, int warp, int g, int t,
                                       uint64_t pol, float (&c)[4]) {
  (void)pol;
  constexpr int KW = HID / NW;
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const size_t off0 = static_cast<size_t>(KW) * warp + 16 * t;
  const size_t off1 = off0 + 64;
  // Issue BOTH 64-K halves (4 LDG.256s) before MMA so all weight loads overlap in flight.
  const u64x4 ra00 = row0 != nullptr ? ldg256_ef(row0 + off0) : zero;
  const u64x4 ra10 = row1 != nullptr ? ldg256_ef(row1 + off0) : zero;
  const u64x4 ra01 = row0 != nullptr ? ldg256_ef(row0 + off1) : zero;
  const u64x4 ra11 = row1 != nullptr ? ldg256_ef(row1 + off1) : zero;
  gemv16_mma(ra00, ra10, ra01, ra11, x, T, warp, g, t, c);
}

// 8 bf16 weight rows (row g of every lane, nullptr: zeros) over K = 2048 with BOTH LDG.256 halves in flight together.
__device__ __forceinline__ void gemv8_mma(const u64x4& ra0, const u64x4& ra1, const bf16* x, int T, int warp, int g,
                                          int t, float (&c)[2]) {
  constexpr int KW = HID / NW;
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const size_t off0 = static_cast<size_t>(KW) * warp + 16 * t;
  const size_t off1 = off0 + 64;
  const u64x4 xv0 = g < T ? ldg256_cg(x + static_cast<size_t>(g) * HID + off0) : zero;
  const u64x4 xv1 = g < T ? ldg256_cg(x + static_cast<size_t>(g) * HID + off1) : zero;
  float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t r0[8], r1[8], x0[8], x1[8];
  __builtin_memcpy(r0, &ra0, 32);
  __builtin_memcpy(r1, &ra1, 32);
  __builtin_memcpy(x0, &xv0, 32);
  __builtin_memcpy(x1, &xv1, 32);
  mma_bf16(c0, r0[0], 0u, r0[1], 0u, x0[0], x0[1]);
  mma_bf16(c1, r0[2], 0u, r0[3], 0u, x0[2], x0[3]);
  mma_bf16(c0, r0[4], 0u, r0[5], 0u, x0[4], x0[5]);
  mma_bf16(c1, r0[6], 0u, r0[7], 0u, x0[6], x0[7]);
  mma_bf16(c0, r1[0], 0u, r1[1], 0u, x1[0], x1[1]);
  mma_bf16(c1, r1[2], 0u, r1[3], 0u, x1[2], x1[3]);
  mma_bf16(c0, r1[4], 0u, r1[5], 0u, x1[4], x1[5]);
  mma_bf16(c1, r1[6], 0u, r1[7], 0u, x1[6], x1[7]);
  c[0] = c0[0] + c1[0];
  c[1] = c0[1] + c1[1];
}

__device__ __forceinline__ void gemv8(const bf16* row0, const bf16* x, int T, int warp, int g, int t, float (&c)[2]) {
  constexpr int KW = HID / NW;
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const size_t off0 = static_cast<size_t>(KW) * warp + 16 * t;
  const size_t off1 = off0 + 64;
  const u64x4 ra0 = row0 != nullptr ? ldg256_ef(row0 + off0) : zero;
  const u64x4 ra1 = row0 != nullptr ? ldg256_ef(row0 + off1) : zero;
  gemv8_mma(ra0, ra1, x, T, warp, g, t, c);
}

__device__ __noinline__ void phase_router(const StepArgs& a, int layer, PhaseSmem ps
                                          , bool wait_u_moe = false
                                          ) {
  const MoeW& W = a.layers[layer].moe;
  Scratch* S = scratch_of(a);
  const bf16* x = a.act.u_moe;
  const int T = __ldcg(&a.in->T);
  float(*red)[4][32] = reinterpret_cast<float(*)[4][32]>(ps.base);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 31 & 3;
  const uint64_t pol = pol_evict_first();
  const int qblock = blockIdx.x;

  static_assert(NT * 4 == HID);
  if (qblock == 0 && warp == 0) {
    const float common = __ldg(W.a13_scale);
    bool different = false;
#pragma unroll
    for (int e = lane; e < NEXP; e += WARP_LANES) different |= __ldg(W.a13_scale + e) != common;
    const bool mixed = __any_sync(0xffffffffu, different);
    if (lane == 0) {
      S->has_alternate = mixed;
      S->alternate_ready = 0;
    }
  }
  // the experts phase's shared-expert down rows of this CTA (they depend on nothing) into L2
  if (tid == 0) {
    for (int mt = blockIdx.x; mt < SE_MTILES; mt += gridDim.x) {
      prefetch_l2(W.se_down + static_cast<size_t>(16) * mt * MOE_INTER, 16 * MOE_INTER * sizeof(bf16));
    }
  }
  // the accumulator and the chunk counter of the experts phase (the hand-off orders these before its adds)
  for (int i = qblock * NT + tid; i < HID * TMAX / 4; i += gridDim.x * NT) {
    reinterpret_cast<float4*>(S->y32)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  if (qblock == 0 && tid == 0) S->work = 0u;
  // Balance all 152 GB300 SMs in 1 wave with max 10 rows & ONE unified weight-parking barrier:
  //   CTAs 0..87:    88 x 4 SE pairs (8 rows = 32 KB; CTAs 0..7 also run quantize_input AFTER pre-issuing weights!)
  //   CTAs 88..119:  32 x 8 router rows (8 rows = 32 KB; CTA 88 also computes 1 sg row!)
  //   CTAs 120..151: 32 x 5 SE pairs (10 rows = 40 KB -> CTAs 128..151 were IDLE in hc_up_sm103 and park ALL 40 KB early!)
  if (gridDim.x >= 152) {
    const int b = blockIdx.x;
    if (b >= 152) return;
    constexpr int KW = HID / NW;
    const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
    const size_t off0 = static_cast<size_t>(KW) * warp + 16 * t;
    const size_t off1 = off0 + 64;
    const bf16* r0 = nullptr;
    const bf16* r1 = nullptr;
    if (b < 88) {
      const int pbase = 4 * b;
      r0 = g < 4 ? W.se_gate_up + static_cast<size_t>(pbase + g) * HID
                 : W.se_gate_up + static_cast<size_t>(MOE_INTER + pbase + (g - 4)) * HID;
    } else if (b < 120) {
      const int rbase = 8 * (b - 88);
      r0 = W.router + static_cast<size_t>(rbase + g) * HID;
      if (b == 88 && g == 0) r1 = W.sg;
    } else {
      const int pbase = 352 + 5 * (b - 120);
      if (g < 5) {
        r0 = W.se_gate_up + static_cast<size_t>(pbase + g) * HID;
        r1 = W.se_gate_up + static_cast<size_t>(MOE_INTER + pbase + g) * HID;
      }
    }
    const bool has_r1 = (b == 88 || b >= 120);
    // Pre-issue 100% of this CTA's cold HBM weights BEFORE the single DAG_U_MOE wait!
    const u64x4 ra00 = r0 != nullptr ? ldg256_ef(r0 + off0) : zero;
    const u64x4 ra01 = r0 != nullptr ? ldg256_ef(r0 + off1) : zero;
    const u64x4 ra10 = (has_r1 && r1 != nullptr) ? ldg256_ef(r1 + off0) : zero;
    const u64x4 ra11 = (has_r1 && r1 != nullptr) ? ldg256_ef(r1 + off1) : zero;
    if (wait_u_moe) q4_dag_wait(DAG_U_MOE);
    if (b < TMAX) {
      sm103::quantize_input(b < T ? x + b * HID : nullptr, __ldg(W.a13_scale), b, tid,
                            S->input.codes, &S->input.scales[b][tid / 4]);
    }
    if (!has_r1) {
      float c[2];
      gemv8_mma(ra00, ra01, x, T, warp, g, t, c);
      red[warp][0][lane] = c[0];
      red[warp][1][lane] = c[1];
      __syncthreads();
      if (b < 88) {
        const int pbase = 4 * b;
        if (tid < 32) {
          const int p = tid >> 3, tk = tid & 7, h = tk & 1;
          const int lg = (p << 2) | (tk >> 1), lu = ((p + 4) << 2) | (tk >> 1);
          float sgate = 0.f, sup = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) {
            sgate += red[w][h][lg];
            sup += red[w][h][lu];
          }
          if (tk < T)
            S->h_se[tk * MOE_INTER + pbase + p] = __bfloat16_as_ushort(f2b(bfr(silu_exact(bfr(sgate))) * bfr(sup)));
        }
      } else {
        const int rbase = 8 * (b - 88);
        if (tid < 64) {
          const int r = tid >> 3, tk = tid & 7, h = tk & 1;
          const int l = (r << 2) | (tk >> 1);
          if (tk < T) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < NW; ++w) sum += red[w][h][l];
            S->logit[tk * NEXP + rbase + r] = bfr(sum);
          }
        }
      }
      __syncthreads();
    } else {
      float c[4];
      gemv16_mma(ra00, ra10, ra01, ra11, x, T, warp, g, t, c);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][i][lane] = c[i];
      __syncthreads();
      if (b == 88) {
        if (tid < 72) {
          const int r = tid >> 3, tk = tid & 7, h = tk & 1;
          const int l = ((r & 7) << 2) | (tk >> 1);
          const int hi = r >= 8 ? 2 : 0;
          if (tk < T) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < NW; ++w) sum += red[w][hi + h][l];
            if (r < 8) S->logit[tk * NEXP + r] = bfr(sum);
            else S->sg_logit[tk] = bfr(sum);
          }
        }
      } else {
        const int pbase = 352 + 5 * (b - 120);
        if (tid < 40) {
          const int p = tid >> 3, tk = tid & 7, h = tk & 1;
          const int l = (p << 2) | (tk >> 1);
          if (tk < T) {
            float sgate = 0.f, sup = 0.f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
              sgate += red[w][h][l];
              sup += red[w][2 + h][l];
            }
            S->h_se[tk * MOE_INTER + pbase + p] = __bfloat16_as_ushort(f2b(bfr(silu_exact(bfr(sgate))) * bfr(sup)));
          }
        }
      }
      __syncthreads();
    }
    return;
  }
  // Small-grid fallback (unit tests with gridDim.x < 152)
  if (wait_u_moe) q4_dag_wait(DAG_U_MOE);
  for (int tok = qblock; tok < TMAX; tok += gridDim.x) {
    sm103::quantize_input(tok < T ? x + tok * HID : nullptr, __ldg(W.a13_scale), tok, tid,
                          S->input.codes, &S->input.scales[tok][tid / 4]);
  }
  constexpr int SM103_SE_JOBS = MOE_INTER / 4;  // 128
  constexpr int SM103_R_JOBS = 23;              // 23 * 11 = 253
  constexpr int SM103_JOBS = SM103_SE_JOBS + SM103_R_JOBS + 1;  // 152
  static_assert(SM103_SE_JOBS * 4 == MOE_INTER && SM103_R_JOBS * 11 + 3 == NEXP);
  for (int job = blockIdx.x; job < SM103_JOBS; job += gridDim.x) {
    if (job < SM103_SE_JOBS) {
      const bf16* row0 = g < 4 ? W.se_gate_up + static_cast<size_t>(4 * job + g) * HID
                               : W.se_gate_up + static_cast<size_t>(MOE_INTER + 4 * job + (g - 4)) * HID;
      float c[2];
      gemv8(row0, x, T, warp, g, t, c);
      red[warp][0][lane] = c[0];
      red[warp][1][lane] = c[1];
      __syncthreads();
      if (tid < 32) {
        const int p = tid >> 3, tk = tid & 7, h = tk & 1;
        const int lg = (p << 2) | (tk >> 1), lu = ((p + 4) << 2) | (tk >> 1);
        float sgate = 0.f, sup = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
          sgate += red[w][h][lg];
          sup += red[w][h][lu];
        }
        if (tk < T)
          S->h_se[tk * MOE_INTER + 4 * job + p] = __bfloat16_as_ushort(f2b(bfr(silu_exact(bfr(sgate))) * bfr(sup)));
      }
      __syncthreads();
    } else if (job < SM103_SE_JOBS + SM103_R_JOBS) {
      const int rbase = 11 * (job - SM103_SE_JOBS);
      const bf16* r0 = W.router + static_cast<size_t>(rbase + g) * HID;
      const bf16* r1 = g < 3 ? W.router + static_cast<size_t>(rbase + 8 + g) * HID : nullptr;
      float c[4];
      gemv16(r0, r1, x, T, warp, g, t, pol, c);
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][i][lane] = c[i];
      __syncthreads();
      if (tid < 128) {
        const int i = tid >> 5, l = tid & 31;
        const int row = (l >> 2) + 8 * (i >> 1), tok = 2 * (l & 3) + (i & 1);
        if (row < 11 && tok < T) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) sum += red[w][i][l];
          S->logit[tok * NEXP + rbase + row] = bfr(sum);
        }
      }
      __syncthreads();
    } else {
      const bf16* row0 = g < 3 ? W.router + static_cast<size_t>(253 + g) * HID : (g == 3 ? W.sg : nullptr);
      float c[2];
      gemv8(row0, x, T, warp, g, t, c);
      red[warp][0][lane] = c[0];
      red[warp][1][lane] = c[1];
      __syncthreads();
      if (tid < 32) {
        const int r = tid >> 3, tk = tid & 7, h = tk & 1;
        const int l = (r << 2) | (tk >> 1);
        if (tk < T) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) sum += red[w][h][l];
          if (r < 3) S->logit[tk * NEXP + 253 + r] = bfr(sum);
          else S->sg_logit[tk] = bfr(sum);
        }
      }
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------------------------------- experts phase
// Warps 0..7 (and any others, which only meet the barriers): top-8 of token `warp` (keys in registers, lane l holds the
// experts 8 l .. 8 l + 7), the softmax of the eight selected logits (vLLM's renormalised top-k softmax), and the list of
// the distinct experts; sync() is the barrier of the participating warps
template <typename Sync>
__device__ __forceinline__ void route(Scratch* S, int T, const Route& r, Sync sync) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int PER_LANE = NEXP / 32, WORDS = NEXP / 32;

  static_assert(WORDS == TOPK);
  auto* masks = reinterpret_cast<unsigned*>(r.sel_v);
  if (warp < T) {
    const float4* lp = reinterpret_cast<const float4*>(S->logit + warp * NEXP + PER_LANE * lane);
    const float4 l0 = __ldcg(lp), l1 = __ldcg(lp + 1);
    const float lv[PER_LANE] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    uint32_t ck[PER_LANE];
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) ck[j] = logit_key(lv[j], PER_LANE * lane + j);
    uint32_t selected = 0;
    uint32_t mine = 0;
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
      uint32_t lk = 0u;
#pragma unroll
      for (int j = 0; j < PER_LANE; ++j) lk = max(lk, ck[j]);
      const uint32_t gk = __reduce_max_sync(0xffffffffu, lk);
      const int idx = NEXP - 1 - static_cast<int>(gk & 0xffffu);
      if (lane == k) mine = gk;
      if (lane == idx / PER_LANE) selected |= 1u << (idx % 32);
#pragma unroll
      for (int j = 0; j < PER_LANE; ++j) {
        if (ck[j] == gk) ck[j] = 0u;
      }
    }
    // Combine the four adjacent lanes that own one 32-expert word for this token.
    for (int stride = 1; stride < 32 / PER_LANE; stride *= 2) {
      selected |= __shfl_xor_sync(0xffffffffu, selected, stride);
    }
    if (lane % (32 / PER_LANE) == 0) masks[warp * WORDS + lane / (32 / PER_LANE)] = selected;
    const float logit = key_logit(mine >> 16);
    const float maximum = __shfl_sync(0xffffffffu, logit, 0);
    float weight = 0.f;
    if (lane < TOPK) asm("ex2.approx.f32 %0, %1;" : "=f"(weight) : "f"((logit - maximum) * 1.4426950408889634f));
    float total = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) total += __shfl_sync(0xffffffffu, weight, k);
    if (lane < TOPK) {
      r.sel_e[warp * TOPK + lane] = NEXP - 1 - static_cast<int>(mine & 0xffffu);
      r.sel_w[warp * TOPK + lane] = __fdiv_rn(weight, total);
    }
  }
  sync();
  if (warp == 0) {
    uint32_t word = 0;
    if (lane < WORDS) {
      for (int tok = 0; tok < T; ++tok) word |= masks[tok * WORDS + lane];
      r.bm[lane] = word;
    }
    const int cnt = __popc(word);
    int incl = cnt;
#pragma unroll
    for (int off = 1; off < WORDS; off <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, incl, off);
      if (lane >= off) incl += o;
    }
    if (lane < WORDS) r.base[lane] = incl - cnt;
    if (lane == WORDS - 1) *r.U = incl;
  }
  sync();

  for (int e = tid; e < NEXP; e += ROUTE_WARPS * 32) {
    const unsigned word = r.bm[e >> 5];
    if ((word >> (e & 31)) & 1u) r.ulist[r.base[e >> 5] + __popc(word & ((1u << (e & 31)) - 1u))] = e;
  }
  sync();
}

// SM103 streams groups of 64 intermediate channels. Each group supplies two M128 gate/up
// stages and one M128 down stage. One warp fills the ring and one thread issues its MMAs.
namespace sm103 {
constexpr int M = 128, GROUP = 64, TILES = GROUP / MOE_CHUNK;
constexpr int K64 = HID / 64, GROUPS = MOE_INTER / GROUP;
constexpr int TC_COLS = 512, TC_GATE = 128, TC_SFA = 144, TC_DOWN_SFB = 208, TC_SFB = 256;
// PTX instruction descriptor for dense M128 N8 K64, UE4M3 scales and FP32 accumulation.
constexpr uint32_t A_E2M1 = 1u << 7, B_E2M1 = 1u << 10;
constexpr uint32_t N_SHAPE = (TMAX >> 3) << 17, M_SHAPE = (M >> 7) << 27;
constexpr uint32_t IDESC = A_E2M1 | B_E2M1 | N_SHAPE | M_SHAPE;
constexpr int STAGES = 2, MMAS = HID / M, GATE_STAGES = K64 / MMAS;
constexpr int JOB_STAGES = GATE_STAGES + 1;
constexpr int H_STAGES = Q4_MOE_H_STAGES, H_MMAS = MMAS / 2, H_GATE_STAGES = K64 / H_MMAS, H_DOWN_STAGES = 2;
constexpr int H_JOB_STAGES = H_GATE_STAGES + H_DOWN_STAGES;
constexpr int GROUPS_PER_BATCH = Q4_MOE_GPB, ROW_WARPS = M / WARP_LANES;
constexpr int SE_WARP0 = 8, SE_WARPS = 4;
constexpr int MMA_WARP = 12, SCALE_WARP = 14, PRODUCER_WARP = 15;
constexpr int TC_SFA_NEXT = TC_SFB + 4 * K64;
static_assert(TC_SFA + 2 * (4 * H_MMAS) <= TC_DOWN_SFB &&
              TC_DOWN_SFB + 4 * GROUPS_PER_BATCH <= TC_SFB &&
              TC_SFA_NEXT + (H_STAGES - 2) * (4 * H_MMAS) <= TC_COLS);
constexpr int SCALE_BYTES = M * 4;
struct alignas(1024) WeightStage {
  uint8_t codes[MMAS * M * GROUP / 2], scales[MMAS][SCALE_BYTES];
};
struct alignas(1024) HalfStage {
  uint8_t codes[H_MMAS * M * GROUP / 2], scales[H_MMAS][SCALE_BYTES];
};
static_assert(H_STAGES * sizeof(HalfStage) == STAGES * sizeof(WeightStage));
struct alignas(1024) Buffers {
  union {
    WeightStage ring[STAGES];
    HalfStage hring[H_STAGES];
  };
  uint8_t x[TMAX * HID / 2], sx[K64][512];
  uint8_t h[GROUPS_PER_BATCH][TMAX * 128], sh[GROUPS_PER_BATCH][512];
  float red[NW * 4 * 32];
  float sel_v[MAXU], sel_w[MAXU];
  unsigned bm[8];
  int base[8], sel_e[MAXU], list[MAXU], count;
  uint32_t tm;
  alignas(16) float router_weights[MAXU][TMAX];
  uint8_t visit[MAXU][TMAX];
  uint64_t ready[H_STAGES], consumed[H_STAGES], scales_ready[H_STAGES], scales_loaded[H_STAGES];
  uint64_t projected, epi_done, route_done, prep_done, gate_done[GROUPS_PER_BATCH], h_ready[GROUPS_PER_BATCH];
};
__device__ __forceinline__ uint32_t sfa_col(int slot) {
  return (slot < 2 ? TC_SFA : TC_SFA_NEXT) + (slot & 1) * (4 * H_MMAS);
}
static_assert(JOB_STAGES * sizeof(WeightStage) == TILES * SM103_TILE_BYTES);
constexpr size_t SMEM_BYTES = sizeof(Buffers);
static_assert(SMEM_BYTES <= PHASE_SMEM_BYTES);
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_mma_nvf4(uint32_t d_tmem, uint64_t a_desc, uint64_t b_desc, uint32_t idesc, uint32_t acc,
                                            uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
      " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p;\n}\n" ::"r"(d_tmem),
      "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)
      : "memory");
}
__device__ __forceinline__ void tc_cp_32x128b_x4(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(sdesc) : "memory");
}
__device__ __forceinline__ uint64_t sf_desc(const void* p) {
  constexpr uint32_t SF_SBO_FIELD = (128 >> 4);   // bits 32-45: the stride byte offset in 16-byte units
  constexpr uint32_t VERSION_FIELD = (1u << 14);  // bits 46-48: the descriptor version, 1
  constexpr uint32_t SF_ADDR_MASK = 0x3FFF;       // bits 0-13: the start address in 16-byte units
  return ((uint64_t)(SF_SBO_FIELD | VERSION_FIELD) << 32) | ((smem_u32(p) >> 4) & SF_ADDR_MASK);
}
__device__ __forceinline__ void tc_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tc_ld8(uint32_t taddr, float (&v)[8]) {
  uint32_t r[8];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(taddr)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __uint_as_float(r[i]);
}
__device__ __forceinline__ uint32_t tc_load_column(uint32_t addr) {
  uint32_t v;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t sw128_desc(const void* tile) {
  constexpr uint32_t ADDR_MASK = 0x3FFFu;         // bits 0-13: the start address in 16-byte units
  constexpr uint32_t SBO_FIELD = (1024u >> 4);    // bits 32-45: the stride byte offset (an 8-row atom), 16-byte units
  constexpr uint32_t VERSION_FIELD = (1u << 14);  // bits 46-48: the descriptor version, 1
  constexpr uint32_t SWIZZLE_FIELD = (2u << 29);  // bits 61-63: the layout, the 128-byte swizzle
  const uint32_t lo_word = (smem_u32(tile) >> 4) & ADDR_MASK;
  const uint32_t hi_word = SBO_FIELD | VERSION_FIELD | SWIZZLE_FIELD;
  return ((uint64_t)hi_word << 32) | lo_word;
}
// Each half warp quantizes one contiguous NVFP4 block. Its eight even lanes store the packed bytes.
__device__ __forceinline__ void quantize_lane(float value, float scale, int lane, uint8_t* codes, uint8_t* sf) {
  const unsigned group = lane & 16 ? 0xffff0000u : 0x0000ffffu;
  const float amax = __uint_as_float(__reduce_max_sync(group, __float_as_uint(fabsf(value))));
  float factor;
  const float gs = __frcp_rn(scale);
  const uint32_t stored = block_scale(amax, gs, rcp_approx(gs), factor);
  const float v = value * factor, other = __shfl_xor_sync(group, v, 1);
  if (!(lane & 1)) codes[(lane & 15) / 2] = f32x2_to_e2m1x2(v, other);
  if (!(lane & 15)) *sf = stored;
}

constexpr int NCHUNK = GROUPS;
struct TileRange {
  int first, count;
};

__host__ __device__ constexpr TileRange set_range(int experts, int blocks, int block) {
  int ts = 0, n = 0;
  if (experts > 0 && blocks >= experts) {
    // Each expert gets a contiguous group of CTAs, including any empty subdivisions.
    const int u = ((block + 1) * experts - 1) / blocks;
    const int first = u * blocks / experts, count = (u + 1) * blocks / experts - first;
    const int chunk = (block - first) * NCHUNK / count;
    ts = u * NCHUNK + chunk;
    n = (block + 1 - first) * NCHUNK / count - chunk;
  } else {
    const int total = experts * NCHUNK;
    ts = block * total / blocks;
    n = (block + 1) * total / blocks - ts;
  }
  return {ts, n};
}

__device__ __forceinline__ TileRange set_range_fast(int experts, int blocks, int block) {
  const int pairs = experts * (NCHUNK / GROUPS_PER_BATCH);
  if (pairs > 0 && pairs <= blocks) {
    if (block < pairs) return {block * GROUPS_PER_BATCH, GROUPS_PER_BATCH};
    return {experts * NCHUNK, 0};
  }
  const int total = experts * NCHUNK;
  const int ts = block * total / blocks;
  return {ts, (block + 1) * total / blocks - ts};
}

// Return completed TMA destinations to the generic proxy before reusing the same bytes.
__device__ __forceinline__ void retire_bulk(void* ptr, int bytes) {
  auto* vectors = static_cast<uint4*>(ptr);
  for (int i = threadIdx.x; i < bytes / sizeof(uint4); i += NT)
    asm volatile("st.shared.v4.u32 [%0], {0,0,0,0};" :: "r"(smem_u32(vectors + i)) : "memory");
}

// Alternate checkpoint scales require a separate quantization for the selected token/expert visit.
__device__ __noinline__ bool prepare_alternates(const StepArgs& a, const MoeW& w, const int* selected, int tokens) {
  auto* s = scratch_of(a);
  const float common = __ldg(w.a13_scale);
  const int visits = tokens * TOPK;
  int count = 0;
  for (int i = blockIdx.x; i < visits; i += gridDim.x) {
    const float scale = __ldg(w.a13_scale + selected[i]);
    if (scale != common) {
      auto& out = s->alternate[i];
      quantize_input<1>(a.act.u_moe + (i / TOPK) * HID, scale, 0, threadIdx.x, out.codes, &out.scales[threadIdx.x / 4]);
    }
    ++count;
  }
  __syncthreads();
  if (threadIdx.x == 0 && count) atom_add_acqrel(&s->alternate_ready, count);
  return wait_count(&s->alternate_ready, visits, nullptr, 0);
}

__device__ __forceinline__ void load_alternate(const Scratch* s, Buffers& b, int u) {
  // A visit stores one linear input row, shared across every output tile for this expert.
  const uint4 zero = make_uint4(0, 0, 0, 0);
  for (int i = threadIdx.x; i < TMAX * HID / 32; i += NT) {
    const int tok = i / 8 % TMAX, vec = i % 8, tile = i / (8 * TMAX);
    const bool active = b.router_weights[u][tok] != 0.f;
    uint4 value = zero;
    if (active) value = __ldcg(reinterpret_cast<const uint4*>(s->alternate[b.visit[u][tok]].codes) + tile * 8 + vec);
    *reinterpret_cast<uint4*>(b.x + tile * TMAX * 128 + sw128(tok, vec)) = value;
  }
  for (int i = threadIdx.x; i < TMAX * K64; i += NT) {
    const int tok = i / K64, k = i % K64;
    const bool active = b.router_weights[u][tok] != 0.f;
    uint32_t value = 0;
    if (active) value = __ldcg(reinterpret_cast<const uint32_t*>(s->alternate[b.visit[u][tok]].scales) + k);
    *reinterpret_cast<uint32_t*>(&b.sx[k][tok * 16]) = value;
  }
}

__device__ __forceinline__ void experts(const StepArgs& a, int layer, PhaseSmem ps, bool wait_router = false) {
  const MoeW& W = a.layers[layer].moe;
  Scratch* S = scratch_of(a);
  Buffers& b = *reinterpret_cast<Buffers*>(ps.base);
  const int T = __ldcg(&a.in->T), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint64_t pol = pol_evict_first();
  const Route r{b.sel_v, b.bm, b.base, b.sel_e, b.sel_w, b.list, &b.count};
  const uint32_t tm = q4_tmem_base();
  if (wait_router) {
    // Overlap SMEM zeroing across all 512 threads with straggler phase_router CTAs before DAG_ROUTER_DONE!
    for (int i = tid; i < MAXU * TMAX; i += NT) b.router_weights[i / TMAX][i % TMAX] = 0.f;
    for (int i = tid; i < static_cast<int>(sizeof(b.sx) / sizeof(uint4)); i += NT)
      reinterpret_cast<uint4*>(b.sx)[i] = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < static_cast<int>(sizeof(b.sh) / sizeof(uint4)); i += NT)
      reinterpret_cast<uint4*>(b.sh)[i] = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < static_cast<int>(sizeof(b.h) / sizeof(uint4)); i += NT)
      reinterpret_cast<uint4*>(b.h)[i] = make_uint4(0, 0, 0, 0);
    q4_dag_wait(DAG_ROUTER_DONE);
  }
  const bool has_alt = __ldcg(&S->has_alternate) != 0;

  if (!has_alt) {
    // Fast path (shared input scale across all experts — 100% of Qwen4-35B-A3B layers):
    // True 3-way warp-specialized overlap using persistent launch-lifetime mbarriers:
    //   warps 0..7:   route -> quantize gate/up -> TMEM y32 epilogue
    //   warps 8..11:  shared_down<4> overlapped 100% with TMA expert streaming & MMA
    //   warps 12..15: prep b.x/b.sx -> continuous zero-drain TMA (w15) / Scale (w14) / MMA (w12)
    Q4MoePersistent* p = q4_moe_persistent();
    const bool persistent_bars = (p->magic == Q4_MOE_BAR_MAGIC);
    if (!persistent_bars) {
      if (tid == 0) q4_moe_bars_init(p, false);
      fence_proxy_async();
      __syncthreads();
    }

    if (warp < ROUTE_WARPS) {
      if (!wait_router) {
        for (int i = tid; i < MAXU * TMAX; i += ROUTE_WARPS * 32) b.router_weights[i / TMAX][i % TMAX] = 0.f;
      }
      route(S, T, r, [] { named_sync(BAR_ROUTE, ROUTE_WARPS * 32); });
      if (tid < T * TOPK) {
        const int id = b.sel_e[tid], word = id / 32;
        const int u = b.base[word] + __popc(b.bm[word] & ((1u << (id % 32)) - 1u));
        b.router_weights[u][tid / TOPK] = b.sel_w[tid];
        b.visit[u][tid / TOPK] = tid;
      }
      const uint32_t prep_par = p->prep_cnt & 1u;
      int gate_cnt0 = static_cast<int>(p->gate_cnt[0]);
      int gate_cnt1 = static_cast<int>(p->gate_cnt[1]);
      int exp_idx = static_cast<int>(p->exp_cnt);
      named_sync(BAR_ROUTE, ROUTE_WARPS * 32);
      if (tid == 0) {
        mbar_arrive(smem_u32(&p->route_done));
        ++p->prep_cnt;
      }
      const auto range = set_range_fast(b.count, gridDim.x, blockIdx.x);
      if (range.count > 0) {
        mbar_wait(smem_u32(&p->prep_done), prep_par);
        const float common = __ldg(W.a13_scale);
        for (int j = 0; j < range.count;) {
          const int first = range.first + j, u = first / GROUPS, e = b.list[u];
          const int count = min(GROUPS_PER_BATCH, min(range.count - j, GROUPS - first % GROUPS));
          const float a2 = __ldg(W.a2_scale + e);
          if (tid < count * M) {
            const int group = tid / M, row = tid % M;
            const int gpar = (group ? gate_cnt1 : gate_cnt0) & 1;
            mbar_wait(smem_u32(&p->gate_done[group]), gpar);
            tc_fence_after();
            float values[TMAX];
            tc_ld8(tm + TC_GATE + TMAX * group, values);
            const float scale = __ldg(W.scales2_sm103 + e * 4 + lane / 16) * common;
#pragma unroll
            for (int tok = 0; tok < TMAX; ++tok) {
              if (!b.router_weights[u][tok]) continue;
              const float v = values[tok] * scale;
              const float paired = __shfl_xor_sync(0xffffffffu, v, 16);
              if (lane < 16) {
                const int block = row / WARP_LANES;
                auto* codes = b.h[group] + sw128(tok, block / 2) + (block % 2) * 8;
                quantize_lane(silu_fast(v) * paired, a2, lane, codes, &b.sh[group][tok * 16 + block]);
              }
            }
            fence_proxy_async();
            tc_fence_before();
            named_sync(BAR_LIST + group, M);
            if (row == 0) mbar_arrive(smem_u32(&p->h_ready[group]));
          }
          if (count >= 1) ++gate_cnt0;
          if (count >= 2) ++gate_cnt1;
          if ((first + count) % GROUPS == 0 || j + count == range.count) {
            mbar_wait(smem_u32(&p->projected), exp_idx & 1);
            tc_fence_after();
            const float sd = __ldg(W.scales2_sm103 + e * 4 + 2) * a2;
            unsigned active = __ballot_sync(0xffffffffu, lane < TMAX && b.router_weights[u][lane] != 0.f);
            constexpr int STRIDE = ROUTE_WARPS / ROW_WARPS, READS = MMAS / STRIDE;
            const int tile_m = warp / ROW_WARPS;
            for (; active; active &= active - 1) {
              const int t = __ffs(active) - 1;
              const float weight = b.router_weights[u][t];
              uint32_t values[READS];
#pragma unroll
              for (int k = 0; k < READS; ++k) values[k] = tc_load_column(tm + (tile_m + k * STRIDE) * TMAX + t);
              asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
              for (int k = 0; k < READS; ++k) {
                const int row = (tile_m + k * STRIDE) * M + tid % M;
                atomicAdd(&S->y32[t * HID + row], (sd * weight) * __uint_as_float(values[k]));
              }
            }
            tc_fence_before();
            named_sync(BAR_ROUTE, ROUTE_WARPS * 32);
            if (tid == 0) mbar_arrive(smem_u32(&p->epi_done));
            ++exp_idx;
          }
          j += count;
        }
      }
    } else if (warp < SE_WARP0 + SE_WARPS) {
      shared_down<SE_WARPS>(W, S, T, b.red, warp - SE_WARP0, lane, pol,
                            [] { named_sync(BAR_SE, SE_WARPS * 32); });
    } else {
      const int ltid = tid - (SE_WARP0 + SE_WARPS) * 32;
      for (int i = ltid; i < static_cast<int>(sizeof(b.x) / sizeof(uint4)); i += 128)
        reinterpret_cast<uint4*>(b.x)[i] = __ldcg(reinterpret_cast<const uint4*>(S->input.codes) + i);
      if (!wait_router) {
        for (int i = ltid; i < static_cast<int>(sizeof(b.sx) / sizeof(uint4)); i += 128)
          reinterpret_cast<uint4*>(b.sx)[i] = make_uint4(0, 0, 0, 0);
        for (int i = ltid; i < static_cast<int>(sizeof(b.sh) / sizeof(uint4)); i += 128)
          reinterpret_cast<uint4*>(b.sh)[i] = make_uint4(0, 0, 0, 0);
        for (int i = ltid; i < static_cast<int>(sizeof(b.h) / sizeof(uint4)); i += 128)
          reinterpret_cast<uint4*>(b.h)[i] = make_uint4(0, 0, 0, 0);
        named_sync(BAR_PROD, 128);
      }
      for (int i = ltid; i < TMAX * K64; i += 128) {
        const int tok = i / K64, k = i % K64;
        *reinterpret_cast<uint32_t*>(&b.sx[k][tok * 16]) = __ldcg(reinterpret_cast<const uint32_t*>(S->input.scales[tok]) + k);
      }
      const uint32_t route_par = p->route_cnt & 1u;
      fence_proxy_async();
      named_sync(BAR_PROD, 128);
      if (ltid == 0) {
        mbar_arrive(smem_u32(&p->prep_done));
        ++p->route_cnt;
      }
      if (tid == MMA_WARP * WARP_LANES) {
        tc_fence_after();
#pragma unroll 4
        for (int k = 0; k < K64; ++k) tc_cp_32x128b_x4(tm + TC_SFB + 4 * k, sf_desc(b.sx[k]));
      }
      mbar_wait(smem_u32(&p->route_done), route_par);
      const auto range = set_range_fast(b.count, gridDim.x, blockIdx.x);
      if (range.count > 0) {
        if (tid == PRODUCER_WARP * WARP_LANES) {
          const uint32_t slot_par = p->slot_par;
          int seq = 0;
          for (int j = 0; j < range.count;) {
            const int first = range.first + j, u = first / GROUPS, e = b.list[u];
            const int count = min(GROUPS_PER_BATCH, min(range.count - j, GROUPS - first % GROUPS));
            for (int item = 0; item < count * H_JOB_STAGES; ++item, ++seq) {
              const bool down = item >= count * H_GATE_STAGES;
              const int group = down ? (item - count * H_GATE_STAGES) / H_DOWN_STAGES : item / H_GATE_STAGES;
              const int stage = down ? (item - count * H_GATE_STAGES) % H_DOWN_STAGES : item % H_GATE_STAGES;
              const int slot = seq % H_STAGES;
              const uint8_t* src = W.packed_experts + size_t(e) * SM103_EXPERT_BYTES
                                 + ((first + group) % GROUPS) * JOB_STAGES * sizeof(WeightStage);
              if (seq >= H_STAGES) {
                const uint32_t cpar = ((slot_par >> slot) ^ static_cast<uint32_t>(seq / H_STAGES - 1)) & 1u;
                mbar_wait(smem_u32(&p->consumed[slot]), cpar);
              }
              auto& dst = b.hring[slot];
              const auto* codes = down ? src + GATE_STAGES * sizeof(WeightStage) + stage * sizeof(dst.codes)
                                       : src + stage * sizeof(dst.codes);
              const auto* sf = down ? src + GATE_STAGES * sizeof(WeightStage) + sizeof(WeightStage::codes) + stage * sizeof(dst.scales)
                                    : src + GATE_STAGES * sizeof(WeightStage::codes) + stage * sizeof(dst.scales);
              const uint32_t ready = smem_u32(&p->ready[slot]);
              const uint32_t scale_bar = smem_u32(&p->scales_loaded[slot]);
              mbar_expect_tx(scale_bar, sizeof(dst.scales));
              bulk_g2s_pol(smem_u32(dst.scales), sf, sizeof(dst.scales), scale_bar, pol);
              mbar_expect_tx(ready, sizeof(dst.codes));
              bulk_g2s_pol(smem_u32(dst.codes), codes, sizeof(dst.codes), ready, pol);
            }
            j += count;
          }
        } else if (tid == SCALE_WARP * WARP_LANES) {
          const uint32_t slot_par = p->slot_par;
          const int total_items = range.count * H_JOB_STAGES;
          for (int seq = 0; seq < total_items; ++seq) {
            const int slot = seq % H_STAGES;
            const uint32_t base_p = (slot_par >> slot) & 1u;
            const uint32_t lround = static_cast<uint32_t>(seq / H_STAGES);
            if (seq >= H_STAGES) mbar_wait(smem_u32(&p->consumed[slot]), (base_p ^ (lround - 1u)) & 1u);
            auto& dst = b.hring[slot];
            mbar_wait(smem_u32(&p->scales_loaded[slot]), (base_p ^ lround) & 1u);
            tc_fence_after();
            const uint32_t base_col = tm + sfa_col(slot);
#pragma unroll 4
            for (int m = 0; m < H_MMAS; ++m) tc_cp_32x128b_x4(base_col + 4 * m, sf_desc(dst.scales[m]));
            tc_commit(&p->scales_ready[slot]);
          }
        } else if (tid == MMA_WARP * WARP_LANES) {
          const uint32_t slot_par = p->slot_par;
          int gate_cnt0 = static_cast<int>(p->gate_cnt[0]);
          int gate_cnt1 = static_cast<int>(p->gate_cnt[1]);
          int exp_idx = static_cast<int>(p->exp_cnt);
          int local_exp = 0;
          int seq = 0;
          for (int j = 0; j < range.count;) {
            const int first = range.first + j;
            const int count = min(GROUPS_PER_BATCH, min(range.count - j, GROUPS - first % GROUPS));
            for (int group = 0; group < count; ++group) {
#pragma unroll
              for (int stage = 0; stage < H_GATE_STAGES; ++stage, ++seq) {
                const int slot = seq % H_STAGES;
                const uint32_t par = ((slot_par >> slot) ^ static_cast<uint32_t>(seq / H_STAGES)) & 1u;
                mbar_wait(smem_u32(&p->ready[slot]), par);
                mbar_wait(smem_u32(&p->scales_ready[slot]), par);
                tc_fence_after();
                auto& w = b.hring[slot];
                const uint32_t base_col = tm + sfa_col(slot);
#pragma unroll 4
                for (int m = 0; m < H_MMAS; ++m) {
                  const int k = stage * H_MMAS + m;
                  tc_mma_nvf4(tm + TC_GATE + TMAX * group, sw128_desc(w.codes + (m / 4) * M * 128) + 2 * (m % 4),
                              sw128_desc(b.x + (k / 4) * TMAX * 128) + 2 * (k % 4), IDESC, k != 0,
                              base_col + 4 * m, tm + TC_SFB + 4 * k);
                }
                tc_commit(&p->consumed[slot]);
              }
              tc_commit(&p->gate_done[group]);
            }
            for (int group = 0; group < count; ++group) {
              const int gpar = (group ? gate_cnt1 : gate_cnt0) & 1;
              mbar_wait(smem_u32(&p->h_ready[group]), gpar);
              if (group) ++gate_cnt1;
              else ++gate_cnt0;
              const bool accumulate = j + group != 0 && (first + group) % GROUPS != 0;
              if (!accumulate && local_exp > 0) mbar_wait(smem_u32(&p->epi_done), (exp_idx - 1) & 1);
              tc_fence_after();
              const uint32_t down_sfb = tm + TC_DOWN_SFB + 4 * group;
              tc_cp_32x128b_x4(down_sfb, sf_desc(b.sh[group]));
#pragma unroll
              for (int dh = 0; dh < H_DOWN_STAGES; ++dh, ++seq) {
                const int slot = seq % H_STAGES;
                const uint32_t par = ((slot_par >> slot) ^ static_cast<uint32_t>(seq / H_STAGES)) & 1u;
                mbar_wait(smem_u32(&p->ready[slot]), par);
                mbar_wait(smem_u32(&p->scales_ready[slot]), par);
                tc_fence_after();
                auto& w = b.hring[slot];
                const uint32_t base_col = tm + sfa_col(slot);
#pragma unroll 4
                for (int m = 0; m < H_MMAS; ++m) {
                  const int mt = dh * H_MMAS + m;
                  tc_mma_nvf4(tm + mt * TMAX, sw128_desc(w.codes + (m / 4) * M * 128) + 2 * (m % 4),
                              sw128_desc(b.h[group]), IDESC, accumulate, base_col + 4 * m, down_sfb);
                }
                tc_commit(&p->consumed[slot]);
              }
            }
            if ((first + count) % GROUPS == 0 || j + count == range.count) {
              tc_commit(&p->projected);
              ++exp_idx;
              ++local_exp;
            }
            j += count;
          }
          const uint32_t total_items = static_cast<uint32_t>(seq);
          uint32_t new_slot_par = slot_par;
#pragma unroll
          for (int s = 0; s < H_STAGES; ++s) {
            if (total_items > static_cast<uint32_t>(s)) {
              const uint32_t uses = (total_items - 1u - static_cast<uint32_t>(s)) / H_STAGES + 1u;
              new_slot_par ^= (uses & 1u) << s;
            }
          }
          p->slot_par = new_slot_par;
          p->gate_cnt[0] = static_cast<uint32_t>(gate_cnt0);
          p->gate_cnt[1] = static_cast<uint32_t>(gate_cnt1);
          p->exp_cnt = static_cast<uint32_t>(exp_idx);
        }
      }
    }
    __syncthreads();
    if (!persistent_bars) {
      if (tid == 0) q4_moe_bars_inval(p);
      fence_proxy_async();
      __syncthreads();
    }
    return;
  }

  // Per-expert input scale fallback path (has_alt == true)
  for (int i = tid; i < MAXU * TMAX; i += NT) b.router_weights[i / TMAX][i % TMAX] = 0.f;
  if (warp < ROUTE_WARPS) {
    route(S, T, r, [] { named_sync(BAR_ROUTE, ROUTE_WARPS * 32); });
  } else {
    shared_down<NW - ROUTE_WARPS>(W, S, T, b.red, warp - ROUTE_WARPS, lane, pol,
                                  [] { named_sync(BAR_SE, (NW - ROUTE_WARPS) * 32); });
  }
  __syncthreads();
  if (tid < T * TOPK) {
    const int id = b.sel_e[tid], word = id / 32;
    const int u = b.base[word] + __popc(b.bm[word] & ((1u << (id % 32)) - 1u));
    b.router_weights[u][tid / TOPK] = b.sel_w[tid];
    b.visit[u][tid / TOPK] = tid;
  }
  if (!prepare_alternates(a, W, b.sel_e, T)) return;
  const auto range = set_range(b.count, gridDim.x, blockIdx.x);
  if (!range.count) return;
  for (int i = tid; i < sizeof(b.sx) / sizeof(uint4); i += NT)
    reinterpret_cast<uint4*>(b.sx)[i] = make_uint4(0, 0, 0, 0);
  if (tid < sizeof(b.sh) / sizeof(uint4)) reinterpret_cast<uint4*>(b.sh)[tid] = make_uint4(0, 0, 0, 0);
  if (tid < sizeof(b.h) / sizeof(uint4)) reinterpret_cast<uint4*>(b.h)[tid] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int slot = 0; slot < STAGES; ++slot) {
      mbar_init(smem_u32(&b.ready[slot]), 1);
      mbar_init(smem_u32(&b.consumed[slot]), 1);
      mbar_init(smem_u32(&b.scales_ready[slot]), 1);
      mbar_init(smem_u32(&b.scales_loaded[slot]), 1);
    }
    for (int i = 0; i < GROUPS_PER_BATCH; ++i) {
      mbar_init(smem_u32(&b.gate_done[i]), 1);
      mbar_init(smem_u32(&b.h_ready[i]), 1);
    }
    mbar_init(smem_u32(&b.projected), 1);
    mbar_fence_init();
  }
  __syncthreads();
  const float common = __ldg(W.a13_scale);
  float previous = -1.f;
  // A one-group tail advances the phase of the first barrier only.
  int batches = 0, paired_batches = 0;
  for (int j = 0; j < range.count; ++batches) {
    const int first = range.first + j, u = first / GROUPS, e = b.list[u];
    const int count = min(GROUPS_PER_BATCH, min(range.count - j, GROUPS - first % GROUPS));
    const float a13 = __ldg(W.a13_scale + e), a2 = __ldg(W.a2_scale + e);
    if (a13 != previous || a13 != common) {
      if (a13 == common) {
        reinterpret_cast<uint4*>(b.x)[tid] = __ldcg(reinterpret_cast<const uint4*>(S->input.codes) + tid);
        if (tid < TMAX * K64) {
          const int tok = tid / K64, k = tid % K64;
          *reinterpret_cast<uint32_t*>(&b.sx[k][tok * 16]) = __ldcg(reinterpret_cast<const uint32_t*>(S->input.scales[tok]) + k);
        }
      } else {
        load_alternate(S, b, u);
      }
      previous = a13;
      fence_proxy_async();
      __syncthreads();
      if (tid == MMA_WARP * WARP_LANES) {
        tc_fence_after();
#pragma unroll 4
        for (int k = 0; k < K64; ++k) tc_cp_32x128b_x4(tm + TC_SFB + 4 * k, sf_desc(b.sx[k]));
      }
    }
    if (tid == PRODUCER_WARP * WARP_LANES) {
      for (int item = 0; item < count * JOB_STAGES; ++item) {
        const bool down = item >= count * GATE_STAGES;
        const int group = down ? item - count * GATE_STAGES : item / GATE_STAGES;
        const int stage = down ? GATE_STAGES : item % GATE_STAGES;
        const int seq = j * JOB_STAGES + item, slot = seq % STAGES;
        const uint8_t* src = W.packed_experts + size_t(e) * SM103_EXPERT_BYTES
                           + ((first + group) % GROUPS) * JOB_STAGES * sizeof(WeightStage);
        if (seq >= STAGES) mbar_wait(smem_u32(&b.consumed[slot]), (seq / STAGES - 1) & 1);
        auto& dst = b.ring[slot];
        const auto* codes = down ? src + GATE_STAGES * sizeof(WeightStage) : src + stage * sizeof(dst.codes);
        const auto* sf = down ? codes + sizeof(dst.codes) : src + GATE_STAGES * sizeof(dst.codes) + stage * sizeof(dst.scales);
        const uint32_t ready = smem_u32(&b.ready[slot]);
        const uint32_t scale_bar = smem_u32(&b.scales_loaded[slot]);
        mbar_expect_tx(scale_bar, sizeof(dst.scales));
        bulk_g2s_pol(smem_u32(dst.scales), sf, sizeof(dst.scales), scale_bar, pol);
        mbar_expect_tx(ready, sizeof(dst.codes));
        bulk_g2s_pol(smem_u32(dst.codes), codes, sizeof(dst.codes), ready, pol);
      }
    } else if (tid == SCALE_WARP * WARP_LANES) {
      for (int item = 0; item < count * JOB_STAGES; ++item) {
        const int seq = j * JOB_STAGES + item, slot = seq % STAGES;
        if (seq >= STAGES) mbar_wait(smem_u32(&b.consumed[slot]), (seq / STAGES - 1) & 1);
        auto& dst = b.ring[slot];
        mbar_wait(smem_u32(&b.scales_loaded[slot]), (seq / STAGES) & 1);
        tc_fence_after();
#pragma unroll 4
        for (int m = 0; m < MMAS; ++m) {
          static_assert(STAGES == 2, "each ring slot needs its own TMEM scale tile");
          tc_cp_32x128b_x4(tm + (slot ? TC_SFA_NEXT : TC_SFA) + 4 * m, sf_desc(dst.scales[m]));
        }
        tc_commit(&b.scales_ready[slot]);
      }
    } else if (tid == MMA_WARP * WARP_LANES) {
      for (int group = 0; group < count; ++group) {
#pragma unroll
        for (int stage = 0; stage < GATE_STAGES; ++stage) {
          const int seq = j * JOB_STAGES + group * GATE_STAGES + stage, slot = seq % STAGES;
          mbar_wait(smem_u32(&b.ready[slot]), (seq / STAGES) & 1);
          mbar_wait(smem_u32(&b.scales_ready[slot]), (seq / STAGES) & 1);
          tc_fence_after();
          auto& w = b.ring[slot];
#pragma unroll 4
          for (int m = 0; m < MMAS; ++m) {
            const int k = stage * MMAS + m;
            const uint32_t sa = tm + (slot ? TC_SFA_NEXT : TC_SFA) + 4 * m;
            tc_mma_nvf4(tm + TC_GATE + TMAX * group, sw128_desc(w.codes + (m / 4) * M * 128) + 2 * (m % 4),
                        sw128_desc(b.x + (k / 4) * TMAX * 128) + 2 * (k % 4), IDESC, k != 0, sa, tm + TC_SFB + 4 * k);
          }
          tc_commit(&b.consumed[slot]);
        }
        tc_commit(&b.gate_done[group]);
      }
      for (int group = 0; group < count; ++group) {
        const int seq = j * JOB_STAGES + count * GATE_STAGES + group, slot = seq % STAGES;
        mbar_wait(smem_u32(&b.ready[slot]), (seq / STAGES) & 1);
        mbar_wait(smem_u32(&b.scales_ready[slot]), (seq / STAGES) & 1);
        mbar_wait(smem_u32(&b.h_ready[group]), (group ? paired_batches : batches) & 1);
        tc_fence_after();
        auto& w = b.ring[slot];
        tc_cp_32x128b_x4(tm + TC_DOWN_SFB, sf_desc(b.sh[group]));
        const bool accumulate = j + group != 0 && (first + group) % GROUPS != 0;
#pragma unroll 4
        for (int mt = 0; mt < MMAS; ++mt) {
          const uint32_t sa = tm + (slot ? TC_SFA_NEXT : TC_SFA) + mt * 4;
          tc_mma_nvf4(tm + mt * TMAX, sw128_desc(w.codes + (mt / 4) * M * 128) + 2 * (mt % 4),
                      sw128_desc(b.h[group]), IDESC, accumulate, sa, tm + TC_DOWN_SFB);
        }
        tc_commit(&b.consumed[slot]);
      }
      tc_commit(&b.projected);
    } else if (tid < count * M) {
      const int group = tid / M, row = tid % M;
      mbar_wait(smem_u32(&b.gate_done[group]), (group ? paired_batches : batches) & 1);
      tc_fence_after();
      float values[TMAX];
      tc_ld8(tm + TC_GATE + TMAX * group, values);
      const float scale = __ldg(W.scales2_sm103 + e * 4 + lane / 16) * a13;
#pragma unroll
      for (int tok = 0; tok < TMAX; ++tok) {
        if (!b.router_weights[u][tok]) continue;
        const float v = values[tok] * scale;
        const float paired = __shfl_xor_sync(0xffffffffu, v, 16);
        if (lane < 16) {
          const int block = row / WARP_LANES;
          auto* codes = b.h[group] + sw128(tok, block / 2) + (block % 2) * 8;
          quantize_lane(silu_fast(v) * paired, a2, lane, codes, &b.sh[group][tok * 16 + block]);
        }
      }
      fence_proxy_async();
      tc_fence_before();
      named_sync(BAR_LIST + group, M);
      if (row == 0) mbar_arrive(smem_u32(&b.h_ready[group]));
    }
    mbar_wait(smem_u32(&b.projected), batches & 1);
    tc_fence_after();
    if ((first + count) % GROUPS == 0 || j + count == range.count) {
      const float sd = __ldg(W.scales2_sm103 + e * 4 + 2) * a2;
      unsigned active = __ballot_sync(0xffffffffu, lane < TMAX && b.router_weights[u][lane] != 0.f);
      for (; active; active &= active - 1) {
        const int t = __ffs(active) - 1;
        const float weight = b.router_weights[u][t];
        constexpr int STRIDE = NW / ROW_WARPS, READS = MMAS / STRIDE;
        const int tile_m = warp / ROW_WARPS;
        uint32_t values[READS];
#pragma unroll
        for (int k = 0; k < READS; ++k) values[k] = tc_load_column(tm + (tile_m + k * STRIDE) * TMAX + t);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int k = 0; k < READS; ++k) {
          const int row = (tile_m + k * STRIDE) * M + tid % M;
          atomicAdd(&S->y32[t * HID + row], (sd * weight) * __uint_as_float(values[k]));
        }
      }
    }
    tc_fence_before();
    __syncthreads();
    j += count;
    paired_batches += count == GROUPS_PER_BATCH;
  }
  retire_bulk(b.ring, sizeof(b.ring));
  fence_proxy_async();
  __syncthreads();
  if (tid == 0) {
    for (int slot = 0; slot < STAGES; ++slot) {
      mbar_inval(smem_u32(&b.ready[slot]));
      mbar_inval(smem_u32(&b.consumed[slot]));
      mbar_inval(smem_u32(&b.scales_ready[slot]));
      mbar_inval(smem_u32(&b.scales_loaded[slot]));
    }
    for (int i = 0; i < GROUPS_PER_BATCH; ++i) {
      mbar_inval(smem_u32(&b.gate_done[i]));
      mbar_inval(smem_u32(&b.h_ready[i]));
    }
    mbar_inval(smem_u32(&b.projected));
  }
  fence_proxy_async();
  __syncthreads();
}
}  // namespace sm103

__device__ __noinline__ void phase_experts(const StepArgs& a, int layer, PhaseSmem ps, bool wait_router = false) {
  sm103::experts(a, layer, ps, wait_router);
}

// ---------------------------------------------------------------------------------------------------- round phase
// act.B_moe[tok][row] = bf16(bf16(y32) + shared32): vLLM's routed and shared outputs are bf16 each, added in bf16
__device__ __forceinline__ void round_tiles(const StepArgs& a, unsigned blocks) {
  const Scratch* S = scratch_of(a);
  const int T = __ldcg(&a.in->T);
  // Distribute the first warp of output from every CTA before assigning it a second warp.
  const int first = ((threadIdx.x / WARP_LANES) * blocks + blockIdx.x) * WARP_LANES + threadIdx.x % WARP_LANES;
  for (int i = first; i < T * HID; i += blocks * NT) {
    const int tok = i / HID, row = i - tok * HID;
    const float y = __ldcg(&S->y32[i]), sh = __ldcg(&S->shared32[row * TMAX + tok]);
    a.act.B_moe[i] = f2b(bfr(y) + sh);
  }
}

__device__ __noinline__ void phase_round(const StepArgs& a) {
  round_tiles(a, gridDim.x);
}

// A single call site per SM103 projection keeps the linked dispatcher's register footprint bounded.
__device__ __noinline__ bool router_ready(const StepArgs& a) {
  auto& sync = scratch_of(a)->whole;
  fence_proxy_async();
  __syncthreads();
  if (threadIdx.x == 0) atom_add_acqrel(&sync.router, 1);
  return wait_count(&sync.router, gridDim.x);
}

__device__ __noinline__ void experts_ready(const StepArgs& a) {
  auto& sync = scratch_of(a)->whole;
  fence_proxy_async();
  __syncthreads();
  if (threadIdx.x == 0) atom_add_acqrel(&sync.experts[blockIdx.x & 1], 1);
  const unsigned consumers = min(gridDim.x, unsigned(HID / (16 * NW)));
  if (blockIdx.x < consumers && wait_count(&sync.experts[0], (gridDim.x + 1) / 2, &sync.experts[1], gridDim.x / 2)) {
    round_tiles(a, consumers);
  }
}

__device__ __forceinline__ void finish_whole(const StepArgs& a) {
  auto& sync = scratch_of(a)->whole;
  __syncthreads();
  if (threadIdx.x == 0 && atom_add_acqrel(&sync.finished, 1) == gridDim.x - 1) sync = {};
}

__device__ __noinline__ void phase_moe_whole(const StepArgs& a, int layer, PhaseSmem ps) {
  phase_router(a, layer, ps);
  if (router_ready(a)) {
    phase_experts(a, layer, ps);
    experts_ready(a);
  }
  finish_whole(a);
}

__device__ __forceinline__ void run_phase(uint16_t id, const StepArgs& a, int layer, int arg, PhaseSmem& ps) {
  const int base_arg = arg & Q4_ARG_BASE_MASK;
  const bool whole = id == PH_MOE_ROUTER && base_arg == MOE_WHOLE;
  if (id == PH_MOE_ROUTER) {
    phase_router(a, layer, ps, (arg & Q4_ARG_DAG_WAIT) != 0);
    if (!whole && (arg & Q4_ARG_DAG_SIG)) {
      __syncthreads();
      q4_dag_signal(DAG_ROUTER_DONE);
    }
  }
  if (id == PH_MOE_EXPERTS || (whole && router_ready(a))) {
    phase_experts(a, layer, ps, id == PH_MOE_EXPERTS && (arg & Q4_ARG_DAG_WAIT) != 0);
    if (id == PH_MOE_EXPERTS && (arg & Q4_ARG_DAG_SIG)) {
      __syncthreads();
      q4_dag_signal(DAG_MOE_DONE);
    }
    if (whole) experts_ready(a);
  }
  if (id == PH_MOE_ROUND) phase_round(a);
  if (whole) finish_whole(a);
}

}  // namespace q4_moe

#define Q4_MOE_PHASE(id, a, layer, arg, ps) q4_moe::run_phase((id), (a), (layer), (arg), (ps))
#define Q4_SCR_MOE_BYTES q4_moe::SCRATCH_BYTES
