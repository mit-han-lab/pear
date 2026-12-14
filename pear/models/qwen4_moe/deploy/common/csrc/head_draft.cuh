// The step's bookkeeping (PH_PREV, PH_BOOK), the target LM head (PH_LM_HEAD), vLLM's rejection sampler on the device
// (PH_SS_SCAN, PH_SS_VERIFY) and the DFlash2 draft's proposal (PH_DF_FC .. PH_DF_WALK) as phases of the step kernel.
// StepArgs::scratch[SCR_HEAD] holds SCR_HEAD_BYTES; its first word is the step's status (ST_* bits).
#pragma once
#include <cstddef>

#include "gemv.cuh"
#include "runtime.cuh"

#if Q4_DRAFT_NVFP4 && !Q4_HAS_MMA_NVF4
#error "an NVFP4 draft needs mma_nvf4"
#endif

namespace q4_head {

using namespace q4;
using ull = unsigned long long;

constexpr int QB = TMAX;                       // the draft's query block: the anchor and 7 mask tokens
constexpr int NVEC = VOCAB / 8;                // 16-byte vectors of a bf16 logits row
constexpr float EPS = 1e-6f;                   // rms_norm_eps of the target's head and of the draft
constexpr float ATT_SCALE = 0.08838834764831845f;  // DF_HD ^ -0.5
constexpr float MASS_ONE = 1099511627776.0f;   // a row max's mass: probabilities are counted in units of 2^-40 of it
constexpr float MASS_INV = 9.094947017729282e-13f;
constexpr uint32_t DRAFT_NOISE_SALT = 1u << 30;  // vLLM's _DRAFT_NOISE_SALT
constexpr uint32_t PHASE_BUDGET = 88u << 10;   // a phase's dynamic shared memory at most
constexpr int SS_BAND = 4;                     // high bytes of the logit orders a sweep counts by low byte
constexpr int SS_VECS = (1 + SS_BAND) * 256 / 4;  // 16-byte vectors of a table of counts
static_assert(VOCAB % 8 == 0 && PHASE_BUDGET <= PHASE_SMEM_BYTES, "logits rows in 16-byte vectors; the phase budget");

// status bits of the step (scratch word 0)
constexpr int ST_TARGET_NONFINITE = 1;         // the target's final hidden states hold a NaN or an infinity
constexpr int ST_DRAFT_NONFINITE = 2;          // the aux hidden states the draft reads hold one
constexpr int ST_SAMPLER_NONFINITE = 4;        // a target row's or a draft row's sum of exp is not a number
constexpr int ST_DRAFT_CACHE_LAYOUT = 8;       // a draft cache's head stride holds no k | v row: not vLLM's layout
constexpr int ST_DRAFT_CACHE_MISSING = 16;     // a committed row or a key of the window lies in vLLM's null block

// scratch[SCR_HEAD] layout (bytes)
constexpr size_t HS_STATUS = 0;                                    // int32 [16]
constexpr size_t HS_VERDICT = 64;                                  // Verdict
constexpr size_t HS_ROW = 256;                                     // RowNuc [8]
constexpr size_t HS_KEYS = 1024;                                   // u64 [8][grid]: the LM head's argmax keys per CTA
constexpr size_t HS_CMASS = HS_KEYS + 8 * TMAX * MAX_CTAS;         // u64 [8][256]: a row chunk's mass
constexpr size_t HS_AMAX = HS_CMASS + 8 * TMAX * MAX_CTAS;         // u64 [256]: the resample's argmax keys per CTA
constexpr size_t HD_FC32 = HS_AMAX + 8 * MAX_CTAS;                 // f32 [8][2048]
constexpr size_t HD_KV32 = HD_FC32 + 4 * QB * DF_HID;              // f32 [8][2560]: the 5 layers' context K | V
constexpr size_t HD_QKV32 = HD_KV32 + 4 * QB * DF_NL * 512;        // f32 [8][2560]
constexpr size_t HD_O32 = HD_QKV32 + 4 * QB * DF_QKV_ROWS;         // f32 [8][2048]
constexpr size_t HD_GU32 = HD_O32 + 4 * QB * DF_HID;               // f32 [8][12288]
constexpr size_t HD_DN32 = HD_GU32 + 4 * QB * 2 * DF_INTER;        // f32 [2][8][2048]: layers of each parity
constexpr size_t HD_COEF = HD_DN32 + 4 * 2 * QB * DF_HID;          // f32 [8][512]
constexpr size_t HD_HSEL32 = HD_COEF + 4 * QB * DF_KP_ROWS;        // f32 [8][256]
constexpr size_t HD_CTXN = HD_HSEL32 + 4 * QB * DF_RANK;           // bf16 [8][2048]
constexpr size_t HD_HN = HD_CTXN + 2 * QB * DF_HID;                // bf16 [8][2048]: the normed rows
constexpr size_t HD_RES = HD_HN + 2 * QB * DF_HID;                 // bf16 [8][2048]: the residual stream
constexpr size_t HD_ATTN = HD_RES + 2 * QB * DF_HID;               // bf16 [8][2048]
constexpr size_t HD_HFIN = HD_ATTN + 2 * QB * DF_HID;              // bf16 [8][2048]
constexpr size_t HD_QN = HD_HFIN + 2 * QB * DF_HID;                // bf16 [2][64][128]: normed, rotated queries
constexpr size_t HD_BK = HD_QN + 2 * DF_NKVH * 64 * DF_HD;         // bf16 [2][8][256]: the block's K | V
constexpr size_t HD_ACT = HD_BK + 2 * DF_NKVH * QB * 2 * DF_HD;    // bf16 [8][6144]: SiluAndMul of the gate | up sums
constexpr size_t HD_PARTML = HD_ACT + 2 * QB * DF_INTER;           // f32 [256 items][64][2]: (max, sum) partials
constexpr size_t HD_PARTO = HD_PARTML + 4 * MAX_CTAS * 64 * 2;     // f32 [256 items][64][128]
constexpr size_t HD_PKEYS = HD_PARTO + 4 * (size_t)MAX_CTAS * 64 * DF_HD;  // u64 [7][32][16]
// u32 [256 items][1 + SS_BAND][256]: a row chunk's counts of the sampler, where the draft's partials lie later
constexpr size_t HS_COUNTS = HD_PARTO;
static_assert(16 * SS_VECS <= 4 * 64 * DF_HD, "an item's counts in an item's partials");
constexpr size_t HD_DLOGITS = HD_PKEYS + 8 * DF_NSTEP * 32 * DF_TOPK;      // bf16 [7][248320]
constexpr size_t SCR_HEAD_BYTES = HD_DLOGITS + 2 * (size_t)DF_NSTEP * VOCAB;
static_assert(HD_FC32 % 16 == 0 && HD_CTXN % 16 == 0 && HD_PARTO % 16 == 0 && HD_DLOGITS % 16 == 0, "16-byte loads");
static_assert(HD_HFIN % alignof(uint4) == 0 && HID * sizeof(bf16) % alignof(uint4) == 0, "aligned head input rows");
static_assert(HD_ACT % 16 == 0 && HD_GU32 % 16 == 0, "the MLP's rows in 16-byte vectors");

// a target row's nucleus: its tokens at or above (thr_key, thr_idx) in (logit order, lower index first) are kept
struct RowNuc {
  uint32_t thr_key, thr_idx;
  float M, tlse;  // the row's max and the log of its nucleus' sum of exp (after the temperature)
  ull S;          // the nucleus' mass
  ull pad;
};
// the sampler's outcome before the resampled token
struct Verdict {
  int32_t ra, direct, block, pad0;  // accepted drafts; the resampled row is the bonus row; block verification
  float tlse, dlse, lptau, temp;
  long long seed, pos;
  ull pad[2];
};
static_assert(sizeof(RowNuc) == 32 && sizeof(Verdict) == 64, "sampler records");

// ------------------------------------------------------------------------------------------------ small helpers
__device__ __forceinline__ int vi(const int32_t& x) { return *reinterpret_cast<const volatile int32_t*>(&x); }
__device__ __forceinline__ uint32_t vu(const uint32_t& x) { return *reinterpret_cast<const volatile uint32_t*>(&x); }
__device__ __forceinline__ float vf(const float& x) { return *reinterpret_cast<const volatile float*>(&x); }
__device__ __forceinline__ long long vll(const int64_t& x) { return *reinterpret_cast<const volatile long long*>(&x); }
__device__ __forceinline__ void vst(int32_t& x, int32_t v) { *reinterpret_cast<volatile int32_t*>(&x) = v; }
__device__ __forceinline__ uint8_t* scratch(const StepArgs& a) { return reinterpret_cast<uint8_t*>(a.scratch[SCR_HEAD]); }
__device__ __forceinline__ uint32_t ld_u16(const bf16* p) { return __ldcg(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ long long ld_i64(const int64_t* p) { return __ldcg(reinterpret_cast<const long long*>(p)); }

// Triton's lowerings of vLLM's kernels: tl.exp, a / b, libdevice's logf and log1pf (ftz)
__device__ __forceinline__ float div_full(float x, float y) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
  return r;
}
__device__ __forceinline__ float exp_tri(float x) {
  float m, e;
  asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(m) : "f"(x));
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(m));
  return e;
}
__device__ __forceinline__ float log_tri(float x) {
  const bool is_subnormal = x < 1.17549435e-38f;
  const float y = is_subnormal ? x * 8388608.0f : x;
  const float bias = is_subnormal ? -23.0f : 0.0f;
  const int e = (__float_as_int(y) - 0x3F2AAAAB) & 0xFF800000;
  const float m = __int_as_float(__float_as_int(y) - e);
  const float ie = __fmaf_rn((float)e, 1.1920928955078125e-07f, bias);
  const float r = __fadd_rn(m, -1.0f);
  float p = __fmaf_rn(__int_as_float(0xBE055027), r, __int_as_float(0x3E1039F6));
  p = __fmaf_rn(p, r, __int_as_float(0xBDF8CDCC));
  p = __fmaf_rn(p, r, __int_as_float(0x3E0F2955));
  p = __fmaf_rn(p, r, __int_as_float(0xBE2AD8B9));
  p = __fmaf_rn(p, r, __int_as_float(0x3E4CED0B));
  p = __fmaf_rn(p, r, __int_as_float(0xBE7FFF22));
  p = __fmaf_rn(p, r, __int_as_float(0x3EAAAA78));
  p = __fmaf_rn(p, r, -0.5f);
  p = __fmul_rn(r, p);
  p = __fmaf_rn(p, r, r);
  float out = __fmaf_rn(ie, __int_as_float(0x3F317218), p);
  if (!((uint32_t)__float_as_int(y) < 0x7F800000u)) out = __fmaf_rn(y, INFINITY, INFINITY);
  if (y == 0.f) out = -INFINITY;
  return out;
}
__device__ __forceinline__ float log1p_tri(float x) {
  const float t = __fadd_rz(x, 1.0f);
  const int e = (__float_as_int(t) - 0x3F400000) & 0xFF800000;
  const float m = __int_as_float(__float_as_int(x) - e);
  const float s4 = __int_as_float(0x40800000 - e);
  const float r = __fadd_rn(__fmaf_rn(0.25f, s4, -1.0f), m);
  const float ie = __fmul_rn((float)e, 1.1920928955078125e-07f);
  float p = __fmaf_rn(__int_as_float(0xBD39BF78), r, __int_as_float(0x3DD80012));
  p = __fmaf_rn(p, r, __int_as_float(0xBE0778E0));
  p = __fmaf_rn(p, r, __int_as_float(0x3E146475));
  p = __fmaf_rn(p, r, __int_as_float(0xBE2A68DD));
  p = __fmaf_rn(p, r, __int_as_float(0x3E4CAF9E));
  p = __fmaf_rn(p, r, __int_as_float(0xBE800042));
  p = __fmaf_rn(p, r, __int_as_float(0x3EAAAAE6));
  p = __fmaf_rn(p, r, -0.5f);
  p = __fmul_rn(r, p);
  p = __fmaf_rn(p, r, r);
  float out = __fmaf_rn(ie, __int_as_float(0x3F317218), p);
  if (!((uint32_t)__float_as_int(x) < 0x7F800000u)) {
    if (!(__float_as_int(x) < (int)0xBF800001)) out = __fmaf_rn(x, INFINITY, INFINITY);
    if (x == 0.f) out = -0.0f;
  }
  return out;
}

// tl.rand(seed, offset) of Triton's Philox4x32-10 as vLLM's tl_rand32(includes_zero=False)
__device__ __forceinline__ float tl_rand32(ull seed, ull offset) {
  uint32_t c0 = (uint32_t)offset, c1 = (uint32_t)(offset >> 32), c2 = 0u, c3 = 0u;
  uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi_b = __umulhi(0xCD9E8D57u, c2), lo_b = 0xCD9E8D57u * c2;
    const uint32_t hi_a = __umulhi(0xD2511F53u, c0), lo_a = 0xD2511F53u * c0;
    c0 = hi_b ^ c1 ^ k0;
    c2 = hi_a ^ c3 ^ k1;
    c1 = lo_b;
    c3 = lo_a;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  const int32_t x = (int32_t)c0;
  const int32_t y = x ^ (x >> 31);
  return fmaxf(__fmul_rn((float)y, 4.6566127342e-10f), 4.6566127342e-10f);
}
// vLLM's spec_step_seed
__device__ __forceinline__ ull step_seed(ull seed, int step) { return seed ^ ((ull)(uint32_t)step << 32); }

// vLLM's murmur3_uniform32 and the Gumbel noise of gumbel_noised_argmax (fp32) for key `key` at position `pos`
__device__ __forceinline__ uint32_t mm_mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = (k << 15) | (k >> 17);
  k *= 0x1B873593u;
  h ^= k;
  h = (h << 13) | (h >> 19);
  return h * 5u + 0xE6546B64u;
}
__device__ __forceinline__ float murmur_uniform(ull seed, ull pos, uint32_t key) {
  uint32_t h = mm_mix(mm_mix(mm_mix(mm_mix(0u, (uint32_t)seed), (uint32_t)(seed >> 32)), (uint32_t)pos), key);
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  const float hi = (float)(int)(h >> 16), lo = (float)(int)(h & 0xFFFFu);
  return __fmaf_rn(hi, 1.52587890625e-05f, __fmul_rn(__fadd_rn(lo, 0.5f), 2.3283064365386963e-10f));
}
__device__ __forceinline__ float gumbel32(ull seed, ull pos, uint32_t key) {
  const float u = murmur_uniform(seed, pos, key);
  float p = 0.125f;
  p = __fmaf_rn(u, p, 0.142857149f);
  p = __fmaf_rn(u, p, 0.166666672f);
  p = __fmaf_rn(u, p, 0.2f);
  p = __fmaf_rn(u, p, 0.25f);
  p = __fmaf_rn(u, p, 0.333333343f);
  p = __fmaf_rn(u, p, 0.5f);
  p = __fmaf_rn(u, p, 1.0f);
  const float series = __fmul_rn(-u, p);
  const float direct = log_tri(fmaxf(__fadd_rn(1.0f, -u), 5.960464477539063e-08f));
  return -log_tri(-(u < 0.25f ? series : direct));
}

// a bf16 logit's order (increasing with the logit; -0 as +0; a NaN as `nan_key`) and the logit of an order
__device__ __forceinline__ uint32_t ord16(uint32_t b, uint32_t nan_key) {
  uint32_t ord = (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
  ord = (b == 0x8000u) ? 0x8000u : ord;
  return ((b & 0x7FFFu) > 0x7F80u) ? nan_key : ord;
}
__device__ __forceinline__ float ord_value(uint32_t k) {
  const uint32_t b = (k & 0x8000u) ? (k & 0x7FFFu) : (~k & 0xFFFFu);
  return __uint_as_float(b << 16);
}
// a token's rank key: larger for a larger logit, then for a lower index
__device__ __forceinline__ ull rank_key(uint32_t order, uint32_t idx) { return ((ull)order << 32) | (0xFFFFFFFFu - idx); }
__device__ __forceinline__ uint32_t key_idx(ull key) { return 0xFFFFFFFFu - (uint32_t)key; }
// an fp32 value's order (a NaN lowest)
__device__ __forceinline__ uint32_t ord32(float v) {
  const uint32_t b = __float_as_uint(v);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// vLLM's processed logit of a bf16 logit (the temperature kernel divides unless the temperature is 1)
__device__ __forceinline__ float xof(float logit, float temp) { return temp == 1.0f ? logit : div_full(logit, temp); }
// a logit order's mass in a row of max M
__device__ __forceinline__ ull mass_of(uint32_t order, float M, float temp) {
  return __float2ull_rn(exp_tri(xof(ord_value(order), temp) - M) * MASS_ONE);
}

// e4m3 of vLLM's FP8 KV cache (scale 1): decode, and encode to the nearest (ties to even), saturating at 448
__device__ __forceinline__ float e4m3_decode(uint32_t b) {
  const uint32_t e = (b >> 3) & 15u, m = b & 7u, s = (b & 0x80u) << 24;
  if (e == 0u) return __uint_as_float(__float_as_uint((float)m * 0.001953125f) | s);
  return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}
__device__ __forceinline__ uint32_t e4m3_encode(float x) {
  const uint32_t bits = __float_as_uint(x), s = (bits >> 24) & 0x80u, mag = bits & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) return s | 0x7Fu;
  const float ax = __uint_as_float(mag);
  if (ax >= 448.0f) return s | 0x7Eu;
  if (ax < 0.015625f) return s | (uint32_t)__float2int_rn(ax * 512.0f);
  uint32_t e = (mag >> 23) - 120u, r = (mag >> 20) & 7u;
  const uint32_t rem = mag & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) ++r;
  const uint32_t code = (e << 3) + r;
  return s | (code > 0x7Eu ? 0x7Eu : code);
}

__device__ __forceinline__ void unpack4(uint2 u, float (&v)[4]) {
  v[0] = __uint_as_float(u.x << 16);
  v[1] = __uint_as_float(u.x & 0xffff0000u);
  v[2] = __uint_as_float(u.y << 16);
  v[3] = __uint_as_float(u.y & 0xffff0000u);
}
__device__ __forceinline__ void unpack8(uint4 u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[2 * j] = __uint_as_float(w[j] << 16);
    v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint2 pack4(const float (&v)[4]) { return make_uint2(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3])); }
__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]), pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

// whether one of a vector's 8 bf16 values is a NaN or an infinity
__device__ __forceinline__ bool has_nonfinite8(uint4 q) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
  bool is_any = false;
#pragma unroll
  for (int j = 0; j < 4; ++j) is_any |= (w[j] & 0x7F80u) == 0x7F80u || (w[j] & 0x7F800000u) == 0x7F800000u;
  return is_any;
}

// the block's sum / max of one value per thread, in a fixed order (red: 16 values of shared memory)
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NWARP; ++i) t += red[i];
  __syncthreads();
  return t;
}
__device__ __forceinline__ ull block_reduce_u64(ull v, ull* red, bool is_max) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const ull q = __shfl_xor_sync(0xffffffffu, v, o);
    v = is_max ? (q > v ? q : v) : v + q;
  }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  ull t = red[0];
#pragma unroll
  for (int i = 1; i < NWARP; ++i) t = is_max ? (red[i] > t ? red[i] : t) : t + red[i];
  __syncthreads();
  return t;
}

// every thread's vectors v0 + tid, + 512, .. below v1 of a bf16 row, 4 loads in flight: fn(the element's bits, its index);
// ROLLED: one copy of fn for the 32 elements, not 32 (an fn of many values would take their registers 32 times)
template <bool ROLLED, class Fn>
__device__ __forceinline__ void sweep(const bf16* row, int v0, int v1, Fn&& fn) {
  const uint4* x = reinterpret_cast<const uint4*>(row);
#pragma unroll 1
  for (int v = v0 + (int)threadIdx.x; v < v1; v += 4 * NTHREADS) {
    uint4 q[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) q[k] = __ldcg(x + min(v + k * NTHREADS, v1 - 1));
    if constexpr (ROLLED) {
#pragma unroll 1
      for (int i = 0; i < 32; ++i) {
        const int k = i >> 3, e = i & 7, vec = v + k * NTHREADS;
        if (vec >= v1) break;
        const uint4 c = k == 0 ? q[0] : k == 1 ? q[1] : k == 2 ? q[2] : q[3];
        const uint32_t word = e < 2 ? c.x : e < 4 ? c.y : e < 6 ? c.z : c.w;
        fn((word >> (16 * (e & 1))) & 0xFFFFu, (uint32_t)(vec * 8 + e));
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (v + k * NTHREADS >= v1) break;
        const uint32_t w[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
#pragma unroll
        for (int e = 0; e < 8; ++e) fn((w[e >> 1] >> (16 * (e & 1))) & 0xFFFFu, (uint32_t)((v + k * NTHREADS) * 8 + e));
      }
    }
  }
}

// a sampler record another CTA wrote in an earlier phase (16-byte loads past L1)
template <class Record>
__device__ __forceinline__ Record load_record(const uint8_t* p) {
  uint4 words[sizeof(Record) / 16];
#pragma unroll
  for (size_t i = 0; i < sizeof(Record) / 16; ++i) words[i] = __ldcg(reinterpret_cast<const uint4*>(p) + i);
  Record record;
  __builtin_memcpy(&record, words, sizeof(Record));
  return record;
}

// ------------------------------------------------------------------------------------------------ PH_PREV / PH_BOOK
// PH_PREV (CTA 0, warp 0): the previous step's ring slot copied into the host ring, then the slot's host flag released.
__device__ __noinline__ void prev_run(const StepArgs& a) {
  if (blockIdx.x != 0 || threadIdx.x >= 32) return;
  const StepIn& in = *a.in;
  const BookTable& b = a.book;
  const uint32_t w = vu(in.prev_pack);
  if ((w & 1u) == 0u) return;

  const int lane = threadIdx.x;
  const int slot = (w >> 1) & 3;
  const int32_t ns = __ldcg(b.ring_num_sampled + slot);
  const long long tok = lane < TMAX ? ld_i64(b.ring_sampled + slot * TMAX + lane) : 0;
  if (lane < TMAX) b.host_sampled[slot * TMAX + lane] = tok;
  if (lane == 0) b.host_num_sampled[slot] = ns;
  __threadfence_system();
  __syncwarp();

  if (lane != 0) return;
  __threadfence_system();
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(b.host_flags + slot), "r"((uint32_t)vi(in.prev_seq)) : "memory");
}

// PH_BOOK (CTA 0, warp 0; book_on): this step's inputs into StepIn and vLLM's input buffers.
__device__ __noinline__ void book_run(const StepArgs& a) {
  if (blockIdx.x != 0 || threadIdx.x >= 32) return;
  StepIn& in = *a.in;
  if (vi(in.book_on) != 1) return;

  const BookTable& b = a.book;
  const int lane = threadIdx.x, req = vi(in.req_idx), T = vi(in.T);
  // (every load before any store)
  const int32_t nc = __ldcg(b.num_computed + req);
  const long long last = ld_i64(b.last_sampled + req);
  const long long draft = (lane > 0 && lane < T) ? ld_i64(b.draft_tokens_state + lane - 1) : 0;
  int32_t ngram = (int32_t)PLE_EOS;
  if (lane < 2 && nc - 2 + lane >= 0) {
    const int32_t v = __ldcg(b.all_token_ids + (long long)req * b.all_tok_stride + nc - 2 + lane);
    ngram = v >= 0 ? v : ngram;
  }

  const int32_t id = lane == 0 ? (int32_t)last : (int32_t)draft;
  const long long pos = (long long)nc + vi(in.mrope_delta) + lane;
  if (lane < T) {
    vst(in.ids[lane], id);
    b.vllm_input_ids[lane] = id;
    b.vllm_is_padding[lane] = false;
#pragma unroll
    for (int ax = 0; ax < 3; ++ax) *reinterpret_cast<volatile long long*>(&in.positions[ax][lane]) = pos;
    b.vllm_positions[lane] = pos;
  }
  if (lane < 4) vst(in.ngram_ctx[lane], lane < 2 ? ngram : 0);
  if (lane < 2) b.ngram_context_buf[req * 2 + lane] = ngram;
  if (lane == 0) {
    vst(in.ctx, nc);
    vst(in.L, nc + T);
    b.vllm_seq_lens[0] = nc + T;
  }
  __threadfence();
}

// ------------------------------------------------------------------------------------------------ PH_LM_HEAD
// logits [T][VOCAB] bf16 = x W^T of a BF16 head, each CTA's argmax key per row into keys (if any); alone in its
// function: the streaming GEMV takes the registers of one
__device__ __noinline__ void gemv_head(const bf16* W, int T, const bf16* x, bf16* logits, uint8_t* smem, uint64_t* keys) {
  q4_gemv::run_bf16_k2048<HID, true>(W, VOCAB, T, q4_gemv::PlainBf16X{x, HID}, logits, nullptr, VOCAB, smem, keys);
}
// The untouched BF16 target head over the step's rows into act.logits, each CTA's argmax key per row beside it.
__device__ __noinline__ void lm_head_run(const StepArgs& a, uint8_t* sm) {
  const int T = vi(a.in->T);
  uint8_t* sc = scratch(a);
  if (blockIdx.x == 0) {
    // (a thread's vectors of the rows in flight together: one load's latency before this CTA's stream starts)
    const uint4* rows = reinterpret_cast<const uint4*>(a.act.y);
    const int count = T * HID / 8;
    bool has_nonfinite = false;
    for (int v = threadIdx.x; v < count; v += 4 * NTHREADS) {
      uint4 q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) q[i] = __ldcg(rows + min(v + i * NTHREADS, count - 1));
#pragma unroll
      for (int i = 0; i < 4; ++i) has_nonfinite |= has_nonfinite8(q[i]);
    }
    const int any_nonfinite = __syncthreads_or(has_nonfinite);
    if (threadIdx.x == 0) *reinterpret_cast<int32_t*>(sc + HS_STATUS) = any_nonfinite ? ST_TARGET_NONFINITE : 0;
  }
  gemv_head(a.g.lm_head, T, a.act.y, a.act.logits, sm, reinterpret_cast<uint64_t*>(sc + HS_KEYS));
}

// ------------------------------------------------------------------------------------------------ the sampler
constexpr int SS_MAX_CHUNKS = MAX_CTAS;
__device__ __forceinline__ int ss_chunks(int T) { return max(1, min((int)gridDim.x / T, SS_MAX_CHUNKS)); }
// row r's largest logit order, from the LM head's keys
__device__ __forceinline__ uint32_t ss_row_top(const uint8_t* sc, int r, ull* red) {
  const ull* keys = reinterpret_cast<const ull*>(sc + HS_KEYS) + (size_t)r * gridDim.x;
  ull k = 0ull;
  for (int i = threadIdx.x; i < (int)gridDim.x; i += NTHREADS) {
    const ull q = __ldcg(keys + i);
    k = q > k ? q : k;
  }
  return (uint32_t)(block_reduce_u64(k, red, true) >> 32);
}
__device__ __forceinline__ bool ss_has_top_k(int top_k) { return top_k > 0 && top_k < VOCAB; }

// a counting sweep's shared memory, and the row stage's
struct CountWork {
  uint32_t own[NWARP][1 + SS_BAND][256];  // a warp's counts: [0] by high byte, [1 + s] the band's s-th by low byte
  uint8_t slot[256];                      // a high byte's place in the band (0xFF: not in it)
};
struct RowWork {
  CountWork count;
  uint32_t cnt[1 + SS_BAND][256];         // the row's counts, laid out as a warp's
  ull red[NWARP];
  ull mass1[256];                         // a high byte's mass, once a band held it
  int32_t band[SS_BAND];                  // the band's high bytes, descending (-1: none)
  int32_t band_lo, covered, next, stage;  // mass1 holds every high byte from `covered` up
  uint32_t warp_count[NWARP];
  ull S, p_above, goal;
  uint32_t k_key, k_dup, k_keep, thr_key, thr_dup, thr_keep, thr_idx;
  int32_t bk, bp;
};
static_assert(sizeof(RowWork) <= PHASE_BUDGET && PHASE_BEGIN % 16 == 0, "the row stage's shared memory");
static_assert(sizeof(CountWork) % 16 == 0 && offsetof(RowWork, cnt) % 16 == 0, "the counts in 16-byte vectors");
static_assert(NVEC % 32 == 0, "a warp's lanes sweep a whole row alike");

// the place of a high byte in a row's first band: the SS_BAND high bytes from the row's largest order's down
__device__ __forceinline__ uint8_t ss_first_slot(int top_bin, int bin) {
  return (uint32_t)(top_bin - bin) < (uint32_t)SS_BAND ? (uint8_t)(top_bin - bin) : (uint8_t)0xFFu;
}
// (thread 0) the next band: high byte `hi`, then the highest below it that hold tokens (any, before the counts exist)
__device__ __forceinline__ void ss_set_band(RowWork& w, int hi, bool has_counts) {
  for (int s = 0; s < SS_BAND; ++s) {
    if (w.band[s] >= 0) w.count.slot[w.band[s]] = 0xFFu;
  }
  int b = hi, lowest = hi;
  for (int s = 0; s < SS_BAND; ++s) {
    w.band[s] = b;
    if (b < 0) continue;
    w.count.slot[b] = (uint8_t)s, lowest = b;
    do {
      --b;
    } while (has_counts && b >= 0 && w.cnt[0][b] == 0u);
  }
  w.band_lo = b < 0 ? 0 : lowest;
}

// Row lg's vectors v0 .. v1 - 1 counted by logit order, the band's high bytes by low byte, the others by high byte: a
// warp counts into its own table, its lanes of one key (__match_any_sync) as one add by the first of them, so no add
// waits for another. Every lane of a warp steps alike: a vector past v1 counts nothing.
__device__ __noinline__ void ss_count(const bf16* lg, int v0, int v1, CountWork& c) {
  const int tid = threadIdx.x;
  for (int i = tid; i < (int)(sizeof(c.own) / 16); i += NTHREADS) reinterpret_cast<uint4*>(c.own)[i] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  uint32_t (*own)[256] = c.own[tid >> 5];
  const uint32_t lower_lanes = (1u << (tid & 31)) - 1u, lone = 0x20000u | (uint32_t)(tid & 31);
  const uint4* x = reinterpret_cast<const uint4*>(lg);
#pragma unroll 1
  for (int v = v0 + tid; v - tid < v1; v += 4 * NTHREADS) {
    uint4 q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = __ldcg(x + min(v + j * NTHREADS, v1 - 1));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const bool is_counted = v + j * NTHREADS < v1;
      const uint32_t words[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint32_t k = ord16((words[e >> 1] >> (16 * (e & 1))) & 0xFFFFu, 0xFFFFu), s = c.slot[k >> 8];
        const bool is_banded = s < (uint32_t)SS_BAND;
        const uint32_t same = __match_any_sync(0xffffffffu, !is_counted ? lone : is_banded ? k : 0x10000u | (k >> 8));
        if (is_counted && (same & lower_lanes) == 0u) {
          atomicAdd(is_banded ? &own[1 + s][k & 255u] : &own[0][k >> 8], (uint32_t)__popc(same));
        }
      }
    }
  }
  __syncthreads();
}
// vector `vec` of the warps' tables, added
__device__ __forceinline__ uint4 ss_fold(const CountWork& c, int vec) {
  uint4 sum = make_uint4(0u, 0u, 0u, 0u);
  for (int i = 0; i < NWARP; ++i) {
    const uint4 q = reinterpret_cast<const uint4*>(c.own[i])[vec];
    sum.x += q.x, sum.y += q.y, sum.z += q.z, sum.w += q.w;
  }
  return sum;
}

// PH_SS_SCAN arg 0: item (row, chunk): under a temperature without top-k the chunk's mass (the row's total is their
// sum); under top-k or top-p the chunk's counts by logit order, for the row's first band.
__device__ __noinline__ void ss_chunk_scan(const StepArgs& a, uint8_t* sm) {
  const StepIn& in = *a.in;
  const float temp = vf(in.temperature);
  if (!(vi(in.flags) & 2) || temp == 0.0f) return;

  const int T = vi(in.T), C = ss_chunks(T), tid = threadIdx.x;
  const bool has_k = ss_has_top_k(vi(in.top_k)), is_select = has_k || vf(in.top_p) < 1.0f;
  uint8_t* sc = scratch(a);
  CountWork& w = *reinterpret_cast<CountWork*>(sm);
  ull* red = reinterpret_cast<ull*>(sm + sizeof(CountWork));
  for (int item = blockIdx.x; item < T * C; item += gridDim.x) {
    const int r = item / C, c = item % C, v0 = NVEC * c / C, v1 = NVEC * (c + 1) / C;
    const bf16* lg = a.act.logits + (size_t)r * VOCAB;
    const uint32_t top = ss_row_top(sc, r, red);
    if (!has_k) {
      const float M = xof(ord_value(top), temp);
      ull s = 0ull;
      sweep<false>(lg, v0, v1, [&](uint32_t bits, uint32_t) { s += mass_of(ord16(bits, 0xFFFFu), M, temp); });
      s = block_reduce_u64(s, red, false);
      if (tid == 0) reinterpret_cast<ull*>(sc + HS_CMASS)[r * SS_MAX_CHUNKS + c] = s;
    }
    if (is_select) {
      if (tid < 256) w.slot[tid] = ss_first_slot((int)(top >> 8), tid);
      ss_count(lg, v0, v1, w);
      if (tid < SS_VECS) reinterpret_cast<uint4*>(sc + HS_COUNTS)[(size_t)item * SS_VECS + tid] = ss_fold(w, tid);
      __syncthreads();
    }
  }
}
static_assert(sizeof(CountWork) + NWARP * sizeof(ull) <= PHASE_BUDGET, "the chunk scan's shared memory");

// the band's masses and tokens from its counts by low byte (a mass is a function of the order: count x mass)
__device__ __forceinline__ void ss_band_masses(RowWork& w, float M, float temp) {
  const int tid = threadIdx.x;
  for (int s = 0; s < SS_BAND; ++s) {
    const int bin = w.band[s];
    const uint32_t count = tid < 256 ? w.cnt[1 + s][tid] : 0u;
    const ull order_mass = count == 0u ? 0ull : count * mass_of((uint32_t)bin << 8 | (uint32_t)tid, M, temp);
    const ull mass = block_reduce_u64(order_mass, w.red, false), tokens = block_reduce_u64(count, w.red, false);
    if (tid == 0 && bin >= 0) w.mass1[bin] = mass, w.cnt[0][bin] = (uint32_t)tokens;
  }
}

// (thread 0) The select as far as the bands counted so far reach: the k-th largest order (its high byte from the
// counts, the masses above it and its low bytes from the bands down to it), then the order where top_p of the kept
// mass is reached; w.next: a band more is set, for a mass or the low bytes it lacks.
__device__ __forceinline__ void ss_advance(RowWork& w, float M, float temp, int top_k, float top_p, ull total) {
  const bool has_k = ss_has_top_k(top_k), has_p = top_p < 1.0f;
  w.next = 0;
  if (w.stage == 0) {
    int top = 255;
    while (top > 0 && w.cnt[0][top] == 0u) --top;
    w.covered = top <= w.band[0] ? w.band_lo : 256;
    uint32_t count = 0u;
    int b = 255;
    for (; has_k && b > 0 && count + w.cnt[0][b] < (uint32_t)top_k; --b) count += w.cnt[0][b];
    w.bk = has_k ? b : -1;
    w.k_dup = count;  // (the count above the high byte, until its low bytes are walked)
    w.S = total, w.k_key = 0u, w.k_keep = 0u;
    w.stage = 1;
  } else {
    w.covered = min(w.covered, w.band_lo);
  }
  if (w.stage == 1 && has_k) {
    if (w.covered > w.bk) {
      int b = w.covered - 1;
      while (b > w.bk && w.cnt[0][b] == 0u) --b;
      ss_set_band(w, b, true);
      w.next = 1;
      return;
    }
    const uint32_t* fine = w.cnt[1 + w.count.slot[w.bk]];
    uint32_t count = w.k_dup;
    ull mass = 0ull;
    for (int b = 255; b > w.bk; --b) mass += w.mass1[b];
    int f = 255;
    for (; f > 0 && count + fine[f] < (uint32_t)top_k; --f) {
      count += fine[f];
      mass += fine[f] * mass_of((uint32_t)(w.bk << 8 | f), M, temp);
    }
    w.k_key = (uint32_t)(w.bk << 8 | f);
    w.k_dup = fine[f];
    w.k_keep = min(w.k_dup, (uint32_t)top_k - count);
    w.S = mass + w.k_keep * mass_of(w.k_key, M, temp);
    w.thr_key = w.k_key, w.thr_dup = w.k_dup, w.thr_keep = w.k_keep;
  }
  if (w.stage == 1) {
    w.goal = max(__float2ull_rn(__fmul_rn(top_p, __ull2float_rn(w.S))), 1ull), w.p_above = 0ull, w.bp = 255;
    w.stage = 2;
  }
  if (!has_p) return;

  // top-p within the top-k set: the high byte of the crossing order, then the order and its kept count
  const ull goal = w.goal;
  ull cum = w.p_above;
  int b = w.bp;
  for (; b > max(w.bk, 0); --b) {
    if (w.cnt[0][b] == 0u) continue;
    if (b < w.covered && w.count.slot[b] == 0xFFu) break;
    if (cum + w.mass1[b] >= goal) break;
    cum += w.mass1[b];
  }
  w.bp = b, w.p_above = cum;
  if (w.count.slot[b] == 0xFFu) {
    ss_set_band(w, b, true);
    w.next = 1;
    return;
  }
  const uint32_t* fine = w.cnt[1 + w.count.slot[b]];
  const bool is_k_bin = b == w.bk;
  uint32_t key = 0u, count = 0u, keep = 0u;
  ull one = 0ull;
  for (int f = 255; f >= 0; --f) {
    const uint32_t k = (uint32_t)(b << 8 | f);
    if (is_k_bin && k < w.k_key) break;
    const uint32_t c = (is_k_bin && k == w.k_key) ? w.k_keep : fine[f];
    if (c == 0u) continue;
    if (keep != 0u) cum += keep * one;  // (the order above: all of it kept)
    key = k, count = c, one = mass_of(k, M, temp), keep = c;
    if (cum + c * one >= goal) {
      const ull need = goal > cum ? goal - cum : 1ull;
      // the fewest of the order's tokens whose mass reaches the goal (a search: no 64-bit division)
      uint32_t low = 1u, high = c;
      while (low < high) {
        const uint32_t mid = (low + high) >> 1;
        if (mid * one >= need) high = mid;
        else low = mid + 1u;
      }
      keep = low;
      break;
    }
  }
  w.thr_key = key, w.thr_keep = max(keep, 1u);
  w.thr_dup = (is_k_bin && key == w.k_key) ? w.k_dup : count;
  w.S = cum + w.thr_keep * one;
}

// Row r's nucleus under top-k and / or top-p (vLLM's apply_top_k_top_p: the k largest logits, then the fewest of them
// whose probability reaches top_p; of equal logits at the boundary the lower indices): a radix select over the logit
// orders, from the counts of the row's C chunks, then the index of the last kept token of the boundary order.
__device__ __forceinline__ void ss_row_select(const bf16* lg, const uint4* chunks, int C, RowWork& w, float M, int top_bin,
                                              float temp, int top_k, float top_p, ull total) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < 256) w.mass1[tid] = 0ull, w.count.slot[tid] = 0xFFu;
  if (tid < SS_BAND) w.band[tid] = -1;
  if (tid < SS_VECS) {
    uint4 sum = make_uint4(0u, 0u, 0u, 0u);
    for (int c0 = 0; c0 < C; c0 += 8) {
      uint4 q[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) q[i] = __ldcg(chunks + (size_t)min(c0 + i, C - 1) * SS_VECS + tid);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (c0 + i < C) sum.x += q[i].x, sum.y += q[i].y, sum.z += q[i].z, sum.w += q[i].w;
      }
    }
    reinterpret_cast<uint4*>(w.cnt)[tid] = sum;
  }
  __syncthreads();
  if (tid == 0) ss_set_band(w, top_bin, false), w.stage = 0;
  __syncthreads();
  // (a band past the first is rare: the row's CTA counts it alone)
  for (;;) {
    ss_band_masses(w, M, temp);
    if (tid == 0) ss_advance(w, M, temp, top_k, top_p, total);
    __syncthreads();
    if (!w.next) break;
    ss_count(lg, 0, NVEC, w.count);
    if (tid >= 256 / 4 && tid < SS_VECS) reinterpret_cast<uint4*>(w.cnt)[tid] = ss_fold(w.count, tid);
    __syncthreads();
  }

  // the index of the thr_keep-th token of the boundary order (the tokens in index order over the threads)
  if (tid == 0) w.thr_idx = VOCAB - 1;
  __syncthreads();
  if (w.thr_keep >= w.thr_dup) return;
  constexpr int PER = (NVEC + NTHREADS - 1) / NTHREADS;
  const int v0 = min(tid * PER, NVEC), v1 = min(v0 + PER, NVEC);
  const uint4* x = reinterpret_cast<const uint4*>(lg);
  const uint32_t thr = w.thr_key;
  uint32_t own = 0u;
  for (int v = v0; v < v1; ++v) {
    const uint4 q = __ldcg(x + v);
    const uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) own += ord16((wd[e >> 1] >> (16 * (e & 1))) & 0xFFFFu, 0xFFFFu) == thr;
  }
  uint32_t inclusive = own;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t n = __shfl_up_sync(0xffffffffu, inclusive, o);
    if (lane >= o) inclusive += n;
  }
  if (lane == 31) w.warp_count[warp] = inclusive;
  __syncthreads();
  uint32_t before = inclusive - own;
  for (int i = 0; i < warp; ++i) before += w.warp_count[i];
  if (before < w.thr_keep && w.thr_keep <= before + own) {
    uint32_t seen = before;
    for (int v = v0; v < v1; ++v) {
      const uint4 q = __ldcg(x + v);
      const uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        if (ord16((wd[e >> 1] >> (16 * (e & 1))) & 0xFFFFu, 0xFFFFu) == thr && ++seen == w.thr_keep) w.thr_idx = v * 8 + e;
      }
    }
  }
  __syncthreads();
}

// PH_SS_SCAN arg 1: CTA r: row r's nucleus (RowNuc), from its chunks' masses or counts
__device__ __noinline__ void ss_row_stage(const StepArgs& a, uint8_t* sm) {
  const StepIn& in = *a.in;
  const float temp = vf(in.temperature), top_p = vf(in.top_p);
  if (!(vi(in.flags) & 2) || temp == 0.0f) return;

  const int T = vi(in.T), top_k = vi(in.top_k), C = ss_chunks(T);
  uint8_t* sc = scratch(a);
  RowWork& w = *reinterpret_cast<RowWork*>(sm);
  for (int r = blockIdx.x; r < T; r += gridDim.x) {
    const uint32_t top = ss_row_top(sc, r, w.red);
    const float M = xof(ord_value(top), temp);
    RowNuc out{0u, 0xFFFFFFFFu, M, 0.f, 0ull, 0ull};
    if (!ss_has_top_k(top_k)) {
      const ull* cm = reinterpret_cast<const ull*>(sc + HS_CMASS) + r * SS_MAX_CHUNKS;
      ull s = 0ull;
      for (int i = threadIdx.x; i < C; i += NTHREADS) s += __ldcg(cm + i);
      out.S = block_reduce_u64(s, w.red, false);
    }
    if (ss_has_top_k(top_k) || top_p < 1.0f) {
      const uint4* chunks = reinterpret_cast<const uint4*>(sc + HS_COUNTS) + (size_t)r * C * SS_VECS;
      ss_row_select(a.act.logits + (size_t)r * VOCAB, chunks, C, w, M, (int)(top >> 8), temp, top_k, top_p, out.S);
      out.thr_key = w.thr_key, out.thr_idx = w.thr_idx, out.S = w.S;
    }
    out.tlse = M + log_tri(__ull2float_rn(out.S) * MASS_INV);
    if (threadIdx.x == 0) reinterpret_cast<RowNuc*>(sc + HS_ROW)[r] = out;
    __syncthreads();
  }
}

// the verdict's shared memory (CTA 0)
struct VerdictWork {
  float xt[TMAX][DF_TOPK], xd[TMAX][DF_TOPK];  // the candidates' processed target and draft logits per draft row
  float tok_xt[TMAX], tok_xd[TMAX], dlse[TMAX];
  ull covered[TMAX];                           // the nucleus mass on the row's candidates
  RowNuc rows[TMAX];
  float cum[TMAX];                             // block verification's running log joint ratio
  int32_t greedy_tok[TMAX];
};

// PH_SS_VERIFY arg 0 (CTA 0): the accepted prefix. Greedy: the target's argmax per row against the drafts, the ring's
// outputs. Otherwise vLLM's _rejection_kernel (block verification or the standard test) over the rows' facts.
__device__ __noinline__ void ss_verdict(const StepArgs& a, uint8_t* sm) {
  const StepIn& in = *a.in;
  if (blockIdx.x != 0 || !(vi(in.flags) & 2)) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int T = vi(in.T), K = T - 1, slot = vi(in.ring_slot);
  const float temp = vf(in.temperature);
  uint8_t* sc = scratch(a);
  VerdictWork& vw = *reinterpret_cast<VerdictWork*>(sm);
  const BookTable& b = a.book;
  Verdict* verdict = reinterpret_cast<Verdict*>(sc + HS_VERDICT);

  if (temp == 0.0f) {
    if (warp < T) {
      const ull* keys = reinterpret_cast<const ull*>(sc + HS_KEYS) + (size_t)warp * gridDim.x;
      ull k = 0ull;
      for (int i = lane; i < (int)gridDim.x; i += 32) {
        const ull q = __ldcg(keys + i);
        k = q > k ? q : k;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const ull q = __shfl_xor_sync(0xffffffffu, k, o);
        k = q > k ? q : k;
      }
      if (lane == 0) vw.greedy_tok[warp] = (int32_t)key_idx(k);
    }
    __syncthreads();
    if (tid < 32) {
      const int tok = lane < T ? vw.greedy_tok[lane] : -1;
      const int next_id = lane < K ? vi(in.ids[min(lane + 1, TMAX - 1)]) : -2;
      const uint32_t mismatches = __ballot_sync(0xffffffffu, lane < K && tok != next_id);
      const int ra = mismatches != 0u ? __ffs(mismatches) - 1 : K;
      if (lane < TMAX) b.ring_sampled[slot * TMAX + lane] = lane < ra ? next_id : (lane == ra ? tok : 0);
      if (lane == 0) {
        b.ring_num_sampled[slot] = ra + 1;
        b.ring_num_rejected[slot] = T - (ra + 1);
        *verdict = Verdict{ra, 1, 0, 0, 0.f, 0.f, 0.f, 0.f, 0ll, 0ll, {0ull, 0ull}};
      }
    }
    return;
  }

  // row `warp`'s facts: lanes 0..15 its cached candidates, lane 16 the draft token it verifies
  if (warp < K) {
    const RowNuc nuc = load_record<RowNuc>(sc + HS_ROW + warp * sizeof(RowNuc));
    const ull thr = rank_key(nuc.thr_key, nuc.thr_idx);
    long long id = lane < DF_TOPK ? ld_i64(in.cached_cand_req + warp * DF_TOPK + lane) : vi(in.ids[warp + 1]);
    id = min(max(id, 0ll), (long long)VOCAB - 1);
    const uint32_t order = ord16(ld_u16(a.act.logits + (size_t)warp * VOCAB + id), 0xFFFFu);
    const bool is_kept = rank_key(order, (uint32_t)id) >= thr;
    const float xt = is_kept ? xof(ord_value(order), temp) : -INFINITY;
    const float xd = div_full(__ldcg(in.draft_logits_req + (size_t)warp * VOCAB + id), temp);
    bool is_repeat = false;
#pragma unroll 1
    for (int q = 0; q < DF_TOPK; ++q) {
      const int other = __shfl_sync(0xffffffffu, (int)id, q);  // (every lane shuffles: not behind the comparison)
      is_repeat |= q < lane && other == (int)id;
    }
    const bool is_candidate = lane < DF_TOPK && !is_repeat;

    float dmax = is_candidate ? xd : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, o));
    const float dsum = warp_sum((is_candidate && xd > -INFINITY) ? exp_tri(xd - dmax) : 0.f);
    ull covered = (is_candidate && is_kept) ? mass_of(order, nuc.M, temp) : 0ull;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) covered += __shfl_xor_sync(0xffffffffu, covered, o);
    if (lane < DF_TOPK) vw.xt[warp][lane] = is_candidate ? xt : -INFINITY, vw.xd[warp][lane] = is_candidate ? xd : -INFINITY;
    if (lane == DF_TOPK) vw.tok_xt[warp] = xt, vw.tok_xd[warp] = xd;
    if (lane == 0) vw.dlse[warp] = dmax + log_tri(dsum), vw.covered[warp] = covered;
  }
  __syncthreads();
  if (tid != 0) return;

  const ull seed = (ull)ld_i64(in.seed_ptr);
  const bool is_block = vi(in.use_block_verif) == 1;
  RowNuc* rows = vw.rows;
  float* cum = vw.cum;
  bool has_nonfinite = false;
  for (int i = 0; i < T; ++i) {
    rows[i] = load_record<RowNuc>(sc + HS_ROW + i * sizeof(RowNuc));
    has_nonfinite |= !(fabsf(rows[i].tlse) < INFINITY) || (i < K && (vw.dlse[i] != vw.dlse[i] || vw.tok_xd[i] != vw.tok_xd[i]));
  }
  if (has_nonfinite) atomicOr(reinterpret_cast<int*>(sc + HS_STATUS), ST_SAMPLER_NONFINITE);
  int ra = 0;
  if (is_block) {
    float log_p = 0.f;
    for (int i = 0; i < K; ++i) {
      const float log_ratio = (vw.tok_xt[i] - rows[i].tlse) - (vw.tok_xd[i] - vw.dlse[i]);
      log_p = log_ratio == log_ratio ? fminf(log_p + log_ratio, 0.f) : -INFINITY;  // (a NaN ratio rejects)
      cum[i] = log_p;
    }
    for (int i = 0; i < K; ++i) {
      const float u = tl_rand32(step_seed(seed, i), (ull)vll(in.positions[0][i]));
      const float prefix = exp_tri(cum[i]);
      float h = prefix;
      if (i + 1 < K) {
        // row i + 1's residual mass sum(max(p m_b - m_s, 0)): p on the nucleus mass off its candidates, then theirs
        const RowNuc& next = rows[i + 1];
        float mass = prefix * div_full(__ull2float_rn(next.S - min(next.S, vw.covered[i + 1])), __ull2float_rn(next.S));
        for (int c = 0; c < DF_TOPK; ++c) {
          const float m_b = exp_tri(vw.xt[i + 1][c] - next.tlse), m_s = exp_tri(vw.xd[i + 1][c] - vw.dlse[i + 1]);
          mass += fmaxf(prefix * m_b - m_s, 0.f);
        }
        const float denom = mass + 1.0f - prefix;
        h = denom > 0.f ? div_full(mass, denom) : (mass == mass ? 1.0f : 0.f);
      }
      if (u <= h) ra = i + 1;
    }
  } else {
    for (; ra < K; ++ra) {
      const float u = tl_rand32(seed, (ull)vll(in.positions[0][ra]));
      if (!((vw.tok_xt[ra] - rows[ra].tlse) > log_tri(u) + (vw.tok_xd[ra] - vw.dlse[ra]))) break;
    }
  }
  Verdict out{ra, ra == K, is_block, 0, rows[ra].tlse, 0.f, 0.f, temp, (long long)seed, vll(in.positions[0][ra]), {0ull, 0ull}};
  if (ra < K) out.dlse = vw.dlse[ra], out.lptau = (is_block && ra > 0) ? cum[ra - 1] : 0.f;
  *verdict = out;
}

// PH_SS_VERIFY arg 1 (every CTA): its share of the resampled row: vLLM's residual logits plus the Gumbel noise of
// the row's position, the share's argmax key
__device__ __noinline__ void ss_resample(const StepArgs& a, uint8_t* sm) {
  const StepIn& in = *a.in;
  if (!(vi(in.flags) & 2) || vf(in.temperature) == 0.0f) return;

  uint8_t* sc = scratch(a);
  const Verdict v = load_record<Verdict>(sc + HS_VERDICT);
  const RowNuc nuc = load_record<RowNuc>(sc + HS_ROW + v.ra * sizeof(RowNuc));
  const ull thr = rank_key(nuc.thr_key, nuc.thr_idx);
  ull* red = reinterpret_cast<ull*>(sm);
  int32_t* cand = reinterpret_cast<int32_t*>(sm + 256);
  if (threadIdx.x < DF_TOPK) cand[threadIdx.x] = v.direct ? -1 : (int32_t)ld_i64(in.cached_cand_req + v.ra * DF_TOPK + threadIdx.x);
  __syncthreads();

  const float* draft = in.draft_logits_req + (size_t)v.ra * VOCAB;
  float best = -INFINITY;
  uint32_t best_idx = 0xFFFFFFFFu;
  const int v0 = NVEC * (int)blockIdx.x / (int)gridDim.x, v1 = NVEC * ((int)blockIdx.x + 1) / (int)gridDim.x;
  sweep<true>(a.act.logits + (size_t)v.ra * VOCAB, v0, v1, [&](uint32_t bits, uint32_t idx) {
    const uint32_t order = ord16(bits, 0xFFFFu);
    float logit = -INFINITY;
    if (rank_key(order, idx) >= thr) {
      const float x = xof(ord_value(order), v.temp);
      logit = x;
      if (!v.direct) {
        float tlp = x - v.tlse;
        if (v.block) tlp += v.lptau;
        logit = tlp;
        bool is_candidate = false;
#pragma unroll
        for (int c = 0; c < DF_TOPK; ++c) is_candidate |= cand[c] == (int32_t)idx;
        if (is_candidate) {
          const float ratio = exp_tri((div_full(__ldcg(draft + idx), v.temp) - v.dlse) - tlp);
          logit = ratio < 1.0f ? tlp + log1p_tri(-ratio) : -INFINITY;
        }
      }
      if (logit > -INFINITY) logit += gumbel32((ull)v.seed, (ull)v.pos, idx);
    }
    if (logit > best || (logit == best && idx < best_idx) || best_idx == 0xFFFFFFFFu) best = logit, best_idx = idx;
  });
  ull key = best_idx == 0xFFFFFFFFu ? 0ull : rank_key(ord32(best), best_idx);
  key = block_reduce_u64(key, red, true);
  if (threadIdx.x == 0) reinterpret_cast<ull*>(sc + HS_AMAX)[blockIdx.x] = key;
}

// the bytes from a draft cache row's k to its v
__device__ __forceinline__ int value_offset(const DraftLayerW& L) { return DF_HD * (L.cache_is_fp8 ? 1 : 2); }
// the draft's accumulators zeroed, the caches' layout and the aux hidden states checked
__device__ __forceinline__ void df_prepare(const StepArgs& a) {
  uint8_t* sc = scratch(a);
  q4_gemv::zero_f32(reinterpret_cast<float*>(sc + HD_FC32), QB * DF_HID);
  q4_gemv::zero_f32(reinterpret_cast<float*>(sc + HD_DN32), 2 * QB * DF_HID);
  if (blockIdx.x == 0 && threadIdx.x < DF_NL) {
    const DraftLayerW& L = a.draft.layers[threadIdx.x];
    if (L.cache_stride_head < 2 * value_offset(L)) atomicOr(reinterpret_cast<int*>(sc + HS_STATUS), ST_DRAFT_CACHE_LAYOUT);
  }
  // (the aux states' vectors a thread each over all CTAs: one CTA's threads would read them 20 in a row)
  constexpr int ROW_VECS = HID / 8, AUX_VECS = DF_NL * TMAX * ROW_VECS;
  const uint4* aux = reinterpret_cast<const uint4*>(a.act.aux);
  const int row_end = vi(a.in->T) * ROW_VECS;
  bool has_nonfinite = false;
  for (int v = blockIdx.x * NTHREADS + threadIdx.x; v < AUX_VECS; v += gridDim.x * NTHREADS) {
    if (v % (TMAX * ROW_VECS) < row_end) has_nonfinite |= has_nonfinite8(__ldcg(aux + v));
  }
  if (has_nonfinite) atomicOr(reinterpret_cast<int*>(sc + HS_STATUS), ST_DRAFT_NONFINITE);
}

// PH_SS_VERIFY arg 2: CTA 0: the resampled token and the ring's outputs; every CTA: the draft's preparation
__device__ __noinline__ void ss_finish(const StepArgs& a, uint8_t* sm) {
  const StepIn& in = *a.in;
  const int flags = vi(in.flags);
  if (blockIdx.x == 0 && (flags & 2) && vf(in.temperature) != 0.0f) {
    uint8_t* sc = scratch(a);
    const Verdict v = load_record<Verdict>(sc + HS_VERDICT);
    const ull* amax = reinterpret_cast<const ull*>(sc + HS_AMAX);
    ull key = 0ull;
    for (int i = threadIdx.x; i < (int)gridDim.x; i += NTHREADS) {
      const ull q = __ldcg(amax + i);
      key = q > key ? q : key;
    }
    key = block_reduce_u64(key, reinterpret_cast<ull*>(sm), true);
    const int tid = threadIdx.x, T = vi(in.T), slot = vi(in.ring_slot);
    if (tid < TMAX) {
      const long long tok = tid < v.ra ? vi(in.ids[min(tid + 1, TMAX - 1)]) : (tid == v.ra ? (long long)key_idx(key) : 0);
      a.book.ring_sampled[slot * TMAX + tid] = tok;
    }
    if (tid == 0) a.book.ring_num_sampled[slot] = v.ra + 1, a.book.ring_num_rejected[slot] = T - (v.ra + 1);
  }
  if (flags & 4) df_prepare(a);
}

__device__ __noinline__ void sampler_run(int id, const StepArgs& a, int arg, uint8_t* sm) {
  if (id == PH_SS_SCAN) {
    if (arg == 0) ss_chunk_scan(a, sm);
    else ss_row_stage(a, sm);
    return;
  }
  if (arg == 0) ss_verdict(a, sm);
  else if (arg == 1) ss_resample(a, sm);
  else ss_finish(a, sm);
}

// ------------------------------------------------------------------------------------------------ the draft
// the verify step the proposal follows: its committed rows, the last committed position, the anchor token
struct DraftState {
  int n_valid;
  long long last_pos, bonus;
};
__device__ __forceinline__ DraftState draft_state(const StepArgs& a) {
  const StepIn& in = *a.in;
  const int slot = vi(in.ring_slot), T = vi(in.T);
  const int ns = __ldcg(a.book.ring_num_sampled + slot), nr = __ldcg(a.book.ring_num_rejected + slot);
  DraftState s;
  s.n_valid = min(max(T - nr, 1), T);
  s.last_pos = vll(in.positions[0][s.n_valid - 1]);
  s.bonus = min(max(ld_i64(a.book.ring_sampled + slot * TMAX + max(ns - 1, 0)), 0ll), (long long)VOCAB - 1);
  return s;
}
// a (position, KV head)'s row of a layer's paged cache, vLLM's [blocks][heads][tokens][k 128 | v 128]: its k;
// resident: not vLLM's null block 0, which is never written; an FP8 cache holds e4m3 at scale 1
__device__ __forceinline__ uint8_t* cache_row_in(const DraftLayerW& L, int32_t block, int block_size, int pos, int h) {
  return L.cache_base + (long long)block * L.cache_stride_blk + (long long)(pos % block_size) * L.cache_stride_tok + h * L.cache_stride_head;
}
__device__ __forceinline__ uint8_t* cache_row(const StepArgs& a, const DraftLayerW& L, long long pos, int h, bool& resident) {
  const int32_t* table = a.in->block_tables[a.draft.kv_group];
  const int block_size = a.draft.block_size, p = (int)pos;
  const int32_t block = __ldcg(table + p / block_size);
  resident = block != 0;
  return cache_row_in(L, block, block_size, p, h);
}
// k | v of 4 values per lane into a cache row (bf16, or e4m3 of the FP8 cache)
__device__ __forceinline__ void cache_store4(const DraftLayerW& L, uint8_t* row, bool is_value, int lane, const float (&v)[4]) {
  if (L.cache_is_fp8) {
    const uint32_t codes = e4m3_encode(v[0]) | e4m3_encode(v[1]) << 8 | e4m3_encode(v[2]) << 16 | e4m3_encode(v[3]) << 24;
    reinterpret_cast<uint32_t*>(row + (is_value ? value_offset(L) : 0))[lane] = codes;
  } else {
    reinterpret_cast<uint2*>(row + (is_value ? value_offset(L) : 0))[lane] = pack4(v);
  }
}
__device__ __forceinline__ void fp8_round4(float (&v)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = e4m3_decode(e4m3_encode(v[i]));
}

// a head row (4 dims per lane: 4 lane ..): RMSNorm with weight w, then the neox rotation at cos_sin row cs
__device__ __forceinline__ void norm_rope(float (&x)[4], const bf16* w, const bf16* cs, int lane) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss += x[i] * x[i];
  ss = warp_sum(ss);
  const float rstd = rsqrtf(ss / (float)DF_HD + EPS);
  float wv[4], c[4], s[4];
  unpack4(__ldg(reinterpret_cast<const uint2*>(w + 4 * lane)), wv);
  unpack4(__ldg(reinterpret_cast<const uint2*>(cs + ((4 * lane) & 63))), c);
  unpack4(__ldg(reinterpret_cast<const uint2*>(cs + 64 + ((4 * lane) & 63))), s);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    // (vLLM's kernels round once per operation: the norm's x rstd w, then the rotation's sum of two products)
    const float y = bfr(x[i] * rstd * wv[i]);
    const float partner = __shfl_xor_sync(0xffffffffu, y, 16);
    x[i] = lane < 16 ? bfr(y * c[i] - partner * s[i]) : bfr(y * c[i] + partner * s[i]);
  }
}

// vLLM's SiluAndMul of a gate and an up sum, as it computes it of bf16 rows: every operation rounded once
__device__ __forceinline__ float silu_mul(float gate, float up) {
  const float gb = bfr(gate);
  // (a full-range division: the IEEE one's slow path is a call, across which the caller's values stay held)
  return bfr(div_full(gb, 1.0f + expf(-gb))) * bfr(up);
}

// a GEMV operand x [8][K] bf16 of the draft: rows of a bf16 buffer, the 5 aux states side by side, the activation
// rows, or the grouped convolution's prepare of the normed rows
enum DraftXKind : int { X_PLAIN = 0, X_AUX, X_ACT, X_CONV };
struct DraftX {
  int kind;
  const bf16* x;      // X_PLAIN: [8][2048]; X_AUX: aux [5][8][2048]; X_ACT: [8][6144]; X_CONV: the normed rows [8][2048]
  const float* f;     // X_CONV: the kernel coefficients [8][512]
  const bf16* base;   // X_CONV: base_kernel [2 sides][2 taps][2048]
  // the 8 values from column k of row t where the operand is rows of a buffer
  __device__ __forceinline__ const uint4* row_vector(int t, int k) const {
    if (kind == X_AUX) return reinterpret_cast<const uint4*>(x + ((size_t)(k / DF_HID) * TMAX + t) * DF_HID + k % DF_HID);
    return reinterpret_cast<const uint4*>(x + (size_t)t * (kind == X_ACT ? DF_INTER : DF_HID) + k);
  }
  __device__ __forceinline__ void fill(bf16* dst, int ld, int T, int k0, int kw, int tid) const {
    const int per_row = kw / 8, count = QB * per_row;
    if (kind <= X_ACT) {
      // (a thread's vectors four at a time: the loads are in flight together, their latency is paid once)
      for (int i = tid; i < count; i += 4 * NTHREADS) {
        uint4 v[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int at = i + b * NTHREADS, t = at / per_row;
          v[b] = make_uint4(0u, 0u, 0u, 0u);
          if (at < count && t < T) v[b] = __ldcg(row_vector(t, k0 + (at - t * per_row) * 8));
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int at = i + b * NTHREADS, t = at / per_row;
          if (at < count) *reinterpret_cast<uint4*>(dst + (size_t)t * ld + (at - t * per_row) * 8) = v[b];
        }
      }
      return;
    }
    for (int i = tid; i < count; i += NTHREADS) {
      const int t = i / per_row, c = i - t * per_row, k = k0 + c * 8;
      uint4 out = make_uint4(0u, 0u, 0u, 0u);
      if (t < T && kind == X_CONV) {
        float xt[8], xp[8], b0[8], b1[8], o[8];
        unpack8(__ldcg(reinterpret_cast<const uint4*>(x + (size_t)t * DF_HID + k)), xt);
        unpack8(t > 0 ? __ldcg(reinterpret_cast<const uint4*>(x + (size_t)(t - 1) * DF_HID + k)) : make_uint4(0u, 0u, 0u, 0u), xp);
        unpack8(__ldg(reinterpret_cast<const uint4*>(base + k)), b0);
        unpack8(__ldg(reinterpret_cast<const uint4*>(base + DF_HID + k)), b1);
        const float d0 = bfr(__ldcg(f + (size_t)t * DF_KP_ROWS + (k >> 4)));
        const float d1 = bfr(__ldcg(f + (size_t)t * DF_KP_ROWS + DF_NGRP + (k >> 4)));
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = t > 0 ? fmaf(b1[e] + d1, xp[e], (b0[e] + d0) * xt[e]) : (b0[e] + d0) * xt[e];
        out = pack8(o);
      }
      *reinterpret_cast<uint4*>(dst + (size_t)t * ld + c * 8) = out;
    }
  }
};

// PH_DF_GATE_UP's sums: the gate | up sums as they are, and each row's activation once its up sum follows its gate
// sum in the same thread (the stream takes a tile of gate rows, then the tile of their up rows). The activation is
// computed here once: PH_DF_DOWN's CTAs read its bf16 rows, each computing none of it.
struct GateUpSink {
  static constexpr bool PAIRED = true, CUSTOM = true;
  float* sums;  // [8][12288]
  bf16* act;    // [8][6144]
  __device__ __forceinline__ void before_fill() const {}
  // a row's activation of its gate sum and the up sum that follows it
  __device__ __forceinline__ bf16 activation(float gate, float up) const { return f2b(silu_mul(gate, up)); }
#if Q4_DRAFT_NVFP4
  // rows row and row + 8 of tokens token and token + 1 (a block's 8 rows: every token is one)
  __device__ __forceinline__ void emit(int row, int token, const float (&v)[4], float (&held)[4]) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = row + 8 * (i >> 1), t = token + (i & 1);
      if (sums) sums[(size_t)t * 2 * DF_INTER + r] = v[i];
      if (r < DF_INTER) held[i] = v[i];
      else act[(size_t)t * DF_INTER + r - DF_INTER] = activation(held[i], v[i]);
    }
  }
#else
  // rows row and row + 1 of a token
  __device__ __forceinline__ void emit(int token, int row, float v0, float v1, float2& held) const {
    if (sums) *reinterpret_cast<float2*>(sums + (size_t)token * 2 * DF_INTER + row) = make_float2(v0, v1);
    if (row < DF_INTER) {
      held = make_float2(v0, v1);
      return;
    }
    bf16* rows = act + (size_t)token * DF_INTER + row - DF_INTER;
    rows[0] = activation(held.x, v0), rows[1] = activation(held.y, v1);
  }
#endif
};
static_assert(DF_INTER % 32 == 0 && (2 * DF_INTER) % 64 == 0, "whole row tiles of each half, in pairs");

// The draft's streaming GEMVs y [T][N] fp32 = x W^T, each alone in its function and as few functions as the weights
// allow: a streaming GEMV takes the registers of one.
#if !Q4_DRAFT_NVFP4
// a BF16 weight of K 2048
__device__ __noinline__ void gemv_bf16(const bf16* W, int N, int T, int kind, const bf16* x, const float* f,
                                       const bf16* base, float* y, uint8_t* smem
#if Q4_ARCH_SM103
                                       , uint32_t wait_dag = DAG_COUNT
#endif
                                       ) {
#if Q4_ARCH_SM103
  q4_gemv::run_bf16_k2048<DF_HID, false>(W, N, T, DraftX{kind, x, f, base}, nullptr, y, N, smem, nullptr,
                                         q4_gemv::RowSums{}, wait_dag);
#else
  q4_gemv::run_bf16_k2048<DF_HID, false>(W, N, T, DraftX{kind, x, f, base}, nullptr, y, N, smem);
#endif
}
#endif
// Stream the BF16 kernel and selector projections through the same tile pipeline on every build.
__device__ __noinline__ void gemv_small(const bf16* W, int N, int T, const bf16* x, float* y, uint8_t* smem
#if Q4_ARCH_SM103
                                        , uint32_t wait_dag = DAG_COUNT
#endif
                                        ) {
#if Q4_ARCH_SM103
  // Zero-SMEM direct __ldcg fast path for plain [T][2048] x (DF_KP_A/M, DF_CTXKV, DF_O, DF_HSEL):
  // skips 32 KB SMEM staging AND parks cold HBM weights (s0, s1) BEFORE waiting on wait_dag!
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = static_cast<int>(blockIdx.x) * N / static_cast<int>(gridDim.x);
  const int r1 = (static_cast<int>(blockIdx.x) + 1) * N / static_cast<int>(gridDim.x);
  if (r0 >= r1) {
    if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
    return;
  }
  const int off0 = warp * 128 + 16 * t, off1 = off0 + 64;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  float(*red)[NWARP][4][32] = reinterpret_cast<float(*)[NWARP][4][32]>(smem);
  u64x4 s0 = (r0 + g < r1) ? ldg256_ef(W + static_cast<size_t>(r0 + g) * DF_HID + off0) : zero;
  u64x4 s1 = (r0 + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(r0 + g + 8) * DF_HID + off0) : zero;
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
  const bf16* xrow = x + static_cast<size_t>(g < T ? g : 0) * DF_HID;
  const uint4 x00 = g < T ? __ldcg(reinterpret_cast<const uint4*>(xrow + off0)) : zero4;
  const uint4 x01 = g < T ? __ldcg(reinterpret_cast<const uint4*>(xrow + off0 + 8)) : zero4;
  const uint4 x10 = g < T ? __ldcg(reinterpret_cast<const uint4*>(xrow + off1)) : zero4;
  const uint4 x11 = g < T ? __ldcg(reinterpret_cast<const uint4*>(xrow + off1 + 8)) : zero4;
  int local = 0;
  for (int row = r0; row < r1; row += 16, ++local) {
    const u64x4 m0 = (row + g < r1) ? ldg256_ef(W + static_cast<size_t>(row + g) * DF_HID + off1) : zero;
    const u64x4 m1 = (row + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(row + g + 8) * DF_HID + off1) : zero;
    float c0[4] = {}, c1[4] = {};
    mma_bf16_k64(c0, c1, s0, s1, x00, x01);
    if (row + 16 < r1) {
      s0 = (row + 16 + g < r1) ? ldg256_ef(W + static_cast<size_t>(row + 16 + g) * DF_HID + off0) : zero;
      s1 = (row + 16 + g + 8 < r1) ? ldg256_ef(W + static_cast<size_t>(row + 16 + g + 8) * DF_HID + off0) : zero;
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
        y[static_cast<size_t>(tok) * N + row + row_off] = sum;
      }
    }
  }
  __syncthreads();
#elif Q4_DRAFT_NVFP4
  q4_gemv::run_bf16_k2048<DF_HID, false>(W, N, T, q4_gemv::PlainBf16X{x, DF_HID}, nullptr, y, N, smem);
#else
  gemv_bf16(W, N, T, X_PLAIN, x, nullptr, nullptr, y, smem);
#endif
}
// the candidates' keys: (logit order, lower index first); descending bitonic sort of a key per lane, and the merge of
// two sorted lists of 16 (lanes 0..15, 16..31) into the top 16 (lanes 0..15)
__device__ __forceinline__ ull shfl64(ull v, int o) { return __shfl_xor_sync(0xffffffffu, v, o); }
__device__ __forceinline__ ull sort_desc(ull c, int lane) {
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const ull p = shfl64(c, j);
      c = (((lane & j) == 0) == ((lane & k) == 0)) ? (c > p ? c : p) : (c > p ? p : c);
    }
  }
  return c;
}
__device__ __forceinline__ ull merge16(ull c, int lane) {
  const ull reversed = __shfl_sync(0xffffffffu, c, 31 - lane);
  ull x = c > reversed ? c : reversed;
#pragma unroll
  for (int j = 8; j > 0; j >>= 1) {
    const ull p = shfl64(x, j);
    x = (lane & j) == 0 ? (x > p ? x : p) : (x > p ? p : x);
  }
  return x;
}

constexpr int TK_SLICES = 32;  // slices per row at most (the walk merges a row's lists a lane each)
__device__ __forceinline__ int df_slices() { return max(1, min((int)gridDim.x / DF_NSTEP, TK_SLICES)); }

// Each CTA keeps a sorted list per token while its head logits are still in shared memory.
struct DraftHeadSink : q4_gemv::CollectLogits {
  static constexpr bool PAIRED = false, CUSTOM = true;
  static constexpr int COLS = 64;
  struct Work {
    bf16 logits[DF_NSTEP][COLS];
    ull best[DF_NSTEP][DF_TOPK];
  };
  static constexpr uint32_t BYTES = sizeof(Work);
  Work* work;
  bf16* logits;
  ull* keys;

  __device__ __forceinline__ void before_fill() const {
    if (threadIdx.x < DF_NSTEP * DF_TOPK) (&work->best[0][0])[threadIdx.x] = 0;
  }
  __device__ __forceinline__ void put(int token, int row, float value) const {
    const bf16 logit = f2b(value);
    logits[(size_t)token * VOCAB + row] = logit;
    work->logits[token][row % COLS] = logit;
  }
  __device__ __forceinline__ void emit(int token, int row, float a, float b, float2&) const {
    put(token, row, a);
    put(token, row + 1, b);
  }
  __device__ __forceinline__ void emit(int row, int token, const float (&v)[4], float (&)[4]) const {
    if (token < DF_NSTEP) {
      put(token, row, v[0]);
      put(token, row + 8, v[2]);
    }
    if (token + 1 < DF_NSTEP) {
      put(token + 1, row, v[1]);
      put(token + 1, row + 8, v[3]);
    }
  }
  __device__ __forceinline__ void finish_tile(int row, int rows, bool last) const {
    const int end = row + rows;
    if (end % COLS != 0 && !last) return;
    __syncthreads();
    const int token = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (token < DF_NSTEP) {
      const int first = (blockIdx.x * (VOCAB / rows) / gridDim.x) * rows;
      const int batch = row / COLS * COLS;
      const int begin = max(first, batch);
      ull best = lane < DF_TOPK ? work->best[token][lane] : 0;
#pragma unroll
      for (int col = 0; col < COLS; col += 32) {
        const int k = batch + col + lane;
        const ull key = k >= begin && k < end
            ? rank_key(ord16(__bfloat16_as_ushort(work->logits[token][col + lane]), 1u), k) : 0;
        if (__any_sync(0xffffffffu, key > __shfl_sync(0xffffffffu, best, DF_TOPK - 1))) {
          const ull ordered = sort_desc(key, lane);
          const ull top = __shfl_sync(0xffffffffu, ordered, lane % DF_TOPK);
          best = merge16(lane < DF_TOPK ? best : top, lane);
        }
      }
      if (last && lane < DF_TOPK) keys[((size_t)token * MAX_CTAS + blockIdx.x) * DF_TOPK + lane] = best;
      if (last) best = 0;
      if (lane < DF_TOPK) work->best[token][lane] = best;
    }
    __syncthreads();
  }
};

#if Q4_ARCH_SM103
#include "draft_fp8_sm103.cuh"
#endif

// the drafted rows' logits [DF_NSTEP][VOCAB] bf16: the head's NVFP4 draft copy, SM103 FP8/INT8 copy, or BF16 head
#if Q4_DRAFT_NVFP4
__device__ __noinline__ void gemv_draft_head_nvfp4(const Nvfp4Mat& W, const bf16* x, bf16* logits, uint8_t* smem) {
  q4_gemv::run_nvfp4_gemv<DF_HID, true>(W, VOCAB, DF_NSTEP, q4_gemv::PlainBf16X{x, DF_HID}, logits, nullptr, VOCAB, smem);
}
#endif
__device__ __forceinline__ void gemv_draft_head(const Nvfp4Mat& W, const bf16* x, bf16* logits, uint8_t* smem) {
#if Q4_DRAFT_NVFP4
  if (W.codes != nullptr) {
    gemv_draft_head_nvfp4(W, x, logits, smem);
    return;
  }
#endif
  gemv_head(W.bf16_w, DF_NSTEP, x, logits, smem, nullptr);
}
__device__ __noinline__ void df_head_keys(const StepArgs& a, uint8_t* sm) {
  uint8_t* sc = scratch(a);
  auto* work = reinterpret_cast<DraftHeadSink::Work*>(sm + PHASE_SMEM_BYTES - DraftHeadSink::BYTES);
  const DraftHeadSink sink{{}, work, reinterpret_cast<bf16*>(sc + HD_DLOGITS), reinterpret_cast<ull*>(sc + HD_PARTO)};
  const q4_gemv::PlainBf16X x{reinterpret_cast<const bf16*>(sc + HD_HFIN) + HID, HID};
  const Nvfp4Mat& W = a.draft.draft_lm_head;
#if Q4_DRAFT_NVFP4
  if (W.codes) {
    q4_gemv::run_nvfp4_gemv<HID, true>(W, VOCAB, DF_NSTEP, x, nullptr, nullptr, VOCAB, sm, sink);
    return;
  }
#endif
  q4_gemv::run_bf16_k2048<HID, true>(W.bf16_w, VOCAB, DF_NSTEP, x, nullptr, nullptr, VOCAB, sm, nullptr, sink);
}

// a draft projection: NVFP4 through mma_nvf4, or its BF16 source in a BF16 draft (K above 2048: K_PARTS slices
// added into a zeroed y)
#if Q4_DRAFT_NVFP4
template <int K>
__device__ __noinline__ void gemv_nvfp4(const Nvfp4Mat& W, int N, int T, int kind, const bf16* x, const float* f,
                                        const bf16* base, float* y, uint8_t* smem
#if Q4_ARCH_SM103
                                        , uint32_t wait_dag = DAG_COUNT
#endif
                                        ) {
#if Q4_ARCH_SM103
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
#endif
  q4_gemv::run_nvfp4_gemv<K, false>(W, N, T, DraftX{kind, x, f, base}, nullptr, y, N, smem);
}
#else
template <int K, int K_PARTS>
__device__ __noinline__ void gemv_splitk(const bf16* W, int N, int T, int kind, const bf16* x, const float* f,
                                         const bf16* base, float* y, uint8_t* smem
#if Q4_ARCH_SM103
                                         , uint32_t wait_dag = DAG_COUNT
#endif
                                         ) {
#if defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1200 && !Q4_DRAFT_NVFP4
  static_assert(K / K_PARTS == DF_HID && (K == DF_FCK || K == DF_INTER));
  // The auxiliary input stores all tokens of one slice together. Post-SiLU rows hold all slices of a token.
  constexpr int slice_stride = K == DF_FCK ? TMAX * DF_HID : DF_HID;
  constexpr int row_stride = K == DF_FCK ? DF_HID : DF_INTER;
  static_assert(slice_stride * sizeof(bf16) % alignof(uint4) == 0 && row_stride * sizeof(bf16) % alignof(uint4) == 0);
  q4_gemv::run_bf16_splitk<K, K_PARTS>(W, N, T, q4_gemv::SplitRows{x, slice_stride, row_stride}, y, N, smem);
#elif Q4_ARCH_SM103
  q4_gemv::run_bf16_splitk<K, K_PARTS>(W, N, T, DraftX{kind, x, f, base}, y, N, smem, q4_gemv::RowSums{}, wait_dag);
#else
  q4_gemv::run_bf16_splitk<K, K_PARTS>(W, N, T, DraftX{kind, x, f, base}, y, N, smem);
#endif
}
#endif
template <int K, int K_PARTS>
__device__ __forceinline__ void gemv_proj(const Nvfp4Mat& W, int N, int T, int kind, const bf16* x, const float* f,
                                          const bf16* base, float* y, uint8_t* smem
#if Q4_ARCH_SM103
                                          , uint32_t wait_dag = DAG_COUNT
#endif
                                          ) {
#if Q4_DRAFT_NVFP4
#if Q4_ARCH_SM103
  gemv_nvfp4<K>(W, N, T, kind, x, f, base, y, smem, wait_dag);
#else
  gemv_nvfp4<K>(W, N, T, kind, x, f, base, y, smem);
#endif
#elif Q4_ARCH_SM103
  if (W.codes != nullptr) {
    if constexpr (K_PARTS == 1) {
      if (kind == X_CONV) gemv_fp8_k2048_conv(W, N, T, x, f, base, y, smem, wait_dag);
      else gemv_fp8_k2048_plain(W, N, T, x, y, smem, wait_dag);
    } else if constexpr (K == DF_FCK) {
      gemv_fp8_fc(W, N, T, x, y, smem, wait_dag);
    } else {
      gemv_fp8_down(W, N, T, x, y, smem, wait_dag);
    }
    return;
  }
  if constexpr (K_PARTS == 1) gemv_bf16(W.bf16_w, N, T, kind, x, f, base, y, smem, wait_dag);
  else gemv_splitk<K, K_PARTS>(W.bf16_w, N, T, kind, x, f, base, y, smem, wait_dag);
#else
  if constexpr (K_PARTS == 1) gemv_bf16(W.bf16_w, N, T, kind, x, f, base, y, smem);
  else gemv_splitk<K, K_PARTS>(W.bf16_w, N, T, kind, x, f, base, y, smem);
#endif
}
// PH_DF_GATE_UP: the MLP's gate | up projection of the convolved rows, its sums and the activation rows
__device__ __noinline__ void gemv_gate_up_fallback(const Nvfp4Mat& W, const bf16* x, const float* f, const bf16* base,
                                                   float* sums, bf16* act, uint8_t* smem
#if Q4_ARCH_SM103
                                                   , uint32_t wait_dag = DAG_COUNT
#endif
                                                   ) {
  const DraftX operand{X_CONV, x, f, base};
  const GateUpSink sink{sums, act};
#if Q4_DRAFT_NVFP4
#if Q4_ARCH_SM103
  if (wait_dag != DAG_COUNT) q4_dag_wait(wait_dag);
#endif
  q4_gemv::run_nvfp4_gemv<DF_HID, false>(W, 2 * DF_INTER, QB, operand, nullptr, nullptr, 0, smem, sink);
#elif Q4_ARCH_SM103
  q4_gemv::run_bf16_k2048<DF_HID, false>(W.bf16_w, 2 * DF_INTER, QB, operand, nullptr, nullptr, 0, smem, nullptr,
                                         sink, wait_dag);
#else
  q4_gemv::run_bf16_k2048<DF_HID, false>(W.bf16_w, 2 * DF_INTER, QB, operand, nullptr, nullptr, 0, smem, nullptr,
                                         sink);
#endif
}
__device__ __forceinline__ void gemv_gate_up(const Nvfp4Mat& W, const bf16* x, const float* f, const bf16* base,
                                             float* sums, bf16* act, uint8_t* smem
#if Q4_ARCH_SM103
                                             , uint32_t wait_dag = DAG_COUNT
#endif
                                             ) {
#if Q4_ARCH_SM103 && !Q4_DRAFT_NVFP4
  if (W.codes != nullptr) {
    gemv_fp8_gate_up(W, x, f, base, sums, act, smem, wait_dag);
    return;
  }
#endif
#if Q4_ARCH_SM103
  gemv_gate_up_fallback(W, x, f, base, sums, act, smem, wait_dag);
#else
  gemv_gate_up_fallback(W, x, f, base, sums, act, smem);
#endif
}

// the 4 values c0 .. c0 + 3 of row t a row operation reads (bf16 values)
struct RowSrc {
  int kind;           // 0: bf16 of fp32 sums y; 1: the embedding of [bonus, mask x 7]; 2: the finish convolution of y
  const float* y;     // [8][2048]
  const float* coef;  // [8][512]
  const bf16* base;   // [2][2][2048]
  const bf16* embed;
  long long bonus;
  __device__ __forceinline__ void get(int t, int c0, float (&v)[4]) const {
    if (kind == 1) {
      unpack4(__ldg(reinterpret_cast<const uint2*>(embed + (size_t)(t == 0 ? bonus : DF_MASK_TOKEN) * DF_HID + c0)), v);
      return;
    }
    const float4 yt = __ldcg(reinterpret_cast<const float4*>(y + (size_t)t * DF_HID + c0));
    v[0] = bfr(yt.x), v[1] = bfr(yt.y), v[2] = bfr(yt.z), v[3] = bfr(yt.w);
    if (kind == 0) return;
    float b0[4], b1[4];
    unpack4(__ldg(reinterpret_cast<const uint2*>(base + 2 * DF_HID + c0)), b0);
    unpack4(__ldg(reinterpret_cast<const uint2*>(base + 3 * DF_HID + c0)), b1);
    const float d0 = bfr(__ldcg(coef + (size_t)t * DF_KP_ROWS + 2 * DF_NGRP + (c0 >> 4)));
    const float d1 = bfr(__ldcg(coef + (size_t)t * DF_KP_ROWS + 3 * DF_NGRP + (c0 >> 4)));
    const float4 yp = t > 0 ? __ldcg(reinterpret_cast<const float4*>(y + (size_t)(t - 1) * DF_HID + c0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float xp[4] = {bfr(yp.x), bfr(yp.y), bfr(yp.z), bfr(yp.w)};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bfr(t > 0 ? fmaf(b1[i] + d1, xp[i], (b0[i] + d0) * v[i]) : (b0[i] + d0) * v[i]);
  }
};
// Rows t = CTA, CTA + grid, .. below nrows: z = bf16(src + res) (res read when has_residual), res = z, and
// out = bf16(z rstd w): vLLM's RMSNorm rounds once
__device__ __forceinline__ void row_norm(const RowSrc& src, int nrows, bf16* res, bool has_residual, const bf16* w, bf16* out, float* red) {
  const int c0 = threadIdx.x * 4;
  for (int t = blockIdx.x; t < nrows; t += gridDim.x) {
    float z[4], wv[4], o[4];
    src.get(t, c0, z);
    if (has_residual) {
      float r[4];
      unpack4(__ldcg(reinterpret_cast<const uint2*>(res + (size_t)t * DF_HID + c0)), r);
#pragma unroll
      for (int i = 0; i < 4; ++i) z[i] = bfr(z[i] + r[i]);
    }
    const float total = block_sum(z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3], red);
    const float rstd = rsqrtf(total / (float)DF_HID + EPS);
    unpack4(__ldg(reinterpret_cast<const uint2*>(w + c0)), wv);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = z[i] * rstd * wv[i];
    *reinterpret_cast<uint2*>(out + (size_t)t * DF_HID + c0) = pack4(o);
    if (res != nullptr) *reinterpret_cast<uint2*>(res + (size_t)t * DF_HID + c0) = pack4(z);
  }
}

// PH_DF_CTXPOST: warp job (layer, row, KV head): the committed row's k (k_norm, rotation at its position) and v from
// the context projection into the layer's cache
__device__ __noinline__ void df_ctxpost(const StepArgs& a
#if Q4_ARCH_SM103
                                        , bool wait_dag = false
#endif
                                        ) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if Q4_ARCH_SM103
  if (static_cast<int>(blockIdx.x) * NWARP >= DF_NL * QB * DF_NKVH) return;
  if (wait_dag) q4_dag_wait(DAG_DF_GEMV);
#endif
  const DraftState st = draft_state(a);
  const float* kv = reinterpret_cast<const float*>(scratch(a) + HD_KV32);
  for (int job = blockIdx.x * NWARP + warp; job < DF_NL * QB * DF_NKVH; job += gridDim.x * NWARP) {
    const int l = job / (QB * DF_NKVH), c = (job / DF_NKVH) % QB, h = job % DF_NKVH;
    if (c >= st.n_valid) continue;
    const DraftLayerW& L = a.draft.layers[l];
    const long long pos = vll(a.in->positions[0][c]);
    const float* src = kv + (size_t)c * DF_NL * 512 + l * 512 + h * DF_HD + lane * 4;
    const float4 kq = __ldcg(reinterpret_cast<const float4*>(src)), vq = __ldcg(reinterpret_cast<const float4*>(src + DF_NKVH * DF_HD));
    float k[4] = {bfr(kq.x), bfr(kq.y), bfr(kq.z), bfr(kq.w)};
    const float v[4] = {bfr(vq.x), bfr(vq.y), bfr(vq.z), bfr(vq.w)};
    norm_rope(k, L.k_norm, a.draft.cos_sin + (size_t)pos * DF_HD, lane);
    bool is_resident;
    uint8_t* row = cache_row(a, L, pos, h, is_resident);
    if (!is_resident) {
      if (lane == 0) atomicOr(reinterpret_cast<int*>(scratch(a) + HS_STATUS), ST_DRAFT_CACHE_MISSING);
      continue;
    }
    cache_store4(L, row, false, lane, k);
    cache_store4(L, row, true, lane, v);
  }
}

// PH_DF_ATTEND arg 0: warp job (block token, slot): slots 0..15 the query heads (q_norm, rotation) into HD_QN, 16..17
// the keys (k_norm, rotation), 18..19 the values, into HD_BK and the cache at the token's position
__device__ __noinline__ void df_attend_prep(const StepArgs& a, int l
#if Q4_ARCH_SM103
                                            , bool wait_dag = false, bool sig_dag = false
#endif
                                            ) {
  constexpr int SLOTS = DF_NQH + 2 * DF_NKVH;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if Q4_ARCH_SM103
  if (static_cast<int>(blockIdx.x) * NWARP >= QB * SLOTS) return;
  if (wait_dag) q4_dag_wait(DAG_DF_QKV);
#endif
  const DraftLayerW& L = a.draft.layers[l];
  const DraftState st = draft_state(a);
  uint8_t* sc = scratch(a);
  const float* qkv = reinterpret_cast<const float*>(sc + HD_QKV32);
  for (int job = blockIdx.x * NWARP + warp; job < QB * SLOTS; job += gridDim.x * NWARP) {
    const int t = job / SLOTS, slot = job % SLOTS;
    const long long pos = st.last_pos + 1 + t;
    const float4 q = __ldcg(reinterpret_cast<const float4*>(qkv + (size_t)t * DF_QKV_ROWS + slot * DF_HD + lane * 4));
    float x[4] = {bfr(q.x), bfr(q.y), bfr(q.z), bfr(q.w)};
    if (slot < DF_NQH + DF_NKVH) norm_rope(x, slot < DF_NQH ? L.q_norm : L.k_norm, a.draft.cos_sin + (size_t)pos * DF_HD, lane);
    if (slot < DF_NQH) {
      bf16* dst = reinterpret_cast<bf16*>(sc + HD_QN) + ((size_t)(slot / DF_GQA) * 64 + (slot % DF_GQA) * QB + t) * DF_HD;
      reinterpret_cast<uint2*>(dst)[lane] = pack4(x);
      continue;
    }
    const int h = (slot - DF_NQH) % DF_NKVH;
    const bool is_value = slot >= DF_NQH + DF_NKVH;
    if (L.cache_is_fp8) fp8_round4(x);
    bf16* dst = reinterpret_cast<bf16*>(sc + HD_BK) + ((size_t)h * QB + t) * 2 * DF_HD + (is_value ? DF_HD : 0);
    reinterpret_cast<uint2*>(dst)[lane] = pack4(x);
    bool is_resident;
    uint8_t* row = cache_row(a, L, pos, h, is_resident);
    if (is_resident) cache_store4(L, row, is_value, lane, x);
  }
#if Q4_ARCH_SM103
  if (sig_dag) {
    __syncthreads();
    q4_dag_signal(DAG_DF_AT0);
  }
#endif
}

// PH_DF_ATTEND arg 1: item (KV head h, key split): the head's 64 query rows (row 8 g + t: query head 8 h + g, block
// token t) over the split's keys: the cache rows of positions [lo, last] then the block's 8 keys; token t (position
// last + 1 + t) sees the cache keys from position last + 1 + t - DF_WIN_LEFT and the block's keys t' <= t (causal).
constexpr int AT_TILE = 64;                                     // keys per tile: a running (max, sum) per row over them
constexpr uint32_t AT_Q = 0;                                    // bf16 [64][128]
constexpr uint32_t AT_K = AT_Q + 64 * DF_HD * 2;                // bf16 [64][128]
constexpr uint32_t AT_V = AT_K + AT_TILE * DF_HD * 2;           // bf16 [64][128]
constexpr int AT_V_STRIDE = DF_HD + 8;
constexpr uint32_t AT_S = AT_V + AT_TILE * AT_V_STRIDE * 2;           // f32 [64][64]
constexpr uint32_t AT_P = AT_S + 64 * AT_TILE * 4;              // bf16 [64][64]
constexpr uint32_t AT_ML = AT_P + 64 * AT_TILE * 2;             // f32 [3][64]: max, sum, the tile's rescale
constexpr uint32_t AT_BYTES = AT_ML + 3 * 64 * 4;
static_assert(AT_BYTES <= PHASE_BUDGET, "the attention's shared memory");
static_assert(AT_TILE * 32 == (AT_TILE / NWARP) * NTHREADS, "a thread holds a unit of each of a tile's keys 16 apart");

// The key splits of a KV head's attention: one per CTA of the head, which keeps the softmax maxima used to round the
// probabilities before the BF16 P x V product.
__device__ __forceinline__ int df_splits(const StepArgs&) { return max(1, (int)gridDim.x / DF_NKVH); }
__device__ __forceinline__ void df_attend_item(const StepArgs& a, int l, int item, uint8_t* sm) {
  const long long last = draft_state(a).last_pos;
  constexpr int QROWS = QB * DF_GQA;
  const int NS = df_splits(a);
  const DraftLayerW& L = a.draft.layers[l];
  const int h = item / NS, split = item % NS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tg = lane & 3;
  uint8_t* sc = scratch(a);
  const long long lo = max(0ll, last - (DF_WIN_LEFT - 1));
  const int nc = (int)(last - lo + 1), nk = nc + QB;
  const int k0 = nk * split / NS, k1 = nk * (split + 1) / NS;
  bf16* Qs = reinterpret_cast<bf16*>(sm + AT_Q);
  bf16* Ks = reinterpret_cast<bf16*>(sm + AT_K);
  bf16* Vs = reinterpret_cast<bf16*>(sm + AT_V);
  float* Ss = reinterpret_cast<float*>(sm + AT_S);
  bf16* Ps = reinterpret_cast<bf16*>(sm + AT_P);
  float* m_run = reinterpret_cast<float*>(sm + AT_ML);
  float* l_run = m_run + 64;
  float* rescale = m_run + 128;

  const uint4* q_src = reinterpret_cast<const uint4*>(sc + HD_QN + ((size_t)h * 64) * DF_HD * 2);
  for (int u = tid; u < QROWS * DF_HD / 8; u += NTHREADS) reinterpret_cast<uint4*>(Qs)[u] = __ldcg(q_src + u);
  if (tid < QROWS) m_run[tid] = -INFINITY, l_run[tid] = 0.f;
  float acc[QROWS / 16][4];
#pragma unroll
  for (int mt = 0; mt < QROWS / 16; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;
  __syncthreads();

  for (int ks = k0; ks < k1; ks += AT_TILE) {
    const int n = min(AT_TILE, k1 - ks), npad = (n + 15) & ~15;
    // the tile's keys: 8 values a unit (units 0..15 of a key its k, 16..31 its v); the padding keys zero. A thread
    // has one unit of 4 keys, 16 apart: their blocks of the table are in flight together, then their rows.
    {
      const int piece = tid & 31, key0 = tid >> 5;
      const int32_t* table = a.in->block_tables[a.draft.kv_group];
      const int block_size = a.draft.block_size;
#if Q4_ARCH_SM103 || (defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1200 && !Q4_DRAFT_NVFP4)
      int32_t block[AT_TILE / NWARP], within[AT_TILE / NWARP];
      const bool power_of_two = (block_size & (block_size - 1)) == 0;
      const int shift = __ffs(block_size) - 1;
#pragma unroll
      for (int b = 0; b < AT_TILE / NWARP; ++b) {
        const int i = key0 + NWARP * b, j = ks + i;
        const int pos = (int)(lo + j);
        const int page = power_of_two ? (pos >> shift) : pos / block_size;
        within[b] = pos - page * block_size;
        block[b] = i < n && j < nc ? __ldcg(table + page) : 0;
      }
#else
      int32_t block[AT_TILE / NWARP];
#pragma unroll
      for (int b = 0; b < AT_TILE / NWARP; ++b) {
        const int i = key0 + NWARP * b, j = ks + i;
        block[b] = i < n && j < nc ? __ldcg(table + (int)(lo + j) / block_size) : 0;
      }
#endif
      uint4 val[AT_TILE / NWARP];
#pragma unroll
      for (int b = 0; b < AT_TILE / NWARP; ++b) {
        const int i = key0 + NWARP * b, j = ks + i;
        val[b] = make_uint4(0u, 0u, 0u, 0u);
        if (i < n && j < nc) {
          // (a key of the window is read where the table points: outside the cache it is told, not hidden)
#if Q4_ARCH_SM103 || (defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1200 && !Q4_DRAFT_NVFP4)
          const uint8_t* row = L.cache_base + (long long)block[b] * L.cache_stride_blk +
                               (long long)within[b] * L.cache_stride_tok + h * L.cache_stride_head +
                               (piece < 16 ? 0 : value_offset(L));
#else
          const uint8_t* row = cache_row_in(L, block[b], block_size, (int)(lo + j), h) + (piece < 16 ? 0 : value_offset(L));
#endif
          if (block[b] == 0 && piece == 0) atomicOr(reinterpret_cast<int*>(sc + HS_STATUS), ST_DRAFT_CACHE_MISSING);
          if (L.cache_is_fp8) {
            const uint2 raw = __ldcg(reinterpret_cast<const uint2*>(row) + (piece & 15));
            val[b] = make_uint4(raw.x, raw.y, 0u, 0u);
          } else {
            val[b] = __ldcg(reinterpret_cast<const uint4*>(row) + (piece & 15));
          }
        } else if (i < n) {
          val[b] = __ldcg(reinterpret_cast<const uint4*>(sc + HD_BK + ((size_t)h * QB + (j - nc)) * 2 * DF_HD * 2) + piece);
        }
      }
#pragma unroll
      for (int b = 0; b < AT_TILE / NWARP; ++b) {
        const int i = key0 + NWARP * b;
        if (i >= npad) break;
        if (L.cache_is_fp8 && i < n && ks + i < nc) {
#if Q4_ARCH_SM103 || (defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1200 && !Q4_DRAFT_NVFP4)
            auto pair = [](uint16_t bits) {
              if ((bits & 0x7fu) == 0x7fu || (bits & 0x7f00u) == 0x7f00u)
                return pack_bf16x2(e4m3_decode(bits & 255u), e4m3_decode(bits >> 8));
              uint32_t halves;
              asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(bits));
              const float2 f = __half22float2(__halves2half2(__ushort_as_half(halves), __ushort_as_half(halves >> 16)));
              return pack_bf16x2(f.x, f.y);
            };
            val[b] = make_uint4(pair(val[b].x), pair(val[b].x >> 16), pair(val[b].y), pair(val[b].y >> 16));
#else
          float f[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) f[e] = e4m3_decode(((e < 4 ? val[b].x : val[b].y) >> (8 * (e & 3))) & 0xFFu);
          val[b] = pack8(f);
#endif
        }
        *reinterpret_cast<uint4*>((piece < 16 ? Ks + i * DF_HD : Vs + i * AT_V_STRIDE) + (piece & 15) * 8) = val[b];
      }
    }
    __syncthreads();

    // S = Q K^T: warp w the key columns 8 (w / 2) .. of the query rows 32 (w % 2) ..
    const int nt = warp >> 1;
    if (nt * 8 < npad) {
#pragma unroll
      for (int half = 0; half < QROWS / 32; ++half) {
        const int r0 = ((warp & 1) * (QROWS / 32) + half) * 16 + g;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < DF_HD / 16; ++kk) {
          const int c = kk * 16 + 2 * tg;
          mma_bf16(d, *reinterpret_cast<const uint32_t*>(Qs + r0 * DF_HD + c), *reinterpret_cast<const uint32_t*>(Qs + (r0 + 8) * DF_HD + c),
                   *reinterpret_cast<const uint32_t*>(Qs + r0 * DF_HD + c + 8), *reinterpret_cast<const uint32_t*>(Qs + (r0 + 8) * DF_HD + c + 8),
                   *reinterpret_cast<const uint32_t*>(Ks + (nt * 8 + g) * DF_HD + c), *reinterpret_cast<const uint32_t*>(Ks + (nt * 8 + g) * DF_HD + c + 8));
        }
        *reinterpret_cast<float2*>(Ss + r0 * AT_TILE + nt * 8 + 2 * tg) = make_float2(d[0], d[1]);
        *reinterpret_cast<float2*>(Ss + (r0 + 8) * AT_TILE + nt * 8 + 2 * tg) = make_float2(d[2], d[3]);
      }
    }
    __syncthreads();

    // the rows' softmax over the tile: warp w rows 4 w .., 8 lanes a row, each 8 of the tile's keys
    constexpr int lanes_per_row = 8;
    constexpr int rows_per_warp = 32 / lanes_per_row;
    if (warp * rows_per_warp < QROWS) {
      const int row = warp * rows_per_warp + lane / lanes_per_row, t = row & (QB - 1), first = lane % lanes_per_row;
      const float m_old = __shfl_sync(0xffffffffu, first == 0 ? m_run[row] : 0.f, lane & ~(lanes_per_row - 1));
      const float l_old = first == 0 ? l_run[row] : 0.f;
      float s[AT_TILE / lanes_per_row], tile_max = -INFINITY;
#pragma unroll
      for (int i = 0; i < AT_TILE / lanes_per_row; ++i) {
        const int j = first + lanes_per_row * i, key = ks + j;
        const bool is_visible = j < n && (key < nc ? lo + key >= last + 1 + t - DF_WIN_LEFT : key - nc <= t);
        s[i] = is_visible ? Ss[row * AT_TILE + j] * ATT_SCALE : -INFINITY;
        tile_max = fmaxf(tile_max, s[i]);
      }
#pragma unroll
      for (int o = lanes_per_row / 2; o > 0; o >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, o));
      const float m_new = fmaxf(m_old, tile_max);
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < AT_TILE / lanes_per_row; ++i) {
#if Q4_ARCH_SM103
        float p = 0.f;
        if (s[i] != -INFINITY) asm("ex2.approx.f32 %0, %1;" : "=f"(p) : "f"((s[i] - m_new) * 1.4426950408889634f));
#else
        const float p = s[i] == -INFINITY ? 0.f : expf(s[i] - m_new);
#endif
        sum += p;
        Ps[row * AT_TILE + first + lanes_per_row * i] = f2b(p);
      }
#pragma unroll
      for (int o = lanes_per_row / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
#if Q4_ARCH_SM103
      float scale = 0.f;
      if (m_old != -INFINITY) asm("ex2.approx.f32 %0, %1;" : "=f"(scale) : "f"((m_old - m_new) * 1.4426950408889634f));
#else
      const float scale = m_old == -INFINITY ? 0.f : expf(m_old - m_new);
#endif
      if (first == 0) {
        m_run[row] = m_new;
        l_run[row] = l_old * scale + sum;
        rescale[row] = scale;
      }
    }
    __syncthreads();

    // O = O rescale + P V: warp w the value dims 8 w ..
#pragma unroll
    for (int mt = 0; mt < QROWS / 16; ++mt) {
      const float s0 = rescale[mt * 16 + g], s1 = rescale[mt * 16 + g + 8];
      acc[mt][0] *= s0, acc[mt][1] *= s0, acc[mt][2] *= s1, acc[mt][3] *= s1;
    }
    for (int kk = 0; kk < npad / 16; ++kk) {
      const int key = kk * 16 + 2 * tg, dim = warp * 8 + g;
      const uint32_t b0 = (uint32_t)__bfloat16_as_ushort(Vs[key * AT_V_STRIDE + dim]) | (uint32_t)__bfloat16_as_ushort(Vs[(key + 1) * AT_V_STRIDE + dim]) << 16;
      const uint32_t b1 = (uint32_t)__bfloat16_as_ushort(Vs[(key + 8) * AT_V_STRIDE + dim]) | (uint32_t)__bfloat16_as_ushort(Vs[(key + 9) * AT_V_STRIDE + dim]) << 16;
#pragma unroll
      for (int mt = 0; mt < QROWS / 16; ++mt) {
        const int r0 = mt * 16 + g;
        mma_bf16(acc[mt], *reinterpret_cast<const uint32_t*>(Ps + r0 * AT_TILE + key), *reinterpret_cast<const uint32_t*>(Ps + (r0 + 8) * AT_TILE + key),
                 *reinterpret_cast<const uint32_t*>(Ps + r0 * AT_TILE + key + 8), *reinterpret_cast<const uint32_t*>(Ps + (r0 + 8) * AT_TILE + key + 8), b0, b1);
      }
    }
    __syncthreads();
  }

  float* part_o = reinterpret_cast<float*>(sc + HD_PARTO) + ((size_t)item * 64) * DF_HD;
#pragma unroll
  for (int mt = 0; mt < QROWS / 16; ++mt) {
    const int r0 = mt * 16 + g, dim = warp * 8 + 2 * tg;
    *reinterpret_cast<float2*>(part_o + r0 * DF_HD + dim) = make_float2(acc[mt][0], acc[mt][1]);
    *reinterpret_cast<float2*>(part_o + (r0 + 8) * DF_HD + dim) = make_float2(acc[mt][2], acc[mt][3]);
  }
  if (tid < QROWS) *reinterpret_cast<float2*>(sc + HD_PARTML + ((size_t)item * 64 + tid) * 8) = make_float2(m_run[tid], l_run[tid]);
  __syncthreads();
}

// Stage whole value rows with all warps; each output dimension accumulates in key-range order.
__device__ __noinline__ void df_merge(const StepArgs& a, uint8_t* sm
#if Q4_ARCH_SM103
                                      , bool wait_dag = false, bool sig_dag = false
#endif
                                      ) {
  constexpr int max_splits = MAX_CTAS / DF_NKVH;
  constexpr int rows_per_head = QB * DF_GQA;
#if Q4_ARCH_SM103
  if (static_cast<int>(blockIdx.x) >= DF_NKVH * rows_per_head) return;
  if (wait_dag) q4_dag_wait(DAG_DF_QKV);
#endif
  constexpr int warp_lanes = NTHREADS / NWARP;
  constexpr int vectors = DF_HD * sizeof(float) / sizeof(float4);
  constexpr size_t value_bytes = max_splits * DF_HD * sizeof(float);
  static_assert(value_bytes + max_splits * sizeof(float2) <= PHASE_BUDGET);
  const int splits = df_splits(a);
  const int tid = threadIdx.x, lane = tid % warp_lanes;
  uint8_t* sc = scratch(a);
  const float2* stats = reinterpret_cast<const float2*>(sc + HD_PARTML);
  const float4* values = reinterpret_cast<const float4*>(sc + HD_PARTO);
  float* staged = reinterpret_cast<float*>(sm);
  float2* ml = reinterpret_cast<float2*>(sm + value_bytes);
  for (int job = blockIdx.x; job < DF_NKVH * rows_per_head; job += gridDim.x) {
    const int h = job / rows_per_head, row = job % rows_per_head;
    const size_t first = (size_t)h * splits * rows_per_head + row;
    if (tid < splits) ml[tid] = __ldcg(stats + first + tid * rows_per_head);
    for (int vec = tid; vec < splits * vectors; vec += NTHREADS) {
      const int split = vec / vectors;
      reinterpret_cast<float4*>(staged)[vec] = __ldcg(values + (first + split * rows_per_head) * vectors + vec % vectors);
    }
    __syncthreads();
    if (tid < DF_HD) {
      float peak = -INFINITY;
      for (int split = lane; split < splits; split += warp_lanes) peak = fmaxf(peak, ml[split].x);
#pragma unroll
      for (int stride = warp_lanes / 2; stride; stride >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, stride));
      float num = 0.f, den = 0.f;
      for (int tile = 0; tile < splits; tile += warp_lanes) {
        const float2 part = tile + lane < splits ? ml[tile + lane] : make_float2(-INFINITY, 0.f);
#if Q4_ARCH_SM103
        float weight = 0.f;
        if (part.x != -INFINITY) asm("ex2.approx.f32 %0, %1;" : "=f"(weight) : "f"((part.x - peak) * 1.4426950408889634f));
#else
        const float weight = part.x == -INFINITY ? 0.f : expf(part.x - peak);
#endif
        const int count = min(splits - tile, warp_lanes);
        for (int j = 0; j < count; ++j) {
          const float w = __shfl_sync(0xffffffffu, weight, j);
          num += staged[(tile + j) * DF_HD + tid] * w;
          den += __shfl_sync(0xffffffffu, part.y, j) * w;
        }
      }
      const int head = h * DF_GQA + row / QB;
      reinterpret_cast<bf16*>(sc + HD_ATTN)[(size_t)(row % QB) * DF_HID + head * DF_HD + tid] =
          f2b(num * (den > 0.f ? div_full(1.f, den) : 0.f));
    }
    __syncthreads();
  }
#if Q4_ARCH_SM103
  if (sig_dag) {
    q4_dag_signal(DAG_DF_MERGE);
  }
#endif
}

// PH_DF_TOPK: item (draft row, slice): the top 16 keys of the slice of the row's bf16 logits: each warp a running
// sorted top 16 over its vectors, then warp 0 merges the 16 lists
__device__ __noinline__ void df_merge_head_keys(const StepArgs& a) {
  const int slices = df_slices(), warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const ull* src = reinterpret_cast<const ull*>(scratch(a) + HD_PARTO);
  ull* dst = reinterpret_cast<ull*>(scratch(a) + HD_PKEYS);
  const int slice = blockIdx.x;
  if (slice >= slices || warp >= DF_NSTEP) return;
  ull best = 0;
  for (int cta = slice; cta < gridDim.x; cta += slices) {
    const ull other = src[((size_t)warp * MAX_CTAS + cta) * DF_TOPK + lane % DF_TOPK];
    best = merge16(lane < DF_TOPK ? best : other, lane);
  }
  if (lane < DF_TOPK) dst[(warp * TK_SLICES + slice) * DF_TOPK + lane] = best;
}
__device__ __noinline__ void df_topk(const StepArgs& a, uint8_t* sm) {
  uint8_t* sc = scratch(a);
  const int NSL = df_slices(), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  ull* lists = reinterpret_cast<ull*>(sm);
  for (int item = blockIdx.x; item < DF_NSTEP * NSL; item += gridDim.x) {
    const int row = item / NSL, slice = item % NSL;
    const int v0 = NVEC * slice / NSL, v1 = NVEC * (slice + 1) / NSL;
    const uint4* x = reinterpret_cast<const uint4*>(sc + HD_DLOGITS + (size_t)row * VOCAB * 2);
    ull list = 0ull;
    for (int v = v0 + tid; v - lane < v1; v += NTHREADS) {
      const uint4 q = v < v1 ? __ldcg(x + v) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t wd[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const ull key = v < v1 ? rank_key(ord16((wd[e >> 1] >> (16 * (e & 1))) & 0xFFFFu, 1u), (uint32_t)(v * 8 + e)) : 0ull;
        const ull bound = __shfl_sync(0xffffffffu, list, 15);
        if (__ballot_sync(0xffffffffu, key > bound) == 0u) continue;
        const ull sorted_key = sort_desc(key, lane);
        const ull batch_top = __shfl_sync(0xffffffffu, sorted_key, lane & 15);
        list = merge16(lane < 16 ? list : batch_top, lane);
      }
    }
    if (lane < 16) lists[warp * 16 + lane] = list;
    __syncthreads();
    if (warp == 0) {
      ull merged = lane < 16 ? lists[lane] : 0ull;
      for (int k = 1; k < NWARP; ++k) merged = merge16(lane < 16 ? merged : lists[k * 16 + (lane & 15)], lane);
      if (lane < 16) reinterpret_cast<ull*>(sc + HD_PKEYS)[((size_t)row * TK_SLICES + slice) * DF_TOPK + lane] = merged;
    }
    __syncthreads();
  }
}

// PH_DF_WALK (CTA 0): the rows' 16 candidates from the slices' lists, the selector's edge scores of the walked rows
// (vLLM's _dflash2_score_edges_kernel), the walk (_selector_walk_kernel: Gumbel-max over a position's candidates at a
// temperature, the argmax at 0), then the proposal and the realized rows as vLLM's _cache_draft_logits_kernel leaves them
struct WalkWork {
  union {
    ull lists[DF_NSTEP][TK_SLICES][DF_TOPK];
    uint16_t succ[DF_NSTEP * DF_TOPK][DF_RANK];  // bf16 bits
  };
  ull padding[DF_NSTEP][32];  // (unread: the members after it keep their shared-memory offsets)
  float hidden[DF_NSTEP][DF_RANK];
  float unary[DF_NSTEP][DF_TOPK], realized[DF_NSTEP][DF_TOPK], noised[DF_TOPK];
  long long cached[DF_NSTEP][DF_TOPK];
  int32_t cand[DF_NSTEP][DF_TOPK], token[DF_NSTEP], previous;
};
static_assert(sizeof(WalkWork) <= PHASE_BUDGET, "the walk's shared memory");

__device__ __noinline__ void df_walk(const StepArgs& a, uint8_t* sm) {
  if (blockIdx.x != 0) return;
  const StepIn& in = *a.in;
  const DraftTable& D = a.draft;
  const DraftState st = draft_state(a);
  uint8_t* sc = scratch(a);
  WalkWork& w = *reinterpret_cast<WalkWork*>(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, NSL = df_slices();
  const bool has_logits = in.draft_logits_req != nullptr;
  const float temp = has_logits ? vf(in.temperature) : 0.0f;
  const ull seed = (ull)ld_i64(in.seed_ptr);

  const ull* parts = reinterpret_cast<const ull*>(sc + HD_PKEYS);
  for (int i = tid; i < DF_NSTEP * TK_SLICES * DF_TOPK; i += NTHREADS) {
    (&w.lists[0][0][0])[i] = (i / DF_TOPK) % TK_SLICES < NSL ? __ldcg(parts + i) : 0ull;
  }
  for (int i = tid; i < DF_NSTEP * DF_RANK; i += NTHREADS) (&w.hidden[0][0])[i] = bfr(__ldcg(reinterpret_cast<const float*>(sc + HD_HSEL32) + i));
  if (tid < DF_NSTEP * DF_TOPK) (&w.cached[0][0])[tid] = has_logits ? ld_i64(in.cached_cand_req + tid) : 0;
  __syncthreads();
  // row `warp`: lane s holds the head of slice s' list; a round takes the largest head, round r's into lane r
  if (warp < DF_NSTEP) {
    ull head = w.lists[warp][lane][0], lane_key = 0ull;
    int head_pos = 0;
#pragma unroll 1
    for (int r = 0; r < DF_TOPK; ++r) {
      ull top = head;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const ull q = shfl64(top, o);
        top = q > top ? q : top;
      }
      if (lane == r) lane_key = top;
      if (head == top && top != 0ull) head = ++head_pos < DF_TOPK ? w.lists[warp][lane][head_pos] : 0ull;
    }
    if (lane < DF_TOPK) {
      w.cand[warp][lane] = (int32_t)min(key_idx(lane_key), (uint32_t)VOCAB - 1);
      w.unary[warp][lane] = ord_value((uint32_t)(lane_key >> 32));
    }
  }
  __syncthreads();
  // the successor rows of every candidate (the lists' place)
  for (int i = tid; i < DF_NSTEP * DF_TOPK * DF_RANK / 8; i += NTHREADS) {
    const int row = i / (DF_RANK / 8), piece = i % (DF_RANK / 8);
    const uint4 val = __ldg(reinterpret_cast<const uint4*>(D.succ_cb + (size_t)(&w.cand[0][0])[row] * DF_RANK) + piece);
    *reinterpret_cast<uint4*>(&w.succ[row][piece * 8]) = val;
  }
  if (tid == 0) w.previous = 0;
  __syncthreads();

  for (int step = 0; step < DF_NSTEP; ++step) {
    const long long predecessor = step == 0 ? st.bonus : w.cand[step - 1][w.previous];
    float pv[8], sv[8];
    unpack8(__ldg(reinterpret_cast<const uint4*>(D.pred_cb + (size_t)predecessor * DF_RANK) + lane), pv);
    unpack8(*reinterpret_cast<const uint4*>(&w.succ[step * DF_TOPK + warp][lane * 8]), sv);
    float dot = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) dot += bfr(pv[e] * w.hidden[step][lane * 8 + e]) * sv[e];
    dot = warp_sum(dot);
    if (lane == 0) {
      const float score = w.unary[step][warp] + bfr(dot);
      w.realized[step][warp] = score;
      w.noised[warp] = temp != 0.0f
          ? div_full(score, temp) + gumbel32(step_seed(seed, step), (ull)(st.last_pos + 1 + step) + DRAFT_NOISE_SALT, (uint32_t)w.cand[step][warp])
          : score;
    }
    __syncthreads();
    if (tid == 0) {
      int best = 0;
      for (int c = 1; c < DF_TOPK; ++c) best = w.noised[c] > w.noised[best] ? c : best;
      w.previous = best;
      w.token[step] = w.cand[step][best];
    }
    __syncthreads();
  }

  // the outputs: the previous candidates' draft logits cleared first (an id can be old and new)
  const int step = tid / DF_TOPK;
  if (has_logits && tid < DF_NSTEP * DF_TOPK) {
    in.draft_logits_req[(size_t)step * VOCAB + min(max((&w.cached[0][0])[tid], 0ll), (long long)VOCAB - 1)] = -INFINITY;
    __threadfence();
  }
  __syncthreads();
  if (tid < DF_NSTEP * DF_TOPK) {
    const float score = (&w.realized[0][0])[tid];
    const int id = (&w.cand[0][0])[tid];
    if (has_logits) {
      in.draft_logits_req[(size_t)step * VOCAB + id] = score;
      in.cached_cand_req[tid] = id;
    }
    in.realized_scores_req[tid] = score;
  }
  if (tid < DF_NSTEP) in.draft_tokens_out[tid] = w.token[tid];
}

// PH_DF_ATTEND arg 1: this CTA's (KV head, key split) items
__device__ __noinline__ void df_attend(const StepArgs& a, int l, uint8_t* sm
#if Q4_ARCH_SM103
                                       , bool wait_dag = false, bool sig_dag = false
#endif
                                       ) {
#if Q4_ARCH_SM103
  if (wait_dag) q4_dag_wait(DAG_DF_AT0);
#endif
  const int items = DF_NKVH * df_splits(a);
  for (int item = blockIdx.x; item < items; item += gridDim.x) df_attend_item(a, l, item, sm);
#if Q4_ARCH_SM103
  if (sig_dag) {
    __syncthreads();
    q4_dag_signal(DAG_DF_QKV);
  }
#endif
}

// PH_DF_CTXN, PH_DF_ROWOP_A (layer DF_NL: PH_DF_FINAL), PH_DF_ROWOP_M: the rows' residual sums and norms
__device__ __noinline__ void df_rowop(int id, const StepArgs& a, int l, uint8_t* sm
#if Q4_ARCH_SM103
                                      , bool wait_dag = false, bool sig_dag = false
#endif
                                      ) {
  const DraftTable& D = a.draft;
  uint8_t* sc = scratch(a);
  float* red = reinterpret_cast<float*>(sm);
  const float* coef = reinterpret_cast<const float*>(sc + HD_COEF);
  float* dn32 = reinterpret_cast<float*>(sc + HD_DN32);
  bf16* res = reinterpret_cast<bf16*>(sc + HD_RES);
  bf16* hn = reinterpret_cast<bf16*>(sc + HD_HN);
  const DraftLayerW& L = D.layers[min(l, DF_NL - 1)];
  int nrows = QB;
  if (id == PH_DF_CTXN) {
    const float* fc32 = reinterpret_cast<const float*>(sc + HD_FC32);
    nrows = vi(a.in->T);
#if Q4_ARCH_SM103
    if (wait_dag && static_cast<int>(blockIdx.x) < nrows) q4_dag_wait(DAG_DF_GEMV);
#endif
    row_norm(RowSrc{0, fc32, nullptr, nullptr, nullptr, 0}, nrows, nullptr, false, D.hidden_norm, reinterpret_cast<bf16*>(sc + HD_CTXN), red);
  } else if (id == PH_DF_ROWOP_M) {
    q4_gemv::zero_f32(dn32 + (size_t)(l & 1) * QB * DF_HID, QB * DF_HID);
#if Q4_ARCH_SM103
    if (wait_dag && static_cast<int>(blockIdx.x) < QB) q4_dag_wait(DAG_DF_GEMV);
#endif
    row_norm(RowSrc{2, reinterpret_cast<const float*>(sc + HD_O32), coef, L.base_a, nullptr, 0}, QB, res, true, L.post_norm, hn, red);
  } else if (l == 0) {
    // the layer's input rows: the embedding (layer 0) or the previous layer's finished MLP output and residual
    row_norm(RowSrc{1, nullptr, nullptr, nullptr, a.g.embed_tokens, draft_state(a).bonus}, QB, res, false, L.in_norm, hn, red);
  } else {
#if Q4_ARCH_SM103
    if (wait_dag && static_cast<int>(blockIdx.x) < QB) q4_dag_wait(DAG_DF_GEMV);
#endif
    const RowSrc src{2, dn32 + (size_t)((l - 1) & 1) * QB * DF_HID, coef, D.layers[l - 1].base_m, nullptr, 0};
    row_norm(src, QB, res, true, l < DF_NL ? L.in_norm : D.final_norm, l < DF_NL ? hn : reinterpret_cast<bf16*>(sc + HD_HFIN), red);
  }
#if Q4_ARCH_SM103
  if (sig_dag && static_cast<int>(blockIdx.x) < nrows) {
    __syncthreads();
    q4_dag_signal(DAG_DF_ROW);
  }
#endif
}

// The draft's phases. Not inlined, and only a choice among functions: each phase's body has the registers of one.
// Each head and selection must be adjacent and ordered before they can share CTA lists.
__device__ __noinline__ bool df_paired_head(const StepArgs& a) {
  bool linked = true;
  for (int i = threadIdx.x % 32; i < a.nphase; i += 32) {
    const PhaseDesc phase = a.phases[i];
    if (phase.id == PH_DF_LMHEAD) {
      linked &= phase.arg == 0 && !(phase.flags & PF_NOSYNC) && i + 1 < a.nphase &&
                a.phases[i + 1].id == PH_DF_TOPK && a.phases[i + 1].arg == 0;
    } else if (phase.id == PH_DF_TOPK) {
      linked &= phase.arg == 0 && i > 0 && a.phases[i - 1].id == PH_DF_LMHEAD &&
                a.phases[i - 1].arg == 0 && !(a.phases[i - 1].flags & PF_NOSYNC);
    }
  }
  return __all_sync(0xffffffffu, linked);
}
__device__ __noinline__ void q4_draft_run(int id, const StepArgs& a, int layer, int arg, uint8_t* sm) {
  const StepIn& in = *a.in;
  if (!(vi(in.flags) & 4)) return;

  const DraftTable& D = a.draft;
  uint8_t* sc = scratch(a);
  const int T = vi(in.T);
  float* fc32 = reinterpret_cast<float*>(sc + HD_FC32);
  float* gu32 = reinterpret_cast<float*>(sc + HD_GU32);
  bf16* act = reinterpret_cast<bf16*>(sc + HD_ACT);
  float* coef = reinterpret_cast<float*>(sc + HD_COEF);
  const bf16* hn = reinterpret_cast<const bf16*>(sc + HD_HN);
  const bf16* hfin = reinterpret_cast<const bf16*>(sc + HD_HFIN);
  const DraftLayerW& L = D.layers[min(layer, DF_NL - 1)];

#if Q4_ARCH_SM103
  const int base_arg = arg & Q4_ARG_BASE_MASK;
  const bool dag_sig = (arg & Q4_ARG_DAG_SIG) != 0;
  const bool dag_wait = (arg & Q4_ARG_DAG_WAIT) != 0;
#else
  const int base_arg = arg;
#endif
  switch (id) {
    case PH_DF_FC:
      if (base_arg == 1) df_prepare(a);
      else {
        gemv_proj<DF_FCK, DF_NL>(D.fc, DF_HID, T, X_AUX, a.act.aux, nullptr, nullptr, fc32, sm);
#if Q4_ARCH_SM103
        if (dag_sig) {
          __syncthreads();
          q4_dag_signal(DAG_DF_GEMV);
        }
#endif
      }
      break;
    case PH_DF_CTXKV:
#if Q4_ARCH_SM103 && !Q4_DRAFT_NVFP4
      if (D.ctx_kv.codes != nullptr) {
        gemv_fp8_k2048_plain(D.ctx_kv, DF_NL * 512, T, reinterpret_cast<const bf16*>(sc + HD_CTXN),
                             reinterpret_cast<float*>(sc + HD_KV32), sm, dag_wait ? DAG_DF_ROW : DAG_COUNT);
      } else {
        gemv_small(D.ctx_kv.bf16_w, DF_NL * 512, T, reinterpret_cast<const bf16*>(sc + HD_CTXN),
                   reinterpret_cast<float*>(sc + HD_KV32), sm, dag_wait ? DAG_DF_ROW : DAG_COUNT);
      }
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GEMV);
      }
#elif Q4_ARCH_SM103
      gemv_proj<DF_HID, 1>(D.ctx_kv, DF_NL * 512, T, X_PLAIN, reinterpret_cast<const bf16*>(sc + HD_CTXN), nullptr,
                           nullptr, reinterpret_cast<float*>(sc + HD_KV32), sm, dag_wait ? DAG_DF_ROW : DAG_COUNT);
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GEMV);
      }
#else
      gemv_proj<DF_HID, 1>(D.ctx_kv, DF_NL * 512, T, X_PLAIN, reinterpret_cast<const bf16*>(sc + HD_CTXN), nullptr, nullptr,
                           reinterpret_cast<float*>(sc + HD_KV32), sm);
#endif
      break;
    case PH_DF_CTXPOST:
#if Q4_ARCH_SM103
      df_ctxpost(a, dag_wait);
#else
      df_ctxpost(a);
#endif
      break;
    case PH_DF_CTXN:
    case PH_DF_ROWOP_A:
    case PH_DF_ROWOP_M:
#if Q4_ARCH_SM103
      df_rowop(id, a, layer, sm, dag_wait, dag_sig);
#else
      df_rowop(id, a, layer, sm);
#endif
      break;
    case PH_DF_FINAL:
#if Q4_ARCH_SM103
      df_rowop(PH_DF_ROWOP_A, a, DF_NL, sm, dag_wait, dag_sig);
#else
      df_rowop(PH_DF_ROWOP_A, a, DF_NL, sm);
#endif
      break;
    case PH_DF_KP_A:
#if Q4_ARCH_SM103
      gemv_small(L.kp_a, DF_KP_ROWS, QB, hn, coef, sm, dag_wait ? DAG_DF_ROW : DAG_COUNT);
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GEMV);
      }
#else
      gemv_small(L.kp_a, DF_KP_ROWS, QB, hn, coef, sm);
#endif
      break;
    case PH_DF_QKV:
#if Q4_ARCH_SM103
      gemv_proj<DF_HID, 1>(L.qkv, DF_QKV_ROWS, QB, X_CONV, hn, coef, L.base_a, reinterpret_cast<float*>(sc + HD_QKV32),
                           sm, dag_wait ? DAG_DF_GEMV : DAG_COUNT);
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_QKV);
      }
#else
      gemv_proj<DF_HID, 1>(L.qkv, DF_QKV_ROWS, QB, X_CONV, hn, coef, L.base_a, reinterpret_cast<float*>(sc + HD_QKV32), sm);
#endif
      break;
    case PH_DF_ATTEND:
#if Q4_ARCH_SM103
      if (base_arg == 0) df_attend_prep(a, layer, dag_wait, dag_sig);
      else df_attend(a, layer, sm, dag_wait, dag_sig);
#else
      if (base_arg == 0) df_attend_prep(a, layer);
      else df_attend(a, layer, sm);
#endif
      break;
    case PH_DF_MERGE:
#if Q4_ARCH_SM103
      df_merge(a, sm, dag_wait, dag_sig);
#else
      df_merge(a, sm);
#endif
      break;
    case PH_DF_O:
#if Q4_ARCH_SM103 && !Q4_DRAFT_NVFP4
      if (L.o_proj.codes != nullptr) {
        gemv_fp8_k2048_plain(L.o_proj, DF_HID, QB, reinterpret_cast<const bf16*>(sc + HD_ATTN),
                             reinterpret_cast<float*>(sc + HD_O32), sm, dag_wait ? DAG_DF_MERGE : DAG_COUNT);
      } else {
        gemv_small(L.o_proj.bf16_w, DF_HID, QB, reinterpret_cast<const bf16*>(sc + HD_ATTN),
                   reinterpret_cast<float*>(sc + HD_O32), sm, dag_wait ? DAG_DF_MERGE : DAG_COUNT);
      }
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GEMV);
      }
#elif Q4_ARCH_SM103
      gemv_proj<DF_HID, 1>(L.o_proj, DF_HID, QB, X_PLAIN, reinterpret_cast<const bf16*>(sc + HD_ATTN), nullptr, nullptr,
                           reinterpret_cast<float*>(sc + HD_O32), sm, dag_wait ? DAG_DF_MERGE : DAG_COUNT);
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GEMV);
      }
#else
      gemv_proj<DF_HID, 1>(L.o_proj, DF_HID, QB, X_PLAIN, reinterpret_cast<const bf16*>(sc + HD_ATTN), nullptr, nullptr,
                           reinterpret_cast<float*>(sc + HD_O32), sm);
#endif
      break;
    case PH_DF_KP_M:
#if Q4_ARCH_SM103
      gemv_small(L.kp_m, DF_KP_ROWS, QB, hn, coef, sm, dag_wait ? DAG_DF_ROW : DAG_COUNT);
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GEMV);
      }
#else
      gemv_small(L.kp_m, DF_KP_ROWS, QB, hn, coef, sm);
#endif
      break;
    case PH_DF_GATE_UP: {
      // A complete proposal consumes only the activation. Stage launches also expose the two projection sums.
      const bool keep_sums = a.phases[a.nphase - 1].id != PH_DF_WALK;
#if Q4_ARCH_SM103
      gemv_gate_up(L.gate_up, hn, coef, L.base_m, keep_sums ? gu32 : nullptr, act, sm,
                   dag_wait ? DAG_DF_GEMV : DAG_COUNT);
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GATEUP);
      }
#else
      gemv_gate_up(L.gate_up, hn, coef, L.base_m, keep_sums ? gu32 : nullptr, act, sm);
#endif
      break;
    }
    case PH_DF_DOWN:
#if Q4_ARCH_SM103
      gemv_proj<DF_INTER, 3>(L.down, DF_HID, QB, X_ACT, act, nullptr, nullptr,
                             reinterpret_cast<float*>(sc + HD_DN32) + (size_t)(layer & 1) * QB * DF_HID, sm,
                             dag_wait ? DAG_DF_GATEUP : DAG_COUNT);
      if (dag_sig) {
        __syncthreads();
        q4_dag_signal(DAG_DF_GEMV);
      }
#else
      gemv_proj<DF_INTER, 3>(L.down, DF_HID, QB, X_ACT, act, nullptr, nullptr,
                             reinterpret_cast<float*>(sc + HD_DN32) + (size_t)(layer & 1) * QB * DF_HID, sm);
#endif
      break;
    case PH_DF_HSEL:
#if Q4_ARCH_SM103
      gemv_small(D.hsel_w, DF_RANK, DF_NSTEP, hfin + DF_HID, reinterpret_cast<float*>(sc + HD_HSEL32), sm,
                 dag_wait ? DAG_DF_ROW : DAG_COUNT);
#else
      gemv_small(D.hsel_w, DF_RANK, DF_NSTEP, hfin + DF_HID, reinterpret_cast<float*>(sc + HD_HSEL32), sm);
#endif
      break;
    case PH_DF_LMHEAD:
      if (df_paired_head(a)) {
        df_head_keys(a, sm);
        break;
      }
      gemv_draft_head(D.draft_lm_head, hfin + DF_HID, reinterpret_cast<bf16*>(sc + HD_DLOGITS), sm);
      break;
    case PH_DF_TOPK:
      if (df_paired_head(a)) {
        df_merge_head_keys(a);
        break;
      }
      df_topk(a, sm);
      break;
    case PH_DF_WALK:
      df_walk(a, sm);
      break;
    default:
      break;
  }
}

// This file's phases of the step kernel's dispatcher; false: not one of them. A step's order (the numbers: arg):
// PREV, BOOK, .., LM_HEAD, SS_SCAN 0 1, SS_VERIFY 0 1 2, DF_FC (1 first without the sampler's phases) 0, CTXN, CTXKV,
// CTXPOST, per layer (ROWOP_A, KP_A, QKV, ATTEND 0 1, MERGE, O, ROWOP_M, KP_M, GATE_UP, DOWN), FINAL, HSEL, LMHEAD, TOPK, WALK.
__device__ __forceinline__ bool run_phase(int id, const StepArgs& a, int layer, int arg, const PhaseSmem& ps) {
  switch (id) {
    case PH_PREV: prev_run(a); return true;
    case PH_BOOK: book_run(a); return true;
    case PH_LM_HEAD: lm_head_run(a, ps.base); return true;
    case PH_SS_SCAN:
    case PH_SS_VERIFY: sampler_run(id, a, arg, ps.base); return true;
    default: break;
  }
  if (id < PH_DF_FC || id > PH_DF_WALK) return false;
  q4_draft_run(id, a, layer, arg, ps.base);
  return true;
}

}  // namespace q4_head

// the step kernel's hooks: this file's phases, and the bytes of scratch[SCR_HEAD]
#define Q4_HEAD_PHASE(id, a, layer, arg, ps) q4_head::run_phase(id, a, layer, arg, ps)
#define Q4_SCR_HEAD_BYTES q4_head::SCR_HEAD_BYTES
