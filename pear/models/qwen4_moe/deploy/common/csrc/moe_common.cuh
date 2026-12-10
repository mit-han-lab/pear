#pragma once
#include "runtime.cuh"

// What the MoE blocks of the two generations (blackwell/nvfp4/csrc/moe.cuh: SM103; rtx_blackwell/nvfp4/csrc/moe.cuh:
// SM120 / SM121) share: the block's shapes and named barriers, the PTX helpers, vLLM's NVFP4 block scale, the router
// logits' keys, the routing tables, the shared expert's down projection and the wait of the whole block's hand-offs.
// A generation's moe.cuh adds its Scratch, its router, experts and round phases and its Q4_MOE_PHASE.

namespace q4_moe {

using namespace q4;

constexpr int NT = NTHREADS, NW = NWARP;
constexpr int WARP_LANES = NT / NW;
constexpr int MAXU = TMAX * TOPK;            // distinct experts of a step at most
constexpr int SE_MTILES = HID / 16;          // m16 tiles of the shared expert's down projection
constexpr int ROUTE_WARPS = TMAX;            // warps 0..7: one token's top-8 each
constexpr int BAR_ROUTE = 1, BAR_SE = 2, BAR_LIST = 3, BAR_PROD = 4;  // named barriers (0 is __syncthreads)
constexpr int MOE_WHOLE = 1;  // PH_MOE_ROUTER descriptor arg

__device__ __forceinline__ void named_sync(int id, int nthreads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory");
}
// 16 bytes of weights through the read-only path, not allocated in L1, with an L2 policy
__device__ __forceinline__ uint4 ld_nc_pol(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
// 16 bytes global -> shared through the LSU (L2 only) with an L2 policy; this thread's copies since the last commit as
// one group; the wait until at most N of its groups are still in flight
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
// bytes into L2 with the default eviction priority (read by this and other CTAs' copies a while later)
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// e2m1 codes of two floats (the first in the low nibble), round to nearest even, saturating
__device__ __forceinline__ uint32_t f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t r;
  asm("{\n .reg .b8 q;\n cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;\n cvt.u32.u8 %0, q;\n}" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
// two e4m3 codes (low 16 bits of v, the first in the low byte) as f16x2
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  uint32_t r;
  asm("{\n .reg .b16 q;\n cvt.u16.u32 q, %1;\n cvt.rn.f16x2.e4m3x2 %0, q;\n}" : "=r"(r) : "r"(v));
  return r;
}
// vLLM's NVFP4 block scale (cvt_warp_fp16_to_fp4, gscale = 1 / input_scale): the e4m3 code of gscale * amax / 6 and,
// in out_scale, the factor the 16 values are multiplied with before their e2m1 rounding
__device__ __forceinline__ uint32_t block_scale(float amax, float gscale, float rcp_gscale, float& out_scale) {
  const float sfv = gscale * (amax * rcp_approx(6.0f));
  uint16_t pair;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pair) : "f"(sfv), "f"(sfv));
  const uint32_t code = pair & 0xffu;
  const float stored = __half2float(__ushort_as_half(static_cast<unsigned short>(e4m3x2_to_f16x2(code) & 0xffffu)));
  out_scale = stored != 0.f ? rcp_approx(stored * rcp_gscale) : 0.f;
  return code;
}
// a router logit (a bf16 value) and its expert id as one key: the largest key is the largest logit and, among equal
// logits, the lowest id
__device__ __forceinline__ uint32_t logit_key(float v, int idx) {
  const uint32_t bits = __bfloat16_as_ushort(__float2bfloat16(v));
  const uint32_t ord = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits | 0x8000u);
  return (ord << 16) | static_cast<uint32_t>(NEXP - 1 - idx);
}
__device__ __forceinline__ float key_logit(uint32_t ord) {
  const uint32_t bits = (ord & 0x8000u) ? (ord & 0x7fffu) : (~ord & 0xffffu);
  return __uint_as_float(bits << 16);
}
// x / (1 + exp(-x)) as vLLM's SiluAndMul computes it
__device__ __forceinline__ float silu_exact(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_fast(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

// The routing tables every CTA builds for itself in shared memory
struct Route {
  float* sel_v;    // [8][8] selected logits (prologue only)
  unsigned* bm;    // [8] bitmap of the selected experts (prologue only)
  int* base;       // [8] exclusive scan of the bitmap's popcounts (prologue only)
  int* sel_e;      // [8][8] selected expert ids
  float* sel_w;    // [8][8] their softmax weights
  int* ulist;      // [64] distinct experts, ascending
  int* U;
};

// The shared expert's down projection of this CTA's m16 tiles (blockIdx.x + i gridDim.x) by NSW warps (warp index sw,
// sync() their barrier), times each token's sigmoid gate, into shared32; K = 512 split over the warps in steps of 32 k
// (lane (g, t): the k 8 t .. 8 t + 7 of rows g, g + 8 and of token g of the SwiGLU output)
// (Scratch: the generation's, whose sg_logit and h_se it reads and whose shared32 it writes)
template <int NSW, typename Scratch, typename Sync>
__device__ __forceinline__ void shared_down(const MoeW& W, Scratch* S, int T, float* red, int sw, int lane, uint64_t pol,
                                            Sync sync) {
  constexpr int KW = MOE_INTER / NSW, STEPS = KW / 32;
  static_assert(STEPS * 32 * NSW == MOE_INTER && NSW * 32 >= 128, "shared down split");
  const int g = lane >> 2, t = lane & 3, ts = sw * 32 + lane;
  float gate = 0.f;
  if (ts < 128) {  // the token of this thread's output: tok = 2 (l & 3) + (i & 1), i = ts >> 5
    const float sg = __ldcg(&S->sg_logit[2 * (lane & 3) + ((ts >> 5) & 1)]);
    gate = bfr(1.0f / (1.0f + expf(-sg)));  // bf16 sigmoid of the bf16 logit
  }
  for (int mt = blockIdx.x; mt < SE_MTILES; mt += gridDim.x) {
    uint4 sa[STEPS][2], xh[STEPS];
#pragma unroll
    for (int bi = 0; bi < STEPS; ++bi) {
      const size_t off = static_cast<size_t>(KW) * sw + 32 * bi + 8 * t;
      sa[bi][0] = ld_nc_pol(W.se_down + static_cast<size_t>(16 * mt + g) * MOE_INTER + off, pol);
      sa[bi][1] = ld_nc_pol(W.se_down + static_cast<size_t>(16 * mt + g + 8) * MOE_INTER + off, pol);
      xh[bi] = g < T ? __ldcg(reinterpret_cast<const uint4*>(S->h_se + static_cast<size_t>(g) * MOE_INTER + off))
                     : make_uint4(0, 0, 0, 0);
    }
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int bi = 0; bi < STEPS; ++bi) {
      const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&sa[bi][0]);
      const uint32_t* r8 = reinterpret_cast<const uint32_t*>(&sa[bi][1]);
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xh[bi]);
      mma_bf16(c0, r0[0], r8[0], r0[1], r8[1], xw[0], xw[1]);
      mma_bf16(c1, r0[2], r8[2], r0[3], r8[3], xw[2], xw[3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[(sw * 4 + i) * 32 + lane] = c0[i] + c1[i];
    sync();

    if (ts < 128) {
      const int i = ts >> 5, l = ts & 31;
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NSW; ++w) sum += red[(w * 4 + i) * 32 + l];
      const int row = 16 * mt + (l >> 2) + 8 * (i >> 1), tok = 2 * (l & 3) + (i & 1);
      if (tok < T) S->shared32[row * TMAX + tok] = bfr(gate * bfr(sum));  // bf16 down output, bf16 product with the gate
    }
    sync();
  }
}

// A CTA's wait, polled by its thread 0, until count reaches goal (and other, given one, second_goal): false once the
// grid's error word is set, which a wait longer than Q4_HANDOFF_TIMEOUT_NS sets itself
__device__ __forceinline__ bool wait_count(const uint32_t* count, uint32_t goal, const uint32_t* other = nullptr,
                                           uint32_t second_goal = 0) {
  bool failed = false;
  if (threadIdx.x == 0) {
    uint64_t start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (uint32_t spins = 1; ld_acquire_u32(count) < goal || (other && ld_acquire_u32(other) < second_goal); ++spins) {
      if (spins % HANDOFF_ERROR_POLL_INTERVAL == 0) {
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start >= Q4_HANDOFF_TIMEOUT_NS) atomicCAS(&g_q4_sync.error, 0u, 1u);
        failed = ld_acquire_u32(&g_q4_sync.error) != 0;
        if (failed) break;
        __nanosleep(HANDOFF_BACKOFF_NS);
      }
    }
  }
  return !__syncthreads_or(failed);
}

}  // namespace q4_moe
