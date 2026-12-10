#pragma once
#include "../../../common/csrc/moe_common.cuh"

// The MoE block of SM120 / SM121 as phases of the step kernel, act.u_moe [8][2048] to act.B_moe over
// scratch[SCR_MOE]'s Scratch: the router and the shared expert's SwiGLU (PH_MOE_ROUTER), the top-8 NVFP4 routed
// experts (PH_MOE_EXPERTS), their sum (PH_MOE_ROUND). The experts read vLLM's NVFP4 tensors in place.

namespace q4_moe {

constexpr int ROUTER_ROWS = 16, SE_PAIRS = ROUTER_ROWS / 2;
constexpr int ROUTER_JOBS = NEXP / ROUTER_ROWS;
constexpr int SE_JOBS = MOE_INTER / SE_PAIRS;       // gate and up rows of the same intermediate indices
constexpr int JOBS = ROUTER_JOBS + 1 + SE_JOBS;  // + the shared expert gate's row

struct alignas(256) Scratch {
  float logit[TMAX * NEXP];        // router logits [token][256] (bf16 values)
  float sg_logit[TMAX];            // shared expert gate logit (bf16 values)
  uint32_t work;                   // the next chunk of the experts phase
  uint32_t pad[3];                 // h_se, y32 and shared32 at 16-byte offsets
  uint16_t h_se[TMAX * MOE_INTER]; // the shared expert's SwiGLU output, bf16 bits [token][512]
  float y32[HID * TMAX];           // the routed experts' weighted sum [row][token]
  float shared32[HID * TMAX];      // gated shared expert output (bf16 values) [row][8 tokens]
  struct {
    uint32_t router, experts[2], finished;
  } whole;  // Zeroed with the allocation and reset by the last CTA through each whole phase.
};
static_assert(offsetof(Scratch, h_se) % 16 == 0 && offsetof(Scratch, y32) % 16 == 0, "16-byte vector accesses");
static_assert(offsetof(Scratch, shared32) % 16 == 0 && offsetof(Scratch, logit) % 16 == 0, "16-byte vector accesses");
constexpr size_t SCRATCH_BYTES = sizeof(Scratch);
static_assert(SCRATCH_BYTES == ((offsetof(Scratch, whole) + 255) / 256) * 256);

__device__ __forceinline__ Scratch* scratch_of(const StepArgs& a) { return reinterpret_cast<Scratch*>(a.scratch[SCR_MOE]); }

// ---------------------------------------------------------------------------------------------------- router phase
// 16 bf16 weight rows (rows g and g + 8 of every lane, nullptr: zeros) against the token columns of x over K = 2048:
// warp w takes k 128 w .. 128 w + 127 as 4 steps of 32 k, lane (g, t) the 8 consecutive k 8 t .. 8 t + 7 of a step of
// rows g, g + 8 and token g (the MMA's k positions are a permutation of the k, the same for A and B)
__device__ __forceinline__ void gemv16(const bf16* row0, const bf16* row1, const bf16* x, int T, int warp, int g, int t,
                                       uint64_t pol, float (&c)[4]) {
  constexpr int KW = HID / NW, STEPS = KW / 32;
  const uint4 zero = make_uint4(0, 0, 0, 0);
  uint4 ra[STEPS][2], xv[STEPS];
#pragma unroll
  for (int bi = 0; bi < STEPS; ++bi) {
    const size_t off = static_cast<size_t>(KW) * warp + 32 * bi + 8 * t;
    ra[bi][0] = row0 != nullptr ? ld_nc_pol(row0 + off, pol) : zero;
    ra[bi][1] = row1 != nullptr ? ld_nc_pol(row1 + off, pol) : zero;
    xv[bi] = g < T ? __ldcg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(g) * HID + off)) : zero;
  }
  float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int bi = 0; bi < STEPS; ++bi) {
    const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&ra[bi][0]);
    const uint32_t* r8 = reinterpret_cast<const uint32_t*>(&ra[bi][1]);
    const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[bi]);
    mma_bf16(c0, r0[0], r8[0], r0[1], r8[1], xw[0], xw[1]);
    mma_bf16(c1, r0[2], r8[2], r0[3], r8[3], xw[2], xw[3]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = c0[i] + c1[i];
}

__device__ __noinline__ void phase_router(const StepArgs& a, int layer, PhaseSmem ps) {
  const MoeW& W = a.layers[layer].moe;
  Scratch* S = scratch_of(a);
  const bf16* x = a.act.u_moe;
  const int T = __ldcg(&a.in->T);
  float(*red)[4][32] = reinterpret_cast<float(*)[4][32]>(ps.base);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint64_t pol = pol_evict_first();

  // the experts phase's shared-expert down rows of this CTA (they depend on nothing) into L2
  if (tid == 0) {
    for (int mt = blockIdx.x; mt < SE_MTILES; mt += gridDim.x) {
      prefetch_l2(W.se_down + static_cast<size_t>(16) * mt * MOE_INTER, 16 * MOE_INTER * sizeof(bf16));
    }
  }
  // the accumulator and the chunk counter of the experts phase (the hand-off orders these before its adds)
  for (int i = blockIdx.x * NT + tid; i < HID * TMAX / 4; i += gridDim.x * NT) {
    reinterpret_cast<float4*>(S->y32)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  if (blockIdx.x == 0 && tid == 0) S->work = 0u;
  for (int job = blockIdx.x; job < JOBS; job += gridDim.x) {
    const bf16 *r0 = nullptr, *r1 = nullptr;
    const int se = job - ROUTER_JOBS - 1;
    if (job < ROUTER_JOBS) {
      r0 = W.router + static_cast<size_t>(16 * job + g) * HID;
      r1 = W.router + static_cast<size_t>(16 * job + 8 + g) * HID;
    } else if (se < 0) {
      r0 = g == 0 ? W.sg : nullptr;
    } else {
      r0 = W.se_gate_up + static_cast<size_t>(8 * se + g) * HID;
      r1 = W.se_gate_up + static_cast<size_t>(MOE_INTER + 8 * se + g) * HID;
    }
    float c[4];
    gemv16(r0, r1, x, T, warp, g, t, pol, c);
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][i][lane] = c[i];
    __syncthreads();

    if (se < 0 && tid < 128) {  // c0..c3: rows g, g + 8 (i >> 1) of tokens 2 t, 2 t + 1 (i & 1)
      const int i = tid >> 5, l = tid & 31;
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) sum += red[w][i][l];
      const int row = (l >> 2) + 8 * (i >> 1), tok = 2 * (l & 3) + (i & 1);
      if (tok < T) {
        if (job < ROUTER_JOBS) {
          S->logit[tok * NEXP + 16 * job + row] = bfr(sum);  // vLLM's GateLinear: bf16 logits
        } else if (row == 0) {
          S->sg_logit[tok] = bfr(sum);
        }
      }
    } else if (se >= 0 && tid < 64) {  // c0, c1: gate of index g; c2, c3: up
      const int l = tid >> 1, h = tid & 1;
      float sgate = 0.f, sup = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        sgate += red[w][h][l];
        sup += red[w][2 + h][l];
      }
      const int idx = 8 * se + (l >> 2), tok = 2 * (l & 3) + h;
      // vLLM's bf16 shared expert: bf16 gate/up outputs, bf16(bf16(silu(gate)) * up)
      if (tok < T) S->h_se[tok * MOE_INTER + idx] = __bfloat16_as_ushort(f2b(bfr(silu_exact(bfr(sgate))) * bfr(sup)));
    }
    __syncthreads();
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

  if (tid < WORDS) r.bm[tid] = 0u;
  if (warp < T) {
    const float4* lp = reinterpret_cast<const float4*>(S->logit + warp * NEXP + PER_LANE * lane);
    const float4 l0 = __ldcg(lp), l1 = __ldcg(lp + 1);
    const float lv[PER_LANE] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    uint32_t ck[PER_LANE];
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) ck[j] = logit_key(lv[j], PER_LANE * lane + j);
#pragma unroll 1
    for (int k = 0; k < TOPK; ++k) {
      uint32_t lk = 0u;
#pragma unroll
      for (int j = 0; j < PER_LANE; ++j) lk = max(lk, ck[j]);
      const uint32_t gk = __reduce_max_sync(0xffffffffu, lk);
      const int idx = NEXP - 1 - static_cast<int>(gk & 0xffffu);
      const int own = (lane == idx / PER_LANE) ? (idx % PER_LANE) : -1;  // a mask, not an indexed store: keys stay in registers
#pragma unroll
      for (int j = 0; j < PER_LANE; ++j) ck[j] &= (j == own) ? 0u : 0xffffffffu;
      if (lane == 0) {
        r.sel_e[warp * TOPK + k] = idx;
        r.sel_v[warp * TOPK + k] = key_logit(gk >> 16);
      }
    }
    __syncwarp();
    if (lane < TOPK) {
      const float m = r.sel_v[warp * TOPK];
      float sum = 0.f, mine = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const float e = expf(r.sel_v[warp * TOPK + k] - m);
        sum += e;
        mine = k == lane ? e : mine;
      }
      r.sel_w[warp * TOPK + lane] = __fdiv_rn(mine, sum);
    }
  }
  sync();

  if (tid < T * TOPK) atomicOr(&r.bm[r.sel_e[tid] >> 5], 1u << (r.sel_e[tid] & 31));
  sync();

  if (warp == 0) {
    const int cnt = lane < WORDS ? __popc(r.bm[lane]) : 0;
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

#ifndef Q4_PACE_LEAD
#error "Q4_PACE_LEAD is the stages ahead a producer prefetches an expert's down rows into L2 (extension.py PACE_LEAD)"
#endif

// SM120 / SM121, vLLM's tensors in place through mma_nvf4. A chunk (u, c) is expert ulist[u]'s intermediate indices
// 128 c .. 128 c + 127, claimed from Scratch::work and streamed as 32 gate / up stages, then 16 down stages. Warps 0..7
// consume a stage's m16 tiles, warps 8..11 produce and prefetch into L2, warps 12..15 run the shared expert's down.
namespace nvf4 {
constexpr int NSLOT = 4;
constexpr uint32_t ROWS = 128;                       // weight rows of a stage
constexpr uint32_t ROW_BYTES = 64;                   // 128 e2m1 values of a row
constexpr uint32_t ROW_PITCH = 80;                   // padded: 8 consecutive rows start in distinct bank groups
constexpr uint32_t ATOM_BYTES = 512;                 // swizzle_blockscale atom: [32 rows][4 quarters][4 k16 blocks]
constexpr uint32_t SF_OFF = ROWS * ROW_PITCH;        // the stage's 2 scale atoms after its rows
constexpr uint32_t SF_BYTES = 2 * ATOM_BYTES;
constexpr uint32_t SLOT_BYTES = SF_OFF + SF_BYTES;
constexpr int CHUNKS = MOE_INTER / ROWS;             // chunks of an expert
constexpr int KSLICES = HID / 128;                   // K slices of a gate/up row
constexpr int G_STAGES = 2 * KSLICES;
constexpr int D_STAGES = HID / ROWS;
constexpr int CHUNK_STAGES = G_STAGES + D_STAGES;
constexpr int DOWN_PREFETCH_STAGES = Q4_PACE_LEAD;    // a producer prefetches the down stage this many stages ahead
constexpr int CONSUMERS = ROWS / 16;                 // warps 0..7
constexpr int PROD_WARP0 = CONSUMERS, PROD_WARPS = 4;  // warps 8..11
constexpr int PROD_THREADS = PROD_WARPS * 32;
constexpr int PIECES = ROWS * ROW_BYTES / 16 / PROD_THREADS;  // 16-byte row pieces a producer thread copies per stage
constexpr int LAG = 2;  // a producer releases a stage once its copies landed, LAG stages later (LAG < NSLOT)
static_assert(LAG < NSLOT, "a stage's release must not wait for a slot its own consumers hold");
constexpr int SE_WARP0 = 12, SE_WARPS = NW - SE_WARP0;
constexpr uint32_t W13_ROWS = 2 * MOE_INTER, W13_ROW_BYTES = HID / 2, W13_ATOMS = HID / 64;
constexpr uint32_t W2_ROW_BYTES = MOE_INTER / 2, W2_ATOMS = MOE_INTER / 64;
constexpr uint32_t XQ_CHUNK = TMAX * 128;            // x as NVFP4 per 256 k: [token][128 bytes], 16-byte unit u at u ^ token
constexpr uint32_t XS_CHUNK = TMAX * 16;             // its scales per 256 k: [token][16]

constexpr uint32_t OFF_RING = 0;
constexpr uint32_t OFF_XQ = OFF_RING + NSLOT * SLOT_BYTES;
constexpr uint32_t OFF_XS = OFF_XQ + (HID / 256) * XQ_CHUNK;
constexpr uint32_t OFF_HQ = OFF_XS + (HID / 256) * XS_CHUNK;  // a chunk's SwiGLU output as NVFP4: [token][128 bytes] (64 used)
constexpr uint32_t OFF_HS = OFF_HQ + TMAX * 128;              // its scales [token][8]
constexpr uint32_t OFF_SER = OFF_HS + TMAX * 8;               // the shared down's partial sums [4 warps][4][32]
constexpr uint32_t OFF_SELW = OFF_SER + SE_WARPS * 4 * 32 * 4;
constexpr uint32_t OFF_SELE = OFF_SELW + MAXU * 4;
constexpr uint32_t OFF_ULIST = OFF_SELE + MAXU * 4;
constexpr uint32_t OFF_BAR = OFF_ULIST + MAXU * 4;            // full[NSLOT], empty[NSLOT]
constexpr uint32_t OFF_DESC = OFF_BAR + 2 * NSLOT * 8;        // the chunk a slot starts (-1: no more)
constexpr uint32_t OFF_U = OFF_DESC + NSLOT * 4;
constexpr uint32_t OFF_CLAIM = OFF_U + 8;                     // the producers' claimed chunks, by claim parity
constexpr uint32_t SMEM_BYTES = OFF_U + 16;
static_assert(SMEM_BYTES <= 64 * 1024 && SMEM_BYTES <= PHASE_SMEM_BYTES, "the SM120/SM121 experts phase fits 64 KB");
static_assert(OFF_XQ % 16 == 0 && OFF_HQ % 16 == 0 && OFF_BAR % 8 == 0 && SLOT_BYTES % 16 == 0, "alignment");
// the routing's prologue tables live in the ring (free until the producer's first copy, after BAR_LIST)
constexpr uint32_t OFF_SELV = OFF_RING, OFF_BM = OFF_SELV + MAXU * 4, OFF_BASE = OFF_BM + 32;

// x [token][2048] bf16 as NVFP4 B operands (consumer warps): vLLM's activation quantisation with input scale a13
__device__ __forceinline__ void quantize_x(const bf16* x, int T, float a13, uint8_t* xq, uint8_t* xs, int ctid) {
  const float gs = __frcp_rn(a13), rgs = rcp_approx(gs);
  constexpr int BLOCKS = HID / 16;
  for (int idx = ctid; idx < TMAX * BLOCKS; idx += CONSUMERS * 32) {
    const int tok = idx / BLOCKS, b16 = idx % BLOCKS;
    uint4 w0 = make_uint4(0, 0, 0, 0), w1 = w0;
    if (tok < T) {
      const uint4* p = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * HID + 16 * b16);
      w0 = __ldcg(p);
      w1 = __ldcg(p + 1);
    }
    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float f[16], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      f[2 * i] = __uint_as_float(wv[i] << 16);
      f[2 * i + 1] = __uint_as_float(wv[i] & 0xffff0000u);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    float os;
    const uint32_t sf = block_scale(amax, gs, rgs, os);
    uint32_t q[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i >> 2] |= f32x2_to_e2m1x2(f[2 * i] * os, f[2 * i + 1] * os) << (8 * (i & 3));
    const int ch = b16 >> 4, i16 = b16 & 15;
    *reinterpret_cast<uint2*>(xq + ch * XQ_CHUNK + tok * 128 + (((i16 >> 1) ^ tok) << 4) + (i16 & 1) * 8) = make_uint2(q[0], q[1]);
    xs[ch * XS_CHUNK + tok * 16 + i16] = static_cast<uint8_t>(sf);
  }
}

// one stage's MMAs of a warp: its m16 tile of the slot's 128 rows (a_off: this lane's ldmatrix row, sfa_off: its scale
// word) x 2 steps of 64 k against B (bq: 8 token rows of 128 bytes in the B swizzle, units ub .. ub + 3; bs: token g's
// scale words of the 2 steps)
__device__ __forceinline__ void stage_mma(uint32_t slot, uint32_t a_off, uint32_t sfa_off, uint32_t bq, uint32_t ub,
                                          uint32_t bs, int lane, float (&acc)[4]) {
  const uint32_t r = lane & 7, bhi = (lane >> 3) & 1, ahi = lane >> 4;
#pragma unroll
  for (uint32_t s = 0; s < 2; ++s) {
    uint32_t b[2], av[4], sfa, sfb;
    ldsm_x2(b, bq + r * 128 + (((ub + 2 * s + bhi) ^ r) << 4));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sfb) : "r"(bs + s * 4));
    ldsm_x4(av, slot + a_off + ((2 * s + ahi) << 4));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sfa) : "r"(slot + sfa_off + s * ATOM_BYTES));
    mma_nvf4(acc, av, b, sfa, sfb);
  }
}

__device__ __forceinline__ void experts(const StepArgs& a, int layer, PhaseSmem ps) {
  const MoeW& W = a.layers[layer].moe;
  Scratch* S = scratch_of(a);
  const int T = __ldcg(&a.in->T);
  uint8_t* sm = ps.base;
  const uint32_t sb = smem_u32(sm);
  const uint32_t full0 = sb + OFF_BAR, empty0 = full0 + NSLOT * 8;
  volatile int* desc = reinterpret_cast<volatile int*>(sm + OFF_DESC);
  const Route r{reinterpret_cast<float*>(sm + OFF_SELV), reinterpret_cast<unsigned*>(sm + OFF_BM),
                reinterpret_cast<int*>(sm + OFF_BASE), reinterpret_cast<int*>(sm + OFF_SELE),
                reinterpret_cast<float*>(sm + OFF_SELW), reinterpret_cast<int*>(sm + OFF_ULIST),
                reinterpret_cast<int*>(sm + OFF_U)};
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint64_t pol = pol_evict_first();

  if (warp < CONSUMERS) {
    route(S, T, r, [] { named_sync(BAR_ROUTE, ROUTE_WARPS * 32); });
    named_sync(BAR_LIST, (CONSUMERS + PROD_WARPS) * 32);
    quantize_x(a.act.u_moe, T, __ldg(W.a13_scale + r.ulist[0]), sm + OFF_XQ, sm + OFF_XS, tid);
    named_sync(BAR_ROUTE, CONSUMERS * 32);
    float cur_a13 = __ldg(W.a13_scale + r.ulist[0]);

    const int w = warp;
    const uint32_t a_off = (16 * w + (lane & 7) + 8 * ((lane >> 3) & 1)) * ROW_PITCH;  // ldmatrix row of this lane
    const int srow = 16 * w + g + 8 * (t & 1);  // sfa: lane 4 g holds row g's scales, lane 4 g + 1 row g + 8's
    const uint32_t sfa_off = SF_OFF + (srow & 31) * 16 + ((srow >> 5) & 3) * 4;
    const int h4 = t >> 1, odd = t & 1;
    const uint32_t xq = sb + OFF_XQ, xs = sb + OFF_XS, hq = sb + OFF_HQ, hs = sb + OFF_HS;
    int seq = 0;
    for (;;) {
      mbar_wait(full0 + 8 * (seq % NSLOT), (seq / NSLOT) & 1);
      const int chunk = desc[seq % NSLOT];
      if (chunk < 0) break;
      const int e = r.ulist[chunk / CHUNKS];
      const float a13 = __ldg(W.a13_scale + e);
      if (a13 != cur_a13) {  // the activation is quantised with each expert's input scale
        named_sync(BAR_ROUTE, CONSUMERS * 32);
        quantize_x(a.act.u_moe, T, a13, sm + OFF_XQ, sm + OFF_XS, tid);
        named_sync(BAR_ROUTE, CONSUMERS * 32);
        cur_a13 = a13;
      }

      // gate and up of this warp's 16 intermediate indices (rows g, g + 8; tokens 2 t, 2 t + 1)
      float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
      for (int kc = 0; kc < KSLICES; ++kc) {
        const uint32_t bq = xq + (kc >> 1) * XQ_CHUNK, ub = 4 * (kc & 1);
        const uint32_t bs = xs + (kc >> 1) * XS_CHUNK + g * 16 + 8 * (kc & 1);
#pragma unroll
        for (int m = 0; m < 2; ++m, ++seq) {
          const uint32_t slot = seq % NSLOT;
          if (kc + m > 0) mbar_wait(full0 + 8 * slot, (seq / NSLOT) & 1);
          stage_mma(sb + OFF_RING + slot * SLOT_BYTES, a_off, sfa_off, bq, ub, bs, lane, m == 0 ? ag : au);
          mbar_arrive(empty0 + 8 * slot);
        }
      }

      // SwiGLU; per token the warp's 16 indices are one NVFP4 block of the down projection's activation
      const float a2 = __ldg(W.a2_scale + e);
      const float al13 = __ldg(W.w13_scale_2 + e) * a13, gs2 = __frcp_rn(a2), rgs2 = rcp_approx(gs2);
      float hv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) hv[i] = silu_fast(ag[i] * al13) * (au[i] * al13);
      float am0 = fmaxf(fabsf(hv[0]), fabsf(hv[2])), am1 = fmaxf(fabsf(hv[1]), fabsf(hv[3]));
#pragma unroll
      for (int off = 4; off < 32; off <<= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
      }
      float os0, os1;
      const uint32_t sf0 = block_scale(am0, gs2, rgs2, os0), sf1 = block_scale(am1, gs2, rgs2, os1);
      const float v[4] = {hv[0] * os0, hv[1] * os1, hv[2] * os0, hv[3] * os1};
      float p[4];  // rows g + 1, g + 9 (lane + 4): the high nibbles of the even rows' bytes
#pragma unroll
      for (int i = 0; i < 4; ++i) p[i] = __shfl_down_sync(0xffffffffu, v[i], 4);
      named_sync(BAR_ROUTE, CONSUMERS * 32);  // the previous chunk's down stages are done with hq / hs
      if ((g & 1) == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int tok = 2 * t + (i & 1), b = 8 * w + (g >> 1) + 4 * (i >> 1);
          sm[OFF_HQ + tok * 128 + (((b >> 4) ^ tok) << 4) + (b & 15)] = static_cast<uint8_t>(f32x2_to_e2m1x2(v[i], p[i]));
        }
      }
      if (g == 0) {
        sm[OFF_HS + (2 * t) * 8 + w] = static_cast<uint8_t>(sf0);
        sm[OFF_HS + (2 * t + 1) * 8 + w] = static_cast<uint8_t>(sf1);
      }
      named_sync(BAR_ROUTE, CONSUMERS * 32);

      // the router weights of tokens 4 h4 .. 4 h4 + 3 for this expert, times the down projection's global scale
      const float al2 = __ldg(W.w2_scale_2 + e) * a2;
      float wt[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tok = 4 * h4 + i;
        float wv = 0.f;
        if (tok < T) {
#pragma unroll
          for (int k = 0; k < TOPK; ++k) wv = r.sel_e[tok * TOPK + k] == e ? r.sel_w[tok * TOPK + k] : wv;
        }
        wt[i] = wv * al2;
      }
      const bool any = wt[0] != 0.f || wt[1] != 0.f || wt[2] != 0.f || wt[3] != 0.f;

      // down: 16 stages of 128 output rows; lanes (t, t ^ 1) swap so that each holds four tokens of one row
      for (int d = 0; d < D_STAGES; ++d, ++seq) {
        const uint32_t slot = seq % NSLOT;
        mbar_wait(full0 + 8 * slot, (seq / NSLOT) & 1);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        stage_mma(sb + OFF_RING + slot * SLOT_BYTES, a_off, sfa_off, hq, 0, hs + g * 8, lane, acc);
        mbar_arrive(empty0 + 8 * slot);
        const float send0 = odd ? acc[0] : acc[2], send1 = odd ? acc[1] : acc[3];
        const float recv0 = __shfl_xor_sync(0xffffffffu, send0, 1), recv1 = __shfl_xor_sync(0xffffffffu, send1, 1);
        const float4 out = odd ? make_float4(wt[0] * recv0, wt[1] * recv1, wt[2] * acc[2], wt[3] * acc[3])
                               : make_float4(wt[0] * acc[0], wt[1] * acc[1], wt[2] * recv0, wt[3] * recv1);
        const int row = ROWS * d + 16 * w + g + 8 * odd;
        if (any) atomicAdd(reinterpret_cast<float4*>(S->y32 + static_cast<size_t>(row) * TMAX + 4 * h4), out);
      }
    }
  } else if (warp < PROD_WARP0 + PROD_WARPS) {
    const int ptid = tid - PROD_WARP0 * 32;
    if (ptid == 0) {  // full: each producer's arrival once its copies landed (producer 0's also releases the descriptor);
      // empty: each consumer's after its reads
      for (int i = 0; i < 2 * NSLOT; ++i) mbar_init(full0 + 8 * i, i < NSLOT ? PROD_THREADS : CONSUMERS * 32);
      mbar_fence_init();
    }
    named_sync(BAR_LIST, (CONSUMERS + PROD_WARPS) * 32);
    const int nchunks = CHUNKS * *r.U;
    const int gate_blk = W.w13_up_first ? CHUNKS : 0, up_blk = W.w13_up_first ? 0 : CHUNKS;
    volatile int* claim = reinterpret_cast<volatile int*>(sm + OFF_CLAIM);
    int seq = 0;
    for (int k = 0;; ++k) {
      if (ptid == 0) claim[k & 1] = static_cast<int>(atomicAdd(&S->work, 1u));
      named_sync(BAR_PROD, PROD_THREADS);
      const int chunk = claim[k & 1];
      if (chunk >= nchunks) {  // the last LAG stages' releases, then the end marker
        cp_async_wait<0>();
        for (int st = seq < LAG ? 0 : seq - LAG; st < seq; ++st) mbar_arrive(full0 + 8 * (st % NSLOT));
        const int slot = seq % NSLOT;
        if (seq >= NSLOT) mbar_wait(empty0 + 8 * slot, ((seq / NSLOT) - 1) & 1);
        if (ptid == 0) desc[slot] = -1;
        mbar_arrive(full0 + 8 * slot);
        break;
      }
      const int e = r.ulist[chunk / CHUNKS], c = chunk % CHUNKS;
      // the chunk's gate and up blocks (128 contiguous rows each) and their scale blocks into L2 as four sequential
      // streams: the gate/up stages read them 64 bytes a row, an order that would cost the DRAM most of its pages
      if (ptid < 2) {
        const int blk = (ptid == 0 ? gate_blk : up_blk) + c;
        prefetch_l2(W.w13_weight + (static_cast<size_t>(e) * W13_ROWS + blk * ROWS) * W13_ROW_BYTES, ROWS * W13_ROW_BYTES);
        prefetch_l2(W.w13_scale + (static_cast<size_t>(e) * (W13_ROWS / ROWS) + blk) * W13_ATOMS * ATOM_BYTES,
                    W13_ATOMS * ATOM_BYTES);
      }
      for (int st = 0; st < CHUNK_STAGES; ++st, ++seq) {
        const int slot = seq % NSLOT;
        const uint32_t dst = sb + OFF_RING + slot * SLOT_BYTES;
        if (seq >= NSLOT) mbar_wait(empty0 + 8 * slot, ((seq / NSLOT) - 1) & 1);
        if (ptid == 0 && st == 0) desc[slot] = chunk;
        // stage st's rows (each `pitch` bytes apart, 64 bytes each) and its 2 scale atoms
        const uint8_t *rows, *sf;
        uint32_t pitch;
        if (st < G_STAGES) {
          const int kc = st >> 1, blk = ((st & 1) ? up_blk : gate_blk) + c;
          rows = W.w13_weight + (static_cast<size_t>(e) * W13_ROWS + blk * ROWS) * W13_ROW_BYTES + kc * ROW_BYTES;
          pitch = W13_ROW_BYTES;
          sf = W.w13_scale + ((static_cast<size_t>(e) * (W13_ROWS / ROWS) + blk) * W13_ATOMS + 2 * kc) * ATOM_BYTES;
        } else {
          const int d = st - G_STAGES;
          rows = W.w2_weight + (static_cast<size_t>(e) * HID + d * ROWS) * W2_ROW_BYTES + c * ROW_BYTES;
          pitch = W2_ROW_BYTES;
          sf = W.w2_scale + ((static_cast<size_t>(e) * (HID / ROWS) + d) * W2_ATOMS + 2 * c) * ATOM_BYTES;
        }
#pragma unroll
        for (int i = 0; i < PIECES; ++i) {
          const int piece = ptid + PROD_THREADS * i, row = piece / (ROW_BYTES / 16), part = piece % (ROW_BYTES / 16);
          cp_async_16(dst + row * ROW_PITCH + part * 16, rows + static_cast<size_t>(row) * pitch + part * 16, pol);
        }
        if (ptid < static_cast<int>(SF_BYTES / 16)) cp_async_16(dst + SF_OFF + ptid * 16, sf + ptid * 16, pol);
        cp_async_commit();
        if (seq >= LAG) {
          cp_async_wait<LAG>();
          mbar_arrive(full0 + 8 * ((seq - LAG) % NSLOT));
        }
        // a down stage DOWN_PREFETCH_STAGES stages ahead: its 128 whole rows (the expert's 4 chunks read them) and scale block
        const int pf = st + DOWN_PREFETCH_STAGES - G_STAGES;
        // All four chunks read different columns of these same rows. Their first chunk prefetches the full rows.
        if (ptid == 0 && c == 0 && pf >= 0 && pf < D_STAGES) {
          prefetch_l2(W.w2_weight + (static_cast<size_t>(e) * HID + pf * ROWS) * W2_ROW_BYTES, ROWS * W2_ROW_BYTES);
          prefetch_l2(W.w2_scale + (static_cast<size_t>(e) * (HID / ROWS) + pf) * W2_ATOMS * ATOM_BYTES, W2_ATOMS * ATOM_BYTES);
        }
      }
    }
  } else if (warp >= SE_WARP0) {
    shared_down<SE_WARPS>(W, S, T, reinterpret_cast<float*>(sm + OFF_SER), warp - SE_WARP0, lane, pol,
                          [] { named_sync(BAR_SE, SE_WARPS * 32); });
  }

  __syncthreads();
  if (tid == 0) {
    for (int i = 0; i < 2 * NSLOT; ++i) mbar_inval(full0 + 8 * i);
  }
}
}  // namespace nvf4

__device__ __noinline__ void phase_experts(const StepArgs& a, int layer, PhaseSmem ps) {
  nvf4::experts(a, layer, ps);
}

// ---------------------------------------------------------------------------------------------------- round phase
// act.B_moe[tok][row] = bf16(bf16(y32) + shared32): vLLM's routed and shared outputs are bf16 each, added in bf16
__device__ __forceinline__ void round_tiles(const StepArgs& a, unsigned blocks) {
  const Scratch* S = scratch_of(a);
  const int T = __ldcg(&a.in->T);
  constexpr int ROWS = 16;
  using WarpTile = bf16[TMAX][ROWS];
  static_assert(NW * sizeof(WarpTile) <= PHASE_SMEM_BYTES);
  const int lane = threadIdx.x % WARP_LANES, warp = threadIdx.x / WARP_LANES;
  auto& tile = reinterpret_cast<WarpTile*>(g_q4_smem + PHASE_BEGIN)[warp];
  for (int mt = blockIdx.x + warp * blocks; mt < HID / ROWS; mt += NW * blocks) {
    const int base = mt * ROWS;
    const int vector = base * (TMAX / 4) + lane;
    const float4 y = __ldcg(reinterpret_cast<const float4*>(S->y32) + vector);
    const float4 sh = __ldcg(reinterpret_cast<const float4*>(S->shared32) + vector);
    const int tok = 4 * (lane & 1), row = lane / 2;
    tile[tok + 0][row] = f2b(bfr(y.x) + sh.x);
    tile[tok + 1][row] = f2b(bfr(y.y) + sh.y);
    tile[tok + 2][row] = f2b(bfr(y.z) + sh.z);
    tile[tok + 3][row] = f2b(bfr(y.w) + sh.w);
    __syncwarp();
    const int output_token = lane / 2;
    if (output_token < T) {
      const int col = (lane % 2) * 8;
      *reinterpret_cast<uint4*>(a.act.B_moe + output_token * HID + base + col) =
          *reinterpret_cast<const uint4*>(&tile[output_token][col]);
    }
    __syncwarp();
  }
}

__device__ __noinline__ void phase_round(const StepArgs& a) {
  round_tiles(a, gridDim.x);
}

__device__ __forceinline__ bool router_ready(const StepArgs& a) {
  auto& sync = scratch_of(a)->whole;
  fence_proxy_async();
  __syncthreads();
  // The first JOBS CTAs also cover every vector of y32 and initialize the work queue.
  static_assert(JOBS * NT * 4 >= HID * TMAX);
  if (threadIdx.x == 0 && blockIdx.x < JOBS) atom_add_acqrel(&sync.router, 1);
  return wait_count(&sync.router, min(gridDim.x, unsigned(JOBS)));
}

__device__ __forceinline__ void experts_ready(const StepArgs& a) {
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
  switch (id) {
    case PH_MOE_ROUTER:
      if (arg == MOE_WHOLE) phase_moe_whole(a, layer, ps);
      else phase_router(a, layer, ps);
      return;
    case PH_MOE_EXPERTS: phase_experts(a, layer, ps); return;
    case PH_MOE_ROUND: phase_round(a); return;
    default: return;
  }
}

}  // namespace q4_moe

#define Q4_MOE_PHASE(id, a, layer, arg, ps) q4_moe::run_phase((id), (a), (layer), (arg), (ps))
#define Q4_SCR_MOE_BYTES q4_moe::SCRATCH_BYTES
