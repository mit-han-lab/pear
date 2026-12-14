#pragma once
#include <cooperative_groups.h>
#include "gemv.cuh"

// Standalone builds and the subsequently included draft head use the same default.
#ifndef Q4_DRAFT_NVFP4
#define Q4_DRAFT_NVFP4 Q4_HAS_MMA_NVF4
#endif

namespace q4_hc {

using namespace q4;

constexpr int HC_XS = HID + 32;        // 2080 bf16 per padded row (4160 B)
constexpr int HC_LS = HC_LOW + 32;     // 288 bf16 per padded low-rank row (576 B)
constexpr int HC_SPLITS = 6;           // round-robin 256-column tiles for the verify projection
constexpr int HC_ATTN = 0, HC_MLP = 1, HC_FINAL = 2;

// Scratch offsets in scratch[SCR_HC] (2 MB)
constexpr size_t SCR_PART = 0;              // float [6 splits][260 rows][8 tokens]
constexpr size_t SCR_LR = 52u << 10;        // reduced bf16 [8][HC_LS], after all six FP32 partial planes
constexpr size_t SCR_XN = 64u << 10;        // bf16 [8][8192] = 131,072 B
constexpr size_t SCR_KV = 256u << 10;       // bf16 [8][10240] = 163,840 B (PLE kv)
constexpr size_t SCR_GATED = 512u << 10;    // bf16 [8][8192] = 131,072 B
constexpr size_t SCR_CONVIN = 768u << 10;   // bf16 [8][8192] = 131,072 B
constexpr size_t SCR_SYNC = 1024u << 10;    // whole-mixer counters and consumer flags
constexpr size_t SCR_GATHER = SCR_SYNC + 4096;  // dequantized PLE rows, shared by CTAs

__device__ __forceinline__ float hc_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hc_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float hc_sigmoid(float x) {
  float e, y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(1.f), "f"(1.f + e));
  return y;
}

__device__ __forceinline__ float2 hc_square_pairs(const uint4 v) {
  const float x0 = hc_lo(v.x), x1 = hc_hi(v.x), x2 = hc_lo(v.y), x3 = hc_hi(v.y);
  const float x4 = hc_lo(v.z), x5 = hc_hi(v.z), x6 = hc_lo(v.w), x7 = hc_hi(v.w);
  return make_float2(fmaf(x0, x0, x2*x2) + fmaf(x4, x4, x6*x6),
                     fmaf(x1, x1, x3*x3) + fmaf(x5, x5, x7*x7));
}
__device__ __forceinline__ float hc_ldcg(const bf16* p) {
  const unsigned short v = __ldcg(reinterpret_cast<const unsigned short*>(p));
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}
struct HcIo {
  int T;
  const bf16* h_in;     // [T][8192] or nullptr when layer 0 embed
  const bf16* embed;    // [248320][2048] when layer 0
  const int32_t* ids;   // [T]
  const bf16* b;        // [T][2048] previous block output or nullptr
  const bf16* j;        // [T][8] previous injection logits
  bf16* h_out;          // [T][8192]
  bf16* xn;             // [T][8192]
  float* part;          // [6][260][8]
  bf16* u;              // [T][2048]
  bf16* j_out;          // [T][8] or nullptr
  bf16* aux_u;          // [T][2048] optional DFlash2 tap (copy of u_attn at layers 20, 24, 28, 32, 36!)
#if Q4_ARCH_SM103
  const float* moe_y32;   // non-null when fusing PH_MOE_ROUND into HC_ATTN/HC_FINAL
  const float* moe_sh32;
#endif
};

__device__ __forceinline__ void hc_bind(const StepArgs& a, int layer, int kind, HcW& w, HcIo& io,
                                        bool fused_moe_round = false) {
  const StepIn& in = *a.in;
  w = (kind == HC_FINAL) ? a.g.final_mixer : (kind == HC_ATTN ? a.layers[layer].attn_hc : a.layers[layer].mlp_hc);
  const int mixer_idx = (kind == HC_FINAL) ? (2 * NLAYER) : (2 * layer + kind);
  uint8_t* sc = reinterpret_cast<uint8_t*>(a.scratch[SCR_HC]);
  io.T = in.T;
  io.h_in = a.act.H[mixer_idx & 1];
  io.embed = nullptr;
  io.ids = nullptr;
  io.b = nullptr;
  io.j = nullptr;
  io.h_out = a.act.H[(mixer_idx + 1) & 1];
  io.xn = reinterpret_cast<bf16*>(sc + SCR_XN);
  io.part = reinterpret_cast<float*>(sc + SCR_PART);
  io.j_out = nullptr;
  io.aux_u = nullptr;
#if Q4_ARCH_SM103
  io.moe_y32 = nullptr;
  io.moe_sh32 = nullptr;
#endif

  const bool moe_in = (kind == HC_FINAL) || (kind == HC_ATTN && layer != 0 && layer != PLE_LAYER);
  if (moe_in) {
    io.b = a.act.B_moe;
    io.j = a.act.J_moe;
#if Q4_ARCH_SM103
    if (fused_moe_round) {
      const uint8_t* msc = reinterpret_cast<const uint8_t*>(a.scratch[SCR_MOE]);
      io.moe_y32 = reinterpret_cast<const float*>(msc + Q4_MOE_Y32_OFF);
      io.moe_sh32 = reinterpret_cast<const float*>(msc + Q4_MOE_SH32_OFF);
    }
#endif
  }
  if (kind == HC_ATTN) {
    if (layer == 0) {
      io.h_in = nullptr;
      io.embed = a.g.embed_tokens;
      io.ids = in.ids;
    }
    io.u = a.act.u_attn;
    io.j_out = a.act.J_attn;
    const int slot = aux_slot(layer);
    if (slot >= 0 && a.act.aux) {
      io.aux_u = a.act.aux + static_cast<size_t>(slot) * TMAX * HID;
    }
  } else if (kind == HC_MLP) {
    io.b = a.act.B_attn;
    io.j = a.act.J_attn;
    io.u = a.act.u_moe;
    io.j_out = a.act.J_moe;
  } else {
    io.u = a.act.y;
  }
}

// P1 runs in two phases. Stage 0 gives each (token, stream) row to one 128-thread group, which adds the injected
// block output and normalizes the row. Stage 1 projects the normalized rows: rank r of the six verify splits owns the
// 256-column tiles r, r + 6, ... of the 8192 columns. Both keep the single-pass mixer's arithmetic order.
constexpr int HC_NORM = 0, HC_DOWN = 1, HC_WHOLE = 2;  // PH_HC_*_P1's args: stage 0, stage 1, or the whole mixer
constexpr int SYNC_ROWS = 0, SYNC_ITEMS = 32, SYNC_SLOT = 64;  // the whole mixer's counters in SCR_SYNC (u32 index)
constexpr int HC_TILE = 256;
constexpr int HC_TILES = HS / HC_TILE;                                 // 32
constexpr int HC_RANK_TILES = (HC_TILES + HC_SPLITS - 1) / HC_SPLITS;  // 6 (ranks 0, 1) or 5
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210) || (defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1210)
#define Q4_HC_SM121 1
#else
#define Q4_HC_SM121 0
#endif
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200) || (defined(__CUDA_ARCH_LIST__) && __CUDA_ARCH_LIST__ == 1200)
#define Q4_HC_SM120 1
#else
#define Q4_HC_SM120 0
#endif
// 1: the embedding and the PLE table are read from pinned host memory over UVA (extension.py IS_HOST_TABLES)
#ifndef Q4_HOST_TABLES
#define Q4_HOST_TABLES 0
#endif
constexpr bool HC_HOST_TABLES = Q4_HOST_TABLES;
constexpr float PLE_GATE_INV_SCALE = 45.254833995939045f;  // sqrt(HID), divisor before the signed square root
#if Q4_ARCH_SM103 || Q4_HC_SM120 || (Q4_DRAFT_NVFP4 && !Q4_HC_SM121)
#define Q4_HC_VECTOR_COPY 1
#else
#define Q4_HC_VECTOR_COPY 0
#endif
constexpr int UP_TILES_PER_CTA = Q4_HC_VECTOR_COPY || Q4_HC_SM121 ? 1 : 2;
constexpr int UP_CHANNELS = 16 * UP_TILES_PER_CTA;
constexpr int UP_ITEMS = HID / UP_CHANNELS;
// Groups of four down rows a CTA stages: four on SM103 and in SM120's BF16-draft build, else three (the up weights of
// SM120's NVFP4-draft build stay live beside them)
#if Q4_ARCH_SM103 || (Q4_HC_SM120 && !Q4_DRAFT_NVFP4)
constexpr int HC_GROUPS = 4;
#else
constexpr int HC_GROUPS = 3;
#endif
constexpr int HC_XROW = HC_RANK_TILES * HC_TILE + 8;                   // bf16 per staged row: 772 words, conflict-free

// Down weights and their barrier stay live across normalization. HC_NORM_OFFSET selects the norm scratch.
constexpr int HC_ROWB = HC_XROW * 2;                         // 3088 B
constexpr int HC_O_X = 0, HC_O_W = HC_O_X + TMAX * HC_ROWB;
constexpr int HC_O_PART = HC_O_W + 4 * HC_GROUPS * HC_ROWB;  // float [4 * HC_GROUPS warps][8 tokens][4 rows]
static_assert(HC_O_PART + 4 * HC_GROUPS * TMAX * 4 * sizeof(float) <= PHASE_SMEM_BYTES, "HC down smem");

__device__ __forceinline__ int hc_down_blocks(int groups) {
  return (groups + HC_GROUPS - 1) / HC_GROUPS;
}

__device__ __forceinline__ int hc_down_items(int groups) { return hc_down_blocks(groups) * HC_SPLITS; }

__device__ __forceinline__ int2 hc_down_rows(int groups, int block) {
  const int first = block * HC_GROUPS;
  return make_int2(first * 4, min(HC_GROUPS, groups - first));
}

// With bulk copies, down starts on CTA one so CTA zero can preload its up tile.
__device__ __forceinline__ int hc_down_cta() {
  return Q4_HC_VECTOR_COPY ? blockIdx.x : (blockIdx.x == 0 ? gridDim.x - 1 : blockIdx.x - 1);
}

// Each weight row has five or six 512-byte segments. The barrier survives the norm/down hand-off.
constexpr int HC_DOWN_BAR = HC_O_PART + 4 * HC_GROUPS * TMAX * 4 * sizeof(float);
static_assert(HC_DOWN_BAR + 8 <= PHASE_SMEM_BYTES);
// Spark issues the down-weight transfer before norm. Keep its generic norm reads outside the async stages.
constexpr int HC_NORM_OFFSET = Q4_HC_SM121 ? ((HC_DOWN_BAR + 8 + 127) & ~127) : 0;
constexpr int HC_NORM_BYTES = NHC * 8 * sizeof(float) + HID * sizeof(bf16);
static_assert(HC_NORM_OFFSET + HC_NORM_BYTES <= PHASE_SMEM_BYTES);

__device__ __forceinline__ void hc_start_bar(uint32_t bar, int arrivals = 1) {
  fence_proxy_async();
  __syncthreads();
  if (threadIdx.x == 0) {
    mbar_init(bar, arrivals);
    mbar_fence_init();
  }
  __syncthreads();
}

__device__ __forceinline__ void hc_retire(uint8_t* stage, int bytes, uint32_t bar) {
  __syncthreads();
  q4_gemv::retire_stages(stage, bytes);
  __syncthreads();
  if (threadIdx.x == 0) mbar_inval(bar);
  fence_proxy_async();
  __syncthreads();
}

__device__ __forceinline__ void hc_down_weights(const HcW& w, int item, int groups, uint8_t* smem, bool initialize = true) {
  const int block = item / HC_SPLITS, rank = item % HC_SPLITS;
  const int ntiles = (HC_TILES - rank + HC_SPLITS - 1) / HC_SPLITS;
  const int2 group = hc_down_rows(groups, block);
#if Q4_HC_VECTOR_COPY
  const uint32_t sbase = smem_u32(smem);
  const uint64_t pol = pol_evict_first();
  for (int idx = threadIdx.x; idx < HC_GROUPS * 4 * HC_RANK_TILES * 32; idx += NTHREADS) {
    const int row = idx / (HC_RANK_TILES * 32), tile = (idx / 32) % HC_RANK_TILES, c = idx % 32;
    if ((row >> 2) < group.y && tile < ntiles) {
      const bf16* src = w.down_inject + static_cast<size_t>(group.x + row) * HS + (rank + HC_SPLITS * tile) * HC_TILE;
      asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                   :: "r"(sbase + HC_O_W + row * HC_ROWB + tile * HC_TILE * 2 + c * 16), "l"(src + c * 8), "l"(pol) : "memory");
    }
  }
#else
  const int rows = 4 * group.y;
  const uint32_t bar = smem_u32(smem + HC_DOWN_BAR);
  if (initialize) hc_start_bar(bar, 2);
  if (threadIdx.x == 0) mbar_expect_tx(bar, rows * ntiles * HC_TILE * sizeof(bf16));
  const int row = threadIdx.x >> 3, tile = threadIdx.x & 7;
  if (row < rows && tile < ntiles) {
    const bf16* src = w.down_inject + (group.x + row) * HS + (rank + tile * HC_SPLITS) * HC_TILE;
    bulk_g2s_pol(smem_u32(smem + HC_O_W + row * HC_ROWB) + tile * HC_TILE * 2, src,
                 HC_TILE * sizeof(bf16), bar, pol_evict_first());
  }
#endif
}

__device__ __forceinline__ void hc_signal(uint32_t* counter, uint32_t count) {
  if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(count) : "memory");
}

constexpr int SYNC_PLAN = 6 * SYNC_SLOT;  // after both private-flag arrays
constexpr int SYNC_GROUPS = 8 * SYNC_SLOT;  // one election per output-row group

// A full step alternates the slots through the final mixer. Check the descriptor order once, while the first
// mixer is running. Cropped phase programs and isolated calls use the last-producer protocol.
__device__ __forceinline__ void hc_check_plan(const StepArgs& a, uint32_t* base) {
  if (threadIdx.x >= 32 || a.nphase < 2 * NLAYER + 1) return;
  const int lane = threadIdx.x;
  int seen = 0;
  for (int i = lane; i - lane < a.nphase; i += 32) {
    PhaseDesc p{};
    if (i < a.nphase) p = a.phases[i];
    const bool p1 = p.id == PH_HC_ATTN_P1 || p.id == PH_HC_MLP_P1 || p.id == PH_HC_FINAL_P1;
    const bool whole = p1 && p.arg == HC_WHOLE;
    const unsigned int mask = __ballot_sync(0xffffffff, whole);
    const int ordinal = seen + __popc(mask & ((1u << lane) - 1u));
    const int kind = p.id == PH_HC_MLP_P1 ? HC_MLP : p.id == PH_HC_FINAL_P1 ? HC_FINAL : HC_ATTN;
    const bool matches = p.layer == ordinal / 2 &&
                         kind == (ordinal == 2 * NLAYER ? HC_FINAL : ordinal & 1) && !(p.flags & PF_NOSYNC);
    if (__any_sync(0xffffffff, (p1 && p.arg > HC_WHOLE) || (whole && !matches))) return;
    seen += __popc(mask);
  }
  if (lane == 0 && seen == 2 * NLAYER + 1) base[SYNC_PLAN] = 1;
}

__device__ __forceinline__ void hc_complete_item(uint32_t* sync, int items, bool direct, int amount = 1) {
  // An isolated mixer resets its own counters and gives each consumer a private completion flag.
  if (direct) {
    hc_signal(sync + SYNC_ITEMS, amount);
    return;
  }
  const bool last = threadIdx.x == 0 && atom_add_acqrel(sync + SYNC_ITEMS, amount) == items - amount;
  if (__syncthreads_or(last)) {
    if (threadIdx.x == 0) {
      sync[SYNC_ROWS] = 0;
      sync[SYNC_ITEMS] = 0;
    }
    if (threadIdx.x < min(static_cast<int>(gridDim.x), UP_ITEMS)) {
      asm volatile("st.release.gpu.global.u32 [%0], 1;" :: "l"(sync + 2 * SYNC_SLOT + threadIdx.x) : "memory");
    }
  }
}

__device__ __forceinline__ void hc_poll(const uint32_t* counter, uint32_t goal) {
  uint64_t start = 0, now;
  uint32_t spins = 0;
  while (ld_acquire_u32(counter) < goal) {
#if Q4_ARCH_SM103
    if (spins >= HANDOFF_SLOW_POLL) __nanosleep(24);
#else
    __nanosleep(24);
#endif
    if ((++spins % HANDOFF_ERROR_POLL_INTERVAL) != 0u) continue;
    if (*reinterpret_cast<volatile uint32_t*>(&g_q4_sync.error) != 0u) break;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (start == 0) {
      start = now;
    } else if (now - start >= Q4_HANDOFF_TIMEOUT_NS) {
      atomicCAS(&g_q4_sync.error, 0u, 1u);
      break;
    }
  }
}

__device__ __forceinline__ void hc_wait(const uint32_t* counter, uint32_t goal) {
  if (threadIdx.x == 0) hc_poll(counter, goal);
  __syncthreads();
}

// A warp checks the descriptors cooperatively. The layer-zero gather must precede every PLE consumer,
// and PH_BOOK must finish writing StepIn before the gather. Cropped programs gather at PLE entry.
__device__ __forceinline__ bool ple_gather_at_layer_zero(const StepArgs& a) {
  if (a.nphase < 2) return false;
  const int first = a.phases[0].id == PH_PREV ? 2 : 0;
  if (first >= a.nphase || (first && (a.phases[1].id != PH_BOOK || a.phases[1].flags))) return false;
  const PhaseDesc p = a.phases[first];
  if (p.id != PH_HC_ATTN_P1 || p.layer != 0 || p.flags || (p.arg != HC_WHOLE && p.arg != HC_NORM)) return false;
  bool consumer = false, invalid = false;
  for (int i = first + 1 + (threadIdx.x & 31); i < a.nphase; i += 32) {
    const auto q = a.phases[i];
    invalid |= q.id == PH_BOOK || (q.id == PH_HC_ATTN_P1 && !q.layer && q.arg != HC_DOWN);
    consumer |= q.id == PH_PLE_KV;
  }
  return !__any_sync(0xffffffff, invalid) && __any_sync(0xffffffff, consumer);
}

__device__ __noinline__ void ple_gather_host(const StepArgs& a, PhaseSmem ps);

__device__ __forceinline__ void hc_gather_early(const StepArgs& a, int layer, int kind, PhaseSmem ps) {
  if (HC_HOST_TABLES && layer == 0 && kind == HC_ATTN && blockIdx.x == 0 && ple_gather_at_layer_zero(a))
    ple_gather_host(a, ps);
}

// Repeated embedding ids share a normalized row. Each bit names a later token with the same id.
__device__ __forceinline__ void hc_copy_repeats(uint4* row, uint4 value, unsigned repeats) {
  while (repeats) {
    row[(__ffs(repeats) - 1) * (HS / 8)] = value;
    repeats &= repeats - 1;
  }
}

#if Q4_ARCH_SM103
constexpr int HC_SPLITS_103 = 8;
constexpr size_t SCR_PART_103 = 900u << 10;  // float [8 splits][260 rows][8 tokens] = 66,560 B (unused gap before SCR_SYNC)
static_assert(SCR_CONVIN + TMAX * HS * sizeof(bf16) <= SCR_PART_103 &&
              SCR_PART_103 + HC_SPLITS_103 * HC_ROWS * TMAX * sizeof(float) <= SCR_SYNC);
#endif

// Packed CTAs broadcast the token operand to four stream groups. The single-tile builds spread
// injected streams over more SMs. Both layouts retain the per-stream reduction tree.
__device__ __forceinline__ uint32_t hc_norm_rows(const HcW& w, const HcIo& io, PhaseSmem ps
#if Q4_ARCH_SM103
                                                 , uint32_t wait_dag = DAG_COUNT
#endif
                                                 ) {
  float* red = reinterpret_cast<float*>(ps.base + HC_NORM_OFFSET);
  auto* shared_row = reinterpret_cast<uint4*>(red + NHC * 8);
  static_assert(Q4_HC_SM121 || HC_NORM_BYTES <= HC_O_W);
  const int tid = threadIdx.x, grp = tid >> 7, i = tid & 127, lane = tid & 31, quarter = i >> 5;
  const int groups = (w.has_inject ? HC_ROWS : HC_LOW) / 4;
  const bool packed = (!Q4_HC_VECTOR_COPY && !Q4_HC_SM121) || !io.b;
  const int items = packed ? io.T : io.T * NHC;
  const int first = gridDim.x - 1 - blockIdx.x;
  const bool prefetch = io.T > 4 && hc_down_cta() < hc_down_items(groups);
  if (!Q4_ARCH_SM103 && prefetch && (Q4_HC_SM121 || first >= items)) hc_down_weights(w, hc_down_cta(), groups, ps.base);
  uint32_t rows = 0;
  for (int base = first; base < items; base += (packed ? 1 : NHC) * gridDim.x) {
    const int item = packed ? base : base + grp * gridDim.x;
    const int tok = packed ? item : item / NHC, s = packed ? grp : item % NHC;
    const bool on = item < items;
    unsigned repeats = 0;
    if (HC_HOST_TABLES && io.embed) {
      const int id = io.ids[tok];
      bool earlier = false;
      for (int t = 0; t < io.T; ++t) {
        if (io.ids[t] == id) {
          earlier |= t < tok;
          if (t > tok) repeats |= 1u << (t - tok);
        }
      }
      if (earlier) continue;
    }
    uint4 hv[2] = {}, nv[2] = {};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (on) nv[k] = __ldg(reinterpret_cast<const uint4*>(w.hc_norm + s * HID) + i + 128 * k);
    }
#if Q4_ARCH_SM103
    if (wait_dag != DAG_COUNT && base == first) {
      // Pre-load io.h_in (hv) + L2-prefetch this CTA's hc_down_sm103 w.down_inject tile
      // BEFORE waiting on DAG_B_ATTN / DAG_MOE_DONE (0 extra registers)!
      if (on && !io.embed) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          hv[k] = __ldcg(reinterpret_cast<const uint4*>(io.h_in + tok * HS + s * HID) + i + 128 * k);
        }
      }
      const int total_rows = w.has_inject ? HC_ROWS : HC_LOW;
      const int down_items = ((total_rows + 15) / 16) * HC_SPLITS_103;
      if (first < down_items && tid < 16) {
        const int block0 = first / HC_SPLITS_103, rank0 = first % HC_SPLITS_103;
        const int r_base0 = block0 * 16;
        if (r_base0 + tid < total_rows) {
          prefetch_l2_pol(w.down_inject + static_cast<size_t>(r_base0 + tid) * HS + rank0 * 1024,
                          1024 * sizeof(bf16), pol_evict_last());
        }
      }
      q4_dag_wait(wait_dag);
    }
#endif
    auto load_b_vec = [&](int v16) -> uint4 {
#if Q4_ARCH_SM103
      if (io.moe_y32 != nullptr) {
        const int r0 = v16 * 8;
        const float4 y0 = __ldcg(reinterpret_cast<const float4*>(io.moe_y32 + tok * HID + r0));
        const float4 y1 = __ldcg(reinterpret_cast<const float4*>(io.moe_y32 + tok * HID + r0 + 4));
        const float* sp = io.moe_sh32 + r0 * TMAX + tok;
        return make_uint4(
            pack_bf16x2(bfr(y0.x) + __ldcg(sp + 0 * TMAX), bfr(y0.y) + __ldcg(sp + 1 * TMAX)),
            pack_bf16x2(bfr(y0.z) + __ldcg(sp + 2 * TMAX), bfr(y0.w) + __ldcg(sp + 3 * TMAX)),
            pack_bf16x2(bfr(y1.x) + __ldcg(sp + 4 * TMAX), bfr(y1.y) + __ldcg(sp + 5 * TMAX)),
            pack_bf16x2(bfr(y1.z) + __ldcg(sp + 6 * TMAX), bfr(y1.w) + __ldcg(sp + 7 * TMAX)));
      }
#endif
      return __ldcg(reinterpret_cast<const uint4*>(io.b + tok * HID) + v16);
    };
    if (packed && (io.embed || io.b)) {
      if (s == 0) {
        if (io.embed) {
          const bf16* src = io.embed + static_cast<size_t>(io.ids[tok]) * HID;
#pragma unroll
          for (int k = 0; k < 2; ++k) shared_row[i + 128 * k] = __ldcg(reinterpret_cast<const uint4*>(src) + i + 128 * k);
        } else {
#pragma unroll
          for (int k = 0; k < 2; ++k) shared_row[i + 128 * k] = load_b_vec(i + 128 * k);
        }
      }
      __syncthreads();
    }
    if (on) {
#if Q4_ARCH_SM103
      if (wait_dag == DAG_COUNT || base != first || io.embed) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          hv[k] = io.embed ? shared_row[i + 128 * k]
                           : __ldcg(reinterpret_cast<const uint4*>(io.h_in + tok * HS + s * HID) + i + 128 * k);
        }
      }
#else
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        hv[k] = io.embed ? shared_row[i + 128 * k]
                         : __ldcg(reinterpret_cast<const uint4*>(io.h_in + tok * HS + s * HID) + i + 128 * k);
      }
#endif
      if (io.b != nullptr) {
        const float winj = 2.0f * hc_sigmoid(hc_ldcg(io.j + tok * 8 + s) * 0.25f);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint4 bv = packed ? shared_row[i + 128 * k] : load_b_vec(i + 128 * k);
          uint32_t hw[4] = {hv[k].x, hv[k].y, hv[k].z, hv[k].w};
          const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            hw[e] = pack_bf16x2(fmaf(hc_lo(bw[e]), winj, hc_lo(hw[e])), fmaf(hc_hi(bw[e]), winj, hc_hi(hw[e])));
          }
          hv[k] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
      }
      bf16* h_out = io.h_out + static_cast<size_t>(tok) * HS + s * HID;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        uint4* dst = reinterpret_cast<uint4*>(h_out) + i + 128 * k;
        *dst = hv[k];
        if (HC_HOST_TABLES) hc_copy_repeats(dst, hv[k], repeats);
      }

      // Each 512-channel tile has two warp sums. Keep the verify norm's reduction order.
      const float2 lo = hc_square_pairs(hv[0]), hi = hc_square_pairs(hv[1]);
      if (io.b) {
        const float lower = warp_sum(lo.x + lo.y), upper = warp_sum(hi.x + hi.y);
        if (lane == 0) {
          red[grp * 8 + quarter] = lower;
          red[grp * 8 + quarter + 4] = upper;
        }
      } else {
        const float sum = warp_sum((lo.x + hi.x) + (lo.y + hi.y));
        if (lane == 0) red[grp * 8 + quarter] = sum;
      }
    }
    __syncthreads();
    if (on) {
      const float* p = red + grp * 8;
      const float sum = io.b ? ((p[0] + p[1]) + (p[4] + p[5])) + ((p[2] + p[3]) + (p[6] + p[7]))
                             : (p[0] + p[2]) + (p[1] + p[3]);
      float rrms;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rrms) : "f"(sum / HID + 1e-6f));
      bf16* xn = io.xn + static_cast<size_t>(tok) * HS + s * HID;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const uint32_t hw[4] = {hv[k].x, hv[k].y, hv[k].z, hv[k].w}, nw[4] = {nv[k].x, nv[k].y, nv[k].z, nv[k].w};
        uint32_t xw[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float y0 = hc_lo(hw[e]) * rrms, y1 = hc_hi(hw[e]) * rrms;
          y0 = fmaf(y0, hc_lo(nw[e]), y0);
          y1 = fmaf(y1, hc_hi(nw[e]), y1);
          xw[e] = pack_bf16x2(y0, y1);
        }
        uint4* dst = reinterpret_cast<uint4*>(xn) + i + 128 * k;
        const uint4 normalized = make_uint4(xw[0], xw[1], xw[2], xw[3]);
        *dst = normalized;
        if (HC_HOST_TABLES) hc_copy_repeats(dst, normalized, repeats);
      }
    }
    __syncthreads();
    rows += packed ? NHC * (1 + __popc(repeats)) : min(NHC, 1 + (items - base - 1) / int(gridDim.x));
  }
  if (!Q4_HC_SM121 && !Q4_ARCH_SM103 && prefetch && first < items) hc_down_weights(w, hc_down_cta(), groups, ps.base);
  return rows;
}

__device__ __noinline__ void hc_norm_run(const StepArgs& a, int layer, int kind, PhaseSmem ps) {
  HcW w;
  HcIo io;
  hc_bind(a, layer, kind, w, io);
  hc_gather_early(a, layer, kind, ps);
  hc_norm_rows(w, io, ps);
}

static_assert(HC_SPLITS * HC_ROWS * TMAX * sizeof(float) <= SCR_LR && SCR_LR + TMAX * HC_LS * sizeof(bf16) <= SCR_XN);
__device__ __forceinline__ bf16* hc_lr(const HcIo& io) {
  return reinterpret_cast<bf16*>(reinterpret_cast<uint8_t*>(io.part) + SCR_LR);
}

__device__ __forceinline__ float4 hc_sum_splits(const HcIo& io, int row, int half) {
  const float4* src = reinterpret_cast<const float4*>(io.part) + row * 2 + half;
  float4 p = __ldcg(src);
  if (io.T > 4) {
#pragma unroll
    for (int k = 1; k < HC_SPLITS; ++k) {
      const float4 v = __ldcg(src + k * HC_ROWS * 2);
      p.x += v.x;
      p.y += v.y;
      p.z += v.z;
      p.w += v.w;
    }
  }
  return p;
}

__device__ __forceinline__ void hc_write_low(const HcIo& io, const float4 v, int row, int half, bf16* lr) {
  const float values[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int token = 4 * half + e;
    if (row < HC_LOW) {
      const float x = bfr(values[e]) * 0.25f;
      lr[token * HC_LS + row] = token < io.T ? f2b(x * hc_sigmoid(x)) : f2b(0.f);
    } else if (token < io.T && io.j_out) {
      io.j_out[token * 8 + row - HC_LOW] = f2b(values[e]);
    }
  }
}

// The last of the six ranks reads their partials in rank order. It publishes all six only after LR and J are visible.
__device__ __forceinline__ void hc_reduce_group(const HcIo& io, int block, int first, int rows,
                                                uint32_t* sync, int items, bool direct) {
  auto* count = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(io.part) + SCR_SYNC) + SYNC_GROUPS + block;
  const bool last = threadIdx.x == 0 && atom_add_acqrel(count, 1) == HC_SPLITS - 1;
  if (__syncthreads_or(last)) {
    const int row = first + threadIdx.x / TMAX, t = threadIdx.x % TMAX;
    if (row < first + rows) {
      const float* src = io.part + row * TMAX + t;
      float sum = __ldcg(src);
#pragma unroll
      for (int k = 1; k < HC_SPLITS; ++k) sum += __ldcg(src + k * HC_ROWS * TMAX);
      if (row < HC_LOW) {
        const float x = bfr(sum) * 0.25f;
        hc_lr(io)[t * HC_LS + row] = t < io.T ? f2b(x * hc_sigmoid(x)) : f2b(0.f);
      } else if (t < io.T && io.j_out) {
        io.j_out[t * 8 + row - HC_LOW] = f2b(sum);
      }
    }
    if (threadIdx.x == 0) *count = 0;
    __syncthreads();
    if (sync) hc_complete_item(sync, items, direct, HC_SPLITS);
  }
}

// Verify steps: an item stages one rank's columns of the eight normalized rows and of twelve or sixteen weight rows, and each
// group of four warps chains the rank's tiles for four rows (MMA rows are tokens; rows past T stay zero).
__device__ __forceinline__ void hc_down_split(const HcW& w, const HcIo& io, int groups, PhaseSmem ps, uint32_t* sync,
                                              bool direct = false) {
  uint8_t* smem = ps.base;
  const bf16* xs = reinterpret_cast<const bf16*>(smem + HC_O_X);
  const bf16* ws = reinterpret_cast<const bf16*>(smem + HC_O_W);
  float* part = reinterpret_cast<float*>(smem + HC_O_PART);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, c4 = lane & 3, quad = warp >> 2;
  const int T = io.T;
  const int items = hc_down_items(groups);
  const uint32_t sbase = smem_u32(smem);
  if (sync && hc_down_cta() < items) hc_wait(sync + SYNC_ROWS, T * NHC);

#if !Q4_HC_VECTOR_COPY
  uint32_t parity = 0;
#endif
  for (int item = hc_down_cta(); item < items; item += gridDim.x) {
    const int block = item / HC_SPLITS, rank = item % HC_SPLITS;
    const int ntiles = (HC_TILES - rank + HC_SPLITS - 1) / HC_SPLITS;
    const int2 group = hc_down_rows(groups, block);
    const int live = group.y, r_base = group.x;

    if (item != hc_down_cta()) hc_down_weights(w, item, groups, smem, !Q4_HC_SM121);
#if Q4_HC_VECTOR_COPY
    for (int i = tid; i < TMAX * 8 * 32; i += NTHREADS) {
      const int token = i >> 8, tile = (i >> 5) & 7, off = i & 31;
      if (tile < ntiles) {
        const bf16* src = io.xn + (token < T ? token : 0) * HS + (rank + tile * HC_SPLITS) * HC_TILE + off * 8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
          "r"(sbase + HC_O_X + token * HC_ROWB + tile * HC_TILE * 2 + off * 16), "l"(src), "r"(token < T ? 16 : 0) : "memory");
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#else
    const uint32_t bar = sbase + HC_DOWN_BAR;
    // A 48-CTA grid advances by eight complete sets of ranks. Only weights change between these items.
    const bool same_rank = Q4_HC_SM121 && gridDim.x % HC_SPLITS == 0;
    if (!same_rank || item == hc_down_cta()) {
      if (tid == 0) mbar_expect_tx(bar, T * ntiles * HC_TILE * sizeof(bf16));
      const int token = tid >> 3, tile = tid & 7;
      if (token < T && tile < ntiles) {
        const bf16* src = io.xn + token * HS + (rank + HC_SPLITS * tile) * HC_TILE;
        bulk_g2s(sbase + HC_O_X + token * HC_ROWB + tile * HC_TILE * 2, src, HC_TILE * sizeof(bf16), bar);
      }
      for (int v = tid; v < (TMAX - T) * HC_ROWB / 16; v += NTHREADS) {
        reinterpret_cast<uint4*>(smem + HC_O_X + T * HC_ROWB)[v] = make_uint4(0, 0, 0, 0);
      }
    } else if (tid == 0) {
      mbar_arrive(bar);
    }
    mbar_wait(bar, parity);
#endif
    __syncthreads();

    if (quad < live) {
      float acc[4] = {};
      const bf16* x = xs + g8 * HC_XROW + (warp & 3) * 16 + 2 * c4;
      const bf16* b = ws + (4 * quad + (g8 & 3)) * HC_XROW + (warp & 3) * 16 + 2 * c4;
      for (int tile = 0; tile < ntiles; ++tile) {
#pragma unroll
        for (int step = 0; step < HC_TILE / (4 * 16); ++step) {
          const int kb = tile * HC_TILE + step * 64;
          mma_bf16(acc, *reinterpret_cast<const uint32_t*>(x + kb), 0, *reinterpret_cast<const uint32_t*>(x + kb + 8),
                   0, *reinterpret_cast<const uint32_t*>(b + kb), *reinterpret_cast<const uint32_t*>(b + kb + 8));
        }
      }
      if (c4 < 2) {
        *reinterpret_cast<float2*>(part + (warp * TMAX + g8) * 4 + 2 * c4) = make_float2(acc[0], acc[1]);
      }
    }
    __syncthreads();
    if (tid < HC_GROUPS * TMAX * 4) {
      const int group = tid / (TMAX * 4), tk = (tid / 4) % TMAX, row = tid % 4;
      if (group < live) {
        float sum = 0.f;
#pragma unroll
        for (int wp = 0; wp < 4; ++wp) sum += part[((4 * group + wp) * TMAX + tk) * 4 + row];
        io.part[(rank * HC_ROWS + r_base + 4 * group + row) * TMAX + tk] = sum;
      }
    }
    __syncthreads();
    if constexpr (!Q4_HC_VECTOR_COPY) {
      if (sync) hc_complete_item(sync, items, direct);
    } else {
      hc_reduce_group(io, block, r_base, 4 * live, sync, items, direct);
    }
#if Q4_HC_VECTOR_COPY
    __syncthreads();
#else
    if (Q4_HC_SM121 && item + gridDim.x < items) {
      fence_proxy_async();
      __syncthreads();
      parity ^= 1;
    } else {
      const int groups_to_retire = Q4_HC_SM121 ? HC_GROUPS : live;
      hc_retire(smem + HC_O_X, HC_O_W + groups_to_retire * 4 * HC_ROWB, bar);
    }
#endif
  }
}

// Decode steps: one group of 128 threads per row follows the decode projection's vector FMA order.
__device__ __forceinline__ void hc_down_tokens(const HcW& w, const HcIo& io, int groups, PhaseSmem ps, uint32_t* sync,
                                               bool direct = false) {
  float* part = reinterpret_cast<float*>(ps.base);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = tid / 128;
  const int T = io.T;
  if (sync && hc_down_cta() < groups) hc_wait(sync + SYNC_ROWS, T * NHC);
  for (int item = hc_down_cta(); item < groups; item += gridDim.x) {
    const int r0 = item * 4;
    const bf16* wr = w.down_inject + static_cast<size_t>(r0 + row) * HS;
    float acc[4] = {};
#pragma unroll 1
    for (int s = 0; s < NHC; ++s) {
#pragma unroll
      for (int chunk = 0; chunk < HID / 1024; ++chunk) {
        const int kb = s * HID + chunk * 1024 + (tid % 128) * 8;
        const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wr + kb));
        const bf16* b = reinterpret_cast<const bf16*>(&wv);
#pragma unroll
        for (int token = 0; token < 4; ++token) {
          if (token < T) {
            const uint4 xv = __ldcg(reinterpret_cast<const uint4*>(io.xn + static_cast<size_t>(token) * HS + kb));
            const bf16* x = reinterpret_cast<const bf16*>(&xv);
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[token] = fmaf(b2f(x[k]), b2f(b[k]), acc[token]);
          }
        }
      }
    }
#pragma unroll
    for (int token = 0; token < 4; ++token) {
      const float sum = warp_sum(acc[token]);
      if (lane == 0) part[warp * 4 + token] = sum;
    }
    __syncthreads();
    if (tid < 4 * TMAX) {
      const int r = tid / TMAX, tk = tid % TMAX;
      float sum = 0.f;
      if (tk < T) {
#pragma unroll
        for (int wp = 0; wp < 4; ++wp) sum += part[(r * 4 + wp) * 4 + tk];
      }
      io.part[(r0 + r) * TMAX + tk] = sum;
    }
    __syncthreads();
    if (sync) hc_complete_item(sync, groups, direct);
  }
}

#if Q4_ARCH_SM103
// SM103 1-wave 8-split LDG.256 + BF16 MMA down projection: 128-136 CTAs (assigned from high CTAs so
// 120+ CTAs pre-load w.down_inject into registers in parallel with hc_norm_rows on low CTAs!).
__device__ __forceinline__ void hc_down_sm103(const HcW& w, const HcIo& io, int total_rows, PhaseSmem ps, uint32_t* sync,
                                              bool direct = false) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int T = io.T;
  const int row_tiles = (total_rows + 15) / 16;
  const int items = row_tiles * HC_SPLITS_103;
  const int first_item = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
  const u64x4 zero = {0ull, 0ull, 0ull, 0ull};
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  u64x4 s0 = zero, s1 = zero;
  if (first_item < items) {
    const int block0 = first_item / HC_SPLITS_103, rank0 = first_item % HC_SPLITS_103;
    const int r_base0 = block0 * 16;
    const int off0 = rank0 * 1024 + warp * 64 + 16 * t;
    if (r_base0 + g < total_rows) s0 = ldg256_ef(w.down_inject + static_cast<size_t>(r_base0 + g) * HS + off0);
    if (r_base0 + g + 8 < total_rows) s1 = ldg256_ef(w.down_inject + static_cast<size_t>(r_base0 + g + 8) * HS + off0);
  }
  if (sync && first_item < items) hc_wait(sync + SYNC_ROWS, T * NHC);
  if (first_item >= items) return;

  float(*red)[4][32] = reinterpret_cast<float(*)[4][32]>(ps.base);
  float* part8 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(io.part) + SCR_PART_103);
  for (int item = first_item; item < items; item += gridDim.x) {
    const int block = item / HC_SPLITS_103, rank = item % HC_SPLITS_103;
    const int r_base = block * 16;
    const int off = rank * 1024 + warp * 64 + 16 * t;
    if (item != first_item) {
      s0 = (r_base + g < total_rows) ? ldg256_ef(w.down_inject + static_cast<size_t>(r_base + g) * HS + off) : zero;
      s1 = (r_base + g + 8 < total_rows) ? ldg256_ef(w.down_inject + static_cast<size_t>(r_base + g + 8) * HS + off) : zero;
    }
    const uint4 x0 = g < T ? __ldcg(reinterpret_cast<const uint4*>(io.xn + static_cast<size_t>(g) * HS + off)) : zero4;
    const uint4 x1 = g < T ? __ldcg(reinterpret_cast<const uint4*>(io.xn + static_cast<size_t>(g) * HS + off + 8)) : zero4;
    float c0[4] = {}, c1[4] = {};
    mma_bf16_k64(c0, c1, s0, s1, x0, x1);
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][i][lane] = c0[i] + c1[i];
    __syncthreads();
    if (tid < 128) {
      const int i = tid >> 5, l = tid & 31;
      const int row = r_base + (l >> 2) + 8 * (i >> 1), tk = 2 * (l & 3) + (i & 1);
      if (row < total_rows && tk < T) {
        float sum = 0.f;
#pragma unroll
        for (int wp = 0; wp < NWARP; ++wp) sum += red[wp][i][l];
        part8[(rank * HC_ROWS + row) * TMAX + tk] = sum;
      }
    }
    __syncthreads();
    auto* count = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(io.part) + SCR_SYNC) + SYNC_GROUPS + block;
    const bool last = tid == 0 && atom_add_acqrel(count, 1) == HC_SPLITS_103 - 1;
    if (__syncthreads_or(last)) {
      if (tid < 128) {
        const int row = r_base + tid / TMAX, tk = tid % TMAX;
        if (row < total_rows) {
          float sum = 0.f;
          if (tk < T) {
#pragma unroll
            for (int k = 0; k < HC_SPLITS_103; ++k) sum += __ldcg(&part8[(k * HC_ROWS + row) * TMAX + tk]);
          }
          if (row < HC_LOW) {
            const float x = bfr(sum) * 0.25f;
            hc_lr(io)[tk * HC_LS + row] = tk < T ? f2b(x * hc_sigmoid(x)) : f2b(0.f);
          } else if (tk < T && io.j_out) {
            io.j_out[tk * 8 + row - HC_LOW] = f2b(sum);
          }
        }
      }
      if (tid == 0) *count = 0;
      __syncthreads();
      if (sync) hc_complete_item(sync, items, direct, HC_SPLITS_103);
    }
  }
}

// SM103 direct LDG.256 BF16 MMA up projection: pre-loads first tile's w.up into registers BEFORE waiting on SYNC_ITEMS.
__device__ __forceinline__ void hc_up_sm103(const HcW& w, const HcIo& io, PhaseSmem ps, uint32_t* sync,
                                            int direct_items = 0, uint32_t sig_dag = DAG_COUNT) {
  const int cta = blockIdx.x;
  if (cta >= UP_ITEMS) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int T = io.T;
  const uint4 zero4 = make_uint4(0, 0, 0, 0);
  constexpr int KW = HC_LOW / 4;  // 64 bf16 = 128B per warp -> 1 LDG.256 per row!
  static_assert(KW == 64);
  const int stream = warp >> 2, kwarp = warp & 3;
  const int off = kwarp * KW + 16 * t;
  const bf16* r0_first = w.up + static_cast<size_t>(stream * HID + cta * UP_CHANNELS + g) * HC_LOW;
  u64x4 ra0 = ldg256_ef(r0_first + off);
  u64x4 ra1 = ldg256_ef(r0_first + static_cast<size_t>(8) * HC_LOW + off);

  if (direct_items) {
    hc_wait(sync + SYNC_ITEMS, direct_items);
  } else if (sync) {
    uint32_t* ready = sync + 2 * SYNC_SLOT + cta;
    hc_wait(ready, 1);
    if (tid == 0) *ready = 0;
  }

  bf16* lr = reinterpret_cast<bf16*>(ps.base);
  float(*red)[4][4][32] = reinterpret_cast<float(*)[4][4][32]>(ps.base + ((TMAX * HC_LS * sizeof(bf16) + 127) & ~127));
  if (tid < TMAX * HC_LS / 8) {
    reinterpret_cast<uint4*>(lr)[tid] = __ldcg(reinterpret_cast<const uint4*>(hc_lr(io)) + tid);
  }
  __syncthreads();

  const uint4 xv0 = g < T ? *reinterpret_cast<const uint4*>(lr + g * HC_LS + off) : zero4;
  const uint4 xv1 = g < T ? *reinterpret_cast<const uint4*>(lr + g * HC_LS + off + 8) : zero4;
  for (int item = cta; item < UP_ITEMS; item += gridDim.x) {
    if (item != cta) {
      const bf16* r0 = w.up + static_cast<size_t>(stream * HID + item * UP_CHANNELS + g) * HC_LOW;
      ra0 = ldg256_ef(r0 + off);
      ra1 = ldg256_ef(r0 + static_cast<size_t>(8) * HC_LOW + off);
    }
    float c0[4] = {}, c1[4] = {};
    mma_bf16_k64(c0, c1, ra0, ra1, xv0, xv1);
#pragma unroll
    for (int i = 0; i < 4; ++i) red[stream][kwarp][i][lane] = c0[i] + c1[i];
    __syncthreads();

    if (tid < UP_CHANNELS * T) {
      const int tk = tid / UP_CHANNELS, ch = tid % UP_CHANNELS;
      const int i = ((ch >> 3) << 1) | (tk & 1);
      const int l = ((ch & 7) << 2) | (tk >> 1);
      float out_sum = 0.f;
#pragma unroll
      for (int s = 0; s < NHC; ++s) {
        const float sum = (red[s][0][i][l] + red[s][1][i][l]) + (red[s][2][i][l] + red[s][3][i][l]);
        const float weight = hc_sigmoid(bfr(sum));
        const float xval = hc_ldcg(io.xn + static_cast<size_t>(tk) * HS + s * HID + item * UP_CHANNELS + ch);
        out_sum = fmaf(weight, xval, out_sum);
      }
      const int offset = tk * HID + item * UP_CHANNELS + ch;
      const bf16 result = f2b(out_sum * (1.0f / NHC));
      io.u[offset] = result;
      if (io.aux_u) io.aux_u[offset] = result;
    }
    __syncthreads();
  }
  if (sig_dag != DAG_COUNT) q4_dag_signal(sig_dag);
}
#endif

__device__ __noinline__ void hc_down_run(const StepArgs& a, int layer, int kind, PhaseSmem ps) {
  HcW w;
  HcIo io;
  hc_bind(a, layer, kind, w, io);
#if Q4_ARCH_SM103
  hc_down_sm103(w, io, w.has_inject ? HC_ROWS : HC_LOW, ps, nullptr, false);
#else
  const int groups = (w.has_inject ? HC_ROWS : HC_LOW) / 4;
  if (io.T > 4) {
    hc_down_split(w, io, groups, ps, nullptr);
  } else {
    hc_down_tokens(w, io, groups, ps, nullptr);
  }
#endif
}

__device__ __noinline__ void hc_mixer_run(const StepArgs& a, int layer, int kind, PhaseSmem ps, bool fused_moe_round = false
#if Q4_ARCH_SM103
                                          , uint32_t dag_flags = 0u
#endif
                                          );

__device__ __forceinline__ void hc_p1_run(const StepArgs& a, int layer, int kind, int stage, PhaseSmem ps) {
#if Q4_ARCH_SM103
  const int base_stage = stage & Q4_ARG_BASE_MASK;
  const uint32_t dag_flags = static_cast<uint32_t>(stage) & ~static_cast<uint32_t>(Q4_ARG_BASE_MASK);
  if (base_stage == HC_NORM) {
    hc_norm_run(a, layer, kind, ps);
  } else if (base_stage == HC_DOWN) {
    hc_down_run(a, layer, kind, ps);
  } else {
    hc_mixer_run(a, layer, kind, ps, base_stage == Q4_HC_MIXER_WHOLE_FUSED_MOE, dag_flags);
  }
#else
  if (stage == HC_NORM) {
    hc_norm_run(a, layer, kind, ps);
  } else if (stage == HC_DOWN) {
    hc_down_run(a, layer, kind, ps);
  } else {
    hc_mixer_run(a, layer, kind, ps, false);
  }
#endif
}

// A warp owns the complete K reduction for sixteen rows and eight tokens.
template<int K, int XSTRIDE>
__device__ __forceinline__ void hc_dot16(const bf16* w, const bf16* x, int lane, float (&acc)[4]) {
  const int row = lane >> 2, col = (lane & 3) * 2;
  const bf16* a = w + row * K + col;
  const bf16* b = x + row * XSTRIDE + col;
#pragma unroll 4
  for (int k = 0; k < K; k += 16) {
    mma_bf16(acc, *reinterpret_cast<const uint32_t*>(a + k),
             *reinterpret_cast<const uint32_t*>(a + 8 * K + k),
             *reinterpret_cast<const uint32_t*>(a + k + 8),
             *reinterpret_cast<const uint32_t*>(a + 8 * K + k + 8),
             *reinterpret_cast<const uint32_t*>(b + k), *reinterpret_cast<const uint32_t*>(b + k + 8));
  }
}

constexpr int UP_STREAM_BYTES = UP_CHANNELS * HC_LOW * sizeof(bf16);
constexpr int UP_GATE = TMAX * HC_LS * sizeof(bf16);
constexpr int UP_OUT = UP_GATE + NHC * UP_CHANNELS * TMAX * sizeof(float);
constexpr int UP_XN = UP_OUT + TMAX * UP_CHANNELS * sizeof(bf16);
constexpr int UP_TEMP_END = UP_XN + NHC * TMAX * UP_CHANNELS * sizeof(bf16);
// With three down groups, the PRO 6000 can keep up weights live in the same 94 KiB phase allocation.
#if Q4_HC_SM120 && Q4_DRAFT_NVFP4
constexpr bool HC_STAGGER_UP = true;
#else
constexpr bool HC_STAGGER_UP = false;
#endif
constexpr int UP_WS = Q4_ARCH_SM103 || HC_STAGGER_UP ? ((HC_DOWN_BAR + 8 + 127) & ~127) : UP_TEMP_END;
constexpr int UP_BAR = UP_WS + NHC * UP_STREAM_BYTES;
static_assert(UP_TEMP_END <= UP_WS && UP_BAR + 8 <= PHASE_SMEM_BYTES);
static_assert(!Q4_HC_SM121 || UP_BAR + 8 <= HC_NORM_OFFSET);

// Keep CTA zero on the up projection; the other up CTAs use the high end of the grid.
__device__ __forceinline__ int hc_up_item() {
  return Q4_HC_VECTOR_COPY ? blockIdx.x : (blockIdx.x == 0 ? 0 : gridDim.x - blockIdx.x);
}

__device__ __forceinline__ void hc_up_weights(const HcW& w, PhaseSmem ps, int item, bool initialize = true) {
#if Q4_HC_VECTOR_COPY
  const uint32_t sbase = smem_u32(ps.base);
  const uint64_t pol = pol_evict_first();
  for (int idx = threadIdx.x; idx < NHC * UP_STREAM_BYTES / 16; idx += NTHREADS) {
    const int stream = idx / (UP_STREAM_BYTES / 16), off = idx % (UP_STREAM_BYTES / 16);
    const bf16* src = w.up + static_cast<size_t>(stream * HID + item * UP_CHANNELS) * HC_LOW;
    const int row = (off >> 5) & 15, k = (off >> 1) & 15;
    const int dst = k * 32 + row * 2 + (off & 1);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(sbase + UP_WS + stream * UP_STREAM_BYTES + dst * 16), "l"(src + off * 8), "l"(pol) : "memory");
  }
#else
  const uint32_t bar = smem_u32(ps.base + UP_BAR);
  if (initialize) hc_start_bar(bar);
  if (threadIdx.x == 0) {
    mbar_expect_tx(bar, NHC * UP_STREAM_BYTES);
#pragma unroll
    for (int s = 0; s < NHC; ++s) {
      bulk_g2s_pol(smem_u32(ps.base + UP_WS + s * UP_STREAM_BYTES),
                   w.up + (s * HID + item * UP_CHANNELS) * HC_LOW, UP_STREAM_BYTES, bar, pol_evict_first());
    }
  }
#endif
}

// Arrange 16-by-16 MMA fragments contiguously before waiting for the reduced rows.
__device__ __forceinline__ void hc_prepare_up(PhaseSmem ps, uint32_t parity = 0) {
#if Q4_HC_VECTOR_COPY
  asm volatile("cp.async.wait_all;" ::: "memory");
#else
  mbar_wait(smem_u32(ps.base + UP_BAR), parity);
  auto* w = reinterpret_cast<uint4*>(ps.base + UP_WS);
  for (int i = threadIdx.x; i < NHC * UP_STREAM_BYTES / 16; i += NTHREADS) {
    const int row = (i >> 5) & 15, k = (i >> 1) & 15;
    if (row < k) {
      const int j = (i & ~511) + k * 32 + row * 2 + (i & 1);
      const uint4 v = w[i], u = w[j];
      w[i] = u;
      w[j] = v;
    }
  }
#endif
  __syncthreads();
}

__device__ __forceinline__ void hc_up_run(const HcW& w, const HcIo& io, PhaseSmem ps, uint32_t* sync,
                                          bool issued, int direct_items = 0) {
  const int cta = hc_up_item();
  if (cta >= UP_ITEMS) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int T = io.T;
  bf16* lr = reinterpret_cast<bf16*>(ps.base);
  float* gate = reinterpret_cast<float*>(ps.base + UP_GATE);
  bf16* out = reinterpret_cast<bf16*>(ps.base + UP_OUT);
  if (!issued) hc_up_weights(w, ps, cta);
  if constexpr (!Q4_HC_VECTOR_COPY) hc_prepare_up(ps);
  if (direct_items) {
    hc_wait(sync + SYNC_ITEMS, direct_items);
  } else if (sync) {
    uint32_t* ready = sync + 2 * SYNC_SLOT + cta;
    hc_wait(ready, 1);
    if (tid == 0) *ready = 0;
  }

  // Fetch the epilogue operand while the split sums and up weights are being consumed.
  const auto stage_xn = [&](int item) {
    constexpr int VECS = UP_CHANNELS / 8;
    if (tid < NHC * TMAX * VECS) {
      const int stream = tid / (TMAX * VECS), token = (tid / VECS) % TMAX, offset = (tid % VECS) * 8;
      if (token < T) {
        const bf16* src = io.xn + token * HS + stream * HID + item * UP_CHANNELS + offset;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                     "r"(smem_u32(ps.base + UP_XN + tid * 16)), "l"(src) : "memory");
      }
    }
  };
  if constexpr (!Q4_HC_SM121) stage_xn(cta);
  const int r = tid >> 1, half = tid & 1;
  if (Q4_HC_VECTOR_COPY && T > 4) {
    if (tid < TMAX * HC_LS / 8) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                   "r"(smem_u32(lr + tid * 8)), "l"(hc_lr(io) + tid * 8) : "memory");
    }
  } else {
    hc_write_low(io, hc_sum_splits(io, r, half), r, half, lr);
    if (cta == 0 && w.has_inject && tid < 8)
      hc_write_low(io, hc_sum_splits(io, HC_LOW + r, half), HC_LOW + r, half, lr);
  }
  if constexpr (Q4_HC_VECTOR_COPY) asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();

  uint32_t parity = 0;
  for (int item = cta; item < UP_ITEMS; item += gridDim.x) {
    if (item != cta) {
      hc_up_weights(w, ps, item, !Q4_HC_SM121);
      if constexpr (!Q4_HC_SM121) stage_xn(item);
      hc_prepare_up(ps, parity);
    }
    if (warp < NHC * UP_TILES_PER_CTA) {
      float acc[4] = {};
      const bf16* ws = reinterpret_cast<const bf16*>(ps.base + UP_WS) + warp * 16 * HC_LOW;
#pragma unroll 4
      for (int k = 0; k < HC_LOW; k += 16) hc_dot16<16, HC_LS>(ws + k * 16, lr + k, lane, acc);
      float* dst = gate + (warp * 16 + (lane >> 2)) * TMAX + 2 * (lane & 3);
      *reinterpret_cast<float2*>(dst) = make_float2(hc_sigmoid(bfr(acc[0])), hc_sigmoid(bfr(acc[1])));
      *reinterpret_cast<float2*>(dst + 8 * TMAX) = make_float2(hc_sigmoid(bfr(acc[2])), hc_sigmoid(bfr(acc[3])));
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    if (tid < UP_CHANNELS * T) {
      const int tk = tid / UP_CHANNELS, ch = tid % UP_CHANNELS;
      float sum = 0.f;
#pragma unroll
      for (int stream = 0; stream < NHC; ++stream) {
        const float weight = gate[(stream * UP_CHANNELS + ch) * TMAX + tk];
        if constexpr (Q4_HC_SM121) {
          const bf16* xn = io.xn + tk * HS + stream * HID + item * UP_CHANNELS;
          sum = fmaf(weight, b2f(xn[ch]), sum);
        } else {
          const bf16* xn = reinterpret_cast<const bf16*>(ps.base + UP_XN);
          sum = fmaf(weight, b2f(xn[(stream * TMAX + tk) * UP_CHANNELS + ch]), sum);
        }
      }
      if constexpr (Q4_HC_SM121) {
        const int offset = tk * HID + item * UP_CHANNELS + ch;
        const bf16 result = f2b(sum / NHC);
        io.u[offset] = result;
        if (io.aux_u) io.aux_u[offset] = result;
      } else {
        out[tid] = f2b(sum / NHC);
      }
    }
    if constexpr (!Q4_HC_SM121) {
      __syncthreads();
      if (tid < UP_CHANNELS * T / 8) {
        const int offset = (tid / (UP_CHANNELS / 8)) * HID + item * UP_CHANNELS + (tid % (UP_CHANNELS / 8)) * 8;
        const uint4 v = reinterpret_cast<const uint4*>(out)[tid];
        *reinterpret_cast<uint4*>(io.u + offset) = v;
        if (io.aux_u) *reinterpret_cast<uint4*>(io.aux_u + offset) = v;
      }
    }
    if constexpr (Q4_HC_VECTOR_COPY) {
      __syncthreads();
    } else {
      if (Q4_HC_SM121 && item + gridDim.x < UP_ITEMS) {
        fence_proxy_async();
        __syncthreads();
        parity ^= 1;
      } else {
        hc_retire(ps.base + UP_WS, NHC * UP_STREAM_BYTES, smem_u32(ps.base + UP_BAR));
      }
    }
  }
}

__device__ __noinline__ void hc_p2_run(const StepArgs& a, int layer, int kind, PhaseSmem ps) {
  HcW w;
  HcIo io;
  hc_bind(a, layer, kind, w, io);
#if Q4_ARCH_SM103
  hc_up_sm103(w, io, ps, nullptr, 0);
#else
  hc_up_run(w, io, ps, nullptr, false);
#endif
}

// The whole mixer in one phase, in the stages' arithmetic: rows, then the down projection's items once every row is
// normalized, then the up projection's tiles once every item is reduced.
__device__ __noinline__ void hc_mixer_run(const StepArgs& a, int layer, int kind, PhaseSmem ps, bool fused_moe_round
#if Q4_ARCH_SM103
                                          , uint32_t dag_flags
#endif
                                          ) {
  HcW w;
  HcIo io;
  hc_bind(a, layer, kind, w, io, fused_moe_round);
  uint32_t* sync = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(a.scratch[SCR_HC]) + SCR_SYNC);
  const int groups = (w.has_inject ? HC_ROWS : HC_LOW) / 4;
  uint32_t* base = sync;
  const bool first = layer == 0 && kind == HC_ATTN;
  const bool direct = !first && kind != HC_FINAL && a.nphase && __ldcg(base + SYNC_PLAN);
  if (blockIdx.x == 0 && threadIdx.x == 0 && (direct || kind == HC_FINAL)) {
    uint32_t* previous = base + (kind != HC_MLP) * SYNC_SLOT;
    previous[SYNC_ROWS] = 0;
    previous[SYNC_ITEMS] = 0;
    if (kind == HC_FINAL) base[SYNC_PLAN] = 0;
  }
  sync += (kind == HC_MLP) * SYNC_SLOT;
#if Q4_ARCH_SM103
  const int total_rows = w.has_inject ? HC_ROWS : HC_LOW;
  const int items = ((total_rows + 15) / 16) * HC_SPLITS_103;
  const uint32_t wait_dag = (dag_flags & Q4_ARG_DAG_WAIT)
                                ? (kind == HC_MLP ? DAG_B_ATTN : DAG_MOE_DONE)
                                : DAG_COUNT;
  hc_gather_early(a, layer, kind, ps);
  const uint32_t rows = hc_norm_rows(w, io, ps, wait_dag);
  if (rows > 0) hc_signal(sync + SYNC_ROWS, rows);
  if (blockIdx.x == 0 && threadIdx.x == 0 && kind != HC_FINAL) {
    const HcW& next = kind == HC_ATTN ? a.layers[layer].mlp_hc
                                      : (layer + 1 < NLAYER ? a.layers[layer + 1].attn_hc : a.g.final_mixer);
    if (next.hc_norm != nullptr) prefetch_l2_pol(next.hc_norm, HS * sizeof(bf16), pol_evict_last());
  }
  hc_down_sm103(w, io, total_rows, ps, sync, direct);
  const uint32_t sig_dag = (dag_flags & Q4_ARG_DAG_SIG)
                               ? (kind == HC_MLP ? DAG_U_MOE : (kind == HC_ATTN ? DAG_U_ATTN : DAG_COUNT))
                               : DAG_COUNT;
  hc_up_sm103(w, io, ps, sync, direct ? items : 0, sig_dag);
#else
  const int items = io.T > 4 ? hc_down_items(groups) : groups;
  const int up = hc_up_item();
  const bool issued = up < UP_ITEMS && (Q4_ARCH_SM103 || (HC_STAGGER_UP && (up & 1) == 0) || hc_down_cta() >= items);
  hc_gather_early(a, layer, kind, ps);
  if (issued) hc_up_weights(w, ps, up);
  const uint32_t rows = hc_norm_rows(w, io, ps);
  if (rows > 0) hc_signal(sync + SYNC_ROWS, rows);
  // the next mixer's norm weights into L2 ahead of its rows (they are read once per step, else from HBM)
  if (blockIdx.x == 0 && threadIdx.x == 0 && kind != HC_FINAL) {
    const HcW& next = kind == HC_ATTN ? a.layers[layer].mlp_hc
                                      : (layer + 1 < NLAYER ? a.layers[layer + 1].attn_hc : a.g.final_mixer);
    if (next.hc_norm != nullptr) prefetch_l2_pol(next.hc_norm, HS * sizeof(bf16), pol_evict_last());
  }
  if (io.T > 4) {
    hc_down_split(w, io, groups, ps, sync, direct);
  } else {
    hc_down_tokens(w, io, groups, ps, sync, direct);
  }
  hc_up_run(w, io, ps, sync, issued, direct ? items : 0);
#endif
  // These are the first rows each successor CTA consumes after the cooperative phase boundary.
  if (Q4_HC_SM121 && direct && threadIdx.x == 0) {
    // Match q4_gdn::Projection<HID>::ROWS and q4_moe::{ROUTER_ROWS, SE_PAIRS} on Spark.
    constexpr int GDN_TILE_ROWS = 8, ROUTER_TILE_ROWS = 16, SHARED_TILE_ROWS = ROUTER_TILE_ROWS / 2;
    const LayerTable& lt = a.layers[layer];
    const int block = blockIdx.x;
    if (kind == HC_ATTN && !lt.kind && lt.gdn.in_proj_qkvz) {
      const int row = GDN_TILE_ROWS * (block * (GDN_QKV / GDN_TILE_ROWS) / int(gridDim.x));
      prefetch_l2_pol(lt.gdn.in_proj_qkvz + row * HID, GDN_TILE_ROWS * HID * sizeof(bf16), pol_evict_first());
    }
    if (kind == HC_MLP && block < NEXP / ROUTER_TILE_ROWS && lt.moe.router) {
      prefetch_l2_pol(lt.moe.router + block * ROUTER_TILE_ROWS * HID, ROUTER_TILE_ROWS * HID * sizeof(bf16), pol_evict_first());
    }
    const int se = block - NEXP / ROUTER_TILE_ROWS - 1;
    if (kind == HC_MLP && se >= 0 && se < MOE_INTER / SHARED_TILE_ROWS && lt.moe.se_gate_up) {
      for (int half = 0; half < 2; ++half) {
        const bf16* weight = lt.moe.se_gate_up + (half * MOE_INTER + se * SHARED_TILE_ROWS) * HID;
        prefetch_l2_pol(weight, SHARED_TILE_ROWS * HID * sizeof(bf16), pol_evict_first());
      }
    }
  }
  if (first && blockIdx.x == 0) hc_check_plan(a, base);
}

// ============================================================================================================================
// PLE (layer 1): 128-byte FP8 table gather (HBM or UVA pinned host) + 10240x2048 kv_proj + sqrt(2048) gate + dilated conv
// ============================================================================================================================
__device__ __forceinline__ int64_t ple_tok(const StepIn& in, int p) {
  return p < 0 ? static_cast<int64_t>(in.ngram_ctx[p + 2]) : static_cast<int64_t>(in.ids[p]);
}

__device__ __forceinline__ int64_t ple_id(const StepIn& in, const int64_t* constants, int t, int h) {
  const int64_t* mult = constants;
  const int64_t* sizes = constants + 3;
  const int64_t* offsets = sizes + PLE_HEADS;
  const int64_t t0 = ple_tok(in, t), c1 = ple_tok(in, t - 1);
  int64_t c2 = ple_tok(in, t - 2);
  if (c1 == PLE_EOS) c2 = PLE_EOS;
  uint64_t mixed = static_cast<uint64_t>(t0) * static_cast<uint64_t>(mult[0]) ^
                   (static_cast<uint64_t>(c1) * static_cast<uint64_t>(mult[1]));
  if (h >= 8) mixed ^= static_cast<uint64_t>(c2) * static_cast<uint64_t>(mult[2]);
  const uint64_t size = sizes[h];
  const bool negative = (mixed >> 63) != 0;
  uint64_t remainder = negative ? 0ull - mixed : mixed;
  // Shift/subtract also handles INT64_MIN without a floating-point quotient estimate.
  for (int shift = __clzll(size) - __clzll(remainder); shift >= 0; --shift) {
    const uint64_t divisor = size << shift;
    if (remainder >= divisor) remainder -= divisor;
  }
  if (negative && remainder) remainder = size - remainder;
  return static_cast<int64_t>(remainder) + offsets[h];
}

__device__ __forceinline__ void ple_unpack(uint4 raw, float scale, uint4* dst) {
  const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
  uint32_t o[8];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const auto fp8 = static_cast<__nv_fp8x2_storage_t>((rw[e] >> (16 * p)) & 0xffffu);
      const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(fp8, __NV_E4M3);
      const float2 fv = __half22float2(__half2(hr));
      o[e * 2 + p] = pack_bf16x2(fv.x * scale, fv.y * scale);
    }
  }
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// Resolve all token/head hashes before issuing the mapped loads. A single CTA owns the small
// (at most 16 KiB) gather, including collisions across heads whose table ranges overlap.
__device__ __noinline__ void ple_gather_host(const StepArgs& a, PhaseSmem ps) {
  if (blockIdx.x != 0) return;
  constexpr int entries = TMAX * PLE_HEADS, segments = PLE_TAB_COLS / 16;
  static_assert(entries <= NTHREADS);
  static_assert(entries * (sizeof(int64_t) + sizeof(int) + PLE_TAB_COLS) <= PHASE_SMEM_BYTES);
  auto* ids = reinterpret_cast<int64_t*>(ps.base);
  auto* owner = reinterpret_cast<int*>(ids + entries);
  auto* raw = reinterpret_cast<uint4*>(owner + entries);
  const StepIn& in = *a.in;
  const int tid = threadIdx.x, live = in.T * PLE_HEADS;
  if (tid < live) ids[tid] = ple_id(in, a.g.ngram_consts, tid / PLE_HEADS, tid % PLE_HEADS);
  __syncthreads();
  if (tid < live) {
    int first = 0;
    while (ids[first] != ids[tid]) ++first;
    owner[tid] = first;
  }
  __syncthreads();
  for (int v = tid; v < live * segments; v += NTHREADS) {
    const int row = v / segments;
    if (owner[row] == row) {
      const uint4* src = reinterpret_cast<const uint4*>(a.g.ngram_table + ids[row] * PLE_TAB_COLS);
      raw[v] = __ldcg(src + v % segments);
    }
  }
  __syncthreads();
  auto* gather = reinterpret_cast<bf16*>(reinterpret_cast<uint8_t*>(a.scratch[SCR_HC]) + SCR_GATHER);
  for (int v = tid; v < live * segments; v += NTHREADS) {
    ple_unpack(raw[owner[v / segments] * segments + v % segments], bfr(a.g.ngram_weight_scale),
               reinterpret_cast<uint4*>(gather + v * 16));
  }
  __syncthreads();
}

// All warps share the gathered token rows.
__device__ __noinline__ void ple_kv_run(const StepArgs& a, PhaseSmem ps) {
  const StepIn& in = *a.in;
  const GlobalW& g = a.g;
  bf16* kv_out = reinterpret_cast<bf16*>(reinterpret_cast<uint8_t*>(a.scratch[SCR_HC]) + SCR_KV);
  uint8_t* smem = ps.base;
  bf16* xs = reinterpret_cast<bf16*>(smem);
  int64_t* ids_s = reinterpret_cast<int64_t*>(smem + TMAX * HC_XS * 2);

  static_assert(TMAX * HC_XS * 2 + TMAX * PLE_HEADS * sizeof(int64_t) <= PHASE_SMEM_BYTES);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, c4 = lane & 3;
  const int T = in.T;
  static_assert(SCR_GATHER + TMAX * HID * sizeof(bf16) <= (2u << 20));
  bf16* gather = reinterpret_cast<bf16*>(reinterpret_cast<uint8_t*>(a.scratch[SCR_HC]) + SCR_GATHER);
  const float scale = bfr(g.ngram_weight_scale);
  // SM103 keeps the single-expression token predicate and forms the shared destination inside each branch.
  if constexpr (!HC_HOST_TABLES) {
    for (int i = tid; i < T * PLE_HEADS; i += NTHREADS) {
      const int t = i / PLE_HEADS;
      if (!Q4_ARCH_SM103 || t < T) ids_s[i] = ple_id(in, g.ngram_consts, t, i % PLE_HEADS);
    }
    __syncthreads();
    for (int i = tid; i < TMAX * HID / 16; i += NTHREADS) {
      const int t = i / (HID / 16), v = i % (HID / 16);
      auto destination = [&]() { return reinterpret_cast<uint4*>(xs + t * HC_XS + v * 16); };
      uint4* dst = Q4_ARCH_SM103 ? nullptr : destination();
      if (t < T) {
        const int64_t id = ids_s[i / (PLE_TAB_COLS / 16)];
        const uint4* table_row = reinterpret_cast<const uint4*>(g.ngram_table + id * PLE_TAB_COLS);
        const uint4 raw = __ldcg(table_row + v % (PLE_TAB_COLS / 16));
        if constexpr (Q4_ARCH_SM103) dst = destination();
        ple_unpack(raw, scale, dst);
      } else {
        if constexpr (Q4_ARCH_SM103) dst = destination();
        dst[0] = dst[1] = make_uint4(0, 0, 0, 0);
      }
    }
  } else {
    if (!ple_gather_at_layer_zero(a)) {
      ple_gather_host(a, ps);
      cooperative_groups::this_grid().sync();
    }
    for (int i = tid; i < TMAX * HID / 8; i += NTHREADS) {
      const int t = i / (HID / 8), v = i % (HID / 8);
      const bf16* src = gather + (t < T ? t : 0) * HID + v * 8;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                   "r"(smem_u32(xs + t * HC_XS + v * 8)), "l"(src), "r"(t < T ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
  }
  __syncthreads();

  constexpr int TILES = 4, ROWS = 16 * TILES, WIDTH = Q4_ARCH_SM103 ? 1024 : 256;
  constexpr int WS = TMAX * HC_XS * sizeof(bf16) + TMAX * PLE_HEADS * sizeof(int64_t);
  constexpr int BAR = WS + ROWS * WIDTH * sizeof(bf16);
  static_assert(BAR + 8 <= PHASE_SMEM_BYTES && PLE_KV_ROWS % ROWS == 0);
  uint32_t bar = smem_u32(smem + BAR);
  for (int item = blockIdx.x; item < PLE_KV_ROWS / ROWS; item += gridDim.x) {
    hc_start_bar(bar);
    float acc[4] = {};
    for (int k = 0; k < HID; k += WIDTH) {
      if (tid == 0) mbar_expect_tx(bar, ROWS * WIDTH * sizeof(bf16));
      if (tid < ROWS) {
        bulk_g2s_pol(smem_u32(smem + WS) + tid * WIDTH * 2,
                     g.ple_kv + (item * ROWS + tid) * HID + k, WIDTH * 2, bar, pol_evict_first());
      }
      mbar_wait(bar, (k / WIDTH) & 1);
      if (warp < TILES) {
        hc_dot16<WIDTH, HC_XS>(reinterpret_cast<const bf16*>(smem + WS) + warp * 16 * WIDTH, xs + k, lane, acc);
      }
      fence_proxy_async();
      __syncthreads();
    }
    if (warp < TILES) {
      const int r = item * ROWS + warp * 16 + g8;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tk = 2 * c4 + i;
        if (tk < T) {
          kv_out[tk * PLE_KV_ROWS + r] = f2b(acc[i]);
          kv_out[tk * PLE_KV_ROWS + r + 8] = f2b(acc[2 + i]);
        }
      }
    }
    hc_retire(smem + WS, ROWS * WIDTH * sizeof(bf16), bar);
  }
}

// Four warps reduce two vectors of eight adjacent channels per lane.
template<bool SQUARE>
__device__ __forceinline__ float ple_sum(const float (&values)[16], float* red) {
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = SQUARE ? values[i] * values[i] : values[i];
  float parity[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float lo = (v[i] + v[i+2]) + (v[i+4] + v[i+6]);
    const float hi = (v[i+8] + v[i+10]) + (v[i+12] + v[i+14]);
    parity[i] = lo + hi;
  }
  const float sum = warp_sum(parity[0] + parity[1]);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  asm volatile("bar.sync 1, 128;" ::: "memory");
  const float result = (red[0] + red[2]) + (red[1] + red[3]);
  asm volatile("bar.sync 1, 128;" ::: "memory");
  return result;
}

__device__ __noinline__ void ple_gate_run(const StepArgs& a, PhaseSmem ps) {
  const StepIn& in = *a.in;
  const GlobalW& g = a.g;
  const int tid = threadIdx.x;
  if (tid >= 128) return;
  uint8_t* sc = reinterpret_cast<uint8_t*>(a.scratch[SCR_HC]);
  const bf16* kv = reinterpret_cast<const bf16*>(sc + SCR_KV);
  bf16* gated = reinterpret_cast<bf16*>(sc + SCR_GATED);
  bf16* conv_in = reinterpret_cast<bf16*>(sc + SCR_CONVIN);
  float* red = reinterpret_cast<float*>(ps.base);

  for (int work = blockIdx.x; work < in.T * NHC; work += gridDim.x) {
    const int t = work / NHC, stream = work % NHC;
    const int row = t * HS + stream * HID;
    const float winj = 2.f * hc_sigmoid(hc_ldcg(a.act.J_moe + t * 8 + stream) / NHC);
    float key[16], query[16], products[16];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int i = tid * 8 + half * 1024;
      const uint4 h = __ldcg(reinterpret_cast<const uint4*>(a.act.H[0] + row + i));
      const uint4 b = __ldcg(reinterpret_cast<const uint4*>(a.act.B_moe + t * HID + i));
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(kv + t * PLE_KV_ROWS + stream * HID + i));
      uint4 q;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float x = bfr(fmaf(b2f(reinterpret_cast<const bf16*>(&b)[e]), winj,
                                 b2f(reinterpret_cast<const bf16*>(&h)[e])));
        query[half * 8 + e] = x;
        key[half * 8 + e] = b2f(reinterpret_cast<const bf16*>(&v)[e]);
        reinterpret_cast<bf16*>(&q)[e] = f2b(x);
      }
      *reinterpret_cast<uint4*>(a.act.H[1] + row + i) = q;
    }
    float rk, rq;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rk) : "f"(ple_sum<true>(key, red) / HID + 1e-6f));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rq) : "f"(ple_sum<true>(query, red) / HID + 1e-6f));
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int i = stream * HID + tid * 8 + half * 1024;
      const uint4 kw = __ldg(reinterpret_cast<const uint4*>(g.ple_norm_key + i));
      const uint4 qw = __ldg(reinterpret_cast<const uint4*>(g.ple_norm_query + i));
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int k = 8 * half + e;
        const float kn = bfr((key[k] * rk) * (1.f + b2f(reinterpret_cast<const bf16*>(&kw)[e])));
        const float qn = bfr((query[k] * rq) * (1.f + b2f(reinterpret_cast<const bf16*>(&qw)[e])));
        products[k] = bfr(kn * qn);
      }
    }
    const float dot = bfr(ple_sum<false>(products, red));
    float scaled, mag;
    asm("div.full.f32 %0, %1, %2;" : "=f"(scaled) : "f"(dot), "f"(PLE_GATE_INV_SCALE));
    const float d = bfr(scaled);
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(mag) : "f"(fmaxf(fabsf(d), 1e-6f)));
    const float sign = d > 0.f ? 1.f : (d < 0.f ? -1.f : 0.f);
    const float gate = isnan(d) ? d : bfr(hc_sigmoid(sign * bfr(mag)));
    float gt[16];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int i = tid * 8 + half * 1024;
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(kv + t * PLE_KV_ROWS + HS + i));
      uint4 packed;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        gt[half * 8 + e] = bfr(gate * b2f(reinterpret_cast<const bf16*>(&v)[e]));
        reinterpret_cast<bf16*>(&packed)[e] = f2b(gt[half * 8 + e]);
      }
      *reinterpret_cast<uint4*>(gated + row + i) = packed;
    }
    float rg;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rg) : "f"(ple_sum<true>(gt, red) / HID + 1e-6f));
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int i = tid * 8 + half * 1024;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(g.ple_norm_conv + stream * HID + i));
      uint4 packed;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        reinterpret_cast<bf16*>(&packed)[e] = f2b((gt[half * 8 + e] * rg) *
                                                  (1.f + b2f(reinterpret_cast<const bf16*>(&v)[e])));
      }
      *reinterpret_cast<uint4*>(conv_in + row + i) = packed;
    }
  }
}

__device__ __noinline__ void ple_conv_run(const StepArgs& a) {
  const StepIn& in = *a.in;
  const GlobalW& g = a.g;
  const int T = in.T;
  // A request's later steps resume after the rows vLLM counts as accepted: 1 once it moved the state to a new block.
  const int slot_off = (in.flags & 1) ? 0 : min(max(__ldcg(in.committed_ptr) - 1, 0), g.ple_conv_rows - 9);
  const int r_slot = in.mamba_slots[g.ple_mamba_group][0];
  const int w_slot = in.mamba_slots[g.ple_mamba_group][1];
  const bf16* state_in = g.ple_conv_state_base + static_cast<size_t>(r_slot) * g.ple_conv_slot_stride;
  bf16* state_out = g.ple_conv_state_base + static_cast<size_t>(w_slot) * g.ple_conv_slot_stride;

  uint8_t* sc = reinterpret_cast<uint8_t*>(a.scratch[SCR_HC]);
  const bf16* gated = reinterpret_cast<const bf16*>(sc + SCR_GATED);
  const bf16* conv_in = reinterpret_cast<const bf16*>(sc + SCR_CONVIN);
  const bf16* x_in = a.act.H[1];
  bf16* out = a.act.H[0];

  for (int c = blockIdx.x * NTHREADS + threadIdx.x; c < HS; c += gridDim.x * NTHREADS) {
    // Capture the whole history before shifting it, including when both slots alias.
    bf16 hist[9];
#pragma unroll
    for (int h = 0; h < 9; ++h) hist[h] = state_in[static_cast<size_t>(slot_off + h) * HS + c];
#pragma unroll
    for (int h = 0; h < 8; ++h) state_out[static_cast<size_t>(h) * HS + c] = hist[h + 1];

    float wk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) wk[k] = b2f(g.ple_conv1d[c * 4 + k]);

    for (int t = 0; t < T; ++t) {
      const size_t idx = static_cast<size_t>(t) * HS + c;
      const bf16 current = conv_in[idx];
      float acc = wk[0] * b2f(hist[0]);
      acc = fmaf(wk[1], b2f(hist[3]), acc);
      acc = fmaf(wk[2], b2f(hist[6]), acc);
      const float conv = bfr(fmaf(wk[3], b2f(current), acc));
      const float act = bfr(conv * hc_sigmoid(conv));
      out[idx] = f2b(b2f(x_in[idx]) + bfr(b2f(gated[idx]) + act));

      if (8 + t < g.ple_conv_rows) state_out[static_cast<size_t>(8 + t) * HS + c] = current;
#pragma unroll
      for (int h = 0; h < 8; ++h) hist[h] = hist[h + 1];
      hist[8] = current;
    }
  }
}

}  // namespace q4_hc

#undef Q4_HC_SM120
#undef Q4_HC_VECTOR_COPY
