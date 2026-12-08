// Paged attention of a step's decode or verify rows on the tensor cores (tcgen05): T query tokens per request, causal
// within the block, over vLLM's bf16 KV cache; one CTA per SM takes an equal share of the step's pages and piece starts
// and a second kernel (programmatic dependent launch) merges the requests' pieces split over CTAs.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <mutex>
#include <optional>
#include <unordered_map>

#include "sync.cuh"
#include "tcgen05.cuh"

namespace {

constexpr int HD = 256;                          // head dim
constexpr int PAGE = 64;                         // tokens per KV cache kernel block
constexpr int PV_TOKENS = 16;                    // keys per probability-value MMA
constexpr int BOX_COLS = 64;                     // bf16 per TMA box row: the 128-byte swizzle span
constexpr uint32_t BOX_BYTES = PAGE * 128;       // a box: a page's 64 rows of 128 bytes
constexpr uint32_t STAGE_BYTES = 4 * BOX_BYTES;  // a page's K or V: 4 boxes of 64 dims
constexpr int MAX_ROWS = 48;                     // query rows per KV head (GQA group x T) at most
constexpr int MAX_REQUESTS = 256;
constexpr int MAX_SEGMENTS = 512;                // requests x KV heads
constexpr int NUM_WARPS = 6;                     // the producer, the MMA issuer, 4 epilogue warps
constexpr int THREADS = NUM_WARPS * 32;
constexpr int W_PRODUCER = 0, W_MMA = 1, W_EPILOGUE = 2;
constexpr int EPILOGUE_THREADS = 128;
constexpr int MERGE_THREADS = 256;               // the merge kernel's CTA: fits an SM beside an attention CTA
constexpr int MERGE_CTAS_PER_SM = 3;            // merge CTAs per SM: as many items in flight as the registers allow
constexpr int MERGE_ITEMS = 2;                   // 4-dim row items a merge thread loads at once
constexpr int MERGE_CHUNK = 4;                   // pieces an item loads at once
// a piece's start (its query rows into TMEM, the pipeline's restart) costs about a page per this many query tokens,
// plus one: so many units head every segment, so that the equal shares weigh the pieces they start
constexpr int PIECE_START_TOKENS_PER_PAGE = 2;
constexpr int TP1_PAGE_SHIFT = 1;  // one scheduling unit holds two adjacent KV pages
constexpr uint32_t TMEM_COLS = 512;
constexpr uint32_t T_O = 0, T_S = 256, T_Q = 384;  // TMEM columns: O [256], S double buffer [2][64], Q [128]
constexpr float RESCALE_LOG2 = 32.0f;  // O is rescaled once a row's max grows by more (base 2): P, l, O stay finite
constexpr double LOG2_E = 1.4426950408889634;  // the scores' scale into base 2
constexpr uint32_t V_ROW_CHUNKS = 32;            // 16-byte chunks of a V row in a stage: 4 boxes x 8
// kind::f16 instruction descriptors (bf16 x bf16 -> f32, M = 128): S = Q K^T (N 64, K-major keys), O += P V (N 128,
// V MN-major)
constexpr uint32_t ID_QK = (1u << 4) | (1u << 7) | (1u << 10) | ((64u >> 3) << 17) | ((128u >> 4) << 24);
constexpr uint32_t ID_PV = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((128u >> 3) << 17) | ((128u >> 4) << 24);

struct Params {
  const __nv_bfloat16* q;  // [tokens][query heads][HD]
  int64_t q_tok, q_head;   // element strides
  const __nv_bfloat16* key;  // the step's keys and values [tokens][KV heads][HD], written into the cache here
  const __nv_bfloat16* value;
  int64_t k_tok, k_head, v_tok, v_head;
  const int64_t* slot_mapping;  // [tokens]: the cache row of each (kernel block x PAGE + token), negative: none
  __nv_bfloat16* cache;         // [blocks][KV heads][block tokens][K | V]
  int64_t c_block, c_head, c_token;
  __nv_bfloat16* out;
  int64_t o_tok, o_head;
  const int* block_table;  // [requests][pages]: kernel block ids
  int64_t bt_stride;
  const int* seq_lens;     // [requests]: the attended length, the T query tokens last
  float* part_o;           // [slots][MAX_ROWS][HD]: split pieces' unnormalized O
  float* part_ml;          // [slots][MAX_ROWS][2]: their row max (base 2, scaled) and sum
  int64_t part_base;       // first partial slot of this request grid row
  int n, T, group, kv_heads;
  int piece_units;  // the units heading every segment for the start of a piece (PIECE_START_TOKENS_PER_PAGE)
  int page_shift;  // log2 of the tiles in one scheduling unit
  int block_shift;  // log2 of the tiles in one physical cache block
  float scale_log2;

  __host__ __device__ int page_units(int pages) const {
    return (pages + (1 << page_shift) - 1) >> page_shift;
  }

  __device__ int head_pieces(int units, int ctas) const {
    return min(max(units, 1), ctas / kv_heads);
  }

  // Slice the row, page-table and partial buffers to the request assigned to this grid row.
  __device__ Params request(int index, int ctas) const {
    Params one = *this;
    const int64_t token = static_cast<int64_t>(index) * T;
    one.q += token * q_tok;
    one.key += token * k_tok;
    one.value += token * v_tok;
    one.out += token * o_tok;
    one.slot_mapping += token;
    one.block_table += static_cast<int64_t>(index) * bt_stride;
    one.seq_lens += index;
    one.part_base = static_cast<int64_t>(index) * (ctas + kv_heads);
    one.n = 1;
    return one;
  }
};

struct CacheMaps {
  CUtensorMap page, short_values;
};

struct alignas(1024) Smem {
  uint8_t kv[STAGE_BYTES];  // shared by the current page's K and V transfers
  int start[MAX_SEGMENTS + 1];  // the segments' first units (a segment: a request's KV head; its units: its pages)
  int lens[MAX_REQUESTS];
  int warp_sums[NUM_WARPS];
  uint64_t full, empty;
  uint64_t s_full[2], p_ready[2], pv_done[2];
  uint64_t q_ready, o_done, o_free;
  uint32_t tmem_base;
};

struct MergeSmem {
  int start[MAX_SEGMENTS + 1];
  int lens[MAX_REQUESTS];
  int warp_sums[MERGE_THREADS / 32];
};

// ---- PTX helpers ----
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float exp2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}


// ---- the schedule: every role walks the same pieces (a segment's pages within the CTA's units) ----
struct Piece {
  int s, i, h, len;  // segment s: request i, KV head h, its attended length
  int pg0, pg1;      // its pages [pg0, pg1) in this CTA (none for an empty request)
  bool is_whole;     // the CTA holds every unit of the segment
};

struct PieceWalk {
  const Smem& sm;
  const Params& p;
  int segments, s, u0, u1;

  __device__ PieceWalk(const Smem& sm, const Params& p, int S, int u0, int u1)
      : sm(sm), p(p), segments(S), u0(u0), u1(u1) {
    int lo = 0, hi = S - 1;  // the last segment starting at or before u0
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (sm.start[mid] <= u0) lo = mid; else hi = mid - 1;
    }
    s = lo;
  }

  __device__ bool next(Piece& pc) {
    for (;; ++s) {
      if (s >= segments || sm.start[s] + p.piece_units >= u1) return false;
      const int first = sm.start[s] + p.piece_units;  // the segment's first page, after its start's units
      const int a = max(u0, first), b = min(u1, sm.start[s + 1]);
      if (a >= b) continue;  // the CTA holds none of the segment's pages
      pc.s = s;
      pc.i = s / p.kv_heads;
      pc.h = s % p.kv_heads;
      pc.len = sm.lens[pc.i];
      pc.pg0 = pc.len > 0 ? ((a - first) << p.page_shift) : 0;
      pc.pg1 = pc.len > 0 ? min((b - first) << p.page_shift, (pc.len + PAGE - 1) / PAGE) : 0;
      pc.is_whole = a == first && b == sm.start[s + 1];
      ++s;
      return true;
    }
  }
};

// Equal CTA counts per KV head give every CTA a single piece of one request.
struct HeadPieceWalk {
  Piece piece;

  __device__ bool next(Piece& pc) {
    if (piece.s < 0) return false;
    pc = piece;
    piece.s = -1;
    return true;
  }
};

// the requests' lengths into smem and the segments' first units (every thread of the CTA)
template <int NT>
__device__ void schedule(const Params& p, int S, int* start, int* lens, int* warp_sums) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (p.n == 1) {
    const int length = __ldg(p.seq_lens);
    if (tid == 0) lens[0] = length;
    const int units = p.piece_units + max(p.page_units((length + PAGE - 1) / PAGE), 1);
    for (int s = tid; s <= S; s += NT) start[s] = s * units;
    __syncthreads();
    return;
  }
  for (int i = tid; i < p.n; i += NT) lens[i] = __ldg(p.seq_lens + i);
  __syncthreads();
  constexpr int PER = (MAX_SEGMENTS + NT) / NT;  // (MAX_SEGMENTS + 1 offsets)
  int units[PER];
  int total = 0;
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int s = tid * PER + k;
    units[k] = s < S ? p.piece_units + max((lens[s / p.kv_heads] + PAGE - 1) / PAGE, 1) : 0;
    total += units[k];
  }
  int x = total;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  int run = x - total;
  for (int w = 0; w < warp; ++w) run += warp_sums[w];
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    const int s = tid * PER + k;
    if (s <= S) start[s] = run;
    run += units[k];
  }
  __syncthreads();
}

// the CTA holding unit u: the largest c with c U / G <= u
__device__ __forceinline__ int unit_owner(int64_t u, int64_t U, int G) { return (int)(((u + 1) * G - 1) / U); }

// The producer warp writes the step's tokens before issuing each cache page's K and V loads.
__device__ void write_step_tokens(const Params& p, const Piece& pc, int pg, int lane) {
  for (int j = 0; j < p.T; ++j) {
    const int pos = pc.len - p.T + j;
    if (pos < 0 || pos / PAGE != pg) continue;
    const int64_t slot = __ldg(p.slot_mapping + pc.i * p.T + j);
    if (slot < 0) continue;
    const int64_t token = pc.i * p.T + j;
    const uint4* k = reinterpret_cast<const uint4*>(p.key + token * p.k_tok + pc.h * p.k_head);
    const uint4* v = reinterpret_cast<const uint4*>(p.value + token * p.v_tok + pc.h * p.v_head);
    const int64_t block = (slot / PAGE) >> p.block_shift;
    const int offset = slot & ((PAGE << p.block_shift) - 1);
    uint4* row = reinterpret_cast<uint4*>(p.cache + block * p.c_block + pc.h * p.c_head + offset * p.c_token);
    row[lane] = __ldg(k + lane);  // K: 32 lanes x 16 bytes
    row[HD / 8 + lane] = __ldg(v + lane);
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");  // the rows, for the TMA loads
}

template <class Walk>
__device__ void produce(const CacheMaps* maps, const Params& p, Smem& sm, Walk walk, int lane) {
  const uint64_t pol = l2_evict_first();
  Piece pc;
  uint32_t stage = 0;
  while (walk.next(pc)) {
    if (pc.pg1 == pc.pg0) continue;
    const int* table = p.block_table + (int64_t)pc.i * p.bt_stride;
    int block_next = __ldg(table + (pc.pg0 >> p.block_shift));  // first: the first page's TMA loads wait on it
    Walk peek = walk;
    Piece next_piece;
    if (lane == 0 && peek.next(next_piece) && next_piece.pg1 > next_piece.pg0) {
      const int* next_block = p.block_table + (int64_t)next_piece.i * p.bt_stride + (next_piece.pg0 >> p.block_shift);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(next_block));  // the next piece's first block id into L2
    }
    const int first_new = max(pc.len - p.T, 0) / PAGE;  // the first page holding one of the step's tokens
    for (int pg = pc.pg0; pg < pc.pg1; ++pg) {
      const int block = block_next, offset = (pg & ((1 << p.block_shift) - 1)) * PAGE;
      if (pg + 1 < pc.pg1) block_next = __ldg(table + ((pg + 1) >> p.block_shift));
      if (pg >= first_new) write_step_tokens(p, pc, pg, lane);
      __syncwarp();
      if (lane == 0) {
        for (int half = 0; half < 2; ++half, ++stage) {  // the page's K, then its V
          if (stage > 0) mbar_wait(&sm.empty, half ^ 1);
          const bool has_short_values = half && pc.len - pg * PAGE <= PV_TOKENS;
          const CUtensorMap* map = has_short_values ? &maps->short_values : &maps->page;
          mbar_expect_tx(&sm.full, has_short_values ? STAGE_BYTES * PV_TOKENS / PAGE : STAGE_BYTES);
#pragma unroll
          for (int b = 0; b < 4; ++b)
            tma_load_4d(smem_u32(sm.kv + b * BOX_BYTES), map, (half * 4 + b) * BOX_COLS, offset, pc.h, block,
                        &sm.full, pol);
        }
      }
    }
  }
}

// ---- the MMA issuer: per page S_b = Q K^T, then (once the softmax has written P_b) O += P_b V ----
template <class Walk>
__device__ void mma(const Params& p, Smem& sm, Walk walk, uint32_t tmem) {
  Piece pc;
  uint32_t page = 0, piece = 0;  // the CTA's pages and pieces so far
  while (walk.next(pc)) {
    const uint32_t np = (uint32_t)(pc.pg1 - pc.pg0);
    if (np == 0) continue;
    mbar_wait(&sm.q_ready, piece & 1);
    tc_fence_after();
    for (uint32_t j = 0; j < np; ++j) {
      const uint32_t pj = page + j, b = pj & 1;
      mbar_wait(&sm.full, 0);
      tc_fence_after();
      const uint32_t base = smem_u32(sm.kv);
#pragma unroll
      for (uint32_t kk = 0; kk < HD / 16; ++kk) {  // dims 16 kk..: box kk / 4, 32 bytes per k-step
        const uint64_t desc = sw128_desc(base + (kk >> 2) * BOX_BYTES + (kk & 3) * 32, 16);
        tc_mma_ts(tmem + T_S + 64 * b, tmem + T_Q + 8 * kk, desc, ID_QK, kk > 0 ? 1u : 0u);
      }
      tc_commit(&sm.s_full[b]);
      tc_commit(&sm.empty);

      if (j == 0 && piece > 0) mbar_wait(&sm.o_free, (piece - 1) & 1);
      mbar_wait(&sm.p_ready[b], (pj >> 1) & 1);
      mbar_wait(&sm.full, 1);
      tc_fence_after();
      const int tokens = pc.len - (pc.pg0 + int(j)) * PAGE;
#pragma unroll
      for (uint32_t kg = 0; kg < PAGE / PV_TOKENS; ++kg) {  // keys 16 kg..: P columns 8 kg.., 2 swizzle atoms of V
        if (int(kg) * PV_TOKENS >= tokens) break;
        const uint32_t acc = (j > 0 || kg > 0) ? 1u : 0u;
        const uint32_t pa = tmem + T_S + 64 * b + 8 * kg;
        tc_mma_ts(tmem + T_O, pa, sw128_desc(base + kg * 2048, BOX_BYTES), ID_PV, acc);
        tc_mma_ts(tmem + T_O + 128, pa, sw128_desc(base + 2 * BOX_BYTES + kg * 2048, BOX_BYTES), ID_PV, acc);
        tc_mma_ts(tmem + T_O, pa + 32, sw128_desc(base + kg * 2048, BOX_BYTES), ID_PV, 1u);
        tc_mma_ts(tmem + T_O + 128, pa + 32, sw128_desc(base + 2 * BOX_BYTES + kg * 2048, BOX_BYTES), ID_PV, 1u);
      }
      tc_commit(&sm.empty);
      tc_commit(&sm.pv_done[b]);
    }
    tc_commit(&sm.o_done);
    page += np;
    ++piece;
  }
}

// ---- the epilogue warps: Q into TMEM, the online softmax of every page (P over S in TMEM), O out ----
template <class Walk>
__device__ void epilogue(const Params& p, Smem& sm, Walk walk, uint32_t tmem, int warp, int lane) {
  const int q = warp & 3;  // the warp's TMEM lane quadrant
  const int row = 32 * q + lane, R = p.group * p.T;
  const bool is_active = 32 * q < R, has_row = row < R;
  const int t = has_row ? row / p.group : 0, j = has_row ? row % p.group : 0;
  const uint32_t tq = tmem + ((uint32_t)(32 * q) << 16);
  const int ept = (int)threadIdx.x - W_EPILOGUE * 32;
  Piece pc;
  uint32_t page = 0, piece = 0;
  while (walk.next(pc)) {
    const uint32_t np = (uint32_t)(pc.pg1 - pc.pg0);
    if (np == 0) {  // an empty request (a padded row): zeros
      for (int item = ept; item < R * (HD / 8); item += EPILOGUE_THREADS) {
        const int r = item / (HD / 8), d8 = item % (HD / 8);
        __nv_bfloat16* dst = p.out + (int64_t)(pc.i * p.T + r / p.group) * p.o_tok +
                             (int64_t)(pc.h * p.group + r % p.group) * p.o_head + 8 * d8;
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
      }
      continue;
    }
    float m_run = -INFINITY, l_run = 0.f;
    if (is_active) {
      // the query rows into TMEM (Q columns: dims packed in pairs), rows past R zero
      const auto* query = p.q + int64_t(pc.i * p.T + t) * p.q_tok + int64_t(pc.h * p.group + j) * p.q_head;
#pragma unroll 1
      for (int ch = 0; ch < 4; ++ch) {
        uint32_t v[32];
        const uint4* src = reinterpret_cast<const uint4*>(query) + ch * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint4 u = has_row ? src[k] : make_uint4(0, 0, 0, 0);
          v[4 * k] = u.x, v[4 * k + 1] = u.y, v[4 * k + 2] = u.z, v[4 * k + 3] = u.w;
        }
        tc_st_x32(tq + T_Q + 32 * ch, v);
      }
      tc_wait_st();
      tc_fence_before();
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.q_ready);
      const int lim = pc.len - p.T + t;  // the last key this row sees
#pragma unroll 1
      for (uint32_t jj = 0; jj < np; ++jj) {
        const uint32_t pj = page + jj, b = pj & 1;
        const int key0 = (pc.pg0 + (int)jj) * PAGE;
        mbar_wait(&sm.s_full[b], (pj >> 1) & 1);
        tc_fence_after();
        uint32_t sv[2][32];
        tc_ld_x32(tq + T_S + 64 * b, sv[0]);
        tc_ld_x32(tq + T_S + 64 * b + 32, sv[1]);
        tc_wait_ld();
        float s[64];
#pragma unroll
        for (int c = 0; c < 64; ++c) s[c] = __uint_as_float(sv[c >> 5][c & 31]);
        if (key0 + PAGE - 1 > lim) {
#pragma unroll
          for (int c = 0; c < 64; ++c)
            if (key0 + c > lim) s[c] = -INFINITY;
        }
        float mx4[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
        for (int c = 0; c < 64; ++c) mx4[c & 3] = fmaxf(mx4[c & 3], s[c]);
        const float mx = has_row ? fmaxf(fmaxf(mx4[0], mx4[1]), fmaxf(mx4[2], mx4[3])) * p.scale_log2 : -INFINITY;
        // the row's max is kept until a key exceeds it by more than RESCALE_LOG2 (then O and l are rescaled); the first
        // finite max sets it (O's row holds no term yet)
        const float m_new = fmaxf(m_run, mx);
        const bool raises_max = m_new > m_run + RESCALE_LOG2;
        const bool rescales_o = raises_max && m_run != -INFINITY;
        const float alpha = rescales_o ? exp2_approx(m_run - m_new) : 1.f;
        if (__any_sync(0xffffffffu, rescales_o)) {
          mbar_wait(&sm.pv_done[(pj - 1) & 1], ((pj - 1) >> 1) & 1);  // (jj > 0: m_run is finite)
          tc_fence_after();
#pragma unroll 1
          for (int ch = 0; ch < HD / 32; ++ch) {
            uint32_t v[32];
            tc_ld_x32(tq + T_O + 32 * ch, v);
            tc_wait_ld();
#pragma unroll
            for (int k = 0; k < 32; ++k) v[k] = __float_as_uint(__uint_as_float(v[k]) * alpha);
            tc_st_x32(tq + T_O + 32 * ch, v);
          }
          tc_wait_st();
        }
        if (raises_max) {
          l_run *= alpha;
          m_run = m_new;
        }
        // P = 2^(s - m) as bf16 pairs over the S buffer's first 32 columns, its fp32 sum into l
        const float mz = m_run == -INFINITY ? INFINITY : m_run;
        // P (bf16) and P - bf16(P) (a second bf16 term: P to ~16 bits in O), in two halves of 32 keys: P's columns
        // 16 half.., the residual's 32 + 16 half.., over S already loaded
        float sum4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t pk[16], pl[16];
#pragma unroll
          for (int c2 = 0; c2 < 16; ++c2) {
            const int c = 32 * half + 2 * c2;
            const float p0 = has_row ? exp2_approx(__fmaf_rn(s[c], p.scale_log2, -mz)) : 0.f;
            const float p1 = has_row ? exp2_approx(__fmaf_rn(s[c + 1], p.scale_log2, -mz)) : 0.f;
            sum4[c2 & 3] += p0 + p1;
            const __nv_bfloat162 hi = __floats2bfloat162_rn(p0, p1);
            pk[c2] = *reinterpret_cast<const uint32_t*>(&hi);
            pl[c2] = pack_bf16x2(p0 - __low2float(hi), p1 - __high2float(hi));
          }
          tc_st_x16(tq + T_S + 64 * b + 16 * half, pk);
          tc_st_x16(tq + T_S + 64 * b + 32 + 16 * half, pl);
        }
        l_run += (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);
        if (key0 + PAGE > pc.len && pc.len % PV_TOKENS && q == 0) {
          // Clear the masked values in the final MMA group before the issuer consumes it.
          mbar_wait(&sm.full, 1);
          const int r0 = pc.len - key0;
          for (int idx = lane; idx < (PV_TOKENS - r0 % PV_TOKENS) * int(V_ROW_CHUNKS); idx += 32) {
            const int r = r0 + idx / V_ROW_CHUNKS, c = idx % V_ROW_CHUNKS;
            *reinterpret_cast<uint4*>(sm.kv + (c >> 3) * BOX_BYTES + r * 128 + (c & 7) * 16) = make_uint4(0, 0, 0, 0);
          }
          fence_async_smem();
        }
        tc_wait_st();
        tc_fence_before();
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.p_ready[b]);
      }
      mbar_wait(&sm.o_done, piece & 1);
      tc_fence_after();
    }

    const int64_t slot = p.part_base + blockIdx.x + pc.s;
    if (is_active) {
      // O: normalized into the output (the whole segment), or this piece's fp32 partial
      const float inv = l_run > 0.f ? 1.f / l_run : 0.f;
      __nv_bfloat16* dst = p.out + (int64_t)(pc.i * p.T + t) * p.o_tok + (int64_t)(pc.h * p.group + j) * p.o_head;
#pragma unroll 1
      for (int ch = 0; ch < HD / 32; ++ch) {
        uint32_t v[32];
        tc_ld_x32(tq + T_O + 32 * ch, v);
        tc_wait_ld();
        if (!has_row) continue;
        if (pc.is_whole) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            uint4 w;
            w.x = pack_bf16x2(__uint_as_float(v[8 * k]) * inv, __uint_as_float(v[8 * k + 1]) * inv);
            w.y = pack_bf16x2(__uint_as_float(v[8 * k + 2]) * inv, __uint_as_float(v[8 * k + 3]) * inv);
            w.z = pack_bf16x2(__uint_as_float(v[8 * k + 4]) * inv, __uint_as_float(v[8 * k + 5]) * inv);
            w.w = pack_bf16x2(__uint_as_float(v[8 * k + 6]) * inv, __uint_as_float(v[8 * k + 7]) * inv);
            reinterpret_cast<uint4*>(dst + 32 * ch)[k] = w;
          }
        } else {
          float* part = p.part_o + (slot * MAX_ROWS + row) * HD;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            reinterpret_cast<uint4*>(part + 32 * ch)[k] = make_uint4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
        }
      }
      if (!pc.is_whole && has_row)
        *reinterpret_cast<float2*>(p.part_ml + ((int64_t)slot * MAX_ROWS + row) * 2) = make_float2(m_run, l_run);
      tc_fence_before();
      __syncwarp();
      if (lane == 0) mbar_arrive(&sm.o_free);
    }
    page += np;
    ++piece;
  }
}

template <class Walk>
__device__ void attend_pieces(const CacheMaps* kv_map, const Params& p, Smem& sm, Walk walk) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int active = (p.group * p.T + 31) / 32;  // epilogue warps holding query rows
  if (threadIdx.x == 0) {
    mbar_init(&sm.full, 1);
    mbar_init(&sm.empty, 1);
    for (int b = 0; b < 2; ++b) {
      mbar_init(&sm.s_full[b], 1);
      mbar_init(&sm.p_ready[b], active);
      mbar_init(&sm.pv_done[b], 1);
    }
    mbar_init(&sm.q_ready, active);
    mbar_init(&sm.o_done, 1);
    mbar_init(&sm.o_free, active);
    mbar_init_fence();
    tma_prefetch_map(&kv_map->page);
  }
  if (warp == W_MMA) tc_alloc(&sm.tmem_base, TMEM_COLS);
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = sm.tmem_base;

  if (warp == W_PRODUCER) {
    produce(kv_map, p, sm, walk, lane);
  } else if (warp == W_MMA) {
    if (elect_one()) mma(p, sm, walk, tmem);
  } else {
    epilogue(p, sm, walk, tmem, warp, lane);
  }

  __syncwarp();
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == W_MMA) tc_dealloc(tmem, TMEM_COLS);
}

template <bool head_grid>
__global__ void __launch_bounds__(THREADS, 1) verify_attn_kernel(const __grid_constant__ CacheMaps kv_map, const Params batch) {
  const Params p = gridDim.y == 1 ? batch : batch.request(blockIdx.y, gridDim.x);
  extern __shared__ uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(smem_raw) + alignof(Smem) - 1) & -uintptr_t(alignof(Smem)));
  pdl_wait();
  pdl_launch_next();

  if constexpr (head_grid) {
    const int length = __ldg(p.seq_lens);
    const int pages = (length + PAGE - 1) / PAGE;
    const int units = max(1, p.page_units(pages));
    const int pieces = p.head_pieces(units, gridDim.x);
    const int head = int(blockIdx.x) / pieces;
    if (head >= p.kv_heads) return;

    const int index = int(blockIdx.x) % pieces;
    const int first = int(int64_t(index) * units / pieces) << p.page_shift;
    const int end = int(int64_t(index + 1) * units / pieces) << p.page_shift;
    attend_pieces(&kv_map, p, sm, HeadPieceWalk{{head, 0, head, length, first, min(pages, end), pieces == 1}});
  } else {
    const int segments = p.n * p.kv_heads;
    schedule<THREADS>(p, segments, sm.start, sm.lens, sm.warp_sums);
    const int64_t units = sm.start[segments];
    const int ctas = int(min(int64_t(gridDim.x), units)), cta = blockIdx.x;
    if (cta >= ctas) return;

    const int first = int(cta * units / ctas), end = int((cta + 1) * units / ctas);
    attend_pieces(&kv_map, p, sm, PieceWalk(sm, p, segments, first, end));
  }
}

// ---- the merge: a thread per 4 dims of a query row of a segment split over CTAs (pieces in CTAs c_lo..c_hi, slots
// c + s), MERGE_ITEMS such items at a time; a chunk of MERGE_CHUNK pieces' (m, l) and O loaded at once, merged against
// the chunk's max ----
struct MergeItem {
  int s, r, dim, c_lo, k;  // segment s, query row r, its dims dim..dim + 3, the pieces of CTAs c_lo..c_lo + k - 1
};

__device__ __forceinline__ bool merge_item(const Params& p, const MergeSmem& sm, int64_t U, int G, int R, int item,
                                           MergeItem& it) {
  constexpr int CHUNKS = HD / 4;  // a row's 4-dim items
  it.s = item / (R * CHUNKS);
  it.r = (item / CHUNKS) % R;
  it.dim = 4 * (item % CHUNKS);
  it.c_lo = unit_owner(sm.start[it.s] + p.piece_units, U, G);
  it.k = unit_owner(sm.start[it.s + 1] - 1, U, G) - it.c_lo + 1;
  return it.k > 1;
}

__device__ __forceinline__ void merge_chunk(const Params& p, const MergeItem& it, int base, float2 (&ml)[MERGE_CHUNK],
                                            float4 (&o)[MERGE_CHUNK]) {
  const int64_t slot0 = p.part_base + it.c_lo + base + it.s;
#pragma unroll
  for (int u = 0; u < MERGE_CHUNK; ++u) {
    const bool has_piece = base + u < it.k;
    ml[u] = has_piece ? __ldcg(reinterpret_cast<const float2*>(p.part_ml + ((slot0 + u) * MAX_ROWS + it.r) * 2))
                      : make_float2(-INFINITY, 0.f);
    o[u] = has_piece ? __ldcg(reinterpret_cast<const float4*>(p.part_o + ((slot0 + u) * MAX_ROWS + it.r) * HD + it.dim))
                     : make_float4(0.f, 0.f, 0.f, 0.f);
  }
}

__device__ __forceinline__ void merge_combine(const float2 (&ml)[MERGE_CHUNK], const float4 (&o)[MERGE_CHUNK], float& M,
                                              float& L, float4& acc) {
  float m_new = M;
#pragma unroll
  for (int u = 0; u < MERGE_CHUNK; ++u) m_new = fmaxf(m_new, ml[u].x);
  if (m_new == -INFINITY) return;  // (no key seen so far)
  const float a = exp2f(M - m_new);
  L *= a;
  acc.x *= a, acc.y *= a, acc.z *= a, acc.w *= a;
#pragma unroll
  for (int u = 0; u < MERGE_CHUNK; ++u) {
    const float w = ml[u].x == -INFINITY ? 0.f : exp2f(ml[u].x - m_new);
    L += w * ml[u].y;
    acc.x += w * o[u].x, acc.y += w * o[u].y, acc.z += w * o[u].z, acc.w += w * o[u].w;
  }
  M = m_new;
}

__device__ __forceinline__ void merge_store(const Params& p, const MergeItem& it, float L, const float4& acc) {
  const float inv = L > 0.f ? 1.f / L : 0.f;
  const int i = it.s / p.kv_heads, h = it.s % p.kv_heads, t = it.r / p.group, j = it.r % p.group;
  __nv_bfloat16* dst = p.out + (int64_t)(i * p.T + t) * p.o_tok + (int64_t)(h * p.group + j) * p.o_head + it.dim;
  *reinterpret_cast<uint2*>(dst) = make_uint2(pack_bf16x2(acc.x * inv, acc.y * inv), pack_bf16x2(acc.z * inv, acc.w * inv));
}

// Each CTA merges one query row from the consecutive partials written by its head's CTAs.
__global__ void head_merge_kernel(const Params batch, int grid_main) {
  const Params p = batch.request(blockIdx.y, grid_main);
  pdl_wait();
  pdl_launch_next();

  const int length = __ldg(p.seq_lens);
  const int pieces = p.head_pieces(p.page_units((length + PAGE - 1) / PAGE), grid_main);
  if (pieces == 1) return;

  const int rows = p.T * p.group;
  const int head = int(blockIdx.x) / rows;
  const MergeItem item{head, int(blockIdx.x) % rows, int(threadIdx.x) * 4, head * pieces, pieces};
  float maximum = -INFINITY, sum = 0.f;
  float4 output = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int base = 0; base < pieces; base += MERGE_CHUNK) {
    float2 stats[MERGE_CHUNK];
    float4 values[MERGE_CHUNK];
    merge_chunk(p, item, base, stats, values);
    merge_combine(stats, values, maximum, sum, output);
  }
  merge_store(p, item, sum, output);
}

__global__ void __launch_bounds__(MERGE_THREADS) merge_kernel(const Params batch, int grid_main) {
  const Params p = gridDim.y == 1 ? batch : batch.request(blockIdx.y, grid_main);
  __shared__ MergeSmem sm;
  const int S = p.n * p.kv_heads, R = p.group * p.T;
  pdl_wait();
  pdl_launch_next();  // the output gate can start alongside the reduction
  if (p.page_shift && __ldg(p.seq_lens) <= (PAGE << p.page_shift)) return;
  schedule<MERGE_THREADS>(p, S, sm.start, sm.lens, sm.warp_sums);
  const int64_t U = sm.start[S];
  const int G = (int)min((int64_t)grid_main, U);

  const int stride = gridDim.x * MERGE_THREADS, items = S * R * (HD / 4);
  for (int item = blockIdx.x * MERGE_THREADS + threadIdx.x; item < items; item += MERGE_ITEMS * stride) {
    MergeItem it[MERGE_ITEMS];
    bool is_split[MERGE_ITEMS];
    float M[MERGE_ITEMS], L[MERGE_ITEMS];
    float4 acc[MERGE_ITEMS];
#pragma unroll
    for (int x = 0; x < MERGE_ITEMS; ++x) {
      is_split[x] = item + x * stride < items && merge_item(p, sm, U, G, R, item + x * stride, it[x]);
      M[x] = -INFINITY, L[x] = 0.f, acc[x] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    // the items' first chunks loaded together, then any further chunks item by item
    float2 ml[MERGE_ITEMS][MERGE_CHUNK];
    float4 o[MERGE_ITEMS][MERGE_CHUNK];
#pragma unroll
    for (int x = 0; x < MERGE_ITEMS; ++x)
      if (is_split[x]) merge_chunk(p, it[x], 0, ml[x], o[x]);
#pragma unroll
    for (int x = 0; x < MERGE_ITEMS; ++x) {
      if (!is_split[x]) continue;
      merge_combine(ml[x], o[x], M[x], L[x], acc[x]);
      for (int base = MERGE_CHUNK; base < it[x].k; base += MERGE_CHUNK) {
        merge_chunk(p, it[x], base, ml[x], o[x]);
        merge_combine(ml[x], o[x], M[x], L[x], acc[x]);
      }
      merge_store(p, it[x], L[x], acc[x]);
    }
  }
}

// ---- host ----
struct MapKey {
  uintptr_t ptr;
  int64_t blocks, heads, tokens, stride_block, stride_head, stride_token;
  bool operator==(const MapKey& o) const {
    return ptr == o.ptr && blocks == o.blocks && heads == o.heads && tokens == o.tokens && stride_block == o.stride_block &&
           stride_head == o.stride_head && stride_token == o.stride_token;
  }
};
struct MapKeyHash {
  size_t operator()(const MapKey& k) const {
    return std::hash<uintptr_t>()(k.ptr) ^ (std::hash<int64_t>()(k.blocks) * 31) ^ (std::hash<int64_t>()(k.stride_block) * 17);
  }
};

// 128-byte-swizzled boxes spanning 64 dims over the layer's cache [blocks][KV heads][block tokens][K | V]
static CacheMaps kv_tensor_map(const at::Tensor& kv) {
  static std::mutex mu;
  static std::unordered_map<MapKey, CacheMaps, MapKeyHash> cache;
  const MapKey key{reinterpret_cast<uintptr_t>(kv.data_ptr()), kv.size(0), kv.size(1), kv.size(2), kv.stride(0), kv.stride(1), kv.stride(2)};
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  cuuint64_t dims[4] = {(cuuint64_t)(2 * HD), (cuuint64_t)kv.size(2), (cuuint64_t)kv.size(1), (cuuint64_t)kv.size(0)};
  cuuint64_t strides[3] = {(cuuint64_t)kv.stride(2) * 2, (cuuint64_t)kv.stride(1) * 2, (cuuint64_t)kv.stride(0) * 2};
  cuuint32_t elem_strides[4] = {1, 1, 1, 1};
  auto tile_map = [&](cuuint32_t rows) {
    CUtensorMap map;
    cuuint32_t box[4] = {BOX_COLS, rows, 1, 1};
    const CUresult status = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, kv.data_ptr(), dims, strides, box,
                                           elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                           CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(status == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)status);
    return map;
  };

  CacheMaps maps{tile_map(PAGE), tile_map(PV_TOKENS)};
  cache.emplace(key, maps);
  return maps;
}

// q, out: [requests x T, query heads, HD] bf16; kv: [blocks, KV heads, block tokens, 2 HD] bf16 (K | V per token)
void verify_attention(const at::Tensor& q, const at::Tensor& key, const at::Tensor& value, const at::Tensor& slot_mapping,
                      at::Tensor& kv, const at::Tensor& block_table, const at::Tensor& seq_lens, at::Tensor& out,
                      const std::optional<at::Tensor>& part_o, const std::optional<at::Tensor>& part_ml,
                      int64_t num_requests, int64_t query_len, double scale, int64_t ctas, bool per_request) {
  TORCH_CHECK(q.is_cuda() && key.is_cuda() && value.is_cuda() && slot_mapping.is_cuda() && kv.is_cuda() &&
                  block_table.is_cuda() && seq_lens.is_cuda() && out.is_cuda() && key.device() == q.device() &&
                  value.device() == q.device() && slot_mapping.device() == q.device() && kv.device() == q.device() &&
                  block_table.device() == q.device() && seq_lens.device() == q.device() && out.device() == q.device(),
              "verify_attention: CUDA tensors on the same device");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && kv.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(q.dim() == 3 && q.size(2) == HD && q.stride(2) == 1, "q [tokens, heads, 256]");
  TORCH_CHECK(q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
              "q rows 16-byte aligned");
  TORCH_CHECK(out.dim() == 3 && out.size(2) == HD && out.stride(2) == 1 && out.size(1) == q.size(1) &&
                  out.stride(0) % 8 == 0 && out.stride(1) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "out [tokens, heads, 256], rows 16-byte aligned");
  TORCH_CHECK(kv.dim() == 4 && kv.size(1) > 0 && kv.size(3) == 2 * HD && kv.stride(3) == 1,
              "kv [blocks, heads, tokens, 512]");
  const int64_t block_tokens = kv.size(2);
  TORCH_CHECK(block_tokens >= PAGE && (block_tokens & (block_tokens - 1)) == 0,
              "expected a power-of-two cache block containing whole attention tiles");
  TORCH_CHECK(query_len >= 1, "verify_attention: positive query_len");
  for (const at::Tensor* t : {&key, &value}) {
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->dim() == 3 && t->size(1) == kv.size(1) && t->size(2) == HD &&
                    t->stride(2) == 1 && t->stride(0) % 8 == 0 && t->stride(1) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "key, value [tokens, KV heads, 256], rows 16-byte aligned");
    TORCH_CHECK(t->size(0) >= num_requests * query_len, "key, value rows");
  }
  TORCH_CHECK(slot_mapping.scalar_type() == at::kLong && slot_mapping.is_contiguous() &&
                  slot_mapping.numel() >= num_requests * query_len,
              "slot_mapping");
  TORCH_CHECK(kv.stride(0) % 8 == 0 && kv.stride(1) % 8 == 0 && kv.stride(2) % 8 == 0, "kv rows 16-byte aligned");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= num_requests && block_table.scalar_type() == at::kInt &&
                  block_table.stride(1) == 1,
              "block_table int32");
  TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.is_contiguous() && seq_lens.numel() >= num_requests,
              "seq_lens int32");
  TORCH_CHECK(part_o.has_value() == part_ml.has_value(), "expected both partial buffers or neither");
  if (part_o) {
    for (const auto* buffer : {&*part_o, &*part_ml}) {
      TORCH_CHECK(buffer->device() == q.device() && buffer->scalar_type() == at::kFloat && buffer->is_contiguous(),
                  "expected contiguous FP32 partial buffers on the query device");
    }
  }
  const int64_t kv_heads = kv.size(1), group = q.size(1) / kv_heads;
  TORCH_CHECK(q.size(1) == group * kv_heads && group * query_len <= MAX_ROWS, "GQA group x T <= 48");
  TORCH_CHECK(num_requests >= 1 && num_requests <= MAX_REQUESTS && num_requests * kv_heads <= MAX_SEGMENTS, "requests");
  TORCH_CHECK(q.size(0) >= num_requests * query_len && out.size(0) >= num_requests * query_len, "query rows");
  const int64_t grid_rows = per_request ? num_requests : 1;
  TORCH_CHECK(ctas >= 1, "verify attention needs a positive CTA count");
  const at::cuda::CUDAGuard guard(q.device());
  const CacheMaps map = kv_tensor_map(kv);
  Params p;
  p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  p.q_tok = q.stride(0);
  p.q_head = q.stride(1);
  p.key = reinterpret_cast<const __nv_bfloat16*>(key.data_ptr());
  p.value = reinterpret_cast<const __nv_bfloat16*>(value.data_ptr());
  p.k_tok = key.stride(0);
  p.k_head = key.stride(1);
  p.v_tok = value.stride(0);
  p.v_head = value.stride(1);
  p.slot_mapping = slot_mapping.data_ptr<int64_t>();
  p.cache = reinterpret_cast<__nv_bfloat16*>(kv.data_ptr());
  p.c_block = kv.stride(0);
  p.c_head = kv.stride(1);
  p.c_token = kv.stride(2);
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.o_tok = out.stride(0);
  p.o_head = out.stride(1);
  p.block_table = block_table.data_ptr<int>();
  p.bt_stride = block_table.stride(0);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.part_o = nullptr;
  p.part_ml = nullptr;
  p.part_base = 0;
  p.n = (int)num_requests;
  p.T = (int)query_len;
  p.group = (int)group;
  p.kv_heads = (int)kv_heads;
  p.piece_units = per_request ? 0 : 1 + (int)query_len / PIECE_START_TOKENS_PER_PAGE;
  p.page_shift = per_request ? TP1_PAGE_SHIFT : 0;
  p.block_shift = __builtin_ctzll(block_tokens / PAGE);
  p.scale_log2 = (float)(scale * LOG2_E);
  constexpr size_t smem = sizeof(Smem) + alignof(Smem) - 1;
  static_assert(smem <= 48 * 1024, "verify attention must fit the default per-CTA shared memory budget");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute dependency{};
  dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  dependency.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.stream = stream;
  config.attrs = &dependency;
  config.numAttrs = 1;

  // A request's table bounds its pages even when its length changes between graph replays.
  const int main_ctas = per_request ? std::min(ctas, kv_heads * std::max(p.page_units(block_table.size(1) << p.block_shift), 1)) : ctas;
  const bool needs_merge = !per_request || kv_heads % main_ctas != 0;
  at::Tensor workspace;
  if (needs_merge) {
    const int64_t rows = (grid_rows * main_ctas + num_requests * kv_heads) * MAX_ROWS;
    if (part_o) {
      TORCH_CHECK(part_o->numel() >= rows * HD && part_ml->numel() >= rows * 2, "workspace");
      TORCH_CHECK(reinterpret_cast<uintptr_t>(part_o->data_ptr()) % alignof(uint4) == 0 &&
                  reinterpret_cast<uintptr_t>(part_ml->data_ptr()) % alignof(float2) == 0, "unaligned partial buffers");
      p.part_o = part_o->data_ptr<float>();
      p.part_ml = part_ml->data_ptr<float>();
    } else {
      // The stream or capture pool owns the output vectors and their adjacent max/sum plane.
      workspace = at::empty({rows * (HD + 2)}, q.options().dtype(at::kFloat));
      p.part_o = workspace.data_ptr<float>();
      p.part_ml = p.part_o + rows * HD;
    }
  }
  config.gridDim = dim3(main_ctas, grid_rows);
  config.blockDim = dim3(THREADS);
  config.dynamicSmemBytes = smem;
  const bool head_grid = per_request && main_ctas % kv_heads == 0;
  const auto verify_kernel = head_grid ? verify_attn_kernel<true> : verify_attn_kernel<false>;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, verify_kernel, map, p));

  // In a request grid all KV heads have the same length. With an integral number of heads per CTA,
  // every CTA owns whole heads and the attention epilogue has already written the final output.
  if (!needs_merge) return;

  config.dynamicSmemBytes = 0;
  if (head_grid) {
    config.gridDim = dim3(query_len * q.size(1), grid_rows);
    config.blockDim = dim3(HD / 4);  // one float4 of the output per thread
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, head_merge_kernel, p, main_ctas));
    return;
  }

  const int merge_ctas = MERGE_CTAS_PER_SM * main_ctas;
  const int row_items = query_len * q.size(1) * (HD / 4);
  const int row_ctas = (row_items + MERGE_THREADS - 1) / MERGE_THREADS;
  const int request_ctas = std::min(merge_ctas, row_ctas);
  config.gridDim = dim3(per_request ? request_ctas : merge_ctas, grid_rows);
  config.blockDim = dim3(MERGE_THREADS);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, merge_kernel, p, main_ctas));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def(
      "verify_attention(Tensor q, Tensor key, Tensor value, Tensor slot_mapping, Tensor(a!) kv, Tensor block_table, "
      "Tensor seq_lens, Tensor(b!) out, Tensor(c!)? part_o, Tensor(d!)? part_ml, int num_requests, int query_len, "
      "float scale, int ctas, bool per_request=False) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("verify_attention", &verify_attention); }
