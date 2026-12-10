#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <array>
#include <mutex>
#include <type_traits>
#include <vector>

#include "sync.cuh"
#include "tcgen05.cuh"

namespace {

// warps 0-3: the loads (one thread each), then the epilogue (warp w: TMEM lanes 32 w)
constexpr int kProducers = 4;
constexpr int kMmaWarps = 2;           // warps 4-5: the MMAs of even and odd K blocks (an odd ring: warp 4 alone)
constexpr int kThreads = 32 * (kProducers + kMmaWarps);
constexpr int kEpilogueThreads = 32 * kProducers;
constexpr int kRows = 128;             // rows of w per CTA (the MMA's M)
constexpr int kNarrowRows = 64;        // rows of w in a narrow single-CTA MMA
constexpr int kKBlock = 64;            // K elements per stage: one 128-byte swizzle row
constexpr int kRowBytes = kKBlock * 2;
constexpr int kKStep = 16;             // K per MMA instruction (bf16)
constexpr int kTokenAlignment = 16;   // token columns per TMEM load
constexpr int kMaxTileTokens = 256;    // token columns per MMA tile
constexpr int kAlign = 1024;           // alignment of the stages (the 128-byte swizzle's 8-row atoms)
constexpr int kMaxStages = 16;
constexpr int kEpilogueBarrier = 1;    // named barrier of the epilogue warps
constexpr int kPairCtas = 2;           // CTAs sharing one MMA
constexpr int kPairFromRows = 65;      // rows of x from which a CTA pair shares them: more stages fit
constexpr int kLoadsPerWait = 2;       // kSwiGLU's epilogue: 16-column TMEM loads per accumulator before a wait
constexpr int kHalfChunk = 8;          // kSwiGLU's epilogue: tokens of a 16-column chunk each lane of a pair computes
constexpr int kStoreAlign = 8;         // kStore's N in bf16 elements of 16 bytes: the TMA store's row stride
constexpr int kPacketColumns = sizeof(uint2) / sizeof(__nv_bfloat16);  // BF16 columns per split-reduction store.
constexpr int kMaxClusterCtas = 8;     // the portable cluster size
constexpr int kMaxSplits = kMaxClusterCtas;  // kSplitStore's splits at most: an unpaired cluster's CTAs
constexpr uint16_t kPairMask = 0x3;    // a multicast mask's bits of a pair's two CTAs, ranks 2 j and 2 j + 1
constexpr uint32_t kTmemCols = 512;    // tensor memory's columns per SM
constexpr int kRangeDrainers = kProducers + kMmaWarps;  // kRangedStore's first draining warp
constexpr int kQuarterDrainers = 2;    // kRangedStore's draining warps per TMEM lane quarter: every other token chunk
constexpr int kRangeDrainWarps = kProducers * kQuarterDrainers;
constexpr int kSumTokens = 8;          // kRangedStore: tokens of a chunk of sums, one TMEM load
constexpr int kSumChunks = 11;         // kRangedStore: a draining thread's chunks of fp32 sums in registers
constexpr int kSumsBarrier = 2;        // named barrier of kRangedStore's draining warps before the store
constexpr int kAccSets = 2;            // kRangedStore's accumulator sets at most: a range's MMAs, the previous's drain
constexpr int kIssueUnroll = 4;        // K blocks an MMA warp issues per iteration of its loop

enum Epilogue : int {
  kSwiGLU = 0,    // out[t, j] = silu(x w_gate[j]^T) * x w_up[j]^T in bf16 (w = [gate; up], a tile's rows interleaved)
  kPartials = 1,  // partials[split, t, n] = this split's fp32 sum (its K range); the consumer adds the splits
  kLogits = 2,    // logits[t, col0 + n] = (x w^T)[t, n] + (x w^T)[rows + t, n] in fp32, into both ranks' buffers
  kStore = 3,     // out[t, n] = (x w^T)[t, n] in bf16; the last tile may hang past N (its rows load as zeros)
  // kStore over a cluster of a tile's K splits (a pair's: two tiles'): each split's fp32 sum stays in its shared
  // memory, which the cluster adds in split order through DSMEM
  kSplitStore = 4,
  // kStore with kSplitStore's K ranges in one CTA: each range's fp32 sum (its accumulator) added in range order into
  // its draining warps' registers while the next range's MMAs run, so its bits are kSplitStore's at the splits
  kRangedStore = 5,
};

// a CTA's threads: kRangedStore's include the warps draining its ranges
template <int EPI>
constexpr int kThreadsOf = kThreads + (EPI == kRangedStore ? 32 * kRangeDrainWarps : 0);

// ---- device helpers ----
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void named_sync(int id, int nthreads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(nthreads) : "memory");
}
__device__ __forceinline__ void sts_u16(uint32_t a, uint16_t v) {
  asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(v) : "memory");
}
__device__ __forceinline__ void sts_f32(uint32_t a, float v) {
  asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory");
}
// the address of shared memory a in the cluster's CTA `rank`
__device__ __forceinline__ uint32_t cluster_smem(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
// an arrival on the barrier at bar's offset in the cluster's CTA `rank`, this thread's accesses before it released
__device__ __forceinline__ void mbar_arrive_cluster(uint64_t* bar, uint32_t rank) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(cluster_smem(smem_u32(bar), rank))
               : "memory");
}
// the wait for bar's phase of this parity, the cluster's accesses released to it acquired
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ float4 ld_cluster_f32x4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(a));
  return v;
}
// the arrival on bar once this thread's MMAs completed; a pair's leader: on the barrier at bar's offset in the CTAs
// `ctas` of the cluster, its own and its peer
template <bool PAIR>
__device__ __forceinline__ void mma_commit(uint64_t* bar, uint16_t ctas) {
  if constexpr (PAIR)
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(
            smem_u32(bar)),
        "h"(ctas)
        : "memory");
  else
    tc_commit<false>(bar);
}
// 8 consecutive columns of this thread's TMEM lane (its warp's lane quadrant)
__device__ __forceinline__ void tc_ld_x8(uint32_t taddr, uint32_t (&r)[kSumTokens]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(taddr)
               : "memory");
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ uint16_t bf16_bits(float v) {
  __nv_bfloat16 h = __float2bfloat16_rn(v);
  return *reinterpret_cast<uint16_t*>(&h);
}

struct Params {
  int n_tok;       // the MMA's N: a CTA's rows of x rounded up to 16
  int k_stages;    // K / kKBlock
  int splits;      // K ranges per tile
  int stages;      // ring stages
  int producers;   // warps issuing loads: a divisor of stages
  int out_cols;    // columns of out per tile: kRows (kPartials, kLogits) or kRows / 2 (kSwiGLU)
  // kLogits: the logit rows (x's rows are [high rows; low rows]), this rank's first vocabulary column, the row stride,
  // both ranks' [rows, ld] buffers
  int rows;
  int col0;
  int ld;
  float* local;
  float* peer;
  int ranges;  // kRangedStore: K ranges per tile, a kSplitStore's splits
  int x_rows;  // Live activation rows for bounded output stores.
  void* output;
  size_t row_packets;
  int group_rows;  // kStore: the rows of x a group of its grid z holds
};

// after the lm_head's grid (its memory operations performed, its stores into the peer's buffer included): this rank's
// launch count to the peer, then the wait for the peer's
__global__ void logits_signal_kernel(uint32_t* launches, uint32_t* done_local, uint32_t* done_peer) {
  pdl_wait();
  const uint32_t e = *launches + 1;
  *launches = e;
  st_release_sys(done_peer, e);
  while (ld_acquire_sys(done_local) < e) {
  }
}

// Streams weights and activations through a ring of shared-memory stages.
class StreamGemmKernel {
 public:
  static constexpr int kTokenMajorGrid = 0;  // grid x is token tiles and grid y is weight tiles for narrow stores
  static constexpr int kPartitionedGrid = -1;  // consecutive ranges of paired weight tiles use different token tiles

  template <int TOKEN_TILES>
  using LaunchParams = std::conditional_t<TOKEN_TILES == kTokenMajorGrid, Params, const Params&>;

  template <int EPI, bool PAIR, int TOKEN_TILES, int WEIGHT_ROWS, int RANGE_ACCS>
  static __device__ __forceinline__ void run(const CUtensorMap& w_map, const CUtensorMap& x_map,
                                           const CUtensorMap& out_map, LaunchParams<TOKEN_TILES> p,
                                           int cluster_offset = 0, int weight_offset = 0, int token_tiles = TOKEN_TILES);

 private:
  template <int EPI, bool PAIR, int WEIGHT_ROWS>
  static __device__ __forceinline__ void load_weights(const CUtensorMap& w_map, uint32_t dst, uint64_t* barrier,
                                                     int tile, int k, uint64_t policy) {
    if constexpr (EPI == kSwiGLU)
      tma_load_4d<PAIR>(dst, &w_map, 0, 0, tile * (WEIGHT_ROWS / 2), k, barrier, policy);
    else
      tma_load_3d<PAIR>(dst, &w_map, 0, tile * WEIGHT_ROWS, k, barrier, policy);
  }
};

template <int EPI, bool PAIR, int TOKEN_TILES, int WEIGHT_ROWS, int RANGE_ACCS>
__device__ __forceinline__ void StreamGemmKernel::run(const CUtensorMap& w_map, const CUtensorMap& x_map,
                                                    const CUtensorMap& out_map, LaunchParams<TOKEN_TILES> p,
                                                    int cluster_offset, int weight_offset, int token_tiles) {
  extern __shared__ uint8_t smem[];
  // tmem_barriers: an accumulator set's full barrier (kRangedStore: kAccSets of them, then each set's empty barrier)
  __shared__ uint64_t full_barriers[kMaxStages], empty_barriers[kMaxStages];
  __shared__ uint64_t tmem_barriers[EPI == kRangedStore ? 2 * kAccSets : 1];
  __shared__ uint32_t tmem_slot[1];
  // kSplitStore's two MMA warps issue in turn: K block i's issue completes the barrier's phase i
  __shared__ uint64_t issue_barrier[1];
  const uint32_t stage0 = (smem_u32(smem) + kAlign - 1) & ~(uint32_t)(kAlign - 1);

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;

  // Adjacent clusters use the same weights for different token tiles. A kSplitStore cluster is one tile's splits (a
  // pair's: two tiles'), its rank split * kClusterSize + the rank in the pair.
  constexpr int kClusterSize = PAIR ? kPairCtas : 1;
  constexpr bool is_narrow_tile = WEIGHT_ROWS == kNarrowRows;
  constexpr bool is_token_major_grid = TOKEN_TILES == kTokenMajorGrid;
  constexpr bool is_partitioned = TOKEN_TILES == kPartitionedGrid;
  static_assert(!is_token_major_grid || (EPI == kStore && !PAIR));
  static_assert(!is_narrow_tile || (EPI == kStore && !PAIR && (TOKEN_TILES == 1 || is_token_major_grid)));
  static_assert(!is_partitioned || (EPI == kStore && PAIR));
  // Each CTA in the token-major grid handles one aligned activation chunk.
  if constexpr (is_token_major_grid) p.n_tok = kTokenAlignment;

  const int tiles_per_weight = is_token_major_grid ? 1 : token_tiles;
  const int cluster_ctas = EPI == kSplitStore ? kClusterSize * p.splits : kClusterSize;
  const int cluster = blockIdx.x / cluster_ctas - cluster_offset;
  const int weight_block = (cluster / tiles_per_weight) * kClusterSize + blockIdx.x % kClusterSize;
  const int tiles = gridDim.x / (p.splits * tiles_per_weight);
  const int split = EPI == kSplitStore ? blockIdx.x % cluster_ctas / kClusterSize
                                       : (is_token_major_grid || is_partitioned ? 0 : weight_block / tiles);
  const int token_major_tile = is_narrow_tile ? static_cast<int>(blockIdx.y) : 0;
  const int tile =
      EPI == kSplitStore
          ? weight_block
          : (is_token_major_grid ? token_major_tile
                                 : (is_partitioned ? weight_offset + weight_block : weight_block % tiles));
  const uint32_t rank = PAIR ? (EPI == kSplitStore ? blockIdx.x % kClusterSize : cluster_rank()) : 0;
  // the pair's CTAs in its cluster, which the leader's commits reach
  const uint16_t pair_ctas = EPI == kSplitStore ? kPairMask << (split * kClusterSize) : kPairMask;
  const bool is_leader = rank == 0;
  // x's rows in this CTA's stages: a pair's CTAs half of the MMA's N each, the leader the first half
  const int x_rows = PAIR ? p.n_tok / 2 : p.n_tok;
  // kSplitStore's token tiles: grid y, as kRangedStore's where its template holds no count of them
  constexpr bool is_token_grid_y = EPI == kSplitStore || (EPI == kRangedStore && TOKEN_TILES == 1);
  const int token_tile =
      is_token_major_grid ? cluster : (is_token_grid_y ? (int)blockIdx.y : cluster % tiles_per_weight);
  // kStore past one launch's rows: grid z, a group of p.group_rows rows each
  const int tile_token = token_tile * p.n_tok + (EPI == kStore ? (int)blockIdx.z * p.group_rows : 0);
  const int tok0 = tile_token + rank * x_rows;
  const int s0 = (int)((long)split * p.k_stages / p.splits);
  const int n_stages = is_token_major_grid ? p.k_stages : (int)((long)(split + 1) * p.k_stages / p.splits) - s0;
  constexpr uint32_t w_bytes = WEIGHT_ROWS * kRowBytes;
  const uint32_t stage_bytes = w_bytes + x_rows * kRowBytes;
  // the bytes a stage's full barrier counts: a pair's leader both CTAs'
  const uint32_t full_bytes = PAIR ? 2 * stage_bytes : stage_bytes;
  // Both token-major accumulators fit in a single tensor-memory allocation unit.
  const uint32_t acc_cols = is_token_major_grid
                                ? kTokenAlignment
                                : (p.n_tok <= 32 ? 32 : (p.n_tok <= 64 ? 64 : (p.n_tok <= 128 ? 128 : 256)));
  // a K range's accumulators, K block i into i % RANGE_ACCS: two but where kSplitStore or kRangedStore runs one chain
  static_assert(RANGE_ACCS == kMmaWarps || (RANGE_ACCS == 1 && (EPI == kSplitStore || EPI == kRangedStore)));
  // kRangedStore: a second accumulator where both fit, which a range's MMAs fill while the previous one drains
  const uint32_t acc_sets = EPI == kRangedStore && kAccSets * RANGE_ACCS * acc_cols <= kTmemCols ? kAccSets : 1;
  const uint32_t tmem_cols = RANGE_ACCS * acc_cols * acc_sets;

  if (threadIdx.x == 0) {
    for (int s = 0; s < p.stages; s++) {
      mbar_init(&full_barriers[s], 1);
      mbar_init(&empty_barriers[s], 1);
    }
    mbar_init(&tmem_barriers[0], kMmaWarps);
    if constexpr (EPI == kSplitStore) mbar_init(&issue_barrier[0], 1);
    if constexpr (EPI == kRangedStore) {
      // a set's empty barrier: every draining warp of the pair's CTAs arrives
      mbar_init(&tmem_barriers[1], kMmaWarps);
      for (int set = 0; set < kAccSets; set++)
        mbar_init(&tmem_barriers[kAccSets + set], kRangeDrainWarps * kClusterSize);
    }
    mbar_init_fence();
    tma_prefetch_map(&w_map);
    tma_prefetch_map(&x_map);
    if constexpr (EPI != kSplitStore && !is_partitioned) tma_prefetch_map(&out_map);
  }
  // a pair: both CTAs running and their barriers initialized before anything lands in the other's shared memory: its
  // loads, its commits and the pair allocation's handshake
  if (PAIR) cluster_sync();
  if (warp == kProducers) tc_alloc<PAIR>(tmem_slot, tmem_cols);
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = *tmem_slot;

  if (warp >= kProducers) {
    // the MMAs (A: 128 rows of w, B: the n_tok rows of x; a pair's leader issues them for both CTAs, M = 256): K
    // block i into accumulator i % RANGE_ACCS in order, an even ring's pair alternating between the two MMA warps
    // (kSplitStore's in turn: one warp issues at a time); kRangedStore: a range's blocks into its set
    const int m = warp - kProducers;
    const int mma_warps = RANGE_ACCS == kMmaWarps && p.stages % 2 == 0 ? kMmaWarps : 1;
    const bool is_turn_based = EPI == kSplitStore && mma_warps == kMmaWarps;
    if (m < mma_warps && is_leader && elect_one()) {
      // the instruction descriptor: an fp32 accumulator (bit 4), bf16 A and B (bits 7, 10), N / 8 (bits 17-22), M / 16
      // (bits 24-28)
      const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(p.n_tok >> 3) << 17) |
                             ((uint32_t)(kClusterSize * WEIGHT_ROWS >> 4) << 24);
      int s = m;
      uint32_t phase = 0;
      int range = 0, range_first = 0, range_end = n_stages;  // stage i's K range and its stages
      if constexpr (EPI == kRangedStore) range_end = n_stages / p.ranges;
#pragma unroll(kIssueUnroll)
      for (int i = m; i < n_stages; i += mma_warps) {
        if constexpr (EPI == kRangedStore) {
          if (i >= range_end) {
            range++;
            range_first = range_end;
            range_end = (int)((long)(range + 1) * n_stages / p.ranges);
          }
          // the range's first block of each accumulator: the set's previous range drained
          if (i - range_first < RANGE_ACCS && range >= (int)acc_sets)
            mbar_wait_cluster(&tmem_barriers[kAccSets + range % acc_sets], (range / acc_sets - 1) & 1);
        }
        mbar_wait(&full_barriers[s], phase);
        tc_fence_after();
        if (is_turn_based && i > 0) mbar_wait(&issue_barrier[0], (i - 1) & 1);
        const uint32_t st = stage0 + s * stage_bytes;
        // K-major operands: the leading byte offset unused
        const uint64_t a_desc = sw128_desc(st, 0), b_desc = sw128_desc(st + w_bytes, 0);
        const uint32_t d = tmem + (range % acc_sets * RANGE_ACCS + i % RANGE_ACCS) * acc_cols;
#pragma unroll
        for (int k = 0; k < kKBlock / kKStep; k++)
          tc_mma<PAIR>(d, a_desc + 2 * k, b_desc + 2 * k, idesc, (i - range_first >= RANGE_ACCS || k > 0) ? 1u : 0u);
        mma_commit<PAIR>(&empty_barriers[s], pair_ctas);
        if (is_turn_based) mbar_arrive(&issue_barrier[0]);
        // kRangedStore: this warp's last block of a range before the last, the set's sums done
        if (EPI == kRangedStore && i + mma_warps >= range_end && range_end < n_stages) {
          mma_commit<PAIR>(&tmem_barriers[range % acc_sets], pair_ctas);
          if (mma_warps == 1) mma_commit<PAIR>(&tmem_barriers[range % acc_sets], pair_ctas);
        }
        s += mma_warps;
        if (s >= p.stages) {
          s -= p.stages;
          phase ^= 1;
        }
      }
      // every accumulator has stages: the host gives every K range two stages at least; the barrier counts one arrival
      // per MMA warp, so a single MMA warp arrives for both
      const uint32_t last_set = (EPI == kRangedStore ? p.ranges - 1 : 0) % acc_sets;
      mma_commit<PAIR>(&tmem_barriers[last_set], pair_ctas);
      if (mma_warps == 1) mma_commit<PAIR>(&tmem_barriers[last_set], pair_ctas);
    }
    if constexpr (EPI == kSplitStore) {
      __syncwarp();
      cluster_sync();  // the epilogue's: every split's sum in its shared memory
    }
    if constexpr (EPI == kRangedStore) {
      if (warp >= kRangeDrainers) {
        // the ranges in order: thread r of a lane quarter's two warps holds row r's fp32 sums of every other chunk of
        // tokens, adds each range's accumulator into them, then frees the set for the MMAs; the last range's sums
        // go out as kStore's bf16 tile through the stages, which the MMAs no longer read
        const int quarter = warp % kProducers, half = (warp - kRangeDrainers) / kProducers;
        const int r = quarter * 32 + lane;
        float sums[kSumChunks][kSumTokens];
        for (int range = 0; range < p.ranges; range++) {
          const bool is_last_range = range + 1 == p.ranges;
          const uint32_t acc = tmem + ((uint32_t)(quarter * 32) << 16) + range % acc_sets * RANGE_ACCS * acc_cols;
          if (lane == 0) mbar_wait(&tmem_barriers[range % acc_sets], (range / acc_sets) & 1);
          __syncwarp();
          tc_fence_after();
          if (is_last_range) pdl_launch_next();
#pragma unroll
          for (int q = 0; q < kSumChunks; q++) {
            const int c = (q * kQuarterDrainers + half) * kSumTokens;
            if (c < p.n_tok) {
              uint32_t a[kSumTokens], b[kSumTokens];
              tc_ld_x8(acc + c, a);
              if (RANGE_ACCS > 1) tc_ld_x8(acc + acc_cols + c, b);
              tc_wait_ld();
#pragma unroll
              for (int j = 0; j < kSumTokens; j++) {
                const float v = RANGE_ACCS > 1 ? __uint_as_float(a[j]) + __uint_as_float(b[j]) : __uint_as_float(a[j]);
                sums[q][j] = range == 0 ? v : sums[q][j] + v;
                if (is_last_range) sts_u16(stage0 + ((c + j) * kRows + r) * 2, bf16_bits(sums[q][j]));
              }
            }
          }
          if (range + acc_sets < p.ranges) {
            tc_fence_before();
            __syncwarp();
            if (lane == 0) mbar_arrive_cluster(&tmem_barriers[kAccSets + range % acc_sets], 0);
          }
        }
        // past the previous kernel before the store (out may reuse memory that kernel reads)
        pdl_wait();
        fence_async_smem();
        named_sync(kSumsBarrier, 32 * kRangeDrainWarps);
        if (warp == kRangeDrainers && lane == 0) {
          tma_store_2d(&out_map, stage0, tile * p.out_cols, tile_token);
          tma_store_commit_wait();
        }
      }
    }
  } else {
    // producer w < p.producers: the stages i = w (mod p.producers), which it alone fills (a parity wait must never
    // run more than one phase ahead). Its first stages' weights load before the wait for the previous kernel (w does
    // not depend on it), their x after
    if (warp < p.producers && elect_one()) {
      const uint64_t w_policy = l2_evict_first(), x_policy = l2_evict_last();
      const int first_stages = p.stages / p.producers;  // this producer's stages before the ring wraps
      int s = warp;
      for (int j = 0, i = warp; j < first_stages && i < n_stages; j++, i += p.producers, s += p.producers) {
        if (is_leader) mbar_expect_tx(&full_barriers[s], full_bytes);
        load_weights<EPI, PAIR, WEIGHT_ROWS>(w_map, stage0 + s * stage_bytes, &full_barriers[s], tile, s0 + i,
                                            w_policy);
      }
      pdl_wait();
      s = warp;
      for (int j = 0, i = warp; j < first_stages && i < n_stages; j++, i += p.producers, s += p.producers)
        tma_load_3d<PAIR>(stage0 + s * stage_bytes + w_bytes, &x_map, 0, tok0, (s0 + i), &full_barriers[s], x_policy);
      s = warp;
      uint32_t phase = 1;
      for (int i = warp + first_stages * p.producers; i < n_stages; i += p.producers) {
        mbar_wait(&empty_barriers[s], phase ^ 1);
        const uint32_t st = stage0 + s * stage_bytes;
        uint64_t* const bar = &full_barriers[s];
        if (is_leader) mbar_expect_tx(bar, full_bytes);
        load_weights<EPI, PAIR, WEIGHT_ROWS>(w_map, st, bar, tile, s0 + i, w_policy);
        tma_load_3d<PAIR>(st + w_bytes, &x_map, 0, tok0, (s0 + i), bar, x_policy);
        s += p.producers;
        if (s >= p.stages) {
          s -= p.stages;
          phase ^= 1;
        }
      }
    }
    __syncwarp();
    // every epilogue thread past the previous kernel before it writes (out may reuse memory that kernel reads)
    pdl_wait();

    // The plain store lets the dependent grid prefetch weights while the MMAs finish.
    constexpr bool has_early_pdl = EPI == kStore;
    if constexpr (has_early_pdl) pdl_launch_next();

    // Each lane holds one weight row and n_tok activation columns per accumulator.
    // The output tile is transposed to [token][column] for the stores; logits go directly to both rank buffers.
    if (EPI != kRangedStore && lane == 0) mbar_wait(&tmem_barriers[0], 0);
    __syncwarp();
    tc_fence_after();
    if constexpr (!has_early_pdl) pdl_launch_next();
    constexpr int kOutputRowsPerWarp = WEIGHT_ROWS / kProducers;
    const int r = warp * kOutputRowsPerWarp + lane;
    const uint32_t trow = tmem + ((uint32_t)(warp * 32) << 16);
    const uint32_t tile_smem = stage0;
    if constexpr (EPI == kSwiGLU) {
      // TMEM lane 2j holds gate row j, lane 2j + 1 up row j: in each 16-token chunk the pair trades halves, the gate
      // lane computing the first kHalfChunk tokens, the up lane the rest
      const int is_up = lane & 1;
      const int col = r >> 1;
      for (int c = 0; c < p.n_tok; c += kLoadsPerWait * 16) {
        uint32_t a[kLoadsPerWait][16], b[kLoadsPerWait][16];
#pragma unroll
        for (int h = 0; h < kLoadsPerWait; h++) {
          tc_ld_x16(trow + c + 16 * h, a[h]);
          tc_ld_x16(trow + acc_cols + c + 16 * h, b[h]);
        }
        tc_wait_ld();
#pragma unroll
        for (int h = 0; h < kLoadsPerWait; h++)
          if (c + 16 * h < p.n_tok) {
#pragma unroll
            for (int i = 0; i < kHalfChunk; i++) {
              const float first = __uint_as_float(a[h][i]) + __uint_as_float(b[h][i]);
              const float second = __uint_as_float(a[h][kHalfChunk + i]) + __uint_as_float(b[h][kHalfChunk + i]);
              const float other = __shfl_xor_sync(0xffffffffu, is_up ? first : second, 1);
              const float gate = is_up ? other : first, up = is_up ? second : other;
              const int t = c + 16 * h + kHalfChunk * is_up + i;
              sts_u16(tile_smem + (t * (kRows / 2) + col) * 2, bf16_bits(silu(gate) * up));
            }
          }
      }
    } else if constexpr (EPI == kLogits) {
      // token t's logit: its high row t plus its low row rows + t, each the sum of the two accumulators; a warp's
      // lanes store 32 adjacent columns of a row into this rank's buffer and the peer's
      const size_t col = (size_t)p.col0 + (size_t)tile * kRows + r;
      for (int c = 0; c < p.rows; c += 16) {
        uint32_t high0[16], high1[16], low0[16], low1[16];
        tc_ld_x16(trow + c, high0);
        tc_ld_x16(trow + acc_cols + c, high1);
        tc_ld_x16(trow + p.rows + c, low0);
        tc_ld_x16(trow + acc_cols + p.rows + c, low1);
        tc_wait_ld();
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const float v = (__uint_as_float(high0[j]) + __uint_as_float(high1[j])) +
                          (__uint_as_float(low0[j]) + __uint_as_float(low1[j]));
          const size_t o = (size_t)(c + j) * p.ld + col;
          p.local[o] = v;
          p.peer[o] = v;
        }
      }
    } else if constexpr (EPI != kRangedStore) {
      for (int c = 0; c < p.n_tok; c += 16) {
        uint32_t a[kTokenAlignment], b[kTokenAlignment];
        uint32_t accumulators[kMmaWarps * kTokenAlignment];
        if constexpr (is_token_major_grid) {
          tc_ld_x32(trow, accumulators);
        } else {
          tc_ld_x16(trow + c, a);
          if (RANGE_ACCS > 1) tc_ld_x16(trow + acc_cols + c, b);
        }
        tc_wait_ld();
#pragma unroll
        for (int j = 0; j < kTokenAlignment; j++) {
          const float v = is_token_major_grid
              ? __uint_as_float(accumulators[j]) + __uint_as_float(accumulators[kTokenAlignment + j])
              : (RANGE_ACCS > 1 ? __uint_as_float(a[j]) + __uint_as_float(b[j]) : __uint_as_float(a[j]));
          if constexpr (EPI == kStore) {
            // The narrow MMA fills the low half of each warp's TMEM lanes.
            if (!is_narrow_tile || lane < kOutputRowsPerWarp)
              sts_u16(tile_smem + ((c + j) * WEIGHT_ROWS + r) * sizeof(uint16_t), bf16_bits(v));
          } else {
            sts_f32(tile_smem + ((c + j) * kRows + r) * 4, v);
          }
        }
      }
    }
    if constexpr (EPI == kSplitStore) {
      // A warp reduces one live row across the cluster, one four-column packet per lane.
      cluster_sync();
      const int tile_rows = min(p.n_tok, p.x_rows - tile_token);
      constexpr int kTilePackets = kRows / kPacketColumns;
      static_assert(kTilePackets == 32 && kStoreAlign % kPacketColumns == 0);
      const size_t packet = size_t(tile) * kTilePackets + lane;
      for (int t = warp * p.splits + split; t < tile_rows && packet < p.row_packets; t += kProducers * p.splits) {
        const uint32_t sums = tile_smem + (t * kRows + lane * kPacketColumns) * sizeof(float);
        float4 v = ld_cluster_f32x4(cluster_smem(sums, rank));
#pragma unroll
        for (int s = 1; s < kMaxSplits; s++)
          if (s < p.splits) {
            const float4 u = ld_cluster_f32x4(cluster_smem(sums, s * kClusterSize + rank));
            v = make_float4(v.x + u.x, v.y + u.y, v.z + u.z, v.w + u.w);
          }
        const __nv_bfloat162_raw lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
        static_cast<uint2*>(p.output)[size_t(tile_token + t) * p.row_packets + packet] =
            make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi));
      }
    } else if constexpr (is_partitioned) {
      // The epilogue warps exchange their BF16 columns for aligned groups of eight contiguous values.
      named_sync(kEpilogueBarrier, kEpilogueThreads);
      constexpr int kVectorColumns = sizeof(uint4) / sizeof(__nv_bfloat16);
      constexpr int kVectorsPerTile = WEIGHT_ROWS / kVectorColumns;
      const size_t row_vectors = p.row_packets / (kVectorColumns / kPacketColumns);
      const size_t column = size_t(tile) * kVectorsPerTile + threadIdx.x % kVectorsPerTile;
      const int live_rows = min(p.n_tok, p.x_rows - tile_token);
      const uint4* values = reinterpret_cast<const uint4*>(__cvta_shared_to_generic(tile_smem));
      if (column < row_vectors) {
        for (int row = threadIdx.x / kVectorsPerTile; row < live_rows; row += kEpilogueThreads / kVectorsPerTile)
          static_cast<uint4*>(p.output)[size_t(tile_token + row) * row_vectors + column] =
              values[row * kVectorsPerTile + threadIdx.x % kVectorsPerTile];
      }
    } else if constexpr (EPI != kLogits && EPI != kRangedStore) {
      fence_async_smem();
      named_sync(kEpilogueBarrier, kEpilogueThreads);
      if (threadIdx.x == 0) {
        // rows beyond M (kStore: columns beyond N) are clipped by the map
        if (EPI == kPartials)
          tma_store_3d(&out_map, tile_smem, tile * kRows, tile_token, split);
        else
          tma_store_2d(&out_map, tile_smem, tile * p.out_cols, tile_token);
        tma_store_commit_wait();
      }
    }
  }

  tc_fence_before();
  // a pair: the leader's commits and the other CTA's loads all landed before either CTA leaves; kSplitStore: the
  // cluster's reads of this CTA's sums done
  if (PAIR || EPI == kSplitStore)
    cluster_sync();
  else
    __syncthreads();
  if (warp == kProducers) {
    tc_fence_after();
    tc_dealloc<PAIR>(tmem, tmem_cols);
  }
}

template <int EPI, bool PAIR, int TOKEN_TILES, int WEIGHT_ROWS, int RANGE_ACCS>
__global__ void __launch_bounds__(kThreadsOf<EPI>, 1)
    stream_gemm_kernel(const __grid_constant__ CUtensorMap w_map, const __grid_constant__ CUtensorMap x_map,
                       const __grid_constant__ CUtensorMap out_map, Params p) {
  StreamGemmKernel::run<EPI, PAIR, TOKEN_TILES, WEIGHT_ROWS, RANGE_ACCS>(w_map, x_map, out_map, p);
}

template <int TOKEN_TILES, int REMAINDER_TILES>
__global__ void __launch_bounds__(kThreadsOf<kStore>, 1)
    stream_gemm_kernel_partitioned(const __grid_constant__ CUtensorMap w_map,
                                   const __grid_constant__ CUtensorMap x_map,
                                   const __grid_constant__ CUtensorMap remainder_x_map,
                                   const __grid_constant__ Params params, const __grid_constant__ Params remainder,
                                   int first_clusters) {
  const bool is_remainder = blockIdx.x / kPairCtas >= first_clusters;
  StreamGemmKernel::run<kStore, true, StreamGemmKernel::kPartitionedGrid, kRows, kMmaWarps>(
      w_map, is_remainder ? remainder_x_map : x_map, w_map, is_remainder ? remainder : params,
      is_remainder ? first_clusters : 0, is_remainder ? first_clusters / TOKEN_TILES * kPairCtas : 0,
      is_remainder ? REMAINDER_TILES : TOKEN_TILES);
}

CUtensorMap encode(CUtensorMapDataType type, int rank, void* ptr, const cuuint64_t* dims, const cuuint64_t* strides,
                   const cuuint32_t* box, CUtensorMapSwizzle swizzle) {
  CUtensorMap map;
  const cuuint32_t elem_strides[5] = {1, 1, 1, 1, 1};
  const CUresult res = encode_tiled()(&map, type, rank, ptr, dims, strides, box, elem_strides,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
  return map;
}

// a row-major bf16 operand [rows, cols] (row stride ld) as {kKBlock, rows, cols / kKBlock}, boxes of box_rows x one
// atom (128-byte swizzled, zeros past its rows); halves: SwiGLU's [gate; up] as {kKBlock, 2, rows / 2, cols / kKBlock},
// so that a box's rows interleave gate row j and up row j
CUtensorMap operand_map(const torch::Tensor& t, int box_rows, bool halves) {
  const int64_t rows = t.size(0), cols = t.size(1), ld = t.stride(0);
  if (halves) {
    const cuuint64_t dims[4] = {(cuuint64_t)kKBlock, 2, (cuuint64_t)(rows / 2), (cuuint64_t)(cols / kKBlock)};
    const cuuint64_t strides[3] = {(cuuint64_t)(rows / 2) * ld * 2, (cuuint64_t)ld * 2, (cuuint64_t)kRowBytes};
    const cuuint32_t box[4] = {(cuuint32_t)kKBlock, 2, (cuuint32_t)box_rows, 1};
    return encode(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, t.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  const cuuint64_t dims[3] = {(cuuint64_t)kKBlock, (cuuint64_t)rows, (cuuint64_t)(cols / kKBlock)};
  const cuuint64_t strides[2] = {(cuuint64_t)ld * 2, (cuuint64_t)kRowBytes};
  const cuuint32_t box[3] = {(cuuint32_t)kKBlock, (cuuint32_t)box_rows, 1};
  return encode(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, t.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
}

// a launch's ring of stages over n_tok rows of x (the MMA's N) and `tiles` tiles of w
struct Ring {
  Ring(int n_tok, int64_t tiles, int weight_rows = kRows, bool is_pairable = true);

  bool is_paired;   // a CTA pair shares x across two full weight tiles, where pairs apply
  int x_rows;       // rows of x in a CTA's stage
  int stage_bytes;  // a stage: the CTA's rows of w and x, one atom each
  int stages;       // the most that fit shared memory
  int producers;    // the most loading warps (at most kProducers) that divide the stages: each owns its stages
  int smem_optin;   // the device's shared memory per CTA
};

Ring::Ring(int n_tok, int64_t tiles, int weight_rows, bool is_pairable) {
  is_paired = is_pairable && weight_rows == kRows && n_tok >= kPairFromRows && tiles % kPairCtas == 0;
  x_rows = is_paired ? n_tok / kPairCtas : n_tok;
  stage_bytes = (weight_rows + x_rows) * kRowBytes;
  smem_optin = (int)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin;
  stages = std::min(kMaxStages, smem_optin / stage_bytes);
  producers = kProducers;
  while (stages % producers != 0) --producers;
}

// Computes the BF16 projections with a fused SwiGLU, split-K or plain bf16 epilogue.
class StreamGemm {
 public:
  static constexpr int kMaxTokens = 512;  // activation rows per launch (kStore: per group; the others: any)
  static constexpr int kTokenTiles = kMaxTokens / kMaxTileTokens;  // token tiles for launches above one MMA tile
  static constexpr int kRemainderTokenTiles = kTokenTiles * kPairCtas;  // split the second wave's activation tiles
  static constexpr int kWideRemainderTokenTiles = kRemainderTokenTiles - 1;  // wider tiles for a larger weight remainder
  static constexpr int kNarrowStoreTokenTiles = 3;  // token tiles for large store launches within one SM wave
  // Use three tiles once a two-tile launch would need paired MMAs.
  static constexpr int kThreeStoreTileMinRows = kTokenTiles * (kPairFromRows - 1) + 1;
  // A narrow weight grid can keep one activation tile for one chunk beyond the pairing threshold.
  static constexpr int kNarrowStoreMaxTokens = kPairFromRows - 1 + kTokenAlignment;
  static constexpr int kOneChain = 1;  // a K range's accumulators where w has a ranged form
  // kRangedStore within one SM wave of split CTAs too, past these rows and for K ranges of at most
  // kShortRangeStages stages: there one CTA adding a tile's ranges outruns a cluster reducing its splits
  static constexpr int kRangedFromTokens = 224;
  static constexpr int kShortRangeStages = 32;
  static constexpr int kMinSplitStages = 8;  // stages of a kSplitStore split at least: its loads amortize the reduction
  // kRangedStore's tokens per tile at most: its draining threads' sums, whose tiles the launch's token tiles cover
  static constexpr int kMaxRangedTokens = kQuarterDrainers * kSumChunks * kSumTokens;

  // out: the bf16 [M, N] it fills (the rows of x of one launch in a longer product), else a new one
  template <int EPI, int RANGE_ACCS = kMmaWarps>
  static torch::Tensor run(const torch::Tensor& x, const torch::Tensor& w, int64_t splits,
                           torch::Tensor out = torch::Tensor());

  // x @ w^T in bf16: one split per tile, or as many as fill the SMs with the tiles, a function of w and the device
  // alone, so a row's bits do not depend on the other rows of x. A cluster of a tile's splits adds them, or (two waves
  // of CTAs; short K ranges past kRangedFromTokens rows) one CTA adds its K ranges in the same order (kRangedStore)
  static torch::Tensor product(const torch::Tensor& x, const torch::Tensor& w) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "stream_gemm: CUDA operands on the same device");
    TORCH_CHECK(w.dim() == 2 && w.size(0) > 0, "stream_gemm: non-empty weight");
    const int64_t tiles = (w.size(0) + kRows - 1) / kRows;
    const int64_t sms = at::cuda::getDeviceProperties(w.get_device())->multiProcessorCount;
    const int64_t splits = std::min<int64_t>({kMaxSplits, sms / tiles, w.size(1) / kKBlock / kMinSplitStages});
    if (splits <= 1) return run<kStore>(x, w, 1);
    // where w has a ranged form (past one token tile), each K range is one accumulator chain, of which kRangedStore
    // keeps two in the TMEM at every token count
    if (tiles * splits * kTokenTiles <= sms) {
      // the even/odd pair at every row count: kRangedStore past the MMA tiles one wave of x's device's clusters holds
      const at::cuda::OptionalCUDAGuard guard(x.device());
      const int64_t split_tiles = (x.size(0) + kMaxTileTokens - 1) / kMaxTileTokens;
      if (split_tiles > active_split_clusters((int)splits) / tiles) return run<kRangedStore>(x, w, splits);
      return run<kSplitStore>(x, w, splits);
    }
    const int64_t split_ctas = tiles * splits * (x.size(0) > kMaxTileTokens ? kTokenTiles : 1);
    const bool is_short_range = w.size(1) / kKBlock / splits <= kShortRangeStages;
    const bool is_ranged = split_ctas > sms || (is_short_range && x.size(0) > kRangedFromTokens);
    return is_ranged ? run<kRangedStore, kOneChain>(x, w, splits) : run<kSplitStore, kOneChain>(x, w, splits);
  }

  template <int EPI, bool PAIR, int TOKEN_TILES = 1, int WEIGHT_ROWS = kRows, int RANGE_ACCS = kMmaWarps>
  static void launch(const CUtensorMap& w_map, const CUtensorMap& x_map, const CUtensorMap& out_map, const Params& p,
                     dim3 grid, int smem_bytes, int smem_optin, c10::cuda::CUDAStream stream);

 private:
  struct LaunchLimit {
    std::once_flag init_flag;
    int max_dynamic_bytes;
  };

  struct ClusterCount {
    std::once_flag init_flag;
    int clusters;
  };

  // kSplitStore's clusters of `ctas` unpaired CTAs the current device runs at once (a cluster's CTAs share one GPC)
  static int64_t active_split_clusters(int ctas);

  template <int EPI, int TOKEN_TILES, int RANGE_ACCS>
  static void launch_tiles(const CUtensorMap& w_map, const CUtensorMap& x_map, const CUtensorMap& out_map,
                           const Params& p, dim3 grid, int smem_bytes, const Ring& ring, c10::cuda::CUDAStream stream);

  template <int REMAINDER_TILES>
  static void launch_partitioned_store(const torch::Tensor& x, const CUtensorMap& w_map,
                                       const CUtensorMap& x_map, const Params& p,
                                       int weight_tiles, int first_tiles, int first_smem_bytes,
                                       c10::cuda::CUDAStream stream);

  template <auto KERNEL, typename... Args>
  static void launch_kernel(dim3 grid, int threads, int cluster_ctas, int smem_bytes, int smem_optin,
                            c10::cuda::CUDAStream stream, const Args&... args);

  static CUtensorMap store_map(const torch::Tensor& out, int columns, int tokens) {
    const cuuint64_t dims[2] = {(cuuint64_t)out.size(1), (cuuint64_t)out.size(0)};
    const cuuint64_t strides[1] = {(cuuint64_t)out.stride(0) * sizeof(at::BFloat16)};
    const cuuint32_t box[2] = {(cuuint32_t)columns, (cuuint32_t)tokens};
    return encode(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
};

template <int EPI, int RANGE_ACCS>
torch::Tensor StreamGemm::run(const torch::Tensor& x, const torch::Tensor& w, int64_t splits, torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "stream_gemm: CUDA operands on the same device");
  TORCH_CHECK(!out.defined() || (out.is_cuda() && out.device() == x.device()), "stream_gemm: out on x's device");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "stream_gemm: x [M, K], w [N, K]");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16, "stream_gemm: bf16");
  TORCH_CHECK(x.stride(1) == 1 && w.is_contiguous() && x.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "stream_gemm: row-major 16-byte aligned operands");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  constexpr bool takes_any_rows = EPI == kSplitStore || EPI == kRangedStore;
  TORCH_CHECK(M >= 1 && (takes_any_rows || EPI == kStore || M <= kMaxTokens), "stream_gemm: 1 to ", kMaxTokens,
              " rows (kStore, kSplitStore and kRangedStore: 1 at least)");
  // kStore past kMaxTokens rows: groups on grid z, each with a launch of kMaxTokens rows' tiles (a row's bits are its
  // bits at any row count)
  const int64_t rows = EPI == kStore ? std::min<int64_t>(M, kMaxTokens) : M;
  constexpr bool kBf16Store = EPI == kStore || EPI == kSplitStore || EPI == kRangedStore;
  TORCH_CHECK(N > 0 && K % kKBlock == 0 && N % (kBf16Store ? kStoreAlign : kRows) == 0,
              "stream_gemm: K a multiple of the stage, N positive and a multiple of the tile");
  const int64_t k_stages = K / kKBlock;
  TORCH_CHECK(splits >= 1 && k_stages >= 2 * splits, "stream_gemm: two stages per K range at least");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  // kRangedStore: its K ranges in one CTA per tile
  const int64_t grid_splits = EPI == kRangedStore ? 1 : splits;

  int weight_rows = kRows;
  int token_tiles = rows > kMaxTileTokens ? kTokenTiles : 1;
  int first_wave_tiles = 0;
  int remainder_token_tiles = 0;
  bool is_token_major_grid = false;
  if constexpr (kBf16Store) {
    const int sm_count = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t narrow_tiles = (N + kNarrowRows - 1) / kNarrowRows;
    const int64_t weight_tiles = (N + kRows - 1) / kRows;
    // kStore packs its epilogue where all output columns fit one full weight tile, or a single-chunk batch's narrow
    // weight tiles fit in one SM wave.
    is_token_major_grid = EPI == kStore && (weight_tiles == 1 || (rows <= kTokenAlignment && narrow_tiles <= sm_count));

    if (is_token_major_grid) {
      token_tiles = (rows + kTokenAlignment - 1) / kTokenAlignment;
      // Split the weight tile when both sets of token tiles fit in one SM wave.
      if (narrow_tiles > 1 && narrow_tiles <= sm_count / token_tiles) weight_rows = kNarrowRows;
    } else if (EPI == kStore && rows <= kNarrowStoreMaxTokens && narrow_tiles > 1 && narrow_tiles <= sm_count) {
      weight_rows = kNarrowRows;
    } else {
      // Distribute activation rows across otherwise idle SMs, including any padding for CTA pairs (kSplitStore: the
      // clusters of all its splits).
      const int64_t paired_tiles = (weight_tiles + kPairCtas - 1) / kPairCtas * kPairCtas;
      if (takes_any_rows) {
        // as many token tiles of whole TMEM loads as the clusters the device runs at once hold (kRangedStore: its
        // SMs), more where x's rows exceed their MMA tiles (kRangedStore: its sums)
        const int64_t chunks = (M + kTokenAlignment - 1) / kTokenAlignment;
        const int64_t most_tiles =
            EPI == kSplitStore
                ? std::max<int64_t>((M + kMaxTileTokens - 1) / kMaxTileTokens,
                                    active_split_clusters((int)grid_splits) / weight_tiles)
                : std::max<int64_t>((M + kMaxRangedTokens - 1) / kMaxRangedTokens, sm_count / weight_tiles);
        const int64_t tile_chunks = (chunks + most_tiles - 1) / most_tiles;
        token_tiles = (int)((chunks + tile_chunks - 1) / tile_chunks);
      } else if (rows >= kThreeStoreTileMinRows && paired_tiles <= sm_count / kNarrowStoreTokenTiles) {
        token_tiles = kNarrowStoreTokenTiles;
      } else if (rows >= kPairFromRows && weight_tiles * grid_splits <= sm_count / kTokenTiles) {
        token_tiles = kTokenTiles;
      } else if (EPI == kStore && M > kMaxTileTokens && M <= kMaxTokens) {
        // Keep full token tiles in the first wave when split remainder tiles fit in a second wave.
        const int wave_tiles = sm_count / (kTokenTiles * kPairCtas) * kPairCtas;
        const int64_t remainder_tiles = paired_tiles - wave_tiles;
        if (remainder_tiles > 0 && remainder_tiles <= sm_count / kWideRemainderTokenTiles) {
          first_wave_tiles = wave_tiles;
          remainder_token_tiles = remainder_tiles <= sm_count / kRemainderTokenTiles
                                      ? kRemainderTokenTiles
                                      : kWideRemainderTokenTiles;
        }
      }
    }
  }

  const int out_cols = EPI == kSwiGLU ? kRows / 2 : weight_rows;
  const int64_t n_out = EPI == kSwiGLU ? N / 2 : N;
  const int64_t weight_tiles = (n_out + out_cols - 1) / out_cols;
  // kStore: x's rows evenly over its groups' token tiles
  const int64_t groups = EPI == kStore ? (M + kMaxTokens - 1) / kMaxTokens : 1;
  TORCH_CHECK(groups <= UINT16_MAX, "stream_gemm: ", groups, " groups of rows");
  const int64_t token_chunks = groups * token_tiles * kTokenAlignment;
  const int n_tok =
      is_token_major_grid ? kTokenAlignment : (int)((M + token_chunks - 1) / token_chunks) * kTokenAlignment;
  int64_t tiles = weight_tiles;
  if constexpr (EPI == kStore || EPI == kRangedStore) {
    // The weight map zero-fills a padded CTA; the output bounds discard its columns.
    if (weight_rows == kRows && n_tok >= kPairFromRows && weight_tiles >= kPairCtas)
      tiles += (kPairCtas - weight_tiles % kPairCtas) % kPairCtas;
  }
  // a kSplitStore pair's cluster: two CTAs per split
  const Ring ring(n_tok, tiles, weight_rows, EPI != kSplitStore || kPairCtas * splits <= kMaxClusterCtas);

  TORCH_CHECK(!out.defined() || (EPI != kPartials && out.size(0) == M && out.size(1) == n_out &&
                                  out.is_contiguous() && out.scalar_type() == x.scalar_type()),
              "stream_gemm: out [M, N] in x's dtype, its rows contiguous");
  const CUtensorMap w_map = operand_map(w, out_cols, EPI == kSwiGLU);
  CUtensorMap out_map;
  if constexpr (EPI == kPartials) {
    out = torch::empty({splits, M, N}, x.options().dtype(torch::kFloat));
    const cuuint64_t dims[3] = {(cuuint64_t)N, (cuuint64_t)M, (cuuint64_t)splits};
    const cuuint64_t strides[2] = {(cuuint64_t)N * 4, (cuuint64_t)(M * N * 4)};
    const cuuint32_t box[3] = {(cuuint32_t)kRows, (cuuint32_t)n_tok, 1};
    out_map =
        encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, out.data_ptr(), dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
  } else {
    if (!out.defined()) out = torch::empty({M, n_out}, x.options());
    if (EPI == kSplitStore || first_wave_tiles != 0) {
      out_map = w_map;  // Direct stores need no output tensor map.
    } else {
      out_map = store_map(out, out_cols, n_tok);
    }
  }
  Params p{};
  if (EPI == kSplitStore || first_wave_tiles != 0) {
    p.output = out.data_ptr();
    p.row_packets = n_out / kPacketColumns;
  }
  p.n_tok = n_tok;
  p.k_stages = (int)k_stages;
  p.splits = (int)grid_splits;
  p.stages = ring.stages;
  p.producers = ring.producers;
  p.out_cols = out_cols;
  p.ranges = (int)splits;
  p.x_rows = (int)M;
  p.group_rows = token_tiles * n_tok;
  const CUtensorMap x_map = operand_map(x, ring.x_rows, false);
  // The epilogue reuses the stages for FP32 partial sums or a BF16 output tile.
  const int epilogue_bytes =
      n_tok * out_cols * (EPI == kPartials || EPI == kSplitStore ? sizeof(float) : sizeof(__nv_bfloat16));
  const int ring_bytes = std::max(ring.stages * ring.stage_bytes, epilogue_bytes);
  const int smem_bytes = kAlign + ring_bytes;
  const dim3 grid(tiles * grid_splits * token_tiles, 1, groups);
  auto stream = at::cuda::getCurrentCUDAStream();
  if constexpr (EPI == kStore) {
    if (first_wave_tiles != 0) {
      if (remainder_token_tiles == kRemainderTokenTiles)
        launch_partitioned_store<kRemainderTokenTiles>(
            x, w_map, x_map, p, tiles, first_wave_tiles, ring_bytes, stream);
      else
        launch_partitioned_store<kWideRemainderTokenTiles>(
            x, w_map, x_map, p, tiles, first_wave_tiles, ring_bytes, stream);
      return out;
    }

    if (weight_rows == kNarrowRows) {
      if (is_token_major_grid)
        launch<EPI, false, StreamGemmKernel::kTokenMajorGrid, kNarrowRows>(
            w_map, x_map, out_map, p, dim3(token_tiles, tiles, groups), smem_bytes, ring.smem_optin, stream);
      else
        launch<EPI, false, 1, kNarrowRows>(w_map, x_map, out_map, p, grid, smem_bytes, ring.smem_optin, stream);
      return out;
    }
    if (is_token_major_grid) {
      launch<EPI, false, StreamGemmKernel::kTokenMajorGrid>(w_map, x_map, out_map, p, grid, smem_bytes,
                                                          ring.smem_optin, stream);
      return out;
    }
  }
  if constexpr (EPI == kStore || EPI == kRangedStore) {
    if (token_tiles == kNarrowStoreTokenTiles) {
      launch_tiles<EPI, kNarrowStoreTokenTiles, RANGE_ACCS>(w_map, x_map, out_map, p, grid, smem_bytes, ring, stream);
      return out;
    }
  }
  if constexpr (EPI != kSplitStore) {
    if (token_tiles == kTokenTiles) {
      launch_tiles<EPI, kTokenTiles, RANGE_ACCS>(w_map, x_map, out_map, p, grid, smem_bytes, ring, stream);
      return out;
    }
  }
  // kSplitStore's token tiles (kRangedStore's past the counts above): grid y
  const dim3 one_tile_grid = takes_any_rows ? dim3(tiles * grid_splits, token_tiles) : grid;
  launch_tiles<EPI, 1, RANGE_ACCS>(w_map, x_map, out_map, p, one_tile_grid, smem_bytes, ring, stream);
  return out;
}

template <int EPI, bool PAIR, int TOKEN_TILES, int WEIGHT_ROWS, int RANGE_ACCS>
void StreamGemm::launch(const CUtensorMap& w_map, const CUtensorMap& x_map, const CUtensorMap& out_map, const Params& p,
                        dim3 grid, int smem_bytes, int smem_optin, c10::cuda::CUDAStream stream) {
  launch_kernel<stream_gemm_kernel<EPI, PAIR, TOKEN_TILES, WEIGHT_ROWS, RANGE_ACCS>>(
      grid, kThreadsOf<EPI>, (PAIR ? kPairCtas : 1) * (EPI == kSplitStore ? p.splits : 1), smem_bytes, smem_optin,
      stream, w_map, x_map, out_map, p);
}

template <int REMAINDER_TILES>
void StreamGemm::launch_partitioned_store(const torch::Tensor& x, const CUtensorMap& w_map,
                                         const CUtensorMap& x_map, const Params& p,
                                         int weight_tiles, int first_tiles, int first_smem_bytes,
                                         c10::cuda::CUDAStream stream) {
  const int token_chunks = REMAINDER_TILES * kTokenAlignment;
  const int remainder_tokens = ((x.size(0) + token_chunks - 1) / token_chunks) * kTokenAlignment;
  const int remaining_tiles = weight_tiles - first_tiles;
  const Ring ring(remainder_tokens, remaining_tiles);
  Params remainder = p;
  remainder.n_tok = remainder_tokens;
  remainder.stages = ring.stages;
  remainder.producers = ring.producers;

  const CUtensorMap remainder_x_map = operand_map(x, ring.x_rows, false);
  const int first_blocks = first_tiles * kTokenTiles;
  const dim3 grid(first_blocks + remaining_tiles * REMAINDER_TILES);
  const int tile_bytes = remainder_tokens * kRows * sizeof(__nv_bfloat16);
  const int smem_bytes = kAlign + std::max({first_smem_bytes, ring.stages * ring.stage_bytes, tile_bytes});
  launch_kernel<stream_gemm_kernel_partitioned<kTokenTiles, REMAINDER_TILES>>(
      grid, kThreadsOf<kStore>, kPairCtas, smem_bytes, ring.smem_optin, stream, w_map, x_map, remainder_x_map,
      p, remainder, first_blocks / kPairCtas);
}

template <auto KERNEL, typename... Args>
void StreamGemm::launch_kernel(dim3 grid, int threads, int cluster_ctas, int smem_bytes, int smem_optin,
                               c10::cuda::CUDAStream stream, const Args&... args) {
  // Each device opts in separately, with both static and dynamic shared memory counting toward the limit.
  static std::vector<LaunchLimit> launch_limits(c10::cuda::device_count());
  auto& launch_limit = launch_limits[stream.device_index()];
  std::call_once(launch_limit.init_flag, [&] {
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, KERNEL));
    const int bytes = smem_optin - (int)attributes.sharedSizeBytes;
    C10_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    launch_limit.max_dynamic_bytes = bytes;
  });
  TORCH_CHECK(smem_bytes <= launch_limit.max_dynamic_bytes, "stream_gemm: ", smem_bytes, " bytes of shared memory, ",
              launch_limit.max_dynamic_bytes, " at most");

  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(threads);
  config.dynamicSmemBytes = smem_bytes;
  config.stream = stream;
  cudaLaunchAttribute attributes[2];
  attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[0].val.programmaticStreamSerializationAllowed = 1;
  attributes[1].id = cudaLaunchAttributeClusterDimension;
  attributes[1].val.clusterDim.x = cluster_ctas;
  attributes[1].val.clusterDim.y = 1;
  attributes[1].val.clusterDim.z = 1;
  config.attrs = attributes;
  config.numAttrs = sizeof(attributes) / sizeof(attributes[0]);

  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, KERNEL, args...));
}

int64_t StreamGemm::active_split_clusters(int ctas) {
  static std::vector<std::array<ClusterCount, kMaxClusterCtas + 1>> cluster_counts(c10::cuda::device_count());
  auto& cluster_count = cluster_counts[c10::cuda::current_device()][ctas];
  std::call_once(cluster_count.init_flag, [&] {
    auto kernel = stream_gemm_kernel<kSplitStore, false, 1, kRows, kMmaWarps>;
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    const int smem_optin = (int)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin;
    const int dynamic_bytes = smem_optin - (int)attributes.sharedSizeBytes;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_bytes));
    cudaLaunchAttribute attribute;
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = ctas;
    attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(ctas);
    config.blockDim = dim3(kThreadsOf<kSplitStore>);
    config.dynamicSmemBytes = dynamic_bytes;
    config.attrs = &attribute;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&cluster_count.clusters, kernel, &config));
  });
  return cluster_count.clusters;
}

template <int EPI, int TOKEN_TILES, int RANGE_ACCS>
void StreamGemm::launch_tiles(const CUtensorMap& w_map, const CUtensorMap& x_map, const CUtensorMap& out_map,
                              const Params& p, dim3 grid, int smem_bytes, const Ring& ring,
                              c10::cuda::CUDAStream stream) {
  if (ring.is_paired)
    launch<EPI, true, TOKEN_TILES, kRows, RANGE_ACCS>(w_map, x_map, out_map, p, grid, smem_bytes, ring.smem_optin,
                                                      stream);
  else
    launch<EPI, false, TOKEN_TILES, kRows, RANGE_ACCS>(w_map, x_map, out_map, p, grid, smem_bytes, ring.smem_optin,
                                                       stream);
}

// the logits' gather buffers (symmetric memory), this rank's launch count and both ranks' counts of the other's, set
// once per process by sg_logits_setup
struct LogitsTargets {
  float* local = nullptr;
  float* peer = nullptr;
  uint32_t* launches = nullptr;
  uint32_t* done_local = nullptr;
  uint32_t* done_peer = nullptr;
  int64_t max_rows = 0;
  int64_t vocab = 0;
};
LogitsTargets g_logits;

}  // namespace

// silu(x @ w_gate^T) * (x @ w_up^T) for w = [gate; up]: [M, N / 2] bf16
torch::Tensor sg_swiglu(torch::Tensor x, torch::Tensor w) { return StreamGemm::run<kSwiGLU>(x, w, 1); }

// x @ w^T as the fp32 partial sums of `splits` K ranges, [splits, M, N]
torch::Tensor sg_partials(torch::Tensor x, torch::Tensor w, int64_t splits) {
  return StreamGemm::run<kPartials>(x, w, splits);
}

// x @ w^T in bf16, [M, N]: the table candidate of gemm_lt.cpp's lt_mm that names the stream GEMM
torch::Tensor sg_mm(const torch::Tensor& x, const torch::Tensor& w) { return StreamGemm::product(x, w); }

void sg_logits_setup(torch::Tensor buffer, int64_t peer_buffer, torch::Tensor launches, torch::Tensor done,
                     int64_t peer_done) {
  TORCH_CHECK(buffer.dim() == 2 && buffer.is_contiguous() && buffer.scalar_type() == torch::kFloat,
              "sg_logits_setup: fp32 [max_rows, V] buffer");
  TORCH_CHECK(launches.scalar_type() == torch::kInt && done.scalar_type() == torch::kInt, "sg_logits_setup: counters");
  g_logits.local = buffer.data_ptr<float>();
  g_logits.peer = reinterpret_cast<float*>(peer_buffer);
  g_logits.launches = reinterpret_cast<uint32_t*>(launches.data_ptr());
  g_logits.done_local = reinterpret_cast<uint32_t*>(done.data_ptr());
  g_logits.done_peer = reinterpret_cast<uint32_t*>(peer_done);
  g_logits.max_rows = buffer.size(0);
  g_logits.vocab = buffer.size(1);
}

// x = [high rows; low rows] of `rows` hidden states in bf16 [2 rows, K], w this rank's lm_head shard [V / 2, K]: the
// logits [rows, V] in fp32, both shards, as a view of the gather buffer valid until the next call
torch::Tensor sg_logits(torch::Tensor x, torch::Tensor w, int64_t rows, int64_t rank) {
  TORCH_CHECK(g_logits.local != nullptr, "sg_logits: sg_logits_setup was not called");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1) && x.size(0) == 2 * rows, "sg_logits: shapes");
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "sg_logits: CUDA operands on the same device");
  TORCH_CHECK(rank == 0 || rank == 1, "sg_logits: rank must be 0 or 1");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16, "sg_logits: bf16");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "sg_logits: contiguous operands");
  TORCH_CHECK(rows >= kTokenAlignment && rows % kTokenAlignment == 0 && 2 * rows <= kMaxTileTokens &&
              rows <= g_logits.max_rows, "sg_logits: rows");
  TORCH_CHECK(2 * w.size(0) == g_logits.vocab && w.size(0) % kRows == 0, "sg_logits: the shard's rows");
  TORCH_CHECK(w.size(1) % kKBlock == 0 && w.size(1) / kKBlock >= 2, "sg_logits: two stages of K at least");
  const int64_t tiles = w.size(0) / kRows;
  const at::cuda::OptionalCUDAGuard guard(x.device());

  const int n_tok = (int)(2 * rows);
  const Ring ring(n_tok, tiles);
  Params p;
  p.n_tok = n_tok;
  p.k_stages = (int)(w.size(1) / kKBlock);
  p.splits = 1;
  p.stages = ring.stages;
  p.producers = ring.producers;
  p.out_cols = kRows;
  p.rows = (int)rows;
  p.col0 = (int)(rank * w.size(0));
  p.ld = (int)g_logits.vocab;
  p.local = g_logits.local;
  p.peer = g_logits.peer;
  const CUtensorMap w_map = operand_map(w, kRows, false);
  const CUtensorMap x_map = operand_map(x, ring.x_rows, false);
  // the epilogue stores from registers: the ring alone
  const int smem_bytes = kAlign + ring.stages * ring.stage_bytes;
  auto stream = at::cuda::getCurrentCUDAStream();
  // the epilogue stores through plain pointers: w's map stands in for the unused output map
  if (ring.is_paired)
    StreamGemm::launch<kLogits, true>(w_map, x_map, w_map, p, (int)tiles, smem_bytes, ring.smem_optin, stream);
  else
    StreamGemm::launch<kLogits, false>(w_map, x_map, w_map, p, (int)tiles, smem_bytes, ring.smem_optin, stream);

  // the signal after the grid, a programmatic dependent of it
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1);
  config.blockDim = dim3(1);
  config.stream = stream;
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(
      cudaLaunchKernelEx(&config, logits_signal_kernel, g_logits.launches, g_logits.done_local, g_logits.done_peer));
  return torch::from_blob(g_logits.local, {rows, g_logits.vocab}, x.options().dtype(torch::kFloat));
}

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("sg_swiglu(Tensor x, Tensor w) -> Tensor");
  m.def("sg_partials(Tensor x, Tensor w, int splits) -> Tensor");
  m.def("sg_logits_setup(Tensor buffer, int peer_buffer, Tensor launches, Tensor done, int peer_done) -> ()");
  m.def("sg_logits(Tensor x, Tensor w, int rows, int rank) -> Tensor");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("sg_swiglu", &sg_swiglu);
  m.impl("sg_partials", &sg_partials);
  m.impl("sg_logits_setup", &sg_logits_setup);
  m.impl("sg_logits", &sg_logits);
}
