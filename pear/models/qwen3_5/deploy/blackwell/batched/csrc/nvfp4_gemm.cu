#include <ATen/MemoryOverlap.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda/std/bit>

#include <algorithm>
#include <limits>
#include <type_traits>

#include "sync.cuh"
#include "tcgen05.cuh"

namespace {

// The MMA sees weight rows as M and token rows as N, so adjacent lanes write adjacent output columns.
struct Nvfp4Tile {
  static constexpr int compact_wave_stream = -4;  // A single wave of short activation panels.
  static constexpr int single_wave_stream = -3;  // One ordered column tile per participating SM.
  static constexpr int resident_stream = -2;  // Column tiles reusing activation scales in tensor memory.
  static constexpr int cluster_split = -1;  // Single-CTA MMAs with cluster-local K reduction.
  static constexpr int warp = 32;
  static constexpr int max_grid_y = UINT16_MAX;  // CUDA's limit on blocks along the second grid axis.
  static constexpr int rows = 128;
  static constexpr int tokens = 128;
  static constexpr int mma_n = 8;  // Token columns per instruction-descriptor unit.
  static constexpr int token_group = 16;  // Accumulator columns per warp load.
  static constexpr int packed_values = 2;
  static constexpr int scale_group = 16;
  static constexpr int mma_k = 64;
  static constexpr int row_bytes = 128;  // Shared-memory swizzle width.
  static constexpr int stage_k = packed_values * row_bytes;
  static constexpr int steps = stage_k / mma_k;
  static constexpr int scale_bytes = rows * mma_k / scale_group;
  static constexpr int stream_stages = 6;  // K panels ahead of a single-CTA MMA.
  static constexpr int compact_wave_stages = 8;  // K panels in the short single-wave ring.
  static constexpr int compact_wave_rows = tokens / 2;  // Largest activation panel in this ring.
  static constexpr int ordered_stream_stages = 4;  // Panel depth for concurrent short-row ordered CTAs.
  static constexpr int pair_stages = 6;  // K panels beside the paired accumulators and FP32 store strips.
  static constexpr int bf16_pair_stages = pair_stages + 1;  // The smaller BF16 strips leave room for another panel.
  static constexpr int wide_stages = 5;  // K panels beside a full-width paired accumulator.
  static constexpr int tall_stages = 4;  // K panels beside a full paired MMA and a one-atom tail.
  static constexpr int extended_stages = 3;  // K panels beside a two-atom tail.
  static constexpr int streams_per_sm = 2;  // Resident streams sharing the two halves of tensor memory.
  static constexpr int min_wave_divisor = 2;  // Fraction of a cluster wave for a wide local split reduction.
  static constexpr int map_alignment = 16;  // Tensor-map base and pitch alignment in bytes.
  static constexpr int wide_atoms = 2;  // Activation scale atoms per wide paired MMA.
  static constexpr int wide_tokens = wide_atoms * tokens;
  static constexpr int tall_atoms = 3;  // Token scale atoms in a paired tile with a one-atom tail.
  static constexpr int tall_tokens = tall_atoms * tokens;
  static constexpr int extended_tokens = tall_tokens + tokens / 2;  // Two MMAs beside a shared scale bank.
  static constexpr int wide_split_tile = wide_tokens + 1;  // Wide MMA with register-resident split sums.
  static constexpr int wide_cluster_tile = wide_split_tile + 1;  // Paired MMAs sharing K partitions in one cluster.
  static constexpr int partial_wide_tile = wide_cluster_tile + 1;  // Paired tiles with an incomplete final token tile.
  static constexpr int wide_strip = warp;  // Token rows per warp-local BF16 store.
  static constexpr int pair_store_groups = 4;  // Warp groups that drain distinct token strips.
  static constexpr int accumulators = 2;  // Independent output slots for the epilogue and MMA warps.
  static constexpr int max_store_threads = rows * pair_store_groups;
  static constexpr int alignment = 1024;  // Base alignment of an eight-row swizzle pattern.
  static constexpr int tmem_columns = 256;  // A full token tile and its scale ring.
  static constexpr int max_splits = 3;  // Maximum ordered K partitions of one product.
  static constexpr int partial_width = sizeof(float4) / sizeof(float);  // FP32 partials per cluster load.
  static constexpr int scale_columns = scale_bytes / (warp * sizeof(uint32_t));

  static constexpr int scale_stride = scale_bytes / 16;  // Descriptor units per scale atom.
  static constexpr int window_steps = 2;  // Consecutive scale steps read by a K96 instruction.
  static constexpr int window_columns = (steps + window_steps * wide_atoms) * scale_columns;
  static constexpr int streamed_tokens = 2 * tmem_columns - window_columns;

  static_assert(accumulators * tokens + stream_stages * 2 * steps * scale_columns <= 2 * tmem_columns);
  static_assert(max_splits * tokens + 2 * steps * scale_columns <= 2 * tmem_columns);
  static_assert(wide_tokens + wide_stages * (1 + wide_atoms) * steps * scale_columns <= 2 * tmem_columns);
  static_assert(extended_tokens + (1 + wide_atoms) * steps * scale_columns <= 2 * tmem_columns);
  static_assert(streamed_tokens % wide_strip == 0);
  CUtensorMap weight, activation, weight_scales, activation_scales, output, tail_activation;

  static __host__ __device__ constexpr int load_warps(int tile_mode) {
    // The longest paired tile has separate issuers for its operand panels and scale atoms.
    return tile_mode == streamed_tokens ? 2 : 1;
  }

  template <bool CutlassOrder>
  static __host__ __device__ constexpr int stage_count(int tile_mode, bool has_bf16_output) {
    if (tile_mode == compact_wave_stream) return compact_wave_stages;
    if (tile_mode == extended_tokens || tile_mode == streamed_tokens) return extended_stages;
    if (tile_mode == tall_tokens) return tall_stages;
    if (tile_mode >= wide_tokens) return wide_stages;
    if (tile_mode == tokens) return has_bf16_output ? bf16_pair_stages : pair_stages;
    return CutlassOrder && tile_mode != single_wave_stream ? ordered_stream_stages : stream_stages;
  }

  static __host__ __device__ constexpr int paired_store_groups(bool has_warp_stores) {
    return pair_store_groups * token_group / (has_warp_stores ? wide_strip : token_group);
  }

  static __host__ __device__ constexpr int store_columns(bool has_warp_stores) {
    return has_warp_stores ? warp : rows;
  }

  static __host__ __device__ constexpr int mma_width(int active_tokens, int ctas) {
    const int unit = ctas * mma_n;
    return ((active_tokens - 1) / unit + 1) * unit;
  }

  static __host__ __device__ constexpr int stage_bytes(int token_rows, int activation_atoms) {
    return (rows + token_rows) * row_bytes + (1 + activation_atoms) * steps * scale_bytes;
  }
};

struct Nvfp4Problem {
  void* products;
  const float* alpha;
  int m, n, k_stages, tile_tokens, row_splits, jobs, splits;
  bool use_pdl, has_output_map, weights_ready;
};

template <int TileMode, typename Product, bool CutlassOrder = false>
class Nvfp4Stream : private Nvfp4Tile {
  static constexpr bool keeps_activation_scales = TileMode == resident_stream;
  static constexpr bool has_register_sums = TileMode == wide_split_tile;
  static constexpr bool Pair = TileMode > 0;
  static constexpr bool cluster_k = TileMode == cluster_split || TileMode == wide_cluster_tile;
  static constexpr int stages = stage_count<CutlassOrder>(TileMode, std::is_same_v<Product, at::BFloat16>);
  static constexpr int ctas = Pair ? 2 : 1;
  static constexpr bool streams_scales = TileMode == streamed_tokens;
  static constexpr int issuers = load_warps(TileMode);
  static constexpr bool has_tail_mma = TileMode == tall_tokens || TileMode == extended_tokens || streams_scales;
  static constexpr int activation_atoms =
      has_tail_mma ? (TileMode + tokens - 1) / tokens : (TileMode >= wide_tokens ? wide_atoms : 1);
  static constexpr int scale_atoms = 1 + activation_atoms;
  static constexpr bool has_partial_tile = TileMode == partial_wide_tile;
  static constexpr bool clips_split = has_register_sums || TileMode == wide_cluster_tile;
  static constexpr bool has_tail_map = clips_split || has_partial_tile || TileMode == tokens;
  static constexpr bool has_wide_tile = TileMode == wide_tokens || has_partial_tile;
  static constexpr bool overlaps_tiles = has_wide_tile && !CutlassOrder;
  static constexpr bool has_warp_stores =
      (TileMode == tokens || has_wide_tile || has_tail_mma) && std::is_same_v<Product, at::BFloat16>;
  static constexpr int store_width = has_warp_stores ? wide_strip : token_group;
  static constexpr int store_groups = Pair ? paired_store_groups(has_warp_stores) : 1;

  static constexpr int retention_waves = 10;  // Minimum persistent grid waves to retain wide weight panels in L2.
  // Each wide ordered panel has room for its scales beside the single paired accumulator.
  static constexpr bool has_stage_scales = CutlassOrder ? has_wide_tile : TileMode == 0;
  static constexpr bool has_shared_edge = overlaps_tiles || has_register_sums;
  // Adjacent wide accumulators overlap by one strip per store group.
  static constexpr int shared_columns = store_groups * store_width;
  static constexpr int tile_stride = wide_tokens - shared_columns;

  static_assert(!has_shared_edge || wide_tokens + tile_stride + scale_atoms * steps * scale_columns <= 2 * tmem_columns);

  struct Pipeline {
    uint64_t full[stages], empty[stages], ready[accumulators], drained[accumulators];
    uint32_t allocation;
  };

  struct Work {
    int col_tile, row0, output_tokens, first_split, split_count, k_begin, k_count;
  };

 public:
  // Ordered tiles have a fixed store group count and one warp for each issuer and the MMA.
  static constexpr int launch_threads = (CutlassOrder ? store_groups * rows : max_store_threads) + (issuers + 1) * warp;

  static __device__ void run(const Nvfp4Tile& maps, const Nvfp4Problem& p) {
    extern __shared__ __align__(alignment) unsigned char storage[];
    __shared__ Pipeline pipe;
    const int store_threads = cluster_k ? int(blockDim.x) - (issuers + 1) * warp : store_groups * rows;
    const int grid = gridDim.x / ctas;
    const int rank = blockIdx.x % ctas;
    const int tile_tokens = TileMode == tokens || has_tail_mma ? TileMode : (Pair ? wide_tokens : p.tile_tokens);
    const int grid_splits = cluster_k ? p.splits : 1;
    const int split_count = TileMode == tokens && !CutlassOrder ? p.splits : 1;
    const int slots = overlaps_tiles || (!CutlassOrder && !cluster_k && TileMode < wide_tokens && split_count == 1)
                          ? accumulators : 1;
    // The short projection's scale bank begins on a full accumulator-strip boundary.
    const int accumulator_tokens = CutlassOrder && !Pair ? ((tile_tokens + store_width - 1) / store_width) * store_width
                                                          : tile_tokens;
    const int scale_base = has_shared_edge ? wide_tokens + tile_stride : slots * split_count * accumulator_tokens;
    const int live_stages = min(stages, p.k_stages);
    const int scale_stages = has_stage_scales ? live_stages : 1;
    const int stage_banks = has_tail_mma ? 1 + wide_atoms : scale_atoms;
    const int banks = keeps_activation_scales ? p.k_stages + 1 : scale_stages * stage_banks;
    const int scale_extent = streams_scales ? window_columns : banks * steps * scale_columns;
    const int extent = scale_base + scale_extent;
    const int columns = cluster_k || (CutlassOrder && !Pair) ? int(cuda::std::bit_ceil(unsigned(extent)))
                                                            : (extent > tmem_columns ? 2 * tmem_columns : tmem_columns);
    const int weight_panels = CutlassOrder && !Pair && p.weights_ready ? live_stages : 0;
    const int panel_thread = CutlassOrder && !Pair ? store_threads : 0;

    if (threadIdx.x == panel_thread) {
      for (int s = 0; s < stages; ++s) {
        mbar_init(&pipe.full[s], 1);
        mbar_init(&pipe.empty[s], 1);
      }

      for (int slot = 0; slot < slots; ++slot) {
        mbar_init(&pipe.ready[slot], 1);
        if constexpr (!CutlassOrder && !cluster_k) mbar_init(&pipe.drained[slot], ctas * store_threads / warp);
      }
      mbar_init_fence();
      tma_prefetch_map(&maps.weight);
      tma_prefetch_map(&maps.activation);
      if constexpr (has_tail_mma) tma_prefetch_map(&maps.tail_activation);
      tma_prefetch_map(&maps.weight_scales);
      tma_prefetch_map(&maps.activation_scales);

      // Each live slot counts its resident weights and the activation transfers issued after the PDL wait.
#pragma unroll 1
      for (int panel = 0; panel < weight_panels; ++panel) {
        const uint32_t dst = smem_u32(storage) + panel * stage_bytes(tile_tokens, activation_atoms);
        auto* bar = &pipe.full[panel];
        mbar_expect_tx(bar, stage_bytes(p.m, activation_atoms));
        tma_load_3d(dst, &maps.weight, panel * row_bytes, blockIdx.x * rows, 0, bar, l2_evict_first());
        tma_load_3d(dst + (rows + tile_tokens) * row_bytes, &maps.weight_scales, 0, panel * steps, blockIdx.x, bar,
                    l2_evict_first());
      }
    }

    // Publish both CTAs' shared state while the predecessor still owns its tensor memory.
    if constexpr (Pair) cluster_arrive();
    const bool rows_on_x = CutlassOrder && has_wide_tile && p.row_splits > max_grid_y;
    if constexpr (CutlassOrder && Pair) {
      // Only the first row tile fetches the column's loaded weights during the predecessor wait.
      const bool first_row_tile = rows_on_x ? blockIdx.x < ctas : blockIdx.y == 0;
      const int panel = threadIdx.x / warp;
      if (p.weights_ready && first_row_tile && panel < live_stages && threadIdx.x % warp == 0) {
        const int column = rows_on_x ? int(blockIdx.y) * ctas + rank : int(blockIdx.x);
        prefetch_panel(&maps.weight, panel * row_bytes, column * rows, 0);
        prefetch_panel(&maps.weight_scales, 0, panel * steps, column);
      }
    }
    if (CutlassOrder || p.use_pdl) pdl_wait();
    if constexpr (Pair) cluster_wait();

    // The operand warp stages activations while warp zero reserves tensor memory.
    if (threadIdx.x < warp) {
      tc_alloc<Pair>(&pipe.allocation, columns);
    } else if (CutlassOrder && threadIdx.x == store_threads) {
#pragma unroll 1
      for (int panel = 0; panel < weight_panels; ++panel) {
        const uint32_t dst = smem_u32(storage) + panel * stage_bytes(tile_tokens, activation_atoms);
        auto* bar = &pipe.full[panel];
        tma_load_3d(dst + rows * row_bytes, &maps.activation, panel * row_bytes, 0, 0, bar, l2_evict_last());
        tma_load_3d(dst + (rows + tile_tokens) * row_bytes + steps * scale_bytes, &maps.activation_scales,
                    0, panel * steps, 0, bar, l2_evict_last());
      }
    }

    // Single-CTA MMAs first access a peer at the split reduction.
    sync<Pair>();
    const uint32_t tmem = pipe.allocation;

    int ring = 0;
    int iteration = 0;
    const int row_splits = CutlassOrder ? 1 : p.row_splits;

    for (int job = blockIdx.x / ctas; job < p.jobs; job += grid, ++iteration) {
      const int tile = job % row_splits;
      const int split = tile % grid_splits;
      const int k_begin = split_boundary(p, split);
      const int k_end = has_register_sums ? p.k_stages : split_boundary(p, split + split_count);
      const int row_tile = CutlassOrder && (TileMode == tokens || has_wide_tile)
                               ? (rows_on_x ? job : int(blockIdx.y)) : tile / grid_splits;
      const int col_tile = rows_on_x ? int(blockIdx.y) : job / row_splits;
      const int row0 = row_tile * tile_tokens;
      // A short ordered CTA owns every active row and its launch tile already has the MMA width.
      const int active_tokens = CutlassOrder && !Pair ? p.m : min(tile_tokens, p.m - row0);
      const int output_tokens = TileMode == wide_tokens || (CutlassOrder && !Pair)
                                    ? tile_tokens : mma_width(active_tokens, ctas);
      const Work work{col_tile * ctas + rank, row0, output_tokens, split, split_count, k_begin,
                      k_end - k_begin};
      const int slot = iteration % slots;
      const int phase = (iteration / slots) & 1;
      const uint32_t acc = tmem + slot * (overlaps_tiles ? tile_stride : tile_tokens);

      const int issuer = int(threadIdx.x / warp) - store_threads / warp;
      if (issuer >= 0 && issuer < issuers && elect_one()) {
        const bool is_scale_issuer = streams_scales && issuer != 0;
        // Ordered row tiles reuse their column's weights until the last tile in the grid.
        const bool retains_weights = CutlassOrder && (TileMode == tokens || has_wide_tile)
                                         ? row_tile + 1 < p.row_splits
                                         : overlaps_tiles && p.jobs >= retention_waves * grid;
        load(maps, work, pipe, smem_u32(storage), rank, tile_tokens, active_tokens, ring, retains_weights,
             is_scale_issuer, weight_panels);
      } else if (issuer == issuers && rank == 0 && elect_one()) {
        if constexpr (has_register_sums) {
          compute_parts(p, work, pipe, smem_u32(storage), acc, tmem + scale_base, iteration, ring);
        } else {
          if constexpr (overlaps_tiles) {
            if (iteration) mbar_wait(&pipe.drained[slot ^ 1], ((iteration - 1) / accumulators) & 1);
          } else if (iteration >= slots) {
            mbar_wait(&pipe.drained[slot], phase ^ 1);
          }
          compute(p, work, pipe, smem_u32(storage), acc, tmem + scale_base, tile_tokens, ring);
          commit(&pipe.ready[slot]);
        }
      } else if (threadIdx.x < store_threads) {
        auto* scratch = storage + live_stages * stage_bytes(tile_tokens / ctas, activation_atoms);
        const bool releases_grid = CutlassOrder || (p.use_pdl && p.jobs - job <= grid);
        if constexpr (has_register_sums) {
          store_split_sums(p, maps, work, pipe, acc, iteration, scratch, releases_grid);
        } else {
          mbar_wait(&pipe.ready[slot], phase);
          if (releases_grid) pdl_launch_next();
          tc_fence_after();
          if constexpr (cluster_k) {
            const int token_rows = min(tile_tokens, p.m - work.row0);
            publish_partial(acc, reinterpret_cast<float*>(storage), token_rows, store_threads / rows);
          } else {
            const int reuse_distance = overlaps_tiles ? 1 : slots;
            auto* drained = !CutlassOrder && p.jobs - job > reuse_distance * grid ? &pipe.drained[slot] : nullptr;
            store(maps, p, work, acc, tile_tokens, scratch, drained, slot);
          }
        }
      }

      if constexpr (cluster_k) {
        sync();
        static_assert(max_splits == 3);
        if (p.splits == max_splits)
          reduce_cluster<max_splits>(p, work, smem_u32(storage), split);
        else
          reduce_cluster<2>(p, work, smem_u32(storage), split);
        break;
      }

      // Each ordered cluster owns one output tile for its entire lifetime.
      if constexpr (CutlassOrder) break;

      // A short tile revisits just its live slots in the opposite barrier phase.
      ring += max(stages, p.k_stages);
      if (ring >= 3 * stages) ring = stages + (ring - stages) % (2 * stages);
    }

    if constexpr (Pair && !CutlassOrder) {
      if (p.has_output_map && threadIdx.x < store_threads && threadIdx.x % store_columns(has_warp_stores) == 0)
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    sync();
    if (threadIdx.x < warp) tc_dealloc<Pair>(tmem, columns);
  }

 private:
  static __device__ void prefetch_panel(const CUtensorMap* map, int x, int y, int z) {
    asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global [%0, {%1, %2, %3}];"
                 :: "l"(map), "r"(x), "r"(y), "r"(z) : "memory");
  }

  static __device__ void load(const Nvfp4Tile& maps, const Work& work, Pipeline& pipe, uint32_t base,
                              int rank, int tile_tokens, int active_tokens, int ring, bool retains_weights,
                              bool is_scale_issuer, int weight_panels) {
    const int token_rows = tile_tokens / ctas;
    const int operands = (rows + token_rows) * row_bytes;

    // A resident CTA loads the activation scales with its first weight tile.
    const bool needs_scales = !keeps_activation_scales || ring == 0;
    const int active_rows = Pair ? work.output_tokens / ctas : active_tokens;
    const int tx_bytes = ctas * stage_bytes(active_rows, needs_scales ? activation_atoms : 0);
    const int first_rows = has_tail_mma ? wide_tokens / ctas : work.output_tokens / ctas;
    const auto* activation_map =
        has_tail_map && work.output_tokens < tile_tokens ? &maps.tail_activation : &maps.activation;
    const uint64_t weight_policy = retains_weights ? l2_evict_last() : l2_evict_first();

#pragma unroll 1
    for (int i = weight_panels; i < work.k_count; ++i) {
      const int pos = ring + i;
      const int s = pos % stages;
      if (pos >= stages) mbar_wait(&pipe.empty[s], (pos / stages - 1) & 1);
      const uint32_t dst = base + s * stage_bytes(tile_tokens / ctas, activation_atoms);
      const uint32_t w_sf = dst + operands;
      const int k = work.k_begin + i;
      auto* bar = &pipe.full[s];
      if (!is_scale_issuer) {
        if (rank == 0) mbar_expect_tx(bar, tx_bytes);
        tma_load_3d<Pair>(dst, &maps.weight, k * row_bytes, work.col_tile * rows, 0, bar, weight_policy);
        tma_load_3d<Pair>(dst + rows * row_bytes, activation_map, k * row_bytes, work.row0 + rank * first_rows,
                          0, bar, l2_evict_last());
        if constexpr (has_tail_mma) {
          const int tail_rows = (work.output_tokens - wide_tokens) / ctas;
          tma_load_3d<Pair>(dst + (rows + first_rows) * row_bytes, &maps.tail_activation, k * row_bytes,
                            work.row0 + wide_tokens + rank * tail_rows, 0, bar, l2_evict_last());
        }
      }
      if (!streams_scales || is_scale_issuer) {
        tma_load_3d<Pair>(w_sf, &maps.weight_scales, 0, k * steps, work.col_tile, bar, weight_policy);
        if (needs_scales)
          tma_load_3d<Pair>(w_sf + steps * scale_bytes, &maps.activation_scales, 0, k * steps, work.row0 / tokens,
                            bar, l2_evict_last());
      }
    }
  }

  static __device__ void compute_parts(const Nvfp4Problem& p, const Work& work, Pipeline& pipe, uint32_t base,
                                       uint32_t acc, uint32_t scales, int iteration, int ring) {
    for (int part = 0; part < p.splits; ++part) {
      const int slot = ((iteration & 1) * p.splits + part) & 1;
      if (iteration || part) mbar_wait(&pipe.drained[0], slot ^ 1);
      const int begin = split_boundary(p, part), end = split_boundary(p, part + 1);
      const Work slice{work.col_tile, work.row0, work.output_tokens, part, 1, begin, end - begin};
      compute(p, slice, pipe, base, acc + slot * tile_stride, scales, wide_tokens, ring + begin);
      commit(&pipe.ready[0]);
    }
  }

  static __device__ void compute(const Nvfp4Problem& p, const Work& work, Pipeline& pipe, uint32_t base,
                                 uint32_t tmem, uint32_t scales, int tile_tokens, int ring) {
    const int operands = (rows + tile_tokens / ctas) * row_bytes;

    // E2M1 inputs, UE4M3 block scales, N in eights and M in sixteens.
    const int mma_tokens = has_tail_mma ? wide_tokens : work.output_tokens;
    const uint32_t format = (1u << 7) | (1u << 10) | ((rows * ctas / 16) << 24);
    const uint32_t idesc = format | ((mma_tokens / mma_n) << 17);
    const int mma_atoms =
        (has_partial_tile || clips_split) && mma_tokens <= tokens ? 1 : min(activation_atoms, wide_atoms);

    int k = work.k_begin;

    for (int part = 0; part < work.split_count; ++part) {
      const int begin = k, end = split_boundary(p, work.first_split + part + 1);
      const uint32_t acc = tmem + part * tile_tokens;

#pragma unroll 1
      for (; k < end; ++k) {
        const int pos = ring + k - work.k_begin;
        const int s = pos % stages;
        mbar_wait(&pipe.full[s], (pos / stages) & 1);
        tc_fence_after();
        const uint32_t dst = base + s * stage_bytes(tile_tokens / ctas, activation_atoms);
        const uint32_t w_sf = dst + operands;
        const uint64_t a = sw128_desc(dst, 0), b = a + rows * row_bytes / 16;
        // The scale atoms use consecutive unswizzled 8 x 16-byte core matrices.
        const uint64_t sf = (1ULL << 46) | (8ULL << 32) | ((w_sf >> 4) & 0x3fff);
        const uint32_t sa = scales + (has_stage_scales ? s : 0) * scale_atoms * steps * scale_columns;
        const uint32_t sb = sa + (keeps_activation_scales ? 1 + k : 1) * steps * scale_columns;

        copy_atoms(sa, sf, 1);
        mma_panel(acc, a, b, idesc, sa, sb, mma_atoms, k != begin, sf + steps * scale_stride,
                  !keeps_activation_scales || ring == 0);

        if constexpr (has_tail_mma) {
          // Both MMAs use the weight scales. The tail replaces the first MMA's activation scales in issue order.
          constexpr int tail_atoms = activation_atoms - wide_atoms;
          const uint32_t tail_desc = format | (((work.output_tokens - wide_tokens) / mma_n) << 17);
          const uint64_t tail_scales = sf + (1 + wide_atoms) * steps * scale_stride;
          mma_panel(acc + wide_tokens, a, b + wide_tokens / ctas * row_bytes / 16, tail_desc, sa, sb,
                    tail_atoms, k != begin, tail_scales, true);
        }
        // The final use of an ordered operand slot is covered by the accumulator-ready commit.
        if (!CutlassOrder || k + stages < end) commit(&pipe.empty[s]);
      }
    }
  }

  static __device__ void commit(uint64_t* bar) {
    if constexpr (TileMode == wide_cluster_tile) {
      // The pair leader signals its two CTAs within the split cluster.
      uint32_t rank;
      asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
      constexpr uint16_t pair_mask = (1u << ctas) - 1;
      const uint16_t mask = pair_mask << rank;
      asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                   :: "r"(smem_u32(bar)), "h"(mask) : "memory");
    } else {
      tc_commit<Pair>(bar);
    }
  }

  static __device__ void mma_panel(uint32_t acc, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sa, uint32_t sb,
                                   int mma_atoms, bool has_sum, uint64_t activation_scales, bool needs_scales) {
    if (!streams_scales && needs_scales) copy_atoms(sb, activation_scales, mma_atoms);

#if defined(__CUDA_ARCH_FEAT_SM103_ALL)
    constexpr bool uses_k96 = !CutlassOrder;
#else
    constexpr bool uses_k96 = false;
#endif
    if constexpr (uses_k96) {
      constexpr uint32_t k96 = 1u << 31;  // Instruction descriptor bit selecting 96 K values.
      constexpr uint32_t half_atom = (2u << 29) | (2u << 4);  // The third scale byte of each operand.
      constexpr uint64_t absolute_lbo = 1ull << 52, address_mask = 0x3fff;
      constexpr int chunk = 96 / packed_values / 16;  // Descriptor units per K96 instruction.
      const uint64_t a96 = a | absolute_lbo | ((a & address_mask) << 16);
      const uint64_t b96 = b | absolute_lbo | ((b & address_mask) << 16);

      // The longest tile refills the activation scale window in MMA issue order.
      // Two K96 instructions and one K64 consume a swizzled panel without crossing a stage or split boundary.
      if constexpr (streams_scales) copy_atoms<window_steps>(sb, activation_scales, mma_atoms);
      mma(acc, a96, b96, idesc | k96, sa, sb, has_sum);
      if constexpr (streams_scales) copy_atoms<window_steps>(sb, activation_scales + scale_stride, mma_atoms);
      mma(acc, a96 + chunk, b96 + chunk, idesc | k96 | half_atom, sa + scale_columns,
          sb + (streams_scales ? 0 : mma_atoms * scale_columns), 1);
      if constexpr (streams_scales)
        copy_atoms<1>(sb, activation_scales + (steps - 1) * scale_stride, mma_atoms);
      mma(acc, a + 2 * chunk, b + 2 * chunk, idesc, sa + (steps - 1) * scale_columns,
          sb + (streams_scales ? 0 : (steps - 1) * mma_atoms * scale_columns), 1);
    } else {
      // CUTLASS accumulates the panels in increasing K64 order into one tensor-memory accumulator.
#pragma unroll
      for (int q = 0; q < steps; ++q) {
        const int offset = q * (mma_k / packed_values / 16);
        if constexpr (streams_scales) copy_atoms<1>(sb, activation_scales + q * scale_stride, mma_atoms);
        mma(acc, a + offset, b + offset, idesc, sa + q * scale_columns,
            sb + (streams_scales ? 0 : q * mma_atoms * scale_columns), has_sum || q != 0);
      }
    }
  }

  static __device__ void store_split_sums(const Nvfp4Problem& p, const Nvfp4Tile& maps, const Work& work,
                                         Pipeline& pipe, uint32_t acc, int iteration, unsigned char* scratch,
                                         bool releases_grid) {
    constexpr int strips = wide_tokens / (store_groups * token_group);
    const int lane = threadIdx.x % rows, group = threadIdx.x / rows;
    const int col = work.col_tile * rows + lane;
    auto* output = static_cast<Product*>(p.products);
    const float scale = *p.alpha;
    const uint32_t lane_base = acc + ((lane / warp * warp) << 16);

    // The first strip shares space with its eventual TMA store. The other strips stay in their owners' registers.
    float sums[strips - 1][token_group];
    auto* first_strip = reinterpret_cast<float*>(scratch) + group * rows * token_group;
    if (p.has_output_map) {
      if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      asm volatile("bar.sync %0, %1;" :: "r"(1 + group), "n"(rows) : "memory");
    }

    for (int part = 0; part < p.splits; ++part) {
      const int slot = ((iteration & 1) * p.splits + part) & 1;
      mbar_wait(&pipe.ready[0], slot);
      if (releases_grid && part + 1 == p.splits) pdl_launch_next();
      tc_fence_after();

      // Drain the shared edge first so the following partition can start its MMA.
      auto add_strip = [&](int g, bool is_shared_edge) {
        const int token = (group + g * store_groups) * token_group;
        if (token < work.output_tokens) {
          uint32_t values[token_group];
          tc_ld_x16(lane_base + slot * tile_stride + token, values);
          tc_wait_ld();
          if (is_shared_edge) release_slot(&pipe.drained[0]);
#pragma unroll
          for (int j = 0; j < token_group; ++j) {
            const float value = __uint_as_float(values[j]);
            if (g == 0) first_strip[j * rows + lane] = part == 0 ? value : first_strip[j * rows + lane] + value;
            else sums[g - 1][j] = part == 0 ? value : sums[g - 1][j] + value;
          }
        } else if (is_shared_edge) {
          release_slot(&pipe.drained[0]);
        }
      };

      if (slot == 0) add_strip(strips - 1, true);
#pragma unroll
      for (int g = 0; g < strips - 1; ++g) add_strip(g, slot != 0 && g == 0);
      if (slot != 0) add_strip(strips - 1, false);
    }

#pragma unroll
    for (int g = 0; g < strips; ++g) {
      const int token = (group + g * store_groups) * token_group;
      if (token >= work.output_tokens) break;
      if (p.has_output_map) {
        uint32_t values[token_group];
#pragma unroll
        for (int j = 0; j < token_group; ++j)
          values[j] = __float_as_uint(g == 0 ? first_strip[j * rows + lane] : sums[g - 1][j]);
        auto* strip = reinterpret_cast<Product*>(first_strip);
        store_strip(maps.output, strip, values, scale, work, token, group, lane);
      } else {
#pragma unroll
        for (int j = 0; j < token_group; ++j) {
          const int row = work.row0 + token + j;
          const float sum = g == 0 ? first_strip[j * rows + lane] : sums[g - 1][j];
          if (row < p.m && col < p.n) output[int64_t(row) * p.n + col] = scaled_product(sum, scale);
        }
      }
    }
  }

  static __device__ void publish_partial(uint32_t acc, float* partials, int token_rows, int groups) {
    // The cluster runs one output tile and reuses its retired operand ring for the ordered partials.
    const int lane = threadIdx.x % rows;
    const uint32_t address = acc + ((lane / warp * warp) << 16);

    for (int token = threadIdx.x / rows * token_group; token < token_rows; token += groups * token_group) {
      uint32_t values[token_group];
      tc_ld_x16(address + token, values);
      tc_wait_ld();
#pragma unroll
      for (int j = 0; j < token_group; ++j) partials[(token + j) * rows + lane] = __uint_as_float(values[j]);
    }
  }

  static __device__ void store(const Nvfp4Tile& maps, const Nvfp4Problem& p, const Work& work, uint32_t tmem,
                               int tile_tokens, unsigned char* scratch, uint64_t* drained, int slot) {
    const int lane = threadIdx.x % rows;
    const int col = work.col_tile * rows + lane;
    const uint32_t lane_base = tmem + ((lane / warp * warp) << 16);
    const float scale = *p.alpha;

    auto* output = static_cast<Product*>(p.products);
    const int64_t offset = int64_t(work.row0) * p.n + col;

    const int group = threadIdx.x / rows;

    // Visit the shared columns first and signal immediately from groups whose overlap is empty.
    const bool tail_first = overlaps_tiles && slot == 0 && work.output_tokens > tile_stride;
    const int first = group * store_width;
    const bool owns_overlap = (slot != 0 || tail_first) && first + (tail_first ? tile_stride : 0) < work.output_tokens;
    const bool skips_drain = overlaps_tiles ? !owns_overlap : first >= work.output_tokens;
    if (drained && skips_drain) release_slot(drained);

    const int strip_end = tail_first ? wide_tokens : work.output_tokens;

    for (int token = first; token < strip_end; token += store_groups * store_width) {
      const int t = tail_first ? (token + tile_stride) % wide_tokens : token;
      if (has_partial_tile && t >= work.output_tokens) continue;
      uint32_t values[store_width];
      read_strip(lane_base + t, values, t + mma_n == work.output_tokens);
      tc_wait_ld();

      if constexpr (TileMode == tokens) {
        for (int part = 1; part < work.split_count; ++part) {
          uint32_t partial[store_width];
          read_strip(lane_base + part * tile_tokens + t, partial);
          tc_wait_ld();
#pragma unroll
          for (int j = 0; j < store_width; ++j)
            values[j] = __float_as_uint(__uint_as_float(values[j]) + __uint_as_float(partial[j]));
        }
      }

      // A wide tile drains its shared columns first so the next MMA can start during the remaining stores.
      const bool can_reuse = overlaps_tiles ? owns_overlap && token < shared_columns
                                            : token + store_groups * store_width >= work.output_tokens;
      if (drained && can_reuse) release_slot(drained);
      if constexpr (Pair && !CutlassOrder) {
        if (p.has_output_map) {
          auto* strip = reinterpret_cast<Product*>(scratch) + group * store_width * rows;
          store_strip(maps.output, strip, values, scale, work, t, group, lane);
          continue;
        }
      }
      // Ordered row tiles share one strip base and visit live tail rows in order.
      constexpr bool has_full_rows = CutlassOrder && TileMode == wide_tokens;
      constexpr bool has_bounded_strip = CutlassOrder && (TileMode == tokens || has_partial_tile);
      constexpr bool shares_strip_base = has_full_rows || has_bounded_strip;
      const int64_t strip_offset = shares_strip_base ? offset + int64_t(t) * p.n : offset;
      if (has_bounded_strip && col >= p.n) continue;
#pragma unroll
      for (int j = 0; j < store_width; ++j) {
        const int row = work.row0 + t + j;
        if (has_bounded_strip && row >= p.m) break;
        if (has_bounded_strip || ((has_full_rows || row < p.m) && col < p.n)) {
          const int strip_row = shares_strip_base ? j : t + j;
          output[strip_offset + int64_t(strip_row) * p.n] = scaled_product(__uint_as_float(values[j]), scale);
        }
      }
    }
  }

  static __device__ void store_strip(const CUtensorMap& map, Product* strip, const uint32_t (&values)[store_width],
                                     float scale, const Work& work, int token, int group, int lane) {
    constexpr int columns = store_columns(has_warp_stores);
    const int lane_col = lane % columns;
    const int first_col = lane - lane_col;
    strip += first_col * store_width;

    // Keep each TMA source intact until its issuing warp has finished reading it.
    if (lane_col == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    sync_store_group(group);

#pragma unroll
    for (int j = 0; j < store_width; ++j)
      strip[j * columns + lane_col] = scaled_product(__uint_as_float(values[j]), scale);
    fence_async_smem();
    sync_store_group(group);

    if (lane_col == 0) {
      tma_store_3d(&map, smem_u32(strip), work.col_tile * rows + first_col, work.row0 + token, 0);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  }

  template <int Splits>
  static __device__ void reduce_cluster(const Nvfp4Problem& p, const Work& work, uint32_t base, int split) {
    auto* output = static_cast<Product*>(p.products);
    const float scale = *p.alpha;
    const int count = min(p.tile_tokens, p.m - work.row0) * rows / partial_width;

    uint32_t peers[Splits];
#pragma unroll
    for (int part = 0; part < Splits; ++part) {
      const int rank = part * ctas + blockIdx.x % ctas;
      asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peers[part]) : "r"(base), "r"(rank));
    }

    for (int i = split * blockDim.x + threadIdx.x; i < count; i += Splits * blockDim.x) {
      const int col = work.col_tile * rows + i * partial_width % rows;
      if (col >= p.n) continue;
      float partials[Splits][partial_width];
#pragma unroll
      for (int part = 0; part < Splits; ++part) {
        const uint32_t address = peers[part] + i * uint32_t(sizeof(float4));
        auto& value = partials[part];
        asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(value[0]), "=f"(value[1]), "=f"(value[2]), "=f"(value[3]) : "r"(address) : "memory");
      }

      float sum[partial_width];
#pragma unroll
      for (int j = 0; j < partial_width; ++j) {
        sum[j] = partials[0][j] + partials[1][j];
        if constexpr (Splits == max_splits) sum[j] += partials[2][j];
      }

      const int64_t offset = int64_t(work.row0 + i * partial_width / rows) * p.n + col;
#pragma unroll
      for (int j = 0; j < partial_width; ++j)
        if (col + j < p.n) output[offset + j] = scaled_product(sum[j], scale);
    }
  }

  static __device__ Product scaled_product(float sum, float scale) {
    // Preserve subnormal global scales and products under the extension's fast-math flags.
    float product;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(sum), "f"(scale));
    return static_cast<Product>(product);
  }

  static __device__ void sync_store_group(int group) {
    if constexpr (has_warp_stores)
      __syncwarp();
    else
      asm volatile("bar.sync %0, %1;" :: "r"(1 + group), "n"(rows) : "memory");
  }

  static __device__ void read_strip(uint32_t address, uint32_t (&values)[store_width], bool has_half_strip = false) {
    if constexpr (CutlassOrder && !Pair) {
      static_assert(store_width == 2 * mma_n && mma_n == 8);
      if (has_half_strip) {
        // Only the first eight registers reach live output rows in the final half strip.
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3]),
                       "=r"(values[4]), "=r"(values[5]), "=r"(values[6]), "=r"(values[7])
                     : "r"(address) : "memory");
        return;
      }
    }

    if constexpr (has_warp_stores) tc_ld_x32(address, values);
    else tc_ld_x16(address, values);
  }

  static __device__ void release_slot(uint64_t* bar) {
    tc_fence_before();
    __syncwarp();
    if (threadIdx.x % warp == 0) {
      if constexpr (Pair)
        asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(smem_u32(bar) & kLeaderBarrierMask)
                     : "memory");
      else
        mbar_arrive(bar);
    }
  }

  static __device__ int split_boundary(const Nvfp4Problem& p, int split) {
    if constexpr (CutlassOrder) return split * p.k_stages;
    return split * p.k_stages / p.splits;
  }

  template <bool Cluster = Pair || cluster_k>
  static __device__ void sync() {
    tc_fence_before();
    if constexpr (Cluster) {
      cluster_arrive();
      cluster_wait();
    } else {
      __syncthreads();
    }
    tc_fence_after();
  }

  static __device__ void cluster_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }

  static __device__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }

  template <int Count = steps>
  static __device__ void copy_atoms(uint32_t bank, uint64_t source, int atoms) {
    // Tensor memory interleaves the active row atoms at each K step.
#pragma unroll
    for (int q = 0; q < Count; ++q) {
#pragma unroll
      for (int atom = 0; atom < atoms; ++atom)
        copy_scale(bank + (q * atoms + atom) * scale_columns, source + (atom * steps + q) * scale_stride);
    }
  }

  static __device__ void copy_scale(uint32_t column, uint64_t desc) {
    if constexpr (Pair)
      asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(column), "l"(desc) : "memory");
    else
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(column), "l"(desc) : "memory");
  }

  static __device__ void mma(uint32_t acc, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sa, uint32_t sb,
                             uint32_t has_sum) {
    if constexpr (Pair)
      asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0; "
                   "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p; }"
                   :: "r"(acc), "l"(a), "l"(b), "r"(idesc), "r"(sa), "r"(sb), "r"(has_sum) : "memory");
    else
      asm volatile("{ .reg .pred p; setp.ne.u32 p, %6, 0; "
                   "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p; }"
                   :: "r"(acc), "l"(a), "l"(b), "r"(idesc), "r"(sa), "r"(sb), "r"(has_sum) : "memory");
  }
};

template <int TileMode, typename Product, bool CutlassOrder = false>
__global__ __launch_bounds__((Nvfp4Stream<TileMode, Product, CutlassOrder>::launch_threads))
void nvfp4_stream(const __grid_constant__ Nvfp4Tile maps, Nvfp4Problem p) {
  Nvfp4Stream<TileMode, Product, CutlassOrder>::run(maps, p);
}

class Nvfp4Gemm : private Nvfp4Tile {
  static constexpr int64_t max_index = std::numeric_limits<int>::max();

 public:
  static at::Tensor run(const at::Tensor& x, const at::Tensor& w, const at::Tensor& xs, const at::Tensor& ws,
                        const at::Tensor& alpha) {
    validate(x, w, xs, ws, alpha);
    auto result = at::empty({x.size(0), w.size(0)}, x.options().dtype(at::kFloat));
    launch<false>(x, w, xs, ws, alpha, result, true);
    return result;
  }

  static at::Tensor cutlass(const at::Tensor& x, const at::Tensor& w, const at::Tensor& xs, const at::Tensor& ws,
                           const at::Tensor& alpha, bool weights_ready) {
    validate(x, w, xs, ws, alpha);
    auto result = at::empty({x.size(0), w.size(0)}, x.options().dtype(at::kBFloat16));
    launch<true>(x, w, xs, ws, alpha, result, true, weights_ready);
    return result;
  }

  static void out(const at::Tensor& x, const at::Tensor& w, const at::Tensor& xs, const at::Tensor& ws,
                  const at::Tensor& alpha, const at::Tensor& result, bool use_pdl) {
    validate(x, w, xs, ws, alpha);
    TORCH_CHECK(result.device() == x.device() && result.is_contiguous() && result.dim() == 2 &&
                result.size(0) == x.size(0) && result.size(1) == w.size(0) &&
                (result.scalar_type() == at::kFloat || result.scalar_type() == at::kBFloat16),
                "expected a contiguous [M,N] FP32 or BF16 output on the input device");

    for (const auto* input : {&x, &w, &xs, &ws, &alpha}) at::assert_no_overlap(result, *input);
    launch<false>(x, w, xs, ws, alpha, result, use_pdl);
  }

 private:
  static void validate(const at::Tensor& x, const at::Tensor& w, const at::Tensor& xs, const at::Tensor& ws,
                       const at::Tensor& alpha) {
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "expected packed [M,K/2] and [N,K/2]");
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kByte && w.scalar_type() == at::kByte, "expected CUDA bytes");

    for (const auto* arg : {&x, &w, &xs, &ws, &alpha}) {
      TORCH_CHECK(arg->device() == x.device() && arg->is_contiguous(), "expected contiguous tensors on one device");
    }

    TORCH_CHECK(alpha.numel() == 1 && alpha.scalar_type() == at::kFloat, "alpha must be one FP32 dequantization scale");
    const int64_t m = x.size(0), n = w.size(0), bytes = x.size(1);
    TORCH_CHECK(m > 0 && m <= max_index - tokens && n > 0 && n <= max_index - 2 * rows &&
                bytes > 0 && bytes <= max_index - row_bytes && bytes % (mma_k / packed_values) == 0,
                "expected nonempty matrices with K divisible by ", mma_k);
    const int64_t atoms = bytes / (mma_k / packed_values);
    check_scales(xs, m, atoms);
    check_scales(ws, n, atoms);
  }

  template <bool CutlassOrder>
  static void launch(const at::Tensor& x, const at::Tensor& w, const at::Tensor& xs, const at::Tensor& ws,
                     const at::Tensor& alpha, const at::Tensor& result, bool use_pdl, bool weights_ready = false) {
    const int64_t m = x.size(0), n = w.size(0), bytes = x.size(1);
    const int64_t atoms = bytes / (mma_k / packed_values);
    const c10::cuda::CUDAGuard guard(x.device());
    const auto* device = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(device->major == 10, "NVFP4 tensor cores require a datacenter Blackwell GPU");
    const int sms = device->multiProcessorCount;
    const int k_stages = div_up(bytes, row_bytes);

    // Keep the K partition independent of batch size for bitwise row invariance.
    const int splits = CutlassOrder ? 1 : std::min({max_splits, k_stages, std::max(1, sms / div_up(n, rows))});
    const bool uses_pair = m > tokens || (m == tokens && splits == 1);
    const int ctas = uses_pair ? 2 : 1;
    const int column_tiles = div_up(n, ctas * rows);
    const int clusters = sms / ctas;

    // All ordered split sums fit in one narrow pair when the row tiles fill a single cluster wave.
    const int64_t narrow_tiles = int64_t(div_up(m, tokens)) * column_tiles;
    const int64_t wide_tiles = int64_t(div_up(m, wide_tokens)) * column_tiles;
    const bool has_split_wave = splits > 1 && narrow_tiles <= clusters && wide_tiles * min_wave_divisor >= clusters;
    // Split an underfilled ordered grid along rows when narrow pairs can occupy at least half a cluster wave.
    const bool has_narrow_wave = CutlassOrder && m > tokens && wide_tiles < clusters &&
                                 narrow_tiles * min_wave_divisor >= clusters;

    // A full paired MMA and a tail consume one weight panel while both accumulators fit in tensor memory.
    const bool uses_tall_tile = m > wide_tokens && m <= streamed_tokens && splits == 1 && !has_narrow_wave;
    const int panel_granularity = CutlassOrder && !uses_pair ? mma_n : token_group;
    int tile_tokens = div_up(std::min<int64_t>(m, tokens), panel_granularity) * panel_granularity;
    if (m > tokens && !has_split_wave && !has_narrow_wave) tile_tokens = wide_tokens;
    if (uses_tall_tile) {
      tile_tokens = m <= tall_tokens ? tall_tokens : extended_tokens;
      if (m > extended_tokens) tile_tokens = streamed_tokens;
    }
    const int64_t tiles = int64_t(div_up(m, tile_tokens)) * column_tiles;

    // Underfilled tiles distribute the ordered K partitions across the CTAs of a cluster.
    const bool uses_cluster_split =
        splits > 1 && (!uses_pair || (tile_tokens == wide_tokens && tiles * min_wave_divisor < clusters));
    const bool uses_register_sums = tile_tokens == wide_tokens && splits > 1 && !uses_cluster_split;
    const int grid_splits = uses_cluster_split ? splits : 1;
    const int64_t jobs = tiles * grid_splits;
    // An ordered grid assigns every tile its own cluster and advances by the full grid at loop exit.
    const int64_t next_job = jobs + (CutlassOrder ? jobs : sms);
    TORCH_CHECK(next_job < max_index, "GEMM grid exceeds CUDA indexing limits");
    const bool has_store_strip = uses_pair && !uses_cluster_split;
    // An ordered tile writes adjacent output columns directly from its accumulator registers.
    const bool uses_shared_strip = has_store_strip && !CutlassOrder;
    const bool has_output_map = uses_shared_strip && result.scalar_type() == at::kFloat &&
                                n * result.element_size() % map_alignment == 0 &&
                                reinterpret_cast<uintptr_t>(result.data_ptr()) % map_alignment == 0;
    const Nvfp4Problem p{result.data_ptr(), alpha.data_ptr<float>(), int(m), int(n), k_stages, tile_tokens,
                         div_up(m, tile_tokens) * grid_splits, int(jobs), splits, use_pdl, has_output_map, weights_ready};

    const int token_rows = tile_tokens / ctas;
    const int activation_atoms = div_up(tile_tokens, tokens);
    const int activation_rows = uses_pair ? (uses_tall_tile ? wide_tokens / ctas : token_rows) : int(m);
    Nvfp4Tile maps{operand_map(w, rows, CU_TENSOR_MAP_L2_PROMOTION_L2_256B), operand_map(x, activation_rows),
                   scale_map(ws, n, atoms, 1), scale_map(xs, m, atoms, activation_atoms), {}, {}};
    const bool has_warp_stores = has_store_strip && !uses_register_sums && result.scalar_type() == at::kBFloat16;
    const int tail_tokens = uses_tall_tile ? int(m) - wide_tokens : int(m % tile_tokens);
    if (uses_pair && tail_tokens) {
      const int tail_width = mma_width(tail_tokens, ctas);
      if (uses_tall_tile || tail_width < tile_tokens) maps.tail_activation = operand_map(x, tail_width / ctas);
    }
    if (has_output_map) maps.output = output_map(result, p, has_warp_stores);

    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    attributes[1].id = cudaLaunchAttributeClusterDimension;
    attributes[1].val.clusterDim = {unsigned(grid_splits * ctas), 1, 1};
    cudaLaunchConfig_t config{};
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = attributes + (use_pdl ? 0 : 1);
    config.numAttrs = use_pdl ? 2 : 1;
    if constexpr (CutlassOrder) {
      // The tile-count bound ensures the columns fit on Y whenever the rows exceed its limit.
      config.gridDim = p.row_splits > max_grid_y ? dim3(ctas * p.row_splits, column_tiles)
                                                 : dim3(ctas * column_tiles, p.row_splits);
    } else {
      config.gridDim = dim3(ctas * (uses_cluster_split ? p.jobs : std::min(p.jobs, clusters)));
    }
    const int groups = uses_cluster_split ? std::min(pair_store_groups, tile_tokens / token_group)
                                          : (uses_pair ? paired_store_groups(has_warp_stores) : 1);
    int tile_mode = uses_pair ? tile_tokens : 0;
    int max_token_rows = uses_pair ? token_rows : tokens;
    // A single wave can stage a deeper ring without displacing another CTA of this projection.
    if (CutlassOrder && !uses_pair && column_tiles <= sms) {
      constexpr int compact_bytes = compact_wave_stages * stage_bytes(compact_wave_rows, 1);
      tile_mode = single_wave_stream;
      if (tile_tokens <= compact_wave_rows && compact_bytes + alignment <= device->sharedMemPerBlockOptin) {
        tile_mode = compact_wave_stream;
        max_token_rows = compact_wave_rows;
      }
    }

    // The activation spans one row tile while a persistent CTA advances through weight columns.
    const int resident_columns = accumulators * tile_tokens + (1 + k_stages) * steps * scale_columns;
    if (!CutlassOrder && !uses_pair && splits == 1 && tiles > clusters && resident_columns <= 2 * tmem_columns)
      tile_mode = resident_stream;
    if (tile_mode == wide_tokens && splits == 1 && m % wide_tokens) tile_mode = partial_wide_tile;
    if (uses_register_sums) tile_mode = wide_split_tile;
    if (uses_cluster_split) tile_mode = uses_pair ? wide_cluster_tile : cluster_split;
    config.blockDim = dim3(groups * rows + (load_warps(tile_mode) + 1) * warp);
    const int depth = stage_count<CutlassOrder>(tile_mode, result.scalar_type() == at::kBFloat16);
    const int strip_element_bytes = uses_register_sums ? sizeof(float) : result.element_size();
    const int strip_bytes = pair_store_groups * rows * token_group * strip_element_bytes;
    const int panel_bytes = stage_bytes(token_rows, activation_atoms);
    const int live_stages = std::min(depth, div_up(k_stages, grid_splits));
    int ring_bytes = live_stages * panel_bytes;
    if (uses_cluster_split) {
      // One K partition reuses its retired operand ring for a whole number of partial-product strips.
      const int partial_rows = div_up(std::min<int64_t>(tile_tokens, m), token_group) * token_group;
      ring_bytes = std::max(ring_bytes, partial_rows * rows * int(sizeof(float)));
    }
    config.dynamicSmemBytes = ring_bytes + (has_output_map || uses_register_sums ? strip_bytes : 0);
    // Two single-CTA streams can run together when both their operand rings and scale banks fit.
    const size_t cta_bytes = ring_bytes + alignment + device->reservedSharedMemPerBlock;
    if (tile_mode == resident_stream && resident_columns <= tmem_columns &&
        cta_bytes <= device->sharedMemPerMultiprocessor / streams_per_sm)
      config.gridDim.x = std::min(p.jobs, clusters * streams_per_sm);

    auto kernel = stream_kernel<at::BFloat16, CutlassOrder>(tile_mode);
    if constexpr (!CutlassOrder) {
      if (result.scalar_type() == at::kFloat) kernel = stream_kernel<float>(tile_mode);
    }
    // A kernel specialization gets the same opt-in ceiling across streams and output alignments.
    const int shared_limit =
        depth * stage_bytes(max_token_rows, activation_atoms) + (uses_shared_strip ? strip_bytes : 0);
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_limit));
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, maps, p));
  }

  template <typename Product, bool CutlassOrder = false>
  static auto stream_kernel(int tile_mode) -> decltype(&nvfp4_stream<0, Product>) {
    if constexpr (CutlassOrder) {
      if (tile_mode == compact_wave_stream) return nvfp4_stream<compact_wave_stream, Product, CutlassOrder>;
      if (tile_mode == single_wave_stream) return nvfp4_stream<single_wave_stream, Product, CutlassOrder>;
    } else {
      if (tile_mode == wide_cluster_tile) return nvfp4_stream<wide_cluster_tile, Product>;
      if (tile_mode == wide_split_tile) return nvfp4_stream<wide_split_tile, Product>;
      if (tile_mode == resident_stream) return nvfp4_stream<resident_stream, Product>;
      if (tile_mode == cluster_split) return nvfp4_stream<cluster_split, Product>;
    }
    if (tile_mode == partial_wide_tile) return nvfp4_stream<partial_wide_tile, Product, CutlassOrder>;
    if (tile_mode == streamed_tokens) return nvfp4_stream<streamed_tokens, Product, CutlassOrder>;
    if (tile_mode == extended_tokens) return nvfp4_stream<extended_tokens, Product, CutlassOrder>;
    if (tile_mode == tall_tokens) return nvfp4_stream<tall_tokens, Product, CutlassOrder>;
    if (tile_mode == wide_tokens) return nvfp4_stream<wide_tokens, Product, CutlassOrder>;
    if (tile_mode == tokens) return nvfp4_stream<tokens, Product, CutlassOrder>;
    return nvfp4_stream<0, Product, CutlassOrder>;
  }

  static void check_scales(const at::Tensor& scales, int64_t size, int64_t atoms) {
    TORCH_CHECK(scales.scalar_type() == at::kByte && scales.numel() == div_up(size, rows) * atoms * scale_bytes,
                "expected 128-row interleaved E4M3 scale atoms stored as bytes");
  }

  static CUtensorMap operand_map(const at::Tensor& t, int box_rows,
                                 CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
    const cuuint64_t width = t.size(1), height = t.size(0);
    const cuuint64_t dims[]{width, height, 1}, strides[]{width, width * height};
    const cuuint32_t box[]{row_bytes, cuuint32_t(box_rows), 1};
    return encode(t, CU_TENSOR_MAP_DATA_TYPE_UINT8, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B, promotion);
  }

  static CUtensorMap scale_map(const at::Tensor& t, int64_t size, cuuint64_t atoms, int row_atoms) {
    constexpr int words = scale_bytes / sizeof(uint32_t);
    const cuuint64_t dims[]{words, atoms, cuuint64_t(div_up(size, rows))}, strides[]{scale_bytes, scale_bytes * atoms};
    const cuuint32_t box[]{words, steps, cuuint32_t(row_atoms)};
    return encode(t, CU_TENSOR_MAP_DATA_TYPE_UINT32, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
  }

  static CUtensorMap output_map(const at::Tensor& products, const Nvfp4Problem& p, bool has_warp_stores) {
    const cuuint64_t dims[]{cuuint64_t(p.n), cuuint64_t(p.m), 1};
    const cuuint64_t pitch = int64_t(p.n) * products.element_size(), strides[]{pitch, pitch * p.m};
    const cuuint32_t box[]{cuuint32_t(store_columns(has_warp_stores)),
                           cuuint32_t(has_warp_stores ? wide_strip : token_group), 1};
    const auto type = products.scalar_type() == at::kFloat ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32
                                                           : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    return encode(products, type, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
  }

  static CUtensorMap encode(const at::Tensor& t, CUtensorMapDataType type, const cuuint64_t* dims,
                            const cuuint64_t* strides, const cuuint32_t* box, CUtensorMapSwizzle swizzle,
                            CUtensorMapL2promotion promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
    CUtensorMap map{};
    const cuuint32_t steps_xyz[]{1, 1, 1};
    const CUresult status = encode_tiled()(&map, type, 3, t.data_ptr(), dims, strides, box, steps_xyz,
                                           CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promotion,
                                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(status == CUDA_SUCCESS, "NVFP4 tensor map encoding failed with CUDA driver status ", int(status));
    return map;
  }

  static int div_up(int64_t n, int d) { return int((n - 1) / d + 1); }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("nvfp4_gemm(Tensor x, Tensor w, Tensor x_scales, Tensor w_scales, Tensor alpha) -> Tensor");
  m.def("nvfp4_cutlass_gemm(Tensor x, Tensor w, Tensor x_scales, Tensor w_scales, Tensor alpha, "
        "bool weights_ready=False) -> Tensor");
  m.def("nvfp4_gemm_out(Tensor x, Tensor w, Tensor x_scales, Tensor w_scales, Tensor alpha, "
        "Tensor(a!) out, bool use_pdl=True) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("nvfp4_gemm", &Nvfp4Gemm::run);
  m.impl("nvfp4_cutlass_gemm", &Nvfp4Gemm::cutlass);
  m.impl("nvfp4_gemm_out", &Nvfp4Gemm::out);
}
