#include <ATen/core/Tensor.h>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <mutex>
#include <numeric>
#include <optional>
#include <cuda/std/memory>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include "sync.cuh"
#include "tcgen05.cuh"

namespace {

enum class PageCopy { Threads, Tile, HeadTile, Gather, Ragged, Interior };
enum class RequestLength { Any, Short, Long };

struct ThreadPages {};
struct WordAlignedPages : ThreadPages {};

struct PageMaps {
  CUtensorMap tile, row;
};

struct PageSource {
  const CUtensorMap& tile;
  const CUtensorMap* row;
};

template <typename Query, typename Cache, RequestLength Length, typename Maps, typename Params>
__global__ void verify_pages(const __grid_constant__ Maps map, Params params);
template <typename Params>
__global__ void merge_pages(Params params);

class VerifyAttentionTP1 {
  using BF16 = __nv_bfloat16;
  static constexpr int Rows = 8;          // Causal query rows per request.
  static constexpr int Head = 256;        // Channels in a full-attention head.
  static constexpr int Heads = 6;         // GQA heads sharing a KV tile.
  static constexpr int SoloHeads = 3;      // Query heads per direct tile for a lone request.
  static constexpr int MaxRows = Heads * Rows;
  static constexpr int Warp = 32;         // TMEM lanes per quadrant.
  static constexpr int CopyAlignment = 16;  // Byte alignment of a bulk global-to-shared transfer.
  static constexpr int SwizzleAtom = 16;  // Bytes exchanged by the tensor-map row swizzle.
  static constexpr int LoaderWarp = (MaxRows + Warp - 1) / Warp;   // First warp after the active softmax rows.
  static constexpr int ScoreWarp = LoaderWarp + 1;    // Warp producing logits from the query and key tiles.
  static constexpr int ValueWarp = ScoreWarp + 1;  // Warp consuming probabilities in tile order.
  static constexpr int ComputeWarps = ValueWarp + 1;
  static constexpr int StagingWarps = 8;   // Warps reading strided KV rows or widening TMA-loaded E4M3.
  static constexpr int Warps = ComputeWarps + StagingWarps;
  static constexpr int Vector = Head / Warp;  // Channels transferred per lane.
  static constexpr int GatherRows = 4;  // Rows in a gathered or contiguous page fragment.
  static constexpr int InteriorRows = 16;  // Largest rectangular fragment inside an irregular physical page.
  static constexpr int MinInteriorRows = InteriorRows / 2;  // Shorter fragments preserve runs on smaller pages.
  static constexpr int Keys = 64;         // Tokens per KV tile.
  static constexpr int TileWindowGroups = 2;  // An eight-row window intersects at most two tile intervals.
  static constexpr int ShortKeys = Keys / 2;  // A half tile fills one tensor-memory load per softmax row.
  static_assert(ShortKeys == Warp);
  static constexpr int Tile = 16;         // BF16 channels in one reduction step.
  static constexpr int Splits = 8;        // Global workspace slots per query row and head.
  static_assert(2 * Splits <= Warp);  // A repeated request mask fits in one ballot word.
  static constexpr int Stats = 2;         // Row maximum and sum following each partial output.
  static constexpr int MinPartitionRequests = 16;  // Batch size that amortizes separate direct and clustered launches.
  static constexpr int TilesPerSplit = 16;  // Minimum granularity of a global split.
  static constexpr int SplitTokens = TilesPerSplit * Keys;  // Tokens per global split.
  static constexpr int Pair = 2, Cluster = 8;  // CTAs sharing a split through distributed shared memory.
  static constexpr int DirectTokens = 32768;  // Last complete KV tile range processed by one CTA per split.
  static_assert(DirectTokens % Keys == 0 && Rows <= Keys);  // An eight-row window crosses at most one tile end.
  static_assert(Rows % Cluster == 0);  // A physical rank owns the same number of output rows as each peer.
  // A clustered reduction fills every workspace split and every participating physical rank group.
  static_assert(DirectTokens >= Splits * TilesPerSplit * Keys && Splits % (Cluster / Pair) == 0);
  static constexpr int BoxChannels = 64;  // BF16 channels in a swizzled TMA row.
  static constexpr int QueryPrefetch = 2;  // KV tiles transferred during query staging.
  static constexpr int Stages = 6;        // Alternating key and value tiles in the prefix pipeline.
  static constexpr int MixedStages = 2 * QueryPrefetch;  // Each prefetched mixed pair has two widened slots.
  static constexpr int SlotBytes = Keys * Head * sizeof(BF16);  // One widened key or value tile.
  static constexpr int PipelineBytes = Stages * SlotBytes;
  static_assert(MixedStages < Stages);
  static_assert(MixedStages * (sizeof(uint8_t) + sizeof(BF16)) == Stages * sizeof(BF16));
  static_assert(Keys % StagingWarps == 0);  // Each staging warp reads the same number of complete rows.
  static constexpr int ConversionThreads = StagingWarps * Warp;
  static constexpr int RowGroups = Head / Vector;
  static constexpr int GroupsPerThread = Keys * RowGroups / ConversionThreads;
  static constexpr int BoxBytes = Keys * BoxChannels * sizeof(BF16);
  static constexpr int TmemColumns = 512;  // O, logits or probabilities, and packed Q in tensor memory.
  static constexpr int ScoreColumn = Head, QueryColumn = Head + 2 * Keys;
  // BF16 MMA descriptors for QK in K-major order and PV in MN-major order, both with 128 rows.
  static constexpr uint32_t ScoreDesc = (1u << 4) | (1u << 7) | (1u << 10) | (8u << 24);
  static constexpr uint32_t ValueDesc =
      (1u << 4) | (1u << 7) | (1u << 10) | (1u << 16) | ((Head / 8u) << 17) | (8u << 24);
  static constexpr uint32_t FP8ScoreDesc = ScoreDesc & ~((1u << 7) | (1u << 10));
  static constexpr float MaxGrowth = 16.f;  // Logit growth before rescaling the running value product.

 public:
  static constexpr int MaxThreads = Warps * Warp;  // Launch bound for a CTA with KV staging warps.

  struct GatherStrides {
    int page, head, token;  // Physical row steps in the two-dimensional tensor map.
  };

  struct Params {
    const void* query;
    const void* cache;
    const int *table, *lengths;
    BF16* output;
    float* partials;
    int64_t q_token, q_head, o_token, o_head, page_stride, head_stride, token_stride, table_stride;
    int query_heads, group_size, head_tiles, tile_heads, workspace_splits;
    at::cuda::detail::IntDivider<unsigned> page;
    GatherStrides gather;
    int transfer_rows, transfers, interior_mask, cluster_size, row_groups;
    PageCopy page_copy;
    bool has_aligned_query, has_repeated_tile;
    float scale;
    const float *query_scale, *key_scale, *value_scale;
  };

 private:
  template <typename T>
  struct alignas(Vector * sizeof(T)) ChannelGroup {
    T data[Vector];
  };

  struct PageFragment {
    int4 coordinates;
    bool uses_interior;
  };

  struct TileData {
    BF16 keys[Keys * Head], values[Keys * Head];
  };

  template <typename Query>
  struct alignas(CopyAlignment) SharedQuery {
    Query data[Rows][Heads * Head + CopyAlignment / sizeof(Query)];
    static_assert(sizeof(data[0]) % CopyAlignment == 0);
  };

  struct alignas(float4) SharedOutput {
    float4 data[MaxRows][Head / 4 + 1];  // The skew distributes row vectors across shared-memory banks.
  };

  static_assert(sizeof(SharedOutput) <= sizeof(TileData));

  struct Storage {
    BF16 edge[Rows - 1][Head];
    float maximum[MaxRows], sum[MaxRows];
    uint64_t ready, query_ready;
    uint32_t tmem;
  };

  struct SplitBarriers {
    uint64_t edge_ready, full[Stages], empty[Stages], raw[Stages];
    uint64_t logits[2], probability_ready[2], product[2];
  };

 public:
  static void run(const at::Tensor& query, const at::Tensor& cache, const at::Tensor& block_table,
                  const at::Tensor& seq_lens, const at::Tensor& output, const std::optional<at::Tensor>& partials,
                  double scale, const std::optional<at::Tensor>& query_scale, const std::optional<at::Tensor>& key_scale,
                  const std::optional<at::Tensor>& value_scale) {
    check(query, cache, block_table, seq_lens, output, partials, scale, query_scale, key_scale, value_scale);
    const c10::cuda::CUDAGuard guard(query.device());
    const auto requests = seq_lens.size(0), heads = query.size(1), kv_heads = cache.size(1);
    if (!requests) return;

    // Sequence lengths and page-table coordinates are signed 32-bit values.
    const auto page_size = std::min(cache.size(2), int64_t(INT_MAX));
    const auto capacity = std::min(block_table.size(1), int64_t(INT_MAX)) * page_size;
    const int slots = split_count(capacity);
    const int cluster_size = cluster_width(capacity);

    // A one-split grid writes directly to output, including after replay changes the lengths.
    at::Tensor workspace;
    if (slots > 1) {
      workspace = partials ? *partials
                           : at::empty({query.size(0), heads, slots, Head + Stats}, query.options().dtype(at::kFloat));
    }

    PageMaps map{};
    const int page_rows = std::gcd(cache.size(2), int64_t(Keys));
    GatherStrides gather{};
    const int interior_rows = page_size >= 2 * InteriorRows ? InteriorRows : MinInteriorRows;
    const auto page_copy = encode_pages(cache, page_rows, interior_rows, map, gather);
    const int transfer_rows = page_copy == PageCopy::HeadTile || page_copy == PageCopy::Tile
                                  ? page_rows : GatherRows;
    const int group_size = heads / kv_heads;
    const int tile_heads = requests == 1 ? SoloHeads : Heads;
    const int head_tiles = (group_size + tile_heads - 1) / tile_heads;
    const auto query_alignment = CopyAlignment / query.element_size();
    const bool has_aligned_query = reinterpret_cast<uintptr_t>(query.data_ptr()) % CopyAlignment == 0 &&
                                   query.stride(0) % query_alignment == 0 && query.stride(1) % query_alignment == 0;
    // A tile covers whole periods of the physical page, or every token names the same row.
    const bool has_repeated_tile = (cache.size(0) == 1 || cache.stride(0) == 0) &&
                                   (cache.stride(2) == 0 || Keys % cache.size(2) == 0);
    const int row_groups = capacity > SplitTokens ? TileWindowGroups : 1;
    const Params params{
        query.data_ptr(), cache.data_ptr(), block_table.data_ptr<int>(),
        seq_lens.data_ptr<int>(), static_cast<BF16*>(output.data_ptr()),
        workspace.defined() ? workspace.data_ptr<float>() : nullptr, query.stride(0), query.stride(1),
        output.stride(0), output.stride(1), cache.stride(0), cache.stride(1), cache.stride(2), block_table.stride(0),
        int(heads), group_size, head_tiles, tile_heads, partials ? Splits : slots, {unsigned(page_size)}, gather, transfer_rows,
        page_copy == PageCopy::Threads ? 1 : Keys / transfer_rows, interior_rows - 1, cluster_size, row_groups, page_copy,
        has_aligned_query, has_repeated_tile, float(scale), query_scale ? query_scale->data_ptr<float>() : nullptr,
        key_scale ? key_scale->data_ptr<float>() : nullptr, value_scale ? value_scale->data_ptr<float>() : nullptr};
    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    attributes[1].id = cudaLaunchAttributeClusterDimension;
    attributes[1].val.clusterDim = {unsigned(cluster_size), 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(head_tiles * kv_heads * cluster_size, slots * row_groups, requests);
    const bool needs_staging_warps = cache.scalar_type() != at::kBFloat16 || page_copy == PageCopy::Threads;
    config.blockDim = dim3(needs_staging_warps ? MaxThreads : ComputeWarps * Warp);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = attributes;
    config.numAttrs = cluster_size > 1 ? 2 : 1;

    if (cache.scalar_type() == at::kBFloat16) {
      launch<BF16, BF16>(config, map, params, capacity);
    } else if (query.scalar_type() == at::kBFloat16) {
      launch<BF16, __nv_fp8_e4m3>(config, map, params, capacity);
    } else {
      launch<__nv_fp8_e4m3, __nv_fp8_e4m3>(config, map, params, capacity);
    }
    if (slots > 1) {
      config.numAttrs = 1;
      config.gridDim = dim3(heads, requests);
      config.blockDim = dim3(Warp, Rows);
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, merge_pages<Params>, params));
    }
  }

  static void check(const at::Tensor& query, const at::Tensor& cache, const at::Tensor& block_table,
                    const at::Tensor& seq_lens, const at::Tensor& output, const std::optional<at::Tensor>& partials,
                    double, const std::optional<at::Tensor>& query_scale, const std::optional<at::Tensor>& key_scale,
                    const std::optional<at::Tensor>& value_scale) {
    for (const auto* tensor : {&cache, &block_table, &seq_lens, &output}) {
      TORCH_CHECK(tensor->device() == query.device(), "verify_attn_tp1 expects tensors on one CUDA device");
    }
    TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt,
                "expected contiguous int32 sequence lengths");
    const auto requests = seq_lens.size(0), tokens = requests * Rows;
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= requests && block_table.stride(1) == 1 &&
                block_table.scalar_type() == at::kInt, "expected an int32 block table");
    TORCH_CHECK(query.dim() == 3 && query.size(0) == tokens && query.size(2) == Head && query.stride(2) == 1 &&
                query.sizes() == output.sizes() && output.stride(2) == 1 &&
                output.scalar_type() == at::kBFloat16, "expected eight query rows per request and a BF16 output");
    TORCH_CHECK(cache.dim() == 4 && cache.size(1) > 0 && cache.size(2) > 0 && cache.size(3) == 2 * Head &&
                cache.stride(3) == 1, "expected HND cache with adjacent key and value");
    const auto heads = query.size(1), kv_heads = cache.size(1);
    TORCH_CHECK(heads > 0 && heads % kv_heads == 0, "expected groups of query heads per KV head");
    TORCH_CHECK(cache.scalar_type() == at::kBFloat16 || cache.scalar_type() == at::kFloat8_e4m3fn,
                "expected a BF16 or E4M3 cache");
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 ||
                (query.scalar_type() == at::kFloat8_e4m3fn && cache.scalar_type() == at::kFloat8_e4m3fn),
                "expected BF16 queries or E4M3 queries for an E4M3 cache");
    TORCH_CHECK(!query_scale || query.scalar_type() == at::kFloat8_e4m3fn, "query scale requires E4M3 queries");
    TORCH_CHECK((!key_scale && !value_scale) || cache.scalar_type() == at::kFloat8_e4m3fn,
                "cache scales require E4M3 pages");
    for (const auto* operand_scale : {&query_scale, &key_scale, &value_scale}) {
      if (*operand_scale) {
        const auto& scalar = **operand_scale;
        TORCH_CHECK(scalar.device() == query.device() && scalar.scalar_type() == at::kFloat && scalar.numel() == 1,
                    "expected an FP32 scale per tensor on the query device");
      }
    }

    if (partials) {
      TORCH_CHECK(partials->device() == query.device() && partials->scalar_type() == at::kFloat &&
                  partials->is_contiguous() && partials->sizes() == at::IntArrayRef({tokens, heads, Splits, Head + Stats}),
                  "invalid FP32 split workspace");
    }
  }

  template <typename Query, typename Cache, RequestLength Length, typename Source>
  static __device__ void attend(const Source& map, const Params& p) {
    pdl_wait();
    int request = blockIdx.z, length;
    const int row_groups = Length == RequestLength::Short ? TileWindowGroups : p.row_groups;
    int split_block = blockIdx.y / row_groups, split_blocks = gridDim.y / row_groups;
    if constexpr (Length == RequestLength::Long) {
      const int slot = request % Splits, begin = request - slot;
      const int slots = min(Splits, int(gridDim.z) - begin), lane = threadIdx.x % Warp;
      const int candidate = lane < slots ? p.lengths[begin + lane] : 0;
      const unsigned mask = __ballot_sync(0xffffffff, candidate > DirectTokens);
      if (!mask) return;

      // Each long request owns the slots up to the next long request, with wraparound inside the group.
      const unsigned cyclic_mask = mask | (mask << slots);
      const int cursor = slots + slot;
      const int owner = Warp - 1 - __clz(cyclic_mask & ((2u << cursor) - 1));
      const int index = owner >= slots ? owner - slots : owner;
      request = begin + index;
      length = __shfl_sync(0xffffffff, candidate, index);
      split_block = cursor - owner;
      split_blocks = __ffs(cyclic_mask >> (index + 1));
    } else {
      length = p.lengths[request];
      if (Length == RequestLength::Short && (length > DirectTokens || split_block >= split_count(length))) return;
    }

    // A row group shares the tile interval and reduction order of its split.
    const int window_begin = length - (Rows - 1);
    int plan_length = length, first_length = window_begin;
    if (length > SplitTokens) {
      first_length = max(window_begin, length - (length - 1) % Keys);
      if constexpr (Length != RequestLength::Long) {
        if (first_length > window_begin && length <= DirectTokens) {
          const int ranks = Length == RequestLength::Short ? 1 : p.cluster_size;
          const int split = split_block * ranks + blockIdx.x % ranks;
          if (shares_split(length, first_length - 1, split)) first_length = window_begin;
        }
      }
    }

    // A long window inside one tile interval can use both row groups for disjoint splits.
    if (Length == RequestLength::Long && first_length == window_begin) {
      split_block += blockIdx.y * split_blocks;
      split_blocks *= TileWindowGroups;
    } else if (blockIdx.y % row_groups) {
      if (first_length == window_begin) return;
      plan_length = first_length - 1;
      first_length = window_begin;
    }
    const int row_mask = (2 << (plan_length - window_begin)) - (1 << (first_length - window_begin));
    const int count = Length == RequestLength::Long ? Splits : split_count(plan_length);
    const int pieces = Length == RequestLength::Short ? 1 : cluster_width(plan_length);
    const int cluster_size = Length == RequestLength::Short ? 1 : p.cluster_size;
    const int group = blockIdx.x / cluster_size, cluster_rank = blockIdx.x % cluster_size;
    const int rank = cluster_rank % pieces, first_rank = cluster_rank - rank;

    // Disjoint rank groups can reduce separate splits inside the same physical cluster.
    const int splits_per_cluster = cluster_size / pieces;
    const int first = split_block * splits_per_cluster + cluster_rank / pieces;
    if (first >= count) return;
    const int stride = split_blocks * splits_per_cluster;

    pdl_launch_next();
    for (int split = first;; split += stride) {
      const bool is_last = Length != RequestLength::Long || split + stride >= count;
      attend_split<Query, Cache, Length>(map, p, request, group, length, plan_length, row_mask, pieces, count, split,
          rank, first_rank, Length != RequestLength::Long || split == first, is_last);
      if (is_last) return;
    }
  }

  static __device__ void merge(const Params& p) {
    pdl_wait();
    const int head = blockIdx.x, request = blockIdx.y, token = request * Rows + threadIdx.y;
    const int count = split_count(p.lengths[request] - (Rows - 1 - int(threadIdx.y)));
    if (count == 1) return;
    const int lane = threadIdx.x;
    const float* part = partial(p, token, head, min(lane, count - 1));
    const float maximum = part[Head], sum = part[Head + 1];
    pdl_launch_next();
    float peak = maximum;

#pragma unroll
    for (int offset = Splits / 2; offset; offset /= 2) {
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
    }
    peak = __shfl_sync(0xffffffff, peak, 0);
    const float factor = maximum == -CUDART_INF_F ? 0.f : expf(maximum - peak);
    constexpr int PairsPerLane = Head / (2 * Warp);
    float2 values[PairsPerLane]{};
    float denom = 0.f;
    // Every split has an even FP32 stride, including when the workspace starts at an odd element.
    const bool has_aligned_pairs = reinterpret_cast<uintptr_t>(p.partials) % alignof(float2) == 0;

    for (int split = 0; split < count; ++split) {
      const float weight = __shfl_sync(0xffffffff, factor, split);
      denom = fmaf(weight, __shfl_sync(0xffffffff, sum, split), denom);
      const float* source = partial(p, token, head, split) + 2 * lane;

#pragma unroll
      for (int i = 0; i < PairsPerLane; ++i) {
        const float* pair = source + 2 * i * Warp;
        float2 part;
        if (has_aligned_pairs) {
          memcpy(&part, cuda::std::assume_aligned<alignof(float2)>(pair), sizeof(part));
        } else {
          part = make_float2(pair[0], pair[1]);
        }
        values[i] = __ffma2_rn(part, make_float2(weight, weight), values[i]);
      }
    }

    const float gain = p.value_scale ? *p.value_scale : 1.f;
    BF16* output = p.output + token * p.o_token + head * p.o_head + 2 * lane;
#pragma unroll
    for (int i = 0; i < PairsPerLane; ++i) {
      BF16* dst = output + 2 * i * Warp;
      const auto pair = __floats2bfloat162_rn((values[i].x / denom) * gain, (values[i].y / denom) * gain);
      if (reinterpret_cast<uintptr_t>(output) % alignof(__nv_bfloat162) == 0) {
        memcpy(cuda::std::assume_aligned<alignof(__nv_bfloat162)>(dst), &pair, sizeof(pair));
      } else {
        dst[0] = pair.x;
        dst[1] = pair.y;
      }
    }
  }

 private:
  template <typename Query, typename Cache>
  static void launch(cudaLaunchConfig_t config, const PageMaps& map, const Params& p, int64_t capacity) {
    config.dynamicSmemBytes = staging_bytes<Query, Cache>(p, capacity);

    if (p.cluster_size == 1 || config.gridDim.z < MinPartitionRequests) {
      launch_pages<Query, Cache, RequestLength::Any>(config, map, p);
    } else {
      // Actual lengths select the grid at replay, keeping each request's split and reduction order.
      auto clustered = config;
      clustered.gridDim.y = p.row_groups;  // The request slots distribute all splits for the group.
      launch_pages<Query, Cache, RequestLength::Long>(clustered, map, p);
      config.numAttrs = 1;
      config.gridDim.x /= p.cluster_size;
      config.gridDim.y = Splits * TileWindowGroups;
      launch_pages<Query, Cache, RequestLength::Short>(config, map, p);
    }
  }

  template <typename Query, typename Cache>
  static size_t staging_bytes(const Params& p, int64_t capacity) {
    constexpr bool NeedsKeyConversion = !std::is_same_v<Query, Cache>;
    const bool uses_tensor_map = p.page_copy != PageCopy::Threads;
    const int tile_limit = p.has_repeated_tile ? 1 : (NeedsKeyConversion ? MixedStages : Stages) / 2;
    const int tiles = std::clamp<int64_t>((capacity - (Rows - 1)) / Keys, 0, tile_limit);
    if (NeedsKeyConversion && uses_tensor_map) {
      // Both the edge and each live prefix pair need packed K/V alongside their widened data.
      constexpr size_t PackedPair = 2 * Keys * Head * sizeof(Cache);
      return std::max(1, tiles) * (sizeof(TileData) + PackedPair);
    }

    const size_t tile_bytes = std::max(1, tiles) * sizeof(TileData);
    if (std::is_same_v<Cache, BF16> && uses_tensor_map && tiles && tiles <= QueryPrefetch) {
      return tile_bytes + sizeof(SharedQuery<Query>);
    }
    return tile_bytes;
  }

  template <typename Query, typename Cache, RequestLength Length>
  static void launch_pages(cudaLaunchConfig_t config, const PageMaps& map, const Params& p) {
    if (p.page_copy == PageCopy::Threads) {
      constexpr int WordChannels = sizeof(uint32_t) / sizeof(Cache);
      const bool has_aligned_words = reinterpret_cast<uintptr_t>(p.cache) % alignof(uint32_t) == 0 &&
          p.page_stride % WordChannels == 0 && p.head_stride % WordChannels == 0 && p.token_stride % WordChannels == 0;
      if (has_aligned_words) launch_map<Query, Cache, Length>(config, WordAlignedPages{}, p);
      else launch_map<Query, Cache, Length>(config, ThreadPages{}, p);
    } else if (p.page_copy == PageCopy::Ragged || p.page_copy == PageCopy::Interior) {
      launch_map<Query, Cache, Length>(config, map, p);
    } else {
      launch_map<Query, Cache, Length>(config, map.tile, p);
    }
  }

  template <typename Query, typename Cache, RequestLength Length, typename Maps>
  static void launch_map(cudaLaunchConfig_t config, const Maps& map, const Params& p) {
    const auto kernel = verify_pages<Query, Cache, Length, Maps, Params>;
    static std::once_flag devices[C10_COMPILE_TIME_MAX_GPUS];
    std::call_once(devices[c10::cuda::current_device()], [kernel] {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, PipelineBytes));
    });
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, map, p));
  }

  static PageCopy encode_pages(const at::Tensor& cache, int page_rows, int interior_rows, PageMaps& map,
                               GatherStrides& gather) {
    const auto bytes = cache.element_size();
    if (!cache.size(0) || reinterpret_cast<uintptr_t>(cache.data_ptr()) % CopyAlignment) return PageCopy::Threads;
    // Broadcast outer axes use coordinate zero in a singleton tensor-map dimension.
    cuuint64_t dims[] = {2 * Head, cuuint64_t(cache.size(2)), 1, 1, 1};
    cuuint64_t strides[] = {cuuint64_t(cache.stride(2) * bytes), CopyAlignment, CopyAlignment,
                            BoxChannels * sizeof(BF16)};
    for (int axis = 0; axis < 2; ++axis) {
      if (cache.stride(axis) && cache.size(axis) > 1) {
        dims[3 - axis] = cache.size(axis);
        strides[2 - axis] = cache.stride(axis) * bytes;
      }
    }
    cuuint32_t box[] = {cuuint32_t(BoxChannels * sizeof(BF16) / bytes), cuuint32_t(page_rows), 1, 1, 1};
    const cuuint32_t steps[] = {1, 1, 1, 1, 1};
    const bool can_tile_pages = cache.stride(2) && cache.size(2) <= UINT32_MAX;
    const auto type = cache.scalar_type() == at::kBFloat16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
                                                         : CU_TENSOR_MAP_DATA_TYPE_UINT8;
    const auto encode = [&](CUtensorMap& descriptor, int rank, const cuuint64_t* sizes, const cuuint64_t* pitch) {
      const auto status = encode_tiled()(&descriptor, type, rank, cache.data_ptr(), sizes, pitch,
          box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(status == CUDA_SUCCESS || status == CUDA_ERROR_INVALID_VALUE,
                  "KV tensor-map encoding failed: ", status);
      return status == CUDA_SUCCESS;
    };

    cuuint64_t row_dims[] = {2 * Head, 0}, row_bytes = 0;
    if ((page_rows < GatherRows || !can_tile_pages) && gather_layout(cache, row_dims[1], row_bytes, gather)) {
      box[1] = interior_rows;
      const bool has_interior = can_tile_pages && cache.size(2) >= 2 * MinInteriorRows &&
                                encode(map.tile, 4, dims, strides);
      box[1] = 1;
      if (!encode(has_interior ? map.row : map.tile, 2, row_dims, &row_bytes)) return PageCopy::Threads;
      return has_interior ? PageCopy::Interior : PageCopy::Gather;
    }

    const bool needs_row_fragments = Keys / page_rows > Warp;
    if (!can_tile_pages || (needs_row_fragments && cache.size(2) < GatherRows)) return PageCopy::Threads;
    for (auto stride : strides) {
      if (stride % CopyAlignment) return PageCopy::Threads;
    }
    if (page_rows == Keys) {
      // A full tile packs the channel slices after the token axis in shared memory.
      dims[0] = box[0];
      dims[4] = 2 * Head / box[0];
      box[4] = Head / box[0];
      return encode(map.tile, 5, dims, strides) ? PageCopy::HeadTile : PageCopy::Threads;
    }
    if (needs_row_fragments) box[1] = GatherRows;
    if (!encode(map.tile, 4, dims, strides)) return PageCopy::Threads;
    if (needs_row_fragments) {
      box[1] = 1;
      return encode(map.row, 4, dims, strides) ? PageCopy::Ragged : PageCopy::Threads;
    }
    return PageCopy::Tile;
  }

  static bool gather_layout(const at::Tensor& cache, cuuint64_t& rows, cuuint64_t& row_bytes, GatherStrides& gather) {
    // Gather coordinates count common stride units, which can be smaller than a row when pages or heads overlap.
    int64_t pitch = 0, last_offset = 0, strides[3];
    for (int axis = 0; axis < 3; ++axis) {
      strides[axis] = cache.size(axis) == 1 ? 0 : cache.stride(axis);
      pitch = std::gcd(pitch, strides[axis]);
      last_offset += (cache.size(axis) - 1) * strides[axis];
    }
    if (pitch == 0) pitch = 2 * Head;
    const int64_t last_row = last_offset / pitch;
    if (pitch * cache.element_size() % CopyAlignment || last_row >= INT_MAX) return false;

    rows = last_row + 1;
    row_bytes = pitch * cache.element_size();
    gather = {int(strides[0] / pitch), int(strides[1] / pitch), int(strides[2] / pitch)};
    return true;
  }

  template <typename Query, typename Cache, RequestLength Length, typename Source>
  static __device__ void attend_split(const Source& map, const Params& p, int request, int group, int length,
                                      int plan_length, int row_mask, int pieces, int count, int split, int rank,
                                      int first_rank, bool is_first, bool is_last) {
    constexpr bool Clustered = Length == RequestLength::Long;
    const int tile_heads = !Clustered && pieces == 1 ? p.tile_heads : Heads;
    const int kv_head = group / p.head_tiles, first_head = group % p.head_tiles * tile_heads;
    if (Length != RequestLength::Short && first_head >= p.group_size) return;
    const int rows = Rows * min(tile_heads, p.group_size - first_head);
    const int tiles = plan_length > 0 ? 1 + (plan_length - 1) / Keys : 0;
    const int begin = int(int64_t(tiles) * (split * pieces + rank) / (count * pieces));
    const int end = int(int64_t(tiles) * (split * pieces + rank + 1) / (count * pieces));
    const int thread = threadIdx.x, warp = thread / Warp;
    const int head_base = kv_head * p.group_size + first_head;
    if (!Clustered && !length) {
      for (int item = thread; item < rows * Head; item += blockDim.x) {
        const int row = item / Head;
        p.output[(request * Rows + row % Rows) * p.o_token + (head_base + row / Rows) * p.o_head + item % Head] =
            __float2bfloat16_rn(0.f);
      }
      return;
    }

    __shared__ Storage sm;
    // A cluster retains the query across splits, each of which starts its barriers at phase zero.
    __shared__ SplitBarriers pipelines[Clustered ? Splits : 1];
    auto& barriers = pipelines[Clustered ? split : 0];
    extern __shared__ __align__(1024) unsigned char ring[];
    auto& scratch = *reinterpret_cast<TileData*>(ring);
    const int prefix_end = max(begin, min(end, (length - Rows + 1) / Keys));
    const int prefix_tiles = prefix_end - begin;
    const int distinct_tiles = p.has_repeated_tile ? min(1, prefix_tiles) : prefix_tiles;
    constexpr bool UsesThreads = std::is_base_of_v<ThreadPages, Source>;
    constexpr bool HasFP8Query = !std::is_same_v<Query, BF16>;
    constexpr bool HasReadyKeys = HasFP8Query || std::is_same_v<Cache, BF16>;
    constexpr int StageCount = HasReadyKeys ? Stages : MixedStages;
    if (distinct_tiles > 0 && warp == ScoreWarp) {
      initialize_prefix<Cache, HasFP8Query, StageCount, UsesThreads>(barriers, rows, p.transfers);
      if constexpr (!UsesThreads) {
        __syncwarp();  // Prefetch lanes can target a barrier initialized by a different lane.
        load_prefix<Cache, HasFP8Query, StageCount>(p, map, barriers, reinterpret_cast<BF16*>(ring), request,
                                                    kv_head, begin, 0, min(QueryPrefetch, distinct_tiles));
      }
    }

    // The query uses the slot after the BF16 prefetch, an empty native value slot, or the mixed conversion buffer.
    static_assert(sizeof(SharedQuery<BF16>) <= SlotBytes);
    const int query_slot = std::is_same_v<Cache, BF16> ? 2 * min(QueryPrefetch, distinct_tiles) : int(HasFP8Query);
    auto* query = ring + (!UsesThreads && distinct_tiles > 0 ? query_slot * SlotBytes : 0);
    if (!UsesThreads && prefix_end < end && thread == 0) {
      mbar_init(&barriers.edge_ready, p.transfers);
      mbar_init_fence();
    }

    uint32_t quadrant;
    if (is_first) {
      quadrant = load_query<Query>(p, sm, *reinterpret_cast<SharedQuery<Query>*>(query), request, head_base, rows);
    } else {
      __syncthreads();
      quadrant = sm.tmem + ((warp * Warp) << 16);
    }
    float score_scale = p.scale;
    if constexpr (!std::is_same_v<Cache, BF16>) {
      const float query_gain = HasFP8Query && p.query_scale ? *p.query_scale : 1.f;
      const float key_gain = p.key_scale ? *p.key_scale : 1.f;
      score_scale *= query_gain * key_gain;
    }
    float peak = -CUDART_INF_F, sum = 0.f;

    if (distinct_tiles > 0) {
      prefix<Cache, HasFP8Query, Clustered, StageCount>(p, map, barriers, sm.tmem, ring, request, kv_head, rows,
          quadrant, begin, distinct_tiles, prefix_tiles - distinct_tiles, score_scale, peak, sum);
    }

    for (int tile = prefix_end; tile < end; ++tile) {
      const int start = tile * Keys;
      bool has_edge_values;
      if constexpr (!UsesThreads) {
        has_edge_values = stage_edge<Cache, HasFP8Query>(p, map, sm, &barriers.edge_ready, ring, request, kv_head,
                                                         length, start, (tile - prefix_end) % 2);
      } else {
        has_edge_values = stage<Cache, HasFP8Query>(p, sm, scratch, request, kv_head, length, start);
      }
      fence_async_smem();
      if constexpr (UsesThreads || !HasReadyKeys) {
        __syncthreads();
        tc_fence_after();
        if (thread == 0) score_product<HasFP8Query>(sm.tmem, scratch.keys, ScoreColumn, &sm.ready, length - start);
      }
      mbar_wait(&sm.ready, 0);
      tc_fence_after();
      if (warp * Warp < rows) {
        const int columns = score_columns(length - start);
        if (columns == Tile) {
          softmax<Tile>(barriers, score_scale, quadrant, length, start, tile > begin, peak, sum);
        } else if (columns == ShortKeys) {
          softmax<ShortKeys>(barriers, score_scale, quadrant, length, start, tile > begin, peak, sum);
        } else if (columns == Keys - Tile) {
          softmax<Keys - Tile>(barriers, score_scale, quadrant, length, start, tile > begin, peak, sum);
        } else {
          softmax(barriers, score_scale, quadrant, length, start, tile > begin, peak, sum);
        }
      }
      tc_fence_before();
      const bool has_nonfinite = __syncthreads_or(has_edge_values);
      tc_fence_after();
      if (thread == 0) {
        value_product<true>(sm.tmem, scratch.values, ScoreColumn, tile != begin, length - start);
        tc_commit(&sm.ready);
      }
      mbar_wait(&sm.ready, 1);
      tc_fence_after();

      if (has_nonfinite && warp * Warp < rows) {
        restore_edges(sm, quadrant, length, start);
      }
      tc_fence_before();
      __syncthreads();
    }
    if (thread < rows) {
      sm.maximum[thread] = peak;
      sm.sum[thread] = sum;
    }
    store(p, sm, *reinterpret_cast<SharedOutput*>(ring), quadrant, request, head_base, rows,
          length, row_mask, count, pieces, split, rank, first_rank, is_last);
  }

  template <typename Query>
  static __device__ uint32_t load_query(const Params& p, Storage& sm, SharedQuery<Query>& query,
                                        int request, int head_base, int rows) {
    const int thread = threadIdx.x, warp = thread / Warp;
    if (warp == 0) tc_alloc(&sm.tmem, TmemColumns);
    stage_query<Query>(p, sm, query, request, head_base, rows);
    tc_fence_after();
    const uint32_t quadrant = sm.tmem + ((warp * Warp) << 16);
    if (warp * Warp < rows) {
#pragma unroll 1
      for (int part = 0; part < Head * sizeof(Query) / (Warp * sizeof(uint32_t)); ++part) {
        uint32_t v[Warp]{};
        if (thread < rows) {
          const auto* head = query.data[thread % Rows] + thread / Rows * Head;
          const auto* source = head + part * (sizeof(v) / sizeof(Query));
          memcpy(v, cuda::std::assume_aligned<CopyAlignment>(source), sizeof(v));
        }
        if constexpr (!std::is_same_v<Query, BF16>) {
          // Each FP8 product contributes the same sixteen channels as one BF16 reduction step.
          uint32_t lower[Warp], upper[Warp];
#pragma unroll
          for (int i = 0; i < Warp; ++i) {
            constexpr int Words = Tile / sizeof(uint32_t);
            const bool is_lower_half = i % (2 * Words) < Words;
            lower[i] = is_lower_half ? v[i] : 0;
            upper[i] = is_lower_half ? 0 : v[i];
          }
          tc_st_x32(quadrant + QueryColumn + part * Warp, lower);
          tc_st_x32(quadrant + QueryColumn + Head / 4 + part * Warp, upper);
        } else {
          tc_st_x32(quadrant + QueryColumn + part * Warp, v);
        }
      }
      tc_wait_st();
    }
    fence_async_smem();
    tc_fence_before();
    __syncthreads();
    return quadrant;
  }

  template <typename Query>
  static __device__ void stage_query(const Params& p, Storage& sm, SharedQuery<Query>& query,
                                     int request, int head_base, int rows) {
    const int thread = threadIdx.x, warp = thread / Warp;
    if (warp == LoaderWarp) {
      const int lane = thread % Warp;
      if (lane == 0) {
        mbar_init(&sm.ready, 1);
        if (p.has_aligned_query) mbar_init(&sm.query_ready, 1);
        mbar_init_fence();
      }

      if (p.has_aligned_query) {
        if (lane == 0) mbar_expect_tx(&sm.query_ready, rows * Head * sizeof(Query));
        __syncwarp();
        const bool has_adjacent_heads = p.q_head == Head;
        const int copies = has_adjacent_heads ? Rows : rows;
        const int bytes = (has_adjacent_heads ? rows / Rows : 1) * Head * sizeof(Query);

        for (int i = lane; i < copies; i += Warp) {
          const int token = i % Rows, head = i / Rows;
          const auto* source = static_cast<const Query*>(p.query) + (request * Rows + token) * p.q_token +
                               (head_base + head) * p.q_head;
          bulk_g2s(smem_u32(query.data[token] + head * Head), source, bytes, &sm.query_ready);
        }
      }
    }

    if (!p.has_aligned_query) {
      for (int i = thread; i < rows * (Head / Vector); i += blockDim.x) {
        const int row = i / (Head / Vector), channel = i % (Head / Vector) * Vector;
        const int head = head_base + row / Rows, token = request * Rows + row % Rows;
        const auto* source = static_cast<const Query*>(p.query) + token * p.q_token + head * p.q_head + channel;
        auto* dst = query.data[row % Rows] + row / Rows * Head + channel;
        const auto channels = read_vector(source);
        memcpy(cuda::std::assume_aligned<alignof(ChannelGroup<Query>)>(dst), &channels, sizeof(channels));
      }
    }
    __syncthreads();
    if (p.has_aligned_query) mbar_wait(&sm.query_ready, 0);
  }

  template <typename Cache, bool FP8Query, bool Clustered, int StageCount, typename Source>
  static __device__ void prefix(const Params& p, const Source& map, SplitBarriers& barriers, uint32_t tmem,
                                unsigned char* ring, int request, int head, int rows, uint32_t quadrant, int begin,
                                int tiles, int repeats, float score_scale, float& peak, float& sum) {
    const int thread = threadIdx.x, warp = thread / Warp;
    constexpr bool IsBF16 = std::is_same_v<Cache, BF16>;
    constexpr bool UsesThreads = std::is_base_of_v<ThreadPages, Source>;
    const int active_warps = (rows + Warp - 1) / Warp;
    auto* tiles_bf16 = reinterpret_cast<BF16*>(ring);

    if (warp == LoaderWarp) {
      if constexpr (!UsesThreads) {
        load_prefix<Cache, FP8Query, StageCount>(p, map, barriers, tiles_bf16, request, head,
                                                 begin, QueryPrefetch, tiles);
      }
    } else if (thread == ScoreWarp * Warp) {
      issue_scores<FP8Query, StageCount>(barriers, tmem, tiles_bf16, tiles);
    } else if (thread == ValueWarp * Warp) {
      if (repeats) {
        repeat_values(barriers, tmem, tiles_bf16 + Keys * Head, repeats);
      } else {
        issue_values<StageCount>(barriers, tmem, tiles_bf16, tiles);
      }
    } else if (warp < active_warps) {
      for (int tile = 0; tile < tiles; ++tile) {
        const int buffer = tile % 2;
        mbar_wait(&barriers.logits[buffer], tile / 2 % 2);
        tc_fence_after();
        softmax(barriers, score_scale, quadrant, 0, 0, tile > 0, peak, sum, ScoreColumn + buffer * Keys, tile);
        tc_fence_before();
        __syncwarp();
        if (thread % Warp == 0) mbar_arrive(&barriers.probability_ready[buffer]);
      }

      // Preserve the denominator's tile-by-tile addition order across repeated pages.
      const float tile_sum = sum;
      for (int i = 0; i < repeats; ++i) sum += tile_sum;
    } else if (warp >= ComputeWarps) {
      if constexpr (UsesThreads) {
        stage_prefix<Cache, FP8Query, StageCount, Clustered, std::is_same_v<Source, WordAlignedPages>>(
            p, barriers, tiles_bf16, request, head, begin, tiles);
      } else if constexpr (!IsBF16) {
        expand_tiles<Cache, FP8Query, StageCount, Clustered>(barriers, tiles_bf16, tiles);
      }
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
  }

  template <typename Cache, bool FP8Query, int StageCount, bool UsesThreads>
  static __device__ void initialize_prefix(SplitBarriers& barriers, int rows, int transfers) {
    constexpr bool IsBF16 = std::is_same_v<Cache, BF16>;
    const int active_warps = (rows + Warp - 1) / Warp;
    static_assert(StageCount <= Warp);
    const int slot = threadIdx.x % Warp;

    if (slot < StageCount) {
      const bool needs_conversion = !UsesThreads && !IsBF16 && (!FP8Query || slot % 2 == 1);
      if (needs_conversion) mbar_init(&barriers.raw[slot], transfers);
      mbar_init(&barriers.full[slot], UsesThreads || needs_conversion ? StagingWarps : transfers);
      mbar_init(&barriers.empty[slot], 1);
    }
    if (slot < 2) {
      mbar_init(&barriers.logits[slot], 1);
      mbar_init(&barriers.probability_ready[slot], active_warps);
      mbar_init(&barriers.product[slot], 1);
    }
    mbar_init_fence();
  }

  template <typename Cache, bool FP8Query, int StageCount>
  static __device__ void load_prefix(const Params& p, const PageSource& map, SplitBarriers& barriers, BF16* ring,
                                     int request, int head, int begin, int first, int tiles) {
    const int lane = threadIdx.x % Warp;
    if (lane >= p.transfers) return;
    if (p.transfers == 1) {
      copy_prefix<Cache, FP8Query, StageCount, false, PageCopy::HeadTile>(p, map, barriers, ring, request, head,
                                                                         begin, first, tiles);
    } else if (map.row && p.page_copy == PageCopy::Interior) {
      copy_prefix<Cache, FP8Query, StageCount, true, PageCopy::Interior>(p, map, barriers, ring, request, head,
                                                                        begin, first, tiles);
    } else if (map.row) {
      copy_prefix<Cache, FP8Query, StageCount, true, PageCopy::Ragged>(p, map, barriers, ring, request, head,
                                                                     begin, first, tiles);
    } else if (p.page_copy == PageCopy::Gather) {
      copy_prefix<Cache, FP8Query, StageCount, true, PageCopy::Gather>(p, map, barriers, ring, request, head,
                                                                     begin, first, tiles);
    } else {
      copy_prefix<Cache, FP8Query, StageCount, true>(p, map, barriers, ring, request, head, begin, first, tiles);
    }
  }

  template <typename Cache, bool FP8Query, int StageCount, bool Fragmented, PageCopy Copy = PageCopy::Tile>
  static __device__ void copy_prefix(const Params& p, const PageSource& map, SplitBarriers& barriers, BF16* tiles_bf16,
                                     int request, int head, int begin, int first, int tiles) {
    const int height = Fragmented ? p.transfer_rows : Keys;
    const int row = Fragmented ? threadIdx.x % Warp * height : 0;
    const int* pages = p.table + request * p.table_stride;

    for (int tile = first; tile < tiles; ++tile) {
      const int token = (begin + tile) * Keys + row;
      const int limit = (begin + tile + 1) * Keys;
      const auto fragment = locate<Copy>(p, pages, token, head, limit);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int stage = 2 * tile + half, slot = stage % StageCount;
        if (stage >= StageCount) mbar_wait(&barriers.empty[slot], ((stage / StageCount) - 1) % 2);
        BF16* dst = tiles_bf16 + slot * Keys * Head;
        uint64_t* barrier = &barriers.full[slot];
        if constexpr (!std::is_same_v<Cache, BF16>) {
          if (!FP8Query || half == 1) {
            dst = raw_tile<FP8Query>(tiles_bf16, slot, tiles);
            barrier = &barriers.raw[slot];
          }
        }
        mbar_expect_tx(barrier, height * Head * sizeof(Cache));
        copy_rows<Cache, Copy>(p, map, dst + row * BoxChannels, barrier, half * Head, pages, token, head,
                               limit, fragment);
      }
    }
  }

  template <typename Cache, bool FP8Query, int StageCount, bool Clustered, bool HasAlignedWords>
  static __device__ void stage_prefix(const Params& p, SplitBarriers& barriers, BF16* ring, int request, int head,
                                      int begin, int tiles) {
    constexpr int RowsPerWarp = Keys / StagingWarps;
    // Limit live row addresses for clustered CTAs and the wider BF16 payload.
    constexpr int RowUnroll = !Clustered && !std::is_same_v<Cache, BF16> ? RowsPerWarp : RowsPerWarp / 2;
    constexpr int WordChannels = sizeof(uint32_t) / sizeof(Cache);
    const int lane = threadIdx.x % Warp, worker = threadIdx.x / Warp - ComputeWarps;
    const int* pages = p.table + request * p.table_stride;
    const Cache* cache = static_cast<const Cache*>(p.cache) + head * p.head_stride;

    for (int tile = 0; tile < tiles; ++tile) {
      const int stage = 2 * tile, slot = stage % StageCount;
      if (stage >= StageCount) {
        const int phase = (stage / StageCount - 1) % 2;
        mbar_wait(&barriers.empty[slot], phase);
        mbar_wait(&barriers.empty[slot + 1], phase);
      }
      BF16* keys = ring + slot * Keys * Head;
      BF16* values = keys + Keys * Head;
      const int start = (begin + tile) * Keys;

#pragma unroll RowUnroll
      for (int group = 0; group < RowsPerWarp; ++group) {
        const int row = group * StagingWarps + worker;
        const auto position = p.page.divmod(start + row);
        const Cache* src = cache + pages[position.div] * p.page_stride + position.mod * p.token_stride;
        if constexpr (HasAlignedWords) src = cuda::std::assume_aligned<alignof(uint32_t)>(src);

        // Adjacent lanes read adjacent words even when a row begins between naturally aligned words.
#pragma unroll
        for (int item = 0; item < Head / (Warp * WordChannels); ++item) {
          const int column = (item * Warp + lane) * WordChannels;
          uint32_t key, value;
          memcpy(&key, src + column, sizeof(key));
          memcpy(&value, src + Head + column, sizeof(value));
          const int offset = swizzled_offset<BF16>(row, column);
          if constexpr (std::is_same_v<Cache, BF16>) {
            *reinterpret_cast<uint32_t*>(keys + offset) = key;
            *reinterpret_cast<uint32_t*>(values + offset) = value;
          } else {
            if constexpr (FP8Query) {
              const int key_offset = swizzled_offset<Cache>(row, column);
              *reinterpret_cast<uint32_t*>(reinterpret_cast<Cache*>(keys) + key_offset) = key;
            } else {
              *reinterpret_cast<uint2*>(keys + offset) = widen_word(key);
            }
            *reinterpret_cast<uint2*>(values + offset) = widen_word(value);
          }
        }
      }

      fence_async_smem();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(&barriers.full[slot]);
        mbar_arrive(&barriers.full[slot + 1]);
      }
    }
  }

  template <bool FP8Query, int StageCount>
  static __device__ void issue_scores(SplitBarriers& barriers, uint32_t tmem, BF16* tiles_bf16, int tiles) {
    for (int tile = 0; tile < tiles; ++tile) {
      const int stage = tile * 2, slot = stage % StageCount, buffer = tile % 2;
      mbar_wait(&barriers.full[slot], stage / StageCount % 2);
      // A score buffer holds probabilities until the matching value product finishes.
      if (tile >= 2) mbar_wait(&barriers.product[buffer], (tile / 2 - 1) % 2);
      tc_fence_after();
      score_product<FP8Query>(tmem, tiles_bf16 + slot * Keys * Head, ScoreColumn + buffer * Keys,
                              &barriers.logits[buffer]);
      tc_commit(&barriers.empty[slot]);
    }
  }

  static __device__ void repeat_values(SplitBarriers& barriers, uint32_t tmem, const BF16* values, int repeats) {
    // The first tile's probabilities and values stay live for every identical prefix tile.
    mbar_wait(&barriers.full[1], 0);
    mbar_wait(&barriers.probability_ready[0], 0);
    tc_fence_after();

    for (int tile = 0; tile <= repeats; ++tile) {
      value_product(tmem, values, ScoreColumn, tile != 0);
    }
    tc_commit(&barriers.product[0]);
    mbar_wait(&barriers.product[0], 0);
  }

  template <int StageCount>
  static __device__ void issue_values(SplitBarriers& barriers, uint32_t tmem, BF16* tiles_bf16, int tiles) {
    for (int tile = 0; tile < tiles; ++tile) {
      const int stage = tile * 2 + 1, slot = stage % StageCount, buffer = tile % 2;
      mbar_wait(&barriers.full[slot], stage / StageCount % 2);
      mbar_wait(&barriers.probability_ready[buffer], tile / 2 % 2);
      tc_fence_after();
      value_product(tmem, tiles_bf16 + slot * Keys * Head, ScoreColumn + buffer * Keys, tile > 0);
      tc_commit(&barriers.product[buffer]);
      tc_commit(&barriers.empty[slot]);
    }
    mbar_wait(&barriers.product[(tiles - 1) % 2], (tiles - 1) / 2 % 2);
  }

  template <typename Cache, bool FP8Query, int StageCount, bool Clustered>
  static __device__ void expand_tiles(SplitBarriers& barriers, BF16* tiles_bf16, int tiles) {
    // Keep the conversion loop short while a clustered worker retains its request across splits.
    constexpr int ConversionUnroll = Clustered ? GroupsPerThread / 2 : GroupsPerThread;
    const int thread = threadIdx.x, lane = thread - ComputeWarps * Warp;

    for (int stage = FP8Query ? 1 : 0; stage < 2 * tiles; stage += FP8Query ? 2 : 1) {
      const int slot = stage % StageCount;
      mbar_wait(&barriers.raw[slot], stage / StageCount % 2);
      const Cache* raw = reinterpret_cast<const Cache*>(raw_tile<FP8Query>(tiles_bf16, slot, tiles));
      auto* dst = reinterpret_cast<ChannelGroup<BF16>*>(tiles_bf16 + slot * Keys * Head);
#pragma unroll ConversionUnroll
      for (int i = 0; i < GroupsPerThread; ++i) {
        const int index = lane + i * ConversionThreads, key = index / RowGroups, group = index % RowGroups;
        const int channel = group * Vector;
        const int src = swizzled_offset<Cache>(key, channel), target = swizzled_offset<BF16>(key, channel);
        dst[target / Vector] = load_channels<true>(raw + src);
      }
      fence_async_smem();
      __syncwarp();
      if (thread % Warp == 0) mbar_arrive(&barriers.full[slot]);
    }
  }

  template <bool FP8Query>
  static __device__ BF16* raw_tile(BF16* ring, int slot, int tiles) {
    constexpr int PackedTile = Keys * Head / sizeof(BF16);
    // Native FP8 values share the preceding key slot. Mixed packed tiles follow all prefetched widened pairs.
    if constexpr (FP8Query) return ring + slot * Keys * Head - PackedTile;
    return ring + 2 * min(QueryPrefetch, tiles) * Keys * Head + slot * PackedTile;
  }

  template <bool FP8Query>
  static __device__ void score_product(uint32_t tmem, const BF16* keys, int column, uint64_t* ready,
                                       int key_count = Keys) {
    const uint32_t base = smem_u32(keys);
    const unsigned columns = score_columns(key_count);
    const uint32_t instruction = (FP8Query ? FP8ScoreDesc : ScoreDesc) | ((columns / 8) << 17);
    if constexpr (FP8Query) {
#pragma unroll
      for (int k = 0; k < Head / (2 * Tile); ++k) {
        const uint64_t desc = sw128_desc(base + (k / 4) * BoxBytes + k % 4 * 2 * Tile, Tile);
        const uint32_t q = tmem + QueryColumn + k * (Tile / 2);
        mma_e4m3(tmem + column, q, desc, instruction, k > 0);
        mma_e4m3(tmem + column, q + Head / sizeof(uint32_t), desc, instruction, true);
      }
    } else {
#pragma unroll
      for (int k = 0; k < Head / Tile; ++k) {
        const uint64_t desc = sw128_desc(base + (k / 4) * BoxBytes + k % 4 * Tile * sizeof(BF16), Tile);
        tc_mma_ts(tmem + column, tmem + QueryColumn + k * (Tile / 2), desc, instruction, k > 0);
      }
    }
    tc_commit(ready);
  }

  static __device__ void mma_e4m3(uint32_t output, uint32_t query, uint64_t keys, uint32_t instruction,
                                  bool has_output) {
    asm volatile("{.reg .pred p; setp.ne.b32 p, %4, 0; "
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;}"
                 :: "r"(output), "r"(query), "l"(keys), "r"(instruction), "r"(int(has_output)) : "memory");
  }

  template <int Columns = Keys>
  static __device__ void softmax(SplitBarriers& barriers, float scale, uint32_t quadrant, int length, int start,
                                 bool has_output, float& peak, float& sum, int column = ScoreColumn,
                                 int prefix_tile = -1) {
    static_assert(Columns % 4 == 0);  // Each denominator step consumes two pairs of logits.
    const int thread = threadIdx.x;
    constexpr int LoadColumns = Columns % Warp ? Tile : Warp;
    uint32_t bits[Columns / LoadColumns][LoadColumns];
#pragma unroll
    for (int i = 0; i < Columns / LoadColumns; ++i) {
      if constexpr (LoadColumns == Tile) tc_ld_x16(quadrant + column + i * LoadColumns, bits[i]);
      else tc_ld_x32(quadrant + column + i * LoadColumns, bits[i]);
    }
    tc_wait_ld();
    const int limit = length - Rows + thread % Rows - start;
    float scores[Columns], peaks[4] = {peak, peak, peak, peak};
#pragma unroll
    for (int i = 0; i < Columns; ++i) {
      scores[i] = __uint_as_float(bits[i / LoadColumns][i % LoadColumns]) * scale;
    }
    if (prefix_tile < 0 && limit < Columns - 1) {
#pragma unroll
      for (int i = 0; i < Columns; ++i) {
        if (i > limit) scores[i] = -CUDART_INF_F;
      }
    }
#pragma unroll
    for (int i = 0; i < Columns; ++i) peaks[i % 4] = fmaxf(peaks[i % 4], scores[i]);
    const float maximum = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    const bool changes_peak = maximum > peak + MaxGrowth;
    const float factor = changes_peak && peak != -CUDART_INF_F ? expf(peak - maximum) : 1.f;
    if (changes_peak) peak = maximum;

    if (has_output && __any_sync(0xffffffff, factor != 1.f)) {
      if (prefix_tile > 0) {
        mbar_wait(&barriers.product[(prefix_tile - 1) % 2], ((prefix_tile - 1) / 2) % 2);
        tc_fence_after();
      }
#pragma unroll 1
      for (int ch = 0; ch < Head; ch += Warp) {
        uint32_t values[Warp];
        tc_ld_x32(quadrant + ch, values);
        tc_wait_ld();
#pragma unroll
        for (int i = 0; i < Warp; ++i) values[i] = __float_as_uint(__uint_as_float(values[i]) * factor);
        tc_st_x32(quadrant + ch, values);
      }
    }
    const float offset = peak == -CUDART_INF_F ? CUDART_INF_F : peak;
    float sums[4]{};
    uint32_t probability[Columns / 2];
#pragma unroll
    for (int i = 0; i < Columns / 2; ++i) {
      const float a = expf(scores[2 * i] - offset);
      const float b = expf(scores[2 * i + 1] - offset);
      const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
      probability[i] = reinterpret_cast<const uint32_t&>(pair);
      sums[i % 4] += a + b;
    }
    sum = fmaf(sum, factor, (sums[0] + sums[1]) + (sums[2] + sums[3]));
    if constexpr (LoadColumns == Tile) {
#pragma unroll
      for (int word = 0; word < Columns / 2; word += Tile / 2) {
        const auto* group = probability + word;
        asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                     :: "r"(quadrant + column + word), "r"(group[0]), "r"(group[1]), "r"(group[2]), "r"(group[3]),
                        "r"(group[4]), "r"(group[5]), "r"(group[6]), "r"(group[7]) : "memory");
      }
    } else if constexpr (Columns == ShortKeys) {
      tc_st_x16(quadrant + column, probability);
    } else {
      tc_st_x32(quadrant + column, probability);
    }
    tc_wait_st();
  }

  template <bool IsEdge = false>
  static __device__ void value_product(uint32_t tmem, const BF16* values, int column, bool has_output,
                                       int keys = Keys) {
    const uint32_t base = smem_u32(values);
#pragma unroll
    for (int k = 0; k < Keys / Tile; ++k) {
      if constexpr (IsEdge) {
        if (k * Tile >= keys) break;
      }
      const uint32_t probability = tmem + column + k * (Tile / 2);
      const uint32_t v = base + k * Tile * BoxChannels * sizeof(BF16);
      tc_mma_ts(tmem, probability, sw128_desc(v, BoxBytes), ValueDesc, has_output || k != 0);
    }
  }

  static __device__ void restore_edges(const Storage& sm, uint32_t quadrant, int length, int start) {
    static_assert(Rows == 8);  // Seven consecutive causal values span at most four packed probability words.
    const int keys = length - start;
    const int edge_start = keys - Rows + 1, first = max(0, edge_start);
    const int end = min(Keys, edge_start + int(threadIdx.x) % Rows);
    const int word = min(first / 2, (score_columns(keys) - Rows) / 2);
    uint4 weights;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(weights.x), "=r"(weights.y), "=r"(weights.z), "=r"(weights.w)
                 : "r"(quadrant + ScoreColumn + word) : "memory");
    tc_wait_ld();

#pragma unroll 1
    for (int ch = 0; ch < Head; ch += Warp) {
      uint32_t values[Warp];
      tc_ld_x32(quadrant + ch, values);
      tc_wait_ld();
      // Restore a nonfinite value only where the row included its token.
      for (int n = first; n < end; ++n) {
        const int index = n / 2 - word;
        const uint32_t pair = index < 2 ? (index == 0 ? weights.x : weights.y) : (index == 2 ? weights.z : weights.w);
        const auto bits = static_cast<unsigned short>((n & 1) ? pair >> (sizeof(BF16) * CHAR_BIT) : pair);
        const float prob = __bfloat162float(__ushort_as_bfloat16(bits));
#pragma unroll
        for (int i = 0; i < Warp; ++i) {
          const float v = __bfloat162float(sm.edge[n - edge_start][ch + i]);
          if (!isfinite(v)) values[i] = __float_as_uint(fmaf(prob, v, __uint_as_float(values[i])));
        }
      }
      tc_st_x32(quadrant + ch, values);
    }
    tc_wait_st();
  }

  static __device__ void store(const Params& p, Storage& sm, SharedOutput& output, uint32_t quadrant, int request,
                               int head_base, int rows, int length, int row_mask, int count, int pieces, int split,
                               int rank, int first_rank, bool releases_tmem) {
    const int thread = threadIdx.x, warp = thread / Warp;
    if (warp * Warp < rows) {
#pragma unroll 1
      for (int channel = 0; channel < Head; channel += Warp) {
        uint32_t bits[Warp];
        tc_ld_x32(quadrant + channel, bits);
        tc_wait_ld();
        if (thread < rows) {
#pragma unroll
          for (int i = 0; i < Warp / 4; ++i) {
            output.data[thread][channel / 4 + i] = make_float4(__uint_as_float(bits[4 * i]),
                __uint_as_float(bits[4 * i + 1]), __uint_as_float(bits[4 * i + 2]), __uint_as_float(bits[4 * i + 3]));
          }
        }
      }
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    // The query remains in tensor memory while this cluster has more splits of the same request.
    if (releases_tmem && warp == 0) tc_dealloc(sm.tmem, TmemColumns);
    const auto cluster = cooperative_groups::this_cluster();
    if (pieces > 1) cluster.sync();
    const int shift = __ffs(pieces) - 1;
    const int row_count = rows >> shift;

    for (int item = thread; item < row_count * (Head / 4); item += blockDim.x) {
      const int row = ((item / (Head / 4)) << shift) + rank, vector = item % (Head / 4);
      if (!(row_mask & (1 << (row % Rows)))) continue;
      const int token = request * Rows + row % Rows, head = head_base + row / Rows;
      float maximum, sum;
      float4 value;
      if (pieces == 1) {
        maximum = sm.maximum[row];
        sum = sm.sum[row];
        value = output.data[row][vector];
      } else if (pieces == Pair) {
        value = reduce<Pair>(sm, output, row, vector, first_rank, maximum, sum);
      } else {
        value = reduce<Cluster>(sm, output, row, vector, first_rank, maximum, sum);
      }
      if (count == 1) {
        const bool has_keys = length - Rows + row % Rows >= 0;
        const float inv = has_keys ? 1.f / sum : 0.f;
        float2 low = __fmul2_rn(make_float2(value.x, value.y), make_float2(inv, inv));
        float2 high = __fmul2_rn(make_float2(value.z, value.w), make_float2(inv, inv));
        if (p.value_scale) {
          const float gain = *p.value_scale;
          low = __fmul2_rn(low, make_float2(gain, gain));
          high = __fmul2_rn(high, make_float2(gain, gain));
        }
        BF16* dst = p.output + token * p.o_token + head * p.o_head + vector * 4;
        const __nv_bfloat162 a = has_keys ? __float22bfloat162_rn(low) : __float2bfloat162_rn(0.f);
        const __nv_bfloat162 b = has_keys ? __float22bfloat162_rn(high) : __float2bfloat162_rn(0.f);
        if (reinterpret_cast<uintptr_t>(dst) % alignof(uint2) == 0) {
          const __nv_bfloat162 pairs[] = {a, b};
          memcpy(cuda::std::assume_aligned<alignof(uint2)>(dst), pairs, sizeof(pairs));
        } else {
          dst[0] = a.x;
          dst[1] = a.y;
          dst[2] = b.x;
          dst[3] = b.y;
        }
      } else {
        float* dst = partial(p, token, head, split);
        if (reinterpret_cast<uintptr_t>(dst) % alignof(float4) == 0) {
          memcpy(cuda::std::assume_aligned<alignof(float4)>(dst + vector * 4), &value, sizeof(value));
        } else {
          dst[vector * 4] = value.x;
          dst[vector * 4 + 1] = value.y;
          dst[vector * 4 + 2] = value.z;
          dst[vector * 4 + 3] = value.w;
        }
        if (vector == 0) {
          dst[Head] = maximum;
          dst[Head + 1] = sum;
        }
      }
    }
    if (pieces > 1) cluster.sync();
    else if (!releases_tmem) __syncthreads();  // The next split reuses the local output buffer.
  }

  template <int Pieces>
  static __device__ float4 reduce(const Storage& sm, const SharedOutput& output, int row, int vector, int first_rank,
                                  float& maximum, float& sum) {
    const auto cluster = cooperative_groups::this_cluster();
    const int lane = threadIdx.x % Warp;
    const auto* peer = cluster.map_shared_rank(&sm, first_rank + lane % Pieces);
    const float local_maximum = peer->maximum[row], local_sum = peer->sum[row];
    maximum = local_maximum;

    for (int offset = Pieces / 2; offset; offset /= 2) {
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    }
    const float factor = local_maximum == -CUDART_INF_F ? 0.f : expf(local_maximum - maximum);
    float2 low{}, high{};
    sum = 0.f;

#pragma unroll
    for (int i = 0; i < Pieces; ++i) {
      const float weight = __shfl_sync(0xffffffff, factor, i);
      const float4 part = cluster.map_shared_rank(output.data[row], first_rank + i)[vector];
      low = __ffma2_rn(make_float2(part.x, part.y), make_float2(weight, weight), low);
      high = __ffma2_rn(make_float2(part.z, part.w), make_float2(weight, weight), high);
      sum = fmaf(weight, __shfl_sync(0xffffffff, local_sum, i), sum);
    }
    return make_float4(low.x, low.y, high.x, high.y);
  }

  template <bool Aligned = false, typename Cache>
  static __device__ ChannelGroup<Cache> read_vector(const Cache* source) {
    ChannelGroup<Cache> input;
    if (Aligned || reinterpret_cast<uintptr_t>(source) % alignof(ChannelGroup<Cache>) == 0) {
      memcpy(&input, cuda::std::assume_aligned<alignof(ChannelGroup<Cache>)>(source), sizeof(input));
    } else {
#pragma unroll
      for (int i = 0; i < Vector; ++i) input.data[i] = source[i];
    }
    return input;
  }

  template <bool Aligned = false, typename Cache>
  static __device__ ChannelGroup<BF16> load_channels(const Cache* source) {
    if constexpr (std::is_same_v<Cache, BF16>) {
      return read_vector<Aligned>(source);
    } else {
      static_assert(Vector * sizeof(Cache) == sizeof(uint2));
      uint2 words;
      if (Aligned || reinterpret_cast<uintptr_t>(source) % alignof(uint2) == 0) {
        words = *reinterpret_cast<const uint2*>(source);
      } else {
        memcpy(&words, source, sizeof(words));
      }
      ChannelGroup<BF16> group;
      auto* halves = reinterpret_cast<uint2*>(&group);
      halves[0] = widen_word(words.x);
      halves[1] = widen_word(words.y);
      return group;
    }
  }

  static __device__ uint2 widen_word(uint32_t word) {
    constexpr int PairBits = sizeof(__nv_fp8x2_storage_t) * CHAR_BIT;
    const auto low = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word), __NV_E4M3);
    const auto high = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(word >> PairBits), __NV_E4M3);
    const auto a = __float22bfloat162_rn(__half22float2(__half2(low)));
    const auto b = __float22bfloat162_rn(__half22float2(__half2(high)));
    return make_uint2(reinterpret_cast<const uint32_t&>(a), reinterpret_cast<const uint32_t&>(b));
  }

  template <typename Cache, bool FP8Query>
  static __device__ bool stage_edge(const Params& p, const PageSource& map, Storage& sm, uint64_t* edge_ready,
                                    unsigned char* ring,
                                    int request, int head, int length, int start, int phase) {
    constexpr bool IsBF16 = std::is_same_v<Cache, BF16>;
    constexpr bool NeedsKeys = !IsBF16 && !FP8Query;
    auto& scratch = *reinterpret_cast<TileData*>(ring);
    BF16* key_stage = NeedsKeys ? reinterpret_cast<BF16*>(ring + sizeof(TileData)) : scratch.keys;
    BF16* value_stage = IsBF16 ? scratch.values : key_stage + Keys * Head / 2;
    const int columns = score_columns(length - start);
    const int row = threadIdx.x * p.transfer_rows;
    if (threadIdx.x < p.transfers && row < columns) {
      const int token = start + row;
      mbar_expect_tx(edge_ready, 2 * p.transfer_rows * Head * sizeof(Cache));
      const int* pages = p.table + request * p.table_stride;
      if (map.row && p.page_copy == PageCopy::Interior) {
        load_edge<Cache, PageCopy::Interior>(p, map, edge_ready, pages, key_stage, value_stage,
                                             row, token, head, length);
      } else if (map.row) {
        load_edge<Cache, PageCopy::Ragged>(p, map, edge_ready, pages, key_stage, value_stage,
                                           row, token, head, length);
      } else if (p.page_copy == PageCopy::Gather) {
        load_edge<Cache, PageCopy::Gather>(p, map, edge_ready, pages, key_stage, value_stage,
                                           row, token, head, length);
      } else if (p.page_copy == PageCopy::HeadTile) {
        load_edge<Cache, PageCopy::HeadTile>(p, map, edge_ready, pages, key_stage, value_stage,
                                             row, token, head, length);
      } else {
        load_edge<Cache, PageCopy::Tile>(p, map, edge_ready, pages, key_stage, value_stage,
                                         row, token, head, length);
      }
    } else if (threadIdx.x < p.transfers) {
      mbar_arrive(edge_ready);
    }

    mbar_wait(edge_ready, phase);
    tc_fence_after();
    // Ready key tiles can feed QK while the other warps prepare the causal values.
    if (!NeedsKeys && threadIdx.x == 0) {
      score_product<FP8Query>(sm.tmem, scratch.keys, ScoreColumn, &sm.ready, length - start);
    }

    // When QK reads the mapped keys directly, its softmax warps can consume logits during value staging.
    constexpr int FirstValueWarp = NeedsKeys ? 0 : LoaderWarp;
    const int worker = int(threadIdx.x) / Warp - FirstValueWarp;
    if (worker < 0) return false;
    const int workers = blockDim.x / Warp - FirstValueWarp;
    const int edge_start = length - Rows + 1;
    const int first_key = IsBF16 ? max(0, edge_start - start) : 0;
    const int channel = threadIdx.x % Warp * Vector;
    bool has_nonfinite = false;

    for (int key = first_key + worker; key < columns; key += workers) {
      if constexpr (NeedsKeys) {
        const auto* source = reinterpret_cast<const Cache*>(key_stage) + swizzled_offset<Cache>(key, channel);
        *reinterpret_cast<ChannelGroup<BF16>*>(&scratch.keys[swizzled_offset<BF16>(key, channel)]) =
            load_channels<true>(source);
      }
      ChannelGroup<BF16> values{};
      const int token = start + key;
      if (token < length) {
        const auto* source = reinterpret_cast<const Cache*>(value_stage) + swizzled_offset<Cache>(key, channel);
        values = load_channels<true>(source);
        if (token >= edge_start) has_nonfinite |= save_edge(sm, values, token - edge_start, channel);
      }
      *reinterpret_cast<ChannelGroup<BF16>*>(&scratch.values[swizzled_offset<BF16>(key, channel)]) = values;
    }
    return has_nonfinite;
  }

  template <typename Cache, bool FP8Query>
  static __device__ bool stage(const Params& p, Storage& sm, TileData& scratch, int request, int head,
                               int length, int start) {
    const int channel = threadIdx.x % Warp * Vector;
    const int columns = score_columns(length - start);
    bool has_nonfinite = false;

#pragma unroll
    for (int key = threadIdx.x / Warp; key < columns; key += blockDim.x / Warp) {
      const int token = start + key;
      ChannelGroup<BF16> keys{}, values{};
      ChannelGroup<Cache> codes{};
      if (token < length) {
        const auto position = p.page.divmod(token);
        const int page = p.table[request * p.table_stride + position.div];
        const int64_t row = page * p.page_stride + head * p.head_stride + position.mod * p.token_stride;
        const Cache* source = static_cast<const Cache*>(p.cache) + row + channel;
        if constexpr (FP8Query) codes = read_vector(source);
        else keys = load_channels(source);
        values = load_channels(source + Head);

        if (token > length - Rows) has_nonfinite |= save_edge(sm, values, token - length + Rows - 1, channel);
      }
      const int swizzle = swizzled_offset<BF16>(key, channel);
      if constexpr (FP8Query) {
        const int index = swizzled_offset<Cache>(key, channel);
        *reinterpret_cast<ChannelGroup<Cache>*>(reinterpret_cast<Cache*>(scratch.keys) + index) = codes;
      } else {
        *reinterpret_cast<ChannelGroup<BF16>*>(&scratch.keys[swizzle]) = keys;
      }
      *reinterpret_cast<ChannelGroup<BF16>*>(&scratch.values[swizzle]) = values;
    }
    return has_nonfinite;
  }

  template <typename Cache, PageCopy Copy>
  static __device__ void load_edge(const Params& p, const PageSource& map, uint64_t* edge_ready, const int* pages,
                                   BF16* keys, BF16* values, int row, int token, int head, int length) {
    const auto fragment = locate<Copy>(p, pages, token, head, length);
    copy_rows<Cache, Copy>(p, map, keys + row * BoxChannels, edge_ready, 0, pages, token, head, length, fragment);
    copy_rows<Cache, Copy>(p, map, values + row * BoxChannels, edge_ready, Head,
                           pages, token, head, length, fragment);
  }

  template <PageCopy Copy>
  static __device__ PageFragment locate(const Params& p, const int* pages, int token, int head, int limit) {
    if constexpr (Copy == PageCopy::Interior) {
      const int origin = token & ~p.interior_mask;
      const auto position = p.page.divmod(origin);
      if (position.mod < p.page.divisor - p.interior_mask && origin < limit - p.interior_mask) {
        const int page = p.page_stride ? pages[position.div] : 0;
        return {make_int4(position.mod, p.head_stride ? head : 0, page, 0), true};
      }
      return {coordinates<true>(p, pages, token, head, limit), false};
    }
    return {coordinates<Copy == PageCopy::Gather>(p, pages, token, head, limit), false};
  }

  template <typename Cache, PageCopy Copy>
  static __device__ void copy_rows(const Params& p, const PageSource& map, BF16* dst, uint64_t* barrier, int channel,
                                   const int* pages, int token, int head, int limit, PageFragment fragment) {
    const int4 coords = fragment.coordinates;
    if constexpr (Copy == PageCopy::Interior) {
      // Four-row producers share one rectangular transfer when their whole group is on the same page.
      if (fragment.uses_interior) {
        if ((token & p.interior_mask) == 0) load_tile<Cache, PageCopy::Tile>(map.tile, dst, barrier, channel, coords);
      } else {
        load_tile<Cache, PageCopy::Gather>(*map.row, dst, barrier, channel, coords);
      }
      return;
    }
    if constexpr (Copy == PageCopy::Ragged) {
      // A row group crossing a page end needs independent physical page coordinates.
      if (coords.x > int(p.page.divisor) - GatherRows) {
#pragma unroll 1
        for (int i = 0; i < GatherRows; ++i) {
          const auto row = coordinates<false>(p, pages, token + i, head, limit);
          load_tile<Cache, PageCopy::Tile>(*map.row, dst + i * BoxChannels, barrier, channel, row);
        }
        return;
      }
    }
    load_tile<Cache, Copy>(map.tile, dst, barrier, channel, coords);
  }

  template <bool Gather>
  static __device__ int4 coordinates(const Params& p, const int* pages, int token, int head, int limit) {
    // Masked rows borrow the last mapped page so a tight table never needs a padding entry.
    if constexpr (Gather) {
      int rows[GatherRows];
#pragma unroll
      for (int i = 0; i < GatherRows; ++i) {
        const auto position = p.page.divmod(min(token + i, limit - 1));
        rows[i] = pages[position.div] * p.gather.page + head * p.gather.head + position.mod * p.gather.token;
      }
      return make_int4(rows[0], rows[1], rows[2], rows[3]);
    } else {
      const int source = min(token, limit - 1);
      const int block = p.page.divisor == Keys ? source / Keys : p.page.div(source);
      const int offset = p.page.divisor == Keys ? token % Keys : p.page.mod(token);
      return make_int4(offset, p.head_stride ? head : 0, p.page_stride ? pages[block] : 0, 0);
    }
  }

  template <typename Cache, PageCopy Copy>
  static __device__ void load_tile(const CUtensorMap& map, BF16* dst, uint64_t* barrier, int channel, int4 coords) {
    constexpr int Columns = BoxChannels * sizeof(BF16) / sizeof(Cache);
    if constexpr (Copy == PageCopy::HeadTile) {
      asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                   "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                   :: "r"(smem_u32(dst)), "l"(&map), "r"(0), "r"(coords.x), "r"(coords.y), "r"(coords.z),
                      "r"(channel / Columns), "r"(smem_u32(barrier)), "l"(l2_evict_first()) : "memory");
    } else {
#pragma unroll
      for (int box = 0; box < Head / Columns; ++box) {
        const uint32_t address = smem_u32(dst + box * Keys * BoxChannels);
        if constexpr (Copy == PageCopy::Gather) {
          asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
                       "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                       :: "r"(address), "l"(&map), "r"(channel + box * Columns), "r"(coords.x), "r"(coords.y),
                          "r"(coords.z), "r"(coords.w), "r"(smem_u32(barrier)) : "memory");
        } else {
          tma_load_4d(address, &map, channel + box * Columns, coords.x, coords.y, coords.z, barrier, l2_evict_first());
        }
      }
    }
  }

  static __device__ bool save_edge(Storage& sm, ChannelGroup<BF16>& values, int edge, int channel) {
    *reinterpret_cast<ChannelGroup<BF16>*>(&sm.edge[edge][channel]) = values;
    bool has_nonfinite = false;

#pragma unroll
    for (int i = 0; i < Vector; ++i) {
      if (!isfinite(__bfloat162float(values.data[i]))) {
        has_nonfinite = true;
        values.data[i] = __float2bfloat16_rn(0.f);
      }
    }
    return has_nonfinite;
  }

  template <typename T>
  static __device__ int swizzled_offset(int key, int channel) {
    constexpr int Columns = BoxChannels * sizeof(BF16) / sizeof(T), Atom = SwizzleAtom / sizeof(T);
    return channel / Columns * (Keys * Columns) + key * Columns +
           ((channel % Columns) ^ (key % (Columns / Atom) * Atom));
  }

  static __device__ int score_columns(int keys) {
    return min(Keys, ((keys - 1) / Tile + 1) * Tile);
  }

  // Increase the reduction width only when the visible keys start a new tile.
  static __host__ __device__ int cluster_width(int64_t length) {
    return length <= DirectTokens ? 1 : (length <= DirectTokens * Pair ? Pair : Cluster);
  }

  static __host__ __device__ int split_count(int64_t length) {
    return int(max(int64_t(1), min(int64_t(Splits), (length + SplitTokens - 1) / SplitTokens)));
  }

  static __device__ bool shares_split(int length, int previous_length, int split) {
    const int count = split_count(length);
    if (count != split_count(previous_length) || split >= count) return false;

    // Removing the newest tile subtracts the cut index from each division's numerator.
    const int tiles = 1 + (length - 1) / Keys;
    return tiles * split % count >= split && tiles * (split + 1) % count >= split + 1;
  }

  static __device__ float* partial(const Params& p, int token, int head, int split) {
    return p.partials + ((int64_t(token) * p.query_heads + head) * p.workspace_splits + split) * (Head + Stats);
  }
};

template <typename Query, typename Cache, RequestLength Length, typename Maps, typename Params>
__global__ void __launch_bounds__(VerifyAttentionTP1::MaxThreads, 1)
verify_pages(const __grid_constant__ Maps map, Params params) {
  if constexpr (std::is_base_of_v<ThreadPages, Maps>) {
    VerifyAttentionTP1::attend<Query, Cache, Length>(map, params);
  } else if constexpr (std::is_same_v<Maps, CUtensorMap>) {
    VerifyAttentionTP1::attend<Query, Cache, Length>(PageSource{map, nullptr}, params);
  } else {
    VerifyAttentionTP1::attend<Query, Cache, Length>(PageSource{map.tile, &map.row}, params);
  }
}

template <typename Params>
__global__ void merge_pages(Params params) {
  VerifyAttentionTP1::merge(params);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("verify_attn_tp1(Tensor query, Tensor cache, Tensor block_table, Tensor seq_lens, Tensor(a!) output, "
        "Tensor(b!)? partials, float scale, Tensor? query_scale=None, Tensor? key_scale=None, "
        "Tensor? value_scale=None) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("verify_attn_tp1", &VerifyAttentionTP1::run); }

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, Meta, m) { m.impl("verify_attn_tp1", &VerifyAttentionTP1::check); }
