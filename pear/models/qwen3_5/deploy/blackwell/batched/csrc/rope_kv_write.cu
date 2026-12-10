#include <ATen/core/Tensor.h>
#include <ATen/cuda/detail/IntegerDivider.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <cuda/std/memory>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <optional>

#include "sync.cuh"

namespace {

enum class RotaryLayout { Strided, Text, Gathered, Compact, Wide, Split, StridedSplit, Partial };
enum class HeadLayout { Warp, Grouped, GroupedQueries };

template <typename Cache, typename Query, RotaryLayout Layout, HeadLayout Group, bool CopiesGate, typename Params>
__global__ void rope_kv_kernel(Params params);

class RopeKVWrite {
  static constexpr int Head = 256;        // Channels in a full-attention head.
  static constexpr int Warp = 32;         // Lanes reducing a head's squared norm.
  static constexpr int WarpsPerCTA = 4;   // Warps sharing a block of rotary heads or tokens.
  static constexpr int GridExtent = 65535;  // Maximum tile count along the short CUDA grid axes.
  static constexpr int Axes = 3;          // Interleaved temporal, height and width coordinates.
  static constexpr int RotaryPairs = 32;  // Contiguous frequency pairs in a vectorized rotary head.
  static_assert(RotaryPairs == Warp);  // Each lane gathers one frequency of a full text row.
  static constexpr int HeadsPerWarp = 4;  // Independent aligned rotary heads in a warp.
  static constexpr int WideHeads = 2;  // Half-warps rotating a wider prefix per head.
  static_assert(2 * RotaryPairs <= Head / HeadsPerWarp);  // Both rotary halves fit in one subgroup's first vectors.
  static constexpr int GroupedRows = 512;  // Minimum batch size for grouping heads within a warp.
  static constexpr int TokenMajorRows = 32768;  // Long inputs visit adjacent head groups within each token tile.
  static constexpr int Vector = Head / Warp;  // Adjacent channels per lane.

  template <typename T>
  struct alignas(Vector * sizeof(T)) Channels {
    T data[Vector];
  };
  using BF16 = __nv_bfloat16;

 public:
  struct PageLayout {
    int64_t size;
    at::cuda::detail::IntDivider<unsigned> divider{};

    explicit PageLayout(const at::Tensor& cache) : size(cache.size(2)) {
      // The fast divider accepts nonnegative signed 32-bit slot indices and divisors.
      if (size <= INT_MAX && cache.size(0) <= (int64_t(INT_MAX) + 1) / size) divider = {unsigned(size)};
    }
  };

  struct Scale {
    const float* values;
    int stride;

    static Scale of(const std::optional<at::Tensor>& tensor) {
      return {tensor ? tensor->data_ptr<float>() : nullptr, tensor && tensor->numel() != 1};
    }

    __device__ float get(int head) const { return values ? values[head * stride] : 1.f; }
  };

  struct Params {
    const BF16 *qkv, *q_weight, *k_weight;
    const float* trig;
    const int64_t *positions, *slots;
    void *cache, *query;
    BF16* gate;
    int64_t tokens, input_stride, axis_stride, position_stride, trig_stride;
    int64_t page_stride, head_stride, token_stride, slot_count;
    PageLayout page;
    int query_heads, kv_heads, half_rotary, height_end, width_end;
    float eps;
    bool has_aligned_angles;
    Scale query_scale, key_scale, value_scale;
  };

  static void run(const at::Tensor& qkv, const at::Tensor& q_weight, const at::Tensor& k_weight,
                  const at::Tensor& cos_sin, const at::Tensor& positions, const at::Tensor& slots,
                  const at::Tensor& cache, const at::Tensor& query, const std::optional<at::Tensor>& gate, double eps,
                  int64_t section_h, int64_t section_w, const std::optional<at::Tensor>& query_scale,
                    const std::optional<at::Tensor>& key_scale, const std::optional<at::Tensor>& value_scale) {
    check(qkv, q_weight, k_weight, cos_sin, positions, slots, cache, query, gate, eps, section_h, section_w,
          query_scale, key_scale, value_scale);
    const c10::cuda::CUDAGuard guard(qkv.device());
    const auto tokens = query.size(0), heads = query.size(1), kv_heads = cache.size(1);
    if (!tokens) return;

    const int frequencies = cos_sin.size(1) / 2;
    // Only frequencies in the rotary row can select a spatial position.
    const auto section_end = [frequencies](int64_t count) {
      return Axes * int(std::clamp<int64_t>(count, 0, frequencies));
    };
    auto* gate_output = gate ? static_cast<BF16*>(gate->data_ptr()) : nullptr;
    bool has_rotary_vectors = qkv.stride(0) % Vector == 0 &&
        reinterpret_cast<uintptr_t>(gate_output) % alignof(Channels<BF16>) == 0;

    for (const auto* tensor : {&qkv, &q_weight, &k_weight, &query}) {
      has_rotary_vectors = has_rotary_vectors &&
          reinterpret_cast<uintptr_t>(tensor->data_ptr()) % (Vector * tensor->element_size()) == 0;
    }

    const bool has_aligned_angles = cos_sin.stride(0) % Vector == 0 &&
        reinterpret_cast<uintptr_t>(cos_sin.data_ptr()) % alignof(Channels<float>) == 0;
    const bool has_cache_vectors = reinterpret_cast<uintptr_t>(cache.data_ptr()) % (Vector * cache.element_size()) == 0 &&
        cache.stride(0) % Vector == 0 && cache.stride(1) % Vector == 0 && cache.stride(2) % Vector == 0;
    const bool uses_half_warps = frequencies % Vector != 0 || frequencies > RotaryPairs;
    const int group_heads = uses_half_warps ? WideHeads : HeadsPerWarp;
    const auto total_heads = heads + kv_heads;
    const auto head_groups = has_cache_vectors ? (total_heads + group_heads - 1) / group_heads
                                               : (heads + group_heads - 1) / group_heads + kv_heads;
    const bool has_token_group = tokens >= GroupedRows && head_groups <= GridExtent;
    const Params params{
        static_cast<const BF16*>(qkv.data_ptr()), static_cast<const BF16*>(q_weight.data_ptr()),
        static_cast<const BF16*>(k_weight.data_ptr()), cos_sin.data_ptr<float>(), positions.data_ptr<int64_t>(),
        slots.data_ptr<int64_t>(), cache.data_ptr(), query.data_ptr(),
        gate_output, tokens, qkv.stride(0), positions.dim() == 1 ? 0 : positions.stride(0),
        positions.stride(-1), cos_sin.stride(0), cache.stride(0), cache.stride(1), cache.stride(2), slots.numel(),
        PageLayout(cache), int(heads), int(kv_heads), frequencies, section_end(section_h), section_end(section_w),
        float(eps), has_aligned_angles, Scale::of(query_scale), Scale::of(key_scale), Scale::of(value_scale)};
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    if (has_token_group) {
      const auto tiles = (tokens + WarpsPerCTA - 1) / WarpsPerCTA;
      const auto stripe = tokens < TokenMajorRows ? tiles : (tiles + GridExtent - 1) / GridExtent;
      config.gridDim = dim3(stripe, head_groups, (tiles + stripe - 1) / stripe);
    } else {
      const auto tiles = (total_heads + WarpsPerCTA - 1) / WarpsPerCTA;
      const auto planes = (tiles + GridExtent - 1) / GridExtent;
      config.gridDim = dim3(tokens, (tiles + planes - 1) / planes, planes);
    }
    config.blockDim = dim3(Warp, WarpsPerCTA);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &attribute;
    config.numAttrs = 1;

    const auto grouped_layout = has_cache_vectors ? HeadLayout::Grouped : HeadLayout::GroupedQueries;
    const auto group = has_token_group ? grouped_layout : HeadLayout::Warp;
    if (cache.scalar_type() == at::kBFloat16) {
      launch<BF16, BF16>(config, params, has_rotary_vectors, group);
    } else if (query.scalar_type() == at::kBFloat16) {
      launch<__nv_fp8_e4m3, BF16>(config, params, has_rotary_vectors, group);
    } else {
      launch<__nv_fp8_e4m3, __nv_fp8_e4m3>(config, params, has_rotary_vectors, group);
    }
  }

  static void check(const at::Tensor& qkv, const at::Tensor& q_weight, const at::Tensor& k_weight,
                    const at::Tensor& cos_sin, const at::Tensor& positions, const at::Tensor& slots,
                    const at::Tensor& cache, const at::Tensor& query, const std::optional<at::Tensor>& gate, double,
                    int64_t, int64_t, const std::optional<at::Tensor>& query_scale,
                    const std::optional<at::Tensor>& key_scale, const std::optional<at::Tensor>& value_scale) {
    for (const auto* tensor : {&q_weight, &k_weight, &cos_sin, &positions, &slots,
                               &cache, &query}) {
      TORCH_CHECK(tensor->device() == qkv.device(), "rope_kv_write expects tensors on one CUDA device");
    }
    TORCH_CHECK(query.dim() == 3 && query.size(2) == Head && query.size(1) > 0 && query.is_contiguous(),
                "expected contiguous [tokens, heads, dim] queries");
    if (gate) {
      TORCH_CHECK(gate->device() == qkv.device() && gate->sizes() == query.sizes() && gate->is_contiguous() &&
                  gate->scalar_type() == at::kBFloat16, "expected a contiguous BF16 gate matching the query");
    }
    TORCH_CHECK(cache.dim() == 4 && cache.size(1) > 0 && cache.size(2) > 0 && cache.size(3) == 2 * Head &&
                cache.stride(3) == 1, "expected HND cache with adjacent key and value");
    const auto tokens = query.size(0), heads = query.size(1), kv_heads = cache.size(1);
    for (const auto* scale : {&query_scale, &key_scale, &value_scale}) {
      if (!*scale) continue;
      const auto& tensor = **scale;
      TORCH_CHECK(tensor.device() == qkv.device() && tensor.scalar_type() == at::kFloat && tensor.is_contiguous() &&
                  (tensor.numel() == 1 || tensor.numel() == kv_heads), "expected one FP32 scale per tensor or KV head");
    }
    TORCH_CHECK(!query_scale || (query.scalar_type() == at::kFloat8_e4m3fn && heads % kv_heads == 0),
                "scaled E4M3 queries must form complete KV head groups");
    TORCH_CHECK((!key_scale && !value_scale) || cache.scalar_type() == at::kFloat8_e4m3fn,
                "cache scales require E4M3 pages");
    TORCH_CHECK(qkv.sizes() == at::IntArrayRef({tokens, 2 * (heads + kv_heads) * Head}) && qkv.stride(1) == 1,
                "expected packed Q/gate, K and V projections");
    TORCH_CHECK(qkv.scalar_type() == at::kBFloat16, "expected BF16 projections");
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 ||
                (query.scalar_type() == at::kFloat8_e4m3fn && cache.scalar_type() == at::kFloat8_e4m3fn),
                "expected BF16 queries or E4M3 queries for an E4M3 cache");
    for (const auto* weight : {&q_weight, &k_weight}) {
      TORCH_CHECK(weight->scalar_type() == at::kBFloat16 && weight->sizes() == at::IntArrayRef({Head}) &&
                  weight->is_contiguous(), "expected one contiguous BF16 norm weight per channel");
    }
    TORCH_CHECK(cos_sin.dim() == 2 && cos_sin.scalar_type() == at::kFloat && cos_sin.stride(1) == 1 &&
                cos_sin.size(1) > 0 && cos_sin.size(1) <= Head && cos_sin.size(1) % 2 == 0, "expected FP32 cos|sin");
    TORCH_CHECK(positions.scalar_type() == at::kLong && positions.size(-1) == tokens &&
                (positions.dim() == 1 || (positions.dim() == 2 && positions.size(0) == Axes)),
                "expected text or three-axis positions");
    TORCH_CHECK(slots.dim() == 1 && slots.scalar_type() == at::kLong && slots.is_contiguous() &&
                slots.numel() <= tokens, "expected slot mapping for the active rows");
    TORCH_CHECK(cache.scalar_type() == at::kBFloat16 || cache.scalar_type() == at::kFloat8_e4m3fn,
                "expected a BF16 or E4M3 cache");
  }

  template <typename Cache, typename Query, RotaryLayout Layout, HeadLayout Group, bool CopiesGate>
  static __device__ void write(Params p) {
    pdl_wait();
    constexpr bool UsesHalfWarps = Layout == RotaryLayout::Wide || Layout == RotaryLayout::Split ||
                                   Layout == RotaryLayout::StridedSplit || Layout == RotaryLayout::Partial;
    constexpr int Parts = Group == HeadLayout::Warp ? 1 : (UsesHalfWarps ? WideHeads : HeadsPerWarp);
    constexpr int Lanes = Warp / Parts;
    int64_t token;
    int head;
    if constexpr (Parts == 1) {
      token = blockIdx.x;
      head = (blockIdx.z * gridDim.y + blockIdx.y) * WarpsPerCTA + threadIdx.y;
    } else {
      const int64_t tile = int64_t(blockIdx.z) * gridDim.x + blockIdx.x;
      token = tile * WarpsPerCTA + threadIdx.y;
      if (token >= p.tokens) return;
      head = blockIdx.y * Parts + threadIdx.x / Lanes;
    }

    const auto* position = p.positions + token * p.position_stride;

    const float* angles = nullptr;
    if constexpr (Layout != RotaryLayout::Text) {
      const int64_t temporal = position[0], height = position[p.axis_stride], width = position[2 * p.axis_stride];
      angles = (Layout == RotaryLayout::Partial || p.has_aligned_angles) && temporal == height && temporal == width
                   ? p.trig + temporal * p.trig_stride : gather_angles<Layout>(p, temporal, height, width);
    }

    if constexpr (Group == HeadLayout::GroupedQueries) {
      // A full warp writes each strided KV head after the grouped query tiles.
      const int first_key = gridDim.y - p.kv_heads;
      if (int(blockIdx.y) >= first_key) {
        const int key = p.query_heads + (int(blockIdx.y) - first_key);
        write_head<Cache, Query, Layout, 1, true>(p, token, key, position, angles);
      } else if (head < p.query_heads) {
        write_head<Cache, Query, Layout, Parts, false, CopiesGate>(p, token, head, position, angles);
      }
    } else if (head < p.query_heads) {
      write_head<Cache, Query, Layout, Parts, false, CopiesGate>(p, token, head, position, angles);
    } else if (head < p.query_heads + p.kv_heads) {
      write_head<Cache, Query, Layout, Parts, true>(p, token, head, position, angles);
    }
  }

 private:
  template <typename Cache, typename Query, RotaryLayout Layout, int Parts, bool IsKey, bool CopiesGate = false>
  static __device__ void write_head(const Params& p, int64_t token, int head, const int64_t* position,
                                    const float* angles) {
    constexpr bool Aligned = Layout != RotaryLayout::Strided && Layout != RotaryLayout::StridedSplit &&
                             Layout != RotaryLayout::Partial;
    constexpr int Lanes = Warp / Parts;
    const int lane = threadIdx.x % Lanes;
    const int kv_head = head - p.query_heads;
    const int64_t slot = IsKey && token < p.slot_count ? p.slots[token] : -1;
    if (IsKey && slot < 0) return;

    const int64_t packed_head = IsKey ? 2 * int64_t(p.query_heads) + kv_head : 2 * int64_t(head);
    const BF16* input = p.qkv + token * p.input_stride + packed_head * Head;
    const BF16* weight = IsKey ? p.k_weight : p.q_weight;
    Channels<BF16> projections[Parts], passthrough[Parts];

#pragma unroll
    for (int part = 0; part < Parts; ++part) {
      const int column = (part * Lanes + lane) * Vector;
      projections[part] = load<Aligned>(input + column);
      if constexpr (IsKey || CopiesGate) {
        const int64_t head_distance = IsKey ? p.kv_heads : 1;
        passthrough[part] = load<Aligned>(input + head_distance * Head + column);
      }
    }
    float norm_sum = squared_norm(projections);
    const unsigned mask = (0xffffffffu >> (Warp - Lanes)) << (threadIdx.x - lane);
#pragma unroll
    for (int step = Lanes / 2; step; step /= 2) norm_sum += __shfl_xor_sync(mask, norm_sum, step);
    const float inv_rms = rsqrtf(norm_sum / Head + p.eps);

    pdl_launch_next();
    float gain = 1.f;
    if constexpr (!IsKey && !std::is_same_v<Query, BF16>) {
      if (p.query_scale.values) {
        const float scale = p.query_scale.get(head / (p.query_heads / p.kv_heads));
        gain = (__float_as_uint(scale) << 1) == 0 ? 0.f : divide(1.f, scale);
      }
    }
    int64_t cache_row = 0;
    if constexpr (IsKey) {
      int64_t page, row;
      if (p.page.divider.divisor) {
        const auto position = p.page.divider.divmod(unsigned(slot));
        page = position.div;
        row = position.mod;
      } else {
        page = slot / p.page.size;
        row = slot % p.page.size;
      }
      cache_row = page * p.page_stride + kv_head * p.head_stride + row * p.token_stride;
    }
    const int64_t query_row = (token * p.query_heads + head) * Head;
    constexpr bool SpansParts = (Layout == RotaryLayout::Split || Layout == RotaryLayout::StridedSplit) && Parts > 1;
    Channels<float> vectors[SpansParts ? Parts : 1];
    if constexpr (SpansParts) {
#pragma unroll
      for (int part = 0; part < Parts; ++part) {
        const int column = (part * Lanes + lane) * Vector;
        vectors[part] = normalize<Aligned>(projections[part], weight + column, inv_rms);
      }
    }

#pragma unroll
    for (int part = 0; part < Parts; ++part) {
      const int column = (part * Lanes + lane) * Vector;
      auto& values = vectors[SpansParts ? part : 0].data;
      if constexpr (!SpansParts) vectors[0] = normalize<Aligned>(projections[part], weight + column, inv_rms);
      Channels<BF16> result;
      if constexpr (Layout == RotaryLayout::Partial) {
        rotate_partial(p.half_rotary, angles, column, input, weight, inv_rms, values, result);
      } else if constexpr (SpansParts) {
        rotate_halves(p.half_rotary, angles, vectors, part, column, mask, result);
      } else {
        rotate_pairs<Layout>(p, position, angles, column, values, result);
      }

      if constexpr (IsKey) {
        auto* cache = static_cast<Cache*>(p.cache) + cache_row + column;
        store<(Parts > 1)>(cache, result, p.key_scale.get(kv_head));
        store<(Parts > 1)>(cache + Head, passthrough[part], p.value_scale.get(kv_head));
      } else {
        store<Aligned, true>(static_cast<Query*>(p.query) + query_row + column, result, gain);
        if constexpr (CopiesGate) store<Aligned>(p.gate + query_row + column, passthrough[part], 1.f);
      }
    }
  }

  template <int Parts>
  static __device__ float squared_norm(const Channels<BF16> (&projections)[Parts]) {
    if constexpr (Parts == 1) {
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < Vector; ++i) {
        const float x = __bfloat162float(projections[0].data[i]);
        sum = fmaf(x, x, sum);
      }
      return sum;
    } else {
      static_assert(Parts % 2 == 0);
      float sums[Parts];
#pragma unroll
      for (int part = 0; part < Parts; part += 2) {
        float2 pair_sum{};
#pragma unroll
        for (int i = 0; i < Vector; ++i) {
          const auto x = __bfloat1622float2(__halves2bfloat162(projections[part].data[i],
                                                              projections[part + 1].data[i]));
          pair_sum = __ffma2_rn(x, x, pair_sum);
        }
        sums[part] = pair_sum.x;
        sums[part + 1] = pair_sum.y;
      }

      // Fold distant channel groups first to match the full warp's reduction order.
#pragma unroll
      for (int step = Parts / 2; step; step /= 2) {
#pragma unroll
        for (int i = 0; i < step; ++i) sums[i] += sums[i + step];
      }
      return sums[0];
    }
  }

  template <bool Aligned>
  static __device__ Channels<float> normalize(const Channels<BF16>& projection, const BF16* weight, float inv_rms) {
    const auto weights = load<Aligned>(weight);
    Channels<float> values;
#pragma unroll
    for (int i = 0; i < Vector; i += 2) {
      const float2 input = __bfloat1622float2(__halves2bfloat162(projection.data[i], projection.data[i + 1]));
      const float2 weight_pair = __bfloat1622float2(__halves2bfloat162(weights.data[i], weights.data[i + 1]));
      const float2 gains = __fadd2_rn(make_float2(1.f, 1.f), weight_pair);
      const float2 pair = __fmul2_rn(__fmul2_rn(input, make_float2(inv_rms, inv_rms)), gains);
      values.data[i] = pair.x;
      values.data[i + 1] = pair.y;
    }
    return values;
  }

  static __device__ void rotate_partial(int pairs, const float* angles, int column, const BF16* input,
                                        const BF16* weight, float inv_rms, const float (&values)[Vector],
                                        Channels<BF16>& result) {
    if (column >= 2 * pairs) {
      round_channels(values, result);
      return;
    }

#pragma unroll
    for (int i = 0; i < Vector; ++i) {
      const int channel = column + i;
      float value = values[i];
      if (channel < 2 * pairs) {
        const bool is_first = channel < pairs;
        const int pair = is_first ? channel : channel - pairs;
        const int partner = is_first ? channel + pairs : pair;
        const float y = __bfloat162float(input[partner]) * inv_rms * (1.f + __bfloat162float(weight[partner]));
        value = fmaf(value, angles[pair], (is_first ? -y : y) * angles[pairs + pair]);
      }
      result.data[i] = __float2bfloat16_rn(value);
    }
  }

  static __device__ void rotate_halves(int pairs, const float* angles, const Channels<float> (&vectors)[WideHeads],
                                       int part, int column, unsigned mask, Channels<BF16>& result) {
    constexpr int Lanes = Warp / WideHeads;
    const int lane = threadIdx.x % Lanes;
    const bool is_first = column < pairs;
    const int other = is_first ? column + pairs : column - pairs;
    const int partner_lane = threadIdx.x - lane + (other / Vector) % Lanes;
    Channels<float> partners;
    if (2 * pairs == Head) {
      partners = vectors[1 - part];
    } else {
      // Both register vectors of the source lane may supply partners to this half-warp.
#pragma unroll
      for (int i = 0; i < Vector; ++i) {
        const float lower = __shfl_sync(mask, vectors[0].data[i], partner_lane);
        const float upper = __shfl_sync(mask, vectors[1].data[i], partner_lane);
        partners.data[i] = other < Head / 2 ? lower : upper;
      }
    }

    if (column < 2 * pairs) {
      const int pair = is_first ? column : column - pairs;
      rotate_vector(vectors[part].data, partners, angles + pair, pairs, is_first, result);
    } else {
      round_channels(vectors[part].data, result);
    }
  }

  template <typename Cache, typename Query>
  static void launch(cudaLaunchConfig_t& config, const Params& p, bool has_rotary_vectors, HeadLayout group) {
    if (p.gate) launch_groups<Cache, Query, true>(config, p, has_rotary_vectors, group);
    else launch_groups<Cache, Query, false>(config, p, has_rotary_vectors, group);
  }

  template <typename Cache, typename Query, bool CopiesGate>
  static void launch_groups(cudaLaunchConfig_t& config, const Params& p, bool has_rotary_vectors, HeadLayout group) {
    if (group == HeadLayout::GroupedQueries) {
      launch_heads<Cache, Query, CopiesGate, HeadLayout::GroupedQueries>(config, p, has_rotary_vectors);
    } else if (group == HeadLayout::Grouped) {
      launch_heads<Cache, Query, CopiesGate, HeadLayout::Grouped>(config, p, has_rotary_vectors);
    } else {
      launch_heads<Cache, Query, CopiesGate, HeadLayout::Warp>(config, p, has_rotary_vectors);
    }
  }

  template <typename Cache, typename Query, bool CopiesGate, HeadLayout Group>
  static void launch_heads(cudaLaunchConfig_t& config, const Params& p, bool has_rotary_vectors) {
    auto kernel = rope_kv_kernel<Cache, Query, RotaryLayout::Strided, Group, CopiesGate, Params>;
    if (p.half_rotary % Vector != 0) {
      kernel = rope_kv_kernel<Cache, Query, RotaryLayout::Partial, Group, CopiesGate, Params>;
    } else if (has_rotary_vectors) {
      if (p.half_rotary > RotaryPairs) {
        kernel = rope_kv_kernel<Cache, Query, RotaryLayout::Wide, Group, CopiesGate, Params>;
        if constexpr (Group != HeadLayout::Warp) {
          if (2 * p.half_rotary > Head / WideHeads) {
            kernel = rope_kv_kernel<Cache, Query, RotaryLayout::Split, Group, CopiesGate, Params>;
          }
        }
      } else if (p.half_rotary < RotaryPairs) {
        kernel = rope_kv_kernel<Cache, Query, RotaryLayout::Compact, Group, CopiesGate, Params>;
      } else if (p.axis_stride == 0 && p.has_aligned_angles) {
        kernel = rope_kv_kernel<Cache, Query, RotaryLayout::Text, Group, CopiesGate, Params>;
      } else {
        kernel = rope_kv_kernel<Cache, Query, RotaryLayout::Gathered, Group, CopiesGate, Params>;
      }
    } else if constexpr (Group != HeadLayout::Warp) {
      if (p.half_rotary > RotaryPairs) {
        kernel = rope_kv_kernel<Cache, Query, RotaryLayout::StridedSplit, Group, CopiesGate, Params>;
      }
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p));
  }

  template <RotaryLayout Layout>
  static __device__ const float* gather_angles(const Params& p, int64_t temporal, int64_t height, int64_t width) {
    constexpr int Capacity = Layout == RotaryLayout::Compact || has_full_rotary_row(Layout) ? 2 * RotaryPairs : Head;
    alignas(Channels<float>) __shared__ float rows[WarpsPerCTA][Capacity];
    float* row = rows[threadIdx.y];
    const int pairs = has_full_rotary_row(Layout) ? RotaryPairs : p.half_rotary;
#pragma unroll
    for (int first = 0; first < Capacity / 2; first += Warp) {
      const int pair = first + threadIdx.x;
      if (pair >= pairs) break;
      const int64_t pos = coordinate(p, pair, temporal, height, width);
      const float* trig = p.trig + pos * p.trig_stride + pair;
      row[pair] = trig[0];
      row[pairs + pair] = trig[pairs];
    }
    __syncwarp();
    return row;
  }

  template <RotaryLayout Layout>
  static __device__ void rotate_pairs(const Params& p, const int64_t* position, const float* angles, int column,
                                      const float (&values)[Vector], Channels<BF16>& result) {
    const int pairs = has_full_rotary_row(Layout) ? RotaryPairs : p.half_rotary;
    if (column < 2 * pairs) {
      if constexpr (Layout == RotaryLayout::Text) angles = p.trig + position[0] * p.trig_stride;
      const bool is_first = column < pairs;
      const int pair = is_first ? column : column - pairs;
      const int base_lane = threadIdx.x - column / Vector;
      const unsigned mask = (0xffffffffu >> (Warp - 2 * pairs / Vector)) << base_lane;
      const int partner = int(threadIdx.x) + (is_first ? pairs / Vector : -pairs / Vector);
      Channels<float> partners;
#pragma unroll
      for (int i = 0; i < Vector; ++i) {
        partners.data[i] = has_full_rotary_row(Layout) ? __shfl_xor_sync(mask, values[i], RotaryPairs / Vector)
                                                      : __shfl_sync(mask, values[i], partner);
      }
      rotate_vector(values, partners, angles + pair, pairs, is_first, result);
    } else {
      round_channels(values, result);
    }
  }

  static __device__ void round_channels(const float (&values)[Vector], Channels<BF16>& result) {
#pragma unroll
    for (int i = 0; i < Vector; i += 2) {
      const auto pair = __floats2bfloat162_rn(values[i], values[i + 1]);
      result.data[i] = pair.x;
      result.data[i + 1] = pair.y;
    }
  }

  static __device__ void rotate_vector(const float (&values)[Vector], const Channels<float>& partners,
                                       const float* angles, int pairs, bool is_first, Channels<BF16>& result) {
    const auto cosine = load<true>(angles), sine = load<true>(angles + pairs);
#pragma unroll
    for (int i = 0; i < Vector; i += 2) {
      const auto partner = is_first ? make_float2(-partners.data[i], -partners.data[i + 1])
                                    : make_float2(partners.data[i], partners.data[i + 1]);
      const auto cross = __fmul2_rn(partner, make_float2(sine.data[i], sine.data[i + 1]));
      const auto rotated = __ffma2_rn(make_float2(values[i], values[i + 1]),
                                      make_float2(cosine.data[i], cosine.data[i + 1]), cross);
      const auto pair = __float22bfloat162_rn(rotated);
      result.data[i] = pair.x;
      result.data[i + 1] = pair.y;
    }
  }

  static __device__ constexpr bool has_full_rotary_row(RotaryLayout layout) {
    return layout == RotaryLayout::Text || layout == RotaryLayout::Gathered;
  }

  static __device__ int64_t coordinate(const Params& p, int pair, int64_t temporal, int64_t height, int64_t width) {
    const int axis = pair % Axes;
    if (axis == 1 && pair < p.height_end) return height;
    if (axis == 2 && pair < p.width_end) return width;
    return temporal;
  }

  template <bool Aligned, typename T>
  static __device__ Channels<T> load(const T* source) {
    Channels<T> channels;
    if (Aligned || reinterpret_cast<uintptr_t>(source) % alignof(Channels<T>) == 0) {
      memcpy(&channels, cuda::std::assume_aligned<alignof(Channels<T>)>(source), sizeof(channels));
    } else {
#pragma unroll
      for (int i = 0; i < Vector; ++i) channels.data[i] = source[i];
    }
    return channels;
  }

  static __device__ float divide(float value, float scale) {
    float result;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(value), "f"(scale));
    return result;
  }

  template <bool Aligned, bool IsQuery = false, typename T>
  static __device__ void store(T* target, const Channels<BF16>& source, float scale) {
    Channels<T> channels;
    if constexpr (std::is_same_v<T, BF16>) {
      channels = source;
    } else {
#pragma unroll
      for (int i = 0; i < Vector; i += 2) {
        const auto pair = __halves2bfloat162(source.data[i], source.data[i + 1]);
        float2 values = __bfloat1622float2(pair);
        if (scale != 1.f) {
          if constexpr (IsQuery) {
            values = __fmul2_rn(values, make_float2(scale, scale));
          } else {
            values = make_float2(divide(values.x, scale), divide(values.y, scale));
          }
        }
        const auto codes = __nv_cvt_float2_to_fp8x2(values, __NV_SATFINITE, __NV_E4M3);
        static_assert(sizeof(codes) == 2 * sizeof(T));
        memcpy(channels.data + i, &codes, sizeof(codes));
      }
    }
    if (Aligned || reinterpret_cast<uintptr_t>(target) % alignof(Channels<T>) == 0) {
      memcpy(cuda::std::assume_aligned<alignof(Channels<T>)>(target), &channels, sizeof(channels));
    } else {
#pragma unroll
      for (int i = 0; i < Vector; ++i) target[i] = channels.data[i];
    }
  }
};

template <typename Cache, typename Query, RotaryLayout Layout, HeadLayout Group, bool CopiesGate, typename Params>
__global__ void rope_kv_kernel(Params params) {
  RopeKVWrite::write<Cache, Query, Layout, Group, CopiesGate>(params);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("rope_kv_write(Tensor qkv, Tensor q_weight, Tensor k_weight, Tensor cos_sin, Tensor positions, Tensor slots, "
        "Tensor(a!) cache, Tensor(b!) query, Tensor(c!)? gate, float eps, int section_h, int section_w, "
        "Tensor? query_scale=None, Tensor? key_scale=None, Tensor? value_scale=None) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("rope_kv_write", &RopeKVWrite::run); }

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, Meta, m) { m.impl("rope_kv_write", &RopeKVWrite::check); }
