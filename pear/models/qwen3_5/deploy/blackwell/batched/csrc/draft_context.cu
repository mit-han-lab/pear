#include <algorithm>
#include <array>
#include <climits>
#include <type_traits>
#include <vector>
#include <cuda_fp8.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <ATen/cuda/detail/IntegerDivider.cuh>

#include "draft_head.cuh"
#include "sync.cuh"

namespace {

constexpr int kTargetWidth = 256;  // Channels per target attention head.
constexpr int kThreads = 64;  // Threads per tile of projected heads.
constexpr int kHeads = kThreads / kLanes;
constexpr int kLayers = 8;  // Layer descriptors passed by value in a single launch.

struct alignas(kVector) E4m3Vector {
  __nv_fp8x2_storage_t pairs[kVector / 2];

  __device__ static uint8_t encode(__nv_bfloat16 input, float scale) {
    const float value = __bfloat162float(input);
    return __nv_cvt_float_to_fp8(scale == 1.f ? value : divide(value, scale), __NV_SATFINITE, __NV_E4M3);
  }

  __device__ static E4m3Vector encode(const HeadVector& input, float scale) {
    return scale == 1.f ? encode<false>(input, scale) : encode<true>(input, scale);
  }

 private:
  // Preserve subnormal inputs and scales at E4M3 rounding boundaries.
  __device__ static float divide(float value, float scale) {
    float result;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(value), "f"(scale));
    return result;
  }

  template <bool scaled>
  __device__ static E4m3Vector encode(const HeadVector& input, float scale) {
    E4m3Vector output;
#pragma unroll
    for (int i = 0; i < kVector / 2; ++i) {
      float x = __bfloat162float(input.values[2 * i]), y = __bfloat162float(input.values[2 * i + 1]);
      if constexpr (scaled) {
        x = divide(x, scale);
        y = divide(y, scale);
      }
      output.pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
    }
    return output;
  }
};

template <bool fp8>
struct CacheEncoding {
  using Element = std::conditional_t<fp8, uint8_t, __nv_bfloat16>;
  using Packet = std::conditional_t<fp8, E4m3Vector, HeadVector>;

  __device__ static Packet encode(const HeadVector& input, float scale) {
    if constexpr (fp8) return E4m3Vector::encode(input, scale);
    else return input;
  }
};

struct CacheLayer {
  void* pages;
  const int64_t* slots;
  int64_t slot_count, slot_stride, block_count;
  int64_t block_stride, head_stride, token_stride, channel_stride;
  at::cuda::detail::IntDivider<unsigned> block_size;
  const float *key_scale, *value_scale;
  int key_scale_stride, value_scale_stride;

  template <bool fp8>
  static CacheLayer describe(const at::Tensor& page, const at::Tensor& map, const at::Tensor& source,
                             int64_t heads, int width) {
    TORCH_CHECK(page.device() == source.device() && page.scalar_type() == (fp8 ? at::kByte : at::kBFloat16) &&
                page.dim() == 4 && page.size(1) == heads && page.size(2) > 0 && page.size(2) <= INT_MAX &&
                page.size(3) == 2 * width, "expected interleaved cache pages");

    // Each tile owns distinct channels even when the page has padding between axes.
    if (page.numel() && !page.is_non_overlapping_and_dense()) {
      std::array<int, 4> axes{0, 1, 2, 3};
      std::sort(axes.begin(), axes.end(), [&](int a, int b) { return page.stride(a) < page.stride(b); });
      int64_t extent = 1;
      for (int axis : axes) {
        if (page.size(axis) == 1) continue;
        TORCH_CHECK(page.stride(axis) >= extent, "cache page strides must separate writes");
        extent += (page.size(axis) - 1) * page.stride(axis);
      }
    }

    TORCH_CHECK(map.device() == source.device() && map.scalar_type() == at::kLong && map.dim() == 1 &&
                map.size(0) <= source.size(0), "incompatible context slot map");
    return {page.data_ptr(), map.data_ptr<int64_t>(), map.size(0), map.stride(0),
            page.size(0), page.stride(0), page.stride(1), page.stride(2), page.stride(3),
            unsigned(page.size(2)), nullptr, nullptr, 0, 0};
  }

  template <bool fp8>
  bool has_packets() const {
    using Packet = typename CacheEncoding<fp8>::Packet;
    return channel_stride == 1 && block_stride % kVector == 0 && head_stride % kVector == 0 &&
           token_stride % kVector == 0 && reinterpret_cast<uintptr_t>(pages) % alignof(Packet) == 0;
  }

  void set_scales(const at::Tensor& key, const at::Tensor& value, at::Device device, int64_t heads) {
    for (const auto& scale : {key, value}) {
      TORCH_CHECK(scale.device() == device && scale.scalar_type() == at::kFloat && scale.is_contiguous() &&
                  (scale.numel() == 1 || scale.numel() == heads), "expected a float scale per tensor or KV head");
    }
    key_scale = key.data_ptr<float>();
    value_scale = value.data_ptr<float>();
    key_scale_stride = key.numel() != 1;
    value_scale_stride = value.numel() != 1;
  }

  template <bool fp8>
  __device__ typename CacheEncoding<fp8>::Element* channels(int64_t slot, int head) const {
    const int64_t block = slot <= INT_MAX ? block_size.div(unsigned(slot)) : slot / block_size.divisor;
    CUDA_KERNEL_ASSERT(block < block_count);
    const int64_t offset = block * block_stride + head * head_stride +
                           (slot - block * block_size.divisor) * token_stride;
    return static_cast<typename CacheEncoding<fp8>::Element*>(pages) + offset;
  }
};

struct CacheRows {
  const __nv_bfloat16* data;
  int64_t row_stride, head_stride, channel_stride;

  explicit CacheRows(const at::Tensor& tensor)
      : data(static_cast<const __nv_bfloat16*>(tensor.data_ptr())), row_stride(tensor.stride(0)),
        head_stride(tensor.stride(1)), channel_stride(tensor.stride(2)) {}

  bool has_packets() const {
    return channel_stride == 1 && row_stride % kVector == 0 && head_stride % kVector == 0 &&
           reinterpret_cast<uintptr_t>(data) % alignof(HeadVector) == 0;
  }

  __device__ __nv_bfloat16 channel(int row, int head, int index) const {
    return data[row * row_stride + head * head_stride + index * channel_stride];
  }

  template <bool packed>
  __device__ HeadVector load(int row, int head, int packet) const {
    const auto* base = data + row * row_stride + head * head_stride;
    if constexpr (packed) return reinterpret_cast<const HeadVector*>(base)[packet];
    else return HeadChannels{base, channel_stride}[packet];
  }
};

struct HeadCache {
  static constexpr int kCacheThreads = 128;  // Threads copying adjacent packets within one token.
  static constexpr int kPrefillRows = 4096;  // Minimum mapped rows for the multi-row target cache tile.
  static constexpr int kRowsPerTile = kCacheThreads / (kTargetWidth / kVector);  // One target head per warp.
  static constexpr int kScatterHeads = 2;  // Adjacent heads copied by a block of single-channel writers.
  static constexpr int kHeadGridLimit = UINT16_MAX;  // Maximum extent of the head tile grid axis.
  CacheRows keys, values;
  CacheLayer cache;
  int heads;

  template <int width, bool fp8>
  __device__ void scatter() const {
    const int row = blockIdx.x, channel = threadIdx.x % width;
    pdl_wait();
    pdl_launch_next();
    const int64_t slot = cache.slots[row * cache.slot_stride];
    if (slot < 0) return;

    for (int head = blockIdx.y * kScatterHeads + threadIdx.x / width; head < heads;
         head += gridDim.y * kScatterHeads) {
      const auto key = keys.channel(row, head, channel), value = values.channel(row, head, channel);
      auto* output = cache.channels<fp8>(slot, head) + channel * cache.channel_stride;
      if constexpr (fp8) {
        const float ks = cache.key_scale[head * cache.key_scale_stride];
        const float vs = cache.value_scale[head * cache.value_scale_stride];
        output[0] = E4m3Vector::encode(key, ks);
        output[width * cache.channel_stride] = E4m3Vector::encode(value, vs);
      } else {
        output[0] = key;
        output[width * cache.channel_stride] = value;
      }
    }
  }

  template <int width, bool fp8, bool packed, int rows_per_tile>
  __device__ void run() const {
    constexpr int head_vectors = width / kVector;
    constexpr int row_lanes = kCacheThreads / rows_per_tile;
    const int row = rows_per_tile == 1 ? blockIdx.x : blockIdx.x * rows_per_tile + threadIdx.x / row_lanes;
    const int lane = rows_per_tile == 1 ? threadIdx.x : threadIdx.x % row_lanes;
    pdl_wait();
    pdl_launch_next();
    if constexpr (rows_per_tile > 1) {
      if (row >= cache.slot_count) return;
    }
    const int64_t slot = cache.slots[row * cache.slot_stride];
    if (slot < 0) return;

    for (int index = lane; index < heads * head_vectors; index += row_lanes) {
      const int head = index / head_vectors, packet = index % head_vectors;
      const auto key = keys.load<packed>(row, head, packet), value = values.load<packed>(row, head, packet);
      using Encoding = CacheEncoding<fp8>;
      auto* output = reinterpret_cast<typename Encoding::Packet*>(cache.channels<fp8>(slot, head)) + packet;
      output[0] = Encoding::encode(key, fp8 ? cache.key_scale[head * cache.key_scale_stride] : 1.f);
      output[head_vectors] = Encoding::encode(value, fp8 ? cache.value_scale[head * cache.value_scale_stride] : 1.f);
    }
  }
};

template <int width, bool fp8, bool packed, int rows_per_tile = 1>
__global__ void cache_head_kernel(HeadCache cache) { cache.run<width, fp8, packed, rows_per_tile>(); }

template <int width, bool fp8>
__global__ void cache_scatter_kernel(HeadCache cache) { cache.scatter<width, fp8>(); }

struct ContextProjection {
  const __nv_bfloat16* data;
  int64_t row_stride, layer_stride, pair_stride, head_stride, channel_stride;

  explicit ContextProjection(const at::Tensor& kv)
      : data(static_cast<const __nv_bfloat16*>(kv.data_ptr())), row_stride(kv.stride(0)), layer_stride(kv.stride(1)),
        pair_stride(kv.stride(2)), head_stride(kv.stride(3)), channel_stride(kv.stride(4)) {}

  bool has_packets() const {
    return channel_stride == 1 && row_stride % kVector == 0 && layer_stride % kVector == 0 &&
           pair_stride % kVector == 0 && head_stride % kVector == 0 &&
           reinterpret_cast<uintptr_t>(data) % alignof(HeadVector) == 0;
  }

  template <bool packed>
  __device__ auto channels(int64_t row, int layer, int head, int pair, int lane) const {
    const auto* start = data + row * row_stride + layer * layer_stride + pair * pair_stride + head * head_stride;
    if constexpr (packed) return reinterpret_cast<const HeadVector*>(start) + lane;
    else return HeadChannels{start + lane * kVector * channel_stride, channel_stride};
  }
};

enum class ContextLayout { Dense, Packets, Strided };

template <typename Channels>
struct ContextHead {
  Channels key, value, gain, rotation;
};

struct ContextStore {
  ContextProjection kv;
  HeadRows weights, rotary;
  const int64_t* positions;
  int64_t position_count, position_stride;
  int layers, heads, first_layer;
  at::cuda::detail::IntDivider<unsigned> head_count;
  float epsilon;
  CacheLayer layers_in_launch[kLayers];

  template <ContextLayout layout>
  __device__ auto head_channels(int64_t row, int layer, int head, int lane, int64_t position) const {
    if constexpr (layout == ContextLayout::Dense) {
      const auto* key = reinterpret_cast<const HeadVector*>(kv.data) +
                        (((row * layers + layer) * 2 * heads + head) * kHeadVectors + lane);
      const auto* gain = reinterpret_cast<const HeadVector*>(weights.data) + int64_t(layer) * kHeadVectors + lane;
      const auto* rotation = reinterpret_cast<const HeadVector*>(rotary.data) + position * kHeadVectors + lane;
      return ContextHead<const HeadVector*>{key, key + int64_t(heads) * kHeadVectors, gain, rotation};
    } else {
      constexpr bool packed = layout == ContextLayout::Packets;
      return ContextHead{kv.channels<packed>(row, layer, head, 0, lane), kv.channels<packed>(row, layer, head, 1, lane),
                         weights.channels<packed>(layer, lane), rotary.channels<packed>(position, lane)};
    }
  }

  template <bool fp8, bool packed_page, ContextLayout layout>
  __device__ void run() const {
    const auto& cache = layers_in_launch[blockIdx.y];
    const unsigned item = blockIdx.x * kHeads + threadIdx.x / kLanes;
    pdl_wait();
    pdl_launch_next();
    if (item >= cache.slot_count * heads) return;

    const auto id = head_count.divmod(item);
    const int64_t row = id.div;

    const int64_t slot = cache.slots[row * cache.slot_stride];
    if (slot < 0) return;
    const auto position = positions[row * position_stride];
    CUDA_KERNEL_ASSERT(position >= 0 && position < position_count);

    const int layer = first_layer + blockIdx.y;
    const int head = id.mod, lane = threadIdx.x % kLanes;
    const auto channels = head_channels<layout>(row, layer, head, lane, position);
    const auto output = cache.channels<fp8>(slot, head);
    const auto v0 = channels.value[0], v1 = channels.value[kLanes];
    HeadVector k0, k1;
    HeadVector::rotate(channels.key, channels.gain, channels.rotation, k0, k1, epsilon);

    const float ks = fp8 ? cache.key_scale[head * cache.key_scale_stride] : 1.f;
    const float vs = fp8 ? cache.value_scale[head * cache.value_scale_stride] : 1.f;
    using Encoding = CacheEncoding<fp8>;
    using Packet = typename Encoding::Packet;
    Packet* packets;
    if constexpr (packed_page) {
      packets = reinterpret_cast<Packet*>(output);
    } else {
      __shared__ Packet tile[kHeads][2 * kHeadVectors];
      packets = tile[threadIdx.x / kLanes];
    }
    packets[lane] = Encoding::encode(k0, ks);
    packets[lane + kLanes] = Encoding::encode(k1, ks);
    packets[lane + kHeadVectors] = Encoding::encode(v0, vs);
    packets[lane + kHeadVectors + kLanes] = Encoding::encode(v1, vs);

    if constexpr (!packed_page) {
      // The lanes of a head exchange their packets before writing adjacent logical channels.
      const unsigned mask = ((1u << kLanes) - 1) << ((threadIdx.x % warpSize) / kLanes * kLanes);
      __syncwarp(mask);
      const auto* elements = reinterpret_cast<const typename Encoding::Element*>(packets);
#pragma unroll
      for (int channel = lane; channel < 2 * kWidth; channel += kLanes)
        output[channel * cache.channel_stride] = elements[channel];
    }
  }
};

template <bool fp8, bool packed_page, ContextLayout layout>
__global__ void draft_context_kernel(const __grid_constant__ ContextStore store) {
  store.run<fp8, packed_page, layout>();
}

class DraftContext {
 public:
  static void apply(const at::Tensor& kv, const at::Tensor& positions, const at::Tensor& weights,
                    const at::Tensor& rotary, at::TensorList pages, at::TensorList slots, double epsilon) {
    launch<false>(kv, positions, weights, rotary, pages, slots, epsilon, {}, {});
  }

  static void apply_fp8(const at::Tensor& kv, const at::Tensor& positions, const at::Tensor& weights,
                        const at::Tensor& rotary, at::TensorList pages, at::TensorList slots, double epsilon,
                        at::TensorList key_scales, at::TensorList value_scales) {
    launch<true>(kv, positions, weights, rotary, pages, slots, epsilon, key_scales, value_scales);
  }

  template <int width>
  static void store_heads(const at::Tensor& key, const at::Tensor& value, const at::Tensor& page,
                          const at::Tensor& slots, const at::Tensor& key_scale, const at::Tensor& value_scale) {
    TORCH_CHECK(key.is_cuda() && key.scalar_type() == at::kBFloat16 && key.dim() == 3 && key.size(2) == width &&
                key.size(1) > 0 && key.size(1) <= (INT_MAX - HeadCache::kCacheThreads) / (width / kVector) &&
                key.size(0) <= INT_MAX && value.device() == key.device() && value.scalar_type() == key.scalar_type() &&
                value.sizes() == key.sizes(), "expected matching BF16 cache heads");
    const bool is_fp8 = page.scalar_type() == at::kByte;
    const auto heads = key.size(1);
    const c10::cuda::CUDAGuard guard(key.device());
    CacheLayer layer = is_fp8 ? CacheLayer::describe<true>(page, slots, key, heads, width)
                              : CacheLayer::describe<false>(page, slots, key, heads, width);
    if (is_fp8) layer.set_scales(key_scale, value_scale, key.device(), heads);
    HeadCache cache{CacheRows(key), CacheRows(value), layer, int(heads)};
    if (!layer.slot_count) return;

    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(layer.slot_count);
    config.blockDim = dim3(HeadCache::kCacheThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;
    const bool has_packets = cache.keys.has_packets() && cache.values.has_packets();
    const auto bf16 = has_packets ? cache_head_kernel<width, false, true> : cache_head_kernel<width, false, false>;
    const auto fp8 = has_packets ? cache_head_kernel<width, true, true> : cache_head_kernel<width, true, false>;
    auto kernel = is_fp8 ? fp8 : bf16;
    const bool has_page_packets = is_fp8 ? layer.has_packets<true>() : layer.has_packets<false>();
    if (!has_page_packets) {
      kernel = is_fp8 ? cache_scatter_kernel<width, true> : cache_scatter_kernel<width, false>;
      const int64_t tiles = (heads + HeadCache::kScatterHeads - 1) / HeadCache::kScatterHeads;
      config.blockDim = dim3(HeadCache::kScatterHeads * width);
      config.gridDim = dim3(layer.slot_count, std::min<int64_t>(tiles, HeadCache::kHeadGridLimit));
    } else if (width == kTargetWidth && is_fp8 && has_packets && layer.slot_count >= HeadCache::kPrefillRows) {
      kernel = cache_head_kernel<kTargetWidth, true, true, HeadCache::kRowsPerTile>;
      config.gridDim = dim3((layer.slot_count + HeadCache::kRowsPerTile - 1) / HeadCache::kRowsPerTile);
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, cache));
  }

 private:
  template <bool fp8>
  static void launch(const at::Tensor& kv, const at::Tensor& positions, const at::Tensor& weights,
                     const at::Tensor& rotary, at::TensorList pages, at::TensorList slots, double epsilon,
                     at::TensorList key_scales, at::TensorList value_scales) {
    TORCH_CHECK(kv.is_cuda() && kv.dim() == 5 && kv.size(2) == 2 && kv.size(4) == kWidth &&
                kv.size(1) > 0 && kv.size(1) <= INT_MAX && kv.size(3) > 0 && kv.size(3) <= INT_MAX &&
                kv.size(0) <= INT_MAX / kv.size(3), "expected token-major draft KV heads");
    const int layers = kv.size(1), heads = kv.size(3);
    TORCH_CHECK(pages.size() == layers && slots.size() == layers, "expected one cache and slot map per layer");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == layers && weights.size(1) == kWidth &&
                rotary.dim() == 2 && rotary.size(1) == kWidth, "incompatible draft norm or rotary dimensions");
    for (const auto* input : {&kv, &weights, &rotary}) {
      TORCH_CHECK(input->device() == kv.device() && input->scalar_type() == at::kBFloat16,
                  "expected BF16 draft inputs on one device");
    }
    TORCH_CHECK(positions.device() == kv.device() && positions.scalar_type() == at::kLong &&
                positions.dim() == 1 && positions.size(0) == kv.size(0),
                "expected one int64 position per context row");

    std::vector<CacheLayer> descriptors;
    descriptors.reserve(layers);
    if constexpr (fp8) {
      TORCH_CHECK(key_scales.size() == layers && value_scales.size() == layers, "expected K and V scales per layer");
    }
    for (int i = 0; i < layers; ++i) {
      auto layer = CacheLayer::describe<fp8>(pages[i], slots[i], kv, heads, kWidth);
      if constexpr (fp8) {
        layer.set_scales(key_scales[i], value_scales[i], kv.device(), heads);
      }
      descriptors.push_back(layer);
    }

    const c10::cuda::CUDAGuard guard(kv.device());
    ContextStore store{
        ContextProjection(kv), HeadRows(weights), HeadRows(rotary), positions.data_ptr<int64_t>(), rotary.size(0),
        positions.stride(0), layers, heads, 0, unsigned(heads), float(epsilon), {}};
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;

    auto layout = ContextLayout::Strided;
    if (store.kv.has_packets() && store.weights.has_packets() && store.rotary.has_packets()) {
      layout = kv.is_contiguous() && weights.is_contiguous() && rotary.is_contiguous() ? ContextLayout::Dense
                                                                                      : ContextLayout::Packets;
    }
    const auto packet_page = context_kernel<fp8, true>(layout);
    const auto strided_page = context_kernel<fp8, false>(layout);

    for (int64_t first = 0; first < layers; first += kLayers) {
      const int count = std::min<int64_t>(kLayers, layers - first);
      int64_t rows = 0;
      bool has_packets = true;
      for (int i = 0; i < count; ++i) {
        const auto& layer = descriptors[first + i];
        store.layers_in_launch[i] = layer;
        rows = std::max(rows, layer.slot_count);
        has_packets = has_packets && layer.has_packets<fp8>();
      }
      if (rows == 0) continue;

      store.first_layer = first;
      config.gridDim = dim3((rows * heads + kHeads - 1) / kHeads, count);
      const auto kernel = has_packets ? packet_page : strided_page;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, store));
    }
  }

  template <bool fp8, bool packed_page>
  static auto context_kernel(ContextLayout layout) {
    if (layout == ContextLayout::Dense) return draft_context_kernel<fp8, packed_page, ContextLayout::Dense>;
    if (layout == ContextLayout::Packets) return draft_context_kernel<fp8, packed_page, ContextLayout::Packets>;
    return draft_context_kernel<fp8, packed_page, ContextLayout::Strided>;
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("target_cache_store(Tensor key, Tensor value, Tensor(a!) page, Tensor slots,"
        " Tensor key_scale, Tensor value_scale) -> ()");
  m.def("draft_cache_store(Tensor key, Tensor value, Tensor(a!) page, Tensor slots,"
        " Tensor key_scale, Tensor value_scale) -> ()");
  m.def("draft_context_store(Tensor kv, Tensor positions, Tensor weights, Tensor rotary, Tensor(a!)[] pages,"
        " Tensor[] slots, float epsilon) -> ()");
  m.def("draft_context_store_fp8(Tensor kv, Tensor positions, Tensor weights, Tensor rotary, Tensor(a!)[] pages,"
        " Tensor[] slots, float epsilon, Tensor[] key_scales, Tensor[] value_scales) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("target_cache_store", &DraftContext::store_heads<kTargetWidth>);
  m.impl("draft_cache_store", &DraftContext::store_heads<kWidth>);
  m.impl("draft_context_store", &DraftContext::apply);
  m.impl("draft_context_store_fp8", &DraftContext::apply_fp8);
}
