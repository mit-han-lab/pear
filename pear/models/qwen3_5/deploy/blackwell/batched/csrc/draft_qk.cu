#include <ATen/ops/empty.h>
#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include "draft_head.cuh"
#include "static_fp8.cuh"
#include "sync.cuh"

namespace {

constexpr int kThreads = 64;  // Threads processing adjacent heads.
constexpr int kGridRows = UINT16_MAX;  // Maximum rows on the second grid axis.
constexpr int kHeads = kThreads / kLanes;

using QueryBytes = StaticFp8Vector<kVector>;

struct DraftHeads {
  HeadRows qkv, query_weight, key_weight, cache;
  const int64_t* positions;
  void* query;
  HeadVector* key;
  HeadVector* value;
  int query_heads;
  int key_heads;
  int64_t position_count, position_stride;
  int64_t rows;
  float epsilon;
  const float* query_scale;
  int heads_per_scale;

  template <bool fp8, bool packed>
  __device__ void run() const {
    const int heads = query_heads + key_heads;
    const int64_t row = int64_t(blockIdx.z) * gridDim.y + blockIdx.y;
    const int head = blockIdx.x * kHeads + threadIdx.x / kLanes;
    const int lane = threadIdx.x % kLanes;
    pdl_wait();
    pdl_launch_next();
    if (head >= heads || row >= rows) return;

    const auto position = positions[row * position_stride];
    CUDA_KERNEL_ASSERT(position >= 0 && position < position_count);
    const int64_t tile = int64_t(head) * kHeadVectors + lane;
    const auto& weights = head < query_heads ? query_weight : key_weight;
    HeadVector low, high;
    HeadVector::rotate(qkv.channels<packed>(row, tile), weights.channels<packed>(0, lane),
                       cache.channels<packed>(position, lane), low, high, epsilon);

    if (head < query_heads) {
      const int64_t offset = (row * query_heads + head) * kHeadVectors + lane;
      if constexpr (fp8) {
        const float scale = query_scale[heads_per_scale ? head / heads_per_scale : 0];
        const float inverse_scale = QueryBytes::gain(scale);
        auto* output = static_cast<QueryBytes*>(query) + offset;
        output[0] = QueryBytes::encode(low.values, inverse_scale);
        output[kLanes] = QueryBytes::encode(high.values, inverse_scale);
        return;
      }
      auto* output = static_cast<HeadVector*>(query) + offset;
      output[0] = low;
      output[kLanes] = high;
    } else {
      auto* output = key + (row * key_heads + head - query_heads) * kHeadVectors + lane;
      output[0] = low;
      output[kLanes] = high;
      if (value) {
        const auto source = qkv.channels<packed>(row, tile + int64_t(key_heads) * kHeadVectors);
        const int64_t index = output - key;
        value[index] = source[0];
        value[index + kLanes] = source[kLanes];
      }
    }
  }
};

template <bool fp8, bool packed>
__global__ void draft_qk_kernel(DraftHeads heads) { heads.run<fp8, packed>(); }

class DraftQK {
 public:
  static std::tuple<at::Tensor, at::Tensor> apply(const at::Tensor& qkv, const at::Tensor& positions,
                                                   const at::Tensor& query_weight, const at::Tensor& key_weight,
                                                   const at::Tensor& cache, int64_t query_heads, double epsilon,
                                                   const std::optional<at::Tensor>& query_scale) {
    return rotate(qkv, positions, query_weight, key_weight, cache, query_heads, epsilon, query_scale, nullptr);
  }

  static std::tuple<at::Tensor, at::Tensor, at::Tensor> with_value(
      const at::Tensor& qkv, const at::Tensor& positions, const at::Tensor& query_weight, const at::Tensor& key_weight,
      const at::Tensor& cache, int64_t query_heads, double epsilon, const std::optional<at::Tensor>& query_scale) {
    at::Tensor value;
    auto [query, key] = rotate(qkv, positions, query_weight, key_weight, cache, query_heads, epsilon, query_scale, &value);
    return {query, key, value};
  }

 private:
  static std::tuple<at::Tensor, at::Tensor> rotate(
      const at::Tensor& qkv, const at::Tensor& positions, const at::Tensor& query_weight, const at::Tensor& key_weight,
      const at::Tensor& cache, int64_t query_heads, double epsilon, const std::optional<at::Tensor>& query_scale,
      at::Tensor* value) {
    TORCH_CHECK(qkv.is_cuda() && qkv.dim() == 2 && qkv.size(0) <= INT_MAX, "expected packed draft QKV rows");
    for (const auto* tensor : {&qkv, &query_weight, &key_weight, &cache}) {
      TORCH_CHECK(tensor->device() == qkv.device() && tensor->scalar_type() == at::kBFloat16,
                  "expected BF16 draft tensors on one device");
    }
    TORCH_CHECK(query_weight.dim() == 1 && query_weight.numel() == kWidth && key_weight.sizes() == query_weight.sizes()
                && cache.dim() == 2 && cache.size(1) == kWidth, "incompatible draft norm or rotary dimensions");
    TORCH_CHECK(positions.device() == qkv.device() && positions.scalar_type() == at::kLong && positions.dim() == 1 &&
                positions.numel() == qkv.size(0), "expected one int64 position per row");
    const auto total_heads = qkv.size(1) / kWidth;
    TORCH_CHECK(qkv.size(1) % kWidth == 0 && query_heads > 0 && query_heads < total_heads &&
                total_heads <= INT_MAX && (total_heads - query_heads) % 2 == 0, "incompatible packed QKV head counts");
    const auto key_heads = (total_heads - query_heads) / 2;
    const auto head_blocks = (query_heads + key_heads + kHeads - 1) / kHeads;
    TORCH_CHECK(query_heads % key_heads == 0, "expected a whole query group per key head");

    if (query_scale) {
      TORCH_CHECK(query_scale->device() == qkv.device() && query_scale->scalar_type() == at::kFloat &&
                  query_scale->is_contiguous() && (query_scale->numel() == 1 || query_scale->numel() == key_heads),
                  "expected one FP32 query scale per tensor or KV head");
    }

    const c10::cuda::CUDAGuard guard(qkv.device());
    auto query = at::empty({qkv.size(0), query_heads * kWidth}, qkv.options().dtype(
        query_scale ? at::kFloat8_e4m3fn : at::kBFloat16));
    auto key = at::empty({qkv.size(0), key_heads * kWidth}, qkv.options());
    if (value) *value = at::empty(key.sizes(), qkv.options());
    if (qkv.size(0) == 0) return {query, key};

    DraftHeads heads{HeadRows(qkv), HeadRows(query_weight), HeadRows(key_weight), HeadRows(cache),
                    positions.data_ptr<int64_t>(),
                    query.data_ptr(), static_cast<HeadVector*>(key.data_ptr()),
                    value ? static_cast<HeadVector*>(value->data_ptr()) : nullptr,
                    int(query_heads), int(key_heads), cache.size(0), positions.stride(0), qkv.size(0), float(epsilon),
                    query_scale ? query_scale->data_ptr<float>() : nullptr,
                    query_scale && query_scale->numel() > 1 ? int(query_heads / key_heads) : 0};
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    const int64_t row_tiles = std::min<int64_t>(qkv.size(0), kGridRows);
    config.gridDim = dim3(head_blocks, row_tiles, (qkv.size(0) + row_tiles - 1) / row_tiles);
    config.blockDim = dim3(kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;
    const bool has_packets = heads.qkv.has_packets() && heads.query_weight.has_packets() &&
                             heads.key_weight.has_packets() && heads.cache.has_packets();
    const auto bf16 = has_packets ? draft_qk_kernel<false, true> : draft_qk_kernel<false, false>;
    const auto fp8 = has_packets ? draft_qk_kernel<true, true> : draft_qk_kernel<true, false>;
    const auto kernel = query_scale ? fp8 : bf16;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, heads));
    return {query, key};
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("draft_qk_rope(Tensor qkv, Tensor positions, Tensor query_weight, Tensor key_weight, Tensor cache,"
        " int query_heads, float epsilon, Tensor? query_scale=None) -> (Tensor, Tensor)");
  m.def("draft_qk_rope.with_value(Tensor qkv, Tensor positions, Tensor query_weight, Tensor key_weight, Tensor cache,"
        " int query_heads, float epsilon, Tensor? query_scale=None) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("draft_qk_rope", &DraftQK::apply);
  m.impl("draft_qk_rope.with_value", &DraftQK::with_value);
}
