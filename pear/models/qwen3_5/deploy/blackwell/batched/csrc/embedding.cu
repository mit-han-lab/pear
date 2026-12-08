#include <ATen/ops/empty.h>
#include <ATen/ops/index_select.h>
#include <ATen/ops/mul.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <torch/library.h>

#include "sync.cuh"

namespace {

constexpr int kThreads = 128;  // Lanes copying one strip of a vocabulary row.
constexpr int kVectorStrips = 5;  // Strips of aligned vocabulary packets per block.
constexpr int kScalarStrips = 10;  // Strips of individual strided channels per block.
constexpr int kElements = sizeof(uint4) / sizeof(at::BFloat16);

template <int elements>
struct alignas(elements * sizeof(__nv_bfloat16)) EmbeddingVector {
  __nv_bfloat16 values[elements];
};

struct EmbeddingRows {
  const void* weight;
  void* output;
  int64_t vocab_size, width;
  int64_t row_stride, column_stride, id_stride;
  float scale;

  template <typename Index, int elements, bool scaled>
  __device__ void gather(const Index* ids) const {
    using Vector = EmbeddingVector<elements>;
    constexpr int strips = elements == 1 ? kScalarStrips : kVectorStrips;
    const int64_t column = int64_t(blockIdx.y) * kThreads * strips + threadIdx.x;
    pdl_wait();
    pdl_launch_next();
    if (column >= width) return;

    const int64_t token = ids[blockIdx.x * id_stride];
    CUDA_KERNEL_ASSERT(token >= 0 && token < vocab_size);
    const auto* source = static_cast<const Vector*>(weight) + token * row_stride;
    auto* row = static_cast<Vector*>(output) + blockIdx.x * width;
    Vector tiles[strips];
#pragma unroll
    for (int strip = 0; strip < strips; ++strip) {
      const int64_t index = column + strip * kThreads;
      if (index < width) tiles[strip] = source[elements == 1 ? index * column_stride : index];
    }

#pragma unroll
    for (int strip = 0; strip < strips; ++strip) {
      const int64_t index = column + strip * kThreads;
      if (index >= width) continue;
      if constexpr (scaled) {
        auto& values = tiles[strip].values;
#pragma unroll
        for (int i = 0; i < elements; ++i) {
          float value;
          asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(__bfloat162float(values[i])), "f"(scale));
          values[i] = __float2bfloat16_rn(value);
        }
      }
      row[index] = tiles[strip];
    }
  }
};

template <typename Index, int elements, bool scaled>
__global__ void __launch_bounds__(kThreads) embedding_kernel(EmbeddingRows rows, const Index* ids) {
  rows.gather<Index, elements, scaled>(ids);
}

class TokenEmbedding {
 public:
  static at::Tensor apply(const at::Tensor& ids, const at::Tensor& weight, std::optional<double> scale) {
    TORCH_CHECK(ids.dim() == 1 && weight.dim() == 2 && ids.is_cuda() && weight.device() == ids.device(),
                "expected token IDs and vocabulary rows on one CUDA device");
    TORCH_CHECK((ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) &&
                weight.scalar_type() == at::kBFloat16, "expected integer IDs and BF16 vocabulary rows");

    const c10::cuda::CUDAGuard guard(ids.device());
    const int64_t width = weight.size(1);
    const bool has_vectors = weight.stride(1) == 1 && width % kElements == 0 && weight.stride(0) % kElements == 0 &&
                             reinterpret_cast<uintptr_t>(weight.data_ptr()) % alignof(uint4) == 0;
    const int elements = has_vectors ? kElements : 1;
    const int64_t columns = width / elements;
    const int tile = kThreads * (has_vectors ? kVectorStrips : kScalarStrips);
    if (!width || ids.numel() > INT_MAX || (columns - 1) / tile >= UINT16_MAX) {
      auto rows = at::index_select(weight, 0, ids);
      return scale ? at::mul(rows, *scale) : rows;
    }

    auto output = at::empty({ids.numel(), width}, weight.options());
    if (!ids.numel()) return output;

    const EmbeddingRows rows{weight.data_ptr(), output.data_ptr(), weight.size(0), columns, weight.stride(0) / elements,
                             weight.stride(1), ids.stride(0), float(scale.value_or(1.0))};
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(ids.numel(), 1 + (columns - 1) / tile);
    config.blockDim = dim3(kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;

    if (ids.scalar_type() == at::kInt) launch<int32_t>(config, rows, ids, has_vectors, scale.has_value());
    else launch<int64_t>(config, rows, ids, has_vectors, scale.has_value());
    return output;
  }

 private:
  template <typename Index>
  static void launch(const cudaLaunchConfig_t& config, const EmbeddingRows& rows, const at::Tensor& ids, bool has_vectors,
                     bool has_scale) {
    auto packet = has_scale ? embedding_kernel<Index, kElements, true> : embedding_kernel<Index, kElements, false>;
    auto scalar = has_scale ? embedding_kernel<Index, 1, true> : embedding_kernel<Index, 1, false>;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, has_vectors ? packet : scalar, rows, ids.data_ptr<Index>()));
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("token_embedding(Tensor ids, Tensor weight, float? scale=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("token_embedding", &TokenEmbedding::apply);
}
