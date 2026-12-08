#include <ATen/ops/add.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <torch/library.h>

#include "sync.cuh"

namespace {

constexpr int kThreads = 128;  // lanes in one strip of an anchor row
constexpr int kElements = 8;   // BF16 elements in a vector store

template <typename T>
struct alignas(16) Vector {
  T values[kElements];
};

struct AnchorSum {
  __device__ static __nv_bfloat16 add(__nv_bfloat16 projection, __nv_bfloat16 skip) {
    return add(projection, __bfloat162float(skip));
  }

  __device__ static __nv_bfloat16 add(__nv_bfloat16 projection, float skip) {
    float sum;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(__bfloat162float(projection)), "f"(skip));
    return __float2bfloat16_rn(sum);
  }
};

template <typename Skip>
struct AnchorRows {
  const Vector<__nv_bfloat16>* hidden;
  const Vector<Skip>* residual;
  Vector<__nv_bfloat16>* columns;
  int64_t width;
  int64_t row_stride;

  __device__ void store() const {
    const int64_t column = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t index = int64_t(blockIdx.y) * width + column;
    pdl_wait();
    pdl_launch_next();
    if (column >= width) return;

    const auto input = hidden[index];
    const auto skip = residual[index];
    Vector<__nv_bfloat16> result;
#pragma unroll
    for (int i = 0; i < kElements; ++i) {
      result.values[i] = AnchorSum::add(input.values[i], skip.values[i]);
    }
    columns[int64_t(blockIdx.y) * row_stride + column] = result;
  }
};

template <int elements, typename Skip>
struct SplitAnchorRows {
  at::PackedTensorAccessor64<const float, 3> parts;
  const Skip* residual;
  __nv_bfloat16* columns;
  int64_t residual_row, residual_column, column_stride;

  __device__ void store() const {
    const int64_t row = blockIdx.x;
    const int64_t first = (int64_t(blockIdx.y) * blockDim.x + threadIdx.x) * elements;
    pdl_wait();
    pdl_launch_next();

    for (int64_t col = first; col < parts.size(2); col += int64_t(gridDim.y) * blockDim.x * elements) {
      if constexpr (elements == kElements) {
        const auto* source = reinterpret_cast<const Vector<float>*>(&parts[0][row][col]);
        auto sum = *source;
        for (int64_t split = 1; split < parts.size(0); ++split) {
          const auto tile = source[split * (parts.stride(0) / kElements)];
#pragma unroll
          for (int i = 0; i < kElements; ++i) sum.values[i] += tile.values[i];
        }

        Vector<__nv_bfloat16> result;
        Vector<Skip> skip;
        if (residual) skip = *reinterpret_cast<const Vector<Skip>*>(residual + row * residual_row + col);
#pragma unroll
        for (int i = 0; i < kElements; ++i) {
          result.values[i] = __float2bfloat16_rn(sum.values[i]);
          if (residual) result.values[i] = AnchorSum::add(result.values[i], skip.values[i]);
        }
        *reinterpret_cast<Vector<__nv_bfloat16>*>(columns + row * column_stride + col) = result;
      } else {
        float sum = parts[0][row][col];
        for (int64_t split = 1; split < parts.size(0); ++split) sum += parts[split][row][col];

        auto result = __float2bfloat16_rn(sum);
        if (residual) result = AnchorSum::add(result, residual[row * residual_row + col * residual_column]);
        columns[row * column_stride + col] = result;
      }
    }
  }

};

template <typename Rows>
__global__ void __launch_bounds__(kThreads) store_anchor(Rows rows) {
  rows.store();
}

class ResidualAnchor {
 public:
  static void apply(const at::Tensor& hidden, const at::Tensor& residual, at::Tensor columns) {
    TORCH_CHECK(hidden.dim() == 2 && residual.sizes() == hidden.sizes() && columns.sizes() == hidden.sizes(),
                "anchor rows must have matching [tokens, hidden] shapes");
    TORCH_CHECK(hidden.is_cuda() && residual.device() == hidden.device() && columns.device() == hidden.device() &&
                hidden.scalar_type() == at::kBFloat16 && (residual.scalar_type() == at::kFloat || residual.scalar_type() == at::kBFloat16) &&
                columns.scalar_type() == at::kBFloat16, "expected BF16 hidden and anchor rows with a BF16 or FP32 residual");
    if (!hidden.numel()) return;

    const c10::cuda::CUDAGuard guard(hidden.device());
    // Unaligned slices and very tall prefill batches retain the tensor iterator's strided store.
    if (!hidden.is_contiguous() || !residual.is_contiguous() || columns.stride(1) != 1 ||
        hidden.size(1) % kElements || columns.stride(0) % kElements ||
        hidden.size(0) > UINT16_MAX || !is_aligned(hidden) || !is_aligned(residual) || !is_aligned(columns)) {
      at::add_out(columns, hidden, residual);
      return;
    }

    const int64_t width = hidden.size(1) / kElements;
    auto launch_rows = [&]<typename Skip>() {
      const AnchorRows<Skip> rows{static_cast<const Vector<__nv_bfloat16>*>(hidden.data_ptr()),
                          static_cast<const Vector<Skip>*>(residual.data_ptr()),
                          static_cast<Vector<__nv_bfloat16>*>(columns.data_ptr()), width, columns.stride(0) / kElements};
      launch(rows, dim3((width + kThreads - 1) / kThreads, hidden.size(0)));
    };
    if (residual.scalar_type() == at::kBFloat16) launch_rows.template operator()<__nv_bfloat16>();
    else launch_rows.template operator()<float>();
  }

  static void store_partials(const at::Tensor& hidden, const std::optional<at::Tensor>& residual, at::Tensor columns) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dim() == 3 && hidden.scalar_type() == at::kFloat && hidden.size(0) > 0,
                "expected CUDA FP32 partials in split, token and hidden order");
    TORCH_CHECK(columns.device() == hidden.device() && columns.scalar_type() == at::kBFloat16 &&
                columns.sizes() == hidden.sizes().slice(1) && columns.stride(1) == 1 &&
                columns.stride(0) >= columns.size(1), "expected disjoint BF16 anchor rows");
    TORCH_CHECK(!residual || (residual->device() == hidden.device() && (residual->scalar_type() == at::kFloat || residual->scalar_type() == at::kBFloat16) &&
                residual->sizes() == columns.sizes()), "expected BF16 or FP32 residual rows matching the anchor");
    if (!columns.numel()) return;

    const c10::cuda::CUDAGuard guard(hidden.device());
    TORCH_CHECK(columns.size(0) <= INT_MAX, "too many split anchor rows");
    auto launch_tiles = [&]<int elements, typename Skip>() {
      const SplitAnchorRows<elements, Skip> rows{hidden.packed_accessor64<const float, 3>(),
                                           residual ? static_cast<const Skip*>(residual->data_ptr()) : nullptr,
                                           static_cast<__nv_bfloat16*>(columns.data_ptr()),
                                           residual ? residual->stride(0) : 0, residual ? residual->stride(1) : 0,
                                           columns.stride(0)};
      const int64_t strips = (columns.size(1) - 1) / (elements * kThreads) + 1;
      launch(rows, dim3(columns.size(0), std::min<int64_t>(strips, UINT16_MAX)));
    };

    const bool vectorized = hidden.is_contiguous() && is_aligned(hidden) && columns.size(1) % kElements == 0 &&
                            is_aligned(columns) && columns.stride(0) % kElements == 0 &&
                            (!residual || (residual->is_contiguous() && is_aligned(*residual)));
    if (residual && residual->scalar_type() == at::kBFloat16) {
      if (vectorized) launch_tiles.template operator()<kElements, __nv_bfloat16>();
      else launch_tiles.template operator()<1, __nv_bfloat16>();
    } else {
      if (vectorized) launch_tiles.template operator()<kElements, float>();
      else launch_tiles.template operator()<1, float>();
    }
  }

 private:
  template <typename Rows>
  static void launch(Rows rows, dim3 grid) {
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = dim3(kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, store_anchor<Rows>, rows));
  }

  static bool is_aligned(const at::Tensor& tensor) {
    return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(Vector<float>) == 0;
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("store_split_anchor(Tensor hidden, Tensor? residual, Tensor(a!) columns) -> ()");
  m.def("store_anchor(Tensor hidden, Tensor residual, Tensor(a!) columns) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("store_split_anchor", &ResidualAnchor::store_partials);
  m.impl("store_anchor", &ResidualAnchor::apply);
}
