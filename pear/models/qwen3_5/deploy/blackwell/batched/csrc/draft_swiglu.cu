#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda/std/bit>
#include <torch/library.h>

#include "sync.cuh"

namespace {

constexpr int kThreads = 128;  // Threads copying contiguous gate, up and output vectors.
constexpr int kVector = 8, kWideVector = 16;  // BF16 elements per aligned transfer.
constexpr int kWideRows = 512;  // Minimum rows to use the wider memory transactions.
constexpr int kStrided = -1;  // Packets whose channels lack a common alignment across rows.

template <int elements>
struct alignas(elements * sizeof(__nv_bfloat16)) Tile {
  __nv_bfloat16 values[elements];

  template <int skew, unsigned start = 0>
  __device__ void load(const __nv_bfloat16* src) {
    // Take the largest naturally aligned piece that still fits inside this vector.
    constexpr unsigned offset = skew + start;
    constexpr unsigned alignment = offset ? offset & -offset : elements;
    constexpr unsigned capacity = cuda::std::bit_floor(elements - start);
    constexpr unsigned count = alignment < capacity ? alignment : capacity;
    const auto piece = *reinterpret_cast<const Tile<count>*>(src + start);
#pragma unroll
    for (unsigned i = 0; i < count; ++i) values[start + i] = piece.values[i];

    if constexpr (start + count < elements) load<skew, start + count>(src);
  }

  __device__ void load(const __nv_bfloat16* src, unsigned skew) {
    if (!skew) return load<0>(src);
    switch (skew % (kVector / 2)) {
      case 0: return load<kVector / 2>(src);
      case 1: return load<1>(src);
      case 2: return load<2>(src);
      default: return load<3>(src);
    }
  }
};

struct DraftActivation {
  const __nv_bfloat16* input;
  void* output;
  int64_t rows, row_stride, channel_stride;
  int columns;  // Vectors in each half of a projection row.

  template <int elements, int skew>
  __device__ void run() const {
    const int64_t row = int64_t(blockIdx.z) * gridDim.y + blockIdx.y;
    const int column = blockIdx.x * kThreads + threadIdx.x;
    pdl_wait();
    pdl_launch_next();
    if (column >= columns || row >= rows) return;

    const int64_t width = int64_t(columns) * elements;
    const auto* source = input + row * row_stride;
    const int64_t first = int64_t(column) * elements;
    Tile<elements> gate, up;
    if constexpr (skew == kStrided) {
      const auto* channels = source + first * channel_stride;
      if (channel_stride == 1) {
        const auto offset = reinterpret_cast<uintptr_t>(channels) / sizeof(__nv_bfloat16) % elements;
        gate.load(channels, offset);
        up.load(channels + width, offset);
      } else {
#pragma unroll
        for (int i = 0; i < elements; ++i) {
          gate.values[i] = channels[i * channel_stride];
          up.values[i] = channels[(width + i) * channel_stride];
        }
      }
    } else {
      gate.template load<skew>(source + first);
      up.template load<skew>(source + first + width);
    }

    Tile<elements> product;
#pragma unroll
    for (int i = 0; i < elements; ++i) {
      const float x = __bfloat162float(gate.values[i]);
      float silu;
      // Full-range division preserves the sigmoid tail for large negative gates.
      asm("div.full.f32 %0, %1, %2;" : "=f"(silu) : "f"(x), "f"(1.f + __expf(-x)));
      const float activation = __bfloat162float(__float2bfloat16_rn(silu));

      // The worker adds positive zero to up and multiplies after rounding SiLU to BF16.
      float scale, value;
      asm("add.rn.f32 %0, %1, 0f00000000;" : "=f"(scale) : "f"(__bfloat162float(up.values[i])));
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(activation), "f"(scale));
      product.values[i] = __float2bfloat16_rn(value);
    }

    static_cast<Tile<elements>*>(output)[row * columns + column] = product;
  }
};

template <int elements, int skew = 0>
__global__ void draft_activation_kernel(DraftActivation activation) { activation.run<elements, skew>(); }

class DraftSwiGlu {
 public:
  static at::Tensor apply(const at::Tensor& input) {
    TORCH_CHECK(input.is_cuda() && input.dim() == 2 && input.scalar_type() == at::kBFloat16,
                "expected BF16 gate and up projection rows");
    const int64_t rows = input.size(0), width = input.size(1) / 2;
    TORCH_CHECK(width && width <= INT_MAX && input.size(1) % 2 == 0, "expected equal gate and up widths");

    const c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty({rows, width}, input.options());
    if (!rows) return output;

    const auto address = reinterpret_cast<uintptr_t>(input.data_ptr());
    const bool has_vectors = width % kVector == 0;
    const bool has_packets = has_vectors && input.stride(1) == 1 && input.stride(0) % kVector == 0;
    const bool use_wide = has_packets && rows >= kWideRows && width % kWideVector == 0 &&
                          input.stride(0) % kWideVector == 0 && address % alignof(Tile<kWideVector>) == 0;
    const int elements = use_wide ? kWideVector : (has_vectors ? kVector : 1);
    const int columns = width / elements;
    const int64_t planes = 1 + (rows - 1) / UINT16_MAX;
    TORCH_CHECK(planes <= UINT16_MAX, "draft activation exceeds the CUDA row grid");
    const DraftActivation activation{static_cast<const __nv_bfloat16*>(input.data_ptr()), output.data_ptr(),
                                     rows, input.stride(0), input.stride(1), columns};

    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1 + (columns - 1) / kThreads, 1 + (rows - 1) / planes, planes);
    config.blockDim = dim3(kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;

    // Offsets four BF16 elements apart have the same naturally aligned pieces within a narrow packet.
    static constexpr auto half = kVector / 2;
    static constexpr decltype(&draft_activation_kernel<kVector>) offset_kernels[half] = {
        draft_activation_kernel<kVector, half>, draft_activation_kernel<kVector, 1>,
        draft_activation_kernel<kVector, 2>, draft_activation_kernel<kVector, 3>};
    const auto skew = address / sizeof(__nv_bfloat16) % kVector;
    auto kernel = skew ? offset_kernels[skew % half] : draft_activation_kernel<kVector>;
    if (use_wide) kernel = draft_activation_kernel<kWideVector>;
    if (!has_packets) kernel = has_vectors ? draft_activation_kernel<kVector, kStrided>
                                           : draft_activation_kernel<1, kStrided>;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, activation));
    return output;
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) { m.def("draft_swiglu(Tensor input) -> Tensor"); }
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("draft_swiglu", &DraftSwiGlu::apply); }
