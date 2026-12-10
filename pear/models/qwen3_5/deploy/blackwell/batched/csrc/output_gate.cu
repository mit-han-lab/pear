#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <ATen/ops/empty_like.h>
#include <torch/library.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "static_fp8.cuh"
#include "sync.cuh"

extern "C" __device__ float __nv_expf(float);

namespace {

constexpr int kThreads = 256;  // threads in a strip of gate vectors
constexpr int kQuantThreads = 128;  // threads in a strip of scaled FP8 codes
constexpr int kVector = 8;     // BF16 elements in an aligned access
constexpr int kCtasPerSm = 2;  // resident gate CTAs per SM

struct alignas(16) Bf16Vector {
  __nv_bfloat16 values[kVector];
};

struct OutputGate {
  const Bf16Vector* input;
  const Bf16Vector* gate;
  void* output;
  const float* scale;
  int64_t rows;
  int64_t row_vectors;
  int64_t row_stride;
  int64_t heads;
  int64_t head_vectors;
  int64_t head_stride;

  template <bool packed_heads, bool fp8>
  __device__ void run() const {
    pdl_wait();

    const float gain = fp8 ? StaticFp8Vector<kVector>::gain(*scale) : 0.f;
    pdl_launch_next();
    for (int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
      if constexpr (packed_heads) {
        const int warp = threadIdx.x / warpSize, lane = threadIdx.x % warpSize;
        const int warps = blockDim.x / warpSize;
        for (int64_t head = blockIdx.x * warps + warp; head < heads; head += gridDim.x * warps) {
          for (int64_t channel = lane; channel < head_vectors; channel += warpSize)
            apply<fp8>(row * row_vectors + head * head_vectors + channel,
                       row * row_stride + head * head_stride + channel, gain);
        }
      } else {
        for (int64_t column = blockIdx.x * blockDim.x + threadIdx.x; column < row_vectors;
             column += gridDim.x * blockDim.x)
          apply<fp8>(row * row_vectors + column, row * row_stride + column, gain);
      }
    }
  }

 private:
  template <bool fp8>
  __device__ void apply(int64_t index, int64_t offset, float gain) const {
    const Bf16Vector weights = gate[offset], values = input[index];
    Bf16Vector result;
#pragma unroll
    for (int i = 0; i < kVector; ++i) {
      const float denominator = __fadd_rn(1.f, __nv_expf(-__bfloat162float(weights.values[i])));
      // Preserve IEEE denormals through the sigmoid and product even under fast math.
      float sigmoid, product;
      asm("div.rn.f32 %0, %1, %2;" : "=f"(sigmoid) : "f"(1.f), "f"(denominator));
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(__bfloat162float(values.values[i])), "f"(sigmoid));
      result.values[i] = __float2bfloat16_rn(product);
    }
    if constexpr (fp8) {
      using Codes = StaticFp8Vector<kVector>;
      static_cast<Codes*>(output)[index] = Codes::encode(result.values, gain);
    } else {
      static_cast<Bf16Vector*>(output)[index] = result;
    }
  }
};

template <bool packed_heads, bool fp8>
__global__ void __launch_bounds__(kThreads) output_gate_kernel(OutputGate gate) {
  gate.run<packed_heads, fp8>();
}

class AttentionGate {
 public:
  static at::Tensor apply(const at::Tensor& x, const at::Tensor& gate, const std::optional<at::Tensor>& scale) {
    const bool has_heads = gate.dim() == 3;
    TORCH_CHECK(x.dim() == 2 && (gate.dim() == 2 || has_heads) && x.size(0) == gate.size(0),
                "output_gate: expected x[T,D] and gate[T,D] or gate[T,H,Dh]");
    TORCH_CHECK((has_heads ? gate.size(1) * gate.size(2) : gate.size(1)) == x.size(1),
                "output_gate: gate and input widths differ");
    TORCH_CHECK(x.is_cuda() && x.device() == gate.device() && x.scalar_type() == at::kBFloat16 &&
                gate.scalar_type() == at::kBFloat16, "output_gate: expected BF16 tensors on the same GPU");
    TORCH_CHECK(x.is_contiguous() && gate.stride(-1) == 1 && gate.size(-1) % kVector == 0 &&
                gate.stride(0) % kVector == 0 && (!has_heads || gate.stride(1) % kVector == 0) &&
                reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(Bf16Vector) == 0 &&
                reinterpret_cast<uintptr_t>(gate.data_ptr()) % alignof(Bf16Vector) == 0,
                "output_gate: expected vector-aligned gate heads and contiguous input");

    const c10::cuda::CUDAGuard guard(x.device());
    if (scale) {
      TORCH_CHECK(scale->device() == x.device() && scale->scalar_type() == at::kFloat && scale->numel() == 1,
                  "output_gate: expected a scalar FP32 projection scale on the input device");
    }
    auto output = at::empty_like(x, x.options().dtype(scale ? at::kFloat8_e4m3fn : at::kBFloat16));
    if (x.numel() == 0) return output;
    OutputGate args{static_cast<const Bf16Vector*>(x.data_ptr()), static_cast<const Bf16Vector*>(gate.data_ptr()),
                    output.data_ptr(), scale ? scale->data_ptr<float>() : nullptr, x.size(0), x.size(1) / kVector,
                    gate.stride(0) / kVector, has_heads ? gate.size(1) : 1, gate.size(-1) / kVector, gate.stride(1) / kVector};
    const int64_t grid_limit = kCtasPerSm * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    const int threads = scale ? kQuantThreads : kThreads;
    const int warps = threads / 32;
    const int64_t row_strips = has_heads ? (args.heads + warps - 1) / warps
                                         : (args.row_vectors + threads - 1) / threads;
    const int64_t strips = std::min(grid_limit, row_strips);
    const int64_t row_limit = scale ? UINT16_MAX : grid_limit / strips;
    config.gridDim = dim3(strips, std::min(args.rows, row_limit));
    config.blockDim = dim3(threads);
    config.stream = at::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;
    const auto kernel = scale ? (has_heads ? output_gate_kernel<true, true> : output_gate_kernel<false, true>)
                              : (has_heads ? output_gate_kernel<true, false> : output_gate_kernel<false, false>);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, args));
    return output;
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("output_gate(Tensor x, Tensor gate, Tensor? scale=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("output_gate", &AttentionGate::apply); }
