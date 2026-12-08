#include <ATen/core/Tensor.h>
#include <ATen/MemoryOverlap.h>
#include <climits>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <torch/library.h>

#include "sync.cuh"

namespace {

constexpr int kThreads = 1024;  // Lanes in the draft norm's single-request reduction.
constexpr int kDraftWidth = 5120;  // Channels in the dense draft residual.
constexpr int kWarp = 32;
constexpr int kDraftThreads = 160;  // Each warp reduces four independent strips of a dense draft row.
constexpr int kElements = sizeof(uint4) / sizeof(__nv_bfloat16);

struct alignas(alignof(uint4)) Packet {
  __nv_bfloat16 values[kElements];
};

struct DraftNormRow {
  __nv_bfloat16 *hidden, *residual;
  const __nv_bfloat16* weight;
  int width;
  float epsilon;

  template <bool aligned>
  __device__ static Packet load(const __nv_bfloat16* input, int64_t packet) {
    if constexpr (aligned) {
      return reinterpret_cast<const Packet*>(input)[packet];
    } else {
      Packet result;
#pragma unroll
      for (int i = 0; i < kElements; ++i) result.values[i] = input[packet * kElements + i];
      return result;
    }
  }

  template <bool aligned>
  __device__ static void store(__nv_bfloat16* output, int64_t packet, const Packet& values) {
    if constexpr (aligned) {
      reinterpret_cast<Packet*>(output)[packet] = values;
    } else {
#pragma unroll
      for (int i = 0; i < kElements; ++i) output[packet * kElements + i] = values.values[i];
    }
  }

  template <bool aligned>
  __device__ float add_residual(int64_t packet, Packet& values) const {
    const Packet input = load<aligned>(hidden, packet), skip = load<aligned>(residual, packet);
    float squares = 0.f;
#pragma unroll
    for (int i = 0; i < kElements; i += 2) {
      values.values[i] = __hadd(input.values[i], skip.values[i]);
      values.values[i + 1] = __hadd(input.values[i + 1], skip.values[i + 1]);
      const float x = __bfloat162float(values.values[i]), y = __bfloat162float(values.values[i + 1]);
      squares = __fadd_rn(squares, __fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)));
    }
    store<aligned>(residual, packet, values);
    return squares;
  }

  template <bool aligned>
  __device__ void normalize(int64_t packet, int column, Packet values, float inverse) const {
    const Packet gains = load<aligned>(weight, column);
#pragma unroll
    for (int i = 0; i < kElements; ++i) {
      float scaled, product;
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(scaled) : "f"(__bfloat162float(values.values[i])), "f"(inverse));
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(scaled), "f"(__bfloat162float(gains.values[i])));
      values.values[i] = __float2bfloat16_rn(product);
    }
    store<aligned>(hidden, packet, values);
  }
};

template <bool aligned>
__global__ void __launch_bounds__(kThreads) draft_norm_kernel(DraftNormRow row) {
  using Reduction = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduction::TempStorage scratch;
  __shared__ float inverse;
  const int column = threadIdx.x;
  const bool has_packet = column < row.width / kElements;
  const int64_t packet = int64_t(blockIdx.x) * (row.width / kElements) + column;
  Packet values;
  pdl_wait();
  pdl_launch_next();

  const float squares = has_packet ? row.add_residual<aligned>(packet, values) : 0.f;
  const float total = Reduction(scratch).Sum(squares);
  if (column == 0) inverse = rsqrtf(__fadd_rn(__fdiv_rn(total, float(row.width)), row.epsilon));
  __syncthreads();
  if (has_packet) row.normalize<aligned>(packet, column, values, inverse);
}

__global__ void __launch_bounds__(kDraftThreads) draft_norm_tiled_kernel(DraftNormRow row) {
  constexpr int packets = kDraftWidth / kElements, strips = packets / kDraftThreads, warps = packets / kWarp;
  static_assert(packets % kDraftThreads == 0 && kDraftThreads % kWarp == 0);
  __shared__ float warp_sums[warps], inverse;
  const int lane = threadIdx.x;
  const int64_t first_packet = int64_t(blockIdx.x) * packets + lane;
  Packet values[strips];
  pdl_wait();
  pdl_launch_next();

  // Each strip retains the packet pairs and shuffle order of one set of warps in the single-request reduction.
#pragma unroll
  for (int strip = 0; strip < strips; ++strip) {
    float sum = row.add_residual<true>(first_packet + strip * kDraftThreads, values[strip]);
#pragma unroll
    for (int offset = 1; offset < kWarp; offset *= 2) {
      const float peer = __shfl_down_sync(0xffffffff, sum, offset);
      sum = __fadd_rn(sum, peer);
    }
    if (lane % kWarp == 0) warp_sums[(strip * kDraftThreads + lane) / kWarp] = sum;
  }
  __syncthreads();

  if (lane == 0) {
    float total = warp_sums[0];
#pragma unroll
    for (int warp = 1; warp < warps; ++warp) total = __fadd_rn(total, warp_sums[warp]);
    inverse = rsqrtf(__fadd_rn(__fdiv_rn(total, float(kDraftWidth)), row.epsilon));
  }
  __syncthreads();

#pragma unroll
  for (int strip = 0; strip < strips; ++strip) {
    const int offset = strip * kDraftThreads;
    row.normalize<true>(first_packet + offset, lane + offset, values[strip], inverse);
  }
}

class DraftResidualNorm {
 public:
  static void apply(at::Tensor input, at::Tensor residual, const at::Tensor& weight, double epsilon) {
    TORCH_CHECK(input.is_cuda() && residual.device() == input.device() && weight.device() == input.device() &&
                input.scalar_type() == at::kBFloat16 && residual.scalar_type() == input.scalar_type() &&
                weight.scalar_type() == input.scalar_type(), "expected BF16 draft norm tensors on one CUDA device");
    TORCH_CHECK(input.dim() == 2 && input.sizes() == residual.sizes() && weight.dim() == 1 &&
                weight.numel() == input.size(1) && weight.numel() > 0 && weight.numel() <= kThreads * kElements &&
                weight.numel() % kElements == 0 && input.size(0) <= INT_MAX &&
                input.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
                "expected contiguous draft norm rows with one packet per active lane");

    if (!input.numel()) return;
    at::assert_no_overlap(input, residual);
    at::assert_no_overlap(input, weight);
    at::assert_no_overlap(residual, weight);

    const c10::cuda::CUDAGuard guard(input.device());
    const DraftNormRow row{static_cast<__nv_bfloat16*>(input.data_ptr()),
                           static_cast<__nv_bfloat16*>(residual.data_ptr()),
                           static_cast<const __nv_bfloat16*>(weight.data_ptr()), int(weight.numel()), float(epsilon)};
    const auto addresses = reinterpret_cast<uintptr_t>(row.hidden) | reinterpret_cast<uintptr_t>(row.residual) |
                           reinterpret_cast<uintptr_t>(row.weight);
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(input.size(0));
    const bool is_aligned = addresses % alignof(Packet) == 0;
    const bool use_tiles = is_aligned && row.width == kDraftWidth;
    config.blockDim = dim3(use_tiles ? kDraftThreads : kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &attribute;
    config.numAttrs = 1;
    auto kernel = is_aligned ? draft_norm_kernel<true> : draft_norm_kernel<false>;
    if (use_tiles) kernel = draft_norm_tiled_kernel;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, row));
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("draft_residual_norm_(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float epsilon) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("draft_residual_norm_", &DraftResidualNorm::apply); }
