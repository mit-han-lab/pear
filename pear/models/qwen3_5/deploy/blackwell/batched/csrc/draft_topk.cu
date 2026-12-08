#include <ATen/core/Tensor.h>
#include <ATen/cuda/detail/KernelUtils.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <torch/library.h>

#include "sync.cuh"

namespace {

constexpr int kCandidates = 16;  // Candidates in a draft selector row.
constexpr int kThreads = 128;    // Threads sorting consecutive rows.
constexpr unsigned kSign = 1u << 31;
constexpr unsigned kHalfWarp = (1u << kCandidates) - 1;

template <typename Word>
__global__ void finish_candidates(const int* ids, const Word* scores, int64_t* tokens, float* values,
                                  int64_t count) {
  const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  pdl_wait();
  pdl_launch_next();
  if (index >= count) return;

  const int lane = threadIdx.x % kCandidates;
  const unsigned mask = (threadIdx.x & kCandidates) ? kHalfWarp << kCandidates : kHalfWarp;
  const Word word = scores[index];
  unsigned bits = word;
  if constexpr (sizeof(Word) == sizeof(uint16_t)) bits <<= 16;  // Order BF16 by its original sign and payload.
  const unsigned order = bits & kSign ? ~bits : bits ^ kSign;
  const int token = ids[index];
  int rank = 0;
#pragma unroll
  for (int i = 0; i < kCandidates; ++i) {
    const unsigned peer = __shfl_sync(mask, order, i, kCandidates);
    rank += peer > order || (peer == order && i < lane);
  }

  const int64_t slot = index - lane + rank;
  tokens[slot] = token;
  if constexpr (sizeof(Word) == sizeof(uint16_t)) {
    values[slot] = __bfloat162float(__ushort_as_bfloat16(word));
  } else {
    values[slot] = __uint_as_float(bits);
  }
}

class DraftCandidates {
 public:
  static std::tuple<at::Tensor, at::Tensor> finish(const at::Tensor& ids, const at::Tensor& scores) {
    const bool has_bf16_scores = scores.scalar_type() == at::kBFloat16;
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == at::kInt && (has_bf16_scores || scores.scalar_type() == at::kFloat) &&
                ids.device() == scores.device() && ids.dim() == 2 && ids.size(1) == kCandidates &&
                scores.sizes() == ids.sizes() && ids.is_contiguous() && scores.is_contiguous(),
                "expected contiguous CUDA int32 IDs and BF16 or FP32 scores with sixteen columns");
    const c10::cuda::CUDAGuard guard(ids.device());
    auto tokens = at::empty_like(ids, ids.options().dtype(at::kLong));
    auto values = at::empty_like(scores, scores.options().dtype(at::kFloat));
    if (ids.numel() == 0) return {tokens, values};

    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(at::cuda::detail::GET_BLOCKS(ids.numel(), kThreads));
    config.blockDim = dim3(kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;
    auto launch = [&]<typename Word>() {
      C10_CUDA_CHECK(cudaLaunchKernelEx(&config, finish_candidates<Word>, ids.data_ptr<int>(),
                                        static_cast<const Word*>(scores.data_ptr()), tokens.data_ptr<int64_t>(),
                                        values.data_ptr<float>(), ids.numel()));
    };
    if (has_bf16_scores) launch.template operator()<uint16_t>();
    else launch.template operator()<uint32_t>();
    return {tokens, values};
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) { m.def("finish_draft_candidates(Tensor ids, Tensor scores) -> (Tensor, Tensor)"); }
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("finish_draft_candidates", &DraftCandidates::finish); }
