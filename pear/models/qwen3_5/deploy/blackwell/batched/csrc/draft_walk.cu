#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include "sync.cuh"

namespace {

constexpr int kCandidates = 16;    // Candidate lanes in each conditional score row.
constexpr int kProposalSteps = 7;  // Draft positions following the anchor in a full query block.
constexpr int kStepTile = 8;       // Steps staged together before walking their predecessor links.
constexpr int kThreads = 512;      // Threads loading one request's score tile.
constexpr int kCrowdedThreads = kThreads / 2;  // Shorter blocks when several requests share each SM.
constexpr int kEdges = kCandidates * kCandidates;
constexpr unsigned kLanes = (1u << kCandidates) - 1;

struct CandidateWalk {
  const int64_t* ids;
  const float* scores;
  const int64_t* mapping;
  int64_t* tokens;
  float* realized;
  int steps;
  int64_t id_request_stride, id_step_stride, id_lane_stride;
  int64_t score_request_stride, score_step_stride, predecessor_stride, successor_stride, mapping_stride;

  template <typename Packet, bool has_strides, bool single_tile>
  __device__ void run() const {
    constexpr int elements = sizeof(Packet) / sizeof(float);
    static_assert(!has_strides || elements == 1);
    static_assert(kCandidates % elements == 0 && kProposalSteps <= kStepTile);
    __shared__ __align__(alignof(float4)) float edges[kStepTile * kEdges];
    __shared__ int64_t candidates[kStepTile * kCandidates];
    const int length = single_tile ? kProposalSteps : steps;
    const int64_t start = int64_t(blockIdx.x) * length;
    const int lane = threadIdx.x;
    pdl_wait();
    if (mapping[start * mapping_stride] < 0) return;

    int previous = 0;
    for (int64_t first = 0; first < length; first += kStepTile) {
      const int count = min(int64_t(kStepTile), length - first);
      const int64_t row = start + first;
      const auto* id_rows = ids + (has_strides ? blockIdx.x * id_request_stride + first * id_step_stride
                                               : row * kCandidates);

      for (int i = lane; i < count * kCandidates; i += blockDim.x) {
        const int64_t offset = has_strides ? (i / kCandidates) * id_step_stride + (i % kCandidates) * id_lane_stride
                                           : i;
        candidates[i] = id_rows[offset];
      }

      const auto* score_rows = scores + (has_strides ? blockIdx.x * score_request_stride + first * score_step_stride
                                                     : row * kEdges);
      const auto* source = reinterpret_cast<const Packet*>(score_rows);
      auto* tile = reinterpret_cast<Packet*>(edges);

      for (int i = lane; i < count * kEdges / elements; i += blockDim.x) {
        // The anchor fixes the first predecessor at candidate zero.
        if (!first && i >= kCandidates / elements && i < kEdges / elements) continue;
        if constexpr (has_strides) {
          const int64_t offset = (i / kEdges) * score_step_stride + (i % kEdges / kCandidates) * predecessor_stride +
                                 (i % kCandidates) * successor_stride;
          tile[i] = source[offset];
        } else {
          tile[i] = source[i];
        }
      }
      if (single_tile || first + count == length) pdl_launch_next();
      __syncthreads();

      if (lane < kCandidates) {
        for (int i = 0; i < count; ++i) {
          float score = edges[i * kEdges + previous * kCandidates + lane];
          realized[(row + i) * kCandidates + lane] = score;
          int index = lane;
#pragma unroll
          for (int offset = kCandidates / 2; offset > 0; offset >>= 1) {
            const float peer = __shfl_xor_sync(kLanes, score, offset);
            const int peer_index = __shfl_xor_sync(kLanes, index, offset);
            // Match the worker's ordered butterfly, including ties, unordered pairs and FP32 subnormals.
            int keep;
            asm("{ .reg .pred g, e, l; setp.gt.f32 g, %1, %2; setp.eq.f32 e, %1, %2; "
                "setp.lt.s32 l, %3, %4; and.pred e, e, l; or.pred g, g, e; selp.u32 %0, 1, 0, g; }"
                : "=r"(keep) : "f"(score), "f"(peer), "r"(index), "r"(peer_index));
            score = keep ? score : peer;
            index = keep ? index : peer_index;
          }
          if (lane == 0) tokens[row + i] = candidates[i * kCandidates + index];
          previous = index;
        }
      }
      if constexpr (!single_tile) __syncthreads();
    }
  }
};

template <typename Packet, bool has_strides = false, bool single_tile = (sizeof(Packet) > sizeof(float))>
__global__ void __launch_bounds__(kThreads) draft_walk_kernel(CandidateWalk walk) {
  walk.run<Packet, has_strides, single_tile>();
}

class GreedyDraftWalk {
 public:
  static void apply(const at::Tensor& ids, const at::Tensor& scores, const at::Tensor& mapping,
                    const at::Tensor& tokens, const at::Tensor& realized) {
    TORCH_CHECK(ids.is_cuda() && ids.dim() == 3 && ids.size(2) == kCandidates && ids.scalar_type() == at::kLong,
                "expected CUDA int64 candidate IDs in request, step and candidate order");
    const int64_t rows = ids.size(0), steps = ids.size(1);
    TORCH_CHECK(steps > 0 && steps <= INT_MAX && rows <= INT_MAX &&
                scores.sizes() == at::IntArrayRef({rows, steps, kCandidates, kCandidates}) &&
                mapping.sizes() == at::IntArrayRef({rows * steps}) &&
                tokens.sizes() == at::IntArrayRef({rows, steps}) && realized.sizes() == ids.sizes(),
                "incompatible greedy candidate walk shapes");
    TORCH_CHECK(scores.scalar_type() == at::kFloat && mapping.scalar_type() == at::kLong &&
                tokens.scalar_type() == at::kLong && realized.scalar_type() == at::kFloat,
                "expected FP32 scores and int64 mapping and tokens");
    TORCH_CHECK(tokens.is_contiguous() && realized.is_contiguous(), "expected contiguous candidate walk outputs");
    for (const at::Tensor* tensor : {&scores, &mapping, &tokens, &realized}) {
      TORCH_CHECK(tensor->device() == ids.device(), "expected candidate walk buffers on one device");
    }
    if (!rows) return;

    const c10::cuda::CUDAGuard guard(ids.device());
    const CandidateWalk walk{ids.data_ptr<int64_t>(), scores.data_ptr<float>(), mapping.data_ptr<int64_t>(),
                             tokens.data_ptr<int64_t>(), realized.data_ptr<float>(), int(steps),
                             ids.stride(0), ids.stride(1), ids.stride(2), scores.stride(0), scores.stride(1),
                             scores.stride(2), scores.stride(3), mapping.stride(0)};
    cudaLaunchAttribute dependency{};
    dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    dependency.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(rows);
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    config.blockDim = dim3(rows > sms ? kCrowdedThreads : kThreads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &dependency;
    config.numAttrs = 1;

    const bool has_vector_tile = steps == kProposalSteps &&
                                 reinterpret_cast<uintptr_t>(walk.scores) % alignof(float4) == 0;
    auto kernel = has_vector_tile ? draft_walk_kernel<float4> : draft_walk_kernel<float>;
    if (!ids.is_contiguous() || !scores.is_contiguous()) {
      kernel = steps == kProposalSteps ? draft_walk_kernel<float, true, true> : draft_walk_kernel<float, true>;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, walk));
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("draft_walk(Tensor ids, Tensor scores, Tensor mapping, Tensor(a!) tokens, Tensor(b!) realized) -> ()");
}
TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("draft_walk", &GreedyDraftWalk::apply); }
