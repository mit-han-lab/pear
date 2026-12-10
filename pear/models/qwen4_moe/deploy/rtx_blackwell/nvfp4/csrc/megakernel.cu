// The Qwen4 MoE decode megakernel of RTX Blackwell (sm_120a, sm_121a): the phase modules the generations share,
// this one's MoE block (moe.cuh: vLLM's NVFP4 experts in place through mma_nvf4), then the step kernel's dispatch
// and torch ops.
#include <chrono>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "../../../common/csrc/runtime.cuh"
#include "../../../common/csrc/gemv.cuh"
#include "../../../common/csrc/hc_ple.cuh"
#include "../../../common/csrc/gdn.cuh"
#include "../../../common/csrc/qsa.cuh"
#include "moe.cuh"
#include "../../../common/csrc/head_draft.cuh"
#include "../../../common/csrc/megakernel_body.cuh"
