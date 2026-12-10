#include <cublasLt.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <map>
#include <mutex>
#include <tuple>
#include <vector>

torch::Tensor sg_mm(const torch::Tensor& x, const torch::Tensor& w);  // stream_gemm.cu: x @ w^T in bf16

namespace {

#define LT_CHECK(x)                                                                        \
  do {                                                                                     \
    cublasStatus_t s_ = (x);                                                               \
    TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, "cuBLASLt error ", int(s_), " at line ", __LINE__); \
  } while (0)

// Selects a GEMM from the target or draft table and caches the cuBLASLt descriptors.
class GemmLt {
 public:
  static torch::Tensor target(torch::Tensor x, torch::Tensor w) { return matmul(target_choices, x, w, false); }

  static torch::Tensor draft(torch::Tensor x, torch::Tensor w, bool is_fp32) {
    return matmul(draft_choices, x, w, is_fp32);
  }

  static void set_target(int64_t M, int64_t N, int64_t K, int64_t candidate) {
    TORCH_CHECK(candidate >= kTwoTileCandidate, "lt_set: invalid candidate ", candidate);
    std::lock_guard<std::mutex> lock(mutex);
    target_choices[{M, N, K, false}] = candidate;
  }

  static void set_draft(int64_t M, int64_t N, int64_t K, bool is_fp32, int64_t candidate) {
    TORCH_CHECK(candidate >= 0, "dg_set: expected a cuBLASLt candidate, got ", candidate);
    std::lock_guard<std::mutex> lock(mutex);
    draft_choices[{M, N, K, is_fp32}] = candidate;
  }

 private:
  static constexpr int64_t kWorkspaceLimit = 32ll << 20;  // cuBLASLt heuristic workspace limit in bytes
  static constexpr int kCandidates = 16;  // heuristic candidates kept per shape
  // the stream GEMM as kStreamCandidate: a row's bits are its bits at any row count, and the kernel tiles the
  // activation by w and the device alone
  static constexpr int kTwoTileCandidate = -2;
  static constexpr int kStreamCandidate = -1;  // target table entry for StreamGemm
  static constexpr int64_t kEveryM = 0;  // fallback row for an (N, K) projection at any positive batch width
  static constexpr int kDefaultCandidate = 0;  // first cuBLASLt heuristic on a table miss
  static constexpr int kAlignment = 16;  // operand alignment in bytes
  static constexpr int kRowAlignment = kAlignment / sizeof(at::BFloat16);  // row alignment in bf16 elements

  struct Plan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t la, lb, lc;
    std::vector<cublasLtMatmulHeuristicResult_t> algos;
  };

  using Shape = std::tuple<int64_t, int64_t, int64_t, bool>;  // M, N, K, fp32 output
  using Key = std::tuple<int, int64_t, int64_t, int64_t, int64_t, bool>;  // device, M, N, K, ldx, fp32 output
  using Choices = std::map<Shape, int64_t>;

  static inline std::mutex mutex;
  static inline Choices target_choices;
  static inline Choices draft_choices;
  static inline std::map<Key, Plan> plans;
  static inline std::map<int, cublasLtHandle_t> handles;

  static torch::Tensor matmul(const Choices& choices, const torch::Tensor& x_in, const torch::Tensor& w,
                              bool is_fp32);
  static Plan& plan(int dev, int64_t M, int64_t N, int64_t K, int64_t ldx, bool is_fp32);
  static cublasLtHandle_t handle(int dev);
  static torch::Tensor operand(const torch::Tensor& x, const torch::Tensor& w);
};

torch::Tensor GemmLt::matmul(const Choices& choices, const torch::Tensor& x_in, const torch::Tensor& w,
                             bool is_fp32) {
  const torch::Tensor x = operand(x_in, w);
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  const auto options = x.options().dtype(is_fp32 ? torch::kFloat32 : torch::kBFloat16);
  if (M == 0 || N == 0) return torch::empty({M, N}, options);
  if (K == 0) return torch::zeros({M, N}, options);

  const at::cuda::OptionalCUDAGuard guard(x.device());
  const int dev = x.get_device();
  std::unique_lock<std::mutex> lock(mutex);
  auto entry = choices.find({M, N, K, is_fp32});
  if (entry == choices.end()) entry = choices.find({kEveryM, N, K, is_fp32});
  const int64_t candidate = entry == choices.end() ? kDefaultCandidate : entry->second;
  if (candidate <= kStreamCandidate) {
    lock.unlock();
    return sg_mm(x, w);
  }

  auto out = torch::empty({M, N}, options);
  Plan& p = plan(dev, M, N, K, x.stride(0), is_fp32);
  const auto idx = candidate < static_cast<int64_t>(p.algos.size()) ? candidate : kDefaultCandidate;
  const auto& algo = p.algos[idx];
  // Allocate on the launch stream so independent streams and graph pools own their scratch.
  torch::Tensor workspace;
  if (algo.workspaceSize != 0)
    workspace = torch::empty({static_cast<int64_t>(algo.workspaceSize)}, x.options().dtype(torch::kUInt8));

  const float alpha = 1.f, beta = 0.f;
  LT_CHECK(cublasLtMatmul(handle(dev), p.desc, &alpha, w.data_ptr(), p.la, x.data_ptr(), p.lb, &beta, out.data_ptr(),
                          p.lc, out.data_ptr(), p.lc, &algo.algo, workspace.defined() ? workspace.data_ptr() : nullptr,
                          algo.workspaceSize,
                          at::cuda::getCurrentCUDAStream()));

  return out;
}

// column-major view: out^T [N, M] = (w [N, K] row-major = K x N col-major, transposed) * (x^T: K x M, ld = ldx)
GemmLt::Plan& GemmLt::plan(int dev, int64_t M, int64_t N, int64_t K, int64_t ldx, bool is_fp32) {
  Key key{dev, M, N, K, ldx, is_fp32};
  auto it = plans.find(key);
  if (it != plans.end()) return it->second;
  Plan p;
  LT_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.la, CUDA_R_16BF, K, N, K));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_16BF, K, M, ldx));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.lc, is_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N));
  cublasLtMatmulPreference_t pref;
  LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  int64_t ws = kWorkspaceLimit;
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  p.algos.resize(kCandidates);
  int found = 0;
  LT_CHECK(cublasLtMatmulAlgoGetHeuristic(handle(dev), p.desc, p.la, p.lb, p.lc, p.lc, pref, kCandidates,
                                          p.algos.data(), &found));
  cublasLtMatmulPreferenceDestroy(pref);
  p.algos.resize(found);
  TORCH_CHECK(found > 0, "cuBLASLt: no algorithm for ", M, "x", N, "x", K);
  return plans.emplace(key, std::move(p)).first->second;
}

cublasLtHandle_t GemmLt::handle(int dev) {
  auto it = handles.find(dev);
  if (it != handles.end()) return it->second;
  cublasLtHandle_t h;
  LT_CHECK(cublasLtCreate(&h));
  handles[dev] = h;
  return h;
}

// x as cuBLASLt takes it: unit column stride, 16-byte aligned rows (a copy otherwise)
torch::Tensor GemmLt::operand(const torch::Tensor& x, const torch::Tensor& w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.device() == w.device(), "gemm_lt: CUDA operands on the same device");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "gemm_lt: x [M, K], w [N, K]");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16, "gemm_lt: bf16");
  TORCH_CHECK(w.is_contiguous() && w.size(1) % kRowAlignment == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % kAlignment == 0,
              "gemm_lt: w row-major, aligned");
  if (x.stride(1) != 1 || x.stride(0) % kRowAlignment != 0 || x.stride(0) < x.size(1) ||
      reinterpret_cast<uintptr_t>(x.data_ptr()) % kAlignment != 0)
    return x.clone(at::MemoryFormat::Contiguous);
  return x;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("lt_mm(Tensor x, Tensor w) -> Tensor");
  m.def("lt_set(int M, int N, int K, int idx) -> ()", &GemmLt::set_target);
  m.def("dg_mm(Tensor x, Tensor w, bool is_fp32) -> Tensor");
  m.def("dg_set(int M, int N, int K, bool is_fp32, int idx) -> ()", &GemmLt::set_draft);
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("lt_mm", &GemmLt::target);
  m.impl("dg_mm", &GemmLt::draft);
}
