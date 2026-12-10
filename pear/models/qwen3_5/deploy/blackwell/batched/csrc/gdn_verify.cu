// The Gated DeltaNet core of verify steps under replaySSM: a request keeps one state slot (the state at the start of its
// last verify block) and a record of that block; a step replays the block's committed tokens from the slot, gives its
// own block's outputs and writes the state once, one CTA per row and value head on effective vectors (3xTF32 MMAs).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "static_fp8.cuh"
#include "sync.cuh"

namespace {

constexpr int kDim = 128;                   // the key and the value head dimension
constexpr int kTaps = 3;                    // the conv window: the width-4 kernel's earlier inputs
constexpr int kThreads = 256;               // a CTA: eight warps of 16 state rows; the conv's q / k and v channels
constexpr int kWarps = kThreads / 32;
constexpr int kColChunks = kDim / 16;       // a thread's 16-column chunks of a state row
constexpr int kStateChunks = 2 * kColChunks;  // a thread's float4 of the state: two rows of kColChunks
constexpr int kVecStride = kDim + 16;       // smem row stride of the products' vectors (conflict-free fragment loads)
constexpr int kValStride = kDim + 4;        // smem row stride of the per-row corrections (conflict-free fragment loads)
constexpr int kGramSplit = 2;               // threads per product of the step's vectors
constexpr int kRowInts = 4;                 // a batch row: first token, tokens (0: not a verify row), request, position
constexpr int kSlotInts = 4;                // a row's slots in a group: source, destination, boundary block (-1: none)
constexpr int kFlushWaves = 2;              // layer/head tiles per SM in the persistent boundary grid
constexpr int kGroupLanes = 32;             // lanes resolving one request's cache groups
constexpr int kMetaThreads = 128;           // threads of the per-step bookkeeping kernels
constexpr float kL2Eps = 1e-6f;             // FLA's l2norm epsilon of q and k, under the square root
constexpr float kSoftplusThreshold = 20.f;  // softplus is the identity above it, as torch's
constexpr uint32_t kTf32Half = 0x1000u;     // half an ulp of tf32 (bit 12)
constexpr uint32_t kTf32Mask = 0xffffe000u; // the bits of a tf32 value
constexpr uint32_t kFullMask = 0xffffffffu;

// The sizes of a step whose verify blocks have at most MT tokens
template <int MT>
struct Sizes {
  static constexpr int L = 2 * MT;          // replayed and current tokens of a step
  static constexpr int N = L + MT;          // a state row's products: effective keys, then effective queries
  static constexpr int NT = (N + 7) / 8;    // n-tiles of the products' MMAs
  static constexpr int GRAM = (L + MT) * L + MT;  // the step's vector products: keys' and queries' with the keys, q.q
  // the unroll of the loops over the vectors' and the values' rows: full at MT <= 4, rolled at MT = 8 (code size)
  static constexpr int UNROLL_VEC = MT <= 4 ? NT * 8 : 1, UNROLL_VAL = MT <= 4 ? N : 1;
};

struct Layer {                       // one Gated DeltaNet layer: its caches, its record, its weights
  float* state;                      // fp32 [slots][HV][V][K]
  __nv_bfloat16* conv;               // bf16 conv window cache
  uint8_t* record;                   // [requests][2][record bytes]
  const __nv_bfloat16* conv_w;       // bf16 [C][4]
  const float* a_log;                // fp32 [HV]
  const void* dt_bias;               // [HV], fp32 or bf16
  const void* norm_w;                // [V], fp32 or bf16
  long long state_slot;              // the state cache's slot stride (floats)
  long long conv_slot, conv_ch, conv_tap;  // the conv cache's strides (elements)
  long long record_req, record_copy;       // the record's request and copy strides (bytes)
  int group;                         // the layer's mamba KV cache group: its slots in the step's table
  int dt_bias_f32, norm_w_f32;
  int pad;
};

struct Step {                        // a step's batch
  const __nv_bfloat16* qkvz;         // [tokens][C + HV V]: q, k, v (the conv inputs), z
  const __nv_bfloat16* ba;           // [tokens][2 HV]: b, a
  void* out;                         // [tokens][HV][V]: BF16 or static E4M3 gated output
  const float* output_scale;         // per-tensor divisor for the output projection
  const int* rows;                   // [rows][kRowInts]
  const int* slots;                  // [groups][max rows][kSlotInts]
  const int* replay;                 // [requests] the committed tokens of each request's last verify block
  const int* parity;                 // [requests] the record copy that holds that block
  long long qkvz_row, ba_row;        // row strides (elements)
  long long record_ba;               // the record's b / a offset (bytes): after its (kTaps + max T) x C inputs
  int max_rows, H, HV, R, block_size;  // R: value heads per key head
  float scale, norm_eps;
  int gate_sigmoid, is_flush;

  template <bool fp8>
  __device__ void store(long long index, float value, float gain) const {
    const auto rounded = __float2bfloat16_rn(value);
    if constexpr (fp8) {
      float scaled;
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(scaled) : "f"(__bfloat162float(rounded)), "f"(gain));
      static_cast<__nv_fp8_storage_t*>(out)[index] = __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
    } else {
      static_cast<__nv_bfloat16*>(out)[index] = rounded;
    }
  }
};

__device__ __forceinline__ float bf(const __nv_bfloat16* p, long long i) { return __bfloat162float(p[i]); }

// the low and the high bf16 of a 32-bit word as floats
__device__ __forceinline__ float bf_lo(uint32_t bits) { return __uint_as_float(bits << 16); }

__device__ __forceinline__ float bf_hi(uint32_t bits) { return __uint_as_float(bits & 0xffff0000u); }

__device__ __forceinline__ float param(const void* p, int i, int is_f32) {
  return is_f32 ? reinterpret_cast<const float*>(p)[i]
                : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ float softplus(float x) {
  return x > kSoftplusThreshold ? x : fmaxf(x, 0.f) + log1pf(__expf(-fabsf(x)));
}

// x = hi + lo: hi rounded to tf32 (integer operations: cvt.rna.tf32 is emulated on sm_103), lo exact in fp32 (the MMA
// reads its top bits: |error| <= 2^-22 |x|)
__device__ __forceinline__ void split_tf32(float x, uint32_t& hi, uint32_t& lo) {
  hi = (__float_as_uint(x) + kTf32Half) & kTf32Mask;
  lo = __float_as_uint(x - __uint_as_float(hi));
}

// d += a b, m16n8k8, tf32 operands, fp32 accumulators
__device__ __forceinline__ void mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fma4(float4& acc, float w, const float4& x) {
  acc.x = fmaf(w, x.x, acc.x);
  acc.y = fmaf(w, x.y, acc.y);
  acc.z = fmaf(w, x.z, acc.z);
  acc.w = fmaf(w, x.w, acc.w);
}

__device__ __forceinline__ float4 scale4(const float4& a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// f(integral_constant<K>) for the runtime count k in 0..M (one instance per count)
template <int M, int K = 0, typename F>
__device__ __forceinline__ void dispatch_count(int k, F&& f) {
  if constexpr (K <= M) {
    if (k == K) {
      f(std::integral_constant<int, K>{});
      return;
    }
    dispatch_count<M, K + 1>(k, f);
  }
}

// A row's step: tokens replayed (c), current (T), the record copy it reads
struct RowStep {
  int tok0, block_tokens, req, pos, c, T, L, copy;
};

__device__ __forceinline__ RowStep row_step(const Step& sp, int row) {
  const int* ri = sp.rows + (long long)row * kRowInts;
  RowStep r;
  r.tok0 = ri[0], r.block_tokens = ri[1], r.req = ri[2], r.pos = ri[3];
  r.c = sp.is_flush ? r.block_tokens : sp.replay[r.req];
  r.T = sp.is_flush ? 0 : r.block_tokens;
  r.copy = sp.is_flush ? 1 - sp.parity[r.req] : sp.parity[r.req];
  r.L = r.c + r.T;
  return r;
}

// Reevaluate a nonfinite dot through its causal prefix, preserving the order of the four-column fragments.
template <int L>
__device__ __forceinline__ float causal_product(const float* weights, const float (&values)[L], int last) {
  float total = 0.f;
#pragma unroll
  for (int base = 0; base < L; base += 4) {
    const float4 w = *reinterpret_cast<const float4*>(weights + base);
    total = fmaf(w.x, values[base], fmaf(w.y, values[base + 1],
                 fmaf(w.z, values[base + 2], fmaf(w.w, values[base + 3], total))));
  }
  if (isfinite(total)) return total;

  float sum = 0.f;
#pragma unroll
  for (int base = 0; base < L; base += 4) {
    const float4 w = *reinterpret_cast<const float4*>(weights + base);
    if (base + 3 <= last) sum = fmaf(w.w, values[base + 3], sum);
    if (base + 2 <= last) sum = fmaf(w.z, values[base + 2], sum);
    if (base + 1 <= last) sum = fmaf(w.y, values[base + 1], sum);
    if (base <= last) sum = fmaf(w.x, values[base], sum);
  }
  return sum;
}

// The shared memory of one row's value head
template <int MT>
struct alignas(16) CoreSmem {
  static constexpr int REGISTER_CHUNKS = kColChunks / 2;  // tail of the second state row read into registers
  static constexpr int SHARED_CHUNKS = kStateChunks - REGISTER_CHUNKS;
  float4 state[SHARED_CHUNKS][kThreads];
  float k[Sizes<MT>::L][kDim];               // the keys' conv outputs
  float q[MT][kDim];                         // the queries' conv outputs; then the outputs
  float v[Sizes<MT>::L + MT][kValStride];    // the values' conv outputs; then the corrections' and outputs' parts
  float vec_hi[Sizes<MT>::NT * 8][kVecStride];  // the products' vectors (effective keys, queries, zero rows), tf32 hi
  float vec_lo[Sizes<MT>::NT * 8][kVecStride];  // and lo
  float gram[Sizes<MT>::GRAM];               // key j's products with keys i <= j, query t's with keys i <= c + t, q.q
  float m[Sizes<MT>::L][Sizes<MT>::L];       // the keys' interactions in the delta rule (strictly lower)
  float nq[MT][Sizes<MT>::L];                // the queries' weights of the keys' corrections
  alignas(16) float ck[Sizes<MT>::N][Sizes<MT>::L];  // each vector's coefficients of the keys' conv outputs
  alignas(16) float cv[Sizes<MT>::N][Sizes<MT>::L];  // each vector's coefficients of the values (the rows' own parts)
  float cqn[Sizes<MT>::N];                   // each vector's coefficient of its query's conv outputs (0: none)
  float wc[Sizes<MT>::L], wb[Sizes<MT>::L];  // the written and the boundary state's weights of each key's correction
  float g[Sizes<MT>::L], beta[Sizes<MT>::L]; // the log decays' prefix sums, the betas
  float rk[Sizes<MT>::L], rq[MT];            // the keys' inverse norms, the queries' scaled inverse norms
  float decay_c, decay_b;                    // the written and the boundary state's decays of the slot's state
  alignas(16) float red[MT][kWarps];         // the outputs' squared sums per warp
};

// ---- one row's value head: the replay of its c committed tokens, its block's T outputs (none in a flush), the state
// written once (and a boundary candidate's), this block's record
template <int MT, bool fp8 = false>
__device__ __forceinline__ void core_item(const Layer& ly, const Step& sp, int row, int hv, int ih,
                                          CoreSmem<MT>& sm) {
  using S = Sizes<MT>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g8 = lane >> 2, tig = lane & 3;
  const RowStep r = row_step(sp, row);
  const int H = sp.H, HV = sp.HV;
  const int C = 2 * H * kDim + HV * kDim;
  const int c = r.c, T = r.T, L = r.L;
  const int* sl = sp.slots + ((long long)ly.group * sp.max_rows + row) * kSlotInts;
  const int dst = sl[1];
  const int src = sp.is_flush ? dst : sl[0];
  const int bnd_slot = sp.is_flush ? -1 : sl[2];
  // the boundary inside this block (not at its end) whose state is written: its token among the L
  const int bnd_j = bnd_slot >= 0 ? c + (r.pos / sp.block_size + 1) * sp.block_size - r.pos - 1 : -1;
  const int nk = max(c, bnd_j + 1);  // the effective keys: the tokens whose corrections a written state needs
  const int N = nk + T;
  const int nts = (N + 7) / 8;

  // Stage the head's leading state chunks asynchronously: rows 16 warp + g8 (+ 8), columns
  // 16 i + 4 tig .. + 3 (the MMA's A fragments of the k-steps 2 i, 2 i + 1: the products are invariant to that
  // permutation of the columns, which the vectors' fragments follow)
  const long long rows_off = ((long long)hv * kDim + 16 * warp + g8) * kDim + 4 * tig;
  {
    const float* base = ly.state + (long long)src * ly.state_slot + rows_off;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int i = 0; i < kColChunks; i++) {
        const int chunk = kColChunks * h + i;
        if (chunk < CoreSmem<MT>::SHARED_CHUNKS)
          cp_async16(&sm.state[chunk][tid], base + 8 * h * kDim + 16 * i);
      }
    cp_async_commit();
  }
  // Threads below kDim take q and k channels, the others take v channels. The window, replayed inputs and weights
  // load during the projection GEMM. Current inputs load after the programmatic dependency wait.
  const __nv_bfloat16* win = ly.conv + (long long)src * ly.conv_slot;
  const uint8_t* rec_in = ly.record + (long long)r.req * ly.record_req + (long long)r.copy * ly.record_copy;
  uint8_t* rec_out = ly.record + (long long)r.req * ly.record_req + (long long)(1 - r.copy) * ly.record_copy;
  const __nv_bfloat16* rin = reinterpret_cast<const __nv_bfloat16*>(rec_in);
  __nv_bfloat16* rout = reinterpret_cast<__nv_bfloat16*>(rec_out);
  const bool is_qk = tid < kDim;
  const int ct = tid % kDim;
  const int ch = is_qk ? (H + ih) * kDim + ct : 2 * H * kDim + hv * kDim + ct;  // k, or v
  const int ch_q = ih * kDim + ct;
  const bool has_record = !sp.is_flush && (!is_qk || hv == ih * sp.R);  // the key head's q / k by its first value head
  __nv_bfloat16 x[kTaps + S::L], xq[kTaps + MT];
  if (c > 0) {
#pragma unroll
    for (int e = 0; e < kTaps; e++) {
      x[e] = rin[(long long)e * C + ch];
      xq[e] = is_qk ? rin[(long long)(c + e) * C + ch_q] : __float2bfloat16(0.f);
    }
  } else {
#pragma unroll
    for (int e = 0; e < kTaps; e++) {
      x[e] = win[ch * ly.conv_ch + e * ly.conv_tap];
      xq[e] = is_qk ? win[ch_q * ly.conv_ch + e * ly.conv_tap] : __float2bfloat16(0.f);
    }
  }
#pragma unroll
  for (int e = kTaps; e < kTaps + S::L; e++) x[e] = e < kTaps + c ? rin[(long long)e * C + ch] : __float2bfloat16(0.f);
  const uint2 wbits = *reinterpret_cast<const uint2*>(ly.conv_w + 4 * ch);
  const uint2 wqbits = is_qk ? *reinterpret_cast<const uint2*>(ly.conv_w + 4 * ch_q) : make_uint2(0, 0);
  // the gate inputs of the replayed tokens (the last warp's lanes j < c), from the record
  __nv_bfloat16 gate_b = __float2bfloat16(0.f), gate_a = __float2bfloat16(0.f);
  if (warp == kWarps - 1 && lane < c) {
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(rec_in + sp.record_ba) + lane * 2 * HV;
    gate_b = p[hv], gate_a = p[HV + hv];
  }

  // a programmatic dependent (the verify core) waits for the projections' GEMM here, its state already loading (a
  // plain launch returns at once)
  pdl_wait();

  // the gate inputs of the outputs this thread normalizes (row tid % kDim of tokens tid / kDim + k kThreads / kDim)
  constexpr int kNormPasses = (MT * kDim + kThreads - 1) / kThreads;
  float z[kNormPasses];
#pragma unroll
  for (int k = 0; k < kNormPasses; k++) {
    const int p = tid + k * kThreads, t = p / kDim;
    z[k] = t < T ? bf(sp.qkvz, (long long)(r.tok0 + t) * sp.qkvz_row + C + hv * kDim + p % kDim) : 0.f;
  }
  // the current inputs: entry e >= kTaps + c is the step's row e - kTaps - c
  const __nv_bfloat16* cur = sp.qkvz + (long long)(r.tok0 - kTaps - c) * sp.qkvz_row;
#pragma unroll
  for (int e = kTaps; e < kTaps + S::L; e++)
    if (e >= kTaps + c && e < kTaps + L) x[e] = cur[(long long)e * sp.qkvz_row + ch];
  if (is_qk) {
#pragma unroll
    for (int e = kTaps; e < kTaps + MT; e++)
      xq[e] = e < kTaps + T ? cur[(long long)(c + e) * sp.qkvz_row + ch_q] : __float2bfloat16(0.f);
  }
  if (warp == kWarps - 1 && lane >= c && lane < L) {
    const __nv_bfloat16* p = sp.ba + (long long)(r.tok0 + lane - c) * sp.ba_row;
    gate_b = p[hv], gate_a = p[HV + hv];
  }

  {
    auto conv = [](const float (&w)[4], __nv_bfloat16 x0, __nv_bfloat16 x1, __nv_bfloat16 x2, __nv_bfloat16 x3) {
      float acc = w[0] * __bfloat162float(x0);
      acc = fmaf(w[1], __bfloat162float(x1), acc);
      acc = fmaf(w[2], __bfloat162float(x2), acc);
      acc = fmaf(w[3], __bfloat162float(x3), acc);
      return acc * sigmoid(acc);
    };
    const float w[4] = {bf_lo(wbits.x), bf_hi(wbits.x), bf_lo(wbits.y), bf_hi(wbits.y)};
    const float wq[4] = {bf_lo(wqbits.x), bf_hi(wqbits.x), bf_lo(wqbits.y), bf_hi(wqbits.y)};
    float* dst_kv = is_qk ? &sm.k[0][ct] : &sm.v[0][ct];
    const int stride_kv = is_qk ? kDim : kValStride;
#pragma unroll
    for (int j = 0; j < S::L; j++) dst_kv[j * stride_kv] = j < L ? conv(w, x[j], x[j + 1], x[j + 2], x[j + 3]) : 0.f;
    // A flush has no current query.
    if (is_qk) {
#pragma unroll
      for (int t = 0; t < MT; t++) sm.q[t][ct] = t < T ? conv(wq, xq[t], xq[t + 1], xq[t + 2], xq[t + 3]) : 0.f;
    }
    // this block's record: the inputs from the window after the replayed tokens on
    if (has_record) {
      __nv_bfloat16* rout_c = rout - (long long)c * C;  // input e's entry e - c
#pragma unroll
      for (int e = 0; e < kTaps + S::L; e++)
        if (e >= c && e < c + kTaps + T) rout_c[(long long)e * C + ch] = x[e];
      if (is_qk) {
#pragma unroll
        for (int e = 0; e < kTaps + MT; e++)
          if (e < kTaps + T) rout[(long long)e * C + ch_q] = xq[e];
      }
    }
  }
  // the gates of the L tokens (the last warp's lanes): log decays' prefix sums, betas; this block's b / a into its
  // record
  if (warp == kWarps - 1) {
    const int j = lane;
    float gj = 0.f;
    if (j < L) {
      const __nv_bfloat16 b = gate_b, a = gate_a;
      gj = -__expf(ly.a_log[hv]) * softplus(__bfloat162float(a) + param(ly.dt_bias, hv, ly.dt_bias_f32));
      sm.beta[j] = sigmoid(__bfloat162float(b));
      if (!sp.is_flush && j >= c) {
        __nv_bfloat16* rout_ba = reinterpret_cast<__nv_bfloat16*>(rec_out + sp.record_ba) + (j - c) * 2 * HV;
        rout_ba[hv] = b;
        rout_ba[HV + hv] = a;
      }
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float up = __shfl_up_sync(kFullMask, gj, o);
      if (lane >= o) gj += up;
    }
    if (j < L) sm.g[j] = gj;
  }
  __syncthreads();

  // ---- the step's vector products (kGramSplit threads each): key a with keys b <= a, query t with keys b <= c + t,
  // each query with itself
  for (int base = 0; base < kGramSplit * S::GRAM; base += kThreads) {
    const int p = base + tid, e = p / kGramSplit, part = p % kGramSplit;
    int a = 0, b = 0;
    bool is_needed = false;
    if (e < S::GRAM - MT) {
      a = e / S::L, b = e % S::L;
      is_needed = a < S::L ? a < L && b <= a : a - S::L < T && b <= c + a - S::L;
    } else if (e < S::GRAM) {
      a = S::L + e - (S::GRAM - MT), b = -1;
      is_needed = a - S::L < T;
    }
    float acc = 0.f;
    if (is_needed) {
      const float* x = a < S::L ? sm.k[a] : sm.q[a - S::L];
      const float* y = b >= 0 ? sm.k[b] : x;
      constexpr int kSpan = kDim / kGramSplit / 4;  // a part's float4
#pragma unroll 8
      for (int s = 0; s < kSpan; s++) {
        const int col = kDim / kGramSplit * part + 4 * ((s + p) % kSpan);
        const float4 xv = *reinterpret_cast<const float4*>(x + col);
        const float4 yv = *reinterpret_cast<const float4*>(y + col);
        acc = fmaf(xv.x, yv.x, acc);
        acc = fmaf(xv.y, yv.y, acc);
        acc = fmaf(xv.z, yv.z, acc);
        acc = fmaf(xv.w, yv.w, acc);
      }
    }
#pragma unroll
    for (int o = 1; o < kGramSplit; o <<= 1) acc += __shfl_xor_sync(kFullMask, acc, o);
    if (is_needed && part == 0) sm.gram[e] = acc;
  }
  __syncthreads();

  // ---- the head's coefficients (the first warp): the norms, the keys' interactions M (j > i) and the queries'
  // weights; A = (I + M)^-1 diag(beta) column by column (lane l: column l); the effective vectors' coefficients
  if (warp == 0) {
    auto gram_kk = [&](int j, int i) { return sm.gram[j * S::L + i]; };
    auto gram_qk = [&](int t, int i) { return sm.gram[(S::L + t) * S::L + i]; };
    if (lane < L) sm.rk[lane] = rsqrtf(gram_kk(lane, lane) + kL2Eps);
    if (lane < T) sm.rq[lane] = sp.scale * rsqrtf(sm.gram[S::GRAM - MT + lane] + kL2Eps);
    __syncwarp();
    for (int p = lane; p < S::L * S::L; p += 32) {
      const int j = p / S::L, i = p % S::L;
      if (i < j && j < L)
        sm.m[j][i] = sm.beta[j] * __expf(sm.g[j] - sm.g[i]) * sm.rk[j] * sm.rk[i] * gram_kk(j, i);
    }
    for (int p = lane; p < MT * S::L; p += 32) {
      const int t = p / S::L, i = p % S::L;
      if (t < T) sm.nq[t][i] = i <= c + t ? __expf(sm.g[c + t] - sm.g[i]) * sm.rq[t] * sm.rk[i] * gram_qk(t, i) : 0.f;
    }
    __syncwarp();

    const int l = lane;
    // M's strictly lower part in registers (its loads issued together), then the forward substitution
    float mr[S::L][S::L];
#pragma unroll
    for (int j = 1; j < S::L; j++)
#pragma unroll
      for (int i = 0; i < j; i++) mr[j][i] = j < L ? sm.m[j][i] : 0.f;
    float col[S::L], acc[S::L];
#pragma unroll
    for (int j = 0; j < S::L; j++) acc[j] = j == l ? sm.beta[l] : 0.f;
#pragma unroll
    for (int i = 0; i < S::L; i++) {
      col[i] = i < L ? acc[i] : 0.f;
#pragma unroll
      for (int j = i + 1; j < S::L; j++) acc[j] = fmaf(-mr[j][i], col[i], acc[j]);
    }
    if (l < S::L) {
      // key l's decay from the slot's state, with its norm; the columns past the step's tokens and the rows past its
      // vectors zero (the vectors' and the own parts' loops run over all of them)
      const float ek = l < L ? __expf(sm.g[l]) * sm.rk[l] : 0.f;
#pragma unroll
      for (int n = 0; n < S::L; n++) {
        if (n < nk) {
          sm.ck[n][l] = col[n] * ek;
          sm.cv[n][l] = l < L ? col[n] : 0.f;
        }
      }
#pragma unroll
      for (int t = 0; t < MT; t++) {
        if (t < T) {
          float na = 0.f;
#pragma unroll
          for (int i = 0; i < S::L; i++)
            if (i <= c + t) na = fmaf(sm.nq[t][i], col[i], na);
          sm.ck[nk + t][l] = -na * ek;
          sm.cv[nk + t][l] = l < L ? na : 0.f;
        }
      }
#pragma unroll
      for (int n = 0; n < S::N; n++)
        if (n >= N) sm.ck[n][l] = sm.cv[n][l] = 0.f;
      if (l < c) sm.wc[l] = __expf(sm.g[c - 1] - sm.g[l]) * sm.rk[l];
      if (l <= bnd_j) sm.wb[l] = __expf(sm.g[bnd_j] - sm.g[l]) * sm.rk[l];
    }
    if (l < S::N) {
      // vector l's query term: e^{G_{c+t}} rq_t q_t for the effective query t = l - nk, none for the others
      const int t = l - nk;
      sm.cqn[l] = t >= 0 && t < T ? __expf(sm.g[c + t]) * sm.rq[t] : 0.f;
    }
    if (l == 0) {
      sm.decay_c = c > 0 ? __expf(sm.g[c - 1]) : 1.f;
      sm.decay_b = bnd_j >= 0 ? __expf(sm.g[bnd_j]) : 0.f;
    }
  }
  __syncthreads();

  // ---- the effective vectors split to tf32 (threads < kDim: one column each) and the rows' own parts of the
  // corrections and the outputs (the others: one value channel each, in place): every row, zero coefficients past the
  // step's (no branch between the loads)
  if (is_qk) {
    float kv[S::L];
#pragma unroll
    for (int j = 0; j < S::L; j++) kv[j] = sm.k[j][ct];
    // the n-tiles' rows of the products' vectors (zero coefficients past the step's): one instance per n-tile count
    auto build = [&](auto tiles) {
      constexpr int ROWS = 8 * decltype(tiles)::value;
#pragma unroll S::UNROLL_VEC
      for (int n = 0; n < ROWS; n++) {
        float acc = 0.f;
        if (n < N) {
          const int last = n < nk ? n : c + n - nk;
          acc = causal_product(sm.ck[n], kv, last);
          if (n >= nk) acc = fmaf(sm.cqn[n], sm.q[n - nk][ct], acc);
        }
        uint32_t hi, lo;
        split_tf32(acc, hi, lo);
        sm.vec_hi[n][ct] = __uint_as_float(hi);
        sm.vec_lo[n][ct] = __uint_as_float(lo);
      }
    };
    if (nts == 1) {
      build(std::integral_constant<int, 1>{});
    } else if (S::NT > 2 && nts == 2) {
      build(std::integral_constant<int, 2>{});
    } else {
      build(std::integral_constant<int, S::NT>{});
    }
  } else {
    float vv[S::L];
#pragma unroll
    for (int j = 0; j < S::L; j++) vv[j] = j < L ? sm.v[j][ct] : 0.f;
    // the rows' own parts of the step's vectors: one instance per n-tile count
    auto own = [&](auto tiles) {
      constexpr int ROWS = 8 * decltype(tiles)::value < S::N ? 8 * decltype(tiles)::value : S::N;
#pragma unroll S::UNROLL_VAL
      for (int n = 0; n < ROWS; n++) {
        if (n < N) {
          const int last = n < nk ? n : c + n - nk;
          sm.v[n < nk ? n : S::L + n - nk][ct] = causal_product(sm.cv[n], vv, last);
        }
      }
    };
    if (nts == 1) {
      own(std::integral_constant<int, 1>{});
    } else if (S::NT > 2 && nts == 2) {
      own(std::integral_constant<int, 2>{});
    } else {
      own(std::integral_constant<int, S::NT>{});
    }
  }
  __syncthreads();

  // ---- the rows' products with the vectors: 3xTF32 MMAs (hi hi + hi lo + lo hi), the state's chunks from shared
  // memory
  constexpr int local_chunks = CoreSmem<MT>::REGISTER_CHUNKS;
  constexpr int shared_chunks = CoreSmem<MT>::SHARED_CHUNKS;
  const float* local_base = ly.state + (long long)src * ly.state_slot + rows_off + 8 * kDim +
                            16 * (kColChunks - local_chunks);
  float4 tail[local_chunks];
#pragma unroll
  for (int i = 0; i < local_chunks; ++i) tail[i] = __ldg(reinterpret_cast<const float4*>(local_base + 16 * i));
  auto state_chunk = [&](int index) {
    return index < shared_chunks ? sm.state[index][tid] : tail[index - shared_chunks];
  };
  cp_async_wait_all();
  // (one n-tile at a time, the even and the odd k-steps in chains of their own)
  float pv[S::NT][4];
#pragma unroll
  for (int nt = 0; nt < S::NT; nt++) {
    float acc[2][4] = {};
    if (nt < nts) {
#pragma unroll
      for (int i = 0; i < kColChunks; i++) {
        uint32_t ah[8], al[8];
        const float4 s0 = state_chunk(i), s1 = state_chunk(kColChunks + i);
        split_tf32(s0.x, ah[0], al[0]);
        split_tf32(s1.x, ah[1], al[1]);
        split_tf32(s0.y, ah[2], al[2]);
        split_tf32(s1.y, ah[3], al[3]);
        split_tf32(s0.z, ah[4], al[4]);
        split_tf32(s1.z, ah[5], al[5]);
        split_tf32(s0.w, ah[6], al[6]);
        split_tf32(s1.w, ah[7], al[7]);
        const float4 bhv = *reinterpret_cast<const float4*>(&sm.vec_hi[8 * nt + g8][16 * i + 4 * tig]);
        const float4 blv = *reinterpret_cast<const float4*>(&sm.vec_lo[8 * nt + g8][16 * i + 4 * tig]);
        const uint32_t bh[4] = {__float_as_uint(bhv.x), __float_as_uint(bhv.y), __float_as_uint(bhv.z),
                                __float_as_uint(bhv.w)};
        const uint32_t bl[4] = {__float_as_uint(blv.x), __float_as_uint(blv.y), __float_as_uint(blv.z),
                                __float_as_uint(blv.w)};
        mma_tf32(acc[0], al[0], al[1], al[2], al[3], bh[0], bh[1]);
        mma_tf32(acc[1], al[4], al[5], al[6], al[7], bh[2], bh[3]);
        mma_tf32(acc[0], ah[0], ah[1], ah[2], ah[3], bl[0], bl[1]);
        mma_tf32(acc[1], ah[4], ah[5], ah[6], ah[7], bl[2], bl[3]);
        mma_tf32(acc[0], ah[0], ah[1], ah[2], ah[3], bh[0], bh[1]);
        mma_tf32(acc[1], ah[4], ah[5], ah[6], ah[7], bh[2], bh[3]);
      }
    }
    // D: rows 16 warp + g8 (+ 8 for e >= 2), vectors 8 nt + 2 tig (+ 1 for odd e); the corrections u (n < nk) and the
    // outputs (nk <= n < N) from the rows' own parts
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int n = 8 * nt + 2 * tig + (e & 1), rr = 16 * warp + g8 + 8 * (e >> 1);
      const float a = acc[0][e] + acc[1][e];
      pv[nt][e] = n < nk ? sm.v[n][rr] - a : n < N ? sm.v[S::L + n - nk][rr] + a : 0.f;
    }
  }

  // ---- the corrections of the thread's two rows (from the lanes of its quad that hold them)
  float u[2][S::L];
#pragma unroll
  for (int i = 0; i < S::L; i++) {
    const int src_lane = (lane & ~3) | ((i & 7) >> 1);
    u[0][i] = __shfl_sync(kFullMask, pv[i >> 3][i & 1], src_lane);
    u[1][i] = __shfl_sync(kFullMask, pv[i >> 3][2 + (i & 1)], src_lane);
  }

  // ---- the boundary block's state, then the state at the start of this block, each written once
  if (bnd_j >= 0) {
    float wu[2][S::L];
#pragma unroll
    for (int i = 0; i < S::L; i++) {
      const float w = i <= bnd_j ? sm.wb[i] : 0.f;
      wu[0][i] = u[0][i] * w, wu[1][i] = u[1][i] * w;
    }
    const float eb = sm.decay_b;
    float* bdst = ly.state + (long long)bnd_slot * ly.state_slot + rows_off;
#pragma unroll
    for (int i = 0; i < kColChunks; i++) {
      float4 sb[2] = {scale4(state_chunk(i), eb), scale4(state_chunk(kColChunks + i), eb)};
#pragma unroll
      for (int j = 0; j < S::L; j++) {
        if (j > bnd_j) break;
        const float4 kv = *reinterpret_cast<const float4*>(&sm.k[j][16 * i + 4 * tig]);
        fma4(sb[0], wu[0][j], kv);
        fma4(sb[1], wu[1][j], kv);
      }
      __stcs(reinterpret_cast<float4*>(bdst + 16 * i), sb[0]);
      __stcs(reinterpret_cast<float4*>(bdst + 8 * kDim + 16 * i), sb[1]);
    }
  }
  if (c > 0 || src != dst) {
    // the running state, one instance per replay count (the corrections' loop without padding or branches)
    const float ec = sm.decay_c;
    float* sdst = ly.state + (long long)dst * ly.state_slot + rows_off;
    auto write_running = [&](auto count) {
      constexpr int K = decltype(count)::value;
      float wu[2][K > 0 ? K : 1];
#pragma unroll
      for (int i = 0; i < K; i++) wu[0][i] = u[0][i] * sm.wc[i], wu[1][i] = u[1][i] * sm.wc[i];
#pragma unroll
      for (int i = 0; i < kColChunks; i++) {
        float4 sc[2] = {scale4(state_chunk(i), ec), scale4(state_chunk(kColChunks + i), ec)};
#pragma unroll
        for (int j = 0; j < K; j++) {
          const float4 kv = *reinterpret_cast<const float4*>(&sm.k[j][16 * i + 4 * tig]);
          fma4(sc[0], wu[0][j], kv);
          fma4(sc[1], wu[1][j], kv);
        }
        __stcs(reinterpret_cast<float4*>(sdst + 16 * i), sc[0]);
        __stcs(reinterpret_cast<float4*>(sdst + 8 * kDim + 16 * i), sc[1]);
      }
    };
    dispatch_count<MT>(c, write_running);
  }
  if (T == 0) return;
  pdl_launch_next();

  // ---- the gated RMSNorm of each output token over the head's rows: the outputs to shared memory (over the queries)
  // with each warp's squared sums, then each token's row
#pragma unroll
  for (int nt = 0; nt < S::NT; nt++) {
#pragma unroll
    for (int odd = 0; odd < 2; odd++) {
      const int n = 8 * nt + 2 * tig + odd;
      float s = pv[nt][odd] * pv[nt][odd] + pv[nt][2 + odd] * pv[nt][2 + odd];
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) s += __shfl_xor_sync(kFullMask, s, o);
      if (n >= nk && n < N) {
        sm.q[n - nk][16 * warp + g8] = pv[nt][odd];
        sm.q[n - nk][16 * warp + g8 + 8] = pv[nt][2 + odd];
        if (g8 == 0) sm.red[n - nk][warp] = s;
      }
    }
  }
  __syncthreads();
  const float gain = fp8 ? StaticFp8Vector<2>::gain(__ldg(sp.output_scale)) : 1.f;
  const float nw = param(ly.norm_w, ct, ly.norm_w_f32);  // the weight of this thread's output row
#pragma unroll
  for (int k = 0; k < kNormPasses; k++) {
    const int p = tid + k * kThreads, t = p / kDim, rr = p % kDim;
    if (t >= T) break;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; w += 4) {
      const float4 part = *reinterpret_cast<const float4*>(&sm.red[t][w]);
      s += (part.x + part.y) + (part.z + part.w);
    }
    const float rstd = rsqrtf(s / kDim + sp.norm_eps);
    const float gate = sp.gate_sigmoid ? sigmoid(z[k]) : z[k] * sigmoid(z[k]);
    sp.store<fp8>(((long long)(r.tok0 + t) * HV + hv) * kDim + rr, sm.q[t][rr] * rstd * nw * gate, gain);
  }
}

template <int MT, bool fp8>
__global__ void __launch_bounds__(kThreads, 2) gdn_verify_kernel(const Layer ly, const Step sp) {
  extern __shared__ float4 smem_raw[];
  CoreSmem<MT>& sm = *reinterpret_cast<CoreSmem<MT>*>(smem_raw);
  const int row = blockIdx.x, ih = blockIdx.z, hv = ih * sp.R + blockIdx.y;
  if (sp.rows[(long long)row * kRowInts + 1] == 0) return;  // not a verify row (a padding or prefill row)
  core_item<MT, fp8>(ly, sp, row, hv, ih, sm);
}

// For short blocks the prep grid writes each head's effective vectors and coefficients.
// One stream CTA computes the products and rank update for a value head with its state in registers.
constexpr int kItemT = 4;                   // tokens of a verify block at most on this path
constexpr int kItemL = 2 * kItemT;          // the replayed and the current tokens of a step at most
constexpr int kItemTiles = kItemL / 4;      // n-tiles of the products: tile i holds keys 4 i .. 4 i + 3 in its even slots
constexpr int kSlots = 8;                   // vectors of an n-tile
constexpr int kItemSlots = kItemTiles * kSlots;
constexpr int kMaxRatio = 3;                // value heads per key head on this path
constexpr int kPrepPairs = kDim / 2;        // the prep's threads per head of channels: two adjacent channels each
constexpr int kPrepThreads = kPrepPairs * (1 + kMaxRatio);
constexpr int kPrepGram = (kItemL + kItemT) * kItemL + kItemT;  // the Gram's entries (as Sizes<kItemT>::GRAM)
constexpr int kGramLanes = 4;               // threads per Gram entry
constexpr int kPrepCtasPerSm = 4;           // the prep's resident CTAs per SM: its registers at most 64 per thread
constexpr int kItemVecStride = kDim + 16;   // smem row stride of the vectors (conflict-free float4 fragment loads)
constexpr int kItemValStride = kDim + 8;    // smem row stride of the values (conflict-free fragment loads)

// A row's value head, written by the prep kernel for the stream kernel
struct alignas(16) VerifyItem {
  float vec[kItemSlots][kDim];   // the products' vectors by slot: -effective key i at 8 (i / 4) + 2 (i % 4), effective
                                 // query t at 2 t + 1, zero in the other slots of the tiles in use
  float v[kItemL][kDim];         // the values' conv outputs by token (zero past the step's tokens)
  float cvf[kItemTiles][32][2];  // the own parts' B fragments: tile, lane 4 g + tig: values tig and tig + 4 in slot g
  float wc[kItemL], wb[kItemL];  // the running and the boundary state's weights of each key's correction
  float decay_c, decay_b;        // the running and the boundary state's decays of the slot's state
  int c, nts, bnd_j, pad[3];     // replayed tokens, n-tiles in use, the boundary's token (-1: none)
};

// A row's key head: the rank update's B fragments, normalized keys (group i of 16 columns, lane 4 g + tig: keys tig and
// tig + 4 of n-tiles 2 i and 2 i + 1 at column 16 i + 4 (g / 2) + 2 (tile % 2) + g % 2)
struct alignas(16) KeyHeadItem {
  float kb[kColChunks][32][4];
};

template <int MT>
struct alignas(16) PrepSmem {
  float k[kItemL][kDim];                          // the keys' conv outputs
  float q[kItemT][kDim];                          // the queries' conv outputs
  float gram[kPrepGram];                          // key j's products with keys i <= j, query t's with keys i <= c + t, q.q
  float g[kMaxRatio][kItemL], beta[kMaxRatio][kItemL];  // each value head's log decays' prefix sums and betas
  float rk[kItemL];                               // the keys' inverse norms
  float m[kMaxRatio][kItemL][kItemL];             // each value head's key interactions in the delta rule (strictly lower)
  float nq[kMaxRatio][kItemT][kItemL];            // each value head's query weights of the keys' corrections
  alignas(16) float ck[kMaxRatio][kItemSlots][kItemL];  // each slot's coefficients of the keys' conv outputs
  float cq[kMaxRatio][kItemSlots];                // each slot's coefficient of its query's conv outputs (0: none)
};

// An item's step data in the stream kernel's shared memory (cvf to pad as in VerifyItem: one copy)
struct alignas(16) StreamSmem {
  float vec[kItemSlots][kItemVecStride];
  float v[kItemL][kItemValStride];
  float kb[kColChunks][32][4];
  float cvf[kItemTiles][32][2];
  float wc[kItemL], wb[kItemL];
  float decay_c, decay_b;
  int c, nts, bnd_j, pad[3];
  float red[kItemT][kWarps];             // the outputs' squared sums per warp
  float nw[kDim];                        // the gated norm's weights (fp32): read at the item's norm, not held across it
};

constexpr int kItemTailBytes = offsetof(VerifyItem, bnd_j) - offsetof(VerifyItem, cvf);
static_assert(kItemTailBytes % 16 == 0);

__device__ __forceinline__ void mma_tf32_k4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(b0));
}

// d += a b in 3xTF32 (lo hi + hi lo + hi hi), m16n8k8
__device__ __forceinline__ void mma3_tf32(float (&d)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                          uint32_t bh1, uint32_t bl0, uint32_t bl1) {
  mma_tf32(d, al[0], al[1], al[2], al[3], bh0, bh1);
  mma_tf32(d, ah[0], ah[1], ah[2], ah[3], bl0, bl1);
  mma_tf32(d, ah[0], ah[1], ah[2], ah[3], bh0, bh1);
}

// One row and key head of a verify step: the conv of the key head's q / k channels and its value heads' v channels
// (this block's record written), the value heads' gates, the Gram of the step's keys and queries; per value head the
// delta rule's coefficients and effective vectors into its item; the normalized keys as the rank update's fragments
__global__ void __launch_bounds__(kPrepThreads, kPrepCtasPerSm) gdn_prep_kernel(const Layer ly, const Step sp,
                                                                                VerifyItem* items,
                                                                                KeyHeadItem* key_items) {
  extern __shared__ float4 smem_raw[];
  PrepSmem<kItemT>& sm = *reinterpret_cast<PrepSmem<kItemT>*>(smem_raw);
  constexpr int L8 = kItemL;
  const int row = blockIdx.x, ih = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int4 ri = *reinterpret_cast<const int4*>(sp.rows + (long long)row * kRowInts);
  const int T = ri.y;
  if (T == 0) return;
  const int tok0 = ri.x, req = ri.z, pos = ri.w;
  const int4 sl = *reinterpret_cast<const int4*>(sp.slots + ((long long)ly.group * sp.max_rows + row) * kSlotInts);
  const int src = sl.x, bnd_slot = sl.z;
  const int c = sp.replay[req], copy = sp.parity[req];
  const int L = c + T;
  const int H = sp.H, HV = sp.HV, R = sp.R;
  const int C = 2 * H * kDim + HV * kDim, C2 = C / 2;
  const int bnd_j = bnd_slot >= 0 ? c + (pos / sp.block_size + 1) * sp.block_size - pos - 1 : -1;
  const int nk = max(c, bnd_j + 1);
  const int nts = nk > 4 ? 2 : 1;

  // ---- the conv inputs of the thread's channel pair: kind 0 the key head's k (and q) channels, kind 1 + h value head
  // h's v channels; the window (the record's, or the slot's before any record), replayed, current
  const int kind = tid / kPrepPairs, ct = 2 * (tid % kPrepPairs);
  const int hv_kind = ih * R + kind - 1;
  const int ch = kind == 0 ? (H + ih) * kDim + ct : 2 * H * kDim + hv_kind * kDim + ct;
  const int ch_q = ih * kDim + ct;
  const uint8_t* rec_in = ly.record + (long long)req * ly.record_req + (long long)copy * ly.record_copy;
  uint8_t* rec_out = ly.record + (long long)req * ly.record_req + (long long)(1 - copy) * ly.record_copy;
  const uint32_t* rin = reinterpret_cast<const uint32_t*>(rec_in);
  uint32_t* rout = reinterpret_cast<uint32_t*>(rec_out);
  const __nv_bfloat16* win = ly.conv + (long long)src * ly.conv_slot;
  auto win_pair = [&](int chan, int e) {
    const __nv_bfloat16 lo = win[chan * ly.conv_ch + e * ly.conv_tap], hi = win[(chan + 1) * ly.conv_ch + e * ly.conv_tap];
    return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
  };
  uint32_t x[kTaps + kItemL], xq[kTaps + kItemT];
#pragma unroll
  for (int e = 0; e < kTaps; e++) {
    x[e] = c > 0 ? rin[e * C2 + ch / 2] : win_pair(ch, e);
    xq[e] = kind != 0 ? 0u : c > 0 ? rin[(c + e) * C2 + ch_q / 2] : win_pair(ch_q, e);
  }
#pragma unroll
  for (int e = kTaps; e < kTaps + kItemL; e++) x[e] = e < kTaps + c ? rin[e * C2 + ch / 2] : 0u;
  const uint4 wbits = *reinterpret_cast<const uint4*>(ly.conv_w + 4 * ch);
  const uint4 wqbits = kind == 0 ? *reinterpret_cast<const uint4*>(ly.conv_w + 4 * ch_q) : make_uint4(0, 0, 0, 0);
  // the gates of value head h by the first warp of kind 1 + h (lane j: token j), the replayed tokens' from the record
  const bool is_gate_warp = kind >= 1 && kind <= R && tid % kPrepPairs < 32;
  const int hv_gate = hv_kind;
  __nv_bfloat16 gate_b = __float2bfloat16(0.f), gate_a = __float2bfloat16(0.f);
  if (is_gate_warp && lane < c) {
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(rec_in + sp.record_ba) + lane * 2 * HV;
    gate_b = p[hv_gate], gate_a = p[HV + hv_gate];
  }

  // After the projection completes, stream CTAs can preload state while this grid prepares its coefficients.
  pdl_wait();
  pdl_launch_next();

  const __nv_bfloat16* cur = sp.qkvz + (long long)(tok0 - kTaps - c) * sp.qkvz_row;  // entry e >= kTaps + c
#pragma unroll
  for (int e = kTaps; e < kTaps + kItemL; e++)
    if (e >= kTaps + c && e < kTaps + L) x[e] = *reinterpret_cast<const uint32_t*>(cur + (long long)e * sp.qkvz_row + ch);
  if (kind == 0) {
#pragma unroll
    for (int e = kTaps; e < kTaps + kItemT; e++)
      xq[e] = e < kTaps + T ? *reinterpret_cast<const uint32_t*>(cur + (long long)(c + e) * sp.qkvz_row + ch_q) : 0u;
  }
  if (is_gate_warp && lane >= c && lane < L) {
    const __nv_bfloat16* p = sp.ba + (long long)(tok0 + lane - c) * sp.ba_row;
    gate_b = p[hv_gate], gate_a = p[HV + hv_gate];
  }

  {
    auto conv = [](const float (&w)[4], uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, bool is_hi) {
      auto in = [is_hi](uint32_t v) { return is_hi ? bf_hi(v) : bf_lo(v); };
      float acc = w[0] * in(x0);
      acc = fmaf(w[1], in(x1), acc);
      acc = fmaf(w[2], in(x2), acc);
      acc = fmaf(w[3], in(x3), acc);
      return acc * sigmoid(acc);
    };
    const float w0[4] = {bf_lo(wbits.x), bf_hi(wbits.x), bf_lo(wbits.y), bf_hi(wbits.y)};
    const float w1[4] = {bf_lo(wbits.z), bf_hi(wbits.z), bf_lo(wbits.w), bf_hi(wbits.w)};
    auto pair = [&](const float (&wa)[4], const float (&wb)[4], const uint32_t* xs) {
      return make_float2(conv(wa, xs[0], xs[1], xs[2], xs[3], false), conv(wb, xs[0], xs[1], xs[2], xs[3], true));
    };
    if (kind == 0) {
      const float wq0[4] = {bf_lo(wqbits.x), bf_hi(wqbits.x), bf_lo(wqbits.y), bf_hi(wqbits.y)};
      const float wq1[4] = {bf_lo(wqbits.z), bf_hi(wqbits.z), bf_lo(wqbits.w), bf_hi(wqbits.w)};
#pragma unroll
      for (int j = 0; j < kItemL; j++)
        *reinterpret_cast<float2*>(&sm.k[j][ct]) = j < L ? pair(w0, w1, x + j) : make_float2(0.f, 0.f);
#pragma unroll
      for (int t = 0; t < kItemT; t++)
        *reinterpret_cast<float2*>(&sm.q[t][ct]) = t < T ? pair(wq0, wq1, xq + t) : make_float2(0.f, 0.f);
    } else if (kind <= R) {
      VerifyItem* it = items + (long long)row * HV + hv_kind;
#pragma unroll
      for (int j = 0; j < kItemL; j++)
        *reinterpret_cast<float2*>(&it->v[j][ct]) = j < L ? pair(w0, w1, x + j) : make_float2(0.f, 0.f);
    }
    // this block's record: the inputs from its window on
    if (kind <= R) {
      uint32_t* rout_c = rout - c * C2;  // input e's entry e - c
#pragma unroll
      for (int e = 0; e < kTaps + kItemL; e++)
        if (e >= c && e < c + kTaps + T) rout_c[e * C2 + ch / 2] = x[e];
      if (kind == 0) {
#pragma unroll
        for (int e = 0; e < kTaps + kItemT; e++)
          if (e < kTaps + T) rout[e * C2 + ch_q / 2] = xq[e];
      }
    }
  }
  if (is_gate_warp) {
    const int h = kind - 1, j = lane;
    float gj = 0.f;
    if (j < L) {
      gj = -__expf(ly.a_log[hv_gate]) * softplus(__bfloat162float(gate_a) + param(ly.dt_bias, hv_gate, ly.dt_bias_f32));
      sm.beta[h][j] = sigmoid(__bfloat162float(gate_b));
      if (j >= c) {
        __nv_bfloat16* rout_ba = reinterpret_cast<__nv_bfloat16*>(rec_out + sp.record_ba) + (j - c) * 2 * HV;
        rout_ba[hv_gate] = gate_b;
        rout_ba[HV + hv_gate] = gate_a;
      }
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float up = __shfl_up_sync(kFullMask, gj, o);
      if (lane >= o) gj += up;
    }
    if (j < kItemL) sm.g[h][j] = gj;
  }
  __syncthreads();

  // ---- the step's vector products (kGramLanes threads each): key a with keys b <= a, query t with keys b <= c + t,
  // each query with itself
  for (int base = 0; base < kGramLanes * kPrepGram; base += blockDim.x) {
    const int p = base + tid, e = p / kGramLanes, part = p % kGramLanes;
    int a = 0, b = 0;
    bool is_needed = false;
    if (e < kPrepGram - kItemT) {
      a = e / L8, b = e % L8;
      is_needed = a < L8 ? a < L && b <= a : a - L8 < T && b <= c + a - L8;
    } else if (e < kPrepGram) {
      a = L8 + e - (kPrepGram - kItemT), b = -1;
      is_needed = a - L8 < T;
    }
    float acc = 0.f;
    if (is_needed) {
      const float* xv = a < L8 ? sm.k[a] : sm.q[a - L8];
      const float* yv = b >= 0 ? sm.k[b] : xv;
      constexpr int kSpan = kDim / kGramLanes / 4;  // a part's float4
#pragma unroll
      for (int s = 0; s < kSpan; s++) {
        const int col = kDim / kGramLanes * part + 4 * ((s + p) % kSpan);
        const float4 u = *reinterpret_cast<const float4*>(xv + col);
        const float4 w = *reinterpret_cast<const float4*>(yv + col);
        acc = fmaf(u.x, w.x, acc);
        acc = fmaf(u.y, w.y, acc);
        acc = fmaf(u.z, w.z, acc);
        acc = fmaf(u.w, w.w, acc);
      }
    }
#pragma unroll
    for (int o = 1; o < kGramLanes; o <<= 1) acc += __shfl_xor_sync(kFullMask, acc, o);
    if (is_needed && part == 0) sm.gram[e] = acc;
  }
  __syncthreads();

  // ---- each value head's coefficients (warp h): the norms, the keys' interactions M (j > i) and the queries'
  // weights N; A = (I + M)^-1 diag(beta) column by column (lane l: column l); the slots' coefficients
  if (warp < R) {
    const int h = warp, l = lane;
    VerifyItem* it = items + (long long)row * HV + ih * R + h;
    auto gram_kk = [&](int j, int i) { return sm.gram[j * L8 + i]; };
    auto gram_qk = [&](int t, int i) { return sm.gram[(L8 + t) * L8 + i]; };
    const float* gh = sm.g[h];
    const float* bh = sm.beta[h];
    const float rk_l = l < L ? rsqrtf(gram_kk(l, l) + kL2Eps) : 0.f;
    const float rq_l = l < T ? sp.scale * rsqrtf(sm.gram[kPrepGram - kItemT + l] + kL2Eps) : 0.f;
    if (h == 0 && l < kItemL) sm.rk[l] = rk_l;
    // M's strictly lower part (two entries per lane) and N (one per lane), the norms by shuffles
#pragma unroll
    for (int p = l; p < kItemL * kItemL; p += 32) {
      const int j = p / kItemL, i = p % kItemL;
      const float rk_j = __shfl_sync(kFullMask, rk_l, j), rk_i = __shfl_sync(kFullMask, rk_l, i);
      sm.m[h][j][i] = i < j && j < L ? bh[j] * __expf(gh[j] - gh[i]) * rk_j * rk_i * gram_kk(j, i) : 0.f;
    }
    {
      const int t = l / kItemL, i = l % kItemL;
      const float rq_t = __shfl_sync(kFullMask, rq_l, t), rk_i = __shfl_sync(kFullMask, rk_l, i);
      sm.nq[h][t][i] = t < T && i <= c + t ? __expf(gh[c + t] - gh[i]) * rq_t * rk_i * gram_qk(t, i) : 0.f;
    }
    const float rq_slot = __shfl_sync(kFullMask, rq_l, (l >> 1) & (kItemT - 1));
    __syncwarp();
    float col[kItemL], acc[kItemL];
#pragma unroll
    for (int j = 0; j < kItemL; j++) acc[j] = j == l && j < L ? bh[j] : 0.f;
#pragma unroll
    for (int i = 0; i < kItemL; i++) {
      col[i] = i < L ? acc[i] : 0.f;
#pragma unroll
      for (int j = i + 1; j < kItemL; j++) acc[j] = fmaf(-sm.m[h][j][i], col[i], acc[j]);
    }
    if (l < kItemL) {
      // token l's decay from the slot's state with its norm; slot n's coefficients of key l (ck) and of value l (cv)
      const float ek = l < L ? __expf(gh[l]) * rk_l : 0.f;
      float cv[kItemSlots];
#pragma unroll
      for (int n = 0; n < kItemSlots; n++) {
        sm.ck[h][n][l] = 0.f;
        cv[n] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < kItemL; i++) {
        if (i < nk) {
          const int n = 8 * (i / 4) + 2 * (i % 4);
          sm.ck[h][n][l] = -col[i] * ek;
          cv[n] = l < L ? col[i] : 0.f;
        }
      }
#pragma unroll
      for (int t = 0; t < kItemT; t++) {
        if (t < T) {
          float na = 0.f;
#pragma unroll
          for (int i = 0; i < kItemL; i++)
            if (i <= c + t) na = fmaf(sm.nq[h][t][i], col[i], na);
          sm.ck[h][2 * t + 1][l] = -na * ek;
          cv[2 * t + 1] = l < L ? na : 0.f;
        }
      }
#pragma unroll
      for (int n = 0; n < kItemSlots; n++)
        if (n < kSlots * nts) it->cvf[n / kSlots][4 * (n % kSlots) + (l & 3)][l >> 2] = cv[n];
      it->wc[l] = l < c ? __expf(gh[c - 1] - gh[l]) : 0.f;
      it->wb[l] = l <= bnd_j ? __expf(gh[bnd_j] - gh[l]) : 0.f;
    }
    if (l < kItemSlots) {
      // slot l's query term: e^{G_{c+t}} rq_t q_t for query t = l / 2 in an odd slot of tile 0
      const int t = l >> 1;
      sm.cq[h][l] = l < kSlots && (l & 1) && t < T ? __expf(gh[c + t]) * rq_slot : 0.f;
    }
    if (l == 0) {
      it->decay_c = c > 0 ? __expf(gh[c - 1]) : 1.f;
      it->decay_b = bnd_j >= 0 ? __expf(gh[bnd_j]) : 0.f;
      it->c = c, it->nts = nts, it->bnd_j = bnd_j;
    }
  }
  __syncthreads();

  // ---- the vectors of every value head (thread: a column; half 0 the even slots, half 1 the odd), then the normalized
  // keys as the rank update's fragments (half 0 keys 0..3, half 1 keys 4..7)
  {
    for (int index = tid; index < 2 * kDim; index += blockDim.x) {
      const int col = index % kDim, half = index / kDim;
      float kv[kItemL], qv[kItemT];
#pragma unroll
      for (int j = 0; j < kItemL; j++) kv[j] = sm.k[j][col];
#pragma unroll
      for (int t = 0; t < kItemT; t++) qv[t] = sm.q[t][col];
      for (int h = 0; h < R; h++) {
        VerifyItem* it = items + (long long)row * HV + ih * R + h;
#pragma unroll
        for (int n = half; n < kItemSlots; n += 2) {
          if (n < kSlots * nts) {
            const int token = n / 2;
            const int last = half ? c + token : token;
            float acc = causal_product(sm.ck[h][n], kv, last);
            if (half && token < T) acc = fmaf(sm.cq[h][n], qv[token], acc);
            it->vec[n][col] = acc;
          }
        }
      }
      KeyHeadItem* kh = key_items + (long long)row * H + ih;
      const int r16 = col & 15, gk = 2 * (r16 >> 2) + (r16 & 1), tile = (r16 >> 1) & 1;
#pragma unroll
      for (int jj = 0; jj < kItemL / 2; jj++) {
        const int j = half * (kItemL / 2) + jj;
        kh->kb[col >> 4][4 * gk + (j & 3)][2 * tile + (j >> 2)] = j < L ? kv[j] * sm.rk[j] : 0.f;
      }
    }
  }
}

// One value head's products, boundary and running state updates, and gated norm.
// Lane 4g + tig holds key tig's correction and query tig's outputs for rows g and g + 8.
template <bool fp8>
__device__ __forceinline__ void stream_item(const Layer& ly, const Step& sp, int item, int4 ri, int4 sl,
                                            float4 (&s)[2][kColChunks], StreamSmem& d) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g8 = lane >> 2, tig = lane & 3;
  const int HV = sp.HV, hv = item % HV;
  const int C = 2 * sp.H * kDim + HV * kDim;
  const int tok0 = ri.x, T = ri.y;
  const int src = sl.x, dst = sl.y, bnd_slot = sl.z;
  const int c = d.c;
  const int r0 = 16 * warp + g8;
  const long long rows_off = ((long long)hv * kDim + r0) * kDim + 4 * tig;

  // the gate inputs of this thread's outputs (token tig, rows r0 and r0 + 8)
  float z0 = 0.f, z1 = 0.f;
  if (tig < T) {
    const __nv_bfloat16* zp = sp.qkvz + (long long)(tok0 + tig) * sp.qkvz_row + C + hv * kDim + r0;
    z0 = __bfloat162float(zp[0]), z1 = __bfloat162float(zp[8]);
  }

  // ---- products: D = S0 vec + V cv (rows 16 warp .. + 15, the tiles' slots)
  float u0, u1, u4a, u4b, o0, o1;
  auto products = [&](auto tiles) {
    constexpr int NTS = decltype(tiles)::value;
    float acc[NTS][2][4] = {};
#pragma unroll
    for (int i = 0; i < kColChunks; i++) {
      uint32_t ah[8], al[8];
      split_tf32(s[0][i].x, ah[0], al[0]);
      split_tf32(s[1][i].x, ah[1], al[1]);
      split_tf32(s[0][i].y, ah[2], al[2]);
      split_tf32(s[1][i].y, ah[3], al[3]);
      split_tf32(s[0][i].z, ah[4], al[4]);
      split_tf32(s[1][i].z, ah[5], al[5]);
      split_tf32(s[0][i].w, ah[6], al[6]);
      split_tf32(s[1][i].w, ah[7], al[7]);
#pragma unroll
      for (int nt = 0; nt < NTS; nt++) {
        const float4 b = *reinterpret_cast<const float4*>(&d.vec[kSlots * nt + g8][16 * i + 4 * tig]);
        uint32_t bh[4], bl[4];
        split_tf32(b.x, bh[0], bl[0]);
        split_tf32(b.y, bh[1], bl[1]);
        split_tf32(b.z, bh[2], bl[2]);
        split_tf32(b.w, bh[3], bl[3]);
        mma_tf32(acc[nt][0], al[0], al[1], al[2], al[3], bh[0], bh[1]);
        mma_tf32(acc[nt][1], al[4], al[5], al[6], al[7], bh[2], bh[3]);
        mma_tf32(acc[nt][0], ah[0], ah[1], ah[2], ah[3], bl[0], bl[1]);
        mma_tf32(acc[nt][1], ah[4], ah[5], ah[6], ah[7], bl[2], bl[3]);
        mma_tf32(acc[nt][0], ah[0], ah[1], ah[2], ah[3], bh[0], bh[1]);
        mma_tf32(acc[nt][1], ah[4], ah[5], ah[6], ah[7], bh[2], bh[3]);
      }
    }
    // the own parts: values tig and tig + 4 of rows r0, r0 + 8 with the slots' coefficients
    uint32_t vh[4], vl[4];
    const float values[4] = {d.v[tig][r0], d.v[tig][r0 + 8], d.v[tig + 4][r0], d.v[tig + 4][r0 + 8]};
    unsigned nonfinite_tokens[2] = {};
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const bool has_nonfinite_low = !isfinite(values[row]), has_nonfinite_high = !isfinite(values[row + 2]);
      const unsigned lo = __ballot_sync(kFullMask, has_nonfinite_low) >> (4 * g8);
      const unsigned hi = __ballot_sync(kFullMask, has_nonfinite_high) >> (4 * g8);
      constexpr unsigned quad_mask = (1u << kItemT) - 1;  // four tokens per lane quad
      nonfinite_tokens[row] = (lo & quad_mask) | ((hi & quad_mask) << kItemT);
      split_tf32(has_nonfinite_low ? 0.f : values[row], vh[row], vl[row]);
      split_tf32(has_nonfinite_high ? 0.f : values[row + 2], vh[row + 2], vl[row + 2]);
    }
#pragma unroll
    for (int nt = 0; nt < NTS; nt++) {
      const float2 b = *reinterpret_cast<const float2*>(&d.cvf[nt][lane][0]);
      uint32_t bh0, bh1, bl0, bl1;
      split_tf32(b.x, bh0, bl0);
      split_tf32(b.y, bh1, bl1);
      mma3_tf32(acc[nt][0], vh, vl, bh0, bh1, bl0, bl1);
    }
    u0 = acc[0][0][0] + acc[0][1][0], o0 = acc[0][0][1] + acc[0][1][1];
    u1 = acc[0][0][2] + acc[0][1][2], o1 = acc[0][0][3] + acc[0][1][3];
    if constexpr (NTS > 1) {
      u4a = acc[1][0][0] + acc[1][1][0], u4b = acc[1][0][2] + acc[1][1][2];
    } else {
      u4a = u4b = 0.f;
    }
    // Restore exceptional V contributions only in the columns whose causal prefix contains them.
    const unsigned first_keys = (2u << tig) - 1;
    const unsigned queries = (2u << (c + tig)) - 1;
    if (nonfinite_tokens[0] & first_keys) u0 = NAN;
    if (nonfinite_tokens[1] & first_keys) u1 = NAN;
    if (nonfinite_tokens[0] & queries) o0 = NAN;
    if (nonfinite_tokens[1] & queries) o1 = NAN;
    if constexpr (NTS > 1) {
      const unsigned later_keys = (2u << (tig + 4)) - 1;
      if (nonfinite_tokens[0] & later_keys) u4a = NAN;
      if (nonfinite_tokens[1] & later_keys) u4b = NAN;
    }
  };
  if (d.nts == 1) {
    products(std::integral_constant<int, 1>{});
  } else {
    products(std::integral_constant<int, kItemTiles>{});
  }

  // ---- the boundary block's state: e^{G_b} S0 + sum_{i <= b} e^{G_b - G_i} u_i k_i (keys 0..7: one k8 step)
  if (bnd_slot >= 0) {
    const float wl = d.wb[tig], wh = d.wb[tig + 4], eb = d.decay_b;
    uint32_t ah[4], al[4];
    split_tf32(tig <= d.bnd_j ? wl * u0 : 0.f, ah[0], al[0]);
    split_tf32(tig <= d.bnd_j ? wl * u1 : 0.f, ah[1], al[1]);
    split_tf32(tig + 4 <= d.bnd_j ? wh * u4a : 0.f, ah[2], al[2]);
    split_tf32(tig + 4 <= d.bnd_j ? wh * u4b : 0.f, ah[3], al[3]);
    float* bdst = ly.state + (long long)bnd_slot * ly.state_slot + rows_off;
#pragma unroll
    for (int i = 0; i < kColChunks; i++) {
      float t0[4] = {eb * s[0][i].x, eb * s[0][i].y, eb * s[1][i].x, eb * s[1][i].y};
      float t1[4] = {eb * s[0][i].z, eb * s[0][i].w, eb * s[1][i].z, eb * s[1][i].w};
      const float4 kb = *reinterpret_cast<const float4*>(&d.kb[i][lane][0]);
      uint32_t bh[4], bl[4];
      split_tf32(tig <= d.bnd_j ? kb.x : 0.f, bh[0], bl[0]);
      split_tf32(tig + 4 <= d.bnd_j ? kb.y : 0.f, bh[1], bl[1]);
      split_tf32(tig <= d.bnd_j ? kb.z : 0.f, bh[2], bl[2]);
      split_tf32(tig + 4 <= d.bnd_j ? kb.w : 0.f, bh[3], bl[3]);
      mma3_tf32(t0, ah, al, bh[0], bh[1], bl[0], bl[1]);
      mma3_tf32(t1, ah, al, bh[2], bh[3], bl[2], bl[3]);
      __stcs(reinterpret_cast<float4*>(bdst + 16 * i), make_float4(t0[0], t0[1], t1[0], t1[1]));
      __stcs(reinterpret_cast<float4*>(bdst + 8 * kDim + 16 * i), make_float4(t0[2], t0[3], t1[2], t1[3]));
    }
  }
  // ---- the running state: e^{G_{c-1}} S0 + sum_{i < c} e^{G_{c-1} - G_i} u_i k_i (keys 0..3: one k4 step), written once
  if (c > 0 || src != dst) {
    const float ec = d.decay_c, wl = d.wc[tig];
    uint32_t ah0, al0, ah1, al1;
    split_tf32(tig < c ? wl * u0 : 0.f, ah0, al0);
    split_tf32(tig < c ? wl * u1 : 0.f, ah1, al1);
    float* sdst = ly.state + (long long)dst * ly.state_slot + rows_off;
#pragma unroll
    for (int i = 0; i < kColChunks; i++) {
      float t0[4] = {ec * s[0][i].x, ec * s[0][i].y, ec * s[1][i].x, ec * s[1][i].y};
      float t1[4] = {ec * s[0][i].z, ec * s[0][i].w, ec * s[1][i].z, ec * s[1][i].w};
      if (c > 0) {
        const float4 kb = *reinterpret_cast<const float4*>(&d.kb[i][lane][0]);
        uint32_t bh0, bl0, bh2, bl2;
        split_tf32(tig < c ? kb.x : 0.f, bh0, bl0);
        split_tf32(tig < c ? kb.z : 0.f, bh2, bl2);
        mma_tf32_k4(t0, al0, al1, bh0);
        mma_tf32_k4(t0, ah0, ah1, bl0);
        mma_tf32_k4(t0, ah0, ah1, bh0);
        mma_tf32_k4(t1, al0, al1, bh2);
        mma_tf32_k4(t1, ah0, ah1, bl2);
        mma_tf32_k4(t1, ah0, ah1, bh2);
      }
      __stcs(reinterpret_cast<float4*>(sdst + 16 * i), make_float4(t0[0], t0[1], t1[0], t1[1]));
      __stcs(reinterpret_cast<float4*>(sdst + 8 * kDim + 16 * i), make_float4(t0[2], t0[3], t1[2], t1[3]));
    }
  }

  // ---- the gated RMSNorm of each output token over the head's rows (lanes tig: token tig)
  float sq = tig < T ? o0 * o0 + o1 * o1 : 0.f;
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) sq += __shfl_xor_sync(kFullMask, sq, o);
  if (g8 == 0) d.red[tig][warp] = sq;
  __syncthreads();
  if (tig < T) {
    const float4 p0 = *reinterpret_cast<const float4*>(&d.red[tig][0]);
    const float4 p1 = *reinterpret_cast<const float4*>(&d.red[tig][4]);
    const float rstd = rsqrtf((((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w))) / kDim + sp.norm_eps);
    const float gain = fp8 ? StaticFp8Vector<2>::gain(__ldg(sp.output_scale)) : 1.f;
    const float gate0 = sp.gate_sigmoid ? sigmoid(z0) : z0 * sigmoid(z0);
    const float gate1 = sp.gate_sigmoid ? sigmoid(z1) : z1 * sigmoid(z1);
    const long long index = ((long long)(tok0 + tig) * HV + hv) * kDim + r0;
    sp.store<fp8>(index, o0 * rstd * d.nw[r0] * gate0, gain);
    sp.store<fp8>(index + 8, o1 * rstd * d.nw[r0 + 8] * gate1, gain);
  }
}

// One CTA consumes a row's value-head item, preloading its state while the prep grid runs.
template <bool fp8>
__global__ void __launch_bounds__(kThreads) gdn_stream_kernel(const Layer ly, const Step sp, const VerifyItem* items,
                                                              const KeyHeadItem* key_items) {
  extern __shared__ float4 smem_raw[];
  StreamSmem& d = *reinterpret_cast<StreamSmem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g8 = lane >> 2, tig = lane & 3;
  const int item = blockIdx.x, row = item / sp.HV, hv = item % sp.HV;
  const int4 ri = *reinterpret_cast<const int4*>(sp.rows + (long long)row * kRowInts);
  if (!ri.y) return;

  const int4 sl = *reinterpret_cast<const int4*>(sp.slots + ((long long)ly.group * sp.max_rows + row) * kSlotInts);
  const long long rows_off = (16 * warp + g8) * kDim + 4 * tig;
  const float* base = ly.state + (long long)sl.x * ly.state_slot + (long long)hv * kDim * kDim + rows_off;
  float4 state[2][kColChunks];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int i = 0; i < kColChunks; ++i)
      state[h][i] = *reinterpret_cast<const float4*>(base + 8 * h * kDim + 16 * i);
  }
  if (tid < kDim) d.nw[tid] = param(ly.norm_w, tid, ly.norm_w_f32);

  pdl_wait();
  const VerifyItem* it = items + item;
  const KeyHeadItem* kh = key_items + (long long)row * sp.H + hv / sp.R;
  // Only a boundary beyond the first four effective keys uses the second vector and coefficient tile.
  const bool second_tile = sl.z >= 0 && it->nts > 1;
#pragma unroll
  for (int k = 0; k < kItemSlots * kDim / 4 / kThreads; k++) {
    const int chunk = tid + k * kThreads, n = chunk / (kDim / 4), col = 4 * (chunk % (kDim / 4));
    if (n < kSlots || second_tile) cp_async16(&d.vec[n][col], &it->vec[n][col]);
  }
  {
    const int n = tid / (kDim / 4), col = 4 * (tid % (kDim / 4));
    cp_async16(&d.v[n][col], &it->v[n][col]);
  }
  cp_async16(reinterpret_cast<float4*>(&d.kb[0][0][0]) + tid, reinterpret_cast<const float4*>(&kh->kb[0][0][0]) + tid);
  constexpr int tile_packets = sizeof(it->cvf[0]) / 16;
  if (tid < kItemTailBytes / 16 && (tid < tile_packets || tid >= kItemTiles * tile_packets || second_tile))
    cp_async16(reinterpret_cast<float4*>(&d.cvf[0][0][0]) + tid, reinterpret_cast<const float4*>(&it->cvf[0][0][0]) + tid);
  if (tid == 0) d.bnd_j = it->bnd_j;
  cp_async_commit();
  pdl_launch_next();
  cp_async_wait_all();
  __syncthreads();
  stream_item<fp8>(ly, sp, item, ri, sl, state, d);
}

// Copy the accepted convolution taps from the new record into the boundary slot.
__device__ __forceinline__ void boundary_window(const Layer& ly, const Step& sp, int row, int hv, int slot, int first) {
  const int req = sp.rows[(long long)row * kRowInts + 2];
  const int H = sp.H, HV = sp.HV;
  const int channels = (2 * H + HV) * kDim;
  const auto* record = ly.record + (long long)req * ly.record_req + (long long)(1 - sp.parity[req]) * ly.record_copy;
  const auto* snapshot = reinterpret_cast<const __nv_bfloat16*>(record) + (long long)first * channels;
  auto* window = ly.conv + (long long)slot * ly.conv_slot;

  // The value-head CTAs share the whole contiguous window, including its query and key channels.
  constexpr int elements = sizeof(uint4) / sizeof(__nv_bfloat16);
  const auto addresses = reinterpret_cast<uintptr_t>(snapshot) | reinterpret_cast<uintptr_t>(window);
  if (ly.conv_ch == 1 && ly.conv_tap == channels && addresses % alignof(uint4) == 0) {
    const auto* input = reinterpret_cast<const uint4*>(snapshot);
    auto* output = reinterpret_cast<uint4*>(window);
    const int packets = (channels / elements) * kTaps;
    for (int i = hv * kThreads + threadIdx.x; i < packets; i += HV * kThreads) output[i] = input[i];
    return;
  }

  // For a strided window, the first value head of each group carries its query and key taps.
  const int ratio = HV / H, key_head = hv / ratio;
#pragma unroll
  for (int tile = threadIdx.x / kDim; tile < 3 * kTaps; tile += kThreads / kDim) {
    const int projection = tile / kTaps, tap = tile % kTaps;
    if (projection < 2 && hv % ratio != 0) continue;
    const int head = projection < 2 ? projection * H + key_head : 2 * H + hv;
    const int channel = head * kDim + threadIdx.x % kDim;
    window[channel * ly.conv_ch + tap * ly.conv_tap] = snapshot[(long long)tap * channels + channel];
  }
}

struct SampleCounts {
  const void* data;
  int64_t stride;
  bool is_int64;

  __device__ int operator[](int row) const {
    const int64_t offset = row * stride;
    return is_int64 ? static_cast<int>(static_cast<const int64_t*>(data)[offset])
                    : static_cast<const int*>(data)[offset];
  }
};

// Each warp finds the accepted boundaries in row order; CTAs share the layer and value-head tiles.
template <int MT>
__global__ void __launch_bounds__(kThreads, kFlushWaves) gdn_flush_kernel(const Layer* layers, Step sp,
                                                                          SampleCounts sampled, int num_rows,
                                                                          int num_layers) {
  extern __shared__ float4 smem_raw[];
  auto& sm = *reinterpret_cast<CoreSmem<MT>*>(smem_raw);
  const int lane = threadIdx.x % warpSize;
  sp.is_flush = 1;
  pdl_wait();
  pdl_launch_next();

  for (int first = 0; first < num_rows; first += warpSize) {
    const int row = first + lane;
    int tokens = 0, distance = 0;
    bool reaches_boundary = false;
    if (row < num_rows) {
      const int* ri = sp.rows + (long long)row * kRowInts;
      tokens = ri[1];
      distance = sp.block_size - ri[3] % sp.block_size;
      reaches_boundary = tokens > 0 && sampled[row] >= distance;
    }

    unsigned mask = __ballot_sync(kFullMask, reaches_boundary);
    while (mask) {
      const int source = __ffs(mask) - 1;
      const int boundary_row = first + source;
      const int offset = __shfl_sync(kFullMask, distance, source);
      const bool is_block_end = offset == __shfl_sync(kFullMask, tokens, source);
      for (int tile = blockIdx.x; tile < num_layers * sp.HV; tile += gridDim.x) {
        const int layer = tile / sp.HV, hv = tile % sp.HV;
        const Layer ly = layers[layer];
        const int* slots = sp.slots + ((long long)ly.group * sp.max_rows + boundary_row) * kSlotInts;
        boundary_window(ly, sp, boundary_row, hv, slots[is_block_end ? 1 : 2], offset);
        if (is_block_end) {
          core_item<MT>(ly, sp, boundary_row, hv, hv / sp.R, sm);
          __syncthreads();
        }
      }
      mask &= mask - 1;
    }
  }
}

// Requests share lanes for a single table and use one warp each for several cache groups.
// Publish the slots at grid completion because the verify core prefetches them before its projection wait.
template <bool single_group>
__global__ void __launch_bounds__(kMetaThreads) replay_meta_kernel(
    const int64_t* idx_mapping, const int* query_start, const int* computed, const uint8_t* is_verify, int* state_col,
    int* src_col, int* src_off, int* accepted, const int64_t* tables, long long table_stride, int num_groups,
    int num_reqs, int num_rows, int max_rows, int block_size, int* rows, int* slots) {
  const int row = single_group ? blockIdx.x * kMetaThreads + threadIdx.x : blockIdx.x;
  const int lane = single_group ? 0 : threadIdx.x;
  if (single_group && row >= num_rows) return;

  pdl_wait();
  int* ri = rows + (long long)row * kRowInts;
  if (row >= num_reqs) {
    if (lane == 0) ri[0] = ri[1] = ri[2] = ri[3] = 0;
    return;
  }
  const int req = (int)idx_mapping[row];
  const int tok0 = query_start[row], T = query_start[row + 1] - tok0;
  const int pos = computed[req];
  int old_col = lane == 0 ? state_col[req] : 0;
  if constexpr (!single_group) old_col = __shfl_sync(kFullMask, old_col, 0);
  const int new_col = (pos + T + block_size - 1) / block_size - 1;
  if (lane == 0) {
    const bool verify = is_verify == nullptr || is_verify[row];
    src_off[req] = max(accepted[req] - 1, 0);
    src_col[req] = verify ? -1 : old_col;
    state_col[req] = new_col;
    if (old_col >= 0 && old_col != new_col) accepted[req] = 1;
    ri[0] = tok0;
    ri[1] = verify ? T : 0;
    ri[2] = req;
    ri[3] = pos;
  }

  const int boundary_col = pos / block_size;
  for (int g = lane; g < (single_group ? 1 : num_groups); g += kGroupLanes) {
    const int* table = reinterpret_cast<const int*>(tables[g]) + (long long)row * table_stride;
    int* s = slots + ((long long)g * max_rows + row) * kSlotInts;
    s[0] = table[old_col >= 0 ? old_col : new_col];
    s[1] = table[new_col];
    s[2] = boundary_col < new_col ? table[boundary_col] : -1;
  }
}

// The step's bookkeeping after sampling (after the flush): each verify row's committed tokens are its request's
// replay count (none after a flush) and its record copy flips; vLLM's accepted counts as its own postprocess sets them.
// The rows end with the step: a forward without the runner's preprocess (a graph capture, a dummy run) has none.
__global__ void __launch_bounds__(kMetaThreads) replay_commit_kernel(const int64_t* idx_mapping, SampleCounts sampled,
                                                                     int* rows, int* replay, int* parity,
                                                                     int* accepted, int num_rows, int block_size) {
  pdl_wait();
  const int row = blockIdx.x * kMetaThreads + threadIdx.x;
  if (row >= num_rows) return;
  int* ri = rows + (long long)row * kRowInts;
  const int T = ri[1];
  const int req = (int)idx_mapping[row];
  ri[1] = 0;
  if (req < 0) return;
  const int n = sampled[row];
  accepted[req] = max(n, 1);
  if (T == 0) {
    replay[req] = 0;
    return;
  }
  const bool is_flushed = n == T && (ri[3] + T) % block_size == 0;
  replay[req] = is_flushed ? 0 : max(n, 1);
  parity[req] ^= 1;
}

// ---- host side
constexpr int kMaxT = 8;  // tokens of a verify block at most: the kernels' instances below

Layer make_layer(torch::Tensor state, torch::Tensor conv, torch::Tensor record, torch::Tensor conv_w,
                 torch::Tensor a_log, torch::Tensor dt_bias, torch::Tensor norm_w, int64_t group, bool conv_dim_first) {
  TORCH_CHECK(state.scalar_type() == at::kFloat && conv.scalar_type() == at::kBFloat16, "gdn_verify: state dtypes");
  TORCH_CHECK(state.size(2) == kDim && state.size(3) == kDim && state.stride(3) == 1 && state.stride(2) == kDim &&
                  state.stride(1) == kDim * kDim,
              "gdn_verify: the state cache must be [slots][HV][128][128] with contiguous slots");
  TORCH_CHECK(a_log.scalar_type() == at::kFloat && conv_w.scalar_type() == at::kBFloat16 && conv_w.is_contiguous());
  Layer ly{};
  ly.state = state.data_ptr<float>();
  ly.conv = reinterpret_cast<__nv_bfloat16*>(conv.data_ptr());
  ly.record = record.data_ptr<uint8_t>();
  ly.conv_w = reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr());
  ly.a_log = a_log.data_ptr<float>();
  ly.dt_bias = dt_bias.data_ptr();
  ly.norm_w = norm_w.data_ptr();
  ly.state_slot = state.stride(0);
  ly.conv_slot = conv.stride(0);
  ly.conv_ch = conv_dim_first ? conv.stride(1) : conv.stride(2);
  ly.conv_tap = conv_dim_first ? conv.stride(2) : conv.stride(1);
  ly.record_req = record.stride(0);
  ly.record_copy = record.stride(1);
  ly.group = group;
  ly.dt_bias_f32 = dt_bias.scalar_type() == at::kFloat;
  ly.norm_w_f32 = norm_w.scalar_type() == at::kFloat;
  return ly;
}

Step make_step(torch::Tensor rows, torch::Tensor slots, torch::Tensor replay, torch::Tensor parity, int64_t num_heads,
               int64_t num_v_heads, int64_t block_size, int64_t record_ba, double scale) {
  TORCH_CHECK(rows.is_cuda() && slots.is_cuda() && replay.is_cuda() && parity.is_cuda() &&
                  rows.device() == slots.device() && rows.device() == replay.device() &&
                  rows.device() == parity.device(),
              "gdn_verify: CUDA rows, slots, replay counts and parities on the same device");
  TORCH_CHECK(rows.scalar_type() == at::kInt && slots.scalar_type() == at::kInt && replay.scalar_type() == at::kInt &&
                  parity.scalar_type() == at::kInt && rows.is_contiguous() && slots.is_contiguous(),
              "gdn_verify: int32 rows, slots, replay counts and parities");
  TORCH_CHECK(num_heads > 0 && num_v_heads > 0 && num_v_heads % num_heads == 0 && num_v_heads / num_heads <= 32,
              "gdn_verify: value heads per key head");
  Step sp{};
  sp.rows = rows.data_ptr<int>();
  sp.slots = slots.data_ptr<int>();
  sp.replay = replay.data_ptr<int>();
  sp.parity = parity.data_ptr<int>();
  sp.record_ba = record_ba;
  sp.max_rows = slots.size(1);
  sp.H = num_heads;
  sp.HV = num_v_heads;
  sp.R = num_v_heads / num_heads;
  sp.block_size = block_size;
  sp.scale = scale;
  return sp;
}

template <auto Kernel>
void set_smem(int device, size_t bytes) {
  static thread_local int configured_device = -1;
  if (configured_device != device) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    configured_device = device;
  }
}

// the kernels' instance of a block of max_tokens tokens at most
template <typename F>
void dispatch_tokens(int64_t max_tokens, F&& f) {
  TORCH_CHECK(max_tokens >= 1 && max_tokens <= kMaxT, "gdn_verify: blocks of 1..", kMaxT, " tokens");
  if (max_tokens <= 2)
    f(std::integral_constant<int, 2>{});
  else if (max_tokens <= 4)
    f(std::integral_constant<int, 4>{});
  else
    f(std::integral_constant<int, 8>{});
}

// a programmatic dependent's launch of kernel over grid x block with smem bytes of dynamic shared memory
template <typename F, typename... Args>
void launch_dependent(F* kernel, dim3 grid, int block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(block);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, args...));
}

// Only the short-block kernels exchange value-head and key-head items through global scratch.
int64_t gdn_verify_scratch_bytes(int64_t max_rows, int64_t num_heads, int64_t num_v_heads, int64_t max_tokens) {
  if (max_tokens > kItemT) return 0;
  return max_rows * (num_v_heads * (int64_t)sizeof(VerifyItem) + num_heads * (int64_t)sizeof(KeyHeadItem));
}

// Verify blocks of up to kItemT tokens: the prep kernel per row and key head, then the stream kernel over the items
void verify_items(const Layer& ly, const Step& sp, torch::Tensor scratch, int num_rows, cudaStream_t stream) {
  TORCH_CHECK(sp.R <= kMaxRatio && sp.R * sp.H == sp.HV, "gdn_verify: at most ", kMaxRatio, " value heads per key head");
  TORCH_CHECK(scratch.is_cuda() && scratch.nbytes() >= gdn_verify_scratch_bytes(sp.max_rows, sp.H, sp.HV, kItemT) &&
                  reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 16 == 0,
              "gdn_verify: a scratch of gdn_verify_scratch_bytes");
  TORCH_CHECK(sp.qkvz_row % 2 == 0, "gdn_verify: even qkvz rows (bf16 pairs)");
  auto* items = reinterpret_cast<VerifyItem*>(scratch.data_ptr());
  auto* key_items = reinterpret_cast<KeyHeadItem*>(items + (int64_t)sp.max_rows * sp.HV);
  const int num_items = num_rows * sp.HV;
  launch_dependent(gdn_prep_kernel, dim3(num_rows, sp.H), kPrepPairs * (1 + sp.R), sizeof(PrepSmem<kItemT>), stream,
                   ly, sp, items, key_items);
  const auto stream_kernel = sp.output_scale ? gdn_stream_kernel<true> : gdn_stream_kernel<false>;
  launch_dependent(stream_kernel, dim3(num_items), kThreads, sizeof(StreamSmem), stream, ly, sp,
                   (const VerifyItem*)items, (const KeyHeadItem*)key_items);
}

// One layer's verify core over the step's first num_rows rows: blocks of up to kItemT tokens on the prep and stream
// kernels, longer ones one CTA per row and value head
void gdn_verify(torch::Tensor qkvz, torch::Tensor ba, torch::Tensor out, torch::Tensor conv_w, torch::Tensor a_log,
                torch::Tensor dt_bias, torch::Tensor norm_w, torch::Tensor state, torch::Tensor conv,
                torch::Tensor record, torch::Tensor rows, torch::Tensor slots, torch::Tensor replay,
                torch::Tensor parity, torch::Tensor scratch, int64_t group, int64_t num_rows, int64_t num_heads,
                int64_t block_size, int64_t max_tokens, int64_t record_ba, double scale, double norm_eps,
                bool gate_sigmoid, bool conv_dim_first, const std::optional<at::Tensor>& output_scale) {
  TORCH_CHECK(num_rows >= 0, "gdn_verify: non-negative row count");
  if (num_rows == 0) return;
  TORCH_CHECK(qkvz.is_cuda() && ba.is_cuda() && qkvz.device() == ba.device(),
              "gdn_verify: CUDA qkvz and ba on the same device");
  const at::cuda::OptionalCUDAGuard guard(qkvz.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const Layer ly = make_layer(state, conv, record, conv_w, a_log, dt_bias, norm_w, group, conv_dim_first);
  const int64_t num_v_heads = state.size(1);
  TORCH_CHECK(qkvz.scalar_type() == at::kBFloat16 && ba.scalar_type() == at::kBFloat16 &&
                  qkvz.stride(1) == 1 && ba.stride(1) == 1 && out.is_contiguous(),
              "gdn_verify: bf16 inputs with contiguous rows");
  Step sp = make_step(rows, slots, replay, parity, num_heads, num_v_heads, block_size, record_ba, scale);
  TORCH_CHECK(num_rows <= sp.max_rows, "gdn_verify: num_rows exceeds slot table capacity");
  sp.qkvz = reinterpret_cast<const __nv_bfloat16*>(qkvz.data_ptr());
  sp.ba = reinterpret_cast<const __nv_bfloat16*>(ba.data_ptr());
  TORCH_CHECK(out.device() == qkvz.device() &&
                  out.scalar_type() == (output_scale ? at::kFloat8_e4m3fn : at::kBFloat16),
              "gdn_verify: expected BF16 output or scaled E4M3 output on the projection device");
  TORCH_CHECK(!output_scale || (output_scale->device() == out.device() && output_scale->numel() == 1 &&
                                output_scale->scalar_type() == at::kFloat), "gdn_verify: expected one FP32 scale");
  sp.out = out.data_ptr();
  sp.output_scale = output_scale ? output_scale->data_ptr<float>() : nullptr;
  sp.qkvz_row = qkvz.stride(0);
  sp.ba_row = ba.stride(0);
  sp.norm_eps = norm_eps;
  sp.gate_sigmoid = gate_sigmoid;
  if (max_tokens <= kItemT) {
    verify_items(ly, sp, scratch, num_rows, stream);
    return;
  }
  TORCH_CHECK(max_tokens <= kMaxT, "gdn_verify: blocks of at most ", kMaxT, " tokens");
  auto launch = [&](auto format) {
    constexpr auto kernel = gdn_verify_kernel<kMaxT, decltype(format)::value>;
    set_smem<kernel>(qkvz.get_device(), sizeof(CoreSmem<kMaxT>));
    launch_dependent(kernel, dim3(num_rows, num_v_heads / num_heads, num_heads), kThreads, sizeof(CoreSmem<kMaxT>),
                     stream, ly, sp);
  };
  if (output_scale)
    launch(std::true_type{});
  else
    launch(std::false_type{});
}

// The per-layer descriptors of the flush (built once per KV cache binding): a uint8 tensor of Layer structs
torch::Tensor gdn_layer_table(std::vector<torch::Tensor> states, std::vector<torch::Tensor> convs,
                              std::vector<torch::Tensor> records, std::vector<torch::Tensor> conv_ws,
                              std::vector<torch::Tensor> a_logs, std::vector<torch::Tensor> dt_biases,
                              std::vector<torch::Tensor> norm_ws, std::vector<int64_t> groups, bool conv_dim_first) {
  const size_t n = states.size();
  TORCH_CHECK(n > 0 && convs.size() == n && records.size() == n && conv_ws.size() == n && a_logs.size() == n &&
                  dt_biases.size() == n && norm_ws.size() == n && groups.size() == n,
              "gdn_layer_table: expected non-empty matching layer lists");
  auto host = torch::empty({(int64_t)(n * sizeof(Layer))}, torch::dtype(torch::kUInt8));
  Layer* p = reinterpret_cast<Layer*>(host.data_ptr<uint8_t>());
  for (size_t i = 0; i < n; i++)
    p[i] = make_layer(states[i], convs[i], records[i], conv_ws[i], a_logs[i], dt_biases[i], norm_ws[i], groups[i],
                      conv_dim_first);
  return host.to(states[0].device());
}

// Resolve sampled boundaries before retiring the step's rows and record copies.
void gdn_commit(torch::Tensor layers, torch::Tensor rows, torch::Tensor slots, torch::Tensor replay,
                torch::Tensor parity, torch::Tensor accepted, torch::Tensor idx_mapping, torch::Tensor sampled,
                int64_t num_heads, int64_t num_v_heads, int64_t block_size, int64_t max_tokens, int64_t record_ba,
                double scale, bool may_flush) {
  const int num_rows = idx_mapping.size(0);
  if (num_rows == 0) return;
  TORCH_CHECK(idx_mapping.scalar_type() == at::kLong && accepted.scalar_type() == at::kInt,
              "gdn_commit: int64 idx_mapping and int32 accepted counts");
  TORCH_CHECK(sampled.device() == rows.device() && sampled.dim() == 1 && sampled.size(0) >= num_rows &&
              (sampled.scalar_type() == at::kInt || sampled.scalar_type() == at::kLong),
              "gdn_commit: expected an int32 or int64 sample count for each request on the replay device");
  const SampleCounts counts{sampled.data_ptr(), sampled.stride(0), sampled.scalar_type() == at::kLong};
  const at::cuda::OptionalCUDAGuard guard(rows.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (!may_flush) {
    // A graph reuses this launch with other positions and acceptance counts.
    cudaStreamCaptureStatus capture_status;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    may_flush = capture_status != cudaStreamCaptureStatusNone;
  }
  if (may_flush) {
    TORCH_CHECK(layers.is_cuda() && layers.device() == rows.device() && layers.is_contiguous(),
                "gdn_commit: contiguous CUDA layer table on the replay device");
    const int num_layers = layers.size(0) / sizeof(Layer);
    TORCH_CHECK(num_layers > 0, "gdn_commit: non-empty layer table");
    const Step sp = make_step(rows, slots, replay, parity, num_heads, num_v_heads, block_size, record_ba, scale);
    dispatch_tokens(max_tokens, [&](auto mt) {
      constexpr int MT = decltype(mt)::value;
      set_smem<gdn_flush_kernel<MT>>(rows.get_device(), sizeof(CoreSmem<MT>));
      const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
      const int tiles = std::min<int64_t>(num_layers * num_v_heads, kFlushWaves * sms);
      launch_dependent(gdn_flush_kernel<MT>, dim3(tiles), kThreads, sizeof(CoreSmem<MT>), stream,
                       reinterpret_cast<const Layer*>(layers.data_ptr<uint8_t>()), sp, counts, num_rows, num_layers);
    });
  }
  launch_dependent(replay_commit_kernel, dim3((num_rows + kMetaThreads - 1) / kMetaThreads), kMetaThreads, 0, stream,
                   idx_mapping.data_ptr<int64_t>(), counts, rows.data_ptr<int>(), replay.data_ptr<int>(),
                   parity.data_ptr<int>(), accepted.data_ptr<int>(), num_rows, int(block_size));
}

// The step's rows and slots before the forward
void gdn_replay_meta(torch::Tensor idx_mapping, torch::Tensor query_start, torch::Tensor computed,
                     std::optional<torch::Tensor> is_verify, torch::Tensor state_col, torch::Tensor src_col,
                     torch::Tensor src_off, torch::Tensor accepted, torch::Tensor tables, int64_t table_stride,
                     int64_t num_reqs, int64_t num_rows, int64_t block_size, torch::Tensor rows, torch::Tensor slots) {
  if (num_rows == 0) return;
  TORCH_CHECK(idx_mapping.scalar_type() == at::kLong && query_start.scalar_type() == at::kInt &&
                  computed.scalar_type() == at::kInt && tables.scalar_type() == at::kLong,
              "gdn_replay_meta: int64 idx_mapping and tables, int32 positions");
  const at::cuda::OptionalCUDAGuard guard(rows.device());
  const bool single_group = tables.size(0) == 1;
  const int blocks = single_group ? (num_rows + kMetaThreads - 1) / kMetaThreads : num_rows;
  auto kernel = single_group ? replay_meta_kernel<true> : replay_meta_kernel<false>;
  launch_dependent(kernel, dim3(blocks), single_group ? kMetaThreads : kGroupLanes, 0, at::cuda::getCurrentCUDAStream(),
                   idx_mapping.data_ptr<int64_t>(), query_start.data_ptr<int>(), computed.data_ptr<int>(),
                   is_verify.has_value() ? is_verify->data_ptr<uint8_t>() : nullptr, state_col.data_ptr<int>(),
                   src_col.data_ptr<int>(), src_off.data_ptr<int>(), accepted.data_ptr<int>(), tables.data_ptr<int64_t>(),
                   table_stride, tables.size(0), num_reqs, num_rows, slots.size(1), block_size, rows.data_ptr<int>(),
                   slots.data_ptr<int>());
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def(
      "gdn_verify(Tensor qkvz, Tensor ba, Tensor(a!) out, Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor norm_w, "
      "Tensor(b!) state, Tensor(c!) conv, Tensor(d!) record, Tensor rows, Tensor slots, Tensor replay, Tensor parity, "
      "Tensor(e!) scratch, int group, int num_rows, int num_heads, int block_size, int max_tokens, int record_ba, "
      "float scale, float norm_eps, bool gate_sigmoid, bool conv_dim_first, Tensor? output_scale=None) -> ()");
  m.def("gdn_verify_scratch_bytes(int max_rows, int num_heads, int num_v_heads, int max_tokens=1) -> int");
  m.def(
      "gdn_layer_table(Tensor[] states, Tensor[] convs, Tensor[] records, Tensor[] conv_ws, Tensor[] a_logs, "
      "Tensor[] dt_biases, Tensor[] norm_ws, int[] groups, bool conv_dim_first) -> Tensor");
  m.def(
      "gdn_commit(Tensor layers, Tensor(d!) rows, Tensor slots, Tensor(a!) replay, Tensor(b!) parity, "
      "Tensor(c!) accepted, Tensor idx_mapping, Tensor sampled, int num_heads, int num_v_heads, int block_size, "
      "int max_tokens, int record_ba, float scale, bool may_flush=True) -> ()");
  m.def(
      "gdn_replay_meta(Tensor idx_mapping, Tensor query_start, Tensor computed, Tensor? is_verify, "
      "Tensor(a!) state_col, Tensor(b!) src_col, Tensor(c!) src_off, Tensor(d!) accepted, Tensor tables, "
      "int table_stride, int num_reqs, int num_rows, int block_size, Tensor(e!) rows, Tensor(f!) slots) -> ()");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("gdn_verify", &gdn_verify);
  m.impl("gdn_commit", &gdn_commit);
  m.impl("gdn_replay_meta", &gdn_replay_meta);
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CompositeExplicitAutograd, m) {
  m.impl("gdn_layer_table", &gdn_layer_table);
  m.impl("gdn_verify_scratch_bytes", &gdn_verify_scratch_bytes);
}
