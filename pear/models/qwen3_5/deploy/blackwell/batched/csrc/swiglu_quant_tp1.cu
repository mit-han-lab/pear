#include <ATen/ops/empty.h>
#include <algorithm>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <torch/library.h>
#include <type_traits>

#include "sync.cuh"

extern "C" __device__ float __nv_expf(float);

namespace {

constexpr int kBf16 = 0, kNvfp4 = 2, kCutlassNvfp4 = 5;  // activation format in the TP1 norm and SwiGLU operators
constexpr int kVector = 8;            // BF16 values per aligned vector
constexpr int kVectorBytes = kVector * sizeof(__nv_bfloat16);
constexpr int kIntermediate = 17408;  // checkpoint MLP intermediate dimension
constexpr int kGroup = 16;            // E2M1 values per E4M3 scale
constexpr int kDecodeElements = 4;    // BF16 inputs per lane in a short checkpoint batch
constexpr int kDecodeRows = 48;       // largest batch using four elements per lane
constexpr int kVectorRows = 128;      // largest batch using one aligned vector per lane
constexpr int kPrefillRows = 2048;    // first checkpoint batch assigning multiple NVFP4 strips to a CTA
constexpr int kPrefillStrips = 2;     // column strips per CTA in a long NVFP4 prefill
constexpr int kPrefetchRows = 128;    // prefill rows between a CTA and the first strip it brings into L2
constexpr int kThreads = 128;         // threads per contiguous strip of a row
constexpr int kPrefillThreads = 64;  // threads per strip in a long NVFP4 prefill
constexpr int kAtomRows = 128, kAtomGroups = 4, kWarp = 32;  // tensor-core scale atom
constexpr float kFp4Max = 6.f;        // largest finite E2M1 magnitude

// A contiguous input view can start at either vector boundary of a full quantization group.
template <int elements>
struct alignas(elements < kVector ? elements * sizeof(__nv_bfloat16) : kVectorBytes) Bf16Tile {
  __nv_bfloat162_raw pairs[elements / 2];
};

template <int elements>
struct alignas(elements / 2) PackedCodes {
  static constexpr int kValues = elements < kVector ? elements : kVector;
  using Word = std::conditional_t<kValues == kVector, uint32_t, uint16_t>;
  Word words[elements / kValues];

  __device__ static Word pack(const float2 (&pairs)[kValues / 2]) {
#if defined(__CUDA_ARCH_FEAT_SM103_ALL)
    if constexpr (kValues == kVector) {
      Word word;
      // Four adjacent pairs form one word in increasing column order, low nibble first.
      asm("{ .reg .b8 a,b,c,d; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1; cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;"
          " cvt.rn.satfinite.e2m1x2.f32 c,%6,%5; cvt.rn.satfinite.e2m1x2.f32 d,%8,%7; mov.b32 %0,{a,b,c,d}; }"
          : "=r"(word)
          : "f"(pairs[0].x), "f"(pairs[0].y), "f"(pairs[1].x), "f"(pairs[1].y),
            "f"(pairs[2].x), "f"(pairs[2].y), "f"(pairs[3].x), "f"(pairs[3].y));
      return word;
    }
#endif
    Word word = 0;
#pragma unroll
    for (int i = 0; i < kValues / 2; ++i)
      word |= uint32_t(__nv_cvt_float2_to_fp4x2(pairs[i], __NV_E2M1, cudaRoundNearest)) << (8 * i);
    return word;
  }
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 1030
struct SiluCorrections {
  struct alignas(uint64_t) Entry {
    unsigned gate;
    float quotient;
  };

  // Each gate requiring correction at a normal BF16 rounding boundary has its own slot.
  static constexpr unsigned kSlots = 16, kMultiplier = 0x4a79, kShift = 12;
  Entry entries[kSlots]{};

  consteval SiluCorrections() {
    // Each quotient is the FP32 reference gate / (1 + exp(-gate)) on this device architecture.
    constexpr float2 corrections[] = {
      {0x1.d2p-12f, 0x1.d21a84p-13f}, {-15.0f, -0x1.33ee66p-18f},
      {-22.0f, -0x1.a5b842p-28f}, {-37.5f, -0x1.17b41ap-49f},
      {-40.25f, -0x1.3312e2p-53f}, {-45.0f, -0x1.7c309cp-60f},
      {-46.0f, -0x1.1df1bap-61f}, {-48.0f, -0x1.430c0ep-64f},
      {-55.5f, -0x1.a7189p-75f}, {-56.75f, -0x1.efcbf6p-77f},
      {-65.0f, -0x1.2fd83cp-88f}, {-87.5f, -0x1.2938bap-120f},
      {-88.0f, -0x1.6a9bb8p-121f}, {-88.5f, -0x1.ba5d84p-122f},
    };
    for (const auto& point : corrections) {
      const unsigned gate = __builtin_bit_cast(unsigned, point.x) >> 16;
      auto& entry = entries[slot(gate)];
      if (entry.gate) throw "duplicate SiLU correction slot";
      entry = {gate, point.y};
    }
  }

  __device__ float value(__nv_bfloat16 gate, float estimate) const {
    const unsigned bits = __bfloat16_as_ushort(gate);
    const auto entry = entries[slot(bits)];
    return bits == entry.gate ? entry.quotient : estimate;
  }

 private:
  __host__ __device__ static constexpr unsigned slot(unsigned gate) {
    return (gate * kMultiplier >> kShift) % kSlots;
  }
};

__device__ const SiluCorrections kSiluCorrections{};
#endif

struct SwiGluRow {
  const void* gate_up;
  void* activation;
  uint8_t* scales;
  const float* scale_parameter;
  int columns;  // groups per NVFP4 row or base tiles per BF16 row
  int blocks;   // CTAs per row
  int rows;

  template <int format, int fixed_elements, int strips>
  __device__ void run() const {
    constexpr bool nvfp4 = format != kBf16;
    constexpr int elements = fixed_elements ? fixed_elements : (nvfp4 ? kGroup : kVector);
    static_assert(!fixed_elements || kIntermediate % (kWarp * elements) == 0);
    const int row_tiles = fixed_elements ? kIntermediate / elements : columns;
    const int groups = fixed_elements ? kIntermediate / kGroup : columns;
    constexpr int threads = strips > 1 ? kPrefillThreads : kThreads;
    static_assert(strips == 1 || kIntermediate % (elements * threads) == 0);
    constexpr int block_tiles = threads * strips;
    const int row_blocks = fixed_elements ? (row_tiles + block_tiles - 1) / block_tiles : blocks;
    const int row = blockIdx.x / row_blocks;
    const int first_column = (blockIdx.x % row_blocks) * blockDim.x + threadIdx.x;
    pdl_wait();
    if constexpr (nvfp4) {
      // Padding-only CTAs also release the next grid before clearing scale words.
      pdl_launch_next();
      const int scale_cols = (groups + kAtomGroups - 1) / kAtomGroups * kAtomGroups;
      const int64_t atom = int64_t(blockIdx.x) * (threads / kWarp) + threadIdx.x / kWarp;
      if (rows % kAtomRows && atom < scale_cols / kAtomGroups)
        clear_scale_quartet(atom * kWarp + threadIdx.x % kWarp, scale_cols, rows % kAtomRows);

      if (row >= rows) return;
      if constexpr (!fixed_elements) {
        if (first_column >= groups && first_column < scale_cols)
          scales[scale_index(row, first_column, groups)] = 0;
      }
    }
    if constexpr (strips == 1) {
      if (first_column >= row_tiles) return;
    }

    const float gain = nvfp4 && scale_parameter ? *scale_parameter : 1.f;

    if constexpr (strips > 1) {
      const auto* gate = static_cast<const Bf16Tile<elements>*>(gate_up) + int64_t(row) * row_tiles * 2 + first_column;
      if (row < rows - kPrefetchRows) prefetch_inputs(gate + kPrefetchRows * row_tiles * 2, row_tiles);
      const int strip_stride = row_blocks * threads;
      if (first_column + strip_stride < row_tiles) prefetch_inputs(gate + strip_stride, row_tiles);
    }

    if constexpr (!nvfp4) pdl_launch_next();
#pragma unroll
    for (int strip = 0; strip < strips; ++strip) {
      const int column = first_column + strip * row_blocks * threads;
      if (strip && column >= row_tiles) return;
      store_tile<format, elements>(row, column, row_tiles, groups, gain);
    }
  }

 private:
  __device__ void clear_scale_quartet(int quartet, int scale_cols, int live_rows) const {
    static_assert(kAtomRows == 4 * kWarp && kAtomGroups == sizeof(uint32_t));
    auto* tile = reinterpret_cast<uint4*>(scales + int64_t(rows - live_rows) * scale_cols);
    auto& words = tile[quartet];
    // One lane owns the four swizzled row words at the same offset in consecutive warps.
    const int lane = threadIdx.x % kWarp;
    if (lane >= live_rows) {
      words = make_uint4(0, 0, 0, 0);
    } else if (lane + 2 * kWarp >= live_rows) {
      if (lane + kWarp >= live_rows) words.y = 0;
      auto* upper_words = reinterpret_cast<char*>(&words) + sizeof(uint2);
      __builtin_memset(__builtin_assume_aligned(upper_words, alignof(uint2)), 0, sizeof(uint2));
    } else if (lane + 3 * kWarp >= live_rows) {
      words.w = 0;
    }
  }

  template <int elements>
  __device__ static void prefetch_inputs(const Bf16Tile<elements>* gate, int row_tiles) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gate));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(gate + row_tiles));
  }

  template <int elements>
  __device__ static Bf16Tile<elements> load_tile(const Bf16Tile<elements>* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if constexpr (elements == kGroup) {
      if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0) {
        struct alignas(kVectorBytes) Raw {
          uint64_t words[4];
        } raw;
        asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v4.u64 {%0,%1,%2,%3}, [%4];"
                     : "=l"(raw.words[0]), "=l"(raw.words[1]), "=l"(raw.words[2]), "=l"(raw.words[3])
                     : "l"(ptr));
        return __builtin_bit_cast(Bf16Tile<elements>, raw);
      }
    }
#endif
    return *ptr;
  }

  template <int format, int elements>
  __device__ void store_tile(int row, int column, int row_tiles, int groups, float gain) const {
    const int64_t index = int64_t(row) * row_tiles + column;
    using InputTile = Bf16Tile<elements>;
    const auto* input = static_cast<const InputTile*>(gate_up) + int64_t(row) * row_tiles * 2 + column;
    const auto gate = load_tile(input), up = load_tile(input + row_tiles);
    InputTile product;
#pragma unroll
    for (int i = 0; i < elements / 2; ++i)
      product.pairs[i] = gated_product(gate.pairs[i], up.pairs[i]);

    if constexpr (format != kBf16) {
      store_group<format>(product, row, column, index, gain, groups);
    } else {
      static_cast<InputTile*>(activation)[index] = product;
    }
  }

  __device__ static __nv_bfloat162 gated_product(__nv_bfloat162 gates, __nv_bfloat162 ups) {
    const float2 gate = widen(gates);
    const float2 up = widen(ups);
#if __CUDA_ARCH__ == 1030
    const float2 exponent = __fmul2_rn(gate, make_float2(-CUDART_L2E_F, -CUDART_L2E_F));
    const float2 denominator = __fadd2_rn(make_float2(exp2f(exponent.x), exp2f(exponent.y)), make_float2(1.f, 1.f));
    const float2 silu = multiply(gate, make_float2(reciprocal(denominator.x), reciprocal(denominator.y)));
    const float2 product = multiply(silu, up);

    // Above the negative tail, only three BF16 gates can move a normal product across a rounding boundary.
    constexpr float kNegativeTail = -37.5f, kOverflowGate = -89.f;
    constexpr float kRoundingGates[] = {-15.f, -22.f, 0x1.d2p-12f};
    // Once the exponential overflows, its reciprocal and the approximate reciprocal both vanish.
    const unsigned finite_exp_mask = __hgt2_mask(gates, __float2bfloat162_rn(kOverflowGate));
    const unsigned tail_mask = __hle2_mask(gates, __float2bfloat162_rn(kNegativeTail)) & finite_exp_mask;
    unsigned rounding_mask = 0;
#pragma unroll
    for (const float boundary : kRoundingGates)
      rounding_mask |= __heq2_mask(gates, __float2bfloat162_rn(boundary));

    // Outside the tail, gates with a distinguishable exponential produce a normal product for these up magnitudes.
    constexpr float kSmallUp = 0x1p-64f;
    const unsigned small_up_mask = __hlt2_mask(__habs2(ups), __float2bfloat162_rn(kSmallUp));
    if (tail_mask | rounding_mask | small_up_mask) {
      const bool near_midpoint = at_rounding_boundary(product.x) | at_rounding_boundary(product.y);
      // The approximate reciprocal can flush before the exponential overflows.
      constexpr float kSubnormalGate = -87.f;
      const unsigned flush_mask = __hlt2_mask(gates, __float2bfloat162_rn(kSubnormalGate)) & finite_exp_mask;
      if (near_midpoint || flush_mask) {
        if (is_subnormal(product.x) || is_subnormal(product.y))
          return __float22bfloat162_rn(exact_product(gate, up));
        const float2 quotient = make_float2(kSiluCorrections.value(gates.x, silu.x),
                                            kSiluCorrections.value(gates.y, silu.y));
        return __float22bfloat162_rn(multiply(quotient, up));
      }
    }
    return __float22bfloat162_rn(product);
#else
    return __float22bfloat162_rn(exact_product(gate, up));
#endif
  }

#if __CUDA_ARCH__ == 1030
  __device__ static bool is_subnormal(float value) {
    constexpr unsigned kFirstNormal = 1u << 23;
    return (__float_as_uint(value) & 0x7fffffffu) - 1u < kFirstNormal - 1u;
  }

  __device__ static bool at_rounding_boundary(float product) {
    constexpr unsigned kMidpoint = 1u << 15, kGuardUlps = 1u << 8;  // FP32 ulps around the BF16 rounding bit
    constexpr unsigned kBandMask = 2 * kMidpoint - 2 * kGuardUlps;
    return ((__float_as_uint(product) + kGuardUlps) & kBandMask) == kMidpoint;
  }
#endif

  __device__ __noinline__ static float2 exact_product(float2 gate, float2 up) {
    float2 quotient;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(quotient.x) : "f"(gate.x), "f"(1.f + __nv_expf(-gate.x)));
    asm("div.rn.f32 %0, %1, %2;" : "=f"(quotient.y) : "f"(gate.y), "f"(1.f + __nv_expf(-gate.y)));
    return multiply(quotient, up);
  }

  __device__ static float2 widen(__nv_bfloat162_raw pair) {
    // A BF16 encoding occupies the upper half of its FP32 representation.
    const auto bits = __builtin_bit_cast(uint32_t, pair);
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u));
  }

  __device__ static float2 multiply(float2 left, float2 right) {
    // BF16 subnormals remain observable in both the SiLU quotient and its product with the up projection.
    uint64_t result;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(result)
        : "l"(__builtin_bit_cast(uint64_t, left)), "l"(__builtin_bit_cast(uint64_t, right)));
    return __builtin_bit_cast(float2, result);
  }

  template <int format, int elements>
  __device__ void store_group(const Bf16Tile<elements>& product, int row, int column, int64_t index,
                              float gain, int groups) const {
    constexpr int lanes = kGroup / elements;
    const auto scale = group_scale<format>(product, gain);
    constexpr uint8_t kMagnitudeMask = 0x7f;  // both signed E4M3 zeros have a zero magnitude
    const float factor = (scale.__x & kMagnitudeMask) == 0
        ? 0.f : reciprocal(scale_product<format>(float(scale), reciprocal(gain)));
    using Codes = PackedCodes<elements>;
    Codes codes;
#pragma unroll
    for (int start = 0; start < elements; start += Codes::kValues) {
      float2 pairs[Codes::kValues / 2];
#pragma unroll
      for (int i = 0; i < Codes::kValues; i += 2) {
        const float2 values = widen(product.pairs[(start + i) / 2]);
        if constexpr (format == kCutlassNvfp4)
          pairs[i / 2] = make_float2(scale_product<format>(values.x, factor), scale_product<format>(values.y, factor));
        else
          pairs[i / 2] = __fmul2_rn(values, make_float2(factor, factor));
      }
      codes.words[start / Codes::kValues] = Codes::pack(pairs);
    }
    static_cast<PackedCodes<elements>*>(activation)[index] = codes;

    if (column % lanes == 0) scales[scale_index(row, column / lanes, groups)] = scale.__x;
  }

  template <int format, int elements>
  __device__ static __nv_fp8_e4m3 group_scale(const Bf16Tile<elements>& product, float gain) {
    constexpr int lanes = kGroup / elements;
    if constexpr (format == kCutlassNvfp4) {
      // A numeric lane takes precedence over NaN, while an all-NaN group keeps its unordered scale.
      auto peak = __habs2(product.pairs[0]);
#pragma unroll
      for (int i = 2; i < elements; i += 2) peak = __hmax2(peak, __habs2(product.pairs[i / 2]));
#pragma unroll
      for (int offset = 1; offset < lanes; offset *= 2)
        peak = __hmax2(peak, __shfl_xor_sync(0xffffffffu, peak, offset, lanes));
      const float peak_value = __bfloat162float(__hmax(peak.x, peak.y));
      return __nv_fp8_e4m3(scale_product<format>(gain, scale_product<format>(peak_value, 1.f / kFp4Max)));
    } else {
      __nv_bfloat162 pair_peak = __float2bfloat162_rn(0.f);
#pragma unroll
      for (const auto pair : product.pairs) pair_peak = __hmax2_nan(pair_peak, __habs2(pair));
      // Checkpoint tiles fill whole warps, and each group carries both BF16 peaks through its lane exchanges.
#pragma unroll
      for (int offset = 1; offset < lanes; offset *= 2)
        pair_peak = __hmax2_nan(pair_peak, __shfl_xor_sync(0xffffffffu, pair_peak, offset, lanes));
      const auto peak = __hmax_nan(pair_peak.x, pair_peak.y);
      // Zero times an infinite group peak marks its scale as NaN.
      const float magnitude = __bfloat162float(__hfma(peak, __float2bfloat16_rn(0.f), peak));
      return __nv_fp8_e4m3(gain * (magnitude * reciprocal(kFp4Max)));
    }
  }

  __device__ static int64_t scale_index(int row, int group, int groups) {
    const int group_tiles = (groups + kAtomGroups - 1) / kAtomGroups;
    const int64_t atom = int64_t(row / kAtomRows) * group_tiles + group / kAtomGroups;
    const int swizzled_row = (row % kWarp) * (kAtomRows / kWarp) + (row % kAtomRows) / kWarp;
    return (atom * kAtomRows + swizzled_row) * kAtomGroups + group % kAtomGroups;
  }

  template <int format>
  __device__ static float scale_product(float x, float y) {
    if constexpr (format == kCutlassNvfp4) {
      // Subnormal FP32 gains contribute to CUTLASS scales and codes.
      float value;
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(x), "f"(y));
      return value;
    }
    return x * y;
  }

  __device__ static float reciprocal(float value) {
    float result;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
  }
};

template <int format, int fixed_elements = 0, int strips = 1>
__global__ void swiglu_kernel(SwiGluRow row) {
  row.run<format, fixed_elements, strips>();
}

class SwiGluQuant {
 public:
  using OptionalTensor = std::optional<at::Tensor>;

  static std::tuple<at::Tensor, OptionalTensor> apply(const at::Tensor& gate_up, int64_t mode,
                                                      const OptionalTensor& quant_scale) {
    TORCH_CHECK(gate_up.is_cuda() && gate_up.dim() == 2 && gate_up.scalar_type() == at::kBFloat16 &&
                gate_up.is_contiguous() &&
                reinterpret_cast<uintptr_t>(gate_up.data_ptr()) % alignof(Bf16Tile<kVector>) == 0,
                "expected contiguous, vector-aligned BF16 gate_up[M,2K]");
    TORCH_CHECK(mode == kBf16 || mode == kNvfp4 || mode == kCutlassNvfp4, "SwiGLU supports BF16 and NVFP4");
    const bool is_nvfp4 = mode != kBf16;
    const int64_t rows = gate_up.size(0), width = gate_up.size(1) / 2;
    const bool is_checkpoint_width = width == kIntermediate;
    const int elements = is_nvfp4 || is_checkpoint_width ? kGroup : kVector;
    TORCH_CHECK(width > 0 && width <= INT_MAX && gate_up.size(1) % (2 * elements) == 0,
                "each half of a gate_up row must contain whole tiles");
    const float* scale_parameter = nullptr;
    if (quant_scale) {
      TORCH_CHECK(is_nvfp4 && quant_scale->device() == gate_up.device() &&
                  quant_scale->scalar_type() == at::kFloat && quant_scale->numel() == 1,
                  "expected one FP32 NVFP4 quantization multiplier on the input device");
      scale_parameter = quant_scale->data_ptr<float>();
      TORCH_CHECK(reinterpret_cast<uintptr_t>(scale_parameter) % alignof(float) == 0,
                  "quantization scale must be FP32-aligned");
    }

    const int columns = width / elements;
    const int checkpoint_tile = rows <= kDecodeRows ? kDecodeElements : rows <= kVectorRows ? kVector : kGroup;
    const int row_tiles = is_checkpoint_width ? kIntermediate / checkpoint_tile : columns;
    const bool has_prefill_strips = is_nvfp4 && is_checkpoint_width && rows >= kPrefillRows;
    const int threads = has_prefill_strips ? kPrefillThreads : kThreads;
    const int block_tiles = threads * (has_prefill_strips ? kPrefillStrips : 1);
    const int blocks = (row_tiles + block_tiles - 1) / block_tiles;
    TORCH_CHECK(rows <= INT_MAX / blocks, "SwiGLU grid is too large");
    const c10::cuda::CUDAGuard guard(gate_up.device());
    auto activation = at::empty({rows, is_nvfp4 ? width / 2 : width},
                                gate_up.options().dtype(is_nvfp4 ? at::kByte : at::kBFloat16));
    OptionalTensor scales;
    int64_t grid = rows * blocks;
    if (is_nvfp4) {
      const int64_t scale_rows = (rows + kAtomRows - 1) / kAtomRows * kAtomRows;
      const int scale_cols = (columns + kAtomGroups - 1) / kAtomGroups * kAtomGroups;
      if (rows % kAtomRows) {
        const int warps = threads / kWarp;
        grid = std::max<int64_t>(grid, (scale_cols / kAtomGroups + warps - 1) / warps);
      }
      scales = at::empty({scale_rows, scale_cols}, activation.options());
    }
    if (rows == 0) return {activation, scales};

    SwiGluRow row{gate_up.data_ptr(), activation.data_ptr(), scales ? scales->data_ptr<uint8_t>() : nullptr,
                  scale_parameter, columns, blocks, int(rows)};
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(grid);
    config.blockDim = dim3(threads);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = &attribute;
    config.numAttrs = 1;
    auto kernel = select_kernel<0>(mode);
    if (is_checkpoint_width) {
      if (has_prefill_strips) kernel = select_kernel<kGroup, kPrefillStrips>(mode);
      else if (checkpoint_tile == kDecodeElements) kernel = select_kernel<kDecodeElements>(mode);
      else if (checkpoint_tile == kVector) kernel = select_kernel<kVector>(mode);
      else kernel = select_kernel<kGroup>(mode);
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, row));
    return {activation, scales};
  }

 private:
  using Kernel = void (*)(SwiGluRow);

  template <int elements, int strips = 1>
  static Kernel select_kernel(int64_t mode) {
    if (mode == kCutlassNvfp4) return swiglu_kernel<kCutlassNvfp4, elements, strips>;
    if constexpr (strips == 1) {
      if (mode == kBf16) return swiglu_kernel<kBf16, elements>;
    }
    return swiglu_kernel<kNvfp4, elements, strips>;
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("swiglu_quant_tp1(Tensor gate_up, int mode, Tensor? quant_scale=None) -> (Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) { m.impl("swiglu_quant_tp1", &SwiGluQuant::apply); }
