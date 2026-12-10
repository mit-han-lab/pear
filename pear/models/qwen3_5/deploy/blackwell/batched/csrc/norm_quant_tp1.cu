#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cfloat>
#include <cuda/std/bit>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <torch/library.h>

#include "sync.cuh"

namespace {

enum class Format { Bf16, DynamicFp8, Nvfp4, Fp8Bf16, StaticFp8, CutlassNvfp4 };
enum class Anchor { None, Strided, Aligned };
enum class Input { Generic, Bf16, FourParts, WideFourParts, WideThreeParts, ThreeParts, OnePart, TwoParts,
                   PairedBf16, FirstLayerBf16 };
constexpr int kVector = 8;       // BF16 elements per aligned load
constexpr int kVectors = 2;      // vectors kept across the row reduction per thread
constexpr int kWarp = 32;        // lanes in a reduction warp
constexpr int kMaxThreads = 1024;  // maximum threads in a row CTA
constexpr int kHiddenSize = 5120;  // checkpoint hidden dimension
constexpr int kStreamParts = 4, kThreeParts = 3, kTwoParts = 2;  // specialized stream GEMM split counts
constexpr int kWidePartialRows = 256;  // largest four-way batch using a full FP32 vector per load
constexpr int kAlignedAnchorRows = 2048;  // largest single-output batch using a dedicated vector anchor store
constexpr int kHiddenThreads = kHiddenSize / (kVectors * kVector);
constexpr int kRowBlocks = 2;  // Cluster blocks sharing a checkpoint row's warp sums.
constexpr int kPairedRows = 8, kPairedBf16Rows = 64;  // Largest short verify batch distributed across block pairs.
static_assert(kHiddenThreads % (kWarp * kRowBlocks) == 0);
static_assert(kHiddenSize % (kVectors * kVector * kWarp) == 0);
constexpr int kPrefillRows = 4096;  // first plain-input batch that prefetches BF16 rows
constexpr int kGroup = 16;       // E2M1 elements per scale
constexpr int kAtomRows = 128, kAtomGroups = 4;  // tensor-core scale atom
constexpr int kPairsPerAtom = kAtomRows / 2;  // aligned row-word pairs in a scale atom
constexpr float kFp4Max = 6.f, kFp8Max = 448.f;  // largest finite magnitudes

template <typename T>
struct alignas(16) Vector {
  T values[kVector];
};

struct alignas(sizeof(Vector<float>)) StreamVector {
  Vector<float> tile;
};

struct alignas(kVector) Fp8Vector {
  __nv_fp8x2_e4m3 pairs[kVector / 2];
};

struct alignas(16) Bf16Vector {
  __nv_bfloat162_raw pairs[kVector / 2];

  __device__ static Bf16Vector normalize(const Vector<float>& tile, const Bf16Vector& weights,
                                         float inv_rms) {
    Bf16Vector result;
#pragma unroll
    for (int i = 0; i < kVector; i += 2) {
      const float2 input = make_float2(tile.values[i], tile.values[i + 1]);
      const float2 scale = __fadd2_rn(make_float2(1.f, 1.f), widen(weights.pairs[i / 2]));
      const float2 unit = __fmul2_rn(input, make_float2(inv_rms, inv_rms));
      result.pairs[i / 2] = __float22bfloat162_rn(__fmul2_rn(unit, scale));
    }
    return result;
  }

  __device__ Fp8Vector fp8(float gain) const {
    Fp8Vector result;
#pragma unroll
    for (int i = 0; i < kVector / 2; ++i) {
      // Zero times infinity produces NaN; finite lanes retain their BF16 value and zero sign.
      const auto values = __hfma2(pairs[i], __float2bfloat162_rn(0.f), pairs[i]);
      const float2 pair = widen(values);
      result.pairs[i] = __nv_fp8x2_e4m3(__fmul2_rn(pair, make_float2(gain, gain)));
    }
    return result;
  }

  __device__ float cutlass_peak(unsigned mask) const {
    // CUTLASS ignores NaNs paired with numbers and keeps an all-NaN group unordered.
    auto maxima = __habs2(pairs[0]);
#pragma unroll
    for (int i = 1; i < kVector / 2; ++i) maxima = __hmax2(maxima, __habs2(pairs[i]));
    maxima = __hmax2(maxima, __shfl_xor_sync(mask, maxima, 1));
    return __bfloat162float(__hmax(maxima.x, maxima.y));
  }

  __device__ uint32_t fp4(float factor) const {
    float2 scaled_pairs[kVector / 2];
#pragma unroll
    for (int i = 0; i < kVector; i += 2) {
      scaled_pairs[i / 2] = __fmul2_rn(widen(pairs[i / 2]), make_float2(factor, factor));
    }

    uint32_t codes = 0;
#if defined(__CUDA_ARCH_FEAT_SM103_ALL)
    // The four converted bytes occupy a word in increasing column order.
    asm("{ .reg .b8 a,b,c,d; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1; cvt.rn.satfinite.e2m1x2.f32 b,%4,%3;"
        " cvt.rn.satfinite.e2m1x2.f32 c,%6,%5; cvt.rn.satfinite.e2m1x2.f32 d,%8,%7; mov.b32 %0,{a,b,c,d}; }"
        : "=r"(codes)
        : "f"(scaled_pairs[0].x), "f"(scaled_pairs[0].y), "f"(scaled_pairs[1].x), "f"(scaled_pairs[1].y),
          "f"(scaled_pairs[2].x), "f"(scaled_pairs[2].y), "f"(scaled_pairs[3].x), "f"(scaled_pairs[3].y));
#else
#pragma unroll
    for (int i = 0; i < kVector / 2; ++i)
      codes |= uint32_t(__nv_cvt_float2_to_fp4x2(scaled_pairs[i], __NV_E2M1, cudaRoundNearest)) << (8 * i);
#endif
    return codes;
  }

  __device__ __nv_bfloat162 pair_peaks(__nv_bfloat162 maxima = __float2bfloat162_rn(0.f)) const {
#pragma unroll
    for (const auto pair : pairs) maxima = __hmax2_nan(maxima, __habs2(pair));
    return maxima;
  }

  __device__ Vector<float> expand() const {
    Vector<float> values;
#pragma unroll
    for (int i = 0; i < kVector; i += 2) {
      const float2 pair = widen(pairs[i / 2]);
      values.values[i] = pair.x;
      values.values[i + 1] = pair.y;
    }
    return values;
  }

  __device__ static float2 widen(__nv_bfloat162_raw pair) {
    // A BF16 encoding occupies the upper half of its FP32 representation.
    const auto bits = __builtin_bit_cast(uint32_t, pair);
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u));
  }
};

struct NormRow {
  const void* x;
  const void* residual;
  const Bf16Vector* weight;
  void* residual_out;
  void* activation;
  void* auxiliary;  // block scales, row scales or a second normalized activation
  const float* scale_parameter;
  int vectors;
  int parts;  // zero for BF16 input
  int rows;
  float eps;
  __nv_bfloat16* anchor;
  int64_t anchor_stride;  // BF16 elements between the starts of two anchor rows

  __host__ __device__ static constexpr bool is_nvfp4(Format format) {
    return format == Format::Nvfp4 || format == Format::CutlassNvfp4;
  }

  template <Format format, Input source, Anchor layout, bool has_bf16_residual, bool prefetches_rows>
  __device__ void run() const {
    constexpr Input input = source == Input::FirstLayerBf16 ? Input::Bf16 : source;
    constexpr bool has_anchor = layout != Anchor::None;
#if defined(__CUDA_ARCH_FEAT_SM103_ALL)
    constexpr bool uses_scalar_rounding = input == Input::WideFourParts && format == Format::Bf16 && !has_anchor;
#else
    constexpr bool uses_scalar_rounding = false;
#endif
    constexpr int width = input == Input::Generic ? 0 : kHiddenSize;
    constexpr int max_warps = (width ? kHiddenThreads : kMaxThreads) / kWarp;
    __shared__ __align__(alignof(float2)) float warp_sums[max_warps];
    const int row_vectors = width ? width / kVector : vectors;
    const int threads = width ? width / (kVectors * kVector) : blockDim.x;
    constexpr bool pairs_blocks = input == Input::PairedBf16;
    constexpr int blocks = pairs_blocks ? kRowBlocks : 1;
    const int row = blockIdx.x / blocks;
    const unsigned block_offset = (blockIdx.x % blocks) * (threads / blocks);
    pdl_wait();

    if constexpr (is_nvfp4(format)) {
      // Padding-only CTAs also release the next grid before clearing scale words.
      pdl_launch_next();
      const int groups = row_vectors * kVector / kGroup;
      const int scale_cols = (groups + kAtomGroups - 1) / kAtomGroups * kAtomGroups;
      if (row >= rows) {
        clear_scale_pair((row - rows) * threads + threadIdx.x + block_offset, scale_cols, rows % kAtomRows);
        return;
      }

      for (int group = groups + threadIdx.x + block_offset; group < scale_cols; group += blocks * blockDim.x)
        static_cast<uint8_t*>(auxiliary)[scale_index(row, group, row_vectors)] = 0;
    }

    if constexpr (prefetches_rows) prefetch_inputs<has_bf16_residual>(row);
    // Both live blocks announce their shared arrays before loading and reducing their row halves.
    if constexpr (pairs_blocks) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int64_t base = int64_t(row) * row_vectors;
    Vector<float> tiles[kVectors] = {};
    float gain = 1.f;
    if constexpr (format == Format::StaticFp8 || format == Format::Fp8Bf16) gain = __frcp_rn(*scale_parameter);
    if constexpr (is_nvfp4(format) && width) gain = scale_parameter ? *scale_parameter : 1.f;
    Bf16Vector weight_tiles[kVectors];
    Vector<__nv_bfloat16> anchor_tiles[kVectors];
    float squares = 0.f;
#pragma unroll
    for (int tile = 0; tile < kVectors; ++tile) {
      const int column = threadIdx.x + tile * threads + block_offset;
      if (width == 0 && column >= row_vectors) continue;
      const int64_t index = base + column;
      if constexpr (width) weight_tiles[tile] = weight[column];
      Vector<float> values = load<input, uses_scalar_rounding>(index, row_vectors);
      if constexpr (has_bf16_residual) {
        if (has_anchor || residual)
          values = residual_sum(values, static_cast<const Bf16Vector*>(residual)[index].expand());
        const auto columns = round_residual(values);
        static_cast<Vector<__nv_bfloat16>*>(residual_out)[index] = columns;
        if constexpr (has_anchor) store_anchor<layout>(columns, row, column);
      } else if (has_anchor || (source != Input::FirstLayerBf16 && residual)) {
        const auto skip = static_cast<const Vector<float>*>(residual)[index];
        if constexpr (has_anchor) {
          const auto columns = round_residual(residual_sum(values, skip));
          if constexpr (width) anchor_tiles[tile] = columns;
          else store_strided_anchor(columns, row, column);
        }
#pragma unroll
        for (int i = 0; i < kVector; ++i) values.values[i] += skip.values[i];
      }
      tiles[tile] = values;
    }

    if constexpr (!is_nvfp4(format)) pdl_launch_next();

    // Issue both input loads before the residual stores and the ordered sum of squares.
#pragma unroll
    for (int tile = 0; tile < kVectors; ++tile) {
      const int column = threadIdx.x + tile * threads + block_offset;
      if (width == 0 && column >= row_vectors) continue;
      const auto values = tiles[tile];
      if constexpr (!has_bf16_residual) {
        static_cast<Vector<float>*>(residual_out)[base + column] = values;
        if constexpr (has_anchor && width) store_anchor<layout>(anchor_tiles[tile], row, column);
      }
#pragma unroll
      for (int i = 0; i < kVector; ++i) squares = fmaf(values.values[i], values.values[i], squares);
    }

    constexpr bool has_plain_input = (input == Input::Bf16 || pairs_blocks) && !has_anchor;
    constexpr bool has_split_quant = width && !has_anchor && !has_plain_input &&
                                    input != Input::WideFourParts && format != Format::Bf16;
    constexpr bool uses_full_warp = has_split_quant || (has_plain_input && format == Format::Fp8Bf16);
    constexpr bool has_single_fp8 = has_plain_input && (format == Format::DynamicFp8 || format == Format::StaticFp8);
    constexpr int shuffle_lanes = uses_full_warp ? kWarp :
                                  has_single_fp8 ? cuda::std::bit_ceil(unsigned(max_warps)) : 0;
    const float sum = pairs_blocks ? paired_sum(squares, warp_sums, threadIdx.x + block_offset)
                                  : reduce<false, shuffle_lanes>(squares, warp_sums, threads);
    const float mean = width && !uses_full_warp ? checkpoint_mean(sum) : __fdiv_rn(sum, float(row_vectors * kVector));
    const float inv_rms = rsqrtf(mean + eps);
    Bf16Vector activation_tiles[kVectors];
    auto row_peaks = __float2bfloat162_rn(0.f);
#pragma unroll
    for (int tile = 0; tile < kVectors; ++tile) {
      const int column = threadIdx.x + tile * threads + block_offset;
      if (width == 0 && column >= row_vectors) continue;
      const auto weights = width ? weight_tiles[tile] : weight[column];
      activation_tiles[tile] = Bf16Vector::normalize(tiles[tile], weights, inv_rms);
      if constexpr (format == Format::Bf16 || format == Format::Fp8Bf16) {
        auto* output = static_cast<Bf16Vector*>(format == Format::Bf16 ? activation : auxiliary);
        output[base + column] = activation_tiles[tile];
      }
      if constexpr (format == Format::DynamicFp8) row_peaks = activation_tiles[tile].pair_peaks(row_peaks);
    }

    if constexpr (format != Format::Bf16) {
      if constexpr (format == Format::DynamicFp8) {
        const float peak = __bfloat162float(__hmax_nan(row_peaks.x, row_peaks.y));
        gain = dynamic_gain<max_warps, has_split_quant>(peak, threads);
      }
      if constexpr (is_nvfp4(format) && !width) gain = scale_parameter ? *scale_parameter : 1.f;
#pragma unroll
      for (int tile = 0; tile < kVectors; ++tile) {
        const int column = threadIdx.x + tile * threads + block_offset;
        if (width == 0 && column >= row_vectors) continue;
        const int64_t index = base + column;
        if constexpr (is_nvfp4(format)) {
          store_group_half<format>(activation_tiles[tile], gain, row, column, index, row_vectors);
        } else {
          static_cast<Fp8Vector*>(activation)[index] = activation_tiles[tile].fp8(gain);
        }
      }
    }
  }

  __host__ __device__ static int tail_pair_bits(int live_rows) {
    if (live_rows < kAtomRows / 2) return cuda::std::bit_width(unsigned(kPairsPerAtom - 1));
    const int dead_rows = kAtomRows - live_rows;
    const int lanes = dead_rows < kWarp ? dead_rows : kWarp;
    return cuda::std::bit_width(unsigned(lanes - 1));
  }

 private:
  template <bool has_bf16_residual>
  __device__ void prefetch_inputs(int row) const {
    constexpr int kLookaheadRows = 256;  // rows between the live input and its L2 lookahead
    constexpr int kLineBytes = 128;  // one address per cache line of each BF16 input
    constexpr int kRowVectors = kHiddenSize / kVector;
    const unsigned column = threadIdx.x * (kLineBytes / sizeof(Bf16Vector));
    if (row >= rows - kLookaheadRows || column >= kRowVectors) return;

    const int64_t index = int64_t(row + kLookaheadRows) * kRowVectors + column;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(static_cast<const Bf16Vector*>(x) + index));
    if constexpr (has_bf16_residual) {
      if (residual) asm volatile("prefetch.global.L2 [%0];" :: "l"(static_cast<const Bf16Vector*>(residual) + index));
    }
  }

  __device__ void clear_scale_pair(int index, int scale_cols, int live_rows) const {
    static_assert(kAtomRows == 4 * kWarp && kAtomGroups == sizeof(uint32_t));
    const int bits = tail_pair_bits(live_rows);
    const int atom = index >> bits;
    if (atom >= scale_cols / kAtomGroups) return;

    // In the upper half only odd pairs can contain padding, starting with the lane of the last row.
    if (live_rows >= kAtomRows / 2) {
      const int lane_offset = index & ((1 << bits) - 1);
      index = (atom + 1) * kPairsPerAtom - 1 - 2 * lane_offset;
    }
    auto* pairs = reinterpret_cast<uint2*>(static_cast<uint8_t*>(auxiliary) + int64_t(rows - live_rows) * scale_cols);

    // Adjacent words hold the same lane in two consecutive logical warps.
    const int first_row = (index % kPairsPerAtom) / 2 + (index % 2) * (2 * kWarp);
    if (first_row >= live_rows) pairs[index] = make_uint2(0, 0);
    else if (first_row + kWarp >= live_rows) pairs[index].y = 0;
  }

  __device__ static Vector<float> residual_sum(const Vector<float>& values, const Vector<float>& skip) {
    Vector<float> tile;
#pragma unroll
    for (int i = 0; i < kVector; i += 2) {
      const float2 input = make_float2(values.values[i], values.values[i + 1]);
      const float2 residual = make_float2(skip.values[i], skip.values[i + 1]);
      // BF16 residuals and draft anchors retain subnormal sums through the storage conversion.
      uint64_t sum;
      asm("add.rn.f32x2 %0, %1, %2;" : "=l"(sum)
          : "l"(__builtin_bit_cast(uint64_t, input)), "l"(__builtin_bit_cast(uint64_t, residual)));
      __builtin_memcpy(tile.values + i, &sum, sizeof(sum));
    }

    return tile;
  }

  __device__ static Vector<__nv_bfloat16> round_residual(const Vector<float>& values) {
    Vector<__nv_bfloat16> tile;
#pragma unroll
    for (int i = 0; i < kVector; i += 2) {
      const auto pair = __floats2bfloat162_rn(values.values[i], values.values[i + 1]);
      __builtin_memcpy(tile.values + i, &pair, sizeof(pair));
    }
    return tile;
  }

  template <Anchor layout>
  __device__ void store_anchor(const Vector<__nv_bfloat16>& tile, int row, int column) const {
    if constexpr (layout == Anchor::Aligned) {
      auto* dest = reinterpret_cast<Vector<__nv_bfloat16>*>(anchor + int64_t(row) * anchor_stride);
      dest[column] = tile;
    } else {
      store_strided_anchor(tile, row, column);
    }
  }

  __device__ void store_strided_anchor(const Vector<__nv_bfloat16>& tile, int row, int column) const {
    auto* dest = anchor + int64_t(row) * anchor_stride + column * kVector;
    // Offsets four BF16 elements apart share the same pieces within an eight-element tile.
    const int skew = reinterpret_cast<uintptr_t>(dest) / sizeof(*dest) % kVector;
    if (skew == 0) {
      *reinterpret_cast<Vector<__nv_bfloat16>*>(dest) = tile;
    } else if (skew == kVector / 2) {
      store_pieces<kVector / 2>(dest, tile);
    } else if (skew % 2 == 0) {
      store_pieces<2>(dest, tile);
    } else if (skew % 4 == 1) {
      store_pieces<1>(dest, tile);
    } else {
      store_pieces<3>(dest, tile);
    }
  }

  template <unsigned skew, unsigned start = 0>
  __device__ static void store_pieces(__nv_bfloat16* dest, const Vector<__nv_bfloat16>& tile) {
    constexpr unsigned offset = skew + start;
    constexpr unsigned alignment = offset & -offset;
    constexpr unsigned capacity = cuda::std::bit_floor(kVector - start);
    constexpr unsigned count = alignment < capacity ? alignment : capacity;
    constexpr unsigned bytes = count * sizeof(*dest);
    __builtin_memcpy(__builtin_assume_aligned(dest + start, bytes), tile.values + start, bytes);
    if constexpr (start + count < kVector) store_pieces<skew, start + count>(dest, tile);
  }

  template <Input input, bool uses_scalar_rounding>
  __device__ Vector<float> load(int64_t index, int row_vectors) const {
    Bf16Vector tile;
    Vector<float> values;
    constexpr bool has_wide_parts = input == Input::WideFourParts || input == Input::WideThreeParts;
    constexpr bool has_stream_parts = input != Input::Generic && input != Input::Bf16 && input != Input::PairedBf16;
    if (has_stream_parts || (input == Input::Generic && parts)) {
      const int64_t stride = int64_t(rows) * row_vectors;
      if constexpr (has_stream_parts) {
        constexpr bool has_three_parts = input == Input::ThreeParts || input == Input::WideThreeParts;
        constexpr int count = input == Input::OnePart ? 1 : input == Input::TwoParts ? kTwoParts :
                              has_three_parts ? kThreeParts : kStreamParts;
        Vector<float> tiles[count];
#pragma unroll
        for (int part = 0; part < count; ++part) {
          const int64_t offset = index + part * stride;
          if constexpr (has_wide_parts)
            tiles[part] = static_cast<const StreamVector*>(x)[offset].tile;
          else
            tiles[part] = static_cast<const Vector<float>*>(x)[offset];
        }

        values = sum_parts(tiles, 1, count);
      } else {
        values = sum_parts(static_cast<const Vector<float>*>(x) + index, stride, parts);
      }
      if constexpr (uses_scalar_rounding) {
#pragma unroll
        for (float& value : values.values) value = __bfloat162float(__float2bfloat16_rn(value));
        return values;
      } else {
#pragma unroll
        for (int i = 0; i < kVector; i += 2)
          tile.pairs[i / 2] = __floats2bfloat162_rn(values.values[i], values.values[i + 1]);
      }
    } else {
      tile = static_cast<const Bf16Vector*>(x)[index];
    }

    return tile.expand();
  }

  __device__ static Vector<float> sum_parts(const Vector<float>* partials, int64_t stride, int count) {
    Vector<float> sum = partials[0];

    for (int part = 1; part < count; ++part) {
      const Vector<float> tile = partials[part * stride];
#pragma unroll
      for (int i = 0; i < kVector; ++i) sum.values[i] += tile.values[i];
    }
    return sum;
  }

  template <int max_warps, bool uses_division>
  __device__ float dynamic_gain(float row_max, int threads) const {
    // A warp can publish its peak while another warp still reads the row's sums.
    __shared__ float warp_peaks[max_warps];
    const float peak = reduce<true>(row_max, warp_peaks, threads);
    const float divisor = uses_division ? __fdiv_rn(peak, kFp8Max) : fp8_scale(peak);
    const float finite_scale = peak == 0.f ? 1.f : fmaxf(divisor, FLT_MIN);
    const float scale = isfinite(peak) ? finite_scale : CUDART_NAN_F;
    if (threadIdx.x == 0) static_cast<float*>(auxiliary)[blockIdx.x] = scale;
#if __CUDA_ARCH__ == 1030
    if constexpr (uses_division) return __frcp_rn(scale);
    // The finite scale and its reciprocal are normal throughout the BF16 peak range.
    const float estimate = reciprocal(scale);
    const float remainder = __fmaf_rn(-scale, estimate, 1.f);
    return __fmaf_rn(estimate, remainder, estimate);
#else
    return __frcp_rn(scale);
#endif
  }

  template <Format format>
  __device__ void store_group_half(const Bf16Vector& tile, float gain, int row, int column, int64_t index,
                                   int row_vectors) const {
    // Whole warps share one participation mask; ragged warps still contain complete NVFP4 lane pairs.
    const unsigned mask = row_vectors % kWarp == 0 ? 0xffffffffu : 3u << ((threadIdx.x % kWarp) & ~1u);
    float magnitude;
    if constexpr (format == Format::CutlassNvfp4) {
      magnitude = product<format>(gain, product<format>(tile.cutlass_peak(mask), 1.f / kFp4Max));
    } else {
      const auto local_peaks = tile.pair_peaks();
      const auto group_peaks = __hmax2_nan(local_peaks, __shfl_xor_sync(mask, local_peaks, 1));
      const auto peak = __hmax_nan(group_peaks.x, group_peaks.y);
      // Zero times an infinite group peak marks its scale as NaN.
      const float peak_value = __bfloat162float(__hfma(peak, __float2bfloat16_rn(0.f), peak));
      magnitude = gain * (peak_value * reciprocal(kFp4Max));
    }
    const __nv_fp8_e4m3 scale(magnitude);
    constexpr uint8_t kMagnitudeMask = 0x7f;  // both signed E4M3 zeros have a zero magnitude
    const float factor = (scale.__x & kMagnitudeMask) == 0
        ? 0.f : reciprocal(product<format>(float(scale), reciprocal(gain)));
    if constexpr (format == Format::CutlassNvfp4) {
      uint32_t codes = 0;
#pragma unroll
      for (int i = 0; i < kVector; i += 2) {
        const float2 values = __bfloat1622float2(tile.pairs[i / 2]);
        const float2 pair = make_float2(product<format>(values.x, factor), product<format>(values.y, factor));
        codes |= uint32_t(__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest)) << (4 * i);
      }
      static_cast<uint32_t*>(activation)[index] = codes;
    } else {
      static_cast<uint32_t*>(activation)[index] = tile.fp4(factor);
    }

    if (column % 2 == 0) static_cast<uint8_t*>(auxiliary)[scale_index(row, column / 2, row_vectors)] = scale.__x;
  }

  __device__ static int64_t scale_index(int row, int group, int row_vectors) {
    const int group_tiles = (row_vectors * kVector / kGroup + kAtomGroups - 1) / kAtomGroups;
    const int64_t atom = int64_t(row / kAtomRows) * group_tiles + group / kAtomGroups;
    const int swizzled_row = (row % kWarp) * (kAtomRows / kWarp) + (row % kAtomRows) / kWarp;
    return (atom * kAtomRows + swizzled_row) * kAtomGroups + group % kAtomGroups;
  }

  __device__ static float paired_sum(float value, float* partials, unsigned row_thread) {
    const float warp_sum = reduce_warp<false>(value);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (threadIdx.x % kWarp == 0) {
      float* slot = partials + row_thread / kWarp;
      *slot = warp_sum;
      const unsigned address = __cvta_generic_to_shared(slot);
      const unsigned peer = (blockIdx.x % kRowBlocks) ^ 1;
      asm volatile("{ .reg .b32 dest; mapa.shared::cluster.u32 dest, %0, %1; "
                   "st.shared::cluster.f32 [dest], %2; }" :: "r"(address), "r"(peer), "f"(warp_sum) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");

    const auto sum = sum_pairs<kHiddenThreads / (2 * kWarp)>(partials);
    return sum.x + sum.y;
  }

  template <bool maximum, int shuffle_lanes = 0, int max_warps>
  __device__ static float reduce(float value, float (&partials)[max_warps], int threads) {
    const int lane = threadIdx.x % kWarp;
    value = reduce_warp<maximum>(value);
    if (threads == kWarp) return value;

    if (lane == 0) partials[threadIdx.x / kWarp] = value;
    __syncthreads();
    if constexpr (!maximum && !shuffle_lanes && max_warps == kHiddenThreads / kWarp) {
      static_assert(max_warps % 2 == 0);
      // Each lane folds adjacent pairs of warp sums in the same order as the descending XOR exchanges.
      const auto sum = sum_pairs<max_warps / 2>(partials);
      return sum.x + sum.y;
    }
    // Shorter trees repeat within the warp so every lane receives the row sum.
    constexpr int lanes = shuffle_lanes ? shuffle_lanes : kWarp;
    const int source = lane % lanes;
    return reduce_warp<maximum, lanes>(source < threads / kWarp ? partials[source] : 0.f);
  }

  template <int count, int index = 0, int stride = 1>
  __device__ static float2 sum_pairs(const float* partials) {
    if constexpr (index + stride >= count) {
      float2 pair;
      __builtin_memcpy(&pair, partials + 2 * index, sizeof(pair));
      return pair;
    } else {
      return __fadd2_rn(sum_pairs<count, index, stride * 2>(partials),
                        sum_pairs<count, index + stride, stride * 2>(partials));
    }
  }

  template <bool maximum, int lanes = kWarp>
  __device__ static float reduce_warp(float value) {
    if constexpr (maximum) {
      // Absolute BF16 peaks sort by their unsigned bits, with nonfinite values above every finite peak.
      return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(value)));
    } else {
#pragma unroll
      for (int offset = lanes / 2; offset; offset /= 2) value += __shfl_xor_sync(0xffffffffu, value, offset);
      return value;
    }
  }

  template <Format format>
  __device__ static float product(float x, float y) {
    if constexpr (format == Format::CutlassNvfp4) {
      // The CUTLASS converter retains FP32 subnormals in its scale and code products.
      float value;
      asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(x), "f"(y));
      return value;
    }
    return x * y;
  }

  __device__ static float checkpoint_mean(float sum) {
    constexpr int scale = kHiddenSize & -kHiddenSize;
    constexpr int divisor = kHiddenSize / scale;
    constexpr int pieces = 16;  // the leading fifteen sixteenths of the reciprocal are exact
    static_assert(divisor == 5 && scale >= pieces && (pieces - 1) % divisor == 0);
    constexpr float head = float((pieces - 1) / divisor) / pieces;
    constexpr float tail = 1.f / (divisor * pieces);

    // For a normal quotient the tail's rounding error is below the one-tenth-ulp midpoint gap for division by five.
    // Scaling by the power of two last keeps the tail normal whenever the quotient is normal.
    return __fmul_rn(__fmaf_rn(sum, head, __fmul_rn(sum, tail)), 1.f / scale);
  }

  __device__ static float fp8_scale(float peak) {
    constexpr int denominator = 1 << 14;  // denominator of a dyadic upper bound on the reciprocal
    constexpr int divisor = int(kFp8Max);
    constexpr int numerator = (denominator + divisor - 1) / divisor;
    constexpr float head = float(numerator) / denominator;
    constexpr float tail = float(denominator - numerator * divisor) / (denominator * divisor);

    // For a normal quotient the head product is exact for BF16 peaks.
    // The tail error is smaller than the one-fourteenth-ulp midpoint gap for division by seven.
    return __fmaf_rn(peak, tail, __fmul_rn(peak, head));
  }

  __device__ static float reciprocal(float value) {
    float result;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
  }
};

template <Format format, Input input, Anchor layout, bool has_bf16_residual, bool prefetches_rows = false>
__global__ void __launch_bounds__(input == Input::Generic ? kMaxThreads :
    input == Input::PairedBf16 ? kHiddenThreads / kRowBlocks : kHiddenThreads) norm_kernel(NormRow row) {
  row.run<format, input, layout, has_bf16_residual, prefetches_rows>();
}

class NormQuant {
 public:
  using OptionalTensor = std::optional<at::Tensor>;

  static std::tuple<at::Tensor, at::Tensor, OptionalTensor> apply(
      const at::Tensor& x, const OptionalTensor& residual, const at::Tensor& weight, double eps,
      int64_t mode, const OptionalTensor& quant_scale, std::optional<at::ScalarType> residual_dtype) {
    return launch(x, residual, weight, eps, output_format(mode, quant_scale), quant_scale, std::nullopt, std::nullopt,
                  residual_dtype);
  }

  static std::tuple<at::Tensor, at::Tensor, OptionalTensor> anchored(
      const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps,
      int64_t mode, const OptionalTensor& quant_scale, at::Tensor anchor) {
    return launch(x, residual, weight, eps, output_format(mode, quant_scale), quant_scale, anchor);
  }

  static std::tuple<at::Tensor, at::Tensor, OptionalTensor, at::Tensor> with_anchor(
      const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps,
      int64_t mode, const OptionalTensor& quant_scale) {
    auto anchor = at::empty(residual.sizes(), weight.options());
    auto [activation, residual_out, scales] = anchored(x, residual, weight, eps, mode, quant_scale, anchor);
    return {activation, residual_out, scales, anchor};
  }

  static at::Tensor final_out(const at::Tensor& x, const OptionalTensor& residual, const at::Tensor& weight,
                              double eps, at::Tensor output) {
    TORCH_CHECK(x.dim() >= 2 && output.sizes() == x.sizes().slice(x.dim() - 2),
                "expected final norm output matching the hidden rows");
    check_tensor(output, x, at::kBFloat16);

    return std::get<1>(launch(x, residual, weight, eps, Format::Bf16, std::nullopt, std::nullopt, output));
  }

  static std::tuple<at::Tensor, at::Tensor, at::Tensor> fp8_bf16(
      const at::Tensor& x, const OptionalTensor& residual, const at::Tensor& weight, double eps,
      const at::Tensor& quant_scale, std::optional<at::ScalarType> residual_dtype) {
    auto [codes, residual_out, normalized] = launch(x, residual, weight, eps, Format::Fp8Bf16, quant_scale,
                                                    std::nullopt, std::nullopt, residual_dtype);
    return {codes, residual_out, *normalized};
  }

  static std::tuple<at::Tensor, at::Tensor, at::Tensor> fp8_bf16_anchored(
      const at::Tensor& x, const at::Tensor& residual, const at::Tensor& weight, double eps,
      const at::Tensor& quant_scale, at::Tensor anchor) {
    auto [codes, residual_out, normalized] = launch(x, residual, weight, eps, Format::Fp8Bf16, quant_scale, anchor);
    return {codes, residual_out, *normalized};
  }

 private:
  using Kernel = void (*)(NormRow);

  static std::tuple<at::Tensor, at::Tensor, OptionalTensor> launch(
      const at::Tensor& x, const OptionalTensor& residual, const at::Tensor& weight, double eps,
      Format format, const OptionalTensor& quant_scale, const OptionalTensor& anchor = std::nullopt,
      const OptionalTensor& destination = std::nullopt, std::optional<at::ScalarType> residual_dtype = std::nullopt) {
    const bool has_parts = x.dim() == 3;
    const bool has_group_scales = NormRow::is_nvfp4(format);
    TORCH_CHECK(x.is_cuda() && (x.dim() == 2 || has_parts), "expected x[M,H] or partials[S,M,H]");
    const int64_t rows = x.size(-2), width = x.size(-1);
    TORCH_CHECK(rows <= INT_MAX && width > 0 && width <= kMaxThreads * kVectors * kVector &&
                width % kVector == 0, "unsupported norm row dimensions");
    TORCH_CHECK(!has_parts || (x.size(0) > 0 && x.size(0) <= INT_MAX), "expected at least one split-K partial");
    TORCH_CHECK(!has_group_scales || width % kGroup == 0, "NVFP4 requires whole scale groups");
    check_tensor(x, x, has_parts ? at::kFloat : at::kBFloat16);
    check_tensor(weight, x, at::kBFloat16);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == width, "expected weight[H]");
    const auto storage_dtype = residual_dtype.value_or(residual ? residual->scalar_type() : at::kFloat);
    TORCH_CHECK(storage_dtype == at::kFloat || storage_dtype == at::kBFloat16, "expected BF16 or FP32 residual storage");
    if (residual) {
      check_tensor(*residual, x, storage_dtype);
      TORCH_CHECK(residual->dim() == 2 && residual->size(0) == rows && residual->size(1) == width,
                  "expected residual[M,H]");
    }
    const float* scale_parameter = nullptr;
    if (quant_scale) {
      TORCH_CHECK(format != Format::Bf16 && quant_scale->device() == x.device() &&
                  quant_scale->scalar_type() == at::kFloat && quant_scale->numel() == 1,
                  "expected one FP32 quantization scale on the input device");
      scale_parameter = quant_scale->data_ptr<float>();
      TORCH_CHECK(reinterpret_cast<uintptr_t>(scale_parameter) % alignof(float) == 0,
                  "quantization scale must be FP32-aligned");
    }

    __nv_bfloat16* anchor_data = nullptr;
    if (anchor) {
      TORCH_CHECK(anchor->device() == x.device() && anchor->scalar_type() == at::kBFloat16 &&
                  anchor->sizes() == x.sizes().slice(x.dim() - 2) && anchor->stride(1) == 1 &&
                  anchor->stride(0) >= width, "expected disjoint BF16 anchor columns matching the hidden rows");
      anchor_data = static_cast<__nv_bfloat16*>(anchor->data_ptr());
      TORCH_CHECK(reinterpret_cast<uintptr_t>(anchor_data) % alignof(__nv_bfloat16) == 0,
                  "anchor must be BF16-aligned");
    }

    const auto& output = anchor ? anchor : destination;
    if (output) {
      check_disjoint(*output, x);
      check_disjoint(*output, weight);
      if (residual) check_disjoint(*output, *residual);
      if (quant_scale) check_disjoint(*output, *quant_scale);
    }

    const c10::cuda::CUDAGuard guard(x.device());
    const auto dtype = has_group_scales ? at::kByte
                       : format == Format::Bf16 ? at::kBFloat16 : at::kFloat8_e4m3fn;
    auto activation = destination ? *destination
                                  : at::empty({rows, has_group_scales ? width / 2 : width},
                                              x.options().dtype(dtype));
    auto residual_out = at::empty({rows, width}, x.options().dtype(storage_dtype));
    OptionalTensor auxiliary;
    if (format == Format::Fp8Bf16) auxiliary = at::empty({rows, width}, x.options().dtype(at::kBFloat16));
    if (format == Format::DynamicFp8) auxiliary = at::empty({rows, 1}, x.options().dtype(at::kFloat));
    if (has_group_scales) {
      const int64_t scale_rows = (rows + kAtomRows - 1) / kAtomRows * kAtomRows;
      const int64_t groups = width / kGroup;
      const int64_t scale_cols = (groups + kAtomGroups - 1) / kAtomGroups * kAtomGroups;
      TORCH_CHECK(scale_rows <= INT_MAX, "NVFP4 scale grid is too large");
      auxiliary = at::empty({scale_rows, scale_cols}, activation.options());
    }
    if (rows == 0) return {activation, residual_out, auxiliary};

    const int vectors = width / kVector;
    NormRow row{x.data_ptr(), residual ? residual->data_ptr() : nullptr,
                static_cast<const Bf16Vector*>(weight.data_ptr()),
                residual_out.data_ptr(), activation.data_ptr(),
                auxiliary ? auxiliary->data_ptr() : nullptr,
                scale_parameter, vectors, has_parts ? int(x.size(0)) : 0, int(rows), float(eps),
                anchor_data, anchor ? anchor->stride(0) : 0};
    cudaLaunchAttribute attributes[2]{};
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    const int threads = (vectors + kVectors * kWarp - 1) / (kVectors * kWarp) * kWarp;
    const bool pairs_blocks = !has_parts && !anchor && width == kHiddenSize &&
                              ((has_group_scales && rows <= kPairedRows) ||
                               (format == Format::Bf16 && rows <= kPairedBf16Rows));
    const int blocks = pairs_blocks ? kRowBlocks : 1;
    const int tail_pairs = has_group_scales && rows % kAtomRows
                           ? (auxiliary->size(1) / kAtomGroups) << NormRow::tail_pair_bits(rows % kAtomRows) : 0;
    config.gridDim = dim3(blocks * (rows + (tail_pairs + threads - 1) / threads));
    config.blockDim = dim3(threads / blocks);
    config.stream = c10::cuda::getCurrentCUDAStream();
    config.attrs = attributes;
    config.numAttrs = 1;
    const bool has_bf16_residual = storage_dtype == at::kBFloat16;
    Kernel kernel;
    if (pairs_blocks) {
      attributes[1].id = cudaLaunchAttributeClusterDimension;
      attributes[1].val.clusterDim = {kRowBlocks, 1, 1};
      ++config.numAttrs;
      if (format == Format::Bf16) kernel = plain_pair<Format::Bf16>(has_bf16_residual);
      else if (format == Format::Nvfp4) kernel = plain_pair<Format::Nvfp4>(has_bf16_residual);
      else kernel = plain_pair<Format::CutlassNvfp4>(has_bf16_residual);
    } else {
      kernel = anchor ? select_input<Anchor::Strided>(row, format, has_bf16_residual)
                      : select_input<Anchor::None>(row, format, has_bf16_residual);
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, row));
    return {activation, residual_out, auxiliary};
  }

  template <Format format>
  static Kernel plain_pair(bool has_bf16_residual) {
    return has_bf16_residual ? norm_kernel<format, Input::PairedBf16, Anchor::None, true>
                             : norm_kernel<format, Input::PairedBf16, Anchor::None, false>;
  }

  template <Anchor layout>
  static Kernel select_input(const NormRow& row, Format format, bool has_bf16_residual) {
    if (row.vectors * kVector == kHiddenSize) {
      if (!row.parts) {
        if constexpr (layout != Anchor::None) {
          if ((format == Format::Fp8Bf16 || row.rows <= kAlignedAnchorRows) &&
              reinterpret_cast<uintptr_t>(row.anchor) % alignof(Bf16Vector) == 0 &&
              (row.rows == 1 || row.anchor_stride % kVector == 0))
            return select_kernel<Input::Bf16, Anchor::Aligned>(format, has_bf16_residual);
        } else if (row.rows >= kPrefillRows) {
          if (has_bf16_residual) return select_format<Input::Bf16, layout, true, true>(format);
          if (!row.residual) {
            if (format == Format::DynamicFp8)
              return norm_kernel<Format::DynamicFp8, Input::Bf16, layout, false, true>;
            if (format == Format::CutlassNvfp4)
              return norm_kernel<Format::CutlassNvfp4, Input::FirstLayerBf16, layout, false, true>;
            if (format == Format::Nvfp4)
              return norm_kernel<Format::Nvfp4, Input::FirstLayerBf16, layout, false, true>;
          }
        }
        return select_kernel<Input::Bf16, layout>(format, has_bf16_residual);
      }
      if (row.parts == 1) return select_kernel<Input::OnePart, layout>(format, has_bf16_residual);
      if (row.parts == kTwoParts) return select_kernel<Input::TwoParts, layout>(format, has_bf16_residual);
      const bool has_wide_loads = reinterpret_cast<uintptr_t>(row.x) % alignof(StreamVector) == 0;
      if (row.parts == kThreeParts) {
        if (has_wide_loads) return select_kernel<Input::WideThreeParts, layout>(format, has_bf16_residual);
        return select_kernel<Input::ThreeParts, layout>(format, has_bf16_residual);
      }
      if (row.parts == kStreamParts) {
        if (has_wide_loads && row.rows <= kWidePartialRows)
          return select_kernel<Input::WideFourParts, layout>(format, has_bf16_residual);
        return select_kernel<Input::FourParts, layout>(format, has_bf16_residual);
      }
    }
    return select_kernel<Input::Generic, layout>(format, has_bf16_residual);
  }

  template <Input input, Anchor layout>
  static Kernel select_kernel(Format format, bool has_bf16_residual) {
    return has_bf16_residual ? select_format<input, layout, true>(format) : select_format<input, layout, false>(format);
  }

  template <Input input, Anchor layout, bool has_bf16_residual, bool prefetches_rows = false>
  static Kernel select_format(Format format) {
    switch (format) {
      case Format::Bf16:
        return norm_kernel<Format::Bf16, input, layout, has_bf16_residual, prefetches_rows>;
      case Format::DynamicFp8:
        return norm_kernel<Format::DynamicFp8, input, layout, has_bf16_residual, prefetches_rows>;
      case Format::StaticFp8:
        return norm_kernel<Format::StaticFp8, input, layout, has_bf16_residual, prefetches_rows>;
      case Format::CutlassNvfp4:
        return norm_kernel<Format::CutlassNvfp4, input, layout, has_bf16_residual, prefetches_rows>;
      case Format::Nvfp4:
        return norm_kernel<Format::Nvfp4, input, layout, has_bf16_residual, prefetches_rows>;
      case Format::Fp8Bf16:
        return norm_kernel<Format::Fp8Bf16, input, layout, has_bf16_residual, prefetches_rows>;
    }
    TORCH_INTERNAL_ASSERT(false, "invalid norm format");
  }

  static Format output_format(int64_t mode, const OptionalTensor& quant_scale) {
    TORCH_CHECK((mode >= int(Format::Bf16) && mode <= int(Format::Nvfp4)) || mode == int(Format::CutlassNvfp4),
                "unknown activation format");
    const auto format = static_cast<Format>(mode);
    return format == Format::DynamicFp8 && quant_scale ? Format::StaticFp8 : format;
  }

  static void check_disjoint(const at::Tensor& output, const at::Tensor& input) {
    if (!output.numel()) return;
    const auto base = reinterpret_cast<uintptr_t>(output.data_ptr());
    const auto begin = reinterpret_cast<uintptr_t>(input.data_ptr());
    const auto end = begin + input.nbytes();
    const auto width = output.size(1) * sizeof(__nv_bfloat16);
    const auto stride = output.size(0) == 1 ? width : output.stride(0) * sizeof(__nv_bfloat16);
    if (end <= base || begin >= base + (output.size(0) - 1) * stride + width) return;

    // Separate tensor storages can wrap the same device addresses.
    const auto offset = begin > base ? begin - base : 0;
    const auto row = offset / stride + (offset % stride >= width);
    TORCH_CHECK(end <= base + row * stride, "output must not overlap norm inputs");
  }

  static void check_tensor(const at::Tensor& tensor, const at::Tensor& x, at::ScalarType dtype) {
    TORCH_CHECK(tensor.device() == x.device() && tensor.scalar_type() == dtype && tensor.is_contiguous() &&
                reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(Vector<float>) == 0,
                "expected a contiguous, vector-aligned tensor of the required dtype on the input device");
  }
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(pear_deploy_blackwell_tp1, m) {
  m.def("norm_quant_tp1(Tensor x, Tensor? residual, Tensor weight, float eps, int mode, "
        "Tensor? quant_scale=None, ScalarType? residual_dtype=None) -> (Tensor, Tensor, Tensor?)");
  m.def("norm_quant_anchor_tp1.functional(Tensor x, Tensor residual, Tensor weight, float eps, int mode, "
        "Tensor? quant_scale) -> (Tensor, Tensor, Tensor?, Tensor)");
  m.def("norm_quant_anchor_tp1(Tensor x, Tensor residual, Tensor weight, float eps, int mode, Tensor? quant_scale, "
        "Tensor(a!) anchor) -> (Tensor, Tensor, Tensor?)");
  m.def("norm_quant_fp8_bf16_anchor_tp1(Tensor x, Tensor residual, Tensor weight, float eps, Tensor quant_scale, "
        "Tensor(a!) anchor) -> (Tensor, Tensor, Tensor)");
  m.def("final_norm_out(Tensor x, Tensor? residual, Tensor weight, float eps, Tensor(a!) output) -> Tensor");
  m.def("norm_quant_fp8_bf16_tp1(Tensor x, Tensor? residual, Tensor weight, float eps, Tensor quant_scale,"
        " ScalarType? residual_dtype=None)"
        " -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(pear_deploy_blackwell_tp1, CUDA, m) {
  m.impl("norm_quant_tp1", &NormQuant::apply);
  m.impl("norm_quant_anchor_tp1.functional", &NormQuant::with_anchor);
  m.impl("norm_quant_anchor_tp1", &NormQuant::anchored);
  m.impl("norm_quant_fp8_bf16_anchor_tp1", &NormQuant::fp8_bf16_anchored);
  m.impl("final_norm_out", &NormQuant::final_out);
  m.impl("norm_quant_fp8_bf16_tp1", &NormQuant::fp8_bf16);
}
