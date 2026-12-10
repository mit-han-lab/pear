#pragma once

#include <ATen/core/Tensor.h>
#include <cuda_bf16.h>
#include <cuda/std/bit>

namespace {

constexpr int kWidth = 128;  // Channels per draft attention head.
constexpr int kVector = 8;   // BF16 channels in an aligned load.
constexpr int kLanes = kWidth / (2 * kVector);
constexpr int kHeadVectors = 2 * kLanes;

struct alignas(16) HeadVector {
  __nv_bfloat16 values[kVector];

  template <typename Channels>
  __device__ static void rotate(Channels input, Channels weights, Channels cache,
                                HeadVector& low, HeadVector& high, float epsilon) {
    const auto first = input[0], second = input[kLanes];
    const auto first_weight = weights[0], second_weight = weights[kLanes];
    const auto cosine = cache[0], sine = cache[kLanes];
    float2 sums = make_float2(0.f, 0.f);
#pragma unroll
    for (int i = 0; i < kVector; ++i) {
      const float2 channels = make_float2(__bfloat162float(first.values[i]), __bfloat162float(second.values[i]));
      sums = multiply_add(channels, channels, sums);
    }

    // Each half of the head uses the normalization's vector reduction before their sums meet.
    const unsigned mask = ((1u << kLanes) - 1) << ((threadIdx.x % warpSize) / kLanes * kLanes);
    float first_sum = sums.x, second_sum = sums.y;
#pragma unroll
    for (int offset = 1; offset < kLanes; offset *= 2) {
      first_sum = add(first_sum, __shfl_down_sync(mask, first_sum, offset, kLanes));
      second_sum = add(second_sum, __shfl_down_sync(mask, second_sum, offset, kLanes));
    }
    const float squares = __shfl_sync(mask, add(first_sum, second_sum), 0, kLanes);
    const float variance = __fmaf_ieee_rn(squares, 1.f / kWidth, epsilon);
    float inv_rms;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv_rms) : "f"(variance));

    const float2 inverse = make_float2(inv_rms, inv_rms);
#pragma unroll
    for (int i = 0; i < kVector; i += 2) {
      const float2 first_norm = product(product(first.pair(i), inverse), first_weight.pair(i));
      const float2 second_norm = product(product(second.pair(i), inverse), second_weight.pair(i));
      const float2 x = __bfloat1622float2(__float22bfloat162_rn(first_norm));
      const float2 y = __bfloat1622float2(__float22bfloat162_rn(second_norm));
      const float2 cos = cosine.pair(i), sin = sine.pair(i);
      const float2 cross = product(y, sin);
      const auto negative_cross = cuda::std::bit_cast<float2>(cuda::std::bit_cast<Bits>(cross) ^ kSignBits);
      low.store(i, multiply_add(x, cos, negative_cross));
      high.store(i, multiply_add(x, sin, product(y, cos)));
    }
  }

 private:
  using Bits = unsigned long long;
  static constexpr Bits kSignBits = 0x8000000080000000ull;  // Negate both cross terms without flushing subnormals.

  __device__ float2 pair(int i) const {
    return __bfloat1622float2(__halves2bfloat162(values[i], values[i + 1]));
  }

  __device__ void store(int i, float2 channels) {
    const auto pair = __float22bfloat162_rn(channels);
    values[i] = pair.x;
    values[i + 1] = pair.y;
  }

  // The packed operations preserve subnormals in both channels under the worker's fast-math flags.
  __device__ static float2 product(float2 x, float2 y) {
    Bits result;
    asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(result) : "l"(cuda::std::bit_cast<Bits>(x)),
        "l"(cuda::std::bit_cast<Bits>(y)));
    return cuda::std::bit_cast<float2>(result);
  }

  __device__ static float2 multiply_add(float2 x, float2 y, float2 sum) {
    Bits result;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(result) : "l"(cuda::std::bit_cast<Bits>(x)),
        "l"(cuda::std::bit_cast<Bits>(y)), "l"(cuda::std::bit_cast<Bits>(sum)));
    return cuda::std::bit_cast<float2>(result);
  }

  __device__ static float add(float x, float y) {
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(y));
    return result;
  }
};

struct HeadChannels {
  const __nv_bfloat16* data;
  int64_t stride;

  __device__ HeadVector operator[](int packet) const {
    const auto* first = data + packet * kVector * stride;
    if (stride == 1 && reinterpret_cast<uintptr_t>(first) % alignof(HeadVector) == 0)
      return *reinterpret_cast<const HeadVector*>(first);

    HeadVector result;
#pragma unroll
    for (int i = 0; i < kVector; ++i) result.values[i] = first[i * stride];
    return result;
  }
};

struct HeadRows {
  const __nv_bfloat16* data;
  int64_t row_stride, channel_stride;

  explicit HeadRows(const at::Tensor& tensor)
      : data(static_cast<const __nv_bfloat16*>(tensor.data_ptr())),
        row_stride(tensor.dim() == 2 ? tensor.stride(0) : 0), channel_stride(tensor.stride(-1)) {}

  bool has_packets() const {
    return channel_stride == 1 && row_stride % kVector == 0 &&
           reinterpret_cast<uintptr_t>(data) % alignof(HeadVector) == 0;
  }

  template <bool packed>
  __device__ auto channels(int64_t row, int64_t packet) const {
    const auto* start = data + row * row_stride;
    if constexpr (packed) return reinterpret_cast<const HeadVector*>(start) + packet;
    else return HeadChannels{start + packet * kVector * channel_stride, channel_stride};
  }
};

}  // namespace
