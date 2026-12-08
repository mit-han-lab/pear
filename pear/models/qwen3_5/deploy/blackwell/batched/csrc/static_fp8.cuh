#pragma once

#include <cuda_fp8.h>

namespace {

template <int elements>
struct alignas(elements) StaticFp8Vector {
  __nv_fp8x2_storage_t pairs[elements / 2];

  __device__ static float gain(float scale) {
    // The worker treats either signed zero scale as a positive zero multiplier.
    float inverse = 0.f;
    if ((__float_as_uint(scale) << 1) != 0) asm("rcp.rn.f32 %0, %1;" : "=f"(inverse) : "f"(scale));
    return inverse;
  }

  __device__ static StaticFp8Vector encode(const __nv_bfloat16 (&values)[elements], float inverse) {
    StaticFp8Vector bytes;
#pragma unroll
    for (int i = 0; i < elements / 2; ++i) {
      float x = __bfloat162float(values[2 * i]), y = __bfloat162float(values[2 * i + 1]);
      asm("mul.rn.f32 %0, %0, %1;" : "+f"(x) : "f"(inverse));
      asm("mul.rn.f32 %0, %0, %1;" : "+f"(y) : "f"(inverse));
      bytes.pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
    }
    return bytes;
  }
};

}  // namespace
