// The number types, chosen when a program is built (build.sh --precision):
//
//     bf16      compute_t bfloat16, real_t float    training
//     float32   both float
//     float64   both double                         the gradient check
//
// The CPU (build.sh --cpu) has the last two.
//
// Networks hold feature maps and multiply matrices in compute_t. Weights, gradients, sums and
// losses are real_t. Write no plain `float` in a kernel that a gradient passes through: the
// gradient check would then measure float's rounding.
#pragma once

#if defined(PRECISION_FLOAT64)
using real_t = double;
#else
using real_t = float;
#endif

#ifdef __CUDACC__
#define HD __host__ __device__
#include <cuda_bf16.h>
#if defined(PRECISION_FLOAT64)
using compute_t = double;
#elif defined(PRECISION_FLOAT32)
using compute_t = float;
#else
using compute_t = __nv_bfloat16;
#endif

__device__ __forceinline__ real_t real(double v) { return real_t(v); }
__device__ __forceinline__ real_t real(float v) { return v; }
__device__ __forceinline__ real_t real(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ compute_t compute(real_t v) {
#if defined(PRECISION_FLOAT64) || defined(PRECISION_FLOAT32)
    return v;
#else
    return __float2bfloat16(v);
#endif
}
#else
#define HD
using compute_t = real_t;
inline real_t real(real_t v) { return v; }
inline compute_t compute(real_t v) { return v; }
#endif
