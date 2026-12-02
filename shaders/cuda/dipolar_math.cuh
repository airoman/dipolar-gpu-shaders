// ============================================================================
// dipolar_math.cuh — Branchless, Zero-NaN Dipolar Math Primitives (CUDA / HIP)
// Series: Dipolar Geometry | Certified in Lean 4 (DOI: 10.5281/zenodo.24639842)
// License: Apache-2.0 | Target: NVIDIA CUDA, AMD HIP, PyTorch/Triton Extensions
// ============================================================================
#pragma once
#include <cuda_runtime.h>
#include <math.h>

// 1. Dipolar Reciprocal: inv_eps(x) = x / (x^2 + eps^2)
//    0 NaN/Inf, exact odd symmetry, global bound |inv_eps(x)| <= 1/(2*eps).
__host__ __device__ __forceinline__ float dipolarInv(float x, float eps) {
    return __fdividef(x, fmaf(x, x, eps * eps));
}

// 2. Branchless 3D Vector Normalization (zero warp divergence, safe on zero vectors)
__host__ __device__ __forceinline__ float3 dipolarNormalize3(float3 v, float eps) {
    float invLen = rsqrtf(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, eps * eps))));
    return make_float3(v.x * invLen, v.y * invLen, v.z * invLen);
}

// 3. Branchless RMSNorm Element Scaling (safe on zero-variance activations)
__host__ __device__ __forceinline__ float dipolarRMSNormScale(float meanSq, float eps) {
    return rsqrtf(meanSq + eps * eps);
}

// 4. Dipolar Adam Denominator Step (branchless, bounded step size)
__host__ __device__ __forceinline__ float dipolarAdamUpdate(float m_hat, float v_hat, float eps) {
    return m_hat * rsqrtf(v_hat + eps * eps);
}

// 5. Dipolar Logarithm: 0.5 * ln(x^2 + eps^2) (smooth at x = 0, finite loss/entropy)
__host__ __device__ __forceinline__ float dipolarLog(float x, float eps) {
    return 0.5f * logf(fmaf(x, x, eps * eps));
}

// 6. Sokhotski-Plemelj Complex Resolvent: 1 / (x - i*eps)
__host__ __device__ __forceinline__ float2 dipolarResolvent(float x, float eps) {
    float invD = __fdividef(1.0f, fmaf(x, x, eps * eps));
    return make_float2(x * invD, eps * invD);
}
