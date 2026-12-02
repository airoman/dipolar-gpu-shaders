// ============================================================================
// dipolar_math.hlsl — Branchless, Zero-NaN Dipolar Math Primitives (HLSL)
// Series: Dipolar Geometry | Certified in Lean 4 (DOI: 10.5281/zenodo.24639842)
// License: Apache-2.0 | Target: DirectX 12, Unity URP/HDRP, Unreal Engine
// ============================================================================
#ifndef DIPOLAR_MATH_HLSL
#define DIPOLAR_MATH_HLSL

// 1. Dipolar Reciprocal: inv_eps(x) = x / (x^2 + eps^2)
//    0 NaN/Inf, exact odd symmetry, global bound |inv_eps(x)| <= 1/(2*eps).
inline float DipolarInv(float x, float eps) {
    return x / (x * x + eps * eps);
}

// 2. Branchless Vector Normalization (zero warp divergence, safe on zero vectors)
inline float2 DipolarNormalize(float2 v, float eps) {
    return v * rsqrt(dot(v, v) + eps * eps);
}
inline float3 DipolarNormalize(float3 v, float eps) {
    return v * rsqrt(dot(v, v) + eps * eps);
}
inline float4 DipolarNormalize(float4 v, float eps) {
    return v * rsqrt(dot(v, v) + eps * eps);
}

// 3. Dipolar Inverse-Square Light Attenuation
inline float DipolarLightAtten(float distSq, float eps) {
    return rcp(distSq + eps * eps);
}

// 4. Branchless Cook-Torrance GGX PBR Specular (0 grazing-angle NaN fireflies)
inline float DipolarPBRSpecular(float D, float F, float G, float NdotV, float NdotL, float eps) {
    return (D * F * G) * DipolarInv(4.0 * NdotV * NdotL, eps);
}

// 5. Dipolar Logarithm & Smooth Sinc
inline float DipolarLog(float x, float eps) {
    return 0.5 * log(x * x + eps * eps);
}
inline float DipolarSinc(float x, float eps) {
    return sin(x) * DipolarInv(x, eps);
}

// 6. Sokhotski-Plemelj Complex Resolvent: (Cauchy PV, Lorentzian Dirac Delta)
inline float2 DipolarResolvent(float x, float eps) {
    float invDenom = rcp(x * x + eps * eps);
    return float2(x * invDenom, eps * invDenom);
}

#endif // DIPOLAR_MATH_HLSL
