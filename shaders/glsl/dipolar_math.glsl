// ============================================================================
// dipolar_math.glsl — Branchless, Zero-NaN Dipolar Math Primitives (GLSL)
// Series: Dipolar Geometry | Certified in Lean 4 (DOI: 10.5281/zenodo.24639842)
// License: Apache-2.0 | Target: Vulkan, OpenGL, WebGL2, Shadertoy
// ============================================================================
#ifndef DIPOLAR_MATH_GLSL
#define DIPOLAR_MATH_GLSL

// 1. Dipolar Reciprocal: inv_eps(x) = x / (x^2 + eps^2)
//    - 0 NaN / 0 Inf at x = 0 (evaluates to 0.0)
//    - Exact odd symmetry: dipolarInv(-x, eps) == -dipolarInv(x, eps)
//    - Sharp global ceiling: |dipolarInv(x, eps)| <= 1 / (2 * eps)
//    - Exact Tikhonov conservation: x * dipolarInv(x, eps) + eps^2 / (x^2 + eps^2) == 1
float dipolarInv(float x, float eps) {
    return x / (x * x + eps * eps);
}

// 2. Branchless Vector Normalization (0 NaN on zero-length vectors / SDF creases)
vec2 dipolarNormalize(vec2 v, float eps) {
    return v * inversesqrt(dot(v, v) + eps * eps);
}
vec3 dipolarNormalize(vec3 v, float eps) {
    return v * inversesqrt(dot(v, v) + eps * eps);
}
vec4 dipolarNormalize(vec4 v, float eps) {
    return v * inversesqrt(dot(v, v) + eps * eps);
}

// 3. Dipolar Softened Inverse-Square Light Attenuation: 1 / (r^2 + eps^2)
float dipolarLightAtten(float distSq, float eps) {
    return 1.0 / (distSq + eps * eps);
}

// 4. Branchless Cook-Torrance GGX PBR Specular (eliminates grazing-angle NaN fireflies)
float dipolarPBRSpecular(float D, float F, float G, float NdotV, float NdotL, float eps) {
    return (D * F * G) * dipolarInv(4.0 * NdotV * NdotL, eps);
}

// 5. Dipolar Logarithm: 0.5 * ln(x^2 + eps^2) (smooth and finite at x = 0)
float dipolarLog(float x, float eps) {
    return 0.5 * log(x * x + eps * eps);
}

// 6. Dipolar Tangent & Sinc (finite at pi/2 and 0, zero branches)
float dipolarTan(float x, float eps) {
    return sin(x) * dipolarInv(cos(x), eps);
}
float dipolarSinc(float x, float eps) {
    return sin(x) * dipolarInv(x, eps);
}

// 7. Sokhotski-Plemelj Complex Resolvent: 1 / (x - i*eps) = (inv_eps(x), eps/(x^2+eps^2))
vec2 dipolarResolvent(float x, float eps) {
    float denom = x * x + eps * eps;
    return vec2(x / denom, eps / denom);
}

// 8. Stereographic Lift R^2 -> Clifford Torus T^2 subset S^3 (exact unit S^3 norm = 1)
vec4 cliffordTorusLift(vec2 p) {
    float r1 = 1.0 / (1.0 + p.x * p.x);
    float r2 = 1.0 / (1.0 + p.y * p.y);
    const float invSqrt2 = 0.7071067811865475;
    return invSqrt2 * vec4(
        (1.0 - p.x * p.x) * r1,
        (2.0 * p.x) * r1,
        (1.0 - p.y * p.y) * r2,
        (2.0 * p.y) * r2
    );
}

#endif // DIPOLAR_MATH_GLSL
