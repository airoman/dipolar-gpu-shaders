// ============================================================================
// dipolar_math.wgsl — Branchless, Zero-NaN Dipolar Math Primitives (WGSL)
// Series: Dipolar Geometry | Certified in Lean 4 (DOI: 10.5281/zenodo.24639842)
// License: Apache-2.0 | Target: WebGPU
// ============================================================================

fn dipolarInv(x: f32, eps: f32) -> f32 {
    return x / (x * x + eps * eps);
}

fn dipolarNormalize2(v: vec2<f32>, eps: f32) -> vec2<f32> {
    return v * inverseSqrt(dot(v, v) + eps * eps);
}

fn dipolarNormalize3(v: vec3<f32>, eps: f32) -> vec3<f32> {
    return v * inverseSqrt(dot(v, v) + eps * eps);
}

fn dipolarLightAtten(distSq: f32, eps: f32) -> f32 {
    return 1.0 / (distSq + eps * eps);
}

fn dipolarPBRSpecular(D: f32, F: f32, G: f32, NdotV: f32, NdotL: f32, eps: f32) -> f32 {
    return (D * F * G) * dipolarInv(4.0 * NdotV * NdotL, eps);
}

fn dipolarLog(x: f32, eps: f32) -> f32 {
    return 0.5 * log(x * x + eps * eps);
}

fn dipolarResolvent(x: f32, eps: f32) -> vec2<f32> {
    let invD = 1.0 / (x * x + eps * eps);
    return vec2<f32>(x * invD, eps * invD);
}
