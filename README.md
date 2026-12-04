# Dipolar GPU Shaders (`dipolar-gpu-shaders`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Lean 4 Verified](https://img.shields.io/badge/Math_Basis-Lean_4_Verified-success)](#5-dipolar-geometry-series)
[![Series](https://img.shields.io/badge/Series-Dipolar_Geometry-blueviolet)](#5-dipolar-geometry-series)

### *Branchless, Zero-`NaN` GPU Math Primitives for GLSL, HLSL, WGSL, CUDA & Unity Compute — Backed by Lean 4 Formal Verification*

**Series:** Dipolar Geometry · **Formal Proof Foundation:** [`dipolar-singularity-resolution`](https://github.com/airoman/dipolar-singularity-resolution) (DOI: [`10.5281/zenodo.24639842`](https://doi.org/10.5281/zenodo.24639842), 16 Lean 4 modules, `0 sorry`)  
**Interactive Demo:** [Live WebGL2 GPU Shader Playground (`demo/dipolar_gpu_playground.html`)](demo/dipolar_gpu_playground.html)

---

## 1. Why Dipolar Branchless Shaders?

In real-time 3D graphics (Vulkan, DirectX 12, WebGPU, Unity, Unreal) and GPU compute/ML (CUDA, HIP, Triton):
- **Naïve division (`1.0 / x`)** emits `NaN` / `Inf` fireflies at grazing PBR angles (`4·NdotV·NdotL → 0`), degenerate SDF gradients (`‖∇d‖ → 0`), and inverse-square point lights (`r → 0`).
- **Conditional guards (`if (abs(x) < eps)`)** introduce SIMD warp/wavefront divergence stalls.
- **Asymmetric clamps (`1.0 / max(x, 1e-4)`)** break exact odd sign symmetry (`f(-x) ≠ -f(x)`), producing visual seams across grazing silhouettes.

Replacing `1/x` with the Lean 4–certified **Dipolar Reciprocal**:

```math
\mathrm{inv}_\varepsilon(x) = \frac{x}{x^2 + \varepsilon^2}
```

eliminates every branch (`0` warp divergence), guarantees **`0 NaN` / `0 Inf`**, preserves **exact odd symmetry** (`0.000e+00` residual), obeys the **sharp global ceiling** $`\left|\mathrm{inv}_\varepsilon(x)\right| \le \frac{1}{2\varepsilon}`$, and satisfies exact **Tikhonov spectral conservation** $`x\,\mathrm{inv}_\varepsilon(x) + \frac{\varepsilon^2}{x^2+\varepsilon^2} = 1`$.

---

## 2. Live WebGL2 GPU Playground & 5 HD Shader Showcases

> **Try it live on your GPU (zero dependencies):** Open [`demo/dipolar_gpu_playground.html`](demo/dipolar_gpu_playground.html) directly in Chrome, Edge, or Firefox to run real-time GLSL ES 3.00 fragment shaders with an interactive split-screen slider, live FPS counter, and adjustable $`\varepsilon`$.

### 2.1 Cook–Torrance GGX PBR: Naïve `NaN` Fireflies (Left) vs. Branchless Dipolar (Right)
- **What it includes:** Grazing-angle silhouette stress test where `4·NdotV·NdotL → 0`. Left: naïve division explodes into magenta `NaN`/`Inf` fireflies. Right: `dipolarPBRSpecular` keeps highlights silky-smooth with 0 branches.
- **Shader & Video:** [`shaders/glsl/dipolar_math.glsl`](shaders/glsl/dipolar_math.glsl) · [`shaders/unity/DipolarPBRAndSDF.compute`](shaders/unity/DipolarPBRAndSDF.compute) · [`HD MP4`](figures/animations/01_pbr_fireflies_vs_dipolar.mp4)
<p align="center">
  <img src="figures/animations/01_pbr_fireflies_vs_dipolar.gif" width="100%" alt="Cook-Torrance GGX PBR Naive NaN Fireflies vs Branchless Dipolar"/>
</p>

### 2.2 Inverse-Square Point Light Singularity ($`r \to 0`$): Naïve `1/r²` Blow-Up (Left) vs. Dipolar (Right)
- **What it includes:** Orbiting inverse-square point light passing directly across a shaded surface (`r → 0`). Left: naïve `1/r²` creates red/white core blow-up. Right: `dipolarLightAtten(distSq, eps)` stays smoothly bounded with zero branches.
- **Shader & Video:** [`shaders/hlsl/dipolar_math.hlsl`](shaders/hlsl/dipolar_math.hlsl) · [`shaders/wgsl/dipolar_math.wgsl`](shaders/wgsl/dipolar_math.wgsl) · [`HD MP4`](figures/animations/02_sdf_torus_and_dipolar_lights.mp4)
<p align="center">
  <img src="figures/animations/02_sdf_torus_and_dipolar_lights.gif" width="100%" alt="Inverse-Square Point Light Singularity Naive vs Dipolar"/>
</p>

### 2.3 Sokhotski–Plemelj Complex Resolvent & Branchless Phase Continuity (Left: Naïve Poles · Right: Dipolar)
- **What it includes:** Real-time complex resolvent $`(x - i\varepsilon)^{-1} = \mathrm{inv}_\varepsilon(x) + i\frac{\varepsilon}{x^2+\varepsilon^2}`$ combining Cauchy Principal Value and Lorentzian Dirac kernel in 100% branchless ALU instructions (0 warp divergence).
- **Shader & Video:** [`shaders/glsl/dipolar_math.glsl`](shaders/glsl/dipolar_math.glsl) · [`HD MP4`](figures/animations/03_warp_divergence_and_resolvent.mp4)
<p align="center">
  <img src="figures/animations/03_warp_divergence_and_resolvent.gif" width="100%" alt="Sokhotski-Plemelj Complex Resolvent Naive Poles vs Dipolar"/>
</p>

### 2.4 Volumetric Optical Caustics & UV Phase Cutoff (`tan π/2` & `ln 0` Stress Test)
- **What it includes:** Standalone fragment shader combining `dipolarTan`, `dipolarLog`, and certified exponential UV phase damping $`\omega e^{-\omega/\omega_c} \le \omega_c/e`$ (Module 7). Left: red asymptote fault bands at `cos(x) = 0` and `y = 0`. Right: smooth, bounded caustics.
- **Complete Shader & Video:** [`shaders/glsl/04_volumetric_caustics_uv_cutoff.glsl`](shaders/glsl/04_volumetric_caustics_uv_cutoff.glsl) · [`HD MP4`](figures/animations/04_volumetric_caustics_and_uv_cutoff.mp4)
<p align="center">
  <img src="figures/animations/04_volumetric_caustics_and_uv_cutoff.gif" width="100%" alt="Volumetric Optical Caustics and UV Phase Cutoff Naive vs Dipolar"/>
</p>

### 2.5 GPU ML Compute: Branchless RMSNorm & Adam Optimizer Stability (FP16 / BF16 / FP32)
- **What it includes:** Complete standalone CUDA kernel (`dipolarRMSNormKernel` + `dipolarAdamStepKernel`) using `rsqrtf(mean_sq + eps * eps)`. Left: dead-ReLU zero-variance tokens trigger red `NaN` faults that poison the entire training batch. Right: 100% bounded, branchless activations and updates.
- **Complete CUDA Kernel & Video:** [`shaders/cuda/05_ml_rmsnorm_adam_kernel.cu`](shaders/cuda/05_ml_rmsnorm_adam_kernel.cu) · [`HD MP4`](figures/animations/05_ml_rmsnorm_gradient_stability.mp4)
<p align="center">
  <img src="figures/animations/05_ml_rmsnorm_gradient_stability.gif" width="100%" alt="GPU ML Compute Branchless RMSNorm and Adam Stability"/>
</p>

---

## 3. Drop-In Production Shader Headers (5 Backends)

| Backend | File | Key Primitives Included |
| :--- | :--- | :--- |
| **GLSL** (Vulkan / OpenGL / WebGL2) | [`dipolar_math.glsl`](shaders/glsl/dipolar_math.glsl) | `dipolarInv`, `dipolarNormalize`, `dipolarLightAtten`, `dipolarPBRSpecular`, `dipolarLog`, `dipolarTan`, `dipolarSinc`, `dipolarResolvent`, `cliffordTorusLift` |
| **HLSL** (DirectX 12 / Unity / Unreal) | [`dipolar_math.hlsl`](shaders/hlsl/dipolar_math.hlsl) | `DipolarInv`, `DipolarNormalize`, `DipolarLightAtten`, `DipolarPBRSpecular`, `DipolarLog`, `DipolarSinc`, `DipolarResolvent` |
| **WGSL** (WebGPU) | [`dipolar_math.wgsl`](shaders/wgsl/dipolar_math.wgsl) | `dipolarInv`, `dipolarNormalize2/3`, `dipolarLightAtten`, `dipolarPBRSpecular`, `dipolarLog`, `dipolarResolvent` |
| **CUDA / HIP** (ML & Scientific GPU) | [`dipolar_math.cuh`](shaders/cuda/dipolar_math.cuh) | `dipolarInv`, `dipolarNormalize3`, `dipolarRMSNormScale`, `dipolarAdamUpdate`, `dipolarLog`, `dipolarResolvent` |
| **Unity Compute** (HLSL Compute) | [`DipolarPBRAndSDF.compute`](shaders/unity/DipolarPBRAndSDF.compute) | Ready-to-drop `#pragma kernel CSMain` SDF ray-marching + Cook–Torrance GGX PBR + dipolar point lights |

---

## 4. Reproducible Edge-Case Stress Benchmark (`200,009` Inputs)

Running `python3 scripts/benchmark_gpu_primitives.py` tests `200,009` extreme inputs (zeros, subnormals `±1e-38`, grazing angles, asymptotes `±π/2`, and zero-length vectors):

| Method | `NaN` / `Inf` Faults | Odd-Symmetry Error | Global Bound | Warp Branches |
| :--- | :---: | :---: | :---: | :---: |
| **Naïve `1 / x`** | 5+ blow-ups | N/A | Unbounded (`∞`) | 0 |
| **Clamp `1 / max(x, ε)`** | 0 | `2.000e+03` (broken) | `1/ε` | 1 (`max`) |
| **Dipolar `x / (x² + ε²)`** | **0** | **`0.000e+00` (exact)** | **`≤ 1/(2ε)` (sharp)** | **0 (branchless)** |

---

## 5. Dipolar Geometry Series & Scope of Lean 4 Verification

> **What Lean 4 Formalizes vs. What Remains Empirical:** Every mathematical primitive in these GLSL, HLSL, WGSL, CUDA, and Unity Compute headers (`dipolarInv`, `dipolarNormalize`, `dipolarResolvent`, `cliffordTorusLift`) has its exact algebraic conservation laws, odd symmetry, and global ceiling $`\le \frac{1}{2\varepsilon}`$ deductively machine-verified over $`\mathbb{R}`$ in **Lean 4** (`0 sorry`), while physical GPU warp throughput, WebGL2 rendering FPS, and IEEE-754 subnormal edge cases are validated empirically via `demo/dipolar_gpu_playground.html` and our `200,009`-input stress suite.

- **[`dipolar-geometry`](https://github.com/airoman/dipolar-geometry)** *(Umbrella Monograph & Kernels)* — Inductive $`2^k`$-D Cayley–Dickson tower, variational & dimensional phase-transition classification, IEEE-754 precision rules, and 20M SIMD branchless benchmarks (`10` Lean 4 modules; hardware benchmark protocol in [`BENCHMARK_PROTOCOL.md`](https://github.com/airoman/dipolar-geometry/blob/main/docs/BENCHMARK_PROTOCOL.md)).
- **[`dipolar-coquaternion-geometry`](https://github.com/airoman/dipolar-coquaternion-geometry)** — 4D $`\mathbb{H}(\mu)`$, zero-trig 3D IK (`1.31×` vs. Melax), iso-functional 4-bone skinning (`1.33×`, `1.91×` vs. SLERP), and GLSL/HLSL/WGSL/CUDA rotor headers (`16` Lean 4 modules).
- **[`dipolar-octonion-geometry`](https://github.com/airoman/dipolar-octonion-geometry)** — 8D–16D $`\mathbb{O}(\mu_1,\mu_2)`$, $`O(8)`$ Conway–Sloane $`E_8`$ AI quantizer (`16.84 Mvec/s`, `5.24×` vs. LUT), compact 6DoF bi-rotors (`201.40 Mpose/s`, `2.47×`), and 16D sedenion shield (`16` Lean 4 modules).
- **[`dipolar-singularity-resolution`](https://github.com/airoman/dipolar-singularity-resolution)** (DOI [`10.5281/zenodo.24639842`](https://doi.org/10.5281/zenodo.24639842)) — Lean 4 formal proofs of all scalar/complex dipolar primitives used in these shaders (`16` Lean 4 modules).
- **[`riemann-dipolar-geometry`](https://github.com/airoman/riemann-dipolar-geometry)** (DOI [`10.5281/zenodo.24556170`](https://doi.org/10.5281/zenodo.24556170)) — Compactification on $`S^3`$ and Clifford Torus $`\mathbb{T}^2 \subset S^3`$ phase dynamics (42 Lean 4 modules).
- **[`double-slit-phase-geometry`](https://github.com/airoman/double-slit-phase-geometry)** (DOI [`10.5281/zenodo.24639898`](https://doi.org/10.5281/zenodo.24639898)) — Complex Hilbert Born law, operator Tsirelson bound (`≤ 2√2` vs. commuting `≤ 2`), `U(2)` marginal no-signaling, and `T² ⊂ S³` phase envelopes (`9` Lean 4 modules).
- **[`dipolar-past-future-algebra`](https://github.com/airoman/dipolar-past-future-algebra)** (DOI [`10.5281/zenodo.24639811`](https://doi.org/10.5281/zenodo.24639811)) — Past–Future light-cone algebra and Hankel masking vs. amplification (11 Lean 4 modules).
