#!/usr/bin/env python3
"""
Pure-Python Stress Benchmark for Dipolar Branchless GPU Primitives.
Compares Naive 1/x vs. Asymmetric Clamp max(x, eps) vs. Dipolar x/(x^2 + eps^2)
across 200,000+ extreme edge inputs (zeros, subnormals, grazing angles, asymptotes).
"""
import math

def dipolar_inv(x: float, eps: float) -> float:
    return x / (x * x + eps * eps)

def dipolar_log(x: float, eps: float) -> float:
    return 0.5 * math.log(x * x + eps * eps)

def dipolar_normalize3(vx: float, vy: float, vz: float, eps: float):
    inv_l = 1.0 / math.sqrt(vx * vx + vy * vy + vz * vz + eps * eps)
    return (vx * inv_l, vy * inv_l, vz * inv_l)

def main():
    eps = 1e-3
    ceiling = 1.0 / (2.0 * eps)
    N = 100000
    xs = [0.0, 1e-38, -1e-38, 1e-12, -1e-12, eps, -eps, math.pi / 2.0, -math.pi / 2.0]
    for i in range(1, N + 1):
        v = (i / N) * 2.0
        xs.append(v)
        xs.append(-v)

    naive_faults = 0
    clamp_sym_err = 0.0
    dipolar_faults = 0
    dipolar_max_abs = 0.0
    dipolar_sym_err = 0.0
    tikhonov_max_err = 0.0

    for x in xs:
        # Naive 1/x
        try:
            nv = 1.0 / x
            if not math.isfinite(nv) or abs(nv) > 1e10:
                naive_faults += 1
        except ZeroDivisionError:
            naive_faults += 1

        # Asymmetric clamp max(x, eps)
        c_pos = 1.0 / max(x, eps)
        c_neg = 1.0 / max(-x, eps)
        clamp_sym_err = max(clamp_sym_err, abs(c_pos + c_neg))

        # Dipolar inv_eps(x)
        dv = dipolar_inv(x, eps)
        dv_neg = dipolar_inv(-x, eps)
        if not math.isfinite(dv):
            dipolar_faults += 1
        dipolar_max_abs = max(dipolar_max_abs, abs(dv))
        dipolar_sym_err = max(dipolar_sym_err, abs(dv + dv_neg))
        tikh = x * dv + (eps * eps) / (x * x + eps * eps)
        tikhonov_max_err = max(tikhonov_max_err, abs(tikh - 1.0))

    # Zero-vector normalization check
    nx, ny, nz = dipolar_normalize3(0.0, 0.0, 0.0, eps)
    assert math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz)
    assert dipolar_faults == 0
    assert dipolar_max_abs <= ceiling + 1e-12
    assert dipolar_sym_err == 0.0
    assert tikhonov_max_err < 1e-15

    print("=== DIPOLAR GPU PRIMITIVES STRESS BENCHMARK ===")
    print(f"  Total edge inputs tested   : {len(xs):,}")
    print(f"  Naive 1/x faults/blow-ups  : {naive_faults:,}")
    print(f"  Clamp max(x,eps) sym error : {clamp_sym_err:.3e} (broken odd symmetry)")
    print(f"  Dipolar NaN/Inf faults     : {dipolar_faults}")
    print(f"  Dipolar max |inv_eps(x)|   : {dipolar_max_abs:.6f} <= {ceiling:.6f} (certified 1/(2*eps))")
    print(f"  Dipolar odd-symmetry error : {dipolar_sym_err:.3e} (exact)")
    print(f"  Tikhonov conservation err  : {tikhonov_max_err:.3e} (exact)")
    print("ALL BENCHMARKS PASSED!")

if __name__ == "__main__":
    main()
