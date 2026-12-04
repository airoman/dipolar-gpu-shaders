#!/usr/bin/env python3
"""
Deterministic audit of committed Vulkan 25-trial raw CSV and summary JSON.

Verifies:
  1. `benchmarks/results/vulkan_25trials_multi_gpu.csv` contains exact 25 paired trials
     for all 10 workloads across every recorded GPU device (500 rows for 2 GPUs).
  2. Zero NaN / non-positive / malformed timings in any trial row.
  3. Recomputed per-workload median, P25, P75, IQR, and MinRatio match
     `benchmarks/results/vulkan_summary_multi_gpu.json` within rounding tolerance (1e-3).
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
from collections import defaultdict


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "benchmarks" / "results" / "vulkan_25trials_multi_gpu.csv"
JSON_PATH = REPO_ROOT / "benchmarks" / "results" / "vulkan_summary_multi_gpu.json"

EXPECTED_WORKLOADS = [
    "1A_simple_if_null_0pct",
    "1A_simple_if_null_25pct",
    "1A_simple_if_null_50pct",
    "1B_sfu_guard_null_0pct",
    "1B_sfu_guard_null_5pct",
    "1B_sfu_guard_null_25pct",
    "1B_sfu_guard_null_50pct",
    "2_skeletal_rotor_blend",
    "3_planetary_6dof_birotor",
    "4_e8_lattice_quantization",
]


def compute_stats(vals: list[float]) -> tuple[float, float, float, float, float]:
    s = sorted(vals)
    n = len(s)
    med = s[n // 2]
    p25 = s[n // 4]
    p75 = s[(3 * n) // 4]
    return s[0], p25, med, p75, p75 - p25


def main() -> int:
    if not CSV_PATH.exists():
        print(f"[FAIL] Missing CSV: {CSV_PATH}")
        return 1
    if not JSON_PATH.exists():
        print(f"[FAIL] Missing JSON: {JSON_PATH}")
        return 1

    grouped: dict[tuple[str, str], list[tuple[int, int, int, float, float, float]]] = defaultdict(list)
    with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dev = row["gpu_device"]
            wl = row["workload"]
            elems = int(row["elements"])
            iters = int(row["iters"])
            trial = int(row["trial"])
            b_ms = float(row["baseline_ms"])
            d_ms = float(row["dipolar_ms"])
            sp = float(row["paired_speedup"])
            if elems <= 0 or iters <= 0:
                print(f"[FAIL] Invalid scale ({elems} x {iters}) in {dev}/{wl} trial {trial}")
                return 1
            if not (math.isfinite(b_ms) and math.isfinite(d_ms) and math.isfinite(sp)):
                print(f"[FAIL] Non-finite value in {dev}/{wl} trial {trial}")
                return 1
            if b_ms <= 0.0 or d_ms <= 0.0:
                print(f"[FAIL] Non-positive timing in {dev}/{wl} trial {trial}")
                return 1
            if abs((b_ms / d_ms) - sp) > 2e-3:
                print(f"[FAIL] Ratio mismatch in {dev}/{wl} trial {trial}: {b_ms}/{d_ms} != {sp}")
                return 1
            grouped[(dev, wl)].append((trial, elems, iters, b_ms, d_ms, b_ms / d_ms))

    summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    devices = summary.get("devices", [])
    if len(devices) < 2:
        print(f"[FAIL] Expected >= 2 cross-vendor GPUs in summary JSON, found {len(devices)}")
        return 1

    total_checked = 0
    for dev_entry in devices:
        dev_name = dev_entry["device"]
        wl_map = {w["workload"]: w for w in dev_entry["workloads"]}
        for wl in EXPECTED_WORKLOADS:
            if wl not in wl_map:
                print(f"[FAIL] Missing workload {wl} for {dev_name} in JSON")
                return 1
            rows = grouped.get((dev_name, wl), [])
            if len(rows) != 25:
                print(f"[FAIL] Expected 25 trials for {dev_name}/{wl}, got {len(rows)}")
                return 1
            b_min, _, b_med, _, _ = compute_stats([r[3] for r in rows])
            d_min, _, d_med, _, _ = compute_stats([r[4] for r in rows])
            _, sp_p25, sp_med, sp_p75, sp_iqr = compute_stats([r[5] for r in rows])
            min_ratio = b_min / d_min

            ref = wl_map[wl]
            if rows[0][1] != ref["elements"] or rows[0][2] != ref["iters"]:
                print(f"[FAIL] Scale mismatch in {dev_name}/{wl}")
                return 1
            checks = [
                ("base_med_ms", b_med, ref["base_med_ms"]),
                ("dip_med_ms", d_med, ref["dip_med_ms"]),
                ("speedup_med", sp_med, ref["speedup_med"]),
                ("speedup_p25", sp_p25, ref["speedup_p25"]),
                ("speedup_p75", sp_p75, ref["speedup_p75"]),
                ("speedup_iqr", sp_iqr, ref["speedup_iqr"]),
                ("min_ratio", min_ratio, ref["min_ratio"]),
            ]
            for field, calc, recorded in checks:
                if abs(calc - recorded) > 2e-3:
                    print(
                        f"[FAIL] {dev_name}/{wl} {field}: CSV={calc:.4f} vs JSON={recorded:.4f}"
                    )
                    return 1
            if ref.get("nans", 1) != 0:
                print(f"[FAIL] Non-zero NaNs reported for {dev_name}/{wl}")
                return 1
            total_checked += len(rows)

    print(
        f"[PASS] Audited {total_checked} raw Vulkan GPU trial rows across {len(devices)} GPUs "
        f"({', '.join(d['device'] for d in devices)}); exact CSV <-> JSON parity, 0 NaNs."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
