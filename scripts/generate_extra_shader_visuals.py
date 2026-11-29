#!/usr/bin/env python3
"""Generate Animations #4 (Volumetric Caustics & UV Cutoff) and #5 (ML RMSNorm / Adam Stability)."""
import os, math, tempfile
import sys
sys.path.insert(0, r"e:\Titan\research_series\06_dipolar_gpu_shaders\scripts")
from generate_shader_visuals import W, H, clamp255, write_ppm, encode_gif_mp4

def make_anim4_caustics():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        nframes = 36
        for fi in range(nframes):
            t = 2.0 * math.pi * fi / nframes
            eps = 0.06
            buf = bytearray(W * H * 3)
            for y in range(H):
                py = -(y - H * 0.5) / (H * 0.42)
                row_off = y * W * 3
                for x in range(W):
                    idx = row_off + x * 3
                    if abs(x - W // 2) <= 1:
                        buf[idx:idx+3] = b"\xe2\xe8\xf0"
                        continue
                    is_right = (x >= W // 2)
                    cx = (W * 0.75) if is_right else (W * 0.25)
                    px = (x - cx) / (H * 0.42)
                    ax = px * 3.14159 + 0.55 * math.sin(t)
                    ay = py * 2.2 + 0.35 * math.cos(t)
                    if is_right:
                        ca = math.cos(ax)
                        tval = math.sin(ax) * (ca / (ca*ca + (eps*2.5)**2)) * 0.35
                        lval = 0.5 * math.log(ay*ay + (eps*2.5)**2) * 0.40
                        freq = abs(tval + lval)
                        uv = freq * math.exp(-freq / 2.2)
                        c = uv * (0.5 + 0.5 * math.sin(freq * 4.0 - t * 2.0))
                        buf[idx]   = clamp255(255.0 * (0.04 + 0.35 * c))
                        buf[idx+1] = clamp255(255.0 * (0.10 + 0.85 * c))
                        buf[idx+2] = clamp255(255.0 * (0.22 + 0.78 * c))
                    else:
                        ca = math.cos(ax)
                        if abs(ca) < 0.08 or abs(ay) < 0.06:
                            buf[idx] = 255; buf[idx+1] = 40; buf[idx+2] = 95
                        else:
                            tval = (math.sin(ax) / ca) * 0.35
                            lval = math.log(abs(ay)) * 0.40
                            c = 0.5 + 0.5 * math.sin((tval + lval) * 4.0 - t * 2.0)
                            buf[idx]   = clamp255(255.0 * (0.16 + 0.75 * c))
                            buf[idx+1] = clamp255(255.0 * (0.07 + 0.35 * c))
                            buf[idx+2] = clamp255(255.0 * (0.14 + 0.20 * c))
            p = os.path.join(tmp, f"frame_{fi:03d}.ppm")
            write_ppm(p, buf)
            paths.append(p)
        encode_gif_mp4(paths, "04_volumetric_caustics_and_uv_cutoff")

def make_anim5_ml_rmsnorm():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        nframes = 36
        for fi in range(nframes):
            t = 2.0 * math.pi * fi / nframes
            buf = bytearray(W * H * 3)
            # Visualize 16x8 token activation grid: Left (Naive NaN cascade) vs Right (Dipolar RMSNorm)
            for y in range(H):
                row_off = y * W * 3
                for x in range(W):
                    idx = row_off + x * 3
                    if abs(x - W // 2) <= 1:
                        buf[idx:idx+3] = b"\xe2\xe8\xf0"
                        continue
                    is_right = (x >= W // 2)
                    lx = (x - W // 2) if is_right else x
                    gx = lx // 20
                    gy = y // 20
                    if lx % 20 < 2 or y % 20 < 2:
                        buf[idx] = 10; buf[idx+1] = 15; buf[idx+2] = 28
                        continue
                    # Simulated token variance oscillating through 0 (dead ReLU)
                    var = max(0.0, 0.5 + 0.6 * math.sin(t + gx * 0.45 + gy * 0.35) - 0.15)
                    if is_right:
                        scale = 1.0 / math.sqrt(var + 0.05**2)
                        norm_v = min(1.0, (math.sqrt(var) * scale))
                        buf[idx]   = clamp255(255.0 * (0.06 + 0.14 * norm_v))
                        buf[idx+1] = clamp255(255.0 * (0.28 + 0.62 * norm_v))
                        buf[idx+2] = clamp255(255.0 * (0.42 + 0.48 * norm_v))
                    else:
                        if var <= 0.01:
                            # NaN/Inf dead-token fault cell in bright red-magenta
                            buf[idx] = 255; buf[idx+1] = 30; buf[idx+2] = 85
                        else:
                            norm_v = min(1.0, math.sqrt(var) / math.sqrt(var))
                            buf[idx]   = clamp255(255.0 * (0.12 + 0.25 * norm_v))
                            buf[idx+1] = clamp255(255.0 * (0.22 + 0.35 * norm_v))
                            buf[idx+2] = clamp255(255.0 * (0.45 + 0.30 * norm_v))
            p = os.path.join(tmp, f"frame_{fi:03d}.ppm")
            write_ppm(p, buf)
            paths.append(p)
        encode_gif_mp4(paths, "05_ml_rmsnorm_gradient_stability")

if __name__ == "__main__":
    make_anim4_caustics()
    make_anim5_ml_rmsnorm()
    print("GENERATED ANIMATIONS 4 & 5!")
