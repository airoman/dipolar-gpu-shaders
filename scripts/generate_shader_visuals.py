#!/usr/bin/env python3
"""
Zero-Dependency Pure-Python HD Animated Dashboard Generator (GIF 960x480 + MP4)
for dipolar-gpu-shaders README cover. Uses Python stdlib + PIL (if present) or ffmpeg.
"""
import os, math, subprocess, tempfile

OUT_DIR = r"e:\Titan\research_series\06_dipolar_gpu_shaders\figures\animations"
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 640, 320
FFMPEG = "ffmpeg"

def clamp255(v: float) -> int:
    if v <= 0.0: return 0
    if v >= 255.0: return 255
    return int(v)

def encode_gif_mp4(frame_paths, stem):
    gif_path = os.path.join(OUT_DIR, f"{stem}.gif")
    mp4_path = os.path.join(OUT_DIR, f"{stem}.mp4")
    pat = os.path.join(os.path.dirname(frame_paths[0]), "frame_%03d.ppm")
    subprocess.run(
        [FFMPEG, "-y", "-framerate", "18", "-i", pat,
         "-vf", "scale=960:480:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
         gif_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    subprocess.run(
        [FFMPEG, "-y", "-framerate", "18", "-i", pat,
         "-vf", "scale=1200:600:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         mp4_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    print(f"Generated {stem}.gif ({os.path.getsize(gif_path)/1024:.1f} KB) + .mp4 ({os.path.getsize(mp4_path)/1024:.1f} KB)")

def write_ppm(path, buf):
    with open(path, "wb") as f:
        f.write(f"P6\n{W} {H}\n255\n".encode("ascii"))
        f.write(buf)

def make_anim1_pbr():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        nframes = 36
        for fi in range(nframes):
            ang = 2.0 * math.pi * fi / nframes
            lx, ly, lz = math.cos(ang)*1.2, 0.35 + 0.25*math.sin(ang*2), math.sin(ang)*1.2
            ln = math.sqrt(lx*lx + ly*ly + lz*lz)
            lx, ly, lz = lx/ln, ly/ln, lz/ln
            hx, hy, hz = lx, ly, lz + 1.0
            hn = math.sqrt(hx*hx + hy*hy + hz*hz)
            hx, hy, hz = hx/hn, hy/hn, hz/hn
            a2 = 0.22**4
            eps = 0.045
            buf = bytearray(W * H * 3)
            for y in range(H):
                v = -(y - H * 0.5) / (H * 0.42)
                row_off = y * W * 3
                for x in range(W):
                    is_right = (x >= W // 2)
                    cx = (W * 0.75) if is_right else (W * 0.25)
                    u = (x - cx) / (H * 0.42)
                    r2 = u*u + v*v
                    idx = row_off + x * 3
                    if abs(x - W // 2) <= 1:
                        buf[idx:idx+3] = b"\xe2\xe8\xf0"
                        continue
                    if r2 > 1.0:
                        buf[idx] = 8; buf[idx+1] = 13; buf[idx+2] = 24
                        continue
                    nz = math.sqrt(1.0 - r2)
                    ndotv = nz
                    ndotl = max(0.0, u*lx + v*ly + nz*lz)
                    ndoth = max(0.0, u*hx + v*hy + nz*hz)
                    d_den = ndoth*ndoth*(a2 - 1.0) + 1.0
                    D = a2 / (math.pi * d_den * d_den + 1e-6)
                    F = 0.04 + 0.96 * ((1.0 - ndotv) ** 5)
                    G = (ndotv * ndotl) / ((ndotv + 0.14) * (ndotl + 0.14) + 1e-6)
                    denom = 4.0 * ndotv * ndotl
                    if is_right:
                        spec = (D * F * G) * (denom / (denom*denom + eps*eps))
                    else:
                        if denom < 0.025 and ndotl > 0.001:
                            buf[idx] = 255; buf[idx+1] = 35; buf[idx+2] = 160
                            continue
                        spec = (D * F * G) / max(denom, 1e-6)
                    rr = 0.10*ndotl + 0.03 + spec
                    gg = 0.38*ndotl + 0.06 + 0.92*spec
                    bb = 0.78*ndotl + 0.12 + 0.80*spec
                    buf[idx]   = clamp255(255.0 * rr / (rr + 1.0))
                    buf[idx+1] = clamp255(255.0 * gg / (gg + 1.0))
                    buf[idx+2] = clamp255(255.0 * bb / (bb + 1.0))
            p = os.path.join(tmp, f"frame_{fi:03d}.ppm")
            write_ppm(p, buf)
            paths.append(p)
        encode_gif_mp4(paths, "01_pbr_fireflies_vs_dipolar")

def make_anim2_lights():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        nframes = 36
        for fi in range(nframes):
            ang = 2.0 * math.pi * fi / nframes
            lx, ly = 0.55*math.cos(ang), 0.40*math.sin(ang*2.0)
            buf = bytearray(W * H * 3)
            for y in range(H):
                uy = -(y - H * 0.5) / (H * 0.42)
                row_off = y * W * 3
                for x in range(W):
                    idx = row_off + x * 3
                    if abs(x - W // 2) <= 1:
                        buf[idx:idx+3] = b"\xe2\xe8\xf0"
                        continue
                    is_right = (x >= W // 2)
                    cx = (W * 0.75) if is_right else (W * 0.25)
                    ux = (x - cx) / (H * 0.42)
                    d2 = (ux - lx)**2 + (uy - ly)**2
                    chk = 0.16 if (math.sin(ux*11.0)*math.sin(uy*11.0) > 0) else 0.0
                    if is_right:
                        att = 1.0 / (d2 + 0.18**2)
                    else:
                        att = 1.0 / max(d2, 1e-6)
                        if att > 35.0:
                            buf[idx] = 255; buf[idx+1] = 55; buf[idx+2] = 75
                            continue
                    val = att * (0.35 + chk)
                    buf[idx]   = clamp255(255.0 * (0.10 + 0.25*val) / (1.0 + 0.25*val))
                    buf[idx+1] = clamp255(255.0 * (0.16 + 0.72*val) / (1.0 + 0.72*val))
                    buf[idx+2] = clamp255(255.0 * (0.26 + 0.95*val) / (1.0 + 0.95*val))
            p = os.path.join(tmp, f"frame_{fi:03d}.ppm")
            write_ppm(p, buf)
            paths.append(p)
        encode_gif_mp4(paths, "02_sdf_torus_and_dipolar_lights")

def make_anim3_resolvent():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        nframes = 36
        for fi in range(nframes):
            ang = 2.0 * math.pi * fi / nframes
            eps = 0.09 + 0.14 * (0.5 + 0.5 * math.sin(ang))
            ox, oy = 0.45 * math.cos(ang), 0.45 * math.sin(ang)
            buf = bytearray(W * H * 3)
            for y in range(H):
                uy = -(y - H * 0.5) / (H * 0.36)
                row_off = y * W * 3
                for x in range(W):
                    idx = row_off + x * 3
                    if abs(x - W // 2) <= 1:
                        buf[idx:idx+3] = b"\xe2\xe8\xf0"
                        continue
                    is_right = (x >= W // 2)
                    cx = (W * 0.75) if is_right else (W * 0.25)
                    ux = (x - cx) / (H * 0.36)
                    px, py = ux + ox, uy + oy
                    if is_right:
                        d = px*px + eps*eps
                        rx, ry = px / d, eps / d
                        ph = math.atan2(ry, rx)
                        mag = math.sqrt(rx*rx + ry*ry)
                        lum = 0.25 + 0.75 * (mag / (mag + 2.0))
                        buf[idx]   = clamp255(255.0 * lum * (0.5 + 0.5*math.cos(ph)))
                        buf[idx+1] = clamp255(255.0 * lum * (0.5 + 0.5*math.cos(ph + 2.1)))
                        buf[idx+2] = clamp255(255.0 * lum * (0.5 + 0.5*math.cos(ph + 4.2)))
                    else:
                        if abs(px) < 0.06 or abs(py) < 0.06:
                            buf[idx] = 255; buf[idx+1] = 45; buf[idx+2] = 65
                        else:
                            mag = abs(1.0/px) + abs(1.0/py)
                            lum = mag / (mag + 2.5)
                            buf[idx]   = clamp255(255.0 * 0.18 * lum)
                            buf[idx+1] = clamp255(255.0 * 0.42 * lum)
                            buf[idx+2] = clamp255(255.0 * 0.75 * lum)
            p = os.path.join(tmp, f"frame_{fi:03d}.ppm")
            write_ppm(p, buf)
            paths.append(p)
        encode_gif_mp4(paths, "03_warp_divergence_and_resolvent")

if __name__ == "__main__":
    make_anim1_pbr()
    make_anim2_lights()
    make_anim3_resolvent()
    print("ALL 3 HD SHADER ANIMATIONS GENERATED!")
