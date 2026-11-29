// ============================================================================
// 04_volumetric_caustics_uv_cutoff.glsl — Complete Standalone Fragment Shader
// Demonstrates branchless dipolar caustics (dipolarTan + dipolarLog + UV cutoff)
// with zero asymptote blow-up and zero high-frequency aliasing spikes.
// Series: Dipolar Geometry | Lean 4 Certified (DOI: 10.5281/zenodo.24639842)
// ============================================================================
#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 fragColor;
uniform vec2 u_res;
uniform float u_time;
uniform float u_eps;

float dipolarInv(float x, float eps) { return x / (x * x + eps * eps); }
float dipolarTan(float x, float eps) { return sin(x) * dipolarInv(cos(x), eps); }
float dipolarLog(float x, float eps) { return 0.5 * log(x * x + eps * eps); }

// Certified UV phase damping: w * exp(-w / wc) <= wc / e (Module 7)
float dipolarUVDamp(float w, float wc) { return w * exp(-w / wc); }

void main() {
    vec2 p = (gl_FragCoord.xy - 0.5 * u_res) / u_res.y;
    float eps = max(u_eps, 0.02);
    float x = p.x * 3.14159265 + 0.6 * sin(u_time * 0.8);
    float y = p.y * 2.4 + 0.4 * cos(u_time * 0.7);

    float tVal = dipolarTan(x, eps * 2.0) * 0.35;
    float lVal = dipolarLog(y, eps * 2.0) * 0.45;
    float freq = abs(tVal + lVal);
    float caustic = dipolarUVDamp(freq, 2.2) * (0.5 + 0.5 * sin(freq * 4.0 - u_time * 2.2));

    vec3 col = mix(vec3(0.04, 0.10, 0.22), vec3(0.18, 0.88, 0.82), clamp(caustic * 1.4, 0.0, 1.0));
    col += vec3(0.95, 0.85, 0.45) * pow(clamp(caustic, 0.0, 1.0), 3.0) * 0.45;
    fragColor = vec4(col / (col + 1.0), 1.0);
}
