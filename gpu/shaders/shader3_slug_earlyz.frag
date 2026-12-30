#version 460 core
// Shader 3 (Bandpass Early-Z Pass 2): Hardware Early-Z Culled Slug Multi-Curve Analytic Shader.
// layout(early_fragment_tests) forces Intel Iris Xe HiZ / Early-Z silicon to reject all
// interior (A_{1-eps}) and exterior (A_eps^c) pixels (depth == 0.0) BEFORE launching any
// fragment shader threads; ONLY mesoscopic edge-band pixels (depth == 0.5) execute Slug.

layout(early_fragment_tests) in;

struct QuadCurve {
    vec2 p0;
    vec2 p1;
    vec2 p2;
    vec2 pad;
};

layout(std430, binding = 0) readonly buffer CurveBuffer {
    QuadCurve curves[];
};

uniform int u_num_curves;

layout(location = 0) out float out_cov;

float eval_slug_axis(vec2 pos, bool swap_xy) {
    float acc = 0.0;
    for (int i = 0; i < u_num_curves; ++i) {
        vec2 c0 = curves[i].p0;
        vec2 c1 = curves[i].p1;
        vec2 c2 = curves[i].p2;
        if (swap_xy) {
            c0 = c0.yx;
            c1 = c1.yx;
            c2 = c2.yx;
        }
        vec2 p0 = c0 - pos;
        vec2 p1 = c1 - pos;
        vec2 p2 = c2 - pos;

        uint shift = (uint(p0.y > 0.0) << 1u)
                   | (uint(p1.y > 0.0) << 2u)
                   | (uint(p2.y > 0.0) << 3u);
        uint code = (0x2E74u >> shift) & 3u;
        if (code == 0u) {
            continue;
        }

        vec2 a = p0 - 2.0 * p1 + p2;
        vec2 b = p0 - p1;
        vec2 c = p0;

        float t1, t2;
        if (abs(a.y) < 1e-6) {
            float denom = (abs(2.0 * b.y) < 1e-12) ? 1.0 : (2.0 * b.y);
            t1 = c.y / denom;
            t2 = t1;
        } else {
            float disc = max(b.y * b.y - a.y * c.y, 0.0);
            float sq = sqrt(disc);
            t1 = (b.y - sq) / a.y;
            t2 = (b.y + sq) / a.y;
        }

        if ((code & 1u) != 0u) {
            float x1 = (a.x * t1 - 2.0 * b.x) * t1 + c.x;
            acc += clamp(x1 + 0.5, 0.0, 1.0);
        }
        if ((code & 2u) != 0u) {
            float x2 = (a.x * t2 - 2.0 * b.x) * t2 + c.x;
            acc -= clamp(x2 + 0.5, 0.0, 1.0);
        }
    }
    return acc;
}

void main() {
    vec2 pos = gl_FragCoord.xy;
    float cov_h = eval_slug_axis(pos, false);
    float cov_v = eval_slug_axis(pos.yx, true);
    out_cov = clamp(0.5 * (abs(cov_h) + abs(cov_v)), 0.0, 1.0);
}
