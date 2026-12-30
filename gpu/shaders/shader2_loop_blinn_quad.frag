#version 460 core
// Shader 2a: Loop-Blinn Quadratic Implicit Curve (q = u^2 - v) with REAL Hardware
// dFdx/dFdy Chain-Rule Analytic Anti-Aliasing (GPU Gems 3 Ch. 25, Theorem 4).

in vec2 v_uv;
in vec3 v_bary;
in vec2 v_pos;

uniform vec2 u_p0;
uniform vec2 u_p1;
uniform vec2 u_p2;

layout(location = 0) out float out_cov;

void main() {
    float u = v_uv.x;
    float v = v_uv.y;

    // Implicit quadratic value q(u, v) = u^2 - v (q <= 0 inside parabola)
    float q = u * u - v;

    // Real Intel Iris Xe hardware 2x2 quad partial derivatives via chain rule
    vec2 du = vec2(dFdx(u), dFdy(u));
    vec2 dv = vec2(dFdx(v), dFdy(v));
    vec2 grad_q = 2.0 * u * du - dv;
    float grad_len = max(length(grad_q), 1e-12);
    float sd_curve = q / grad_len;
    float curve_alpha = clamp(0.5 - sd_curve, 0.0, 1.0);

    // Base chord p0 -> p2 signed-distance AA (sign oriented toward control point p1)
    vec2 ch = u_p2 - u_p0;
    float ch_len = max(length(ch), 1e-12);
    vec2 n = vec2(-ch.y, ch.x) / ch_len;
    if (dot(u_p1 - u_p0, n) < 0.0) {
        n = -n;
    }
    float chord_sd = dot(v_pos - u_p0, n);
    float chord_alpha = clamp(0.5 + chord_sd, 0.0, 1.0);

    // Restrict strictly to convex-hull neighborhood of (p0, p1, p2)
    bool in_bounds = (v_bary.x >= -0.25) && (v_bary.y >= -0.25) && (v_bary.z >= -0.25);
    out_cov = in_bounds ? min(curve_alpha, chord_alpha) : 0.0;
}
