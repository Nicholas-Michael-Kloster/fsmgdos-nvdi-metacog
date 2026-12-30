#version 460 core
// Shader 2b: Loop-Blinn Cubic Implicit Curve (c = k^3 - l*m) with REAL Hardware
// dFdx/dFdy Chain-Rule Analytic Anti-Aliasing (GPU Gems 3 Ch. 25, Theorem 4).
// Renders the FSMGDOS Conic-to-Cubic Quarter Circle (kappa = (4/3)*(sqrt(2)-1), Loop class).

in vec3 v_klm;
in vec2 v_pos;

uniform vec2 u_origin; // quarter-circle center (x0, y0)
uniform float u_radius;
uniform float u_sign;  // +1.0 if interior has c > 0, -1.0 if interior has c < 0

layout(location = 0) out float out_cov;

void main() {
    float k = v_klm.x;
    float l = v_klm.y;
    float m = v_klm.z;

    // Cubic implicit equation c(k, l, m) = k^3 - l*m
    float c = k * k * k - l * m;

    // Exact chain-rule partial derivatives using real Iris Xe hardware dFdx/dFdy
    vec2 dk = vec2(dFdx(k), dFdy(k));
    vec2 dl = vec2(dFdx(l), dFdy(l));
    vec2 dm = vec2(dFdx(m), dFdy(m));

    vec2 grad_c = (3.0 * k * k) * dk - l * dm - m * dl;
    float grad_len = max(length(grad_c), 1e-12);
    float sd_curve = (u_sign * c) / grad_len;
    float curve_alpha = clamp(0.5 + sd_curve, 0.0, 1.0);

    // Straight axes x = u_origin.x and y = u_origin.y closing the quarter disk
    float ax_x = clamp(0.5 + (v_pos.x - u_origin.x), 0.0, 1.0);
    float ax_y = clamp(0.5 + (v_pos.y - u_origin.y), 0.0, 1.0);
    float box_alpha = min(ax_x, ax_y);

    // Clip to quadrant bounding box [origin, origin + radius + 1.5]
    bool in_quad = (v_pos.x <= u_origin.x + u_radius + 1.5)
                && (v_pos.y <= u_origin.y + u_radius + 1.5);
    out_cov = in_quad ? min(curve_alpha, box_alpha) : 0.0;
}
