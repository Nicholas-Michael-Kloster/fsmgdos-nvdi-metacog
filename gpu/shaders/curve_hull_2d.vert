#version 460 core
// Conservative-Rasterization Bandpass Edge Hull Pass 1B vertex shader.
// For each quadratic Bezier curve (p0, p1, p2) in SSBO binding 0, emits a tight
// oriented bounding quad (OBB) around the Bezier convex hull expanded by u_margin_px
// (default 1.75 px) so every pixel inside A_eps - A_{1-eps} is guaranteed tagged.
// Drawn with GL_TRIANGLES, vertex count = 6 * u_num_curves.

struct QuadCurve {
    vec2 p0;
    vec2 p1;
    vec2 p2;
    vec2 pad;
};

layout(std430, binding = 0) readonly buffer CurveBuffer {
    QuadCurve curves[];
};

uniform vec2 u_resolution;
uniform float u_margin_px;

void main() {
    int curve_idx = gl_VertexID / 6;
    int tri_v = gl_VertexID % 6;

    QuadCurve c = curves[curve_idx];
    vec2 chord = c.p2 - c.p0;
    float clen = length(chord);
    vec2 t_dir = (clen > 1e-6) ? (chord / clen) : vec2(1.0, 0.0);
    vec2 n_dir = vec2(-t_dir.y, t_dir.x);

    // Project all 3 control points onto local chord frame (t_dir, n_dir)
    vec2 d1 = c.p1 - c.p0;
    vec2 d2 = c.p2 - c.p0;
    float t1 = dot(d1, t_dir);
    float n1 = dot(d1, n_dir);
    float t2 = dot(d2, t_dir);

    float t_min = min(0.0, min(t1, t2)) - u_margin_px;
    float t_max = max(0.0, max(t1, t2)) + u_margin_px;
    float n_min = min(0.0, n1) - u_margin_px;
    float n_max = max(0.0, n1) + u_margin_px;

    // Two triangles forming the oriented bounding quad
    vec2 local_pt;
    if (tri_v == 0)      local_pt = vec2(t_min, n_min);
    else if (tri_v == 1) local_pt = vec2(t_max, n_min);
    else if (tri_v == 2) local_pt = vec2(t_max, n_max);
    else if (tri_v == 3) local_pt = vec2(t_min, n_min);
    else if (tri_v == 4) local_pt = vec2(t_max, n_max);
    else                 local_pt = vec2(t_min, n_max);

    vec2 px = c.p0 + t_dir * local_pt.x + n_dir * local_pt.y;
    vec2 ndc = (px / u_resolution) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
