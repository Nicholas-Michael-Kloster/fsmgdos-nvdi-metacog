#version 460 core
// Hardware Stencil Winding Pass 1A vertex shader (Loop-Blinn / NV_path_rendering style).
// Emits triangle fan (u_origin, p0_i, p2_i) for each quadratic curve i in SSBO binding 0.
// Drawn with GL_TRIANGLES, vertex count = 3 * u_num_curves.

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
uniform vec2 u_origin;

void main() {
    int curve_idx = gl_VertexID / 3;
    int corner = gl_VertexID % 3;
    vec2 px = u_origin;
    if (corner == 1) {
        px = curves[curve_idx].p0;
    } else if (corner == 2) {
        px = curves[curve_idx].p2;
    }
    vec2 ndc = (px / u_resolution) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
}
