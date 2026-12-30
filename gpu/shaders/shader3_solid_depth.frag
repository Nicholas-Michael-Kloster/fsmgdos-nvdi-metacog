#version 460 core
// Helper fragment shader for Bandpass Pass 1A (solid interior fill, depth = 0.0)
// and Pass 1B (conservative edge-hull depth tag, depth = 0.5).

uniform float u_color;
uniform float u_frag_depth;

layout(location = 0) out float out_cov;

void main() {
    out_cov = u_color;
    gl_FragDepth = u_frag_depth;
}
