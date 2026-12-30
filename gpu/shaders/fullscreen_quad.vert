#version 460 core
// Fullscreen quad vertex shader (4 vertices via GL_TRIANGLE_STRIP, no VBO needed).
// u_depth_ndc controls window depth d = 0.5 * u_depth_ndc + 0.5 for Early-Z culling.

uniform float u_depth_ndc;

void main() {
    const vec2 pos[4] = vec2[4](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    gl_Position = vec4(pos[gl_VertexID], u_depth_ndc, 1.0);
}
