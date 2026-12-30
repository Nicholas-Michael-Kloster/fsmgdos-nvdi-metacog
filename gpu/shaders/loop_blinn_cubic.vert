#version 460 core
// Loop-Blinn Cubic vertex shader.
// Interpolates affine (k, l, m) coordinates across the viewport quad via the precomputed
// 3x3 affine matrix u_klm_mat so fragment dFdx/dFdy compute real hardware 2x2 derivatives
// of c(k, l, m) = k^3 - l*m.

uniform vec2 u_resolution;
uniform mat3 u_klm_mat; // maps vec3(px.x, px.y, 1.0) -> vec3(k, l, m)

out vec3 v_klm;
out vec2 v_pos;

void main() {
    const vec2 ndc[4] = vec2[4](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    vec2 corner = ndc[gl_VertexID];
    vec2 px = (corner * 0.5 + 0.5) * u_resolution;

    v_klm = u_klm_mat * vec3(px, 1.0);
    v_pos = px;
    gl_Position = vec4(corner, 0.0, 1.0);
}
