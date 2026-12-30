#version 460 core
// Loop-Blinn Quadratic vertex shader.
// Interpolates affine Loop-Blinn (u, v) and barycentric (l0, l1, l2) coordinates across
// the viewport quad so fragment dFdx/dFdy execute real Iris Xe 2x2 hardware quad derivatives.

uniform vec2 u_resolution;
uniform vec2 u_p0;
uniform vec2 u_p1;
uniform vec2 u_p2;

out vec2 v_uv;
out vec3 v_bary;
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

    float detT = (u_p1.y - u_p2.y) * (u_p0.x - u_p2.x)
               + (u_p2.x - u_p1.x) * (u_p0.y - u_p2.y);
    float l0 = ((u_p1.y - u_p2.y) * (px.x - u_p2.x)
              + (u_p2.x - u_p1.x) * (px.y - u_p2.y)) / detT;
    float l1 = ((u_p2.y - u_p0.y) * (px.x - u_p2.x)
              + (u_p0.x - u_p2.x) * (px.y - u_p2.y)) / detT;
    float l2 = 1.0 - l0 - l1;

    // Loop-Blinn quadratic texture coordinates: p0=(0,0), p1=(0.5,0), p2=(1,1)
    v_uv = vec2(0.5 * l1 + l2, l2);
    v_bary = vec3(l0, l1, l2);
    v_pos = px;
    gl_Position = vec4(corner, 0.0, 1.0);
}
