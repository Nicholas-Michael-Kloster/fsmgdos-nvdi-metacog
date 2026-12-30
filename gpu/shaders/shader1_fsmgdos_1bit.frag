#version 460 core
// Shader 1: Atari FSMGDOS (1991) 1-Bit Stencil Reference (A_0.5 = 1[c > 0.5]).
// Evaluates hard 1-bit pixel-center coverage on the scaled canonical glyphs:
//   u_mode == 0: Parabolic Arch p0=(2,2), p1=(16,30), p2=(30,2) scaled by u_scale + u_offset
//   u_mode == 1: FSMGDOS p. 3 'm' glyph (14x14 base with 1.5 px middle stem) scaled by u_scale + u_offset

uniform int u_mode;
uniform float u_scale;
uniform vec2 u_offset;

layout(location = 0) out float out_cov;

void main() {
    // gl_FragCoord.xy is pixel center (i + 0.5, j + 0.5) in framebuffer pixels
    vec2 p = (gl_FragCoord.xy - u_offset) / u_scale;
    float lit = 0.0;

    if (u_mode == 0) {
        // Canonical Parabolic Arch: x in (2, 30), y in (2, 2 + 56*t*(1-t)), t=(x-2)/28
        if (p.x > 2.0 && p.x < 30.0 && p.y > 2.0) {
            float t = (p.x - 2.0) / 28.0;
            float y_top = 2.0 + 56.0 * t * (1.0 - t);
            if (p.y < y_top) {
                lit = 1.0;
            }
        }
    } else {
        // Canonical FSMGDOS p. 3 'm' glyph (left stem, 1.5 px middle stem, right stem, top bar)
        bool in_left  = (p.x > 2.0  && p.x < 4.0  && p.y > 2.0  && p.y < 10.0);
        bool in_mid   = (p.x > 6.25 && p.x < 7.75 && p.y > 2.0  && p.y < 10.0);
        bool in_right = (p.x > 10.0 && p.x < 12.0 && p.y > 2.0  && p.y < 10.0);
        bool in_top   = (p.x > 2.0  && p.x < 12.0 && p.y > 10.0 && p.y < 11.5);
        if (in_left || in_mid || in_right || in_top) {
            lit = 1.0;
        }
    }

    out_cov = lit;
}
