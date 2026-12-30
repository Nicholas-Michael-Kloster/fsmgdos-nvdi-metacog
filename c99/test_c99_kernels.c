/*
 * test_c99_kernels.c
 *
 * Exhaustive freestanding C99 verification harness compiled with
 * -std=c99 -Wall -Wextra -Werror -pedantic -fsanitize=undefined,address.
 */

#include "fsmgdos_nvdi_metacog.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void test_fsm_q14_and_cursor(void) {
    /* Manual p. 15 rounding examples: -1.5 -> -1, -1.6 -> -2 */
    assert(fsm_q14_round_half_up(-24576) == -1);
    assert(fsm_q14_round_half_up(-26214) == -2);
    assert(fsm_q14_round_half_up(-8192)  ==  0);
    assert(fsm_q14_round_half_up(8192)   ==  1);
    assert(fsm_q14_round_half_up(24576)  ==  2);

    /* Round-trip parts encoding */
    fsm_int_t p = fsm_q14_to_parts(-24576);
    assert(p.value == -2 && p.remainder == 8192);
    assert(fsm_q14_from_parts(p) == -24576);

    /* Sub-pixel cursor drift elimination: 10 glyphs of 1.5 px advance = exact 15 px */
    fsm_cursor_t cur;
    fsm_cursor_init(&cur, 0, 0);
    for (int i = 0; i < 10; ++i) {
        fsm_cursor_advance(&cur, 1, 0, 8192, 0);
    }
    assert(fsm_cursor_x_px(&cur) == 15);
    assert(fsm_cursor_y_px(&cur) == 0);
}

static void test_conic_and_bezier(void) {
    /* Parabola s=1 => f = 2/3 */
    cubic_bezier_t cb;
    vec2d_t p0 = {0.0, 0.0}, pt = {1.0, 2.0}, p2 = {2.0, 0.0};
    assert(fsm_conic_to_cubic(p0, pt, p2, 1.0, &cb));
    assert(fabs(cb.ratio_f - (2.0 / 3.0)) < 1e-12);

    /* Quarter circle s=sqrt(2)/2 => sharp = 0.5, f = (4/3)*(sqrt(2)-1) */
    vec2d_t q0 = {1.0, 0.0}, qt = {1.0, 1.0}, q2 = {0.0, 1.0};
    assert(fsm_conic_to_cubic(q0, qt, q2, 0.5, &cb));
    double expected_kappa = (4.0 / 3.0) * (sqrt(2.0) - 1.0);
    assert(fabs(cb.ratio_f - expected_kappa) < 1e-12);

    /* Flatten at depth 7 (128 segments -> 129 points) and verify radial accuracy */
    vec2d_t pts[130];
    size_t n = vdi_bez_flatten_cubic(&cb, 7u, pts, 130u);
    assert(n == 129u);
    double max_r_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = hypot(pts[i].x, pts[i].y);
        double err = fabs(r - 1.0);
        if (err > max_r_err) max_r_err = err;
    }
    assert(max_r_err < 0.000273);

    /* Packing & 8KB default buffer budget check */
    assert(vdi_bez_flag_words(1u) == 1u);
    assert(vdi_bez_flag_words(4u) == 2u);
    assert(vdi_bez_flag_words(5u) == 3u);
    assert(vdi_app_buff_bytes(VDI_DEFAULT_BEZ_PARAGRAPHS) == 8192ull);

    uint64_t bytes = 0ull;
    assert(vdi_bez_fits_buffer(15u, 7u, VDI_DEFAULT_BEZ_PARAGRAPHS, &bytes));
    assert(bytes == 7684ull);
    assert(!vdi_bez_fits_buffer(17u, 7u, VDI_DEFAULT_BEZ_PARAGRAPHS, &bytes));
    assert(bytes == 8708ull);

    /* Odd line-width snapping */
    assert(vdi_vsl_width_snap(1) == 1);
    assert(vdi_vsl_width_snap(2) == 1);
    assert(vdi_vsl_width_snap(4) == 3);
    assert(vdi_vsl_width_snap(5) == 5);
}

static void test_nvdi_rop2_and_transforms(void) {
    /* Exhaustive 16-op ROP2 bijection across all 4 (src, dst) bit pairs */
    uint8_t seen[16] = {0};
    for (uint8_t m = 0u; m < 16u; ++m) {
        uint8_t tt = 0u;
        for (uint8_t s = 0u; s < 2u; ++s) {
            for (uint8_t d = 0u; d < 2u; ++d) {
                uint64_t r = nvdi_rop2_u64(m, (uint64_t)s, (uint64_t)d) & 1ull;
                tt |= (uint8_t)(r << ((s * 2u) + d));
            }
        }
        assert(seen[tt] == 0u);
        seen[tt] = 1u;
    }

    /* Lossless Interleaved <-> Standard Planar <-> Packed-Pixel round trip */
    enum { W = 20, H = 6, NP = 4, WDW = 2 };
    uint8_t orig[W * H];
    uint8_t roundtrip[W * H];
    uint16_t inter[WDW * H * NP];
    uint16_t std_pl[WDW * H * NP];
    uint16_t inter2[WDW * H * NP];

    for (uint32_t i = 0; i < W * H; ++i) {
        orig[i] = (uint8_t)((i * 7u + 3u) & 0x0Fu);
    }
    assert(nvdi_mfdb_wdwidth(W) == WDW);
    assert(nvdi_packed8_to_interleaved(orig, inter, W, H, NP));
    assert(nvdi_vr_trnfm_interleaved_to_standard(inter, std_pl, WDW, H, NP));
    assert(nvdi_vr_trnfm_standard_to_interleaved(std_pl, inter2, WDW, H, NP));
    assert(memcmp(inter, inter2, sizeof(inter)) == 0);
    assert(nvdi_interleaved_to_packed8(inter2, roundtrip, W, H, NP));
    assert(memcmp(orig, roundtrip, sizeof(orig)) == 0);

    /* Caches & quadratic print scaling */
    assert(fsm_misc_cache_bytes(24u, 36u) == 5040ull);
    nvdi_cache_cfg_t cfg = {32000u, 64000u, 128000u, 16000u, 32000u};
    assert(nvdi_cache_total_bytes(&cfg) == 272000ull);
    assert(nvdi_cache_meets_minimums(&cfg));
    assert(nvdi_print_data_scale_bytes(1000000ull, 300u, 600u) == 4000000ull);
}

static void test_zero_fpu_metacognition(void) {
    /* Q15 TinyZoe parity test: probs [0.70, 0.20, 0.08, 0.02] * 32768 */
    uint16_t q15[4] = {22938u, 6554u, 2621u, 655u}; /* sum == 32768 */
    uint64_t masks[1] = {0ull};
    uint32_t a_lo = metacog_bitmask_a_tau_u16(q15, 4u, 1638u, masks, 1u);
    assert(a_lo == 3u);
    assert(masks[0] == 0x7ull); /* lanes 0, 1, 2 */

    metacog_q_result_t res;
    assert(metacog_bandpass_eval_q(q15, 4u, METACOG_Q15_SCALE, 1638u, 8192u, &res));
    assert(res.a_lo == 3u);
    assert(res.a_hi == 1u);
    assert(res.edge_band_count == 2u);
    assert(res.k_id_sum_q == 32768ull);
    assert(res.markov_strict_ok);

    /* Theorem 6 Stencil-vs-AA Aliasing Envelope audit on synthetic 'm' scanline */
    uint16_t cov[12] = {
        0u, 16384u, 16384u, 0u,
        16384u, 8192u, 0u,
        16384u, 16384u, 4096u, 12288u, 0u
    };
    stencil_aliasing_audit_t audit;
    assert(metacog_stencil_aliasing_audit_q14(cov, 12u, 164u, &audit));
    assert(audit.theorem6_holds);
    assert(audit.a_half == 6u);          /* five 16384 + one 12288 */
    assert(audit.edge_band_pixels == 3u); /* 8192, 4096, 12288 */
}

int main(void) {
    test_fsm_q14_and_cursor();
    test_conic_and_bezier();
    test_nvdi_rop2_and_transforms();
    test_zero_fpu_metacognition();
    printf("ALL C99 KERNEL TESTS PASSED (UBSan/ASan clean)\n");
    return 0;
}
