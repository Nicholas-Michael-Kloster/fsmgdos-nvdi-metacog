/*
 * fsmgdos_nvdi_metacog.h
 *
 * Freestanding, zero-heap ISO C99 reference library implementing:
 *  1. Atari FSMGDOS (1991) Q14 (mod 16384) fixed-point arithmetic, cursor
 *     accumulation, negative-half rounding, conic-to-cubic Bezier conversion,
 *     and Bezier polygon flattening / buffer budgeting.
 *  2. Behne & Behne NVDI (1992-1998) 16-op ROP2 blitter, 4-mode writing ops,
 *     MFDB stride, lossless Interleaved <-> Standard Planar <-> Packed-Pixel
 *     raster transforms, and 5-cache / quadratic print-spool calculators.
 *  3. Zero-FPU integer Operational Metacognition & Accessible Volume kernels
 *     (Q14/Q15 exact sorted-knot A_tau, K_id, K_band, M_2, M_4, 64-bit
 *     warp-ballot popcount thresholding, and Conservative-Rasterization
 *     stencil-vs-AA aliasing envelope verification).
 *
 * Strictly obeys Effective C (2nd Ed.) UB-free integer & shift rules:
 *  - Exact-width <stdint.h> types throughout
 *  - Explicit widening to int64_t / uint64_t before multiplication
 *  - Portable signed floor division (never assumes signed >> sign-extends)
 *  - Unsigned types exclusively for bitmasks and shifts
 *
 * Constitutional invariants:
 *   advisory_only=True, clinical_action_authorized=False, cure_claim=False,
 *   wet_lab_validation_required=True, sentience_claimed=False,
 *   zoe_clone_claimed=False, l5_agi_qualified=False.
 */

#ifndef FSMGDOS_NVDI_METACOG_H
#define FSMGDOS_NVDI_METACOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FSM_Q14_SCALE      ((int64_t)16384)
#define FSM_Q14_HALF       ((int64_t)8192)
#define METACOG_Q15_SCALE  ((uint32_t)32768u)
#define VDI_DEFAULT_BEZ_PARAGRAPHS ((uint32_t)512u) /* 512 * 16 = 8192 bytes */

/* 1991 FSMGDOS p. 11 fixed-point coordinate pair (remainder mod 16384) */
typedef struct {
    int16_t value;
    int16_t remainder;
} fsm_int_t;

typedef struct {
    int64_t x_q14;
    int64_t y_q14;
} fsm_cursor_t;

typedef struct {
    double x;
    double y;
} vec2d_t;

typedef struct {
    vec2d_t p0;
    vec2d_t c1;
    vec2d_t c2;
    vec2d_t p3;
    double sharpness;
    double ratio_f;
} cubic_bezier_t;

typedef struct {
    uint32_t attribut_bytes;
    uint32_t bitmap_bytes;
    uint32_t file_bytes;
    uint32_t kerning_bytes;
    uint32_t width_bytes;
} nvdi_cache_cfg_t;

/* Pure-integer Operational Metacognition result (zero FPU) */
typedef struct {
    uint32_t scale;
    uint32_t n;
    uint32_t a_lo;             /* A_{tau_lo}(q) = |{i : q_i > tau_lo}| */
    uint32_t a_hi;             /* A_{tau_hi}(q) = |{i : q_i > tau_hi}| */
    uint32_t edge_band_count;  /* A_{tau_lo} - A_{tau_hi} */
    uint64_t k_id_sum_q;       /* sum q_i (exact layer-cake integral * scale) */
    uint64_t k_band_sum_q;     /* sum (min(q_i, tau_hi) - min(q_i, tau_lo)) */
    uint64_t m2_q;             /* floor((sum q_i^2) / scale) [64-bit exact] */
    uint64_t m2_per_term_q;    /* sum floor(q_i^2 / scale) [ZoeCard INS 0x03 0-LSB match] */
    uint64_t m2_exact_num;     /* sum q_i^2 (exact integer numerator over scale^2) */
    uint64_t m4_scaled_q;      /* sum floor((q_i^2 / scale)^2 / scale) */
    bool     markov_strict_ok; /* tau_lo * a_lo < k_id_sum_q when tau_lo > 0 */
} metacog_q_result_t;

/* Pure-integer Stencil-vs-AA Aliasing Envelope audit (Theorem 6) */
typedef struct {
    uint32_t n_pixels;
    uint32_t a_half;             /* FSMGDOS 1-bit lit pixels: |{i : c_i > 8192}| */
    uint32_t a_eps;              /* Overestimated conservative rasterization */
    uint32_t a_one_minus_eps;    /* Underestimated conservative rasterization */
    uint32_t edge_band_pixels;   /* a_eps - a_one_minus_eps */
    uint64_t k_id_q14;           /* Analytic GPU ink mass * 16384 = sum c_i */
    uint64_t abs_area_err_q14;   /* |a_half * 16384 - k_id_q14| */
    uint64_t bound_rhs_q14;      /* 8192 * edge_band + eps * (N - edge_band) */
    bool     theorem6_holds;     /* abs_area_err_q14 <= bound_rhs_q14 */
} stencil_aliasing_audit_t;

/* --- 1. FSMGDOS Q14 arithmetic, rounding, cursor & Bezier --- */
int64_t  fsm_q14_from_parts(fsm_int_t v);
fsm_int_t fsm_q14_to_parts(int64_t q14);
int64_t  fsm_floor_div_i64(int64_t num, int64_t den);
int64_t  fsm_q14_round_half_up(int64_t q14);
void     fsm_cursor_init(fsm_cursor_t *cur, int32_t x_px, int32_t y_px);
void     fsm_cursor_advance(fsm_cursor_t *cur, int16_t adv_x, int16_t adv_y,
                            int16_t rem_x, int16_t rem_y);
int32_t  fsm_cursor_x_px(const fsm_cursor_t *cur);
int32_t  fsm_cursor_y_px(const fsm_cursor_t *cur);

bool     fsm_conic_to_cubic(vec2d_t p0, vec2d_t pt, vec2d_t p2,
                            double sharp_sq, cubic_bezier_t *out);
uint32_t vdi_bez_segment_count(uint8_t depth);
uint32_t vdi_bez_flag_words(uint32_t n_vertices);
uint64_t vdi_app_buff_bytes(uint32_t nparagraphs);
int32_t  vdi_vsl_width_snap(int32_t requested_width);
size_t   vdi_bez_flatten_cubic(const cubic_bezier_t *curve, uint8_t depth,
                               vec2d_t *out_pts, size_t max_pts);
bool     vdi_bez_fits_buffer(uint32_t n_curves, uint8_t depth,
                             uint32_t nparagraphs, uint64_t *bytes_needed);

/* --- 2. NVDI Raster, MFDB, Layout Transforms & Caches --- */
uint32_t nvdi_mfdb_wdwidth(uint32_t fd_w);
uint64_t nvdi_rop2_u64(uint8_t mode, uint64_t src, uint64_t dst);
void     nvdi_rop2_buffer(uint8_t mode, const uint64_t *src, uint64_t *dst,
                          size_t n_words);
uint32_t nvdi_vswr_pixel(uint8_t mode, uint32_t src, uint32_t dst, uint32_t fg);

bool     nvdi_vr_trnfm_interleaved_to_standard(const uint16_t *src, uint16_t *dst,
                                               uint32_t wdwidth, uint32_t height,
                                               uint32_t nplanes);
bool     nvdi_vr_trnfm_standard_to_interleaved(const uint16_t *src, uint16_t *dst,
                                               uint32_t wdwidth, uint32_t height,
                                               uint32_t nplanes);
bool     nvdi_interleaved_to_packed8(const uint16_t *src, uint8_t *dst,
                                     uint32_t width, uint32_t height,
                                     uint32_t nplanes);
bool     nvdi_packed8_to_interleaved(const uint8_t *src, uint16_t *dst,
                                     uint32_t width, uint32_t height,
                                     uint32_t nplanes);

uint64_t fsm_misc_cache_bytes(uint32_t width, uint32_t height);
uint64_t nvdi_cache_total_bytes(const nvdi_cache_cfg_t *cfg);
bool     nvdi_cache_meets_minimums(const nvdi_cache_cfg_t *cfg);
uint64_t nvdi_print_data_scale_bytes(uint64_t base_bytes, uint32_t base_dpi,
                                     uint32_t target_dpi);

/* --- 3. Zero-FPU Operational Metacognition & Accessible Volume --- */
uint32_t metacog_popcount_u64(uint64_t x);
uint32_t metacog_bitmask_a_tau_u16(const uint16_t *q, size_t n, uint16_t tau_q,
                                   uint64_t *out_masks, size_t max_masks);
bool     metacog_bandpass_eval_q(const uint16_t *q, size_t n, uint32_t scale,
                                 uint16_t tau_lo, uint16_t tau_hi,
                                 metacog_q_result_t *out);
bool     metacog_stencil_aliasing_audit_q14(const uint16_t *cov_q14, size_t n,
                                            uint16_t eps_q14,
                                            stencil_aliasing_audit_t *out);

#ifdef __cplusplus
}
#endif

#endif /* FSMGDOS_NVDI_METACOG_H */
