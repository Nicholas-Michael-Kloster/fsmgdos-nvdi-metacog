/*
 * fsmgdos_nvdi_metacog.c
 *
 * Strict ISO C99 freestanding implementation (zero malloc/free, zero signed UB).
 */

#include "fsmgdos_nvdi_metacog.h"

#include <limits.h>
#include <math.h>

/* Portable Euclidean floor division for den > 0 without relying on
 * implementation-defined signed right shifts. */
int64_t fsm_floor_div_i64(int64_t num, int64_t den) {
    if (den <= 0) {
        return 0;
    }
    int64_t q = num / den;
    int64_t r = num % den;
    if (r < 0) {
        q -= 1;
    }
    return q;
}

int64_t fsm_q14_from_parts(fsm_int_t v) {
    /* Widen to int64_t BEFORE scaling to avoid signed overflow UB */
    return ((int64_t)v.value * FSM_Q14_SCALE) + (int64_t)v.remainder;
}

fsm_int_t fsm_q14_to_parts(int64_t q14) {
    int64_t whole = fsm_floor_div_i64(q14, FSM_Q14_SCALE);
    int64_t rem = q14 - (whole * FSM_Q14_SCALE);
    fsm_int_t out;
    if (whole > (int64_t)INT16_MAX) {
        whole = (int64_t)INT16_MAX;
    } else if (whole < (int64_t)INT16_MIN) {
        whole = (int64_t)INT16_MIN;
    }
    out.value = (int16_t)whole;
    out.remainder = (int16_t)rem;
    return out;
}

/* Exact FSMGDOS p. 15 rounding: floor(o + 0.5)
 * Examples: -1.5 (-24576) -> -1; -1.6 (-26214) -> -2; +0.5 (+8192) -> +1. */
int64_t fsm_q14_round_half_up(int64_t q14) {
    return fsm_floor_div_i64(q14 + FSM_Q14_HALF, FSM_Q14_SCALE);
}

void fsm_cursor_init(fsm_cursor_t *cur, int32_t x_px, int32_t y_px) {
    if (!cur) {
        return;
    }
    cur->x_q14 = (int64_t)x_px * FSM_Q14_SCALE;
    cur->y_q14 = (int64_t)y_px * FSM_Q14_SCALE;
}

void fsm_cursor_advance(fsm_cursor_t *cur, int16_t adv_x, int16_t adv_y,
                        int16_t rem_x, int16_t rem_y) {
    if (!cur) {
        return;
    }
    cur->x_q14 += ((int64_t)adv_x * FSM_Q14_SCALE) + (int64_t)rem_x;
    cur->y_q14 += ((int64_t)adv_y * FSM_Q14_SCALE) + (int64_t)rem_y;
}

int32_t fsm_cursor_x_px(const fsm_cursor_t *cur) {
    if (!cur) {
        return 0;
    }
    int64_t px = fsm_q14_round_half_up(cur->x_q14);
    if (px > (int64_t)INT32_MAX) return INT32_MAX;
    if (px < (int64_t)INT32_MIN) return INT32_MIN;
    return (int32_t)px;
}

int32_t fsm_cursor_y_px(const fsm_cursor_t *cur) {
    if (!cur) {
        return 0;
    }
    int64_t px = fsm_q14_round_half_up(cur->y_q14);
    if (px > (int64_t)INT32_MAX) return INT32_MAX;
    if (px < (int64_t)INT32_MIN) return INT32_MIN;
    return (int32_t)px;
}

/* FSMGDOS p. 11 conic-to-cubic conversion: s = sqrt(sharp), f = (4/3)*s/(s+1) */
bool fsm_conic_to_cubic(vec2d_t p0, vec2d_t pt, vec2d_t p2,
                        double sharp_sq, cubic_bezier_t *out) {
    if (!out || !(sharp_sq > 0.0) || !isfinite(sharp_sq)) {
        return false;
    }
    double s = sqrt(sharp_sq);
    double f = (4.0 / 3.0) * (s / (s + 1.0));
    out->p0 = p0;
    out->c1.x = p0.x + f * (pt.x - p0.x);
    out->c1.y = p0.y + f * (pt.y - p0.y);
    out->c2.x = p2.x + f * (pt.x - p2.x);
    out->c2.y = p2.y + f * (pt.y - p2.y);
    out->p3 = p2;
    out->sharpness = s;
    out->ratio_f = f;
    return true;
}

uint32_t vdi_bez_segment_count(uint8_t depth) {
    if (depth > 7u) {
        depth = 7u;
    }
    return 1u << depth;
}

uint32_t vdi_bez_flag_words(uint32_t n_vertices) {
    return (n_vertices + 1u) / 2u;
}

uint64_t vdi_app_buff_bytes(uint32_t nparagraphs) {
    return (uint64_t)nparagraphs * 16ull;
}

int32_t vdi_vsl_width_snap(int32_t requested_width) {
    if (requested_width <= 1) {
        return 1;
    }
    /* Round even widths down to nearest smaller odd width (NVDI 2.10 p. 52) */
    if ((requested_width % 2) == 0) {
        return requested_width - 1;
    }
    return requested_width;
}

size_t vdi_bez_flatten_cubic(const cubic_bezier_t *curve, uint8_t depth,
                             vec2d_t *out_pts, size_t max_pts) {
    if (!curve || !out_pts) {
        return 0;
    }
    uint32_t n_seg = vdi_bez_segment_count(depth);
    size_t n_pts = (size_t)n_seg + 1u;
    if (n_pts > max_pts) {
        return 0;
    }
    for (uint32_t i = 0; i <= n_seg; ++i) {
        double t = (double)i / (double)n_seg;
        double u = 1.0 - t;
        double b0 = u * u * u;
        double b1 = 3.0 * u * u * t;
        double b2 = 3.0 * u * t * t;
        double b3 = t * t * t;
        out_pts[i].x = b0 * curve->p0.x + b1 * curve->c1.x
                     + b2 * curve->c2.x + b3 * curve->p3.x;
        out_pts[i].y = b0 * curve->p0.y + b1 * curve->c1.y
                     + b2 * curve->c2.y + b3 * curve->p3.y;
    }
    return n_pts;
}

/* Each flattened polygon vertex uses 2 * int16_t = 4 bytes in GDOS polygon buffer */
bool vdi_bez_fits_buffer(uint32_t n_curves, uint8_t depth,
                         uint32_t nparagraphs, uint64_t *bytes_needed) {
    uint64_t segs = (uint64_t)vdi_bez_segment_count(depth);
    uint64_t pts = ((uint64_t)n_curves * segs) + 1ull;
    uint64_t req = pts * 4ull;
    if (bytes_needed) {
        *bytes_needed = req;
    }
    return req <= vdi_app_buff_bytes(nparagraphs);
}

/* --- 2. NVDI Raster, MFDB, Layout Transforms & Caches --- */

uint32_t nvdi_mfdb_wdwidth(uint32_t fd_w) {
    if (fd_w == 0u) {
        return 0u;
    }
    return ((fd_w - 1u) / 16u) + 1u;
}

/* Exact 16-op vro_cpyfm ROP2 table (NVDI 2.10 p. 65) operating on 64 bits at once */
uint64_t nvdi_rop2_u64(uint8_t mode, uint64_t src, uint64_t dst) {
    switch (mode & 0x0Fu) {
        case 0u:  return 0ull;
        case 1u:  return src & dst;
        case 2u:  return src & (~dst);
        case 3u:  return src;
        case 4u:  return (~src) & dst;
        case 5u:  return dst;
        case 6u:  return src ^ dst;
        case 7u:  return src | dst;
        case 8u:  return ~(src | dst);
        case 9u:  return ~(src ^ dst);
        case 10u: return ~dst;
        case 11u: return src | (~dst);
        case 12u: return ~src;
        case 13u: return (~src) | dst;
        case 14u: return ~(src & dst);
        case 15u: return UINT64_MAX;
        default:  return dst;
    }
}

void nvdi_rop2_buffer(uint8_t mode, const uint64_t *src, uint64_t *dst,
                      size_t n_words) {
    if (!src || !dst) {
        return;
    }
    for (size_t i = 0; i < n_words; ++i) {
        dst[i] = nvdi_rop2_u64(mode, src[i], dst[i]);
    }
}

uint32_t nvdi_vswr_pixel(uint8_t mode, uint32_t src, uint32_t dst, uint32_t fg) {
    switch (mode) {
        case 1u: return src;                        /* REPLACE */
        case 2u: return (src != 0u) ? src : dst;    /* TRANSPARENT */
        case 3u: return src ^ dst;                  /* XOR / EOR */
        case 4u: return (src == 0u) ? fg : dst;     /* REV. TRANSPARENT */
        default: return src;
    }
}

/* Atari ST/TT Interleaved Word-Planes -> VDI Standard Device-Independent Planes */
bool nvdi_vr_trnfm_interleaved_to_standard(const uint16_t *src, uint16_t *dst,
                                           uint32_t wdwidth, uint32_t height,
                                           uint32_t nplanes) {
    if (!src || !dst || wdwidth == 0u || height == 0u || nplanes == 0u || nplanes > 8u) {
        return false;
    }
    uint64_t plane_words = (uint64_t)wdwidth * (uint64_t)height;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t w = 0; w < wdwidth; ++w) {
            uint64_t cell = ((uint64_t)y * (uint64_t)wdwidth) + (uint64_t)w;
            uint64_t src_base = cell * (uint64_t)nplanes;
            for (uint32_t p = 0; p < nplanes; ++p) {
                dst[((uint64_t)p * plane_words) + cell] = src[src_base + (uint64_t)p];
            }
        }
    }
    return true;
}

bool nvdi_vr_trnfm_standard_to_interleaved(const uint16_t *src, uint16_t *dst,
                                           uint32_t wdwidth, uint32_t height,
                                           uint32_t nplanes) {
    if (!src || !dst || wdwidth == 0u || height == 0u || nplanes == 0u || nplanes > 8u) {
        return false;
    }
    uint64_t plane_words = (uint64_t)wdwidth * (uint64_t)height;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t w = 0; w < wdwidth; ++w) {
            uint64_t cell = ((uint64_t)y * (uint64_t)wdwidth) + (uint64_t)w;
            uint64_t dst_base = cell * (uint64_t)nplanes;
            for (uint32_t p = 0; p < nplanes; ++p) {
                dst[dst_base + (uint64_t)p] = src[((uint64_t)p * plane_words) + cell];
            }
        }
    }
    return true;
}

/* Interleaved Atari Planes (1..8 planes) -> VGA/ET4000 8-bit Packed Pixels */
bool nvdi_interleaved_to_packed8(const uint16_t *src, uint8_t *dst,
                                 uint32_t width, uint32_t height,
                                 uint32_t nplanes) {
    if (!src || !dst || width == 0u || height == 0u || nplanes == 0u || nplanes > 8u) {
        return false;
    }
    uint32_t wdwidth = nvdi_mfdb_wdwidth(width);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t word_idx = x / 16u;
            uint32_t bit_shift = 15u - (x % 16u);
            uint64_t base = (((uint64_t)y * (uint64_t)wdwidth) + (uint64_t)word_idx)
                          * (uint64_t)nplanes;
            uint32_t pix = 0u;
            for (uint32_t p = 0; p < nplanes; ++p) {
                uint32_t bit = ((uint32_t)src[base + (uint64_t)p] >> bit_shift) & 1u;
                pix |= (bit << p);
            }
            dst[((uint64_t)y * (uint64_t)width) + (uint64_t)x] = (uint8_t)pix;
        }
    }
    return true;
}

bool nvdi_packed8_to_interleaved(const uint8_t *src, uint16_t *dst,
                                 uint32_t width, uint32_t height,
                                 uint32_t nplanes) {
    if (!src || !dst || width == 0u || height == 0u || nplanes == 0u || nplanes > 8u) {
        return false;
    }
    uint32_t wdwidth = nvdi_mfdb_wdwidth(width);
    uint64_t total_words = (uint64_t)wdwidth * (uint64_t)height * (uint64_t)nplanes;
    for (uint64_t i = 0; i < total_words; ++i) {
        dst[i] = 0u;
    }
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t word_idx = x / 16u;
            uint32_t bit_shift = 15u - (x % 16u);
            uint64_t base = (((uint64_t)y * (uint64_t)wdwidth) + (uint64_t)word_idx)
                          * (uint64_t)nplanes;
            uint32_t pix = (uint32_t)src[((uint64_t)y * (uint64_t)width) + (uint64_t)x];
            for (uint32_t p = 0; p < nplanes; ++p) {
                if (((pix >> p) & 1u) != 0u) {
                    dst[base + (uint64_t)p] = (uint16_t)(dst[base + (uint64_t)p] | (uint16_t)(1u << bit_shift));
                }
            }
        }
    }
    return true;
}

uint64_t fsm_misc_cache_bytes(uint32_t width, uint32_t height) {
    return 84ull * ((uint64_t)width + (uint64_t)height);
}

uint64_t nvdi_cache_total_bytes(const nvdi_cache_cfg_t *cfg) {
    if (!cfg) {
        return 0ull;
    }
    return (uint64_t)cfg->attribut_bytes
         + (uint64_t)cfg->bitmap_bytes
         + (uint64_t)cfg->file_bytes
         + (uint64_t)cfg->kerning_bytes
         + (uint64_t)cfg->width_bytes;
}

/* Minimums from NVDI 3 (1994 p. 13, 1995 p. 16) & NVDI 5 (1998 pp. 25-26) */
bool nvdi_cache_meets_minimums(const nvdi_cache_cfg_t *cfg) {
    if (!cfg) {
        return false;
    }
    return (cfg->attribut_bytes >= 8192u)
        && (cfg->bitmap_bytes   >= 16384u)
        && (cfg->file_bytes     >= 32768u)
        && (cfg->kerning_bytes  >= 8192u)
        && (cfg->width_bytes    >= 8192u);
}

uint64_t nvdi_print_data_scale_bytes(uint64_t base_bytes, uint32_t base_dpi,
                                     uint32_t target_dpi) {
    if (base_dpi == 0u) {
        return 0ull;
    }
    uint64_t num = (uint64_t)target_dpi * (uint64_t)target_dpi;
    uint64_t den = (uint64_t)base_dpi * (uint64_t)base_dpi;
    /* Guard overflow via split quotient/remainder */
    uint64_t q = base_bytes / den;
    uint64_t r = base_bytes % den;
    return (q * num) + ((r * num) / den);
}

/* --- 3. Zero-FPU Operational Metacognition & Accessible Volume --- */

/* Portable SWAR 64-bit popcount (zero compiler-builtin dependency, strict C99) */
uint32_t metacog_popcount_u64(uint64_t x) {
    x = x - ((x >> 1u) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2u) & 0x3333333333333333ull);
    x = (x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0Full;
    return (uint32_t)((x * 0x0101010101010101ull) >> 56u);
}

/* GPU warp-ballot model: threshold into 64-bit unsigned predicate masks + popcount */
uint32_t metacog_bitmask_a_tau_u16(const uint16_t *q, size_t n, uint16_t tau_q,
                                   uint64_t *out_masks, size_t max_masks) {
    if (!q || n == 0u) {
        return 0u;
    }
    uint32_t total = 0u;
    size_t n_blocks = (n + 63u) / 64u;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint64_t mask = 0ull;
        size_t base = b * 64u;
        size_t lim = (base + 64u <= n) ? 64u : (n - base);
        for (size_t lane = 0; lane < lim; ++lane) {
            if (q[base + lane] > tau_q) {
                mask |= (1ull << (uint32_t)lane);
            }
        }
        total += metacog_popcount_u64(mask);
        if (out_masks && b < max_masks) {
            out_masks[b] = mask;
        }
    }
    return total;
}

/* Zero-FPU exact sorted-knot Lebesgue / Bandpass / M2 / M4 evaluation.
 * Works identically for Q14 (scale=16384) and Q15 (scale=32768 / TinyZoe). */
bool metacog_bandpass_eval_q(const uint16_t *q, size_t n, uint32_t scale,
                             uint16_t tau_lo, uint16_t tau_hi,
                             metacog_q_result_t *out) {
    if (!q || !out || n == 0u || scale == 0u || tau_lo > tau_hi) {
        return false;
    }
    uint32_t a_lo = 0u;
    uint32_t a_hi = 0u;
    uint64_t k_id = 0ull;
    uint64_t k_band = 0ull;
    uint64_t m2_num = 0ull;
    uint64_t m2_per_term = 0ull;
    uint64_t m4_scaled = 0ull;

    for (size_t i = 0; i < n; ++i) {
        uint32_t v = (uint32_t)q[i]; /* Widen BEFORE any multiply (Effective C) */
        k_id += (uint64_t)v;
        if (v > (uint32_t)tau_lo) {
            a_lo += 1u;
        }
        if (v > (uint32_t)tau_hi) {
            a_hi += 1u;
        }
        uint32_t c_hi = (v < (uint32_t)tau_hi) ? v : (uint32_t)tau_hi;
        uint32_t c_lo = (v < (uint32_t)tau_lo) ? v : (uint32_t)tau_lo;
        k_band += (uint64_t)(c_hi - c_lo);

        uint64_t v2 = (uint64_t)v * (uint64_t)v;
        m2_num += v2;
        uint64_t v2_q = v2 / (uint64_t)scale;
        m2_per_term += v2_q;
        m4_scaled += (v2_q * v2_q) / (uint64_t)scale;
    }

    out->scale = scale;
    out->n = (uint32_t)n;
    out->a_lo = a_lo;
    out->a_hi = a_hi;
    out->edge_band_count = a_lo - a_hi;
    out->k_id_sum_q = k_id;
    out->k_band_sum_q = k_band;
    out->m2_exact_num = m2_num;
    out->m2_q = m2_num / (uint64_t)scale;
    out->m2_per_term_q = m2_per_term;
    out->m4_scaled_q = m4_scaled;
    out->markov_strict_ok = (tau_lo == 0u)
        ? true
        : (((uint64_t)tau_lo * (uint64_t)a_lo) < k_id);
    return true;
}

/* Theorem 6 integer audit on Q14 pixel coverage field cov_q14[i] in [0, 16384] */
bool metacog_stencil_aliasing_audit_q14(const uint16_t *cov_q14, size_t n,
                                        uint16_t eps_q14,
                                        stencil_aliasing_audit_t *out) {
    if (!cov_q14 || !out || n == 0u || eps_q14 >= 8192u) {
        return false;
    }
    uint16_t hi_q14 = (uint16_t)(16384u - (uint32_t)eps_q14);
    uint32_t a_half = metacog_bitmask_a_tau_u16(cov_q14, n, 8192u, NULL, 0u);
    uint32_t a_eps = metacog_bitmask_a_tau_u16(cov_q14, n, eps_q14, NULL, 0u);
    uint32_t a_hi = metacog_bitmask_a_tau_u16(cov_q14, n, hi_q14, NULL, 0u);

    uint64_t k_id = 0ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t c = (uint32_t)cov_q14[i];
        if (c > 16384u) {
            return false;
        }
        k_id += (uint64_t)c;
    }

    uint64_t stencil_q14 = (uint64_t)a_half * 16384ull;
    uint64_t abs_err = (stencil_q14 >= k_id)
        ? (stencil_q14 - k_id)
        : (k_id - stencil_q14);
    uint32_t edge_px = a_eps - a_hi;
    uint64_t non_edge_px = (uint64_t)n - (uint64_t)edge_px;
    uint64_t rhs = (8192ull * (uint64_t)edge_px)
                 + ((uint64_t)eps_q14 * non_edge_px);

    out->n_pixels = (uint32_t)n;
    out->a_half = a_half;
    out->a_eps = a_eps;
    out->a_one_minus_eps = a_hi;
    out->edge_band_pixels = edge_px;
    out->k_id_q14 = k_id;
    out->abs_area_err_q14 = abs_err;
    out->bound_rhs_q14 = rhs;
    out->theorem6_holds = (abs_err <= rhs);
    return true;
}
