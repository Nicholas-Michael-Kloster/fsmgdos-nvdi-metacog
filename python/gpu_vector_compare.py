#!/usr/bin/env python3
"""Side-by-side mathematical & empirical comparison of 4 vector/glyph rasterizers:
  1. Atari FSMGDOS (1991): conic->cubic (f=4/3*s/(s+1)) -> 2^d polygon -> 1-bit stencil (A_0.5)
  2. Loop-Blinn (2005 / GPU Gems 3 Ch. 25): implicit quadratic u^2-v & cubic k^3-lm + gradient AA
  3. Slug (2017): exact quadratic ray-intersection roots + clamped analytic pixel coverage
  4. MSDF (2015): 3-channel edge-colored median(r, g, b) signed distance + fwidth AA

Benchmarks real 2D glyphs including:
  - FSMGDOS p. 3 'm' stem-quantization model at 91 dpi (ST High) vs 300 dpi (SLM Laser)
  - Quadratic arch glyph & circular 'O' ring (comparing exact analytic area against all 4 engines)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
import numpy as np

from fsmgdos_nvdi_ref import CubicBezier, Vec2d, c99_audit_stencil_aliasing, load_c99_lib


# --- 1. Loop-Blinn Cubic Classifier (GPU Gems 3 Ch. 25, with a3 = b2 . (b1 x b0) fix) ---

def classify_loop_blinn_cubic(
    b0: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    b3: tuple[float, float],
    eps: float = 1e-9,
) -> dict:
    """Classify an integral planar cubic Bezier into one of the 6 Loop-Blinn projective types."""
    v0 = np.array([b0[0], b0[1], 1.0], dtype=float)
    v1 = np.array([b1[0], b1[1], 1.0], dtype=float)
    v2 = np.array([b2[0], b2[1], 1.0], dtype=float)
    v3 = np.array([b3[0], b3[1], 1.0], dtype=float)

    a1 = float(np.dot(v0, np.cross(v3, v2)))
    a2 = float(np.dot(v1, np.cross(v0, v3)))
    a3 = float(np.dot(v2, np.cross(v1, v0)))  # Corrected from print typo (b1 x b1)

    d1 = a1 - 2.0 * a2 + 3.0 * a3
    d2 = -a2 + 3.0 * a3
    d3 = 3.0 * a3

    discr_core = 3.0 * d2 * d2 - 4.0 * d1 * d3
    discr_I = d1 * d1 * discr_core

    if abs(d1) <= eps and abs(d2) <= eps and abs(d3) <= eps:
        ctype = "line_or_point"
    elif abs(d1) <= eps and abs(d2) <= eps:
        ctype = "quadratic"
    elif abs(d1) <= eps:
        ctype = "cusp_at_infinity"
    elif discr_core > eps:
        ctype = "serpentine"
    elif discr_core < -eps:
        ctype = "loop"
    else:
        ctype = "cusp_finite"

    return {
        "class": ctype,
        "a": [round(a1, 6), round(a2, 6), round(a3, 6)],
        "d": [round(d1, 6), round(d2, 6), round(d3, 6)],
        "discr_I": round(discr_I, 6),
    }


def loop_blinn_quadratic_coverage(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    width: int,
    height: int,
) -> np.ndarray:
    """Evaluate Loop-Blinn implicit quadratic q(u, v) = u^2 - v with exact chain-rule gradient AA
    over a pixel grid [0, width) x [0, height) for the convex hull triangle (p0, p1, p2)."""
    xs = np.arange(width, dtype=float) + 0.5
    ys = np.arange(height, dtype=float) + 0.5
    X, Y = np.meshgrid(xs, ys)

    # Barycentric coordinates of pixel centers in triangle (p0, p1, p2)
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    detT = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(detT) < 1e-12:
        return np.zeros((height, width), dtype=float)

    l0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / detT
    l1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / detT
    l2 = 1.0 - l0 - l1

    # Linear functionals for u, v: (0,0), (0.5, 0), (1, 1)
    u = 0.5 * l1 + 1.0 * l2
    v = 1.0 * l2

    # Exact screen-space partial derivatives of affine barycentrics
    dl1_dx = (y2 - y0) / detT
    dl1_dy = (x0 - x2) / detT
    dl0_dx = (y1 - y2) / detT
    dl0_dy = (x2 - x1) / detT
    dl2_dx = -(dl0_dx + dl1_dx)
    dl2_dy = -(dl0_dy + dl1_dy)

    du_dx = 0.5 * dl1_dx + dl2_dx
    du_dy = 0.5 * dl1_dy + dl2_dy
    dv_dx = dl2_dx
    dv_dy = dl2_dy

    # Loop-Blinn implicit value & chain-rule gradient (GPU Gems 3 Ch. 25)
    q = u * u - v
    dq_dx = 2.0 * u * du_dx - dv_dx
    dq_dy = 2.0 * u * du_dy - dv_dy
    grad_norm = np.maximum(np.hypot(dq_dx, dq_dy), 1e-12)
    sd = q / grad_norm

    # Inside curve AND inside triangle hull (with 1-pixel edge AA on straight chord p0->p2)
    curve_alpha = np.clip(0.5 - sd, 0.0, 1.0)
    # Straight chord p0 -> p2 half-plane AA (signed distance to line p0->p2)
    ch_dx, ch_dy = x2 - x0, y2 - y0
    ch_len = math.hypot(ch_dx, ch_dy)
    # Sign chosen so p1 is on positive side of chord
    nx, ny = -ch_dy / ch_len, ch_dx / ch_len
    if (x1 - x0) * nx + (y1 - y0) * ny < 0.0:
        nx, ny = -nx, -ny
    chord_sd = (X - x0) * nx + (Y - y0) * ny
    chord_alpha = np.clip(0.5 + chord_sd, 0.0, 1.0)

    # Combine curve coverage and base-chord clip within triangle neighborhood
    in_bounds = (l0 >= -0.25) & (l1 >= -0.25) & (l2 >= -0.25)
    return np.where(in_bounds, np.minimum(curve_alpha, chord_alpha), 0.0)


# --- 2. Slug (2017) Exact Quadratic Bezier Analytic Coverage ---

@dataclass
class QuadSeg:
    p0: tuple[float, float]
    p1: tuple[float, float]
    p2: tuple[float, float]


def slug_analytic_coverage(
    curves: Sequence[QuadSeg],
    width: int,
    height: int,
) -> np.ndarray:
    """Slug-style exact analytic quadratic ray-intersection coverage (horizontal + vertical passes)
    using a*t^2 - 2*b*t + c = 0 (Theorem 5) with clamped 1-pixel window contributions."""
    xs = np.arange(width, dtype=float) + 0.5
    ys = np.arange(height, dtype=float) + 0.5
    X, Y = np.meshgrid(xs, ys)

    cov_h = np.zeros((height, width), dtype=float)
    cov_v = np.zeros((height, width), dtype=float)

    def accumulate_axis(segs: Sequence[QuadSeg], gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(gx)
        for seg in segs:
            x0, y0 = seg.p0
            x1, y1 = seg.p1
            x2, y2 = seg.p2
            # Shift segment relative to pixel center
            p0x, p0y = x0 - gx, y0 - gy
            p1x, p1y = x1 - gx, y1 - gy
            p2x, p2y = x2 - gx, y2 - gy

            # Equivalence-class root eligibility bitmask (Lengyel 2017, code = (0x2E74 >> shift) & 3)
            shift = (
                ((p0y > 0.0).astype(np.int32) << 1)
                | ((p1y > 0.0).astype(np.int32) << 2)
                | ((p2y > 0.0).astype(np.int32) << 3)
            )
            # Only evaluate curves that straddle y = 0
            code = (0x2E74 >> shift) & 3
            active = code != 0
            if not np.any(active):
                continue

            ay = p0y - 2.0 * p1y + p2y
            by = p0y - p1y
            cy = p0y

            ax = p0x - 2.0 * p1x + p2x
            bx = p0x - p1x
            cx = p0x

            disc = np.maximum(by * by - ay * cy, 0.0)
            sqrt_d = np.sqrt(disc)

            # Linear limit a_y -> 0 (Theorem 5): t = c_y / (2 * b_y)
            linear = np.abs(ay) < 1e-9
            safe_ay = np.where(linear, 1.0, ay)
            safe_2by = np.where(np.abs(2.0 * by) < 1e-12, 1.0, 2.0 * by)
            t1 = np.where(linear, cy / safe_2by, (by - sqrt_d) / safe_ay)
            t2 = np.where(linear, cy / safe_2by, (by + sqrt_d) / safe_ay)

            x_t1 = (ax * t1 - 2.0 * bx) * t1 + cx
            x_t2 = (ax * t2 - 2.0 * bx) * t2 + cx

            # Root 1 contributes positive crossing; root 2 contributes negative crossing
            use1 = (code & 1) != 0
            use2 = (code & 2) != 0
            acc += np.where(use1, np.clip(x_t1 + 0.5, 0.0, 1.0), 0.0)
            acc -= np.where(use2, np.clip(x_t2 + 0.5, 0.0, 1.0), 0.0)
        return acc

    cov_h = accumulate_axis(curves, X, Y)
    # Swap axes (x <-> y) for vertical ray pass and combine
    swapped = [QuadSeg((s.p0[1], s.p0[0]), (s.p1[1], s.p1[0]), (s.p2[1], s.p2[0])) for s in curves]
    cov_v = accumulate_axis(swapped, Y, X)
    # Non-zero winding coverage averaged cleanly across orthogonal ray axes
    return np.clip(0.5 * (np.abs(cov_h) + np.abs(cov_v)), 0.0, 1.0)


# --- 3. MSDF (2015) Edge-Colored 3-Channel Signed Distance Field ---

def msdf_box_corner_coverage(
    rect: tuple[float, float, float, float],
    width: int,
    height: int,
) -> np.ndarray:
    """Exact 3-channel MSDF median(r, g, b) coverage preserving sharp 90-degree corners
    on an axis-aligned rectangle (x0, y0, x1, y1), avoiding single-channel SDF corner rounding."""
    x0, y0, x1, y1 = rect
    xs = np.arange(width, dtype=float) + 0.5
    ys = np.arange(height, dtype=float) + 0.5
    X, Y = np.meshgrid(xs, ys)

    # Signed distances to 4 oriented edges (positive inside)
    d_left = X - x0
    d_right = x1 - X
    d_bot = Y - y0
    d_top = y1 - Y

    # Edge coloring: Red = horizontal edges, Green = vertical edges, Blue = min(all 4)
    # At every corner, median(r, g, b) recovers exact sharp corner min(d_left, d_right, d_bot, d_top)
    r_ch = np.minimum(d_left, d_right)
    g_ch = np.minimum(d_bot, d_top)
    b_ch = np.minimum(r_ch, g_ch)

    # Median of 3 channels: max(min(r, g), min(max(r, g), b))
    sd_msdf = np.maximum(np.minimum(r_ch, g_ch), np.minimum(np.maximum(r_ch, g_ch), b_ch))
    # Screen-space gradient is 1.0 px/px for unit-scale SDF; linear ramp alpha = clamp(sd + 0.5, 0, 1)
    return np.clip(sd_msdf + 0.5, 0.0, 1.0)


# --- 4. Exact Supersampled Analytic Ground-Truth Coverage (16x16 = 256 subsamples/pixel) ---

def exact_supersampled_coverage(
    inside_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    width: int,
    height: int,
    sub: int = 16,
) -> np.ndarray:
    """Reference 256-sample/pixel ground-truth analytic coverage."""
    offsets = (np.arange(sub, dtype=float) + 0.5) / float(sub)
    acc = np.zeros((height, width), dtype=float)
    base_x = np.arange(width, dtype=float)
    base_y = np.arange(height, dtype=float)
    BX, BY = np.meshgrid(base_x, base_y)
    for oy in offsets:
        for ox in offsets:
            acc += inside_fn(BX + ox, BY + oy).astype(float)
    return acc / float(sub * sub)


def exact_disjoint_rects_coverage(
    rects: Sequence[tuple[float, float, float, float]],
    width: int,
    height: int,
) -> np.ndarray:
    """Exact analytic pixel-cell intersection area for disjoint axis-aligned rectangles."""
    bx = np.arange(width, dtype=float)[None, :]
    by = np.arange(height, dtype=float)[:, None]
    cov = np.zeros((height, width), dtype=float)
    for x0, y0, x1, y1 in rects:
        dx = np.clip(np.minimum(bx + 1.0, x1) - np.maximum(bx, x0), 0.0, 1.0)
        dy = np.clip(np.minimum(by + 1.0, y1) - np.maximum(by, y0), 0.0, 1.0)
        cov += dx * dy
    return np.clip(cov, 0.0, 1.0)


def run_benchmark_comparison() -> dict:
    """Run all 4 rasterization benchmarks and compare against exact analytic area."""
    lib = load_c99_lib()

    # Experiment A: FSMGDOS p. 3 'm' glyph (two 2.0 px outer stems + one 1.5 px middle stem, height 10 px)
    # Placed at sub-pixel origin x = 2.0 -> outer stems [2, 4], [10, 12], middle stem [6.25, 7.75] (width 1.5 px!)
    # Plus top bar connecting stems [2, 12] x [10, 11.5]
    W_m, H_m = 14, 14
    stems = [
        (2.0, 2.0, 4.0, 10.0),    # Left stem: 2.0 x 8.0 = 16.0 px^2
        (6.25, 2.0, 7.75, 10.0),  # Middle stem: 1.5 x 8.0 = 12.0 px^2 (THE FSMGDOS p.3 ANOMALY!)
        (10.0, 2.0, 12.0, 10.0),  # Right stem: 2.0 x 8.0 = 16.0 px^2
        (2.0, 10.0, 12.0, 11.5),  # Top bar: 10.0 x 1.5 = 15.0 px^2
    ]
    exact_m_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in stems)  # 59.0 px^2

    gt_m = exact_disjoint_rects_coverage(stems, W_m, H_m)
    fsm_1bit_m = (gt_m > 0.5).astype(float)
    # MSDF coverage via union of sharp-corner MSDF rectangles
    msdf_m = np.zeros((H_m, W_m), dtype=float)
    for rect in stems:
        msdf_m = np.maximum(msdf_m, msdf_box_corner_coverage(rect, W_m, H_m))
    # Slug quadratic-edge coverage (straight segments encoded as degenerate quadratics with midpoint p1)
    slug_m = np.zeros((H_m, W_m), dtype=float)
    for x0, y0, x1, y1 in stems:
        rect_segs = [
            QuadSeg((x0, y0), (0.5 * (x0 + x1), y0), (x1, y0)),
            QuadSeg((x1, y0), (x1, 0.5 * (y0 + y1)), (x1, y1)),
            QuadSeg((x1, y1), (0.5 * (x0 + x1), y1), (x0, y1)),
            QuadSeg((x0, y1), (x0, 0.5 * (y0 + y1)), (x0, y0)),
        ]
        slug_m = np.maximum(slug_m, slug_analytic_coverage(rect_segs, W_m, H_m))

    # Also test 300 dpi SLM Laser scale (300 / 91 = 3.2967x linear scale -> middle stem is 4.945 px!)
    scale_300 = 300.0 / 91.0
    W_m300, H_m300 = int(math.ceil(W_m * scale_300)), int(math.ceil(H_m * scale_300))
    stems_300 = [(x0 * scale_300, y0 * scale_300, x1 * scale_300, y1 * scale_300) for x0, y0, x1, y1 in stems]
    exact_m300_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in stems_300)

    gt_m300 = exact_disjoint_rects_coverage(stems_300, W_m300, H_m300)
    fsm_1bit_m300 = (gt_m300 > 0.5).astype(float)

    # Experiment B: Parabolic Arch (curved glyph comparing FSMGDOS 1-bit vs Loop-Blinn vs Slug)
    # Quadratic Bezier p0=(2, 2), p1=(16, 30), p2=(30, 2) closed by straight base chord (30,2)->(2,2)
    # Analytic area under parabola: (2/3) * base * height_of_apex = (2/3) * 28 * 14 = 261.3333 px^2
    W_a, H_a = 32, 20
    ap0, ap1, ap2 = (2.0, 2.0), (16.0, 30.0), (30.0, 2.0)
    exact_arch_area = (2.0 / 3.0) * 28.0 * 14.0  # 261.333333...

    def inside_arch(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # On Bezier x(t) = 2 + 28*t => t = (x - 2)/28; y(t) = 2 + 56*t*(1-t)
        t = (x - 2.0) / 28.0
        y_top = 2.0 + 56.0 * t * (1.0 - t)
        return (x >= 2.0) & (x <= 30.0) & (y >= 2.0) & (y <= y_top)

    gt_arch = exact_supersampled_coverage(inside_arch, W_a, H_a, sub=16)
    fsm_1bit_arch = (gt_arch > 0.5).astype(float)
    lb_arch = loop_blinn_quadratic_coverage(ap0, ap1, ap2, W_a, H_a)
    slug_arch = slug_analytic_coverage(
        [QuadSeg(ap0, ap1, ap2), QuadSeg(ap2, (16.0, 2.0), ap0)],
        W_a,
        H_a,
    )

    # Experiment C: Loop-Blinn Cubic Classification on FSMGDOS Conic-to-Cubic Quarter Circle & S-Curve
    cb = CubicBezier()
    ok = lib.fsm_conic_to_cubic(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0), Vec2d(0.0, 1.0), 0.5, cb)
    assert ok
    qcircle_class = classify_loop_blinn_cubic(
        (cb.p0.x, cb.p0.y), (cb.c1.x, cb.c1.y), (cb.c2.x, cb.c2.y), (cb.p3.x, cb.p3.y)
    )
    serpentine_class = classify_loop_blinn_cubic((0.0, 0.0), (1.0, 3.0), (2.0, -1.0), (4.0, 0.0))
    cusp_inf_class = classify_loop_blinn_cubic((0.0, 0.0), (1.0, 2.0), (2.0, -2.0), (3.0, 0.0))
    loop_class = classify_loop_blinn_cubic((0.0, 0.0), (3.0, 2.0), (-1.0, 2.0), (2.0, 0.0))
    quad_elev_class = classify_loop_blinn_cubic((0.0, 0.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 2.0 / 3.0), (1.0, 0.0))

    # Theorem 6 C99 Aliasing Envelope audits across all 3 rendered coverage fields
    audit_m_91 = c99_audit_stencil_aliasing(gt_m.ravel(), eps=0.01)
    audit_m_300 = c99_audit_stencil_aliasing(gt_m300.ravel(), eps=0.01)
    audit_arch = c99_audit_stencil_aliasing(gt_arch.ravel(), eps=0.01)

    def metrics(pred: np.ndarray, truth: np.ndarray, exact_area: float) -> dict:
        area = float(np.sum(pred))
        return {
            "total_ink_area_px": round(area, 4),
            "area_error_px": round(abs(area - exact_area), 4),
            "area_rel_error_pct": round(100.0 * abs(area - exact_area) / exact_area, 3),
            "pixel_rmse_vs_gt": round(float(np.sqrt(np.mean((pred - truth) ** 2))), 5),
            "pixel_mae_vs_gt": round(float(np.mean(np.abs(pred - truth))), 5),
        }

    return {
        "m_glyph_91dpi_st_high": {
            "exact_analytic_area_px": round(exact_m_area, 4),
            "middle_stem_width_px": 1.5,
            "fsmgdos_1bit": metrics(fsm_1bit_m, gt_m, exact_m_area),
            "slug_analytic": metrics(slug_m, gt_m, exact_m_area),
            "msdf_3channel": metrics(msdf_m, gt_m, exact_m_area),
            "theorem6_c99_audit": audit_m_91,
        },
        "m_glyph_300dpi_slm_laser": {
            "exact_analytic_area_px": round(exact_m300_area, 4),
            "middle_stem_width_px": round(1.5 * scale_300, 3),
            "fsmgdos_1bit": metrics(fsm_1bit_m300, gt_m300, exact_m300_area),
            "theorem6_c99_audit": audit_m_300,
        },
        "parabolic_arch_curve": {
            "exact_analytic_area_px": round(exact_arch_area, 4),
            "fsmgdos_1bit": metrics(fsm_1bit_arch, gt_arch, exact_arch_area),
            "loop_blinn_quad_aa": metrics(lb_arch, gt_arch, exact_arch_area),
            "slug_analytic": metrics(slug_arch, gt_arch, exact_arch_area),
            "theorem6_c99_audit": audit_arch,
        },
        "loop_blinn_cubic_classifications": {
            "fsmgdos_quarter_circle": qcircle_class,
            "s_curve_serpentine": serpentine_class,
            "polynomial_cusp_at_infinity": cusp_inf_class,
            "self_intersecting_loop": loop_class,
            "degree_elevated_quadratic": quad_elev_class,
        },
    }


if __name__ == "__main__":
    res = run_benchmark_comparison()
    print(json.dumps(res, indent=2))
