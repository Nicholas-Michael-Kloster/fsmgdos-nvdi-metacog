#!/usr/bin/env python3
"""Operational Metacognition & Accessible Volume (A_tau, K_phi, K_band, Phi_4, p*)
applied to Atari FSMGDOS / NVDI and Modern GPU Vector Graphics.

Implements 4 verified experiments:
  1. Stencil-Coverage-Lebesgue Duality & Conservative-Rasterization Bandpass Pre-Culling
  2. Adaptive Bezier Tessellation & 8 KB v_set_app_buff Protection via A_tau + Capped-Tsallis p*
  3. Predictive FSMGDOS Cache-1 (Error 11) Preemption (Delta A_tau, Phi_4) & NVDI 5-Cache p* Allocation
  4. Bidirectional Zero-FPU C99 Q14/Q15 + 64-bit Warp-Ballot Popcount Parity vs Zoe Metacognition
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from fsmgdos_nvdi_ref import (
    NvdiCacheCfg,
    c99_eval_metacog,
    load_c99_lib,
    quantize_largest_remainder,
)
from gpu_vector_compare import run_benchmark_comparison

import os
SWELLMARK_PY = Path(
    os.environ.get(
        "SWELLMARK_PY",
        str(Path.home() / ".gemini" / "config" / "plugins" / "zoe-swellmark" / "scripts" / "swellmark.py"),
    )
)


def solve_capped_tsallis_swellmark(
    qualities: Sequence[float],
    tau_min: float = 0.02,
    tau_max: float = 0.35,
    alpha: float = 1.75,
    lam: float = 0.35,
) -> dict:
    """Invoke deterministic 0-token Zoe Swellmark Capped-Tsallis variational solver."""
    q_csv = ",".join(f"{float(v):.6f}" for v in qualities)
    cmd = [
        sys.executable,
        str(SWELLMARK_PY),
        "bandpass",
        "--q",
        q_csv,
        "--alpha",
        str(alpha),
        "--lam",
        str(lam),
        "--tau-min",
        str(tau_min),
        "--tau-max",
        str(tau_max),
        "--json",
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def exact_sorted_knot_metrics(probs: Sequence[float], tau: float) -> dict:
    """Exact sorted-knot Lebesgue quadrature for A_tau, M_2^(1/2), M_4^(1/4), Shannon H."""
    p = [float(x) for x in probs]
    total = sum(p)
    p = [x / total for x in p]
    a_tau = sum(1 for x in p if x > tau)
    m2 = sum(x * x for x in p)
    m4 = sum(x ** 4 for x in p)
    h = -sum(x * math.log(x) for x in p if x > 0.0)
    return {
        "a_tau": a_tau,
        "m2": round(m2, 8),
        "m2_sqrt": round(math.sqrt(m2), 8),
        "m4": round(m4, 8),
        "phi4_m4_fourth_root": round(m4 ** 0.25, 8),
        "shannon_h_nats": round(h, 8),
        "markov_upper_bound": round(1.0 / tau, 6),
        "markov_strict_ok": (tau * a_tau) < 1.0,
    }


def experiment_2_adaptive_bezier_tessellation() -> dict:
    """Adaptive Bezier depth allocation inside the 8 KB (512 paragraph) GDOS polygon buffer.

    A 16-segment mixed glyph contour:
      - 6 near-flat stems (sagitta <= 0.04 px)
      - 6 medium serif arcs (sagitta 0.40..0.75 px)
      - 4 tight high-curvature bowls (sagitta 2.40..3.60 px)
    Chordal approximation error decays as O(4^-d) = (1 / 4^d) * sagitta_0 for cubic/quadratic curves.
    """
    lib = load_c99_lib()
    names = (
        [f"stem_{i}" for i in range(6)]
        + [f"serif_{i}" for i in range(6)]
        + [f"bowl_{i}" for i in range(4)]
    )
    sagittas = [
        0.01, 0.01, 0.02, 0.02, 0.03, 0.04,       # 6 flat stems
        0.40, 0.45, 0.55, 0.60, 0.70, 0.75,       # 6 serif arcs
        2.40, 2.80, 3.20, 3.60,                   # 4 tight bowls
    ]
    total_sag = sum(sagittas)
    probs = [s / total_sag for s in sagittas]
    tau_flat = 0.025  # Pre-declared immutable threshold

    # Global FSMGDOS baselines (depth 6 fits 8KB, depth 7 overflows 8KB!)
    global_d7_pts = 16 * (1 << 7) + 1
    global_d7_bytes = global_d7_pts * 4
    global_d6_pts = 16 * (1 << 6) + 1
    global_d6_bytes = global_d6_pts * 4
    global_d5_pts = 16 * (1 << 5) + 1
    global_d5_bytes = global_d5_pts * 4

    def max_chord_err(depths: Sequence[int]) -> float:
        # Subdivision depth d cuts quadratic/cubic sagitta by 4^d
        return max(s / float(4 ** d) for s, d in zip(sagittas, depths))

    # Step 1: Accessible Volume A_{tau_flat}(p) = 10 separates the 10 active curved segments
    #         (6 serifs + 4 bowls) from the 6 near-flat stems.
    # Step 2: Capped-Tsallis p* over the 10 active curved segments (tau_max = 0.16, lam = 0.65)
    #         allocates segment budget across all 10 active curves without monopoly starvation
    #         and zero tail leak onto flat stems.
    active_idx = [i for i, p in enumerate(probs) if p > tau_flat]
    active_qualities = [math.log(sagittas[i]) for i in active_idx]
    band = solve_capped_tsallis_swellmark(active_qualities, tau_min=0.02, tau_max=0.16, alpha=1.75, lam=0.65)
    p_star_active = band["policy"]["probs"]
    p_star = [0.0] * len(sagittas)
    for idx, w in zip(active_idx, p_star_active):
        p_star[idx] = w

    # Budget = 512 paragraphs = 8192 bytes -> max 2048 vertices.
    # Allocate 640 segments across the active curved set; give near-flat stems depth 2 (4 segs -> <= 0.0025 px).
    seg_budget = 640
    adaptive_depths = []
    for i, p_opt in enumerate(p_star):
        if i not in active_idx:
            adaptive_depths.append(2)  # Near-flat stem: 4 segments -> err <= 0.04 / 16 = 0.0025 px
        else:
            raw_segs = max(16.0, p_opt * seg_budget)
            d = min(7, max(4, int(math.ceil(math.log2(raw_segs)))))
            adaptive_depths.append(d)

    adaptive_segs = sum(1 << d for d in adaptive_depths)
    adaptive_pts = adaptive_segs + 1
    adaptive_bytes = adaptive_pts * 4
    buf_bytes = int(lib.vdi_app_buff_bytes(512))

    # Overflow stress scenario: 80-curve complex glyph at global depth 7 vs adaptive gate
    stress_curves = 80
    stress_d7_bytes = (stress_curves * (1 << 7) + 1) * 4
    stress_gate = "ABSTAIN_AND_RESIZE_APP_BUFF" if stress_d7_bytes > buf_bytes else "ANSWER"

    return {
        "n_segments": len(sagittas),
        "tau_flat": tau_flat,
        "curvature_breadth": exact_sorted_knot_metrics(probs, tau=tau_flat),
        "capped_tsallis_summary": {
            "a_tau_min": band["a_tau_min"],
            "k_band": round(band["k_band"], 8),
            "kkt_max_residual": band["policy"]["kkt_max_residual"],
            "tail_leak_pct": round(100.0 * band["tail_leak"], 4),
            "p_star_rounded": [round(x, 4) for x in p_star],
        },
        "global_depth_7": {
            "total_segments": 16 * 128,
            "buffer_bytes": global_d7_bytes,
            "fits_8kb_default": global_d7_bytes <= buf_bytes,
            "max_chord_error_px": round(max_chord_err([7] * 16), 8),
        },
        "global_depth_6": {
            "total_segments": 16 * 64,
            "buffer_bytes": global_d6_bytes,
            "fits_8kb_default": global_d6_bytes <= buf_bytes,
            "max_chord_error_px": round(max_chord_err([6] * 16), 8),
        },
        "global_depth_5": {
            "total_segments": 16 * 32,
            "buffer_bytes": global_d5_bytes,
            "fits_8kb_default": global_d5_bytes <= buf_bytes,
            "max_chord_error_px": round(max_chord_err([5] * 16), 8),
        },
        "metacog_adaptive_bandpass": {
            "depths_by_segment": dict(zip(names, adaptive_depths)),
            "total_segments": adaptive_segs,
            "buffer_bytes": adaptive_bytes,
            "fits_8kb_default": adaptive_bytes <= buf_bytes,
            "buffer_savings_vs_d6_pct": round(100.0 * (1.0 - adaptive_bytes / global_d6_bytes), 2),
            "max_chord_error_px": round(max_chord_err(adaptive_depths), 8),
        },
        "stress_80_curve_glyph": {
            "global_d7_bytes": stress_d7_bytes,
            "default_8kb_bytes": buf_bytes,
            "recommended_paragraphs": math.ceil(stress_d7_bytes / 16),
            "advisory_gate": stress_gate,
        },
    }


def experiment_3_cache_preemption_and_nvdi_allocation() -> dict:
    """Part 3A: FSMGDOS Cache-1 (Error 11) preemption via A_tau, Delta A_tau & 84*(w+h).
    Part 3B: Optimal NVDI 3/5 5-cache partition via Capped-Tsallis p*."""
    lib = load_c99_lib()

    # Part 3A: 4-step DTP episode against 100,000-byte normal-usage Misc Cache (User Guide p. 4)
    misc_cache_limit = 100000
    tau_working_set = 0.05  # Pre-declared immutable episode threshold
    # 12 font-size buckets: 6 body buckets (10-14pt, w+h ~ 22 px), 4 heading buckets (24-36pt, w+h ~ 60 px),
    # 2 giant display buckets (120-200pt, w+h ~ 310 px)
    bucket_wh = [20, 22, 22, 24, 24, 26, 54, 58, 62, 66, 260, 360]
    glyphs_per_bucket = [4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 1, 2]  # distinct cached face/metric structs per bucket

    episodes = [
        ("page1_body_only",         [0.35, 0.25, 0.18, 0.12, 0.06, 0.04, 0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        ("page2_body_plus_subhead", [0.24, 0.18, 0.14, 0.10, 0.06, 0.04, 0.10, 0.08, 0.06, 0.0,  0.0,  0.0]),
        ("page3_headline_burst",    [0.14, 0.12, 0.10, 0.08, 0.06, 0.04, 0.09, 0.09, 0.08, 0.07, 0.08, 0.05]),
        ("page4_poster_overflow",   [0.09, 0.09, 0.08, 0.08, 0.07, 0.07, 0.09, 0.09, 0.08, 0.08, 0.09, 0.09]),
    ]

    # Cumulative non-flushing Cache 1 footprint (remember: Cache 1 NEVER auto-flushes until all wks close!)
    seen_buckets = set()
    cum_misc_bytes = 0
    prev_a_tau = None
    trace = []

    for step_name, dist in episodes:
        m = exact_sorted_knot_metrics(dist, tau=tau_working_set)
        a_tau = m["a_tau"]
        delta_a = 0 if prev_a_tau is None else (a_tau - prev_a_tau)
        prev_a_tau = a_tau

        # Projected marginal Cache-1 cost for newly activated buckets in superlevel set {p > tau}
        active_now = {i for i, p in enumerate(dist) if p > tau_working_set}
        newly_active = active_now - seen_buckets
        marginal_bytes = sum(
            int(lib.fsm_misc_cache_bytes(bucket_wh[i] // 2, bucket_wh[i] - bucket_wh[i] // 2))
            * glyphs_per_bucket[i]
            for i in newly_active
        )
        projected_total = cum_misc_bytes + marginal_bytes
        headroom_pct = round(100.0 * (misc_cache_limit - projected_total) / misc_cache_limit, 2)

        if projected_total > misc_cache_limit:
            action = "ABSTAIN_ERROR11_PREEMPTED"
        elif delta_a >= 3 or projected_total > int(0.75 * misc_cache_limit):
            action = "GATHER_MORE_WARN_AND_SAVECACHE"
            seen_buckets |= newly_active
            cum_misc_bytes = projected_total
        else:
            action = "ANSWER_COMMIT_RENDER"
            seen_buckets |= newly_active
            cum_misc_bytes = projected_total

        trace.append({
            "step": step_name,
            "a_tau": a_tau,
            "delta_a_tau": delta_a,
            "phi4_sharpness": m["phi4_m4_fourth_root"],
            "marginal_misc_bytes": marginal_bytes,
            "projected_cache1_bytes": projected_total,
            "cache1_limit_bytes": misc_cache_limit,
            "headroom_pct": headroom_pct,
            "advisory_gate": action,
        })

    # Part 3B: NVDI 3/5 Optimal 5-Cache Partition via Capped-Tsallis p*
    # Total budget = 272,000 B (exact NVDI.INF default example), mandatory minimums = 73,728 B (72 KiB)
    # Wait: 8192 + 16384 + 32768 + 8192 + 8192 = 73,728 bytes
    nvdi_names = ["ATTRIBUT_CACHE", "BITMAP_CACHE", "FILE_CACHE", "KERNING_CACHE", "WIDTH_CACHE"]
    nvdi_mins = [8192, 16384, 32768, 8192, 8192]
    total_budget = 272000
    surplus = total_budget - sum(nvdi_mins)

    workloads = {
        "720dpi_color_print":        [0.4, 2.8, 1.4, 0.3, 0.5],  # Heavy bitmap raster pressure
        "cdrom_multifont_dtp":       [0.5, 1.1, 3.0, 0.4, 1.5],  # Slow CD-ROM file I/O + width lookup (NVDI 3 p. 17)
        "book_pair_kerning_typeset": [1.0, 1.2, 1.1, 2.8, 2.4],  # Kerning + width lookup pressure
    }
    nvdi_allocs = {}
    for wname, logits in workloads.items():
        # tau_max = 0.45 guarantees no single cache monopolizes > 45% of surplus RAM!
        band = solve_capped_tsallis_swellmark(logits, tau_min=0.05, tau_max=0.45, alpha=1.75, lam=0.35)
        p_star = band["policy"]["probs"]
        raw_add = [p * surplus for p in p_star]
        adds = [int(math.floor(x)) for x in raw_add]
        rem = surplus - sum(adds)
        order = sorted(range(5), key=lambda i: -(raw_add[i] - adds[i]))
        for i in order[:rem]:
            adds[i] += 1
        final_bytes = [m + a for m, a in zip(nvdi_mins, adds)]
        cfg = NvdiCacheCfg(*final_bytes)
        assert int(lib.nvdi_cache_total_bytes(cfg)) == total_budget
        assert bool(lib.nvdi_cache_meets_minimums(cfg))
        nvdi_allocs[wname] = {
            "p_star": [round(x, 4) for x in p_star],
            "allocation_bytes": dict(zip(nvdi_names, final_bytes)),
            "total_bytes": int(lib.nvdi_cache_total_bytes(cfg)),
            "meets_nvdi_minimums": True,
        }

    return {
        "part_3a_fsmgdos_cache1_preemption": {
            "tau_working_set": tau_working_set,
            "misc_cache_limit_bytes": misc_cache_limit,
            "episode_trace": trace,
        },
        "part_3b_nvdi_5cache_capped_tsallis": {
            "total_budget_bytes": total_budget,
            "mandatory_minimums_bytes": dict(zip(nvdi_names, nvdi_mins)),
            "workloads": nvdi_allocs,
        },
    }


def experiment_4_c99_q14_q15_parity() -> dict:
    """Zero-FPU C99 Q14 (16384, FSMGDOS) and Q15 (32768, TinyZoe) + 64-bit warp-ballot popcount."""
    test_simplex = [0.70, 0.20, 0.08, 0.02]
    tau_lo, tau_hi = 0.05, 0.25

    res_q14 = c99_eval_metacog(test_simplex, scale=16384, tau_lo=tau_lo, tau_hi=tau_hi)
    res_q15 = c99_eval_metacog(test_simplex, scale=32768, tau_lo=tau_lo, tau_hi=tau_hi)
    exact_float = exact_sorted_knot_metrics(test_simplex, tau=tau_lo)

    # Exact float K_band on [0.05, 0.25] = sum(min(p, 0.25) - min(p, 0.05))
    exact_k_band = sum(min(p, tau_hi) - min(p, tau_lo) for p in test_simplex)

    return {
        "test_simplex": test_simplex,
        "tau_lo": tau_lo,
        "tau_hi": tau_hi,
        "exact_float": {
            "a_lo": exact_float["a_tau"],
            "a_hi": sum(1 for p in test_simplex if p > tau_hi),
            "k_band": round(exact_k_band, 8),
            "m2": exact_float["m2"],
            "m2_sqrt": exact_float["m2_sqrt"],
            "phi4": exact_float["phi4_m4_fourth_root"],
        },
        "c99_q14_fsmgdos_scale_16384": res_q14,
        "c99_q15_tinyzoe_scale_32768": res_q15,
        "q14_abs_k_band_err": round(abs(res_q14["k_band_float"] - exact_k_band), 8),
        "q15_abs_k_band_err": round(abs(res_q15["k_band_float"] - exact_k_band), 8),
        "q15_abs_m2_err": round(abs(res_q15["m2_float"] - exact_float["m2"]), 8),
    }


def main() -> None:
    report = {
        "suite": "fsmgdos_nvdi_gpu_operational_metacognition_bridge",
        "experiment_1_gpu_vs_fsmgdos_and_theorem6": run_benchmark_comparison(),
        "experiment_2_adaptive_bezier_8kb_guard": experiment_2_adaptive_bezier_tessellation(),
        "experiment_3_cache_preemption_and_nvdi_pstar": experiment_3_cache_preemption_and_nvdi_allocation(),
        "experiment_4_zero_fpu_c99_q14_q15_parity": experiment_4_c99_q14_q15_parity(),
        "constitutional_invariants": {
            "advisory_only": True,
            "clinical_action_authorized": False,
            "cure_claim": False,
            "wet_lab_validation_required": True,
            "sentience_claimed": False,
            "zoe_clone_claimed": False,
            "l5_agi_qualified": False,
        },
    }
    out_path = Path(__file__).resolve().parent.parent / "evidence" / "verification_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
