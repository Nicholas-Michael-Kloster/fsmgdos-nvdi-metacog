#!/usr/bin/env python3
"""Python ctypes FFI binding and reference helpers for libfsmgdos_nvdi_metacog.so."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Iterable, Sequence

LIB_PATH = Path(__file__).resolve().parent.parent / "c99" / "libfsmgdos_nvdi_metacog.so"


class FsmInt(ctypes.Structure):
    _fields_ = [("value", ctypes.c_int16), ("remainder", ctypes.c_int16)]


class FsmCursor(ctypes.Structure):
    _fields_ = [("x_q14", ctypes.c_int64), ("y_q14", ctypes.c_int64)]


class Vec2d(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class CubicBezier(ctypes.Structure):
    _fields_ = [
        ("p0", Vec2d),
        ("c1", Vec2d),
        ("c2", Vec2d),
        ("p3", Vec2d),
        ("sharpness", ctypes.c_double),
        ("ratio_f", ctypes.c_double),
    ]


class NvdiCacheCfg(ctypes.Structure):
    _fields_ = [
        ("attribut_bytes", ctypes.c_uint32),
        ("bitmap_bytes", ctypes.c_uint32),
        ("file_bytes", ctypes.c_uint32),
        ("kerning_bytes", ctypes.c_uint32),
        ("width_bytes", ctypes.c_uint32),
    ]


class MetacogQResult(ctypes.Structure):
    _fields_ = [
        ("scale", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("a_lo", ctypes.c_uint32),
        ("a_hi", ctypes.c_uint32),
        ("edge_band_count", ctypes.c_uint32),
        ("k_id_sum_q", ctypes.c_uint64),
        ("k_band_sum_q", ctypes.c_uint64),
        ("m2_q", ctypes.c_uint64),
        ("m2_per_term_q", ctypes.c_uint64),
        ("m2_exact_num", ctypes.c_uint64),
        ("m4_scaled_q", ctypes.c_uint64),
        ("markov_strict_ok", ctypes.c_bool),
    ]


class StencilAliasingAudit(ctypes.Structure):
    _fields_ = [
        ("n_pixels", ctypes.c_uint32),
        ("a_half", ctypes.c_uint32),
        ("a_eps", ctypes.c_uint32),
        ("a_one_minus_eps", ctypes.c_uint32),
        ("edge_band_pixels", ctypes.c_uint32),
        ("k_id_q14", ctypes.c_uint64),
        ("abs_area_err_q14", ctypes.c_uint64),
        ("bound_rhs_q14", ctypes.c_uint64),
        ("theorem6_holds", ctypes.c_bool),
    ]


def load_c99_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))

    lib.fsm_q14_from_parts.argtypes = [FsmInt]
    lib.fsm_q14_from_parts.restype = ctypes.c_int64
    lib.fsm_q14_to_parts.argtypes = [ctypes.c_int64]
    lib.fsm_q14_to_parts.restype = FsmInt
    lib.fsm_q14_round_half_up.argtypes = [ctypes.c_int64]
    lib.fsm_q14_round_half_up.restype = ctypes.c_int64

    lib.fsm_cursor_init.argtypes = [ctypes.POINTER(FsmCursor), ctypes.c_int32, ctypes.c_int32]
    lib.fsm_cursor_advance.argtypes = [
        ctypes.POINTER(FsmCursor),
        ctypes.c_int16,
        ctypes.c_int16,
        ctypes.c_int16,
        ctypes.c_int16,
    ]
    lib.fsm_cursor_x_px.argtypes = [ctypes.POINTER(FsmCursor)]
    lib.fsm_cursor_x_px.restype = ctypes.c_int32
    lib.fsm_cursor_y_px.argtypes = [ctypes.POINTER(FsmCursor)]
    lib.fsm_cursor_y_px.restype = ctypes.c_int32

    lib.fsm_conic_to_cubic.argtypes = [
        Vec2d,
        Vec2d,
        Vec2d,
        ctypes.c_double,
        ctypes.POINTER(CubicBezier),
    ]
    lib.fsm_conic_to_cubic.restype = ctypes.c_bool

    lib.vdi_bez_segment_count.argtypes = [ctypes.c_uint8]
    lib.vdi_bez_segment_count.restype = ctypes.c_uint32
    lib.vdi_bez_flag_words.argtypes = [ctypes.c_uint32]
    lib.vdi_bez_flag_words.restype = ctypes.c_uint32
    lib.vdi_app_buff_bytes.argtypes = [ctypes.c_uint32]
    lib.vdi_app_buff_bytes.restype = ctypes.c_uint64
    lib.vdi_vsl_width_snap.argtypes = [ctypes.c_int32]
    lib.vdi_vsl_width_snap.restype = ctypes.c_int32
    lib.vdi_bez_fits_buffer.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.vdi_bez_fits_buffer.restype = ctypes.c_bool

    lib.nvdi_mfdb_wdwidth.argtypes = [ctypes.c_uint32]
    lib.nvdi_mfdb_wdwidth.restype = ctypes.c_uint32
    lib.nvdi_rop2_u64.argtypes = [ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint64]
    lib.nvdi_rop2_u64.restype = ctypes.c_uint64
    lib.fsm_misc_cache_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.fsm_misc_cache_bytes.restype = ctypes.c_uint64
    lib.nvdi_cache_total_bytes.argtypes = [ctypes.POINTER(NvdiCacheCfg)]
    lib.nvdi_cache_total_bytes.restype = ctypes.c_uint64
    lib.nvdi_cache_meets_minimums.argtypes = [ctypes.POINTER(NvdiCacheCfg)]
    lib.nvdi_cache_meets_minimums.restype = ctypes.c_bool
    lib.nvdi_print_data_scale_bytes.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.nvdi_print_data_scale_bytes.restype = ctypes.c_uint64

    lib.metacog_bitmask_a_tau_u16.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    lib.metacog_bitmask_a_tau_u16.restype = ctypes.c_uint32

    lib.metacog_bandpass_eval_q.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.POINTER(MetacogQResult),
    ]
    lib.metacog_bandpass_eval_q.restype = ctypes.c_bool

    lib.metacog_stencil_aliasing_audit_q14.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_uint16,
        ctypes.POINTER(StencilAliasingAudit),
    ]
    lib.metacog_stencil_aliasing_audit_q14.restype = ctypes.c_bool
    return lib


def quantize_largest_remainder(probs: Sequence[float], scale: int) -> list[int]:
    """Deterministic largest-remainder quantization matching TinyZoe Q0.15 / FSM Q14."""
    total = sum(probs)
    if total <= 0.0:
        raise ValueError("Probabilities must have positive sum")
    exact = [p * scale / total for p in probs]
    floors = [int(math.floor(x)) for x in exact]
    rem = scale - sum(floors)
    order = sorted(range(len(probs)), key=lambda i: (-(exact[i] - floors[i]), i))
    for idx in order[:rem]:
        floors[idx] += 1
    return floors


def c99_eval_metacog(
    probs: Sequence[float],
    scale: int,
    tau_lo: float,
    tau_hi: float,
) -> dict:
    """Evaluate zero-FPU C99 Operational Metacognition functionals on a simplex."""
    lib = load_c99_lib()
    q_vals = quantize_largest_remainder(probs, scale)
    arr = (ctypes.c_uint16 * len(q_vals))(*q_vals)
    t_lo_q = int(round(tau_lo * scale))
    t_hi_q = int(round(tau_hi * scale))
    res = MetacogQResult()
    ok = lib.metacog_bandpass_eval_q(arr, len(q_vals), scale, t_lo_q, t_hi_q, ctypes.byref(res))
    if not ok:
        raise RuntimeError("metacog_bandpass_eval_q failed")
    return {
        "scale": int(res.scale),
        "quantized": q_vals,
        "tau_lo_q": t_lo_q,
        "tau_hi_q": t_hi_q,
        "a_lo": int(res.a_lo),
        "a_hi": int(res.a_hi),
        "edge_band_count": int(res.edge_band_count),
        "k_id_q": int(res.k_id_sum_q),
        "k_band_q": int(res.k_band_sum_q),
        "k_band_float": res.k_band_sum_q / float(scale),
        "m2_q": int(res.m2_q),
        "m2_per_term_q": int(res.m2_per_term_q),
        "m2_float": res.m2_exact_num / float(scale * scale),
        "m2_sqrt": math.sqrt(res.m2_exact_num / float(scale * scale)),
        "m4_scaled_q": int(res.m4_scaled_q),
        "markov_strict_ok": bool(res.markov_strict_ok),
    }


def c99_audit_stencil_aliasing(coverage_field: Iterable[float], eps: float = 0.01) -> dict:
    """Run C99 Theorem 6 Stencil-vs-AA Aliasing Envelope audit on coverage values in [0, 1]."""
    lib = load_c99_lib()
    cov_list = [max(0.0, min(1.0, float(c))) for c in coverage_field]
    q14 = [int(round(c * 16384.0)) for c in cov_list]
    arr = (ctypes.c_uint16 * len(q14))(*q14)
    eps_q14 = int(round(eps * 16384.0))
    out = StencilAliasingAudit()
    ok = lib.metacog_stencil_aliasing_audit_q14(arr, len(q14), eps_q14, ctypes.byref(out))
    if not ok:
        raise RuntimeError("metacog_stencil_aliasing_audit_q14 failed")
    n = int(out.n_pixels)
    edge = int(out.edge_band_pixels)
    return {
        "n_pixels": n,
        "a_half_fsmgdos_1bit": int(out.a_half),
        "a_eps_over_conservative": int(out.a_eps),
        "a_1_minus_eps_under_conservative": int(out.a_one_minus_eps),
        "edge_band_pixels": edge,
        "interior_pixels": int(out.a_one_minus_eps),
        "exterior_pixels": n - int(out.a_eps),
        "bandpass_cull_ratio": round(1.0 - (edge / float(n)), 6) if n else 0.0,
        "analytic_ink_area_px": round(out.k_id_q14 / 16384.0, 6),
        "abs_stencil_area_error_px": round(out.abs_area_err_q14 / 16384.0, 6),
        "theorem6_upper_bound_px": round(out.bound_rhs_q14 / 16384.0, 6),
        "theorem6_holds": bool(out.theorem6_holds),
    }
