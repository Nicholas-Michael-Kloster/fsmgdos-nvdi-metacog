#!/usr/bin/env python3
"""End-to-end verification suite checking:
  1. SymPy 8-theorem formal proof certificate
  2. Freestanding C99 <-> Python FFI numerical & bit-level parity
  3. 4-engine GPU vector comparison & Theorem 6 aliasing envelope
  4. Operational Metacognition + Accessible Volume bridge experiments
  5. Exact 0-LSB parity against live zoe-metacognition_meta (TinyZoe Q15, Breadth, K_phi, Bandpass KKT, Shift)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from fsmgdos_nvdi_ref import CubicBezier, FsmCursor, FsmInt, Vec2d, c99_eval_metacog, load_c99_lib
from gpu_vector_compare import run_benchmark_comparison
from metacog_graphics_bridge import (
    experiment_2_adaptive_bezier_tessellation,
    experiment_3_cache_preemption_and_nvdi_allocation,
    experiment_4_c99_q14_q15_parity,
)


class TestFsmgdosNvdiMetacogSuite(unittest.TestCase):
    def test_01_sympy_proof_certificate(self) -> None:
        cert_path = ROOT / "evidence" / "sympy_proof_certificate.json"
        self.assertTrue(cert_path.exists())
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        self.assertTrue(cert["all_verified"])
        self.assertEqual(cert["theorems_verified"], 8)
        self.assertEqual(cert["theorems_total"], 8)

    def test_02_c99_ubsan_asan_binary_passes(self) -> None:
        res = subprocess.run(
            [str(ROOT / "c99" / "test_c99_kernels")],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ALL C99 KERNEL TESTS PASSED", res.stdout)

    def test_03_c99_ffi_fsmgdos_exact_rules(self) -> None:
        lib = load_c99_lib()
        # Manual p. 15 rounding
        self.assertEqual(lib.fsm_q14_round_half_up(-24576), -1)  # -1.5 -> -1
        self.assertEqual(lib.fsm_q14_round_half_up(-26214), -2)  # -1.6 -> -2
        # Manual p. 11 conic-to-cubic quarter circle
        cb = CubicBezier()
        self.assertTrue(lib.fsm_conic_to_cubic(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0), Vec2d(0.0, 1.0), 0.5, cb))
        self.assertAlmostEqual(cb.ratio_f, (4.0 / 3.0) * (math.sqrt(2.0) - 1.0), places=12)
        # Manual p. 7 misc cache & NVDI 5 p. 12 quadratic print scaling
        self.assertEqual(lib.fsm_misc_cache_bytes(24, 36), 5040)
        self.assertEqual(lib.nvdi_print_data_scale_bytes(1000, 300, 600), 4000)

    def test_04_gpu_vector_comparison_and_theorem6(self) -> None:
        res = run_benchmark_comparison()
        # 91 dpi 'm' glyph: MSDF exact 0 error, Slug cuts error vs 1-bit, Theorem 6 holds
        m91 = res["m_glyph_91dpi_st_high"]
        self.assertAlmostEqual(m91["msdf_3channel"]["area_error_px"], 0.0, places=4)
        self.assertLess(m91["slug_analytic"]["area_error_px"], m91["fsmgdos_1bit"]["area_error_px"])
        self.assertTrue(m91["theorem6_c99_audit"]["theorem6_holds"])
        self.assertGreater(m91["theorem6_c99_audit"]["bandpass_cull_ratio"], 0.85)

        # 300 dpi SLM Laser 'm' glyph exact analytic area match
        m300 = res["m_glyph_300dpi_slm_laser"]
        self.assertAlmostEqual(
            m300["theorem6_c99_audit"]["analytic_ink_area_px"],
            m300["exact_analytic_area_px"],
            places=2,
        )
        self.assertTrue(m300["theorem6_c99_audit"]["theorem6_holds"])

        # Parabolic arch: Loop-Blinn and Slug beat FSMGDOS 1-bit by >10x in area accuracy
        arch = res["parabolic_arch_curve"]
        self.assertLess(arch["loop_blinn_quad_aa"]["area_error_px"], 0.15)
        self.assertLess(arch["slug_analytic"]["area_error_px"], 0.35)
        self.assertGreater(arch["fsmgdos_1bit"]["area_error_px"], 4.0)
        self.assertTrue(arch["theorem6_c99_audit"]["theorem6_holds"])
        self.assertGreater(arch["theorem6_c99_audit"]["bandpass_cull_ratio"], 0.90)

        # All 4 Loop-Blinn cubic classifications verified
        cls = res["loop_blinn_cubic_classifications"]
        self.assertEqual(cls["fsmgdos_quarter_circle"]["class"], "loop")
        self.assertEqual(cls["s_curve_serpentine"]["class"], "serpentine")
        self.assertEqual(cls["polynomial_cusp_at_infinity"]["class"], "cusp_at_infinity")
        self.assertEqual(cls["self_intersecting_loop"]["class"], "loop")
        self.assertEqual(cls["degree_elevated_quadratic"]["class"], "quadratic")

    def test_05_adaptive_bezier_beats_global_depth6_inside_8kb(self) -> None:
        exp2 = experiment_2_adaptive_bezier_tessellation()
        self.assertFalse(exp2["global_depth_7"]["fits_8kb_default"])
        self.assertTrue(exp2["metacog_adaptive_bandpass"]["fits_8kb_default"])
        self.assertLess(
            exp2["metacog_adaptive_bandpass"]["buffer_bytes"],
            exp2["global_depth_6"]["buffer_bytes"],
        )
        self.assertLess(
            exp2["metacog_adaptive_bandpass"]["max_chord_error_px"],
            exp2["global_depth_5"]["max_chord_error_px"],
        )
        self.assertEqual(exp2["curvature_breadth"]["a_tau"], 10)  # Matches live meta_evaluate_breadth
        self.assertEqual(exp2["stress_80_curve_glyph"]["advisory_gate"], "ABSTAIN_AND_RESIZE_APP_BUFF")

    def test_06_cache1_preemption_and_nvdi_5cache_minimums(self) -> None:
        exp3 = experiment_3_cache_preemption_and_nvdi_allocation()
        trace = exp3["part_3a_fsmgdos_cache1_preemption"]["episode_trace"]
        self.assertEqual(trace[0]["advisory_gate"], "ANSWER_COMMIT_RENDER")
        self.assertEqual(trace[-1]["advisory_gate"], "ABSTAIN_ERROR11_PREEMPTED")
        # Matches live meta_evaluate_shift (Page 1 a_tau=5 -> Page 3 a_tau=10)
        self.assertEqual(trace[0]["a_tau"], 5)
        self.assertEqual(trace[2]["a_tau"], 10)

        # All 3 NVDI workloads hit exact 272,000 B total and clear all 5 minimum floors
        for wname, alloc in exp3["part_3b_nvdi_5cache_capped_tsallis"]["workloads"].items():
            self.assertEqual(alloc["total_bytes"], 272000, msg=wname)
            self.assertTrue(alloc["meets_nvdi_minimums"], msg=wname)

    def test_07_zero_lsb_parity_with_live_tiny_zoe_witness_mcp(self) -> None:
        # Ground-truth outputs from live zoe-metacognition_meta::meta_tiny_zoe_witness
        # for probs=[0.70, 0.20, 0.08, 0.02], tau=0.05, tau_max=0.25:
        # q15_units=[22938, 6554, 2621, 655], a_min=3, a_max=1, k_band_q15=12453, m2_q15=17588
        exp4 = experiment_4_c99_q14_q15_parity()
        q15 = exp4["c99_q15_tinyzoe_scale_32768"]
        self.assertEqual(q15["quantized"], [22938, 6554, 2621, 655])
        self.assertEqual(q15["a_lo"], 3)
        self.assertEqual(q15["a_hi"], 1)
        self.assertEqual(q15["k_band_q"], 12453)       # Exact 0-LSB match with ZoeCard.java INS 0x03!
        self.assertEqual(q15["m2_per_term_q"], 17588)  # Exact 0-LSB match with ZoeCard.java INS 0x03!
        self.assertEqual(q15["m2_q"], 17590)           # Full 64-bit Q15 exact floor(sum(q^2)/32768)
        self.assertTrue(q15["markov_strict_ok"])
        self.assertLess(exp4["q14_abs_k_band_err"], 1e-4)
        self.assertLess(exp4["q15_abs_k_band_err"], 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
