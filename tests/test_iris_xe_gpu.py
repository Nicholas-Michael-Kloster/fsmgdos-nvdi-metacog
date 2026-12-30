#!/usr/bin/env python3
"""Unit tests verifying live Intel Iris Xe OpenGL 4.60 GPU shader & compute benchmark
execution, hardware acceleration (zero software rasterizers), pixel accuracy vs exact
analytic ground truth, 0.0-discrepancy Bandpass pre-culling speedup, exact 0-LSB C99
parity, and constitutional invariants.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gpu"))
sys.path.insert(0, str(ROOT / "python"))

from run_iris_xe_benchmark import run_all


class TestIntelIrisXeGpuBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = run_all(rebuild=False, write_artifacts=False)

    def test_01_real_intel_iris_xe_hardware_no_swrast(self) -> None:
        dev = self.report["device"]
        self.assertTrue(dev["hardware_accelerated"])
        self.assertEqual(dev["gl_vendor"], "Intel")
        self.assertIn("Intel", dev["gl_renderer"])
        self.assertIn("Xe", dev["gl_renderer"])
        for sw in ("llvmpipe", "softpipe", "swrast"):
            self.assertNotIn(sw, dev["gl_renderer"].lower())
        self.assertTrue(dev["gl_version"].startswith("4.6"))
        self.assertEqual(dev["glsl_version"], "4.60")
        self.assertEqual(dev["final_gl_error"], 0)
        self.assertTrue(dev["ext_arb_timer_query"])
        self.assertTrue(dev["ext_khr_shader_subgroup"])

    def test_02_shader1_and_shader2_pixel_accuracy_vs_analytic_gt(self) -> None:
        acc = self.report["shader1_2_pixel_accuracy"]

        # 32x20 Parabolic Arch: GPU Loop-Blinn (dFdx/dFdy) & Slug beat 1-bit by >15x
        a32 = acc["arch_32x20"]
        self.assertEqual(a32["shader1_fsmgdos_1bit"]["gpu_ink_area_px"], 266.0)
        self.assertLess(a32["shader2a_loop_blinn_quad"]["area_error_px"], 0.15)
        self.assertLess(a32["shader2c_slug_quad"]["area_error_px"], 0.35)
        self.assertLess(a32["gpu_vs_cpu_loop_blinn_max_abs_diff"], 1e-4)
        self.assertLess(a32["gpu_vs_cpu_slug_max_abs_diff"], 1e-4)

        # 512x512 Parabolic Arch: sub-0.01% relative area error for Loop-Blinn & Slug
        a512 = acc["arch_512x512"]
        self.assertLess(a512["shader2a_loop_blinn_quad"]["area_rel_error_pct"], 0.02)
        self.assertLess(a512["shader2c_slug_quad"]["area_rel_error_pct"], 0.02)
        self.assertLess(
            a512["shader2a_loop_blinn_quad"]["pixel_rmse_vs_gt"],
            a512["shader1_fsmgdos_1bit"]["pixel_rmse_vs_gt"],
        )

        # 14x14 FSMGDOS 'm' glyph: Slug beats 1-bit
        m14 = acc["m_glyph_14x14_91dpi"]
        self.assertEqual(m14["shader1_fsmgdos_1bit"]["gpu_ink_area_px"], 58.0)
        self.assertLess(
            m14["shader2c_slug_quad"]["area_error_px"],
            m14["shader1_fsmgdos_1bit"]["area_error_px"],
        )

        # Loop-Blinn Cubic Quarter Circle (k^3 - l*m + dFdx/dFdy) at 32x32 and 512x512
        qc = acc["fsmgdos_quarter_circle_cubic"]
        self.assertLess(qc["qcircle_32x32_loop_blinn_cubic"]["pixel_rmse_vs_gt"], 0.01)
        self.assertLess(qc["qcircle_512x512_loop_blinn_cubic"]["area_rel_error_pct"], 0.05)

    def test_03_shader3_bandpass_precull_speedup_and_zero_discrepancy(self) -> None:
        s3 = self.report["shader3_bandpass_1024x1024"]
        gfx = s3["graphics_earlyz_stencil"]
        cmp_p = s3["compute_indirect_compaction"]

        # Zero pixel discrepancy across all 1,048,576 pixels on both pipelines
        self.assertEqual(gfx["max_abs_pixel_diff"], 0.0)
        self.assertEqual(gfx["mismatch_pixels"], 0)
        self.assertEqual(cmp_p["max_abs_pixel_diff"], 0.0)
        self.assertEqual(cmp_p["mismatch_pixels"], 0)
        self.assertEqual(cmp_p["gfx_vs_compute_max_abs_diff"], 0.0)

        # Real positive hardware GPU speedups & >95% silicon fragment culling
        self.assertGreater(gfx["speedup_ratio"], 2.0)
        self.assertGreater(gfx["fragment_invocation_cull_pct"], 95.0)
        self.assertGreater(cmp_p["speedup_ratio"], 5.0)
        self.assertGreater(cmp_p["pixel_cull_pct"], 98.0)

    def test_04_shader4_compute_0lsb_c99_and_tinyzoe_parity(self) -> None:
        s4 = self.report["shader4_metacog_compute"]
        self.assertGreaterEqual(s4["subgroup_size_executed"], 8)

        # Theorem 6 GPU-vs-C99 audits across all 4 rendered coverage fields
        for name, audit in s4["theorem6_gpu_vs_c99_audits"].items():
            self.assertTrue(audit["theorem6_holds"], msg=name)
            self.assertTrue(audit["exact_c99_0lsb_match"], msg=name)

        # Exact TinyZoe Q15 vector [22938, 6554, 2621, 655] parity
        tz = s4["tinyzoe_q15_vector"]
        self.assertEqual(tz["a_lo"], 3)
        self.assertEqual(tz["a_hi"], 1)
        self.assertEqual(tz["edge_band_count"], 2)
        self.assertEqual(tz["k_id_sum_q"], 32768)
        self.assertEqual(tz["k_band_sum_q"], 12453)
        self.assertEqual(tz["m2_per_term_q"], 17588)
        self.assertEqual(tz["m2_q"], 17590)
        self.assertTrue(tz["markov_strict_ok"])
        self.assertTrue(tz["exact_c99_0lsb_match"])

        # 65,536 Q15/Q14 and 1,048,576 Q15 compute buffers match C99 at 0-LSB
        b65 = s4["buffer_65536_q15"]
        self.assertTrue(b65["exact_c99_0lsb_match"])
        self.assertGreater(b65["gpu_median_ms"], 0.05)  # Real synchronized GPU time (not 0 ns bug)
        self.assertGreater(b65["gpu_throughput_melems_per_s"], 50.0)
        self.assertTrue(s4["buffer_65536_q14"]["exact_c99_0lsb_match"])
        b1m = s4["buffer_1048576_q15_scaling"]
        self.assertTrue(b1m["exact_c99_0lsb_match"])
        self.assertGreater(b1m["gpu_vs_cpu_speedup"], 5.0)
        self.assertTrue(self.report["python_ctypes_c99_ffi_cross_check"]["exact_0lsb_parity_verified"])

    def test_05_artifacts_hygiene_and_constitutional_invariants(self) -> None:
        json_path = ROOT / "evidence" / "iris_xe_gpu_benchmark.json"
        png_path = ROOT / "evidence" / "iris_xe_glyph_comparison.png"
        self.assertTrue(json_path.exists())
        self.assertTrue(png_path.exists())
        self.assertGreater(png_path.stat().st_size, 20000)

        text = json_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", text)

        inv = self.report["constitutional_invariants"]
        self.assertEqual(
            inv,
            {
                "advisory_only": True,
                "clinical_action_authorized": False,
                "cure_claim": False,
                "wet_lab_validation_required": True,
                "sentience_claimed": False,
                "zoe_clone_claimed": False,
                "l5_agi_qualified": False,
            },
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
