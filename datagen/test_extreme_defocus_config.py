"""Numerical regressions for severe defocus; no Isaac Sim or GPU required."""

import math
import unittest

from extreme_defocus_config import (
    PRESETS,
    SESSION_FSTOP_CANDIDATES,
    build_level_specs,
    compute_focus_parameters,
)


class DefocusConfigTests(unittest.TestCase):
    def test_known_near_focus_solution(self):
        result = compute_focus_parameters(5.0, 1.2, 1.0, "near")
        self.assertAlmostEqual(result["focus_distance"], 1.0 / 1.4)
        self.assertEqual(result["defocus_sign"], "front")
        self.assertFalse(result["focus_side_fallback"])

    def test_impossible_far_solution_keeps_requested_strength(self):
        # The old max(1e-6, ...) lost the target when this diopter went negative.
        result = compute_focus_parameters(20.0, 3.2, 1.4, "far")
        self.assertTrue(result["focus_side_fallback"])
        self.assertEqual(result["focus_side"], "near")
        self.assertAlmostEqual(result["effective_blur_target"], 3.2)
        self.assertLess(result["focus_distance"], 1.0)

    def test_valid_far_focus_is_preserved(self):
        result = compute_focus_parameters(5.0, 0.07, 0.8, "far")
        self.assertGreater(result["focus_distance"], 5.0)
        self.assertEqual(result["defocus_sign"], "back")
        self.assertFalse(result["focus_side_fallback"])
        self.assertAlmostEqual(result["effective_blur_target"], 0.07)

    def test_all_preset_endpoints_produce_finite_correct_strength(self):
        for preset in PRESETS:
            specs, probabilities = build_level_specs(preset)
            self.assertAlmostEqual(sum(probabilities), 1.0)
            for spec in specs:
                for blur in spec["blur_target_range"]:
                    for distance in (1.0, 3.25, 5.0, 20.0):
                        for f_stop in SESSION_FSTOP_CANDIDATES:
                            for side in ("near", "far"):
                                with self.subTest(preset=preset, blur=blur, distance=distance, f_stop=f_stop, side=side):
                                    result = compute_focus_parameters(distance, blur, f_stop, side)
                                    self.assertTrue(math.isfinite(result["focus_distance"]))
                                    self.assertGreaterEqual(result["focus_distance"], 0.05)
                                    self.assertLessEqual(result["focus_distance"], 1000.0)
                                    self.assertAlmostEqual(result["effective_blur_target"], blur)

    def test_enhanced_is_a_small_increase_and_scale_takes_effect(self):
        normal, normal_probabilities = build_level_specs("normal")
        enhanced, enhanced_probabilities = build_level_specs("enhanced")
        self.assertEqual(enhanced_probabilities, normal_probabilities)
        for original, updated in zip(normal, enhanced):
            for old_bound, new_bound in zip(original["blur_target_range"], updated["blur_target_range"]):
                self.assertAlmostEqual(new_bound / old_bound, 1.2)
        scaled, _ = build_level_specs("normal", 1.1)
        self.assertAlmostEqual(scaled[-1]["blur_target_range"][1], 0.33)

    def test_invalid_or_out_of_range_parameters_fail(self):
        for value in (0, -1, math.nan, math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_level_specs("extreme", value)
                with self.assertRaises(ValueError):
                    compute_focus_parameters(value, 1.0, 1.0, "near")
        with self.assertRaises(ValueError):
            build_level_specs("ultra", 1000)
        with self.assertRaises(ValueError):
            compute_focus_parameters(0.05, 3.2, 1.4, "near")
        with self.assertRaises(ValueError):
            compute_focus_parameters(5.0, 1.0, 1.0, "invalid")


if __name__ == "__main__":
    unittest.main()
