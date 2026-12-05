"""Actual noise tests and a full orchestration test with fixture render workers."""

import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy as np

from noise_config import apply_sensor_noise, sample_noise_profile
from test_extreme_defocus_cli import FIXTURE_WORKER
from verify_dataset import verify_dataset


ROOT = Path(__file__).resolve().parent


class SensorNoiseTests(unittest.TestCase):
    def test_super_measurably_increases_noise(self):
        image = np.full((384, 384, 3), 128, dtype=np.uint8)
        deviations = {}
        for strength in ("normal", "strong", "super"):
            profile = sample_noise_profile(random.Random(13), strength)
            result = apply_sensor_noise(image, profile, np.random.default_rng(123))
            deviations[strength] = float(result.astype(np.float32).std())
            self.assertEqual(result.shape, image.shape)
            self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(deviations["super"], 2.5 * deviations["normal"])
        self.assertGreater(deviations["super"], 1.5 * deviations["strong"])

    def test_noise_seed_reproducibility_and_frame_variation(self):
        image = np.full((96, 96, 3), 128, dtype=np.uint8)
        profile = sample_noise_profile(random.Random(1110), "super")
        first = apply_sensor_noise(image, profile, np.random.default_rng(7))
        repeated = apply_sensor_noise(image, profile, np.random.default_rng(7))
        other = apply_sensor_noise(image, profile, np.random.default_rng(8))
        np.testing.assert_array_equal(first, repeated)
        self.assertFalse(np.array_equal(first, other))

    def test_sensor_fixed_offsets_stay_constant_between_frames(self):
        image = np.full((96, 96, 3), 128, dtype=np.uint8)
        profile = {
            "shot_noise_scale": 0, "read_noise_sigma_dn": 0, "row_noise_sigma_dn": 0,
            "column_noise_sigma_dn": 4, "fixed_pattern_sigma_dn": 5,
            "fixed_pattern_seed": 123,
        }
        first = apply_sensor_noise(image, profile, np.random.default_rng(7))
        second = apply_sensor_noise(image, profile, np.random.default_rng(8))
        np.testing.assert_array_equal(first, second)
        self.assertGreater(float(first.std()), 3)

    def test_impulse_probability_and_zero_noise_identity(self):
        image = np.full((256, 256, 3), 128, dtype=np.uint8)
        profile = {"shot_noise_scale": 0, "read_noise_sigma_dn": 0, "row_noise_sigma_dn": 0}
        np.testing.assert_array_equal(apply_sensor_noise(image, profile, np.random.default_rng(7)), image)
        profile["salt_pepper_probability"] = 0.01
        result = apply_sensor_noise(image, profile, np.random.default_rng(7))
        changed = np.any(result != 128, axis=2).mean()
        self.assertAlmostEqual(float(changed), 0.01, delta=0.002)
        self.assertTrue(np.isin(result, [0, 128, 255]).all())


class CollectionRunnerTests(unittest.TestCase):
    def test_default_plan_is_50_sessions_each_without_creating_output(self):
        with tempfile.TemporaryDirectory(prefix="datagen_plan_") as temp:
            output = Path(temp) / "absent"
            completed = subprocess.run([sys.executable, str(ROOT / "run_noise_defocus.py"), "--dry-run", "--out-root", str(output)], capture_output=True, text=True, check=True)
            plan = json.loads(completed.stdout)
            self.assertEqual(plan["total_images"], 3000)
            noise, defocus = (entry["config"] for entry in plan["datasets"])
            self.assertEqual(noise["max_sessions"], 50)
            self.assertEqual(defocus["max_sessions"], 50)
            self.assertEqual(noise["total_images"], 1500)
            self.assertEqual(defocus["total_images"], 1500)
            self.assertEqual(noise["noise_strength"], "super")
            self.assertEqual(defocus["defocus_strength"], "enhanced")
            self.assertEqual(noise["plan_dir"], defocus["plan_dir"])
            self.assertFalse(output.exists())

    def test_complete_runner_and_standard_manager_with_fixture_workers(self):
        with tempfile.TemporaryDirectory(prefix="datagen_pipeline_") as temp:
            root = Path(temp)
            launcher = root / "fixture_launcher.py"
            launcher.write_text(textwrap.dedent(FIXTURE_WORKER).lstrip())
            launcher.chmod(0o700)
            output = root / "combined"
            completed = subprocess.run([
                sys.executable, str(ROOT / "run_noise_defocus.py"),
                "--python-sh", str(launcher), "--out-root", str(output),
                "--max-sessions", "2", "--samples-per-session", "2",
            ], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            manifest = json.loads((output / "run_manifest.json").read_text())
            self.assertEqual([entry["status"] for entry in manifest["datasets"]], ["complete", "complete"])
            for scenario in ("noise", "defocus"):
                self.assertEqual(verify_dataset(output / scenario, 2, 2), {"sessions": 2, "images": 4})
                self.assertTrue((output / "logs" / f"{scenario}.log").is_file())
                forwarded = json.loads((output / scenario / "batches" / "batch_000" / "forwarded_config.json").read_text())
                self.assertEqual(forwarded["plan_dir"], str(output / "_shared_batch_plans"))

            standard = root / "standard"
            completed = subprocess.run([
                sys.executable, str(ROOT / "standalone_full.py"), "--headless",
                "--python-sh", str(launcher), "--out-dir", str(standard),
                "--max-sessions", "2", "--samples-per-session", "2",
            ], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertEqual(verify_dataset(standard, 2, 2), {"sessions": 2, "images": 4})
            config = json.loads((standard / "run_config.json").read_text())
            self.assertFalse(config["noise_enabled"])
            self.assertFalse(config["defocus_enabled"])

    def test_failure_is_recorded_and_stops_the_next_dataset(self):
        with tempfile.TemporaryDirectory(prefix="datagen_failure_") as temp:
            root = Path(temp)
            launcher = root / "failing_launcher.py"
            launcher.write_text("#!/usr/bin/env python\nraise SystemExit(9)\n")
            launcher.chmod(0o700)
            output = root / "failed"
            completed = subprocess.run([
                sys.executable, str(ROOT / "run_noise_defocus.py"),
                "--python-sh", str(launcher), "--out-root", str(output), "--max-sessions", "1",
            ], capture_output=True, text=True)
            self.assertNotEqual(completed.returncode, 0)
            manifest = json.loads((output / "run_manifest.json").read_text())
            self.assertEqual(manifest["datasets"][0]["status"], "failed")
            self.assertEqual(manifest["datasets"][1]["status"], "pending")
            self.assertFalse((output / "defocus").exists())


if __name__ == "__main__":
    unittest.main()
