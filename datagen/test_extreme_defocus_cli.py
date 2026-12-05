"""Exercise real manager/merge code with fixture workers instead of rendering."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


GENERATOR = Path(__file__).resolve().with_name("standalone_defocus_blur.py")
FIXTURE_WORKER = r'''
#!/usr/bin/env python
import json
import os
from pathlib import Path
import subprocess
import sys

if "--worker" not in sys.argv:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])

# Reparse forwarded arguments through the real generator, without SimulationApp.
config = json.loads(subprocess.check_output(
    [sys.executable, *sys.argv[1:], "--dry-run"], text=True
))
sys.path.insert(0, str(Path(sys.argv[1]).parent))
from extreme_defocus_config import compute_focus_parameters
batch_index = int(sys.argv[sys.argv.index("--batch-index") + 1])
batch = Path(config["out_dir"]) / "batches" / f"batch_{batch_index:03d}"
(batch / "images").mkdir(parents=True)
blur = config.get("defocus_levels", [{"blur_target_range": [0.084]}])[0]["blur_target_range"][0]
parameters = compute_focus_parameters(5.0, blur, 1.0, "near")
records = []
for index in range(config["samples_per_session"]):
    image = batch / "images" / f"fixture_b{batch_index:03d}_v{index:02d}.png"
    image.write_bytes(b"fixture for merge test, not a rendered image")
    records.append({
        "file_name": image.name, "image_path": str(image),
        "image_points": [[1.0, 2.0]], "world_points": [[0.0, 0.0, 0.0]],
        "visibility": [1], "board_rows": 7, "board_cols": 11,
        "inner_pattern_size": [10, 6], "session_f_stop": 1.0,
        "defocus_blur": parameters, "subject_distance": 5.0,
        "focus_distance": parameters["focus_distance"],
    })
(batch / "ground_truth.json").write_text(json.dumps({"records": records}))
(batch / "forwarded_config.json").write_text(json.dumps(config))
(batch / "batch_status.json").write_text(json.dumps({
    "expected_count": len(records), "actual_count": len(records), "success": True,
}))
'''


class DefocusCliTests(unittest.TestCase):
    def test_dry_run_and_argument_validation(self):
        result = subprocess.run([sys.executable, str(GENERATOR), "--dry-run"], capture_output=True, text=True, check=True)
        config = json.loads(result.stdout)
        self.assertEqual(config["total_images"], 1500)
        self.assertEqual(config["defocus_strength"], "enhanced")
        self.assertEqual(config["focus_side_policy"], "mixed")
        self.assertFalse(Path(config["out_dir"]).exists())
        for option, value in (("--max-sessions", "0"), ("--defocus-scale", "nan"), ("--defocus-scale", "1000")):
            with self.subTest(option=option, value=value):
                failed = subprocess.run([sys.executable, str(GENERATOR), "--dry-run", option, value], capture_output=True, text=True)
                self.assertEqual(failed.returncode, 2)

    def test_worker_arguments_merge_annotations_and_existing_data_guard(self):
        with tempfile.TemporaryDirectory(prefix="defocus_cli_test_") as temp:
            root = Path(temp)
            worker = root / "fixture_worker.py"
            worker.write_text(textwrap.dedent(FIXTURE_WORKER).lstrip())
            worker.chmod(0o700)
            output = root / "dataset"
            command = [
                sys.executable, str(GENERATOR), "--headless",
                "--python-sh", str(worker), "--out-dir", str(output),
                "--max-sessions", "2", "--samples-per-session", "2",
                "--seed", "1110", "--defocus-strength", "enhanced",
                "--defocus-scale", "1.0", "--focus-side", "mixed",
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for index in range(2):
                forwarded = json.loads((output / "batches" / f"batch_{index:03d}" / "forwarded_config.json").read_text())
                self.assertEqual(forwarded["defocus_strength"], "enhanced")
                self.assertEqual(forwarded["focus_side_policy"], "mixed")
                self.assertEqual(forwarded["defocus_scale"], 1.0)
                self.assertEqual(forwarded["seed"], 1110)
                self.assertEqual(forwarded["total_images"], 4)
            merged = json.loads((output / "ground_truth.json").read_text())
            self.assertEqual(len(merged["records"]), 4)
            self.assertEqual(len(list((output / "images").glob("*.png"))), 4)
            self.assertTrue((output / "ground_truth.npz").is_file())
            sessions = json.loads((output / "sessions.json").read_text())["sessions"]
            self.assertEqual(len(sessions), 2)
            for session in sessions:
                self.assertEqual(session["num_views"], 2)
                self.assertEqual(session["session_f_stop"], 1.0)
                for view in session["views"]:
                    self.assertIn("effective_blur_target", view["defocus_blur"])
                    self.assertLess(view["focus_distance"], view["subject_distance"])
            original_truth = (output / "ground_truth.json").read_bytes()
            repeated = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("Output directory is not empty", repeated.stderr)
            self.assertEqual((output / "ground_truth.json").read_bytes(), original_truth)


if __name__ == "__main__":
    unittest.main()
