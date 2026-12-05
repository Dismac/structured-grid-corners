"""Collect the super-noise and slightly enhanced defocus datasets sequentially."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from datagen_runtime import SCRIPT_DIR, positive_int
from extreme_defocus_config import PRESETS, positive_finite
from noise_config import NOISE_PRESETS
from verify_dataset import verify_dataset


def positive_scale(value):
    try:
        return positive_finite(value, "defocus scale")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def make_plan(args):
    root = Path(args.out_root).expanduser().resolve() if args.out_root else SCRIPT_DIR / "output" / datetime.now().strftime("noise_defocus_%Y%m%d_%H%M%S_%f")
    launcher = str(Path(args.python_sh).expanduser().resolve())
    datasets = []
    for scenario, script, options in (
        ("noise", "standalone_sensor_noise.py", ["--noise-strength", args.noise_strength]),
        ("defocus", "standalone_defocus_blur.py", ["--defocus-strength", args.defocus_strength, "--defocus-scale", str(args.defocus_scale), "--focus-side", "mixed"]),
    ):
        script_path = str(SCRIPT_DIR / script)
        arguments = [
            "--headless", "--seed", str(args.seed),
            "--max-sessions", str(args.max_sessions),
            "--samples-per-session", str(args.samples_per_session),
            "--python-sh", launcher,
            "--out-dir", str(root / scenario),
            "--plan-dir", str(root / "_shared_batch_plans"), *options,
        ]
        # Use the exact generator parsers for validation before creating output.
        config = json.loads(subprocess.check_output(
            [sys.executable, script_path, *arguments, "--dry-run"], text=True,
        ))
        datasets.append({
            "scenario": scenario, "command": [launcher, script_path, *arguments],
            "config": config, "status": "pending",
        })
    return {
        "out_root": str(root), "seed": args.seed,
        "total_images": 2 * args.max_sessions * args.samples_per_session,
        "datasets": datasets,
    }


def run_logged(command, log_path):
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=str(SCRIPT_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if return_code != 0:
        raise RuntimeError(f"Collection process exited {return_code}; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Collect noise and defocus: 50 sessions each, 30 images/session by default.")
    parser.add_argument("--seed", type=int, default=1110)
    parser.add_argument("--max-sessions", type=positive_int, default=50)
    parser.add_argument("--samples-per-session", type=positive_int, default=30)
    parser.add_argument("--out-root")
    parser.add_argument("--python-sh", default=os.environ.get("ISAAC_SIM_PYTHON_SH", str(Path("isaac-sim/python.sh"))))
    parser.add_argument("--noise-strength", choices=list(NOISE_PRESETS), default="super")
    parser.add_argument("--defocus-strength", choices=list(PRESETS), default="enhanced")
    parser.add_argument("--defocus-scale", type=positive_scale, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = make_plan(args)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    launcher = Path(plan["datasets"][0]["command"][0])
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise FileNotFoundError(f"Isaac Sim launcher is not executable: {launcher}")
    root = Path(plan["out_root"])
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Output root is not empty: {root}. Choose a new --out-root.")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    manifest = root / "run_manifest.json"

    def save_manifest():
        manifest.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    save_manifest()
    print(f"[Runner] Output root: {root}", flush=True)
    print(f"[Runner] noise={args.noise_strength}, defocus={args.defocus_strength}; {args.max_sessions} sessions each; total {plan['total_images']} images", flush=True)
    for dataset in plan["datasets"]:
        scenario = dataset["scenario"]
        dataset["status"] = "running"
        save_manifest()
        try:
            run_logged(dataset["command"], root / "logs" / f"{scenario}.log")
            dataset["verified_counts"] = verify_dataset(root / scenario, args.max_sessions, args.samples_per_session)
        except BaseException as exc:
            dataset["status"] = "failed"
            dataset["error"] = str(exc)
            save_manifest()
            raise
        dataset["status"] = "complete"
        save_manifest()
        print(f"[Runner] Verified {scenario}: {dataset['verified_counts']}", flush=True)
    print(f"[Runner] Both datasets completed: {root}", flush=True)


if __name__ == "__main__":
    main()
