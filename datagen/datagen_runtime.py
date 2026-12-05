"""Shared launch paths and acquisition arguments for the portable generators."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
IR_DOMAIN_CHOICES = ("none", "ir_gray_normal", "ir_low_contrast", "ir_hotspot_vignette", "ir_mixed_hard", "ir_thermal_realistic")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def add_common_arguments(parser):
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=1110)
    parser.add_argument("--max-sessions", type=positive_int, default=50)
    parser.add_argument("--samples-per-session", type=positive_int, default=30)
    parser.add_argument("--out-dir", help="New or empty directory; default: output/<scenario>_<timestamp> beside this script.")
    parser.add_argument("--plan-dir", help="Shared camera/board/pose plans; default: <out-dir>/_shared_batch_plans.")
    parser.add_argument("--python-sh", default=os.environ.get("ISAAC_SIM_PYTHON_SH", str(Path("isaac-sim/python.sh"))))
    parser.add_argument("--dry-run", action="store_true", help="Show settings without starting Isaac Sim or writing files.")


def initialize(args, scenario, extra=None):
    if args.batch_index < 0:
        raise ValueError("batch index must be non-negative")
    if args.out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.out_dir = str(SCRIPT_DIR / "output" / f"{scenario}_{stamp}")
    args.out_dir = str(Path(args.out_dir).expanduser().resolve())
    args.python_sh = str(Path(args.python_sh).expanduser().resolve())
    args.plan_dir = str(Path(args.plan_dir).expanduser().resolve()) if args.plan_dir else str(Path(args.out_dir) / "_shared_batch_plans")
    config = {
        "scenario": scenario,
        "seed": args.seed,
        "max_sessions": args.max_sessions,
        "samples_per_session": args.samples_per_session,
        "total_images": args.max_sessions * args.samples_per_session,
        "out_dir": args.out_dir,
        "plan_dir": args.plan_dir,
        "python_sh": args.python_sh,
        "image_size": [1280, 1024],
        **(extra or {}),
    }
    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        raise SystemExit(0)
    return config


def prepare_output(args, config):
    launcher = Path(args.python_sh)
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise FileNotFoundError(f"Isaac Sim launcher is not executable: {launcher}")
    output = Path(args.out_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output directory is not empty: {output}. Choose a new --out-dir.")
    (output / "batches").mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Manager] Output: {output}", flush=True)
    print(f"[Manager] {config['max_sessions']} sessions x {config['samples_per_session']} images", flush=True)


def worker_common_arguments(args):
    return [
        "--max-sessions", str(args.max_sessions),
        "--samples-per-session", str(args.samples_per_session),
        "--python-sh", args.python_sh,
        "--plan-dir", args.plan_dir,
    ]


def background_textures():
    return [str(SCRIPT_DIR / "textures" / name) for name in (
        "white-paper-background.jpg", "blue-wall-background.jpg",
        "oak-wood-texture-design-background.jpg", "grunge-wall-texture.jpg",
    )]
