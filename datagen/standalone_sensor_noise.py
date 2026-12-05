"""Portable noise generator with local assets and configurable Isaac Sim path."""

import argparse
import asyncio
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

from datagen_runtime import (
    add_common_arguments, initialize, prepare_output, worker_common_arguments,
    background_textures, IR_DOMAIN_CHOICES,
)
from noise_config import NOISE_PRESETS, sample_noise_profile, apply_sensor_noise, noise_metadata


def parse_args():
    parser = argparse.ArgumentParser(description="Portable noise chessboard acquisition, 50 sessions by default.")
    add_common_arguments(parser)
    parser.add_argument("--ir-domain", choices=IR_DOMAIN_CHOICES, default="none")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--disable-noise", action="store_true")
    parser.add_argument("--noise-strength", choices=list(NOISE_PRESETS), default="super")
    parser.add_argument("--distortion-mode", choices=["none", "reasonable"], default="none")
    return parser.parse_args()


ARGS = parse_args()
RUN_CONFIG = initialize(ARGS, 'noise', {**noise_metadata(ARGS.noise_strength), "noise_enabled": not ARGS.disable_noise, "defocus_enabled": False, "ir_domain": ARGS.ir_domain, "distortion_mode": ARGS.distortion_mode})

import numpy as np
from board_material_profile import get_default_board_material_profile, randomize_board_material_profile
import shared_batch_plan
from shared_batch_plan import load_or_create_shared_batch_plan
from session_format import prepare_session_payload, write_sessions_json
from ir_like_postprocess import apply_ir_like_postprocess, make_ir_like_profile

shared_batch_plan.PLAN_ROOT = Path(ARGS.plan_dir)

width, height = 1280, 1024
base_camera_matrix = [[2580.0, 0.0, 640.0], [0.0, 2580.0, 512.0], [0.0, 0.0, 1.0]]
base_distortion_coefficients = [0.0] * 8
pixel_size = 3
f_stop = 0.0
focus_distance = 3.0

BOARD_ROW_OPTIONS = [6, 7, 8]
BOARD_COL_OPTIONS = [9, 10, 11, 12, 13]
board_rows = 7
board_cols = 11
square_size = 0.1
board_thickness = 0.0008
board_backing_thickness = 0.0025
board_margin = 0.035
isaac_to_cv = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
background_texture_paths = background_textures()

current_camera_matrix = np.array(base_camera_matrix, dtype=np.float64)
current_distortion_coefficients = np.array(base_distortion_coefficients, dtype=np.float64)
current_camera_profile = {
    "fx": float(base_camera_matrix[0][0]),
    "fy": float(base_camera_matrix[1][1]),
    "cx": float(base_camera_matrix[0][2]),
    "cy": float(base_camera_matrix[1][2]),
    "distortion_coefficients": list(base_distortion_coefficients),
}
current_board_material_profile = get_default_board_material_profile()
current_sensor_noise_profile = {
    "noise_level": "medium",
    "shot_noise_scale": 0.005,
    "read_noise_sigma_dn": 4.0,
    "row_noise_sigma_dn": 0.6,
}
SAMPLES_PER_BATCH = ARGS.samples_per_session
CAMERA_POSITION_SAMPLES = 35
ORIENTATIONS_PER_POSITION = 30
PHASE_COUNT = 2
TOTAL_SAMPLES = ARGS.max_sessions * SAMPLES_PER_BATCH
current_board_rows = board_rows
current_board_cols = board_cols
MAX_INNER_CORNERS = (max(BOARD_ROW_OPTIONS) - 1) * (max(BOARD_COL_OPTIONS) - 1)


def build_padded_corner_arrays(records):
    image_points = np.full((len(records), MAX_INNER_CORNERS, 2), np.nan, dtype=np.float32)
    world_points = np.full((len(records), MAX_INNER_CORNERS, 3), np.nan, dtype=np.float32)
    visibility = np.zeros((len(records), MAX_INNER_CORNERS), dtype=np.uint8)
    valid_corner_count = np.zeros(len(records), dtype=np.int32)
    for idx, record in enumerate(records):
        count = len(record["image_points"])
        valid_corner_count[idx] = count
        image_points[idx, :count] = np.array(record["image_points"], dtype=np.float32)
        world_points[idx, :count] = np.array(record["world_points"], dtype=np.float32)
        visibility[idx, :count] = np.array(record["visibility"], dtype=np.uint8)
    return image_points, world_points, visibility, valid_corner_count


def write_batch_status(batch_dir: Path, expected_count: int, actual_count: int, success: bool, error_message: str | None = None):
    status_path = batch_dir / "batch_status.json"
    with status_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "expected_count": expected_count,
                "actual_count": actual_count,
                "success": success,
                "error_message": error_message,
            },
            f,
            ensure_ascii=True,
            indent=2,
        )


def write_merged_ground_truth_files(base_out_dir: Path, records):
    records, sessions = prepare_session_payload(base_out_dir, records, image_size=[width, height], square_size_m=square_size)
    gt_json_path = base_out_dir / "ground_truth.json"
    if ARGS.distortion_mode == "reasonable" and ARGS.disable_noise:
        description = "Procedural chessboard images with session-level reasonable pinhole distortion and analytical subpixel ground truth"
        sensor_noise_mode = "disabled"
        camera_profile_mode = "fixed_reasonable_distortion_per_session"
    elif ARGS.distortion_mode == "reasonable":
        description = "Procedural chessboard images with session-level reasonable pinhole distortion, session-level sensor noise, and analytical subpixel ground truth"
        sensor_noise_mode = "per_session"
        camera_profile_mode = "fixed_reasonable_distortion_per_session"
    else:
        description = "Procedural chessboard images with session-level camera sensor noise and analytical subpixel ground truth"
        sensor_noise_mode = "disabled" if ARGS.disable_noise else "per_session"
        camera_profile_mode = "fixed_baseline_profile"
    with gt_json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "info": {
                    "description": description,
                    "image_size": [width, height],
                    "board_row_options": BOARD_ROW_OPTIONS,
                    "board_col_options": BOARD_COL_OPTIONS,
                    "board_spec_mode": "per_batch_and_per_record",
                    "square_size_m": square_size,
                    "camera_profile_mode": camera_profile_mode,
                    "sensor_noise_profile_mode": sensor_noise_mode,
                    "distortion_profile_mode": ARGS.distortion_mode,
                    "ir_domain": ARGS.ir_domain,
                    **noise_metadata(ARGS.noise_strength),
                    "image_storage_mode": "merged_copy_with_batch_originals_preserved",
                },
                "records": records,
                "sessions": sessions,
            },
            f,
            ensure_ascii=True,
            indent=2,
        )
    write_sessions_json(base_out_dir, sessions)

    if records:
        image_points, world_points, visibility, valid_corner_count = build_padded_corner_arrays(records)
        np.savez_compressed(
            base_out_dir / "ground_truth.npz",
            image_names=np.array([record["file_name"] for record in records]),
            image_points=image_points,
            world_points=world_points,
            visibility=visibility,
            valid_corner_count=valid_corner_count,
            board_rows=np.array([record["board_rows"] for record in records], dtype=np.int32),
            board_cols=np.array([record["board_cols"] for record in records], dtype=np.int32),
            inner_rows=np.array([record["inner_pattern_size"][1] for record in records], dtype=np.int32),
            inner_cols=np.array([record["inner_pattern_size"][0] for record in records], dtype=np.int32),
        )


def manager_main(args):
    script_path = Path(__file__).resolve()
    python_sh = Path(args.python_sh)
    out_dir = Path(args.out_dir)
    batch_root = out_dir / "batches"
    num_batches = args.max_sessions
    prepare_output(args, RUN_CONFIG)

    try:
        for batch_index in range(num_batches):
            cmd = [
                str(python_sh),
                str(script_path),
                "--worker",
                "--batch-index",
                str(batch_index),
                "--seed",
                str(args.seed),
                "--out-dir",
                str(out_dir),
            ]
            if args.headless:
                cmd.append("--headless")
            if args.disable_noise:
                cmd.append("--disable-noise")
            cmd.extend(["--noise-strength", args.noise_strength])
            cmd.extend(["--ir-domain", args.ir_domain])
            cmd.extend(["--distortion-mode", args.distortion_mode])
            cmd.extend(worker_common_arguments(args))
            print(f"[Manager] Running batch {batch_index + 1}/{num_batches}")
            proc = subprocess.Popen(cmd, cwd=str(script_path.parent))
            try:
                return_code = proc.wait()
            except KeyboardInterrupt:
                print("[Manager] Interrupted. Stopping current worker.")
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise SystemExit(130)
            if return_code != 0:
                raise RuntimeError(f"Worker exited with code {return_code} on batch {batch_index:03d}")
            status_path = batch_root / f"batch_{batch_index:03d}" / "batch_status.json"
            if not status_path.exists():
                raise RuntimeError(f"Missing batch status after worker finished: {status_path}")
            with status_path.open("r", encoding="utf-8") as f:
                status = json.load(f)
            if not status.get("success"):
                raise RuntimeError(f"Batch {batch_index:03d} failed early: {status.get('error_message')}")

        merge_batch_outputs(out_dir, num_batches)
        print("[Manager] All batches completed.")
    except Exception:
        print("[Error] standalone_sensor_noise.py manager failed with an exception:")
        traceback.print_exc()
        raise


def merge_batch_outputs(out_dir: Path, num_batches: int):
    final_images_dir = out_dir / "images"
    final_images_dir.mkdir(parents=True, exist_ok=True)
    merged_records = []

    for batch_index in range(num_batches):
        batch_dir = out_dir / "batches" / f"batch_{batch_index:03d}"
        gt_json_path = batch_dir / "ground_truth.json"
        if not gt_json_path.exists():
            raise RuntimeError(f"Missing batch ground truth: {gt_json_path}")
        with gt_json_path.open("r", encoding="utf-8") as f:
            batch_data = json.load(f)
        for record in batch_data["records"]:
            src = Path(record["image_path"])
            dst = final_images_dir / record["file_name"]
            if src.exists() and src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            merged_record = dict(record)
            merged_record["batch_image_path"] = str(src)
            merged_record["merged_image_path"] = str(dst)
            merged_record["image_path"] = str(dst)
            merged_records.append(merged_record)

    merged_records.sort(key=lambda record: record["file_name"])
    write_merged_ground_truth_files(out_dir, merged_records)
    print(f"[Manager] Merged {len(merged_records)} images into {out_dir}")


if ARGS.merge_only:
    out_dir = Path(ARGS.out_dir).resolve()
    batch_root = out_dir / "batches"
    batch_dirs = sorted(path for path in batch_root.glob("batch_*") if path.is_dir())
    if not batch_dirs:
        raise RuntimeError(f"No batch directories found under: {batch_root}")
    merge_batch_outputs(out_dir, len(batch_dirs))
    print("[Manager] Merge-only repair completed.")
    sys.exit(0)


if not ARGS.worker:
    manager_main(ARGS)
    sys.exit(0)


from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": ARGS.headless})

import carb
import carb.settings
import isaacsim.core.utils.numpy.rotations as rot_utils
import omni.kit.app
import omni.replicator.core as rep
import omni.usd
import cv2
from isaacsim.core.utils.stage import create_new_stage
from isaacsim.sensors.camera import Camera
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation as R

sample_poses = [
    {"name": "pose_00_front", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 90.0},
    {"name": "pose_01_yaw_m15", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.0, "yaw": -15.0, "pitch": 0.0, "roll": 90.0},
    {"name": "pose_02_yaw_p15", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.0, "yaw": 15.0, "pitch": 0.0, "roll": 90.0},
    {"name": "pose_03_pitch_m15", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": -15.0, "roll": 90.0},
    {"name": "pose_04_pitch_p15", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 15.0, "roll": 90.0},
    {"name": "pose_05_roll_m15", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 75.0},
    {"name": "pose_06_roll_p15", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 105.0},
    {"name": "pose_07_left", "cam_x": -5.0, "focus_dist": 5.0, "y": -0.5, "z": 0.0, "yaw": -15.0, "pitch": 0.0, "roll": 90.0},
    {"name": "pose_08_right", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.5, "z": 0.0, "yaw": 15.0, "pitch": 0.0, "roll": 90.0},
    {"name": "pose_09_up", "cam_x": -5.0, "focus_dist": 5.0, "y": 0.0, "z": 0.2, "yaw": 0.0, "pitch": -15.0, "roll": 90.0},
]


def build_local_inner_corners() -> np.ndarray:
    inner_rows = current_board_rows - 1
    inner_cols = current_board_cols - 1
    row_coords = np.linspace((inner_rows - 1) * square_size / 2.0, -(inner_rows - 1) * square_size / 2.0, inner_rows)
    col_coords = np.linspace(-(inner_cols - 1) * square_size / 2.0, (inner_cols - 1) * square_size / 2.0, inner_cols)
    return np.array([[0.0, row_y, col_z] for row_y in row_coords for col_z in col_coords], dtype=np.float64)

def build_outer_quad_local() -> np.ndarray:
    half_h = current_board_rows * square_size / 2.0
    half_w = current_board_cols * square_size / 2.0
    return np.array(
        [
            [0.0, half_h, -half_w],
            [0.0, half_h, half_w],
            [0.0, -half_h, half_w],
            [0.0, -half_h, -half_w],
        ],
        dtype=np.float64,
    )

def get_current_inner_pattern_size():
    return [current_board_cols - 1, current_board_rows - 1]


def get_current_board_spec():
    return {
        "board_rows": current_board_rows,
        "board_cols": current_board_cols,
        "inner_pattern_size": get_current_inner_pattern_size(),
        "square_size_m": square_size,
    }


def randomize_board_spec(rng: random.Random):
    global current_board_rows
    global current_board_cols
    current_board_rows = rng.choice(BOARD_ROW_OPTIONS)
    current_board_cols = rng.choice(BOARD_COL_OPTIONS)
    return get_current_board_spec()


def apply_board_spec(board_spec: dict):
    global current_board_rows
    global current_board_cols
    current_board_rows = int(board_spec["board_rows"])
    current_board_cols = int(board_spec["board_cols"])
    return get_current_board_spec()


def ensure_xform_ops(xformable: UsdGeom.Xformable):
    ops = {op.GetOpType(): op for op in xformable.GetOrderedXformOps()}
    translate_op = ops.get(UsdGeom.XformOp.TypeTranslate)
    if translate_op is None:
        translate_op = xformable.AddTranslateOp()
    rotate_op = ops.get(UsdGeom.XformOp.TypeRotateXYZ)
    if rotate_op is None:
        rotate_op = xformable.AddRotateXYZOp()
    scale_op = ops.get(UsdGeom.XformOp.TypeScale)
    if scale_op is None:
        scale_op = xformable.AddScaleOp()
    xformable.SetXformOpOrder([translate_op, rotate_op, scale_op])
    return translate_op, rotate_op, scale_op


def create_preview_material(stage, material_path: str, color, roughness=0.4, metallic=0.0, ior=1.46):
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def update_preview_material(stage, material_path: str, color, roughness=0.4, metallic=0.0, ior=1.46):
    material_prim = stage.GetPrimAtPath(material_path)
    if not material_prim:
        return create_preview_material(stage, material_path, color, roughness=roughness, metallic=metallic, ior=ior)
    shader = UsdShade.Shader.Get(stage, f"{material_path}/PreviewSurface")
    if not shader:
        return create_preview_material(stage, material_path, color, roughness=roughness, metallic=metallic, ior=ior)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    return UsdShade.Material.Get(stage, material_path)


def apply_board_material_profile(stage, profile):
    update_preview_material(
        stage,
        "/Chessboard/Looks/Black",
        profile["black_color"],
        roughness=profile["roughness"],
        metallic=profile["metallic"],
        ior=profile["ior"],
    )
    update_preview_material(
        stage,
        "/Chessboard/Looks/White",
        profile["white_color"],
        roughness=profile["roughness"],
        metallic=profile["metallic"],
        ior=profile["ior"],
    )


def bind_random_material(stage, prim, material_path: str, color, roughness):
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    return material


def bind_textured_material(stage, prim, material_path: str, texture_path: str, tint, roughness):
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    st_reader = UsdShade.Shader.Define(stage, f"{material_path}/PrimvarReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    uvtex = UsdShade.Shader.Define(stage, f"{material_path}/DiffuseTexture")
    uvtex.CreateIdAttr("UsdUVTexture")
    uvtex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_path))
    uvtex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    uvtex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    uvtex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    uvtex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(uvtex.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    return material


def create_textured_panel(stage, prim_path: str, translate, scale):
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([
        Gf.Vec3f(0.0, -0.5, -0.5),
        Gf.Vec3f(0.0, 0.5, -0.5),
        Gf.Vec3f(0.0, 0.5, 0.5),
        Gf.Vec3f(0.0, -0.5, 0.5),
    ])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(-1.0, 0.0, 0.0)] * 4)
    mesh.SetNormalsInterpolation("vertex")
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
    st.Set([
        Gf.Vec2f(0.0, 0.0),
        Gf.Vec2f(1.0, 0.0),
        Gf.Vec2f(1.0, 1.0),
        Gf.Vec2f(0.0, 1.0),
    ])
    mesh.CreateDoubleSidedAttr(True)
    xf = UsdGeom.Xformable(mesh.GetPrim())
    t, _, s = ensure_xform_ops(xf)
    t.Set(Gf.Vec3d(*translate))
    s.Set(Gf.Vec3f(*scale))
    return mesh.GetPrim()


def create_colored_panel(stage, prim_path: str, translate, scale, material):
    prim = create_textured_panel(stage, prim_path, translate, scale)
    UsdShade.MaterialBindingAPI(prim).Bind(material)
    return prim


def random_color(low=0.08, high=0.92):
    return (
        random.uniform(low, high),
        random.uniform(low, high),
        random.uniform(low, high),
    )


def gradient_color(phase: int, t: float):
    if phase == 0:
        return (0.15 + 0.8 * t, 0.1, 0.1)
    if phase == 1:
        return (0.1, 0.15 + 0.8 * t, 0.1)
    if phase == 2:
        return (0.1, 0.1, 0.15 + 0.8 * t)
    if phase == 3:
        return (0.15 + 0.6 * t, 0.15 + 0.4 * t, 0.1)
    return (0.2 + 0.5 * t, 0.2 + 0.5 * (1.0 - t), 0.25 + 0.4 * t)


def create_procedural_checkerboard(stage, prim_path="/Chessboard"):
    if stage.GetPrimAtPath(prim_path):
        stage.RemovePrim(prim_path)

    board = UsdGeom.Xform.Define(stage, prim_path)
    board_xform = UsdGeom.Xformable(board)
    board_t, board_r, board_s = ensure_xform_ops(board_xform)
    board_t.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    board_r.Set(Gf.Vec3f(0.0, 0.0, 0.0))
    board_s.Set(Gf.Vec3f(1.0, 1.0, 1.0))

    looks_scope = f"{prim_path}/Looks"
    UsdGeom.Scope.Define(stage, looks_scope)
    black_material = create_preview_material(
        stage,
        f"{looks_scope}/Black",
        current_board_material_profile["black_color"],
        roughness=current_board_material_profile["roughness"],
        metallic=current_board_material_profile["metallic"],
        ior=current_board_material_profile["ior"],
    )
    white_material = create_preview_material(
        stage,
        f"{looks_scope}/White",
        current_board_material_profile["white_color"],
        roughness=current_board_material_profile["roughness"],
        metallic=current_board_material_profile["metallic"],
        ior=current_board_material_profile["ior"],
    )

    cells_scope = f"{prim_path}/Cells"
    UsdGeom.Scope.Define(stage, cells_scope)

    half_rows = current_board_rows / 2.0
    half_cols = current_board_cols / 2.0
    for row in range(current_board_rows):
        for col in range(current_board_cols):
            center_y = (half_rows - row - 0.5) * square_size
            center_z = (col - half_cols + 0.5) * square_size
            cell_path = f"{cells_scope}/cell_r{row:02d}_c{col:02d}"
            if (row + col) % 2 == 0:
                material = black_material
            else:
                material = white_material
            create_colored_panel(
                stage,
                cell_path,
                (0.0, center_y, center_z),
                (1.0e-4, square_size, square_size),
                material,
            )

    return board.GetPrim()


def randomize_camera_profile(rng: random.Random):
    global current_camera_matrix
    global current_distortion_coefficients
    global current_camera_profile

    focal_base = float(base_camera_matrix[0][0])
    principal_x_base = float(base_camera_matrix[0][2])
    principal_y_base = float(base_camera_matrix[1][2])

    focal_scale = rng.uniform(0.80, 1.20)
    fx = focal_base * focal_scale
    fy = fx

    cx = principal_x_base
    cy = principal_y_base
    distortion = np.array(base_distortion_coefficients, dtype=np.float64)

    current_camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    current_distortion_coefficients = distortion
    current_camera_profile = {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "distortion_coefficients": distortion.tolist(),
    }
    return current_camera_profile


def apply_camera_profile(camera_profile: dict):
    global current_camera_matrix
    global current_distortion_coefficients
    global current_camera_profile

    fx = float(camera_profile["fx"])
    fy = float(camera_profile["fy"])
    cx = float(camera_profile["cx"])
    cy = float(camera_profile["cy"])
    distortion = np.array(camera_profile["distortion_coefficients"], dtype=np.float64)
    current_camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    current_distortion_coefficients = distortion
    current_camera_profile = {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "distortion_coefficients": distortion.tolist(),
    }
    return current_camera_profile


def randomize_reasonable_distortion_profile(rng: random.Random):
    global current_camera_matrix
    global current_distortion_coefficients
    global current_camera_profile

    focal_base = float(base_camera_matrix[0][0])
    principal_x_base = float(base_camera_matrix[0][2])
    principal_y_base = float(base_camera_matrix[1][2])

    focal_scale = rng.uniform(0.80, 1.20)
    fx = focal_base * focal_scale
    fy = fx
    cx = principal_x_base
    cy = principal_y_base

    if rng.random() < 0.7:
        distortion_style = "barrel"
        k1 = rng.uniform(-0.16, -0.05)
        k2 = rng.uniform(0.005, 0.045)
        k3 = rng.uniform(-0.012, 0.012)
    else:
        distortion_style = "pincushion"
        k1 = rng.uniform(0.03, 0.10)
        k2 = rng.uniform(-0.03, 0.015)
        k3 = rng.uniform(-0.010, 0.010)
    p1 = rng.uniform(-0.0010, 0.0010)
    p2 = rng.uniform(-0.0010, 0.0010)
    distortion = np.array([k1, k2, p1, p2, k3, 0.0, 0.0, 0.0], dtype=np.float64)

    current_camera_matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    current_distortion_coefficients = distortion
    current_camera_profile = {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "distortion_coefficients": distortion.tolist(),
        "distortion_style": distortion_style,
        "distortion_mode": "reasonable",
    }
    return current_camera_profile


def randomize_sensor_noise_profile(rng: random.Random):
    global current_sensor_noise_profile
    current_sensor_noise_profile = sample_noise_profile(rng, ARGS.noise_strength)





def reset_base_camera_profile():
    global current_camera_matrix
    global current_distortion_coefficients
    global current_camera_profile

    current_camera_matrix = np.array(base_camera_matrix, dtype=np.float64)
    current_distortion_coefficients = np.array(base_distortion_coefficients, dtype=np.float64)
    current_camera_profile = {
        "fx": float(base_camera_matrix[0][0]),
        "fy": float(base_camera_matrix[1][1]),
        "cx": float(base_camera_matrix[0][2]),
        "cy": float(base_camera_matrix[1][2]),
        "distortion_coefficients": list(base_distortion_coefficients),
    }
    return current_camera_profile


def randomize_distortion_only_profile(rng: random.Random):
    global current_camera_matrix
    global current_distortion_coefficients
    global current_camera_profile

    k1 = rng.uniform(-0.05, 0.015)
    k2 = rng.uniform(-0.015, 0.08)
    p1 = rng.uniform(-0.0008, 0.0008)
    p2 = rng.uniform(-0.0008, 0.0008)
    k3 = rng.uniform(-0.01, 0.04)
    distortion = np.array([k1, k2, p1, p2, k3, 0.0, 0.0, 0.0], dtype=np.float64)

    current_camera_matrix = np.array(base_camera_matrix, dtype=np.float64)
    current_distortion_coefficients = distortion
    current_camera_profile = {
        "fx": float(base_camera_matrix[0][0]),
        "fy": float(base_camera_matrix[1][1]),
        "cx": float(base_camera_matrix[0][2]),
        "cy": float(base_camera_matrix[1][2]),
        "distortion_coefficients": distortion.tolist(),
    }
    return current_camera_profile


def apply_current_camera_profile(camera: Camera):
    ((fx, _, cx), (_, fy, cy), (_, _, _)) = current_camera_matrix
    horizontal_aperture = pixel_size * width * 1e-6
    vertical_aperture = pixel_size * height * 1e-6
    focal_length = ((pixel_size * fx * 1e-6) + (pixel_size * fy * 1e-6)) / 2.0
    camera.set_clipping_range(0.05, 1.0e5)
    camera.set_opencv_pinhole_properties(
        cx=float(cx),
        cy=float(cy),
        fx=float(fx),
        fy=float(fy),
        pinhole=current_distortion_coefficients.tolist(),
    )
    camera.set_focal_length(float(focal_length))
    camera.set_focus_distance(focus_distance)
    camera.set_lens_aperture(f_stop)
    # set_opencv_pinhole_properties may update camera aperture internally; force
    # the final pair to match our square-pixel render resolution.
    camera.set_horizontal_aperture(float(horizontal_aperture), maintain_square_pixels=False)
    camera.set_vertical_aperture(float(vertical_aperture), maintain_square_pixels=False)
    actual_horizontal = float(camera.get_horizontal_aperture())
    actual_vertical = float(camera.get_vertical_aperture())
    expected_vertical = actual_horizontal / (width / float(height))
    if not np.isclose(actual_vertical, expected_vertical, rtol=1e-5, atol=1e-8):
        raise RuntimeError(
            f"Camera aperture mismatch after setup: horizontal={actual_horizontal}, "
            f"vertical={actual_vertical}, expected_vertical={expected_vertical}"
        )


class SDGDemo:
    def __init__(self):
        self._timeline = None
        self._stage = None
        self._num_frames = 0
        self._frame_counter = 0
        self._writer = None
        self._out_dir = None
        self._render_products = []
        self._in_running_state = False
        self._target = None
        self._dolly_light = None
        self._dome_light = None
        self._camera = None
        self._background_step = 0
        self._prop_records = []
        self._active_prop_count = 0
        self._prop_direction = 1

    def start(self, num_frames=1470, out_dir=None):
        print("[SDGDemo] Starting")
        self._num_frames = num_frames
        self._out_dir = out_dir if out_dir is not None else os.path.join(os.getcwd(), "_out_try3_varboard")
        self._frame_counter = 0
        self._camera_profile = reset_base_camera_profile()
        if os.path.isdir(self._out_dir):
            images_dir = os.path.join(self._out_dir, "images")
            if os.path.isdir(images_dir):
                shutil.rmtree(images_dir)
            for file_name in ("ground_truth.json", "ground_truth.npz"):
                file_path = os.path.join(self._out_dir, file_name)
                if os.path.exists(file_path):
                    os.remove(file_path)
            for stale_rgb in glob.glob(os.path.join(self._out_dir, "rgb_*.png")):
                os.remove(stale_rgb)
        os.makedirs(self._out_dir, exist_ok=True)
        self._load_env()
        self._setup_sdg()
        self._in_running_state = True

    def is_running(self):
        return self._in_running_state

    def _load_env(self):
        create_new_stage()
        self._stage = omni.usd.get_context().get_stage()

        self._target = create_procedural_checkerboard(self._stage, prim_path="/Chessboard")

        if not self._target.GetAttribute("xformOp:translate"):
            UsdGeom.Xformable(self._target).AddTranslateOp()
        if not self._target.GetAttribute("xformOp:rotateXYZ"):
            UsdGeom.Xformable(self._target).AddRotateXYZOp()

        light = UsdLux.SphereLight.Define(self._stage, "/Light")
        light.CreateRadiusAttr(0.5)
        light.CreateIntensityAttr(35000)
        light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        self._dolly_light = light.GetPrim()
        if not self._dolly_light.GetAttribute("xformOp:translate"):
            UsdGeom.Xformable(self._dolly_light).AddTranslateOp()
        self._dolly_light.GetAttribute("xformOp:translate").Set(Gf.Vec3f(0, 0, 14))

        dome = UsdLux.DomeLight.Define(self._stage, "/DomeLight")
        dome.CreateIntensityAttr(350.0)
        dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        self._dome_light = dome.GetPrim()

        self._create_background_panels()
        self._create_prop_pool(8)

    def _setup_sdg(self):
        settings = carb.settings.get_settings()
        settings.set("/omni/replicator/captureOnPlay", False)
        settings.set("/omni/replicator/asyncRendering", False)
        settings.set("/app/asyncRendering", False)
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", 16)
        settings.set("/rtx/pathtracing/totalSpp", 384)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", False)
        settings.set("/rtx/pathtracing/aa/filterRadius", 0.5)

        camera_position = np.array([0.0, 0.0, 0.0])
        camera_rotation_as_euler = np.array([0, 0, 0])
        camera = Camera(
            prim_path="/World/camera",
            position=camera_position,
            frequency=30,
            resolution=(width, height),
            orientation=rot_utils.euler_angles_to_quats(camera_rotation_as_euler, degrees=True),
        )
        camera.initialize()
        self._camera = camera
        apply_current_camera_profile(self._camera)

        self._writer = rep.WriterRegistry.get("BasicWriter")
        self._writer.initialize(output_dir=self._out_dir, rgb=True)
        self._setup_sdg_render_products()

    def _setup_sdg_render_products(self):
        print("[SDGDemo] Creating SDG render products")
        rp = rep.create.render_product("/World/camera", (1280, 1024), name="sensor", force_new=True)
        self._render_products = [rp]
        self._writer.attach(self._render_products)

    def _create_background_panels(self):
        UsdGeom.Xform.Define(self._stage, "/World/BackgroundPanels")
        create_textured_panel(
            self._stage,
            "/World/BackgroundPanels/Backdrop",
            (5.0, 0.0, 0.8),
            (0.03, 14.0, 9.0),
        )

    def _create_prop_pool(self, count: int):
        UsdGeom.Xform.Define(self._stage, "/World/RandomProps")
        self._prop_records = []
        shape_factories = [
            ("Cube", UsdGeom.Cube.Define),
            ("Sphere", UsdGeom.Sphere.Define),
            ("Cylinder", UsdGeom.Cylinder.Define),
            ("Cone", UsdGeom.Cone.Define),
        ]
        for idx in range(count):
            shape_name, factory = random.choice(shape_factories)
            prim_path = f"/World/RandomProps/{shape_name}_{idx:02d}"
            geom = factory(self._stage, prim_path)
            prim = geom.GetPrim()
            xf = UsdGeom.Xformable(prim)
            t, r, s = ensure_xform_ops(xf)
            t.Set(
                Gf.Vec3d(
                    random.uniform(1.8, 4.5),
                    random.choice([
                        random.uniform(-3.2, -1.4),
                        random.uniform(1.4, 3.2),
                    ]),
                    random.uniform(-0.8, 2.5),
                )
            )
            r.Set(
                Gf.Vec3f(
                    random.uniform(0.0, 180.0),
                    random.uniform(0.0, 180.0),
                    random.uniform(0.0, 180.0),
                )
            )
            scale_xyz = (
                random.uniform(0.15, 0.7),
                random.uniform(0.15, 0.7),
                random.uniform(0.15, 0.7),
            )
            s.Set(Gf.Vec3f(*scale_xyz))
            bind_random_material(
                self._stage,
                prim,
                f"{prim_path}/Looks/Mat",
                random_color(),
                roughness=random.uniform(0.1, 0.95),
            )
            UsdGeom.Imageable(prim).MakeInvisible()
            self._prop_records.append({"path": prim_path, "shape": shape_name, "scale": scale_xyz})

    def _clear_prop_visibility(self):
        for rec in self._prop_records:
            prim = self._stage.GetPrimAtPath(rec["path"])
            UsdGeom.Imageable(prim).MakeInvisible()

    def _set_active_prop_count(self, count: int):
        self._active_prop_count = max(0, min(count, len(self._prop_records)))
        for idx, rec in enumerate(self._prop_records):
            prim = self._stage.GetPrimAtPath(rec["path"])
            imageable = UsdGeom.Imageable(prim)
            if idx < self._active_prop_count:
                imageable.MakeVisible()
            else:
                imageable.MakeInvisible()

    def _mutate_one_prop_material(self):
        if self._active_prop_count <= 0:
            return None
        idx = random.randrange(self._active_prop_count)
        rec = self._prop_records[idx]
        prim = self._stage.GetPrimAtPath(rec["path"])
        color = random_color()
        roughness = random.uniform(0.1, 0.95)
        bind_random_material(
            self._stage,
            prim,
            f"{rec['path']}/Looks/Mat",
            color,
            roughness=roughness,
        )
        return {"path": rec["path"], "color": color, "roughness": roughness}

    def _mutate_one_prop_pose(self):
        if self._active_prop_count <= 0:
            return None
        idx = random.randrange(self._active_prop_count)
        rec = self._prop_records[idx]
        prim = self._stage.GetPrimAtPath(rec["path"])
        xf = UsdGeom.Xformable(prim)
        t, r, _ = ensure_xform_ops(xf)
        new_translate = (
            random.uniform(1.8, 4.8),
            random.choice([
                random.uniform(-3.4, -1.2),
                random.uniform(1.2, 3.4),
            ]),
            random.uniform(-0.8, 2.8),
        )
        new_rotate = (
            random.uniform(0.0, 180.0),
            random.uniform(0.0, 180.0),
            random.uniform(0.0, 180.0),
        )
        t.Set(Gf.Vec3d(*new_translate))
        r.Set(Gf.Vec3f(*new_rotate))
        return {"path": rec["path"], "translate": new_translate, "rotate_xyz_deg": new_rotate}

    def randomize_background(self, has_props: bool):
        phase = self._background_step % 10
        cycle = self._background_step // 10
        t = (cycle % 20) / 19.0

        if phase < 5:
            circle_center_x = -3.0
            circle_radius = 10.0
            theta = 2.0 * np.pi * phase / 5.0
        else:
            circle_center_x = 1.5
            circle_radius = 10.0
            theta = 2.0 * np.pi * (phase - 5) / 5.0
        light_translate = [circle_center_x + circle_radius * np.sin(theta), 0.0, circle_radius * np.cos(theta)]
        light_intensity = 70000.0
        light_color = [1.0, 1.0, 1.0]
        if phase == 0:
            light_intensity = 52000.0
        elif phase == 1:
            light_intensity = 90000.0
        elif phase == 2:
            light_intensity = 98000.0
        elif phase == 3:
            light_intensity = 88000.0 + 150000.0 * t
        elif phase == 4:
            light_intensity = 92000.0
            light_color = [0.45 + 0.55 * t, 0.78, 1.0]
        elif phase == 5:
            light_intensity = 98000.0
            light_color = [1.0, 0.72, 0.40 + 0.60 * t]
        elif phase == 6:
            light_color = [0.35 + 0.65 * t, 0.35 + 0.65 * t, 0.35 + 0.65 * t]
            light_intensity = 92000.0 + 52000.0 * t
        elif phase == 7:
            light_intensity = 94000.0 + 60000.0 * t
        elif phase == 8:
            light_intensity = 90000.0 + 170000.0 * t
            light_color = [1.0, 1.0, 1.0]
        elif phase == 9:
            light_intensity = 130000.0 + 260000.0 * t
            light_color = [1.0, 0.98, 0.95]
        self._dolly_light.GetAttribute("xformOp:translate").Set(Gf.Vec3f(*light_translate))
        UsdLux.SphereLight(self._dolly_light).GetIntensityAttr().Set(light_intensity)
        UsdLux.SphereLight(self._dolly_light).GetColorAttr().Set(Gf.Vec3f(*light_color))

        dome_intensity = 220.0 + 180.0 * t
        dome_color = (0.72 + 0.18 * t, 0.72 + 0.18 * t, 0.74 + 0.16 * t)
        if phase == 0:
            dome_intensity = 140.0 + 130.0 * t
        elif phase == 1:
            dome_intensity = 280.0 + 130.0 * t
        elif phase == 2:
            dome_intensity = 300.0 + 140.0 * t
        elif phase == 3:
            dome_intensity = 290.0 + 190.0 * t
        elif phase == 4:
            dome_intensity = 300.0 + 180.0 * t
        elif phase == 5:
            dome_intensity = 310.0 + 170.0 * t
        elif phase == 6:
            dome_intensity = 280.0 + 120.0 * t
        elif phase == 7:
            dome_color = (0.55 + 0.35 * t, 0.58 + 0.25 * t, 0.68 + 0.20 * t)
            dome_intensity = 300.0 + 130.0 * t
        elif phase == 8:
            dome_intensity = 90.0 + 220.0 * t
            dome_color = (0.92, 0.92, 0.92)
        elif phase == 9:
            dome_intensity = 180.0 + 420.0 * t
            dome_color = (0.98, 0.97, 0.95)
        UsdLux.DomeLight(self._dome_light).GetIntensityAttr().Set(dome_intensity)
        UsdLux.DomeLight(self._dome_light).GetColorAttr().Set(Gf.Vec3f(*dome_color))

        panel_info = []
        panel_name = "Backdrop"
        prim = self._stage.GetPrimAtPath(f"/World/BackgroundPanels/{panel_name}")
        color = gradient_color(phase, t)
        roughness = 1.0
        texture_path = background_texture_paths[self._background_step % len(background_texture_paths)]
        bind_textured_material(
            self._stage,
            prim,
            f"/World/BackgroundPanels/{panel_name}/Looks/Mat",
            texture_path,
            color,
            roughness=roughness,
        )
        panel_info.append({"name": panel_name, "texture": texture_path, "tint": color, "roughness": roughness})

        self._clear_prop_visibility()
        prop_mutation = None
        prop_pose_mutation = None
        if has_props:
            active_count = random.randint(2, 4)
            selected = random.sample(self._prop_records, active_count)
            for rec in selected:
                prim = self._stage.GetPrimAtPath(rec["path"])
                UsdGeom.Imageable(prim).MakeVisible()
            self._active_prop_count = active_count
            visible_paths = {rec["path"] for rec in selected}
            ordered_visible = [rec for rec in self._prop_records if rec["path"] in visible_paths]
            self._prop_records[:active_count] = ordered_visible
            prop_mutation = self._mutate_one_prop_material()
            prop_pose_mutation = self._mutate_one_prop_pose()
        else:
            self._active_prop_count = 0
        self._background_step += 1

        return {
            "environment_url": None,
            "sphere_light": {"translate": light_translate, "intensity": light_intensity, "color": light_color},
            "dome_light": {"intensity": dome_intensity, "color": dome_color},
            "background_panels": panel_info,
            "has_background_props": has_props,
            "background_props": self._prop_records[: self._active_prop_count],
            "prop_mutation": prop_mutation,
            "prop_pose_mutation": prop_pose_mutation,
        }


async def set_chessboard_orientation(sdg_demo, yaw=0.0, pitch=0.0, roll=0.0):
    prim = sdg_demo._stage.GetPrimAtPath("/Chessboard")
    if not prim or not prim.IsValid():
        print("Chessboard prim not found")
        return
    xform = UsdGeom.Xformable(prim)
    rotate_xyz_op = xform.GetRotateXYZOp()
    if rotate_xyz_op is None:
        rotate_xyz_op = xform.AddRotateXYZOp()
    rotate_xyz_op.Set(Gf.Vec3f(roll, pitch, yaw))


async def capture_rgb_to_path(
    base_out_dir,
    final_out_path,
    noise_profile=None,
    noise_seed=None,
    ir_profile=None,
    rt_subframes=4,
    timeout=5.0,
):
    existing = set(glob.glob(os.path.join(base_out_dir, "rgb_*.png")))
    await rep.orchestrator.step_async(rt_subframes=rt_subframes)

    waited = 0.0
    while waited < timeout:
        current = set(glob.glob(os.path.join(base_out_dir, "rgb_*.png")))
        new_files = sorted(current - existing)
        if new_files:
            os.makedirs(os.path.dirname(final_out_path), exist_ok=True)
            newest = new_files[-1]
            for extra in new_files[:-1]:
                os.remove(extra)
            os.replace(newest, final_out_path)
            if noise_profile is not None:
                image = cv2.imread(final_out_path, cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"Failed to read captured image for sensor noise injection: {final_out_path}")
                rng = np.random.default_rng(noise_seed)
                noisy = apply_sensor_noise(image, noise_profile, rng)
                if not cv2.imwrite(final_out_path, noisy):
                    raise RuntimeError(f"Failed to write noisy sensor image: {final_out_path}")
            if ir_profile is not None:
                image = cv2.imread(final_out_path, cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"Failed to read captured image for IR-like postprocess: {final_out_path}")
                ir_like = apply_ir_like_postprocess(image, ir_profile)
                if not cv2.imwrite(final_out_path, ir_like):
                    raise RuntimeError(f"Failed to write IR-like image: {final_out_path}")
            print(f"[Info] Data saved to: {final_out_path}")
            return
        await asyncio.sleep(0.05)
        waited += 0.05

    raise RuntimeError(f"Timed out waiting for BasicWriter output in {base_out_dir}")


async def warm_up_renderer(num_steps=12, rt_subframes=4):
    for _ in range(num_steps):
        await omni.kit.app.get_app().next_update_async()
        await rep.orchestrator.step_async(rt_subframes=rt_subframes)


def clear_pending_writer_outputs(base_out_dir):
    for pending in glob.glob(os.path.join(base_out_dir, "rgb_*.png")):
        os.remove(pending)


def clipped_bbox_from_points(points: np.ndarray):
    x_min = float(np.min(points[:, 0]))
    y_min = float(np.min(points[:, 1]))
    x_max = float(np.max(points[:, 0]))
    y_max = float(np.max(points[:, 1]))
    clipped = [
        float(np.clip(x_min, 0.0, width - 1.0)),
        float(np.clip(y_min, 0.0, height - 1.0)),
        float(np.clip(x_max, 0.0, width - 1.0)),
        float(np.clip(y_max, 0.0, height - 1.0)),
    ]
    return [x_min, y_min, x_max, y_max], clipped


def board_area_ratio_from_points(points: np.ndarray) -> float:
    _, clipped = clipped_bbox_from_points(points)
    bbox_w = max(0.0, clipped[2] - clipped[0])
    bbox_h = max(0.0, clipped[3] - clipped[1])
    return float((bbox_w * bbox_h) / float(width * height))


def write_ground_truth_snapshot(
    base_out_dir,
    gt_records,
    npz_names,
    npz_image_points,
    npz_world_points,
    npz_visibility,
    camera_info=None,
):
    gt_records, sessions = prepare_session_payload(Path(base_out_dir), gt_records, image_size=[width, height], square_size_m=square_size)
    gt_json_path = os.path.join(base_out_dir, "ground_truth.json")
    if ARGS.distortion_mode == "reasonable" and ARGS.disable_noise:
        description = "Procedural chessboard images with session-level reasonable pinhole distortion and analytical subpixel ground truth"
        sensor_noise_mode = "disabled"
    elif ARGS.distortion_mode == "reasonable":
        description = "Procedural chessboard images with session-level reasonable pinhole distortion, session-level sensor noise, and analytical subpixel ground truth"
        sensor_noise_mode = "per_session"
    else:
        description = "Procedural chessboard images with session-level camera sensor noise and analytical subpixel ground truth"
        sensor_noise_mode = "disabled" if ARGS.disable_noise else "per_session"
    info = {
        "description": description,
        "image_size": [width, height],
        "board_row_options": BOARD_ROW_OPTIONS,
        "board_col_options": BOARD_COL_OPTIONS,
        "board_spec_mode": "per_record",
        "square_size_m": square_size,
        "sensor_noise_profile_mode": sensor_noise_mode,
        "distortion_profile_mode": ARGS.distortion_mode,
        "ir_domain": ARGS.ir_domain,
        **noise_metadata(ARGS.noise_strength),
    }
    if camera_info is None:
        info["camera_profile_mode"] = "per_record"
    else:
        info["camera_matrix"] = camera_info["camera_matrix"]
        info["distortion_coefficients"] = camera_info["distortion_coefficients"]
        info["camera_profile"] = camera_info["camera_profile"]
    with open(gt_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "info": info,
                "records": gt_records,
                "sessions": sessions,
            },
            f,
            ensure_ascii=True,
            indent=2,
        )
    write_sessions_json(Path(base_out_dir), sessions)

    if npz_names:
        image_points = np.full((len(gt_records), MAX_INNER_CORNERS, 2), np.nan, dtype=np.float32)
        world_points = np.full((len(gt_records), MAX_INNER_CORNERS, 3), np.nan, dtype=np.float32)
        visibility = np.zeros((len(gt_records), MAX_INNER_CORNERS), dtype=np.uint8)
        valid_corner_count = np.zeros(len(gt_records), dtype=np.int32)
        for idx, (pts2d, pts3d, vis) in enumerate(zip(npz_image_points, npz_world_points, npz_visibility)):
            count = len(pts2d)
            valid_corner_count[idx] = count
            image_points[idx, :count] = pts2d
            world_points[idx, :count] = pts3d
            visibility[idx, :count] = vis
        np.savez_compressed(
            os.path.join(base_out_dir, "ground_truth.npz"),
            image_names=np.array(npz_names),
            image_points=image_points,
            world_points=world_points,
            visibility=visibility,
            valid_corner_count=valid_corner_count,
            board_rows=np.array([record["board_rows"] for record in gt_records], dtype=np.int32),
            board_cols=np.array([record["board_cols"] for record in gt_records], dtype=np.int32),
            inner_rows=np.array([record["inner_pattern_size"][1] for record in gt_records], dtype=np.int32),
            inner_cols=np.array([record["inner_pattern_size"][0] for record in gt_records], dtype=np.int32),
            camera_matrix=np.array(
                current_camera_matrix if camera_info is None else camera_info["camera_matrix"],
                dtype=np.float64,
            ),
            distortion_coefficients=np.array(
                current_distortion_coefficients
                if camera_info is None
                else camera_info["distortion_coefficients"],
                dtype=np.float64,
            ),
        )


GT_FLUSH_INTERVAL = 50


def project_inner_corners(pose):
    rotation = R.from_euler("xyz", [pose["roll"], pose["pitch"], pose["yaw"]], degrees=True).as_matrix()
    board_translation = np.array([0.0, pose["y"], pose["z"]], dtype=np.float64)
    world_points = (build_local_inner_corners() @ rotation.T) + board_translation
    camera_position = np.array([pose["cam_x"], 0.0, 0.0], dtype=np.float64)
    camera_points = (world_points - camera_position) @ isaac_to_cv.T
    image_points, _ = cv2.projectPoints(
        camera_points.reshape(-1, 1, 3),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.array(current_camera_matrix, dtype=np.float64),
        np.array(current_distortion_coefficients, dtype=np.float64),
    )
    image_points = image_points.reshape(-1, 2)
    visible = (
        (camera_points[:, 2] > 0.0)
        & (image_points[:, 0] >= 0.0)
        & (image_points[:, 0] < width)
        & (image_points[:, 1] >= 0.0)
        & (image_points[:, 1] < height)
    )
    return world_points, image_points, visible


def project_outer_quad(pose):
    rotation = R.from_euler("xyz", [pose["roll"], pose["pitch"], pose["yaw"]], degrees=True).as_matrix()
    board_translation = np.array([0.0, pose["y"], pose["z"]], dtype=np.float64)
    world_points = (build_outer_quad_local() @ rotation.T) + board_translation
    camera_position = np.array([pose["cam_x"], 0.0, 0.0], dtype=np.float64)
    camera_points = (world_points - camera_position) @ isaac_to_cv.T
    image_points, _ = cv2.projectPoints(
        camera_points.reshape(-1, 1, 3),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.array(current_camera_matrix, dtype=np.float64),
        np.array(current_distortion_coefficients, dtype=np.float64),
    )
    image_points = image_points.reshape(-1, 2)
    visible = (
        (camera_points[:, 2] > 0.0)
        & (image_points[:, 0] >= 0.0)
        & (image_points[:, 0] < width)
        & (image_points[:, 1] >= 0.0)
        & (image_points[:, 1] < height)
    )
    return world_points, image_points, visible


def board_fully_visible(cam_x, yaw, pitch, roll, y, z):
    pose = {"cam_x": cam_x, "y": y, "z": z, "yaw": yaw, "pitch": pitch, "roll": roll}
    _, _, visible = project_outer_quad(pose)
    return bool(np.all(visible))


def find_axis_limit(cam_x, yaw, pitch, roll, axis, max_search=6.0):
    base_visible = board_fully_visible(cam_x, yaw, pitch, roll, 0.0, 0.0)
    if not base_visible:
        raise RuntimeError(
            f"Board is not fully visible even at center for cam_x={cam_x}, yaw={yaw}, pitch={pitch}, roll={roll}"
        )

    low = 0.0
    high = 0.25
    while high < max_search:
        test_y = high if axis == "y" else 0.0
        test_z = high if axis == "z" else 0.0
        if board_fully_visible(cam_x, yaw, pitch, roll, test_y, test_z):
            low = high
            high *= 1.5
        else:
            break

    if high >= max_search and board_fully_visible(cam_x, yaw, pitch, roll, test_y, test_z):
        return low

    for _ in range(24):
        mid = 0.5 * (low + high)
        test_y = mid if axis == "y" else 0.0
        test_z = mid if axis == "z" else 0.0
        if board_fully_visible(cam_x, yaw, pitch, roll, test_y, test_z):
            low = mid
        else:
            high = mid
    return low


def sample_visible_board_position(cam_x, yaw, pitch, roll, rng):
    y_limit = 0.92 * find_axis_limit(cam_x, yaw, pitch, roll, "y")
    z_limit = 0.92 * find_axis_limit(cam_x, yaw, pitch, roll, "z")
    z_limit = max(0.0, z_limit)

    if y_limit <= 1e-4 and z_limit <= 1e-4:
        return 0.0, 0.0, y_limit, z_limit

    for _ in range(100):
        # Bias radius toward the boundary so samples cover image more broadly.
        r = math.sqrt(rng.uniform(0.15, 1.0))
        theta = rng.uniform(0.0, 2.0 * math.pi)
        y = y_limit * r * math.cos(theta)
        z = z_limit * r * math.sin(theta)
        if board_fully_visible(cam_x, yaw, pitch, roll, y, z):
            return float(y), float(z), float(y_limit), float(z_limit)

    # Conservative fallback near the center if random search lands on a marginal pose repeatedly.
    return 0.0, 0.0, float(y_limit), float(z_limit)


def _anchor_region_sample(anchor_name: str, rng: random.Random) -> tuple[float, float]:
    if anchor_name == "center":
        return rng.uniform(-0.28, 0.28), rng.uniform(-0.28, 0.28)
    if anchor_name == "left_upper":
        return rng.uniform(-0.85, -0.45), rng.uniform(0.45, 0.85)
    if anchor_name == "right_upper":
        return rng.uniform(0.45, 0.85), rng.uniform(0.45, 0.85)
    if anchor_name == "left_lower":
        return rng.uniform(-0.85, -0.45), rng.uniform(-0.85, -0.45)
    if anchor_name == "right_lower":
        return rng.uniform(0.45, 0.85), rng.uniform(-0.85, -0.45)
    if anchor_name == "top_mid":
        return rng.uniform(-0.24, 0.24), rng.uniform(0.45, 0.85)
    if anchor_name == "bottom_mid":
        return rng.uniform(-0.24, 0.24), rng.uniform(-0.85, -0.45)
    if anchor_name == "left_mid":
        return rng.uniform(-0.85, -0.45), rng.uniform(-0.24, 0.24)
    if anchor_name == "right_mid":
        return rng.uniform(0.45, 0.85), rng.uniform(-0.24, 0.24)
    return rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)


def sample_anchor_board_position(cam_x, yaw, pitch, roll, anchor_name: str, rng: random.Random):
    y_limit = 0.94 * find_axis_limit(cam_x, yaw, pitch, roll, "y")
    z_limit = 0.94 * find_axis_limit(cam_x, yaw, pitch, roll, "z")
    if anchor_name == "random":
        for _ in range(120):
            y = rng.uniform(-y_limit, y_limit)
            z = rng.uniform(-z_limit, z_limit)
            if board_fully_visible(cam_x, yaw, pitch, roll, y, z):
                return float(y), float(z), float(y_limit), float(z_limit)
        return 0.0, 0.0, float(y_limit), float(z_limit)
    if anchor_name == "center":
        return 0.0, 0.0, float(y_limit), float(z_limit)

    for _ in range(120):
        y_scale, z_scale = _anchor_region_sample(anchor_name, rng)
        y = y_limit * y_scale
        z = z_limit * z_scale
        if board_fully_visible(cam_x, yaw, pitch, roll, y, z):
            return float(y), float(z), float(y_limit), float(z_limit)

    return 0.0, 0.0, float(y_limit), float(z_limit)


def centered_board_area_ratio(cam_x: float, roll: float = 90.0) -> float:
    pose = {
        "cam_x": float(cam_x),
        "focus_dist": abs(float(cam_x)),
        "y": 0.0,
        "z": 0.0,
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": float(roll),
    }
    _, outer_quad_img, outer_quad_visibility = project_outer_quad(pose)
    if not bool(np.all(outer_quad_visibility)):
        raise RuntimeError(f"Board not fully visible at centered pose cam_x={cam_x}")
    return board_area_ratio_from_points(outer_quad_img)


def estimate_cam_x_for_area_ratio(target_ratio: float, *, near_abs: float = 3.25, far_abs: float = 20.0) -> float:
    near_ratio = centered_board_area_ratio(-near_abs)
    far_ratio = centered_board_area_ratio(-far_abs)
    if target_ratio >= near_ratio:
        return float(-near_abs)
    if target_ratio <= far_ratio:
        return float(-far_abs)
    low = near_abs
    high = far_abs
    for _ in range(32):
        mid = 0.5 * (low + high)
        ratio = centered_board_area_ratio(-mid)
        if ratio > target_ratio:
            low = mid
        else:
            high = mid
    return float(-0.5 * (low + high))


def solve_session_view_pose(view_spec, rng: random.Random):
    yaw = float(view_spec["yaw"])
    pitch = float(view_spec["pitch"])
    roll = float(view_spec["roll"])
    anchor_name = str(view_spec["position_anchor"])
    target_cam_x = float(view_spec.get("target_cam_x", -8.0))

    cam_x_band = max(0.9, 0.12 * abs(target_cam_x))
    cam_x_low = max(-20.0, target_cam_x - cam_x_band)
    cam_x_high = min(-3.25, target_cam_x + cam_x_band)
    if cam_x_low >= cam_x_high:
        cam_x_low = max(-20.0, min(target_cam_x, -3.35) - 0.6)
        cam_x_high = min(-3.25, max(target_cam_x, -19.9) + 0.6)

    candidates = []
    for _ in range(96):
        cam_x = rng.uniform(cam_x_low, cam_x_high)
        try:
            y, z, y_limit, z_limit = sample_anchor_board_position(
                float(cam_x), yaw, pitch, roll, anchor_name, rng
            )
        except RuntimeError:
            continue
        pose = {
            "cam_x": float(cam_x),
            "focus_dist": abs(float(cam_x)),
            "y": y,
            "z": z,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
        }
        _, outer_quad_img, outer_quad_visibility = project_outer_quad(pose)
        if not bool(np.all(outer_quad_visibility)):
            continue
        board_area_ratio = board_area_ratio_from_points(outer_quad_img)
        cam_x_error = abs(float(cam_x) - target_cam_x)
        candidates.append(
            {
                "pose": pose,
                "y_limit": y_limit,
                "z_limit": z_limit,
                "board_area_ratio": board_area_ratio,
                "cam_x_error": cam_x_error,
            }
        )

    if not candidates:
        fallback_cam_x = float(np.clip(target_cam_x, -20.0, -3.25))
        y, z, y_limit, z_limit = sample_visible_board_position(fallback_cam_x, yaw, pitch, roll, rng)
        pose = {
            "cam_x": float(fallback_cam_x),
            "focus_dist": abs(float(fallback_cam_x)),
            "y": y,
            "z": z,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
        }
        _, outer_quad_img, _ = project_outer_quad(pose)
        return pose, float(y_limit), float(z_limit), board_area_ratio_from_points(outer_quad_img)

    candidates.sort(key=lambda item: item["cam_x_error"])
    chosen = rng.choice(candidates[: min(8, len(candidates))])
    return chosen["pose"], float(chosen["y_limit"]), float(chosen["z_limit"]), float(chosen["board_area_ratio"])


async def run_calibration_acquisition(sdg_demo, base_out_dir):
    phase_count = 2
    camera_position_samples = 30
    orientations_per_position = 30
    batch_root_dir = os.path.join(base_out_dir, "batches")
    os.makedirs(batch_root_dir, exist_ok=True)
    await warm_up_renderer(num_steps=40, rt_subframes=4)
    clear_pending_writer_outputs(base_out_dir)
    all_gt_records = []
    all_npz_names = []
    all_npz_image_points = []
    all_npz_world_points = []
    all_npz_visibility = []
    batch_gt_records = []
    batch_npz_names = []
    batch_npz_image_points = []
    batch_npz_world_points = []
    batch_npz_visibility = []
    batch_dir = None
    batch_images_dir = None
    batch_camera_info = None
    total_samples = camera_position_samples * orientations_per_position * phase_count
    prop_mask = [True] * (total_samples // 2) + [False] * (total_samples - total_samples // 2)
    random.shuffle(prop_mask)
    sample_index = 0

    rng = random.Random()
    cam_x_samples = [rng.uniform(-10.0, -5.0) for _ in range(camera_position_samples)]

    for cam_idx, cam_x in enumerate(cam_x_samples):
        focus_dist = abs(cam_x)
        sdg_demo._camera.set_focus_distance(focus_dist)
        cam_pos = np.array([cam_x, 0.0, 0.0])
        cam_rot = np.array([0, 0, 0])
        rot_quat = rot_utils.euler_angles_to_quats(cam_rot, degrees=True)
        sdg_demo._camera.set_world_pose(cam_pos, rot_quat)

        for ori_idx in range(orientations_per_position):
            current_batch_index = sample_index // SAMPLES_PER_BATCH
            active_batch_index = None if batch_dir is None else int(os.path.basename(batch_dir).split("_")[-1])
            if batch_dir is None or current_batch_index != active_batch_index:
                if batch_dir is not None:
                    write_ground_truth_snapshot(
                        batch_dir,
                        batch_gt_records,
                        batch_npz_names,
                        batch_npz_image_points,
                        batch_npz_world_points,
                        batch_npz_visibility,
                        camera_info=batch_camera_info,
                    )
                batch_dir = os.path.join(batch_root_dir, f"batch_{current_batch_index:03d}")
                batch_images_dir = os.path.join(batch_dir, "images")
                os.makedirs(batch_images_dir, exist_ok=True)
                randomize_camera_profile(rng)
                apply_current_camera_profile(sdg_demo._camera)
                batch_camera_info = {
                    "camera_matrix": current_camera_matrix.tolist(),
                    "distortion_coefficients": current_distortion_coefficients.tolist(),
                    "camera_profile": dict(current_camera_profile),
                }
                batch_gt_records = []
                batch_npz_names = []
                batch_npz_image_points = []
                batch_npz_world_points = []
                batch_npz_visibility = []
                await warm_up_renderer(num_steps=12, rt_subframes=4)
                clear_pending_writer_outputs(base_out_dir)

            ori_type = rng.choice(["yaw", "pitch", "roll"])
            ori_value = rng.uniform(-45.0, 45.0)
            yaw = 0.0
            pitch = 0.0
            roll = 90.0
            roll_name = 0.0
            if ori_type == "yaw":
                yaw = ori_value
            elif ori_type == "pitch":
                pitch = ori_value
            else:
                roll = 90.0 + ori_value
                roll_name = ori_value

            y, z, y_limit, z_limit = sample_visible_board_position(cam_x, yaw, pitch, roll, rng)

            prim = sdg_demo._stage.GetPrimAtPath("/Chessboard")
            if not prim or not prim.IsValid():
                raise RuntimeError("Chessboard prim not found")
            xform = UsdGeom.Xformable(prim)
            translate_op = xform.GetTranslateOp()
            if translate_op is None:
                translate_op = xform.AddTranslateOp()
            translate_op.Set(Gf.Vec3d(0.0, y, z))

            pose = {
                "cam_x": cam_x,
                "focus_dist": focus_dist,
                "y": y,
                "z": z,
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
            }
            await set_chessboard_orientation(sdg_demo, yaw=yaw, pitch=pitch, roll=roll)

            for phase_idx in range(phase_count):
                background_info = sdg_demo.randomize_background(prop_mask[sample_index])
                await warm_up_renderer(num_steps=8, rt_subframes=4)
                clear_pending_writer_outputs(base_out_dir)
                file_name = (
                    f"rgb_focus{focus_dist:.3f}_camX{cam_x:.3f}_cam{cam_idx:02d}_ori{ori_idx:02d}"
                    f"_y{y:.3f}_z{z:.3f}_yaw{yaw:.0f}_pitch{pitch:.0f}_roll{roll_name:.0f}_phase{phase_idx:02d}.png"
                )
                out_path = os.path.join(batch_images_dir, file_name)
                ir_seed = ARGS.seed * 1000003 + sample_index * 193 + phase_idx
                ir_profile = make_ir_like_profile(ARGS.ir_domain, ir_seed)
                await capture_rgb_to_path(
                    base_out_dir,
                    out_path,
                    noise_profile=current_sensor_noise_profile,
                    noise_seed=ARGS.seed * 1000003 + sample_index * 97 + phase_idx,
                    ir_profile=ir_profile,
                    rt_subframes=4,
                )
                world_points, image_points, visibility = project_inner_corners(pose)
                record = (
                    {
                        "file_name": file_name,
                        "image_path": out_path,
                        "focus_distance": focus_dist,
                        "camera_index": cam_idx,
                        "orientation_index": ori_idx,
                        "orientation_type": ori_type,
                        "phase_index": phase_idx,
                        "sampling_limits": {"y_limit": y_limit, "z_limit": z_limit},
                        "board_pose": {
                            "translation_world": [0.0, y, z],
                            "rotation_euler_xyz_deg": [roll, pitch, yaw],
                        },
                        "camera_pose": {
                            "position_world": [cam_x, 0.0, 0.0],
                            "rotation_euler_xyz_deg": [0.0, 0.0, 0.0],
                        },
                        "camera_profile": current_camera_profile,
                        "sensor_noise_profile": dict(current_sensor_noise_profile),
                        "ir_like_profile": ir_profile,
                        "background": background_info,
                        "image_points": image_points.tolist(),
                        "world_points": world_points.tolist(),
                        "visibility": visibility.astype(np.uint8).tolist(),
                    }
                )
                all_gt_records.append(record)
                batch_gt_records.append(record)
                all_npz_names.append(file_name)
                batch_npz_names.append(file_name)
                all_npz_image_points.append(image_points.astype(np.float32))
                batch_npz_image_points.append(image_points.astype(np.float32))
                all_npz_world_points.append(world_points.astype(np.float32))
                batch_npz_world_points.append(world_points.astype(np.float32))
                all_npz_visibility.append(visibility.astype(np.uint8))
                batch_npz_visibility.append(visibility.astype(np.uint8))
                sample_index += 1
                if sample_index % GT_FLUSH_INTERVAL == 0:
                    write_ground_truth_snapshot(
                        base_out_dir,
                        all_gt_records,
                        all_npz_names,
                        all_npz_image_points,
                        all_npz_world_points,
                        all_npz_visibility,
                    )

    if batch_dir is not None:
        write_ground_truth_snapshot(
            batch_dir,
            batch_gt_records,
            batch_npz_names,
            batch_npz_image_points,
            batch_npz_world_points,
            batch_npz_visibility,
            camera_info=batch_camera_info,
        )
    write_ground_truth_snapshot(
        base_out_dir,
        all_gt_records,
        all_npz_names,
        all_npz_image_points,
        all_npz_world_points,
        all_npz_visibility,
    )
    gt_json_path = os.path.join(base_out_dir, "ground_truth.json")
    print(f"[Info] Wrote {gt_json_path}")
    print("[Info] All data collection finished.")


async def run_worker(args):
    out_dir = Path(args.out_dir).resolve()
    batch_dir = out_dir / "batches" / f"batch_{args.batch_index:03d}"
    images_dir = batch_dir / "images"
    if batch_dir.exists():
        raise FileExistsError(f"Batch directory already exists: {batch_dir}")
    images_dir.mkdir(parents=True, exist_ok=True)

    total_samples = max(TOTAL_SAMPLES, int(args.max_sessions) * SAMPLES_PER_BATCH) if args.max_sessions > 0 else TOTAL_SAMPLES
    start = args.batch_index * SAMPLES_PER_BATCH
    end = min(start + SAMPLES_PER_BATCH, total_samples)
    if start >= total_samples:
        raise RuntimeError(f"Batch index {args.batch_index} out of range")

    sdg_demo = SDGDemo()
    records = []
    error_message = None
    success = False
    try:
        batch_rng = random.Random(args.seed + args.batch_index * 1000)
        cam_x_far = estimate_cam_x_for_area_ratio(0.03)
        cam_x_near = estimate_cam_x_for_area_ratio(0.40)
        shared_batch_plan = load_or_create_shared_batch_plan(
            seed=args.seed,
            batch_index=args.batch_index,
            sample_count=end - start,
            board_row_options=BOARD_ROW_OPTIONS,
            board_col_options=BOARD_COL_OPTIONS,
            base_camera_matrix=base_camera_matrix,
            base_distortion_coefficients=base_distortion_coefficients,
            cam_x_far_abs=abs(cam_x_far),
            cam_x_near_abs=abs(cam_x_near),
        )
        apply_board_spec(shared_batch_plan["board_spec"])
        global current_board_material_profile
        current_board_material_profile = randomize_board_material_profile(batch_rng)
        if not ARGS.disable_noise:
            randomize_sensor_noise_profile(batch_rng)
        sdg_demo.start(out_dir=str(batch_dir))
        apply_board_material_profile(sdg_demo._stage, current_board_material_profile)
        await warm_up_renderer(num_steps=50 if args.batch_index == 0 else 20, rt_subframes=4)
        clear_pending_writer_outputs(str(batch_dir))
        if ARGS.distortion_mode == "reasonable":
            randomize_reasonable_distortion_profile(batch_rng)
        else:
            apply_camera_profile(shared_batch_plan["camera_profile"])
        apply_current_camera_profile(sdg_demo._camera)
        session_pose_plan = shared_batch_plan["session_pose_plan"]
        for global_index in range(start, end):
            local_index = global_index - start
            phase_idx = local_index % PHASE_COUNT

            pose_bundle = session_pose_plan[local_index]
            ori_idx = pose_bundle["orientation_index"]
            ori_type = pose_bundle["orientation_type"]
            yaw = pose_bundle["yaw"]
            pitch = pose_bundle["pitch"]
            roll = pose_bundle["roll"]
            roll_name = pose_bundle["roll_name"]
            position_anchor = pose_bundle["position_anchor"]
            target_board_area_ratio = float(pose_bundle["target_board_area_ratio"])
            target_cam_x = float(pose_bundle["target_cam_x"])
            pos_rng = random.Random(args.seed + args.batch_index * 10000 + local_index)
            pose, y_limit, z_limit, board_area_ratio = solve_session_view_pose(pose_bundle, pos_rng)
            current_cam_x = pose["cam_x"]
            y = pose["y"]
            z = pose["z"]
            focus_dist = pose["focus_dist"]

            sdg_demo._camera.set_focus_distance(focus_dist)
            cam_pos = np.array([current_cam_x, 0.0, 0.0])
            cam_rot = np.array([0, 0, 0])
            rot_quat = rot_utils.euler_angles_to_quats(cam_rot, degrees=True)
            sdg_demo._camera.set_world_pose(cam_pos, rot_quat)

            prim = sdg_demo._stage.GetPrimAtPath("/Chessboard")
            if not prim or not prim.IsValid():
                raise RuntimeError("Chessboard prim not found")
            xform = UsdGeom.Xformable(prim)
            translate_op = xform.GetTranslateOp()
            if translate_op is None:
                translate_op = xform.AddTranslateOp()
            translate_op.Set(Gf.Vec3d(0.0, y, z))
            await set_chessboard_orientation(sdg_demo, yaw=yaw, pitch=pitch, roll=roll)

            background_info = sdg_demo.randomize_background(batch_rng.random() < 0.5)
            await warm_up_renderer(num_steps=8, rt_subframes=4)
            clear_pending_writer_outputs(str(batch_dir))
            file_name = (
                f"rgb_b{args.batch_index:03d}_r{current_board_rows:02d}_c{current_board_cols:02d}_focus{abs(current_cam_x):.3f}_camX{current_cam_x:.3f}_view{local_index:02d}_ori{ori_idx:02d}"
                f"_y{y:.3f}_z{z:.3f}_yaw{yaw:.0f}_pitch{pitch:.0f}_roll{roll_name:.0f}_phase{phase_idx:02d}.png"
            )
            out_path = images_dir / file_name
            noise_seed = args.seed * 1000003 + args.batch_index * 10007 + local_index * 131 + phase_idx
            ir_seed = args.seed * 1000003 + args.batch_index * 10009 + local_index * 193 + phase_idx
            ir_profile = make_ir_like_profile(ARGS.ir_domain, ir_seed)
            await capture_rgb_to_path(
                str(batch_dir),
                str(out_path),
                noise_profile=None if ARGS.disable_noise else current_sensor_noise_profile,
                noise_seed=noise_seed,
                ir_profile=ir_profile,
                rt_subframes=4,
            )

            world_points, image_points, visibility = project_inner_corners(pose)
            _, outer_quad_img, outer_quad_visibility = project_outer_quad(pose)
            board_bbox_xyxy, board_bbox_xyxy_clipped = clipped_bbox_from_points(outer_quad_img)
            records.append(
                {
                    "file_name": file_name,
                    "image_path": str(out_path),
                    "focus_distance": abs(current_cam_x),
                    "camera_index": local_index,
                    "orientation_index": ori_idx,
                    "orientation_type": ori_type,
                    "phase_index": phase_idx,
                    "position_anchor": position_anchor,
                    "target_board_area_ratio": target_board_area_ratio,
                    "target_cam_x": target_cam_x,
                    "board_area_ratio": board_area_ratio,
                    "sampling_limits": {"y_limit": y_limit, "z_limit": z_limit},
                    "board_pose": {
                        "translation_world": [0.0, y, z],
                        "rotation_euler_xyz_deg": [roll, pitch, yaw],
                    },
                    "camera_pose": {
                        "position_world": [current_cam_x, 0.0, 0.0],
                        "rotation_euler_xyz_deg": [0.0, 0.0, 0.0],
                    },
                    "camera_profile": dict(current_camera_profile),
                    "board_material_profile": dict(current_board_material_profile),
                    "sensor_noise_profile": None if ARGS.disable_noise else dict(current_sensor_noise_profile),
                    "ir_like_profile": ir_profile,
                    "board_rows": current_board_rows,
                    "board_cols": current_board_cols,
                    "inner_pattern_size": get_current_inner_pattern_size(),
                    "background": background_info,
                    "image_points": image_points.tolist(),
                    "world_points": world_points.tolist(),
                    "visibility": visibility.astype(np.uint8).tolist(),
                    "board_outer_quad": outer_quad_img.tolist(),
                    "board_outer_quad_visibility": outer_quad_visibility.astype(np.uint8).tolist(),
                    "board_bbox_xyxy": board_bbox_xyxy,
                    "board_bbox_xyxy_clipped": board_bbox_xyxy_clipped,
                    "visible_corner_count": int(np.sum(visibility)),
                    "fully_visible": bool(np.all(visibility)),
                }
            )

        write_ground_truth_snapshot(
            str(batch_dir),
            records,
            [record["file_name"] for record in records],
            [np.array(record["image_points"], dtype=np.float32) for record in records],
            [np.array(record["world_points"], dtype=np.float32) for record in records],
            [np.array(record["visibility"], dtype=np.uint8) for record in records],
            camera_info={
                "camera_matrix": current_camera_matrix.tolist(),
                "distortion_coefficients": current_distortion_coefficients.tolist(),
                "camera_profile": dict(current_camera_profile),
            },
        )
        success = len(records) == (end - start)
    except Exception as exc:
        error_message = str(exc)
        print("[Error] standalone_sensor_noise.py failed with an exception:")
        traceback.print_exc()
        raise
    finally:
        clear_pending_writer_outputs(str(batch_dir))
        if records:
            write_ground_truth_snapshot(
                str(batch_dir),
                records,
                [record["file_name"] for record in records],
                [np.array(record["image_points"], dtype=np.float32) for record in records],
                [np.array(record["world_points"], dtype=np.float32) for record in records],
                [np.array(record["visibility"], dtype=np.uint8) for record in records],
                camera_info={
                    "camera_matrix": current_camera_matrix.tolist(),
                    "distortion_coefficients": current_distortion_coefficients.tolist(),
                    "camera_profile": dict(current_camera_profile),
                },
            )
        write_batch_status(batch_dir, end - start, len(records), success, error_message)
        print(f"[Worker {args.batch_index:03d}] Finalized with {len(records)}/{end - start} samples")


worker_failed = False
try:
    simulation_app.run_coroutine(run_worker(ARGS))
except Exception:
    worker_failed = True
    print("[Error] Unhandled exception reached standalone entrypoint:")
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
    if worker_failed:
        sys.exit(1)
