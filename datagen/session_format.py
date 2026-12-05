from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def _infer_session_id(record: dict, base_out_dir: Path) -> str:
    if record.get("session_id"):
        return str(record["session_id"])

    batch_image_path = record.get("batch_image_path")
    if batch_image_path:
        path = Path(batch_image_path)
        for part in path.parts:
            if part.startswith("batch_"):
                return f"{base_out_dir.name}_{part}"

    image_path = record.get("image_path")
    if image_path:
        path = Path(image_path)
        for part in path.parts:
            if part.startswith("batch_"):
                return f"{base_out_dir.name}_{part}"

    if base_out_dir.name.startswith("batch_"):
        scenario_name = base_out_dir.parent.parent.name if base_out_dir.parent.parent.name else "dataset"
        return f"{scenario_name}_{base_out_dir.name}"

    return f"{base_out_dir.name}_session_000"


def annotate_session_fields(records: list[dict], base_out_dir: Path) -> list[dict]:
    annotated_records = [dict(record) for record in records]
    grouped_indices: dict[str, list[int]] = defaultdict(list)

    for idx, record in enumerate(annotated_records):
        session_id = _infer_session_id(record, base_out_dir)
        record["session_id"] = session_id
        grouped_indices[session_id].append(idx)

    for session_id, indices in grouped_indices.items():
        ordered = sorted(indices, key=lambda idx: annotated_records[idx]["file_name"])
        for view_index, idx in enumerate(ordered):
            annotated_records[idx]["session_view_index"] = view_index

    return annotated_records


def build_sessions(records: list[dict], image_size: list[int], square_size_m: float) -> list[dict]:
    grouped_records: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped_records[record["session_id"]].append(record)

    sessions: list[dict] = []
    for session_id, session_records in sorted(grouped_records.items()):
        session_records = sorted(session_records, key=lambda record: record["session_view_index"])
        first = session_records[0]
        sessions.append(
            {
                "session_id": session_id,
                "num_views": len(session_records),
                "image_size": image_size,
                "board_rows": first.get("board_rows"),
                "board_cols": first.get("board_cols"),
                "inner_pattern_size": first.get("inner_pattern_size"),
                "square_size_m": square_size_m,
                "camera_profile": first.get("camera_profile"),
                "board_material_profile": first.get("board_material_profile"),
                "sensor_noise_profile": first.get("sensor_noise_profile"),
                "camera_matrix": first.get("camera_matrix"),
                "distortion_coefficients": first.get("distortion_coefficients"),
                "views": [
                    {
                        "file_name": record.get("file_name"),
                        "image_path": record.get("image_path"),
                        "batch_image_path": record.get("batch_image_path"),
                        "merged_image_path": record.get("merged_image_path"),
                        "session_view_index": record.get("session_view_index"),
                        "phase_index": record.get("phase_index"),
                        "camera_pose": record.get("camera_pose"),
                        "board_pose": record.get("board_pose"),
                        "image_points": record.get("image_points"),
                        "world_points": record.get("world_points"),
                        "visibility": record.get("visibility"),
                        "board_outer_quad": record.get("board_outer_quad"),
                        "board_outer_quad_visibility": record.get("board_outer_quad_visibility"),
                        "board_bbox_xyxy": record.get("board_bbox_xyxy"),
                        "board_bbox_xyxy_clipped": record.get("board_bbox_xyxy_clipped"),
                        "visible_corner_count": record.get("visible_corner_count"),
                        "fully_visible": record.get("fully_visible"),
                        "has_board": record.get("has_board", 1),
                    }
                    for record in session_records
                ],
            }
        )
    return sessions


def prepare_session_payload(base_out_dir: Path, records: list[dict], image_size: list[int], square_size_m: float) -> tuple[list[dict], list[dict]]:
    annotated_records = annotate_session_fields(records, base_out_dir)
    sessions = build_sessions(annotated_records, image_size=image_size, square_size_m=square_size_m)
    return annotated_records, sessions


def write_sessions_json(base_out_dir: Path, sessions: list[dict]) -> None:
    with (base_out_dir / "sessions.json").open("w", encoding="utf-8") as f:
        json.dump({"sessions": sessions}, f, ensure_ascii=True, indent=2)
