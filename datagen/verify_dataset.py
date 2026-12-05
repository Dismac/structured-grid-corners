"""Verify complete sessions and merged images after a collection process exits."""

import json
from pathlib import Path


def verify_dataset(output, expected_sessions, samples_per_session):
    output = Path(output)
    for name in ("ground_truth.json", "ground_truth.npz", "sessions.json", "run_config.json"):
        if not (output / name).is_file():
            raise RuntimeError(f"Missing output: {output / name}")
    data = json.loads((output / "ground_truth.json").read_text())
    records = data["records"]
    expected_images = expected_sessions * samples_per_session
    names = {record["file_name"] for record in records}
    if len(records) != expected_images or len(names) != expected_images:
        raise RuntimeError(f"Expected {expected_images} unique records, got {len(records)} records / {len(names)} names")
    if len(list((output / "images").glob("*.png"))) != expected_images:
        raise RuntimeError(f"Merged image count mismatch: {output / 'images'}")
    for record in records:
        if not Path(record["image_path"]).is_file():
            raise RuntimeError(f"Missing image: {record['image_path']}")
    sessions = json.loads((output / "sessions.json").read_text())["sessions"]
    if len(sessions) != expected_sessions:
        raise RuntimeError(f"Expected {expected_sessions} sessions, got {len(sessions)}")
    for session in sessions:
        if session["num_views"] != samples_per_session or len(session["views"]) != samples_per_session:
            raise RuntimeError(f"Incomplete session: {session['session_id']}")
    for index in range(expected_sessions):
        status = json.loads((output / "batches" / f"batch_{index:03d}" / "batch_status.json").read_text())
        if not status.get("success") or status.get("actual_count") != samples_per_session or status.get("expected_count") != samples_per_session:
            raise RuntimeError(f"Incomplete batch {index:03d}: {status}")
    return {"sessions": len(sessions), "images": len(records)}
