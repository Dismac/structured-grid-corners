from __future__ import annotations

import hashlib
import json
import os
import random
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import pad_image_list
from .image_io import read_image


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_image(root: Path, annotation: Path, record: dict) -> Path:
    recorded_name = Path(record["file_name"])
    file_name = recorded_name.name
    candidates = [root / "images" / file_name, root / recorded_name,
                  annotation.parent / "images" / file_name, annotation.parent / recorded_name]
    for key in ("merged_image_path", "image_path", "batch_image_path"):
        if record.get(key):
            recorded = Path(record[key]).expanduser()
            if not recorded.is_absolute():
                candidates.extend((root / recorded, annotation.parent / recorded))
            candidates.append(recorded)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve {file_name} relative to {root} or {annotation}")


def _sources(root):
    """Find annotation datasets, preferring merged annotations over their batches."""
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")
    sources = []
    for directory, children, files in os.walk(root):
        children[:] = sorted(name for name in children if not name.startswith('.'))
        if 'ground_truth.json' in files:
            sources.append(Path(directory) / 'ground_truth.json')
            children.clear()
    if not sources:
        raise FileNotFoundError(f"No ground_truth.json found in or below {root}")
    return sources


def _geometry_signature(record):
    # Image names/session IDs are insufficient: the defocus folder can contain
    # a replacement generation. Only shared actual geometry joins sessions.
    pixels = np.asarray(record["image_points"], dtype=np.float64).round(6).tolist()
    world = np.asarray(record.get("world_points", []), dtype=np.float64).round(8).tolist()
    profile = record.get("camera_profile", {})
    geometry = [record["inner_rows"], record["inner_cols"], pixels, world, profile,
                record.get("camera_pose"), record.get("board_pose")]
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _annotation_content(value):
    """Keep annotation semantics while excluding local filesystem locations."""
    if isinstance(value, dict):
        return {key: _annotation_content(item) for key, item in value.items()
                if 'path' not in key.lower() and not key.lower().endswith(('_dir', '_root'))
                and key.lower() not in {'directory', 'folder'}}
    if isinstance(value, list):
        return [_annotation_content(item) for item in value]
    if isinstance(value, str) and (Path(value).is_absolute() or ':\\' in value):
        return value.replace('\\', '/').rsplit('/', 1)[-1]
    return value


def _assign_split_groups(records):
    parent = {record["session_key"]: record["session_key"] for record in records}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    signatures = {}
    for record in records:
        key = record["session_key"]
        signature = _geometry_signature(record)
        record["geometry_key"] = signature
        if signature in signatures:
            first, second = find(key), find(signatures[signature])
            if first != second:
                parent[max(first, second)] = min(first, second)
        else:
            signatures[signature] = key
    for record in records:
        record["split_group_key"] = find(record["session_key"])


def load_records(roots: list[str]) -> list[dict]:
    records = []
    sources = []
    for root_name in roots:
        sources.extend(_sources(Path(root_name).expanduser().resolve()))
    if len(set(sources)) != len(sources):
        raise ValueError("Overlapping data roots include the same annotation more than once")
    for annotation in sources:
        root = annotation.parent
        data = _read_json(annotation)
        info = data.get("info", {})
        square_size = float(info.get("square_size_m", 0.1))
        current = []
        for source in data.get("records", []):
            cols, rows = map(int, source["inner_pattern_size"])
            if min(rows, cols) < 2:
                raise ValueError(f"Invalid inner_pattern_size in {source.get('file_name')}")
            points = np.asarray(source["image_points"], dtype=np.float64)
            if points.shape != (rows * cols, 2):
                raise ValueError(f"Corner count mismatch in {source.get('file_name')}")
            if not np.isfinite(points).all():
                raise ValueError(f"Non-finite corner coordinates in {source.get('file_name')}")
            record = dict(source)
            record["resolved_image_path"] = str(resolve_image(root, annotation, source))
            record["dataset_root"] = str(root)
            record["source_annotation"] = str(annotation)
            record["square_size_m"] = square_size
            record["inner_rows"], record["inner_cols"] = rows, cols
            record["category"] = source.get("category", info.get("category", "dataset"))
            record["collection_id"] = info.get("collection_id")
            if "board_rows" in record and "board_cols" in record:
                if (int(record["board_rows"]) - 1, int(record["board_cols"]) - 1) != (rows, cols):
                    raise ValueError(f"Square/inner-corner specification mismatch: {record['file_name']}")
            record["session_id"] = str(source.get("session_id", info.get("session_id", "default")))
            current.append(record)
        # The fingerprint excludes image paths and directory names. Explicit IDs
        # are useful when annotations are maintained in multiple batch files.
        identity = info.get("dataset_id")
        if identity is None:
            identity = sorted(hashlib.sha256(json.dumps(
                [_annotation_content(source), record['session_id'], square_size],
                sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                for source, record in zip(data.get('records', []), current))
        root_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        for record in current:
            record["dataset_id"] = root_id
            record["session_key"] = f"{root_id}::{record['session_id']}"
            record["record_key"] = f"{record['session_key']}::{record['file_name']}"
        records.extend(current)
    keys = [record["record_key"] for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate records: do not provide both a dataset root and its batch annotation")
    if not records:
        raise ValueError("The dataset contains no records")
    _assign_split_groups(records)
    return records


def split_records(records, val_ratio=0.2, seed=0, allow_single_session=False):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    groups = defaultdict(list)
    for record in records:
        groups[record.get("split_group_key", record["session_key"])].append(record)
    generator = random.Random(seed)
    if len(groups) == 1:
        if not allow_single_session:
            raise ValueError(
                "Only one session is available. Use separate training/validation sessions for real evaluation; "
                "pass --allow-single-session-split explicitly for a debugging-only image split."
            )
        if len(records) < 2:
            raise ValueError("At least two images are required to split a single session")
        warnings.warn("DEBUG split: training and validation share one session; this is not independent validation.")
        shuffled = list(records)
        generator.shuffle(shuffled)
        val_count = min(len(records) - 1, max(1, round(len(records) * val_ratio)))
        return shuffled[val_count:], shuffled[:val_count], "debug_single_session_image_split"
    if any(record.get("collection_id") for record in records):
        # Balance category combinations (paired full/noise vs independent
        # defocus) while retaining every category/specification in training.
        strata = defaultdict(list)
        remaining = defaultdict(int)
        coverage = {}
        for key, current in sorted(groups.items()):
            categories = tuple(sorted({record["category"] for record in current}))
            strata[categories].append(key)
            requirements = {(record["category"], record["inner_rows"], record["inner_cols"]) for record in current}
            coverage[key] = requirements
            for requirement in requirements:
                remaining[requirement] += 1
        val_groups = set()
        for categories, keys in sorted(strata.items()):
            generator.shuffle(keys)
            target = min(len(keys) - 1, max(1, round(len(keys) * val_ratio))) if len(keys) > 1 else 0
            selected = 0
            for key in keys:
                if selected == target:
                    break
                if any(remaining[requirement] <= 1 for requirement in coverage[key]):
                    continue
                val_groups.add(key)
                selected += 1
                for requirement in coverage[key]:
                    remaining[requirement] -= 1
        if not val_groups:
            raise ValueError("Cannot create independent validation while retaining all training specifications")
        train = [record for record in records if record.get("split_group_key", record["session_key"]) not in val_groups]
        val = [record for record in records if record.get("split_group_key", record["session_key"]) in val_groups]
        return train, val, "geometry_linked_session_category_split"
    sessions = sorted(groups)
    generator.shuffle(sessions)
    val_count = min(len(sessions) - 1, max(1, round(len(sessions) * val_ratio)))
    val_sessions = set(sessions[:val_count])
    train = [record for record in records if record.get("split_group_key", record["session_key"]) not in val_sessions]
    val = [record for record in records if record.get("split_group_key", record["session_key"]) in val_sessions]
    return train, val, "session_split"


def records_from_manifest(records, manifest):
    for record in records:
        metadata = manifest.get("datasets", {}).get(record.get("dataset_id"), {})
        for field in ("category", "collection_id"):
            if field in metadata:
                record[field] = metadata[field]
    by_key = {record["record_key"]: record for record in records}
    train_keys, val_keys = manifest["train"], manifest["val"]
    if len(set(train_keys + val_keys)) != len(train_keys) + len(val_keys):
        raise ValueError("Duplicate or overlapping train/val manifest keys")
    if set(train_keys + val_keys) != set(by_key):
        raise ValueError("Manifest must cover exactly the supplied annotations. Use --split all for a new evaluation dataset, or generate a split for your training data.")
    train, val = [by_key[key] for key in train_keys], [by_key[key] for key in val_keys]
    train_groups = {record.get("split_group_key", record["session_key"]) for record in train}
    val_groups = {record.get("split_group_key", record["session_key"]) for record in val}
    if manifest.get("mode") != "debug_single_session_image_split" and train_groups & val_groups:
        raise ValueError("Manifest leaks sessions or paired geometry across train/val")
    if not train or not val:
        raise ValueError("Manifest train/val must both contain records")
    return train, val


class ChessboardDataset(Dataset):
    def __init__(self, records, augment=False, reflection_probability=0.25, edge_dropout_probability=0.0,degradation_probability=0.0):
        self.records = list(records)
        self.augment = augment
        self.reflection_probability = reflection_probability
        self.edge_dropout_probability = edge_dropout_probability
        self.degradation_probability=degradation_probability

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image, _ = read_image(record["resolved_image_path"])
        height, width = image.shape
        rows, cols = record["inner_rows"], record["inner_cols"]
        points = np.asarray(record["image_points"], dtype=np.float32).reshape(rows, cols, 2)
        permutation = np.arange(rows * cols).reshape(rows, cols)
        if points[-1, :, 1].mean() < points[0, :, 1].mean():
            points, permutation = points[::-1].copy(), permutation[::-1].copy()
        if points[:, -1, 0].mean() < points[:, 0, 0].mean():
            points, permutation = points[:, ::-1].copy(), permutation[:, ::-1].copy()
        points = points.reshape(-1, 2).copy()
        quad = points[[0, cols - 1, (rows - 1) * cols, rows * cols - 1]]
        outer = np.asarray(record.get("board_outer_quad", quad), dtype=np.float32)
        box = np.concatenate((outer.min(0), outer.max(0)))
        box[:2] = np.maximum(box[:2], 0)
        box[2:] = np.minimum(box[2:], [width - 1, height - 1])
        visibility = np.asarray(record.get("visibility", [1] * len(points)), dtype=bool)[permutation.flatten()]
        photometric_support = visibility.copy()
        if self.augment:
            image = np.clip(image * random.uniform(0.7, 1.25) + random.uniform(-0.08, 0.08), 0, 1)
            if self.degradation_probability>0 and random.random()<self.degradation_probability:
                import cv2
                # IR-like low contrast, blur and polarity changes preserve
                # pixel coordinates and all geometry/visibility arrays.
                contrast=random.uniform(.15,.75)
                mean=float(image.mean())
                image=np.clip((image-mean)*contrast+mean,0,1)**random.uniform(.65,1.6)
                if random.random()<.75:
                    cells=points.reshape(rows,cols,2)
                    spacing=np.median(np.linalg.norm(cells[:,1:]-cells[:,:-1],axis=-1))
                    sigma=float(np.clip(spacing*random.uniform(.025,.10),.5,4.))
                    image=cv2.GaussianBlur(image,(0,0),sigma)
                if random.random()<.3:image=1-image
            if random.random() < 0.3:
                image = np.clip(image + np.random.normal(0, random.uniform(0.002, 0.02), image.shape), 0, 1)
            if random.random() < self.reflection_probability:
                center = random.choice(points)
                yy, xx = np.ogrid[:height, :width]
                radius_x = max(8, (box[2] - box[0]) * random.uniform(0.06, 0.25))
                radius_y = max(8, (box[3] - box[1]) * random.uniform(0.06, 0.25))
                glow = np.exp(-2 * (((xx - center[0]) / radius_x) ** 2 + ((yy - center[1]) / radius_y) ** 2))
                image = np.clip(image + glow * random.uniform(0.7, 1.5), 0, 1)
                # A conservative label for information destroyed by this known
                # augmentation; not a general real-image visibility estimator.
                for point_index, (px, py) in enumerate(points):
                    ix, iy = int(round(float(px))), int(round(float(py)))
                    if 0 <= ix < width and 0 <= iy < height:
                        patch = image[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4]
                        if glow[iy, ix] > .5 and float(patch.min()) >= .98:
                            photometric_support[point_index] = False
        if self.augment and random.random()<self.edge_dropout_probability:
            # Remove appearance on an entire outer row/column while retaining
            # its geometric GT. The complete board-mask target is unchanged.
            import cv2
            from .board_grid import fit_projective,grid_coordinates,project
            h=fit_projective(grid_coordinates(rows,cols),points)
            if h is not None:
                edge=random.randrange(4)
                if edge<2:
                    center=0. if edge==0 else 1.
                    lo,hi=center-.55/(rows-1),center+.55/(rows-1)
                    unit=np.array([[-1/(cols-1),lo],[1+1/(cols-1),lo],
                                   [1+1/(cols-1),hi],[-1/(cols-1),hi]])
                else:
                    center=0. if edge==2 else 1.
                    lo,hi=center-.55/(cols-1),center+.55/(cols-1)
                    unit=np.array([[lo,-1/(rows-1)],[hi,-1/(rows-1)],
                                   [hi,1+1/(rows-1)],[lo,1+1/(rows-1)]])
                polygon=project(h,unit)
                if np.isfinite(polygon).all():
                    removed=np.zeros((height,width),np.float32)
                    cv2.fillConvexPoly(removed,np.clip(np.rint(polygon),-100000,100000).astype(np.int32),1.)
                    feather=cv2.GaussianBlur(removed,(9,9),2)
                    level=float(image[removed>.5].mean()) if (removed>.5).any() else .5
                    image=image*(1-feather)+level*feather
                    for point_index,(px,py) in enumerate(points):
                        ix,iy=int(round(float(px))),int(round(float(py)))
                        if 0<=ix<width and 0<=iy<height and feather[iy,ix]>.95:
                            photometric_support[point_index]=False
        inside = (points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None],
            "points": torch.from_numpy(points),
            "point_mask": torch.ones(len(points), dtype=torch.bool),
            "visibility": torch.from_numpy(visibility & inside),
            "photometric_support": torch.from_numpy(photometric_support & inside),
            "spec": torch.tensor([rows, cols], dtype=torch.long),
            "box": torch.from_numpy(box),
            "quad": torch.from_numpy(quad.copy()),
            "image_size": torch.tensor([height, width]),
            "metadata": record,
            "canonical_permutation": permutation.flatten().tolist(),
        }


def collate_samples(samples):
    max_points = max(len(sample["points"]) for sample in samples)
    points = torch.zeros(len(samples), max_points, 2)
    mask = torch.zeros(len(samples), max_points, dtype=torch.bool)
    visibility = mask.clone()
    photometric_support = mask.clone()
    for sample_index, sample in enumerate(samples):
        count = len(sample["points"])
        points[sample_index, :count] = sample["points"]
        mask[sample_index, :count] = sample["point_mask"]
        visibility[sample_index, :count] = sample["visibility"]
        photometric_support[sample_index, :count] = sample.get("photometric_support", sample["visibility"])
    return {
        "images": pad_image_list([sample["image"] for sample in samples]),
        "image_sizes": torch.stack([sample["image_size"] for sample in samples]),
        "specs": torch.stack([sample["spec"] for sample in samples]),
        "points": points,
        "point_mask": mask,
        "visibility": visibility,
        "photometric_support": photometric_support,
        "boxes": torch.stack([sample["box"] for sample in samples]),
        "quads": torch.stack([sample["quad"] for sample in samples]),
        "metadata": [sample["metadata"] for sample in samples],
        "canonical_permutations": [sample["canonical_permutation"] for sample in samples],
    }


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
