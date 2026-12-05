# Annotated datasets

Dataset paths and directory names are user-defined. Training and annotation validation accept one or more `--data-roots`; each may be an annotation JSON file, a single annotated directory, or a parent of any number of nested datasets. There are no reserved category names or required child-dataset names.

## Discovery and image paths

The loader recursively discovers `ground_truth.json`. When one is found, its directory is treated as a dataset and further traversal below it stops. This gives merged annotations precedence over duplicate per-batch annotations. Without a merged file, nested per-batch annotations are discovered automatically. Avoid supplying overlapping roots.

Images can be stored in `images/`, directly beside the annotation, or at a relative `image_path` recorded in each annotation entry. Relative paths are resolved from the annotation directory. An existing recorded absolute image path is supported for compatibility, but relative paths make datasets portable.

## Annotation format

A minimal example is shown below. `image_points` must contain exactly `rows * columns` ordered pixel coordinates; the example specifies 2 rows and 3 columns of inner corners.

```json
{
  "info": {"square_size_m": 0.1},
  "records": [
    {
      "file_name": "frame_001.png",
      "image_path": "images/frame_001.png",
      "session_id": "camera_session_01",
      "inner_pattern_size": [3, 2],
      "image_points": [[10, 10], [20, 10], [30, 10], [10, 20], [20, 20], [30, 20]]
    }
  ]
}
```

- `inner_pattern_size` is `[columns, rows]`; inference CLI arguments are `--rows` and `--cols`.
- `session_id` groups images from one calibration session. Supply distinct independent sessions for normal training/validation splitting. If no session ID is provided, a dataset is conservatively treated as one session.
- Existing visibility, world-point, camera and board geometry fields are preserved. Session calibration needs enough usable views plus the geometry/camera metadata expected by the original calibration code.
- Optional `info.category` labels category-specific statistics. Optional `info.collection_id` enables the existing category-aware split logic. These labels come from metadata, not folder names.
- Optional `info.dataset_id` supplies a stable collection identifier. Give distinct identifiers to different collections with otherwise identical annotation content; use a consistent identifier across annotation files belonging to the same dataset.

## Validation and fixed splits

```bash
# Check annotations and image paths, with no assumption about dataset size:
python tools/verify_data_split.py --data-roots path/to/my_data
# Also validate a previously saved train/validation split:
python tools/verify_data_split.py --data-roots path/to/my_data \
  --manifest path/to/split_manifest.json
```

Dataset directory names and parent paths are not used in record IDs. Without an explicit dataset ID, identifiers are derived from annotation content with filesystem locations excluded. Moving or renaming dataset directories, and updating recorded path fields, preserves split membership. Changing annotation semantics, adding/removing samples or changing image/session identifiers can change the content fingerprint and requires a matching split.

Training with `configs/train.json` creates a split for the supplied data. `configs/reproduce.json` uses the separately supplied historical split. That fixed split still requires its original samples and labels, but allows their dataset directories to be renamed or moved. New datasets do not need to match historical image counts.

For calibration evaluation on annotated synthetic or unannotated real image sessions, see `docs/EVALUATION.md`. The evaluation entry point uses a session config rather than `--data-roots` or a training split.
