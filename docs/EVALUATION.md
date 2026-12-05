# Session calibration evaluation

`evaluate.py` uses the released best detector checkpoint and independently calibrates each configured session. The default configuration evaluates the two bundled examples. It does not apply training/validation manifests or require annotations for real images.

## Configuration

Run from the repository root:

```bash
python evaluate.py --device cpu
python evaluate.py --only synthetic --device cpu
python evaluate.py --only real --device cpu
```

`--checkpoint`, `--out-dir`, `--config`, `--device`, `--cpu-threads` and `--only` are configurable. Paths inside the JSON config are relative to the working directory. Each entry in `sessions` has a unique output name and an arbitrary `input` directory.

- An annotated synthetic entry sets `ground_truth` to an annotation JSON path relative to `input`. That JSON supplies the image list, board specification, square size, corner labels and reference intrinsics. All views must share one session ID, board specification, image size and camera. Unannotated extra images in the directory are ignored.
- An unannotated real entry sets `rows`, `cols` and optionally `images` for an image subdirectory. All supported images directly inside that directory are processed. Board dimensions are inner-corner counts.
- `square_size` and `square_size_unit` control the object-point scale and reported translation units. Synthetic annotations use `info.square_size_m`. The bundled real board uses a unit square because no measured physical size was supplied. A uniform object-point scale does not change fitted intrinsics.
- `distortion_model` is `brown5` (free `k1,k2,p1,p2,k3`) or `none` (all five fixed to zero). The same explicitly configured model is used for both sessions. The code does not choose a distortion model from ground-truth coefficients.
- `min_views` defaults to 3. More diverse accepted board poses are preferable; the threshold only defines when the code attempts a fit.

## Measurement flow

1. Each image goes through the unmodified detector at the checkpoint's configured resolution. Inputs are grayscale pixels, the known inner-corner specification and image size. Ground-truth corners, poses and intrinsics are not model inputs.
2. A view is eligible only when the model's grid-fit and calibration-valid flags pass, every predicted corner is finite, and the full predicted grid is inside the image. Rejections and their reasons remain in the output; no GT-error threshold selects images.
3. A planar row-major object grid is paired directly with the model's ordered corners. OpenCV `calibrateCamera` estimates intrinsics, distortion and per-view poses without a GT initialization. Each session has its own independent camera fit.
4. Fitted poses are projected back onto their calibration images with `projectPoints`. Every image receives an overlay, even when rejected. Failed or insufficient-view fits produce a status and null estimates, rather than fallback intrinsics. The command writes the other session's outputs and returns a nonzero status if either fit fails.

## Metrics

**Synthetic corner error:** Euclidean distance in original-image pixels between each predicted corner and the reference corner. Scoring chooses the best of four row/column reversals, matching the original orientation-invariant convention. No integer shift, geometric correction or nearest-neighbor reassignment is applied. This scoring permutation never changes the coordinates sent to calibration. Only visible GT corners inside the image are scored. Means, pointwise RMS, median, 95th percentile and maximum are reported over all scored predictions and separately over the views used for calibration.

**Reprojection error:** Euclidean distance between a fitted projection and the predicted image corner that entered calibration. Global RMS is `sqrt(sum(||projected - predicted||²) / number_of_corners)`. OpenCV's returned RMS, recomputed pooled statistics and per-view statistics are saved. Small floating-point differences between OpenCV's returned RMS and the recomputed value can arise from projection precision. These are in-sample fit residuals, not independent geometric accuracy measurements.

**Intrinsics:** The fitted 3×3 camera matrix and five distortion coefficients are saved, along with each accepted view's Rodrigues rotation and translation vectors. For synthetic data only, `fx`, `fy`, `cx`, `cy` have signed and absolute pixel errors; `fx` and `fy` additionally have absolute relative errors and percentages. No reference-dependent errors are reported for real images.

## Files

Each session produces:

- `summary.json`: image counts, fit status, fitted intrinsics, reprojection statistics and synthetic GT metrics.
- `calibration.json`: full calibration, per-view poses/projections/errors, scale units and synthetic reference-intrinsic comparison.
- `predictions.json`: all predicted coordinates, point-quality values, validity flags, rejection reasons, plus synthetic GT scoring correspondences and per-point errors.
- `per_view.csv`: one row per image with calibration membership, corner mean error when available, reprojection RMS when fitted, and rejection reasons.
- `overlays/<full_image_filename>.overlay.png`: prediction grid in green, synthetic reference corners in blue and fitted reprojections as magenta crosses. Rejected images are explicitly labeled.

The root output `summary.json` records the checkpoint SHA256, epoch, decoder configuration, device and both session summaries. The output directory is excluded from Git by default; copy chosen results deliberately when publishing experiments.
