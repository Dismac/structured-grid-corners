# Structured Grid Corners

A checkerboard corner detector for camera calibration. The model uses grid topology and local image evidence to recover indexed corners and refine their positions to subpixel accuracy.

This repository includes the v0.6 model, pretrained weights, calibration examples, training code, and Isaac Sim scripts for generating synthetic checkerboard images with noise and defocus.

## Installation

Python 3.10 or newer is required. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[datagen,verification]'
```

The original training run used Python 3.11, PyTorch 2.11.0+cu128 and CUDA 12.8. For GPU training or inference, install a compatible CUDA build of PyTorch. Isaac Sim is only needed for [synthetic data generation](datagen/README.md) and runs in a separate environment.

## Quick start

The repository contains two calibration sessions. You can run corner detection and camera calibration on both using the pretrained model, without training or installing Isaac Sim.

```bash
python evaluate.py --config configs/evaluate.json \
  --checkpoint checkpoints/best.pt --out-dir outputs/evaluation --device cpu
```

Results from the verified CPU run:

| Session | Inner corners (rows × cols) | Accepted views | Mean corner error | Reprojection RMS |
| --- | --- | ---: | ---: | ---: |
| Synthetic | 6 × 10 | 30/30 | 0.1358 px | 0.0560 px |
| Real | 8 × 11 | 24/24 | — | 0.2362 px |

The synthetic session includes reference corner coordinates and camera intrinsics. No ground truth is available for the real session. Results may vary slightly across environments.

The evaluation writes separate results for the two sessions:

```text
outputs/evaluation/
├── summary.json
├── synthetic/
│   ├── summary.json
│   ├── calibration.json
│   ├── predictions.json
│   ├── per_view.csv
│   └── overlays/
└── real/
    └── ...
```

`calibration.json` contains the estimated intrinsics, distortion and per-view poses. `predictions.json` stores corner coordinates, `per_view.csv` records per-image errors and acceptance status, and `overlays/` contains visualizations for all input images, including rejected views.

## Inference on your own images

Put images of the same checkerboard in a folder and specify the number of **inner corners**, not squares:

```bash
python predict.py --checkpoint checkpoints/best.pt \
  --input path/to/image_folder --rows 8 --cols 11 \
  --out-dir outputs/predictions --device cpu
```

The detector processes each image independently in filename order. PNG, JPEG, BMP and TIFF images directly inside the input folder are supported. Coordinates are reported in the original image at subpixel precision.

The output contains a combined `predictions.json` and a directory for each image (named with its full filename). Use the `calibration_valid` field to identify grids accepted for calibration. Set `--device cuda` to run on a GPU.

## Camera calibration

To calibrate only one of the included sessions:

```bash
python evaluate.py --only synthetic --device cpu
python evaluate.py --only real --device cpu
```

For your own calibration session, copy [configs/evaluate.json](configs/evaluate.json) and change the image paths, session name, board dimensions and square size. Paths are relative to the working directory.

```bash
python evaluate.py --config path/to/evaluate.json \
  --checkpoint checkpoints/best.pt --out-dir outputs/custom_evaluation --device cpu
```

Calibration uses OpenCV with the five-coefficient Brown distortion model. Only accepted grids with finite, in-image coordinates enter the fit, and at least three accepted views are required. Reference corners, intrinsics and poses are used for scoring only, not for detection or calibration. In the synthetic example, only the 30 annotated images are evaluated.

In the overlays, green indicates predicted corners, blue reference corners (synthetic only), and magenta fitted reprojections. Images are marked `USED` or `REJECTED`. Row/column flips are aligned for reference scoring only.

Reprojection RMS measures the residual of the fitted camera model; it is not ground-truth localization error. Synthetic corner errors are reported for all scored views and for accepted views separately. Intrinsic errors include absolute errors for `fx`, `fy`, `cx`, `cy` and relative errors for `fx`, `fy`.

The synthetic square size is read from the annotations. The real example uses a unit square size by default; specify the measured size and unit if metric translation estimates are needed. Set `distortion_model` to `none` to disable distortion estimation. Failed or insufficient fits are reported without estimated intrinsics, and the command exits nonzero after writing the session results.

See [docs/EVALUATION.md](docs/EVALUATION.md) for the configuration and metric definitions.

## Training

Training datasets can be stored anywhere on disk. The loader recursively discovers `ground_truth.json` files under the supplied directories. A typical dataset looks like this:

```text
my_dataset/
├── ground_truth.json
└── images/
    ├── frame_001.png
    └── frame_002.png
```

Relative image paths can also be specified in the annotations. See [data/README.md](data/README.md) for the annotation format.

```bash
python train.py --config configs/train.json --data-roots path/to/training_data
```

To train on multiple collections or resume a run:

```bash
python train.py --config configs/train.json \
  --data-roots path/to/collection_a path/to/collection_b

python train.py --config configs/train.json --data-roots path/to/training_data \
  --resume outputs/train/last.pt
```

The default configuration uses the supplied initialization checkpoint, 20 epochs and a batch size of 16. A session-based training/validation split is saved to `outputs/train/split_manifest.json`.

For the fixed split and configuration used in the original experiment, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). Training records are available in [results/](results/).

## Synthetic data generation

The `datagen/` directory contains Isaac Sim collectors for standard, sensor-noise and defocus images, along with four background textures. To preview the collection plan or render a single trial session:

```bash
export ISAAC_SIM_PYTHON_SH=/path/to/isaac-sim/python.sh
python datagen/run_noise_defocus.py --dry-run
bash datagen/run_noise_defocus_50sessions.sh --max-sessions 1 --out-root outputs/pilot
```

See [datagen/README.md](datagen/README.md) for the full collection procedure.

## Repository layout

```text
├── gridcorner/                # Model, losses and data loader
├── configs/                   # Training and evaluation configs
├── checkpoints/               # Model weights
├── datagen/                   # Isaac Sim data generation
├── example_synthetic_session/  # Annotated calibration images
├── example_real_session/       # Real calibration images
├── data/                      # Training data and format documentation
├── scripts/                   # Training launcher
├── tests/                     # Model and geometry tests
├── tools/                     # Verification and audit scripts
├── results/                   # Training records and verification reports
├── docs/                      # Evaluation and reproducibility notes
├── train.py
├── predict.py
└── evaluate.py
```

## Tests

```bash
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s datagen -p 'test_*.py' -v
python -B tools/verify_release.py
python -B tools/audit_release.py
```

CI runs these CPU checks. Full GPU training and Isaac Sim rendering were not rerun for this release.

## License

The code and model checkpoints are released under the [MIT License](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) for background texture licenses and notices.

Author information is withheld for anonymous review.
