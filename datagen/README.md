# Isaac Sim data collection

Run commands from the repository root. The collectors use the original scene, geometry sampling and image-generation code. The four original background textures are provided in `textures/`, with their embedded attribution metadata preserved.

## Environment

The source installation reports Isaac Sim `5.1.0-rc.19`. Isaac Sim, Omniverse and USD are supplied by your own Isaac Sim installation; they are not installed by this repository's Python package.

```bash
export ISAAC_SIM_PYTHON_SH=/path/to/isaac-sim/python.sh
```

Actual rendering needs the Isaac Sim environment and a suitable NVIDIA GPU. Follow your installation's requirements for launching outside an active Conda environment.

## Noise and defocus

```bash
# Inspect the plan without starting Isaac Sim or writing output.
python datagen/run_noise_defocus.py --dry-run

# Trial: one session per scenario, 30 views per session.
bash datagen/run_noise_defocus_50sessions.sh --max-sessions 1 --out-root outputs/pilot

# Full collection: 50 sessions per scenario, 3,000 images in total.
bash datagen/run_noise_defocus_50sessions.sh \
  --max-sessions 50 --seed 1110 --out-root outputs/noise_defocus_new
```

The output directory must be absent or empty. Noise and defocus share camera, board and pose plans; they are not guaranteed to be pixel-paired. Defaults are sensor noise `super`, defocus `enhanced`, 30 views per session and 1280×1024 images. Parameters remain in `noise_config.py`, `extreme_defocus_config.py` and the collector scripts.

## Standalone collectors

```bash
"$ISAAC_SIM_PYTHON_SH" datagen/standalone_full.py \
  --headless --max-sessions 50 --out-dir outputs/standard_new
"$ISAAC_SIM_PYTHON_SH" datagen/standalone_sensor_noise.py \
  --headless --max-sessions 50 --noise-strength super --out-dir outputs/noise_new
"$ISAAC_SIM_PYTHON_SH" datagen/standalone_defocus_blur.py \
  --headless --max-sessions 50 --out-dir outputs/defocus_new
```

Each collected dataset contains `ground_truth.json`, `ground_truth.npz`, `sessions.json`, `images/`, `batches/` and `run_config.json`. The combined runner also records commands and completion status in `run_manifest.json` and stores `_shared_batch_plans/` and logs. `images/` and `batches/` contain duplicate image copies, so disk use exceeds the merged image count.

Collecting a new dataset does not reproduce the exact historical training images. In particular, the separate 4,500-image training collection came from a historical collector outside the provided `datagen` directory. No replacement collector is claimed for that dataset.
