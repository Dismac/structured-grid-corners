# Reproducibility

## Preserved implementation

The network, decoder, losses and optimization procedure are preserved from v0.6. The data loader now discovers arbitrary nested datasets and derives location-independent record IDs. Training configuration defaults and the folder inference/evaluation interfaces were updated for use with external datasets.

Both training configurations retain the recorded model/training hyperparameters: batch size 16, a 1280-pixel maximum backbone side and 20 epochs. `configs/train.json` creates a new session split for user data; `configs/reproduce.json` applies the original 6,000/1,500 sample membership. Relative paths resolve from the repository root. `scripts/train.sh` switches to that directory before launching training.

The release includes:

| Artifact | Location |
| --- | --- |
| Selected trained checkpoint | `checkpoints/best.pt` |
| Neutral initialization checkpoint | `checkpoints/initialization.pt` |
| General training configuration | `configs/train.json` |
| Historical reproduction configuration | `configs/reproduce.json` |
| Fixed sample/session split | `configs/split_combined_7500.json` |
| Recorded training/model configurations | `results/training/train_config.json`, `model_config.json` |
| Original training history and environment | `results/training/history.json`, `environment.json` |
| Tensor, asset and file provenance checks | `results/verification/` |

The selected checkpoint is from epoch 1; the history contains all 20 epochs. The release does not substitute the final epoch for the selected model. Existing statistics are original records with path strings anonymized, not newly measured accuracy results. The last-epoch checkpoint and developer smoke runs are not included.

## Reproduce the recorded split

Place the original annotated collections below any parent directory, with arbitrary child names, or supply them as multiple `--data-roots`. The fixed manifest requires the original annotation content and sample/session names, not particular folder names.

```bash
python tools/verify_data_split.py --data-roots path/to/original_training_data \
  --manifest configs/split_combined_7500.json
python train.py --config configs/reproduce.json --data-roots path/to/original_training_data
```

A fixed manifest must cover the supplied training collection exactly. `evaluate.py` now performs the separate image-session calibration workflow documented in `EVALUATION.md`; it does not use a training/validation manifest. The portable manifest uses `annotation_content_v1` IDs. Older path-derived manifests remain in the archived original training records and should not be passed to the new loader.

## Environment and data

Recorded training used PyTorch 2.11.0+cu128 and CUDA runtime 12.8. Preparation checks used Python 3.11.15 and the same PyTorch version, with CUDA unavailable to the checking process. The local Isaac Sim installation reports version 5.1.0-rc.19.

The original datasets were checked against the fixed manifest: 7,500 records, 6,000 training and 1,500 validation, with no geometry-linked group crossing the split. Training images are not bundled. Record IDs no longer depend on dataset directory names. The fixed manifest and checkpoint split metadata were migrated to content-based IDs; the historical sample membership and order were checked against the original manifest. Historical category labels are preserved in the portable manifest metadata. The archived training records retain their original IDs and paths as provenance, not current command defaults.

The four supplied textures are byte-identical to the originals. The noise/defocus collectors retain their defaults. New collections are not claimed to reproduce historical images, and the separate historical 4,500-image collector is outside the supplied `datagen` directory.

## Current verification

| Check | Result |
| --- | --- |
| Session-evaluation unit tests | 6 passed |
| Collection/configuration unit tests | 15 passed |
| Checkpoint/configuration loading and CPU model smoke check | Passed |
| Synthetic example | 30/30 views used; 30 overlays |
| Real example | 24/24 views used; 24 overlays |
| Source, checkpoint, JPEG/PNG and NumPy metadata scan | No flagged patterns |

The current evaluation command was run on both supplied example sessions with `checkpoints/best.pt`, on CPU at the checkpoint's original resolution. Synthetic calibration RMS was 0.0560207060 px; real calibration RMS was 0.2362244739 px. Synthetic mean visible-corner error was 0.1357836817 px. These example-specific measurements are not a replacement for the original full-dataset paper experiments.

The run created 54 overlays. Detailed results and the checkpoint identifier are in `outputs/evaluation/summary.json`; a compact measured report is saved in `results/verification/session_evaluation.json`. The evaluation unit tests cover camera recovery, projection residuals, GT isolation, rejection/failure reporting, session loading and overlay export. Machine-readable test outputs are in `results/verification/tests.json`.

Packaging was previously checked with a temporary offline editable install and an import from outside the repository; that check reused locally installed dependencies. CI is configured but has not been run on a remote service during this preparation. The small model smoke check temporarily uses a 128-pixel backbone side; the full example calibration run uses the unmodified checkpoint resolution. Full GPU retraining and full-dataset paper accuracy evaluation were not rerun. Collection tests use fixture workers rather than actual Isaac Sim rendering.
