# Baseline: training reference results

The refactored pipeline must reproduce the training notebook. The task is to make the code "run as before", not to improve the model. This file has two references:

1. **Current reference (below)**: the refactored pipeline with the teaching team's fix (`num_workers=2`), trained in GitHub Actions. Future runs must match it. The notebook with the same fix has not been run separately to compare.
2. **Original baseline (further down)**: the notebook unchanged (`num_workers=0`). It is kept for history. That model is degenerate and fails the course model validator.

# Current reference: `num_workers=2` (teaching team fix)

## Why it changed

The model trained with `num_workers=0` predicts "defective" for every image, so the course model validator failed on its clean fixture. The teaching team advised, by email, changing `num_workers=0` to `num_workers=2` in the DataLoaders (notebook cell 24, lines 14-16). DataLoader worker processes get their own random seeds, so the training augmentation and the trained model change. The run is still deterministic.

The notebook's comment says `num_workers=0` is needed because a Dataset defined in a notebook cannot be sent to worker processes. That does not apply to the refactored code: `GlassVialDataset` lives in `src/features.py`.

In the code, this is `NUM_WORKERS = 2` in `src/config.py`, used by `create_dataloaders` in `src/modeling/train.py`.

## How it was produced

- `dagger call train` in the GitHub `Train` workflow (Linux container `python:3.13-slim`, CPU only)
- Date: 2026-12-09
- Run: GitHub Actions run `48307026189`, branch `ci/validate-model`, commit `a40e091`
- Data: all 730 training images and 10 test images downloaded (`failed 0`)
- Packages: torch 2.14.1+cpu, torchvision 0.29.1+cpu, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, pandas 3.1.2, pillow 13.0.0, mlflow 3.18.1

## Results

### Data split

Unchanged: 510 train / 108 validation / 112 test images, stratified, seed 42 (see the tables of the original baseline below).

### Training

- Loss `pos_weight`: 0.2655
- Early stopping after epoch 5 (no validation macro-F1 improvement for 2 epochs)
- Best epoch: 3, best validation macro-F1: 0.7512

| Epoch | Train loss | Train acc | Val loss | Val acc | Val macro-F1 |
|---|---|---|---|---|---|
| 1 | 0.3231 | 0.3235 | 0.2974 | 0.2037 | 0.1692 |
| 2 | 0.2898 | 0.6353 | 0.3001 | 0.7963 | 0.4433 |
| 3 | 0.2915 | 0.7294 | 0.2966 | 0.7963 | 0.7512 |
| 4 | 0.2897 | 0.5686 | 0.2954 | 0.7963 | 0.4433 |

Epoch 5 is not printed: the loop stops before logging the epoch that triggers early stopping.

### Test set (`artifacts/model_results.json`)

| Metric | Value |
|---|---|
| Optimal threshold | 0.5 |
| Accuracy | 0.8839 |
| F1 (defective) | 0.9202 |
| Precision | 1.0000 |
| Recall | 0.8523 |
| ROC-AUC | 0.9777 |
| Macro-F1 | 0.85 |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[24, 0], [13, 75]]` |

All 24 clean test vials are classified correctly. 13 of the 88 defective ones are missed.

### Model validator

`lasselundstenjensen/itu-sdse-project-model-validator` passes: both fixtures (`Clean_151…` → clean, `Glass_039…` → defective) are classified correctly.

### Drift baseline (`artifacts/drift_baseline_stats.json`)

- 108 validation images, mean confidence 0.502

The confidences are still close to 0.5, so the model separates the classes only by a small margin around the threshold.

### Model checkpoint

- `artifacts/vial_cnn_model.pth` MD5 (Linux, Dagger): `9b362ba082cc6eeb6a707cfcbbf43dc1`

# Original baseline: notebook unchanged (`num_workers=0`), superseded

Reference results from running the original `notebooks/01_training.ipynb` unchanged, before any refactoring.

## How it was produced

From the project root, with the virtual environment active:

```
jupyter nbconvert --to notebook --execute notebooks/01_training.ipynb --output 01_training_baseline.ipynb
```

- Date: 2026-11-03
- Base commit: `24cdda5`
- Data: all 730 training images and 10 test images downloaded (`failed 0`)

### Environment

| Package | Version |
|---|---|
| OS | Windows 11 (CPU only) |
| Python | 3.13.15 |
| torch | 2.14.1+cpu |
| torchvision | 0.29.1+cpu |
| numpy | 2.5.4 |
| pandas | 3.1.0 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| mlflow | 3.17.2 |
| pillow | 13.0.0 |
| dvc | 3.67.1 |

## Results

### Data split (stratified 70/15/15, seed 42)

| Set | Total | Class 0 (clean) | Class 1 (defective) |
|---|---|---|---|
| Train | 510 | 107 | 403 |
| Validation | 108 | 22 | 86 |
| Test | 112 | 24 | 88 |

### Training

- Loss `pos_weight`: 0.2655
- Early stopping after epoch 3 (no validation macro-F1 improvement for 2 epochs)
- Best validation macro-F1: 0.4433

| Epoch | Train loss | Train acc | Val loss | Val acc | Val macro-F1 |
|---|---|---|---|---|---|
| 1 | 0.3143 | 0.4098 | 0.2986 | 0.7963 | 0.4433 |
| 2 | 0.2919 | 0.7275 | 0.2981 | 0.7963 | 0.4433 |

### Test set (`artifacts/model_results.json`)

| Metric | Value |
|---|---|
| Optimal threshold | 0.025 |
| Accuracy | 0.7857 |
| F1 (defective) | 0.8800 |
| Precision | 0.7857 |
| Recall | 1.0000 |
| ROC-AUC | 0.8537 |
| Macro-F1 | 0.44 |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[0, 24], [0, 88]]` |

### Drift baseline (`artifacts/drift_baseline_stats.json`)

- Predictions on validation: 0 clean, 108 defective
- Confidence: mean 0.5144, std 0.0004, min 0.5138, max 0.5162

### Model checkpoint

- `artifacts/vial_cnn_model.pth` MD5 (Windows): `fc7bae2cc82df8e5ab99e1a96bae6474`
- MD5 of the same model trained by the refactored pipeline on Linux (Dagger): `5fac43bda07b9ee25536f07873c0fd45`

## Notes

- **Deterministic locally.** Two consecutive runs with the same data produced byte-identical artifacts (all JSON files and the `.pth` checkpoint). Bitwise equality is not guaranteed on other machines (e.g. the Linux containers used by Dagger and GitHub Actions) or with other package versions, so the first containerised run must be compared against this file.
- **The model is degenerate.** It predicts "defective" for every image: confidences collapse into a narrow band around 0.514, and threshold tuning falls back to the first value tried (0.025). This is the behaviour of the original code with this data. It is kept as-is and not fixed as part of the refactor.
- **Sensitive to the exact data.** An earlier run where one image (`Sand_021.jpg`) failed to download (729 images) changed the shuffle and produced a non-degenerate model (threshold 0.5, test F1 0.929, ROC-AUC 0.973). Always check that the download step reports `failed 0` before comparing results.
