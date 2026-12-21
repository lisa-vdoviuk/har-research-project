# GhostSensor — AI-Based Reconstruction of Missing IMU Data

The current experiment reconstructs one IMU from the other three, comparing a
training-mean predictor, Ridge regression, and Random Forest. A temporal Ridge
candidate is also available. The broader human-activity-recognition (HAR) plan
below describes related future work.

## Prepare data from PowerShell

Run from the repository root with Python 3.10+ and adjust the data path locally.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[research,dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/build_windows.py --data-root "$HOME\Downloads\Data"
```

Defaults come from `configs/baseline.yaml`. Override the sensor with
`--target-sensor torso` or change the destination with `--output-root`.
Use separate output roots for experiments you want to keep. Each run writes
to a sensor subdirectory. Consult `manifest.json` for current splits, clip
status, discarded tails and window counts. Only load archives listed in
the current manifest.

Activity clips repeat sections of the continuous files, so only activity
clips enter this experiment. Participants are split before filtering.
Each clip must have a regular 50 Hz time grid. Windows contain 50 samples
with a stride of 25. Short clips and incomplete tails are skipped.
Incomplete inputs or partially missing targets exclude the clip.
Fully absent targets with valid inputs go to `natural.npz` without y.

## Train reconstruction baselines

After preparing the windows, compare a training-mean predictor, Ridge
regression, and Random Forest. Additional candidates use standardized inputs:
pointwise Ridge and Ridge with configurable neighboring time samples. Their
regularization strengths are selected using grouped cross-validation over
training participants only:

```powershell
.\.venv\Scripts\python.exe scripts\train_reconstruction.py
```

The script fits on unique training rows, tunes Ridge alpha with participant-
grouped folds of the training participants, then ranks all candidates using
validation normalized MAE. Each target channel is normalized by its training
standard deviation for this ranking, so accelerometer (`g`) and gyroscope
(`dps`) errors have equal influence. Raw MAE, RMSE, R², and correlation are
also reported by channel and separately for accelerometer and gyroscope.
Temporal Ridge uses the offsets in `reconstruction.context_offsets`; the
default symmetric five-sample context uses up to 40 ms of past and future
signals and is intended for offline reconstruction. Model files and
`selection.json` are written under `artifacts/reconstruction/<sensor>/`.

The initial, untuned and temporal-context validation comparisons are preserved
as aggregate, graph-ready data in
`results/reconstruction_baseline_v1_validation.csv` / `.json` and
`results/reconstruction_temporal_v2_validation.csv` / `.json` and the wider
context attempt in `results/reconstruction_wide_context_v3_validation.csv` /
`.json`, and the expanded Ridge search in
`results/reconstruction_temporal_tuned_v4_validation.csv` / `.json` and
`results/reconstruction_expanded_alpha_v5_validation.csv` / `.json`. These
files contain metrics and experiment settings, not individual sensor traces
or participant-level predictions. The v4 temporal model currently has the
best observed validation normalized MAE; widening the context or alpha search
did not improve it. This is a modest validation gain, not a test result.
Reconstruction is assessed with error metrics, not classification accuracy;
classification metrics will be added when an activity classifier is
implemented.

### Frozen initial reconstruction baseline

These are the initial pointwise baseline results on the **validation split**.
The selected model was Ridge (`alpha=1.0`); the test split was not used. The
primary selection metric is the mean of per-channel MAE normalized by each
target channel's training standard deviation (`normalized MAE`; lower is
better). Accelerometer and gyroscope MAEs are shown separately in their
physical units.

| Model | Validation normalized MAE ↓ | Accelerometer MAE (g) ↓ | Gyroscope MAE (dps) ↓ | Overall R² ↑ |
|---|---:|---:|---:|---:|
| Training-mean predictor | 0.67563 | 0.44021 | 70.62829 | -0.00474 |
| Ridge (`alpha=1.0`) | **0.62468** | **0.37774** | 68.99609 | 0.13359 |
| Random Forest | 0.62651 | 0.40765 | **64.94034** | **0.13553** |

The mean predictor is the reference baseline. Ridge has the best normalized
MAE and accelerometer MAE; Random Forest has lower gyroscope MAE and slightly
higher overall R². These results are a starting point for comparison, not a
final test score. Reconstruction metrics measure signal error; classification
accuracy is not available until an activity classifier is implemented.

The machine-readable aggregate results are preserved in
[`reconstruction_baseline_v1_validation.csv`](./results/reconstruction_baseline_v1_validation.csv)
and
[`reconstruction_baseline_v1_validation.json`](./results/reconstruction_baseline_v1_validation.json).
The CSV is convenient for plotting; the JSON also records model settings and
per-channel metrics.

<details>
<summary>Detailed initial baseline results: all six right-wrist channels</summary>

The validation set contains 43,975 unique rows; models were fitted using
195,875 unique training rows. Values below are validation metrics. MAE and
RMSE use the channel's physical unit; normalized MAE and R² are unitless.

**Training-mean predictor**

| Target channel | MAE | RMSE | Normalized MAE | R² | Pearson r |
|---|---:|---:|---:|---:|---:|
| Right-wrist accelerometer X (g) | 0.44848 | 0.81494 | 0.53377 | -0.00116 | n/a |
| Right-wrist accelerometer Y (g) | 0.54965 | 0.75252 | 0.70956 | -0.02126 | ~0 |
| Right-wrist accelerometer Z (g) | 0.32251 | 0.55987 | 0.60960 | -0.00454 | ~0 |
| Right-wrist gyroscope X (dps) | 53.27652 | 93.92374 | 0.77015 | ~0 | ~0 |
| Right-wrist gyroscope Y (dps) | 69.99739 | 104.62888 | 0.75237 | -0.00042 | n/a |
| Right-wrist gyroscope Z (dps) | 88.61096 | 133.12721 | 0.67832 | -0.00103 | ~0 |

**Ridge (`alpha=1.0`, unstandardized inputs)**

| Target channel | MAE | RMSE | Normalized MAE | R² | Pearson r |
|---|---:|---:|---:|---:|---:|
| Right-wrist accelerometer X (g) | 0.40347 | 0.74263 | 0.48020 | 0.16863 | 0.41564 |
| Right-wrist accelerometer Y (g) | 0.43832 | 0.61978 | 0.56584 | 0.30725 | 0.60143 |
| Right-wrist accelerometer Z (g) | 0.29143 | 0.53437 | 0.55087 | 0.08488 | 0.32247 |
| Right-wrist gyroscope X (dps) | 51.86630 | 88.07238 | 0.74976 | 0.12072 | 0.39405 |
| Right-wrist gyroscope Y (dps) | 69.16546 | 103.92061 | 0.74343 | 0.01308 | 0.13710 |
| Right-wrist gyroscope Z (dps) | 85.95651 | 125.73799 | 0.65800 | 0.10701 | 0.33236 |

**Random Forest** (40 trees, max depth 18, minimum leaf size 5,
`max_features=0.7`, random seed 42)

| Target channel | MAE | RMSE | Normalized MAE | R² | Pearson r |
|---|---:|---:|---:|---:|---:|
| Right-wrist accelerometer X (g) | 0.43078 | 0.76967 | 0.51271 | 0.10698 | 0.33097 |
| Right-wrist accelerometer Y (g) | 0.48711 | 0.63910 | 0.62883 | 0.26339 | 0.54389 |
| Right-wrist accelerometer Z (g) | 0.30505 | 0.53724 | 0.57661 | 0.07502 | 0.27866 |
| Right-wrist gyroscope X (dps) | 50.16410 | 86.98509 | 0.72515 | 0.14229 | 0.38799 |
| Right-wrist gyroscope Y (dps) | 67.36553 | 101.93816 | 0.72408 | 0.05037 | 0.23121 |
| Right-wrist gyroscope Z (dps) | 77.29141 | 120.84813 | 0.59167 | 0.17512 | 0.44546 |

`n/a` means Pearson correlation is undefined because the truth or predictions
have no variance. Values shown as `~0` are numerical values effectively equal
to zero. Overall raw MAE/RMSE across acceleration and gyroscope channels are
not shown here because they mix `g` and `dps`; use the per-group physical-unit
metrics or normalized MAE for comparisons.

</details>

Only after reviewing validation results, run the final test evaluation:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_pipeline.py
```

This evaluates only the validation-selected model and records
`test_metrics.json`. The command refuses to overwrite an existing final test
result; use a new output directory for another experiment. Do not select or
tune a model based on test metrics.

## Load training examples

```python
import numpy as np
from har_research.preprocessing.windowing import unique_samples

with np.load("artifacts/prepared/right_wrist/train.npz") as batch:
    X_windows, y_windows = batch["X"], batch["y"]  # (N, 50, 18), (N, 50, 6)
    idx = unique_samples(batch)
    X, y = X_windows[idx], y_windows[idx]  # (samples, 18), (samples, 6)
    baseline = batch["baseline"]  # six train means, in original units
```

Use the same loading pattern for validation and test. Tune on validation
and reserve test for the final comparison. Only X contains model features.
The hidden mask refers to the canonical 24 channels. Each window retains
its source file, row indices, timestamps, participant and activity.
`unique_samples` selects one copy per covered CSV row for pointwise models.
For sequence predictions average overlapping predictions per source file
and row before scoring. Report accelerometer and gyroscope errors separately.
Input standardization is optional and uses unique training rows only.
The targets always retain physical units.

## Original HAR research roadmap

Research code for human-activity recognition (HAR) with one or more missing
wearable sensors.

## Research objective

Given the sensor streams that remain available, the project will:

1. Reconstruct the missing sensor channels.
2. Classify the performed activity.
3. Measure whether reconstruction improves classification compared with using
   the observed sensors directly.

The raw dataset is kept in `Data/` and is not modified by the pipeline.

## Dataset layout

```text
Data/
├── activity/                 # Activity-specific sensor clips
│   ├── catch_ball/
│   ├── drinking/
│   ├── jumping_jacks/
│   ├── open_door/
│   ├── running/
│   ├── shaking_hands/
│   ├── sitting/
│   ├── squats/
│   ├── stairs_down/
│   ├── stairs_up/
│   ├── throw_ball/
│   ├── walking/
│   └── wash_hands/
└── event/
    ├── data/                 # Continuous session sensor streams
    └── labels/               # Timestamped sit_down/stand_up events
```

Activity and event CSVs contain time plus accelerometer and gyroscope channels
for the left wrist, right wrist, torso, and right thigh. Missing channels are
represented by blank CSV values.

## Planned experiments

### Phase 1: Data audit and standardization

- [x] Validate filenames, columns, units, timestamps, sampling intervals, and
  missingness with `scripts/inspect_dataset.py`.
- [x] Add a canonical loader that orders sensor channels, converts numeric
  values to `float64`, and preserves blank readings as `NaN`.
- [x] Add a deterministic subject-level 70/15/15 split (seed 42) and record
  subject membership and class counts in the audit report.
- [x] Define activity windowing rules for the first reconstruction experiment.

The current participant-level holdout is a reproducible starting point, not a
final performance estimate: it has only three participants each in validation
and test. Use grouped cross-validation or repeated subject-level holdouts for
final research comparisons.

The initial audit found 477 activity clips from 20 participants and 21
continuous recordings with 84 timestamped events. Sampling is approximately
50 Hz across both sensor sources. All 24 naturally fully missing sensor-group
recordings have the right wrist missing and belong to participant P03; the
seed-42 split currently places P03 in training. Therefore, natural missingness
is not represented in the held-out test partition. Use controlled masks on
held-out participants for the main comparable evaluation, and consider a
separate P03 holdout/case study for the naturally missing-sensor scenario.

Run the read-only audit from the repository root:

```powershell
$env:PYTHONPATH = "src"
python scripts\inspect_dataset.py --seed 42
```

The JSON report is written to `artifacts/dataset_audit.json` by default. The
split is grouped by participant across both data sources so that sessions from
the same participant cannot leak between partitions. Raw CSV files are not
changed. Sensor files are kept at their native timestamps; the loader does not
interpolate or resample.

The two data sources serve different roles: `activity/` provides clip-level
activity classes from folder names, while `event/data/` and `event/labels/`
provide continuous recordings and timestamped `sit_down`/`stand_up` events.
Do not treat those event labels as a complete substitute for the activity
classes without a separate labeling decision.

### Phase 2: Missingness protocol

- Use naturally incomplete recordings where available.
- Create controlled masks for each sensor location and channel group.
- Start with complete-channel masks (for example, all six right-wrist
  channels), then test individual-channel and multiple-sensor masks.
- Fit normalization statistics on the training split only.

### Phase 3: Reconstruction baselines

Establish simple baselines before neural models:

- Forward fill/interpolation where temporally valid.
- Per-channel mean or training-set mean.
- Linear regression from observed channels.
- Random forest or gradient-boosted regression.

Evaluate reconstruction with MAE, RMSE, correlation, and downstream signal
quality. Metrics must be calculated only on values hidden by the artificial
mask, with naturally missing values tracked separately.

### Phase 4: Learned reconstruction

Compare sequence models such as:

- Temporal convolutional networks.
- GRU/LSTM encoder-decoder models.
- Mask-aware autoencoders or transformers.

The model input should include both the signal values and an observation mask,
so zero-valued measurements are not confused with missing measurements.

### Phase 5: Activity classification

Train classifiers on:

1. Observed sensors only.
2. Reconstructed sensors.
3. Complete-sensor reference data where available.

Begin with feature-based baselines and then compare 1D CNN, GRU, and
mask-aware models. Report macro-F1, balanced accuracy, per-class recall, and
confusion matrices.

### Phase 6: Joint evaluation

The primary result is not reconstruction error alone. Compare the complete
pipeline under each missingness pattern:

```text
observed signals -> optional reconstruction -> activity classifier
```

Report confidence intervals across participant-level splits and include
ablation results for each sensor location.

## Project structure

```text
src/har_research/
├── data/             # Loading, schema validation, metadata, and splits
├── preprocessing/    # Resampling, windows, normalization, and masks
├── reconstruction/   # Baselines and learned missing-sensor models
├── classification/   # Activity classifiers and prediction utilities
├── evaluation/       # Reconstruction/classification metrics and reports
└── pipelines/        # End-to-end experiment orchestration
scripts/              # Small command-line entry points
configs/              # Versioned experiment configurations
tests/                # Focused tests for deterministic pipeline behavior
notebooks/            # Exploratory analysis only; reusable code belongs in src
artifacts/            # Local outputs; not source data
```

## Suggested execution order

```text
inspect_dataset
    -> build_windows
    -> create_missingness_masks
    -> train_reconstruction
    -> train_classifier
    -> evaluate_pipeline
```

The model and windowing implementation should follow review of the Phase 1
audit report so it is based on measured sampling and missingness patterns.
