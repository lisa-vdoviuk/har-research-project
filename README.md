# GhostSensor — AI-Based Reconstruction of Missing IMU Data

The current experiment reconstructs one IMU from the other three. Ridge and
Random Forest regression are left for the student team. The broader HAR plan
below is background for possible future work.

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
