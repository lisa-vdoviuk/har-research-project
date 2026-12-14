# Missing Sensor Research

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
- [ ] Decide common windowing/resampling rules after reviewing the audit report.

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