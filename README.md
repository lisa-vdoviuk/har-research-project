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

- Validate filenames, columns, units, timestamps, sampling intervals, and
  missingness.
- Convert all recordings to a common internal representation.
- Keep participant/session identifiers attached to every window.
- Create subject-independent train/validation/test splits to avoid leakage.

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

The scripts are intentionally scaffolded first; model and preprocessing
implementations should be added only after the data audit establishes the
sampling and missingness rules.