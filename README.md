# GhostSensor

**Reconstructing missing wearable IMU data and measuring its value for human
activity recognition (HAR).**

This repository studies whether signals from the remaining body-worn sensors
can reconstruct a completely missing sensor, and whether that reconstruction
helps classify activity.

> **Final finding:** on the held-out participants, adding the reconstructed
> right wrist did not improve activity classification over observed sensors
> alone. Complete-sensor data performed best.

## Research at a glance

| Item | Experiment |
|---|---|
| Data | Activity clips from 20 participants; 13 activity classes |
| Missing sensor | Right wrist: all six accelerometer and gyroscope channels |
| Inputs to reconstruction | 18 channels from the other three sensors |
| Sampling and windows | 50 Hz; 1-second windows; 0.5-second stride |
| Split | Participant-disjoint train / validation / test, seed 42 |
| Reconstruction models | Mean, Ridge, Random Forest, temporal Ridge, temporal CNN |
| Downstream classifier | Fixed statistical-feature Random Forest |
| Final test participants | P01, P06, P12 |

## Main result: the downstream question

The final test compared one classifier under three input conditions. The
complete-sensor condition is an **oracle reference**: it uses the true wrist
measurements and is not available when a sensor is missing.

| Test input condition | Macro-F1 ↑ | Participant-macro F1 ↑ | Balanced accuracy ↑ |
|---|---:|---:|---:|
| Observed sensors only | **0.60775** | **0.62017** | **0.58535** |
| Observed + TCN-reconstructed right wrist | 0.59043 | 0.58966 | 0.57062 |
| Complete-sensor oracle | 0.67273 | 0.69122 | 0.64812 |

**Answer:** the TCN reconstruction did **not** improve activity classification
on this test split. Its participant-macro F1 was lower than the observed-only
baseline for each of the three held-out participants. The oracle result shows
that the missing wrist contains useful activity information, but this
reconstruction did not recover enough of that information for the classifier.

![Final test classification metrics for observed-only, TCN-reconstructed, and complete-sensor inputs](docs/figures/classification_test_metrics.png)

The participant-level scores show the same direction for all three held-out
participants:

![Participant macro-F1 for each final test condition](docs/figures/classification_participants.png)

The row-normalized confusion matrices compare class recall across conditions.
Walking is the most common test activity, accounting for 1,337 of 2,682
windows.

![Row-normalized confusion matrices for the three final test conditions](docs/figures/classification_confusion_test.png)

## Reconstruction results

The selected TCN produced slightly lower participant-macro normalized MAE
than temporal Ridge on validation, development cross-validation, and the final
test. The development-CV scores are model-selection scores, not an unbiased
generalization estimate: the held-out fold participants were used to select
the TCN checkpoint and Ridge alpha.

| Evaluation | Temporal Ridge ↓ | Temporal CNN ↓ |
|---|---:|---:|
| Validation participants | 0.62062 | **0.59836** |
| Five-fold development CV | 0.64108 | **0.62528** |
| Final test participants | 0.53170 | **0.52802** |

![Participant-macro normalized reconstruction error across validation, cross-validation, and test](docs/figures/reconstruction_nmae.png)

Lower normalized MAE is better. Each channel's MAE is normalized by its
training-set standard deviation, then averaged so accelerometer (`g`) and
gyroscope (`dps`) channels contribute comparably. The final test contains
three participants and should be treated as preliminary.

### Frozen initial baseline

The original pointwise validation baseline is preserved for historical
comparison. These are pooled validation results; later model selection uses
participant-macro metrics.

| Model | Validation normalized MAE ↓ | Accelerometer MAE (g) ↓ | Gyroscope MAE (dps) ↓ | Overall R² ↑ |
|---|---:|---:|---:|---:|
| Training-mean predictor | 0.67563 | 0.44021 | 70.62829 | -0.00474 |
| Ridge (`alpha=1.0`) | **0.62468** | **0.37774** | 68.99609 | 0.13359 |
| Random Forest | 0.62651 | 0.40765 | **64.94034** | **0.13553** |

<details>
<summary>Initial baseline: all six right-wrist channels and full metrics</summary>

The validation set contains 43,975 unique rows; models were fitted using
195,875 unique training rows. MAE and RMSE use physical channel units.
Normalized MAE and R² are unitless. `n/a` means Pearson correlation is
undefined; `~0` denotes a value numerically equal to zero.

| Model | Target channel | MAE | RMSE | Normalized MAE | R² | Pearson r |
|---|---|---:|---:|---:|---:|---:|
| Mean | Acc X (g) | 0.44848 | 0.81494 | 0.53377 | -0.00116 | n/a |
| Mean | Acc Y (g) | 0.54965 | 0.75252 | 0.70956 | -0.02126 | ~0 |
| Mean | Acc Z (g) | 0.32251 | 0.55987 | 0.60960 | -0.00454 | ~0 |
| Mean | Gyro X (dps) | 53.27652 | 93.92374 | 0.77015 | ~0 | ~0 |
| Mean | Gyro Y (dps) | 69.99739 | 104.62888 | 0.75237 | -0.00042 | n/a |
| Mean | Gyro Z (dps) | 88.61096 | 133.12721 | 0.67832 | -0.00103 | ~0 |
| Ridge | Acc X (g) | 0.40347 | 0.74263 | 0.48020 | 0.16863 | 0.41564 |
| Ridge | Acc Y (g) | 0.43832 | 0.61978 | 0.56584 | 0.30725 | 0.60143 |
| Ridge | Acc Z (g) | 0.29143 | 0.53437 | 0.55087 | 0.08488 | 0.32247 |
| Ridge | Gyro X (dps) | 51.86630 | 88.07238 | 0.74976 | 0.12072 | 0.39405 |
| Ridge | Gyro Y (dps) | 69.16546 | 103.92061 | 0.74343 | 0.01308 | 0.13710 |
| Ridge | Gyro Z (dps) | 85.95651 | 125.73799 | 0.65800 | 0.10701 | 0.33236 |
| Random Forest | Acc X (g) | 0.43078 | 0.76967 | 0.51271 | 0.10698 | 0.33097 |
| Random Forest | Acc Y (g) | 0.48711 | 0.63910 | 0.62883 | 0.26339 | 0.54389 |
| Random Forest | Acc Z (g) | 0.30505 | 0.53724 | 0.57661 | 0.07502 | 0.27866 |
| Random Forest | Gyro X (dps) | 50.16410 | 86.98509 | 0.72515 | 0.14229 | 0.38799 |
| Random Forest | Gyro Y (dps) | 67.36553 | 101.93816 | 0.72408 | 0.05037 | 0.23121 |
| Random Forest | Gyro Z (dps) | 77.29141 | 120.84813 | 0.59167 | 0.17512 | 0.44546 |

The initial Random Forest used 40 trees, maximum depth 18, minimum leaf size
5, `max_features=0.7`, and random seed 42. Overall raw MAE/RMSE across
accelerometer and gyroscope channels are not comparable because they mix
physical units.

</details>

### Participant-balanced validation and model development

The v6 comparison weights each of the three validation participants equally.
The temporal Ridge candidate uses five-fold participant-grouped alpha search
over the training participants.

| Model | Participant-macro normalized MAE ↓ | Between-participant SD | Activity-macro normalized MAE ↓ |
|---|---:|---:|---:|
| Training-mean predictor | 0.67117 | 0.04807 | 0.67019 |
| Ridge (`alpha=1.0`) | 0.62276 | 0.03085 | 0.62933 |
| Random Forest | 0.62524 | 0.00688 | 0.63102 |
| Standardized Ridge (group-CV alpha) | 0.62260 | 0.03140 | 0.62928 |
| Temporal Ridge (group-CV alpha) | **0.62062** | 0.03103 | **0.62911** |

The validation-selected temporal TCN reached 0.59836 participant-macro
normalized MAE (epoch 29 of 36). Its validation participant scores were
P05 0.58433, P11 0.58625, and P20 0.62450; P20 favored temporal Ridge.

Five-fold development CV used the 13 participants in the training archive.
The TCN score was 0.62528 versus 0.64108 for temporal Ridge; the TCN did better
for 9 of 13 participants. Checkpoint epochs varied by fold (epoch 2 in three
folds and epoch 18 in two). Because the fold-held-out participants select
checkpoints and Ridge alpha, these figures are useful for development, not an
unbiased estimate of final generalization.

## Study design

### Dataset and split

The raw dataset contains 477 activity clips from 20 participants and 21
continuous event recordings. Activity labels come from the activity clip
folders; event recordings contain timestamped `sit_down`/`stand_up` labels and
are not used as activity-class labels in this experiment.

```text
Data/
├── activity/<activity>/*.csv   # Activity-labeled sensor clips
└── event/
    ├── data/                   # Continuous recordings
    └── labels/                 # Timestamped event labels
```

Participants are split before windowing into deterministic 70/15/15
train/validation/test partitions (seed 42). Each window is 50 samples (1 s)
with a 25-sample (0.5 s) stride. Incomplete inputs and partial targets are
excluded. Naturally absent targets are tracked separately and do not enter
the controlled right-wrist reconstruction comparison.

The final test includes P01, P06, and P12: 2,682 activity windows and 69,275
unique covered sensor rows. The 13 activity classes are imbalanced; walking
accounts for 1,337 test windows. The naturally right-wrist-missing recordings
belong to P03, who is in training, so this test does not measure generalization
to that natural-missingness case.

### Reconstruction

The model receives the other three sensors (18 channels) and predicts the six
right-wrist channels. Classical baselines include a training mean, Ridge, and
Random Forest; temporal Ridge uses neighboring samples. The TCN uses residual,
dilated temporal convolutions and predicts every timestep of each 1-second
window. It is symmetric/offline and uses context from both past and future.

Training-row statistics are used for normalization. Checkpoint selection uses
participant-macro normalized MAE on validation. Overlapping TCN predictions
are averaged by source recording and original row for reconstruction scoring.

### Downstream classifier

The same fixed `RandomForestClassifier` is used in each condition: 300 trees,
`max_features="sqrt"`, minimum leaf size 2, balanced-subsample class weights,
and seed 42. Each window is represented by five per-channel statistics:
mean, standard deviation, minimum, maximum, and RMS.

| Condition | Classifier input |
|---|---|
| Observed only | The 18 available channels |
| TCN reconstructed | The 18 observed channels plus six TCN predictions |
| Complete-sensor oracle | The 18 observed channels plus six true wrist channels |

Classifier training uses train and validation windows. To avoid training on
in-sample TCN reconstructions, training participants' predicted wrists are
generated out-of-fold: the participant is excluded from the TCN that predicts
their windows. These OOF models use a fixed 29 epochs selected using the
separate validation split. The frozen TCN predicts validation and test
windows. No classifier settings are selected using test metrics.

### Metrics

- **Normalized MAE:** channel MAE divided by that channel's training standard
  deviation, averaged across channels; lower is better.
- **Macro-F1:** F1 averaged equally across activity classes.
- **Participant-macro F1:** each test participant's macro-F1 is computed first,
  then averaged equally across participants.
- **Balanced accuracy:** average per-class recall.

## Reproducibility

Requirements: Python 3.10 or later. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[research,deep-learning,dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

If raw data is not at the configured `Data/` path, pass its location when
building the windows. The raw `Data/` directory is intentionally excluded
from Git.

```powershell
.\.venv\Scripts\python.exe scripts\inspect_dataset.py --seed 42
.\.venv\Scripts\python.exe scripts\build_windows.py --data-root "$HOME\Downloads\Data"
.\.venv\Scripts\python.exe scripts\train_reconstruction.py
.\.venv\Scripts\python.exe scripts\train_tcn.py
.\.venv\Scripts\python.exe scripts\cross_validate_reconstruction.py
```

The final downstream test command, already run for this report, is:

```powershell
.\.venv\Scripts\python.exe scripts\run_downstream_experiment.py
```

It refuses to overwrite its final test outputs. Do not rerun it to tune models
or choose classifier settings based on test metrics. To regenerate the
README charts from the saved result JSON files:

```powershell
.\.venv\Scripts\python.exe scripts\generate_research_figures.py
```

Prepared archives, model checkpoints, OOF predictions, and classifier
artifacts are local under `artifacts/`. Aggregate metrics and figures are
tracked in `results/` and `docs/figures/`.

## Results and artifacts

| Deliverable | Files |
|---|---|
| Frozen initial baseline | [CSV](results/reconstruction_baseline_v1_validation.csv), [JSON](results/reconstruction_baseline_v1_validation.json) |
| Participant-balanced comparison | [CSV](results/reconstruction_participant_balanced_v6_validation.csv), [JSON](results/reconstruction_participant_balanced_v6_validation.json) |
| TCN validation | [CSV](results/reconstruction_tcn_v7_validation.csv), [JSON](results/reconstruction_tcn_v7_validation.json) |
| Five-fold development CV | [CSV](results/reconstruction_tcn_cv_v8.csv), [JSON](results/reconstruction_tcn_cv_v8.json) |
| Final held-out test | [Metrics CSV](results/downstream_final_test.csv), [Full JSON](results/downstream_final_test.json), [Confusion matrices](results/downstream_final_test_confusion.csv) |

## Project layout

```text
src/har_research/
├── data/             # Loading, schema validation, audit, and splits
├── preprocessing/    # Windowing, temporal context, and sensor masks
├── reconstruction/   # Classical regressors and temporal CNN
├── classification/   # Statistical window features
├── evaluation/       # Reconstruction and classification metrics
└── pipelines/        # Training, cross-validation, and final experiment
scripts/              # Command-line entry points and figure generation
configs/              # Versioned experiment settings
tests/                # Focused data, model, and pipeline tests
docs/figures/         # README figures generated from saved result JSON
results/              # Graph-ready metrics; no raw sensor traces
artifacts/            # Local prepared data, model weights, and OOF predictions
```

## Limitations

- The final test has only three participants and one held-out split; no
  confidence intervals or repeated subject-level test estimates were produced.
- This study covers complete right-wrist loss only. Other sensor locations,
  partial-channel loss, and multiple missing sensors remain untested.
- The fixed statistical Random Forest is a feature-based baseline; no 1D CNN,
  GRU, or transformer classifier was evaluated.
- The TCN is an offline model, not a causal or real-time reconstruction system.
- Better reconstruction error did not improve downstream classification in
  this experiment. Conclusions are specific to this dataset, split, and model
  setup.
