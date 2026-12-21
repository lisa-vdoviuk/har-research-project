import csv
import json

import joblib
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from har_research.classification.features import statistical_window_features  # noqa: E402
from har_research.evaluation.classification import classification_metrics  # noqa: E402
from har_research.pipelines.downstream import run_downstream_experiment  # noqa: E402
from har_research.pipelines.train_tcn import train_tcn  # noqa: E402
from har_research.preprocessing.temporal import temporal_context_features  # noqa: E402
from har_research.preprocessing.windowing import unique_samples  # noqa: E402
from har_research.reconstruction.baselines import build_scaled_ridge  # noqa: E402


def _write_split(path, participants):
    activities = np.array(["walking", "sitting", "running"])
    row_windows = np.array([[0, 1, 2, 3], [2, 3, 4, 5]])
    window_count = len(participants) * len(activities) * len(row_windows)
    inputs = np.empty((window_count, 4, 2), dtype=np.float32)
    targets = np.empty((window_count, 4, 2), dtype=np.float32)
    participant_values = []
    activity_values = []
    sources = []
    rows = []
    index = 0
    for participant_index, participant in enumerate(participants):
        for activity_index, activity in enumerate(activities):
            source = f"{participant}_{activity}.csv"
            for row_window in row_windows:
                time = row_window.astype(np.float32)
                first = np.sin(time / 2 + activity_index) + participant_index * 0.1
                second = np.cos(time / 3 + participant_index)
                inputs[index] = np.column_stack((first, second))
                targets[index] = np.column_stack(
                    (first * 0.5 + second, first - second * 0.25)
                )
                participant_values.append(participant)
                activity_values.append(activity)
                sources.append(source)
                rows.append(row_window)
                index += 1
    np.savez(
        path,
        X=inputs,
        y=targets,
        participant=np.asarray(participant_values),
        activity=np.asarray(activity_values),
        source_file=np.asarray(sources),
        row=np.asarray(rows),
        input_columns=np.array(["left_wrist_acc_x_g", "torso_acc_x_g"]),
        target_columns=np.array(
            ["right_wrist_acc_x_g", "right_wrist_gyro_x_dps"]
        ),
    )


def test_window_features_and_classification_metrics():
    windows = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
    features = statistical_window_features(windows)
    assert features.shape == (2, 15)
    assert np.isfinite(features).all()

    metrics = classification_metrics(
        ["walking", "sitting", "walking"],
        ["walking", "walking", "walking"],
        ["walking", "sitting"],
    )
    assert metrics["samples"] == 3
    assert metrics["per_class"]["sitting"]["recall"] == 0.0
    assert metrics["confusion_matrix"] == [[2, 0], [1, 0]]


def test_final_downstream_comparison_uses_all_three_sensor_conditions(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _write_split(prepared / "train.npz", ["P01", "P02", "P03"])
    _write_split(prepared / "validation.npz", ["P04"])
    _write_split(prepared / "test.npz", ["P05"])

    train_tcn(
        prepared,
        tmp_path / "tcn",
        {
            "hidden_channels": 4,
            "kernel_size": 3,
            "dilations": [1],
            "dropout": 0.0,
            "batch_size": 4,
            "epochs": 1,
            "patience": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "min_delta": 0.0,
            "device": "cpu",
        },
        random_seed=3,
    )

    with np.load(prepared / "train.npz", allow_pickle=False) as archive:
        training = {key: archive[key].copy() for key in archive.files}
    indices = unique_samples(training)
    unique_inputs = training["X"][indices]
    unique_targets = training["y"][indices]
    unique_sources = training["source_file"][indices[0]]
    unique_rows = training["row"][indices]
    ridge = build_scaled_ridge(1.0)
    ridge.fit(
        temporal_context_features(
            unique_inputs,
            unique_sources,
            unique_rows,
            (-1, 0, 1),
        ),
        unique_targets,
    )
    ridge_dir = tmp_path / "ridge"
    ridge_dir.mkdir()
    joblib.dump(ridge, ridge_dir / "ridge_temporal_cv.joblib")
    (ridge_dir / "selection.json").write_text(
        json.dumps(
            {
                "selected_model": "ridge_temporal_cv",
                "target_columns": training["target_columns"].tolist(),
                "train_target_scale": np.std(unique_targets, axis=0).tolist(),
                "temporal_context_offsets": [-1, 0, 1],
                "ridge_temporal_group_cv": {"selected_alpha": 1.0},
            }
        ),
        encoding="utf-8",
    )

    oof_path = tmp_path / "oof.npz"
    np.savez(
        oof_path,
        predicted_y=np.zeros_like(training["y"]),
        participant=training["participant"],
        activity=training["activity"],
        source_file=training["source_file"],
        row=training["row"],
        target_columns=training["target_columns"],
        fold=np.ones(training["X"].shape[0], dtype=np.int16),
    )
    results_dir = tmp_path / "results"
    result = run_downstream_experiment(
        prepared,
        oof_path,
        tmp_path / "tcn" / "temporal_cnn.pt",
        ridge_dir,
        tmp_path / "classifier_models",
        results_dir,
        {
            "reconstruction_oof_epochs": 1,
            "random_forest": {
                "n_estimators": 2,
                "max_features": "sqrt",
                "min_samples_leaf": 1,
                "class_weight": "balanced_subsample",
                "n_jobs": 1,
            },
        },
        {"batch_size": 4, "device": "cpu"},
        random_seed=3,
    )

    assert set(result["classification_conditions"]) == {
        "observed_only",
        "tcn_reconstructed",
        "complete_sensor_oracle",
    }
    assert result["split"] == "test"
    assert result["test_participants"] == ["P05"]
    assert result["classifier"]["complete_sensor_condition_is_oracle"]
    assert (results_dir / "downstream_final_test.csv").is_file()
    assert (results_dir / "downstream_final_test_confusion.csv").is_file()
    assert (results_dir / "downstream_final_test.json").is_file()
    with (results_dir / "downstream_final_test.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))
    assert not any(
        row["scope"] == "all" and row["metric"] in ("mae", "rmse")
        for row in rows
    )
    assert any(row["scope"] == "accelerometer" and row["unit"] == "g" for row in rows)
    assert any(row["scope"] == "gyroscope" and row["unit"] == "dps" for row in rows)
