import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from har_research.pipelines.cross_validate_reconstruction import (  # noqa: E402
    cross_validate_reconstruction,
)


def _write_training_archive(path):
    participants = np.array([f"P{index:02}" for index in range(1, 6)])
    rows = np.tile(np.array([[0, 1, 2, 3], [2, 3, 4, 5]]), (len(participants), 1))
    inputs = np.empty((len(participants) * 2, 4, 2), dtype=np.float32)
    targets = np.empty_like(inputs)

    for participant_index, participant in enumerate(participants):
        for window_index, window_rows in enumerate(rows[participant_index * 2 : (participant_index + 1) * 2]):
            time = window_rows.astype(np.float32) + participant_index
            first = np.sin(time / 2) + participant_index * 0.1
            second = np.cos(time / 3) - participant_index * 0.2
            index = participant_index * 2 + window_index
            inputs[index] = np.column_stack((first, second))
            targets[index] = np.column_stack(
                (first * 0.5 + second, first - second * 0.25)
            )

    np.savez(
        path,
        X=inputs,
        y=targets,
        participant=np.repeat(participants, 2),
        activity=np.repeat(["walking", "running", "sitting", "stairs_up", "drinking"], 2),
        source_file=np.repeat([f"{person}.csv" for person in participants], 2),
        row=rows,
        input_columns=np.array(["left_wrist_acc_x_g", "torso_acc_x_g"]),
        target_columns=np.array(
            ["right_wrist_acc_x_g", "right_wrist_gyro_x_dps"]
        ),
    )


def test_grouped_cv_uses_training_archive_and_keeps_participants_disjoint(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _write_training_archive(prepared / "train.npz")
    output = tmp_path / "results"
    oof_path = tmp_path / "artifacts" / "oof_predictions.npz"
    reconstruction_config = {
        "ridge_alpha_candidates": [0.1, 1.0],
        "context_offsets": [-1, 0, 1],
    }
    tcn_config = {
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
    }

    result = cross_validate_reconstruction(
        prepared,
        output,
        reconstruction_config,
        tcn_config,
        random_seed=11,
        requested_folds=5,
        oof_output_path=oof_path,
        oof_epochs=1,
    )

    assert result["folds"] == 5
    assignments = result["fold_assignments"]
    heldout = [
        participant
        for fold in assignments
        for participant in fold["validation_participants"]
    ]
    assert sorted(heldout) == [f"P{index:02}" for index in range(1, 6)]
    for fold in assignments:
        assert not set(fold["train_participants"]) & set(
            fold["validation_participants"]
        )
    assert set(result["comparison"]["participant_scores"]) == set(heldout)
    assert (output / "reconstruction_tcn_cv_v8.csv").is_file()
    assert (output / "reconstruction_tcn_cv_v8.json").is_file()
    assert oof_path.is_file()
    assert not (prepared / "validation.npz").exists()
    assert not (prepared / "test.npz").exists()
    with np.load(oof_path, allow_pickle=False) as archive:
        assert archive["predicted_y"].shape == (10, 4, 2)
        assert np.isfinite(archive["predicted_y"]).all()
        assert np.unique(archive["fold"]).tolist() == [1, 2, 3, 4, 5]

    with (output / "reconstruction_tcn_cv_v8.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        csv_rows = list(csv.DictReader(file))
    persisted = json.loads(
        (output / "reconstruction_tcn_cv_v8.json").read_text(encoding="utf-8")
    )
    assert len(csv_rows) == 30
    assert persisted["split_source"] == "train archive only"
    assert persisted["comparison"] == result["comparison"]
