import numpy as np
import pytest

torch = pytest.importorskip("torch")

from har_research.pipelines.train_tcn import (
    aggregate_window_predictions,
    train_tcn,
)
from har_research.reconstruction.tcn import TemporalConvNet


def _write_prepared_split(path, split_offset):
    participants = np.array(["P01", "P02", "P03"])
    rows = np.tile(np.array([[0, 1, 2, 3], [2, 3, 4, 5]]), (3, 1))
    inputs = np.empty((6, 4, 2), dtype=np.float32)
    targets = np.empty((6, 4, 2), dtype=np.float32)
    for participant_index in range(3):
        for window_index, window_rows in enumerate(rows[participant_index * 2 : (participant_index + 1) * 2]):
            time = window_rows.astype(np.float32) + split_offset
            first_channel = time + participant_index * 2
            second_channel = np.sin(time / 3) + participant_index
            inputs[participant_index * 2 + window_index] = np.column_stack(
                (first_channel, second_channel)
            )
            targets[participant_index * 2 + window_index] = np.column_stack(
                (first_channel * 0.5 + second_channel, first_channel - second_channel)
            )

    np.savez(
        path,
        X=inputs,
        y=targets,
        participant=np.repeat(participants, 2),
        activity=np.repeat(["walking", "running", "sitting"], 2),
        source_file=np.repeat([f"{person}.csv" for person in participants], 2),
        row=rows,
        input_columns=np.array(["left_wrist_acc_x_g", "torso_acc_x_g"]),
        target_columns=np.array(
            ["right_wrist_acc_x_g", "right_wrist_gyro_x_dps"]
        ),
    )


def test_tcn_maps_sequence_inputs_to_target_channels():
    model = TemporalConvNet(
        input_channels=18,
        output_channels=6,
        hidden_channels=8,
        dilations=(1, 2),
    )

    prediction = model(torch.zeros((3, 50, 18)))

    assert prediction.shape == (3, 50, 6)


def test_overlapping_window_predictions_average_by_file_and_row():
    truth = np.array([[[0.0], [1.0], [2.0]], [[1.0], [2.0], [3.0]]])
    predictions = np.array([[[0.0], [10.0], [20.0]], [[30.0], [40.0], [3.0]]])

    unique_truth, unique_prediction, participants, activities, keys = (
        aggregate_window_predictions(
            truth,
            predictions,
            np.array(["a.csv", "a.csv"]),
            np.array([[0, 1, 2], [1, 2, 3]]),
            np.array(["P01", "P01"]),
            np.array(["walking", "walking"]),
        )
    )

    np.testing.assert_array_equal(unique_truth[:, 0], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(unique_prediction[:, 0], [0.0, 20.0, 30.0, 3.0])
    assert participants.tolist() == ["P01"] * 4
    assert activities.tolist() == ["walking"] * 4
    assert keys.shape == (4,)


def test_tcn_training_uses_train_and_validation_archives_only(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _write_prepared_split(prepared / "train.npz", 0)
    _write_prepared_split(prepared / "validation.npz", 1)
    output = tmp_path / "tcn"
    config = {
        "hidden_channels": 4,
        "kernel_size": 3,
        "dilations": [1],
        "dropout": 0.0,
        "batch_size": 2,
        "epochs": 2,
        "patience": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "min_delta": 0.0,
        "device": "cpu",
    }

    result = train_tcn(prepared, output, config, random_seed=7)

    assert result["model"] == "temporal_cnn"
    assert result["training_unique_rows"] == 18
    assert result["validation_unique_rows"] == 18
    assert result["validation_participant_metrics"]["group_count"] == 3
    assert result["validation_activity_metrics"]["group_count"] == 3
    assert (output / "temporal_cnn.pt").is_file()
    assert (output / "selection.json").is_file()
    assert (output / "history.csv").is_file()
    assert not (output / "test_metrics.json").exists()
    assert not (prepared / "test.npz").exists()
