import numpy as np
import pytest

from har_research.evaluation.reconstruction import (
    grouped_reconstruction_metrics,
    reconstruction_metrics,
)
from har_research.pipelines.reconstruction import (
    evaluate_selected_test,
    train_and_select,
)
from har_research.preprocessing.temporal import temporal_context_features


def _write_split(path, offset):
    rows = np.tile(np.arange(4), (3, 1))
    people = np.array(["P01", "P02", "P03"])
    participant_offsets = np.arange(3)[:, None, None] * 10
    x_windows = np.stack(
        (rows + offset + participant_offsets[:, :, 0],
         (rows + offset + participant_offsets[:, :, 0]) * 2.0),
        axis=-1,
    ).astype(float)
    y_windows = np.stack((x_windows[:, :, 0] * 3.0, x_windows[:, :, 1] - 4.0), axis=-1)
    np.savez(
        path,
        X=x_windows,
        y=y_windows,
        source_file=np.array([f"{person}.csv" for person in people]),
        row=rows,
        participant=people,
        activity=np.array(["walking", "running", "sitting"]),
        input_columns=np.array(["left_wrist_acc_x_g", "torso_acc_x_g"]),
        target_columns=np.array(["right_wrist_acc_x_g", "right_wrist_gyro_x_dps"]),
    )


@pytest.fixture
def prepared_splits(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _write_split(prepared / "train.npz", 0)
    _write_split(prepared / "validation.npz", 1)
    _write_split(prepared / "test.npz", 2)
    return prepared


@pytest.fixture
def small_model_config():
    return {
        "ridge_alpha": 1.0,
        "ridge_alpha_candidates": [0.1, 1.0, 10.0],
        "group_cv_folds": 2,
        "context_offsets": [-1, 0, 1],
        "random_forest": {
            "n_estimators": 3,
            "max_depth": 4,
            "min_samples_leaf": 1,
            "max_features": 1.0,
            "n_jobs": 1,
        },
    }


def test_metrics_report_units_separately_and_normalize_by_training_scale():
    truth = np.array([[1.0, 2.0], [3.0, 4.0]])
    prediction = truth + np.array([[1.0, 2.0], [1.0, 2.0]])

    metrics = reconstruction_metrics(
        truth,
        prediction,
        ["right_wrist_acc_x_g", "right_wrist_gyro_x_dps"],
        np.array([2.0, 4.0]),
    )

    assert metrics["per_channel"]["right_wrist_acc_x_g"]["mae"] == 1.0
    assert metrics["per_channel"]["right_wrist_gyro_x_dps"]["mae"] == 2.0
    assert metrics["all"]["normalized_mae"] == 0.5
    assert metrics["accelerometer"]["mae"] == 1.0
    assert metrics["gyroscope"]["mae"] == 2.0


def test_grouped_metrics_give_each_participant_equal_weight():
    truth = np.zeros((4, 2))
    prediction = np.array(
        [
            [0.0, 0.0],
            [10.0, 10.0],
            [10.0, 10.0],
            [10.0, 10.0],
        ]
    )
    groups = ["P01", "P02", "P02", "P02"]

    metrics = grouped_reconstruction_metrics(
        truth,
        prediction,
        ["right_wrist_acc_x_g", "right_wrist_gyro_x_dps"],
        np.array([1.0, 1.0]),
        groups,
    )

    assert metrics["group_count"] == 2
    assert metrics["samples_per_group"] == {"P01": 1, "P02": 3}
    assert metrics["macro_mean"]["all"]["normalized_mae"] == 5.0
    assert metrics["groups"]["P01"]["all"]["normalized_mae"] == 0.0
    assert metrics["groups"]["P02"]["all"]["normalized_mae"] == 10.0


def test_train_selects_using_validation_and_evaluates_only_selected_model(
    prepared_splits,
    tmp_path,
    small_model_config,
):
    model_dir = tmp_path / "models"
    selection = train_and_select(
        prepared_splits, model_dir, small_model_config, random_seed=11
    )

    assert selection["selected_model"] in {
        "mean",
        "ridge",
        "random_forest",
        "ridge_scaled_cv",
        "ridge_temporal_cv",
    }
    assert selection["training_rows"] == 12
    assert selection["validation_rows"] == 12
    assert selection["ridge_group_cv"]["folds"] == 2
    assert selection["ridge_group_cv"]["participants"] == 3
    assert selection["selection_metric"] == (
        "validation participant-macro all-channel normalized_mae"
    )
    assert selection["validation_participant_metrics"]["mean"]["group_count"] == 3
    assert selection["validation_activity_metrics"]["mean"]["group_count"] == 3
    assert selection["validation_participant_metrics"]["mean"]["samples_per_group"] == {
        "P01": 4,
        "P02": 4,
        "P03": 4,
    }
    assert (model_dir / "selection.json").is_file()
    assert all((model_dir / f"{name}.joblib").is_file() for name in (
        "mean", "ridge", "random_forest", "ridge_scaled_cv", "ridge_temporal_cv"
    ))
    assert selection["feature_dimensions"] == {"pointwise": 2, "temporal": 6}

    result = evaluate_selected_test(prepared_splits, model_dir)

    assert result["model"] == selection["selected_model"]
    assert result["test_rows"] == 12
    assert (model_dir / "test_metrics.json").is_file()
    with pytest.raises(FileExistsError, match="Final test results already exist"):
        evaluate_selected_test(prepared_splits, model_dir)


def test_training_refuses_to_replace_results_after_final_test(
    prepared_splits,
    tmp_path,
    small_model_config,
):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "test_metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Final test results already exist"):
        train_and_select(prepared_splits, model_dir, small_model_config, random_seed=11)


def test_test_split_must_match_selected_feature_schema(
    prepared_splits,
    tmp_path,
    small_model_config,
):
    model_dir = tmp_path / "models"
    train_and_select(prepared_splits, model_dir, small_model_config, random_seed=11)
    test_path = prepared_splits / "test.npz"
    with np.load(test_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    data["input_columns"] = np.array(["unexpected_a", "unexpected_b"])
    np.savez(test_path, **data)

    with pytest.raises(ValueError, match="Test input columns"):
        evaluate_selected_test(prepared_splits, model_dir)
    assert not (model_dir / "test_metrics.json").exists()


def test_temporal_features_pad_at_boundaries_without_crossing_recordings():
    inputs = np.array([[1.0], [2.0], [10.0], [20.0]])
    source_files = np.array(["a.csv", "a.csv", "b.csv", "b.csv"])
    rows = np.array([0, 1, 0, 1])

    features = temporal_context_features(
        inputs, source_files, rows, offsets=(-1, 0, 1)
    )

    np.testing.assert_array_equal(
        features,
        np.array(
            [
                [1.0, 1.0, 2.0],
                [1.0, 2.0, 2.0],
                [10.0, 10.0, 20.0],
                [10.0, 20.0, 20.0],
            ]
        ),
    )
