"""Run the final missing-sensor reconstruction and activity-recognition study."""

import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from har_research.classification.features import statistical_window_features
from har_research.evaluation.classification import classification_metrics
from har_research.evaluation.reconstruction import (
    grouped_reconstruction_metrics,
    reconstruction_metrics,
)
from har_research.pipelines.train_tcn import (
    _read_windows,
    aggregate_window_predictions,
    predict_tcn,
)
from har_research.preprocessing.temporal import temporal_context_features
from har_research.preprocessing.windowing import unique_samples


def _read_oof_predictions(
    path: Path,
    training: dict[str, np.ndarray],
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"OOF TCN predictions not found: {path}")
    required = (
        "predicted_y",
        "participant",
        "activity",
        "source_file",
        "row",
        "target_columns",
        "fold",
    )
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError(f"{path} is missing required arrays: {missing}")
        values = {key: archive[key].copy() for key in required}
    for key in ("participant", "activity", "source_file", "row"):
        if not np.array_equal(values[key], training[key]):
            raise ValueError(f"OOF prediction {key} metadata does not match train.npz.")
    if not np.array_equal(values["target_columns"], training["target_columns"]):
        raise ValueError("OOF prediction target channels do not match train.npz.")
    if values["predicted_y"].shape != training["y"].shape:
        raise ValueError("OOF target predictions do not match training windows.")
    if values["fold"].shape != (training["X"].shape[0],) or np.any(
        values["fold"] < 1
    ):
        raise ValueError("OOF fold assignments are missing or malformed.")
    if not np.isfinite(values["predicted_y"]).all():
        raise ValueError("OOF predictions contain non-finite target values.")
    return values["predicted_y"].astype(np.float32, copy=False)


def _condition_inputs(
    batch: dict[str, np.ndarray],
    reconstructed: np.ndarray,
) -> dict[str, np.ndarray]:
    if reconstructed.shape != batch["y"].shape:
        raise ValueError("Reconstructed target windows do not match the batch.")
    return {
        "observed_only": batch["X"],
        "tcn_reconstructed": np.concatenate((batch["X"], reconstructed), axis=2),
        "complete_sensor_oracle": np.concatenate((batch["X"], batch["y"]), axis=2),
    }


def _append_reconstruction_rows(
    rows: list[dict[str, Any]],
    model_name: str,
    aggregation: str,
    metrics: dict[str, Any],
    samples: int,
) -> None:
    for scope, values in metrics.items():
        if scope == "per_channel":
            entries = values.items()
            metric_scope = "per_channel"
        else:
            entries = [("", values)]
            metric_scope = scope
        for channel, channel_metrics in entries:
            for metric, value in channel_metrics.items():
                if value is None:
                    continue
                if metric in ("mae", "rmse") and metric_scope == "all":
                    continue
                if metric in ("normalized_mae", "r2", "correlation"):
                    unit = "dimensionless"
                elif metric_scope == "accelerometer":
                    unit = "g"
                elif metric_scope == "gyroscope":
                    unit = "dps"
                else:
                    unit = (
                        "g"
                        if channel.endswith("_g")
                        else "dps"
                        if channel.endswith("_dps")
                        else "dimensionless"
                    )
                rows.append(
                    {
                        "task": "reconstruction",
                        "model": model_name,
                        "aggregation": aggregation,
                        "group": "test_participants" if "macro" in aggregation else "all_test_rows",
                        "scope": metric_scope,
                        "channel": channel,
                        "metric": metric,
                        "value": value,
                        "unit": unit,
                        "samples": samples,
                    }
                )


def _append_classification_rows(
    rows: list[dict[str, Any]],
    condition: str,
    metrics: dict[str, Any],
) -> None:
    for metric in ("accuracy", "macro_f1", "balanced_accuracy"):
        rows.append(
            {
                "task": "classification",
                "model": condition,
                "aggregation": "overall",
                "group": "all_test_windows",
                "scope": "overall",
                "channel": "",
                "metric": metric,
                "value": metrics[metric],
                "unit": "score",
                "samples": metrics["samples"],
            }
        )
    for label, scores in metrics["per_class"].items():
        for metric in ("precision", "recall", "f1"):
            rows.append(
                {
                    "task": "classification",
                    "model": condition,
                    "aggregation": "per_class",
                    "group": label,
                    "scope": "class",
                    "channel": "",
                    "metric": metric,
                    "value": scores[metric],
                    "unit": "score",
                    "samples": scores["support"],
                }
            )


def _write_confusion_matrices(
    path: Path,
    labels: list[str],
    results: dict[str, dict[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "true_activity"] + labels)
        for condition, metrics in results.items():
            for label, counts in zip(labels, metrics["confusion_matrix"], strict=True):
                writer.writerow([condition, label, *counts])


def run_downstream_experiment(
    prepared_dir: str | Path,
    oof_predictions_path: str | Path,
    tcn_checkpoint_path: str | Path,
    ridge_model_dir: str | Path,
    model_output_dir: str | Path,
    results_dir: str | Path,
    classifier_config: dict[str, Any],
    tcn_config: dict[str, Any],
    random_seed: int,
) -> dict[str, Any]:
    """Train matched classifiers and make the project's single final test run."""
    prepared = Path(prepared_dir)
    oof_path = Path(oof_predictions_path)
    tcn_checkpoint = Path(tcn_checkpoint_path)
    ridge_dir = Path(ridge_model_dir)
    model_destination = Path(model_output_dir)
    result_destination = Path(results_dir)
    result_path = result_destination / "downstream_final_test.json"
    csv_path = result_destination / "downstream_final_test.csv"
    confusion_path = result_destination / "downstream_final_test_confusion.csv"
    if any(path.exists() for path in (result_path, csv_path, confusion_path)):
        raise FileExistsError(
            f"Final test output already exists under {result_destination}; "
            "use a new results directory rather than reevaluating the test set."
        )

    training = _read_windows(prepared, "train")
    validation = _read_windows(prepared, "validation")
    if not np.array_equal(training["input_columns"], validation["input_columns"]):
        raise ValueError("Train and validation input channels do not match.")
    if not np.array_equal(training["target_columns"], validation["target_columns"]):
        raise ValueError("Train and validation target channels do not match.")
    if training["X"].shape[1:] != validation["X"].shape[1:]:
        raise ValueError("Train and validation window shapes do not match.")
    oof_training_targets = _read_oof_predictions(oof_path, training)

    batch_size = int(tcn_config["batch_size"])
    device = str(tcn_config.get("device", "auto"))
    validation_predictions = predict_tcn(
        tcn_checkpoint,
        validation["X"],
        batch_size=batch_size,
        device_name=device,
        input_columns=validation["input_columns"],
        target_columns=validation["target_columns"],
    ).astype(np.float32)
    training_conditions = _condition_inputs(training, oof_training_targets)
    validation_conditions = _condition_inputs(validation, validation_predictions)
    training_labels = np.concatenate(
        (training["activity"].astype(str), validation["activity"].astype(str))
    )
    labels = sorted(np.unique(training_labels).tolist())

    rf_config = classifier_config["random_forest"]
    classifiers: dict[str, RandomForestClassifier] = {}
    for condition in ("observed_only", "tcn_reconstructed", "complete_sensor_oracle"):
        features = np.concatenate(
            (
                statistical_window_features(training_conditions[condition]),
                statistical_window_features(validation_conditions[condition]),
            )
        )
        classifier = RandomForestClassifier(
            n_estimators=int(rf_config["n_estimators"]),
            max_features=rf_config["max_features"],
            min_samples_leaf=int(rf_config["min_samples_leaf"]),
            class_weight=rf_config["class_weight"],
            n_jobs=int(rf_config["n_jobs"]),
            random_state=random_seed,
        )
        classifier.fit(features, training_labels)
        classifiers[condition] = classifier

    ridge_selection_path = ridge_dir / "selection.json"
    ridge_model_path = ridge_dir / "ridge_temporal_cv.joblib"
    if not ridge_selection_path.is_file():
        raise FileNotFoundError(f"Ridge selection metadata not found: {ridge_selection_path}")
    if not ridge_model_path.is_file():
        raise FileNotFoundError(f"Temporal Ridge model not found: {ridge_model_path}")
    ridge_selection = json.loads(ridge_selection_path.read_text(encoding="utf-8"))
    if ridge_selection.get("selected_model") != "ridge_temporal_cv":
        raise ValueError("The saved classical selection is not temporal Ridge.")
    if ridge_selection["target_columns"] != training["target_columns"].astype(str).tolist():
        raise ValueError("Temporal Ridge target channels do not match the prepared data.")
    ridge_model = joblib.load(ridge_model_path)
    ridge_offsets = tuple(int(value) for value in ridge_selection["temporal_context_offsets"])
    train_target_scale = np.asarray(
        ridge_selection["train_target_scale"], dtype=np.float64
    )

    model_paths = {
        condition: model_destination / f"classifier_{condition}.joblib"
        for condition in classifiers
    }
    if any(path.exists() for path in model_paths.values()):
        raise FileExistsError(
            f"Classifier artifacts already exist under {model_destination}; "
            "use a new artifact directory."
        )

    # Test data is loaded only after feature construction and classifier fitting are frozen.
    test = _read_windows(prepared, "test")
    for key in ("input_columns", "target_columns"):
        if not np.array_equal(training[key], test[key]):
            raise ValueError(f"Test {key} do not match training metadata.")
    if training["X"].shape[1:] != test["X"].shape[1:]:
        raise ValueError("Test window shapes do not match training.")
    test_tcn_predictions = predict_tcn(
        tcn_checkpoint,
        test["X"],
        batch_size=batch_size,
        device_name=device,
        input_columns=test["input_columns"],
        target_columns=test["target_columns"],
    ).astype(np.float32)
    test_conditions = _condition_inputs(test, test_tcn_predictions)
    test_labels = test["activity"].astype(str)
    if not set(test_labels).issubset(set(labels)):
        raise ValueError("Test contains activities absent from training labels.")

    classification_results: dict[str, dict[str, Any]] = {}
    for condition, classifier in classifiers.items():
        prediction = classifier.predict(
            statistical_window_features(test_conditions[condition])
        )
        classification_results[condition] = classification_metrics(
            test_labels,
            prediction,
            labels,
        )
        participant_results = {}
        for participant in sorted(np.unique(test["participant"]).tolist()):
            participant_mask = test["participant"] == participant
            participant_labels = sorted(np.unique(test_labels[participant_mask]).tolist())
            participant_results[participant] = classification_metrics(
                test_labels[participant_mask],
                prediction[participant_mask],
                participant_labels,
            )
        classification_results[condition]["per_participant"] = participant_results
        classification_results[condition]["participant_macro"] = {
            metric: float(
                np.mean(
                    [
                        metrics[metric]
                        for metrics in participant_results.values()
                    ]
                )
            )
            for metric in ("macro_f1", "balanced_accuracy", "accuracy")
        }
        classification_results[condition]["participant_macro_std"] = {
            metric: float(
                np.std(
                    [
                        metrics[metric]
                        for metrics in participant_results.values()
                    ]
                )
            )
            for metric in ("macro_f1", "balanced_accuracy", "accuracy")
        }

    unique_indices = unique_samples(test)
    test_truth = test["y"][unique_indices].astype(np.float64, copy=False)
    test_participants = test["participant"][unique_indices[0]].astype(str)
    test_source_files = test["source_file"][unique_indices[0]].astype(str)
    test_rows = test["row"][unique_indices].astype(np.int64, copy=False)
    test_inputs = test["X"][unique_indices].astype(np.float64, copy=False)
    tcn_truth, tcn_prediction, tcn_participants, _, _ = aggregate_window_predictions(
        test["y"],
        test_tcn_predictions,
        test["source_file"],
        test["row"],
        test["participant"],
        test["activity"],
    )
    tcn_metrics = reconstruction_metrics(
        tcn_truth,
        tcn_prediction,
        test["target_columns"].astype(str),
        train_target_scale,
    )
    tcn_participant_metrics = grouped_reconstruction_metrics(
        tcn_truth,
        tcn_prediction,
        test["target_columns"].astype(str),
        train_target_scale,
        tcn_participants,
    )

    ridge_context = temporal_context_features(
        test_inputs,
        test_source_files,
        test_rows,
        ridge_offsets,
    )
    ridge_prediction = ridge_model.predict(ridge_context)
    ridge_metrics = reconstruction_metrics(
        test_truth,
        ridge_prediction,
        test["target_columns"].astype(str),
        train_target_scale,
    )
    ridge_participant_metrics = grouped_reconstruction_metrics(
        test_truth,
        ridge_prediction,
        test["target_columns"].astype(str),
        train_target_scale,
        test_participants,
    )

    reconstruction_results = {
        "temporal_cnn": {
            "pooled": tcn_metrics,
            "participant_macro": tcn_participant_metrics,
        },
        "temporal_ridge": {
            "pooled": ridge_metrics,
            "participant_macro": ridge_participant_metrics,
        },
    }
    result = {
        "experiment": "downstream_final_test",
        "split": "test",
        "test_participants": sorted(np.unique(test["participant"]).tolist()),
        "test_windows": int(test["X"].shape[0]),
        "test_unique_rows": int(len(test_truth)),
        "test_classes": labels,
        "reconstruction": reconstruction_results,
        "classification_conditions": classification_results,
        "classifier": {
            "family": "RandomForestClassifier",
            "settings": rf_config,
            "window_features": ["mean", "standard_deviation", "minimum", "maximum", "rms"],
            "classifier_training_windows": int(training_labels.size),
            "train_oof_epochs": int(classifier_config["reconstruction_oof_epochs"]),
            "test_not_used_for_model_selection": True,
            "complete_sensor_condition_is_oracle": True,
        },
        "selected_reconstruction_model": "temporal_cnn",
        "ridge_alpha": ridge_selection["ridge_temporal_group_cv"]["selected_alpha"],
    }

    csv_rows: list[dict[str, Any]] = []
    for model_name, model_metrics in reconstruction_results.items():
        _append_reconstruction_rows(
            csv_rows,
            model_name,
            "pooled_rows",
            model_metrics["pooled"],
            len(test_truth),
        )
        macro = model_metrics["participant_macro"]["macro_mean"]
        _append_reconstruction_rows(
            csv_rows,
            model_name,
            "participant_macro_mean",
            macro,
            len(test_truth),
        )
    for condition, metrics in classification_results.items():
        _append_classification_rows(csv_rows, condition, metrics)
        for metric, value in metrics["participant_macro"].items():
            csv_rows.append(
                {
                    "task": "classification",
                    "model": condition,
                    "aggregation": "participant_macro_mean",
                    "group": "test_participants",
                    "scope": "overall",
                    "channel": "",
                    "metric": metric,
                    "value": value,
                    "unit": "score",
                    "samples": len(np.unique(test["participant"])),
                }
            )
        for participant, participant_metrics in metrics["per_participant"].items():
            for metric in ("macro_f1", "balanced_accuracy", "accuracy"):
                csv_rows.append(
                    {
                        "task": "classification",
                        "model": condition,
                        "aggregation": "per_participant",
                        "group": participant,
                        "scope": "overall",
                        "channel": "",
                        "metric": metric,
                        "value": participant_metrics[metric],
                        "unit": "score",
                        "samples": participant_metrics["samples"],
                    }
                )

    result_destination.mkdir(parents=True, exist_ok=True)
    model_destination.mkdir(parents=True, exist_ok=True)
    for condition, classifier in classifiers.items():
        joblib.dump(classifier, model_paths[condition])
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        fields = (
            "task",
            "model",
            "aggregation",
            "group",
            "scope",
            "channel",
            "metric",
            "value",
            "unit",
            "samples",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    _write_confusion_matrices(
        confusion_path,
        labels,
        classification_results,
    )
    result_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result
