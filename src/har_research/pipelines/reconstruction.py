"""Train reconstruction baselines and evaluate the validation-selected model."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from har_research.evaluation.reconstruction import (
    grouped_reconstruction_metrics,
    reconstruction_metrics,
)
from har_research.preprocessing.temporal import temporal_context_features
from har_research.preprocessing.windowing import unique_samples
from har_research.reconstruction.baselines import build_baselines, build_scaled_ridge


def _load_unique_rows(
    prepared_dir: Path,
    split_name: str,
    require_targets: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load each covered recording row once from a prepared split archive."""
    archive_path = prepared_dir / f"{split_name}.npz"
    if not archive_path.is_file():
        raise FileNotFoundError(f"Prepared split archive not found: {archive_path}")

    with np.load(archive_path, allow_pickle=False) as archive:
        if "X" not in archive.files:
            raise ValueError(f"{archive_path} has no X array.")
        if require_targets and "y" not in archive.files:
            raise ValueError(f"{archive_path} has no y array.")
        for key in (
            "source_file",
            "row",
            "input_columns",
            "target_columns",
            "participant",
            "activity",
        ):
            if key not in archive.files:
                raise ValueError(f"{archive_path} is missing required array {key!r}.")

        indices = unique_samples(archive)
        inputs = archive["X"][indices].astype(np.float64, copy=False)
        targets = (
            archive["y"][indices].astype(np.float64, copy=False)
            if "y" in archive.files
            else None
        )
        input_columns = archive["input_columns"].astype(str)
        target_columns = archive["target_columns"].astype(str)
        participants = archive["participant"][indices[0]].astype(str)
        activities = archive["activity"][indices[0]].astype(str)
        source_files = archive["source_file"][indices[0]].astype(str)
        rows = archive["row"][indices].astype(np.int64, copy=False)

    if inputs.ndim != 2 or inputs.shape[0] == 0:
        raise ValueError(f"{archive_path} contains no usable pointwise inputs.")
    if targets is not None and (
        targets.ndim != 2 or targets.shape[0] != inputs.shape[0]
    ):
        raise ValueError(f"{archive_path} has incompatible X and y arrays.")
    if not np.isfinite(inputs).all():
        raise ValueError(f"{archive_path} contains non-finite model inputs.")
    if targets is not None and not np.isfinite(targets).all():
        raise ValueError(f"{archive_path} contains non-finite targets.")
    if inputs.shape[1] != len(input_columns):
        raise ValueError(f"{archive_path} input column metadata does not match X.")
    if participants.shape != (inputs.shape[0],):
        raise ValueError(f"{archive_path} participant metadata does not match X.")
    if activities.shape != (inputs.shape[0],):
        raise ValueError(f"{archive_path} activity metadata does not match X.")
    if source_files.shape != (inputs.shape[0],) or rows.shape != (inputs.shape[0],):
        raise ValueError(f"{archive_path} recording-row metadata does not match X.")
    if targets is not None and targets.shape[1] != len(target_columns):
        raise ValueError(f"{archive_path} target column metadata does not match y.")
    return (
        inputs,
        targets,
        input_columns,
        target_columns,
        participants,
        activities,
        source_files,
        rows,
    )


def _select_ridge_alpha(
    inputs: np.ndarray,
    targets: np.ndarray,
    participants: np.ndarray,
    target_columns: np.ndarray,
    candidates: list[float],
    requested_folds: int,
) -> dict[str, Any]:
    """Choose Ridge regularization with participant-grouped CV on training rows."""
    groups = np.unique(participants)
    folds = min(requested_folds, len(groups))
    if folds < 2:
        raise ValueError("At least two training participants are required for grouped CV.")
    if not candidates or any(not np.isfinite(alpha) or alpha <= 0 for alpha in candidates):
        raise ValueError("Ridge alpha candidates must be finite positive numbers.")

    cross_validator = GroupKFold(n_splits=folds)
    candidate_results = []
    for alpha in candidates:
        fold_scores = []
        for fit_indices, heldout_indices in cross_validator.split(inputs, targets, participants):
            model = build_scaled_ridge(alpha)
            model.fit(inputs[fit_indices], targets[fit_indices])
            predictions = model.predict(inputs[heldout_indices])
            fold_metrics = grouped_reconstruction_metrics(
                targets[heldout_indices],
                predictions,
                target_columns,
                np.std(targets[fit_indices], axis=0),
                participants[heldout_indices],
            )
            fold_scores.append(
                fold_metrics["macro_mean"]["all"]["normalized_mae"]
            )
        candidate_results.append(
            {
                "alpha": float(alpha),
                "fold_participant_macro_normalized_mae": fold_scores,
                "mean_normalized_mae": float(np.mean(fold_scores)),
            }
        )

    selected = min(candidate_results, key=lambda result: result["mean_normalized_mae"])
    return {
        "folds": folds,
        "participants": int(len(groups)),
        "score_metric": "mean participant-level all-channel normalized_mae",
        "selected_alpha": selected["alpha"],
        "candidates": candidate_results,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def train_and_select(
    prepared_dir: str | Path,
    output_dir: str | Path,
    config: dict[str, Any],
    random_seed: int,
) -> dict[str, Any]:
    """Fit baselines on unique training rows and select by validation error."""
    prepared_path = Path(prepared_dir)
    destination = Path(output_dir)
    if (destination / "test_metrics.json").exists():
        raise FileExistsError(
            f"Final test results already exist in {destination}. "
            "Use a new model output directory for another experiment."
        )
    (
        train_x,
        train_y,
        train_inputs,
        train_targets,
        train_participants,
        _,
        train_source_files,
        train_rows,
    ) = _load_unique_rows(prepared_path, "train")
    (
        validation_x,
        validation_y,
        validation_inputs,
        validation_targets,
        validation_participants,
        validation_activities,
        validation_source_files,
        validation_rows,
    ) = _load_unique_rows(prepared_path, "validation")
    if train_y is None or validation_y is None:
        raise ValueError("Train and validation archives must include target arrays.")
    if not np.array_equal(train_inputs, validation_inputs):
        raise ValueError("Train and validation input columns do not match.")
    if not np.array_equal(train_targets, validation_targets):
        raise ValueError("Train and validation target columns do not match.")

    train_scale = np.std(train_y, axis=0)
    ridge_cv = _select_ridge_alpha(
        train_x,
        train_y,
        train_participants,
        train_targets,
        [float(alpha) for alpha in config["ridge_alpha_candidates"]],
        int(config["group_cv_folds"]),
    )
    context_offsets = tuple(int(offset) for offset in config["context_offsets"])
    train_context_x = temporal_context_features(
        train_x, train_source_files, train_rows, context_offsets
    )
    validation_context_x = temporal_context_features(
        validation_x,
        validation_source_files,
        validation_rows,
        context_offsets,
    )
    temporal_ridge_cv = _select_ridge_alpha(
        train_context_x,
        train_y,
        train_participants,
        train_targets,
        [float(alpha) for alpha in config["ridge_alpha_candidates"]],
        int(config["group_cv_folds"]),
    )
    models = build_baselines(
        config, random_seed, tuned_ridge_alpha=ridge_cv["selected_alpha"]
    )
    models["ridge_temporal_cv"] = build_scaled_ridge(
        temporal_ridge_cv["selected_alpha"]
    )
    validation_results: dict[str, Any] = {}
    validation_participant_results: dict[str, Any] = {}
    validation_activity_results: dict[str, Any] = {}
    destination.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        if model_name == "ridge_temporal_cv":
            model.fit(train_context_x, train_y)
            predictions = model.predict(validation_context_x)
        else:
            model.fit(train_x, train_y)
            predictions = model.predict(validation_x)
        metrics = reconstruction_metrics(
            validation_y, predictions, validation_targets, train_scale
        )
        validation_results[model_name] = metrics
        validation_participant_results[model_name] = grouped_reconstruction_metrics(
            validation_y,
            predictions,
            validation_targets,
            train_scale,
            validation_participants,
        )
        validation_activity_results[model_name] = grouped_reconstruction_metrics(
            validation_y,
            predictions,
            validation_targets,
            train_scale,
            validation_activities,
        )
        joblib.dump(model, destination / f"{model_name}.joblib")

    selected_model = min(
        validation_results,
        key=lambda name: validation_participant_results[name]["macro_mean"]["all"][
            "normalized_mae"
        ],
    )
    selection = {
        "selected_model": selected_model,
        "selection_metric": "validation participant-macro all-channel normalized_mae",
        "training_rows": int(train_x.shape[0]),
        "validation_rows": int(validation_x.shape[0]),
        "input_columns": train_inputs.tolist(),
        "target_columns": train_targets.tolist(),
        "train_target_scale": train_scale.tolist(),
        "ridge_group_cv": ridge_cv,
        "ridge_temporal_group_cv": temporal_ridge_cv,
        "temporal_context_offsets": list(context_offsets),
        "feature_dimensions": {
            "pointwise": int(train_x.shape[1]),
            "temporal": int(train_context_x.shape[1]),
        },
        "validation_metrics": validation_results,
        "validation_participant_metrics": validation_participant_results,
        "validation_activity_metrics": validation_activity_results,
    }
    _write_json(destination / "selection.json", selection)
    return selection


def evaluate_selected_test(
    prepared_dir: str | Path,
    model_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate the validation-selected model on test exactly as a final step."""
    destination = Path(model_dir)
    result_path = destination / "test_metrics.json"
    if result_path.exists():
        raise FileExistsError(
            f"Final test results already exist: {result_path}. "
            "Use a new model output directory for another experiment."
        )
    selection_path = destination / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(
            f"Run validation model selection before final test evaluation: {selection_path}"
        )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model_name = selection["selected_model"]
    model_path = destination / f"{model_name}.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Selected model artifact not found: {model_path}")

    (
        test_x,
        test_y,
        test_inputs,
        test_targets,
        _,
        _,
        test_source_files,
        test_rows,
    ) = _load_unique_rows(Path(prepared_dir), "test")
    if test_y is None:
        raise ValueError("The test archive must include target arrays.")
    if test_inputs.tolist() != selection["input_columns"]:
        raise ValueError("Test input columns do not match the selected experiment.")
    if test_targets.tolist() != selection["target_columns"]:
        raise ValueError("Test target columns do not match the selected experiment.")

    model = joblib.load(model_path)
    if model_name == "ridge_temporal_cv":
        test_x = temporal_context_features(
            test_x,
            test_source_files,
            test_rows,
            tuple(selection["temporal_context_offsets"]),
        )
    predictions = model.predict(test_x)
    metrics = reconstruction_metrics(
        test_y,
        predictions,
        test_targets,
        np.asarray(selection["train_target_scale"], dtype=np.float64),
    )
    result = {
        "model": model_name,
        "selection_metric": selection["selection_metric"],
        "test_rows": int(test_x.shape[0]),
        "metrics": metrics,
    }
    _write_json(result_path, result)
    return result
