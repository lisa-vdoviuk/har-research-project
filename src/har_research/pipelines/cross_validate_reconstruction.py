"""Compare temporal Ridge and TCN with participant-grouped cross-validation."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from har_research.evaluation.reconstruction import grouped_reconstruction_metrics
from har_research.pipelines.train_tcn import _read_windows, train_tcn_splits
from har_research.preprocessing.temporal import temporal_context_features
from har_research.preprocessing.windowing import unique_samples
from har_research.reconstruction.baselines import build_scaled_ridge


def _unique_rows(windows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    indices = unique_samples(windows)
    return {
        "X": windows["X"][indices].astype(np.float64, copy=False),
        "y": windows["y"][indices].astype(np.float64, copy=False),
        "participant": windows["participant"][indices[0]].astype(str),
        "activity": windows["activity"][indices[0]].astype(str),
        "source_file": windows["source_file"][indices[0]].astype(str),
        "row": windows["row"][indices].astype(np.int64, copy=False),
    }


def _subset_windows(
    windows: dict[str, np.ndarray],
    selected: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        key: value if key in ("input_columns", "target_columns") else value[selected]
        for key, value in windows.items()
    }


def _write_results(
    output_dir: Path,
    result: dict[str, Any],
    csv_rows: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "reconstruction_tcn_cv_v8.json"
    json_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    csv_path = output_dir / "reconstruction_tcn_cv_v8.csv"
    fields = (
        "experiment",
        "model",
        "alpha",
        "aggregation",
        "fold",
        "group",
        "participant_count",
        "samples",
        "metric",
        "value",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)


def cross_validate_reconstruction(
    prepared_dir: str | Path,
    output_dir: str | Path,
    reconstruction_config: dict[str, Any],
    tcn_config: dict[str, Any],
    random_seed: int,
    requested_folds: int = 5,
    oof_output_path: str | Path | None = None,
    oof_epochs: int = 29,
) -> dict[str, Any]:
    """Run paired participant folds using only the prepared training archive."""
    windows = _read_windows(Path(prepared_dir), "train")
    participants = np.unique(windows["participant"].astype(str))
    folds = min(int(requested_folds), len(participants))
    if folds < 2:
        raise ValueError("At least two participants are required for grouped CV.")
    if oof_output_path is not None and oof_epochs < 1:
        raise ValueError("OOF training epochs must be positive.")

    alpha_candidates = [
        float(alpha) for alpha in reconstruction_config["ridge_alpha_candidates"]
    ]
    if not alpha_candidates or any(
        not np.isfinite(alpha) or alpha <= 0 for alpha in alpha_candidates
    ):
        raise ValueError("Ridge alpha candidates must be finite positive numbers.")
    offsets = tuple(
        int(offset) for offset in reconstruction_config["context_offsets"]
    )
    if not offsets or 0 not in offsets or len(set(offsets)) != len(offsets):
        raise ValueError("Temporal context offsets must be unique and include zero.")

    rows = _unique_rows(windows)
    if set(rows["participant"]) != set(participants):
        raise ValueError("Window and unique-row participant metadata do not match.")

    splitter = GroupKFold(n_splits=folds)
    fold_indices = list(splitter.split(participants, groups=participants))
    alpha_scores: dict[float, dict[str, float]] = {
        alpha: {} for alpha in alpha_candidates
    }
    fold_tcn: list[dict[str, Any]] = []
    fold_participants: list[dict[str, list[str]]] = []
    fold_samples: list[dict[str, int]] = []

    for fold_number, (train_group_indices, validation_group_indices) in enumerate(
        fold_indices, start=1
    ):
        train_participants = participants[train_group_indices]
        validation_participants = participants[validation_group_indices]
        if set(train_participants) & set(validation_participants):
            raise RuntimeError("Participant leakage detected between CV partitions.")

        train_window_mask = np.isin(windows["participant"], train_participants)
        validation_window_mask = np.isin(
            windows["participant"], validation_participants
        )
        train_window_data = _subset_windows(windows, train_window_mask)
        validation_window_data = _subset_windows(windows, validation_window_mask)
        tcn_result = train_tcn_splits(
            train_window_data,
            validation_window_data,
            tcn_config,
            random_seed + fold_number - 1,
        )
        tcn_groups = tcn_result["validation_participant_metrics"]["groups"]
        expected_validation = set(validation_participants.tolist())
        if set(tcn_groups) != expected_validation:
            raise ValueError("TCN validation metrics do not match held-out participants.")
        fold_tcn.append(
            {
                "fold": fold_number,
                "best_epoch": tcn_result["best_epoch"],
                "epochs_trained": tcn_result["epochs_trained"],
                "participant_macro_normalized_mae": tcn_result[
                    "validation_participant_metrics"
                ]["macro_mean"]["all"]["normalized_mae"],
                "participants": {
                    participant: metrics["all"]["normalized_mae"]
                    for participant, metrics in tcn_groups.items()
                },
                "validation_rows_per_participant": tcn_result[
                    "validation_participant_metrics"
                ]["samples_per_group"],
            }
        )

        train_row_mask = np.isin(rows["participant"], train_participants)
        validation_row_mask = np.isin(rows["participant"], validation_participants)
        train_x = rows["X"][train_row_mask]
        train_y = rows["y"][train_row_mask]
        validation_x = rows["X"][validation_row_mask]
        validation_y = rows["y"][validation_row_mask]
        train_context = temporal_context_features(
            train_x,
            rows["source_file"][train_row_mask],
            rows["row"][train_row_mask],
            offsets,
        )
        validation_context = temporal_context_features(
            validation_x,
            rows["source_file"][validation_row_mask],
            rows["row"][validation_row_mask],
            offsets,
        )
        train_scale = np.std(train_y, axis=0)
        for alpha in alpha_candidates:
            model = build_scaled_ridge(alpha)
            model.fit(train_context, train_y)
            prediction = model.predict(validation_context)
            metrics = grouped_reconstruction_metrics(
                validation_y,
                prediction,
                windows["target_columns"].astype(str),
                train_scale,
                rows["participant"][validation_row_mask],
            )
            for participant, participant_metrics in metrics["groups"].items():
                alpha_scores[alpha][participant] = participant_metrics["all"][
                    "normalized_mae"
                ]

        fold_participants.append(
            {
                "train": train_participants.tolist(),
                "validation": validation_participants.tolist(),
            }
        )
        fold_samples.append(
            {
                participant: int(
                    np.count_nonzero(
                        rows["participant"][validation_row_mask] == participant
                    )
                )
                for participant in validation_participants
            }
        )

    alpha_results = []
    for alpha in alpha_candidates:
        scores_by_participant = alpha_scores[alpha]
        if set(scores_by_participant) != set(participants):
            raise RuntimeError("Ridge CV did not score every participant exactly once.")
        alpha_results.append(
            {
                "alpha": alpha,
                "participant_macro_normalized_mae": float(
                    np.mean(list(scores_by_participant.values()))
                ),
                "fold_scores": [
                    float(
                        np.mean(
                            [
                                scores_by_participant[participant]
                                for participant in fold["validation"]
                            ]
                        )
                    )
                    for fold in fold_participants
                ],
                "participant_scores": scores_by_participant,
            }
        )
    selected_ridge = min(
        alpha_results, key=lambda item: item["participant_macro_normalized_mae"]
    )
    selected_alpha = selected_ridge["alpha"]

    if oof_output_path is not None:
        oof_predictions = np.empty_like(windows["y"], dtype=np.float32)
        oof_fold = np.zeros(windows["X"].shape[0], dtype=np.int16)
        assigned = np.zeros(windows["X"].shape[0], dtype=bool)
        for fold_number, fold in enumerate(fold_participants, start=1):
            train_window_mask = np.isin(
                windows["participant"], fold["train"]
            )
            validation_window_mask = np.isin(
                windows["participant"], fold["validation"]
            )
            oof_result = train_tcn_splits(
                _subset_windows(windows, train_window_mask),
                _subset_windows(windows, validation_window_mask),
                tcn_config,
                random_seed + fold_number - 1,
                fixed_epochs=oof_epochs,
                include_validation_predictions=True,
            )
            if assigned[validation_window_mask].any():
                raise RuntimeError("A training window received multiple OOF predictions.")
            predictions = oof_result["_validation_predictions"]
            if predictions.shape != windows["y"][validation_window_mask].shape:
                raise ValueError("OOF predictions do not match held-out training windows.")
            oof_predictions[validation_window_mask] = predictions
            oof_fold[validation_window_mask] = fold_number
            assigned[validation_window_mask] = True
        if not assigned.all() or not np.isfinite(oof_predictions).all():
            raise RuntimeError("OOF predictions are incomplete or non-finite.")
        oof_path = Path(oof_output_path)
        oof_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            oof_path,
            predicted_y=oof_predictions,
            participant=windows["participant"],
            activity=windows["activity"],
            source_file=windows["source_file"],
            row=windows["row"],
            target_columns=windows["target_columns"],
            fold=oof_fold,
            training_epochs=np.asarray(oof_epochs),
        )

    tcn_participant_scores = {
        participant: score
        for fold in fold_tcn
        for participant, score in fold["participants"].items()
    }
    ridge_participant_scores = selected_ridge["participant_scores"]
    if (
        set(tcn_participant_scores) != set(participants)
        or set(ridge_participant_scores) != set(participants)
    ):
        raise RuntimeError("CV results do not contain exactly one score per participant.")

    rows_for_csv: list[dict[str, Any]] = []

    def add_csv_row(
        model_name: str,
        alpha: float | None,
        aggregation: str,
        fold: int | str,
        group: str,
        participant_count: int,
        sample_count: int,
        value: float,
    ) -> None:
        rows_for_csv.append(
            {
                "experiment": "reconstruction_tcn_cv_v8",
                "model": model_name,
                "alpha": "" if alpha is None else alpha,
                "aggregation": aggregation,
                "fold": fold,
                "group": group,
                "participant_count": participant_count,
                "samples": sample_count,
                "metric": "normalized_mae",
                "value": value,
            }
        )

    for alpha_result in alpha_results:
        for fold_number, score in enumerate(alpha_result["fold_scores"], start=1):
            add_csv_row(
                "temporal_ridge",
                alpha_result["alpha"],
                "fold_participant_macro",
                fold_number,
                "validation_participants",
                len(fold_participants[fold_number - 1]["validation"]),
                sum(fold_samples[fold_number - 1].values()),
                score,
            )
        for participant, score in alpha_result["participant_scores"].items():
            add_csv_row(
                "temporal_ridge",
                alpha_result["alpha"],
                "out_of_fold_participant",
                "",
                participant,
                1,
                sum(
                    fold_samples[index][participant]
                    for index, fold in enumerate(fold_participants)
                    if participant in fold["validation"]
                ),
                score,
            )

    for fold_number, fold in enumerate(fold_tcn, start=1):
        validation_people = fold_participants[fold_number - 1]["validation"]
        add_csv_row(
            "temporal_cnn",
            None,
            "fold_participant_macro",
            fold_number,
            "validation_participants",
            len(validation_people),
            sum(fold_samples[fold_number - 1].values()),
            fold["participant_macro_normalized_mae"],
        )
        for participant, score in fold["participants"].items():
            add_csv_row(
                "temporal_cnn",
                None,
                "out_of_fold_participant",
                fold_number,
                participant,
                1,
                fold_samples[fold_number - 1][participant],
                score,
            )

    tcn_values = list(tcn_participant_scores.values())
    ridge_values = list(ridge_participant_scores.values())
    result = {
        "experiment": "reconstruction_tcn_cv_v8",
        "split_source": "train archive only",
        "selection_metric": "equal-participant mean of all-channel normalized MAE",
        "folds": folds,
        "participants": participants.tolist(),
        "ridge_alpha_candidates": alpha_results,
        "selected_ridge_alpha": selected_alpha,
        "temporal_cnn_config": tcn_config,
        "oof_predictions_path": (
            str(Path(oof_output_path)) if oof_output_path is not None else None
        ),
        "oof_training_epochs": oof_epochs if oof_output_path is not None else None,
        "fold_assignments": [
            {
                "fold": index,
                "train_participants": fold["train"],
                "validation_participants": fold["validation"],
            }
            for index, fold in enumerate(fold_participants, start=1)
        ],
        "temporal_cnn_folds": fold_tcn,
        "comparison": {
            "temporal_cnn_participant_macro_normalized_mae": float(
                np.mean(tcn_values)
            ),
            "temporal_cnn_participant_std": float(np.std(tcn_values)),
            "temporal_ridge_participant_macro_normalized_mae": float(
                np.mean(ridge_values)
            ),
            "temporal_ridge_participant_std": float(np.std(ridge_values)),
            "tcn_minus_ridge_normalized_mae": float(
                np.mean(tcn_values) - np.mean(ridge_values)
            ),
            "tcn_improvement_percent": float(
                100 * (np.mean(ridge_values) - np.mean(tcn_values)) / np.mean(ridge_values)
            ),
            "participant_scores": {
                participant: {
                    "temporal_cnn": tcn_participant_scores[participant],
                    "temporal_ridge": ridge_participant_scores[participant],
                }
                for participant in participants
            },
        },
        "interpretation_note": (
            "Development CV model-selection scores: each held-out fold selects "
            "the TCN checkpoint and Ridge alpha using that fold's participants. "
            "Use the untouched test split only once after model settings are frozen."
        ),
    }
    _write_results(Path(output_dir), result, rows_for_csv)
    return result
