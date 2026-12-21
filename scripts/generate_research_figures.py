"""Generate README figures from the saved reconstruction and test results."""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
CONDITION_LABELS = {
    "observed_only": "Observed only",
    "tcn_reconstructed": "TCN reconstructed",
    "complete_sensor_oracle": "Complete-sensor oracle",
}
CONDITION_COLORS = {
    "observed_only": "#3B6FB6",
    "tcn_reconstructed": "#E07A2D",
    "complete_sensor_oracle": "#4A9D7A",
}


def _read_json(filename: str) -> dict[str, Any]:
    path = RESULTS / filename
    if not path.is_file():
        raise FileNotFoundError(f"Experiment result not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_reconstruction_figure(
    ridge_values: list[float],
    tcn_values: list[float],
) -> None:
    labels = ["Validation", "5-fold development CV", "Held-out test"]
    positions = np.arange(len(labels))
    width = 0.34
    fig, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    ridge = axis.bar(
        positions - width / 2,
        ridge_values,
        width,
        label="Temporal Ridge",
        color="#3B6FB6",
    )
    tcn = axis.bar(
        positions + width / 2,
        tcn_values,
        width,
        label="Temporal CNN",
        color="#E07A2D",
    )
    axis.bar_label(ridge, fmt="%.3f", padding=3, fontsize=9)
    axis.bar_label(tcn, fmt="%.3f", padding=3, fontsize=9)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Participant-macro normalized MAE (lower is better)")
    axis.set_ylim(0, 0.75)
    axis.set_title("Right-wrist reconstruction quality by evaluation split")
    axis.legend(frameon=False, loc="upper right")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    fig.savefig(FIGURES / "reconstruction_nmae.png", dpi=220)
    plt.close(fig)


def _save_classification_figure(test: dict[str, Any]) -> None:
    condition_keys = list(CONDITION_LABELS)
    metric_names = ["macro_f1", "participant_macro_f1", "balanced_accuracy"]
    metric_labels = ["Macro-F1", "Participant-macro F1", "Balanced accuracy"]
    positions = np.arange(len(metric_names))
    width = 0.23
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    for index, condition in enumerate(condition_keys):
        metrics = test["classification_conditions"][condition]
        values = [
            metrics["macro_f1"],
            metrics["participant_macro"]["macro_f1"],
            metrics["balanced_accuracy"],
        ]
        bars = axis.bar(
            positions + (index - 1) * width,
            values,
            width,
            label=CONDITION_LABELS[condition],
            color=CONDITION_COLORS[condition],
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set_xticks(positions, metric_labels)
    axis.set_ylabel("Score (higher is better)")
    axis.set_ylim(0, 0.82)
    axis.set_title("Final held-out activity-classification results")
    axis.legend(frameon=False, loc="upper left")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    fig.savefig(FIGURES / "classification_test_metrics.png", dpi=220)
    plt.close(fig)


def _save_participant_figure(test: dict[str, Any]) -> None:
    participants = test["test_participants"]
    condition_keys = list(CONDITION_LABELS)
    positions = np.arange(len(participants))
    width = 0.23
    fig, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for index, condition in enumerate(condition_keys):
        per_participant = test["classification_conditions"][condition][
            "per_participant"
        ]
        values = [
            per_participant[participant]["macro_f1"]
            for participant in participants
        ]
        bars = axis.bar(
            positions + (index - 1) * width,
            values,
            width,
            label=CONDITION_LABELS[condition],
            color=CONDITION_COLORS[condition],
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    axis.set_xticks(positions, participants)
    axis.set_ylabel("Participant macro-F1 (higher is better)")
    axis.set_ylim(0, 1)
    axis.set_title("Activity classification by held-out participant")
    axis.legend(frameon=False, loc="upper left")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    fig.savefig(FIGURES / "classification_participants.png", dpi=220)
    plt.close(fig)


def _save_confusion_figure(test: dict[str, Any]) -> None:
    labels = test["test_classes"]
    condition_keys = list(CONDITION_LABELS)
    fig, axes = plt.subplots(
        1,
        len(condition_keys),
        figsize=(17, 6.5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    image = None
    for axis, condition in zip(axes, condition_keys, strict=True):
        counts = np.asarray(
            test["classification_conditions"][condition]["confusion_matrix"],
            dtype=np.float64,
        )
        row_totals = counts.sum(axis=1, keepdims=True)
        recalls = np.divide(
            counts,
            row_totals,
            out=np.zeros_like(counts),
            where=row_totals > 0,
        )
        image = axis.imshow(recalls, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axis.set_title(CONDITION_LABELS[condition])
        axis.set_xticks(np.arange(len(labels)), labels, rotation=60, ha="right", fontsize=7)
        axis.set_yticks(np.arange(len(labels)), labels, fontsize=7)
        axis.set_xlabel("Predicted activity")
        axis.set_ylabel("True activity")
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.82, label="Per-class recall")
    fig.suptitle("Row-normalized confusion matrices on the held-out test set")
    fig.savefig(FIGURES / "classification_confusion_test.png", dpi=220)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    ridge_validation = _read_json(
        "reconstruction_participant_balanced_v6_validation.json"
    )
    tcn_validation = _read_json("reconstruction_tcn_v7_validation.json")
    cross_validation = _read_json("reconstruction_tcn_cv_v8.json")
    test = _read_json("downstream_final_test.json")

    ridge_values = [
        ridge_validation["participant_balanced_metrics"]["ridge_temporal_cv"][
            "macro_mean"
        ]["all"]["normalized_mae"],
        cross_validation["comparison"][
            "temporal_ridge_participant_macro_normalized_mae"
        ],
        test["reconstruction"]["temporal_ridge"]["participant_macro"]["macro_mean"][
            "all"
        ]["normalized_mae"],
    ]
    tcn_values = [
        tcn_validation["validation_participant_metrics"]["macro_mean"]["all"][
            "normalized_mae"
        ],
        cross_validation["comparison"][
            "temporal_cnn_participant_macro_normalized_mae"
        ],
        test["reconstruction"]["temporal_cnn"]["participant_macro"]["macro_mean"][
            "all"
        ]["normalized_mae"],
    ]
    _save_reconstruction_figure(ridge_values, tcn_values)
    _save_classification_figure(test)
    _save_participant_figure(test)
    _save_confusion_figure(test)
    print(f"Generated README figures in {FIGURES}")


if __name__ == "__main__":
    main()
