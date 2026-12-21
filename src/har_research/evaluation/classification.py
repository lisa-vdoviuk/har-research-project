"""Metrics for held-out activity-classification experiments."""

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def classification_metrics(
    truth: Sequence[str],
    prediction: Sequence[str],
    labels: Sequence[str],
) -> dict[str, object]:
    """Return aggregate scores, per-class scores, and a labeled confusion matrix."""
    truth_values = np.asarray(truth, dtype=str)
    prediction_values = np.asarray(prediction, dtype=str)
    label_values = np.asarray(labels, dtype=str)
    if truth_values.ndim != 1 or truth_values.size == 0:
        raise ValueError("Classification truth must be a non-empty one-dimensional array.")
    if prediction_values.shape != truth_values.shape:
        raise ValueError("Classification predictions must match truth shape.")
    if label_values.ndim != 1 or label_values.size == 0:
        raise ValueError("At least one class label is required.")
    if len(set(label_values)) != len(label_values):
        raise ValueError("Class labels must be unique.")
    if not set(truth_values).issubset(set(label_values)):
        raise ValueError("Truth contains class labels absent from the training set.")
    if not set(prediction_values).issubset(set(label_values)):
        raise ValueError("Predictions contain unknown class labels.")

    precision, recall, f1, support = precision_recall_fscore_support(
        truth_values,
        prediction_values,
        labels=label_values,
        zero_division=0,
    )
    return {
        "samples": int(truth_values.size),
        "accuracy": float(accuracy_score(truth_values, prediction_values)),
        "macro_f1": float(
            f1_score(
                truth_values,
                prediction_values,
                labels=label_values,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(truth_values, prediction_values)
        ),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(label_values)
        },
        "confusion_matrix": confusion_matrix(
            truth_values,
            prediction_values,
            labels=label_values,
        ).tolist(),
    }
