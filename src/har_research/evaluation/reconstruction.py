"""Unit-aware metrics for pointwise sensor reconstruction."""

from collections.abc import Sequence

import numpy as np


def _channel_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    scale: float,
) -> dict[str, float | None]:
    error = prediction - truth
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    variance = float(np.sum(np.square(truth - np.mean(truth))))
    r2 = (
        float(1 - np.sum(np.square(error)) / variance)
        if variance > 0
        else None
    )
    truth_std = float(np.std(truth))
    prediction_std = float(np.std(prediction))
    correlation = (
        float(np.corrcoef(truth, prediction)[0, 1])
        if truth_std > 0 and prediction_std > 0
        else None
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "normalized_mae": mae / scale,
        "r2": r2,
        "correlation": correlation,
    }


def _mean_metric(
    channel_metrics: list[dict[str, float | None]],
    metric: str,
) -> float | None:
    values = [
        item[metric]
        for item in channel_metrics
        if item[metric] is not None
    ]
    return float(np.mean(values)) if values else None


def reconstruction_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    target_columns: Sequence[str],
    train_scale: np.ndarray,
) -> dict[str, dict[str, float | None]]:
    """Return per-channel and equally weighted sensor-group error metrics.

    The aggregate selection metric is the mean of per-channel MAE values
    normalized by each channel's training standard deviation. This prevents
    gyroscope units or large-variance channels from dominating model selection.
    """
    if truth.ndim != 2 or prediction.shape != truth.shape:
        raise ValueError("Expected matching two-dimensional truth and predictions.")
    if truth.shape[1] != len(target_columns) or train_scale.shape != (truth.shape[1],):
        raise ValueError("Target columns and training scales must match the data.")
    if truth.shape[0] == 0:
        raise ValueError("Cannot evaluate an empty target array.")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Truth and predictions must contain only finite values.")

    scales = np.where(np.isfinite(train_scale) & (train_scale > 0), train_scale, 1.0)
    per_channel = {
        column: _channel_metrics(truth[:, index], prediction[:, index], float(scales[index]))
        for index, column in enumerate(target_columns)
    }

    result: dict[str, dict[str, float | None]] = {"per_channel": per_channel}
    for group, selector in (
        ("accelerometer", "_acc_"),
        ("gyroscope", "_gyro_"),
        ("all", ""),
    ):
        selected = [
            metrics
            for column, metrics in per_channel.items()
            if not selector or selector in column
        ]
        if not selected:
            raise ValueError(f"No target columns found for {group} metrics.")
        result[group] = {
            metric: _mean_metric(selected, metric)
            for metric in ("mae", "rmse", "normalized_mae", "r2", "correlation")
        }
    return result
