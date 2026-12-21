"""Window-level statistical features for lightweight activity classifiers."""

import numpy as np


def statistical_window_features(windows: np.ndarray) -> np.ndarray:
    """Summarize each (window, time, channel) signal with five fixed statistics."""
    if windows.ndim != 3 or windows.shape[0] == 0 or windows.shape[1] == 0:
        raise ValueError("Expected windows with shape (windows, time, channels).")
    if not np.isfinite(windows).all():
        raise ValueError("Classifier inputs must contain only finite values.")

    values = windows.astype(np.float64, copy=False)
    statistics = (
        np.mean(values, axis=1),
        np.std(values, axis=1),
        np.min(values, axis=1),
        np.max(values, axis=1),
        np.sqrt(np.mean(np.square(values), axis=1)),
    )
    return np.concatenate(statistics, axis=1)
