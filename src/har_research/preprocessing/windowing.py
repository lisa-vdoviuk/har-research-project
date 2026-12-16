"""Window one recording at a time. Indices refer to original CSV data rows."""
import numpy as np


def sample_count(seconds, hz):
    count = seconds * hz
    if not np.isfinite(count) or count < 1 or abs(count - round(count)) > 1e-8:
        raise ValueError("Window and step must be positive whole sample counts")
    return round(count)


def window_indices(length, size, step):
    if not 0 < step <= size:
        raise ValueError("Expected 0 < step <= window size")
    starts = np.arange(0, length - size + 1, step)
    return starts[:, None] + np.arange(size)


def unique_samples(batch):
    """Select the first occurrence of each (recording, row) in covered windows."""
    rows = batch["row"]
    _, ids = np.unique(batch["source_file"], return_inverse=True)
    keys = ids[:, None] * (rows.max() + 1) + rows
    _, first = np.unique(keys, return_index=True)
    return np.unravel_index(np.sort(first), rows.shape)
