"""Build local temporal-context features without crossing recording boundaries."""

import numpy as np


def temporal_context_features(
    inputs: np.ndarray,
    source_files: np.ndarray,
    rows: np.ndarray,
    offsets: tuple[int, ...],
) -> np.ndarray:
    """Concatenate nearby sensor inputs, padding boundaries with nearest rows."""
    if inputs.ndim != 2 or rows.shape != (inputs.shape[0],):
        raise ValueError("Inputs and row indices must describe the same samples.")
    if source_files.shape != rows.shape:
        raise ValueError("Source-file metadata must match row indices.")
    if not offsets or 0 not in offsets or len(set(offsets)) != len(offsets):
        raise ValueError("Offsets must be unique and include the current sample (0).")
    if not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("Row indices must be integers.")

    result = np.empty(
        (inputs.shape[0], inputs.shape[1] * len(offsets)),
        dtype=inputs.dtype,
    )
    for source_file in np.unique(source_files):
        positions = np.flatnonzero(source_files == source_file)
        order = np.argsort(rows[positions], kind="stable")
        ordered_positions = positions[order]
        ordered_rows = rows[ordered_positions]
        if np.unique(ordered_rows).size != ordered_rows.size:
            raise ValueError(f"Duplicate row indices found for {source_file}.")

        for offset_index, offset in enumerate(offsets):
            requested_rows = ordered_rows + offset
            insertion = np.searchsorted(ordered_rows, requested_rows)
            right = np.clip(insertion, 0, len(ordered_rows) - 1)
            left = np.clip(insertion - 1, 0, len(ordered_rows) - 1)
            use_right = (
                np.abs(ordered_rows[right] - requested_rows)
                < np.abs(requested_rows - ordered_rows[left])
            )
            nearest = np.where(use_right, right, left)
            start = offset_index * inputs.shape[1]
            stop = start + inputs.shape[1]
            result[ordered_positions, start:stop] = inputs[ordered_positions[nearest]]
    return result
