"""Load sensor recordings into the project's canonical column order."""

from pathlib import Path

import pandas as pd

from har_research.data.schema import SENSOR_GROUPS, TIME_COLUMN, sensor_columns

CANONICAL_SENSOR_COLUMNS = (
    TIME_COLUMN,
    *(column for group in SENSOR_GROUPS for column in sensor_columns(group)),
)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load one sensor CSV with canonical column order and numeric values.

    Blank sensor readings remain NaN. Timestamps and sampling intervals are
    preserved; this function does not interpolate, normalize, or resample.
    """
    frame = pd.read_csv(path)
    missing_columns = [
        column for column in CANONICAL_SENSOR_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")

    canonical = frame.loc[:, CANONICAL_SENSOR_COLUMNS].copy()
    for column in CANONICAL_SENSOR_COLUMNS:
        canonical[column] = pd.to_numeric(canonical[column], errors="raise")
    return canonical.astype("float64")
