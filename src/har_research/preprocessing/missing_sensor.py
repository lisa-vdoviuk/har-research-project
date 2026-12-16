"""Simulate complete IMU loss by withholding all six target columns."""
import numpy as np

from har_research.data.schema import SENSOR_GROUPS, sensor_columns


def sensor_mask(target):
    if target not in SENSOR_GROUPS:
        raise ValueError(f"Unknown sensor: {target}")
    columns = np.array([c for group in SENSOR_GROUPS for c in sensor_columns(group)])
    return columns, np.isin(columns, sensor_columns(target))


def simulate_missing_sensor(values, target):
    columns, hidden = sensor_mask(target)
    if values.shape[-1] != len(columns):
        raise ValueError("Expected 24 canonical channels")
    return values[..., ~hidden], values[..., hidden]
