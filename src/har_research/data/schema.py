"""Canonical sensor schema used throughout the project."""

TIME_COLUMN = "time_s"

SENSOR_GROUPS = {
    "left_wrist": ("left_wrist_acc", "left_wrist_gyro"),
    "right_wrist": ("right_wrist_acc", "right_wrist_gyro"),
    "torso": ("torso_acc", "torso_gyro"),
    "right_thigh": ("right_thigh_acc", "right_thigh_gyro"),
}

AXES = ("x", "y", "z")
ACCELEROMETER_UNIT = "g"
GYROSCOPE_UNIT = "dps"


def sensor_columns(sensor_group: str) -> tuple[str, ...]:
    """Return the six accelerometer/gyroscope columns for a sensor group."""
    prefixes = SENSOR_GROUPS[sensor_group]
    return tuple(
        f"{prefix}_{axis}_{unit}"
        for prefix, unit in (
            (prefixes[0], ACCELEROMETER_UNIT),
            (prefixes[1], GYROSCOPE_UNIT),
        )
        for axis in AXES
    )
