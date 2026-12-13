from har_research.data.schema import sensor_columns


def test_sensor_group_has_six_channels() -> None:
    assert len(sensor_columns("right_wrist")) == 6
