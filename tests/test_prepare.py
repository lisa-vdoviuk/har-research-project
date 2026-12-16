from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from har_research.data.loader import CANONICAL_SENSOR_COLUMNS
from har_research.data.schema import SENSOR_GROUPS, sensor_columns
from har_research.pipelines.prepare_data import prepare
from har_research.preprocessing.missing_sensor import simulate_missing_sensor
from har_research.preprocessing.windowing import unique_samples, window_indices


@pytest.mark.parametrize("target", SENSOR_GROUPS)
def test_hidden_channels(target):
    data = np.arange(24)[None, :]
    x, y = simulate_missing_sensor(data, target)
    expected = [CANONICAL_SENSOR_COLUMNS.index(c) - 1 for c in sensor_columns(target)]
    assert y.tolist() == [expected]
    assert x.shape == (1, 18)
    assert not np.intersect1d(x, y).size
    y[:] = -1
    assert data.min() == 0


def test_window_bounds():
    assert window_indices(49, 50, 25).shape == (0, 50)
    assert window_indices(76, 50, 25)[:, -1].tolist() == [49, 74]
    with pytest.raises(ValueError):
        window_indices(100, 50, 0)


def test_pipeline(tmp_path):
    folder = tmp_path / "activity" / "walking"
    folder.mkdir(parents=True)
    for i in range(1, 7):
        values = np.full((75, 25), float(i))
        values[:, 0] = np.arange(75) / 50
        if i == 4:
            values[:, 7:13] = np.nan
        path = folder / f"20261117_P0{i}_S01_SC01_walking_0.00_1.50.csv"
        pd.DataFrame(values, columns=CANONICAL_SENSOR_COLUMNS).to_csv(path, index=False)
    config = yaml.safe_load(Path("configs/baseline.yaml").read_text())
    config.update(data_root=str(tmp_path), output_root=str(tmp_path), standardize_inputs=True)
    with pytest.raises(ValueError, match="No usable windows"):
        prepare(dict(config, random_seed=0))
    report = prepare(config)
    seen = set()
    for name in ("train", "validation", "test", "natural"):
        with np.load(tmp_path / "right_wrist" / f"{name}.npz") as batch:
            people = set(batch["participant"])
            assert not seen.intersection(people)
            seen.update(people)
            assert ("y" in batch.files) == (name != "natural")
            assert len(unique_samples(batch)[0]) == 75 * len(people)
            if name == "train":
                np.testing.assert_allclose(batch["X"].mean(), 0, atol=1e-10)
            assert report["windows"][name] == 2 * len(people)
    values[2, 0] = 0
    pd.DataFrame(values, columns=CANONICAL_SENSOR_COLUMNS).to_csv(path, index=False)
    with pytest.raises(ValueError, match="time grid"):
        prepare(config)
