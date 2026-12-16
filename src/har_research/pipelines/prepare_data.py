"""Build supervised batches and keep real sensor loss separate."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from har_research.data.audit import parse_activity_filename
from har_research.data.loader import load_csv
from har_research.data.splits import build_subject_splits
from har_research.preprocessing.missing_sensor import sensor_mask, simulate_missing_sensor
from har_research.preprocessing.windowing import sample_count, unique_samples, window_indices


def prepare(config):
    root = Path(config["data_root"])
    target = config["target_sensor"]
    columns, hidden = sensor_mask(target)
    hz = config["sampling_hz"]
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("Invalid sampling rate")
    size, step = (sample_count(config["window"][key], hz)
                  for key in ("size_seconds", "step_seconds"))
    records = []
    for path in sorted((root / "activity").glob("*/*.csv")):
        meta = parse_activity_filename(path.name)
        if not meta or meta["activity"] != path.parent.name or meta["end"] < meta["start"]:
            raise ValueError(f"Invalid clip name or activity: {path}")
        records.append((path, meta))
    if not records:
        raise FileNotFoundError(f"No activity CSV files under {root.resolve()}")
    names = ("train", "validation", "test")
    splits = build_subject_splits(
        [meta["participant"] for _, meta in records], seed=config["random_seed"],
        fractions=tuple(config["split"][name + "_fraction"] for name in names),
    )
    membership = {p: name for name, subjects in splits.items() for p in subjects}
    report = dict(config=config, subjects=splits, clips=[], windows={})
    chunks = defaultdict(list)
    for path, meta in records:
        data = load_csv(path).to_numpy()
        time = data[:, 0]
        if (not len(time) or not np.isfinite(time).all()
                or not np.allclose(np.diff(time), 1 / hz, atol=1e-7, rtol=0)):
            raise ValueError(f"Invalid time grid: {path}")
        x, y = simulate_missing_sensor(data[:, 1:], target)
        split = membership[meta["participant"]]
        info = dict(file=path.relative_to(root).as_posix(), split=split, rows=len(time))
        report["clips"].append(info)
        if not np.isfinite(x).all():
            info["status"] = "incomplete_inputs"
            continue
        if np.isnan(y).all():
            split = "natural"
        elif not np.isfinite(y).all():
            info["status"] = "incomplete_target"
            continue
        idx = window_indices(len(time), size, step)
        info.update(status=split, windows=len(idx))
        if not len(idx):
            info.update(status="too_short", unused_tail=len(time))
            continue
        info["unused_tail"] = int(len(time) - idx[-1, -1] - 1)
        chunk = dict(X=x[idx], time=time[idx], row=idx,
                     source_file=np.repeat(info["file"], len(idx)))
        if split != "natural":
            chunk["y"] = y[idx]
        for key in ("participant", "activity", "session", "configuration", "date"):
            chunk[key] = np.repeat(meta[key], len(idx))
        chunks[split].append(chunk)

    batches = {
        name: {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        for name, parts in chunks.items()
    }
    for name in names:
        if name not in batches:
            raise ValueError(f"No usable windows in {name}")
    train = batches["train"]
    unique = unique_samples(train)
    inputs = train["X"][unique]
    mean = inputs.mean(axis=0)
    scale = inputs.std(axis=0)
    scale[scale == 0] = 1
    baseline = train["y"][unique].mean(axis=0)
    output = Path(config["output_root"]) / target
    output.mkdir(parents=True, exist_ok=True)
    for name, batch in batches.items():
        if config["standardize_inputs"]:
            batch["X"] = (batch["X"] - mean) / scale
        report["windows"][name] = len(batch["X"])
        np.savez(output / f"{name}.npz", **batch, input_columns=columns[~hidden],
                 target_columns=columns[hidden], hidden_mask=hidden,
                 train_mean=mean, train_scale=scale, baseline=baseline)
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
