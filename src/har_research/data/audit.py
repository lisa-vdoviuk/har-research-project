"""Read-only validation and profiling for the raw dataset."""

import csv
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from har_research.data.schema import SENSOR_GROUPS, TIME_COLUMN, sensor_columns
from har_research.data.splits import build_subject_splits

ACTIVITY_FILENAME = re.compile(
    r"^(?P<date>\d{8})_(?P<participant>P\d+)_(?P<session>S\d+)_"
    r"(?P<configuration>SC\d+)_(?P<activity>[a-z_]+)_"
    r"(?P<start>-?\d+(?:\.\d+)?)_(?P<end>-?\d+(?:\.\d+)?)$"
)
EVENT_FILENAME = re.compile(
    r"^(?P<date>\d{8})_(?P<participant>P\d+)_(?P<session>S\d+)_"
    r"(?P<configuration>SC\d+)$"
)
LABEL_COLUMNS = (
    "trial_id",
    "subject",
    "label",
    "start_s",
    "start_time",
    "epoch_ms",
)


def parse_activity_filename(filename: str) -> dict[str, Any] | None:
    """Parse activity metadata from a dataset clip filename."""
    match = ACTIVITY_FILENAME.fullmatch(Path(filename).stem)
    if match is None:
        return None
    metadata = match.groupdict()
    try:
        datetime.strptime(metadata["date"], "%Y%m%d")
    except ValueError:
        return None
    metadata["start"] = float(metadata["start"])
    metadata["end"] = float(metadata["end"])
    return metadata


def _parse_event_filename(filename: str) -> dict[str, str] | None:
    match = EVENT_FILENAME.fullmatch(Path(filename).stem)
    if match is None:
        return None
    metadata = match.groupdict()
    try:
        datetime.strptime(metadata["date"], "%Y%m%d")
    except ValueError:
        return None
    return metadata


def _audit_sensor_file(
    path: Path,
    root: Path,
    source: str,
    activity_label: str | None = None,
) -> dict[str, Any]:
    expected_columns = (TIME_COLUMN,) + tuple(
        column
        for group in SENSOR_GROUPS
        for column in sensor_columns(group)
    )
    issues: list[str] = []
    channel_missing = Counter()
    channel_invalid = Counter()
    time_intervals: list[float] = []
    row_count = 0
    invalid_timestamps = 0
    non_monotonic_intervals = 0
    malformed_rows = 0
    first_time: float | None = None
    last_time: float | None = None
    previous_time: float | None = None
    header: list[str] = []

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        header = list(reader.fieldnames or [])
        if not header:
            issues.append("missing_header")
        else:
            missing_header_columns = sorted(set(expected_columns) - set(header))
            unexpected_header_columns = sorted(set(header) - set(expected_columns))
            if missing_header_columns:
                issues.append("missing_required_columns")
            if unexpected_header_columns:
                issues.append("unexpected_columns")
            if len(header) != len(set(header)):
                issues.append("duplicate_column_names")

        for row in reader:
            row_count += 1
            if None in row or any(value is None for value in row.values()):
                malformed_rows += 1

            raw_time = row.get(TIME_COLUMN)
            try:
                current_time = float(raw_time) if raw_time not in (None, "") else math.nan
            except (TypeError, ValueError):
                current_time = math.nan

            if not math.isfinite(current_time):
                invalid_timestamps += 1
                previous_time = None
            else:
                if first_time is None:
                    first_time = current_time
                if previous_time is not None:
                    interval = current_time - previous_time
                    time_intervals.append(interval)
                    if interval <= 0:
                        non_monotonic_intervals += 1
                previous_time = current_time
                last_time = current_time

            for column in expected_columns[1:]:
                value = row.get(column)
                if value is None or value.strip() == "":
                    channel_missing[column] += 1
                    continue
                try:
                    numeric_value = float(value)
                except (TypeError, ValueError):
                    channel_invalid[column] += 1
                    continue
                if not math.isfinite(numeric_value):
                    channel_invalid[column] += 1

    if malformed_rows:
        issues.append("malformed_rows")
    if invalid_timestamps:
        issues.append("invalid_timestamps")
    if non_monotonic_intervals:
        issues.append("non_monotonic_timestamps")
    if any(channel_invalid.values()):
        issues.append("invalid_sensor_values")

    channel_stats = {
        column: {
            "missing_count": channel_missing[column],
            "missing_fraction": (
                channel_missing[column] / row_count if row_count else None
            ),
            "invalid_count": channel_invalid[column],
        }
        for column in expected_columns[1:]
    }
    fully_missing_groups = []
    partially_missing_groups = []
    for group in SENSOR_GROUPS:
        columns = sensor_columns(group)
        if row_count and all(channel_missing[column] == row_count for column in columns):
            fully_missing_groups.append(group)
        elif any(channel_missing[column] or channel_invalid[column] for column in columns):
            partially_missing_groups.append(group)

    if fully_missing_groups:
        issues.append("fully_missing_sensor_group")
    if partially_missing_groups:
        issues.append("partially_missing_sensor_group")

    positive_intervals = [interval for interval in time_intervals if interval > 0]
    median_interval = (
        statistics.median(positive_intervals) if positive_intervals else None
    )
    interval_stats = {
        "median_s": median_interval,
        "min_s": min(positive_intervals) if positive_intervals else None,
        "max_s": max(positive_intervals) if positive_intervals else None,
        "sample_rate_hz": 1 / median_interval if median_interval else None,
    }
    metadata: dict[str, Any] = {}
    if source == "activity":
        metadata = parse_activity_filename(path.name) or {}
        if not metadata:
            issues.append("invalid_activity_filename")
        elif metadata.get("activity") != activity_label:
            issues.append("activity_name_mismatch")
        if metadata and metadata["end"] < metadata["start"]:
            issues.append("filename_end_before_start")
    elif source == "event":
        metadata = _parse_event_filename(path.name) or {}
        if not metadata:
            issues.append("invalid_event_filename")

    return {
        "path": str(path.relative_to(root)),
        "source": source,
        "activity_label": activity_label,
        "metadata": metadata,
        "row_count": row_count,
        "header": header,
        "missing_header_columns": sorted(set(expected_columns) - set(header)),
        "unexpected_header_columns": sorted(set(header) - set(expected_columns)),
        "first_time_s": first_time,
        "last_time_s": last_time,
        "duration_s": (
            last_time - first_time
            if first_time is not None and last_time is not None
            else None
        ),
        "sampling": interval_stats,
        "invalid_timestamps": invalid_timestamps,
        "non_monotonic_intervals": non_monotonic_intervals,
        "malformed_rows": malformed_rows,
        "channels": channel_stats,
        "fully_missing_sensor_groups": fully_missing_groups,
        "partially_missing_sensor_groups": partially_missing_groups,
        "issues": sorted(set(issues)),
    }


def _audit_labels(path: Path, root: Path, recording: dict[str, Any] | None) -> dict[str, Any]:
    issues: list[str] = []
    label_counts: Counter[str] = Counter()
    invalid_start_times = 0
    invalid_event_clocks = 0
    out_of_range_events = 0
    row_count = 0

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        header = list(reader.fieldnames or [])
        missing_columns = sorted(set(LABEL_COLUMNS) - set(header))
        unexpected_columns = sorted(set(header) - set(LABEL_COLUMNS))
        if missing_columns:
            issues.append("missing_label_columns")
        if unexpected_columns:
            issues.append("unexpected_label_columns")

        for row in reader:
            row_count += 1
            label = (row.get("label") or "").strip()
            if label:
                label_counts[label] += 1
            else:
                issues.append("empty_event_label")

            if recording is not None:
                metadata = recording.get("metadata", {})
                if row.get("trial_id") != Path(recording["path"]).stem:
                    issues.append("trial_id_mismatch")
                if metadata.get("participant") and row.get("subject") != metadata["participant"]:
                    issues.append("subject_mismatch")

            try:
                datetime.fromisoformat(row.get("start_time", ""))
                epoch_ms = int(row.get("epoch_ms", ""))
                if epoch_ms < 0:
                    raise ValueError
            except (TypeError, ValueError):
                invalid_event_clocks += 1

            try:
                start_s = float(row.get("start_s", ""))
                if not math.isfinite(start_s):
                    raise ValueError
            except (TypeError, ValueError):
                invalid_start_times += 1
                continue

            if recording is not None:
                end_time = recording.get("last_time_s")
                if end_time is not None and not 0 <= start_s <= end_time:
                    out_of_range_events += 1

    if invalid_start_times:
        issues.append("invalid_event_start_times")
    if invalid_event_clocks:
        issues.append("invalid_event_clock_fields")
    if out_of_range_events:
        issues.append("event_outside_recording")
    return {
        "path": str(path.relative_to(root)),
        "row_count": row_count,
        "header": header,
        "label_counts": dict(sorted(label_counts.items())),
        "invalid_start_times": invalid_start_times,
        "invalid_event_clocks": invalid_event_clocks,
        "out_of_range_events": out_of_range_events,
        "issues": sorted(set(issues)),
    }


def audit_dataset(data_root: str | Path, split_seed: int = 42) -> dict[str, Any]:
    """Audit activity clips, continuous event streams, and event labels."""
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    activity_root = root / "activity"
    event_data_root = root / "event" / "data"
    event_labels_root = root / "event" / "labels"
    activity_files: list[dict[str, Any]] = []
    event_recordings: list[dict[str, Any]] = []
    event_labels: list[dict[str, Any]] = []

    if activity_root.is_dir():
        for class_dir in sorted(path for path in activity_root.iterdir() if path.is_dir()):
            for path in sorted(class_dir.glob("*.csv")):
                activity_files.append(
                    _audit_sensor_file(path, root, "activity", class_dir.name)
                )
    if event_data_root.is_dir():
        event_recordings = [
            _audit_sensor_file(path, root, "event")
            for path in sorted(event_data_root.glob("*.csv"))
        ]
    if event_labels_root.is_dir():
        recordings_by_stem = {
            Path(recording["path"]).stem: recording for recording in event_recordings
        }
        for path in sorted(event_labels_root.glob("*.csv")):
            recording_stem = path.stem.removesuffix("_events")
            event_labels.append(
                _audit_labels(path, root, recordings_by_stem.get(recording_stem))
            )

    label_stems = {
        Path(label["path"]).stem.removesuffix("_events") for label in event_labels
    }
    recording_stems = {
        Path(recording["path"]).stem for recording in event_recordings
    }
    unmatched_recordings = sorted(recording_stems - label_stems)
    unmatched_labels = sorted(label_stems - recording_stems)
    all_sensor_files = activity_files + event_recordings
    subjects = sorted(
        {
            record["metadata"]["participant"]
            for record in all_sensor_files
            if record["metadata"].get("participant")
        }
    )
    split_subjects = build_subject_splits(subjects, seed=split_seed)
    split_by_subject = {
        subject: split
        for split, split_members in split_subjects.items()
        for subject in split_members
    }
    for record in all_sensor_files:
        participant = record["metadata"].get("participant")
        record["split"] = split_by_subject.get(participant)
    for label_file in event_labels:
        recording_stem = Path(label_file["path"]).stem.removesuffix("_events")
        recording = next(
            (
                item
                for item in event_recordings
                if Path(item["path"]).stem == recording_stem
            ),
            None,
        )
        label_file["split"] = recording["split"] if recording else None

    issue_counts = Counter(
        issue for record in all_sensor_files + event_labels for issue in record["issues"]
    )
    activity_counts = Counter(
        record["activity_label"] for record in activity_files if record["activity_label"]
    )
    event_counts: Counter[str] = Counter()
    for label_file in event_labels:
        event_counts.update(label_file["label_counts"])
    split_summary = {}
    for split_name, split_members in split_subjects.items():
        split_activity = Counter(
            record["activity_label"]
            for record in activity_files
            if record["split"] == split_name and record["activity_label"]
        )
        split_events: Counter[str] = Counter()
        for label_file in event_labels:
            if label_file["split"] == split_name:
                split_events.update(label_file["label_counts"])
        split_summary[split_name] = {
            "subjects": list(split_members),
            "activity_files": sum(
                record["split"] == split_name for record in activity_files
            ),
            "activity_files_by_class": dict(sorted(split_activity.items())),
            "event_label_counts": dict(sorted(split_events.items())),
        }

    def median_sampling_rate(records: list[dict[str, Any]]) -> float | None:
        rates = [
            record["sampling"]["sample_rate_hz"]
            for record in records
            if record["sampling"]["sample_rate_hz"] is not None
        ]
        return statistics.median(rates) if rates else None

    rows_by_source = {
        source: sum(record["row_count"] for record in records)
        for source, records in (
            ("activity", activity_files),
            ("event_data", event_recordings),
        )
    }
    missing_group_counts = {
        group: sum(
            group in record["fully_missing_sensor_groups"]
            for record in all_sensor_files
        )
        for group in SENSOR_GROUPS
    }
    partial_missing_group_counts = {
        group: sum(
            group in record["partially_missing_sensor_groups"]
            for record in all_sensor_files
        )
        for group in SENSOR_GROUPS
    }
    fully_missing_by_subject: dict[str, dict[str, int]] = {}
    for group in SENSOR_GROUPS:
        counts_by_subject = Counter(
            record["metadata"]["participant"]
            for record in all_sensor_files
            if group in record["fully_missing_sensor_groups"]
            and record["metadata"].get("participant")
        )
        if counts_by_subject:
            fully_missing_by_subject[group] = dict(sorted(counts_by_subject.items()))
    files_with_missing_values = sum(
        any(
            channel["missing_count"] > 0
            for channel in record["channels"].values()
        )
        for record in all_sensor_files
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "summary": {
            "activity_files": len(activity_files),
            "event_recordings": len(event_recordings),
            "event_label_files": len(event_labels),
            "activity_rows": rows_by_source["activity"],
            "event_data_rows": rows_by_source["event_data"],
            "activity_files_by_class": dict(sorted(activity_counts.items())),
            "event_labels_by_class": dict(sorted(event_counts.items())),
            "subjects": subjects,
            "subject_split_seed": split_seed,
            "subject_splits": split_summary,
            "median_recording_sample_rate_hz": {
                "activity": median_sampling_rate(activity_files),
                "event_data": median_sampling_rate(event_recordings),
            },
            "recordings_with_fully_missing_sensor_group": missing_group_counts,
            "fully_missing_sensor_group_by_subject": fully_missing_by_subject,
            "recordings_with_partially_missing_sensor_group": partial_missing_group_counts,
            "recordings_with_any_missing_sensor_values": files_with_missing_values,
            "unmatched_event_data_stems": unmatched_recordings,
            "unmatched_event_label_stems": unmatched_labels,
            "issue_counts": dict(sorted(issue_counts.items())),
        },
        "activity_files": activity_files,
        "event_recordings": event_recordings,
        "event_labels": event_labels,
    }


def write_audit_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write an audit report as formatted JSON."""
    import json

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination
