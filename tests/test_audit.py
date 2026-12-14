import csv
import tempfile
import unittest
from pathlib import Path

from har_research.data.audit import audit_dataset, parse_activity_filename
from har_research.data.schema import SENSOR_GROUPS, TIME_COLUMN, sensor_columns
from har_research.data.splits import build_subject_splits


class ParseActivityFilenameTests(unittest.TestCase):
    def test_extracts_recording_metadata_and_clip_bounds(self) -> None:
        parsed = parse_activity_filename(
            "20261117_P03_S03_SC01_catch_ball_496.01_497.71.csv"
        )

        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["participant"], "P03")
        self.assertEqual(parsed["session"], "S03")
        self.assertEqual(parsed["activity"], "catch_ball")
        self.assertEqual(parsed["start"], 496.01)
        self.assertEqual(parsed["end"], 497.71)

    def test_rejects_invalid_date(self) -> None:
        self.assertIsNone(
            parse_activity_filename(
                "20261340_P03_S03_SC01_catch_ball_496.01_497.71.csv"
            )
        )


class BuildSubjectSplitsTests(unittest.TestCase):
    def test_splits_are_deterministic_disjoint_and_cover_all_subjects(self) -> None:
        subjects = [f"P{index:02}" for index in range(1, 21)]

        first = build_subject_splits(subjects, seed=42)
        second = build_subject_splits(subjects, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(
            {name: len(members) for name, members in first.items()},
            {"train": 14, "validation": 3, "test": 3},
        )
        self.assertEqual(
            set().union(*(set(members) for members in first.values())),
            set(subjects),
        )
        self.assertTrue(
            all(
                set(first[left]).isdisjoint(first[right])
                for left, right in (
                    ("train", "validation"),
                    ("train", "test"),
                    ("validation", "test"),
                )
            )
        )

    def test_rejects_split_with_no_subjects(self) -> None:
        with self.assertRaises(ValueError):
            build_subject_splits(["P01", "P02"])


class DatasetAuditTests(unittest.TestCase):
    def test_reports_schema_sampling_and_fully_missing_sensor_group(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)
            activity_dir = data_root / "activity" / "walking"
            activity_dir.mkdir(parents=True)
            columns = [TIME_COLUMN] + [
                column
                for group in SENSOR_GROUPS
                for column in sensor_columns(group)
            ]

            for index in range(1, 4):
                path = activity_dir / (
                    f"20261117_P{index:02}_S01_SC01_walking_0.00_0.02.csv"
                )
                with path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=columns)
                    writer.writeheader()
                    for time_s in ("0.00", "0.02"):
                        row = {column: "1.0" for column in columns}
                        row[TIME_COLUMN] = time_s
                        for column in sensor_columns("right_wrist"):
                            row[column] = ""
                        writer.writerow(row)

            report = audit_dataset(data_root)
            summary = report["summary"]

        self.assertEqual(summary["activity_files"], 3)
        self.assertEqual(
            summary["recordings_with_fully_missing_sensor_group"]["right_wrist"],
            3,
        )
        self.assertEqual(
            {
                name: len(split["subjects"])
                for name, split in summary["subject_splits"].items()
            },
            {"train": 1, "validation": 1, "test": 1},
        )
        self.assertEqual(summary["issue_counts"], {"fully_missing_sensor_group": 3})


if __name__ == "__main__":
    unittest.main()
