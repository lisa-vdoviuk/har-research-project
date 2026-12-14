"""Run the Phase 1 dataset audit."""

import argparse
from pathlib import Path

from har_research.data.audit import audit_dataset, write_audit_report


def main() -> None:
    """Validate raw files and write a JSON report without changing the data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("Data"),
        help="Dataset root containing activity/ and event/ (default: Data)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/dataset_audit.json"),
        help="JSON report path (default: artifacts/dataset_audit.json)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for the deterministic subject-level split (default: 42)",
    )
    args = parser.parse_args()

    report = audit_dataset(args.data_root, split_seed=args.seed)
    output_path = write_audit_report(report, args.output)
    summary = report["summary"]
    print(f"Audit report: {output_path.resolve()}")
    print(
        "Files: {activity_files} activity, {event_recordings} event recordings, "
        "{event_label_files} label files".format(**summary)
    )
    print(f"Activity clips by class: {summary['activity_files_by_class']}")
    print(f"Event labels by class: {summary['event_labels_by_class']}")
    print(
        "Subjects by split: "
        + str(
            {
                name: len(split["subjects"])
                for name, split in summary["subject_splits"].items()
            }
        )
    )
    print(
        "Fully missing sensors by subject: "
        f"{summary['fully_missing_sensor_group_by_subject'] or 'none'}"
    )
    print(f"Issues: {summary['issue_counts'] or 'none'}")


if __name__ == "__main__":
    main()
