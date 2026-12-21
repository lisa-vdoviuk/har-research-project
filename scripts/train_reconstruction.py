"""Fit reconstruction baselines and select using validation data only."""

import argparse
from pathlib import Path

import yaml

from har_research.pipelines.reconstruction import train_and_select


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target = config["target_sensor"]
    prepared_dir = args.prepared_dir or Path(config["output_root"]) / target
    output_dir = (
        args.output_dir
        or Path(config["reconstruction_output_root"]) / target
    )
    selection = train_and_select(
        prepared_dir,
        output_dir,
        config["reconstruction"],
        config["random_seed"],
    )
    print(f"Selected on validation: {selection['selected_model']}")
    print(f"Results: {output_dir.resolve() / 'selection.json'}")

if __name__ == "__main__":
    main()
