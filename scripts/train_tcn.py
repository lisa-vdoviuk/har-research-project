"""Train the temporal CNN reconstruction experiment."""

import argparse
from pathlib import Path

import yaml

from har_research.pipelines.train_tcn import train_tcn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target_sensor = config["target_sensor"]
    prepared_dir = args.prepared_dir or Path(config["output_root"]) / target_sensor
    output_dir = args.output_dir or Path(config["tcn_output_root"]) / target_sensor
    result = train_tcn(
        prepared_dir,
        output_dir,
        config["temporal_cnn"],
        config["random_seed"],
    )
    print(f"Best epoch: {result['best_epoch']} / {result['epochs_trained']}")
    print(
        "Validation participant-macro normalized MAE: "
        f"{result['validation_participant_metrics']['macro_mean']['all']['normalized_mae']:.6f}"
    )
    print(f"Results: {output_dir.resolve() / 'selection.json'}")


if __name__ == "__main__":
    main()
