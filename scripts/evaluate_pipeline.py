"""Evaluate the validation-selected reconstruction model on the test split."""

import argparse
from pathlib import Path

import yaml

from har_research.pipelines.reconstruction import evaluate_selected_test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target = config["target_sensor"]
    prepared_dir = args.prepared_dir or Path(config["output_root"]) / target
    model_dir = (
        args.model_dir
        or Path(config["reconstruction_output_root"]) / target
    )
    result = evaluate_selected_test(prepared_dir, model_dir)
    print(f"Final test model: {result['model']}")
    print(f"Test metrics: {model_dir.resolve() / 'test_metrics.json'}")

if __name__ == "__main__":
    main()
