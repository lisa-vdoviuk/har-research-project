"""Prepare GhostSensor activity windows."""
import argparse
from pathlib import Path

import yaml

from har_research.pipelines.prepare_data import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--target-sensor")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for option in ("data_root", "output_root", "target_sensor"):
        if getattr(args, option) is not None:
            config[option] = str(getattr(args, option))
    print(prepare(config)["windows"])
