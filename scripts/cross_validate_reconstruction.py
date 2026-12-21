"""Compare TCN and temporal Ridge using participant-grouped CV."""

import argparse
from pathlib import Path

import yaml

from har_research.pipelines.cross_validate_reconstruction import (
    cross_validate_reconstruction,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=Path("artifacts/reconstruction_tcn_cv_v8/right_wrist/oof_train_predictions.npz"),
    )
    parser.add_argument("--folds", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target_sensor = config["target_sensor"]
    prepared_dir = args.prepared_dir or Path(config["output_root"]) / target_sensor
    folds = args.folds or int(config["reconstruction"]["group_cv_folds"])
    oof_epochs = int(config["classification"]["reconstruction_oof_epochs"])
    result = cross_validate_reconstruction(
        prepared_dir,
        args.output_dir,
        config["reconstruction"],
        config["temporal_cnn"],
        int(config["random_seed"]),
        requested_folds=folds,
        oof_output_path=args.oof_output,
        oof_epochs=oof_epochs,
    )
    comparison = result["comparison"]
    print(f"Participant folds: {result['folds']}")
    print(
        "TCN participant-macro normalized MAE: "
        f"{comparison['temporal_cnn_participant_macro_normalized_mae']:.6f}"
    )
    print(
        "Temporal Ridge participant-macro normalized MAE: "
        f"{comparison['temporal_ridge_participant_macro_normalized_mae']:.6f} "
        f"(alpha={result['selected_ridge_alpha']:g})"
    )
    print(f"CSV: {args.output_dir.resolve() / 'reconstruction_tcn_cv_v8.csv'}")
    print(f"JSON: {args.output_dir.resolve() / 'reconstruction_tcn_cv_v8.json'}")
    print(f"OOF predictions: {args.oof_output.resolve()}")


if __name__ == "__main__":
    main()
