"""Run the final reconstruction and activity-recognition test comparison."""

import argparse
from pathlib import Path

import yaml

from har_research.pipelines.downstream import run_downstream_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--prepared-dir", type=Path)
    parser.add_argument("--oof-predictions", type=Path)
    parser.add_argument("--tcn-checkpoint", type=Path)
    parser.add_argument("--ridge-model-dir", type=Path)
    parser.add_argument("--model-output-dir", type=Path)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target = config["target_sensor"]
    prepared_dir = args.prepared_dir or Path(config["output_root"]) / target
    oof_predictions = args.oof_predictions or (
        Path("artifacts/reconstruction_tcn_cv_v8")
        / target
        / "oof_train_predictions.npz"
    )
    tcn_checkpoint = args.tcn_checkpoint or (
        Path(config["tcn_output_root"]) / target / "temporal_cnn.pt"
    )
    ridge_model_dir = args.ridge_model_dir or (
        Path(config["reconstruction_output_root"]) / target
    )
    model_output_dir = args.model_output_dir or (
        Path("artifacts/downstream_final") / target
    )
    result = run_downstream_experiment(
        prepared_dir,
        oof_predictions,
        tcn_checkpoint,
        ridge_model_dir,
        model_output_dir,
        args.results_dir,
        config["classification"],
        config["temporal_cnn"],
        int(config["random_seed"]),
    )
    print("Final held-out test evaluation")
    for condition, metrics in result["classification_conditions"].items():
        print(
            f"{condition}: macro-F1={metrics['macro_f1']:.4f}, "
            f"balanced accuracy={metrics['balanced_accuracy']:.4f}, "
            f"participant-macro F1="
            f"{metrics['participant_macro']['macro_f1']:.4f}"
        )
    print(f"Results: {args.results_dir.resolve() / 'downstream_final_test.json'}")


if __name__ == "__main__":
    main()
