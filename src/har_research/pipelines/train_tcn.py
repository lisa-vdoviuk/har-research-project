"""Train and select an offline TCN using participant-balanced validation."""

import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from har_research.evaluation.reconstruction import (
    grouped_reconstruction_metrics,
    reconstruction_metrics,
)
from har_research.preprocessing.windowing import unique_samples
from har_research.reconstruction.tcn import TemporalConvNet


def _read_windows(
    prepared_dir: Path,
    split_name: str,
) -> dict[str, np.ndarray]:
    path = prepared_dir / f"{split_name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared {split_name} archive not found: {path}")

    required = (
        "X",
        "y",
        "participant",
        "activity",
        "source_file",
        "row",
        "input_columns",
        "target_columns",
    )
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError(f"{path} is missing required arrays: {missing}")
        values = {key: archive[key].copy() for key in required}

    inputs = values["X"]
    targets = values["y"]
    if inputs.ndim != 3 or targets.ndim != 3 or inputs.shape[:2] != targets.shape[:2]:
        raise ValueError(f"{path} must contain matching three-dimensional X and y arrays.")
    if inputs.shape[0] == 0 or inputs.shape[1] == 0:
        raise ValueError(f"{path} contains no windows.")
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError(f"{path} contains non-finite signal values.")
    if inputs.shape[2] != len(values["input_columns"]):
        raise ValueError(f"{path} input column metadata does not match X.")
    if targets.shape[2] != len(values["target_columns"]):
        raise ValueError(f"{path} target column metadata does not match y.")
    for key in ("participant", "activity", "source_file"):
        if values[key].shape != (inputs.shape[0],):
            raise ValueError(f"{path} {key} metadata does not match the windows.")
    if values["row"].shape != inputs.shape[:2]:
        raise ValueError(f"{path} row metadata does not match the windows.")
    return values


def _window_scalers(
    training: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = unique_samples(training)
    unique_inputs = training["X"][indices].astype(np.float64, copy=False)
    unique_targets = training["y"][indices].astype(np.float64, copy=False)
    input_mean = unique_inputs.mean(axis=0)
    input_scale = unique_inputs.std(axis=0)
    target_mean = unique_targets.mean(axis=0)
    target_scale = unique_targets.std(axis=0)
    input_scale[input_scale == 0] = 1.0
    target_scale[target_scale == 0] = 1.0
    return input_mean, input_scale, target_mean, target_scale


def aggregate_window_predictions(
    truth_windows: np.ndarray,
    prediction_windows: np.ndarray,
    source_files: np.ndarray,
    rows: np.ndarray,
    participants: np.ndarray,
    activities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Average overlapping window outputs by source recording and original row."""
    if truth_windows.shape != prediction_windows.shape or truth_windows.ndim != 3:
        raise ValueError("Truth and prediction windows must have matching 3D shapes.")
    window_count, window_size, channel_count = truth_windows.shape
    if rows.shape != (window_count, window_size):
        raise ValueError("Row indices do not match window dimensions.")
    for name, metadata in (
        ("source_files", source_files),
        ("participants", participants),
        ("activities", activities),
    ):
        if metadata.shape != (window_count,):
            raise ValueError(f"{name} must contain one value per window.")

    flat_files = np.repeat(source_files.astype(str), window_size)
    flat_rows = rows.reshape(-1)
    if np.any(flat_rows < 0):
        raise ValueError("Original row indices must be non-negative.")
    file_ids = np.unique(flat_files, return_inverse=True)[1]
    key_stride = int(flat_rows.max()) + 1
    keys = file_ids * key_stride + flat_rows
    unique_keys, first, inverse = np.unique(
        keys, return_inverse=True, return_index=True
    )

    flat_truth = truth_windows.reshape(-1, channel_count)
    flat_prediction = prediction_windows.reshape(-1, channel_count)
    counts = np.bincount(inverse, minlength=len(unique_keys))
    truth_sum = np.zeros((len(unique_keys), channel_count), dtype=np.float64)
    prediction_sum = np.zeros_like(truth_sum)
    np.add.at(truth_sum, inverse, flat_truth)
    np.add.at(prediction_sum, inverse, flat_prediction)

    window_groups = {
        "participants": participants.astype(str),
        "activities": activities.astype(str),
    }
    return (
        truth_sum / counts[:, None],
        prediction_sum / counts[:, None],
        window_groups["participants"][np.repeat(np.arange(window_count), window_size)[first]],
        window_groups["activities"][np.repeat(np.arange(window_count), window_size)[first]],
        unique_keys,
    )


def _validation_predictions(
    model: TemporalConvNet,
    inputs: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).to(device)
            predictions.append(model(batch).cpu().numpy())
    return np.concatenate(predictions, axis=0)


def predict_tcn(
    checkpoint_path: str | Path,
    inputs: np.ndarray,
    batch_size: int = 128,
    device_name: str = "auto",
    input_columns: np.ndarray | None = None,
    target_columns: np.ndarray | None = None,
) -> np.ndarray:
    """Reconstruct target channels from input windows using a saved TCN."""
    if inputs.ndim != 3 or inputs.shape[0] == 0 or inputs.shape[1] == 0:
        raise ValueError("Inputs must have shape (windows, time, channels).")
    if not np.isfinite(inputs).all():
        raise ValueError("Inputs must contain only finite values.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"TCN checkpoint not found: {checkpoint_file}")
    checkpoint = torch.load(
        checkpoint_file,
        map_location="cpu",
        weights_only=False,
    )
    if input_columns is not None and not np.array_equal(
        np.asarray(checkpoint["input_columns"]).astype(str),
        np.asarray(input_columns).astype(str),
    ):
        raise ValueError("Checkpoint input columns do not match the requested inputs.")
    if target_columns is not None and not np.array_equal(
        np.asarray(checkpoint["target_columns"]).astype(str),
        np.asarray(target_columns).astype(str),
    ):
        raise ValueError("Checkpoint target columns do not match the requested targets.")
    model_config = checkpoint["model_config"]
    input_mean = np.asarray(checkpoint["input_mean"], dtype=np.float64)
    input_scale = np.asarray(checkpoint["input_scale"], dtype=np.float64)
    target_mean = np.asarray(checkpoint["target_mean"], dtype=np.float64)
    target_scale = np.asarray(checkpoint["target_scale"], dtype=np.float64)
    if input_mean.shape != (inputs.shape[-1],) or input_scale.shape != input_mean.shape:
        raise ValueError("Checkpoint input scalers do not match the input channels.")
    if not np.isfinite(input_mean).all() or not np.isfinite(input_scale).all():
        raise ValueError("Checkpoint input scalers must be finite.")
    if np.any(input_scale <= 0):
        raise ValueError("Checkpoint input scales must be positive.")
    if target_mean.ndim != 1 or target_scale.shape != target_mean.shape:
        raise ValueError("Checkpoint target scalers are malformed.")
    if not np.isfinite(target_mean).all() or not np.isfinite(target_scale).all():
        raise ValueError("Checkpoint target scalers must be finite.")
    if np.any(target_scale <= 0):
        raise ValueError("Checkpoint target scales must be positive.")

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = TemporalConvNet(
        input_channels=inputs.shape[-1],
        output_channels=target_mean.size,
        hidden_channels=int(model_config["hidden_channels"]),
        kernel_size=int(model_config["kernel_size"]),
        dilations=tuple(int(value) for value in model_config["dilations"]),
        dropout=float(model_config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    normalized_inputs = ((inputs - input_mean) / input_scale).astype(np.float32)
    normalized_predictions = _validation_predictions(
        model, normalized_inputs, device, batch_size
    )
    predictions = (
        normalized_predictions.astype(np.float64) * target_scale + target_mean
    )
    if not np.isfinite(predictions).all():
        raise RuntimeError("TCN produced non-finite target predictions.")
    return predictions


def train_tcn(
    prepared_dir: str | Path,
    output_dir: str | Path,
    config: dict[str, Any],
    random_seed: int,
) -> dict[str, Any]:
    """Train a TCN and select its checkpoint by participant-macro validation MAE."""
    prepared_path = Path(prepared_dir)
    destination = Path(output_dir)
    train = _read_windows(prepared_path, "train")
    validation = _read_windows(prepared_path, "validation")
    if (destination / "test_metrics.json").exists():
        raise FileExistsError(
            f"Final test results already exist in {destination}; use a new output directory."
        )
    return train_tcn_splits(train, validation, config, random_seed, destination)


def train_tcn_splits(
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    config: dict[str, Any],
    random_seed: int,
    output_dir: str | Path | None = None,
    fixed_epochs: int | None = None,
    include_validation_predictions: bool = False,
) -> dict[str, Any]:
    """Train and score a TCN from in-memory, participant-disjoint window splits."""
    destination = Path(output_dir) if output_dir is not None else None
    if not np.array_equal(train["input_columns"], validation["input_columns"]):
        raise ValueError("Train and validation input columns do not match.")
    if not np.array_equal(train["target_columns"], validation["target_columns"]):
        raise ValueError("Train and validation target columns do not match.")
    if train["X"].shape[1:] != validation["X"].shape[1:]:
        raise ValueError("Train and validation window shapes do not match.")
    if destination is not None and (destination / "test_metrics.json").exists():
        raise FileExistsError(
            f"Final test results already exist in {destination}; use a new output directory."
        )

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    input_mean, input_scale, target_mean, target_scale = _window_scalers(train)
    train_x = ((train["X"] - input_mean) / input_scale).astype(np.float32)
    train_y = ((train["y"] - target_mean) / target_scale).astype(np.float32)
    validation_x = ((validation["X"] - input_mean) / input_scale).astype(np.float32)
    validation_y = validation["y"].astype(np.float64, copy=False)

    model_config = config
    device_name = model_config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = TemporalConvNet(
        input_channels=train_x.shape[-1],
        output_channels=train_y.shape[-1],
        hidden_channels=int(model_config["hidden_channels"]),
        kernel_size=int(model_config["kernel_size"]),
        dilations=tuple(int(value) for value in model_config["dilations"]),
        dropout=float(model_config["dropout"]),
    ).to(device)

    batch_size = int(model_config["batch_size"])
    epochs = int(model_config["epochs"]) if fixed_epochs is None else fixed_epochs
    patience = int(model_config["patience"])
    if batch_size < 1 or epochs < 1 or patience < 1:
        raise ValueError("batch_size, epochs, and patience must be positive.")
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(random_seed),
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(model_config["learning_rate"]),
        weight_decay=float(model_config["weight_decay"]),
    )
    loss_function = nn.MSELoss()

    train_indices = unique_samples(train)
    train_target_scale = np.std(train["y"][train_indices], axis=0)

    best_score = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_windows = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_x)
            total_windows += len(batch_x)

        if fixed_epochs is not None:
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            history.append(
                {
                    "epoch": epoch,
                    "training_normalized_mse": total_loss / total_windows,
                }
            )
        else:
            normalized_predictions = _validation_predictions(
                model, validation_x, device, batch_size
            )
            predictions = (
                normalized_predictions.astype(np.float64) * target_scale + target_mean
            )
            (
                unique_truth,
                unique_predictions,
                unique_participants,
                unique_activities,
                _,
            ) = aggregate_window_predictions(
                validation_y,
                predictions,
                validation["source_file"],
                validation["row"],
                validation["participant"],
                validation["activity"],
            )
            participant_metrics = grouped_reconstruction_metrics(
                unique_truth,
                unique_predictions,
                validation["target_columns"].astype(str),
                train_target_scale,
                unique_participants,
            )
            score = participant_metrics["macro_mean"]["all"]["normalized_mae"]
            history.append(
                {
                    "epoch": epoch,
                    "training_normalized_mse": total_loss / total_windows,
                    "validation_participant_macro_normalized_mae": float(score),
                }
            )

            if score < best_score - float(model_config.get("min_delta", 1e-5)):
                best_score = float(score)
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("Training completed without a finite validation checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    best_predictions = (
        _validation_predictions(model, validation_x, device, batch_size).astype(np.float64)
        * target_scale
        + target_mean
    )
    (
        unique_truth,
        unique_predictions,
        unique_participants,
        unique_activities,
        _,
    ) = aggregate_window_predictions(
        validation_y,
        best_predictions,
        validation["source_file"],
        validation["row"],
        validation["participant"],
        validation["activity"],
    )
    target_columns = validation["target_columns"].astype(str)
    pooled_metrics = reconstruction_metrics(
        unique_truth, unique_predictions, target_columns, train_target_scale
    )
    participant_metrics = grouped_reconstruction_metrics(
        unique_truth,
        unique_predictions,
        target_columns,
        train_target_scale,
        unique_participants,
    )
    activity_metrics = grouped_reconstruction_metrics(
        unique_truth,
        unique_predictions,
        target_columns,
        train_target_scale,
        unique_activities,
    )

    selection = {
        "model": "temporal_cnn",
        "selection_metric": (
            "fixed training epoch count"
            if fixed_epochs is not None
            else "validation participant-macro all-channel normalized_mae"
        ),
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "training_windows": int(train_x.shape[0]),
        "validation_windows": int(validation_x.shape[0]),
        "training_unique_rows": int(len(train_indices[0])),
        "validation_unique_rows": int(len(unique_truth)),
        "validation_participants": sorted(np.unique(unique_participants).tolist()),
        "validation_metrics": pooled_metrics,
        "validation_participant_metrics": participant_metrics,
        "validation_activity_metrics": activity_metrics,
        "history": history,
        "model_config": model_config,
    }
    if include_validation_predictions:
        selection["_validation_predictions"] = best_predictions
    if destination is not None:
        model_path = destination / "temporal_cnn.pt"
        torch.save(
            {
                "model_state_dict": best_state,
                "model_config": model_config,
                "input_mean": input_mean,
                "input_scale": input_scale,
                "target_mean": target_mean,
                "target_scale": target_scale,
                "input_columns": train["input_columns"],
                "target_columns": train["target_columns"],
                "random_seed": random_seed,
            },
            model_path,
        )
        selection["model_path"] = model_path.name
        persisted_selection = {
            key: value for key, value in selection.items() if not key.startswith("_")
        }
        (destination / "selection.json").write_text(
            json.dumps(persisted_selection, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        with (destination / "history.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
    return selection
