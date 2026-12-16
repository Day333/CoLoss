"""Training, validation-MSE early stopping and masked-only test metrics."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import json
import logging
import math
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import DataConfig, load_data
from .losses import ImputationLoss
from .models import bind_data_dimensions, build_model, checkpoint_model_config, model_name


@dataclass
class TrainConfig:
    epochs: int = 10
    patience: int = 3
    learning_rate: float = 0.001
    batch_size: int = 16
    num_workers: int = 0
    seed: int = 2026
    device: str = "auto"
    loss: str = "mse"
    frequency_weight: float = 0.5
    lr_schedule: str = "type1"
    gradient_clip: float = 0.0
    deterministic: bool = True
    db_alpha: float = 0.2
    db_beta: float = 0.5
    cv_alpha: float = 0.4
    cv_beta: float = 0.6
    loss_patch_len: int = 16
    num_pairs: str = "4096"
    cv_aux_weight: float = 0.1

    def __post_init__(self):
        if min(self.epochs, self.patience, self.batch_size) < 1 or self.num_workers < 0:
            raise ValueError("epochs, patience and batch_size must be positive; num_workers must be nonnegative")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        if self.lr_schedule not in {"constant", "type1"}:
            raise ValueError("lr_schedule must be constant or type1")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip < 0:
            raise ValueError("gradient_clip must be finite and nonnegative")
        self.build_criterion()

    def build_criterion(self):
        return ImputationLoss(self.loss, self.frequency_weight, self.db_alpha, self.db_beta,
                              self.cv_alpha, self.cv_beta, self.loss_patch_len, self.num_pairs,
                              cv_aux_weight=self.cv_aux_weight)


def resolve_device(requested):
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else "cpu" if requested == "auto" else requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def make_loader(dataset, batch_size, workers, shuffle=False, seed=2026, pin_memory=False):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        drop_last=False, pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(seed),
        # Workers are recreated each epoch so train.set_epoch() reaches them.
        persistent_workers=False,
    )


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


class MaskedMetrics:
    def __init__(self):
        self.squared_error = 0.0
        self.absolute_error = 0.0
        self.count = 0

    def update(self, prediction, target, mask):
        difference = (prediction.detach()[mask] - target[mask]).double()
        if not torch.isfinite(difference).all():
            raise FloatingPointError("Nonfinite predictions at evaluated entries")
        self.squared_error += difference.square().sum().item()
        self.absolute_error += difference.abs().sum().item()
        self.count += difference.numel()

    def compute(self):
        if not self.count:
            raise ValueError("Evaluation contained no artificially hidden target values")
        return {"mse": self.squared_error / self.count, "mae": self.absolute_error / self.count,
                "evaluated_entries": self.count}


@torch.no_grad()
def evaluate(model, loader, device):
    was_training = model.training
    model.eval()
    metrics = MaskedMetrics()
    for batch in loader:
        batch = move_batch(batch, device)
        prediction = model(batch["inputs"], batch["observed_mask"], batch["time_features"])
        metrics.update(prediction, batch["target"], batch["target_mask"])
    model.train(was_training)
    return metrics.compute()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported Imputation checkpoint version")
    return checkpoint


def _save_checkpoint(path, model, model_config, data_config, train_config, bundle, epoch, val_metrics):
    payload = {
        "format_version": 1, "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "model_name": model_name(model_config), "model_config": asdict(model_config),
        "data_config": asdict(data_config), "train_config": asdict(train_config),
        "scaler": bundle.scaler, "data_metadata": bundle.metadata, "best_epoch": epoch,
        "validation": val_metrics, "torch_version": str(torch.__version__),
        "model_metadata": getattr(model, "training_metadata", {}),
        "evaluation_scope": "artificially hidden entries that have ground truth",
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _logger(run_dir):
    logger = logging.getLogger("Imputation." + run_dir.name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(run_dir / "train.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def train(data_config, model_config, train_config, output_root, run_name=None):
    if model_config.seq_len != data_config.seq_len:
        raise ValueError("Model and dataset seq_len must match")
    seed_everything(train_config.seed, train_config.deterministic)
    device = resolve_device(train_config.device)
    bundle = load_data(data_config)
    model_config = bind_data_dimensions(model_config, len(bundle.metadata["columns"]), len(bundle.metadata["time_features"]))
    selected_model = model_name(model_config)
    if run_name is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_name = "%s_%s_L%d_mask%g_%s_seed%d_%s_%s" % (
            selected_model, data_config.dataset, data_config.seq_len, data_config.mask_rate, train_config.loss, train_config.seed, stamp, uuid.uuid4().hex[:6])
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run_name must be a single directory name")
    run_dir = Path(output_root).expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {"data": asdict(data_config), "model_name": selected_model, "model": asdict(model_config), "training": asdict(train_config),
              "device": str(device), "output_dir": str(run_dir)}
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "data.json", bundle.metadata)
    write_json(run_dir / "scaler.json", bundle.scaler)
    logger = _logger(run_dir)
    try:
        loaders = {name: make_loader(dataset, train_config.batch_size, train_config.num_workers,
                                    name == "train", train_config.seed + index, device.type == "cuda")
                   for index, (name, dataset) in enumerate(bundle.datasets.items())}
        model = build_model(model_config).to(device)
        if hasattr(model, "prepare_training"):
            metadata = model.prepare_training(bundle.datasets["train"], bundle.metadata["columns"])
            write_json(run_dir / "model_metadata.json", metadata)
        criterion = train_config.build_criterion()
        optimizer = torch.optim.Adam(model.parameters(), lr=train_config.learning_rate)
        best_mse, best_epoch, stale = float("inf"), 0, 0
        checkpoint = run_dir / "best.pt"
        history = []
        logger.info("model=%s device=%s windows=%s mask_rate=%g seed=%d", selected_model, device, bundle.metadata["windows"], data_config.mask_rate, train_config.seed)
        logger.info("validation/early-stop/test: MSE/MAE on hidden entries; units=training-standardized")
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            objective_fields = ["reconstruction_loss", "consistency_loss", "auxiliary_loss"]
            if train_config.loss == "fredf_coloss":
                objective_fields.append("patch_difference_mae")
            fields = ["epoch", "learning_rate", "train_loss", "train_mse", "train_mae", "frequency_mae", *objective_fields,
                      "val_mse", "val_mae", "val_entries", "seconds"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for epoch in range(1, train_config.epochs + 1):
                started = time.monotonic()
                bundle.datasets["train"].set_epoch(epoch - 1)
                if train_config.lr_schedule == "type1":
                    learning_rate = train_config.learning_rate * 0.5 ** max(epoch - 2, 0)
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate
                model.train()
                totals = MaskedMetrics()
                total_loss = total_frequency = samples = 0
                objective_totals = dict.fromkeys(objective_fields, 0.0)
                for batch in loaders["train"]:
                    batch = move_batch(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    if hasattr(model, "training_step"):
                        prediction, loss, components = model.training_step(batch, criterion)
                    else:
                        prediction = model(batch["inputs"], batch["observed_mask"], batch["time_features"])
                        loss, components = criterion(prediction, batch["target"], batch["target_mask"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Training loss became nonfinite")
                    loss.backward()
                    if train_config.gradient_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.gradient_clip, error_if_nonfinite=True)
                    optimizer.step()
                    totals.update(prediction, batch["target"], batch["target_mask"])
                    size = batch["target"].shape[0]
                    samples += size
                    total_loss += loss.item() * size
                    total_frequency += components["frequency_mae"].item() * size
                    for key in objective_fields:
                        objective_totals[key] += float(components.get(key, 0)) * size
                training = totals.compute()
                validation = evaluate(model, loaders["val"], device)
                row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                       "train_loss": total_loss / samples, "train_mse": training["mse"], "train_mae": training["mae"],
                       "frequency_mae": total_frequency / samples, "val_mse": validation["mse"], "val_mae": validation["mae"],
                       "val_entries": validation["evaluated_entries"], "seconds": time.monotonic() - started}
                row.update({key: value / samples for key, value in objective_totals.items()})
                writer.writerow(row)
                stream.flush()
                history.append(row)
                logger.info("epoch=%d/%d train_loss=%.7f val_mse=%.7f val_mae=%.7f seconds=%.2f", epoch, train_config.epochs,
                            row["train_loss"], validation["mse"], validation["mae"], row["seconds"])
                if validation["mse"] < best_mse:
                    best_mse, best_epoch, stale = validation["mse"], epoch, 0
                    _save_checkpoint(checkpoint, model, model_config, data_config, train_config, bundle, epoch, validation)
                else:
                    stale += 1
                    if stale >= train_config.patience:
                        logger.info("early_stop epoch=%d best_epoch=%d", epoch, best_epoch)
                        break
        saved = load_checkpoint(checkpoint)
        model.load_state_dict(saved["model_state"])
        # The test split is evaluated once, after selecting the checkpoint on validation MSE.
        test_metrics = evaluate(model, loaders["test"], device)
        result = {"status": "complete", "model": selected_model, "dataset": data_config.dataset,
                  "mask_rate": data_config.mask_rate, "loss": train_config.loss, "seed": train_config.seed,
                  "mask_seed": data_config.mask_seed, "best_epoch": best_epoch, "epochs_run": len(history),
                  "validation": saved["validation"], "test": test_metrics, "metric_units": "training-standardized",
                  "evaluation_scope": "artificially hidden entries with ground truth", "checkpoint": str(checkpoint), "run_dir": str(run_dir)}
        write_json(run_dir / "metrics.json", result)
        logger.info("test mse=%.7f mae=%.7f entries=%d checkpoint=%s", test_metrics["mse"], test_metrics["mae"],
                    test_metrics["evaluated_entries"], checkpoint)
        return result
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


def test_checkpoint(checkpoint_path, data_root=None, device="auto", batch_size=None, num_workers=0):
    saved = load_checkpoint(checkpoint_path)
    training = TrainConfig(**saved["train_config"])
    if batch_size is None:
        batch_size = training.batch_size
    seed_everything(training.seed, training.deterministic)
    config = dict(saved["data_config"])
    if data_root is not None:
        config["data_root"] = str(data_root)
    bundle = load_data(DataConfig(**config), scaler=saved["scaler"])
    if bundle.metadata["sha256"] != saved["data_metadata"]["sha256"]:
        kind = "NPZ" if bundle.metadata.get("sample_unit") == "patient" else "CSV"
        raise ValueError(kind + " content differs from the file used to train this checkpoint")
    if bundle.metadata["bounds"] != saved["data_metadata"]["bounds"]:
        raise ValueError("Data split boundaries differ from the checkpoint")
    if bundle.metadata.get("split_record_ids") != saved["data_metadata"].get("split_record_ids"):
        raise ValueError("Patient split IDs differ from the checkpoint")
    selected_device = resolve_device(device)
    model_config = checkpoint_model_config(saved)
    model = build_model(model_config).to(selected_device)
    model.load_state_dict(saved["model_state"])
    loader = make_loader(bundle.datasets["test"], batch_size, num_workers, seed=training.seed + 2,
                         pin_memory=selected_device.type == "cuda")
    return {"model": model_name(model_config), "dataset": config["dataset"], "mask_rate": config["mask_rate"], "best_epoch": saved["best_epoch"],
            "test": evaluate(model, loader, selected_device), "metric_units": "training-standardized",
            "evaluation_scope": "artificially hidden entries with ground truth", "checkpoint": str(Path(checkpoint_path).resolve())}
