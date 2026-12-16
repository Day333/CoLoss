"""Chronological CSV/patient splits, train-only scaling and reproducible masks."""

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


DATASET_FILES = {
    "ETTh1": "ETT-small/ETTh1.csv",
    "ETTh2": "ETT-small/ETTh2.csv",
    "ETTm1": "ETT-small/ETTm1.csv",
    "ETTm2": "ETT-small/ETTm2.csv",
    "ECL": "electricity/electricity.csv",
    "Weather": "weather/weather.csv",
    "Traffic": "traffic/traffic.csv",
    "BeijingAir": "BeijingAir/data.csv",
    "ItalyAir": "ItalyAir/data.csv",
    "PhysioNet2012": "PhysioNet2012/data.npz",
}
DATASET_DEFAULTS = {"BeijingAir": (24, 24), "ItalyAir": (12, 12), "PhysioNet2012": (48, 48)}


def default_patch_shape(seq_len):
    return (min(4, seq_len), max(1, min(4, seq_len) // 2)) if seq_len < 16 else (16, 8)


@dataclass
class DataConfig:
    data_root: str
    dataset: str = "Weather"
    data_path: Optional[str] = None
    seq_len: Optional[int] = None
    mask_rate: float = 0.25
    mask_seed: int = 2026
    stride: Optional[int] = None
    split_mode: str = "benchmark"
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    columns: Optional[list] = None
    split_seed: int = 2026

    def __post_init__(self):
        defaults = DATASET_DEFAULTS.get(self.dataset, (96, 1))
        if self.seq_len is None:
            self.seq_len = defaults[0]
        if self.stride is None:
            self.stride = self.seq_len if self.dataset in DATASET_DEFAULTS else defaults[1]
        if self.seq_len < 1 or self.stride < 1:
            raise ValueError("seq_len and stride must be positive")
        if not 0 < self.mask_rate < 1:
            raise ValueError("mask_rate must be strictly between 0 and 1")
        if self.split_mode not in {"benchmark", "ratio"}:
            raise ValueError("split_mode must be benchmark or ratio")
        if self.train_ratio <= 0 or self.val_ratio <= 0 or self.train_ratio + self.val_ratio >= 1:
            raise ValueError("Train, validation and test must all have positive ratios")
        if self.mask_seed < 0:
            raise ValueError("mask_seed must be nonnegative")
        if not 0 <= self.split_seed < 2**32:
            raise ValueError("split_seed must be in [0, 2**32)")


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def resolve_csv(config):
    root = Path(config.data_root).expanduser()
    if config.data_path:
        path = Path(config.data_path).expanduser()
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise FileNotFoundError(path)
        return path.resolve()
    if config.dataset not in DATASET_FILES:
        raise ValueError("A custom dataset requires --data-path")
    relative = Path(DATASET_FILES[config.dataset])
    candidates = [root / relative]
    if config.dataset in DATASET_DEFAULTS:
        candidates.append(root / "imputation" / relative)
    candidates.append(root / relative.name)
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError("Cannot find %s below %s; set --data-path explicitly" % (relative, root))


def split_bounds(config, length, dates=None):
    if config.split_mode == "benchmark" and config.dataset.startswith("ETT"):
        multiplier = 4 if config.dataset.startswith("ETTm") else 1
        month = 30 * 24 * multiplier
        train_end, val_end, test_end = 12 * month, 16 * month, 20 * month
        if length < test_end:
            raise ValueError("ETT benchmark split needs %d rows; use --split-mode ratio for short files" % test_end)
    elif config.split_mode == "benchmark" and config.dataset == "BeijingAir":
        if dates is None:
            raise ValueError("BeijingAir benchmark splitting requires timestamps")
        dates = pd.DatetimeIndex(dates)
        if dates[0] != pd.Timestamp("2013-03-01") or dates[-1] != pd.Timestamp("2017-02-28 23:00:00"):
            raise ValueError("BeijingAir benchmark needs the complete 2013/03..2017/02 series; use --split-mode ratio for shorter files")
        train_end = int(dates.searchsorted(pd.Timestamp("2015-07-01")))
        val_end = int(dates.searchsorted(pd.Timestamp("2016-05-01")))
        test_end = length
    elif config.split_mode == "benchmark" and config.dataset == "ItalyAir":
        held_out = round(length * 0.2)
        train_end, val_end, test_end = length - 2 * held_out, length - held_out, length
    else:
        train_end = int(length * config.train_ratio)
        test_end = length
        # Match the usual custom-CSV 70/10/20 integer rounding.
        val_end = length - int(length * (1 - config.train_ratio - config.val_ratio))
    bounds = {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, test_end)}
    for name, (start, end) in bounds.items():
        if end - start < config.seq_len:
            raise ValueError("%s has %d rows, fewer than seq_len=%d" % (name, end - start, config.seq_len))
    return bounds


def calendar_features(frame):
    date_column = next((col for col in frame.columns if col.lower() in {"date", "timestamp"}), None)
    if date_column is None:
        return np.empty((len(frame), 0), dtype=np.float32), []
    dates = pd.to_datetime(frame[date_column], errors="raise")
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("Timestamps must be valid and chronologically ordered")
    features = [dates.dt.hour / 23 - 0.5, dates.dt.dayofweek / 6 - 0.5,
                (dates.dt.day - 1) / 30 - 0.5, (dates.dt.dayofyear - 1) / 365 - 0.5]
    names = ["hour", "day_of_week", "day_of_month", "day_of_year"]
    if len(dates) > 1 and dates.diff().dropna().median() < pd.Timedelta(hours=1):
        features.insert(0, dates.dt.minute / 59 - 0.5)
        names.insert(0, "minute")
    return np.stack(features, axis=1).astype(np.float32), names


class WindowDataset(Dataset):
    def __init__(self, values, available, time_features, config, split, offset=0):
        self.values = values
        self.available = available
        self.time_features = time_features
        self.config = config
        self.split = split
        self.offset = offset
        self.epoch = 0
        starts = np.arange(0, len(values) - config.seq_len + 1, config.stride)
        prefix = np.r_[0, np.cumsum(available.sum(axis=1), dtype=np.int64)]
        self.starts = starts[prefix[starts + config.seq_len] - prefix[starts] >= 2]
        if not len(self.starts):
            raise ValueError("%s has no windows with at least two observed values" % split)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index])
        stop = start + self.config.seq_len
        return masked_sample(self.values[start:stop], self.available[start:stop], self.time_features[start:stop],
                             self.config, self.split, self.epoch, start, self.offset + start)


def masked_sample(values, available, time_features, config, split, epoch, key, start):
    target = torch.from_numpy(values.copy())
    available = torch.from_numpy(available.copy())
    epoch = epoch if split == "train" else 0
    seed = (config.mask_seed + {"train": 0, "val": 1_000_003, "test": 2_000_003}[split]
            + epoch * 10_000_019 + key) % (2**63 - 1)
    generator = torch.Generator().manual_seed(seed)
    hidden = (torch.rand(target.shape, generator=generator) < config.mask_rate) & available
    indices = available.flatten().nonzero().flatten()
    if not hidden.any():
        hidden.view(-1)[indices[torch.randint(len(indices), (1,), generator=generator)]] = True
    if len(indices) > 1 and torch.equal(hidden, available):
        hidden.view(-1)[indices[torch.randint(len(indices), (1,), generator=generator)]] = False
    observed = available & ~hidden
    return {"inputs": torch.where(observed, target, torch.zeros_like(target)), "target": target,
            "observed_mask": observed, "target_mask": hidden,
            "time_features": torch.from_numpy(time_features.copy()), "start": start}


class PatientDataset(Dataset):
    def __init__(self, values, available, record_ids, config, split):
        self.values, self.available, self.record_ids = values, available, record_ids
        self.config, self.split, self.epoch = config, split, 0
        self.time_features = (np.arange(config.seq_len, dtype=np.float32) / (config.seq_len - 1) - .5)[:, None]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        record_id = int(self.record_ids[index])
        result = masked_sample(self.values[index], self.available[index], self.time_features,
                               self.config, self.split, self.epoch, record_id, int(index))
        result["record_id"] = record_id
        return result


@dataclass
class DataBundle:
    datasets: dict
    scaler: dict
    metadata: dict


def load_data(config: DataConfig, scaler=None):
    path = resolve_csv(config)
    if config.dataset == "PhysioNet2012":
        return load_patients(path, config, scaler)
    frame = pd.read_csv(path)
    if {"date", "data", "cols"}.issubset(frame.columns):
        raise ValueError("Expected a wide CSV (date plus one column per variable), not date/data/cols long format")
    time_features, time_names = calendar_features(frame)
    columns = config.columns or [col for col in frame.columns if col.lower() not in {"date", "timestamp"}]
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Select at least one distinct numeric feature")
    raw = frame[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if np.isinf(raw).any():
        raise ValueError("Input contains infinite values")
    available = np.isfinite(raw)
    date_column = next((col for col in frame.columns if col.lower() in {"date", "timestamp"}), None)
    bounds = split_bounds(config, len(raw), pd.to_datetime(frame[date_column]) if date_column else None)
    train_start, train_end = bounds["train"]
    values, available, scaler = standardize(raw, columns, raw[train_start:train_end], scaler)
    datasets = {}
    for name, (start, end) in bounds.items():
        datasets[name] = WindowDataset(values[start:end], available[start:end], time_features[start:end], config, name, start)
    metadata = {
        "path": str(path), "sha256": file_sha256(path), "rows": len(raw), "columns": list(columns),
        "time_features": time_names, "bounds": {key: list(value) for key, value in bounds.items()},
        "windows": {key: len(value) for key, value in datasets.items()},
        "unused_tail_rows": len(raw) - bounds["test"][1], "natural_missing_rate": float(1 - available.mean()),
        "split_overlap_rows": 0, "metric_units": "training-standardized",
        "mask_policy": "per-window Bernoulli; train changes by epoch; validation/test fixed by seed and start index",
        "config": asdict(config),
    }
    return DataBundle(datasets, scaler, metadata)


def standardize(raw, columns, training_values, scaler=None):
    if np.isinf(raw).any():
        raise ValueError("Input contains infinite values")
    available = np.isfinite(raw)
    if scaler is None:
        train = training_values.reshape(-1, len(columns))
        if not np.isfinite(train).any(axis=0).all():
            raise ValueError("Every selected variable needs at least one observed training value")
        mean, scale = np.nanmean(train, axis=0), np.nanstd(train, axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        scaler = {"columns": list(columns), "mean": mean.tolist(), "scale": scale.tolist()}
    if scaler["columns"] != list(columns):
        raise ValueError("Checkpoint feature columns differ from the dataset")
    mean, scale = np.asarray(scaler["mean"]), np.asarray(scaler["scale"])
    if mean.shape != (len(columns),) or scale.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid checkpoint scaler")
    values = np.where(available, (raw - mean) / scale, 0).astype(np.float32)
    return values, available, scaler


def patient_split_indices(labels, config):
    groups = {name: [] for name in ["train", "val", "test"]}
    for label in sorted(np.unique(labels)):
        indices = np.flatnonzero(labels == label)
        test_ratio = .2 if config.split_mode == "benchmark" else 1 - config.train_ratio - config.val_ratio
        val_ratio = .2 if config.split_mode == "benchmark" else config.val_ratio / (config.train_ratio + config.val_ratio)
        test_size = math.ceil(len(indices) * test_ratio)
        order = np.random.RandomState(config.split_seed).permutation(len(indices))
        train_val, test = indices[order[test_size:]], indices[order[:test_size]]
        val_size = math.ceil(len(train_val) * val_ratio)
        order = np.random.RandomState(config.split_seed).permutation(len(train_val))
        train, val = train_val[order[val_size:]], train_val[order[:val_size]]
        if not min(len(train), len(val), len(test)):
            raise ValueError("Each outcome class needs enough patients for nonempty train/validation/test splits")
        for name, part in [("train", train), ("val", val), ("test", test)]:
            groups[name].extend(part.tolist())
    return {name: np.asarray(sorted(part), dtype=np.int64) for name, part in groups.items()}


def load_patients(path, config, scaler=None):
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["values"].astype(np.float64)
        all_columns = archive["columns"].tolist()
        record_ids = archive["record_ids"].copy()
        labels = archive["labels"].copy()
    if raw.ndim != 3 or raw.shape[1] != 48 or raw.shape[-1] != len(all_columns):
        raise ValueError("P12 data must be shaped [patients, 48, variables]")
    if config.seq_len != 48 or config.stride != 48:
        raise ValueError("PhysioNet2012 uses one 48-hour sample per patient; seq_len and stride must both be 48")
    if len(record_ids) != len(raw) or len(np.unique(record_ids)) != len(raw) or len(labels) != len(raw) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid patient IDs or binary outcomes")
    columns = config.columns or all_columns
    if not columns or len(set(columns)) != len(columns) or not set(columns).issubset(all_columns):
        raise ValueError("Select distinct feature columns from the P12 measurements")
    raw = raw[:, :, [all_columns.index(name) for name in columns]]
    if (np.isfinite(raw).sum(axis=(1, 2)) < 1).any():
        raise ValueError("Each patient needs at least one observed selected value")
    parts = patient_split_indices(labels, config)
    values, available, scaler = standardize(raw, columns, raw[parts["train"]], scaler)
    datasets = {name: PatientDataset(values[indices], available[indices], record_ids[indices], config, name)
                for name, indices in parts.items()}
    metadata = {
        "path": str(path), "sha256": file_sha256(path), "rows": raw.shape[0] * raw.shape[1], "patients": len(raw),
        "columns": list(columns), "time_features": ["elapsed_hour"], "bounds": None,
        "sample_unit": "patient", "split_record_ids": {name: record_ids[part].tolist() for name, part in parts.items()},
        "windows": {key: len(value) for key, value in datasets.items()},
        "class_counts": {name: {str(label): int((labels[part] == label).sum()) for label in [0, 1]} for name, part in parts.items()},
        "natural_missing_rate": float(1 - available.mean()), "unused_tail_rows": 0,
        "split_overlap_rows": 0, "split_overlap_patients": 0, "metric_units": "training-standardized",
        "mask_policy": "Bernoulli on originally observed entries; train changes by epoch; validation/test fixed by seed and patient ID",
        "config": asdict(config),
    }
    return DataBundle(datasets, scaler, metadata)
