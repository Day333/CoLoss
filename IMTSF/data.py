"""Ragged observed/query data, group splits, and training-only normalization."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class WindowConfig:
    observation: float
    prediction: float
    mode: str
    stride: float = 0

    def __post_init__(self):
        if self.mode not in {"duration", "count", "duration-count"}:
            raise ValueError("mode must be duration, count, or duration-count")
        if self.observation <= 0 or self.prediction <= 0 or self.stride < 0:
            raise ValueError("Window lengths must be positive and stride nonnegative")
        if self.mode == "count" and any(int(v) != v for v in (self.observation, self.prediction, self.stride)):
            raise ValueError("Count windows require integer lengths")
        if self.mode == "duration-count" and int(self.prediction) != self.prediction:
            raise ValueError("duration-count requires an integer prediction count")


P12_WINDOW = WindowConfig(24, 24, "duration", 0)


def validate_protocol(dataset, window):
    if dataset == "P12" and window != P12_WINDOW:
        raise ValueError("P12 supports only 24 hours of context followed by 24 hours of prediction (duration, stride=0)")


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RaggedData:
    def __init__(self, path):
        self.path = Path(path).resolve()
        metadata_path = self.path.with_suffix(".json")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        with np.load(self.path, allow_pickle=False) as data:
            self.values = data["values"].astype(np.float32)
            self.times = data["times"].astype(np.float64)
            self.indptr = data["indptr"].astype(np.int64)
            self.series_ids = data["series_ids"].astype(str)
            self.group_ids = data["group_ids"].astype(str)
            self.columns = data["columns"].astype(str)
        if self.values.ndim != 2 or self.times.shape != self.values.shape[:1]:
            raise ValueError("Invalid ragged value/time shape")
        if len(self.indptr) != len(self.series_ids) + 1 or len(self.group_ids) != len(self.series_ids):
            raise ValueError("Invalid ragged series index")
        if self.indptr[0] != 0 or self.indptr[-1] != len(self.values) or (np.diff(self.indptr) < 1).any():
            raise ValueError("Series must be nonempty and partition the values")
        if len(set(self.series_ids)) != len(self.series_ids) or self.values.shape[1] != len(self.columns):
            raise ValueError("Duplicate series identifiers or invalid columns")
        if np.isinf(self.values).any() or not np.isfinite(self.times).all():
            raise ValueError("Infinite values or invalid timestamps")
        for start, end in zip(self.indptr[:-1], self.indptr[1:]):
            if (np.diff(self.times[start:end]) <= 0).any():
                raise ValueError("Native timestamps within a series must increase strictly")

    @property
    def channels(self):
        return len(self.columns)


def group_split(data, seed=2026, fractions=(0.8, 0.1, 0.1)):
    if len(fractions) != 3 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
        raise ValueError("Expected three positive split fractions summing to one")
    groups = np.unique(data.group_ids)
    if len(groups) < 3:
        raise ValueError("At least three independent groups are required")
    groups = np.random.default_rng(seed).permutation(groups)
    n_train = min(len(groups) - 2, max(1, int(len(groups) * fractions[0])))
    n_val = min(len(groups) - n_train - 1, max(1, int(len(groups) * fractions[1])))
    return {"train": groups[:n_train].tolist(), "val": groups[n_train:n_train+n_val].tolist(),
            "test": groups[n_train+n_val:].tolist()}


class ForecastDataset(Dataset):
    def __init__(self, data, groups, window, scaler=None):
        self.data, self.window, self.scaler = data, window, scaler
        validate_protocol(data.metadata.get("dataset"), window)
        self.groups = list(groups)
        if not set(groups).issubset(set(data.group_ids)):
            raise ValueError("Split contains unknown groups")
        self.windows = []
        self.forecast_origins = []
        self.excluded_series = []
        for series in np.flatnonzero(np.isin(data.group_ids, groups)):
            left, right = data.indptr[series:series+2]
            t = data.times[left:right]
            before = len(self.windows)
            if window.mode == "count":
                obs, pred = int(window.observation), int(window.prediction)
                stride = int(window.stride) or obs + pred
                candidates = ((left+s, left+s+obs, left+s+obs+pred, None) for s in range(0, len(t)-obs-pred+1, stride))
            else:
                span = window.observation + (window.prediction if window.mode == "duration" else 0)
                # Like the original patch-model activity loader, allow a final
                # shorter forecast interval if there is still a future target.
                starts = [0.] if not window.stride else np.arange(0, max(0., t[-1]-window.observation), window.stride)
                candidates = []
                for start in starts:
                    a = left + np.searchsorted(t, start, side="left")
                    b = left + np.searchsorted(t, start+window.observation, side="left")
                    c = ((right if start+span >= t[-1] else left + np.searchsorted(t, start+span, side="left")) if window.mode == "duration"
                         else min(right, b + int(window.prediction)))
                    candidates.append((a,b,c,float(start+window.observation)))
            for a,b,c,forecast_start in candidates:
                if a < b < c and np.isfinite(data.values[a:b]).any() and np.isfinite(data.values[b:c]).any():
                    self.windows.append((int(series),int(a),int(b),int(c)))
                    self.forecast_origins.append(float(data.times[b]) if forecast_start is None else forecast_start)
            if len(self.windows) == before:
                self.excluded_series.append(str(data.series_ids[series]))
        if not self.windows:
            raise ValueError("No valid forecasting windows. Check horizon units against the native timestamp range.")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        series,a,b,c = self.windows[index]
        values, target = self.data.values[a:b].copy(), self.data.values[b:c].copy()
        if self.scaler is not None:
            values = self.scaler.transform(values)
            target = self.scaler.transform(target)
        times = self.data.times[a:b]
        origin, scale = times[0], max(float(times[-1] - times[0]), 1.)
        return {"values": values, "times": ((times-origin)/scale).astype(np.float32),
                "mask": np.isfinite(values), "target": target, "target_mask": np.isfinite(target),
                "query_times": ((self.data.times[b:c]-origin)/scale).astype(np.float32),
                "loss_times": (self.data.times[b:c]-self.forecast_origins[index]).astype(np.float32),
                "series_id": str(self.data.series_ids[series])}


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray
    count: np.ndarray

    @classmethod
    def fit(cls, dataset):
        # Each raw training row is counted once, even for overlapping windows.
        chosen = np.zeros(len(dataset.data.values), dtype=bool)
        for _,a,_,c in dataset.windows:
            chosen[a:c] = True
        x = dataset.data.values[chosen].astype(np.float64)
        valid = np.isfinite(x)
        count = valid.sum(0)
        mean = np.where(valid, x, 0).sum(0) / np.maximum(count,1)
        variance = np.where(valid, (x-mean)**2, 0).sum(0) / np.maximum(count,1)
        scale = np.sqrt(variance)
        scale[(scale < 1e-8) | (count == 0)] = 1
        return cls(mean.astype(np.float32), scale.astype(np.float32), count)

    def transform(self, values):
        return (values-self.mean)/self.scale

    def state(self):
        return {key: value.tolist() for key,value in asdict(self).items()}

    @classmethod
    def from_state(cls, state):
        return cls(np.asarray(state["mean"],np.float32),np.asarray(state["scale"],np.float32),
                   np.asarray(state["count"],np.int64))


def collate(batch):
    B, C = len(batch), batch[0]["values"].shape[-1]
    T, Q = max(len(s["times"]) for s in batch), max(len(s["query_times"]) for s in batch)
    result = {"values": torch.zeros(B,T,C), "times": torch.zeros(B,T), "mask": torch.zeros(B,T,C,dtype=torch.bool),
              "target": torch.zeros(B,Q,C), "query_times": torch.zeros(B,Q),
              "target_mask": torch.zeros(B,Q,C,dtype=torch.bool), "query_valid": torch.zeros(B,Q,dtype=torch.bool), "series_id": []}
    if all("loss_times" in sample for sample in batch):
        result["loss_times"] = torch.zeros(B,Q)
    if all("db_loss_times" in sample for sample in batch):
        result["db_loss_times"] = torch.zeros(B,Q)
    for i,sample in enumerate(batch):
        t,q = len(sample["times"]), len(sample["query_times"])
        for key in ("values", "mask", "target", "target_mask"):
            length = t if key in {"values","mask"} else q
            result[key][i,:length] = torch.from_numpy(np.nan_to_num(sample[key],nan=0))
        for key,length in (("times",t),("query_times",q)):
            result[key][i,:length] = torch.from_numpy(sample[key])
            result[key][i,length:] = float(sample[key][-1])
        result["query_valid"][i,:q] = True
        for key in ("loss_times", "db_loss_times"):
            if key in result:
                result[key][i,:q] = torch.from_numpy(sample[key])
                result[key][i,q:] = float(sample[key][-1])
        result["series_id"].append(sample["series_id"])
    return result


def save_ragged(path, records, columns, metadata, *, keep_empty_rows=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Prepared data already exists: {path}")
    ids,groups,times,values,indptr = [],[],[],[],[0]
    for identifier,group,t,x in records:
        t,x = np.asarray(t,np.float64),np.asarray(x,np.float32)
        if not keep_empty_rows:
            keep = np.isfinite(x).any(axis=1)
            t,x = t[keep],x[keep]
        if not len(t):
            continue
        ids.append(str(identifier));groups.append(str(group));times.append(t);values.append(x)
        indptr.append(indptr[-1]+len(t))
    if not ids:
        raise ValueError("No usable series")
    np.savez_compressed(path,values=np.concatenate(values),times=np.concatenate(times),indptr=np.array(indptr),
                        series_ids=np.array(ids),group_ids=np.array(groups),columns=np.array(columns))
    # Validate before exposing the preparation as successful.
    data = RaggedData(path)
    metadata.update(series=len(ids),channels=len(columns),rows=len(data.values),sha256=file_hash(path),
                    time_range=[float(data.times.min()),float(data.times.max())])
    path.with_suffix(".json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    return metadata
