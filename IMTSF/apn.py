"""Data conventions ported from APN f0d6eeb7, with project forecast horizons.

APN's public scripts have different horizons from the supplied AdaLoss paper.
P12 remains the explicitly selected 24h/24h task. This module does not claim
to reproduce unpublished AdaLoss splits or its Seabirds pipeline.
"""

import csv
import io
import math
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ForecastDataset, RaggedData, Standardizer, save_ragged, file_hash, validate_protocol


APN_COMMIT = "f0d6eeb7a2ee2d7c76475bf725b7ea25f98af3f4"
APN_DATASETS = ("P12", "HumanActivity", "USHCN", "Seabirds")
SEABIRDS_SOURCE_COMMIT = "ef68a051b4a3aaa76413392e862ba5434fde4ba7"
P12_VARIABLES = ["pH", "PaCO2", "PaO2", "FiO2", "MechVent", "DiasABP", "HR", "MAP",
                 "SysABP", "Temp", "GCS", "Urine", "Weight", "HCT", "BUN", "Creatinine",
                 "Glucose", "HCO3", "Mg", "Platelets", "K", "Na", "WBC", "NIDiasABP",
                 "NIMAP", "NISysABP", "RespRate", "ALP", "ALT", "AST", "Bilirubin",
                 "SaO2", "Lactate", "Albumin", "TroponinT", "Cholesterol", "TroponinI"]
ACTIVITY_TAGS = ("010-000-024-033", "010-000-030-096", "020-000-033-111", "020-000-032-221")


def identity_scaler(channels):
    return Standardizer(np.zeros(channels, np.float32), np.ones(channels, np.float32),
                        np.zeros(channels, np.int64))


def hourly_p12(stream):
    """Hourly means; preserve boundary measurements and flush the final bin.

    APN's published reader drops the first observation after a changed hour,
    omits the last bin, and lacks a TroponinI counter. Those parser defects are
    not copied. The hourly resolution and dynamic-variable list are retained.
    """
    lookup = {name: index for index, name in enumerate(P12_VARIABLES)}
    sums, counts = {}, {}
    for row in csv.DictReader(stream):
        name = row["Parameter"]
        hour, minute = map(int, row["Time"].split(":"))
        if name not in lookup or name == "Weight" and hour == minute == 0:
            continue
        value = float(row["Value"])
        if not np.isfinite(value):
            continue
        key = (hour, lookup[name])
        sums[key] = sums.get(key, 0.) + value
        counts[key] = counts.get(key, 0) + 1
    times = np.array(sorted({key[0] for key in sums}), np.float64)
    values = np.full((len(times), len(P12_VARIABLES)), np.nan, np.float64)
    positions = {time: index for index, time in enumerate(times)}
    for (time, channel), value in sums.items():
        values[positions[time], channel] = value / counts[(time, channel)]
    return times, values


def p12_records(root):
    records = []
    for part in "abc":
        with tarfile.open(Path(root) / ("set-" + part + ".tar.gz"), "r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".txt"):
                    stream = io.StringIO(archive.extractfile(member).read().decode("utf-8"))
                    times, values = hourly_p12(stream)
                    if len(times):
                        identifier = Path(member.name).stem
                        records.append((identifier, identifier, times, values))
    return records


def filter_p12(records):
    """APN global population standardization followed by strict +/-5 sigma mask.

    Kept raw values and the pre-filter scaler are saved separately, so the
    training engine applies this transformation once and can invert metrics.
    """
    all_values = np.concatenate([row[3] for row in records])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(all_values, axis=0)
        scale = np.nanstd(all_values, axis=0)
        normalized = (all_values - mean) / scale
    valid = (normalized > -5) & (normalized < 5)
    keep = valid.any(axis=0)
    columns = np.asarray(P12_VARIABLES)[keep].tolist()
    filtered, offset = [], 0
    for identifier, group, times, values in records:
        mask = valid[offset:offset + len(values), keep]
        filtered.append((identifier, group, times, np.where(mask, values[:, keep], np.nan)))
        offset += len(values)
    scaler = Standardizer(mean[keep], scale[keep], valid[:, keep].sum(0))
    return filtered, columns, scaler, [name for name, selected in zip(P12_VARIABLES, keep) if not selected]


def activity_records(root):
    frame = pd.read_csv(Path(root) / "ConfLongDemo_JSI.txt", header=None,
                        names=["record", "tag", "tick", "date", "x", "y", "z", "label"])
    columns = [tag + "_" + axis for tag in ACTIVITY_TAGS for axis in "xyz"]
    records = []
    for identifier, group in frame.groupby("record", sort=False):
        ticks = group["tick"].to_numpy(np.float64)
        # Match APN's float tick subtraction and round-to-nearest millisecond.
        relative = np.rint((ticks - ticks[0]) / 10000).astype(np.int64)
        parts = []
        for channel, tag in enumerate(ACTIVITY_TAGS):
            selected = group["tag"].to_numpy() == tag
            part = pd.DataFrame(group.loc[selected, ["x", "y", "z"]].to_numpy(np.float32),
                                index=relative[selected], columns=columns[channel*3:channel*3+3])
            parts.append(part.groupby(level=0).mean())
        wide = pd.concat(parts, axis=1).sort_index()
        records.append((str(identifier), str(identifier), wide.index.to_numpy(), wide.to_numpy()))
    return records, columns


def ushcn_records(root):
    dtypes = {"ID": "int16", "Time": "float32"}
    dtypes.update({"Value_" + str(i): "float32" for i in range(5)})
    frame = pd.read_csv(Path(root) / "small_chunked_sporadic.csv", dtype=dtypes)
    columns = ["Value_" + str(i) for i in range(5)]
    records = []
    for identifier, group in frame.groupby("ID", sort=True):
        values = group[columns].to_numpy(np.float32)
        mask = group[["Mask_" + str(i) for i in range(5)]].to_numpy(bool)
        values[~mask] = np.nan
        wide = pd.DataFrame(values, index=group["Time"].to_numpy()).groupby(level=0).mean().sort_index()
        records.append((str(identifier), str(identifier), wide.index.to_numpy(), wide.to_numpy()))
    return records, columns


def seabirds_records(root):
    """One original trajectory per bird; tid identifies an observation, not a trip."""
    frame = pd.read_csv(Path(root) / "seabirds.csv")
    frame = frame[frame["variable"].isin(["lat", "lon", "alt"])]
    columns, records, species = ["lat", "lon", "alt"], [], {}
    for identifier, group in frame.groupby("bird", sort=True):
        if group["species"].nunique() != 1:
            raise ValueError("A bird must have one species for the fixed stratified split")
        wide = group.pivot_table(index="date_time", columns="variable", values="value", aggfunc="mean")
        wide = wide.reindex(columns=columns).sort_index()
        times = (wide.index.to_numpy(np.float64) - wide.index.min()) / 60
        records.append((str(identifier), str(identifier), times, wide.to_numpy()))
        species[str(identifier)] = str(group["species"].iloc[0])
    return records, columns, species


def prepare_apn(name, raw_root, destination):
    root = Path(raw_root) / name
    metadata = {"dataset": name, "preparation_profile": "apn-aligned-v1", "upstream_commit": APN_COMMIT,
                "raw_files": {p.name: file_hash(p) for p in root.iterdir() if p.is_file()},
                "adaloss_exact_reproduction": False}
    if name == "P12":
        records, columns, scaler, removed = filter_p12(p12_records(root))
        metadata.update(time_unit="hour", normalization_scope="all_records_before_split_APN",
                        value_scaler=scaler.state(), outlier_filter="strict -5 < standardized value < 5",
                        dropped_columns=removed, resolution="hourly mean",
                        parser_corrections=["retain first value in changed hour", "flush final hour", "TroponinI counter"],
                        window_override="selected project task: 24h context / 24h forecast")
    elif name == "HumanActivity":
        records, columns = activity_records(root)
        metadata.update(time_unit="millisecond", normalization_scope="identity_APN_native_coordinates",
                        group_unit="record; sequential 81/9/10 split", resolution="nearest millisecond",
                        parser_corrections=["sort non-monotone sensor timestamps chronologically"])
    elif name == "USHCN":
        records, columns = ushcn_records(root)
        metadata.update(time_unit="source Time units", normalization_scope="identity_APN_provided_values",
                        group_unit="source ID; APN fold 0, split seed 432")
    elif name == "Seabirds":
        records, columns, species = seabirds_records(root)
        metadata.update(time_unit="minute", normalization_scope="training_windows_only",
                        group_unit="bird; species-stratified two-stage 90/10 split", species=species,
                        split_seed=2026, upstream_commit=SEABIRDS_SOURCE_COMMIT,
                        training_reference_commit=APN_COMMIT,
                        upstream_repository="https://github.com/fspinna/pyrregular",
                        window_policy="one 100min/100min forecast window per bird; project interpretation",
                        time_normalization="fixed observation-plus-prediction episode span",
                        author_forecasting_configuration_verified=False,
                        split_adaptation="species stratification from data publisher; APN-style 81/9/10 ratios, not publisher classification 70/30")
    else:
        raise ValueError("No verified APN preparation for " + name)
    times = np.concatenate([np.asarray(row[2]) for row in records])
    metadata["model_time_range"] = [float(times.min()), float(times.max())]
    return save_ragged(destination, records, columns, metadata, keep_empty_rows=True)


def apn_split(data):
    """Same two-stage sklearn split and order, without changing training RNG."""
    ids = data.series_ids.copy()
    if len(ids) < 4:
        raise ValueError("APN split needs at least four source records")
    if data.metadata["dataset"] == "Seabirds":
        from sklearn.model_selection import train_test_split
        labels = np.array([data.metadata["species"][identifier] for identifier in ids])
        seed = data.metadata["split_seed"]
        seen, test, seen_labels, _ = train_test_split(ids, labels, test_size=.1, random_state=seed, stratify=labels)
        train, val = train_test_split(seen, test_size=.1, random_state=seed, stratify=seen_labels)
    elif data.metadata["dataset"] == "USHCN":
        random = np.random.RandomState(432)
        order = random.permutation(len(ids))
        n_test = math.ceil(len(ids) * .1)
        test, seen = ids[order[:n_test]], ids[order[n_test:]]
        order = random.permutation(len(seen))
        n_val = math.ceil(len(seen) * .1)
        val, train = seen[order[:n_val]], seen[order[n_val:]]
    else:
        end = int(len(ids) * .9)
        seen, test = ids[:end], ids[end:]
        end = int(len(seen) * .9)
        train, val = seen[:end], seen[end:]
    return {"train": train.tolist(), "val": val.tolist(), "test": test.tolist()}


class APNForecastDataset(ForecastDataset):
    def __init__(self, data, groups, window, scaler=None):
        name = data.metadata["dataset"]
        validate_protocol(name, window)
        if name not in APN_DATASETS:
            raise ValueError("No verified APN dataset adapter for " + name)
        self.data, self.groups, self.window, self.scaler = data, list(groups), window, scaler
        if not set(groups).issubset(set(data.series_ids)):
            raise ValueError("APN split contains unknown source records")
        if name == "USHCN" and (window.mode != "duration-count" or window.stride):
            raise ValueError("APN USHCN uses an observation cutoff followed by a count of timestamps")
        if name == "HumanActivity" and (window.mode != "duration" or window.stride != 4000):
            raise ValueError("APN HumanActivity uses duration windows with a 4000ms stride")
        if name == "Seabirds" and (window.mode != "duration" or window.stride):
            raise ValueError("Aligned Seabirds uses one duration window per bird")
        self.windows, self.forecast_origins, self.excluded_series = [], [], []
        for series in np.flatnonzero(np.isin(data.series_ids, groups)):
            left, right = data.indptr[series:series+2]
            times = data.times[left:right]
            starts = range(0, int(times[-1]) - int(window.observation), 4000) if name == "HumanActivity" else [0.]
            before = len(self.windows)
            for start in starts:
                boundary = start + window.observation - (0.5 if name == "USHCN" else 0.)
                a = left + np.searchsorted(times, start, side="left")
                b = left + np.searchsorted(times, boundary, side="right" if name == "USHCN" else "left")
                if window.mode == "duration-count":
                    c = min(right, b + int(window.prediction))
                else:
                    end = start + window.observation + window.prediction
                    c = left + np.searchsorted(times, end, side="right" if end >= times[-1] else "left")
                if a < b < c and np.isfinite(data.values[a:b]).any() and np.isfinite(data.values[b:c]).any():
                    self.windows.append((int(series), int(a), int(b), int(c)))
                    self.forecast_origins.append(boundary)
            if before == len(self.windows):
                self.excluded_series.append(str(data.series_ids[series]))
        if not self.windows:
            raise ValueError("No usable APN forecasting windows")

    def __getitem__(self, index):
        series, a, b, c = self.windows[index]
        values, target = self.data.values[a:b].copy(), self.data.values[b:c].copy()
        if self.scaler is not None:
            values, target = self.scaler.transform(values), self.scaler.transform(target)
        native = self.data.times
        if self.data.metadata["dataset"] == "HumanActivity":
            origin, end = native[a], native[c-1] + 1
        elif self.data.metadata["dataset"] == "Seabirds":
            origin, end = 0., self.window.observation + self.window.prediction
        else:
            origin, end = self.data.metadata["model_time_range"]
        scale = max(float(end - origin), 1.)
        query = ((native[b:c] - origin) / scale).astype(np.float32)
        return {"values": values, "mask": np.isfinite(values), "target": target,
                "target_mask": np.isfinite(target), "times": ((native[a:b] - origin) / scale).astype(np.float32),
                "query_times": query, "db_loss_times": query.copy(),
                "loss_times": (native[b:c] - self.forecast_origins[index]).astype(np.float32),
                "series_id": str(self.data.series_ids[series])}


def load_apn_datasets(data, window, split=None, scaler=None):
    if data.metadata.get("preparation_profile") != "apn-aligned-v1":
        raise ValueError("APN profile requires separately prepared apn-aligned-v1 data")
    split = apn_split(data) if split is None else split
    if scaler is None:
        if data.metadata["dataset"] == "Seabirds":
            scaler = Standardizer.fit(APNForecastDataset(data, split["train"], window))
        else:
            scaler = (Standardizer.from_state(data.metadata["value_scaler"]) if data.metadata["dataset"] == "P12"
                      else identity_scaler(data.channels))
    datasets = {name: APNForecastDataset(data, groups, window, scaler) for name, groups in split.items()}
    return split, scaler, datasets
