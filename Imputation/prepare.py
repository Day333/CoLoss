"""Prepare original UCI/PhysioNet archives without filling natural missing values."""

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import zipfile

import numpy as np
import pandas as pd

from .data import file_sha256


AIR_FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
# The 35 variables selected by TSI-Bench's dataset_generating_point01.py.
P12_FEATURES = ["DiasABP", "HR", "Na", "Lactate", "NIDiasABP", "PaO2", "WBC", "pH", "Albumin",
                "ALT", "Glucose", "SaO2", "Temp", "AST", "Bilirubin", "HCO3", "BUN", "RespRate",
                "Mg", "HCT", "SysABP", "FiO2", "K", "GCS", "Cholesterol", "NISysABP", "TroponinT",
                "MAP", "TroponinI", "PaCO2", "Platelets", "Urine", "NIMAP", "Creatinine", "ALP"]
SOURCE_FILES = {
    "BeijingAir": ["beijing_multi_site_air_quality.zip"],
    "ItalyAir": ["air_quality.zip"],
    "PhysioNet2012": ["set-a.tar.gz", "Outcomes-a.txt"],
}
REFERENCE = "https://github.com/WenjieDu/Awesome_Imputation/blob/main/benchmark_code/data/dataset_generating_point01.py"


def prepare_beijing(path):
    stations = {}
    with zipfile.ZipFile(path) as outer:
        bad = outer.testzip()
        if bad:
            raise ValueError("Corrupt UCI archive member: " + bad)
        nested = [name for name in outer.namelist() if Path(name).name == "PRSA2017_Data_20130301-20170228.zip"]
        source = zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) if nested else outer
        try:
            bad = source.testzip()
            if bad:
                raise ValueError("Corrupt station archive member: " + bad)
            members = sorted(name for name in source.namelist() if Path(name).name.startswith("PRSA_Data_") and name.endswith(".csv"))
            for name in members:
                frame = pd.read_csv(io.BytesIO(source.read(name)))
                names = frame["station"].unique()
                if len(names) != 1 or names[0] in stations:
                    raise ValueError("Each station CSV must identify one distinct station")
                dates = pd.to_datetime(frame[["year", "month", "day", "hour"]])
                if dates.duplicated().any():
                    raise ValueError("Duplicated timestamps in station " + str(names[0]))
                values = frame[AIR_FEATURES].apply(pd.to_numeric, errors="raise")
                values.index = pd.DatetimeIndex(dates)
                stations[str(names[0])] = values.sort_index()
        finally:
            if source is not outer:
                source.close()
    if len(stations) != 12:
        raise ValueError("BeijingAir requires all 12 station CSVs")
    dates = next(iter(stations.values())).index
    if any(not frame.index.equals(dates) for frame in stations.values()):
        raise ValueError("Station timestamps are not aligned")
    expected = pd.date_range(dates[0], dates[-1], freq="h")
    if not dates.equals(expected):
        raise ValueError("BeijingAir timestamps must form a complete hourly grid")
    frames = []
    for station in sorted(stations):
        frame = stations[station].copy()
        frame.columns = [station + "_" + name for name in AIR_FEATURES]
        frames.append(frame)
    output = pd.concat(frames, axis=1)
    output.index.name = "date"
    return output.reset_index(), {"stations": sorted(stations), "variables": 132,
                                   "natural_missing": "NA retained; categorical wind direction excluded"}


def prepare_italy(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError("Corrupt ItalyAir archive")
        name = next(name for name in archive.namelist() if Path(name).name == "AirQualityUCI.csv")
        frame = pd.read_csv(io.BytesIO(archive.read(name)), sep=";", decimal=",")
    frame = frame.loc[frame["Date"].notna()].copy()
    dates = pd.to_datetime(frame["Date"] + " " + frame["Time"], format="%d/%m/%Y %H.%M.%S")
    columns = [name for name in frame.columns if name not in {"Date", "Time"} and not name.startswith("Unnamed:")]
    if len(columns) != 13:
        raise ValueError("ItalyAir requires 13 measurement variables")
    values = frame[columns].apply(pd.to_numeric, errors="raise").replace(-200, np.nan)
    values.index = pd.DatetimeIndex(dates)
    values = values.sort_index()
    if values.index.has_duplicates or not values.index.equals(pd.date_range(values.index[0], values.index[-1], freq="h")):
        raise ValueError("ItalyAir timestamps must form a complete hourly grid")
    values.index.name = "date"
    return values.reset_index(), {"variables": 13, "natural_missing": "-200 converted to NaN; no interpolation"}


def prepare_physionet(path, outcomes_path):
    outcomes = pd.read_csv(outcomes_path).set_index("RecordID")["In-hospital_death"]
    values, record_ids, labels, dropped, single_observation = [], [], [], [], []
    # Read once in physical archive order: seeking between sorted members of a
    # gzip stream repeatedly decompresses the archive on real P12 downloads.
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            record_id = int(Path(member.name).stem)
            with archive.extractfile(member) as stream:
                frame = pd.read_csv(io.BytesIO(stream.read()))
            parts = frame["Time"].str.split(":", expand=True).astype(int)
            if parts.shape[1] != 2 or (parts[0] < 0).any() or ((parts[1] < 0) | (parts[1] > 59)).any():
                raise ValueError("Invalid elapsed time for patient " + str(record_id))
            frame["hour"] = parts[0]
            if frame["hour"].nunique() <= 1:
                dropped.append({"record_id": record_id, "reason": "no temporal observations"})
                continue
            frame["Value"] = pd.to_numeric(frame["Value"], errors="raise")
            selected = frame.loc[(frame["hour"] < 48) & frame["Parameter"].isin(P12_FEATURES) & (frame["Value"] >= 0)]
            pivot = selected.pivot_table(index="hour", columns="Parameter", values="Value", aggfunc="mean")
            patient = pivot.reindex(index=range(48), columns=P12_FEATURES).to_numpy(dtype=np.float32)
            observed_count = int(np.isfinite(patient).sum())
            if observed_count == 0:
                dropped.append({"record_id": record_id, "reason": "no valid selected observations"})
                continue
            if observed_count == 1:
                single_observation.append(record_id)
            if record_id not in outcomes.index or outcomes.loc[record_id] not in {0, 1}:
                raise ValueError("Missing binary outcome for patient " + str(record_id))
            values.append(patient)
            record_ids.append(record_id)
            labels.append(int(outcomes.loc[record_id]))
    if not values or len(set(record_ids)) != len(record_ids):
        raise ValueError("P12 needs nonempty, distinct patient records")
    order = np.argsort(record_ids)
    arrays = {"values": np.stack(values)[order], "record_ids": np.asarray(record_ids, dtype=np.int64)[order],
              "labels": np.asarray(labels, dtype=np.int64)[order], "columns": np.asarray(P12_FEATURES)}
    dropped.sort(key=lambda item: item["record_id"])
    return arrays, {"subset": "A", "patients": len(values), "seq_len": 48, "variables": len(P12_FEATURES),
                    "dropped_records": dropped, "single_observation_patients": sorted(single_observation),
                    "aggregation": "floor elapsed hours; mean repeated variable/hour observations; retain hours 0..47",
                    "natural_missing": "negative unknown values excluded; unobserved entries remain NaN",
                    "reference": REFERENCE, "labels_usage": "patient split stratification only; never model inputs"}


def prepare_dataset(source_root, data_root, name):
    destination = Path(data_root).expanduser().resolve() / "imputation" / name
    raw_dir = destination / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources = {}
    for filename in SOURCE_FILES[name]:
        source = Path(source_root).expanduser() / name / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        digest = file_sha256(source)
        target = raw_dir / filename
        if target.exists() and file_sha256(target) != digest:
            raise FileExistsError("Different raw file already exists: " + str(target))
        if not target.exists():
            shutil.copyfile(source, target)
        sources[filename] = digest
    output = destination / ("data.npz" if name == "PhysioNet2012" else "data.csv")
    provenance = destination / "preprocessing.json"
    if output.exists():
        previous = json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else {}
        if previous.get("preparation_version") == 1 and previous.get("source_sha256") == sources and previous.get("sha256") == file_sha256(output):
            return previous
        raise FileExistsError("Prepared data already exists with different provenance: " + str(output))
    temporary = output.with_name(output.name + ".tmp")
    try:
        if name == "BeijingAir":
            frame, details = prepare_beijing(raw_dir / SOURCE_FILES[name][0])
        elif name == "ItalyAir":
            frame, details = prepare_italy(raw_dir / SOURCE_FILES[name][0])
        else:
            arrays, details = prepare_physionet(raw_dir / "set-a.tar.gz", raw_dir / "Outcomes-a.txt")
        if name == "PhysioNet2012":
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            observed = np.isfinite(arrays["values"])
        else:
            frame.to_csv(temporary, index=False, date_format="%Y-%m-%d %H:%M:%S")
            observed = frame.drop(columns="date").notna().to_numpy()
            details["rows"] = len(frame)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    metadata = {"dataset": name, "preparation_version": 1, "source_sha256": sources,
                "path": str(output), "sha256": file_sha256(output),
                "natural_missing_rate": float(1 - observed.mean()), "details": details,
                "created_at_utc": datetime.now(timezone.utc).isoformat()}
    provenance.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Folder containing BeijingAir/, ItalyAir/, PhysioNet2012/ original files")
    parser.add_argument("--data-root", default=str(Path(__file__).resolve().parent.parent / "dataset"))
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCE_FILES), default=list(SOURCE_FILES))
    args = parser.parse_args(argv)
    results = [prepare_dataset(args.source_root, args.data_root, name) for name in args.datasets]
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
