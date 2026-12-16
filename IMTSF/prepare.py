"""Prepare the four raw IMTS datasets without filling missing measurements."""

import argparse
import csv
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from .data import file_hash, save_ragged


P12_COLUMNS = ["Age","Gender","Height","ICUType","Albumin","ALP","ALT","AST","Bilirubin","BUN",
               "Cholesterol","Creatinine","DiasABP","FiO2","GCS","Glucose","HCO3","HCT","HR","K",
               "Lactate","Mg","MAP","MechVent","Na","NIDiasABP","NIMAP","NISysABP","PaCO2","PaO2",
               "pH","Platelets","RespRate","SaO2","SysABP","Temp","TroponinI","TroponinT","Urine","WBC","Weight"]
ACTIVITY_TAGS = ["010-000-024-033","010-000-030-096","020-000-033-111","020-000-032-221"]


def p12(root):
    columns = P12_COLUMNS
    lookup = {name:i for i,name in enumerate(columns)}
    def records():
        for part in "abc":
            with tarfile.open(root / f"set-{part}.tar.gz", "r|gz") as archive:
                for member in archive:
                    if not member.isfile() or not member.name.endswith(".txt"):
                        continue
                    rows = {}
                    stream = io.StringIO(archive.extractfile(member).read().decode("utf-8"))
                    for row in csv.DictReader(stream):
                        feature = row["Parameter"]
                        if feature not in lookup:
                            continue
                        value = float(row["Value"])
                        if value < 0 or not np.isfinite(value):
                            continue
                        hour,minute = map(int,row["Time"].split(":"))
                        time = hour + minute/60
                        key = (time,lookup[feature])
                        total,count = rows.get(key,(0.,0))
                        rows[key] = (total+value,count+1)
                    times = np.array(sorted(set(k[0] for k in rows)))
                    values = np.full((len(times),len(columns)),np.nan,np.float32)
                    indices = {v:i for i,v in enumerate(times)}
                    for (time,channel),(total,count) in rows.items():
                        values[indices[time],channel] = total/count
                    identifier = Path(member.name).stem
                    yield identifier,identifier,times,values
    return records(),columns,{"time_unit":"hour","aggregation":"mean for repeated (native timestamp, variable)",
                               "static_variables":"observed only at their recorded timestamps; no forward fill"}


def activity(root):
    frame = pd.read_csv(root/"ConfLongDemo_JSI.txt",header=None,
                        names=["record","tag","tick","date","x","y","z","label"])
    columns = [f"{tag}_{axis}" for tag in ACTIVITY_TAGS for axis in "xyz"]
    def records():
        for record,group in frame.groupby("record",sort=True):
            # Integer ticks avoid precision loss before rounding to milliseconds.
            ticks = group["tick"].to_numpy(np.int64)
            relative = np.rint((ticks-ticks.min())/10000).astype(np.int64)
            table = []
            for tag_index,tag in enumerate(ACTIVITY_TAGS):
                selected = group["tag"].to_numpy() == tag
                part = pd.DataFrame(group.loc[selected,["x","y","z"]].to_numpy(),index=relative[selected],
                                    columns=columns[tag_index*3:tag_index*3+3])
                table.append(part.groupby(level=0).mean())
            wide = pd.concat(table,axis=1).sort_index()
            # Keep the source record intact; horizon/stride are applied after group splitting.
            yield str(record),str(record)[0],wide.index.to_numpy(),wide.to_numpy()
    return records(),columns,{"time_unit":"millisecond","segmentation":"at training time, stride equals prediction duration by default",
                               "group_unit":"person (first character of activity record)","quantization":"nearest millisecond"}


def ushcn(root):
    frame = pd.read_csv(root/"small_chunked_sporadic.csv")
    columns = [f"Value_{i}" for i in range(5)]
    def records():
        for identifier,group in frame.groupby("ID",sort=True):
            group = group.sort_values("Time")
            values = group[columns].to_numpy(np.float32)
            mask = group[[f"Mask_{i}" for i in range(5)]].to_numpy().astype(bool)
            values[~mask] = np.nan
            wide = pd.DataFrame(values,index=group["Time"].to_numpy()).groupby(level=0).mean().sort_index()
            yield str(identifier),str(identifier),wide.index.to_numpy(),wide.to_numpy()
    return records(),columns,{"time_unit":"source Time units","input":"provided sporadic subset; original masks preserved",
                               "group_unit":"source ID"}


def seabirds(root):
    frame = pd.read_csv(root/"seabirds.csv")
    columns = ["lat","lon","alt"]
    frame = frame[frame["variable"].isin(columns)]
    def records():
        for identifier,group in frame.groupby("bird",sort=True):
            wide = group.pivot_table(index="date_time",columns="variable",values="value",aggfunc="mean").reindex(columns=columns).sort_index()
            times = (wide.index.to_numpy(np.float64)-wide.index.min())/60
            yield str(identifier),str(identifier),times,wide.to_numpy()
    return records(),columns,{"time_unit":"minute","group_unit":"bird","variables":columns,
                               "aggregation":"mean for repeated (bird, timestamp, variable)"}


PREPARERS = {"P12":p12,"HumanActivity":activity,"USHCN":ushcn,"Seabirds":seabirds}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=[*PREPARERS,"all"],required=True)
    parser.add_argument("--profile", choices=["project", "apn"], default="project")
    parser.add_argument("--raw-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,required=True)
    args = parser.parse_args(argv)
    if args.profile == "apn":
        from .apn import APN_DATASETS, prepare_apn
        for name in APN_DATASETS if args.dataset == "all" else [args.dataset]:
            print(json.dumps(prepare_apn(name, args.raw_root, args.output_root/name/"data.npz")), flush=True)
        return
    for name in PREPARERS if args.dataset == "all" else [args.dataset]:
        source = args.raw_root/name
        records,columns,metadata = PREPARERS[name](source)
        metadata.update(dataset=name,raw_files={p.name:file_hash(p) for p in source.iterdir() if p.is_file() and p.suffix in {".gz",".txt",".csv"}},
                        protocol="raw preparation only; forecasting horizons and split are set explicitly at training time")
        print(json.dumps(save_ragged(args.output_root/name/"data.npz",records,columns,metadata)),flush=True)


if __name__ == "__main__":
    main()
