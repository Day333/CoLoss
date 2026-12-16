"""Run GMTSF MSE or prior-graph CoLoss with the existing model pipelines."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "LBNL": ("LBNL", "building59.csv"),
    "BTS_A": ("BTS-Lite/Site_A", "BTS_A.csv"),
    "BTS_B": ("BTS-Lite/Site_B", "BTS_B.csv"),
    "BTS_C": ("BTS-Lite/Site_C", "BTS_C.csv"),
    "Mortar_bldg40": ("Mortar-Lite/bldg40", "mortar_bldg40.csv"),
    "Mortar_bldg6": ("Mortar-Lite/bldg6", "mortar_bldg6.csv"),
    "Mortar_bldg8": ("Mortar-Lite/bldg8", "mortar_bldg8.csv"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", required=True, choices=("iTransformer", "DLinear", "TimeFilter"))
    result.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    result.add_argument("--loss", choices=("MSE", "CoLoss"), default="MSE")
    result.add_argument("--alpha_add_loss", type=float, default=0.4, help="MSE weight; CoLoss weights must sum to one")
    result.add_argument("--beta_add_loss", type=float, default=0.6, help="Prior-graph difference weight")
    patches = result.add_mutually_exclusive_group()
    patches.add_argument("--cv_num_patches", type=int, default=None, help="Default: one full-horizon patch")
    patches.add_argument("--cv_patch_len", type=int, default=None)
    result.add_argument("--cv_edge_chunk_size", type=int, default=64)
    result.add_argument("--num_pairs", default="max")
    result.add_argument("--data_root", type=Path,
                        default=Path(os.environ.get("TSL_DATA_ROOT", str(ROOT.parent / "dataset" / "GMTSF"))))
    result.add_argument("--output_root", type=Path,
                        default=Path(os.environ.get("TSL_RUN_ROOT", str(ROOT.parent / "runs"))) / "gmtsf")
    result.add_argument("--run_dir", type=Path, help="Exact directory for a queued run; must not already exist")
    result.add_argument("--pred_len", type=int, default=96)
    result.add_argument("--seq_len", type=int, default=96)
    result.add_argument("--label_len", type=int, default=48)
    result.add_argument("--seed", type=int, default=2026)
    result.add_argument("--train_epochs", type=int, default=10)
    result.add_argument("--patience", type=int, default=3)
    result.add_argument("--batch_size", type=int, default=32)
    result.add_argument("--eval_batch_size", type=int, default=32)
    result.add_argument("--num_workers", type=int, default=2)
    result.add_argument("--learning_rate", type=float, default=1e-4)
    result.add_argument("--d_model", type=int, default=512)
    result.add_argument("--d_ff", type=int, default=2048)
    result.add_argument("--e_layers", type=int, default=2)
    result.add_argument("--n_heads", type=int)
    result.add_argument("--timefilter_patch_len", type=int, default=16)
    result.add_argument("--gpu", type=int, help="Physical GPU index; otherwise inherit CUDA_VISIBLE_DEVICES")
    result.add_argument("--device", choices=("auto", "cpu"), default="auto")
    result.add_argument("--dry-run", action="store_true", help="Validate and print a command without creating run files")
    return result


def prepare(args):
    relative, filename = DATASETS[args.dataset]
    folder = args.data_root.resolve() / relative
    metadata_path = folder / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    columns = metadata["column_order"]
    with (folder / filename).open(encoding="utf-8", newline="") as stream:
        if next(csv.reader(stream)) != ["date"] + columns:
            raise ValueError("CSV and graph metadata column orders differ")
    fingerprints = {"metadata.json": sha256(metadata_path)}
    for name in (filename, "adjacency.npy"):
        path = folder / name
        fingerprints[name] = sha256(path)
        expected = metadata.get("artifacts", {}).get(name)
        if expected and fingerprints[name] != expected:
            raise ValueError(f"Dataset artifact changed: {path}")
    if metadata.get("scaling", {}).get("csv_is_scaled", False):
        raise ValueError("GMTSF expects unscaled CSV values; loaders fit scaling on training data")
    length = metadata["rows"]
    train, test = int(length * .7), int(length * .2)
    if min(args.seq_len, args.pred_len, args.batch_size, args.eval_batch_size, args.train_epochs, args.patience) <= 0:
        raise ValueError("Lengths, batch sizes, epochs and patience must be positive")
    if not 0 <= args.label_len <= args.seq_len:
        raise ValueError("label_len must lie between zero and seq_len")
    if train < args.seq_len + args.pred_len or min(length - train - test, test) < args.pred_len:
        raise ValueError("Dataset partitions are too short for these window lengths")
    if args.model == "TimeFilter" and (args.timefilter_patch_len <= 0 or args.seq_len % args.timefilter_patch_len):
        raise ValueError("TimeFilter model patch length must divide seq_len")
    if args.device == "cpu" and args.gpu is not None:
        raise ValueError("Choose either CPU or a GPU index")
    cv_count, cv_length = None, None
    if args.loss == "CoLoss":
        value = (args.cv_patch_len if args.cv_patch_len is not None else
                 args.cv_num_patches if args.cv_num_patches is not None else 1)
        if value <= 0 or value > args.pred_len or args.pred_len % value:
            raise ValueError("CoLoss patch length/count must be a positive divisor of pred_len")
        cv_length = value if args.cv_patch_len is not None else args.pred_len // value
        cv_count = args.pred_len // cv_length
        if not all(math.isfinite(w) and w >= 0 for w in (args.alpha_add_loss, args.beta_add_loss)):
            raise ValueError("CoLoss weights must be finite and nonnegative")
        if not math.isclose(args.alpha_add_loss + args.beta_add_loss, 1.0, rel_tol=0, abs_tol=1e-8):
            raise ValueError("MSE and graph-difference weights must sum to one")
        if args.cv_edge_chunk_size <= 0 or (args.num_pairs != "max" and not args.num_pairs.isdigit()):
            raise ValueError("Invalid CoLoss edge chunk size or pair count")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    model_id = f"GMTSF_{args.dataset}_h{args.pred_len}_s{args.seed}"
    if args.loss == "CoLoss":
        model_id += "_coloss"
    output = (args.run_dir.resolve() if args.run_dir else
              args.output_root.resolve() / f"{args.model}_{args.loss.lower()}_{model_id}_{stamp}")
    command = [sys.executable, "-u", str(ROOT / args.model / "run.py"),
               "--is_training", "1", "--model_id", model_id, "--model", args.model,
               "--data", "custom", "--root_path", str(folder), "--data_path", filename,
               "--features", "M", "--target", columns[-1], "--freq", "t", "--embed", "timeF",
               "--enc_in", str(len(columns)), "--dec_in", str(len(columns)), "--c_out", str(len(columns)),
               "--seq_len", str(args.seq_len), "--label_len", str(args.label_len), "--pred_len", str(args.pred_len),
               "--seed", str(args.seed), "--train_epochs", str(args.train_epochs), "--patience", str(args.patience),
               "--batch_size", str(args.batch_size), "--eval_batch_size", str(args.eval_batch_size),
               "--num_workers", str(args.num_workers), "--learning_rate", str(args.learning_rate),
               "--d_model", str(args.d_model), "--d_ff", str(args.d_ff), "--e_layers", str(args.e_layers),
               "--n_heads", str(args.n_heads or (4 if args.model == "TimeFilter" else 8)),
               "--loss", "MSE", "--add_loss", "coloss" if args.loss == "CoLoss" else "None", "--lradj", "type1",
               "--checkpoints", str(output / "checkpoints"), "--gpu", "0", "--itr", "1"]
    if args.loss == "CoLoss":
        command += ["--cv_num_patches", str(cv_count), "--cv_graph_path", str(folder / "adjacency.npy"),
                    "--cv_edge_chunk_size", str(args.cv_edge_chunk_size), "--num_pairs", args.num_pairs,
                    "--alpha_add_loss", str(args.alpha_add_loss), "--beta_add_loss", str(args.beta_add_loss)]
    if args.model != "iTransformer":
        command += ["--task_name", "long_term_forecast"]
    if args.model == "TimeFilter":
        command += ["--patch_len", str(args.timefilter_patch_len)]
    environment = os.environ.copy()
    environment.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if args.device == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    elif args.gpu is not None:
        if args.gpu < 0:
            raise ValueError("GPU index must be nonnegative")
        environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    return {"model": args.model, "dataset": args.dataset, "loss": args.loss, "seed": args.seed,
            "argv": command, "cwd": str(output / "work"), "output": str(output),
            "CUDA_VISIBLE_DEVICES": environment.get("CUDA_VISIBLE_DEVICES"),
            "dataset_fingerprints": fingerprints, "graph_used_by_mse": False,
            "graph_used_by_coloss": args.loss == "CoLoss", "cv_num_patches": cv_count, "cv_patch_len": cv_length,
            "alpha_add_loss": args.alpha_add_loss if args.loss == "CoLoss" else None,
            "beta_add_loss": args.beta_add_loss if args.loss == "CoLoss" else None,
            "expected_test_elements": (test - args.pred_len + 1) * args.pred_len * len(columns)}, environment


def main():
    options = parser()
    args = options.parse_args()
    try:
        plan, environment = prepare(args)
    except (ValueError, FileNotFoundError) as error:
        options.error(str(error))
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    Path(plan["cwd"]).mkdir()
    (output / "command.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    state = {"status": "running", "model": args.model, "dataset": args.dataset,
             "loss": args.loss, "seed": args.seed, "pred_len": args.pred_len}
    state_path = output / "state.json"
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    try:
        with (output / "train.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(plan["argv"], cwd=plan["cwd"], env=environment,
                                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        if result.returncode:
            raise RuntimeError(f"Training exited with code {result.returncode}; see {output / 'train.log'}")
        metrics_files = list((output / "work/results").glob("*/metrics.json"))
        checkpoints = list((output / "checkpoints").glob("*/checkpoint.pth"))
        if len(metrics_files) != 1 or len(checkpoints) != 1:
            raise RuntimeError("Expected one metrics file and one retained best checkpoint")
        metrics = json.loads(metrics_files[0].read_text(encoding="utf-8"))
        if metrics["test_elements"] != plan["expected_test_elements"]:
            raise RuntimeError("Test evaluation did not cover all forecast windows")
        if not all(math.isfinite(metrics[k]) for k in ("mse", "mae", "smape", "msmape")):
            raise RuntimeError("Nonfinite test metrics")
        if args.loss == "CoLoss":
            graph_record = checkpoints[0].parent / "coloss_graph.json"
            if not graph_record.is_file():
                raise RuntimeError("Missing record of the prior graph used by CoLoss")
            state["graph_record"] = str(graph_record)
        state.update(status="complete", metrics=str(metrics_files[0]), checkpoint=str(checkpoints[0]))
    except BaseException as error:
        state.update(status="failed", error=str(error))
        raise
    finally:
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
