"""Run as `python -m Imputation.run train ...` or `python Imputation/run.py ...`."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Imputation.data import DATASET_FILES, DataConfig, default_patch_shape
from Imputation.engine import TrainConfig, test_checkpoint, train, write_json
from Imputation.models import (BRITSConfig, GRINConfig, DLinearConfig, MODEL_CONFIGS, ModelConfig, PatchTSTConfig,
                               TimesNetConfig)


REPO_ROOT = Path(__file__).resolve().parent.parent


def build_parser():
    parser = argparse.ArgumentParser(description="Time-series missing-value imputation")
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("train", help="Train, select on validation MSE, then test once")
    fitting.add_argument("--model", choices=list(MODEL_CONFIGS), default="iTransformer")
    fitting.add_argument("--dataset", choices=list(DATASET_FILES) + ["custom"], default="Weather")
    fitting.add_argument("--data-root", default=str(REPO_ROOT / "dataset/Imputation"))
    fitting.add_argument("--data-path", help="Prepared CSV/NPZ relative to data-root, or an absolute path")
    fitting.add_argument("--columns", nargs="+", help="Optional numeric feature columns, in model order")
    fitting.add_argument("--seq-len", type=int, help="Defaults: BeijingAir 24, ItalyAir 12, P12 48, other datasets 96")
    fitting.add_argument("--mask-rate", type=float, default=0.25)
    fitting.add_argument("--mask-seed", type=int, default=2026)
    fitting.add_argument("--stride", type=int, help="New datasets default to nonoverlapping samples; other CSVs default to 1")
    fitting.add_argument("--split-seed", type=int, default=2026, help="P12 patient split seed, independent of mask/training seeds")
    fitting.add_argument("--split-mode", choices=["benchmark", "ratio"], default="benchmark")
    fitting.add_argument("--train-ratio", type=float, default=0.7)
    fitting.add_argument("--val-ratio", type=float, default=0.1)
    fitting.add_argument("--d-model", type=int, default=128)
    fitting.add_argument("--d-ff", type=int, default=128)
    fitting.add_argument("--n-heads", type=int, default=8)
    fitting.add_argument("--e-layers", type=int, default=2)
    fitting.add_argument("--dropout", type=float, default=0.1)
    fitting.add_argument("--activation", choices=["relu", "gelu"], default="gelu")
    fitting.add_argument("--no-norm", action="store_true", help="Disable per-window observed-only normalization")
    fitting.add_argument("--moving-avg", type=int, default=25, help="DLinear moving-average kernel, positive and odd")
    fitting.add_argument("--individual", action="store_true", help="DLinear: use a separate pair of heads per variable")
    fitting.add_argument("--patch-len", type=int, help="PatchTST patch length; default 4 for windows shorter than 16, otherwise 16")
    fitting.add_argument("--patch-stride", type=int, help="PatchTST patch stride; default 2 for short windows, otherwise 8")
    fitting.add_argument("--top-k", type=int, default=5, help="TimesNet number of periods")
    fitting.add_argument("--num-kernels", type=int, default=6, help="TimesNet Inception kernel count")
    fitting.add_argument("--hidden-size", type=int, default=64, help="BRITS/GRIN recurrent hidden size")
    fitting.add_argument("--reconstruction-weight", type=float, default=1.0, help="BRITS visible reconstruction weight")
    fitting.add_argument("--consistency-weight", type=float, default=0.1, help="BRITS bidirectional consistency weight")
    fitting.add_argument("--auxiliary-weight", type=float, default=1.0, help="GRIN weight per auxiliary prediction branch")
    fitting.add_argument("--graph-layers", type=int, default=1)
    fitting.add_argument("--graph-kernel-size", type=int, default=2)
    fitting.add_argument("--graph-decoder-order", type=int, default=1)
    fitting.add_argument("--graph-embedding-size", type=int, default=8)
    fitting.add_argument("--graph-layer-norm", action="store_true")
    fitting.add_argument("--graph-global-attention", action="store_true")
    fitting.add_argument("--adjacency-path", help="GRIN: ordered .npy matrix or .npz with adjacency and optional columns")
    fitting.add_argument("--graph-threshold", type=float, default=0.1)
    fitting.add_argument("--graph-top-k", type=int, default=8, help="GRIN: symmetrized top-k graph; 0 keeps all eligible edges")
    fitting.add_argument("--graph-min-overlap", type=int, default=3)
    fitting.add_argument("--epochs", type=int, default=10)
    fitting.add_argument("--patience", type=int, default=3)
    fitting.add_argument("--learning-rate", type=float, default=0.001)
    fitting.add_argument("--batch-size", type=int, default=16)
    fitting.add_argument("--num-workers", type=int, default=0)
    fitting.add_argument("--seed", type=int, default=2026)
    fitting.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    fitting.add_argument("--loss", choices=["mse", "fredf", "dbloss", "coloss", "fredf_coloss"], default="mse")
    fitting.add_argument("--frequency-weight", type=float, default=0.5, help="FreDF frequency weight; temporal weight is 1 minus this value")
    fitting.add_argument("--db-alpha", type=float, default=0.2, help="DBLoss EMA coefficient")
    fitting.add_argument("--db-beta", type=float, default=0.5, help="DBLoss seasonal weight; trend weight is 1 minus this value")
    fitting.add_argument("--cv-alpha", type=float, default=0.4, help="CoLoss temporal MSE weight")
    fitting.add_argument("--cv-beta", type=float, default=0.6, help="CoLoss patch-difference weight")
    fitting.add_argument("--cv-aux-weight", type=float, default=0.1,
                         help="FreDF+CoLoss: add this weight times patch-difference MAE to FreDF; 0 recovers FreDF")
    fitting.add_argument("--loss-patch-len", type=int, help="Actual CoLoss timesteps per patch; defaults to 16 or 12 for short windows")
    fitting.add_argument("--num-pairs", default="4096", help="CoLoss random pair draws or max for all eligible pairs")
    fitting.add_argument("--lr-schedule", choices=["type1", "constant"], default="type1")
    fitting.add_argument("--gradient-clip", type=float, default=0.0)
    fitting.add_argument("--allow-nondeterministic", action="store_true")
    fitting.add_argument("--output-root", default=str(REPO_ROOT / "runs/imputation"))
    fitting.add_argument("--run-name", help="Optional unique directory name under output-root")
    testing = commands.add_parser("test", help="Evaluate a saved best.pt using its frozen scaler and masks")
    testing.add_argument("--checkpoint", required=True)
    testing.add_argument("--data-root", help="Override data location, keeping the same CSV content")
    testing.add_argument("--device", default="auto")
    testing.add_argument("--batch-size", type=int, help="Defaults to the batch size saved in the checkpoint")
    testing.add_argument("--num-workers", type=int, default=0)
    testing.add_argument("--output", help="Optional metrics JSON output")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "test":
        result = test_checkpoint(args.checkpoint, args.data_root, args.device, args.batch_size, args.num_workers)
        if args.output:
            path = Path(args.output).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, result)
    else:
        data_config = DataConfig(args.data_root, args.dataset, args.data_path, args.seq_len, args.mask_rate,
                                 args.mask_seed, args.stride, args.split_mode, args.train_ratio, args.val_ratio,
                                 args.columns, args.split_seed)
        seq_len = data_config.seq_len
        if args.model == "DLinear":
            model_config = DLinearConfig(seq_len=seq_len, moving_avg=args.moving_avg, individual=args.individual)
        elif args.model == "TimesNet":
            model_config = TimesNetConfig(seq_len=seq_len, d_model=args.d_model, d_ff=args.d_ff,
                                         e_layers=args.e_layers, dropout=args.dropout, top_k=args.top_k,
                                         num_kernels=args.num_kernels, use_norm=not args.no_norm)
        elif args.model == "BRITS":
            model_config = BRITSConfig(seq_len=seq_len, hidden_size=args.hidden_size,
                                      reconstruction_weight=args.reconstruction_weight,
                                      consistency_weight=args.consistency_weight)
        elif args.model == "GRIN":
            model_config = GRINConfig(seq_len=seq_len, hidden_size=args.hidden_size, d_ff=args.d_ff,
                                     n_layers=args.graph_layers, kernel_size=args.graph_kernel_size,
                                     decoder_order=args.graph_decoder_order, embedding_size=args.graph_embedding_size,
                                     dropout=args.dropout, layer_norm=args.graph_layer_norm,
                                     global_attention=args.graph_global_attention, adjacency_path=args.adjacency_path,
                                     graph_threshold=args.graph_threshold, graph_top_k=args.graph_top_k,
                                     graph_min_overlap=args.graph_min_overlap, auxiliary_weight=args.auxiliary_weight)
        elif args.model == "PatchTST":
            patch_len, patch_stride = default_patch_shape(seq_len)
            model_config = PatchTSTConfig(seq_len=seq_len, d_model=args.d_model, d_ff=args.d_ff,
                                         n_heads=args.n_heads, e_layers=args.e_layers, dropout=args.dropout,
                                         activation=args.activation, use_norm=not args.no_norm,
                                         patch_len=args.patch_len if args.patch_len is not None else patch_len,
                                         stride=args.patch_stride if args.patch_stride is not None else patch_stride)
        else:
            model_config = ModelConfig(seq_len, args.d_model, args.d_ff, args.n_heads, args.e_layers,
                                       args.dropout, args.activation, not args.no_norm)
        train_config = TrainConfig(args.epochs, args.patience, args.learning_rate, args.batch_size, args.num_workers,
                                   args.seed, args.device, args.loss, args.frequency_weight, args.lr_schedule,
                                   args.gradient_clip, not args.allow_nondeterministic,
                                   db_alpha=args.db_alpha, db_beta=args.db_beta, cv_alpha=args.cv_alpha,
                                   cv_beta=args.cv_beta, num_pairs=args.num_pairs, cv_aux_weight=args.cv_aux_weight,
                                   loss_patch_len=args.loss_patch_len if args.loss_patch_len is not None else
                                   (16 if seq_len >= 16 and seq_len % 16 == 0 else min(12, seq_len)))
        result = train(data_config, model_config, train_config, args.output_root, args.run_name)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
