"""Train or evaluate the four irregular forecasting backbones."""

import argparse
import json
from pathlib import Path

from .data import WindowConfig, validate_protocol
from .engine import test, train
from .models import MODEL_CONFIGS
from .losses import LossConfig
from .presets import APN_MODELS, APN_TRAINING, APN_WINDOWS, PROJECT_WINDOWS


def patch_length(value):
    if value == "full":
        return value
    try:
        length = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected a positive integer or full") from error
    if length < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer or full")
    return length


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("train")
    p.add_argument("--model",choices=MODEL_CONFIGS,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dataset",choices=["P12","HumanActivity","USHCN","Seabirds"],help="Use the documented project horizon interpretation")
    p.add_argument("--observation",type=float)
    p.add_argument("--prediction",type=float)
    p.add_argument("--window-mode",choices=["duration","count","duration-count"])
    p.add_argument("--stride",type=float)
    p.add_argument("--model-config",type=Path,help="JSON object of model dimensions")
    p.add_argument("--data-profile", choices=["auto", "project", "apn"], default="auto")
    p.add_argument("--dry-run", action="store_true", help="Print resolved settings without training or writing files")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--loss",choices=["mse","dbloss","coloss","dbloss_coloss","fredf"],default="mse")
    p.add_argument("--db-tau-init",type=float,default=.2,help="Adaptive DBLoss initial tau in normalized time units")
    p.add_argument("--cv-weight-mode",choices=["adaptive","fixed"],default="adaptive")
    p.add_argument("--cv-alpha-init","--cv-alpha",dest="cv_alpha",type=float,default=.4,help="CoLoss fixed MSE weight or initial adaptive MSE weight")
    p.add_argument("--cv-beta-init","--cv-beta",dest="cv_beta",type=float,default=.6,help="CoLoss fixed difference MAE weight or initial adaptive weight")
    p.add_argument("--loss-patch-len",type=patch_length,help="CoLoss reference intervals per time patch; default full for hybrid, 12 otherwise")
    p.add_argument("--num-pairs",default="4096",help="CoLoss random pair draws per sample, or max")
    p.add_argument("--loss-time-unit",type=float,help="Native reference unit; DBLoss defaults to context duration, CoLoss and FreDF to training gaps")
    p.add_argument("--freq-horizon",type=float,help="FreDF reference forecast duration in native units; defaults to the duration window or a training fit")
    p.add_argument("--cv-aux-weight",type=float,default=.1,help="Hybrid coefficient: DBLoss + weight * CoLoss difference MAE")
    p.add_argument("--cv-time-unit",type=float,help="Hybrid CoLoss native-time reference interval; defaults to training median gaps")
    p.add_argument("--epochs",type=int)
    p.add_argument("--patience",type=int)
    p.add_argument("--batch-size",type=int)
    p.add_argument("--learning-rate",type=float)
    p.add_argument("--device",default="cpu")
    p.add_argument("--max-batches",type=int,help="Smoke test only; marks outputs as smoke_test")
    p = sub.add_parser("test")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--device",default="cpu")
    args = parser.parse_args(argv)
    if args.command == "test":
        result = test(args.checkpoint,args.data,args.batch_size,args.device)
    else:
        sidecar = args.data.with_suffix(".json")
        data_metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        profile = args.data_profile
        if profile == "auto":
            profile = "apn" if data_metadata.get("preparation_profile") == "apn-aligned-v1" else "project"
        dataset_name = args.dataset or data_metadata.get("dataset")
        preset = {}
        training = {"epochs": 100, "patience": 10, "batch_size": 64, "learning_rate": .001}
        dimensions = {}
        if profile == "apn":
            if dataset_name not in APN_WINDOWS:
                parser.error("Aligned profile supports P12, HumanActivity, USHCN and Seabirds")
            preset = APN_WINDOWS[dataset_name]
            selected = APN_MODELS[args.model][dataset_name]
            dimensions.update(selected["model_config"])
            training.update(APN_TRAINING)
            training.update(selected["training"])
        elif dataset_name:
            preset = PROJECT_WINDOWS[dataset_name]
        options = {key:getattr(args,key) if getattr(args,key) is not None else preset.get(key)
                   for key in ("observation","prediction","stride")}
        mode = args.window_mode or preset.get("mode")
        if mode is None or options["observation"] is None or options["prediction"] is None:
            parser.error("Supply --dataset or explicit --observation, --prediction, --window-mode")
        options["stride"] = options["stride"] or 0
        window = WindowConfig(mode=mode,**options)
        try:
            validate_protocol(dataset_name,window)
        except ValueError as error:
            parser.error(str(error))
        if profile == "apn" and args.model in {"Hi-Patch", "PatchGNN"}:
            nominal_span = ({"P12": 48, "HumanActivity": 4000, "USHCN": 200}.get(dataset_name)
                            if dataset_name != "Seabirds" else window.observation + window.prediction)
            dimensions["context_end"] = window.observation / nominal_span
        if args.model_config:
            dimensions.update(json.loads(args.model_config.read_text(encoding="utf-8")))
        config = MODEL_CONFIGS[args.model](**dimensions)
        for key in training:
            if getattr(args, key) is not None:
                training[key] = getattr(args, key)
        patch_len = args.loss_patch_len if args.loss_patch_len is not None else ("full" if args.loss == "dbloss_coloss" else 12)
        loss_config = LossConfig(name=args.loss,db_tau_init=args.db_tau_init,cv_alpha=args.cv_alpha,cv_beta=args.cv_beta,
                                 loss_patch_len=patch_len,num_pairs=args.num_pairs,time_unit=args.loss_time_unit,
                                 cv_weight_mode=args.cv_weight_mode,cv_aux_weight=args.cv_aux_weight,cv_time_unit=args.cv_time_unit,
                                 freq_horizon=args.freq_horizon)
        if args.dry_run:
            from dataclasses import asdict
            result = {"model": args.model, "dataset": dataset_name, "data_profile": profile,
                      "data": str(args.data), "output": str(args.output), "seed": args.seed,
                      "model_config": asdict(config), "window": asdict(window), "training": training,
                      "loss_config": asdict(loss_config)}
        else:
            result = train(args.data,config,window,args.output,seed=args.seed,**training,
                           device=args.device,max_batches=args.max_batches,loss_config=loss_config,
                           data_profile=profile)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
