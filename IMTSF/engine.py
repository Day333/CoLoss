"""Mask-aware forecast objectives with validation-MSE checkpoint selection."""

from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ForecastDataset, RaggedData, Standardizer, WindowConfig, collate, file_hash, group_split
from .models import MODEL_CONFIGS, bind_channels, build_model, model_name
from .losses import (ForecastLoss, LossConfig, masked_mse, training_time_unit, decomposition_time_unit,
                     frequency_horizon, frequency_bins)

LEARNED_LOSSES = {"dbloss", "coloss", "dbloss_coloss", "fredf"}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _symmetric_percentage_sums(prediction, target, epsilon=0.1):
    """Percentage-error sums on already-selected observed targets (TFB definition)."""
    absolute = (prediction-target).abs()
    denominator = prediction.abs()+target.abs()
    safe = torch.where(denominator == 0, torch.ones_like(denominator), denominator)
    smape = 200*(absolute/safe).sum().item()
    msmape = 200*(absolute/torch.clamp(denominator+epsilon,min=0.5+epsilon)).sum().item()
    return smape,msmape


def loader(dataset, batch_size, shuffle=False, seed=2026):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,collate_fn=collate,
                      drop_last=False,num_workers=0,generator=generator)


def predict(model, batch, device):
    # Labels and label masks never enter the forecasting model.
    return model(*(batch[key].to(device) for key in ("values","times","mask","query_times")))


@torch.no_grad()
def evaluate(model, batches, device, scaler):
    model.eval()
    square,absolute,raw_square,raw_absolute,count = 0.,0.,0.,0.,0
    smape_sum,msmape_sum,raw_smape_sum,raw_msmape_sum = 0.,0.,0.,0.
    scale = torch.tensor(scaler.scale,device=device)
    mean = torch.tensor(scaler.mean,device=device)
    for batch in batches:
        output = predict(model,batch,device)
        mask,target = batch["target_mask"].to(device),batch["target"].to(device)
        delta = output-target
        error = delta[mask].double()
        raw_error = (delta*scale)[mask].double()
        square += error.square().sum().item(); absolute += error.abs().sum().item()
        raw_square += raw_error.square().sum().item(); raw_absolute += raw_error.abs().sum().item()
        observed_output,observed_target = output[mask].double(),target[mask].double()
        smape,msmape = _symmetric_percentage_sums(observed_output,observed_target)
        smape_sum += smape; msmape_sum += msmape
        observed_scale = scale.expand_as(output)[mask].double()
        observed_mean = mean.expand_as(output)[mask].double()
        raw_smape,raw_msmape = _symmetric_percentage_sums(
            observed_output*observed_scale+observed_mean,
            observed_target*observed_scale+observed_mean)
        raw_smape_sum += raw_smape; raw_msmape_sum += raw_msmape
        count += len(error)
    if not count:
        raise ValueError("Evaluation has no observed targets")
    result = dict(mse=square/count,mae=absolute/count,original_unit_mse=raw_square/count,
                  original_unit_mae=raw_absolute/count,observations=count,
                  smape=smape_sum/count,msmape=msmape_sum/count,
                  original_unit_smape=raw_smape_sum/count,original_unit_msmape=raw_msmape_sum/count)
    if not all(math.isfinite(result[key]) for key in result):
        raise FloatingPointError("Nonfinite evaluation metrics")
    return result


def write_json(path, data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def train(data_path, config, window, output, *, seed=2026, epochs=100, patience=10,
          batch_size=64, learning_rate=0.001, device="cpu", fractions=(.8,.1,.1), max_batches=None,
          loss_config=None, data_profile="auto"):
    if min(epochs,patience,batch_size,learning_rate) <= 0:
        raise ValueError("Positive training options required")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {output}")
    output.mkdir(parents=True,exist_ok=True)
    seed_everything(seed)
    data = RaggedData(data_path)
    if data_profile not in {"auto", "project", "apn"}:
        raise ValueError("Unknown data profile")
    prepared_apn = data.metadata.get("preparation_profile") == "apn-aligned-v1"
    if data_profile == "auto":
        data_profile = "apn" if prepared_apn else "project"
    if data_profile == "apn":
        from .apn import load_apn_datasets
        split, scaler, datasets = load_apn_datasets(data, window)
    else:
        if prepared_apn:
            raise ValueError("APN-prepared data cannot use the old project normalization and split")
        split = group_split(data,seed,fractions)
        datasets = {name:ForecastDataset(data,groups,window) for name,groups in split.items()}
        scaler = Standardizer.fit(datasets["train"])
        for dataset in datasets.values():
            dataset.scaler = scaler
    config = bind_channels(config,data.channels)
    model = build_model(config).to(device)
    loss_config = loss_config or LossConfig()
    time_metadata = {"source":"explicit"}
    if loss_config.name != "mse" and loss_config.time_unit is None:
        if data_profile == "apn" and loss_config.name in {"dbloss", "dbloss_coloss"}:
            unit, time_metadata = 1., {"source": "APN_normalized_query_timestamps", "unit": "model timestamp"}
        else:
            fit_unit = decomposition_time_unit if loss_config.name in {"dbloss", "dbloss_coloss"} else training_time_unit
            unit,time_metadata = fit_unit(datasets["train"])
        loss_config = replace(loss_config,time_unit=unit)
    cv_time_metadata = {"source": "explicit"}
    if loss_config.name == "dbloss_coloss" and loss_config.cv_time_unit is None:
        unit, cv_time_metadata = training_time_unit(datasets["train"])
        loss_config = replace(loss_config, cv_time_unit=unit)
    freq_metadata = {"source": "explicit"}
    if loss_config.name == "fredf" and loss_config.freq_horizon is None:
        horizon, freq_metadata = frequency_horizon(datasets["train"], loss_config.time_unit)
        loss_config = replace(loss_config, freq_horizon=horizon)
    criterion = ForecastLoss(loss_config, channels=data.channels).to(device)
    parameters = list(model.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.Adam(parameters,lr=learning_rate)
    batches = {name:loader(dataset,batch_size,name=="train",seed) for name,dataset in datasets.items()}
    metadata = dict(model=model_name(config),model_config=asdict(config),window=asdict(window),seed=seed,
                    data_path=str(data.path),data_sha256=file_hash(data.path),columns=data.columns.tolist(),
                    scaler=scaler.state(),split_groups=split,samples={k:len(v) for k,v in datasets.items()},
                    excluded_series={k:v.excluded_series for k,v in datasets.items()},
                    optimizer={"name":"Adam","learning_rate":learning_rate},batch_size=batch_size,
                    selection_metric="validation observed-target MSE",drop_last=False,
                    smoke_test=max_batches is not None)
    metadata["loss_config"] = asdict(loss_config)
    metadata["data_profile"] = data_profile
    units = "training-standardized"
    if data_profile == "apn":
        units = {"P12": "APN-global-standardized", "HumanActivity": "native-coordinates",
                 "USHCN": "provided-preprocessed-values", "Seabirds": "training-standardized"}[data.metadata["dataset"]]
    metadata["metric_units"] = {"mse_mae": units, "smape_msmape": "percent",
                                "original_unit_metrics": "source-feature-units"}
    metadata["epochs"] = epochs
    metadata["patience"] = patience
    metadata["loss_time_reference"] = time_metadata
    metadata["loss_adapter"] = {"dbloss":"irregular_forecast_adaptive_dbloss_v2",
                                "coloss":"irregular_forecast_adaptive_coloss_v2",
                                "dbloss_coloss":"irregular_forecast_dbloss_coloss_v1",
                                "fredf":"irregular_forecast_adaptive_fredf_v1"}.get(loss_config.name,"irregular_forecast_v1")
    if loss_config.name == "coloss" and loss_config.cv_weight_mode == "fixed":
        metadata["loss_adapter"] = "irregular_forecast_fixed_coloss_v1"
    metadata["trainable_loss_parameters"] = sum(p.numel() for p in criterion.parameters())
    if loss_config.name in LEARNED_LOSSES:
        metadata["initial_loss_parameters"] = criterion.parameter_summary()
    if loss_config.name == "fredf":
        metadata["frequency_reference"] = {
            "horizon": freq_metadata, "bins": frequency_bins(loss_config.freq_horizon, loss_config.time_unit),
            "transform": "non-uniform DFT of the zero-masked residual at native forecast offsets, "
                         "frequencies k/H for k=0..bins; equals rFFT on a complete regular grid"}
        metadata["loss_weight_mode"] = "learned per-channel temporal/frequency uncertainty weights (DBLoss-style)"
        metadata["loss_formula"] = ("mean over labelled channels of exp(-a)*temporal_MSE + a "
                                    "+ exp(-b)*frequency_MAE + b")
    if loss_config.name in {"dbloss", "dbloss_coloss"}:
        metadata["loss_time_normalization"] = ("APN normalized query timestamps divided by explicit unit"
            if data_profile == "apn" else "native forecast offsets divided by configured reference interval")
    if loss_config.name == "dbloss_coloss":
        metadata["co_loss_time_reference"] = cv_time_metadata
        metadata["co_loss_time_normalization"] = "native forecast offsets divided by CoLoss training reference gap"
        metadata["loss_weight_mode"] = "learned per-channel DBLoss weights plus fixed CoLoss structural coefficient"
        metadata["loss_formula"] = "DBLoss + cv_aux_weight * cross-variable patch-difference MAE"
    elif loss_config.name == "coloss":
        metadata["loss_weight_mode"] = ("fixed configured weights" if loss_config.cv_weight_mode == "fixed" else
                                        "two global learned uncertainty weights; initial values cv_alpha/cv_beta")
    if loss_config.name in {"coloss", "dbloss_coloss"}:
        metadata["loss_patch_mode"] = ("one full forecast patch per variable" if loss_config.loss_patch_len == "full" else
                                       "fixed elapsed-time patches")
    metadata["percentage_metrics"] = {
        "units":"percent","msmape_epsilon":0.1,"msmape_denominator_floor":0.6,
        "aggregation":"mean_over_observed_future_targets","smape_zero_zero_contribution":0.,
        "reference":"https://tfb-docs.readthedocs.io/en/latest/_modules/ts_benchmark/evaluation/metrics/regression_metrics.html"}
    source_root = Path(__file__).parent
    metadata["code_sha256"] = {str(p.relative_to(source_root)):file_hash(p) for p in sorted(source_root.rglob("*.py"))}
    prepared_metadata = data.path.with_suffix(".json")
    if prepared_metadata.exists():
        metadata["prepared_data_metadata"] = json.loads(prepared_metadata.read_text(encoding="utf-8"))
        metadata["data_metadata_sha256"] = file_hash(prepared_metadata)
    write_json(output/"config.json",metadata)
    best,stale,best_epoch = float("inf"),0,0
    history = []
    for epoch in range(1,epochs+1):
        model.train()
        criterion.train()
        squared,count = 0.,0
        objective = 0.
        component_totals = {}
        for step,batch in enumerate(batches["train"]):
            optimizer.zero_grad(set_to_none=True)
            prediction = predict(model,batch,device)
            target,mask = batch["target"].to(device),batch["target_mask"].to(device)
            time_key = "db_loss_times" if data_profile == "apn" and loss_config.name in {"dbloss", "dbloss_coloss"} else "loss_times"
            loss_times = batch[time_key].to(device) if time_key in batch else None
            extra = {"cv_times": batch["loss_times"].to(device)} if loss_config.name == "dbloss_coloss" else {}
            loss,components = criterion(prediction,target,mask,loss_times,batch["query_valid"].to(device),**extra)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
                raise FloatingPointError("Nonfinite model or loss gradients")
            torch.nn.utils.clip_grad_norm_(parameters,1.)
            optimizer.step()
            n = int(mask.sum()); squared += components["temporal_mse"].item()*n; count += n
            objective += loss.item()*n
            for key,value in components.items():
                component_totals[key] = component_totals.get(key,0.) + value.item()*n
            if max_batches is not None and step+1 >= max_batches:
                break
        validation = evaluate(model,batches["val"],device,scaler)
        row = dict(epoch=epoch,train_loss=objective/count,train_mse=squared/count,val_mse=validation["mse"],
                   val_smape=validation["smape"],val_msmape=validation["msmape"],
                   val_original_unit_smape=validation["original_unit_smape"],
                   val_original_unit_msmape=validation["original_unit_msmape"])
        row["loss_components"] = {k:v/count for k,v in component_totals.items()}
        history.append(row); print(json.dumps(row),flush=True)
        if validation["mse"] < best:
            best,stale,best_epoch = validation["mse"],0,epoch
            torch.save({"format_version":1,"metadata":metadata,"state_dict":model.state_dict(),
                        "loss_state_dict":criterion.state_dict(),"optimizer_state_dict":optimizer.state_dict(),
                        "best_epoch":epoch,"val_mse":best},output/"best.pt")
        else:
            stale += 1
        write_json(output/"history.json",history)
        if loss_config.name in LEARNED_LOSSES:
            write_json(output/"loss_parameters.json",dict(epoch=epoch,**criterion.parameter_summary()))
        if stale >= patience:
            break
    selected = torch.load(output/"best.pt",map_location=device)
    model.load_state_dict(selected["state_dict"])
    criterion.load_state_dict(selected["loss_state_dict"])
    result = dict(best_epoch=best_epoch,val_mse=best,test=evaluate(model,batches["test"],device,scaler),
                  smoke_test=max_batches is not None)
    result["metric_units"] = metadata["metric_units"]
    if loss_config.name in LEARNED_LOSSES:
        result["loss_parameters"] = criterion.parameter_summary()
        write_json(output/"loss_parameters.json",dict(epoch=best_epoch,**result["loss_parameters"]))
    write_json(output/"metrics.json",result)
    return result


def test(checkpoint_path, data_path=None, batch_size=64, device="cpu"):
    checkpoint = torch.load(checkpoint_path,map_location="cpu")
    metadata = checkpoint["metadata"]
    data = RaggedData(data_path or metadata["data_path"])
    if file_hash(data.path) != metadata["data_sha256"] or data.columns.tolist() != metadata["columns"]:
        raise ValueError("Evaluation data differs from the checkpoint dataset")
    if "data_metadata_sha256" in metadata and file_hash(data.path.with_suffix(".json")) != metadata["data_metadata_sha256"]:
        raise ValueError("Evaluation data metadata differs from the checkpoint preprocessing")
    config = MODEL_CONFIGS[metadata["model"]](**metadata["model_config"])
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    scaler = Standardizer.from_state(metadata["scaler"])
    if metadata.get("data_profile", "project") == "apn":
        from .apn import load_apn_datasets
        _, _, datasets = load_apn_datasets(data, WindowConfig(**metadata["window"]),
                                           {"test": metadata["split_groups"]["test"]}, scaler)
        dataset = datasets["test"]
    else:
        dataset = ForecastDataset(data,metadata["split_groups"]["test"],WindowConfig(**metadata["window"]),scaler)
    return evaluate(model,loader(dataset,batch_size),device,scaler)
