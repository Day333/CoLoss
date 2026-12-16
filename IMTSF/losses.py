"""DBLoss, CoLoss and FreDF on native irregular forecast times.

Continuous-time EMA follows Algorithm 1 of the DBLoss journal extension,
with dense predictions and sparse targets as in its reference code.
FreDF replaces the regular-grid rFFT by a non-uniform DFT of the zero-masked
residual at native forecast offsets; on a complete regular grid it is the rFFT.
"""

from dataclasses import dataclass, replace
import math
import random
from typing import Optional, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class LossConfig:
    name: str = "mse"
    db_tau_init: float = 0.2
    cv_alpha: float = 0.4  # Initial adaptive MSE weight.
    cv_beta: float = 0.6   # Initial adaptive patch-difference weight.
    loss_patch_len: Optional[Union[int, str]] = None
    num_pairs: str = "4096"
    time_unit: Optional[float] = None
    cv_weight_mode: str = "adaptive"
    cv_aux_weight: float = 0.1
    cv_time_unit: Optional[float] = None
    freq_horizon: Optional[float] = None  # FreDF reference forecast duration, native units

    def __post_init__(self):
        if self.name not in {"mse", "dbloss", "coloss", "dbloss_coloss", "fredf"}:
            raise ValueError("Unknown IMTSF loss: " + self.name)
        if self.freq_horizon is not None and (not math.isfinite(self.freq_horizon) or self.freq_horizon <= 0):
            raise ValueError("FreDF reference horizon must be finite and positive")
        if self.loss_patch_len is None:
            self.loss_patch_len = "full" if self.name == "dbloss_coloss" else 12
        if not math.isfinite(self.db_tau_init) or self.db_tau_init <= 0:
            raise ValueError("DBLoss initial tau must be finite and positive")
        if self.cv_weight_mode not in {"adaptive", "fixed"}:
            raise ValueError("CoLoss weight mode must be adaptive or fixed")
        weights = (self.cv_alpha, self.cv_beta)
        if self.cv_weight_mode == "adaptive":
            if not all(math.isfinite(v) and v > 0 for v in weights):
                raise ValueError("CoLoss initial adaptive weights must be finite and positive")
        elif not all(math.isfinite(v) and v >= 0 for v in weights) or sum(weights) <= 0:
            raise ValueError("Fixed CoLoss weights must be finite, nonnegative and not both zero")
        if self.loss_patch_len != "full" and (not isinstance(self.loss_patch_len, int)
                or isinstance(self.loss_patch_len, bool) or self.loss_patch_len < 1):
            raise ValueError("loss_patch_len must be a positive integer or full")
        self.num_pairs = str(self.num_pairs)
        if self.num_pairs != "max" and (not self.num_pairs.isdigit() or int(self.num_pairs) < 1):
            raise ValueError("num_pairs must be a positive integer or max")
        if self.time_unit is not None and (not math.isfinite(self.time_unit) or self.time_unit <= 0):
            raise ValueError("Loss time unit must be finite and positive")
        if not math.isfinite(self.cv_aux_weight) or self.cv_aux_weight < 0:
            raise ValueError("CoLoss auxiliary weight must be finite and nonnegative")
        if self.cv_time_unit is not None and (not math.isfinite(self.cv_time_unit) or self.cv_time_unit <= 0):
            raise ValueError("CoLoss auxiliary time unit must be finite and positive")


def masked_mse(prediction, target, mask):
    if prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != torch.bool:
        raise ValueError("Expected matching predictions, targets and boolean masks")
    count = mask.sum()
    if not count:
        raise ValueError("Batch has no observed future targets")
    return (prediction[mask] - target[mask]).square().sum() / count


def training_time_unit(dataset):
    """Fit a reference interval from training timestamps only, in source units."""
    for source in ("future", "history"):
        gaps = []
        for _, a, b, c in dataset.windows:
            t = dataset.data.times[b:c] if source == "future" else dataset.data.times[a:b]
            delta = np.diff(t)
            gaps.append(delta[delta > 0])
        intervals = np.concatenate(gaps) if gaps else np.empty(0)
        if len(intervals):
            return float(np.median(intervals)), {"source": "training_" + source + "_median_positive_gap",
                                               "intervals": int(len(intervals))}
    return 1.0, {"source": "singleton_training_fallback", "intervals": 0}


def decomposition_time_unit(dataset):
    """Normalize adaptive EMA time by context duration, independent of sampling rate."""
    if dataset.window.mode != "count":
        return float(dataset.window.observation), {"source": "configured_observation_window_duration"}
    spans = [float(dataset.data.times[b-1]-dataset.data.times[a]) for _,a,b,_ in dataset.windows]
    positive = [value for value in spans if value > 0]
    if positive:
        return float(np.median(positive)), {"source": "training_history_median_positive_span", "windows": len(positive)}
    return training_time_unit(dataset)


def frequency_horizon(dataset, time_unit):
    """FreDF reference forecast duration H, from the configuration or training windows only.

    Duration windows use the configured prediction length. Count-based forecasts
    use the training median of the last forecast offset plus one reference gap,
    so a complete grid of L points spaced by the gap spans exactly L gaps.
    """
    if dataset.window.mode == "duration":
        return float(dataset.window.prediction), {"source": "configured_prediction_window_duration"}
    spans = [float(dataset.data.times[c-1] - origin)
             for (_, _, _, c), origin in zip(dataset.windows, dataset.forecast_origins)]
    return float(np.median(spans)) + float(time_unit), {
        "source": "training_median_last_forecast_offset_plus_reference_gap", "windows": len(spans)}


def frequency_bins(horizon, time_unit):
    """Highest DFT index K: the rFFT of the equivalent regular grid of round(H/gap) points."""
    points = int(round(horizon / time_unit))
    if points < 1:
        raise ValueError("FreDF horizon must cover at least one reference interval")
    if points > 8192:
        raise ValueError("FreDF equivalent grid is implausibly long; check the horizon and time unit")
    return points // 2


def irregular_spectrum(residual, times, horizon, bins):
    """Non-uniform DFT X_k = sum_j r_j exp(-2*pi*i*k*t_j/H) for k = 0..bins.

    ``residual`` must already be zero at unknown labels and query padding, so
    those rows add nothing and inserting them cannot change the spectrum. For
    t_j = j*H/L with every label observed this equals torch.fft.rfft(r, dim=1)
    with bins = L // 2, the original FreDF transform.
    """
    k = torch.arange(bins + 1, device=residual.device, dtype=torch.float64)
    phase = (2 * math.pi / horizon) * times.to(torch.float64)[..., None] * k
    cos, sin = torch.cos(phase).to(residual.dtype), torch.sin(phase).to(residual.dtype)
    real = torch.einsum("bqk,bqc->bkc", cos, residual)
    imag = -torch.einsum("bqk,bqc->bkc", sin, residual)
    return torch.complex(real, imag)


def continuous_ema(values, mask, times, tau):
    """Per-feature EMA with decay exp(-elapsed/tau), journal Algorithm 1.

    Only actual observations update state/time. The first observation initializes
    its feature, and an entirely unobserved feature stays zero. Inserting missing
    rows cannot alter the EMA at the original observed timestamps.
    """
    state = torch.zeros_like(values[:, 0])
    last_time = torch.zeros_like(state)
    seen = torch.zeros_like(state, dtype=torch.bool)
    output = []
    for step in range(values.shape[1]):
        active = mask[:, step]
        current_time = times[:, step, None]
        elapsed = (current_time - last_time).clamp_min(0)
        # Keep decay explicit: reconstructing it as 1+expm1(-gap/tau)
        # can round to zero and lose the tau gradient for larger gaps.
        decay = torch.exp(-elapsed / tau)
        estimate = decay * state + (1 - decay) * values[:, step]
        estimate = torch.where(seen, estimate, values[:, step])
        state = torch.where(active, estimate, state)
        last_time = torch.where(active, current_time, last_time)
        seen = seen | active
        output.append(state)
    return torch.stack(output, dim=1)


def time_patch_difference(residual, mask, times, patch_len, num_pairs, time_unit, *, return_count=False):
    """CoLoss patch-pair MAE with elapsed-time bins, without filling missing labels.

    Each numeric patch covers patch_len*time_unit source units. With ``full``,
    each variable has one patch covering its entire forecast; only occupied time
    bins are stored, so long gaps do not allocate a dense grid. Observations in the same
    variable/time bin are averaged. Empty patches are omitted; joint valid slots
    alone enter cross-variable pair comparisons. Space is bounded by the number
    of observed query rows, including when long gaps separate observations.
    """
    channels = residual.shape[-1]
    error = torch.where(mask, residual, 0.).sum() * 0
    count = residual.new_zeros(())
    if channels < 2:
        return (error, count) if return_count else error
    for batch in range(len(residual)):
        visible_rows = mask[batch].any(-1)
        if not visible_rows.any():
            continue
        # Native offsets are relative to the known forecast boundary, not the
        # first observed label. This keeps patch boundaries independent of masks.
        bins = torch.floor(times[batch, visible_rows] / time_unit + 1e-6).long()
        if patch_len == "full":
            occupied, positions = torch.unique(bins, sorted=True, return_inverse=True)
            width, patches = len(occupied), 1
        else:
            patch_ids, inverse = torch.unique(bins.div(patch_len, rounding_mode="floor"), sorted=True, return_inverse=True)
            width, patches = patch_len, len(patch_ids)
            positions = inverse * width + bins.remainder(width)
        flat = positions[:, None] * channels + torch.arange(channels, device=residual.device)[None, :]
        size = patches * width * channels
        observed = torch.where(mask[batch, visible_rows], residual[batch, visible_rows], 0.)
        sums = residual.new_zeros(size).scatter_add(0, flat.flatten(), observed.flatten())
        counts = residual.new_zeros(size).scatter_add(0, flat.flatten(), mask[batch, visible_rows].to(residual.dtype).flatten())
        nodes = (sums / counts.clamp_min(1)).reshape(-1, width, channels).transpose(1, 2).reshape(-1, width)
        valid = counts.reshape(-1, width, channels).transpose(1, 2).reshape(-1, width) > 0
        n_nodes = nodes.shape[0]

        def accumulate(left, right):
            nonlocal error, count
            for start in range(0, left.numel(), 1024):
                i, j = left[start:start+1024], right[start:start+1024]
                joint = valid[i] & valid[j]
                difference = (nodes[i] - nodes[j]).abs()
                error = error + torch.where(joint, difference, 0.).sum()
                count = count + joint.sum()

        if num_pairs == "max":
            for i in range(n_nodes - 1):
                right = torch.arange(i+1, n_nodes, device=residual.device)
                right = right[right.remainder(channels) != i % channels]
                accumulate(torch.full_like(right, i), right)
        else:
            population = channels * (channels-1) // 2 * patches**2
            draws = min(int(num_pairs), population)
            # Uniform sampling without replacement, matching the forecasting
            # pair population without allocating every O(patches^2*channels^2) edge.
            chosen = torch.tensor(random.sample(range(population), draws),device=residual.device,dtype=torch.long)
            variables = torch.triu_indices(channels,channels,offset=1,device=residual.device)
            pair = chosen.div(patches**2,rounding_mode="floor")
            location = chosen.remainder(patches**2)
            left = location.div(patches,rounding_mode="floor") * channels + variables[0,pair]
            right = location.remainder(patches) * channels + variables[1,pair]
            accumulate(left.minimum(right),left.maximum(right))
    mean = error / count.clamp_min(1)
    return (mean, count) if return_count else mean


class ForecastLoss(nn.Module):
    def __init__(self, config, channels=None):
        super().__init__()
        self.config = config
        if config.name != "mse" and config.time_unit is None:
            raise ValueError("Fit the loss time unit on training data or supply it explicitly")
        if config.name == "dbloss_coloss":
            if config.cv_aux_weight > 0 and config.cv_time_unit is None:
                raise ValueError("Fit the CoLoss auxiliary time unit on training data or supply it explicitly")
            self.db_loss = ForecastLoss(replace(config, name="dbloss"), channels=channels)
        elif config.name == "dbloss":
            if not isinstance(channels, int) or channels < 1:
                raise ValueError("Adaptive DBLoss requires the data channel count")
            # Stable inverse softplus; the author initializes tau at 0.2 and
            # adds 1e-4 to the positive transform during the forward pass.
            raw_tau = config.db_tau_init + math.log(-math.expm1(-config.db_tau_init))
            self.raw_tau = nn.Parameter(torch.full((channels,), raw_tau))
            self.log_var_season = nn.Parameter(torch.zeros(channels))
            self.log_var_trend = nn.Parameter(torch.zeros(channels))
        elif config.name == "fredf":
            if not isinstance(channels, int) or channels < 1:
                raise ValueError("Adaptive FreDF requires the data channel count")
            if config.freq_horizon is None:
                raise ValueError("Fit the FreDF reference horizon on training data or supply it explicitly")
            self.freq_bins = frequency_bins(config.freq_horizon, config.time_unit)
            # DBLoss-style per-channel uncertainty weights replace FreDF's fixed
            # temporal/frequency split; zero initialization gives equal weights.
            self.log_var_temporal = nn.Parameter(torch.zeros(channels))
            self.log_var_frequency = nn.Parameter(torch.zeros(channels))
        elif config.name == "coloss" and config.cv_weight_mode == "adaptive":
            # Cross-variable pairs share both endpoints, so learn one scalar
            # precision per original loss term without changing its reduction.
            self.log_var_mse = nn.Parameter(torch.tensor(-math.log(config.cv_alpha)))
            self.log_var_patch = nn.Parameter(torch.tensor(-math.log(config.cv_beta)))

    def parameter_summary(self):
        """Readable learned parameters in both reference intervals and native units."""
        if self.config.name == "dbloss_coloss":
            return {**self.db_loss.parameter_summary(), "cv_aux_weight": self.config.cv_aux_weight}
        if self.config.name == "coloss":
            if self.config.cv_weight_mode == "fixed":
                return {"mse_weight": self.config.cv_alpha, "patch_weight": self.config.cv_beta}
            with torch.no_grad():
                mse = self.log_var_mse.clamp(-10, 10)
                patch = self.log_var_patch.clamp(-10, 10)
                return {"log_var_mse": float(mse), "log_var_patch": float(patch),
                        "mse_weight": float((-mse).exp()), "patch_weight": float((-patch).exp())}
        if self.config.name == "fredf":
            with torch.no_grad():
                temporal = self.log_var_temporal.clamp(-10, 10)
                frequency = self.log_var_frequency.clamp(-10, 10)
                return {"frequency_bins": self.freq_bins, "horizon_native_units": self.config.freq_horizon,
                        "reference_interval_native_units": self.config.time_unit,
                        "log_var_temporal": temporal.cpu().tolist(), "log_var_frequency": frequency.cpu().tolist(),
                        "temporal_precision": (-temporal).exp().cpu().tolist(),
                        "frequency_precision": (-frequency).exp().cpu().tolist()}
        if self.config.name != "dbloss":
            return {}
        with torch.no_grad():
            tau = F.softplus(self.raw_tau) + 1e-4
            season = self.log_var_season.clamp(-10, 10)
            trend = self.log_var_trend.clamp(-10, 10)
            return {"tau_reference_intervals": tau.cpu().tolist(),
                    "tau_native_units": (tau*self.config.time_unit).cpu().tolist(),
                    "log_var_season": season.cpu().tolist(), "log_var_trend": trend.cpu().tolist(),
                    "season_precision": (-season).exp().cpu().tolist(),
                    "trend_precision": (-trend).exp().cpu().tolist()}

    def forward(self, prediction, target, mask, times=None, query_valid=None, *, cv_times=None):
        if self.config.name == "dbloss_coloss":
            # Keep the existing adaptive DBLoss intact. Its normalized model
            # clock must not be used for native-time CoLoss patch binning.
            loss, components = self.db_loss(prediction, target, mask, times, query_valid)
            cfg = self.config
            components.update(db_loss=loss.detach(), cv_aux_weight=loss.new_tensor(cfg.cv_aux_weight))
            if cfg.cv_aux_weight == 0:
                # Exact DBLoss ablation: no extra computation or RNG draws.
                return loss, components
            if cv_times is None or cv_times.shape != prediction.shape[:2]:
                raise ValueError("Hybrid CoLoss needs separate native cv_times matching the query shape")
            cv_times = cv_times.to(device=prediction.device, dtype=prediction.dtype)
            if (not torch.isfinite(cv_times).all() or (cv_times < -1e-6).any()
                    or (cv_times.diff(dim=1) < -1e-6).any()):
                raise ValueError("CoLoss native offsets must be finite, sorted and nonnegative")
            residual = torch.where(mask, prediction, 0.) - torch.where(mask, target, 0.)
            patch, entries = time_patch_difference(residual, mask, cv_times, cfg.loss_patch_len,
                                                   cfg.num_pairs, cfg.cv_time_unit, return_count=True)
            components.update(patch_difference_mae=patch.detach(), patch_comparisons=entries.detach())
            # Only the structural term is added: no duplicate MSE and no
            # standalone CoLoss uncertainty parameters or regularizers.
            return loss + cfg.cv_aux_weight * patch, components
        temporal = masked_mse(prediction, target, mask)
        components = {"temporal_mse": temporal.detach()}
        if self.config.name == "mse":
            return temporal, components
        if prediction.ndim != 3 or times is None or times.shape != prediction.shape[:2]:
            raise ValueError("Structural losses need [batch,time,variables] and matching query timestamps")
        times = times.to(device=prediction.device, dtype=prediction.dtype)
        if not torch.isfinite(times).all() or (times < -1e-6).any() or (times.diff(dim=1) < -1e-6).any():
            raise ValueError("Native forecast offsets must be finite, sorted and nonnegative")
        # Clear unknown labels BEFORE subtraction; they never become targets.
        residual = torch.where(mask, prediction, 0.) - torch.where(mask, target, 0.)
        cfg = self.config
        if cfg.name == "dbloss":
            if query_valid is None:
                query_valid = mask.any(-1)
            if query_valid.shape != times.shape or query_valid.dtype != torch.bool or (mask & ~query_valid[..., None]).any():
                raise ValueError("Query validity must include every observed future target")
            dense_mask = query_valid[..., None].expand_as(mask)
            pred = torch.where(dense_mask, prediction, 0.)
            true = torch.where(mask, target, 0.)
            if not torch.isfinite(pred).all():
                raise ValueError("DBLoss needs finite predictions at real query times")
            normalized_times = times / cfg.time_unit
            if prediction.shape[-1] != self.raw_tau.numel():
                raise ValueError("DBLoss channel count differs from the prediction")
            tau = F.softplus(self.raw_tau) + 1e-4
            pred_trend = continuous_ema(pred, dense_mask, normalized_times, tau)
            true_trend = continuous_ema(true, mask, normalized_times, tau)
            trend_error = torch.where(mask, pred_trend - true_trend, 0.)
            seasonal_error = residual - trend_error
            counts = mask.sum(dim=(0, 1))
            valid_channels = counts > 0
            denominator = counts.to(prediction.dtype).clamp_min(1) + 1e-8
            season = seasonal_error.square().sum(dim=(0, 1)) / denominator
            trend = trend_error.abs().sum(dim=(0, 1)) / denominator
            log_s, log_t = self.log_var_season.clamp(-10, 10), self.log_var_trend.clamp(-10, 10)
            per_channel = (-log_s).exp()*season + log_s + (-log_t).exp()*trend + log_t
            # A channel with no labels contributes neither a component loss
            # nor an uncertainty regularizer in this batch.
            loss = per_channel[valid_channels].mean()
            components.update(season_mse=season[valid_channels].mean().detach(),
                              trend_mae=trend[valid_channels].mean().detach(), tau_mean=tau.mean().detach())
        elif cfg.name == "fredf":
            if prediction.shape[-1] != self.log_var_temporal.numel():
                raise ValueError("FreDF channel count differs from the prediction")
            counts = mask.sum(dim=(0, 1))
            valid_channels = counts > 0
            temporal_c = residual.square().sum(dim=(0, 1)) / counts.to(prediction.dtype).clamp_min(1)
            # |rFFT(pred) - rFFT(true)| = |DFT(residual)| by linearity, as in FreDF.
            magnitude = irregular_spectrum(residual, times, cfg.freq_horizon, self.freq_bins).abs()
            present = mask.any(dim=1)
            # Mean over frequencies, then over the samples that observe the channel:
            # with every label observed this is FreDF's mean over batch and bins.
            frequency_c = (magnitude.mean(dim=1) * present).sum(0) / present.sum(0).to(prediction.dtype).clamp_min(1)
            log_t, log_f = self.log_var_temporal.clamp(-10, 10), self.log_var_frequency.clamp(-10, 10)
            per_channel = (-log_t).exp()*temporal_c + log_t + (-log_f).exp()*frequency_c + log_f
            # As in DBLoss, a channel with no labels adds no term and no regularizer.
            loss = per_channel[valid_channels].mean()
            components.update(channel_temporal_mse=temporal_c[valid_channels].mean().detach(),
                              frequency_mae=frequency_c[valid_channels].mean().detach())
        else:
            patch, entries = time_patch_difference(residual, mask, times, cfg.loss_patch_len,
                                                   cfg.num_pairs, cfg.time_unit, return_count=True)
            if cfg.cv_weight_mode == "fixed":
                loss = cfg.cv_alpha * temporal + cfg.cv_beta * patch
                components.update(patch_difference_mae=patch.detach(),
                                  mse_weight=temporal.new_tensor(cfg.cv_alpha),
                                  patch_weight=temporal.new_tensor(cfg.cv_beta))
                return loss, components
            log_mse, log_patch = self.log_var_mse.clamp(-10, 10), self.log_var_patch.clamp(-10, 10)
            mse_weight, patch_weight = (-log_mse).exp(), (-log_patch).exp()
            loss = mse_weight * temporal + log_mse
            if entries > 0:
                loss = loss + patch_weight * patch + log_patch
            # With no comparable pair, neither the structural regularizer nor
            # its parameter is updated. A valid zero-error pair still contributes.
            components.update(patch_difference_mae=patch.detach(),
                              mse_weight=mse_weight.detach(), patch_weight=patch_weight.detach())
        return loss, components
