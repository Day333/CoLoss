"""Mask-aware reconstruction losses; unknown entries never act as targets.

FreDF uses a zero-masked residual on the original time grid. DBLoss uses a
normalized masked EMA. CoLoss compares patch differences only where both
endpoints have ground truth. With a full mask these reduce to the usual losses
(CoLoss uses the eligible patch pairs selected below).

FreDF+CoLoss adds cv_aux_weight times the CoLoss patch-difference term to
FreDF: (1-frequency_weight)*MSE + frequency_weight*FFT_MAE + cv_aux_weight*patch_MAE.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


def masked_mse(prediction, target, mask):
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("Prediction, target and target mask shapes must match")
    if not mask.any():
        raise ValueError("No artificially hidden target entries in this batch")
    return (prediction[mask] - target[mask]).square().mean()


def masked_ema(values, mask, alpha):
    """EMA normalized by observed weight; retain the elapsed time across holes.

    The initial entry has weight one, as in the upstream DBLoss EMA. Missing
    entries contribute no value or weight. A complete mask exactly recovers
    EMA[0]=x[0], EMA[t]=(1-alpha)*EMA[t-1]+alpha*x[t].
    """
    safe = torch.where(mask, values, torch.zeros_like(values))
    numerator = torch.zeros_like(safe[:, 0])
    denominator = torch.zeros_like(numerator)
    result = []
    for step in range(values.shape[1]):
        weight = 1.0 if step == 0 else alpha
        numerator = (1 - alpha) * numerator + weight * safe[:, step]
        denominator = (1 - alpha) * denominator + weight * mask[:, step].to(values.dtype)
        result.append(numerator / denominator.clamp_min(torch.finfo(values.dtype).tiny))
    return torch.stack(result, dim=1)


def patch_difference_loss(prediction, target, mask, patch_len, num_pairs):
    """FCV/CoLoss: absolute error of differences between multivariate patches.

    Flatten nodes in (patch, variable) order, as in the forecasting code. Exclude
    equal variables and self pairs. Partial final patches are padded with FALSE
    mask entries; the time grid and every real target entry remain in place.
    """
    batch, steps, channels = target.shape
    if channels < 2:
        return prediction[mask].sum() * 0
    patch_len = min(patch_len, steps)
    padding = (-steps) % patch_len
    residual = torch.where(mask, prediction - target, torch.zeros_like(prediction))
    if padding:
        residual = F.pad(residual, (0, 0, 0, padding))
        mask = F.pad(mask, (0, 0, 0, padding), value=False)
    nodes = residual.unfold(1, patch_len, patch_len).reshape(batch, -1, patch_len)
    valid = mask.unfold(1, patch_len, patch_len).reshape(batch, -1, patch_len)
    count_nodes = nodes.shape[1]
    error = prediction[mask[:, :steps]].sum() * 0 if padding else prediction[mask].sum() * 0
    count = prediction.new_zeros(())

    def accumulate(left, right):
        nonlocal error, count
        for start in range(0, left.numel(), 1024):
            i, j = left[start:start + 1024], right[start:start + 1024]
            joint = valid[:, i] & valid[:, j]
            difference = (nodes[:, i] - nodes[:, j]).abs()
            error = error + torch.where(joint, difference, torch.zeros_like(difference)).sum()
            count = count + joint.sum()

    if num_pairs == "max":
        # Stream upper-triangular pairs rather than allocate an O(nodes^2) tensor.
        for i in range(count_nodes - 1):
            right = torch.arange(i + 1, count_nodes, device=prediction.device)
            right = right[right.remainder(channels) != i % channels]
            accumulate(torch.full_like(right, i), right)
    else:
        draws = min(int(num_pairs), count_nodes * (count_nodes - 1) // 2)
        # Match the upstream random-draw convention, including rejected pairs.
        left = torch.randint(count_nodes, (draws,), device=prediction.device)
        right = torch.randint(count_nodes, (draws,), device=prediction.device)
        eligible = (left < right) & (left.remainder(channels) != right.remainder(channels))
        accumulate(left[eligible], right[eligible])
    return error / count.clamp_min(1)


class ImputationLoss(nn.Module):
    def __init__(self, name="mse", frequency_weight=0.5, db_alpha=0.2, db_beta=0.5,
                 cv_alpha=0.4, cv_beta=0.6, loss_patch_len=16, num_pairs="4096", cv_aux_weight=0.1):
        super().__init__()
        if name not in {"mse", "fredf", "dbloss", "coloss", "fredf_coloss"}:
            raise ValueError("Unknown training loss: " + name)
        if not 0 <= frequency_weight <= 1:
            raise ValueError("frequency_weight must be in [0, 1]")
        if not 0 < db_alpha <= 1 or not 0 <= db_beta <= 1:
            raise ValueError("DBLoss requires 0 < alpha <= 1 and beta in [0, 1]")
        if not all(math.isfinite(x) and x >= 0 for x in (cv_alpha, cv_beta)) or cv_alpha + cv_beta <= 0:
            raise ValueError("CoLoss weights must be finite, nonnegative and not both zero")
        if not math.isfinite(cv_aux_weight) or cv_aux_weight < 0:
            raise ValueError("cv_aux_weight must be finite and nonnegative")
        if loss_patch_len < 1 or (str(num_pairs) != "max" and (not str(num_pairs).isdigit() or int(num_pairs) < 1)):
            raise ValueError("loss_patch_len must be positive; num_pairs must be positive or max")
        self.name = name
        self.frequency_weight = frequency_weight
        self.db_alpha, self.db_beta = db_alpha, db_beta
        self.cv_alpha, self.cv_beta = cv_alpha, cv_beta
        self.cv_aux_weight = cv_aux_weight
        self.loss_patch_len, self.num_pairs = loss_patch_len, str(num_pairs)

    def forward(self, prediction, target, target_mask):
        if prediction.ndim != 3 or target_mask.dtype != torch.bool:
            raise ValueError("Expected [batch, time, variables] and a boolean supervision mask")
        temporal = masked_mse(prediction, target, target_mask)
        frequency = prediction.new_zeros(())
        extra = {}
        if self.name in {"fredf", "fredf_coloss"} and self.frequency_weight:
            # rfft-fill: preserve time positions and zero every unsupervised entry.
            pred_hidden = torch.where(target_mask, prediction, torch.zeros_like(prediction))
            true_hidden = torch.where(target_mask, target, torch.zeros_like(target))
            frequency = (torch.fft.rfft(pred_hidden, dim=1) - torch.fft.rfft(true_hidden, dim=1)).abs().mean()
        if self.name in {"fredf", "fredf_coloss"}:
            loss = (1 - self.frequency_weight) * temporal + self.frequency_weight * frequency
            if self.name == "fredf_coloss":
                patch = (patch_difference_loss(prediction, target, target_mask, self.loss_patch_len, self.num_pairs)
                         if self.cv_aux_weight else prediction.new_zeros(()))
                loss = loss + self.cv_aux_weight * patch
                extra = {"patch_difference_mae": patch.detach()}
        elif self.name == "dbloss":
            pred_trend = masked_ema(prediction, target_mask, self.db_alpha)
            true_trend = masked_ema(target, target_mask, self.db_alpha)
            trend_error = pred_trend[target_mask] - true_trend[target_mask]
            seasonal_error = prediction[target_mask] - target[target_mask] - trend_error
            season = seasonal_error.square().mean()
            trend = trend_error.abs().mean()
            scaled_trend = trend * (season / (trend + 1e-8)).detach()
            loss = self.db_beta * season + (1 - self.db_beta) * scaled_trend
            extra = {"season_mse": season.detach(), "trend_mae": trend.detach()}
        elif self.name == "coloss":
            patch = patch_difference_loss(prediction, target, target_mask, self.loss_patch_len, self.num_pairs)
            loss = self.cv_alpha * temporal + self.cv_beta * patch
            extra = {"patch_difference_mae": patch.detach()}
        else:
            loss = temporal
        return loss, {"temporal_mse": temporal.detach(), "frequency_mae": frequency.detach(), **extra}
