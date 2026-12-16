import torch
import torch.nn as nn


class EMA(nn.Module):
    """Exponential moving average used by DBLoss."""

    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        _, steps, _ = x.shape
        powers = torch.flip(
            torch.arange(steps, dtype=torch.float64, device=x.device), dims=(0,)
        )
        weights = torch.pow(1 - self.alpha, powers)
        divisor = weights.clone().reshape(1, steps, 1)
        weights[1:] = weights[1:] * self.alpha
        weights = weights.reshape(1, steps, 1)
        moving_average = torch.cumsum(x.to(torch.float64) * weights, dim=1)
        return torch.div(moving_average, divisor).to(torch.float32)


class DECOMP(nn.Module):
    """Decompose a series into seasonal and trend components."""

    def __init__(self, alpha):
        super().__init__()
        self.ema = EMA(alpha)

    def forward(self, x):
        trend = self.ema(x)
        season = x - trend
        return season, trend


class DBLoss(nn.Module):
    """Decomposition-based loss from the official DBLoss implementation."""

    def __init__(self, alpha=0.2, beta=0.5):
        super().__init__()
        self.decomp = DECOMP(alpha)
        self.beta = beta
        self.mse = nn.MSELoss(reduction="mean")
        self.mae = nn.L1Loss(reduction="mean")

    def forward(self, pred, target):
        pred_season, pred_trend = self.decomp(pred)
        target_season, target_trend = self.decomp(target)
        season_loss = self.mse(pred_season, target_season)
        trend_loss = self.mae(pred_trend, target_trend)
        trend_loss = trend_loss * (
            season_loss / (trend_loss + 1e-8)
        ).detach()
        return self.beta * season_loss + (1 - self.beta) * trend_loss
