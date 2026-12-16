"""DLinear's existing decomposition and two linear heads for same-window imputation."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class DLinearConfig:
    seq_len: int = 96
    moving_avg: int = 25
    individual: bool = False
    channels: Optional[int] = None

    def __post_init__(self):
        if self.seq_len < 1:
            raise ValueError("seq_len must be positive")
        if self.moving_avg < 1 or self.moving_avg % 2 == 0:
            raise ValueError("moving_avg must be a positive odd integer")
        if self.channels is not None and self.channels < 1:
            raise ValueError("channels must be positive")


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size, stride=1, padding=0)

    def forward(self, values):
        padding = (self.kernel_size - 1) // 2
        front = values[:, :1, :].repeat(1, padding, 1)
        end = values[:, -1:, :].repeat(1, padding, 1)
        padded = torch.cat([front, values, end], dim=1)
        return self.avg(padded.permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, values):
        trend = self.moving_avg(values)
        return values - trend, trend


class DLinearImputer(nn.Module):
    def __init__(self, config: DLinearConfig):
        super().__init__()
        self.config = config
        self.individual = config.individual
        self.channels = config.channels
        # Preserve the original attribute spelling and parameter names for state-dict compatibility.
        self.decompsition = SeriesDecomposition(config.moving_avg)
        if config.individual:
            if config.channels is None:
                raise ValueError("Individual DLinear requires the number of input channels")
            self.Linear_Seasonal = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            for _ in range(config.channels):
                self.Linear_Seasonal.append(nn.Linear(config.seq_len, config.seq_len))
                self.Linear_Trend.append(nn.Linear(config.seq_len, config.seq_len))
            heads = list(self.Linear_Seasonal) + list(self.Linear_Trend)
        else:
            self.Linear_Seasonal = nn.Linear(config.seq_len, config.seq_len)
            self.Linear_Trend = nn.Linear(config.seq_len, config.seq_len)
            heads = [self.Linear_Seasonal, self.Linear_Trend]
        for head in heads:
            nn.init.constant_(head.weight, 1 / config.seq_len)

    def forward(self, values, observed_mask, time_features=None):
        if values.ndim != 3 or values.shape[1] != self.config.seq_len:
            raise ValueError("Expected values shaped [batch, seq_len, variables]")
        if observed_mask.shape != values.shape:
            raise ValueError("The observation mask must have the same shape as the input")
        if self.channels is not None and values.shape[-1] != self.channels:
            raise ValueError("Input channel count differs from the DLinear configuration")
        visible = torch.where(observed_mask.bool(), values, torch.zeros_like(values))
        seasonal, trend = self.decompsition(visible)
        seasonal, trend = seasonal.permute(0, 2, 1), trend.permute(0, 2, 1)
        if self.individual:
            seasonal = torch.stack([head(seasonal[:, index, :]) for index, head in enumerate(self.Linear_Seasonal)], dim=1)
            trend = torch.stack([head(trend[:, index, :]) for index, head in enumerate(self.Linear_Trend)], dim=1)
        else:
            seasonal = self.Linear_Seasonal(seasonal)
            trend = self.Linear_Trend(trend)
        return (seasonal + trend).permute(0, 2, 1)
