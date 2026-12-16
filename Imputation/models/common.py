"""Shared mask-safe normalization and standard sinusoidal positions."""

import math

import torch
from torch import nn


def visible_values(values, observed_mask, seq_len, channels=None):
    if values.ndim != 3 or values.shape[1] != seq_len or observed_mask.shape != values.shape:
        raise ValueError("Expected matching values/masks shaped [batch, seq_len, variables]")
    if channels is not None and values.shape[-1] != channels:
        raise ValueError("Input variable count differs from the model configuration")
    observed = observed_mask.bool()
    return torch.where(observed, values, torch.zeros_like(values)), observed


def observed_normalize(values, observed):
    count = observed.sum(dim=1, keepdim=True)
    mean = (values.sum(dim=1, keepdim=True) / count.clamp_min(1)).detach()
    centered = torch.where(observed, values - mean, torch.zeros_like(values))
    variance = centered.square().sum(dim=1, keepdim=True) / count.clamp_min(1)
    scale = torch.where(count > 0, torch.sqrt(variance + 1e-5), torch.ones_like(variance)).detach()
    return centered / scale, mean, scale


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * divisor)
        table[:, 1::2] = torch.cos(position * divisor[:table[:, 1::2].shape[1]])
        self.register_buffer("pe", table.unsqueeze(0))

    def forward(self, values):
        if values.shape[1] > self.pe.shape[1]:
            raise ValueError("Sequence exceeds the positional embedding capacity")
        return self.pe[:, :values.shape[1]]
