import math

import torch
import torch.nn as nn


class FreDFLoss(nn.Module):
    """Weighted temporal MSE and frequency-domain absolute error."""

    def __init__(self, temporal_weight=0.5, frequency_weight=0.5):
        super().__init__()
        temporal_weight = float(temporal_weight)
        frequency_weight = float(frequency_weight)
        if not (0.0 <= temporal_weight <= 1.0):
            raise ValueError("FreDF temporal weight must be in [0, 1]")
        if not (0.0 <= frequency_weight <= 1.0):
            raise ValueError("FreDF frequency weight must be in [0, 1]")
        if not math.isclose(
            temporal_weight + frequency_weight,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            raise ValueError("FreDF temporal and frequency weights must sum to 1")
        self.temporal_weight = temporal_weight
        self.frequency_weight = frequency_weight

    def forward(self, outputs, target):
        loss_tmp = ((outputs - target) ** 2).mean()
        loss_feq = (
            torch.fft.rfft(outputs, dim=1)
            - torch.fft.rfft(target, dim=1)
        ).abs().mean()
        return (
            self.temporal_weight * loss_tmp
            + self.frequency_weight * loss_feq
        )
