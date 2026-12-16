"""BRITS multivariate imputer adapted from caow13/BRITS (MIT).

Keep both RITS directions, hidden/feature decay, off-diagonal feature regression,
the learned combination and bidirectional consistency.
"""

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .common import visible_values


@dataclass
class BRITSConfig:
    seq_len: int = 96
    channels: Optional[int] = None
    hidden_size: int = 64
    reconstruction_weight: float = 1.0
    consistency_weight: float = 0.1

    def __post_init__(self):
        if min(self.seq_len, self.hidden_size) < 1 or self.channels is not None and self.channels < 1:
            raise ValueError("BRITS needs positive sequence, channel and hidden dimensions")
        if not all(math.isfinite(x) and x >= 0 for x in (self.reconstruction_weight, self.consistency_weight)):
            raise ValueError("BRITS loss weights must be finite and nonnegative")


def observation_deltas(observed):
    """Original input_process.py convention, recomputed in each direction.

    The first gap is one; a currently visible entry resets its gap to one.
    """
    deltas = torch.ones_like(observed, dtype=torch.float32)
    for step in range(1, observed.shape[1]):
        deltas[:, step] = 1 + (~observed[:, step]).to(deltas.dtype) * deltas[:, step - 1]
    return deltas


class FeatureRegression(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.W = nn.Parameter(torch.empty(channels, channels))
        self.b = nn.Parameter(torch.empty(channels))
        self.register_buffer("m", torch.ones(channels, channels) - torch.eye(channels))
        bound = 1 / math.sqrt(channels)
        nn.init.uniform_(self.W, -bound, bound)
        nn.init.uniform_(self.b, -bound, bound)

    def forward(self, values):
        return F.linear(values, self.W * self.m, self.b)


class TemporalDecay(nn.Module):
    def __init__(self, channels, hidden_size, diagonal=False):
        super().__init__()
        self.W = nn.Parameter(torch.empty(hidden_size, channels))
        self.b = nn.Parameter(torch.empty(hidden_size))
        self.diagonal = diagonal
        if diagonal:
            self.register_buffer("m", torch.eye(channels))
        bound = 1 / math.sqrt(hidden_size)
        nn.init.uniform_(self.W, -bound, bound)
        nn.init.uniform_(self.b, -bound, bound)

    def forward(self, deltas):
        weight = self.W * self.m if self.diagonal else self.W
        return torch.exp(-F.relu(F.linear(deltas, weight, self.b)))


class RITS(nn.Module):
    def __init__(self, channels, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn_cell = nn.LSTMCell(channels * 2, hidden_size)
        self.temp_decay_h = TemporalDecay(channels, hidden_size)
        self.temp_decay_x = TemporalDecay(channels, channels, diagonal=True)
        self.hist_reg = nn.Linear(hidden_size, channels)
        self.feat_reg = FeatureRegression(channels)
        self.weight_combine = nn.Linear(channels * 2, channels)

    def forward(self, values, observed):
        deltas = observation_deltas(observed).to(values)
        hidden = values.new_zeros((values.shape[0], self.hidden_size))
        cell = torch.zeros_like(hidden)
        history, features, combined, completed = [], [], [], []
        for step in range(values.shape[1]):
            value, mask, delta = values[:, step], observed[:, step], deltas[:, step]
            hidden = hidden * self.temp_decay_h(delta)
            hist = self.hist_reg(hidden)
            feature = self.feat_reg(torch.where(mask, value, hist))
            # The official multivariate RITS uses a linear gate (no sigmoid).
            alpha = self.weight_combine(torch.cat((self.temp_decay_x(delta), mask.to(values.dtype)), dim=-1))
            estimate = alpha * feature + (1 - alpha) * hist
            filled = torch.where(mask, value, estimate)
            hidden, cell = self.rnn_cell(torch.cat((filled, mask.to(values.dtype)), dim=-1), (hidden, cell))
            history.append(hist)
            features.append(feature)
            combined.append(estimate)
            completed.append(filled)
        return tuple(torch.stack(stage, dim=1) for stage in (history, features, combined, completed))


class BRITSImputer(nn.Module):
    def __init__(self, config: BRITSConfig):
        super().__init__()
        if config.channels is None:
            raise ValueError("BRITS requires the number of input channels")
        self.config = config
        self.rits_f = RITS(config.channels, config.hidden_size)
        self.rits_b = RITS(config.channels, config.hidden_size)

    def _outputs(self, values, observed_mask):
        values, observed = visible_values(values, observed_mask, self.config.seq_len, self.config.channels)
        forward = self.rits_f(values, observed)
        backward = tuple(stage.flip(1) for stage in self.rits_b(values.flip(1), observed.flip(1)))
        # Return the raw combined predictions, before copying visible data back.
        return (forward[2] + backward[2]) / 2, forward, backward

    def forward(self, values, observed_mask, time_features=None):
        return self._outputs(values, observed_mask)[0]

    def training_step(self, batch, criterion):
        prediction, forward, backward = self._outputs(batch["inputs"], batch["observed_mask"])
        loss, components = criterion(prediction, batch["target"], batch["target_mask"])
        reconstruction = loss.new_zeros(())
        if self.config.reconstruction_weight and batch["observed_mask"].any():
            # All six raw reconstruction branches must learn; copied observations
            # would give identically zero error and bypass these parameters.
            for stage in (*forward[:3], *backward[:3]):
                reconstruction = reconstruction + criterion(stage, batch["target"], batch["observed_mask"])[0]
        consistency = (forward[3] - backward[3]).abs().mean()
        total = loss + self.config.reconstruction_weight * reconstruction + self.config.consistency_weight * consistency
        return prediction, total, {**components, "reconstruction_loss": reconstruction.detach(),
                                    "consistency_loss": consistency.detach()}
