"""TimesNet's period-wise 2D convolution backbone with an imputation head."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .common import PositionalEmbedding, observed_normalize, visible_values


@dataclass
class TimesNetConfig:
    seq_len: int = 96
    channels: Optional[int] = None
    d_model: int = 128
    d_ff: int = 128
    e_layers: int = 2
    dropout: float = 0.1
    top_k: int = 5
    num_kernels: int = 6
    time_feature_dim: Optional[int] = None
    use_norm: bool = True

    def __post_init__(self):
        if min(self.seq_len, self.d_model, self.d_ff, self.e_layers, self.top_k, self.num_kernels) < 1:
            raise ValueError("TimesNet dimensions must be positive")
        if self.top_k > self.seq_len // 2:
            raise ValueError("TimesNet top_k cannot exceed seq_len // 2")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.channels is not None and self.channels < 1:
            raise ValueError("channels must be positive")
        if self.time_feature_dim is not None and self.time_feature_dim < 0:
            raise ValueError("time_feature_dim must be nonnegative")


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels):
        super().__init__()
        self.kernels = nn.ModuleList([nn.Conv2d(in_channels, out_channels, 2 * i + 1, padding=i)
                                      for i in range(num_kernels)])
        for layer in self.kernels:
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, values):
        return torch.stack([layer(values) for layer in self.kernels], dim=-1).mean(dim=-1)


class TimesBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.seq_len, self.k = config.seq_len, config.top_k
        self.conv = nn.Sequential(InceptionBlock(config.d_model, config.d_ff, config.num_kernels), nn.GELU(),
                                  InceptionBlock(config.d_ff, config.d_model, config.num_kernels))

    def forward(self, values):
        batch, length, width = values.shape
        spectrum = torch.fft.rfft(values, dim=1)
        importance = spectrum.abs().mean(0).mean(-1)
        # Exclude DC even for constant/all-zero inputs, where every magnitude ties.
        importance = importance.clone()
        importance[0] = float("-inf")
        indices = torch.topk(importance, self.k).indices
        periods = (length // indices).detach().cpu().tolist()
        weights = spectrum.abs().mean(-1)[:, indices]
        candidates = []
        for period in periods:
            padded_length = ((length + period - 1) // period) * period
            padded = F.pad(values, (0, 0, 0, padded_length - length))
            grid = padded.reshape(batch, padded_length // period, period, width).permute(0, 3, 1, 2)
            grid = self.conv(grid).permute(0, 2, 3, 1).reshape(batch, padded_length, width)
            candidates.append(grid[:, :length])
        candidates = torch.stack(candidates, dim=-1)
        weights = torch.softmax(weights, dim=1)[:, None, None, :]
        return (candidates * weights).sum(-1) + values


class TokenEmbedding(nn.Module):
    def __init__(self, channels, d_model):
        super().__init__()
        self.tokenConv = nn.Conv1d(channels, d_model, 3, padding=1, padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, values):
        return self.tokenConv(values.permute(0, 2, 1)).transpose(1, 2)


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, dimensions, d_model):
        super().__init__()
        self.embed = nn.Linear(dimensions, d_model, bias=False)

    def forward(self, values):
        return self.embed(values)


class DataEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.time_feature_dim = config.time_feature_dim or 0
        self.value_embedding = TokenEmbedding(config.channels, config.d_model)
        self.position_embedding = PositionalEmbedding(config.d_model)
        self.temporal_embedding = TimeFeatureEmbedding(self.time_feature_dim, config.d_model) if self.time_feature_dim else None
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, values, time_features):
        embedded = self.value_embedding(values)
        if self.temporal_embedding is not None:
            if time_features is None or time_features.shape != (*values.shape[:2], self.time_feature_dim):
                raise ValueError("TimesNet calendar-feature dimensions do not match the model")
            embedded = embedded + self.temporal_embedding(time_features)
        return self.dropout(embedded + self.position_embedding(values))


class TimesNetImputer(nn.Module):
    def __init__(self, config: TimesNetConfig):
        super().__init__()
        if config.channels is None:
            raise ValueError("TimesNet requires the number of input channels")
        self.config = config
        self.model = nn.ModuleList([TimesBlock(config) for _ in range(config.e_layers)])
        self.enc_embedding = DataEmbedding(config)
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.projection = nn.Linear(config.d_model, config.channels)

    def forward(self, values, observed_mask, time_features=None):
        values, observed = visible_values(values, observed_mask, self.config.seq_len, self.config.channels)
        if self.config.use_norm:
            values, mean, scale = observed_normalize(values, observed)
        encoded = self.enc_embedding(values, time_features)
        for layer in self.model:
            encoded = self.layer_norm(layer(encoded))
        output = self.projection(encoded)
        return output * scale + mean if self.config.use_norm else output
