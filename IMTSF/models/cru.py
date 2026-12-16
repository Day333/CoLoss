"""Original continuous-discrete Kalman core, with a same-variable forecast head."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import torch
from torch import nn

from ._vendor.cru_cell import var_activation, var_activation_inverse
from ._vendor.cru_encoder import Encoder
from ._vendor.cru_layer import CRULayer
from .common import check_inputs


@dataclass
class CRUConfig:
    channels: Optional[int] = None
    state_dim: int = 32
    hidden_dim: int = 50
    num_basis: int = 8
    bandwidth: int = 3
    transition_variance: float = 0.1

    def __post_init__(self):
        if self.state_dim < 4 or self.state_dim % 2 or min(self.hidden_dim, self.num_basis) < 1:
            raise ValueError("CRU state dimension must be even and >=4; other dimensions must be positive")
        if self.bandwidth < 0 or self.transition_variance <= 0:
            raise ValueError("Invalid CRU transition configuration")
        if self.channels is not None and self.channels < 1:
            raise ValueError("channels must be positive")


class ObservationEncoder(Encoder):
    def __init__(self, channels, hidden_dim, latent_dim):
        self.channels, self.hidden_dim = channels, hidden_dim
        super().__init__(latent_dim, enc_var_activation="exp", output_normalization="pre")

    def _build_hidden_layers(self):
        layers = []
        width = self.channels
        for _ in range(3):
            layers.extend([nn.Linear(width, self.hidden_dim), nn.ReLU(), nn.LayerNorm(self.hidden_dim)])
            width = self.hidden_dim
        return nn.ModuleList(layers), self.hidden_dim


class CRUForecaster(nn.Module):
    def __init__(self, config: CRUConfig):
        super().__init__()
        if config.channels is None:
            raise ValueError("CRU needs the data channel count")
        self.config = config
        latent_dim = config.state_dim // 2
        args = SimpleNamespace(rkn=False, f_cru=False, orthogonal=True, t_sensitive_trans_net=False,
                               num_basis=config.num_basis, bandwidth=min(config.bandwidth, latent_dim - 1),
                               trans_covar=config.transition_variance, trans_var_activation="softplus",
                               trans_net_hidden_units=[config.hidden_dim], trans_net_hidden_activation="Tanh")
        self.encoder = ObservationEncoder(config.channels, config.hidden_dim, latent_dim)
        self.cru_layer = CRULayer(latent_dim, args, dtype=torch.float64)
        layers, width = [], config.state_dim
        for _ in range(3):
            layers.extend([nn.Linear(width, config.hidden_dim), nn.ReLU(), nn.LayerNorm(config.hidden_dim)])
            width = config.hidden_dim
        self.decoder = nn.Sequential(*layers, nn.Linear(width, config.channels))
        initial = float(var_activation_inverse(10.0))
        self.log_upper_variance = nn.Parameter(torch.full((1, latent_dim), initial))
        self.log_lower_variance = nn.Parameter(torch.full((1, latent_dim), initial))
        self.register_buffer("initial_mean", torch.zeros(1, config.state_dim))
        self.register_buffer("initial_cross_variance", torch.zeros(1, latent_dim))
        self.double()

    def forward(self, values, times, mask, query_times):
        values, times, mask, query_times = check_inputs(values, times, mask, query_times, self.config.channels)
        dtype = values.dtype
        future = values.new_zeros(len(values), query_times.shape[1], values.shape[-1])
        all_values = torch.cat([values, future], dim=1).double()
        all_times = torch.cat([times, query_times], dim=1).double()
        # Any observed feature makes a timestamp valid; forecast queries never update the filter.
        valid = torch.cat([mask.any(-1), torch.zeros_like(query_times, dtype=torch.bool)], dim=1)
        mean, variance = self.encoder(all_values)
        post_mean, _, _, _, _ = self.cru_layer(mean, variance, self.initial_mean,
                                             [var_activation(self.log_upper_variance), var_activation(self.log_lower_variance), self.initial_cross_variance],
                                             obs_valid=valid, time_points=all_times)
        return self.decoder(post_mean[:, -query_times.shape[1]:]).to(dtype)
