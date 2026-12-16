"""GRU-D decay cell with causal last observations and explicit future queries."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from ._vendor.grud_core import BackboneGRUD
from .common import check_inputs


@dataclass
class GRUDConfig:
    channels: Optional[int] = None
    hidden_dim: int = 100

    def __post_init__(self):
        if self.hidden_dim < 1 or self.channels is not None and self.channels < 1:
            raise ValueError("GRU-D dimensions must be positive")


def causal_inputs(values, times, mask):
    """Per-feature time since the previous observation, never a future LOCF value."""
    # Index zero denotes the initial value (zero) and initial timestamp.
    # Shift the cumulative index by one step so the current observation is
    # never used as its own previous observation.
    steps = torch.arange(1, values.shape[1] + 1, device=values.device)[None, :, None]
    latest = torch.where(mask, steps, 0).cummax(dim=1).values
    previous = torch.cat((torch.zeros_like(latest[:, :1]), latest[:, :-1]), dim=1)
    carried = torch.cat((torch.zeros_like(values[:, :1]), values), dim=1).gather(1, previous)
    time_source = torch.cat((times[:, :1], times), dim=1)
    last_time = time_source[:, :, None].expand(-1, -1, values.shape[-1]).gather(1, previous)
    return times[:, :, None] - last_time, carried


class GRUDForecaster(nn.Module):
    def __init__(self, config: GRUDConfig):
        super().__init__()
        if config.channels is None:
            raise ValueError("GRU-D needs the data channel count")
        self.config = config
        self.backbone = BackboneGRUD(1, config.channels, config.hidden_dim)
        self.output_projection = nn.Linear(config.hidden_dim, config.channels)
        # Preserve the zero fallback for missing inputs in both data profiles;
        # no statistics from a sample's future targets enter this model.
        self.register_buffer("empirical_mean", torch.zeros(config.channels))

    def forward(self, values, times, mask, query_times):
        values, times, mask, query_times = check_inputs(values, times, mask, query_times, self.config.channels)
        visible = mask.any(-1)
        lengths = visible.sum(dim=1)
        if (lengths == 0).any():
            raise ValueError("GRU-D requires at least one historical observation")
        width = int(lengths.max())
        positions = torch.arange(values.shape[1], device=values.device)[None, :]
        # Compact real history rows in chronological order. A shorter history
        # then waits, without a cell update, until the shared forecast boundary.
        order = torch.where(visible, positions, positions + values.shape[1]).argsort(dim=1)[:, :width]
        indices = order[:, :, None].expand(-1, -1, values.shape[-1])
        values, mask = values.gather(1, indices), mask.gather(1, indices)
        history_valid = torch.arange(width, device=values.device)[None, :] < lengths[:, None]
        times = torch.where(history_valid, times.gather(1, order), times[:, -1:])
        return self._forecast(values, times, mask, query_times, history_valid)

    def _forecast(self, values, times, mask, query_times, history_valid=None):
        future = values.new_zeros(len(values), query_times.shape[1], values.shape[-1])
        all_values = torch.cat([values, future], dim=1)
        all_mask = torch.cat([mask, torch.zeros_like(future, dtype=torch.bool)], dim=1)
        all_times = torch.cat([times, query_times], dim=1)
        deltas, carried = causal_inputs(all_values, all_times, all_mask)
        self.backbone.n_steps = all_values.shape[1]
        step_valid = None if history_valid is None else torch.cat(
            (history_valid, torch.ones_like(query_times, dtype=torch.bool)), dim=1)
        representation, _ = self.backbone(all_values, all_mask.to(values.dtype), deltas,
                                          self.empirical_mean, carried, step_valid=step_valid)
        return self.output_projection(representation[:, -query_times.shape[1]:])
