"""Mask-safe public inputs and timestamp-based patch construction."""

import torch


def check_inputs(values, times, mask, query_times, channels):
    if values.ndim != 3 or values.shape[-1] != channels or mask.shape != values.shape:
        raise ValueError("Expected values and masks shaped [batch, observed_time, channels]")
    if times.shape != values.shape[:2] or query_times.ndim != 2 or query_times.shape[0] != len(values):
        raise ValueError("Expected observed/query timestamps shaped [batch, time]")
    if not times.shape[1] or not query_times.shape[1]:
        raise ValueError("Observation and query sequences must be nonempty")
    mask = mask.bool()
    values = torch.where(mask, values, torch.zeros_like(values))
    if not torch.isfinite(values).all() or not torch.isfinite(times).all() or not torch.isfinite(query_times).all():
        raise ValueError("Observed values and timestamps must be finite")
    if (times.diff(dim=1) < -1e-7).any() or (query_times.diff(dim=1) < -1e-7).any():
        raise ValueError("Timestamps must be sorted")
    if (query_times[:, :1] < times[:, -1:] - 1e-7).any():
        raise ValueError("Forecast queries must follow the observed context")
    return values, times.to(values.dtype), mask, query_times.to(values.dtype)


def pack_patches(values, times, mask, n_patches, context_end=1.):
    """Divide the configured context interval, retaining every observed value."""
    if ((times < -1e-6) | (times > 1 + 1e-6)).any():
        raise ValueError("Patch model context timestamps must be normalized to [0,1]")
    if not 0 < context_end <= 1:
        raise ValueError("Normalized context boundary must be in (0,1]")
    assignments = (times / context_end * n_patches).floor().long().clamp(0, n_patches - 1)
    valid = mask.any(-1)
    selections = [[((assignments[b] == p) & valid[b]).nonzero().flatten() for p in range(n_patches)]
                  for b in range(len(values))]
    width = max(1, max(len(index) for row in selections for index in row))
    shape = (len(values), n_patches, width, values.shape[-1])
    packed, packed_times = values.new_zeros(shape), times.new_zeros(shape)
    packed_mask = values.new_zeros(shape)
    for b, row in enumerate(selections):
        for p, indices in enumerate(row):
            length = len(indices)
            packed[b, p, :length] = values[b, indices]
            packed_times[b, p, :length] = times[b, indices, None]
            packed_mask[b, p, :length] = mask[b, indices].to(values.dtype)
    return packed, packed_times, packed_mask
