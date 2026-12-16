"""Torch equivalents of the scatter/message-passing operations used by Hi-Patch."""

import inspect

import torch
from torch import nn


def maybe_num_nodes(index, num_nodes=None):
    return num_nodes if num_nodes is not None else int(index.max()) + 1 if index.numel() else 0


def scatter(src, index, dim=0, dim_size=None, reduce="sum"):
    if dim != 0 or index.ndim != 1 or len(index) != len(src):
        raise ValueError("Hi-Patch scatter expects a one-dimensional row index")
    size = maybe_num_nodes(index, dim_size)
    shape = (size, *src.shape[1:])
    if reduce in {"sum", "add", "mean"}:
        result = src.new_zeros(shape).index_add(0, index, src)
        if reduce == "mean":
            counts = src.new_zeros(size).index_add(0, index, src.new_ones(len(index)))
            result = result / counts.clamp_min(1).reshape(size, *([1] * (src.ndim - 1)))
        return result
    if reduce == "max":
        result = src.new_full(shape, -torch.inf)
        expanded = index.reshape(-1, *([1] * (src.ndim - 1))).expand_as(src)
        result = result.scatter_reduce(0, expanded, src, reduce="amax", include_self=True)
        return torch.where(torch.isfinite(result), result, torch.zeros_like(result))
    raise ValueError("Unsupported reduction: " + reduce)


class MessagePassing(nn.Module):
    """Source-to-target additive propagation, the subset required by Hi-Patch."""

    def __init__(self, aggr="add", **kwargs):
        super().__init__()
        if aggr != "add":
            raise ValueError("Only additive message aggregation is supported")

    def propagate(self, edge_index, x, **kwargs):
        source, target = edge_index
        arguments = {"x_j": x[source], "x_i": x[target], "edge_index_i": target, **kwargs}
        message_args = {name: arguments[name] for name in inspect.signature(self.message).parameters}
        messages = self.message(**message_args)
        output = scatter(messages, target, dim_size=len(x), reduce="sum")
        update_args = {name: kwargs[name] for name in inspect.signature(self.update).parameters if name != "aggr_out"}
        return self.update(output, **update_args)
