"""Original Hi-Patch and t-PatchGNN backbones on time-based irregular patches."""

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Optional

from torch import nn

from ._vendor.hipatch_core import Hi_Patch
from ._vendor.patchgnn_core import tPatchGNN
from .common import check_inputs, pack_patches


@dataclass
class HiPatchConfig:
    channels: Optional[int] = None
    hidden_dim: int = 64
    n_heads: int = 1
    n_layers: int = 1
    n_patches: int = 4
    context_end: float = 1.

    def __post_init__(self):
        if min(self.hidden_dim, self.n_heads, self.n_layers, self.n_patches) < 1 or self.hidden_dim % self.n_heads:
            raise ValueError("Positive graph dimensions and hidden_dim divisible by n_heads are required")
        if self.hidden_dim < 2 or self.hidden_dim % 2 or self.n_patches > 512:
            raise ValueError("Graph hidden_dim must be positive even; at most 512 patches")
        if self.channels is not None and self.channels < 1:
            raise ValueError("channels must be positive")
        if not math.isfinite(self.context_end) or not 0 < self.context_end <= 1:
            raise ValueError("Normalized context boundary must be in (0,1]")


@dataclass
class PatchGNNConfig(HiPatchConfig):
    time_embedding_dim: int = 10
    node_dim: int = 10
    transformer_layers: int = 1
    hops: int = 1

    def __post_init__(self):
        super().__post_init__()
        if min(self.node_dim, self.transformer_layers, self.hops) < 1 or self.time_embedding_dim < 2:
            raise ValueError("Invalid PatchGNN dimensions")


class GraphForecaster(nn.Module):
    def forward(self, values, times, mask, query_times):
        values, times, mask, query_times = check_inputs(values, times, mask, query_times, self.config.channels)
        packed, packed_times, packed_mask = pack_patches(values, times, mask, self.config.n_patches,
                                                       self.config.context_end)
        self.backbone.device = values.device
        output = self.backbone.forecasting(query_times, packed, packed_times, packed_mask)
        return output.squeeze(0)


class HiPatchForecaster(GraphForecaster):
    def __init__(self, config: HiPatchConfig):
        super().__init__()
        if config.channels is None:
            raise ValueError("Hi-Patch needs the data channel count")
        self.config = config
        args = SimpleNamespace(device="cpu", ndim=config.channels, hid_dim=config.hidden_dim, nhead=config.n_heads,
                               nlayer=config.n_layers, alpha=1.0, res=1.0, task="forecasting",
                               patch_layer=math.ceil(math.log2(config.n_patches)) + 1)
        self.backbone = Hi_Patch(args)


class PatchGNNForecaster(GraphForecaster):
    def __init__(self, config: PatchGNNConfig):
        super().__init__()
        if config.channels is None:
            raise ValueError("PatchGNN needs the data channel count")
        self.config = config
        args = SimpleNamespace(device="cpu", ndim=config.channels, hid_dim=config.hidden_dim, nhead=config.n_heads,
                               nlayer=config.n_layers, npatch=config.n_patches, te_dim=config.time_embedding_dim,
                               tf_layer=config.transformer_layers, node_dim=config.node_dim, hop=config.hops, outlayer="Linear")
        self.backbone = tPatchGNN(args)
