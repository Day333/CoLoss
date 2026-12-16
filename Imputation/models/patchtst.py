"""PatchTST imputation head, adapted from the FreDF/TSL implementation."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .common import PositionalEmbedding, observed_normalize, visible_values
from .itransformer import ModelConfig
from .layers import AttentionLayer, Encoder, EncoderLayer, FullAttention


@dataclass
class PatchTSTConfig(ModelConfig):
    patch_len: int = 16
    stride: int = 8
    channels: Optional[int] = None

    def __post_init__(self):
        super().__post_init__()
        if not 1 <= self.patch_len <= self.seq_len or self.stride < 1:
            raise ValueError("PatchTST requires 1 <= patch_len <= seq_len and positive stride")
        if self.channels is not None and self.channels < 1:
            raise ValueError("channels must be positive")


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, dropout):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        variables = values.shape[1]
        patches = self.padding_patch_layer(values).unfold(-1, self.patch_len, self.stride)
        patches = patches.reshape(-1, patches.shape[2], patches.shape[3])
        embedded = self.value_embedding(patches) + self.position_embedding(patches)
        return self.dropout(embedded), variables


class FlattenHead(nn.Module):
    def __init__(self, features, seq_len, dropout):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(features, seq_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        return self.dropout(self.linear(self.flatten(values)))


class PatchTSTImputer(nn.Module):
    def __init__(self, config: PatchTSTConfig):
        super().__init__()
        self.config = config
        self.patch_embedding = PatchEmbedding(config.d_model, config.patch_len, config.stride, config.dropout)
        self.encoder = Encoder([
            EncoderLayer(AttentionLayer(FullAttention(dropout=config.dropout), config.d_model, config.n_heads),
                         config.d_model, config.d_ff, config.dropout, config.activation)
            for _ in range(config.e_layers)
        ], nn.LayerNorm(config.d_model))
        patches = (config.seq_len - config.patch_len) // config.stride + 2
        self.head = FlattenHead(config.d_model * patches, config.seq_len, config.dropout)

    def forward(self, values, observed_mask, time_features=None):
        values, observed = visible_values(values, observed_mask, self.config.seq_len, self.config.channels)
        if self.config.use_norm:
            values, mean, scale = observed_normalize(values, observed)
        encoded, variables = self.patch_embedding(values.permute(0, 2, 1))
        encoded = self.encoder(encoded)
        encoded = encoded.reshape(-1, variables, encoded.shape[-2], encoded.shape[-1]).permute(0, 1, 3, 2)
        output = self.head(encoded).permute(0, 2, 1)
        return output * scale + mean if self.config.use_norm else output
