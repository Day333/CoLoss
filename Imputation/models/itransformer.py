"""iTransformer encoder with a same-length reconstruction head."""

from dataclasses import dataclass

import torch
from torch import nn

from .layers import AttentionLayer, DataEmbeddingInverted, Encoder, EncoderLayer, FullAttention


@dataclass
class ModelConfig:
    seq_len: int = 96
    d_model: int = 128
    d_ff: int = 128
    n_heads: int = 8
    e_layers: int = 2
    dropout: float = 0.1
    activation: str = "gelu"
    use_norm: bool = True

    def __post_init__(self):
        if min(self.seq_len, self.d_model, self.d_ff, self.n_heads, self.e_layers) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.activation not in {"relu", "gelu"}:
            raise ValueError("activation must be relu or gelu")


class ITransformerImputer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.enc_embedding = DataEmbeddingInverted(config.seq_len, config.d_model, config.dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(FullAttention(dropout=config.dropout), config.d_model, config.n_heads),
                    config.d_model,
                    config.d_ff,
                    config.dropout,
                    config.activation,
                )
                for _ in range(config.e_layers)
            ],
            nn.LayerNorm(config.d_model),
        )
        self.projector = nn.Linear(config.d_model, config.seq_len)

    def forward(self, values, observed_mask, time_features=None):
        if values.ndim != 3 or values.shape[1] != self.config.seq_len:
            raise ValueError("Expected values shaped [batch, seq_len, variables]")
        if observed_mask.shape != values.shape:
            raise ValueError("The observation mask must have the same shape as the input")
        observed_mask = observed_mask.bool()
        # Never allow hidden target values into embedding or normalization.
        visible = torch.where(observed_mask, values, torch.zeros_like(values))
        channels = visible.shape[-1]
        if self.config.use_norm:
            count = observed_mask.sum(dim=1, keepdim=True)
            mean = (visible.sum(dim=1, keepdim=True) / count.clamp_min(1)).detach()
            centered = torch.where(observed_mask, visible - mean, torch.zeros_like(visible))
            variance = centered.square().sum(dim=1, keepdim=True) / count.clamp_min(1)
            scale = torch.where(count > 0, torch.sqrt(variance + 1e-5), torch.ones_like(variance)).detach()
            visible = centered / scale
        encoded = self.encoder(self.enc_embedding(visible, time_features))
        output = self.projector(encoded).permute(0, 2, 1)[:, :, :channels]
        if self.config.use_norm:
            output = output * scale + mean
        return output
