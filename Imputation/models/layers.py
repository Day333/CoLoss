"""The layers used by the project's iTransformer backbone.

Adapted from iTransformer/layers/{Embed,SelfAttention_Family,Transformer_EncDec}.py
and iTransformer/utils/masking.py. Unused model families are deliberately omitted.
"""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


class TriangularCausalMask:
    def __init__(self, batch_size, length, device="cpu"):
        with torch.no_grad():
            self.mask = torch.triu(
                torch.ones(batch_size, 1, length, length, dtype=torch.bool, device=device),
                diagonal=1,
            )


class DataEmbeddingInverted(nn.Module):
    def __init__(self, seq_len, d_model, dropout=0.1):
        super().__init__()
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, time_features=None):
        x = x.permute(0, 2, 1)
        if time_features is not None and time_features.shape[-1]:
            x = torch.cat([x, time_features.permute(0, 2, 1)], dim=1)
        return self.dropout(self.value_embedding(x))


class FullAttention(nn.Module):
    def __init__(self, mask_flag=False, scale=None, dropout=0.1):
        super().__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values, attn_mask=None):
        batch, length, _, width = queries.shape
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(batch, length, queries.device)
            scores.masked_fill_(attn_mask.mask, float("-inf"))
        attention = self.dropout(torch.softmax((self.scale or 1 / sqrt(width)) * scores, dim=-1))
        output = torch.einsum("bhls,bshd->blhd", attention, values)
        return output.contiguous(), None


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        self.inner_attention = attention
        self.n_heads = n_heads
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.out_projection = nn.Linear(d_model, d_model)

    def forward(self, queries, keys, values, attn_mask=None):
        batch, length, _ = queries.shape
        source_length = keys.shape[1]
        heads = self.n_heads
        queries = self.query_projection(queries).view(batch, length, heads, -1)
        keys = self.key_projection(keys).view(batch, source_length, heads, -1)
        values = self.value_projection(values).view(batch, source_length, heads, -1)
        output, attention = self.inner_attention(queries, keys, values, attn_mask)
        return self.out_projection(output.view(batch, length, -1)), attention


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout=0.1, activation="gelu"):
        super().__init__()
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        update, attention = self.attention(x, x, x, attn_mask)
        x = self.norm1(x + self.dropout(update))
        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attention


class Encoder(nn.Module):
    def __init__(self, attention_layers, norm_layer):
        super().__init__()
        self.attn_layers = nn.ModuleList(attention_layers)
        self.norm = norm_layer

    def forward(self, x):
        for layer in self.attn_layers:
            x, _ = layer(x)
        return self.norm(x)
