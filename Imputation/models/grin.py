"""GRIN adapter, with a checkpointed graph fitted only on training observations."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from .common import visible_values
from .grin_core import BiGRIL


@dataclass
class GRINConfig:
    seq_len: int = 96
    channels: Optional[int] = None
    hidden_size: int = 64
    d_ff: int = 64
    n_layers: int = 1
    kernel_size: int = 2
    decoder_order: int = 1
    embedding_size: int = 8
    dropout: float = 0.0
    layer_norm: bool = False
    global_attention: bool = False
    adjacency_path: Optional[str] = None
    graph_threshold: float = 0.1
    graph_top_k: int = 8
    graph_min_overlap: int = 3
    auxiliary_weight: float = 1.0

    def __post_init__(self):
        if min(self.seq_len, self.hidden_size, self.d_ff, self.n_layers, self.kernel_size, self.decoder_order) < 1:
            raise ValueError("GRIN dimensions and orders must be positive")
        if self.channels is not None and self.channels < 1:
            raise ValueError("GRIN needs at least one variable")
        if self.embedding_size < 0 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid GRIN embedding or dropout")
        if not 0 <= self.graph_threshold <= 1 or self.graph_top_k < 0 or self.graph_min_overlap < 2:
            raise ValueError("Invalid GRIN graph settings")
        if not math.isfinite(self.auxiliary_weight) or self.auxiliary_weight < 0:
            raise ValueError("GRIN auxiliary weight must be finite and nonnegative")
        if self.global_attention and (self.hidden_size % 2 or self.channels == 1):
            raise ValueError("GRIN global attention needs even hidden size and at least two nodes")


def training_correlation_graph(dataset, threshold=0.1, top_k=8, min_overlap=3):
    """Pairwise-complete Pearson correlation, never zero-filled correlation.

    A patient array is flattened only for estimating co-observation statistics;
    patient sequences remain separate throughout model training.
    """
    if dataset.split != "train":
        raise ValueError("A GRIN graph may only be fitted on the training partition")
    channels = dataset.values.shape[-1]
    values = dataset.values.reshape(-1, channels)
    available = dataset.available.reshape(-1, channels)
    count = np.zeros((channels, channels), dtype=np.float64)
    sums = np.zeros_like(count)
    squares = np.zeros_like(count)
    products = np.zeros_like(count)
    for start in range(0, len(values), 8192):
        mask = available[start:start + 8192].astype(np.float64)
        observed = np.where(mask.astype(bool), values[start:start + 8192], 0).astype(np.float64)
        count += mask.T @ mask
        sums += observed.T @ mask
        squares += np.square(observed).T @ mask
        products += observed.T @ observed
    denominator = np.maximum(count, 1)
    covariance = products - sums * sums.T / denominator
    variance = np.maximum(squares - np.square(sums) / denominator, 0)
    normalizer = np.sqrt(variance * variance.T)
    correlation = np.divide(covariance, normalizer, out=np.zeros_like(covariance),
                            where=(count >= min_overlap) & (normalizer > 1e-12))
    weights = np.clip(np.abs(correlation), 0, 1)
    weights[weights < threshold] = 0
    np.fill_diagonal(weights, 0)
    if 0 < top_k < channels - 1:
        selected = np.argsort(-weights, axis=1, kind="stable")[:, :top_k]
        sparse = np.zeros_like(weights)
        np.put_along_axis(sparse, selected, np.take_along_axis(weights, selected, axis=1), axis=1)
        weights = np.maximum(sparse, sparse.T)
    return weights.astype(np.float32)


class GRINImputer(nn.Module):
    def __init__(self, config: GRINConfig):
        super().__init__()
        if config.channels is None:
            raise ValueError("GRIN requires the number of input channels")
        self.config = config
        # A standalone forward has a complete graph. The training engine replaces
        # it with the training-only graph; checkpoint loading restores its buffer.
        self.register_buffer("adjacency", torch.ones(config.channels, config.channels) - torch.eye(config.channels))
        self.backbone = BiGRIL(input_size=1, hidden_size=config.hidden_size, ff_size=config.d_ff,
                              ff_dropout=config.dropout, n_layers=config.n_layers, n_nodes=config.channels,
                              kernel_size=config.kernel_size, decoder_order=config.decoder_order,
                              global_att=config.global_attention, embedding_size=config.embedding_size,
                              layer_norm=config.layer_norm, merge="mlp")

    def prepare_training(self, dataset, columns):
        if dataset.split != "train":
            raise ValueError("GRIN graph preparation requires the training partition")
        if self.config.adjacency_path:
            path = Path(self.config.adjacency_path).expanduser().resolve()
            if path.suffix.lower() == ".npz":
                with np.load(path, allow_pickle=False) as archive:
                    weights = archive["adjacency"].copy()
                    if "columns" in archive and archive["columns"].tolist() != list(columns):
                        raise ValueError("Adjacency variable order differs from the dataset columns")
            elif path.suffix.lower() == ".npy":
                weights = np.load(path, allow_pickle=False)
            else:
                raise ValueError("GRIN adjacency must be .npy or .npz (key: adjacency)")
            metadata = {"source": "external", "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        else:
            weights = training_correlation_graph(dataset, self.config.graph_threshold,
                                                 self.config.graph_top_k, self.config.graph_min_overlap)
            metadata = {"source": "training_pairwise_complete_absolute_pearson", "split": "train",
                        "threshold": self.config.graph_threshold, "top_k": self.config.graph_top_k,
                        "min_overlap": self.config.graph_min_overlap}
        weights = np.asarray(weights, dtype=np.float32).copy()
        if weights.shape != tuple(self.adjacency.shape) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Adjacency must be finite, nonnegative and shaped [variables, variables]")
        np.fill_diagonal(weights, 0)
        self.adjacency.copy_(torch.as_tensor(weights, device=self.adjacency.device))
        self.training_metadata = {"graph": {**metadata, "columns": list(columns), "nodes": len(columns),
                                            "directed_edges": int(np.count_nonzero(weights))}}
        return self.training_metadata

    def _outputs(self, values, observed_mask):
        values, observed = visible_values(values, observed_mask, self.config.seq_len, self.config.channels)
        # Official core layout: [batch, features=1, graph nodes, time].
        imputation, predictions = self.backbone(values.transpose(1, 2).unsqueeze(1), self.adjacency,
                                               mask=observed.transpose(1, 2).unsqueeze(1), cached_support=False)
        return imputation.squeeze(1).transpose(1, 2), predictions.squeeze(2).transpose(-1, -2)

    def forward(self, values, observed_mask, time_features=None):
        return self._outputs(values, observed_mask)[0]

    def training_step(self, batch, criterion):
        prediction, auxiliary = self._outputs(batch["inputs"], batch["observed_mask"])
        loss, components = criterion(prediction, batch["target"], batch["target_mask"])
        auxiliary_loss = loss.new_zeros(())
        if self.config.auxiliary_weight:
            available = batch["observed_mask"] | batch["target_mask"]
            for stage in auxiliary:
                auxiliary_loss = auxiliary_loss + criterion(stage, batch["target"], available)[0]
        return prediction, loss + self.config.auxiliary_weight * auxiliary_loss, {
            **components, "auxiliary_loss": auxiliary_loss.detach()}
