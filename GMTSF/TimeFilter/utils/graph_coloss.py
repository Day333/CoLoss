"""CoLoss restricted to the dataset's fixed prior-graph edges."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


def add_graph_coloss_arguments(parser):
    parser.add_argument("--cv_graph_path", default=None, help="Prior adjacency.npy; defaults to the dataset directory")
    parser.add_argument("--cv_edge_chunk_size", type=int, default=64)


class GraphCoLoss(nn.Module):
    def __init__(self, args, data_columns):
        super().__init__()
        weights = (args.alpha_add_loss, args.beta_add_loss)
        if (not all(math.isfinite(w) and w >= 0 for w in weights)
                or not math.isclose(sum(weights), 1., rel_tol=0, abs_tol=1e-8)):
            raise ValueError("MSE and graph-difference weights must be nonnegative and sum to one")
        folder = Path(args.root_path)
        metadata_path = folder / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        declared = metadata["column_order"]
        columns = list(data_columns)
        if len(set(columns)) != len(columns) or set(columns) != set(declared):
            raise ValueError("Graph CoLoss requires all metadata variables exactly once")
        if args.features != "M":
            raise ValueError("Graph CoLoss requires multivariate features=M")
        with (folder / args.data_path).open(encoding="utf-8", newline="") as stream:
            if next(csv.reader(stream)) != ["date"] + declared:
                raise ValueError("Graph metadata and CSV column orders differ")
        graph_path = Path(args.cv_graph_path) if args.cv_graph_path else folder / "adjacency.npy"
        digest = hashlib.sha256(graph_path.read_bytes()).hexdigest()
        expected = metadata.get("artifacts", {}).get(graph_path.name)
        if expected and digest != expected:
            raise ValueError("Prior graph checksum differs from metadata")
        graph = np.load(graph_path, allow_pickle=False)
        if (graph.shape != (len(declared), len(declared)) or not np.isfinite(graph).all()
                or not np.isin(graph, [0, 1]).all() or not np.array_equal(graph, graph.T)
                or np.diag(graph).any()):
            raise ValueError("Prior graph must be symmetric binary, have no self loops, and match CSV dimensions")
        permutation = [declared.index(column) for column in columns]
        graph = graph[np.ix_(permutation, permutation)]
        edges = np.column_stack(np.where(np.triu(graph, k=1) > 0))
        if not len(edges):
            raise ValueError("Prior graph has no edges; refusing a fully connected fallback")
        self.register_buffer("edges", torch.as_tensor(edges, dtype=torch.long))
        self.channels = len(columns)
        self.patch_len = args.cv_patch_len
        if self.patch_len is None or self.patch_len <= 0 or args.pred_len % self.patch_len:
            raise ValueError("Graph CoLoss patch length must divide pred_len")
        self.pairs = str(args.num_pairs)
        if self.pairs != "max" and not self.pairs.isdigit():
            raise ValueError("CoLoss num_pairs must be max or a nonnegative integer")
        self.chunk_size = args.cv_edge_chunk_size
        if self.chunk_size <= 0:
            raise ValueError("CoLoss edge chunk size must be positive")
        self.configuration = {
            "graph": str(graph_path.resolve()), "graph_sha256": digest,
            "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "columns": columns, "edges": len(edges), "cv_patch_len": self.patch_len,
            "cv_num_patches": args.pred_len // self.patch_len, "num_pairs": self.pairs,
            "alpha_add_loss": args.alpha_add_loss, "beta_add_loss": args.beta_add_loss,
            "normalization": "mean over batch, selected graph-edge patch pairs, and patch time points",
        }

    def forward(self, pred, target):
        if pred.ndim != 3 or pred.shape != target.shape or pred.size(2) != self.channels:
            raise ValueError("Graph CoLoss requires aligned [batch, time, channel] tensors")
        batch, horizon, channels = pred.shape
        if horizon % self.patch_len:
            raise ValueError("Prediction length does not align with CoLoss patches")
        patches = horizon // self.patch_len
        edge_count = self.edges.size(0)
        available = edge_count * patches * patches
        count = available if self.pairs == "max" else min(int(self.pairs), available)
        zero = (pred - target).sum() * 0
        if not count:
            return zero
        pred_nodes = pred.reshape(batch, patches, self.patch_len, channels).permute(0, 1, 3, 2).reshape(batch, -1, self.patch_len)
        true_nodes = target.reshape(batch, patches, self.patch_len, channels).permute(0, 1, 3, 2).reshape(batch, -1, self.patch_len)
        samples = None if count == available else torch.randint(available, (count,), device=pred.device)
        total = zero
        for start in range(0, count, self.chunk_size):
            selected = (torch.arange(start, min(start + self.chunk_size, count), device=pred.device)
                        if samples is None else samples[start:start + self.chunk_size])
            edge_ids = selected % edge_count
            patch_pairs = selected // edge_count
            left = (patch_pairs // patches) * channels + self.edges[edge_ids, 0]
            right = (patch_pairs % patches) * channels + self.edges[edge_ids, 1]
            error = ((pred_nodes[:, left] - pred_nodes[:, right])
                     - (true_nodes[:, left] - true_nodes[:, right]))
            total = total + error.float().abs().sum()
        return total / (batch * count * self.patch_len)
