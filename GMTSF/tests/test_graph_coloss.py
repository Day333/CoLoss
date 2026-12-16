"""Validate sparse graph support, column alignment, normalization and gradients."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


class GraphCoLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = {}
        for model in ("iTransformer", "DLinear", "TimeFilter"):
            path = ROOT / model / "utils/graph_coloss.py"
            spec = importlib.util.spec_from_file_location("graph_cv_" + model, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cls.modules[model] = module

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="gmtsf-graph-test-")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.columns = ["a", "b", "c", "d"]
        with (self.folder / "data.csv").open("w", newline="") as stream:
            csv.writer(stream).writerow(["date"] + self.columns)
        self.graph = np.array([[0, 0, 1, 0], [0, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
        self.save_graph(self.graph)

    def save_graph(self, graph):
        np.save(self.folder / "adjacency.npy", graph, allow_pickle=False)
        digest = hashlib.sha256((self.folder / "adjacency.npy").read_bytes()).hexdigest()
        (self.folder / "metadata.json").write_text(json.dumps({
            "column_order": self.columns, "artifacts": {"adjacency.npy": digest}}))

    def criterion(self, module, length=4, columns=None, weights=(.4, .6)):
        args = SimpleNamespace(root_path=str(self.folder), data_path="data.csv", features="M",
                               cv_graph_path=None, cv_patch_len=length, pred_len=4, num_pairs="max",
                               cv_edge_chunk_size=1, alpha_add_loss=weights[0], beta_add_loss=weights[1])
        return module.GraphCoLoss(args, columns or self.columns)

    def test_sparse_edges_match_manual_loss_and_gradient_with_and_without_patches(self):
        torch.manual_seed(2026)
        pred = torch.randn(2, 4, 4, requires_grad=True)
        target = torch.randn_like(pred)
        for model, module in self.modules.items():
            for length in (4, 2, 1):
                with self.subTest(model=model, patch_length=length):
                    pieces = []
                    for i, j in ((0, 2), (1, 2)):
                        for p in range(0, 4, length):
                            for q in range(0, 4, length):
                                error = ((pred[:, p:p+length, i] - pred[:, q:q+length, j])
                                         - (target[:, p:p+length, i] - target[:, q:q+length, j]))
                                pieces.append(error.abs().reshape(-1))
                    expected = torch.cat(pieces).mean()
                    actual = self.criterion(module, length)(pred, target)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(torch.autograd.grad(actual, pred, retain_graph=True)[0],
                                               torch.autograd.grad(expected, pred, retain_graph=True)[0])

    def test_unconnected_variable_and_common_offset_do_not_enter_relation_loss(self):
        pred = torch.randn(1, 4, 4, requires_grad=True)
        target = torch.zeros_like(pred)
        for model, module in self.modules.items():
            with self.subTest(model=model):
                criterion = self.criterion(module)
                before = criterion(pred, target)
                changed = pred.detach().clone()
                changed[:, :, 3] += 100
                torch.testing.assert_close(criterion(changed, target), before)
                gradient = torch.autograd.grad(before, pred, retain_graph=True)[0]
                torch.testing.assert_close(gradient[:, :, 3], torch.zeros_like(gradient[:, :, 3]))
                self.assertEqual(criterion(target + 7, target).item(), 0.)

    def test_graph_is_permuted_to_the_actual_model_column_order(self):
        pred, target = torch.randn(2, 4, 4), torch.randn(2, 4, 4)
        permutation = [2, 0, 3, 1]
        for model, module in self.modules.items():
            with self.subTest(model=model):
                expected = self.criterion(module)(pred, target)
                actual = self.criterion(module, columns=[self.columns[i] for i in permutation])(
                    pred[:, :, permutation], target[:, :, permutation])
                torch.testing.assert_close(actual, expected)

    def test_empty_asymmetric_or_self_loop_graph_is_rejected(self):
        graphs = [np.zeros_like(self.graph), self.graph + np.eye(4, dtype=np.uint8), self.graph.copy()]
        graphs[-1][0, 2] = 0
        for graph in graphs:
            self.save_graph(graph)
            for model, module in self.modules.items():
                with self.subTest(model=model, graph=graph.tolist()):
                    with self.assertRaises(ValueError):
                        self.criterion(module)

    def test_direct_model_loss_also_enforces_normalized_nonnegative_weights(self):
        for model, module in self.modules.items():
            for weights in ((1., .1), (0., 0.), (-.1, 1.1), (float("nan"), .6)):
                with self.subTest(model=model, weights=weights):
                    with self.assertRaisesRegex(ValueError, "sum to one"):
                        self.criterion(module, weights=weights)
            self.criterion(module, weights=(0., 1.))
            self.criterion(module, weights=(1., 0.))


if __name__ == "__main__":
    unittest.main()
