from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from Imputation.engine import TrainConfig, load_checkpoint, test_checkpoint, train
from Imputation.losses import ImputationLoss
from Imputation.models import (BRITSConfig, GRINConfig, build_model,
                               checkpoint_model_config, model_name)
from Imputation.models.brits import observation_deltas
from Imputation.models.grin import training_correlation_graph
from Imputation.run import build_parser
from Imputation.tests import test_pipeline as fixtures


class ImputationModelLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def configs(self):
        return [BRITSConfig(seq_len=8, channels=3, hidden_size=4),
                GRINConfig(seq_len=8, channels=3, hidden_size=4, d_ff=8, embedding_size=2)]

    def batch(self):
        torch.manual_seed(151)
        target = torch.randn(2, 8, 3)
        observed = torch.rand_like(target) > 0.4
        hidden = ~observed
        observed[:, 3:5, 2] = False
        hidden[:, 3:5, 2] = False  # natural missing, not a label
        target[:, 3:5, 2] = float("nan")
        return {"target": target, "observed_mask": observed, "target_mask": hidden,
                "inputs": torch.where(observed, target, torch.zeros_like(target)),
                "time_features": torch.zeros(2, 8, 0)}

    def test_all_models_all_losses_and_no_hidden_input_leakage(self):
        for config in self.configs():
            for loss_name in ("mse", "fredf", "dbloss", "coloss", "fredf_coloss"):
                with self.subTest(model=model_name(config), loss=loss_name):
                    model = build_model(config).eval()
                    batch = self.batch()
                    before = model(batch["inputs"], batch["observed_mask"])
                    changed = batch["inputs"].clone()
                    changed[~batch["observed_mask"]] = float("nan")
                    after = model(changed, batch["observed_mask"])
                    torch.testing.assert_close(before, after, rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(before).all())
                    criterion = ImputationLoss(loss_name, loss_patch_len=4, num_pairs="max")
                    prediction, loss, components = model.training_step(batch, criterion)
                    self.assertTrue(torch.isfinite(loss))
                    torch.testing.assert_close(prediction, before, rtol=0, atol=0)
                    self.assertGreater(float(components["temporal_mse"]), 0)
                    loss.backward()
                    gradients = [p.grad for p in model.parameters() if p.requires_grad]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                    self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)

    def test_loss_masks_ignore_unknown_values_and_preserve_grid(self):
        for name in ("mse", "fredf", "dbloss", "coloss", "fredf_coloss"):
            with self.subTest(loss=name):
                criterion = ImputationLoss(name, loss_patch_len=3, num_pairs="max")
                target = torch.randn(2, 8, 3)
                prediction = torch.randn_like(target, requires_grad=True)
                mask = torch.rand_like(target) > 0.45
                expected = criterion(prediction, target, mask)[0]
                corrupted_target = target.clone()
                corrupted_target[~mask] = float("nan")
                corrupted_prediction = prediction.detach().clone()
                corrupted_prediction[~mask] = 1e12
                actual = criterion(corrupted_prediction, corrupted_target, mask)[0]
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                expected.backward()
                self.assertTrue(torch.isfinite(prediction.grad).all())
                self.assertTrue((prediction.grad[~mask] == 0).all())

    def test_dbloss_full_mask_matches_upstream_weight_formula(self):
        # Independent reference: original vectorized exponential weights, not the
        # normalized recurrence used by the imputation implementation.
        torch.manual_seed(4)
        prediction = torch.randn(2, 12, 3)
        target = torch.randn_like(prediction)
        alpha, beta = 0.2, 0.35
        powers = torch.arange(11, -1, -1, dtype=torch.float64)
        weights = (1 - alpha) ** powers
        divisor = weights.reshape(1, 12, 1).clone()
        weights[1:] *= alpha

        def decompose(values):
            trend = (torch.cumsum(values.double() * weights.reshape(1, 12, 1), dim=1) / divisor).float()
            return values - trend, trend

        ps, pt = decompose(prediction)
        ys, yt = decompose(target)
        season, trend = (ps - ys).square().mean(), (pt - yt).abs().mean()
        expected = beta * season + (1 - beta) * trend * (season / (trend + 1e-8)).detach()
        actual = ImputationLoss("dbloss", db_alpha=alpha, db_beta=beta)(
            prediction, target, torch.ones_like(target, dtype=torch.bool))[0]
        torch.testing.assert_close(actual, expected)

    def test_coloss_known_patch_pairs_padding_and_empty_pairs(self):
        # Residual nodes: p0v0=[1,3], p0v1=[2,5], p1v0=[7,13], p1v1=[11,17].
        prediction = torch.tensor([[[1., 2.], [3., 5.], [7., 11.], [13., 17.]]])
        target = torch.zeros_like(prediction)
        criterion = ImputationLoss("coloss", cv_alpha=0, cv_beta=1, loss_patch_len=2, num_pairs="max")
        actual = criterion(prediction, target, torch.ones_like(target, dtype=torch.bool))[0]
        differences = torch.tensor([1., 2., 10., 14., 5., 8., 4., 4.])
        torch.testing.assert_close(actual, differences.mean())
        # Missing the second endpoint excludes that pair instead of using zero.
        mask = torch.zeros_like(target, dtype=torch.bool)
        mask[:, :, 0] = True
        prediction.requires_grad_()
        empty = criterion(prediction, target, mask)[0]
        self.assertEqual(empty.item(), 0)
        empty.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        padded = ImputationLoss("coloss", loss_patch_len=3, num_pairs="max")
        self.assertTrue(torch.isfinite(padded(prediction, target, mask)[0]))

    def test_brits_directional_deltas_and_feature_diagonal(self):
        observed = torch.tensor([[[True], [False], [False], [True], [False]]])
        self.assertEqual(observation_deltas(observed).flatten().tolist(), [1, 2, 3, 1, 2])
        self.assertEqual(observation_deltas(observed.flip(1)).flip(1).flatten().tolist(), [1, 3, 2, 1, 1])
        model = build_model(self.configs()[0])
        feature = model.rits_f.feat_reg
        values = torch.randn(2, 3, requires_grad=True)
        for channel in range(3):
            gradient = torch.autograd.grad(feature(values)[:, channel].sum(), values, retain_graph=True)[0]
            self.assertEqual(gradient[:, channel].abs().sum().item(), 0)

    def test_training_graph_uses_only_jointly_observed_train_values(self):
        values = np.array([[1, 2, 7], [2, 4, 2], [3, 6, 8], [4, 8, 1], [5, 10, 5]], dtype=np.float32)
        available = np.ones_like(values, dtype=bool)
        available[1:3, 2] = False
        dataset = SimpleNamespace(split="train", values=values, available=available)
        graph = training_correlation_graph(dataset, threshold=0, top_k=0, min_overlap=3)
        self.assertAlmostEqual(float(graph[0, 1]), 1, places=6)
        expected = abs(np.corrcoef(values[[0, 3, 4], 0], values[[0, 3, 4], 2])[0, 1])
        self.assertAlmostEqual(float(graph[0, 2]), expected, places=6)
        altered = values.copy()
        altered[~available] = 1e9
        dataset.values = altered
        np.testing.assert_array_equal(graph, training_correlation_graph(dataset, threshold=0, top_k=0, min_overlap=3))
        dataset.split = "val"
        with self.assertRaisesRegex(ValueError, "training partition"):
            training_correlation_graph(dataset)

    def test_native_reconstruction_and_consistency_are_retained(self):
        batch = self.batch()
        criterion = ImputationLoss("mse")
        for config in self.configs():
            with self.subTest(model=model_name(config)):
                model = build_model(config).eval()
                prediction, total, components = model.training_step(batch, criterion)
                expected = criterion(prediction, batch["target"], batch["target_mask"])[0]
                if isinstance(config, BRITSConfig):
                    expected = expected + config.reconstruction_weight * components["reconstruction_loss"]
                    expected = expected + config.consistency_weight * components["consistency_loss"]
                else:
                    expected = expected + config.auxiliary_weight * components["auxiliary_loss"]
                torch.testing.assert_close(total, expected)

    def test_registry_cli_and_configuration_validation(self):
        for config in self.configs():
            name = model_name(config)
            self.assertEqual(checkpoint_model_config({"model_name": name, "model_config": asdict(config)}), config)
            args = build_parser().parse_args(["train", "--model", name, "--loss", "coloss", "--loss-patch-len", "12"])
            self.assertEqual(args.loss_patch_len, 12)
        for kwargs in ({"db_alpha": 0}, {"db_beta": 2}, {"cv_beta": -1}, {"cv_alpha": 0, "cv_beta": 0},
                       {"loss_patch_len": 0}, {"num_pairs": "zero"}):
            with self.assertRaises(ValueError):
                ImputationLoss(**kwargs)
        with self.assertRaises(ValueError):
            BRITSConfig(consistency_weight=float("nan"))
        with self.assertRaises(ValueError):
            GRINConfig(global_attention=True, hidden_size=3)

    def test_training_checkpoint_reload_for_every_model_loss_combination(self):
        for config in self.configs():
            for loss_name in ("mse", "fredf", "dbloss", "coloss", "fredf_coloss"):
                with self.subTest(model=model_name(config), loss=loss_name):
                    fixture = fixtures.PipelineTests(methodName="test_chronological_partitions_and_train_only_scaling")
                    fixture.setUp()
                    try:
                        kwargs = dict(asdict(config), channels=None)
                        result = train(fixture.config(), type(config)(**kwargs),
                                       TrainConfig(epochs=1, patience=1, batch_size=16, device="cpu", loss=loss_name,
                                                   loss_patch_len=4, num_pairs="max"),
                                       fixture.root / "runs", "roundtrip")
                        saved = load_checkpoint(result["checkpoint"])
                        self.assertEqual(saved["model_name"], model_name(config))
                        self.assertEqual(saved["train_config"]["loss"], loss_name)
                        if isinstance(config, GRINConfig):
                            self.assertEqual(saved["model_metadata"]["graph"]["split"], "train")
                            self.assertIn("adjacency", saved["model_state"])
                        reloaded = test_checkpoint(result["checkpoint"], device="cpu", batch_size=3)
                        self.assertAlmostEqual(reloaded["test"]["mse"], result["test"]["mse"], places=5)
                        self.assertEqual(reloaded["test"]["evaluated_entries"], result["test"]["evaluated_entries"])
                    finally:
                        fixture.tearDown()

    def test_external_graph_does_not_need_original_file_at_checkpoint_reload(self):
        fixture = fixtures.PipelineTests(methodName="test_chronological_partitions_and_train_only_scaling")
        fixture.setUp()
        try:
            path = fixture.root / "adjacency.npz"
            adjacency = np.array([[0, 1, .2], [1, 0, .4], [.2, .4, 0]], dtype=np.float32)
            np.savez(path, adjacency=adjacency, columns=np.array(["a", "b", "c"]))
            config = GRINConfig(seq_len=8, hidden_size=4, d_ff=8, adjacency_path=str(path))
            result = train(fixture.config(), config, TrainConfig(epochs=1, batch_size=16, device="cpu"), fixture.root / "runs")
            saved = load_checkpoint(result["checkpoint"])
            np.testing.assert_array_equal(saved["model_state"]["adjacency"].numpy(), adjacency)
            path.unlink()
            actual = test_checkpoint(result["checkpoint"], device="cpu")
            self.assertEqual(actual["test"], result["test"])
            self.assertTrue((Path(result["run_dir"]) / "model_metadata.json").is_file())
        finally:
            fixture.tearDown()


if __name__ == "__main__":
    unittest.main()
