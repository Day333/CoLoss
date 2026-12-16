"""Fixed CoLoss weights and a single full forecast patch per variable."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from IMTSF.data import WindowConfig
from IMTSF.engine import train, test as test_checkpoint
from IMTSF.losses import ForecastLoss, LossConfig, time_patch_difference
from IMTSF.run import patch_length
from IMTSF.tests.test_pipeline import configs, fixture


class FixedCoLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_patch_matches_same_time_variable_pairs(self):
        torch.manual_seed(2026)
        prediction = torch.randn(2, 7, 3, requires_grad=True)
        target = torch.randn_like(prediction)
        residual = prediction - target
        expected = torch.stack([(residual[:, :, i] - residual[:, :, j]).abs()
                                for i in range(3) for j in range(i + 1, 3)]).mean()
        actual = time_patch_difference(residual, torch.ones_like(prediction, dtype=torch.bool),
                                       torch.arange(7.).expand(2, -1), "full", "max", 1.)
        torch.testing.assert_close(actual, expected)
        actual_gradient, = torch.autograd.grad(actual, prediction, retain_graph=True)
        expected_gradient, = torch.autograd.grad(expected, prediction)
        torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_full_sparse_bins_average_observations_without_dense_gap_storage(self):
        residual = torch.tensor([[[1., 4., float("nan")], [3., 8., 2.],
                                  [5., float("nan"), 9.], [7., 3., 11.],
                                  [float("nan"), 5., 13.]]], dtype=torch.float64, requires_grad=True)
        mask = torch.isfinite(residual)
        times = torch.tensor([[0., .25, 2., 1e8, 1e8]], dtype=torch.float64)
        # The three occupied bins contain variable means (2,6,2), (5,-,9), (7,4,12).
        expected = torch.tensor((4 + 0 + 4 + 4 + 3 + 5 + 8) / 7, dtype=torch.float64)
        actual, count = time_patch_difference(residual, mask, times, "full", "4096", 1., return_count=True)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(int(count), 7)
        actual.backward()
        self.assertTrue(torch.isfinite(residual.grad).all())
        self.assertEqual(float(residual.grad[~mask].abs().sum()), 0.)

    def test_fixed_objective_and_gradients_have_no_learned_weight_terms(self):
        torch.manual_seed(2026)
        prediction = torch.randn(2, 6, 3, requires_grad=True)
        target = torch.randn_like(prediction)
        mask = torch.ones_like(prediction, dtype=torch.bool)
        times = torch.arange(6.).expand(2, -1)
        for length in [2, "full"]:
            with self.subTest(length=length):
                criterion = ForecastLoss(LossConfig("coloss", cv_alpha=.8, cv_beta=.2,
                    cv_weight_mode="fixed", loss_patch_len=length, num_pairs="max", time_unit=1.))
                actual, _ = criterion(prediction, target, mask, times)
                expected = .8 * (prediction - target).square().mean() + .2 * time_patch_difference(
                    prediction - target, mask, times, length, "max", 1.)
                torch.testing.assert_close(actual, expected)
                ag, = torch.autograd.grad(actual, prediction, retain_graph=True)
                eg, = torch.autograd.grad(expected, prediction, retain_graph=True)
                torch.testing.assert_close(ag, eg)
                self.assertEqual(list(criterion.parameters()), [])
                self.assertEqual(criterion.state_dict(), {})
                self.assertEqual(criterion.parameter_summary(), {"mse_weight": .8, "patch_weight": .2})

    def test_full_patch_padding_and_unknown_targets_do_not_contribute(self):
        prediction = torch.tensor([[[1., 3.], [2., 4.], [float("nan"), float("nan")]]], requires_grad=True)
        target = torch.tensor([[[0., 1.], [0., float("nan")], [float("nan"), float("nan")]]])
        mask = torch.isfinite(target)
        times = torch.tensor([[0., 1., 1.]])
        criterion = ForecastLoss(LossConfig("coloss", cv_weight_mode="fixed", loss_patch_len="full", time_unit=1.))
        actual, _ = criterion(prediction, target, mask, times)
        expected = .4 * torch.tensor(3.) + .6 * torch.tensor(1.)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(float(prediction.grad[~mask].abs().sum()), 0.)

    def test_full_patch_does_not_compare_different_times_without_joint_labels(self):
        prediction = torch.tensor([[[2., float("nan")], [float("nan"), 7.]]], requires_grad=True)
        target = torch.zeros_like(prediction)
        mask = torch.isfinite(prediction)
        criterion = ForecastLoss(LossConfig("coloss", cv_weight_mode="fixed", loss_patch_len="full", time_unit=1.))
        loss, components = criterion(prediction, target, mask, torch.tensor([[0., 1.]]))
        self.assertEqual(float(components["patch_difference_mae"]), 0.)
        torch.testing.assert_close(loss, .4 * torch.tensor(26.5))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_configuration_and_cli_keep_adaptive_compatibility(self):
        self.assertEqual(patch_length("full"), "full")
        self.assertEqual(patch_length("12"), 12)
        self.assertEqual(LossConfig("coloss").cv_weight_mode, "adaptive")
        for weights in [(1., 0.), (0., 1.)]:
            LossConfig("coloss", cv_weight_mode="fixed", cv_alpha=weights[0], cv_beta=weights[1])
        for options in [dict(cv_weight_mode="other"), dict(loss_patch_len="none"),
                        dict(cv_weight_mode="fixed", cv_alpha=0., cv_beta=0.),
                        dict(cv_weight_mode="fixed", cv_beta=-1.)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                LossConfig("coloss", **options)

    def test_all_models_fixed_weights_select_and_restore_by_validation_mse(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data.npz"
            fixture(data)
            for index, config in enumerate(configs()):
                for length in [2, "full"]:
                    with self.subTest(model=type(config).__name__, length=length):
                        output = Path(directory) / (str(index) + str(length))
                        result = train(data, config, WindowConfig(6, 6, "count"), output,
                            epochs=1, patience=1, batch_size=2, max_batches=1,
                            loss_config=LossConfig("coloss", cv_weight_mode="fixed", cv_alpha=.6,
                                cv_beta=.4, loss_patch_len=length, num_pairs="max"))
                        replay = test_checkpoint(output / "best.pt", batch_size=2)
                        for key in ["mse", "mae", "smape", "msmape"]:
                            self.assertAlmostEqual(result["test"][key], replay[key], places=7)
                        saved = torch.load(output / "best.pt", map_location="cpu")
                        self.assertEqual(saved["loss_state_dict"], {})
                        self.assertEqual(saved["metadata"]["trainable_loss_parameters"], 0)
                        self.assertEqual(saved["metadata"]["loss_adapter"], "irregular_forecast_fixed_coloss_v1")
                        self.assertEqual(saved["metadata"]["selection_metric"], "validation observed-target MSE")
                        self.assertEqual(saved["metadata"]["loss_config"]["loss_patch_len"], length)
                        history = json.loads((output / "history.json").read_text())
                        self.assertEqual(result["val_mse"], min(row["val_mse"] for row in history))
                        self.assertEqual(result["loss_parameters"], {"mse_weight": .6, "patch_weight": .4})


if __name__ == "__main__":
    unittest.main()
