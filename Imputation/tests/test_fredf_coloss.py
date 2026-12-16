from dataclasses import asdict
import contextlib
import csv
import io
import unittest
from unittest import mock

import torch

from Imputation.engine import TrainConfig, load_checkpoint, test_checkpoint, train
from Imputation.losses import ImputationLoss, masked_mse
from Imputation.models import DLinearConfig, ModelConfig, PatchTSTConfig, TimesNetConfig, model_name
from Imputation import run
from Imputation.tests import test_pipeline as fixtures


class FreDFCoLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_mask_matches_three_term_reference(self):
        prediction = torch.tensor([[[1., 2.], [3., 5.], [7., 11.], [13., 17.]]], requires_grad=True)
        target = torch.zeros_like(prediction)
        mask = torch.ones_like(target, dtype=torch.bool)
        temporal = ((prediction - target) ** 2).mean()
        frequency = (torch.fft.rfft(prediction, dim=1) - torch.fft.rfft(target, dim=1)).abs().mean()
        # Four eligible cross-variable patch pairs, two entries per pair.
        patch = prediction.new_tensor([1., 2., 10., 14., 5., 8., 4., 4.]).mean()
        expected = .2 * temporal + .8 * frequency + .1 * patch
        loss, components = ImputationLoss("fredf_coloss", frequency_weight=.8, cv_aux_weight=.1,
                                          loss_patch_len=2, num_pairs="max")(prediction, target, mask)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(components["patch_difference_mae"], patch)
        torch.testing.assert_close(components["frequency_mae"], frequency)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_zero_aux_weight_recovers_fredf_without_pair_sampling(self):
        prediction = torch.randn(2, 8, 3, requires_grad=True)
        target = torch.randn_like(prediction)
        mask = torch.rand_like(target) > .3
        for frequency_weight in (0., .8, 1.):
            with self.subTest(frequency_weight=frequency_weight):
                expected = ImputationLoss("fredf", frequency_weight=frequency_weight)(prediction, target, mask)[0]
                before = torch.get_rng_state().clone()
                with mock.patch("Imputation.losses.patch_difference_loss", side_effect=AssertionError("unexpected sampling")):
                    actual = ImputationLoss("fredf_coloss", frequency_weight=frequency_weight,
                                            cv_aux_weight=0)(prediction, target, mask)[0]
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                torch.testing.assert_close(torch.autograd.grad(actual, prediction)[0],
                                           torch.autograd.grad(expected, prediction)[0], rtol=0, atol=0)
        pure_mse = ImputationLoss("fredf_coloss", frequency_weight=0, cv_aux_weight=0)(prediction, target, mask)[0]
        torch.testing.assert_close(pure_mse, masked_mse(prediction, target, mask), rtol=0, atol=0)

    def test_aux_weight_validation_and_old_train_config_compatibility(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TrainConfig(loss="fredf_coloss", cv_aux_weight=value)
        old = asdict(TrainConfig(loss="fredf"))
        old.pop("cv_aux_weight")
        self.assertEqual(TrainConfig(**old).cv_aux_weight, .1)

    def test_cli_passes_hybrid_weights_to_training(self):
        with mock.patch("Imputation.run.train", return_value={}) as training, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.main(["train", "--model", "DLinear", "--dataset", "ItalyAir",
                                       "--loss", "fredf_coloss", "--frequency-weight", ".6",
                                       "--cv-aux-weight", ".4", "--loss-patch-len", "12"]), 0)
        config = training.call_args.args[2]
        self.assertEqual((config.loss, config.frequency_weight, config.cv_aux_weight, config.loss_patch_len),
                         ("fredf_coloss", .6, .4, 12))

    def test_train_and_reload_for_models_without_native_auxiliary_branches(self):
        configs = [DLinearConfig(seq_len=8, moving_avg=3),
                   ModelConfig(seq_len=8, d_model=8, d_ff=16, n_heads=2, e_layers=1, dropout=0),
                   TimesNetConfig(seq_len=8, d_model=8, d_ff=16, e_layers=1, top_k=2, num_kernels=2, dropout=0),
                   PatchTSTConfig(seq_len=8, d_model=8, d_ff=16, n_heads=2, e_layers=1, patch_len=4, stride=2, dropout=0)]
        for model in configs:
            with self.subTest(model=model_name(model)):
                fixture = fixtures.PipelineTests(methodName="test_chronological_partitions_and_train_only_scaling")
                fixture.setUp()
                try:
                    result = train(fixture.config(), model,
                                   TrainConfig(epochs=2, patience=1, batch_size=16, device="cpu", loss="fredf_coloss",
                                               frequency_weight=.8, cv_aux_weight=.1, loss_patch_len=3, num_pairs="max"),
                                   fixture.root / "runs", "hybrid")
                    checkpoint = load_checkpoint(result["checkpoint"])
                    self.assertEqual(checkpoint["train_config"]["loss"], "fredf_coloss")
                    self.assertEqual(checkpoint["train_config"]["cv_aux_weight"], .1)
                    with (fixture.root / "runs/hybrid/history.csv").open() as stream:
                        history = list(csv.DictReader(stream))
                    best = min(history, key=lambda row: float(row["val_mse"]))
                    self.assertEqual(result["best_epoch"], int(best["epoch"]))
                    self.assertAlmostEqual(result["validation"]["mse"], float(best["val_mse"]), places=10)
                    self.assertGreater(float(history[0]["patch_difference_mae"]), 0)
                    # TimesNet selects periods over the batch, so preserve its
                    # evaluation grouping when checking checkpoint round trips.
                    batch_size = 16 if isinstance(model, TimesNetConfig) else 3
                    reloaded = test_checkpoint(result["checkpoint"], device="cpu", batch_size=batch_size)
                    self.assertAlmostEqual(reloaded["test"]["mse"], result["test"]["mse"], places=5)
                finally:
                    fixture.tearDown()


if __name__ == "__main__":
    unittest.main()
