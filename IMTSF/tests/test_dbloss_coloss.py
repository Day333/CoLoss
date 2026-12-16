from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from IMTSF.apn import load_apn_datasets
from IMTSF.data import ForecastDataset, WindowConfig, collate, group_split
from IMTSF.engine import train, test as replay
from IMTSF.losses import ForecastLoss, LossConfig, training_time_unit
from IMTSF.models import GRUDConfig
from IMTSF.tests.test_apn_alignment import fixture as apn_fixture
from IMTSF.tests.test_pipeline import configs, fixture


def examples(channels=3):
    torch.manual_seed(2026)
    prediction = torch.randn(2, 5, channels, requires_grad=True)
    target = torch.randn_like(prediction)
    mask = torch.ones_like(prediction, dtype=torch.bool)
    mask[0, 1, 0] = False
    mask[1, -2:] = False
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    times = torch.tensor([[.1, .2, .3, .4, .5], [.1, .2, .3, .3, .3]])
    native = torch.tensor([[0., 2., 4., 6., 8.], [0., 2., 4., 4., 4.]])
    return prediction, target, mask, times, valid, native


class HybridLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_default_patch_and_invalid_options(self):
        self.assertEqual(LossConfig(name="dbloss_coloss").loss_patch_len, "full")
        self.assertEqual(LossConfig(name="coloss").loss_patch_len, 12)
        for value in (-1., float("nan"), float("inf")):
            with self.subTest(weight=value), self.assertRaises(ValueError):
                LossConfig(cv_aux_weight=value)
        for value in (0., -1., float("nan"), float("inf")):
            with self.subTest(unit=value), self.assertRaises(ValueError):
                LossConfig(cv_time_unit=value)
        with self.assertRaisesRegex(ValueError, "auxiliary time unit"):
            ForecastLoss(LossConfig(name="dbloss_coloss", time_unit=1.), channels=3)

    def test_full_patch_matches_independent_pair_objective_and_gradients(self):
        pred, target, mask, times, valid, native = examples()
        cfg = LossConfig(name="dbloss_coloss", time_unit=1., cv_time_unit=2.,
                         cv_aux_weight=.3, num_pairs="max")
        criterion = ForecastLoss(cfg, channels=3)
        actual, components = criterion(pred, target, mask, times, valid, cv_times=native)
        db, _ = criterion.db_loss(pred, target, mask, times, valid)
        # Independent full-patch reference: one joint comparison per observed
        # time and channel pair, averaged globally over valid comparisons.
        residual = pred - target
        pairs = [((residual[..., i] - residual[..., j]).abs(), mask[..., i] & mask[..., j])
                 for i in range(3) for j in range(i + 1, 3)]
        difference = sum(values[joint].sum() for values, joint in pairs) / sum(joint.sum() for _, joint in pairs)
        expected = db + .3 * difference
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(components["patch_difference_mae"], difference.detach())
        variables = (pred, *criterion.parameters())
        actual_grad = torch.autograd.grad(actual, variables, retain_graph=True)
        expected_grad = torch.autograd.grad(expected, variables)
        for a, b in zip(actual_grad, expected_grad):
            torch.testing.assert_close(a, b)
        self.assertEqual(sum(p.numel() for p in criterion.parameters()), 9)
        self.assertEqual(set(criterion.state_dict()),
                         {"db_loss.raw_tau", "db_loss.log_var_season", "db_loss.log_var_trend"})

    def test_zero_weight_exact_dbloss_and_rng(self):
        pred, target, mask, times, valid, _ = examples()
        cfg = LossConfig(name="dbloss_coloss", time_unit=1., cv_aux_weight=0.)
        criterion = ForecastLoss(cfg, channels=3)
        standalone = ForecastLoss(replace(cfg, name="dbloss"), channels=3)
        state = random.getstate()
        actual, _ = criterion(pred, target, mask, times, valid)
        self.assertEqual(random.getstate(), state)
        expected, _ = standalone(pred, target, mask, times, valid)
        self.assertTrue(torch.equal(actual, expected))
        ag = torch.autograd.grad(actual, (pred, *criterion.parameters()), retain_graph=True)
        eg = torch.autograd.grad(expected, (pred, *standalone.parameters()))
        for a, b in zip(ag, eg):
            self.assertTrue(torch.equal(a, b))

    def test_native_cv_clock_independent_of_db_clock(self):
        pred, target, mask, times, valid, native = examples()
        cfg = LossConfig(name="dbloss_coloss", time_unit=1., cv_time_unit=2.,
                         loss_patch_len=2, num_pairs="max")
        criterion = ForecastLoss(cfg, channels=3)
        original, components = criterion(pred, target, mask, times, valid, cv_times=native)
        rescaled = ForecastLoss(replace(cfg, time_unit=10., cv_time_unit=200.), channels=3)
        repeated, _ = rescaled(pred, target, mask, times * 10, valid, cv_times=native * 100)
        torch.testing.assert_close(original, repeated)
        wrong, wrong_components = criterion(pred, target, mask, times, valid, cv_times=times)
        self.assertFalse(torch.isclose(original, wrong))
        self.assertTrue(torch.equal(components["db_loss"], wrong_components["db_loss"]))

    def test_cv_timestamp_validation(self):
        pred, target, mask, times, valid, native = examples()
        criterion = ForecastLoss(LossConfig(name="dbloss_coloss", time_unit=1., cv_time_unit=2.), channels=3)
        for bad in (None, native[:, :2], native.flip(1), native - 10, native * float("nan"), native + float("inf")):
            with self.subTest(times=bad), self.assertRaises(ValueError):
                criterion(pred, target, mask, times, valid, cv_times=bad)

    def test_unknown_labels_and_padding_do_not_contribute(self):
        pred, target, mask, times, valid, native = examples()
        criterion = ForecastLoss(LossConfig(name="dbloss_coloss", time_unit=1., cv_time_unit=2.,
                                            num_pairs="max"), channels=3)
        expected, _ = criterion(pred, target, mask, times, valid, cv_times=native)
        unknown = target.clone(); unknown[~mask] = float("nan")
        padded = pred.detach().clone(); padded[~valid] = float("nan"); padded.requires_grad_()
        actual, _ = criterion(padded, unknown, mask, times, valid, cv_times=native)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(padded.grad).all())
        self.assertEqual(float(padded.grad[~valid].abs().sum()), 0.)

    def test_no_joint_pairs_and_single_channel_reduce_to_dbloss(self):
        for channels in (1, 3):
            pred, target, mask, times, valid, native = examples(channels)
            if channels == 3:
                mask[:] = False
                for step in range(3):
                    mask[:, step, step] = True
            criterion = ForecastLoss(LossConfig(name="dbloss_coloss", time_unit=1., cv_time_unit=2.,
                                                num_pairs="max"), channels=channels)
            actual, components = criterion(pred, target, mask, times, valid, cv_times=native)
            expected, _ = criterion.db_loss(pred, target, mask, times, valid)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(float(components["patch_comparisons"]), 0.)

    def test_all_models_checkpoint_optimizer_and_clock_routing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            data = apn_fixture(path)
            window = WindowConfig(4, 3, "duration-count")
            _, _, datasets = load_apn_datasets(data, window)
            unit, reference = training_time_unit(datasets["train"])
            real_forward = ForecastLoss.forward
            calls = []

            def checked_forward(criterion, pred, target, mask, times=None, query_valid=None, **kwargs):
                if criterion.config.name == "dbloss_coloss":
                    # USHCN's inclusive context boundary is observation - 0.5.
                    native = kwargs["cv_times"]
                    torch.testing.assert_close(times * 11, native + 3.5)
                    calls.append(1)
                return real_forward(criterion, pred, target, mask, times, query_valid, **kwargs)

            for index, config in enumerate(configs()):
                for patch_len in ("full", 2):
                    with self.subTest(model=type(config).__name__, patch=patch_len):
                        output = Path(directory) / (str(index) + str(patch_len))
                        with patch.object(ForecastLoss, "forward", checked_forward):
                            result = train(path, config, window, output, data_profile="apn",
                                           epochs=1, patience=1, batch_size=2, max_batches=1,
                                           loss_config=LossConfig(name="dbloss_coloss", loss_patch_len=patch_len,
                                                                  num_pairs="max"))
                        self.assertEqual(result["test"], replay(output / "best.pt", batch_size=2))
                        checkpoint = torch.load(output / "best.pt", map_location="cpu")
                        metadata = checkpoint["metadata"]
                        self.assertEqual(metadata["loss_config"]["time_unit"], 1.)
                        self.assertEqual(metadata["loss_config"]["cv_time_unit"], unit)
                        self.assertEqual(metadata["co_loss_time_reference"], reference)
                        self.assertEqual(metadata["selection_metric"], "validation observed-target MSE")
                        self.assertEqual(metadata["trainable_loss_parameters"], 9)
                        self.assertEqual(len(checkpoint["loss_state_dict"]), 3)
                        self.assertTrue(checkpoint["optimizer_state_dict"]["state"])
                        history = json.loads((output / "history.json").read_text())
                        self.assertIn("patch_difference_mae", history[0]["loss_components"])
                        saved = json.loads((output / "loss_parameters.json").read_text())
                        self.assertEqual(saved["cv_aux_weight"], .1)
                        self.assertEqual(saved["tau_reference_intervals"], result["loss_parameters"]["tau_reference_intervals"])
            self.assertEqual(len(calls), 8)

    def test_cv_unit_uses_training_timestamps_only(self):
        with tempfile.TemporaryDirectory() as directory:
            data = apn_fixture(Path(directory) / "data.npz")
            window = WindowConfig(4, 3, "duration-count")
            split, _, datasets = load_apn_datasets(data, window)
            expected = training_time_unit(datasets["train"])
            held = np.repeat(~np.isin(data.series_ids, split["train"]), np.diff(data.indptr))
            data.times[held] *= 1000
            self.assertEqual(training_time_unit(datasets["train"]), expected)

    def test_zero_weight_training_matches_db_checkpoint_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            fixture(path)
            checkpoints = []
            for name in ("dbloss", "dbloss_coloss"):
                output = Path(directory) / name
                train(path, GRUDConfig(hidden_dim=8), WindowConfig(6, 6, "count"), output,
                      epochs=2, patience=2, batch_size=2, max_batches=2,
                      loss_config=LossConfig(name=name, cv_aux_weight=0.))
                checkpoints.append(torch.load(output / "best.pt", map_location="cpu"))
            db, hybrid = checkpoints
            self.assertEqual(db["val_mse"], hybrid["val_mse"])
            for key, value in db["state_dict"].items():
                self.assertTrue(torch.equal(value, hybrid["state_dict"][key]))
            for key, value in db["loss_state_dict"].items():
                self.assertTrue(torch.equal(value, hybrid["loss_state_dict"]["db_loss." + key]))
            self.assertEqual(db["optimizer_state_dict"]["param_groups"], hybrid["optimizer_state_dict"]["param_groups"])
            for key, state in db["optimizer_state_dict"]["state"].items():
                for field, value in state.items():
                    self.assertTrue(torch.equal(value, hybrid["optimizer_state_dict"]["state"][key][field]))

    def test_project_profile_keeps_separate_reference_units(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            data = fixture(path)
            output = Path(directory) / "run"
            train(path, GRUDConfig(hidden_dim=8), WindowConfig(6, 6, "duration"), output,
                  epochs=1, patience=1, batch_size=2, max_batches=1,
                  loss_config=LossConfig(name="dbloss_coloss"))
            metadata = json.loads((output / "config.json").read_text())
            self.assertEqual(metadata["loss_config"]["time_unit"], 6.)
            expected, _ = training_time_unit(ForecastDataset(data, group_split(data)["train"], WindowConfig(6, 6, "duration")))
            self.assertEqual(metadata["loss_config"]["cv_time_unit"], expected)


if __name__ == "__main__":
    unittest.main()
