import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from IMTSF.data import ForecastDataset, WindowConfig, collate, group_split
from IMTSF.engine import train, test as replay
from IMTSF.losses import ForecastLoss, LossConfig, frequency_bins, frequency_horizon, irregular_spectrum, training_time_unit
from IMTSF.tests.test_apn_alignment import fixture as apn_fixture
from IMTSF.tests.test_pipeline import configs, fixture


def fredf(channels, horizon, unit):
    return ForecastLoss(LossConfig("fredf", time_unit=unit, freq_horizon=horizon), channels=channels)


def regular_times(batch, points, gap):
    return (torch.arange(points, dtype=torch.float32) * gap).expand(batch, -1)


class FreDFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_invalid_options(self):
        for options in [dict(freq_horizon=0.), dict(freq_horizon=float("nan")), dict(freq_horizon=-1.)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                LossConfig("fredf", **options)
        with self.assertRaisesRegex(ValueError, "channel count"):
            ForecastLoss(LossConfig("fredf", time_unit=1., freq_horizon=4.))
        with self.assertRaisesRegex(ValueError, "horizon"):
            ForecastLoss(LossConfig("fredf", time_unit=1.), channels=2)
        with self.assertRaisesRegex(ValueError, "at least one"):
            frequency_bins(.2, 1.)

    def test_spectrum_equals_rfft_on_complete_regular_grid(self):
        torch.manual_seed(2026)
        for points in (7, 8):
            with self.subTest(points=points):
                gap = .5
                residual = torch.randn(2, points, 3)
                spectrum = irregular_spectrum(residual, regular_times(2, points, gap), points * gap,
                                              frequency_bins(points * gap, gap))
                torch.testing.assert_close(spectrum, torch.fft.rfft(residual, dim=1), rtol=1e-4, atol=1e-5)

    def test_complete_regular_grid_reduces_to_original_fredf_terms(self):
        torch.manual_seed(2026)
        points, gap = 8, .25
        pred = torch.randn(2, points, 3, requires_grad=True)
        target = torch.randn_like(pred)
        mask = torch.ones_like(pred, dtype=torch.bool)
        criterion = fredf(3, points * gap, gap)
        loss, components = criterion(pred, target, mask, regular_times(2, points, gap))
        original_temporal = (pred - target).square().mean()
        original_frequency = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(target, dim=1)).abs().mean()
        torch.testing.assert_close(components["channel_temporal_mse"], original_temporal.detach())
        torch.testing.assert_close(components["frequency_mae"], original_frequency.detach(), rtol=1e-4, atol=1e-5)
        # Zero-initialized uncertainties weight both terms equally.
        torch.testing.assert_close(loss, original_temporal + original_frequency, rtol=1e-4, atol=1e-5)

    def test_adaptive_objective_and_gradients_match_per_channel_reference(self):
        torch.manual_seed(2026)
        points, gap = 6, 1.
        pred = torch.randn(2, points, 3, requires_grad=True)
        target = torch.randn_like(pred)
        mask = torch.ones_like(pred, dtype=torch.bool)
        criterion = fredf(3, points * gap, gap)
        with torch.no_grad():
            criterion.log_var_temporal.copy_(torch.tensor([-.3, .2, .5]))
            criterion.log_var_frequency.copy_(torch.tensor([.4, -.1, .0]))
        actual, _ = criterion(pred, target, mask, regular_times(2, points, gap))
        temporal = (pred - target).square().mean((0, 1))
        frequency = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(target, dim=1)).abs().mean((0, 1))
        a, b = criterion.log_var_temporal, criterion.log_var_frequency
        expected = (torch.exp(-a) * temporal + a + torch.exp(-b) * frequency + b).mean()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        variables = (pred, *criterion.parameters())
        for x, y in zip(torch.autograd.grad(actual, variables, retain_graph=True), torch.autograd.grad(expected, variables)):
            torch.testing.assert_close(x, y, rtol=1e-3, atol=1e-5)

    def test_padding_unknown_labels_and_inserted_missing_rows_never_contribute(self):
        torch.manual_seed(2026)
        p = torch.randn(1, 4, 2)
        y = torch.randn_like(p)
        mask = torch.ones_like(p, dtype=torch.bool); mask[:, 1, 0] = False
        y[~mask] = float("nan")
        times = torch.tensor([[0., .7, 1.1, 2.6]])
        criterion = fredf(2, 4., 1.)
        value, _ = criterion(p, y, mask, times, torch.ones(1, 4, dtype=torch.bool))
        # Insert an all-missing row inside the forecast and NaN query padding after it.
        pp = torch.cat((p[:, :2], torch.full((1, 1, 2), float("nan")), p[:, 2:], torch.full((1, 2, 2), float("nan"))), 1)
        pp.requires_grad_()
        yy = torch.cat((y[:, :2], torch.full((1, 1, 2), float("nan")), y[:, 2:], torch.full((1, 2, 2), float("nan"))), 1)
        mm = torch.cat((mask[:, :2], torch.zeros(1, 1, 2, dtype=torch.bool), mask[:, 2:], torch.zeros(1, 2, 2, dtype=torch.bool)), 1)
        tt = torch.tensor([[0., .7, .9, 1.1, 2.6, 2.6, 2.6]])
        vv = torch.tensor([[1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
        changed, _ = criterion(pp, yy, mm, tt, vv)
        torch.testing.assert_close(changed, value)
        changed.backward()
        self.assertTrue(torch.isfinite(pp.grad).all())
        self.assertEqual(float(pp.grad[~mm].abs().sum()), 0.)

    def test_unobserved_channel_has_no_term_and_no_weight_gradient(self):
        pred = torch.randn(2, 5, 3, requires_grad=True)
        target = torch.randn_like(pred)
        mask = torch.ones_like(pred, dtype=torch.bool); mask[:, :, -1] = False
        target[~mask] = float("nan")
        criterion = fredf(3, 5., 1.)
        with torch.no_grad():
            criterion.log_var_temporal[-1] = .7; criterion.log_var_frequency[-1] = -.4
        loss, _ = criterion(pred, target, mask, torch.arange(5.).expand(2, -1))
        loss.backward()
        for parameter in criterion.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertEqual(float(parameter.grad[-1]), 0.)
        self.assertEqual(float(pred.grad[~mask].abs().sum()), 0.)

    def test_uses_physical_time_and_is_invariant_to_time_units(self):
        torch.manual_seed(2026)
        pred, target = torch.randn(1, 5, 2), torch.randn(1, 5, 2)
        mask = torch.ones_like(pred, dtype=torch.bool)
        times = torch.tensor([[0., .3, 1., 2.2, 4.1]])
        base, _ = fredf(2, 5., 1.)(pred, target, mask, times)
        scaled, _ = fredf(2, 5000., 1000.)(pred, target, mask, times * 1000)
        torch.testing.assert_close(scaled, base, rtol=1e-5, atol=1e-6)
        regular, _ = fredf(2, 5., 1.)(pred, target, mask, torch.arange(5.)[None])
        self.assertNotAlmostEqual(float(regular), float(base), places=4)

    def test_weight_clamp_and_summary(self):
        criterion = fredf(2, 6., 1.)
        with torch.no_grad():
            criterion.log_var_frequency.copy_(torch.tensor([-12., 12.]))
        summary = criterion.parameter_summary()
        self.assertEqual(summary["log_var_frequency"], [-10., 10.])
        self.assertEqual(summary["frequency_bins"], 3)
        self.assertEqual(summary["horizon_native_units"], 6.)
        self.assertEqual(summary["temporal_precision"], [1., 1.])

    def test_horizon_uses_configuration_or_training_windows_only(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture(Path(directory) / "data.npz")
            split = group_split(data, 2026)
            duration = ForecastDataset(data, split["train"], WindowConfig(6, 4, "duration"))
            self.assertEqual(frequency_horizon(duration, 1.)[0], 4.)
            count = ForecastDataset(data, split["train"], WindowConfig(6, 6, "count"))
            unit, _ = training_time_unit(count)
            before, meta = frequency_horizon(count, unit)
            self.assertEqual((unit, before), (1., 6.))
            self.assertEqual(meta["source"], "training_median_last_forecast_offset_plus_reference_gap")
            held = np.repeat(~np.isin(data.group_ids, split["train"]), np.diff(data.indptr))
            data.times[held] *= 100
            self.assertEqual(frequency_horizon(count, unit)[0], before)
            batch = collate([count[0]])
            torch.testing.assert_close(batch["loss_times"], torch.arange(6.)[None])

    def test_all_models_train_select_by_mse_and_restore_loss_state(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data.npz"
            fixture(data)
            for i, config in enumerate(configs()):
                with self.subTest(model=type(config).__name__):
                    path = Path(directory) / str(i)
                    result = train(data, config, WindowConfig(6, 6, "count"), path, epochs=1, patience=1, batch_size=2,
                                   max_batches=1, loss_config=LossConfig("fredf"))
                    again = replay(path / "best.pt", batch_size=2)
                    for key in ("mse", "mae", "smape", "msmape"):
                        self.assertAlmostEqual(result["test"][key], again[key], places=7)
                    checkpoint = torch.load(path / "best.pt", map_location="cpu")
                    metadata = checkpoint["metadata"]
                    history = json.loads((path / "history.json").read_text())
                    channels = len(metadata["columns"])
                    self.assertEqual(metadata["loss_config"]["name"], "fredf")
                    self.assertEqual(metadata["loss_config"]["freq_horizon"], 6.)
                    self.assertEqual(metadata["loss_adapter"], "irregular_forecast_adaptive_fredf_v1")
                    self.assertEqual(metadata["frequency_reference"]["bins"], 3)
                    self.assertEqual(metadata["selection_metric"], "validation observed-target MSE")
                    self.assertEqual(result["val_mse"], history[0]["val_mse"])
                    self.assertIn("frequency_mae", history[0]["loss_components"])
                    self.assertEqual(metadata["trainable_loss_parameters"], 2 * channels)
                    self.assertEqual(set(checkpoint["loss_state_dict"]), {"log_var_temporal", "log_var_frequency"})
                    restored = ForecastLoss(LossConfig(**metadata["loss_config"]), channels=channels)
                    restored.load_state_dict(checkpoint["loss_state_dict"], strict=True)
                    self.assertEqual(restored.parameter_summary(), result["loss_parameters"])
                    self.assertNotEqual(result["loss_parameters"]["log_var_frequency"],
                                        metadata["initial_loss_parameters"]["log_var_frequency"])
                    self.assertEqual(json.loads((path / "loss_parameters.json").read_text())["epoch"], result["best_epoch"])

    def test_apn_profile_uses_native_offsets_and_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            apn_fixture(path)
            output = Path(directory) / "run"
            result = train(path, configs()[1], WindowConfig(4, 3, "duration-count"), output, data_profile="apn",
                           epochs=1, patience=1, batch_size=2, max_batches=1, loss_config=LossConfig("fredf"))
            self.assertEqual(result["test"], replay(output / "best.pt", batch_size=2))
            metadata = json.loads((output / "config.json").read_text())
            self.assertEqual(metadata["loss_time_reference"]["source"], "training_future_median_positive_gap")
            self.assertEqual(metadata["frequency_reference"]["horizon"]["source"],
                             "training_median_last_forecast_offset_plus_reference_gap")


if __name__ == "__main__":
    unittest.main()
