"""Observed-target percentage errors, padding invariance and batch aggregation."""

import unittest

import numpy as np
import torch

from IMTSF.data import Standardizer
from IMTSF.engine import evaluate


class FixedForecast(torch.nn.Module):
    def forward(self, values, times, mask, query_times):
        return values


def batch(prediction, target, observed):
    prediction = torch.tensor(prediction, dtype=torch.float64)
    target = torch.tensor(target, dtype=torch.float64)
    observed = torch.tensor(observed, dtype=torch.bool)
    return {"values": prediction, "times": torch.zeros(prediction.shape[:2]),
            "mask": torch.ones_like(prediction, dtype=torch.bool),
            "query_times": torch.zeros(target.shape[:2]),
            "target": target, "target_mask": observed}


class IrregularSymmetricMetricTests(unittest.TestCase):
    def test_observed_targets_and_original_units(self):
        item = batch([[[0., 1.], [2., float("nan")]]],
                     [[[0., 0.], [1., float("nan")]]],
                     [[[True, True], [True, False]]])
        scaler = Standardizer(np.array([10., -3.], np.float32),
                              np.array([2., 4.], np.float32), np.array([1, 1]))
        result = evaluate(FixedForecast(), [item], "cpu", scaler)
        self.assertEqual(result["observations"], 3)
        self.assertAlmostEqual(result["mse"], 2/3)
        self.assertAlmostEqual(result["mae"], 2/3)
        self.assertAlmostEqual(result["original_unit_mse"], 20/3)
        self.assertAlmostEqual(result["original_unit_mae"], 2.)
        self.assertAlmostEqual(result["smape"], (200 + 200/3)/3)
        self.assertAlmostEqual(result["msmape"], (200/1.1 + 200/3.1)/3)
        self.assertAlmostEqual(result["original_unit_smape"], (200 + 400/26)/3)
        self.assertAlmostEqual(result["original_unit_msmape"], (800/4.1 + 400/26.1)/3)

    def test_global_observation_weighting_is_batch_invariant(self):
        scaler = Standardizer(np.zeros(1, np.float32), np.ones(1, np.float32), np.ones(1, int))
        first = batch([[[0.], [999.]]], [[[0.], [float("nan")]]], [[[True], [False]]])
        second = batch([[[2.], [0.], [3.]]], [[[1.], [2.], [1.]]], [[[True], [True], [True]]])
        combined = batch([[[0.], [2.], [0.], [3.]]],
                         [[[0.], [1.], [2.], [1.]]], [[[True], [True], [True], [True]]])
        split = evaluate(FixedForecast(), [first, second], "cpu", scaler)
        full = evaluate(FixedForecast(), [combined], "cpu", scaler)
        self.assertEqual(split["observations"], 4)
        for key in full:
            self.assertAlmostEqual(split[key], full[key], places=12)

    def test_all_zero_targets_and_predictions(self):
        scaler = Standardizer(np.zeros(1, np.float32), np.ones(1, np.float32), np.ones(1, int))
        item = batch([[[0.]]], [[[0.]]], [[[True]]])
        result = evaluate(FixedForecast(), [item], "cpu", scaler)
        for key in ("smape", "msmape", "original_unit_smape", "original_unit_msmape"):
            self.assertEqual(result[key], 0.)


if __name__ == "__main__":
    unittest.main()
