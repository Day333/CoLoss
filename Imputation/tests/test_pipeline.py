import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from Imputation.data import DataConfig, load_data, split_bounds
from Imputation.engine import MaskedMetrics, TrainConfig, load_checkpoint, make_loader, test_checkpoint, train
from Imputation.losses import ImputationLoss, masked_mse
from Imputation.models import ITransformerImputer, ModelConfig


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.csv = self.root / "series.csv"
        self.write_series()

    def tearDown(self):
        self.temporary.cleanup()

    def write_series(self, shifted=False, natural_missing=False):
        with self.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["date", "a", "b", "c"])
            for i in range(120):
                values = [np.sin(i / 5), np.cos(i / 7), np.sin(i / 11)]
                if shifted:
                    values[0] = i if i < 72 else 10000 + i
                if natural_missing and i == 75:
                    values[1] = ""
                writer.writerow([(datetime(2020, 1, 1) + timedelta(hours=i)).isoformat(), *values])

    def config(self):
        return DataConfig(str(self.root), "custom", "series.csv", seq_len=8, mask_rate=0.25,
                          mask_seed=23, split_mode="ratio", train_ratio=0.6, val_ratio=0.2)

    def test_chronological_partitions_and_train_only_scaling(self):
        self.write_series(shifted=True)
        bundle = load_data(self.config())
        self.assertEqual(bundle.metadata["bounds"], {"train": [0, 72], "val": [72, 96], "test": [96, 120]})
        self.assertAlmostEqual(bundle.scaler["mean"][0], np.arange(72).mean())
        self.assertEqual(bundle.datasets["val"][0]["start"], 72)
        self.assertEqual(bundle.datasets["train"][-1]["start"] + 8, 72)
        self.assertEqual(bundle.metadata["split_overlap_rows"], 0)
        self.assertGreater(bundle.datasets["val"].values[0, 0], 100)

    def test_ett_benchmark_boundaries_and_short_file_rejection(self):
        config = DataConfig(str(self.root), "ETTm1")
        self.assertEqual(split_bounds(config, 69680), {"train": (0, 34560), "val": (34560, 46080), "test": (46080, 57600)})
        with self.assertRaisesRegex(ValueError, "split-mode ratio"):
            split_bounds(config, 120)

    def test_fixed_evaluation_masks_and_changing_training_masks(self):
        bundle = load_data(self.config())
        validation = bundle.datasets["val"]
        first = validation[0]["target_mask"]
        validation.set_epoch(99)
        self.assertTrue(torch.equal(first, validation[0]["target_mask"]))
        training = bundle.datasets["train"]
        initial = training[0]["target_mask"]
        training.set_epoch(1)
        self.assertFalse(torch.equal(initial, training[0]["target_mask"]))
        for split in bundle.datasets.values():
            sample = split[0]
            self.assertFalse((sample["target_mask"] & sample["observed_mask"]).any())
            self.assertTrue((sample["inputs"][sample["target_mask"]] == 0).all())

    def test_evaluation_masks_do_not_depend_on_batch_size_or_workers(self):
        dataset = load_data(self.config()).datasets["test"]
        small = torch.cat([batch["target_mask"] for batch in make_loader(dataset, 2, 0)])
        parallel = torch.cat([batch["target_mask"] for batch in make_loader(dataset, 7, 2)])
        self.assertTrue(torch.equal(small, parallel))

    def test_natural_missing_values_are_not_supervision_targets(self):
        self.write_series(natural_missing=True)
        sample = load_data(self.config()).datasets["val"][0]
        self.assertFalse(sample["target_mask"][3, 1])
        self.assertFalse(sample["observed_mask"][3, 1])
        self.assertTrue(torch.isfinite(sample["inputs"]).all())

    def test_hidden_values_cannot_leak_through_model_normalization(self):
        torch.manual_seed(11)
        model = ITransformerImputer(ModelConfig(seq_len=8, d_model=8, d_ff=16, n_heads=2, e_layers=1, dropout=0))
        model.eval()
        values = torch.randn(2, 8, 3)
        observed = torch.ones_like(values, dtype=torch.bool)
        observed[:, :, 1] = False  # A completely missing channel must remain finite.
        observed[:, 2:4, 0] = False
        perturbed = values.clone()
        perturbed[~observed] = 1e8
        with torch.no_grad():
            original = model(values, observed)
            changed = model(perturbed, observed)
        self.assertEqual(original.shape, values.shape)
        self.assertTrue(torch.isfinite(original).all())
        torch.testing.assert_close(original, changed, rtol=0, atol=0)

    def test_metrics_and_fredf_gradients_only_use_hidden_targets(self):
        target = torch.zeros(2, 8, 3)
        mask = torch.zeros_like(target, dtype=torch.bool)
        mask[:, 2:4, 0] = True
        prediction = torch.full_like(target, 1e6)
        prediction[mask] = 2
        self.assertEqual(masked_mse(prediction, target, mask).item(), 4)
        metrics = MaskedMetrics()
        metrics.update(prediction, target, mask)
        self.assertEqual(metrics.compute(), {"mse": 4, "mae": 2, "evaluated_entries": 4})
        prediction.requires_grad_()
        loss, _ = ImputationLoss("fredf", 0.4)(prediction, target, mask)
        loss.backward()
        self.assertTrue((prediction.grad[~mask] == 0).all())
        self.assertGreater(prediction.grad[mask].abs().sum().item(), 0)
        # Count-weighted aggregation, including a smaller final batch.
        metrics = MaskedMetrics()
        metrics.update(torch.tensor([1.]), torch.tensor([0.]), torch.tensor([True]))
        metrics.update(torch.tensor([2., 2., 2.]), torch.zeros(3), torch.ones(3, dtype=torch.bool))
        self.assertEqual(metrics.compute()["mse"], 3.25)

    def test_training_checkpoint_reload_and_frozen_scaler(self):
        result = train(
            self.config(), ModelConfig(seq_len=8, d_model=8, d_ff=16, n_heads=2, e_layers=1, dropout=0),
            TrainConfig(epochs=2, patience=1, batch_size=8, device="cpu", loss="fredf", frequency_weight=0.4),
            self.root / "runs", "roundtrip",
        )
        saved = load_checkpoint(result["checkpoint"])
        self.assertEqual(saved["scaler"], json.loads((Path(result["run_dir"]) / "scaler.json").read_text()))
        self.assertEqual(saved["validation"], result["validation"])
        reloaded = test_checkpoint(result["checkpoint"], device="cpu", batch_size=3)
        self.assertEqual(reloaded["test"]["evaluated_entries"], result["test"]["evaluated_entries"])
        self.assertAlmostEqual(reloaded["test"]["mse"], result["test"]["mse"], places=5)
        self.assertAlmostEqual(reloaded["test"]["mae"], result["test"]["mae"], places=5)
        self.write_series(shifted=True)
        with self.assertRaisesRegex(ValueError, "CSV content differs"):
            test_checkpoint(result["checkpoint"], device="cpu")


if __name__ == "__main__":
    unittest.main()
