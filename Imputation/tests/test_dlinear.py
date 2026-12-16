from pathlib import Path
import unittest

import torch

from Imputation.engine import TrainConfig, load_checkpoint, test_checkpoint, train
from Imputation.models import DLinearConfig, DLinearImputer, ModelConfig, build_model, checkpoint_model_config
from Imputation.run import build_parser
from Imputation.tests import test_pipeline as pipeline_tests


class DLinearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shared_and_individual_shapes_gradients_and_hidden_input_isolation(self):
        for individual in [False, True]:
            with self.subTest(individual=individual):
                torch.manual_seed(12)
                model = DLinearImputer(DLinearConfig(seq_len=8, moving_avg=3, individual=individual, channels=3))
                values = torch.randn(2, 8, 3)
                mask = torch.ones_like(values, dtype=torch.bool)
                mask[:, 2:4] = False
                altered = values.clone()
                altered[~mask] = 1e8
                output = model(values, mask)
                changed = model(altered, mask)
                self.assertEqual(output.shape, values.shape)
                torch.testing.assert_close(output, changed, rtol=0, atol=0)
                output.square().mean().backward()
                self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()))

    def test_invalid_kernel_and_missing_individual_channels(self):
        for kernel in [0, -1, 2, 24]:
            with self.assertRaisesRegex(ValueError, "positive odd"):
                DLinearConfig(moving_avg=kernel)
        with self.assertRaisesRegex(ValueError, "requires the number"):
            DLinearImputer(DLinearConfig(individual=True))

    def test_parser_and_legacy_checkpoint_model_selection(self):
        args = build_parser().parse_args(["train", "--model", "DLinear", "--individual", "--moving-avg", "7"])
        self.assertEqual(args.model, "DLinear")
        self.assertTrue(args.individual)
        self.assertEqual(args.moving_avg, 7)
        legacy = {"model_config": {"seq_len": 8}}
        self.assertIsInstance(checkpoint_model_config(legacy), ModelConfig)
        self.assertIsInstance(build_model(checkpoint_model_config(legacy)), torch.nn.Module)
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint model"):
            checkpoint_model_config({"model_name": "unknown", "model_config": {}})

    def test_individual_training_and_checkpoint_model_reload(self):
        fixture = pipeline_tests.PipelineTests(methodName="test_chronological_partitions_and_train_only_scaling")
        fixture.setUp()
        try:
            result = train(
                fixture.config(), DLinearConfig(seq_len=8, moving_avg=3, individual=True),
                TrainConfig(epochs=2, patience=1, batch_size=8, device="cpu"),
                fixture.root / "runs", "dlinear-roundtrip",
            )
            self.assertEqual(result["model"], "DLinear")
            saved = load_checkpoint(result["checkpoint"])
            self.assertEqual(saved["model_name"], "DLinear")
            self.assertEqual(saved["model_config"]["channels"], 3)
            self.assertIsInstance(build_model(checkpoint_model_config(saved)), DLinearImputer)
            reloaded = test_checkpoint(result["checkpoint"], device="cpu", batch_size=3)
            self.assertEqual(reloaded["model"], "DLinear")
            self.assertEqual(reloaded["test"]["evaluated_entries"], result["test"]["evaluated_entries"])
            self.assertAlmostEqual(reloaded["test"]["mse"], result["test"]["mse"], places=5)
            self.assertAlmostEqual(reloaded["test"]["mae"], result["test"]["mae"], places=5)
            legacy_path = Path(result["run_dir"]) / "legacy.pt"
            # Older iTransformer checkpoints must still deserialize through the original default.
            transformer = build_model(ModelConfig(seq_len=8, d_model=8, d_ff=16, n_heads=2, e_layers=1))
            legacy = dict(saved, model_config=vars(transformer.config), model_state=transformer.state_dict())
            legacy.pop("model_name")
            torch.save(legacy, legacy_path)
            old_result = test_checkpoint(legacy_path, device="cpu")
            self.assertEqual(old_result["model"], "iTransformer")
        finally:
            fixture.tearDown()


if __name__ == "__main__":
    unittest.main()
