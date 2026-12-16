from dataclasses import asdict
import unittest

import torch

from Imputation.engine import TrainConfig, load_checkpoint, test_checkpoint, train
from Imputation.models import (PatchTSTConfig, TimesNetConfig, bind_data_dimensions,
                               build_model, checkpoint_model_config, model_name)
from Imputation.models.timesnet import TimesBlock
from Imputation.run import build_parser
from Imputation.tests import test_pipeline as pipeline_tests


class AdditionalModelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def configs(self):
        return [
            TimesNetConfig(seq_len=8, channels=3, time_feature_dim=0, d_model=8, d_ff=16,
                           e_layers=1, top_k=2, num_kernels=2, dropout=0),
            PatchTSTConfig(seq_len=8, channels=3, d_model=8, d_ff=16, n_heads=2,
                           e_layers=1, patch_len=4, stride=2, dropout=0),
        ]

    def test_shapes_gradients_and_hidden_value_isolation(self):
        for config in self.configs():
            with self.subTest(model=model_name(config)):
                torch.manual_seed(17)
                model = build_model(config).eval()
                values = torch.randn(2, 8, 3)
                observed = torch.ones_like(values, dtype=torch.bool)
                observed[:, 1:4, :2] = False
                observed[:, :, 2] = False
                altered = values.clone()
                altered[~observed] = float("nan")
                output = model(values, observed)
                changed = model(altered, observed)
                self.assertEqual(output.shape, values.shape)
                self.assertTrue(torch.isfinite(output).all())
                torch.testing.assert_close(output, changed, rtol=0, atol=0)
                output[~observed].square().mean().backward()
                gradients = [p.grad for p in model.parameters() if p.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))

    def test_timesnet_zero_spectrum_and_calendar_features(self):
        config = self.configs()[0]
        block = TimesBlock(config)
        output = block(torch.zeros(2, 8, 8))
        self.assertTrue(torch.isfinite(output).all())
        config = TimesNetConfig(**dict(asdict(config), time_feature_dim=4))
        model = build_model(config)
        values, observed = torch.randn(2, 8, 3), torch.ones(2, 8, 3, dtype=torch.bool)
        output = model(values, observed, torch.randn(2, 8, 4))
        self.assertEqual(output.shape, values.shape)
        with self.assertRaisesRegex(ValueError, "calendar-feature"):
            model(values, observed, torch.randn(2, 8, 5))

    def test_registry_binding_parser_and_validation(self):
        for config in self.configs():
            name = model_name(config)
            self.assertEqual(build_parser().parse_args(["train", "--model", name]).model, name)
            restored = checkpoint_model_config({"model_name": name, "model_config": asdict(config)})
            self.assertEqual(restored, config)
            with self.assertRaisesRegex(ValueError, "differs from the dataset"):
                bind_data_dimensions(config, 5, 0)
        for factory in [lambda: TimesNetConfig(seq_len=8, top_k=5),
                        lambda: PatchTSTConfig(patch_len=200)]:
            with self.assertRaises(ValueError):
                factory()

    def test_training_and_checkpoint_reload_for_all_models(self):
        for index, config in enumerate(self.configs()):
            with self.subTest(model=model_name(config)):
                fixture = pipeline_tests.PipelineTests(methodName="test_chronological_partitions_and_train_only_scaling")
                fixture.setUp()
                try:
                    unbound = asdict(config)
                    unbound["channels"] = None
                    if "time_feature_dim" in unbound:
                        unbound["time_feature_dim"] = None
                    result = train(fixture.config(), type(config)(**unbound),
                                   TrainConfig(epochs=1, patience=1, batch_size=8, device="cpu",
                                               loss="fredf" if index % 2 == 0 else "mse"),
                                   fixture.root / "runs", model_name(config).lower())
                    saved = load_checkpoint(result["checkpoint"])
                    self.assertEqual(saved["model_name"], model_name(config))
                    self.assertEqual(saved["model_config"]["channels"], 3)
                    if "time_feature_dim" in unbound:
                        self.assertEqual(saved["model_config"]["time_feature_dim"], len(saved["data_metadata"]["time_features"]))
                    # TimesNet selects shared periods from the batch-average spectrum.
                    # Its default reload must therefore preserve the saved batch size.
                    kwargs = {} if isinstance(config, TimesNetConfig) else {"batch_size": 3}
                    reloaded = test_checkpoint(result["checkpoint"], device="cpu", **kwargs)
                    self.assertEqual(reloaded["model"], model_name(config))
                    self.assertEqual(reloaded["test"]["evaluated_entries"], result["test"]["evaluated_entries"])
                    self.assertAlmostEqual(reloaded["test"]["mse"], result["test"]["mse"], places=5)
                finally:
                    fixture.tearDown()


if __name__ == "__main__":
    unittest.main()
