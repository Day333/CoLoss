"""Check CoLoss patch semantics and legacy compatibility without loading models."""
import argparse
import ast
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("CFPT", "DLinear", "PatchTST", "iTransformer", "TQNet", "TimeFilter", "TimeBridge")


class CoLossPatchConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = {}
        for model in MODELS:
            file = ROOT / model / "utils/coloss_config.py"
            spec = importlib.util.spec_from_file_location("cv_config_" + model, file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cls.modules[model] = module

    def resolve(self, module, horizon, flags=(), enabled=True):
        parser = argparse.ArgumentParser()
        module.add_coloss_patch_arguments(parser)
        args = parser.parse_args(flags)
        args.pred_len = horizon
        args.add_loss = "coloss" if enabled else "None"
        args.beta_add_loss = .1
        return module.resolve_coloss_patch_arguments(args)

    def test_one_patch_is_the_entire_horizon_and_unit_length_is_pointwise(self):
        for model, module in self.modules.items():
            for horizon in (12, 96, 192, 336, 720):
                with self.subTest(model=model, horizon=horizon):
                    whole = self.resolve(module, horizon, ["--cv_num_patches", "1"])
                    point = self.resolve(module, horizon, ["--cv_patch_len", "1"])
                    self.assertEqual((whole.cv_num_patches, whole.cv_patch_len), (1, horizon))
                    self.assertEqual((point.cv_num_patches, point.cv_patch_len), (horizon, 1))
                    self.assertNotEqual(whole.cv_patch_tag, point.cv_patch_tag)

    def test_legacy_alias_preserves_effective_partition_and_checkpoint_tag(self):
        for model, module in self.modules.items():
            with self.subTest(model=model):
                args = self.resolve(module, 96, ["--loss_patchlen", "16"])
                self.assertEqual((args.cv_num_patches, args.cv_patch_len), (16, 6))
                self.assertEqual(args.cv_patch_tag, "patchlen16")
                truncated = self.resolve(module, 24, ["--loss_patchlen", "16"])
                self.assertEqual((truncated.cv_num_patches, truncated.cv_patch_len), (24, 1))
                self.assertEqual(truncated.cv_patch_tag, "patchlen16")
                self.assertFalse(hasattr(truncated, "loss_patchlen"))

    def test_explicit_length_and_count_are_equivalent(self):
        for model, module in self.modules.items():
            with self.subTest(model=model):
                length = self.resolve(module, 96, ["--cv_patch_len", "16"])
                count = self.resolve(module, 96, ["--cv_num_patches", "6"])
                self.assertEqual(vars(length), vars(count))

    def test_invalid_explicit_sizes_and_mixed_options_are_rejected(self):
        for model, module in self.modules.items():
            for option in ("--cv_patch_len", "--cv_num_patches"):
                for value in ("0", "-1", "7", "97"):
                    with self.subTest(model=model, option=option, value=value):
                        with self.assertRaises(ValueError):
                            self.resolve(module, 96, [option, value])
            parser = argparse.ArgumentParser(exit_on_error=False)
            module.add_coloss_patch_arguments(parser)
            with self.assertRaises(argparse.ArgumentError):
                parser.parse_args(["--cv_patch_len", "1", "--cv_num_patches", "1"])

    def test_unused_baseline_setting_and_default_keep_legacy_behavior(self):
        for model, module in self.modules.items():
            with self.subTest(model=model):
                args = self.resolve(module, 96)
                self.assertEqual((args.cv_num_patches, args.cv_patch_len), (16, 6))
                baseline = self.resolve(module, 12, enabled=False)
                self.assertIsNone(baseline.cv_patch_len)
                self.assertEqual(baseline.cv_patch_tag, "patchlen16")

    def test_all_entrypoints_register_and_resolve_the_patch_arguments(self):
        for model in MODELS:
            with self.subTest(model=model):
                tree = ast.parse((ROOT / model / "run.py").read_text(encoding="utf-8"))
                calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
                names = [node.func.id for node in calls if isinstance(node.func, ast.Name)]
                self.assertEqual(names.count("add_coloss_patch_arguments"), 1)
                self.assertEqual(names.count("resolve_coloss_patch_arguments"), 1)


if __name__ == "__main__":
    unittest.main()
