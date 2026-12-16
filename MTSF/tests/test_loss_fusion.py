"""Execute the real forecasting loss blocks without loading datasets or GPUs."""
import ast
import importlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "CFPT": "exp/exp_long_term_forecasting.py",
    "DLinear": "exp/exp_long_term_forecasting.py",
    "PatchTST": "exp/exp_long_term_forecasting.py",
    "iTransformer": "experiments/exp_long_term_forecasting.py",
    "TQNet": "exp/exp_main.py",
    "TimeFilter": "exp/exp_long_term_forecasting.py",
}
LOSSES = ("dbloss", "fredf", "psloss", "tdalign")


class ForecastLossFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.parts = {}
        for name, relative in MODELS.items():
            package = "_fusion_test_" + name
            module = importlib.util.module_from_spec(
                importlib.util.spec_from_loader(package, loader=None, is_package=True))
            module.__path__ = [str(ROOT / name / "utils")]
            sys.modules[package] = module
            fusion = importlib.import_module(package + ".loss_fusion")
            db = importlib.import_module(package + ".dbloss")
            fredf = importlib.import_module(package + ".fredf")
            advanced = importlib.import_module(package + ".advanced_losses")
            tree = ast.parse((ROOT / name / relative).read_text(encoding="utf-8"))
            training = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "train")
            loop = next(n for n in ast.walk(training) if isinstance(n, ast.For) and
                        any(isinstance(x, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "loss_tmp" for t in x.targets) for x in n.body))
            begin = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign) and
                         any(isinstance(t, ast.Name) and t.id == "loss_tmp" for t in n.targets))
            end = next(i for i in range(begin, len(loop.body)) if isinstance(loop.body[i], ast.Expr) and
                       isinstance(loop.body[i].value, ast.Call) and isinstance(loop.body[i].value.func, ast.Attribute) and
                       isinstance(loop.body[i].value.func.value, ast.Name) and loop.body[i].value.func.value.id == "train_loss")
            end = max(i + 1 for i in range(begin, end)
                      if any(isinstance(x, ast.Assign) and
                             any(isinstance(t, ast.Name) and t.id == "loss" for t in x.targets)
                             for x in ast.walk(loop.body[i])))
            block = compile(ast.fix_missing_locations(ast.Module(body=loop.body[begin:end], type_ignores=[])), str(ROOT / name / relative), "exec")
            validation = [n for n in training.body if isinstance(n, ast.Assign) and
                          any(isinstance(t, ast.Name) and t.id in {"cv_fusion", "validation_criterion"} for t in n.targets)]
            assert len(validation) == 2
            validation = compile(ast.fix_missing_locations(ast.Module(body=validation, type_ignores=[])), relative, "exec")
            calls = [n for n in ast.walk(training) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "vali"]
            assert len(calls) == 2 and all(isinstance(n.args[-1], ast.Name) and n.args[-1].id == "validation_criterion" for n in calls)
            cls.parts[name] = SimpleNamespace(fusion=fusion, db=db, fredf=fredf, advanced=advanced, block=block, validation=validation)

    def context(self, model, loss, enabled=True, alpha=1.0, beta=0.1):
        torch.manual_seed(2026)
        pred = torch.randn(2, 24, 3, requires_grad=True)
        target = torch.randn_like(pred)
        history = torch.randn(2, 32, 3)
        args = SimpleNamespace(loss=loss, add_loss="coloss" if enabled else "None",
                               alpha_add_loss=alpha, beta_add_loss=beta,
                               pred_len=24, cv_num_patches=3, cv_patch_len=8, num_pairs="64",
                               ps_lambda=1.0, ps_patch_threshold=8, ps_eps=1e-5,
                               tdalign_point_loss="mse")
        p = self.parts[model]
        criterion = p.db.DBLoss(.2, .5) if loss == "dbloss" else torch.nn.MSELoss()
        fredf = p.fredf.FreDFLoss(.4, .6) if loss == "fredf" else None
        advanced = p.advanced.build_advanced_loss(args)
        moe = pred.new_tensor(.37, requires_grad=True)
        ns = dict(torch=torch, np=np, nn=torch.nn, self=SimpleNamespace(args=args), outputs=pred,
                  batch_y=target, batch_x=history, criterion=criterion,
                  fredf_criterion=fredf, advanced_criterion=advanced,
                  distdf_criterion=None, qdf_criterion=None, loss_moe=moe,
                  cv_difference_loss=p.fusion.cv_difference_loss)
        exec(p.validation, ns)
        original = (fredf(pred, target) if fredf else
                    advanced(pred, target, history) if advanced else criterion(pred, target))
        return p, ns, original, moe

    def test_all_four_losses_reach_predictions_with_correct_gradients(self):
        for model in MODELS:
            for loss in LOSSES:
                with self.subTest(model=model, loss=loss):
                    p, ns, original, moe = self.context(model, loss, alpha=.7, beta=.3)
                    torch.manual_seed(31)
                    expected_cv = p.fusion.cv_difference_loss(ns["outputs"], ns["batch_y"], 8, "64")
                    expected = .7 * original + .3 * expected_cv + (moe if model == "TimeFilter" else 0)
                    torch.manual_seed(31)
                    exec(p.block, ns)
                    torch.testing.assert_close(ns["loss"], expected)
                    actual_grad = torch.autograd.grad(ns["loss"], ns["outputs"], retain_graph=True)[0]
                    expected_grad = torch.autograd.grad(expected, ns["outputs"], retain_graph=True)[0]
                    torch.testing.assert_close(actual_grad, expected_grad)
                    self.assertTrue(torch.isfinite(actual_grad).all())
                    self.assertGreater(actual_grad.abs().sum().item(), 0)
                    base_grad = torch.autograd.grad(original, ns["outputs"], retain_graph=True)[0]
                    self.assertGreater((actual_grad - .7 * base_grad).abs().sum().item(), 0)
                    if model == "TimeFilter":
                        self.assertEqual(torch.autograd.grad(ns["loss"], moe)[0].item(), 1)

    def test_disabled_fusion_preserves_original_objective(self):
        for model in MODELS:
            for loss in LOSSES:
                with self.subTest(model=model, loss=loss):
                    p, ns, original, moe = self.context(model, loss, enabled=False)
                    ns["cv_difference_loss"] = lambda *a: self.fail("Disabled fusion sampled pairs")
                    exec(p.block, ns)
                    torch.testing.assert_close(ns["loss"], original + (moe if model == "TimeFilter" else 0))

    def test_zero_weight_preserves_objective_and_random_state(self):
        for model in MODELS:
            for loss in LOSSES:
                with self.subTest(model=model, loss=loss):
                    p, ns, original, moe = self.context(model, loss, beta=0)
                    ns["cv_difference_loss"] = lambda *a: self.fail("Zero-weight fusion sampled pairs")
                    before = torch.random.get_rng_state().clone()
                    exec(p.block, ns)
                    self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                    torch.testing.assert_close(ns["loss"], original + (moe if model == "TimeFilter" else 0))

    def test_fused_validation_and_early_stopping_use_mse(self):
        for model in MODELS:
            for loss in LOSSES:
                with self.subTest(model=model, loss=loss):
                    _, ns, _, _ = self.context(model, loss)
                    self.assertIsInstance(ns["validation_criterion"], torch.nn.MSELoss)
                    actual = ns["validation_criterion"](ns["outputs"], ns["batch_y"])
                    torch.testing.assert_close(actual, (ns["outputs"] - ns["batch_y"]).square().mean())

    def test_relation_term_known_pairs_and_common_offset(self):
        pred = torch.tensor([[[1., 2.], [3., 5.], [7., 11.], [13., 17.]]], requires_grad=True)
        target = torch.zeros_like(pred)
        expected = torch.tensor([1., 2., 10., 14., 5., 8., 4., 4.]).mean()
        for model, parts in self.parts.items():
            with self.subTest(model=model):
                actual = parts.fusion.cv_difference_loss(pred, target, 2, "max", chunk_size=1)
                torch.testing.assert_close(actual, expected)
                gradient = torch.autograd.grad(actual, pred, retain_graph=True)[0]
                self.assertTrue(torch.isfinite(gradient).all())
                offset = parts.fusion.cv_difference_loss(target + 5, target, 2, "max")
                self.assertEqual(offset.item(), 0)

    def test_numeric_sampling_does_not_materialize_all_edges(self):
        pred = torch.randn(2, 48, 37, requires_grad=True)
        target = torch.randn_like(pred)
        for model, parts in self.parts.items():
            with self.subTest(model=model):
                with patch.object(torch, "combinations", side_effect=AssertionError("quadratic edge allocation")), \
                     patch.object(torch, "triu_indices", side_effect=AssertionError("quadratic edge allocation")):
                    loss = parts.fusion.cv_difference_loss(pred, target, 12, "64")
                    gradient = torch.autograd.grad(loss, pred)[0]
                self.assertTrue(torch.isfinite(loss) and torch.isfinite(gradient).all())

    def test_univariate_zero_pairs_and_invalid_lengths(self):
        for model, parts in self.parts.items():
            with self.subTest(model=model):
                pred = torch.randn(2, 24, 1, requires_grad=True)
                target = torch.zeros_like(pred)
                for pairs in ("max", "0", "64"):
                    result = parts.fusion.cv_difference_loss(pred, target, 8, pairs)
                    self.assertEqual(result.item(), 0)
                    self.assertTrue(torch.equal(torch.autograd.grad(result, pred)[0], torch.zeros_like(pred)))
                for length in (0, 7, 25):
                    with self.assertRaises(ValueError):
                        parts.fusion.cv_difference_loss(pred, target, length)
                with self.assertRaises(ValueError):
                    parts.fusion.cv_difference_loss(pred, target, 8, "invalid")


if __name__ == "__main__":
    unittest.main()
