"""Numerical and output-contract checks for all forecasting metric implementations."""

import ast
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("CFPT", "DLinear", "iTransformer", "PatchTST", "TimeFilter", "TQNet", "TimeBridge")


class SymmetricMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = {}
        for name in MODELS:
            spec = importlib.util.spec_from_file_location(
                "forecast_metrics_" + name, ROOT / name / "utils/metrics.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cls.modules[name] = module

    def test_known_values_and_zero_pairs(self):
        prediction = np.array([0., 0., 1., -1.])
        target = np.array([0., 2., 1., 1.])
        for name, module in self.modules.items():
            with self.subTest(model=name):
                self.assertEqual(module.SMAPE(prediction, target), 100.)
                self.assertAlmostEqual(module.MSMAPE(prediction, target), 200 / 2.1, places=12)
                self.assertEqual(module.SMAPE(np.zeros(3), np.zeros(3)), 0.)
                self.assertEqual(module.MSMAPE(np.zeros(3), np.zeros(3)), 0.)
                self.assertAlmostEqual(module.SMAPE([2e-200], [1e-200]), 200 / 3, places=12)

    def test_symmetry_and_signed_inputs(self):
        p = np.array([[-3., 0., .1], [2., 1., -5.]])
        y = np.array([[1., 0., -.1], [3., -1., -2.]])
        for name, module in self.modules.items():
            with self.subTest(model=name):
                result = module.symmetric_percentage_metrics(p, y)
                self.assertEqual(result, module.symmetric_percentage_metrics(y, p))
                self.assertEqual(result, module.symmetric_percentage_metrics(-p, -y))
                self.assertTrue(all(0 <= x <= 200 for x in result))
                self.assertLessEqual(result[1], result[0])

    def test_chunking_and_noncontiguous_arrays(self):
        p = np.full((1_000_003, 2), 2., dtype=np.float32)[:, ::2]
        y = np.ones_like(p)
        self.assertFalse(p.flags.c_contiguous)
        for name, module in self.modules.items():
            with self.subTest(model=name):
                smape, msmape = module.symmetric_percentage_metrics(p, y)
                self.assertAlmostEqual(smape, 200 / 3, places=10)
                self.assertAlmostEqual(msmape, 200 / 3.1, places=10)

    def test_invalid_inputs(self):
        for name, module in self.modules.items():
            with self.subTest(model=name):
                for p, y in [([], []), ([1], [1, 2]), ([np.nan], [1]), ([1], [np.inf])]:
                    with self.assertRaises(ValueError):
                        module.symmetric_percentage_metrics(p, y)
                for epsilon in [-1, np.nan, np.inf]:
                    with self.assertRaises(ValueError):
                        module.MSMAPE([1], [1], epsilon)

    def test_legacy_metric_contract_and_json(self):
        p = np.array([[[1., 4.], [3., 6.]], [[2., 5.], [4., 8.]]])
        y = np.array([[[2., 3.], [4., 5.]], [[3., 4.], [5., 7.]]])
        for name, module in self.modules.items():
            with self.subTest(model=name), tempfile.TemporaryDirectory() as directory:
                old = module.metric(p, y)
                self.assertEqual(len(old), 7 if name == "TQNet" else 5)
                self.assertEqual(old[0], np.abs(p-y).mean())
                self.assertEqual(old[1], np.square(p-y).mean())
                result = module.save_forecast_metrics(directory, p, y, old[1], old[0], setting="example")
                saved = json.loads((Path(directory) / "metrics.json").read_text())
                self.assertEqual(result, saved)
                self.assertEqual(saved["mse"], old[1])
                self.assertEqual(saved["mae"], old[0])
                self.assertEqual(saved["percentage_metrics"]["units"], "percent")
                self.assertEqual(saved["percentage_metrics"]["msmape_epsilon"], .1)
                self.assertEqual(saved["test_elements"], p.size)
                self.assertFalse(list(Path(directory).glob("*.npy")))

    def test_real_forecast_reporting_blocks(self):
        """Execute actual test-method reporting without loading model dependencies."""
        p = np.array([[[1., 4.], [3., 6.]], [[2., 5.], [4., 8.]]])
        y = np.array([[[2., 3.], [4., 5.]], [[3., 4.], [5., 7.]]])
        checked = 0
        for name, module in self.modules.items():
            for subdir in ("exp", "experiments"):
                for path in (ROOT / name / subdir).glob("*.py"):
                    if "forecast" not in path.name and not path.name.startswith("exp_main"):
                        continue
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                    for method in ast.walk(tree):
                        if not isinstance(method, ast.FunctionDef) or method.name != "test":
                            continue
                        starts = [i for i, statement in enumerate(method.body)
                                  if isinstance(statement, ast.Assign)
                                  and isinstance(statement.value, ast.Call)
                                  and isinstance(statement.value.func, ast.Name)
                                  and statement.value.func.id == "metric"]
                        if not starts:
                            continue
                        start = starts[0]
                        end = len(method.body)
                        for i in range(start + 1, len(method.body)):
                            statement = method.body[i]
                            if isinstance(statement, ast.Return):
                                end = i
                                break
                            if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
                                    and isinstance(statement.value.func, ast.Attribute)
                                    and statement.value.func.attr == "profile_model"):
                                end = i
                                break
                        block = ast.Module(body=method.body[start:end], type_ignores=[])
                        with self.subTest(model=name, entry=path.name), tempfile.TemporaryDirectory() as directory:
                            previous = os.getcwd()
                            stream = io.StringIO()
                            namespace = dict(np=np, os=os, preds=p, trues=y, setting="report_case",
                                             folder_path=str(Path(directory) / "results/report_case") + os.sep,
                                             dtw="Not calculated", metric=module.metric,
                                             save_forecast_metrics=module.save_forecast_metrics)
                            try:
                                os.chdir(directory)
                                with redirect_stdout(stream):
                                    exec(compile(block, str(path), "exec"), namespace)
                            finally:
                                os.chdir(previous)
                            saved = json.loads((Path(directory) / "results/report_case/metrics.json").read_text())
                            text_files = list(Path(directory).glob("result*.txt"))
                            self.assertEqual(len(text_files), 1)
                            text = text_files[0].read_text()
                            for output in (text, stream.getvalue()):
                                self.assertRegex(output, r"mse:[0-9.eE+-]+, mae:[0-9.eE+-]+")
                                for key in ("smape", "msmape"):
                                    match = re.search(r"\b" + key + r":([0-9.eE+-]+)", output)
                                    self.assertIsNotNone(match)
                                    self.assertEqual(float(match[1]), saved[key])
                            checked += 1
        self.assertEqual(checked, 14)


if __name__ == "__main__":
    unittest.main()
