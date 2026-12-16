"""Run CPU train/validation/test smoke checks with GMTSF_RUN_SMOKE=1."""
import csv
from datetime import datetime, timedelta
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from itertools import product

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gmtsf_entrypoint", ROOT / "run.py")
ENTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENTRY)


class GMTSFEntrypointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gmtsf-entrypoint-")
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.folder = self.work / "data/LBNL"
        self.folder.mkdir(parents=True)
        self.columns = ["sensor_a", "sensor_b", "sensor_c"]
        rng = np.random.default_rng(2026)
        time = np.arange(1200)
        values = np.stack([np.sin(time / 15), np.cos(time / 21), np.sin(time / 40)], axis=1)
        values += rng.normal(0, .1, values.shape)
        with (self.folder / "building59.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["date"] + self.columns)
            for i, row in enumerate(values):
                writer.writerow([(datetime(2023, 1, 1) + timedelta(minutes=15 * i)).isoformat(" ")] + row.tolist())
        adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.uint8)
        np.save(self.folder / "adjacency.npy", adjacency, allow_pickle=False)
        self.metadata = {"dataset": "synthetic", "rows": 1200, "channels": 3,
                         "column_order": self.columns, "scaling": {"csv_is_scaled": False},
                         "artifacts": {name: ENTRY.sha256(self.folder / name)
                                       for name in ("building59.csv", "adjacency.npy")}}
        (self.folder / "metadata.json").write_text(json.dumps(self.metadata), encoding="utf-8")

    def arguments(self, model):
        return ENTRY.parser().parse_args([
            "--model", model, "--dataset", "LBNL", "--data_root", str(self.work / "data"),
            "--output_root", str(self.work / "runs"), "--device", "cpu", "--dry-run"])

    def test_three_models_use_metadata_order_seed_and_external_output(self):
        for model in ("iTransformer", "DLinear", "TimeFilter"):
            with self.subTest(model=model):
                plan, env = ENTRY.prepare(self.arguments(model))
                command = plan["argv"]
                self.assertEqual(command[command.index("--target") + 1], self.columns[-1])
                self.assertEqual(command[command.index("--enc_in") + 1], "3")
                self.assertEqual(command[command.index("--seed") + 1], "2026")
                self.assertEqual(command[command.index("--add_loss") + 1], "None")
                self.assertEqual(plan["expected_test_elements"], 145 * 96 * 3)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
                self.assertIn(self.work, Path(plan["output"]).parents)
                self.assertFalse(Path(plan["output"]).exists())

    def test_csv_reordering_cannot_silently_misalign_the_graph(self):
        path = self.folder / "building59.csv"
        text = path.read_text(encoding="utf-8").replace("sensor_a,sensor_b", "sensor_b,sensor_a", 1)
        path.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "column orders"):
            ENTRY.prepare(self.arguments("iTransformer"))

    def test_changed_graph_is_rejected(self):
        with (self.folder / "adjacency.npy").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            ENTRY.prepare(self.arguments("DLinear"))

    def test_coloss_defaults_to_one_full_horizon_patch(self):
        for model in ("iTransformer", "DLinear", "TimeFilter"):
            args = self.arguments(model)
            args.loss = "CoLoss"
            plan, _ = ENTRY.prepare(args)
            self.assertEqual(plan["cv_num_patches"], 1)
            self.assertEqual(plan["cv_patch_len"], args.pred_len)
            self.assertTrue(plan["graph_used_by_coloss"])
            self.assertEqual(plan["alpha_add_loss"], .4)
            self.assertEqual(plan["beta_add_loss"], .6)
            args.cv_num_patches = 0
            with self.assertRaises(ValueError):
                ENTRY.prepare(args)

    def test_coloss_weights_must_sum_to_one(self):
        args = self.arguments("DLinear")
        args.loss = "CoLoss"
        args.alpha_add_loss, args.beta_add_loss = 1., .1
        with self.assertRaisesRegex(ValueError, "sum to one"):
            ENTRY.prepare(args)

    @unittest.skipUnless(os.environ.get("GMTSF_RUN_SMOKE") == "1", "Set GMTSF_RUN_SMOKE=1 for model smoke tests")
    def test_all_models_train_validate_test_and_keep_the_best_checkpoint(self):
        for model, loss in product(("iTransformer", "DLinear", "TimeFilter"), ("MSE", "CoLoss")):
            with self.subTest(model=model, loss=loss):
                args = self.arguments(model)
                command = [sys.executable, "-u", str(ROOT / "run.py"),
                           "--model", model, "--loss", loss, "--dataset", "LBNL", "--data_root", str(args.data_root),
                           "--output_root", str(args.output_root), "--device", "cpu",
                           "--train_epochs", "1", "--patience", "1", "--batch_size", "128",
                           "--eval_batch_size", "128", "--num_workers", "0",
                           "--d_model", "16", "--d_ff", "32", "--e_layers", "1", "--n_heads", "2"]
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
                result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
                if result.returncode:
                    logs = list(args.output_root.glob(model + "_" + loss.lower() + "*/train.log"))
                    details = "\n".join(p.read_text(errors="replace")[-6000:] for p in logs)
                    self.fail(result.stdout[-1500:] + result.stderr[-1500:] + details)
                states = list(args.output_root.glob(model + "_" + loss.lower() + "*/state.json"))
                self.assertEqual(len(states), 1)
                state = json.loads(states[0].read_text())
                self.assertEqual(state["status"], "complete")
                self.assertNotIn("Vali Loss: nan", (states[0].parent / "train.log").read_text())
                self.assertTrue(Path(state["checkpoint"]).is_file())
                metrics = json.loads(Path(state["metrics"]).read_text())
                self.assertEqual(metrics["test_elements"], 145 * 96 * 3)
                self.assertTrue(all(np.isfinite(metrics[k]) for k in ("mse", "mae", "smape", "msmape")))
                if loss == "CoLoss":
                    graph = json.loads(Path(state["graph_record"]).read_text())
                    self.assertEqual(graph["edges"], 2)
                    self.assertEqual(graph["cv_num_patches"], 1)
                    self.assertEqual(graph["cv_patch_len"], 96)
                    self.assertEqual(graph["alpha_add_loss"], .4)
                    self.assertEqual(graph["beta_add_loss"], .6)


if __name__ == "__main__":
    unittest.main()
