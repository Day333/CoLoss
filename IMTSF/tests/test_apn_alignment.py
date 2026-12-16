import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np
import torch

from IMTSF.apn import (APNForecastDataset, APN_COMMIT, P12_VARIABLES, apn_split,
                       filter_p12, hourly_p12, load_apn_datasets)
from IMTSF.data import RaggedData, WindowConfig, collate, save_ragged
from IMTSF.engine import train, test as replay
from IMTSF.losses import LossConfig
from IMTSF.models import CRUConfig, GRUDConfig, HiPatchConfig, PatchGNNConfig
from IMTSF.models.common import pack_patches


def fixture(path, name="USHCN"):
    records = []
    for index in range(12):
        times = np.arange(12, dtype=float)
        values = np.stack([times + index, np.sin(times), np.cos(times)], axis=-1).astype(np.float32)
        values[::3, 1] = np.nan
        records.append((str(index), str(index), times, values))
    save_ragged(path, records, ["a", "b", "c"],
                {"dataset": name, "preparation_profile": "apn-aligned-v1", "model_time_range": [0, 11]},
                keep_empty_rows=True)
    return RaggedData(path)


class APNAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_hourly_reader_keeps_boundary_final_bin_and_dynamic_troponini(self):
        text = "Time,Parameter,Value\n00:00,Age,65\n00:00,Weight,90\n00:01,HR,80\n00:30,HR,100\n01:00,HR,60\n01:10,TroponinI,2\n24:01,HR,70\n"
        times, values = hourly_p12(io.StringIO(text))
        np.testing.assert_array_equal(times, [0, 1, 24])
        np.testing.assert_array_equal(values[:, P12_VARIABLES.index("HR")], [90, 60, 70])
        self.assertEqual(values[1, P12_VARIABLES.index("TroponinI")], 2)
        self.assertTrue(np.isnan(values[:, P12_VARIABLES.index("Weight")]).all())

    def test_p12_global_scaler_filter_and_constant_channel_removal(self):
        values = np.full((101, len(P12_VARIABLES)), np.nan)
        values[:, 0] = np.r_[np.arange(100) % 2, 1000]
        values[:, 1] = 3.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            records, columns, scaler, removed = filter_p12([("a", "a", np.arange(101), values)])
        self.assertEqual(columns, ["pH"])
        self.assertIn("PaCO2", removed)
        self.assertTrue(np.isnan(records[0][3][-1, 0]))
        self.assertAlmostEqual(float(scaler.mean[0]), np.mean(values[:, 0]))
        self.assertAlmostEqual(float(scaler.scale[0]), np.std(values[:, 0]))

    def test_record_split_matches_sklearn(self):
        from sklearn.model_selection import train_test_split
        with tempfile.TemporaryDirectory() as directory:
            for name in ("P12", "HumanActivity", "USHCN"):
                data = fixture(Path(directory) / (name + ".npz"), name)
                if name == "USHCN":
                    random = np.random.RandomState(432)
                    seen, test = train_test_split(data.series_ids, test_size=.1, random_state=random)
                    train_ids, val = train_test_split(seen, test_size=.1, random_state=random)
                else:
                    seen, test = train_test_split(data.series_ids, train_size=.9, shuffle=False)
                    train_ids, val = train_test_split(seen, train_size=.9, shuffle=False)
                self.assertEqual(apn_split(data), {"train": train_ids.tolist(), "val": val.tolist(), "test": test.tolist()})

    def test_ushcn_predicts_count_and_uses_global_time_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            times = np.array([0, 2, 3.5, 3.6, 8, 21])
            save_ragged(path, [("a", "a", times, np.arange(6, dtype=np.float32)[:, None])], ["v"],
                        {"dataset": "USHCN", "preparation_profile": "apn-aligned-v1", "model_time_range": [0, 21]})
            dataset = APNForecastDataset(RaggedData(path), ["a"], WindowConfig(4, 2, "duration-count"))
            row = dataset[0]
            np.testing.assert_array_equal(row["values"][:, 0], [0, 1, 2])
            np.testing.assert_array_equal(row["target"][:, 0], [3, 4])
            np.testing.assert_allclose(row["query_times"], [3.6 / 21, 8 / 21])
            np.testing.assert_array_equal(row["db_loss_times"], row["query_times"])

    def test_activity_stride_and_window_time_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            times = np.arange(0, 8500, 500, dtype=float)
            save_ragged(path, [("A01", "A01", times, times[:, None].astype(np.float32))], ["v"],
                        {"dataset": "HumanActivity", "preparation_profile": "apn-aligned-v1", "model_time_range": [0, 8000]})
            data = RaggedData(path)
            dataset = APNForecastDataset(data, ["A01"], WindowConfig(2000, 2000, "duration", 4000))
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset.windows[1][1], 8)
            np.testing.assert_allclose(dataset[0]["query_times"], np.arange(2000, 4000, 500) / 3501)
            np.testing.assert_array_equal(dataset[0]["values"][:, 0], np.arange(0, 2000, 500))

    def test_profile_guard_and_loss_timestamp_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture(Path(directory) / "data.npz")
            _, _, datasets = load_apn_datasets(data, WindowConfig(4, 3, "duration-count"))
            rows = [datasets["train"][0], datasets["test"][0]]
            rows[1] = {**rows[1], **{key: rows[1][key][:1] for key in ("target", "target_mask", "query_times", "loss_times", "db_loss_times")}}
            batch = collate(rows)
            self.assertFalse(batch["query_valid"][1, 1:].any())
            self.assertEqual(float(batch["db_loss_times"][1, -1]), float(rows[1]["db_loss_times"][0]))
            data.metadata["preparation_profile"] = "project"
            with self.assertRaisesRegex(ValueError, "separately prepared"):
                load_apn_datasets(data, WindowConfig(4, 3, "duration-count"))

    def test_seabirds_one_window_stratified_bird_split_and_training_scaler(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            records, species = [], {}
            for index in range(30):
                times = np.arange(0, 601, 10, dtype=float)
                values = np.stack([times / 20 + index, np.sin(times / 20), np.cos(times / 20)], axis=-1)
                records.append((str(index), str(index), times, values))
                species[str(index)] = ["guillemot", "shag", "razorbill"][index % 3]
            save_ragged(path, records, ["lat", "lon", "alt"],
                        {"dataset": "Seabirds", "species": species, "split_seed": 2026,
                         "model_time_range": [0, 600], "preparation_profile": "apn-aligned-v1"})
            data = RaggedData(path)
            window = WindowConfig(100, 100, "duration", 0)
            split, scaler, datasets = load_apn_datasets(data, window)
            self.assertEqual(sum(map(len, datasets.values())), 30)
            for name, ids in split.items():
                self.assertEqual({species[key] for key in ids}, set(species.values()))
                self.assertEqual(len(datasets[name]), len(ids))
            self.assertFalse(set(split["train"]) & set(split["test"]))
            row = datasets["train"][0]
            np.testing.assert_allclose(row["times"], np.arange(0, 100, 10) / 200)
            np.testing.assert_allclose(row["query_times"], np.arange(100, 200, 10) / 200)
            original = scaler.mean.copy()
            held_out = np.repeat(~np.isin(data.series_ids, split["train"]), np.diff(data.indptr))
            data.values[held_out] = 1e9
            _, repeated, _ = load_apn_datasets(data, window)
            np.testing.assert_array_equal(original, repeated.mean)
            with self.assertRaisesRegex(ValueError, "one duration window"):
                APNForecastDataset(data, split["train"], WindowConfig(100, 100, "duration", 200))

    def test_graph_patches_follow_forecast_boundary_without_losing_values(self):
        x = torch.arange(4.).reshape(1, 4, 1)
        t = torch.tensor([[0., .1, .3, .49]])
        packed, _, mask = pack_patches(x, t, torch.ones_like(x, dtype=torch.bool), 2, .5)
        self.assertEqual(int(mask[:, 0].sum()), 2)
        self.assertEqual(int(mask[:, 1].sum()), 2)
        torch.testing.assert_close(packed[mask.bool()].sort().values, x.flatten())

    def test_checkpoint_rejects_changed_preprocessing_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            fixture(path)
            output = Path(directory) / "run"
            train(path, GRUDConfig(hidden_dim=8), WindowConfig(4, 3, "duration-count"), output,
                  data_profile="apn", epochs=1, patience=1, batch_size=2, max_batches=1)
            metadata = json.loads(path.with_suffix(".json").read_text())
            metadata["model_time_range"] = [0, 12]
            path.with_suffix(".json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "metadata differs"):
                replay(output / "best.pt")

    def test_apn_checkpoint_replay_all_models_and_losses(self):
        configs = [CRUConfig(state_dim=8, hidden_dim=8, num_basis=2, bandwidth=1), GRUDConfig(hidden_dim=8),
                   HiPatchConfig(hidden_dim=8, n_patches=4, context_end=.5),
                   PatchGNNConfig(hidden_dim=8, n_patches=4, context_end=.5, time_embedding_dim=4, node_dim=4)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.npz"
            fixture(path)
            for index, config in enumerate(configs):
                for loss in ("mse", "dbloss", "coloss"):
                    with self.subTest(model=type(config).__name__, loss=loss):
                        output = Path(directory) / (str(index) + loss)
                        result = train(path, config, WindowConfig(4, 3, "duration-count"), output,
                                       data_profile="apn", epochs=1, patience=1, batch_size=2, max_batches=1,
                                       loss_config=LossConfig(name=loss, loss_patch_len=2, num_pairs="max"))
                        repeated = replay(output / "best.pt", batch_size=2)
                        self.assertEqual(result["test"], repeated)
                        metadata = json.loads((output / "config.json").read_text())
                        self.assertEqual(metadata["data_profile"], "apn")
                        self.assertEqual(metadata["metric_units"]["mse_mae"], "provided-preprocessed-values")
                        self.assertEqual(result["metric_units"], metadata["metric_units"])
                        if loss == "dbloss":
                            self.assertEqual(metadata["loss_config"]["time_unit"], 1.)
                            self.assertEqual(metadata["loss_time_reference"]["source"], "APN_normalized_query_timestamps")


if __name__ == "__main__":
    unittest.main()
