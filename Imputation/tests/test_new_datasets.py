import csv
from dataclasses import replace
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
import torch

from Imputation.data import DataConfig, default_patch_shape, load_data, split_bounds
from Imputation.engine import TrainConfig, load_checkpoint, make_loader, test_checkpoint, train
from Imputation.models import DLinearConfig, ModelConfig, PatchTSTConfig
from Imputation.prepare import AIR_FEATURES, P12_FEATURES, prepare_beijing, prepare_dataset, prepare_italy, prepare_physionet


def csv_bytes(rows, delimiter=","):
    buffer = io.StringIO()
    csv.writer(buffer, delimiter=delimiter).writerows(rows)
    return buffer.getvalue().encode("utf-8")


def create_sources(root):
    for name in ["BeijingAir", "ItalyAir", "PhysioNet2012"]:
        (root / name).mkdir(parents=True)
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as archive:
        for station in range(12):
            rows = [["No", "year", "month", "day", "hour", *AIR_FEATURES, "wd", "station"]]
            for hour in range(240):
                date = datetime(2013, 3, 1) + timedelta(hours=hour)
                values = [hour + station + variable for variable in range(11)]
                if hour == 150:
                    values[0] = "NA"
                rows.append([hour + 1, date.year, date.month, date.day, date.hour, *values, "NE", "S%02d" % station])
            archive.writestr("PRSA_Data_S%02d_20130301-20170228.csv" % station, csv_bytes(rows))
    with zipfile.ZipFile(root / "BeijingAir/beijing_multi_site_air_quality.zip", "w") as archive:
        archive.writestr("PRSA2017_Data_20130301-20170228.zip", inner.getvalue())
        archive.writestr("data.csv", "not the benchmark data")
    rows = [["Date", "Time", *["v%d" % i for i in range(13)], "", ""]]
    for hour in range(120):
        date = datetime(2004, 3, 10, 18) + timedelta(hours=hour)
        values = [str(hour + i + .5).replace(".", ",") for i in range(13)]
        if hour == 1:
            values[0] = "-200"
        rows.append([date.strftime("%d/%m/%Y"), date.strftime("%H.%M.%S"), *values, "", ""])
    with zipfile.ZipFile(root / "ItalyAir/air_quality.zip", "w") as archive:
        archive.writestr("AirQualityUCI.csv", csv_bytes(rows, ";"))
    outcomes = [["RecordID", "In-hospital_death"]]
    with tarfile.open(root / "PhysioNet2012/set-a.tar.gz", "w:gz") as archive:
        for index in reversed(range(21)):
            record_id = 100000 + index
            rows = [["Time", "Parameter", "Value"], ["00:00", "RecordID", record_id], ["00:00", "Age", 55]]
            if index == 19:
                rows.append(["05:00", "HCT", 10])
            elif index < 20:
                rows.extend(["01:10", variable, index + column + 10] for column, variable in enumerate(P12_FEATURES))
                rows += [["01:50", "HR", index + 13], ["02:30", "HR", -1], ["48:00", "HR", 99999]]
            data = csv_bytes(rows)
            entry = tarfile.TarInfo("set-a/%d.txt" % record_id)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
            outcomes.append([record_id, index % 2])
    (root / "PhysioNet2012/Outcomes-a.txt").write_bytes(csv_bytes(outcomes))


class NewDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.sources = self.root / "sources"
        self.data_root = self.root / "data"
        create_sources(self.sources)

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, name):
        return prepare_dataset(self.sources, self.data_root, name)

    def test_air_archive_selection_alignment_and_missing_sentinels(self):
        frame, _ = prepare_beijing(self.sources / "BeijingAir/beijing_multi_site_air_quality.zip")
        self.assertEqual(frame.shape, (240, 133))
        self.assertTrue(pd.isna(frame.loc[150, "S00_PM2.5"]))
        self.assertEqual(frame.loc[3, "S11_WSPM"], 24)
        italy, _ = prepare_italy(self.sources / "ItalyAir/air_quality.zip")
        self.assertEqual(italy.shape, (120, 14))
        self.assertTrue(pd.isna(italy.loc[1, "v0"]))
        self.assertEqual(italy.loc[0, "v0"], .5)

    def test_patient_hour_aggregation_static_filter_and_unknown_values(self):
        arrays, info = prepare_physionet(self.sources / "PhysioNet2012/set-a.tar.gz", self.sources / "PhysioNet2012/Outcomes-a.txt")
        self.assertEqual(arrays["values"].shape, (20, 48, 35))
        self.assertEqual(arrays["columns"].tolist(), P12_FEATURES)
        self.assertEqual(arrays["values"][0, 1, P12_FEATURES.index("HR")], 12)
        self.assertTrue(np.isnan(arrays["values"][0, 2, P12_FEATURES.index("HR")]))
        self.assertLess(np.nanmax(arrays["values"]), 99999)
        self.assertEqual(info["dropped_records"][0]["record_id"], 100020)
        self.assertEqual(info["single_observation_patients"], [100019])
        self.assertFalse({"Age", "RecordID", "In-hospital_death", "Weight", "MechVent"} & set(arrays["columns"]))

    def test_dataset_defaults_and_benchmark_boundaries(self):
        for name, length in [("BeijingAir", 24), ("ItalyAir", 12), ("PhysioNet2012", 48)]:
            config = DataConfig(str(self.data_root), name)
            self.assertEqual((config.seq_len, config.stride), (length, length))
        self.assertEqual((DataConfig(".").seq_len, DataConfig(".").stride), (96, 1))
        dates = pd.date_range("2013-03-01", "2017-02-28 23:00", freq="h")
        bounds = split_bounds(DataConfig(".", "BeijingAir"), len(dates), dates)
        self.assertEqual(dates[bounds["val"][0]], pd.Timestamp("2015-07-01"))
        self.assertEqual(dates[bounds["test"][0]], pd.Timestamp("2016-05-01"))
        self.assertEqual(split_bounds(DataConfig(".", "ItalyAir"), 120), {"train": (0, 72), "val": (72, 96), "test": (96, 120)})
        self.assertEqual(default_patch_shape(12), (4, 2))

    def test_patient_partition_scaler_and_masks(self):
        self.prepare("PhysioNet2012")
        config = DataConfig(str(self.data_root), "PhysioNet2012")
        bundle = load_data(config)
        ids = bundle.metadata["split_record_ids"]
        sets = {name: set(values) for name, values in ids.items()}
        self.assertFalse(sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
        self.assertEqual(bundle.metadata["windows"], {"train": 12, "val": 4, "test": 4})
        with np.load(self.data_root / "imputation/PhysioNet2012/data.npz", allow_pickle=False) as archive:
            training = archive["values"][np.isin(archive["record_ids"], ids["train"])]
            np.testing.assert_allclose(bundle.scaler["mean"], np.nanmean(training.astype(np.float64), axis=(0, 1)))
        changed_mask = load_data(replace(config, mask_seed=99, mask_rate=.5))
        self.assertEqual(ids, changed_mask.metadata["split_record_ids"])
        self.assertNotEqual(ids, load_data(replace(config, split_seed=99)).metadata["split_record_ids"])
        test = bundle.datasets["test"]
        first = test[0]["target_mask"]
        test.set_epoch(123)
        self.assertTrue(torch.equal(first, test[0]["target_mask"]))
        self.assertFalse(test[0]["target_mask"][0].any())
        left = torch.cat([batch["target_mask"] for batch in make_loader(test, 2, 0)])
        right = torch.cat([batch["target_mask"] for batch in make_loader(test, 3, 2)])
        self.assertTrue(torch.equal(left, right))
        for part in bundle.datasets.values():
            if 100019 in part.record_ids:
                sparse = part[int(np.flatnonzero(part.record_ids == 100019)[0])]
                self.assertEqual(int(sparse["target_mask"].sum()), 1)
                self.assertFalse(sparse["observed_mask"].any())
                self.assertTrue(torch.isfinite(sparse["inputs"]).all())
        with self.assertRaisesRegex(ValueError, "48-hour"):
            load_data(replace(config, seq_len=96))

    def test_preparation_is_idempotent_and_rejects_modified_output(self):
        first = self.prepare("ItalyAir")
        self.assertEqual(first, self.prepare("ItalyAir"))
        path = Path(first["path"])
        with path.open("a") as stream:
            stream.write("\nchanged")
        with self.assertRaisesRegex(FileExistsError, "different provenance"):
            self.prepare("ItalyAir")

    def test_training_and_checkpoint_reload_for_three_data_pipelines(self):
        cases = [
            ("BeijingAir", ModelConfig(seq_len=24, d_model=8, d_ff=16, n_heads=2, e_layers=1, dropout=0), "mse"),
            ("ItalyAir", PatchTSTConfig(seq_len=12, patch_len=4, stride=2, d_model=8, d_ff=16, n_heads=2, e_layers=1, dropout=0), "fredf"),
            ("PhysioNet2012", DLinearConfig(seq_len=48), "mse"),
        ]
        for name, model, loss in cases:
            with self.subTest(dataset=name):
                self.prepare(name)
                data = DataConfig(str(self.data_root), name, split_mode="benchmark" if name == "PhysioNet2012" else "ratio", train_ratio=.6, val_ratio=.2)
                result = train(data, model, TrainConfig(epochs=1, patience=1, batch_size=4, device="cpu", loss=loss),
                               self.root / "runs", name)
                reloaded = test_checkpoint(result["checkpoint"], device="cpu")
                self.assertAlmostEqual(result["test"]["mse"], reloaded["test"]["mse"], places=6)
                if name == "PhysioNet2012":
                    saved = load_checkpoint(result["checkpoint"])
                    saved["data_metadata"]["split_record_ids"]["test"] = []
                    wrong = Path(result["run_dir"]) / "wrong-split.pt"
                    torch.save(saved, wrong)
                    with self.assertRaisesRegex(ValueError, "Patient split IDs"):
                        test_checkpoint(wrong, device="cpu")


if __name__ == "__main__":
    unittest.main()
