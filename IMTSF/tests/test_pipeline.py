from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from IMTSF.data import P12_WINDOW, ForecastDataset, RaggedData, Standardizer, WindowConfig, collate, group_split, save_ragged, validate_protocol
from IMTSF.engine import masked_mse, test as evaluate_checkpoint, train
from IMTSF.models import CRUConfig, GRUDConfig, HiPatchConfig, PatchGNNConfig, build_model
from IMTSF.models.common import pack_patches
from IMTSF.models.graph_ops import MessagePassing, scatter
from IMTSF.models.grud import causal_inputs
from IMTSF.presets import PROJECT_WINDOWS


def configs(channels=3):
    return [CRUConfig(channels=channels,state_dim=8,hidden_dim=8,num_basis=2,bandwidth=1),
            GRUDConfig(channels=channels,hidden_dim=8),HiPatchConfig(channels=channels,hidden_dim=8,n_patches=4),
            PatchGNNConfig(channels=channels,hidden_dim=8,n_patches=4,time_embedding_dim=4,node_dim=4)]


def fixture(path):
    records = []
    for i in range(12):
        times = np.arange(12,dtype=float)
        values = np.stack((np.sin(times+i),np.cos(times+i),times/5),-1).astype(np.float32)
        values[::3,1] = np.nan
        records.append((f"s{i}",f"g{i}",times,values))
    save_ragged(path,records,["a","b","c"],{})
    return RaggedData(path)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_causal_deltas_and_locf(self):
        x = torch.tensor([[[1.,0.],[0.,2.],[3.,0.],[0.,0.]]])
        t = torch.tensor([[0.,2.,5.,9.]])
        m = torch.tensor([[[1,0],[0,1],[1,0],[0,0]]],dtype=torch.bool)
        delta,last = causal_inputs(x,t,m)
        torch.testing.assert_close(delta,torch.tensor([[[0.,0.],[2.,2.],[5.,3.],[4.,7.]]]))
        torch.testing.assert_close(last,torch.tensor([[[0.,0.],[1.,0.],[1.,2.],[3.,2.]]]))

    def test_masked_mse_ignores_hidden_targets(self):
        y = torch.tensor([1.,3.],requires_grad=True)
        value = masked_mse(y,torch.tensor([2.,float("nan")]),torch.tensor([True,False]))
        self.assertEqual(float(value),1.)
        value.backward()
        torch.testing.assert_close(y.grad,torch.tensor([-2.,0.]))

    def test_native_time_patches_keep_all_observations(self):
        x = torch.arange(15.).reshape(1,5,3)
        times = torch.tensor([[0.,.01,.25,.251,1.]])
        mask = torch.ones_like(x,dtype=torch.bool);mask[:,:,2]=False
        packed,_,packed_mask = pack_patches(x,times,mask,4)
        self.assertEqual(int(packed_mask.sum()),int(mask.sum()))
        torch.testing.assert_close(packed[packed_mask.bool()].sort().values,x[mask].sort().values)

    def test_scatter_and_message_direction(self):
        x = torch.tensor([[1.,2.],[3.,4.],[5.,6.]])
        index = torch.tensor([1,0,1])
        torch.testing.assert_close(scatter(x,index,dim_size=3),torch.tensor([[3.,4.],[6.,8.],[0.,0.]]))
        class Layer(MessagePassing):
            def message(self,x_j,x_i):
                return 2*x_j+x_i
            def update(self,aggr_out,residual):
                return aggr_out+residual
        edge = torch.tensor([[0,2],[1,1]])
        expected = torch.stack([x[0],2*x[0]+2*x[2]+3*x[1],x[2]])
        torch.testing.assert_close(Layer().propagate(edge,x=x,residual=x),expected)

    def test_models_backward_singletons_and_missing_feature(self):
        for channels,batch in [(3,2),(1,1),(3,1)]:
            x = torch.randn(batch,5,channels)
            times = torch.tensor([[0.,.1,.3,.6,1.]]).expand(batch,-1)
            queries = torch.tensor([[1.1,1.5]]).expand(batch,-1)
            mask = torch.ones_like(x,dtype=torch.bool)
            if channels>1:
                mask[:,:,-1]=False
            for config in configs(channels):
                with self.subTest(config=type(config).__name__,batch=batch,channels=channels):
                    model = build_model(config)
                    output = model(x,times,mask,queries)
                    self.assertEqual(tuple(output.shape),(batch,2,channels))
                    self.assertTrue(torch.isfinite(output).all())
                    output.square().mean().backward()
                    gradients = [p.grad for p in model.parameters() if p.grad is not None]
                    self.assertTrue(gradients)
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                    self.assertTrue(any(g.abs().sum()>0 for g in gradients))

    def test_hidden_values_and_trailing_padding_do_not_change_forecast(self):
        x = torch.randn(1,3,3)
        times = torch.tensor([[0.,.4,1.]])
        mask = torch.ones_like(x,dtype=torch.bool);mask[:,:,2]=False
        q = torch.tensor([[1.2,1.6]])
        for config in configs():
            with self.subTest(model=type(config).__name__):
                model = build_model(config).eval()
                expected = model(x,times,mask,q)
                hidden = x.clone();hidden[~mask]=float("nan")
                torch.testing.assert_close(model(hidden,times,mask,q),expected)
                padded = torch.cat((hidden,torch.full((1,2,3),float("nan"))),1)
                pmask = torch.cat((mask,torch.zeros(1,2,3,dtype=torch.bool)),1)
                pt = torch.cat((times,torch.ones(1,2)),1)
                torch.testing.assert_close(model(padded,pt,pmask,q),expected,rtol=1e-5,atol=1e-5)

    def test_group_split_and_scaler_exclude_validation_test(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture(Path(directory)/"data.npz")
            split = group_split(data)
            for a,b in [("train","val"),("train","test"),("val","test")]:
                self.assertFalse(set(split[a]) & set(split[b]))
            dataset = ForecastDataset(data,split["train"],WindowConfig(6,6,"count"))
            first = Standardizer.fit(dataset)
            held = np.repeat(~np.isin(data.group_ids,split["train"]),np.diff(data.indptr))
            data.values[held] = 1e9
            second = Standardizer.fit(dataset)
            np.testing.assert_array_equal(first.mean,second.mean)
            np.testing.assert_array_equal(first.scale,second.scale)

    def test_p12_splits_at_hour24_and_keeps_native_times(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"data.npz"
            times = np.array([0.,.5,7.25,23.99,24.,25.25,36.,48.])
            x = np.arange(len(times),dtype=np.float32).reshape(-1,1)
            save_ragged(path,[("s","g",times,x)],["a"],{"dataset":"P12"})
            data = RaggedData(path)
            dataset = ForecastDataset(data,["g"],P12_WINDOW)
            self.assertEqual(dataset.windows,[(0,0,4,8)])
            np.testing.assert_array_equal(data.times,times)
            np.testing.assert_array_equal(dataset[0]["values"],x[:4])
            np.testing.assert_array_equal(dataset[0]["target"],x[4:])

    def test_p12_rejects_other_horizons_and_point_counts(self):
        preset = PROJECT_WINDOWS["P12"]
        selected = WindowConfig(**{key:preset[key] for key in ("observation","prediction","mode","stride")})
        self.assertEqual(selected,P12_WINDOW)
        validate_protocol("P12",selected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"data.npz"
            save_ragged(path,[("s","g",np.arange(49.),np.ones((49,1)))],["a"],{"dataset":"P12"})
            data = RaggedData(path)
            for rejected in [WindowConfig(48,48,"count"),WindowConfig(24,24,"count"),
                             WindowConfig(36,3,"duration-count"),WindowConfig(12,36,"duration"),
                             WindowConfig(24,24,"duration",1)]:
                with self.subTest(window=rejected):
                    with self.assertRaisesRegex(ValueError,"P12 supports only 24 hours"):
                        ForecastDataset(data,["g"],rejected)

    def test_collate_preserves_real_times_and_label_masks(self):
        a = dict(values=np.array([[1.],[2.]],np.float32),times=np.array([0.,1.],np.float32),mask=np.ones((2,1),bool),
                 target=np.array([[3.],[np.nan]],np.float32),target_mask=np.array([[1],[0]],bool),
                 query_times=np.array([1.1,1.5],np.float32),series_id="a")
        b = {**a,"values":a["values"][:1],"times":a["times"][:1],"mask":a["mask"][:1],
             "target":a["target"][:1],"target_mask":a["target_mask"][:1],"query_times":a["query_times"][:1]}
        batch = collate([a,b])
        self.assertFalse(batch["mask"][1,1].any())
        self.assertFalse(batch["target_mask"][1,1].any())
        self.assertEqual(float(batch["times"][1,-1]),0.)
        self.assertTrue(torch.isfinite(batch["target"]).all())

    def test_checkpoint_roundtrip_all_four_models(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"data.npz"
            fixture(path)
            for index,config in enumerate(configs()):
                with self.subTest(model=type(config).__name__):
                    output = Path(directory)/str(index)
                    result = train(path,config,WindowConfig(6,6,"count"),output,epochs=1,patience=1,batch_size=2,max_batches=1)
                    replay = evaluate_checkpoint(output/"best.pt",device="cpu",batch_size=2)
                    for key in ("mse","mae","smape","msmape","original_unit_smape","original_unit_msmape"):
                        self.assertAlmostEqual(result["test"][key],replay[key],places=7)
                    persisted = json.loads((output/"metrics.json").read_text())
                    self.assertEqual(persisted["test"],result["test"])
                    metadata = json.loads((output/"config.json").read_text())
                    self.assertTrue(metadata["smoke_test"])
                    self.assertEqual(metadata["selection_metric"],"validation observed-target MSE")
                    self.assertFalse(metadata["drop_last"])
                    self.assertEqual(metadata["percentage_metrics"]["msmape_epsilon"],0.1)


if __name__ == "__main__":
    unittest.main()
