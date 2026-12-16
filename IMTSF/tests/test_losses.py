import json
import random
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from IMTSF.data import ForecastDataset, WindowConfig, collate, group_split
from IMTSF.engine import train, test as test_checkpoint
from IMTSF.losses import LossConfig, ForecastLoss, continuous_ema, training_time_unit, decomposition_time_unit, time_patch_difference
from IMTSF.tests.test_pipeline import configs, fixture


def matrix_ema(values, mask, times, tau):
    """Independent compact-matrix reference, journal Algorithm 1, steps 9-16."""
    result = torch.zeros_like(values)
    for b in range(values.shape[0]):
        for c in range(values.shape[-1]):
            indices = mask[b, :, c].nonzero().flatten()
            if not len(indices):
                continue
            t = times[b, indices]
            scale = tau[c] if tau.ndim else tau
            dt = torch.cat((t[:1]*0, t.diff()))
            alpha = torch.where(torch.arange(len(t)) == 0, 1., -torch.expm1(-dt/scale))
            delta = (t[:, None]-t[None, :]).clamp_min(0)
            weights = alpha[None, :] * torch.exp(-delta/scale) * torch.tril(torch.ones(len(t), len(t)))
            compact = weights @ values[b, indices, c]
            last = torch.searchsorted(indices, torch.arange(values.shape[1]), right=True)-1
            result[b, :, c] = torch.where(last >= 0, compact[last.clamp_min(0)], 0.)
    return result


class LossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_invalid_options(self):
        for options in [dict(name="other"),dict(db_tau_init=0),dict(db_tau_init=float("nan")),
                        dict(cv_alpha=-1),dict(cv_alpha=0,cv_beta=0),
                        dict(loss_patch_len=0),dict(num_pairs="0"),dict(time_unit=float("nan"))]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                LossConfig(**options)

    def test_continuous_ema_matches_matrix_with_missing_channels_and_gradients(self):
        x = torch.randn(2, 5, 3, requires_grad=True)
        mask = torch.tensor([[[1,0,0],[0,1,0],[1,1,0],[0,0,0],[1,1,0]]]*2, dtype=torch.bool)
        times = torch.tensor([[0., .2, 1., 1.5, 3.]]*2)
        tau = torch.tensor([.5, 1., 2.], requires_grad=True)
        actual = continuous_ema(x, mask, times, tau)
        expected = matrix_ema(x, mask, times, tau)
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual.square().sum(), (x,tau), retain_graph=True)
        expected_grad = torch.autograd.grad(expected.square().sum(), (x,tau))
        for a,b in zip(actual_grad,expected_grad):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)

    def test_adaptive_dbloss_matches_paper_matrix_objective_and_gradients(self):
        torch.manual_seed(2026)
        pred = torch.randn(2,5,3,requires_grad=True)
        target = torch.randn_like(pred)
        mask = torch.ones_like(pred,dtype=torch.bool); mask[:,1,0]=False;mask[:,2,1]=False
        times = torch.tensor([[0.,.04,.1,.16,.3]]*2)
        criterion = ForecastLoss(LossConfig("dbloss",time_unit=1.),channels=3)
        with torch.no_grad():
            criterion.log_var_season.copy_(torch.tensor([-.2,.1,.3]))
            criterion.log_var_trend.copy_(torch.tensor([.2,-.1,.4]))
        actual,_ = criterion(pred,target,mask,times)
        tau = torch.logaddexp(torch.zeros_like(criterion.raw_tau),criterion.raw_tau)+1e-4
        pt = matrix_ema(pred,torch.ones_like(mask),times,tau)
        yt = matrix_ema(target,mask,times,tau)
        difference = torch.where(mask,pt-yt,0.)
        residual = torch.where(mask,pred-target,0.)-difference
        counts = mask.sum((0,1))
        seasonal = residual.square().sum((0,1))/counts
        trend = difference.abs().sum((0,1))/counts
        s,t = criterion.log_var_season,criterion.log_var_trend
        expected = (torch.exp(-s)*seasonal+s+torch.exp(-t)*trend+t).mean()
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        variables = (pred,*criterion.parameters())
        ag = torch.autograd.grad(actual,variables,retain_graph=True)
        eg = torch.autograd.grad(expected,variables)
        for a,b in zip(ag,eg):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)
        self.assertGreater(float(ag[1].abs().sum()),0.)

    def test_unobserved_channels_have_no_uncertainty_or_tau_gradient(self):
        pred = torch.randn(2,5,3,requires_grad=True)
        target = torch.randn_like(pred)
        mask = torch.ones_like(pred,dtype=torch.bool);mask[:,:,-1]=False
        target[~mask]=float("nan")
        criterion = ForecastLoss(LossConfig("dbloss",time_unit=1.),channels=3)
        with torch.no_grad():
            criterion.log_var_season[-1]=.7;criterion.log_var_trend[-1]=-.4
        loss,_ = criterion(pred,target,mask,torch.arange(5.).expand(2,-1))
        loss.backward()
        for parameter in criterion.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertEqual(float(parameter.grad[-1]),0.)
        self.assertEqual(float(pred.grad[~mask].abs().sum()),0.)

    def test_positive_tau_and_uncertainty_clamp(self):
        criterion = ForecastLoss(LossConfig("dbloss",db_tau_init=1000.,time_unit=2.),channels=2)
        with torch.no_grad():
            criterion.log_var_season.copy_(torch.tensor([-12.,12.]))
        summary = criterion.parameter_summary()
        self.assertTrue(all(t>0 for t in summary["tau_reference_intervals"]))
        self.assertEqual(summary["log_var_season"],[-10.,10.])
        for native,reference in zip(summary["tau_native_units"],summary["tau_reference_intervals"]):
            self.assertAlmostEqual(native,2*reference)
        with self.assertRaisesRegex(ValueError,"channel count"):
            ForecastLoss(LossConfig("dbloss",time_unit=1.))

    def test_coloss_matches_full_regular_patch_pairs(self):
        pred = torch.randn(2,6,3,requires_grad=True)
        target = torch.randn_like(pred)
        residual = (pred-target).unfold(1,2,2).reshape(2,-1,2)
        terms = [(residual[:,i]-residual[:,j]).abs() for i in range(9) for j in range(i+1,9) if i%3!=j%3]
        expected = torch.stack(terms).mean()
        actual = time_patch_difference(pred-target,torch.ones_like(pred,dtype=torch.bool),
                                       torch.arange(6.).expand(2,-1),2,"max",1.)
        torch.testing.assert_close(actual,expected)

    def test_coloss_bins_by_physical_time_and_averages_collisions(self):
        pred = torch.tensor([[[1.,2.],[3.,4.],[5.,8.],[7.,9.],[11.,13.]]],requires_grad=True)
        loss = time_patch_difference(pred,torch.ones_like(pred,dtype=torch.bool),
                                     torch.tensor([[0.,.25,1.,2.,3.]]),2,"max",1.)
        self.assertAlmostEqual(float(loss),3.75)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        torch.testing.assert_close(pred.grad[:,0],pred.grad[:,1])

    def test_sampled_patch_pairs_are_reproducible_and_cover_small_populations(self):
        pred = torch.randn(1,6,3,requires_grad=True)
        target = torch.randn_like(pred)
        mask = torch.ones_like(pred,dtype=torch.bool)
        times = torch.arange(6.)[None]
        def patch(pairs):
            return time_patch_difference(pred-target,mask,times,2,pairs,1.)
        full = patch("max")
        all_sampled = patch("10000")
        torch.testing.assert_close(full,all_sampled)
        random.seed(23); first = patch("3")
        random.seed(23); second = patch("3")
        torch.testing.assert_close(first,second)
        second.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_padding_and_unknown_targets_never_contribute(self):
        p = torch.randn(1,4,2)
        y = torch.randn_like(p)
        mask = torch.ones_like(p,dtype=torch.bool); mask[:,1,0]=False
        y[~mask] = float("nan")
        times = torch.tensor([[0.,.2,1.,2.]])
        for name in ("dbloss","coloss"):
            with self.subTest(loss=name):
                c = ForecastLoss(LossConfig(name,num_pairs="max",time_unit=1.),channels=2)
                value,_ = c(p,y,mask,times,torch.ones(1,4,dtype=torch.bool))
                pp = torch.cat((p,torch.full((1,2,2),float("nan"))),1).requires_grad_()
                yy = torch.cat((y,torch.full((1,2,2),float("nan"))),1)
                mm = torch.cat((mask,torch.zeros(1,2,2,dtype=torch.bool)),1)
                tt = torch.cat((times,torch.tensor([[2.,2.]])),1)
                vv = torch.tensor([[1,1,1,1,0,0]],dtype=torch.bool)
                padded,_ = c(pp,yy,mm,tt,vv)
                torch.testing.assert_close(padded,value)
                padded.backward()
                self.assertTrue(torch.isfinite(pp.grad).all())
                self.assertEqual(float(pp.grad[:,4:].abs().sum()),0.)

    def test_time_reference_and_forecast_offsets_use_training_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture(Path(directory)/"data.npz")
            split = group_split(data,2026)
            dataset = ForecastDataset(data,split["train"],WindowConfig(6,6,"count"))
            before,_ = training_time_unit(dataset)
            held = np.repeat(~np.isin(data.group_ids,split["train"]),np.diff(data.indptr))
            data.times[held] *= 100
            after,_ = training_time_unit(dataset)
            self.assertEqual(before,after)
            batch = collate([dataset[0]])
            torch.testing.assert_close(batch["loss_times"],torch.arange(6.)[None])
            self.assertTrue(batch["query_valid"].all())

    def test_adaptive_time_scale_uses_context_not_sampling_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            data = fixture(Path(directory)/"data.npz")
            split = group_split(data,2026)
            duration = ForecastDataset(data,split["train"],WindowConfig(6,6,"duration"))
            self.assertEqual(decomposition_time_unit(duration)[0],6.)
            count = ForecastDataset(data,split["train"],WindowConfig(6,6,"count"))
            before,_ = decomposition_time_unit(count)
            self.assertEqual(before,5.)
            held = np.repeat(~np.isin(data.group_ids,split["train"]),np.diff(data.indptr))
            data.times[held] *= 100
            self.assertEqual(decomposition_time_unit(count)[0],before)

    def test_ema_tau_gradient_survives_large_gap(self):
        tau = torch.tensor(.2,requires_grad=True)
        values = torch.tensor([[[1.],[2.]]])
        result = continuous_ema(values,torch.ones_like(values,dtype=torch.bool),torch.tensor([[0.,4.]]),tau)
        result.sum().backward()
        self.assertTrue(torch.isfinite(tau.grad))
        self.assertNotEqual(float(tau.grad),0.)

    def test_all_models_train_select_by_mse_and_restore_loss_state(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)/"data.npz"
            fixture(data)
            for i,config in enumerate(configs()):
                for name in ("dbloss","coloss"):
                    with self.subTest(model=type(config).__name__,loss=name):
                        path = Path(directory)/(str(i)+name)
                        result = train(data,config,WindowConfig(6,6,"count"),path,epochs=1,patience=1,batch_size=2,
                                       max_batches=1,loss_config=LossConfig(name,loss_patch_len=2,num_pairs="max"))
                        replay = test_checkpoint(path/"best.pt",batch_size=2)
                        for key in ("mse","mae","smape","msmape"):
                            self.assertAlmostEqual(result["test"][key],replay[key],places=7)
                        checkpoint = torch.load(path/"best.pt",map_location="cpu")
                        metadata = checkpoint["metadata"]
                        history = json.loads((path/"history.json").read_text())
                        self.assertEqual(metadata["loss_config"]["name"],name)
                        self.assertEqual(result["val_mse"],history[0]["val_mse"])
                        self.assertEqual(metadata["selection_metric"],"validation observed-target MSE")
                        if name == "dbloss":
                            channels = len(metadata["columns"])
                            self.assertEqual(metadata["trainable_loss_parameters"],3*channels)
                            self.assertEqual(set(checkpoint["loss_state_dict"]),
                                             {"raw_tau","log_var_season","log_var_trend"})
                            restored = ForecastLoss(LossConfig(**metadata["loss_config"]),channels=channels)
                            restored.load_state_dict(checkpoint["loss_state_dict"],strict=True)
                            self.assertEqual(restored.parameter_summary(),result["loss_parameters"])
                            self.assertEqual(json.loads((path/"loss_parameters.json").read_text())["epoch"],result["best_epoch"])
                            self.assertNotEqual(result["loss_parameters"]["tau_reference_intervals"],
                                                metadata["initial_loss_parameters"]["tau_reference_intervals"])
                        else:
                            self.assertEqual(metadata["trainable_loss_parameters"],2)
                            self.assertEqual(set(checkpoint["loss_state_dict"]),{"log_var_mse","log_var_patch"})
                            restored = ForecastLoss(LossConfig(**metadata["loss_config"]))
                            restored.load_state_dict(checkpoint["loss_state_dict"],strict=True)
                            self.assertEqual(restored.parameter_summary(),result["loss_parameters"])
                            for key in ("mse_weight","patch_weight"):
                                self.assertNotEqual(result["loss_parameters"][key],metadata["initial_loss_parameters"][key])
                            saved = json.loads((path/"loss_parameters.json").read_text())
                            self.assertEqual(saved["epoch"],result["best_epoch"])
                            self.assertEqual(saved["mse_weight"],result["loss_parameters"]["mse_weight"])


if __name__ == "__main__":
    unittest.main()
