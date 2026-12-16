"""Uncertainty-weighted CoLoss preserves the two original objective terms."""

import math
import unittest

import torch

from IMTSF.losses import ForecastLoss, LossConfig


class AdaptiveCoLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_initial_objective_prediction_and_weight_gradients(self):
        torch.manual_seed(2026)
        pred = torch.randn(2,6,3,requires_grad=True)
        target = torch.randn_like(pred)
        mask = torch.ones_like(pred,dtype=torch.bool)
        times = torch.arange(6.).expand(2,-1)
        criterion = ForecastLoss(LossConfig("coloss",loss_patch_len=2,num_pairs="max",time_unit=1.))
        actual,components = criterion(pred,target,mask,times)
        residual = (pred-target).unfold(1,2,2).reshape(2,-1,2)
        pairs = [(residual[:,i]-residual[:,j]).abs() for i in range(9) for j in range(i+1,9) if i%3!=j%3]
        patch = torch.stack(pairs).mean()
        mse = (pred-target).square().mean()
        original_weighted = .4*mse+.6*patch
        expected = original_weighted-math.log(.4)-math.log(.6)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(components["patch_difference_mae"],patch)
        ag = torch.autograd.grad(actual,(pred,criterion.log_var_mse,criterion.log_var_patch),retain_graph=True)
        pg, = torch.autograd.grad(original_weighted,pred)
        torch.testing.assert_close(ag[0],pg)
        torch.testing.assert_close(ag[1],1-.4*mse.detach())
        torch.testing.assert_close(ag[2],1-.6*patch.detach())

    def test_both_weights_learn_and_state_restores(self):
        torch.manual_seed(2026)
        criterion = ForecastLoss(LossConfig("coloss",loss_patch_len=2,num_pairs="max",time_unit=1.))
        initial = criterion.parameter_summary()
        self.assertAlmostEqual(initial["mse_weight"],.4,places=6)
        self.assertAlmostEqual(initial["patch_weight"],.6,places=6)
        optimizer = torch.optim.Adam(criterion.parameters(),lr=.001)
        pred,target = torch.randn(2,6,3),torch.randn(2,6,3)
        args = (pred,target,torch.ones_like(pred,dtype=torch.bool),torch.arange(6.).expand(2,-1))
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss,_ = criterion(*args)
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad) for p in criterion.parameters()))
            optimizer.step()
        final = criterion.parameter_summary()
        for key in ("mse_weight","patch_weight"):
            self.assertGreater(final[key],0.)
            self.assertNotEqual(final[key],initial[key])
        self.assertEqual(len(optimizer.state),2)
        replay = ForecastLoss(criterion.config)
        replay.load_state_dict(criterion.state_dict(),strict=True)
        self.assertEqual(replay.parameter_summary(),final)
        torch.testing.assert_close(replay(*args)[0],criterion(*args)[0])

    def test_no_pairs_skip_structural_weight_even_with_adam_momentum(self):
        criterion = ForecastLoss(LossConfig("coloss",loss_patch_len=2,num_pairs="max",time_unit=1.))
        optimizer = torch.optim.Adam(criterion.parameters(),lr=.001)
        pred = torch.tensor([[[1.,3.],[2.,5.],[4.,7.]]])
        target = torch.zeros_like(pred)
        times = torch.arange(3.)[None]
        mask = torch.ones_like(pred,dtype=torch.bool)
        loss,_ = criterion(pred,target,mask,times)
        loss.backward();optimizer.step()
        previous = criterion.log_var_patch.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        mask[:,:,1] = False
        pred = pred.clone().requires_grad_()
        target[:,:,1] = float("nan")
        with torch.no_grad():pred[:,:,1] = float("nan")
        loss,_ = criterion(pred,target,mask,times)
        theta = criterion.log_var_mse.clamp(-10,10)
        mse = (pred[mask]-target[mask]).square().mean()
        torch.testing.assert_close(loss,torch.exp(-theta)*mse+theta)
        loss.backward()
        self.assertIsNone(criterion.log_var_patch.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(float(pred.grad[~mask].abs().sum()),0.)
        optimizer.step()
        torch.testing.assert_close(criterion.log_var_patch,previous,rtol=0,atol=0)

    def test_weight_bounds_and_positive_initialization(self):
        for options in [dict(cv_alpha=0),dict(cv_beta=0),dict(cv_alpha=float("inf"))]:
            with self.subTest(options=options),self.assertRaises(ValueError):
                LossConfig("coloss",**options)
        criterion = ForecastLoss(LossConfig("coloss",time_unit=1.))
        with torch.no_grad():
            criterion.log_var_mse.fill_(-12)
            criterion.log_var_patch.fill_(12)
        summary = criterion.parameter_summary()
        self.assertEqual(summary["log_var_mse"],-10.)
        self.assertEqual(summary["log_var_patch"],10.)
        self.assertGreater(summary["mse_weight"],0.)
        self.assertGreater(summary["patch_weight"],0.)


if __name__ == "__main__":
    unittest.main()
