"""Compare batched GRU-D to the original per-sample execution, including gradients."""

import copy
import unittest

import torch

from IMTSF.models.grud import GRUDConfig, GRUDForecaster, causal_inputs
from IMTSF.models.common import check_inputs


def loop_causal_inputs(values, times, mask):
    last = torch.zeros_like(values[:, 0])
    last_time = times[:, :1].expand_as(last).clone()
    deltas, carried = [], []
    for step in range(values.shape[1]):
        deltas.append(times[:, step, None] - last_time)
        carried.append(last)
        last = torch.where(mask[:, step], values[:, step], last)
        last_time = torch.where(mask[:, step], times[:, step, None], last_time)
    return torch.stack(deltas, 1), torch.stack(carried, 1)


def serial_forecast(model, values, times, mask, query_times):
    """Literal reference for the pre-optimization wrapper and GRU-D cell."""
    values, times, mask, query_times = check_inputs(values, times, mask, query_times, model.config.channels)
    outputs = []
    for index in range(len(values)):
        rows = mask[index].any(-1)
        x, t, m = values[index:index+1, rows], times[index:index+1, rows], mask[index:index+1, rows]
        q = query_times[index:index+1]
        future = x.new_zeros(1, q.shape[1], x.shape[-1])
        x = torch.cat((x, future), 1)
        m = torch.cat((m, torch.zeros_like(future, dtype=torch.bool)), 1)
        t = torch.cat((t, q), 1)
        deltas, carried = loop_causal_inputs(x, t, m)
        hidden = x.new_zeros(1, model.config.hidden_dim)
        representations = []
        for step in range(x.shape[1]):
            observed = m[:, step].to(x.dtype)
            gamma_h = model.backbone.temp_decay_h(deltas[:, step])
            gamma_x = model.backbone.temp_decay_x(deltas[:, step])
            hidden = hidden * gamma_h
            representations.append(hidden)
            filled = gamma_x * carried[:, step] + (1 - gamma_x) * model.empirical_mean
            replaced = observed * x[:, step] + (1 - observed) * filled
            hidden = model.backbone.rnn_cell(torch.cat((replaced, hidden, observed), 1), hidden)
        outputs.append(model.output_projection(torch.stack(representations, 1)[:, -q.shape[1]:]))
    return torch.cat(outputs, 0)


def ragged_fixture(dtype=torch.float64):
    generator = torch.Generator().manual_seed(2026)
    values = torch.randn(4, 8, 3, generator=generator, dtype=dtype)
    times = torch.tensor([[0., .1, .3, .4, .6, .7, 1., 1.]] * 4, dtype=dtype)
    mask = torch.rand(4, 8, 3, generator=generator) > .4
    mask[:, :, 2] = False  # A feature never observed in any history.
    mask[0, 3] = False     # Interior empty row.
    mask[1, 3:] = False    # Shorter history.
    mask[2] = False
    mask[2, 1, 0] = True   # Singleton history with leading empty row.
    mask[3, :2] = False
    mask[0, 0, 0] = mask[1, 0, 0] = mask[3, 2, 0] = True
    values[~mask] = float("nan")
    queries = torch.tensor([[1.1, 1.4, 1.8], [1.2, 1.2, 1.2],
                            [1.05, 1.3, 2.], [1., 1.5, 2.2]], dtype=dtype)
    return values, times, mask, queries


class GRUDBatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_causal_scan_matches_loop_and_input_gradients(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                torch.manual_seed(2026)
                x = torch.randn(3, 7, 4, dtype=dtype, requires_grad=True)
                t = torch.rand(3, 7, dtype=dtype).cumsum(1).requires_grad_()
                mask = torch.rand(3, 7, 4) > .5
                mask[:, :, -1] = False
                actual = causal_inputs(x, t, mask)
                expected = loop_causal_inputs(x, t, mask)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                weights = [torch.randn_like(a) for a in actual]
                ag = torch.autograd.grad(sum((a*w).sum() for a, w in zip(actual, weights)), (x, t))
                eg = torch.autograd.grad(sum((a*w).sum() for a, w in zip(expected, weights)), (x, t))
                for a, b in zip(ag, eg):
                    torch.testing.assert_close(a, b)

    def test_ragged_outputs_input_and_parameter_gradients_match_serial(self):
        for dtype in (torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                torch.manual_seed(2026)
                model = GRUDForecaster(GRUDConfig(channels=3, hidden_dim=7)).to(dtype)
                reference = copy.deepcopy(model)
                x, t, m, q = ragged_fixture(dtype)
                ax, at, aq = [v.clone().requires_grad_() for v in (x, t, q)]
                ex, et, eq = [v.clone().requires_grad_() for v in (x, t, q)]
                actual = model(ax, at, m, aq)
                expected = serial_forecast(reference, ex, et, m, eq)
                tol = dict(rtol=2e-5, atol=2e-6) if dtype == torch.float32 else dict(rtol=1e-11, atol=1e-12)
                torch.testing.assert_close(actual, expected, **tol)
                weights = torch.randn_like(actual)
                (actual * weights).sum().backward()
                (expected * weights).sum().backward()
                for a, b in ((ax, ex), (at, et), (aq, eq)):
                    torch.testing.assert_close(a.grad, b.grad, **tol)
                torch.testing.assert_close(ax.grad[~m], torch.zeros_like(ax.grad[~m]), rtol=0, atol=0)
                for (name, a), (_, b) in zip(model.named_parameters(), reference.named_parameters()):
                    self.assertIsNotNone(a.grad, name)
                    torch.testing.assert_close(a.grad, b.grad, **tol)

    def test_batch_membership_padding_and_single_channel(self):
        for channels in (1, 3):
            with self.subTest(channels=channels):
                torch.manual_seed(2026)
                model = GRUDForecaster(GRUDConfig(channels=channels, hidden_dim=7)).double()
                x, t, m, q = ragged_fixture()
                x, m = x[:, :, :channels], m[:, :, :channels]
                actual = model(x, t, m, q)
                for i in range(len(x)):
                    torch.testing.assert_close(actual[i:i+1], model(x[i:i+1], t[i:i+1], m[i:i+1], q[i:i+1]))
                padded_x = torch.cat((x, torch.full((4, 3, channels), float("nan"), dtype=x.dtype)), 1)
                padded_m = torch.cat((m, torch.zeros(4, 3, channels, dtype=torch.bool)), 1)
                padded_t = torch.cat((t, t[:, -1:].expand(-1, 3)), 1)
                torch.testing.assert_close(actual, model(padded_x, padded_t, padded_m, q))

    def test_checkpoint_and_adam_step_match_serial(self):
        torch.manual_seed(2026)
        model = GRUDForecaster(GRUDConfig(channels=3, hidden_dim=7)).double()
        reference = copy.deepcopy(model)
        model.load_state_dict(reference.state_dict(), strict=True)
        actual_optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        expected_optimizer = torch.optim.Adam(reference.parameters(), lr=.001)
        args = ragged_fixture()
        for _ in range(2):
            actual_optimizer.zero_grad(set_to_none=True)
            expected_optimizer.zero_grad(set_to_none=True)
            model(*args).square().sum().backward()
            serial_forecast(reference, *args).square().sum().backward()
            actual_optimizer.step()
            expected_optimizer.step()
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, reference.state_dict()[name], rtol=1e-10, atol=1e-11)
        loaded = GRUDForecaster(model.config).double()
        loaded.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(loaded(*args), reference(*args))

    def test_empty_history_rejected(self):
        model = GRUDForecaster(GRUDConfig(channels=3))
        x, t, m, q = ragged_fixture(torch.float32)
        m[1] = False
        with self.assertRaisesRegex(ValueError, "at least one historical observation"):
            model(x, t, m, q)


if __name__ == "__main__":
    unittest.main()
