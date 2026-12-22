import unittest

import torch

from chunks import AttentionPolicy, Controller, MLPPolicy, fit, objective, windows


class ChunkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.obs = torch.randn(2, 13, 6)
        self.obs[..., 4:] = torch.tensor([0., 1.])
        self.a = torch.randn(2, 12, 2)
        self.pairs = torch.tensor([[0, 0, 2], [0, 1, 12], [1, 10, 12]])
        self.data = windows(self.obs, self.a, self.pairs)

    def test_mask_and_history(self):
        x, y, valid = self.data
        self.assertEqual(valid.sum(1).tolist(), [2, 10, 2])
        torch.testing.assert_close(x[0, 4:16], torch.zeros(12))
        torch.testing.assert_close(y[1], self.a[0, 1:11])
        torch.testing.assert_close(y[2, :2], self.a[1, 10:12])
        torch.testing.assert_close(y[~valid], torch.zeros_like(y[~valid]))
        model = AttentionPolicy(10)
        err = objective(model, x, y, valid)
        y[~valid] = 123.
        torch.testing.assert_close(err, objective(model, x, y, valid))
        err.backward()
        self.assertTrue((model.queries.grad.norm(dim=-1) > 0).all())
        self.assertGreater(model.cross.in_proj_weight.grad.norm().item(), 0.)

    def test_no_future_leak(self):
        altered = self.obs.clone()
        altered[0, 1:] += 1.
        altered[0, 2, 2:] = self.obs[0, 2, 2:]
        x, _, _ = windows(altered, self.a, self.pairs)
        torch.testing.assert_close(x[0], self.data[0][0])

    def test_initial_rotation_and_cache(self):
        self.obs[0, 0, 4:] = torch.tensor([1., 0.])
        x, y, _ = windows(self.obs, self.a, self.pairs)
        ctl = Controller(MLPPolicy(10), 10)
        hist = self.obs[:1, :1].expand(-1, 3, -1)
        goal = self.obs[:1, 2]
        calls = []
        ctl.model.register_forward_hook(lambda *args: calls.append(1))
        ctl(hist, goal)
        local, world, basis = ctl.first
        torch.testing.assert_close(y[0, :2] @ basis[0].T, self.a[0, :2])
        torch.testing.assert_close(local, ctl.model.net(x[:1]).reshape(1, 10, 2))
        for t in range(1, 24):
            step = ctl(self.obs[:1, 1:4], goal)
            if t < 10:
                torch.testing.assert_close(step, world[:, t])
        self.assertEqual(len(calls), 3)

    def test_control_and_fit(self):
        x, y, valid = self.data
        for k in (1, 10):
            for cls in (AttentionPolicy, MLPPolicy):
                model = fit(cls(k), self.data, torch.tensor([[0, 1, 2]]))
                self.assertEqual(model(x).shape, (3, k, 2))
                if k == 1:
                    hold = x.clone()
                    hold[:, -4:] = 0.
                    expected = (model(x)-y[:, :1]).square().mean()+.75*model(hold).square().mean()
                    torch.testing.assert_close(objective(model, x, y, valid), expected)
