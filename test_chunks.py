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

    def test_causal_prefix_and_teacher_shift(self):
        model = AttentionPolicy(10, causal=True).eval()
        x, y, valid = self.data
        for j in (0, 4, 8):
            altered = y.clone()
            altered[:, j:] += 3.
            torch.testing.assert_close(model.decode(x, altered)[:, :j+1],
                                       model.decode(x, y)[:, :j+1])
        with torch.no_grad():
            plan = model(x)
            torch.testing.assert_close(model.decode(x, plan), plan)
            torch.testing.assert_close(model.generate(x, 2), plan[:, :2])
        objective(model, x, y, valid).backward()
        self.assertGreater(model.previous.weight.grad.norm().item(), 0.)

    def test_reflection_geometry(self):
        from chunks import mirror
        torch.manual_seed(89)
        self.obs[..., 4:] = torch.nn.functional.normalize(torch.randn_like(self.obs[..., 4:]), dim=-1)
        x, y, valid = windows(self.obs, self.a, self.pairs)
        # Mirror the underlying visual scene in world coordinates, including orientation.
        scene = self.obs.clone()
        scene[..., ::2].neg_()
        commands = self.a.clone()
        commands[..., 0].neg_()
        expected = windows(scene, commands, self.pairs)
        mx, my = mirror(x, y)
        torch.testing.assert_close((mx, my, valid), expected)
        torch.testing.assert_close(mirror(mx, my), (x, y))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA graph test')
    def test_graph_matches_eager(self):
        from autoregressive import graph_fit
        import copy
        model = AttentionPolicy(10, causal=True)
        ids = torch.randint(0, 3, (12, 8), device='cuda')
        data = tuple(a.cuda() for a in self.data)
        trained = fit(copy.deepcopy(model), data, ids)
        fast = graph_fit(model, data, ids)
        for (name, a), b in zip(trained.named_parameters(), fast.parameters()):
            if name.endswith('in_proj_bias'):
                # An additive key bias shifts every logit by the same amount.
                # Its true gradient is zero, and Adam can amplify roundoff here.
                q, key, v = a.chunk(3)
                q2, key2, v2 = b.chunk(3)
                torch.testing.assert_close(key, key2, atol=1e-4, rtol=0)
                a, b = torch.cat((q, v)), torch.cat((q2, v2))
            torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-4)
        with torch.no_grad():
            torch.testing.assert_close(trained(self.data[0]), fast(self.data[0]),
                                       atol=2e-6, rtol=1e-5)

    def test_synthetic_targets_do_not_read_replay_actions(self):
        from distill_chunks import synthesize
        teacher = AttentionPolicy(10).eval()
        x, y, valid = self.data
        pred = synthesize(teacher, self.data, block=1)
        torch.testing.assert_close(pred, synthesize(teacher, (x, y+70, valid)))
        torch.testing.assert_close(pred[valid], teacher(x)[valid])
        self.assertEqual(pred[~valid].abs().sum(), 0.)
