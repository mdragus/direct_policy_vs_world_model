import importlib.util
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from experiment import check
from models import DIM, HISTORY, Video, Direct, World, cem, distance, pixels, render
from prepare import reset_at, simulator
from train import PERCENT, UNROLL, fit, hide_pusher, indices, select


class ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_nested_sources_and_no_cross_episode_windows(self):
        lengths = np.arange(11, 51)
        rows = indices(lengths, 151, 32, 42)
        np.testing.assert_array_equal(rows, indices(lengths, 151, 32, 42))
        ep = np.searchsorted(lengths.cumsum(), rows, side="right")
        self.assertTrue(np.all(ep == ep[:, :, :1]))
        t = rows[:, :, -2]
        self.assertTrue(np.all(rows[:, :, -1] > t))
        self.assertTrue(np.all(t + UNROLL < lengths.cumsum()[ep[:, :, 0]]))
        previous = np.zeros(len(lengths), dtype=bool)
        for pct in PERCENT:
            use = select(lengths, pct, 42)
            self.assertTrue(np.all(previous <= use))
            self.assertEqual(use.sum()*100, pct*len(lengths))
            self.assertTrue(np.all(use[ep[:, :, 0]].mean(1) == pct/100))
            previous = use

    def test_renderer_and_shape_are_rotation_sensitive(self):
        x = torch.tensor([[220., 180., 256., 256., 0.], [220., 180., 256., 256., np.pi]])
        centers, crop = pixels(render(x))
        torch.testing.assert_close(centers[0, :2], centers[1, :2])
        self.assertLess(centers[1, 3], centers[0, 3])
        self.assertGreater((crop[0]-crop[1]).abs().mean().item(), .1)

    def test_pusher_location_cannot_leak_into_block_only_goals(self):
        states = torch.tensor([[220., 180., 256., 256., .45], [395., 304., 256., 256., .45]])
        z = Video().encode(*pixels(render(states)))
        self.assertFalse(torch.equal(z[0, :2], z[1, :2]))
        torch.testing.assert_close(*hide_pusher(z).unbind())
        torch.testing.assert_close(distance(z[0], z[1], 0.), torch.tensor(0.), atol=1e-6, rtol=0)

    def test_pretraining_and_planner(self):
        torch.manual_seed(2)
        video = Video()
        x = torch.rand(24, 5)*128 + 150
        c, m = pixels(render(x))
        loss = video.loss(c.reshape(6, 4, -1), m.reshape(6, 4, -1))
        loss.backward()
        self.assertGreater(video.encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(video.future[0].weight.grad.abs().sum().item(), 0)
        z = video.encode(c, m).detach().reshape(8, 3, DIM)
        world = World(32)
        def plan():
            return cem(world, z, z[:, -1], 16, 4, 2, torch.Generator().manual_seed(74))
        a = plan()
        torch.testing.assert_close(a, plan())
        self.assertEqual(tuple(a.shape), (8, 2))
        self.assertTrue(torch.isfinite(a).all())
        self.assertLessEqual(float(a.abs().max()), 2.)

    def test_unused_source_cannot_influence_either_head(self):
        lengths = np.full(8, 14)
        n = lengths.sum()
        z, a = torch.randn(n, DIM), torch.rand(n, 2)
        bad = (z*float("nan"), a*float("nan"))
        ix = torch.tensor(indices(lengths, 3, 8, 4))
        reference = fit([(z, a), (z, a)], lengths, select(lengths, 0, 4), ix, 32, 4)
        for pct, sources in [(0, [(z, a), bad]), (100, [bad, (z, a)])]:
            trained = fit(sources, lengths, select(lengths, pct, 4), ix, 32, 4)
            for model, expected in zip(trained[:2], reference[:2]):
                for p, q in zip(model.parameters(), expected.parameters()):
                    torch.testing.assert_close(p, q)

    def test_heads_have_similar_capacity(self):
        counts = [sum(p.numel() for p in m.parameters()) for m in (Direct(192), World(192))]
        self.assertLess(abs(counts[0]/counts[1]-1), .001)

    def test_simple_dynamics_cem_beats_doing_nothing(self):
        class Move(torch.nn.Module):
            def forward(self, history, action):
                result = history[..., -1, :].clone()
                result[..., 2:4] += action
                return result
        history = torch.zeros(8, HISTORY, DIM)
        goal = torch.zeros(8, DIM)
        goal[:, 2] = 1.
        action = cem(Move(), history, goal, 64, 1, 3, torch.Generator().manual_seed(7))
        self.assertLess((action-goal[:, 2:4]).norm(dim=-1).mean().item(), .1)

    @unittest.skipUnless(importlib.util.find_spec("gym_pusht"), "requires gym-pusht")
    def test_replay_and_prepared_data(self):
        path = Path(os.environ.get("PUSHT_PAIRS", "data/pairs.npz"))
        if not path.is_file():
            self.skipTest("requires prepared pairs.npz")
        with np.load(path, allow_pickle=False) as file:
            data = dict(file)
        check(data)
        env = simulator()
        for start, goal, witness in zip(data["starts"], data["goals"], data["witness"]):
            reset_at(env, start)
            env.goal_pose = goal[2:].astype(float)
            self.assertLess(env._get_coverage(), .55)
            for action in witness:
                state, _, _, _, info = env.step(action)
            np.testing.assert_allclose(state, goal, atol=1e-4)
            self.assertGreater(info["coverage"], .999)
        env.close()


if __name__ == "__main__":
    unittest.main()
