import unittest

import numpy as np
import torch

from autonomous import HORIZON, PREFIX, RANDOM_EPISODES, blocks, coverage, goal_bank, random_start
from hindsight import PARALLEL, SCHEDULE, Replay, TD3, encode, histories, rewards
from models import DIM, HISTORY, Video
from train import UNROLL
from zero_demo import windows


class TestHindsight(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.video = Video().eval().requires_grad_(False)

    def test_step_accounting(self):
        self.assertEqual(PREFIX*HORIZON, 6696)
        self.assertEqual(len(SCHEDULE)*PARALLEL*HORIZON, 13392)
        self.assertEqual((PREFIX+PARALLEL*len(SCHEDULE))*HORIZON, 20088)
        self.assertEqual(RANDOM_EPISODES*HORIZON, 20088)
        self.assertEqual(sorted(set(SCHEDULE)), [3, 6, 12, 24])

    def test_goals_and_motion(self):
        rng = np.random.default_rng(70)
        s = np.repeat(np.stack([random_start(rng) for _ in range(4)])[:, None], 25, 1)
        s[1:, 3:, 2] += 140
        for ids in goal_bank(s).values():
            np.testing.assert_array_equal(ids, [1, 2, 3])
        # Rotating and translating both shapes together preserves the result.
        geo = blocks(s)
        np.testing.assert_allclose(coverage(geo, geo), 1.)
        self.assertTrue((coverage(geo[1:, 0], geo[1:, 3]) < .01).all())

    def test_offline_windows(self):
        a = windows(7, 837, 128)
        np.testing.assert_array_equal(a, windows(7, 837, 128))
        self.assertTrue((a//25 == a[:, :, :1]//25).all())
        self.assertTrue((a[:, :, -2]%25+UNROLL <= 24).all())
        gap = a[:, :, -1]-a[:, :, -2]
        self.assertTrue(((gap > 0) & (gap <= 12)).all())

    def test_history_padding(self):
        z = torch.arange(2*25*DIM).view(2, 25, DIM)
        h = histories(z)
        torch.testing.assert_close(h[1, 0], z[1, :1].expand(HISTORY, -1))
        torch.testing.assert_close(h[1, 1], z[1, [0, 0, 1]])
        torch.testing.assert_close(h[0, -1], z[0, -HISTORY:])

    def test_future_goals_reward_and_absorption(self):
        s = np.tile([200., 155., 201., 180., .2], (3, 25, 1))
        s[1:, 2:, 2] += 60
        s[1:, 5:, 2] += 60
        a = np.zeros((3, 24, 2))
        buf = Replay(7)
        buf.add(self.video, s[:1], a[:1])
        self.assertEqual(len(buf.future), 0)
        buf.add(self.video, s[1:], a[1:], s[1:, 2].copy())
        i, t, f = buf.future.T
        self.assertTrue((i >= 1).all() and (f > t).all())
        self.assertEqual(set(buf.original[:, 1]), {0, 1})
        self.assertTrue((buf.overlap[i, t, f] <= .95).all())
        self.assertTrue((buf.g[1:3, :-1, :2] == 0).all())
        torch.testing.assert_close(buf.g[1, 2], buf.g[1, -1])
        torch.testing.assert_close(buf.g[1, 2, 2:], encode(self.video, s)[1, 2, 2:])
        expected = coverage(blocks(s[i, t+1]), blocks(s[i, f]))
        np.testing.assert_allclose(buf.overlap[i, t+1, f].numpy(), expected, atol=1e-6)
        for _ in range(3):
            h, g, action, r, terminal, next_h = buf.sample()
            torch.testing.assert_close(h[:, 1:], next_h[:, :-1])
            self.assertTrue(torch.isfinite(r).all())
            self.assertTrue(terminal.any())
        r, done = rewards(torch.tensor([.6, .4, .2]), torch.tensor([.60, .17, 1.]))
        torch.testing.assert_close(r, torch.tensor([0., -.23, 1.8]))
        self.assertEqual(done.tolist(), [False, False, True])

    def test_actor_delay_and_her_only_warmup(self):
        s = np.tile([200., 155., 201., 180., .2], (2, 25, 1))
        s[:, :, 2] += np.arange(25)*3
        r = Replay(5)
        r.add(self.video, s, np.zeros((2, 24, 2)))
        agent = TD3(32, 4)
        before = [a.detach().clone() for a in agent.actor.parameters()]
        agent.learn(r, 1)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(agent.actor.parameters(), before)))
        agent.learn(r, 1)
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(agent.actor.parameters(), before)))
        self.assertTrue(all(p.grad is None for p in self.video.parameters()))


if __name__ == '__main__':
    unittest.main()
