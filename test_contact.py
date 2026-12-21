import unittest

import numpy as np
import torch

from autonomous import HORIZON, PREFIX, RANDOM_EPISODES, random_start
from body_frame import Framed, stem_basis
from contact_data import strike
from contact_runs import focused, useful
from hindsight import PARALLEL, SCHEDULE, Replay, TD3
from models import DIM, Video


class ExplorationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)

    def test_strike_limits(self):
        rng = np.random.default_rng(21)
        for _ in range(12):
            start = random_start(rng)
            moves = strike(start, rng)
            speed = np.linalg.norm(moves, axis=-1)
            self.assertEqual(moves.shape, (12, 2))
            self.assertTrue(np.isfinite(speed).all())
            self.assertGreater(speed[0], 20)
            self.assertLessEqual(speed.max(), 64.01)
            self.assertLess((moves@moves[0]).min(), 0)

    def test_change_filter_reads_only_the_block(self):
        z = torch.zeros(4, 25, DIM)
        z[:, :, :2] = torch.randn(4, 25, 2)
        self.assertFalse(len(useful(z)))
        z[2, 15:, 2] = .25
        episode, time, goal = useful(z).T
        self.assertTrue(len(time))
        self.assertTrue((episode == 2).all())
        self.assertTrue(((time < 15) & (goal >= 15) & (goal-time <= 12)).all())
        self.assertTrue((time <= 21).all())

    def test_stop_loss_updates_head(self):
        z = torch.rand(4, 25, DIM)
        a = torch.rand(4, 24, 2)
        ctrl, hold = [focused(z, a, 12, 4, stop) for stop in (False, True)]
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(ctrl.parameters(), hold.parameters())))
        self.assertTrue(torch.isfinite(hold(z[:, :3], z[:, 3])).all())

    def test_visual_stem_and_reference_frame(self):
        from models import pixels, render
        angle = torch.linspace(-np.pi, np.pi, 91)
        pose = torch.full((len(angle), 5), 256.)
        pose[:, 4] = angle
        _, mask = pixels(render(pose))
        direction = torch.nn.functional.normalize(mask @ stem_basis(), dim=-1)
        true = torch.stack((-angle.sin(), angle.cos()), dim=-1)
        self.assertGreater(float((direction*true).sum(-1).mean()), .99)
        x = torch.rand(16, 4, 6)
        x[:, :, 4:] = direction[:16, None]
        model = Framed(Video(), rotate=True)
        ref = model.predict(x[:, :3], x[:, 3])
        rotation = torch.tensor([[0., 1.], [-1., 0.]])
        turned = (x.reshape(-1, 2) @ rotation).reshape_as(x)
        turned[:, :, :4] += torch.tensor([1., 2., 1., 2.])
        torch.testing.assert_close(model.predict(turned[:, :3], turned[:, 3]), ref @ rotation)
        # The goal pusher is not an input to the body-frame policy.
        x[:, 3, :2] = -1000.
        torch.testing.assert_close(model.predict(x[:, :3], x[:, 3]), ref)
        model.slow = True
        torch.testing.assert_close(model.predict(x[:, :3], x[:, 2]), torch.zeros_like(ref))

    def test_scaled_online_counts(self):
        for scale in (1, 5):
            episodes = (len(SCHEDULE)*PARALLEL+PREFIX)*scale
            self.assertEqual(episodes, RANDOM_EPISODES*scale)
            self.assertEqual(episodes*HORIZON, 20088*scale)

    def test_stop_actor_and_replay(self):
        s = np.tile([130., 140., 180., 160., .5], (4, 25, 1))
        s[:, :, 2] += 2*np.arange(25)
        buf = Replay(8, episodes=4)
        net = Video().requires_grad_(False)
        buf.add(net, s[:2], np.zeros((2, 24, 2)))
        buf.add(net, s[2:], np.zeros((2, 24, 2)), s[2:, 12])
        agent = TD3(24, 7, anchor=True, stop=True)
        self.assertTrue(np.isfinite(agent.learn(buf, 4)))
        self.assertEqual(buf.count, 4)


if __name__ == '__main__':
    unittest.main()
