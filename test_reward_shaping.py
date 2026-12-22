import unittest

import numpy as np
import torch

from hindsight import Replay
from models import Video
from reward_shaping import DIAMETER, angle_error, bonus_table, separation


class TestShaping(unittest.TestCase):
    def test_threshold_and_angle(self):
        self.assertAlmostEqual(DIAMETER, np.hypot(75, 120))
        s = np.array([[[DIAMETER, 45., 0., 0., 0.], [DIAMETER+1, 45., 0., 0., 0.],
                       [-45., 0., 0., 0., np.pi/2], [0., -45., 0., 0., np.pi]]])
        np.testing.assert_allclose(separation(s), [[DIAMETER, DIAMETER+1, 0, 0]], atol=1e-9)
        self.assertAlmostEqual(angle_error(np.deg2rad(-179), np.deg2rad(179)), np.deg2rad(2))
        b = bonus_table(s, None, 'both')
        np.testing.assert_allclose(b[0, :, 0], [.01, .009, .005, 0.], atol=1e-8)
        np.testing.assert_allclose(b, bonus_table(s, None, 'align') + bonus_table(s, None, 'near'), atol=1e-9)
        np.testing.assert_array_equal(bonus_table(s, None, 'overlap'), 0.)

    def test_relabel_and_step(self):
        torch.set_num_threads(1)
        video = Video().eval().requires_grad_(False)
        s = np.tile([200., 245., 200., 200., 0.], (1, 25, 1))
        s[:, 1:, 0] = 410.
        s[:, 1:, 4] = np.pi / 2
        g = np.array([[10., 10., 330., 200., -np.pi / 2]])
        base = Replay(11, 2)
        shaped = Replay(11, 2, 'both')
        for buf in (base, shaped):
            for goal in (None, g):
                buf.add(video, s, np.zeros((1, 24, 2)), goal)
        np.testing.assert_array_equal(base.future, shaped.future)
        np.testing.assert_array_equal(base.original, shaped.original)
        self.assertAlmostEqual(shaped.bonus[1, 1, -1].item(), -.001)
        self.assertAlmostEqual(shaped.bonus[1, 1, 4].item(), .009)
        # Force one HER transition and one requested transition. Only the former solves.
        for buf in (base, shaped):
            buf.future = np.array([[0, 0, 4]])
            buf.original = np.array([[1, 0, -1]])
        a, b = base.sample(), shaped.sample()
        for j in (0, 1, 2, 4, 5):
            torch.testing.assert_close(a[j], b[j])
        self.assertTrue(a[4].any() and (~a[4]).any())
        torch.testing.assert_close(b[3]-a[3], torch.where(a[4], .009, -.001))


if __name__ == '__main__':
    unittest.main()
