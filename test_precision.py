import unittest

import torch

from body_rl import LocalActor, LocalCritics
from hindsight import TD3, rewards
from scale_rl import wider_actor


class TestPrecision(unittest.TestCase):
    def test_step_scale_and_success(self):
        x = torch.tensor([.6, .8, .9, .94, .93, .95, .94])
        y = torch.tensor([.7, .9, .8, .94, .95, .94, .96])
        normal, done = rewards(x, y)
        stronger, done2 = rewards(x, y, True)
        torch.testing.assert_close(done, done2)
        torch.testing.assert_close(stronger-normal, torch.tensor([0., .25, -.25, 0., .10, -.05, .05]))
        self.assertEqual(done.nonzero().flatten().tolist(), [6])

    def test_matching_critics_and_noise(self):
        small = TD3(204, 7, networks=(LocalActor, LocalCritics))
        noise = torch.randn(128, 2)
        large = TD3(204, 7, networks=(wider_actor, LocalCritics))
        torch.testing.assert_close(noise, torch.randn(128, 2), rtol=0, atol=0)
        for a, b in zip(small.q.parameters(), large.q.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(small.actor.head[0].out_features, 204)
        self.assertEqual(large.actor.head[0].out_features, 408)


if __name__ == '__main__':
    unittest.main()
