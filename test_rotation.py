import unittest

import numpy as np
import shapely

from rotation import CENTER, POLICIES, blocks, center, classify, coverage, suite


class RotationTests(unittest.TestCase):
    def test_geometry(self):
        tasks, starts, goals = suite()
        self.assertEqual(len(set(tuple(t.values())[1:] for t in tasks)),95)
        self.assertEqual(len(set(POLICIES)),len(POLICIES))
        np.testing.assert_allclose(center(starts)-CENTER, 0, atol=1e-7)
        np.testing.assert_allclose(center(goals)-CENTER, 0, atol=1e-7)
        gap = shapely.distance(blocks(starts), shapely.points(starts[:,:2]))-15
        np.testing.assert_allclose(gap, [r['gap'] for r in tasks])
        self.assertLess(coverage(blocks(starts), blocks(goals)).max(), .95)

    def test_route_order(self):
        p = np.array([[256,170],[340,180],[340,280],[290,280],[285,280]])
        poses = np.column_stack((p, np.tile([256.,211.,0.],(len(p),1))))
        self.assertEqual(classify(poses)['round'],1)
        self.assertEqual(classify(poses)['push'],0)
        poses[-1,2] -= 4
        self.assertEqual(classify(poses)['push'],1)
        self.assertEqual(classify(poses)['push_under'],0)
        poses[1,4] = -.1
        self.assertEqual(classify(poses)['round'],0)
        poses[1,4] = 0.
        poses[3:,:2] = [256,345]
        self.assertEqual(classify(poses)['push_under'],1)

    def test_block_spin_and_center_drift_do_not_count(self):
        poses = np.array([[256,175,256,211,0],[256,175,256,211,1.5],
                          [256,175,145,100,3.0]])
        self.assertEqual(classify(poses)['round'],0)
