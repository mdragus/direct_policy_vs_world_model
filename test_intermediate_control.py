import math
import unittest
import torch

from intermediate_control import PrefixCost,close,pose,pack,revisits,PENALTY


def scene(x,y=0.,angle=0.,shift=0.):
    a=math.radians(angle)
    # Use normalized landmarks to define the comparisons around a fixed pivot.
    return pack(torch.tensor([x,y,256.+shift+45*math.sin(a),256.-45*math.cos(a),a]))


class PrefixTest(unittest.TestCase):
    def test_joint_pose(self):
        q=pose(torch.stack([scene(0.),scene(4.),scene(5.1),scene(0.,shift=3.1),
                            scene(0.,angle=358),scene(0.,angle=-3.2)]))
        self.assertEqual(close(q[:1],q)[0].tolist(),[True,True,False,False,True,False])

    def test_history_and_independent_futures(self):
        # A stationary block is allowed while the dot moves. Matching a
        # different candidate's path or another environment must not count.
        q=pose(torch.stack([scene(x) for x in (0.,10.,20.,30.,40.)]))
        h=torch.stack((q[[0,1]],q[[3,4]]))
        idx=torch.tensor([[[2,3,2,4],[0,1,3,4]],[[0,1,3,4],[2,3,2,4]]])
        a=revisits(q[idx],h)
        self.assertEqual(a.int().tolist(),[[[0,0,1,0],[1,1,0,0]],[[0,0,1,1],[0,1,1,1]]])

    def test_intermediate_repeat_only(self):
        goal=scene(70.,shift=12.)[None]
        pred=torch.stack([scene(10.,shift=12.),scene(30.,shift=8.),scene(30.,shift=8.),
                          scene(60.,shift=15.)])[None,None]
        best,penalty=PrefixCost('best'),PrefixCost('revisit')
        for x in (scene(10.,shift=12.),scene(90.)):
            penalty.observe(x[None])
        self.assertEqual(best(pred,goal).item(),0.)
        raw=best.per_step(pred,goal)
        cost=penalty.per_step(pred,goal)
        torch.testing.assert_close(cost-raw,torch.tensor([[[PENALTY,0.,PENALTY,0.]]]))
        torch.testing.assert_close(penalty(pred,goal),raw[...,3])
