import unittest

import numpy as np
import torch

from body_frame import decode
from coordinate_train import direct_loss, optimize, world_loss
from coordinates import (DirectCoordinates, direct_data, estimated, exact, observe, policy_inputs,
                         relative, world_features)
from models import UNIT, Video, World
from rotation import suite
from zero_demo import windows


class CoordinateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        torch.set_num_threads(1)

    def test_landmarks_and_velocity_roundtrip(self):
        _, starts, goals = suite()
        s = torch.tensor(np.concatenate((starts,goals)))
        v = torch.randn(len(s),5,dtype=s.dtype)
        code = exact(s,v)
        points = code[:,:8]*UNIT+256
        torch.testing.assert_close(points[:,:2],s[:,:2])
        torch.testing.assert_close(points[:,2:4],torch.full_like(s[:,:2],256.))
        torch.testing.assert_close(points[:,4:6],s[:,2:4])
        stem = points[:,6:8]-points[:,4:6]
        torch.testing.assert_close(stem.norm(dim=1),torch.full_like(s[:,0],120.))
        torch.testing.assert_close(torch.cos(s[:,4]),stem[:,1]/120)
        torch.testing.assert_close(torch.sin(s[:,4]),-stem[:,0]/120)
        torch.testing.assert_close(code[:,8:]*v.new_tensor([320]*4+[5]),v)

    def test_visual_control_reproduces_prior_features(self):
        net = Video()
        z = torch.randn(30,12)
        torch.testing.assert_close(relative(estimated(net,z)),decode(net,z))

    def test_no_goal_leak(self):
        h,g = torch.randn(9,3,13),torch.randn(9,13)
        changed = g.clone()
        changed[:,:2] += 555
        changed[:,8:] -= 999
        for full in (False,True):
            torch.testing.assert_close(policy_inputs(h,g,full),policy_inputs(h,changed,full))
        x,_=policy_inputs(h,g,True)
        torch.testing.assert_close(x[:,20:33],h[:,-1])
        torch.testing.assert_close(x[:,33:],g[:,2:8])

    def test_exact_paths_do_not_need_video(self):
        _,s,_=suite()
        a=observe('motion',None,False)(s,None)
        self.assertEqual(float(a[:,8:].abs().sum()),0)
        torch.testing.assert_close(world_features(a),observe('exact',None,True)(s,None))

    def test_train_both(self):
        a=torch.randn(3,24,2)
        z=exact(torch.randn(3,25,5))
        pairs=torch.tensor([[0,0,1],[0,3,4],[1,12,15]])
        data=direct_data(z,a,pairs,True)
        torch.testing.assert_close(data[0][0,4:16],torch.zeros(12))
        model=optimize(DirectCoordinates(True),data,torch.randint(3,(6,3)),direct_loss)
        self.assertEqual(model(z[:,:3],z[:,4]).shape,(3,2))
        world=World(192)
        obs=world_features(z)
        d=(obs.flatten(0,1),torch.nn.functional.pad(a,(0,0,0,1)).flatten(0,1))
        optimize(world,d,torch.as_tensor(windows(7,3,6))[:,:4],world_loss)
        self.assertTrue(torch.isfinite(world(obs[:,:3],a[:,0])).all())

    def test_planner_ignores_dynamic_goal(self):
        from models import cem
        world=World(32,dim=13)
        history=torch.randn(4,3,13)
        goal=torch.randn(4,13)
        def plan(z):
            return cem(world,history,z,32,5,3,torch.Generator().manual_seed(8),
                       pusher_weight=0.,score_dims=8)
        changed=goal.clone()
        changed[:,8:]=999.
        changed[:,:2]=-999.
        torch.testing.assert_close(plan(goal),plan(changed))
