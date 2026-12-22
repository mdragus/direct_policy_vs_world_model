import unittest
import numpy as np
import torch

from gate_control import Adapter,BUILD,pack
from horizon_control import FastAdapter,score
from rotation import suite


class TestLongRollouts(unittest.TestCase):
    def test_hit_and_loss(self):
        _,s,g=suite()
        trace=np.tile(s[None,:3],(1201,1,1))
        trace[240,0]=g[0]
        trace[250:,1]=g[1]
        trace[279,2]=g[2]
        _,rows=score(trace,g[:3],range(100,103),'fresh',7,15)
        self.assertEqual([r['ever'] for r in rows],[1,0,0,1,1,0])
        self.assertEqual([r['end'] for r in rows],[1,0,0,0,1,0])
        self.assertEqual([r['first'] for r in rows],[24,-1,-1,24,25,-1])

    @torch.inference_mode()
    def test_repeated_evaluation(self):
        for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            world=BUILD['relu2']().to(device)
            slow,fast=Adapter(world),FastAdapter(world)
            for _ in range(2):
                h=pack(torch.randn(8,1,3,7,device=device)).expand(-1,64,-1,-1)
                a=torch.randn(8,64,5,2,device=device)[:,:,0]
                torch.testing.assert_close(fast(h,a),slow(h,a),atol=0,rtol=0)
