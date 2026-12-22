import unittest

import torch
import numpy as np

from rotation import ANGLES, STARTS
from train_turns import BATCH, batches, rotations
from turn_data import DEGREES, check_split, poses


class TestTurns(unittest.TestCase):
    def test_split(self):
        self.assertFalse(set(DEGREES).intersection(np.abs(ANGLES)))
        for dx,gap in STARTS:
            start,g = poses(dx,gap,7)
            with self.assertRaises(ValueError):
                check_split(start[None],g[None])
        for a in ANGLES:
            start,g = poses(-8,17,a)
            with self.assertRaises(ValueError):
                check_split(start[None],g[None])

    def test_budget(self):
        a = batches(7,70,19,0,33)
        np.testing.assert_array_equal(a,np.random.default_rng(17).integers(70,size=(33,BATCH)))
        b = batches(7,70,19,16,33)
        np.testing.assert_array_equal(a[:,16:],b[:,16:])
        self.assertTrue(np.all((b[:,:16]>=70)&(b[:,:16]<89)))

    def test_no_leak(self):
        s,g = poses(18,43,-19)
        states = np.tile(s,(1,25,1))
        states[0,-1] = g
        a = np.zeros((1,24,2))
        a[0,:,0] = .25
        x,h,y = rotations(states,a,g[None],'cpu')
        torch.testing.assert_close(y,torch.tensor(a[0],dtype=torch.float32))
        self.assertEqual(x.shape,(24,20))
        self.assertTrue(torch.all(x[:,4:16]==0))
        self.assertTrue(torch.all(h[:,-4:]==0))
        g[:2] = 412
        states[0,12,:2] += 22.
        x2,h2,y2 = rotations(states,a,g[None],'cpu')
        torch.testing.assert_close(x[:12],x2[:12])
        torch.testing.assert_close(h[:12],h2[:12])
        torch.testing.assert_close(y,y2)
        states[0,-1] = s
        with self.assertRaises(ValueError):
            rotations(states,a,g[None],'cpu')
