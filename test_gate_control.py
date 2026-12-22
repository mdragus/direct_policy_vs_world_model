import unittest
import torch

from contact_layer import rotate
from gate_control import ARMS,Adapter,BUILD,dataset,inputs,pack,train_actor
from models import cem


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(89)
        torch.set_num_threads(1)
        s=torch.randn(10,25,7)
        s[:,:,:4]=s[:,:,:4]*70+256
        s[:,:,5:]*=150
        self.s=s
        self.h=pack(self.s[:,:3])
        self.g=pack(self.s[:,5])

    def test_current_features(self):
        x,_=inputs(self.h,self.g)
        b,top,t,v=self.s[:,2].split([2,2,1,2],-1)
        offset=rotate(b-top,-t.flatten())-torch.tensor([0.,45.])
        torch.testing.assert_close(x[:,:2],offset/64,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(x[:,2:4],rotate(v,-t.flatten())/320)
        changed=self.g.clone()
        changed[:,:2]=123
        changed[:,8:]=456
        torch.testing.assert_close(x,inputs(self.h,changed)[0])

    def test_direct(self):
        d=dataset(self.s,torch.randn(10,24,2),'cpu')
        for arm in ARMS[:5]:
            w=None
            if arm.startswith('frozen'):
                w=BUILD['relu2' if arm.endswith('2') else 'relu']().requires_grad_(False)
                original=[v.clone() for v in w.parameters()]
            actor=train_actor(arm,w,7,d,torch.randint(10,(6,4)),'cpu')
            self.assertTrue(actor(self.h,self.g).isfinite().all())
            if w is not None:
                for p,v in zip(w.parameters(),original):
                    torch.testing.assert_close(p,v,atol=0,rtol=0)

    def test_plan(self):
        for build in BUILD.values():
            w=build().requires_grad_(False)
            step=Adapter(w)
            a=torch.randn(10,2)
            torch.testing.assert_close(step(self.h,a),pack(w(self.s[:,2],a)))
            plan=lambda g: cem(step,self.h,g,8,5,3,torch.Generator().manual_seed(7),0.,score_dims=8)
            other=self.g.clone()
            other[:,:2]+=9
            other[:,8:]-=100
            torch.testing.assert_close(plan(self.g),plan(other))
