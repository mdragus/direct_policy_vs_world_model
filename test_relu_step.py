import unittest

import torch

from contact_layer import ContactStep
from fit_contact import loss
from relu_step import ReluStep


class TestReluStep(unittest.TestCase):
    def test_no_interaction_preserves_proposal(self):
        torch.manual_seed(13)
        x=torch.rand(20,7)
        x[:,:4]=x[:,:4]*200+120
        x[:,5:]=x[:,5:]*400-200
        a=torch.randn(20,2)
        actual=ContactStep()(x,a)
        for deep in (False,True):
            model=ReluStep(deep)
            with torch.no_grad():
                for p in model.gates.parameters():
                    p.zero_()
            y=model(x,a)
            torch.testing.assert_close(y[:,2:5],x[:,2:5],atol=1e-4,rtol=0.)
            torch.testing.assert_close(y[:,[0,1,5,6]],actual[:,[0,1,5,6]],atol=.001,rtol=1e-5)

    def test_train_and_roll(self):
        torch.manual_seed(7)
        x=torch.tensor([[287.,195.,256.,211.,0.,0.,0.]])
        a=torch.tensor([[0.,1.]],requires_grad=True)
        for deep in (False,True):
            net=ReluStep(deep)
            y=net(x,a)
            objective=loss(net,(y,a,x),torch.tensor([0]))
            objective.backward()
            for p in [a,*net.parameters()]:
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(),0.)
