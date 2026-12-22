import unittest
import torch

from contact_layer import ContactStep, rotate


class ContactTest(unittest.TestCase):
    def setUp(self):
        self.layer=ContactStep()

    def test_shape_and_concave_corner(self):
        b=torch.tensor([[0.,-62.],[0.,88.],[20.,3.],[-30.,-16.],[0.,-15.],[60.,-45.]])
        d,q,n=self.layer.geometry(b)
        torch.testing.assert_close(d,torch.tensor([17.,13.,5.,-1.,-15.,0.]))
        torch.testing.assert_close(n.norm(dim=-1),torch.ones(6))
        torch.testing.assert_close(q,b+n*d[:,None])

    def test_hinge(self):
        p=torch.nn.functional.softplus(self.layer.raw)
        x=torch.tensor([-1.,0.,1.,1.8,2.8])
        torch.testing.assert_close(self.layer.strength(x,p),torch.tensor([0.,0.,.6,1.08,1.88]))

    def test_free_and_contact(self):
        states = torch.tensor([[256.,120.,256.,211.,0.,0.,0.],
                               [256.,194.,256.,211.,0.,0.,0.],
                               [286.,194.,256.,211.,0.,0.,0.],
                               [226.,194.,256.,211.,0.,0.,0.]])
        a = torch.tensor([[0.,1.]]*4,requires_grad=True)
        out = self.layer(states,a)
        self.assertGreater(out[0,1],states[0,1])
        torch.testing.assert_close(out[0,2:5],states[0,2:5])
        self.assertAlmostEqual(out[1,4].item(),0.)
        self.assertGreater(out[1,3],211.)
        self.assertGreater(out[2,4],0.)
        torch.testing.assert_close(out[2,4],-out[3,4])
        final = self.layer(out,torch.zeros_like(a))
        final[2,4].backward()
        for grad in (self.layer.raw.grad,a.grad):
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.abs().sum().item(),0.)

    def test_body_frame(self):
        angle=torch.tensor([.7])
        def transform(s):
            pos=lambda p: rotate(p-256,angle)+256
            return torch.cat([pos(s[:,:2]),pos(s[:,2:4]),s[:,4:5]+angle,rotate(s[:,5:],angle)],-1)
        s=torch.tensor([[288.,194.,256.,211.,0.,5.,0.]])
        a=torch.tensor([[.15,1.]])
        torch.testing.assert_close(self.layer(transform(s),rotate(a,angle)),
                                   transform(self.layer(s,a)),atol=.0005,rtol=.0001)
