"""A shared, differentiable contact model in PushT pixel coordinates.

State = simulator [blue x,y, T top midpoint x,y, angle] + blue velocity x,y.
Action = the same two normalized relative commands as in the direct policy.
The goal is never an input to the dynamics. Free T motion, walls and the
simulator's internal contact cache are omitted in this approximation.
"""
import torch
from torch import nn
from torch.nn import functional as F

from autonomous import VERTICES
from prepare import SCALE


def rotate(v, angle):
    x,y = v.unbind(-1)
    c,s = angle.cos(),angle.sin()
    return torch.stack((x*c-y*s,x*s+y*c),-1)


def cross(a,b):
    return a[...,0]*b[...,1] - a[...,1]*b[...,0]


class ContactStep(nn.Module):
    """One 10 Hz command, unrolled into ten shared 100 Hz ticks."""
    def __init__(self):
        super().__init__()
        vertices = torch.tensor(VERTICES,dtype=torch.float32)-torch.tensor([0.,45.])
        edge = vertices.roll(-1,0)-vertices
        self.register_buffer('vertices',vertices)
        self.register_buffer('edges',edge)
        self.register_buffer('projection',edge/edge.square().sum(-1,keepdim=True))
        self.register_buffer('inward',F.normalize(torch.stack((-edge[:,1],edge[:,0]),-1)))
        self.register_buffer('offset',torch.tensor([0.,45.]))
        # Positive low/high slopes, knee (px), inertia scale and tangential gain.
        self.raw = nn.Parameter(torch.log(torch.expm1(torch.tensor([.6,.8,1.8,1.,.2]))))

    def geometry(self, b):
        """Signed distance and closest boundary point in the T frame. Outside is positive."""
        rel = b.unsqueeze(-2)-self.vertices
        fraction = (rel*self.projection).sum(-1,keepdim=True).clamp(0,1)
        points = self.vertices + fraction*self.edges
        sq = (points-b.unsqueeze(-2)).square().sum(-1)
        idx = sq.argmin(-1)
        q = points.gather(-2,idx[...,None,None].expand(*idx.shape,1,2)).squeeze(-2)
        x,y = b.unbind(-1)
        inside = ((x.abs()<=60)&(y>=-45)&(y<=-15))|((x.abs()<=15)&(y>=-15)&(y<=75))
        diff = q-b
        dist = torch.linalg.vector_norm(diff,dim=-1)
        d = torch.where(inside,-dist,dist)
        normal = torch.where((dist<1e-6)[...,None],self.inward[idx],
                             diff/torch.where(dist<1e-6,torch.ones_like(d),d)[...,None])
        return d,q,normal

    @staticmethod
    def strength(depth, params):
        low,high,knee = params[:3]
        p = F.relu(depth)
        return low*p+(high-low)*F.relu(p-knee)

    def forward(self, state, action):
        b,top,angle,v = state.split((2,2,1,2),dim=-1)
        angle = angle.squeeze(-1)
        pivot = top+rotate(self.offset,angle)
        command = (b+SCALE*action.clamp(-2,2)).clamp(0,512)
        params = F.softplus(self.raw)
        inertia = 3000*params[3]
        for _ in range(10):
            v = .8*v+(command-b)
            b = b+.01*v
            distance,q,n = self.geometry(rotate(b-pivot,-angle))
            force = self.strength(15.-distance,params)
            # An off-center contact can move the contact point by rotating the T.
            normal_step = force/(1+cross(q,n).square()/inertia)
            tangent = torch.stack((-n[...,1],n[...,0]),-1)
            shear = (rotate(.01*v,-angle)*tangent).sum(-1)
            delta = normal_step[...,None]*(n+(params[4]*shear.tanh())[...,None]*tangent)
            pivot = pivot+rotate(delta,angle)
            angle = angle+cross(q,delta)/inertia
        return torch.cat((b,pivot-rotate(self.offset,angle),angle[...,None],v),dim=-1)
