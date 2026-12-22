"""Learn interaction locations from T-relative coordinates with no collision labels."""
import torch
from torch import nn
from torch.nn import functional as F

from contact_layer import rotate
from prepare import SCALE


class ReluStep(nn.Module):
    def __init__(self, deep=False, width=96):
        super().__init__()
        # Per axis map (position, velocity, command) to proposed (position, velocity).
        # Fix the known linear blue servo to isolate the learned interaction.
        self.register_buffer('move',torch.tensor([[.99,-1.],[.008,.8],[.01,1.]]))
        self.register_buffer('offset',torch.tensor([0.,45.]))
        self.gates = (nn.Sequential(nn.Linear(4,width),nn.ReLU(),nn.Linear(width,width))
                      if deep else nn.Linear(4,width))
        self.values = nn.Linear(4,width)
        self.out = nn.Linear(width,3,bias=False)

    def forward(self,state,action):
        b,top,angle,v = state.split((2,2,1,2),dim=-1)
        angle = angle.squeeze(-1)
        pivot = top+rotate(self.offset,angle)
        command = (b+SCALE*action.clamp(-2,2)).clamp(0,512)
        for _ in range(10):
            b,v = (torch.stack((b,v,command),-1) @ self.move).unbind(-1)
            z = torch.cat((rotate(b-pivot,-angle)/64.,rotate(v,-angle)/320.),-1)
            interaction = F.relu(self.gates(z))*self.values(z)
            delta = 3.2*self.out(interaction)
            pivot = pivot+rotate(delta[...,:2],angle)
            angle = angle+delta[...,2]/52.
        return torch.cat((b,pivot-rotate(self.offset,angle),angle[...,None],v),dim=-1)
