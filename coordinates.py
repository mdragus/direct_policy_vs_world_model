"""Landmarks computed from simulator poses or estimated from the frozen image representation."""
import torch
from torch import nn
from torch.nn import functional as F

from body_frame import decode, inputs
from models import UNIT, mlp, pixels, render
from state_replay import velocity

# The area centroid of the two non-overlapping rectangles is 40.714 px
# below the top edge, whereas the physical rotation center is at 45 px.
CENTROID = (120*30*15 + 30*90*75) / 6300
PIVOT = 45.
HEIGHT = 120.


def package(puck, pivot, stem, v=None):
    """Coordinates normalized by a fixed scale. No learned bottleneck."""
    top = pivot - (PIVOT/UNIT)*stem
    tip = pivot + ((HEIGHT-PIVOT)/UNIT)*stem
    landmarks = torch.cat((puck, pivot, top, tip), -1)
    if v is None:
        return F.pad(landmarks, (0, 5))
    return torch.cat((landmarks, v[..., :4]/320., v[..., 4:5]/5.), -1)


def exact(states, v=None):
    a = states[..., 4]
    stem = torch.stack((-a.sin(), a.cos()), -1)
    puck = (states[..., :2]-256.)/UNIT
    pivot = (states[..., 2:4]-256.)/UNIT + (PIVOT/UNIT)*stem
    return package(puck, pivot, stem, v)


def estimated(video, z):
    d = decode(video, z)
    stem = d[..., 4:]
    pivot = d[..., 2:4] + ((PIVOT-CENTROID)/UNIT)*stem
    return package(d[..., :2], pivot, stem)


def relative(z):
    """Reproduce the original T-relative policy's centroid and stem inputs."""
    stem = (z[..., 6:8]-z[..., 4:6])*(UNIT/HEIGHT)
    centroid = z[..., 2:4] + ((CENTROID-PIVOT)/UNIT)*stem
    return torch.cat((z[..., :2], centroid, stem), -1)


def policy_inputs(history, goal, full):
    x, axes = inputs(relative(history), relative(goal), True)
    if full:
        # Include absolute normalized puck, pivot, top and tip, plus velocities.
        # The last six columns are the goal pivot, top and tip. Neither the
        # goal pusher nor any velocity from the hindsight goal is observable.
        x = torch.cat((x, history[:, -1], goal[:, 2:8]), dim=-1)
    return x, axes


class DirectCoordinates(nn.Module):
    def __init__(self, full):
        super().__init__()
        self.full = full
        self.net = mlp(39 if full else 20, 204, 2)

    def forward(self, history, goal):
        x, axes = policy_inputs(history, goal, self.full)
        return (self.net(x).unsqueeze(1) @ axes.transpose(1, 2)).squeeze(1)


def world_features(z):
    # Keep the 12-channel world model, masking unused slots. The existing
    # planner cost weights the pivot twice as much as each endpoint.
    return F.pad(z[..., :8], (0, 4))


def observe(mode, video, planner):
    def callback(states, envs):
        s = torch.as_tensor(states, dtype=torch.float32)
        if mode in ('latent', 'vision'):
            z = video.encode(*pixels(render(s)))
            if mode == 'latent':
                return z
            data = estimated(video, z)
        elif mode in ('exact','motion'):
            v = None
            if mode == 'motion' and envs is not None:
                v = torch.tensor([velocity(env) for env in envs], dtype=torch.float32)
            data = exact(s, v)
        else:
            raise ValueError(mode)
        return world_features(data) if planner else data
    return callback


def direct_data(z, actions, pairs, full):
    i, t, f = pairs.T
    past = t[:,None] + torch.arange(-2,1,device=z.device)
    h = z[i[:,None],past.clamp_min(0)]
    x, axes = policy_inputs(h, z[i,f], full)
    stop, _ = policy_inputs(h, h[:,-1], full)
    target = (actions[i,t,None,:] @ axes).squeeze(1)
    return x, stop, target
