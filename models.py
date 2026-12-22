"""An action-free video encoder and two controls sharing the same frozen features."""
import torch
from torch import nn
from torch.nn import functional as F


SIDE = 64
CROP = 24
SHAPE = 8
DIM = 4 + SHAPE
HISTORY = 3
UNIT = 64.0  # one unit of distance in the learned controller's workspace


def render(poses):
    """Render flat colors as two soft masks. No goal marker, action, or velocity.

    Input to the renderer is [pusher x,y, block origin x,y, angle] in simulator
    units. Both training sources and online observations share this camera.
    """
    q = (torch.arange(SIDE, device=poses.device) + .5) * (512 / SIDE)
    x, y = q[None, None, :], q[None, :, None]
    px, py, bx, by, theta = poses.float().view(-1, 5, 1, 1).unbind(1)
    pusher = 15 - ((x-px).square() + (y-py).square()).sqrt()
    u = (x-bx) * theta.cos() + (y-by) * theta.sin()
    v = (y-by) * theta.cos() - (x-bx) * theta.sin()
    bar = torch.minimum(60-u.abs(), 15-(v-15).abs())
    stem = torch.minimum(15-u.abs(), 45-(v-75).abs())
    return (.5 + torch.stack((pusher, torch.maximum(bar, stem)), 1) / (512/SIDE)).clamp(0, 1)


def pixels(images):
    """Image centroids and a centered crop. No simulator state enters the encoder."""
    q = (torch.arange(SIDE, device=images.device) + .5) * (512/SIDE) - 256.
    mass = images.sum((-2, -1)).clamp_min(1e-6)
    cx = (images.sum(-2) * q).sum(-1) / mass
    cy = (images.sum(-1) * q).sum(-1) / mass
    centers = torch.stack((cx, cy), -1).flatten(1)
    offsets = (torch.arange(CROP, device=images.device) + .5 - CROP/2) * (512/SIDE)
    y, x = torch.meshgrid(offsets, offsets, indexing="ij")
    grid = (centers[:, None, None, 2:] + torch.stack((x, y), -1)) / 256
    mask = F.grid_sample(images[:, 1:2], grid, align_corners=False).flatten(1)
    return centers / UNIT, mask


def mlp(n_in, width, n_out):
    return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, n_out))


class Video(nn.Module):
    """Predict the next centered silhouette and motion from three frames.

    We give both systems the same translation prior. Position comes from masks.
    The shape bottleneck must retain rotation, with no angle supervision.
    """
    def __init__(self):
        super().__init__()
        self.encoder = mlp(CROP*CROP, 128, SHAPE)
        self.decoder = mlp(SHAPE, 128, CROP*CROP)
        self.future = mlp(HISTORY*DIM, 128, DIM)

    def encode(self, centers, mask):
        shape = F.normalize(self.encoder(mask), dim=-1)
        return torch.cat((centers, shape), -1)

    def loss(self, centers, masks):
        z = self.encode(centers[:, :-1], masks[:, :-1])
        pred = z[:, -1] + self.future(z.flatten(1))
        rec = self.decoder(z[:, -1, 4:]).sigmoid()
        nxt = self.decoder(pred[:, 4:]).sigmoid()
        return (F.mse_loss(pred[:, :4], centers[:, -1]) +
                F.mse_loss(nxt, masks[:, -1]) + F.mse_loss(rec, masks[:, -2]))


def features(history):
    """Encode pusher relative to block and temporal differences at a useful scale."""
    last = history[..., -1, :]
    velocity = history[..., 1:, :] - history[..., :-1, :]
    return torch.cat((last, last[..., :2]-last[..., 2:4], 5*velocity.flatten(-2)), -1)


class Direct(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head = mlp(HISTORY*DIM + 2 + DIM, width, 2)

    def forward(self, history, goal):
        return self.head(torch.cat((features(history), goal-history[..., -1, :]), -1))


class World(nn.Module):
    def __init__(self, width, dim=DIM):
        super().__init__()
        self.head = mlp(HISTORY*dim + 2 + 2, width, dim)

    def forward(self, history, action):
        delta = self.head(torch.cat((features(history), action), -1))
        return history[..., -1, :] + delta


def advance(history, z):
    return torch.cat((history[..., 1:, :], z.unsqueeze(-2)), -2)


def distance(z, goal, pusher_weight=.08):
    diff = z - goal
    # Pusher distance guides approach, block pose dominates the objective.
    return (pusher_weight*diff[..., :2].square().sum(-1) + diff[..., 2:4].square().sum(-1)
            + .5*diff[..., 4:].square().sum(-1))


@torch.no_grad()
def cem(world, history, goal, samples, horizon, iterations, rng, pusher_weight=.08, score_dims=None,
        trajectory_cost=None):
    """Batched receding-horizon CEM over relative pusher targets."""
    batch = history.shape[0]
    mean = history.new_zeros(batch, 1, horizon, 2)
    std = torch.full_like(mean, .65)
    expanded = history[:, None].expand(-1, samples, -1, -1)
    for _ in range(iterations):
        noise = torch.randn((batch, samples, horizon, 2), generator=rng, device=history.device)
        plans = (mean + std*noise).clamp(-2., 2.)
        plans[:, :1] = mean
        rollout = expanded
        predicted = []
        for action in plans.unbind(2):
            z = world(rollout, action)
            rollout = advance(rollout, z)
            if trajectory_cost is not None:
                predicted.append(z)
        # Optional dynamics channels participate in rollouts but are not pose targets.
        if trajectory_cost is not None:
            cost = trajectory_cost(torch.stack(predicted,dim=2),goal)
        elif score_dims is not None:
            cost = distance(z[..., :score_dims], goal[:, None, :score_dims], pusher_weight)
        else:
            cost = distance(z, goal[:, None], pusher_weight)
        top = cost.topk(max(2, samples//8), largest=False, dim=1).indices
        elite = plans.gather(1, top[..., None, None].expand(-1, -1, horizon, 2))
        mean = elite.mean(1, keepdim=True)
        std = elite.std(1, keepdim=True, unbiased=False).clamp_min(.08)
    return elite[:, 0, 0]
