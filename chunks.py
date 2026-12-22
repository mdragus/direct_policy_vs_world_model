"""Fit direct PushT controllers that emit a whole sequence of relative commands."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from body_frame import decode, inputs
from body_rl import Projected
from contact_runs import evaluate_model, useful
from hindsight import BATCH, encode
from models import HISTORY, Video, mlp
from zero_demo import digest

MAX_ACTIONS = 10
UPDATES = 9000
SEEDS = (7, 17, 27)
INTERVALS = (1, 2, 5, 10)


class AttentionPolicy(nn.Module):
    """One query per time step. Every query sees the same four visual tokens."""
    def __init__(self, horizon, width=64, causal=False):
        super().__init__()
        self.horizon = horizon
        self.sizes = (4, 6, 6, 4)  # current, earlier motion, latest motion, goal error
        self.visual = nn.ModuleList(nn.Linear(n, width) for n in self.sizes)
        self.queries = nn.Parameter(.1 * torch.randn(horizon, width))
        self.context = nn.Linear(sum(self.sizes), width)
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.across = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.ff = nn.Sequential(nn.Linear(width, 80), nn.SiLU(), nn.Linear(80, width))
        self.readout = nn.Linear(width, 2)
        self.causal = causal
        self.register_buffer("mask", torch.ones(horizon, horizon, dtype=torch.bool).triu(1)
                             if causal else None, persistent=False)
        if causal:
            self.previous = nn.Linear(2, width, bias=False)

    def decode(self, x, actions=None):
        """Shift teacher actions internally so slot j only sees commands before j."""
        parts = x.split(self.sizes, dim=-1)
        memory = torch.stack([layer(p) for layer, p in zip(self.visual, parts)], 1)
        q = self.queries + self.context(x)[:, None, :]
        if self.causal:
            prior = torch.nn.functional.pad(actions[:, :-1], (0, 0, 1, 0))
            q = q + self.previous(prior)
        h = q + self.cross(self.norm[0](q), memory, memory, need_weights=False)[0]
        z = self.norm[1](h)
        h = h + self.across(z, z, z, need_weights=False, attn_mask=self.mask)[0]
        return self.readout(h + self.ff(self.norm[2](h)))

    def forward(self, x):
        if not self.causal:
            return self.decode(x)
        return self.generate(x, self.horizon)

    def generate(self, x, count):
        # Only the prefix that will actually be executed is required at inference.
        actions = x.new_zeros(len(x), self.horizon, 2)
        for j in range(count):
            prediction = self.decode(x, actions)
            actions = torch.cat((actions[:, :j], prediction[:, j:j+1], actions[:, j+1:]), 1)
        return actions[:, :count]


class MLPPolicy(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.net = mlp(20, 204 if horizon == 1 else 196, 2*horizon)

    def forward(self, x):
        return self.net(x).reshape(len(x), self.horizon, 2)


def windows(features, commands, pairs, horizon=MAX_ACTIONS):
    """Keep commands before the hindsight target, in the starting T frame."""
    device = features.device
    i, t, future = pairs.T
    hist = t[:, None] + torch.arange(1-HISTORY, 1, device=device)
    history = features[i[:, None], hist.clamp_min(0)]
    x, basis = inputs(history, features[i, future], True)
    index = t[:, None] + torch.arange(horizon, device=device)
    valid = index < future[:, None]
    world = commands[i[:, None], index.clamp_max(commands.shape[1]-1)]
    y = (world @ basis).masked_fill(~valid[..., None], 0.)
    return x, y, valid


def mirror(x, y):
    """Reflect across the T stem in the initial local frame, including the goal."""
    x, y = x.clone(), y.clone()
    x[:, ::2].neg_()
    y[..., 0].neg_()
    return x, y


def objective(model, x, y, valid):
    k = model.horizon
    hold = x.clone()
    hold[:, -4:] = 0.
    batch = torch.cat((x, hold))
    if getattr(model, 'causal', False):
        teacher = torch.cat((y[:, :k], torch.zeros_like(y[:, :k])))
        pred, stop = model.decode(batch, teacher).chunk(2)
    else:
        pred, stop = model(batch).chunk(2)
    err = (pred-y[:, :k]).square().mean(-1)
    mask = valid[:, :k]
    per_window = (err * mask).sum(1) / mask.sum(1)
    return per_window.mean() + .75 * stop.square().mean()


class Controller(nn.Module):
    """Use a fresh instance per synchronous rollout. Cache in world coordinates."""
    def __init__(self, model, interval):
        super().__init__()
        if not 1 <= interval <= model.horizon:
            raise ValueError('Invalid execution interval')
        self.model = model
        self.interval = interval
        self.step = 0
        self.plan = None
        self.first = None

    def forward(self, history, goal):
        j = self.step % self.interval
        if j == 0:
            x, basis = inputs(history[..., :6], goal[:, :6], True)
            if getattr(self.model, 'causal', False) and self.step > 0:
                local = self.model.generate(x, self.interval)
            else:
                local = self.model(x)
            self.plan = local @ basis.transpose(1, 2)
            if self.first is None:
                self.first = (local.detach(), self.plan.detach(), basis.detach())
        self.step += 1
        return self.plan[:, j]


def fit(model, data, indices):
    device = indices.device
    model.to(device)
    lr = .0008 if isinstance(model, AttentionPolicy) else .002
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001,
                            fused=device.type == 'cuda')
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(indices), eta_min=lr/10)
    start = perf_counter()
    for step, ids in enumerate(indices.unbind(), 1):
        opt.zero_grad(set_to_none=True)
        loss = objective(model, *(a.index_select(0, ids) for a in data))
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if step % 3000 == 0 or step == len(indices):
            if not torch.isfinite(loss + norm).item():
                raise FloatingPointError('Nonfinite training statistics')
            print(step, 'loss', round(loss.item(), 5), 'seconds', round(perf_counter()-start, 2),
                  flush=True)
    return model.cpu().eval()


def prepare_data(base, device, seed, folder='chunks'):
    pool = base/'pool5'
    dest = base/folder/f'seed{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    archive, suite = pool/'random.npz', base/'test200.npz'
    cfg = json.loads((pool/'counts.json').read_text())
    if digest(archive) != cfg['random']['sha'] or digest(suite) != cfg['test_sha']:
        raise ValueError('Input mismatch')
    path = base.parent/f'seed{seed}'/'video.pt'
    video = Video()
    video.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    video.eval().requires_grad_(False)
    with np.load(archive) as d:
        z = encode(video, d['states'])
        actions = torch.as_tensor(d['actions'], dtype=torch.float32, device=device)
    if actions.shape != (4185, 24, 2) or z.shape[:2] != (4185, 25):
        raise ValueError('Incorrect training budget')
    pairs = useful(z)
    obs = torch.cat([decode(video, block) for block in z.split(128)])
    data = windows(obs.to(device), actions, torch.as_tensor(pairs, device=device))
    rng = np.random.default_rng(seed+10)
    indices = torch.as_tensor(rng.integers(len(pairs), size=(UPDATES, BATCH)), device=device)
    counts = data[-1].sum(0).tolist()
    print('seed', seed, 'valid per slot', counts, flush=True)
    meta = dict(seed=seed, pool=digest(archive), suite=digest(suite), encoder=digest(path),
                counts=counts, steps=100440, updates=UPDATES, batch=BATCH, device=str(device),
                models={})
    return dest, video, suite, data, indices, meta


def evaluate_policy(dest, video, suite, seed, model, tag, intervals):
    torch.save(model.state_dict(), dest/(tag+'.pt'))
    for interval in intervals:
        wrapper = Controller(model, interval).eval()
        evaluate_model(f'{tag}_r{interval}', wrapper, dest, Projected(video), seed, suite)
        if interval == 1:
            local, world, basis = (a.numpy() for a in wrapper.first)
            np.savez_compressed(dest/(tag+'_first.npz'), local=local, world=world, basis=basis)


def run(base, device, seed):
    dest, video, suite, data, indices, meta = prepare_data(base, device, seed)
    for cls, kind in [(AttentionPolicy, 'attn'), (MLPPolicy, 'mlp')]:
        for k in (10, 1):
            torch.manual_seed(seed+73)
            tag = f'{kind}{k}'
            model = cls(k)
            meta['models'][tag] = sum(p.numel() for p in model.parameters())
            print('training', tag, meta['models'][tag], 'parameters on', device, flush=True)
            model = fit(model, data, indices)
            evaluate_policy(dest, video, suite, seed, model, tag, INTERVALS if k == 10 else (1,))
    (dest/'done.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device)
    if dev.type == 'cuda':
        print(torch.cuda.get_device_name(dev), torch.__version__, flush=True)
    for seed in args.seeds:
        run(args.base, dev, seed)
    print('All chunk runs complete', flush=True)
