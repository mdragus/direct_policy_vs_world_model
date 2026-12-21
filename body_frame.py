"""Offline follow-up using the T's visual axes as a coordinate system."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from contact_runs import evaluate_model, useful
from hindsight import BATCH, encode
from models import CROP, HISTORY, Video, mlp
from train import update
from zero_demo import digest


def stem_basis(crop=CROP):
    # The longer arm of the T points along the third spatial moment.
    q = torch.arange(crop)+.5-crop/2
    y, x = torch.meshgrid(q, q, indexing='ij')
    return torch.stack((x, y), -1).reshape(-1, 2)*(x.square()+y.square()).reshape(-1, 1)


def decode(video, z):
    # Same 12 features as all other policies. The frozen reconstruction head
    # supplies a silhouette estimate. No simulator angle, state or reward input.
    silhouette = video.decoder(z[..., 4:]).sigmoid()
    stem = F.normalize(silhouette @ stem_basis().to(z), dim=-1, eps=1e-5)
    return torch.cat((z[..., :4], stem), -1)


def inputs(history, goal, rotate):
    last = history[:, -1]
    stem = last[:, 4:]
    if rotate:
        right = torch.stack((stem[:, 1], -stem[:, 0]), -1)
        basis = torch.stack((right, stem), -1)
    else:
        basis = torch.eye(2, device=last.device).expand(len(last), 2, 2)
    # Two pusher and shape vectors, six velocity vectors and two goal vectors.
    current = torch.stack((last[:, :2]-last[:, 2:4], stem), 1)
    motion = (history[:, 1:]-history[:, :-1]).reshape(len(last), -1, 2)
    diff = (goal[:, 2:]-last[:, 2:]).reshape(-1, 2, 2)
    x = torch.cat((current, 5*motion, diff), 1) @ basis
    return x.flatten(1), basis


class Framed(nn.Module):
    def __init__(self, video, rotate=True):
        super().__init__()
        self.video = video
        self.rotate = rotate
        self.head = mlp(8+6*(HISTORY-1), 204, 2)
        self.slow = False

    def predict(self, h, goal):
        x, basis = inputs(h, goal, self.rotate)
        local = self.head(x)
        if self.slow:
            # A test-time ablation. Taper the amplitude only in the vicinity
            # of the target, using the observed visual displacement and rotation.
            error = x[:, -4:-2].norm(dim=-1)+.5*x[:, -2:].norm(dim=-1)
            local = local*(error/.30).clamp_max(1.)[:, None]
        return (basis @ local.unsqueeze(-1)).squeeze(-1)

    def forward(self, history, goal):
        return self.predict(decode(self.video, history), decode(self.video, goal))


def train(video, observations, pairs, actions, seed, steps, rotate):
    rng = np.random.default_rng(seed+10)
    torch.manual_seed(seed+73)
    policy = Framed(video, rotate)
    opt = torch.optim.AdamW(policy.head.parameters(), lr=.002, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    offsets = torch.arange(1-HISTORY, 1)
    for _ in range(steps):
        i, t, f = torch.from_numpy(pairs[rng.integers(len(pairs), size=BATCH)]).T
        history = observations[i[:, None], (t[:, None]+offsets).clamp_min(0)]
        pred = policy.predict(history, observations[i, f])
        hold = policy.predict(history, history[:, -1])
        loss = (pred-actions[i, t]).square().mean()+.75*hold.square().mean()
        update(loss, opt, policy.head.parameters())
        schedule.step()
    return policy.eval()


def run(base, scale, seed, source):
    torch.set_num_threads(1)
    pool = base/f'pool{scale}'
    dest = pool/f'seed{seed}'/source/'frames'
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'done.json').exists():
        return
    cfg = json.loads((pool/'counts.json').read_text())
    archive, suite = pool/(source+'.npz'), base/'test200.npz'
    if digest(archive) != cfg[source]['sha'] or digest(suite) != cfg['test_sha']:
        raise ValueError('Input mismatch')
    path = base.parent/f'seed{seed}'/'video.pt'
    video = Video()
    video.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    video.eval().requires_grad_(False)
    with np.load(archive) as data:
        z = encode(video, data['states'])
        actions = torch.as_tensor(data['actions'], dtype=torch.float32)
    if len(z)*24 != 20088*scale:
        raise ValueError('Incorrect data budget')
    pairs = useful(z)
    features = torch.cat([decode(video, block) for block in z.split(128)])
    print('Available pairs', len(pairs), flush=True)
    for rotate in (True, False):
        model = train(video, features, pairs, actions, seed, scale*1800, rotate)
        name = 'local' if rotate else 'translated'
        torch.save(model.head.state_dict(), dest/(name+'.pt'))
        evaluate_model(name, model, dest, video, seed, suite)
        if rotate:
            model.slow = True
            evaluate_model('local_slow', model, dest, video, seed, suite)
    meta = dict(seed=seed, source=source, job='frames', scale=scale, steps=20088*scale,
                pool=cfg[source]['sha'], tests=cfg['test_sha'], encoder=digest(path))
    (dest/'done.json').write_text(json.dumps(meta, indent=2)+'\n')
    print('Complete', dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--scale', type=int, choices=(1, 5), default=1)
    parser.add_argument('--source', choices=('random', 'aimed'), required=True)
    args = parser.parse_args()
    run(args.base, args.scale, args.seed, args.source)
