"""Keep the original TD3 and HER settings and express the actor and critics in T axes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from autonomous import PREFIX
from body_frame import decode, inputs
from contact_runs import evaluate_model
from hindsight import Actor, train_rl
from models import DIM, Video, mlp
from prepare import moving
from zero_demo import WIDTH, digest


class Projected:
    """Keep the replay layout. The two shape coordinates are the decoded stem axis."""
    def __init__(self, video):
        self.video = video

    @torch.no_grad()
    def encode(self, centers, mask):
        z = self.video.encode(centers, mask)
        return F.pad(torch.cat([decode(self.video, x) for x in z.split(1024)]), (0, DIM-6))


class LocalActor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head = mlp(20, width, 2)

    def forward(self, h, g):
        x, basis = inputs(h[..., :6], g[:, :6], True)
        world = (basis @ self.head(x).unsqueeze(-1)).squeeze(-1)
        return 2*torch.tanh(world/2)


class LocalCritics(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q1, self.q2 = mlp(22, width, 1), mlp(22, width, 1)

    def forward(self, h, g, a):
        x, basis = inputs(h[..., :6], g[:, :6], True)
        local_action = (a.unsqueeze(1) @ basis).squeeze(1)
        features = torch.cat((x, local_action), 1)
        return self.q1(features).squeeze(-1), self.q2(features).squeeze(-1)


def run(base, seed):
    torch.set_num_threads(1)
    path = base/'pool1'/f'seed{seed}'/'random'/'actor'
    path.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((base/'pool1'/'counts.json').read_text())
    suite = base/'test200.npz'
    pool = base/'pool1'/'random.npz'
    if cfg['test_sha'] != digest(suite) or cfg['random']['sha'] != digest(pool):
        raise ValueError('Unmatched inputs')
    seed_dir = base.parent/f'seed{seed}'
    video = Video()
    video.load_state_dict(torch.load(seed_dir/'video.pt', map_location='cpu', weights_only=True))
    video.eval().requires_grad_(False)
    projected = Projected(video)
    with np.load(pool) as f:
        states, actions = f['states'][:PREFIX].copy(), f['actions'][:PREFIX].copy()
    # The original actor was fitted before the second test set existed.
    baseline = Actor(WIDTH)
    baseline.load_state_dict(torch.load(seed_dir/'actor.pt', map_location='cpu', weights_only=True))
    evaluate_model('td3', baseline.eval(), path, video, seed, suite)
    for hybrid in (False, True):
        name = 'local_hybrid' if hybrid else 'local_td3'
        if (path/(name+'.json')).exists():
            continue
        model, s, a, progress, online = train_rl(projected, states, actions, seed, 204,
                                                anchor=hybrid, stop=hybrid,
                                                networks=(LocalActor, LocalCritics))
        if online != 13392 or progress[-1]['controller_steps'] != 20088:
            raise ValueError('Incorrect RL budget')
        torch.save(model.state_dict(), path/(name+'.pt'))
        np.savez_compressed(path/(name+'_experience.npz'), states=s, actions=a)
        evaluate_model(name, model, path, projected, seed, suite)
        active = int(sum(moving(ep).sum() for ep in s[PREFIX:]))
        summary = dict(online=online, moving=active, curriculum=progress, seed=seed,
                       video=digest(seed_dir/'video.pt'), test=digest(suite), data=digest(pool))
        (path/(name+'.json')).write_text(json.dumps(summary, indent=2)+'\n')
    print('Complete', path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--seed', type=int, required=True)
    a = p.parse_args()
    run(a.base, a.seed)
