"""Large-budget test of TD3 and T-relative hybrids with optional reward shaping."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from autonomous import PREFIX
from body_rl import LocalActor, LocalCritics, Projected
from contact_runs import evaluate_model
from hindsight import train_rl
from models import Video
from prepare import moving
from reward_shaping import DIAMETER, WEIGHTS
from zero_demo import digest

MODES = {'td3': 'overlap', 'local_hybrid': 'overlap', 'local_align': 'align',
         'local_near': 'near', 'local_both': 'both', 'local_precision': 'both',
         'local_wide': 'both', 'local_wide_precision': 'both'}


def wider_actor(width):
    # Keep the critics and subsequent TD3 noise stream identical to the base run.
    with torch.random.fork_rng(devices=[]):
        wide = LocalActor(2*width)
    LocalActor(width)  # Advance the CPU RNG by exactly the original actor initialization.
    return wide


def run(base, seed, name, device='cpu'):
    torch.set_num_threads(1)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    path = base/'pool5'/f'seed{seed}'/'random'/('actor' if device == 'cpu' else 'actor_cuda')
    path.mkdir(exist_ok=True, parents=True)
    if (path/(name+'.json')).exists():
        return
    cfg = json.loads((base/'pool5'/'counts.json').read_text())
    suite = base/'test200.npz'
    pool = base/'pool5'/'random.npz'
    if cfg['test_sha'] != digest(suite) or cfg['random']['sha'] != digest(pool):
        raise ValueError('Unmatched inputs')
    weights = base.parent/f'seed{seed}'/'video.pt'
    encoder = Video()
    encoder.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    encoder.eval().requires_grad_(False)
    scale = 5
    with np.load(pool) as f:
        states = f['states'][:PREFIX*scale].copy()
        actions = f['actions'][:PREFIX*scale].copy()
    mode = MODES[name]
    wide = name in ('local_wide', 'local_wide_precision')
    precision = name in ('local_precision', 'local_wide_precision')
    settings = dict(shaping=mode, precision=precision, device=device)
    if name != 'td3':
        encoder = Projected(encoder)
        actor = wider_actor if wide else LocalActor
        settings.update(width=204, anchor=True, stop=True, networks=(actor, LocalCritics))
    model, s, a, progress, online = train_rl(encoder, states, actions, seed, scale=scale, **settings)
    if online != 66960 or progress[-1]['controller_steps'] != 100440:
        raise ValueError('Incorrect RL budget')
    torch.save(model.state_dict(), path/(name+'.pt'))
    np.savez_compressed(path/(name+'_experience.npz'), states=s, actions=a)
    evaluate_model(name, model, path, encoder, seed, suite)
    active = int(sum(moving(ep).sum() for ep in s[PREFIX*scale:]))
    summary = dict(online=online, moving=active, curriculum=progress, seed=seed, device=device,
                   shaping=mode, weights=WEIGHTS[mode], diameter=DIAMETER,
                   precision=precision, actor_parameters=sum(p.numel() for p in model.parameters()),
                   video=digest(weights), test=digest(suite), data=digest(pool))
    (path/(name+'.json')).write_text(json.dumps(summary, indent=2)+'\n')
    print('Complete', path, name, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--name', choices=tuple(MODES), required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    a = p.parse_args()
    run(a.base, a.seed, a.name, a.device)
