"""Exploratory TD3+HER follow-up. Add an imitation penalty on hindsight rows only."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from autonomous import HORIZON, PREFIX
from experiment import coverage_stats, evaluate, write_csv
from hindsight import train_rl
from models import Video
from zero_demo import digest


def run(folder, seed):
    root = folder/f'seed{seed}'
    cfg = json.loads((root/'config.json').read_text())
    if (cfg['seed'] != seed or cfg['train_sha'] != digest(folder/'random.npz')
            or cfg['test_sha'] != digest(folder/'tests.npz')):
        raise ValueError('The original training and test datasets must match')
    torch.set_num_threads(cfg['threads'])
    video = Video()
    video.load_state_dict(torch.load(root/'video.pt', map_location='cpu', weights_only=True))
    video.eval().requires_grad_(False)
    with np.load(folder/'random.npz') as pool:
        states = pool['states'][:PREFIX].copy()
        actions = pool['actions'][:PREFIX].copy()
    actor, s, a, progress, steps = train_rl(video, states, actions, seed, cfg['width'], anchor=True)
    if steps != cfg['online_steps'] or steps+cfg['random_prefix'] != cfg['controller_steps']:
        raise ValueError('Mismatched budgets')
    torch.save(actor.state_dict(), root/'hybrid.pt')
    np.savez_compressed(root/'hybrid_experience.npz', states=s, actions=a)
    (root/'hybrid_curriculum.json').write_text(json.dumps(progress, indent=2)+'\n')
    with np.load(folder/'tests.npz') as data:
        test = {k: data[k] for k in ('test_ids', 'starts', 'goals', 'quiet')}
    args = SimpleNamespace(block_only=True, budget=HORIZON)
    episodes, trace, _ = evaluate(video, actor, test, args, 'cpu', seed, 0)
    np.savez_compressed(root/'hybrid.npz', **trace)
    write_csv(root/'hybrid.csv', [dict(seed=seed, method='hybrid', quiet=int(q), **e)
                                  for q, e in zip(test['quiet'], episodes)])
    print('Complete', seed, coverage_stats(episodes), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args()
    run(args.folder, args.seed)
