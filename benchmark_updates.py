"""Compare one CPU thread with CUDA on the actual T-relative hybrid learning loop."""
from pathlib import Path
from time import perf_counter
import argparse
import json

import numpy as np
import torch

from body_rl import LocalActor, LocalCritics, Projected
from hindsight import BATCH, Replay, TD3
from models import Video
from scale_rl import wider_actor


def benchmark(base, seed=7):
    if not torch.cuda.is_available():
        raise RuntimeError('Use a CUDA host with a CUDA build of PyTorch')
    torch.set_num_threads(1)
    folder = base/'pool5'/f'seed{seed}'/'random'/'actor'
    video = Video()
    video.load_state_dict(torch.load(base.parent/f'seed{seed}'/'video.pt',
                                     map_location='cpu', weights_only=True))
    video = Projected(video.eval().requires_grad_(False))
    # Use actual online data from the first 15 rounds with their requested goals.
    rounds = json.loads((folder/'local_both.json').read_text())['curriculum'][:15]
    with np.load(folder/'local_both_experience.npz') as f:
        states, actions = f['states'], f['actions']
    goals = np.concatenate([states[r['goal_ids'], r['level']] for r in rounds])
    replay = Replay(891+seed, len(goals)+279, 'both')
    replay.add(video, states[:279], actions[:279])
    subset = slice(1395, 1395+len(goals))
    replay.add(video, states[subset], actions[subset], goals)
    print(torch.cuda.get_device_name(), 'batch', BATCH, 'torch', torch.__version__, flush=True)
    for actor in (LocalActor, wider_actor):
        for device in ('cpu', 'cuda'):
            replay.rng = np.random.default_rng(891+seed)
            learner = TD3(204, seed, True, True, (actor, LocalCritics), device=device)
            learner.learn(replay, 64)
            times = []
            for _ in range(3):
                if device == 'cuda':
                    torch.cuda.synchronize()
                start = perf_counter()
                loss = learner.learn(replay, 216)
                if device == 'cuda':
                    torch.cuda.synchronize()
                times.append(216/(perf_counter()-start))
                if not np.isfinite(loss):
                    raise ValueError('Training diverged during timing')
            print(actor.__name__, device, 'updates/s', np.round(times, 2),
                  'median', round(float(np.median(times)), 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    benchmark(parser.parse_args().base)
