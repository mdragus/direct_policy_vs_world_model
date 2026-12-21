"""Run one seed of the demonstration-free PushT comparison on CPU."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from autonomous import HORIZON, PREFIX, RANDOM_EPISODES
from experiment import coverage_stats, evaluate, write_csv
from hindsight import BATCH, HINDSIGHT, SCHEDULE, encode, train_rl
from models import HISTORY
from prepare import LAG
from train import UNROLL, fit, pretrain

WIDTH = 192
UPDATES = 1800
METHODS = ('direct', 'planner', 'td3_her', 'direct_shared', 'planner_shared')


def windows(seed, episodes, steps=UPDATES):
    """Sample the original history and goal windows on fixed-size random episodes."""
    rng = np.random.default_rng(seed+10)
    base = rng.integers(episodes, size=(steps, BATCH))*(HORIZON+1)
    offset = rng.integers(HORIZON-UNROLL+1, size=base.shape)
    past = base[..., None]+np.maximum(0, offset[..., None]+np.arange(1-HISTORY, 1))
    future = base+offset+rng.integers(1, np.minimum(LAG, HORIZON-offset)+1)
    return np.concatenate((past, future[..., None]), -1)


def offline(video, s, a, seed):
    if s.shape != (RANDOM_EPISODES, HORIZON+1, 5) or a.shape != (RANDOM_EPISODES, HORIZON, 2):
        raise ValueError('Incorrect transition budget')
    z = encode(video, s).flatten(0, 1)
    actions = np.zeros((*s.shape[:2], 2), dtype=np.float32)
    actions[:, :-1] = a
    src = (z, torch.from_numpy(actions.reshape(-1, 2)))
    batches = torch.as_tensor(windows(seed, len(s)))
    lengths = np.full(len(s), HORIZON+1)
    # Use the original paired trainer with both references set to the same buffer.
    direct, planner, stats = fit([src, src], lengths, np.zeros(len(s), dtype=bool),
                                 batches, WIDTH, seed, block_only=True)
    return direct, planner, stats


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(folder, seed, threads=1):
    torch.set_num_threads(threads)
    out = folder/f'seed{seed}'
    out.mkdir(exist_ok=False)
    with np.load(folder/'random.npz') as f:
        s, a, videos = f['states'], f['actions'], f['video']
    counts = json.loads((folder/'counts.json').read_text())
    if videos.shape != (240, 65, 5) or counts['pretrain'] != 15360 or counts['random'] != 20088:
        raise ValueError('Incorrect random data budget')
    video, losses = pretrain(videos, 1200, BATCH, seed, 'cpu')
    torch.save(video.state_dict(), out/'video.pt')
    actor, online_s, online_a, progress, spent = train_rl(video, s[:PREFIX].copy(), a[:PREFIX].copy(), seed)
    if spent != counts['online'] or spent+counts['prefix'] != counts['random']:
        raise RuntimeError('Simulated step mismatch')
    (out/'curriculum.json').write_text(json.dumps(progress, indent=2)+'\n')
    np.savez_compressed(out/'experience.npz', states=online_s, actions=online_a)
    torch.save(actor.state_dict(), out/'actor.pt')
    print('Training original heads on fully random data', flush=True)
    direct, planner, random_stats = offline(video, s, a, seed)
    print('Training original heads on the exact RL experience', flush=True)
    bc_same, wm_same, shared_stats = offline(video, online_s, online_a, seed)
    heads = dict(zip(METHODS, (direct, planner, actor, bc_same, wm_same)))
    torch.save({name: net.state_dict() for name, net in heads.items()}, out/'heads.pt')
    # Test data is first loaded here, once all five controllers are frozen.
    with np.load(folder/'tests.npz') as f:
        test = {name: f[name] for name in ('test_ids', 'starts', 'goals', 'quiet')}
    args = SimpleNamespace(block_only=True, iters=3, horizon=5, budget=HORIZON)
    rows, summary = [], []
    for method, model in heads.items():
        samples = 64 if method.startswith('planner') else 0
        episodes, trace, ms = evaluate(video, model.eval(), test, args, 'cpu', seed, samples)
        if len(trace['commands']) != HORIZON or len(episodes) != counts['tests']:
            raise ValueError('Test budget mismatch')
        np.savez_compressed(out/(method+'.npz'), **trace)
        rows.extend(dict(seed=seed, method=method, quiet=int(q), **e)
                    for q, e in zip(test['quiet'], episodes))
        stats = coverage_stats(episodes)
        summary.append(dict(seed=seed, method=method, **stats, batch_ms=ms))
        print(seed, method, {key: round(v, 4) for key, v in stats.items()}, flush=True)
        write_csv(out/'episodes.csv', rows)
        write_csv(out/'summary.csv', summary)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    config = dict(commit=commit, seed=seed, device='cpu', threads=threads, torch=torch.__version__,
                  python=platform.python_version(), numpy=np.__version__, width=WIDTH,
                  pretraining_steps=counts['pretrain'], controller_steps=counts['random'],
                  online_steps=spent, random_prefix=counts['prefix'], schedule=SCHEDULE,
                  batch=BATCH, hindsight_per_batch=HINDSIGHT, evaluation_steps=HORIZON*counts['tests'],
                  train_sha=digest(folder/'random.npz'), test_sha=digest(folder/'tests.npz'),
                  video=losses, random_fit=random_stats, shared_fit=shared_stats)
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    print('Complete', out, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--threads', type=int, default=1)
    args = p.parse_args()
    run(args.folder, args.seed, args.threads)
