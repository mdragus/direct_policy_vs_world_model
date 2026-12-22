"""Matched precision versus actor width, conditional on the three training seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_shaping import METRICS, SUITES, read_seed
from autonomous import PREFIX
from experiment import write_csv
from summarize_contact import SEEDS
from zero_demo import digest

ARMS = ('local_both', 'local_precision', 'local_wide', 'local_wide_precision')
COLUMNS = (*METRICS, 'ever90_pct', 'end90_pct', 'lost_pct')
EFFECTS = {
    'reward@204': [-1, 1, 0, 0],
    'reward@408': [0, 0, -1, 1],
    'width@normal': [-1, 0, 1, 0],
    'width@precision': [0, -1, 0, 1],
    'joint_vs_base': [-1, 0, 0, 1],
    'interaction': [1, -1, -1, 1],
}


def audit(base):
    suite, pool = base/'test200.npz', base/'pool5'/'random.npz'
    hashes = dict(data=digest(pool), test=digest(suite))
    with np.load(suite) as f, np.load(pool) as p:
        test = dict(f)
        for k in ('states', 'actions'):
            test[k] = p[k][:PREFIX*5]
    np.testing.assert_array_equal(test['test_ids'], np.arange(200))
    scores = []
    for seed in SEEDS:
        folder = base/'pool5'/f'seed{seed}'/'random'/'actor'
        for i, name in enumerate(ARMS):
            meta = json.loads((folder/f'{name}.json').read_text())
            state = torch.load(folder/f'{name}.pt', map_location='cpu', weights_only=True)
            count = sum(v.numel() for v in state.values())
            if count != (46514 if i < 2 else 176258) or meta.get('precision', False) != bool(i % 2):
                raise ValueError(f'Wrong actor size or objective for {name}')
        scores.append(read_seed(base, seed, test, hashes, [], arms=ARMS))
    raw = np.stack(scores)
    return np.concatenate((raw, 100.*(raw[..., :2] > 90.), raw[..., 2:3]-raw[..., 3:4]), -1)


def summarize(base, raw):
    out = base/'capacity'
    out.mkdir(exist_ok=True)
    summary, comparisons, trials = [], [], []
    draws = np.random.default_rng(392).integers(100, size=(10000, 100))
    for suite, subset in SUITES.items():
        sample = raw[:, :, subset]
        print(suite, 'best final ever95 end95 ever90 end90 lost / ever95 by seed / end95 by seed')
        for j, arm in enumerate(ARMS):
            x = sample[:, j]
            mean = x.mean((0, 1))
            hits = np.rint(x[:, :, 2:4].sum(1)/100).astype(int)
            counts = np.rint(3*mean[[2, 3, 8, 9, 10]]).astype(int)
            print(arm, *(f'{v:.2f}' for v in mean[:2]), *counts, '/', *hits[:,0], '/', *hits[:,1])
            entry = dict(suite=suite, arm=arm, **dict(zip(COLUMNS, mean)))
            for k, seed in enumerate(SEEDS):
                entry[f'ever_{seed}'], entry[f'end_{seed}'] = hits[k]
                for i, task in enumerate(np.arange(200)[subset]):
                    trials.append(dict(suite=suite, task=task, seed=seed, arm=arm,
                                       **dict(zip(COLUMNS, x[k, i]))))
            summary.append(entry)
        for effect, contrast in EFFECTS.items():
            # Average seeds inside each task before bootstrapping.
            delta = np.einsum('satm,a->tm', sample, contrast)/len(SEEDS)
            lo, hi = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
            avg = delta.mean(0)
            print(effect, *(f'{COLUMNS[k]} {avg[k]:+.2f} [{lo[k]:+.2f},{hi[k]:+.2f}]'
                            for k in (1, 2, 3)))
            for metric, value, low, high in zip(COLUMNS, avg, lo, hi):
                comparisons.append(dict(suite=suite, effect=effect, metric=metric, delta=value,
                                        low=low, high=high))
    for name, data in [('summary', summary), ('comparisons', comparisons), ('trials', trials)]:
        write_csv(out/f'{name}.csv', data)
    print('Verified', len(trials), 'trials')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    args = parser.parse_args()
    summarize(args.base, audit(args.base))
