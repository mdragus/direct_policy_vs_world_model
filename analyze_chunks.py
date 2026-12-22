"""Check commands, matched budgets and goal overlap for parallel and causal PushT policies."""
import argparse
import json
from pathlib import Path

import numpy as np

from autonomous import blocks, coverage
from chunks import INTERVALS, SEEDS, UPDATES, BATCH
from experiment import write_csv
from prepare import SCALE
from zero_demo import digest

MODELS = ('mlp1', 'attn1', 'mlp10', 'attn10', 'attn10m', 'ar10', 'ar10m', 'synthetic', 'mixed')
METRICS = ('best_pct', 'final_pct', 'ever_pct', 'end_pct')


def scores(curve):
    peak, end = curve.max(0), curve[-1]
    return 100*np.column_stack((peak, end, peak > .95, end > .95))


def check_plan(first, trace, n):
    local, world, axes = (first[k] for k in ('local', 'world', 'basis'))
    np.testing.assert_allclose(local @ axes.transpose(0, 2, 1), world, atol=1e-6)
    offset = np.clip(world[:, :n].transpose(1, 0, 2), -2, 2) * SCALE
    target = np.clip(trace['states'][:n, :, :2]+offset, 0., 512.)
    np.testing.assert_allclose(trace['commands'][:n], target, atol=1e-4, rtol=0.)


def read_seed(base, seed, test, hashes, examples):
    result = {}
    for directory, tags in [('chunks', MODELS[:4]), ('causal', MODELS[4:7]), ('distill', MODELS[7:])]:
        root = base/directory/f'seed{seed}'
        meta = json.loads((root/'done.json').read_text())
        expected = dict(**hashes, seed=seed, encoder=digest(base.parent/f'seed{seed}'/'video.pt'),
                        steps=100440, batch=BATCH, updates=UPDATES)
        if any(meta[k] != v for k, v in expected.items()) or set(meta['models']) != set(tags):
            raise ValueError(f'Invalid training record for {root}')
        if directory == 'chunks':
            counts = meta['counts']
        else:
            if meta['counts'] != counts or meta['draws'] != UPDATES*BATCH:
                raise ValueError('Inconsistent sampling budgets')
        if directory == 'distill':
            teacher = base/'chunks'/f'seed{seed}'/'attn10.pt'
            if meta['teacher'] != digest(teacher):
                raise ValueError('Mismatched teacher')
        for tag in tags:
            with np.load(root/f'{tag}_first.npz') as f:
                first = dict(f)
            for interval in (INTERVALS if tag not in ('attn1', 'mlp1') else [1]):
                name = f'{tag}_r{interval}'
                with np.load(root/f'{name}.npz') as f:
                    trace = dict(f)
                for key in ['test_ids', 'goals']:
                    np.testing.assert_array_equal(test[key], trace[key])
                states, curve = trace['states'], trace['coverage']
                if states.shape != (25, 200, 5) or trace['commands'].shape != (24, 200, 2):
                    raise ValueError('Incomplete rollout')
                np.testing.assert_allclose(states[0, :, :4], test['starts'][:, :4], atol=.005)
                if not np.isfinite(curve).all() or not np.isfinite(trace['commands']).all():
                    raise ValueError('Nonfinite actions or scores')
                np.testing.assert_allclose(curve, coverage(blocks(states), blocks(test['goals'])),
                                           atol=1e-5, rtol=0)
                check_plan(first, trace, interval)
                result[name] = scores(curve)
                # Preselected first task of the second 100, first seed.
                if seed == SEEDS[0] and tag in ('ar10', 'attn10', 'synthetic') and interval in (1, 10):
                    i = 100
                    examples[name] = dict(task=i, seed=seed, goal=test['goals'][i, 2:].tolist(),
                                          **{k: a[i].tolist() for k, a in first.items()},
                                          states=states[:, i].round(5).tolist(),
                                          commands=trace['commands'][:, i].round(5).tolist(),
                                          overlap=curve[:, i].round(6).tolist())
    return result


def references(tag, interval):
    if tag == 'attn1':
        return ['mlp1_r1']
    if tag == 'mlp1':
        return []
    refs = {'mlp10': ['mlp1_r1'], 'attn10': ['attn1_r1', f'mlp10_r{interval}'],
            'ar10': [f'attn10_r{interval}'], 'attn10m': [f'attn10_r{interval}'],
            'mixed': [f'ar10_r{interval}', f'synthetic_r{interval}'],
            'synthetic': [f'ar10_r{interval}', f'attn10_r{interval}'],
            'ar10m': [f'ar10_r{interval}', f'attn10m_r{interval}']}[tag]
    return refs + ([f'{tag}_r1'] if interval != 1 else [])


def analyze(base):
    out = base/'chunk_results'
    out.mkdir(exist_ok=True)
    suite, pool = base/'test200.npz', base/'pool5'/'random.npz'
    with np.load(suite) as f:
        test = dict(f)
    np.testing.assert_array_equal(test['test_ids'], np.arange(200))
    hashes = dict(pool=digest(pool), suite=digest(suite))
    examples = {}
    results = [read_seed(base, s, test, hashes, examples) for s in SEEDS]
    draws = np.random.default_rng(392).integers(100, size=(10000, 100))
    summary, comparisons, trials = [], [], []
    for suite_name, subset in [('fresh', slice(100, 200)), ('original', slice(100))]:
        raw = {m: np.stack([run[m][subset] for run in results]) for m in results[0]}
        for name, x in raw.items():
            tag, interval = name.split('_r')
            values = x.mean((0, 1))
            row = dict(suite=suite_name, arm=name, **dict(zip(METRICS, values)),
                       ever=round(3*values[2]), end=round(3*values[3]),
                       **{f'final_{seed}': x[k, :, 1].mean() for k, seed in enumerate(SEEDS)})
            summary.append(row)
            if suite_name == 'fresh':
                print(name, *(round(float(v), 2) for v in values[:2]), row['ever'], row['end'])
            for k, seed in enumerate(SEEDS):
                for i, task in enumerate(test['test_ids'][subset]):
                    trials.append(dict(seed=seed, task=task, suite=suite_name, arm=name,
                                       **dict(zip(METRICS, x[k, i]))))
            for ref in references(tag, int(interval)):
                diff = (x - raw[ref]).mean(0)
                # All three training seeds for a task travel together in a bootstrap draw.
                lo, hi = np.quantile(diff[draws].mean(1), [.025, .975], axis=0)
                for metric, d, low, high in zip(METRICS, diff.mean(0), lo, hi):
                    comparisons.append(dict(suite=suite_name, arm=name, reference=ref,
                                            metric=metric, difference=d, low=low, high=high))
    for name, rows in [('summary', summary), ('comparisons', comparisons), ('trials', trials)]:
        write_csv(out/f'{name}.csv', rows)
    (out/'examples.json').write_text(json.dumps(examples, allow_nan=False))
    print('Verified', len(trials), 'trials')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    analyze(parser.parse_args().base)
