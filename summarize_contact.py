"""Audit the matched PushT runs and report original and newly generated tasks separately."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import bootstrap
from experiment import write_csv
from zero_demo import digest

SEEDS = (7, 17, 27)
SOURCES = ('random', 'aimed')
GROUPS = {'offline': ('direct', 'focused', 'hold', 'planner'),
          'hybrid_hold': ('hybrid_hold',), 'hybrid': ('hybrid',)}
METRICS = ('best', 'final', 'success', 'final_success', 'moved')


def read_group(base, scale, source, job, seed):
    root = base/f'pool{scale}'
    cfg = json.loads((root/'counts.json').read_text())
    folder = root/f'seed{seed}'/source/job
    meta = json.loads((folder/'done.json').read_text())
    expected = dict(seed=seed, source=source, job=job, scale=scale, steps=20088*scale,
                    pool=cfg[source]['sha'], tests=digest(base/'test200.npz'),
                    encoder=digest(base.parent/f'seed{seed}'/'video.pt'))
    if meta != expected:
        raise ValueError(f'Inconsistent metadata in {folder}')
    scores = {}
    methods = ('local', 'local_slow', 'translated') if job == 'frames' else GROUPS[job]
    for method in methods:
        with (folder/(method+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        if [int(r['task']) for r in rows] != list(range(200)):
            raise ValueError(f'Missing tasks in {folder}')
        metrics = np.array([[float(r[k]) for k in METRICS] for r in rows])
        with np.load(folder/(method+'.npz')) as f, np.load(base/'test200.npz') as test:
            np.testing.assert_array_equal(f['test_ids'], test['test_ids'])
            np.testing.assert_allclose(f['goals'], test['goals'])
            np.testing.assert_allclose(f['states'][0, :, :4], test['starts'][:, :4], atol=.005)
            trace = f['coverage']
            if trace.shape != (25, 200) or f['commands'].shape != (24, 200, 2):
                raise ValueError('Inconsistent evaluation window')
            np.testing.assert_allclose(metrics[:, :2], np.stack([trace.max(0), trace[-1]], 1))
            np.testing.assert_array_equal(metrics[:, 2:4], metrics[:, :2] > .95)
        scores[method] = metrics
    if job in ('hybrid', 'hybrid_hold'):
        info = json.loads((folder/'training.json').read_text())
        if info['steps'] != scale*13392 or info['curriculum'][-1]['controller_steps'] != 20088*scale:
            raise ValueError('RL accounting error')
    return scores


def compare(base, scales, partial=False, frames=False):
    groups = GROUPS.copy()
    if frames:
        groups['frames'] = ('local', 'local_slow', 'translated')
    summary, gaps = [], []
    for scale in scales:
        scores = {}
        for source in SOURCES:
            for job, methods in groups.items():
                paths = [base/f'pool{scale}'/f'seed{s}'/source/job/'done.json' for s in SEEDS]
                if partial and not all(p.exists() for p in paths):
                    continue
                triples = [read_group(base, scale, source, job, seed) for seed in SEEDS]
                for method in methods:
                    scores[source, method] = np.stack([v[method] for v in triples])
        for suite, sub in [('original', slice(0, 100)), ('fresh', slice(100, 200))]:
            print(20088*scale, suite, 'data / method / best / final / success / final success / moved (%)')
            for (source, name), values in scores.items():
                x = values[:, sub]
                means = dict(zip(METRICS, x.mean((0, 1))*100))
                print(f'{source:6} {name:12}', *(f'{val:6.2f}' for val in means.values()))
                per_seed = {f'final_{s}': 100*x[i, :, 1].mean() for i, s in enumerate(SEEDS)}
                summary.append(dict(steps=scale*20088, suite=suite, data=source, method=name,
                                    **means, **per_seed))
                contrasts = [('vs_random_direct', 'random', 'direct')]
                if source == 'aimed':
                    contrasts.append(('effect_of_aiming', 'random', name))
                if name in ['hold', 'hybrid_hold']:
                    contrasts.append(('effect_of_stopping', source,
                                      'focused' if name == 'hold' else 'hybrid'))
                if name == 'local':
                    contrasts.append(('effect_of_rotation', source, 'translated'))
                if name == 'local_slow':
                    contrasts.append(('effect_of_tapering', source, 'local'))
                for label, other_data, other_model in contrasts:
                    ref = (other_data, other_model)
                    if ref not in scores or (source, name) == ref:
                        continue
                    delta = (x-scores[ref][:, sub]).mean(0)
                    gaps.append(dict(steps=scale*20088, suite=suite, data=source, method=name,
                                     contrast=label, baseline_data=other_data, baseline=other_model,
                                     best_pp=bootstrap(delta[:, 0]), final_pp=bootstrap(delta[:, 1])))
    if summary:
        suffix = ('-all' if frames else '') + ('-partial' if partial else '')
        write_csv(base/('summary'+suffix+'.csv'), summary)
        if gaps:
            write_csv(base/('paired'+suffix+'.csv'), gaps)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--scales', type=int, nargs='+', choices=(1, 5), default=[1, 5])
    p.add_argument('--partial', action='store_true', help='Include only methods with all three seeds')
    p.add_argument('--frames', action='store_true', help='Include the additional body-frame policy comparisons')
    a = p.parse_args()
    compare(a.base, a.scales, a.partial, a.frames)
