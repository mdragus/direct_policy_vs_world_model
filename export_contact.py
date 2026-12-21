"""Export replayable trial examples and all measured scores after the overnight grid."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze import bootstrap
from autonomous import coverage, blocks
from experiment import write_csv
from summarize_contact import compare, read_group, METRICS, SEEDS
from zero_demo import digest


def extend_rl(base, summary, paired, scale=1):
    """Check both T-relative actors and the original TD3 actor against identical tasks."""
    results = {}
    methods = ('td3', 'local_td3', 'local_hybrid') if scale == 1 else ('td3', 'local_hybrid')
    cfg = json.loads((base/f'pool{scale}'/'counts.json').read_text())
    with np.load(base/'test200.npz') as data:
        goals, starts = data['goals'], data['starts']
    for seed in SEEDS:
        root = base/f'pool{scale}'/f'seed{seed}'/'random'/'actor'
        for name in methods:
            if name != 'td3' or scale != 1:
                info = json.loads((root/(name+'.json')).read_text())
                if (info['online'] != 13392*scale or info['curriculum'][-1]['controller_steps'] != 20088*scale
                        or info['test'] != cfg['test_sha'] or info['data'] != cfg['random']['sha']
                        or info['video'] != digest(base.parent/f'seed{seed}'/'video.pt')):
                    raise ValueError('Mismatched RL data')
            with (root/(name+'.csv')).open() as f:
                rows = list(csv.DictReader(f))
            if [int(r['task']) for r in rows] != list(range(200)):
                raise ValueError('Unexpected task order')
            x = np.array([[float(r[k]) for k in METRICS] for r in rows])
            with np.load(root/(name+'.npz')) as f:
                np.testing.assert_allclose(f['goals'], goals)
                np.testing.assert_allclose(f['states'][0, :, :4], starts[:, :4], atol=.005)
                if f['commands'].shape != (24, 200, 2):
                    raise ValueError('Unexpected command count')
                trace = f['coverage']
                np.testing.assert_allclose(coverage(blocks(f['states']), blocks(goals)), trace,
                                           atol=1.e-5, rtol=0)
                np.testing.assert_allclose(np.stack((trace.max(0), trace[-1]), 1), x[:, :2])
                np.testing.assert_array_equal(x[:, 2:4], x[:, :2] > .95)
            results[seed, name] = x
        for job, name in [('offline', 'direct'), ('hybrid_hold', 'hybrid_hold')]:
            results[seed, name] = read_group(base, scale, 'random', job, seed)[name]
    for label, sl in [('original', slice(100)), ('fresh', slice(100, 200))]:
        for name in methods:
            values = np.stack([results[seed, name][sl] for seed in SEEDS])
            line = dict(zip(METRICS, 100*values.mean((0, 1))))
            summary.append(dict(steps=20088*scale, suite=label, data='random', method=name, **line,
                                **{f'final_{s}': 100*values[i, :, 1].mean() for i, s in enumerate(SEEDS)}))
            for other in ['direct']+({'td3': [], 'local_td3': ['td3'],
                                       'local_hybrid': ['hybrid_hold']}[name]):
                delta = (values-np.stack([results[s, other][sl] for s in SEEDS])).mean(0)
                paired.append(dict(steps=20088*scale, suite=label, data='random', method=name,
                                   contrast='vs_random_direct' if other == 'direct' else 'effect_of_frame',
                                   baseline_data='random', baseline=other, best_pp=bootstrap(delta[:, 0]),
                                   final_pp=bootstrap(delta[:, 1])))


def examples(base, scaled=False):
    """Pick cases by rank, then use the same start and goal for every controller."""
    root = base/'pool5'/'seed17'/'random'/'frames'
    with np.load(root/'local_slow.npz') as data:
        order = np.argsort(data['coverage'][-1, 100:], kind='stable')+100
        ids = order[[24, 49, 89]]
        samples = [dict(id=int(i), goal=data['goals'][i].tolist(), runs={}) for i in ids]
    for scale in (1, 5):
        src = base/f'pool{scale}'/'seed17'/'random'
        choices = {'direct': 'offline', 'planner': 'offline', 'hybrid_hold': 'hybrid_hold',
                   'local': 'frames', 'local_slow': 'frames'}
        if scale == 1:
            choices.update(td3='actor', local_td3='actor', local_hybrid='actor')
        elif scaled:
            choices.update(td3='actor', local_hybrid='actor')
        for name, job in choices.items():
            with np.load(src/job/(name+'.npz')) as data:
                for sample in samples:
                    i = sample['id']
                    np.testing.assert_allclose(sample['goal'], data['goals'][i])
                    states = data['states'][:, i]
                    if sample['runs']:
                        initial = next(iter(sample['runs'].values()))[0][:5]
                        np.testing.assert_allclose(states[0], initial, atol=.0001)
                    arr = np.column_stack((states, data['coverage'][:, i]))
                    sample['runs'][str(scale)+'_'+name] = arr.round(5).tolist()
    return samples


def export(base, scaled=False):
    summary = compare(base, [1, 5], frames=True)
    with (base/'paired-all.csv').open() as f:
        paired = list(csv.DictReader(f))
    extend_rl(base, summary, paired)
    if scaled:
        extend_rl(base, summary, paired, scale=5)
    if len(summary) != (82 if scaled else 78):
        raise ValueError('Incomplete result grid')
    write_csv(base/'results.csv', summary)
    write_csv(base/'contrasts.csv', paired)
    (base/'replays.json').write_text(json.dumps(examples(base, scaled), separators=(',', ':')))
    print('Verified all', len(summary), 'summary rows,', len(paired), 'paired comparisons', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--scaled', action='store_true', help='Include fivefold TD3 and T-relative hybrid runs')
    args = parser.parse_args()
    export(args.base, args.scaled)
