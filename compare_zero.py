"""Audit demonstration-free PushT runs. Export per-trial metrics and paired estimates."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze import bootstrap
from autonomous import HORIZON, PREFIX, RANDOM_EPISODES, blocks, coverage
from experiment import write_csv
from prepare import SCALE, moving
from zero_demo import METHODS, digest


def check_episodes(s, a):
    if s.shape != (RANDOM_EPISODES, HORIZON+1, 5) or a.shape != (RANDOM_EPISODES, HORIZON, 2):
        raise ValueError('Inconsistent training budget')
    if not np.isfinite(s).all() or not np.isfinite(a).all():
        raise ValueError('Invalid experience')
    return int(sum(moving(ep).sum() for ep in s))


def compare(folder, seeds, hybrid):
    methods = METHODS + (('hybrid',) if hybrid else ())
    with np.load(folder/'tests.npz') as f:
        ids, starts, goals, quiet = [f[k] for k in ('test_ids', 'starts', 'goals', 'quiet')]
    with np.load(folder/'random.npz') as f:
        s, a = f['states'], f['actions']
    train_hash, test_hash = digest(folder/'random.npz'), digest(folder/'tests.npz')
    random_motion = check_episodes(s, a)
    rows, stats, curves, diagnostics = [], {}, {}, []
    n = len(ids)
    if len(set(ids)) != n or len(set(seeds)) != len(seeds):
        raise ValueError('Repeated tasks or seeds')
    for seed in seeds:
        root = folder/f'seed{seed}'
        cfg = json.loads((root/'config.json').read_text())
        if (cfg['seed'], cfg['test_sha'], cfg['train_sha']) != (seed, test_hash, train_hash):
            raise ValueError('Inconsistent seed or data')
        if [cfg[k] for k in ['pretraining_steps', 'controller_steps', 'random_prefix',
                              'online_steps', 'evaluation_steps']] != [15360, 20088, 6696, 13392, 24*n]:
            raise ValueError('Step counts disagree')
        for name in (['td3_her', 'hybrid'] if hybrid else ['td3_her']):
            prefix = 'hybrid_' if name == 'hybrid' else ''
            progress = json.loads((root/(prefix+'curriculum.json')).read_text())
            with np.load(root/(prefix+'experience.npz')) as f:
                x, u = f['states'], f['actions']
            check_episodes(x, u)
            np.testing.assert_allclose(x[:PREFIX], s[:PREFIX])
            np.testing.assert_allclose(u[:PREFIX], a[:PREFIX])
            order = np.concatenate([r['goal_ids'] for r in progress])
            np.testing.assert_allclose(x[PREFIX:, 0, :4], s[order, 0, :4], atol=.005)
            if progress[-1]['controller_steps'] != 20088 or max(order) >= PREFIX:
                raise ValueError('Curriculum leaked additional experience')
            motion = int(sum(moving(ep).sum() for ep in x[PREFIX:]))
            diagnostics.append(dict(seed=seed, method=name, motion=motion, steps=cfg['online_steps'],
                                    hits=sum(r['solved'] for r in progress), attempts=len(order)))
        for method in methods:
            with np.load(root/(method+'.npz')) as f:
                trace, poses, commands = f['coverage'], f['states'], f['commands']
                np.testing.assert_array_equal(ids, f['test_ids'])
                np.testing.assert_allclose(goals, f['goals'])
            if (trace.shape != (25, n) or commands.shape != (24, n, 2)
                    or not np.isfinite(commands).all() or abs(commands-256).max() > 256.001):
                raise ValueError('Invalid evaluation trace')
            np.testing.assert_allclose(poses[0, :, :4], starts[:, :4], atol=.005)
            np.testing.assert_allclose(coverage(blocks(poses), blocks(goals)), trace, atol=1e-5)
            if (np.abs(commands-poses[:-1, :, :2]) > 2*SCALE+.01).any():
                raise ValueError('Out-of-range command')
            best = np.maximum.accumulate(trace, axis=0)
            motion = np.stack([moving(ep) for ep in poses.transpose(1, 0, 2)])
            stats[seed, method] = np.stack([trace[0], best[-1], trace[-1], best[-1]>.95,
                                            motion.any(1)], 1)
            curves[seed, method] = best
            for i, task in enumerate(ids):
                rows.append(dict(seed=seed, method=method, task=int(task), quiet=int(quiet[i]),
                                 initial=trace[0, i], best=best[-1, i], final=trace[-1, i],
                                 success=int(best[-1, i]>.95), moving_steps=int(motion[i].sum())))
    write_csv(folder/'trials.csv', rows)
    print('All poses and budgets verified. Random motion:', random_motion, '/ 20088')
    print('Online exploration', diagnostics)
    result = dict(random_motion=random_motion, online=diagnostics, groups={})
    for label, mask in [('all', np.ones(n, bool)), ('delayed', quiet), ('early', ~quiet)]:
        if not mask.any():
            continue
        print(label, mask.sum(), 'tasks   initial / best / final / success / moved (%)')
        group = {}
        base = np.stack([stats[seed, 'direct'][mask, 1] for seed in seeds])
        for method in methods:
            x = np.stack([stats[seed, method][mask] for seed in seeds])
            estimates = 100*x.mean((0, 1))
            gap = bootstrap((x[:, :, 1]-base).mean(0))
            curve = np.stack([curves[seed, method][:, mask] for seed in seeds]).mean((0, 2))
            print(f'{method:15}', np.round(estimates, 2), 'vs direct', gap)
            group[method] = dict(mean=estimates.tolist(), paired_pp=gap, best_curve=curve.tolist())
        result['groups'][label] = group
    (folder/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[7, 17, 27])
    parser.add_argument('--hybrid', action='store_true')
    args = parser.parse_args()
    compare(args.folder, args.seeds, args.hybrid)
