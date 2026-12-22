"""Audit the two intermediate scores against the archived horizon controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_horizons import read
from experiment import write_csv
from horizon_control import check_trace, score, test_sets, LIMITS, SEEDS
from intermediate_control import ARMS, HORIZON, MOVES, PENALTY, PUCK, PIVOT, DEGREES, observed_repeats
from zero_demo import digest

CONTROLS = {'h5': 5, 'terminal': HORIZON}


def verify(base, seed, arm, tests):
    horizon = CONTROLS.get(arm, HORIZON)
    if arm in CONTROLS:
        src = base/'horizon_control'/f'seed{seed}'/f'h{horizon}'
    else:
        src = base/'intermediate_control'/f'seed{seed}'/arm
    meta = json.loads((src/'meta.json').read_text())
    expected = dict(seed=seed, horizon=horizon, moves=MOVES, samples=64, iterations=3,
                    checkpoint=digest(base/'contact_layer'/f'seed{seed}'/'relu2.pt'),
                    test=digest(base/'test200.npz'))
    if arm in ARMS:
        expected.update(arm=arm, puck_px=PUCK, pivot_px=PIVOT, degrees=DEGREES,
                        penalty=PENALTY if arm=='revisit' else 0.)
    assert all(meta[k]==v for k,v in expected.items()), src
    rebuilt, trials = [], []
    for label, (tasks, starts, goals) in tests.items():
        with np.load(src/f'{label}.npz') as f:
            np.testing.assert_array_equal(goals, f['goals'])
            states = f['states']
            check_trace(states, f['commands'], starts, goals)
            scores, rows = score(states, goals, tasks, label, seed, horizon)
            np.testing.assert_allclose(scores, f['scores'], atol=1e-10, rtol=0)
        repeated = observed_repeats(states)
        assert repeated.shape==scores.shape and not repeated[0].any()
        for row in rows:
            i = row['task'] - (100 if label=='fresh' else 0)
            limit = row['limit']
            count = int(repeated[1:limit+1,i].sum())
            if arm in ARMS:
                row.update(arm=arm, repeats=count)
            rebuilt.append({k:str(v) for k,v in row.items()})
            # Count only moves strictly before first success so holding a
            # solved pose doesn't artificially inflate the unresolved rate.
            before = max(0, row['first']-1) if row['ever'] else limit
            row.update(arm=arm, repeats=count, unresolved_moves=before,
                       unresolved_repeats=int(repeated[1:before+1,i].sum()))
            trials.append(row)
    assert rebuilt==read(src/'trials.csv'), src
    return trials


def summarize(trials):
    summary, paired = [], []
    for suite, n, start in [('fresh',100,100), ('rotation',95,0)]:
        draw = np.random.default_rng(5411).integers(n, size=(10000,n))
        for limit in LIMITS:
            values = {}
            for arm in (*CONTROLS, *ARMS):
                rows = [r for r in trials if r['suite']==suite and r['limit']==limit and r['arm']==arm]
                rows.sort(key=lambda r:(r['seed'],r['task']))
                assert [(r['seed'],r['task']) for r in rows]==[
                    (seed,i) for seed in SEEDS for i in range(start,start+n)]
                metrics = ('ever','end','best','final')
                a = np.array([[r[k] for k in metrics] for r in rows], dtype=float).reshape(len(SEEDS),n,-1)
                values[arm] = a
                total = sum(r['unresolved_moves'] for r in rows)
                repeats = sum(r['unresolved_repeats'] for r in rows)
                summary.append(dict(suite=suite, moves=limit, arm=arm, n=len(rows),
                    solved=int(a[:,:,0].sum()), end=int(a[:,:,1].sum()),
                    best_pct=round(100*a[:,:,2].mean(),3), final_pct=round(100*a[:,:,3].mean(),3),
                    repeat_pct=round(100*sum(r['repeats'] for r in rows)/(len(rows)*limit),3),
                    unresolved_repeat_pct=round(100*repeats/total,3) if total else '',
                    under=sum(int(r['under']) for r in rows) if suite=='rotation' else '',
                    **{f'seed{s}':int(a[i,:,0].sum()) for i,s in enumerate(SEEDS)}))
            missed = (values['h5'][:,:,0]==1) & (values['terminal'][:,:,0]==0)
            for arm, ref in [('best','terminal'), ('revisit','terminal'), ('revisit','best')]:
                delta = values[arm] - values[ref]
                d = 100*delta.mean(axis=0)
                lo,hi = np.percentile(d[draw].mean(axis=1), [2.5,97.5], axis=0)
                for j,k in enumerate(metrics):
                    paired.append(dict(suite=suite, moves=limit, arm=arm, reference=ref, metric=k,
                        delta_pp=round(d[:,j].mean(),3), low=round(lo[j],3), high=round(hi[j],3),
                        improved=int((delta[:,:,j]>0).sum()), worse=int((delta[:,:,j]<0).sum()),
                        h5_only=int(missed.sum()) if k=='ever' else '',
                        recovered=int(values[arm][:,:,0][missed].sum()) if k=='ever' else ''))
    return summary, paired


def audit(base):
    tests = test_sets(base)
    trials = []
    for seed in SEEDS:
        for arm in (*CONTROLS, *ARMS):
            trials.extend(verify(base, seed, arm, tests))
    summary, paired = summarize(trials)
    out = base/'intermediate_control'
    for name, rows in [('trials',trials), ('summary',summary), ('comparisons',paired)]:
        write_csv(out/(name+'.csv'), rows)
    print('Verified', len(trials)//len(LIMITS), 'trajectories and', len(trials), 'budget scores')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    torch.set_num_threads(1)
    audit(p.parse_args().base)
