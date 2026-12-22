"""Audit all four T-relative hybrid reward conditions and compare paired rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from autonomous import blocks, coverage, HORIZON, PREFIX
from experiment import write_csv
from hindsight import SCHEDULE
from reward_shaping import DIAMETER, WEIGHTS, angle_error, separation
from scale_rl import MODES
from summarize_contact import SEEDS
from zero_demo import digest

ARMS = ('local_hybrid', 'local_align', 'local_near', 'local_both')
SUITES = {'fresh': slice(100, 200), 'original': slice(100)}
METRICS = ('best_pct', 'final_pct', 'ever_pct', 'end_pct', 'end_degrees',
           'mean_degrees', 'far_pct', 'distance_px')


def measurements(states, goals, overlap):
    """Mean distances and angles use all 24 post-action states, including after a hit."""
    angle = np.rad2deg(angle_error(states[1:, :, 4], goals[None, :, 4]))
    distance = separation(states[1:])
    best, final = overlap.max(0), overlap[-1]
    return np.column_stack((100*best, 100*final, 100*(best > .95), 100*(final > .95),
                            angle[-1], angle.mean(0), 100*(distance > DIAMETER).mean(0),
                            distance.mean(0)))


def read_seed(base, seed, test, hashes, replays, arms=ARMS):
    folder = base/'pool5'/f'seed{seed}'/'random'/'actor'
    schedule, initial, rows = None, None, []
    for arm in arms:
        meta = json.loads((folder/f'{arm}.json').read_text())
        expected = dict(seed=seed, online=66960, video=digest(base.parent/f'seed{seed}'/'video.pt'),
                        **hashes)
        if arm != 'local_hybrid':
            expected.update(shaping=MODES[arm], weights=list(WEIGHTS[MODES[arm]]), diameter=DIAMETER)
        if any(meta[k] != v for k, v in expected.items()):
            raise ValueError(f'Mismatch in {arm}, seed {seed}')
        rounds = meta['curriculum']
        if ([x['level'] for x in rounds] != np.repeat(SCHEDULE, 5).tolist()
                or rounds[-1]['controller_steps'] != 100440
                or not np.isfinite([x['q_loss'] for x in rounds]).all()):
            raise ValueError('Invalid curriculum, training budget or critic loss')
        ids = np.array([x['goal_ids'] for x in rounds])
        if schedule is None:
            schedule = ids
        np.testing.assert_array_equal(ids, schedule)
        with np.load(folder/f'{arm}_experience.npz') as exp:
            if (exp['states'].shape != (4185, 25, 5) or exp['actions'].shape != (4185, 24, 2)
                    or exp['actions'].shape[0]*HORIZON != 100440):
                raise ValueError('Unexpected amount of training data')
            for k in ('states', 'actions'):
                np.testing.assert_array_equal(exp[k][:PREFIX*5], test[k])
        with np.load(folder/f'{arm}.npz') as f:
            for k in ('goals', 'test_ids'):
                np.testing.assert_array_equal(test[k], f[k])
            states, scores = f['states'], f['coverage']
            if states.shape != (25, 200, 5) or f['commands'].shape != (24, 200, 2):
                raise ValueError('Unexpected rollout length')
            np.testing.assert_allclose(states[0, :, :4], test['starts'][:, :4], atol=.005)
            if initial is None:
                initial = states[0]
            np.testing.assert_allclose(states[0], initial, atol=1e-6)
            exact = coverage(blocks(states), blocks(test['goals']))
            np.testing.assert_allclose(exact, scores, atol=1e-5, rtol=0)
            if not np.isfinite(scores).all():
                raise ValueError('Non-finite score')
            rows.append(measurements(states, test['goals'], scores))
            if seed == 17:
                for item in replays:
                    i = item['task']
                    item['runs'][MODES[arm]] = np.column_stack((states[:, i], scores[:, i])).round(5).tolist()
    return np.stack(rows)


def analyze(base):
    out = base/'shaping'
    out.mkdir(exist_ok=True)
    suite, pool = base/'test200.npz', base/'pool5'/'random.npz'
    hashes = dict(data=digest(pool), test=digest(suite))
    with np.load(suite) as f, np.load(pool) as p:
        test = dict(f)
        for k in ('states', 'actions'):
            test[k] = p[k][:PREFIX*5]
    np.testing.assert_array_equal(test['test_ids'], np.arange(200))
    # Keep the same three illustrative tasks used in the previous overnight viewer.
    replays = [dict(task=i, goal=test['goals'][i].tolist(), runs={}) for i in (149, 178, 106)]
    raw = np.stack([read_seed(base, seed, test, hashes, replays) for seed in SEEDS])
    summary, comparisons, trials = [], [], []
    # Resample the matched task, keeping all three trained seeds together.
    draws = np.random.default_rng(392).integers(100, size=(10000, 100))
    for suite_name, subset in SUITES.items():
        sample = raw[:, :, subset]
        print(suite_name, *METRICS)
        for j, arm in enumerate(ARMS):
            x = sample[:, j]
            mode = MODES[arm]
            mean = x.mean((0, 1))
            print(mode, *(round(float(v), 3) for v in mean))
            summary.append(dict(suite=suite_name, reward=mode, **dict(zip(METRICS, mean)),
                                ever=round(3*mean[2]), end=round(3*mean[3]),
                                **{f'final_{seed}': x[k, :, 1].mean() for k, seed in enumerate(SEEDS)}))
            for k, seed in enumerate(SEEDS):
                for i, task in enumerate(test['test_ids'][subset]):
                    trials.append(dict(seed=seed, task=task, suite=suite_name, reward=mode,
                                       **dict(zip(METRICS, x[k, i]))))
            for ref in ([0, 1, 2] if j == 3 else ([0] if j else [])):
                delta = (x - sample[:, ref]).mean(0)
                lo, hi = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
                for key, value, low, high in zip(METRICS, delta.mean(0), lo, hi):
                    comparisons.append(dict(suite=suite_name, reward=mode, reference=MODES[ARMS[ref]],
                                            metric=key, difference=value, low=low, high=high))
                    if j == 3 and ref == 0:
                        print(f'  both vs overlap {key}: {value:+.2f} [{low:+.2f}, {high:+.2f}]')
    for name, rows in [('summary', summary), ('comparisons', comparisons), ('trials', trials)]:
        write_csv(out/f'{name}.csv', rows)
    (out/'examples.json').write_text(json.dumps(replays, allow_nan=False))
    print('Verified', len(trials), 'trials')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    analyze(p.parse_args().base)
