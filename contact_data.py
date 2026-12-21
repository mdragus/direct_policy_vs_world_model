"""Pair goal-blind random and contact-seeking exploration from identical resets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from autonomous import (Counter, HORIZON, PREFIX, RANDOM_EPISODES, goal_bank, random_start,
                        test_suite)
from models import UNIT, pixels, render
from prepare import SCALE, moving, reset_at, rollout, simulator
from zero_demo import digest


def strike(state, rng):
    """Choose a random line through or near the visible block. No goal is used."""
    xy, _ = pixels(render(torch.tensor(state[None], dtype=torch.float32)))
    p, b = xy[0].numpy().reshape(2, 2)*UNIT+256.
    approach = b-p
    distance = np.linalg.norm(approach)
    u = approach/max(distance, 1.e-6)
    perp = np.array([-u[1], u[0]])
    ray = approach+perp*rng.uniform(-48, 48)
    direction = ray/max(np.linalg.norm(ray), 1.e-6)
    speed = rng.uniform(22, 64)
    push = np.clip(round(distance/(.46*speed))+rng.integers(-1, 4), 3, 10)
    retreat = rng.uniform(10, 44)
    return np.stack([direction*(speed if t < push else -retreat if t < push+2 else 0.)
                     for t in range(12)])


def explore(env, start, rng):
    s = reset_at(env, start)
    states, actions = [s], []
    for _ in range(2):
        for delta in strike(s, rng):
            command = np.clip(s[:2]+delta, 0., 512.)
            actions.append((command-s[:2])/SCALE)
            s = env.step(command)[0]
            states.append(s)
    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def prepare_pool(base, scale):
    torch.set_num_threads(1)
    path = base/f'pool{scale}'
    path.mkdir(exist_ok=False)
    env = Counter(simulator())
    old = base.parent
    init = np.random.default_rng(660345)
    rng = np.random.default_rng(183541)
    with np.load(old/'random.npz') as pool:
        original = list(zip(pool['states'], pool['actions']))
    aimed = []
    if scale > 1:
        # Reuse the complete small corpus as a prefix of the larger one.
        with np.load(base/'pool1'/'aimed.npz') as pool:
            aimed = list(zip(pool['states'], pool['actions']))
    try:
        for i in range(len(aimed), RANDOM_EPISODES*scale):
            if i >= len(original):
                s, a = rollout(env, random_start(init), HORIZON, rng)
                original.append((s, (a-s[:-1, :2])/SCALE))
            aimed.append(explore(env, original[i][0][0], np.random.default_rng(829500+i)))
            if (i+1) % 500 == 0:
                print('Paired episodes', i+1, flush=True)
        reused = 20088 if scale == 1 else 40176
        if env.steps+reused != scale*40176:
            raise RuntimeError('Pool accounting failure')
        report = dict(scale=scale, steps_per_pool=20088*scale, reused=reused, new_steps=env.steps)
        for name, pool in [('random', original), ('aimed', aimed)]:
            states, actions = map(np.stack, zip(*pool))
            np.testing.assert_allclose(states[:, 0, :4], [s[0, :4] for s, _ in original], atol=.005)
            bank = goal_bank(states[:PREFIX*scale])
            report[name] = dict(motion=float(np.mean([moving(ep).mean() for ep in states])),
                                bank={k: len(v) for k, v in bank.items()})
            np.savez_compressed(path/(name+'.npz'), states=states, actions=actions)
            report[name]['sha'] = digest(path/(name+'.npz'))
        if scale == 1:
            # The second hundred are held aside until after the design is fixed.
            # Regenerate the first hundred and verify they match the previous suite.
            test, setup = test_suite(env, 200)
            with np.load(old/'tests.npz') as saved:
                for k in saved.files:
                    np.testing.assert_allclose(saved[k], test[k][:100], atol=1.e-5)
            np.savez_compressed(base/'test200.npz', **test)
            report.update(setup=setup, verify=len(test['starts'])*12)
        report['test_sha'] = digest(base/'test200.npz')
        print(json.dumps(report), flush=True)
        (path/'counts.json').write_text(json.dumps(report, indent=2)+'\n')
    finally:
        env.env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='New experiment directory inside the zero-demo run')
    parser.add_argument('--scale', type=int, choices=[1, 5], default=1)
    args = parser.parse_args()
    prepare_pool(args.base, args.scale)
