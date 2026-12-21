"""Independent PushT trajectories and reachable test cases, with no demo archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import shapely

from prepare import LAG, SCALE, reset_at, rollout, simulator

HORIZON = 24
RANDOM_EPISODES = 837  # 20,088 actions, the pilot controller budget
PREFIX = 279
LEVELS = ((3, .92), (6, .80), (12, .65), (24, .55))
VERTICES = np.array([[-60, 0], [60, 0], [60, 30], [15, 30],
                     [15, 120], [-15, 120], [-15, 30], [-60, 30]], float)


def blocks(states):
    """Exact T polygons for reward computation only. Support arbitrary batch axes."""
    s = np.asarray(states, dtype=float)
    c, u = np.cos(s[..., 4, None]), np.sin(s[..., 4, None])
    dx, dy = VERTICES.T
    xy = np.stack((c*dx-u*dy, u*dx+c*dy), -1) + s[..., None, 2:4]
    return shapely.polygons(xy)


def coverage(left, right):
    return np.clip(shapely.area(shapely.intersection(left, right))/6300., 0., 1.)


class Counter:
    """Count only executed simulator controls. Resets are free for all arms."""
    def __init__(self, env):
        self.env = env
        self.steps = 0

    def reset(self, *args, **kwargs):
        return self.env.reset(*args, **kwargs)

    def step(self, action):
        result = self.env.step(action)
        self.steps += 1
        return result


def random_start(rng):
    # Choose a contact-rich reset distribution without directing any push.
    # Randomize the center of mass, orientation, approach angle, and radius.
    while True:
        center = rng.uniform(150, 362, 2)
        theta, bearing = rng.uniform(-np.pi, np.pi, 2)
        pusher = center + rng.uniform(70, 135)*np.array([np.cos(bearing), np.sin(bearing)])
        origin = center + 45*np.array([np.sin(theta), -np.cos(theta)])
        pose = np.r_[pusher, origin, theta]
        if shapely.distance(blocks(pose), shapely.Point(*pusher)) > 17:
            return pose


def goal_bank(states):
    """Each training task consumes an already counted random prefix, including misses."""
    geo = blocks(states)
    bank = {}
    for horizon, limit in LEVELS:
        ids = np.flatnonzero(coverage(geo[:, 0], geo[:, horizon]) < limit)
        if not len(ids):
            raise ValueError(f'No eligible goals at horizon {horizon}')
        bank[horizon] = ids
    return bank


def test_suite(env, count):
    # Independent seeds. Record all attempted steps, including rejected test tasks.
    rng = np.random.default_rng(922191)
    tests = []
    before = env.steps
    for attempt in range(500*count):
        states, commands = rollout(env, random_start(rng), LAG, rng)
        a, b = blocks(states[[0, -1]])
        if coverage(a, b) >= .55:
            continue
        tests.append((states[0], states[-1], commands, states[3]))
        if len(tests) == count:
            break
    if len(tests) != count:
        raise RuntimeError('Unable to construct test set')
    setup_steps = env.steps-before
    starts, goals, witness, third = map(np.stack, zip(*tests))
    # Replay commands from the archived reset. A saved pose alone does not include
    # the velocities. Also check geometric reward against gym-pusht at each step.
    for start, goal, actions in zip(starts, goals, witness):
        reset_at(env, start)
        env.env.goal_pose = goal[2:].astype(float)
        for a in actions:
            state, _, _, _, info = env.step(a)
            np.testing.assert_allclose(coverage(blocks(state), blocks(goal)), info['coverage'],
                                       atol=1e-5, rtol=0)
        if info['coverage'] < .999:
            raise ValueError('Test witness did not reproduce its goal')
    quiet = coverage(blocks(starts), blocks(third)) > .999
    return dict(test_ids=np.arange(count), starts=starts, goals=goals, witness=witness,
                quiet=quiet), setup_steps


def generate(out, count=100):
    out.mkdir(parents=True, exist_ok=False)
    env = Counter(simulator())
    try:
        videos = []
        for i in range(240):
            rng = np.random.default_rng(100000+i)
            start = env.reset(seed=100000+i)[0]
            videos.append(rollout(env, start, 64, rng)[0])
        pretrain_steps = env.steps
        print('Pretraining frames ready', pretrain_steps, flush=True)
        rng = np.random.default_rng(87761)
        states, actions = [], []
        for i in range(RANDOM_EPISODES):
            s, a = rollout(env, random_start(rng), HORIZON, rng)
            states.append(s)
            actions.append((a-s[:-1, :2])/SCALE)
        states, actions = np.stack(states), np.stack(actions)
        pool_steps = env.steps-pretrain_steps
        if pretrain_steps != 15360 or pool_steps != 20088:
            raise RuntimeError('Step accounting failed')
        bank = goal_bank(states[:PREFIX])
        sizes = {h: len(v) for h, v in bank.items()}
        print('Random pool ready. Curriculum bank sizes', sizes, flush=True)
        tests, setup = test_suite(env, count)
        stats = dict(pretrain=pretrain_steps, random=pool_steps, prefix=PREFIX*HORIZON,
                     online=(RANDOM_EPISODES-PREFIX)*HORIZON, eligible=sizes, tests=count,
                     test_setup=setup, witness_check=count*LAG,
                     delayed=int(tests['quiet'].sum()), total_generation_steps=env.steps)
        np.savez_compressed(out/'random.npz', video=np.stack(videos), states=states, actions=actions)
        np.savez_compressed(out/'tests.npz', **tests)
        (out/'counts.json').write_text(json.dumps(stats, indent=2)+'\n')
        print(json.dumps(stats), flush=True)
    finally:
        env.env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/autonomous'))
    parser.add_argument('--tests', type=int, default=100)
    args = parser.parse_args()
    generate(args.out, args.tests)
