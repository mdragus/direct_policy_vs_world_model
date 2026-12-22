"""Recover velocities by deterministic replay of the archived random commands."""
import argparse
import json
from pathlib import Path

import numpy as np

from autonomous import HORIZON, RANDOM_EPISODES, random_start
from prepare import SCALE, rollout, simulator
from zero_demo import digest


def velocity(env):
    return (*env.agent.velocity, *env.block.velocity, env.block.angular_velocity)


class Recorder:
    def __init__(self, env):
        self.env = env

    def reset(self, **kw):
        out = self.env.reset(**kw)
        self.samples = [velocity(self.env)]
        return out

    def step(self, command):
        out = self.env.step(command)
        self.samples.append(velocity(self.env))
        return out


def recover(base):
    src = base/'pool5'/'random.npz'
    source_hash = digest(src)
    if source_hash != json.loads((src.parent/'counts.json').read_text())['random']['sha']:
        raise ValueError('Unexpected replay pool')
    with np.load(src) as f:
        poses, actions = f['states'], f['actions']
    assert actions.shape == (4185, HORIZON, 2)
    collected = np.empty((*poses.shape[:2], 5), dtype=np.float32)
    prefix = np.random.default_rng(87761)
    init = np.random.default_rng(660345)
    rng = np.random.default_rng(183541)
    env = Recorder(simulator())
    try:
        for i in range(len(poses)):
            a, b = (prefix, prefix) if i < RANDOM_EPISODES else (init, rng)
            s, targets = rollout(env, random_start(a), HORIZON, b)
            # Exact matches to the float32 archive are required, including angles.
            if not np.array_equal(s, poses[i]) or not np.array_equal((targets-s[:-1,:2])/SCALE,actions[i]):
                raise ValueError(f'Replay diverged at episode {i}')
            collected[i] = env.samples
            if (i+1)%1000 == 0:
                print('Verified',i+1,'episodes',flush=True)
    finally:
        env.env.close()
    if not np.isfinite(collected).all():
        raise ValueError('Nonfinite velocity')
    target = base/'coordinates'
    target.mkdir(exist_ok=True)
    np.savez_compressed(target/'velocities.npz', velocity=collected, source=source_hash)
    print('Exact replay of', len(actions)*HORIZON, 'steps. Component peaks',
          np.abs(collected).max((0,1)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    recover(parser.parse_args().base)
