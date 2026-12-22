"""Rotation-only PushT probe. All policies use the same checkpoints as the 100,440-step runs."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from autonomous import blocks, coverage
from body_frame import Framed
from body_rl import LocalActor, Projected
from chunks import AttentionPolicy, Controller, INTERVALS, MLPPolicy, SEEDS
from experiment import write_csv
from hindsight import Actor
from models import Direct, HISTORY, Video, World, advance, cem, pixels, render
from prepare import SCALE, reset_at, simulator
from reward_shaping import angle_error
from scale_rl import MODES
from train import hide_pusher
from zero_demo import WIDTH, digest

ANGLES = [s*a for a in (5, 10, 15, 30, 45, 60, 90, 120, 150) for s in (1,-1)] + [180]
# x from the center of the crossbar, gap between the puck and the top edge.
STARTS = [(0, 6), (0, 30), (0, 60), (-36, 30), (36, 30)]
CENTER = np.array([256., 256.])
MOVES, SUB = 24, 10
CHUNKS = dict(mlp1='chunks', mlp10='chunks', attn1='chunks', attn10='chunks',
              ar10='causal', attn10m='causal', ar10m='causal',
              synthetic='distill', mixed='distill')
POLICIES = ['local', 'local_slow', *MODES, 'planner', 'direct', 'focused', 'hold',
            'hybrid', 'hybrid_hold', 'translated'] + [
                f'{tag}_r{n}' for tag in CHUNKS for n in
                ([1] if tag in ('mlp1','attn1') else INTERVALS)]
FIELDS = ('side', 'round', 'push', 'under', 'push_under', 'ever', 'end')


def center(pose):
    a = pose[..., 4]
    return pose[..., 2:4] + 45*np.stack((-np.sin(a), np.cos(a)), axis=-1)


def suite():
    rows, starts, goals = [], [], []
    for dx, gap in STARTS:
        for angle in ANGLES:
            rows.append(dict(task=len(rows), dx=dx, gap=gap, degrees=angle))
            a = np.deg2rad(angle)
            starts.append([256.+dx, 196.-gap, 256., 211., 0.])
            # Rotate the origin about the simulator's (0,45) reference point.
            # The goal pusher is a constant and hidden before inference.
            goals.append([64., 64., 256.+45*np.sin(a), 256.-45*np.cos(a), a])
    return rows, np.asarray(starts), np.asarray(goals)


def classify(states):
    """Score the pusher path until the first significant T motion, at 100 Hz.

    Use the initial frame throughout, so block spin cannot count as a detour.
    The 72 px gate allows 3 px for compliance at the outer corner (60+15).
    A complete bypass must reach the stem half and start a push from there.
    Under requires getting behind the bottom tip of the stem.
    """
    shift = np.linalg.norm(center(states) - CENTER, axis=-1)
    moved = (shift > 2.) | (np.rad2deg(angle_error(states[:, 4], 0.)) > 2.)
    onset = int(np.argmax(moved)) if moved.any() else len(states)
    x, y = (states[:onset, :2]-CENTER).T
    outside = np.maximum.accumulate(np.abs(x) >= 72.)
    passed = outside & (y >= -15.)
    lower = outside & (y >= 0.)
    behind = outside & (y >= 75.) & (np.abs(x) <= 30.)
    # Require actual movement, with the puck still on the specified side.
    px, py = states[min(onset, len(states)-1), :2]-CENTER
    pushes = onset < len(states)
    return dict(side=int(passed.any()), round=int(lower.any()),
                push=int(lower.any() and pushes and py >= 0),
                under=int(behind.any()), push_under=int(behind.any() and pushes and
                                                        py >= 75 and abs(px) <= 30),
                onset=onset if pushes else -1, depth=round(float(y.max()), 2))


def load_weights(model, path):
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval().requires_grad_(False)


def policy(base, seed, name, video):
    root = base/'pool5'/f'seed{seed}'/'random'
    pv = Projected(video)
    if '_r' in name:
        tag, n = name.rsplit('_r', 1)
        path = base/CHUNKS[tag]/f'seed{seed}'/(tag+'.pt')
        k = 1 if tag in ('mlp1', 'attn1') else 10
        model = (MLPPolicy(k) if tag.startswith('mlp') else
                 AttentionPolicy(k, causal=tag in ('ar10', 'ar10m', 'synthetic', 'mixed')))
        return pv, Controller(load_weights(model, path), int(n)).eval(), path
    if name in ('local', 'local_slow', 'translated'):
        model = Framed(video, rotate=name!='translated')
        model.slow = name=='local_slow'
        path = root/'frames'/('translated.pt' if name=='translated' else 'local.pt')
        load_weights(model.head, path)
        return video, model.eval(), path
    if name in MODES:
        path = root/'actor'/(name+'.pt')
        if name=='td3':
            return video, load_weights(Actor(WIDTH), path), path
        return pv, load_weights(LocalActor(408 if 'wide' in name else 204), path), path
    if name in ('hybrid', 'hybrid_hold'):
        path = root/name/(name+'.pt')
        return video, load_weights(Actor(WIDTH), path), path
    path = root/'offline'/(name+'.pt')
    return video, load_weights(World(WIDTH) if name=='planner' else Direct(WIDTH), path), path


@torch.inference_mode()
def rollout(video, model, starts, goals, seed, planner, device, *, state_observer=None, score_dims=None,
            moves=MOVES, horizon=5, trajectory_cost=None):
    # The extra measurement hook copies observations after every physics step.
    # The controller receives observations only at the ordinary 10 Hz rate.
    if moves < 1 or horizon < 1:
        raise ValueError('Positive move limit and planning horizon required')
    envs = [simulator() for _ in starts]
    trace = np.empty((moves*SUB+1, len(starts), 5), dtype=np.float64)
    count = np.zeros(len(envs), dtype=int)
    def record(i, env):
        original = env.space.step
        def tick(dt):
            original(dt)
            count[i] += 1
            trace[count[i], i] = env.get_obs()
        env.space.step = tick
        return original
    def embed(states, *, target=False):
        if state_observer is not None:
            return state_observer(states, None if target else envs)
        return video.encode(*pixels(render(torch.as_tensor(states, dtype=torch.float32))))
    originals = []
    try:
        for i, env in enumerate(envs):
            trace[0,i] = reset_at(env, starts[i])
            env.goal_pose = goals[i,2:].copy()
            originals.append(record(i, env))
        np.testing.assert_allclose(trace[0], starts, atol=.005)
        history = embed(trace[0])[:,None].expand(-1,HISTORY,-1)
        goal = hide_pusher(embed(goals, target=True))
        if planner:
            rng = torch.Generator(device=device).manual_seed(seed+881)
            model = model.to(device)
        commands = []
        for t in range(moves):
            if planner:
                if trajectory_cost is not None:
                    trajectory_cost.observe(history[:,-1].to(device))
                action = cem(model, history.to(device), goal.to(device), 64, horizon, 3, rng, 0.,
                             score_dims=score_dims, trajectory_cost=trajectory_cost)
            else:
                action = model(history, goal)
            target = np.clip(trace[t*SUB,:,:2]+SCALE*action.clamp(-2.,2.).cpu().numpy(), 0, 512)
            commands.append(target)
            states = np.stack([e.step(a)[0] for e,a in zip(envs,target)])
            if not (count==(t+1)*SUB).all():
                raise RuntimeError('Unexpected simulator rate')
            np.testing.assert_allclose(trace[(t+1)*SUB], states, atol=1e-5, rtol=0)
            history = advance(history, embed(states))
    finally:
        for env, step in zip(envs, originals):
            env.space.step = step
        for env in envs:
            env.close()
    if not np.isfinite(trace).all():
        raise RuntimeError('Nonfinite trajectory')
    return trace, np.stack(commands)


def measure(trace, goals, tasks, seed, name):
    scores = coverage(blocks(trace[::SUB]), blocks(goals))
    rows = []
    for i, task in enumerate(tasks):
        curve = scores[:, i]
        row = classify(trace[:,i])
        row.update(ever=int(curve.max()>.95), end=int(curve[-1]>.95),
                   initial=float(curve[0]), best=float(curve.max()), final=float(curve[-1]),
                   angle_error=float(np.rad2deg(angle_error(trace[-1,i,4],goals[i,4]))),
                   offset=float(np.linalg.norm(center(trace[-1,i])-CENTER)))
        rows.append(dict(seed=seed, model=name, **task, **row))
    return rows


def summarize(path):
    with (path/'trials.csv').open() as f:
        trials = list(csv.DictReader(f))
    table = []
    for name in dict.fromkeys(r['model'] for r in trials):
        group = [r for r in trials if r['model']==name]
        counts = {k: sum(int(r[k]) for r in group) for k in FIELDS}
        table.append(dict(model=name, n=len(group), **counts,
                          push_ever=sum(int(r['push'])*int(r['ever']) for r in group),
                          push_seeds=sum(any(int(r['push']) for r in group if int(r['seed'])==seed)
                                         for seed in SEEDS),
                          best_pct=100*np.mean([float(r['best']) for r in group]),
                          final_pct=100*np.mean([float(r['final']) for r in group])))
    table.sort(key=lambda r:(-r['push'], -r['round'], -r['ever']))
    write_csv(path/'summary.csv',table)


def run(base, seeds, models, device):
    torch.set_num_threads(1)
    path = base/'rotation'
    path.mkdir(exist_ok=True)
    tasks, starts, goals = suite()
    np.testing.assert_allclose(center(goals), center(starts))
    write_csv(path/'tasks.csv',tasks)
    np.savez(path/'suite.npz',starts=starts,goals=goals)
    trials, meta = [], dict(planner_device=device, checkpoints={})
    for seed in seeds:
        weights = base.parent/f'seed{seed}'/'video.pt'
        video = load_weights(Video(), weights)
        dest = path/f'seed{seed}'
        dest.mkdir(exist_ok=True)
        meta['checkpoints'][str(seed)] = {'video':digest(weights)}
        for name in models:
            start = perf_counter()
            encoder, controller, ckpt = policy(base, seed, name, video)
            meta['checkpoints'][str(seed)][name] = digest(ckpt)
            trace, commands = rollout(encoder, controller, starts, goals, seed, name=='planner', device)
            rows = measure(trace, goals, tasks, seed, name)
            np.savez(dest/(name+'.npz'), trace=trace, commands=commands)
            trials.extend(rows)
            print(seed, name, *(sum(r[k] for r in rows) for k in FIELDS),
                  round(np.mean([r['best'] for r in rows]),3), round(perf_counter()-start,2), flush=True)
        write_csv(path/'trials.csv',trials)
        summarize(path)
    (path/'meta.json').write_text(json.dumps(meta,indent=2))
    print('Complete',len(trials),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    p.add_argument('--models', nargs='+', choices=POLICIES, default=POLICIES)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    a = p.parse_args()
    run(a.base,a.seeds,a.models,a.device)
