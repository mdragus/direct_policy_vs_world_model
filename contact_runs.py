"""Compare exploration, hindsight sampling and stopping at matched data budgets.

Each job consumes one data source, one budget, and one training seed. Evaluation
uses the existing 100 tasks followed by an independent set of 100. Models never
receive the commands used to generate test goals or the goal pusher position.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from autonomous import HORIZON, PREFIX, RANDOM_EPISODES, blocks, coverage
from experiment import evaluate, write_csv
from hindsight import BATCH, encode, train_rl
from models import HISTORY, Direct, Video
from prepare import LAG, moving
from train import fit, hide_pusher, update
from zero_demo import WIDTH, digest, windows


def useful(z):
    """All 1..12 step windows showing block change in the shared visual features."""
    # Only sample within an episode. Goal pusher never enters the filtering rule.
    t, f = np.triu_indices(HORIZON+1, k=1)
    keep = (f-t <= LAG) & (t <= HORIZON-3)
    t, f = t[keep], f[keep]
    rows = []
    for start in range(0, len(z), 256):
        batch = z[start:start+256, :, 2:]
        delta = batch[:, f]-batch[:, t]
        change = delta[..., :2].norm(dim=-1)+.5*delta[..., 2:].norm(dim=-1)
        i, j = np.where(change.numpy() > .055)
        rows.append(np.column_stack((start+i, t[j], f[j])))
    return np.concatenate(rows)


def focused(z, actions, seed, steps, stop):
    """Clone an action only when a future goal differs, with optional hold examples."""
    pairs = useful(z)
    rng = np.random.default_rng(seed+10)
    torch.manual_seed(seed+73)
    model = Direct(WIDTH)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    offsets = torch.arange(1-HISTORY, 1)
    for _ in range(steps):
        i, t, f = torch.from_numpy(pairs[rng.integers(len(pairs), size=BATCH)]).T
        history = z[i[:, None], (t[:, None]+offsets).clamp_min(0)]
        pred = model(history, hide_pusher(z[i, f]))
        loss = (pred-actions[i, t]).square().mean()
        if stop:
            hold = model(history, hide_pusher(history[:, -1]))
            loss = loss+.75*hold.square().mean()
        update(loss, opt, model.parameters())
        schedule.step()
    return model.eval()


def offline(video, states, actions, seed, scale):
    z = encode(video, states)
    n = len(states)
    steps = scale*1800
    labels = torch.as_tensor(actions, dtype=torch.float32)
    padded = torch.cat((labels, torch.zeros(n, 1, 2)), 1)
    src = (z.flatten(0, 1), padded.flatten(0, 1))
    direct, world, _ = fit([src, src], np.full(n, HORIZON+1), np.zeros(n, bool),
                           torch.as_tensor(windows(seed, n, steps)), WIDTH, seed, block_only=True)
    yield 'direct', direct
    yield 'focused', focused(z, labels, seed, steps, False)
    yield 'hold', focused(z, labels, seed, steps, True)
    yield 'planner', world


def reinforcement(video, states, actions, seed, scale, path, stop):
    m = PREFIX*scale
    net, s, a, progress, online = train_rl(video, states[:m], actions[:m], seed, WIDTH,
                                           anchor=True, stop=stop, scale=scale)
    if online != scale*13392 or online+m*HORIZON != scale*20088:
        raise RuntimeError('Wrong RL budget')
    active = int(sum(moving(ep).sum() for ep in s[m:]))
    (path/'training.json').write_text(json.dumps(dict(steps=online, moving=active,
                                                       curriculum=progress), indent=2)+'\n')
    np.savez_compressed(path/'experience.npz', states=s, actions=a)
    yield ('hybrid_hold' if stop else 'hybrid'), net


def evaluate_model(name, model, path, video, seed, suite):
    with np.load(suite) as d:
        data = {k: d[k] for k in ['starts', 'goals', 'test_ids']}
    args = SimpleNamespace(block_only=True, budget=24, iters=3, horizon=5)
    rows, trace, _ = evaluate(video, model, data, args, 'cpu', seed, 64 if name == 'planner' else 0)
    scores = trace['coverage']
    if scores.shape != (25, 200):
        raise ValueError('Evaluation budget mismatch')
    np.testing.assert_allclose(coverage(blocks(trace['states']), blocks(data['goals'])), scores,
                               atol=1e-5, rtol=0)
    np.savez_compressed(path/(name+'.npz'), **trace)
    for i, row in enumerate(rows):
        row.update(suite='original' if i < 100 else 'fresh',
                   moved=int(moving(trace['states'][:, i]).any()),
                   final_success=int(row['final'] > .95))
    write_csv(path/(name+'.csv'), rows)
    for part, sub in [('original', rows[:100]), ('fresh', rows[100:])]:
        metrics = [round(100*float(np.mean([r[k] for r in sub])), 2)
                   for k in ('best', 'final', 'success', 'final_success', 'moved')]
        print(name, part, *metrics, flush=True)


def run(base, seed, source, job, scale):
    torch.set_num_threads(1)
    pool = base/f'pool{scale}'
    cfg = json.loads((pool/'counts.json').read_text())
    archive = pool/(source+'.npz')
    suite = base/'test200.npz'
    if cfg[source]['sha'] != digest(archive) or cfg['test_sha'] != digest(suite):
        raise ValueError('Pool or test set changed')
    video = Video()
    weights = base.parent/f'seed{seed}'/'video.pt'
    video.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
    video.eval().requires_grad_(False)
    limit = (RANDOM_EPISODES if job == 'offline' else PREFIX)*scale
    with np.load(archive) as pool_data:
        states = pool_data['states'][:limit].copy()
        actions = pool_data['actions'][:limit].copy()
    if len(states) != limit or len(actions) != limit:
        raise ValueError('Pool too short')
    path = pool/f'seed{seed}'/source/job
    path.mkdir(parents=True, exist_ok=True)
    if (path/'done.json').exists():
        print('Already complete', path)
        return
    print('Start', path, 'best / final / success / final success / moved (%)', flush=True)
    if job == 'offline':
        heads = offline(video, states, actions, seed, scale)
    else:
        heads = reinforcement(video, states, actions, seed, scale, path, job == 'hybrid_hold')
    for name, model in heads:
        torch.save(model.state_dict(), path/(name+'.pt'))
        evaluate_model(name, model, path, video, seed, suite)
    meta = dict(seed=seed, source=source, job=job, scale=scale, steps=20088*scale,
                pool=cfg[source]['sha'], tests=cfg['test_sha'], encoder=digest(weights))
    (path/'done.json').write_text(json.dumps(meta, indent=2)+'\n')
    print('Complete', path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--source', choices=['random', 'aimed'], required=True)
    p.add_argument('--job', choices=['offline', 'hybrid', 'hybrid_hold'], required=True)
    p.add_argument('--scale', type=int, choices=[1, 5], default=1)
    args = p.parse_args()
    run(args.base, args.seed, args.source, args.job, args.scale)
