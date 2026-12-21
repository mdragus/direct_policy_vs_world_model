"""Train and evaluate all five demonstration mixtures on the same held-out tasks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from models import HISTORY, advance, cem, pixels, render
from prepare import LAG, SCALE, moving, reset_at, simulator
from train import PERCENT, encode_train, fit, hide_pusher, indices, pretrain, select


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def coverage_stats(episodes):
    hits = np.array([e["success"] for e in episodes])
    best = np.array([e["best"] for e in episodes])
    init = np.array([e["initial"] for e in episodes])
    return dict(tasks=len(hits), success=hits.mean(), mean_best=best.mean(),
                mean_gain=(best-init).mean(), mean_final=np.mean([e["final"] for e in episodes]))


@torch.inference_mode()
def evaluate(video, controller, data, args, device, seed, samples):
    """Test batched policies on independent environments. Only the scorer reads coverage."""
    n = len(data["test_ids"])
    envs = [simulator() for _ in range(n)]
    states = np.stack([reset_at(e, s) for e, s in zip(envs, data["starts"])])
    for env, g in zip(envs, data["goals"]):
        env.goal_pose = g[2:].astype(float)
    initial = np.array([e._get_coverage() for e in envs])
    if initial.max() >= .55 + 1e-5:
        raise ValueError("Test suite includes trivial initial states")
    def embed(x):
        return video.encode(*pixels(render(torch.as_tensor(x, device=device, dtype=torch.float32))))
    goal = embed(data["goals"])
    if args.block_only:
        goal = hide_pusher(goal)
    history = embed(states)[:, None].expand(-1, HISTORY, -1)
    rng = torch.Generator(device=device).manual_seed(seed+881)
    trajectories, commands, overlap = [states], [], [initial]
    inference = 0.
    for _ in range(args.budget):
        before = perf_counter()
        if samples:
            action = cem(controller, history, goal, samples, args.horizon, args.iters, rng,
                         pusher_weight=0. if args.block_only else .08)
        else:
            action = controller(history, goal)
        relative = action.clamp(-2., 2.).cpu().numpy()
        inference += perf_counter()-before
        # Both output relative setpoints. The same low-level servo converts them to
        # simulator coordinates. Neither controller observes privileged pose.
        targets = np.clip(states[:, :2]+SCALE*relative, 0, 512)
        steps = [e.step(a) for e, a in zip(envs, targets)]
        states = np.stack([step[0] for step in steps])
        overlap.append(np.array([step[-1]["coverage"] for step in steps]))
        trajectories.append(states)
        commands.append(targets)
        history = advance(history, embed(states))
    for env in envs:
        env.close()
    curve = np.stack(overlap)
    if not np.isfinite(curve).all():
        raise RuntimeError("Non-finite coverage")
    rows = []
    for i, task in enumerate(data["test_ids"]):
        hits = np.flatnonzero(curve[:, i] > .95)
        rows.append(dict(task=int(task), initial=initial[i], best=curve[:, i].max(),
                         final=curve[-1, i], success=int(bool(len(hits))),
                         first_success=int(hits[0]) if len(hits) else -1))
    traces = dict(coverage=curve, states=np.stack(trajectories), commands=np.stack(commands),
                  goals=data["goals"], test_ids=data["test_ids"])
    return rows, traces, 1000*inference/args.budget


def check(data):
    lengths = data["lengths"]
    if set(data["train_ids"]) & set(data["test_ids"]):
        raise ValueError("Train/test leakage")
    if len(lengths) != len(data["train_ids"]) or lengths.sum() != len(data["expert"]):
        raise ValueError("Training episode metadata mismatch")
    starts = np.r_[0, lengths.cumsum()[:-1]]
    if not np.allclose(data["expert"][starts], data["random"][starts], atol=.005):
        raise ValueError("Unpaired starts")
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Non-finite dataset")


def run(args):
    path = args.data / "pairs.npz"
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    check(data)
    if args.tests:
        if args.tests > len(data["test_ids"]):
            raise ValueError("Requested more test tasks than are available")
        for key in ("test_ids", "starts", "goals", "witness"):
            data[key] = data[key][:args.tests]
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                         text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    config = dict(vars(args), commit=commit, torch=torch.__version__, python=platform.python_version(),
                  numpy=np.__version__, data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  train_ids=data["train_ids"].tolist(), test_ids=data["test_ids"].tolist())
    (args.out/"config.json").write_text(json.dumps(config, default=str, indent=2)+"\n")
    lengths = data["lengths"]
    print(f"{len(lengths)} pairs, {len(data['test_ids'])} held-out tasks on {device}", flush=True)
    summary, episodes = [], []
    for seed in args.seeds:
        root = args.out / f"seed{seed}"
        root.mkdir()
        video, report = pretrain(data["video"], args.pretrain, args.batch, seed, device)
        torch.save(video.state_dict(), root/"video.pt")
        source = encode_train(video, data, device)
        schedule = indices(lengths, args.steps, args.batch, seed)
        batches = torch.as_tensor(schedule, device=device)
        np.save(root/"windows.npy", schedule)
        for pct in PERCENT:
            use = select(lengths, pct, seed)
            directory = root / f"expert{pct:03}"
            directory.mkdir()
            direct, world, stats = fit(source, lengths, use, batches, args.width, seed, args.block_only)
            stats.update(report)
            stats["expert_ids"] = data["train_ids"][use].tolist()
            train_obs = np.where(np.repeat(use, lengths)[:, None], data["expert"], data["random"])
            ends = lengths.cumsum()
            valid = np.ones(len(train_obs)-1, dtype=bool)
            valid[ends[:-1]-1] = False
            stats["motion"] = float(moving(train_obs)[valid].mean())
            (directory/"train.json").write_text(json.dumps(stats, indent=2)+"\n")
            torch.save(dict(direct=direct.state_dict(), world=world.state_dict()), directory/"heads.pt")
            for samples in (0, *args.samples):
                method = f"cem{samples}" if samples else "direct"
                key = dict(seed=seed, expert_pct=pct, method=method)
                rows, traces, ms = evaluate(video, world if samples else direct,
                                            data, args, device, seed, samples)
                np.savez_compressed(directory/f"{method}.npz", **traces)
                episodes.extend([{**key, **row} for row in rows])
                stats_eval = coverage_stats(rows)
                summary.append({**key, **stats_eval, "batch_ms": ms, "motion": stats["motion"]})
                write_csv(args.out/"summary.csv", summary)
                write_csv(args.out/"episodes.csv", episodes)
                print(f"seed {seed} {pct:3d}% {method:9s} best {stats_eval['mean_best']:.3f} "
                      f"success {stats_eval['success']:.1%} inference {ms:.1f} ms/batch", flush=True)
    print("Complete", args.out, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block-only", action="store_true", help="Hide the pusher from the goal during training and testing")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[7])
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--pretrain", type=int, default=1200)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--samples", type=int, nargs="+", default=[64])
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--budget", type=int, default=2*LAG)
    p.add_argument("--tests", type=int)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    if (min(args.steps, args.pretrain, args.batch, args.width, args.iters, args.horizon,
            args.budget, args.threads) < 1 or min(args.samples) < 2 or args.batch % 4
            or (args.tests is not None and args.tests < 1) or min(args.seeds) < 0
            or len(set(args.samples)) != len(args.samples) or len(set(args.seeds)) != len(args.seeds)):
        p.error("Use positive sizes, batch divisible by four, distinct samples >=2 and distinct seeds >=0.")
    return args


if __name__ == "__main__":
    run(parse_args())
