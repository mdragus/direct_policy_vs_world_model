"""Paired evaluation across held-out tasks, with optional training-free controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prepare import SCALE, reset_at, simulator


def bootstrap(values):
    """Paired task bootstrap, treating the trained models as fixed."""
    values = np.asarray(values)
    rng = np.random.default_rng(392)
    idx = rng.integers(len(values), size=(10000, len(values)))
    low, high = np.quantile(values[idx].mean(axis=1), [.025, .975])
    return f"{100*values.mean():+.1f} [{100*low:+.1f}, {100*high:+.1f}]"


def protocol(config):
    return (config["seeds"], config["samples"], config["test_ids"], config["data_sha256"],
            config["budget"], config["horizon"], config["iters"], config["steps"],
            config["batch"], config["pretrain"], config["width"])


def summarize(folder):
    config = json.loads((folder/"config.json").read_text())
    seeds, samples, tasks = protocol(config)[:3]
    methods = ["direct"] + [f"cem{k}" for k in samples]
    with (folder/"episodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    indexed = {(int(r["seed"]), int(r["expert_pct"]), r["method"], int(r["task"])): r for r in rows}
    expected = len(seeds)*5*len(methods)*len(tasks)
    if len(indexed) != expected or len(rows) != expected:
        raise ValueError(f"{folder}: {len(indexed)} distinct evaluations, expected {expected}")
    print(f"{folder.name}: {len(tasks)} tasks x {len(seeds)} seeds. All values in percent or pp.")
    print("human   method    best    final  success   paired best delta vs direct [task 95% CI]")
    results = {}
    for pct in range(0, 101, 25):
        for method in methods:
            x = np.array([[[float(indexed[s, pct, method, t][k]) for k in ("best", "final", "success")]
                           for t in tasks] for s in seeds])
            results[pct, method] = x
            a, b, c = 100*x.mean(axis=(0, 1))
            diff = x-results[pct, "direct"]
            gap = bootstrap(diff[:, :, 0].mean(0)) if method != "direct" else ""
            print(f"{pct:>4}%  {method:>7}   {a:5.1f}   {b:5.1f}   {c:5.1f}    {gap}")
    changes = {}
    for method in methods:
        changes[method] = (results[100, method]-results[0, method])[:, :, 0]
        print(f"{method} 100% minus 0% best: {bootstrap(changes[method].mean(0))}, "
              f"seed deltas {np.round(100*changes[method].mean(1), 1).tolist()}")
        if method != "direct":
            interaction = changes[method] - changes["direct"]
            print("Change in planner advantage:", bootstrap(interaction.mean(0)))
    return config, results


def baseline(folder, budget):
    """Can we solve this just by moving toward the final pusher position?

    Read only the two pusher centroids from the same rasterization as the models.
    A second control takes random actions with the same fixed magnitude cap.
    """
    import torch
    from models import UNIT, pixels, render
    torch.set_num_threads(1)

    def pusher(state):
        return pixels(render(torch.as_tensor(state, dtype=torch.float32)))[0][0, :2].numpy()*UNIT

    with np.load(folder/"pairs.npz", allow_pickle=False) as f:
        starts, goals, ids = f["starts"], f["goals"], f["test_ids"]
    env = simulator()
    for name in ("straight", "random"):
        rows = []
        for start, goal, task in zip(starts, goals, ids):
            rng = np.random.default_rng(6000+int(task))
            state = reset_at(env, start)
            env.goal_pose = goal[2:].astype(float)
            dest = pusher(goal)
            coverage = [env._get_coverage()]
            for _ in range(budget):
                delta = dest-pusher(state) if name == "straight" else rng.normal(size=2)*512
                target = state[:2] + delta*min(1., SCALE/(np.linalg.norm(delta)+1e-6))
                state, _, _, _, info = env.step(np.clip(target, 0, 512))
                coverage.append(info["coverage"])
            rows.append([coverage[0], max(coverage), coverage[-1], max(coverage) > .95])
        print(name, "initial / best / final / success (%)", np.round(100*np.mean(rows, 0), 2))
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--controls", type=Path, help="Directory containing pairs.npz")
    args = parser.parse_args()
    summary = [summarize(path) for path in args.runs]
    config, primary = summary[0]
    if len(summary) == 2:
        other, secondary = summary[1]
        if protocol(config) != protocol(other):
            raise ValueError("Cannot pair different protocols")
        for k, v in primary.items():
            gap = (secondary[k]-v)[:, :, 0].mean(0)
            print(f"{k[0]}% {k[1]} run 2 minus run 1 (best): {bootstrap(gap)}")
    if args.controls:
        import hashlib
        path = args.controls / "pairs.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != config["data_sha256"]:
            raise ValueError("Different dataset")
        with np.load(path, allow_pickle=False) as ds:
            if ds["test_ids"].tolist() != config["test_ids"]:
                raise ValueError("Use the full evaluation suite for controls")
        baseline(args.controls, config["budget"])


if __name__ == "__main__":
    main()
