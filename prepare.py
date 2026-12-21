"""Make matched PushT trajectories. No images or action labels cross a split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
DIGEST = "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9"
SPLIT_SEED = 4831
SCALE = 48.0  # one normalized relative command in workspace pixels
LAG = 12


def demonstrations(folder):
    import zarr

    path = folder / "pusht.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Unexpected archive. Check the official PushT dataset version.")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("PushT archive checksum mismatch")
    with zarr.ZipStore(str(path), mode="r") as store:
        root = zarr.open_group(store, mode="r", path="pusht/pusht_cchi_v7_replay.zarr")
        states, actions = root["data/state"][:], root["data/action"][:]
        ends = root["meta/episode_ends"][:]
    assert len(ends) == 206 and ends[-1] == len(states) == len(actions)
    return [(states[i:j], actions[i:j-1]) for i, j in zip(np.r_[0, ends[:-1]], ends)]


def simulator():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import gym_pusht  # noqa: F401
    import gymnasium as gym
    return gym.make("gym_pusht/PushT-v0", obs_type="state").unwrapped


def reset_at(env, state):
    # gym-pusht sets position *before* rotating about (0,45). Undo that offset
    # to replay an observed pose, rather than passing it as a legacy reset seed.
    raw = np.array(state, dtype=np.float64)
    theta = raw[4]
    raw[2:4] += 45 * np.array([-np.sin(theta), np.cos(theta)-1])
    actual, _ = env.reset(seed=0, options={"reset_to_state": raw})
    if not np.allclose(actual[:4], state[:4], atol=0.005):
        raise RuntimeError(f"Pose reset mismatch: {state} vs {actual}")
    return actual


def rollout(env, start, length, rng):
    """Goal-blind exploration with smooth, randomly sampled waypoints."""
    state = reset_at(env, start)
    states, actions = [state], []
    for t in range(length):
        if t % 8 == 0:
            waypoint = rng.uniform(30, 482, 2)
            speed = rng.uniform(14, 55)
        delta = waypoint - state[:2]
        delta *= min(1., speed / (np.linalg.norm(delta) + 1e-6))
        action = np.clip(state[:2] + delta, 0, 512)
        state = env.step(action)[0]
        states.append(state)
        actions.append(action)
    return np.asarray(states, dtype=np.float32), np.asarray(actions, dtype=np.float32)


def moving(states):
    # A 1px translation or roughly 1px of motion at a 60px lever arm.
    diff = np.diff(states[:, 2:5], axis=0)
    return (np.linalg.norm(diff[:, :2], axis=1) > 1) | (np.abs(np.sin(diff[:, 2])) > 1/60)


def make_task(env, demo):
    """One reachable, non-trivial held-out image goal, with a replay witness."""
    states, actions = demo
    # Select the first moving window that passes an actual simulator replay.
    # A reset loses velocity, so an archived frame alone is not a witness.
    for t in np.flatnonzero(moving(states)):
        if t + LAG > len(actions):
            break
        start = states[t]
        reset_at(env, start)
        witness = actions[t:t+LAG]
        for action in witness:
            goal = env.step(action)[0]
        # reset() reinstalls the default target, so measure initial coverage after reset.
        reset_at(env, start)
        env.goal_pose = goal[2:].copy()
        if env._get_coverage() < .55:
            return start, goal, witness
    return None


def pack(episodes):
    states = np.concatenate([s for s, _ in episodes]).astype(np.float32)
    # Last row per episode never has a target. Pad for index alignment only.
    actions = np.concatenate([np.vstack(((a-s[:-1, :2])/SCALE, np.zeros(2)))
                              for s, a in episodes]).astype(np.float32)
    return states, actions


def prepare(folder, pairs=160, tests=40, videos=240):
    folder.mkdir(parents=True, exist_ok=True)
    demos = demonstrations(folder)
    ids = np.random.default_rng(SPLIT_SEED).permutation(len(demos))
    if pairs % 4 or not 4 <= pairs <= 160 or not 1 <= tests <= 46 or videos < 1:
        raise ValueError("Need 4..160 pairs in multiples of four, 1..46 tests and >=1 pretraining video")
    env = simulator()
    train_ids = ids[:pairs]
    experts = [demos[i] for i in train_ids]
    randoms = [rollout(env, s[0], len(a), np.random.default_rng(1000 + i))
               for i, (s, a) in zip(train_ids, experts)]
    print("Matched training episodes ready", flush=True)
    test_ids, tasks = [], []
    for i in ids[160:]:
        example = make_task(env, demos[i])
        if example is not None:
            test_ids.append(i)
            tasks.append(example)
            if len(tasks) == tests:
                break
    if len(tasks) != tests:
        raise RuntimeError(f"Only {len(tasks)} valid evaluation tasks")
    # Action-free pretraining uses independent random resets and trajectories.
    # It sees neither the original human play nor the paired random rollouts.
    video = []
    for i in range(videos):
        rng = np.random.default_rng(100000+i)
        start = env.reset(seed=100000+i)[0]
        video.append(rollout(env, start, 64, rng)[0])
    env.close()
    starts, goals, witness = map(np.stack, zip(*tasks))
    es, ea = pack(experts)
    rs, ra = pack(randoms)
    data = dict(expert=es, expert_a=ea, random=rs, random_a=ra,
                lengths=np.array([len(s) for s, _ in experts]), train_ids=train_ids,
                test_ids=np.array(test_ids), starts=starts, goals=goals, witness=witness,
                video=np.stack(video))
    assert np.allclose(es[np.r_[0, data["lengths"].cumsum()[:-1]]],
                       rs[np.r_[0, data["lengths"].cumsum()[:-1]]], atol=.005)
    np.savez_compressed(folder / "pairs.npz", **data)
    stats = dict(pairs=pairs, tests=tests, pretrain_videos=videos,
                 transitions=int(len(es)-pairs), archive_sha256=DIGEST,
                 expert_motion=float(np.concatenate([moving(s) for s, _ in experts]).mean()),
                 random_motion=float(np.concatenate([moving(s) for s, _ in randoms]).mean()))
    (folder / "summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--pairs", type=int, default=160)
    p.add_argument("--tests", type=int, default=40)
    p.add_argument("--videos", type=int, default=240)
    args = p.parse_args()
    prepare(args.data, args.pairs, args.tests, args.videos)
