"""Goal-conditioned TD3 with a fixed curriculum and future-goal hindsight replay."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from autonomous import Counter, HORIZON, PREFIX, RANDOM_EPISODES, blocks, coverage, goal_bank
from models import DIM, HISTORY, Direct, advance, features, mlp
from prepare import SCALE, reset_at, simulator
from reward_shaping import WEIGHTS, bonus_table
from train import hide_pusher, preprocess, update

BATCH = 128
PARALLEL = 18
# 31 batches x 18 episodes x 24 steps plus the 6,696-step random prefix.
SCHEDULE = (3,)*5 + (6,)*7 + (12,)*9 + (24,)*10
GAMMA = .98
TAU = .01
HINDSIGHT = 102


@torch.no_grad()
def encode(video, states):
    c, m = preprocess(states, 'cpu')
    return video.encode(c, m).view(*states.shape[:-1], DIM)


def histories(z):
    # z: [episode, t, latent]. Left-pad with the first observation, never another episode.
    times = torch.arange(z.shape[1])[:, None]+torch.arange(1-HISTORY, 1)
    return z[:, times.clamp_min(0)]


def rewards(before, after, precision=False):
    # Positive and negative overlap changes cancel on a round trip before discounting.
    done = after > .95
    r = after-before+done
    if precision:
        # Extra slope on the last ten points. No extra payoff for waiting.
        r = r + 5 * (after.clamp(.85, .95) - before.clamp(.85, .95))
    return r, done


class Replay:
    """Store latents once per frame. Keep only integer pointers for relabeled goals.

    Each row is (episode, time, goal frame), with -1 denoting the requested goal.
    Cache exact overlap before and after a transition for each future goal.
    """
    def __init__(self, seed, episodes=RANDOM_EPISODES, shaping='overlap', precision=False):
        self.rng = np.random.default_rng(seed)
        n, t = episodes, HORIZON
        self.h = torch.empty(n, t+1, HISTORY, DIM)
        self.a = torch.empty(n, t, 2)
        self.g = torch.empty(n, t+2, DIM)
        self.overlap = torch.full((n, t+1, t+2), float('nan'))
        if shaping not in WEIGHTS:
            raise ValueError(f'Unknown reward mode {shaping}')
        self.shaping = shaping
        self.precision = precision
        self.bonus = None if shaping == 'overlap' else torch.full_like(self.overlap, float('nan'))
        self.count = 0
        self.future = np.empty((0, 3), dtype=np.int64)
        self.original = np.empty((0, 3), dtype=np.int64)

    def add(self, video, states, actions, goals=None):
        n = len(states)
        offset = self.count
        target = slice(offset, offset+n)
        z = encode(video, states)
        self.h[target] = histories(z)
        self.a[target] = torch.as_tensor(actions, dtype=torch.float32)
        self.g[target, :-1] = hide_pusher(z)
        geo = blocks(states)
        t, f = np.triu_indices(HORIZON+1, k=1)
        ov = np.zeros((n, HORIZON+1, HORIZON+1), dtype=np.float32)
        same = (np.abs(states[:, t, 2:]-states[:, f, 2:]).max(-1) < 1e-6)
        ov[:, t, f] = 1
        i, j = np.where(~same)
        ov[i, t[j], f[j]] = coverage(geo[i, t[j]], geo[i, f[j]])
        diagonal = np.arange(HORIZON+1)
        ov[:, diagonal, diagonal] = 1
        self.overlap[target, :, :-1] = torch.from_numpy(ov)
        if self.bonus is not None:
            aux = bonus_table(states, goals, self.shaping)
            self.bonus[target, :, :aux.shape[-1]] = torch.from_numpy(aux)
        # Exclude relabels that start already solved, including stationary T's.
        i, j = np.where(ov[:, t, f] <= .95)
        rows = np.column_stack([offset+i, t[j], f[j]])
        self.future = np.concatenate((self.future, rows))
        if goals is not None:
            self.g[target, -1] = hide_pusher(encode(video, goals))
            scores = coverage(geo, blocks(goals)[:, None])
            self.overlap[target, :, -1] = torch.as_tensor(scores, dtype=torch.float32)
            # The original goal is terminal on the first success. Later transitions
            # from the fixed-length collection remain eligible for other HER goals.
            i, j = np.where(np.maximum.accumulate(scores[:, :-1], axis=1) <= .95)
            rows = np.column_stack([offset+i, j, np.full(len(i), -1)])
            self.original = np.concatenate((self.original, rows))
        self.count += n

    def sample(self):
        n = HINDSIGHT if len(self.original) else BATCH
        a = self.future[self.rng.integers(len(self.future), size=n)]
        if n < BATCH:
            b = self.original[self.rng.integers(len(self.original), size=BATCH-n)]
            a = np.concatenate((a, b))
        i, t, f = torch.from_numpy(a).T
        r, done = rewards(self.overlap[i, t, f], self.overlap[i, t+1, f], self.precision)
        if self.bonus is not None:
            r = r + self.bonus[i, t+1, f]
        return self.h[i, t], self.g[i, f], self.a[i, t], r, done, self.h[i, t+1]


class Actor(Direct):
    def forward(self, history, goal):
        return 2*torch.tanh(super().forward(history, goal)/2)


class Critics(nn.Module):
    def __init__(self, width):
        super().__init__()
        size = HISTORY*DIM + 2 + DIM + 2
        self.q1, self.q2 = mlp(size, width, 1), mlp(size, width, 1)

    def forward(self, history, goal, action):
        x = torch.cat((features(history), goal-history[:, -1], action), dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class TD3:
    def __init__(self, width, seed, anchor=False, stop=False, networks=(Actor, Critics),
                 device='cpu'):
        self.stop = stop
        self.anchor = anchor
        self.device = torch.device(device)
        torch.manual_seed(seed+73)
        self.actor, self.q = (factory(width).to(self.device) for factory in networks)
        self.slow_actor = deepcopy(self.actor).requires_grad_(False)
        self.slow_q = deepcopy(self.q).requires_grad_(False)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=.0003)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=.0007)
        self.steps = 0

    def learn(self, replay, count):
        losses = []
        for _ in range(count):
            hist, goal, a, r, done, nxt = replay.sample()
            if self.device.type != 'cpu':
                hist, goal, a, r, done, nxt = (
                    x.to(self.device, non_blocking=True) for x in (hist, goal, a, r, done, nxt))
            with torch.no_grad():
                noise = (.2*torch.randn_like(a)).clamp(-.5, .5)
                target_action = (self.slow_actor(nxt, goal)+noise).clamp(-2., 2.)
                future = torch.minimum(*self.slow_q(nxt, goal, target_action))
                # A time limit truncates interaction, but is not a goal terminal.
                y = r+GAMMA*(~done)*future
            q1, q2 = self.q(hist, goal, a)
            loss = F.mse_loss(q1, y)+F.mse_loss(q2, y)
            update(loss, self.q_opt, self.q.parameters())
            losses.append(loss.detach())
            self.steps += 1
            if self.steps % 2 == 0:
                self.q.requires_grad_(False)
                act = self.actor(hist, goal)
                obj = -self.q(hist, goal, act)[0].mean()+.02*act.square().mean()
                if self.anchor:
                    # The first n examples are successful hindsight subtrajectories.
                    # Never clone an action just because its requested goal was hard.
                    n = HINDSIGHT if len(replay.original) else BATCH
                    obj = obj + 2.*F.mse_loss(act[:n], a[:n])
                if self.stop:
                    # When the current T is the goal, request no further pusher travel.
                    # This is an explicit prior, independent of simulator rewards.
                    hold = self.actor(hist, hide_pusher(hist[:, -1]))
                    obj = obj + 1.5*hold.square().mean()
                update(obj, self.pi_opt, self.actor.parameters())
                self.q.requires_grad_(True)
                with torch.no_grad():
                    for fast, slow in [(self.actor, self.slow_actor), (self.q, self.slow_q)]:
                        for src, dest in zip(fast.parameters(), slow.parameters()):
                            dest.lerp_(src, TAU)
        return float(torch.stack(losses).double().mean().item())


@torch.no_grad()
def collect(envs, video, actor, starts, goals, rng):
    state = np.stack([reset_at(e, s) for e, s in zip(envs, starts)])
    history = encode(video, state)[:, None].expand(-1, HISTORY, -1)
    goal = hide_pusher(encode(video, goals))
    actions, states = [], [state]
    for _ in range(HORIZON):
        action = actor(history, goal).numpy()
        # Noise is only applied while collecting new experience.
        action = np.clip(action+rng.normal(0, .35, action.shape), -2., 2.)
        command = np.clip(state[:, :2]+SCALE*action, 0, 512)
        actions.append((command-state[:, :2])/SCALE)
        state = np.stack([e.step(c)[0] for e, c in zip(envs, command)])
        states.append(state)
        history = advance(history, encode(video, state))
    return np.stack(states, 1), np.stack(actions, 1)


def train_rl(video, prefix, actions, seed, width=192, anchor=False, stop=False, scale=1,
             networks=(Actor, Critics), shaping='overlap', precision=False, device='cpu'):
    if scale < 1 or len(prefix) != PREFIX*scale or len(actions) != PREFIX*scale:
        raise ValueError('RL may only read the charged random prefix')
    rng = np.random.default_rng(seed+410)
    bank = goal_bank(prefix)
    policy = TD3(width, seed, anchor=anchor, stop=stop, networks=networks, device=device)
    replay = Replay(seed+891, RANDOM_EPISODES*scale, shaping=shaping, precision=precision)
    schedule = np.repeat(SCHEDULE, scale).tolist()
    replay.add(video, prefix, actions)
    print(f'Initial HER pairs {len(replay.future)}', flush=True)
    policy.learn(replay, 1800*scale)
    # Collection is a small CPU batch. Refresh a CPU snapshot once per batch
    # instead of synchronizing the GPU at every simulator step.
    collector = (policy.actor if policy.device.type == 'cpu'
                 else deepcopy(policy.actor).cpu().eval().requires_grad_(False))
    envs = [Counter(simulator()) for _ in range(PARALLEL)]
    series, states, acts = [], [prefix], [actions]
    try:
        for i, horizon in enumerate(schedule):
            ids = rng.choice(bank[horizon], PARALLEL, replace=len(bank[horizon]) < PARALLEL)
            goals = prefix[ids, horizon]
            if collector is not policy.actor:
                collector.load_state_dict(policy.actor.state_dict())
            s, a = collect(envs, video, collector, prefix[ids, 0], goals, rng)
            states.append(s)
            acts.append(a)
            replay.add(video, s, a, goals)
            loss = policy.learn(replay, 216)
            score = replay.overlap[replay.count-PARALLEL:replay.count, :, -1].numpy()
            row = dict(round=i+1, level=horizon, controller_steps=replay.count*HORIZON,
                       initial=float(score[:, 0].mean()), best=float(score.max(1).mean()),
                       solved=int((score.max(1) > .95).sum()), q_loss=loss,
                       future_pairs=len(replay.future), requested_pairs=len(replay.original),
                       goal_ids=ids.tolist())
            series.append(row)
            if i+1 == len(schedule) or schedule[i+1] != horizon:
                print(f"RL horizon {horizon}, steps {row['controller_steps']}, "
                      f"HER pairs {row['future_pairs']}, critic loss {loss:.4f}", flush=True)
        online = sum(e.steps for e in envs)
        if replay.count != RANDOM_EPISODES*scale or online+len(prefix)*HORIZON != 20088*scale:
            raise RuntimeError('Unequal training step budgets')
    finally:
        for e in envs:
            e.env.close()
    return policy.actor.eval().cpu(), np.concatenate(states), np.concatenate(acts), series, online
