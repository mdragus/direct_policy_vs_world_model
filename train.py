"""Matched budgets for the direct policy and the learned transition model."""
from time import perf_counter

import numpy as np
import torch

from models import HISTORY, Video, Direct, World, advance, pixels, render
from prepare import LAG

UNROLL = 3
PERCENT = (0, 25, 50, 75, 100)


def select(lengths, percentage, seed):
    """Nested subsets: only the source changes. Each pair has equal length."""
    count = len(lengths)
    if count % 4 or percentage not in PERCENT:
        raise ValueError("The five mixtures require a multiple of four pairs")
    order = np.random.default_rng(seed).permutation(count)
    use = np.zeros(count, dtype=bool)
    use[order[:count*percentage//100]] = True
    return use


def indices(lengths, steps, batch, seed):
    """Every minibatch has equal numbers of rows from the four episode quartiles.

    Cycle through shuffled episode IDs so each ID occurs equally often over
    a full cycle. Reuse these indices across all mixtures and both objectives.
    """
    n = len(lengths)
    if n % 4 or batch % 4 or min(lengths) < UNROLL+1:
        raise ValueError("Invalid episode count, batch size, or episode length")
    rng = np.random.default_rng(seed+10)
    groups = np.random.default_rng(seed).permutation(n).reshape(4, -1)
    # Run one independent stream per quartile.
    rows = steps*batch//4
    repeat = (rows + n//4-1) // (n//4)
    ids = np.stack([rng.permuted(np.tile(g, (repeat, 1)), axis=1).ravel()[:rows]
                    for g in groups], axis=1).reshape(steps, batch)
    starts = np.r_[0, lengths.cumsum()[:-1]]
    offset = rng.integers(0, lengths[ids] - UNROLL)
    t = starts[ids]+offset
    past = np.maximum(t[..., None]+np.arange(1-HISTORY, 1), starts[ids, None])
    remaining = lengths[ids]-1-offset
    goals = t + rng.integers(1, np.minimum(remaining, LAG)+1)
    return np.concatenate((past, goals[..., None]), axis=-1)


@torch.no_grad()
def preprocess(states, device):
    """Cache the common image features in chunks to bound peak memory."""
    x = torch.as_tensor(states, device=device, dtype=torch.float32).reshape(-1, 5)
    blocks = [pixels(render(part)) for part in x.split(512)]
    return tuple(torch.cat(parts) for parts in zip(*blocks))


def update(loss, optimizer, parameters):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step()


def pretrain(videos, steps, batch, seed, device):
    torch.manual_seed(seed)
    net = Video().to(device)
    centers, masks = preprocess(videos, device)
    n, length = videos.shape[:2]
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    offsets = torch.arange(HISTORY+1, device=device)
    report = {}
    for i in range(steps):
        idx = torch.randint(n, (batch,), device=device)*length
        idx += torch.randint(length-HISTORY, (batch,), device=device)
        window = idx[:, None] + offsets
        loss = net.loss(centers[window], masks[window])
        update(loss, opt, net.parameters())
        if i in (0, steps-1):
            report[f"video_loss_{i}"] = loss.item()
    print("Video", report, flush=True)
    return net.eval().requires_grad_(False), report


@torch.no_grad()
def encode_train(model, data, device):
    source = []
    for name in ("random", "expert"):
        centers, masks = preprocess(data[name], device)
        z = torch.cat([model.encode(c, m) for c, m in zip(centers.split(1024), masks.split(1024))])
        source.append((z, torch.as_tensor(data[name+"_a"], device=device)))
    return source


def hide_pusher(goal):
    # The pusher and the T occupy separate image channels. The T code is
    # independent of the pusher. Zero is a constant sentinel in workspace units.
    return torch.cat((torch.zeros_like(goal[..., :2]), goal[..., 2:]), -1)


def fit(source, lengths, use, batches, width, seed, block_only=False):
    """Each matched update trains both heads on exactly the same video windows."""
    torch.manual_seed(seed+73)
    device = batches.device
    select_frame = torch.as_tensor(np.repeat(use, lengths), device=device)[:, None]
    z, actions = [torch.where(select_frame, expert, random) for random, expert in zip(*source)]
    direct, world = Direct(width).to(device), World(width).to(device)
    policies = [direct, world]
    opts = [torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.0001) for m in policies]
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(batches), eta_min=.0002)
                 for opt in opts]
    losses = []
    start = perf_counter()
    for row in batches.unbind():
        t = row[:, HISTORY-1]
        history = z[row[:, :HISTORY]]
        goal = z[row[:, -1]]
        if block_only:
            goal = hide_pusher(goal)
        a_loss = (direct(history, goal)-actions[t]).square().mean()
        pred_history = history
        errors = []
        for k in range(UNROLL):
            pred = world(pred_history, actions[t+k])
            diff = pred-z[t+k+1]
            errors.append(diff[:, :2].square().sum(-1) + 4*diff[:, 2:].square().sum(-1))
            pred_history = advance(pred_history, pred)
        w_loss = torch.stack(errors).mean()
        for loss, model, opt, sched in zip((a_loss, w_loss), policies, opts, schedules):
            update(loss, opt, model.parameters())
            sched.step()
        losses.append(torch.stack((a_loss.detach(), w_loss.detach())))
    tail = torch.stack(losses[-100:]).mean(0).tolist()
    stats = dict(direct_mse=tail[0], rollout_loss=tail[1], train_s=perf_counter()-start,
                 parameters=[sum(p.numel() for p in m.parameters()) for m in policies])
    return direct.eval(), world.eval(), stats
