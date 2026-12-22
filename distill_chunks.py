"""Use a frozen parallel policy to label ten-action targets without physics calls."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from autoregressive import graph_fit
from chunks import INTERVALS, SEEDS, AttentionPolicy, evaluate_policy, prepare_data
from zero_demo import digest


@torch.no_grad()
def synthesize(teacher, data, block=2048):
    """Predict in the starting local frame, using only the images and the goal."""
    x, _, valid = data
    pred = torch.cat([teacher(batch) for batch in x.split(block)])
    if not torch.isfinite(pred).all():
        raise FloatingPointError('Nonfinite predictions')
    return pred.masked_fill(~valid[..., None], 0.)


def run(base, device, seed):
    checkpoint = base/'chunks'/f'seed{seed}'/'attn10.pt'
    if not checkpoint.exists():
        raise FileNotFoundError(f'Train the parallel teacher first: {checkpoint}')
    dest, video, suite, data, indices, meta = prepare_data(base, device, seed, 'distill')
    teacher = AttentionPolicy(10)
    teacher.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    teacher.to(device).eval().requires_grad_(False)
    start = perf_counter()
    pred = synthesize(teacher, data)
    x, y, valid = data
    print('Teacher generated', len(x), 'plans in', round(perf_counter()-start, 2), 'seconds',
          flush=True)
    # Each arm gets the same sequence of sampled inputs. Only the labels differ.
    flags = np.random.default_rng(seed+513).integers(2, size=indices.shape)
    mixed = indices + len(x)*torch.as_tensor(flags, device=device)
    meta.update(teacher=digest(checkpoint), synthetic=int(flags.sum()), draws=indices.numel(),
                mse=float((pred-y).square().mean(-1)[valid].mean()))
    for tag in ['synthetic', 'mixed']:
        torch.manual_seed(seed+73)
        model = AttentionPolicy(10, causal=True)
        meta['models'][tag] = sum(p.numel() for p in model.parameters())
        print('training', tag, 'on', device, flush=True)
        if tag == 'synthetic':
            model = graph_fit(model, (x, pred, valid), indices)
        else:
            combined = torch.cat((x, x)), torch.cat((y, pred)), torch.cat((valid, valid))
            model = graph_fit(model, combined, mixed)
        evaluate_policy(dest, video, suite, seed, model, tag, INTERVALS)
    (dest/'done.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        run(args.base, torch.device(args.device), seed)
    print('Distillation complete', flush=True)
