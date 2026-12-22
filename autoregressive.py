"""Train causal action chunks from cached replay, with a matched reflection control."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from chunks import (INTERVALS, SEEDS, AttentionPolicy, evaluate_policy, fit, mirror,
                    objective, prepare_data)


def augment(data, indices, seed):
    """Generate a reflected copy for every window. Choose original or copy per draw."""
    x, y, valid = data
    mx, my = mirror(x, y)
    expanded = torch.cat((x, mx)), torch.cat((y, my)), torch.cat((valid, valid))
    reflected = np.random.default_rng(seed+380).integers(2, size=indices.shape)
    return expanded, indices + len(x)*torch.as_tensor(reflected, device=indices.device)


def graph_fit(model, data, indices):
    """Capture the fixed-size CUDA update once to avoid thousands of Python dispatches."""
    device = indices.device
    n = len(indices)
    if device.type != 'cuda' or n < 5:
        return fit(model, data, indices)
    model.to(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    start = perf_counter()
    with torch.cuda.stream(stream):
        lrs = .00008 + .00036*(1+np.cos(np.pi*np.arange(n)/n))
        rates = torch.as_tensor(lrs, dtype=torch.float32, device=device)
        lr = rates[0].clone()
        ids = indices[0].clone()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001,
                                fused=True, capturable=True)

        def step():
            opt.zero_grad(set_to_none=True)
            loss = objective(model, *(a.index_select(0, ids) for a in data))
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            return loss, norm

        graph = torch.cuda.CUDAGraph()
        for i, (batch, rate) in enumerate(zip(indices.unbind(), rates.unbind())):
            ids.copy_(batch)
            lr.copy_(rate)
            if i < 4:
                loss, norm = step()
            else:
                if i == 4:
                    # Recording enqueues no update. Replay once for this batch too.
                    with torch.cuda.graph(graph, stream=stream):
                        loss, norm = step()
                graph.replay()
            if (i+1) % 3000 == 0 or i == n-1:
                if not torch.isfinite(loss + norm).item():
                    raise FloatingPointError('Nonfinite training statistics')
                print(i+1, 'loss', round(loss.item(), 5), 'seconds', round(perf_counter()-start, 2),
                      flush=True)
        if int(opt.state[model.queries]['step'].item()) != n:
            raise RuntimeError('Unexpected update count')
    torch.cuda.current_stream().wait_stream(stream)
    return model.cpu().eval()


def run(base, device, seed, graphs):
    dest, video, suite, data, indices, meta = prepare_data(base, device, seed, 'causal')
    expanded, mixed = augment(data, indices, seed)
    meta.update(reflected=int((mixed != indices).sum()), draws=indices.numel(), graphs=graphs)
    for tag, causal, flip in [('ar10', True, False), ('ar10m', True, True),
                              ('attn10m', False, True)]:
        torch.manual_seed(seed+73)
        model = AttentionPolicy(10, causal=causal)
        meta['models'][tag] = sum(p.numel() for p in model.parameters())
        print('training', tag, 'on', device, 'mirrored draws', meta['reflected'] if flip else 0,
              flush=True)
        train = graph_fit if graphs else fit
        model = train(model, expanded if flip else data, mixed if flip else indices)
        evaluate_policy(dest, video, suite, seed, model, tag, INTERVALS)
    (dest/'done.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--eager', action='store_true', help='Skip CUDA graph capture')
    args = p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        run(args.base, torch.device(args.device), seed, not args.eager and args.device=='cuda')
    print('Causal runs complete', flush=True)
