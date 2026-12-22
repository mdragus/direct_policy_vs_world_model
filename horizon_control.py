"""Cross five- and fifteen-action CEM with two budgets using identical frozen models."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from autonomous import blocks, coverage
from chunks import SEEDS
from experiment import write_csv
from gate_control import Adapter, BUILD, observe
from rotation import classify, load_weights, rollout, suite, SUB
from zero_demo import digest

HORIZONS = (15, 5)
LIMITS = (24, 120)


class FastAdapter(Adapter):
    """Replay one deterministic model call as a CUDA graph. Leave CEM and RNG eager."""
    def forward(self, h, action):
        if not h.is_cuda:
            return super().forward(h, action)
        if not hasattr(self, 'graph'):
            self.state = h.contiguous().clone()
            self.cmd = action.contiguous().clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    super().forward(self.state,self.cmd)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.pred = super().forward(self.state,self.cmd)
            self.graph.replay()
            torch.testing.assert_close(self.pred,super().forward(h,action),atol=0,rtol=0)
        else:
            assert h.shape == self.state.shape and action.shape == self.cmd.shape
            self.state.copy_(h)
            self.cmd.copy_(action)
            self.graph.replay()
        return self.pred.clone()


def test_sets(base):
    with np.load(base/'test200.npz') as f:
        np.testing.assert_array_equal(f['test_ids'],np.arange(200))
        ordinary = (list(range(100,200)),f['starts'][100:],f['goals'][100:])
    return dict(fresh=ordinary,rotation=suite())


def check_trace(states,commands,starts,goals,baseline=None):
    n=len(starts)
    assert states.shape==(1+max(LIMITS)*SUB,n,5)
    assert commands.shape==(max(LIMITS),n,2)
    assert np.isfinite(states).all() and commands.min()>=0 and commands.max()<=512
    assert np.abs(commands-states[:-1:SUB,:,:2]).max()<=96.001
    np.testing.assert_allclose(states[0],starts,atol=.005)
    if baseline is not None:
        with np.load(baseline) as f:
            np.testing.assert_array_equal(f['goals'],goals)
            np.testing.assert_array_equal(f['commands'],commands[:24])
            np.testing.assert_array_equal(f['states'],states[:24*SUB+1])


def score(states,goals,tasks,label,seed,horizon):
    scores=coverage(blocks(states[::SUB]),blocks(goals))
    rows=[]
    for limit in LIMITS:
        for i,task in enumerate(tasks):
            c=scores[:limit+1,i]
            hit=c>.95
            spin=label=='rotation'
            path=classify(states[:limit*SUB+1,i]) if spin else None
            rows.append(dict(seed=seed,horizon=horizon,limit=limit,suite=label,
                             task=task['task'] if spin else task,degrees=task['degrees'] if spin else '',
                             initial=c[0],best=c.max(),final=c[-1],ever=int(hit.any()),end=int(hit[-1]),
                             first=int(hit.argmax()) if hit.any() else -1,
                             under=path['under'] if spin else ''))
    return scores,rows


def evaluate(base,seed,horizon,device,graph):
    old=base/'gate_control'/f'seed{seed}'
    ckpt=base/'contact_layer'/f'seed{seed}'/'relu2.pt'
    dest=base/'horizon_control'/f'seed{seed}'/f'h{horizon}'
    dest.mkdir(exist_ok=True,parents=True)
    previous=json.loads((old/'meta.json').read_text())
    assert previous['models']['plan2']['checkpoint']==digest(ckpt)
    assert previous['test']==digest(base/'test200.npz')
    meta=dict(seed=seed,horizon=horizon,moves=max(LIMITS),samples=64,iterations=3,graph=graph,
              test=previous['test'],checkpoint=digest(ckpt),seconds={})
    world=load_weights(BUILD['relu2'](),ckpt)
    rows=[]
    for label,(tasks,starts,goals) in test_sets(base).items():
        start=perf_counter()
        model=(FastAdapter if graph else Adapter)(world)
        states,commands=rollout(None,model,starts,goals,seed,True,device,state_observer=observe,
                                score_dims=8,moves=max(LIMITS),horizon=horizon)
        meta['seconds'][label]=perf_counter()-start
        check_trace(states,commands,starts,goals,old/f'plan2_{label}.npz' if horizon==5 else None)
        scores,metrics=score(states,goals,tasks,label,seed,horizon)
        np.savez_compressed(dest/f'{label}.npz',states=states,commands=commands,goals=goals,scores=scores)
        rows.extend(metrics)
        for limit in LIMITS:
            c=scores[:limit+1]
            print(seed,horizon,label,limit,int((c.max(0)>.95).sum()),int((c[-1]>.95).sum()),
                  round(100*c.max(0).mean(),2),round(100*c[-1].mean(),2),flush=True)
        print('seconds',round(meta['seconds'][label],1),flush=True)
    write_csv(dest/'trials.csv',rows)
    (dest/'meta.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--horizons',type=int,nargs='+',default=HORIZONS)
    p.add_argument('--eager',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        for h in args.horizons:
            print('start',seed,h,flush=True)
            evaluate(args.base,seed,h,torch.device(args.device),not args.eager and args.device=='cuda')
