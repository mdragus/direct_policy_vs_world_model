"""Score every predicted prefix and optionally penalize revisited joint poses."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from chunks import SEEDS
from experiment import write_csv
from gate_control import Adapter,BUILD,observe,pack
from horizon_control import FastAdapter,check_trace,score,test_sets
from models import distance,UNIT
from rotation import load_weights,rollout,SUB
from zero_demo import digest

HORIZON=15
MOVES=120
ARMS=('best','revisit')
PUCK,PIVOT,DEGREES=5.,3.,3.
CHORD=2*math.sin(math.radians(DEGREES)/2)
PENALTY=1000.


def pose(z):
    # Puck and pivot in pixels and unit stem axis. No speed or goal information.
    return torch.cat((UNIT*z[...,:4],(UNIT/120.)*(z[...,6:8]-z[...,4:6])),-1)


def close(x,y):
    """Pairwise comparison across the penultimate dimensions, with aligned batches."""
    # Broadcast coordinate components separately to bound GPU memory.
    def within(k,tol):
        dx=x[...,k].unsqueeze(-1)-y[...,k].unsqueeze(-2)
        dy=x[...,k+1].unsqueeze(-1)-y[...,k+1].unsqueeze(-2)
        return dx.square_().addcmul_(dy,dy)<=tol**2
    return within(0,PUCK)&within(2,PIVOT)&within(4,CHORD)


def revisits(proposed,previous):
    # Each candidate sees real positions through the current time, plus its
    # own strict past. Do not compare to other batches, plans or future steps.
    b,s,h,d=proposed.shape
    past=close(proposed.reshape(b,s*h,d),previous).any(-1).view(b,s,h)
    within=close(proposed,proposed).tril(-1).any(-1)
    return past|within


class PrefixCost:
    def __init__(self,arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.history=[]

    def observe(self,current):
        if self.arm!='best':
            self.history.append(pose(current))
            self.previous=torch.stack(self.history,dim=1)

    def per_step(self,predicted,goal):
        cost=distance(predicted[...,:8],goal[:,None,None,:8],0.)
        if self.arm!='best':
            mask=revisits(pose(predicted),self.previous)
            cost=cost+PENALTY*mask.to(cost.dtype)
        return cost

    def __call__(self,predicted,goal):
        return self.per_step(predicted,goal).amin(dim=-1)


def observed_repeats(states):
    raw=torch.as_tensor(states[::SUB],dtype=torch.float32).transpose(0,1)
    q=pose(pack(raw))
    return close(q,q).tril(-1).any(-1).T.numpy()


def evaluate(base,seed,arm,device,graph):
    ref=base/'horizon_control'/f'seed{seed}'/'h15'
    dest=base/'intermediate_control'/f'seed{seed}'/arm
    dest.mkdir(exist_ok=True,parents=True)
    path=base/'contact_layer'/f'seed{seed}'/'relu2.pt'
    cfg=json.loads((ref/'meta.json').read_text())
    expected=dict(seed=seed,horizon=HORIZON,moves=MOVES,samples=64,iterations=3,
                  checkpoint=digest(path),test=digest(base/'test200.npz'))
    assert all(cfg[k]==v for k,v in expected.items())
    meta=dict(expected,arm=arm,graph=graph,seconds={},puck_px=PUCK,pivot_px=PIVOT,degrees=DEGREES,
              penalty=PENALTY if arm!='best' else 0.)
    world=load_weights(BUILD['relu2'](),path)
    rows=[]
    for label,(tasks,starts,goals) in test_sets(base).items():
        start=perf_counter()
        model=(FastAdapter if graph else Adapter)(world)
        objective=PrefixCost(arm)
        states,cmd=rollout(None,model,starts,goals,seed,True,device,state_observer=observe,
                           score_dims=8,moves=MOVES,horizon=HORIZON,trajectory_cost=objective)
        meta['seconds'][label]=perf_counter()-start
        check_trace(states,cmd,starts,goals)
        scores,metrics=score(states,goals,tasks,label,seed,HORIZON)
        np.savez_compressed(dest/f'{label}.npz',states=states,commands=cmd,goals=goals,scores=scores)
        repeat=observed_repeats(states)
        for row in metrics:
            i=row['task']-(100 if label=='fresh' else 0)
            row.update(arm=arm,repeats=int(repeat[1:row['limit']+1,i].sum()))
        rows.extend(metrics)
        for limit in (24,MOVES):
            c=scores[:limit+1]
            print(seed,arm,label,limit,int((c.max(0)>.95).sum()),int((c[-1]>.95).sum()),
                  round(100*c.max(0).mean(),2),round(100*c[-1].mean(),2),
                  'repeat%',round(100*repeat[1:limit+1].mean(),2),flush=True)
        print('seconds',round(meta['seconds'][label],1),flush=True)
    write_csv(dest/'trials.csv',rows)
    (dest/'meta.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--eager',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        for arm in args.arms:
            print('start',seed,arm,flush=True)
            evaluate(args.base,seed,arm,torch.device(args.device),not args.eager and args.device=='cuda')
