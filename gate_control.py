"""Closed-loop control with the two ReLU interaction checkpoints and matched direct actors."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from autonomous import blocks,coverage
from chunks import SEEDS
from contact_layer import ContactStep
from contact_runs import useful
from coordinate_train import direct_loss,optimize
from coordinates import exact,relative,policy_inputs
from experiment import write_csv
from models import mlp
from relu_step import ReluStep
from rotation import load_weights,measure,rollout,suite,SUB
from zero_demo import digest

ARMS=('plain','direct1','direct2','frozen1','frozen2','plan1','plan2','geometry')
BUILD={'relu':ReluStep,'relu2':lambda: ReluStep(True),'geometry':ContactStep}


def pack(raw):
    # First eight columns reproduce the prior planner's landmark cost exactly.
    return torch.cat((exact(raw[...,:5])[...,:8],raw),-1)


def observe(states,envs):
    v=torch.zeros(len(states),2) if envs is None else torch.tensor([list(e.agent.velocity) for e in envs])
    return pack(torch.cat((torch.as_tensor(states,dtype=torch.float32),v),1))


class Adapter(nn.Module):
    def __init__(self,world):
        super().__init__()
        self.world=world

    def forward(self,h,action):
        return pack(self.world(h[...,-1,8:],action))


def inputs(h,g):
    x,axes=policy_inputs(h,g,False)
    current=h[:,-1]
    offset=(current[:,:2]-current[:,2:4])
    local=torch.stack((offset,current[:,-2:]/320.),dim=1) @ axes
    # First four numbers match the contact model's input in the current T frame.
    return torch.cat((local.flatten(1),x[:,2:]),-1),axes


class GatedHead(nn.Module):
    """Own goal-conditioned gates for a direct actor trained from scratch."""
    def __init__(self,deep):
        super().__init__()
        self.gates=(nn.Sequential(nn.Linear(22,96),nn.ReLU(),nn.Linear(96,96))
                    if deep else nn.Linear(22,96))
        self.values=nn.Linear(22,96)
        self.out=nn.Linear(96,2,bias=False)

    def forward(self,x):
        return self.out(F.relu(self.gates(x))*self.values(x))


class Direct(nn.Module):
    def __init__(self,arm,world=None):
        super().__init__()
        if arm.startswith('direct'):
            self.net=GatedHead(arm=='direct2')
        else:
            # Identical head and initialization for plain and frozen. For the
            # no-transfer control the 96 additional features are always zero.
            self.net=mlp(118,204,2)
        self.world=world
        self.padded=not arm.startswith('direct')

    def features(self,x):
        if not self.padded:
            return x
        if self.world is None:
            return F.pad(x,(0,96))
        z=x[:,:4]
        interactions=F.relu(self.world.gates(z))*self.world.values(z)
        return torch.cat((x,interactions),1)

    def forward(self,h,g):
        x,axes=inputs(h,g)
        local=self.net(self.features(x))
        return (local[:,None] @ axes.transpose(1,2)).squeeze(1)


def dataset(raw,actions,device):
    # Exact centroid and angular changes replace the old video-based motion mask.
    s=pack(torch.as_tensor(raw,dtype=torch.float32))
    pairs=useful(relative(s))
    i,t,f=torch.from_numpy(pairs).T
    h=s[i[:,None],(t[:,None]+torch.arange(-2,1)).clamp_min(0)]
    x,axes=inputs(h,s[i,f])
    stop,_=inputs(h,h[:,-1])
    act=torch.as_tensor(actions,dtype=torch.float32)[i,t]
    y=(act[:,None] @ axes).squeeze(1)
    return tuple(d.to(device) for d in (x,stop,y))


def train_actor(arm,world,seed,data,batches,device):
    torch.manual_seed(seed+73)
    actor=Direct(arm,world).to(device)
    with torch.no_grad():
        x,hold,y=data
        train_data=(actor.features(x),actor.features(hold),y)
    return optimize(actor,train_data,batches,direct_loss)


def evaluate(dest,arm,model,seed,tests,device):
    planner=arm.startswith('plan') or arm=='geometry'
    rows=[]
    for label,(tasks,starts,goals) in tests.items():
        states,cmd=rollout(None,model,starts,goals,seed,planner,device,state_observer=observe,score_dims=8)
        np.savez_compressed(dest/f'{arm}_{label}.npz',states=states,commands=cmd,goals=goals)
        scores=coverage(blocks(states[::SUB]),blocks(goals))
        metrics=measure(states,goals,tasks,seed,arm) if label=='rotation' else None
        for i,(task,curve) in enumerate(zip(tasks,scores.T)):
            row=dict(seed=seed,arm=arm,suite=label,task=task['task'] if metrics else task,
                     degrees=task['degrees'] if metrics else '',initial=curve[0],
                     best=curve.max(),final=curve[-1],ever=int(curve.max()>.95),
                     end=int(curve[-1]>.95),under=metrics[i]['under'] if metrics else '')
            rows.append(row)
        print(seed,arm,label,int((scores.max(0)>.95).sum()),int((scores[-1]>.95).sum()),
              round(100*scores.max(0).mean(),2),round(100*scores[-1].mean(),2),flush=True)
    return rows


def run(base,device,seeds,arms,group):
    pool=base/'pool5'/'random.npz'
    test=base/'test200.npz'
    counts=json.loads((pool.parent/'counts.json').read_text())
    if counts['random']['sha']!=digest(pool) or counts['test_sha']!=digest(test):
        raise ValueError('Unexpected pool or evaluation split')
    train=np.random.default_rng(872).permutation(4185)[419:]
    with np.load(pool) as f,np.load(base/'coordinates'/'velocities.npz') as v:
        assert v['source'].item()==digest(pool)
        s=np.concatenate((f['states'][train],v['velocity'][train,:,:2]),-1)
        a=f['actions'][train]
    assert s.shape==(3766,25,7) and a.shape==(3766,24,2)
    with np.load(test) as f:
        assert np.array_equal(f['test_ids'],np.arange(200))
        tests=dict(fresh=(range(100,200),f['starts'][100:],f['goals'][100:]),rotation=suite())
    data=dataset(s,a,device)
    print('training moves',len(train)*24,'pairs',len(data[0]),flush=True)
    for seed in seeds:
        src=base/'contact_layer'/f'seed{seed}'
        dest=base/group/f'seed{seed}'
        dest.mkdir(exist_ok=True,parents=True)
        meta=json.loads((src/'comparison.json').read_text())
        assert (meta['seed'],meta['pool'],meta['train'],meta['steps'])==(seed,digest(pool),len(train),3000)
        ids=np.random.default_rng(seed+10).integers(len(data[0]),size=(3000,256))
        batches=torch.tensor(ids,device=device)
        log=dict(seed=seed,test=digest(test),pool=digest(pool),arms=list(arms),steps=3000,batch=256,
                 train_moves=len(train)*24,pairs=len(data[0]),models={})
        rows=[]
        for arm in arms:
            start=perf_counter()
            world=None
            info={}
            if arm.startswith(('plan','frozen')) or arm=='geometry':
                key='geometry' if arm=='geometry' else 'relu2' if arm.endswith('2') else 'relu'
                path=src/(key+'.pt')
                world=load_weights(BUILD[key](),path)
                info['checkpoint']=digest(path)
            if arm.startswith('plan') or arm=='geometry':
                model=Adapter(world)
            else:
                model=train_actor(arm,world,seed,data,batches,device)
                torch.save(model.state_dict(),dest/(arm+'.pt'))
            info['train_seconds']=perf_counter()-start
            info['trainable']=sum(p.numel() for p in model.parameters() if p.requires_grad)
            start=perf_counter()
            rows.extend(evaluate(dest,arm,model,seed,tests,device))
            info['eval_seconds']=perf_counter()-start
            log['models'][arm]=info
            write_csv(dest/'trials.csv',rows)
            (dest/'meta.json').write_text(json.dumps(log,indent=2))
        print('done',seed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--group',default='gate_control')
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.base,torch.device(args.device),args.seeds,args.arms,args.group)
