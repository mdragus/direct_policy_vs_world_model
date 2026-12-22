"""Compare fixed geometry and learned ReLU contact gates on matched episodes and batches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contact_layer import ContactStep
from coordinate_train import optimize
from fit_contact import loss, measure, pose_error
from relu_step import ReluStep
from zero_demo import digest


def compare(base,device,seed,steps):
    source=base/'pool5'/'random.npz'
    with np.load(source) as f,np.load(base/'coordinates'/'velocities.npz') as v:
        if digest(source)!=v['source'].item():
            raise ValueError('Wrong velocities')
        s=np.concatenate((f['states'],v['velocity'][...,:2]),-1)
        a=f['actions']
    ids=np.random.default_rng(872).permutation(len(s))
    test,train=ids[:419],ids[419:]
    tensor=lambda x: torch.as_tensor(x,dtype=torch.float32,device=device)
    states,actions=tensor(s[train]),tensor(a[train])
    data=states[:,:-1].flatten(0,1),actions.flatten(0,1),states[:,1:].flatten(0,1)
    dp,dr=pose_error(data[0],data[2])
    moved=(dp+52*dr>.25).cpu().numpy()
    rng=np.random.default_rng(357)
    # Include free motion so that the learned gate can learn when to stay off.
    batch=np.concatenate([rng.choice(np.flatnonzero(mask),(steps,128)) for mask in (moved,~moved)],1)
    batch=torch.as_tensor(batch,device=device)
    out=base/'contact_layer'/f'seed{seed}'
    out.mkdir(exist_ok=True,parents=True)
    results=dict(seed=seed,pool=digest(source),steps=steps,train=len(train),test=len(test))
    s,a=tensor(s[test]),tensor(a[test])
    for tag,build in [('geometry',ContactStep),('relu',ReluStep),('relu2',lambda: ReluStep(True))]:
        torch.manual_seed(seed)
        model=optimize(build(),data,batch,loss)
        torch.save(model.state_dict(),out/f'{tag}.pt')
        model.to(device)
        results[tag]=dict(params=sum(p.numel() for p in model.parameters()))
        for h in (1,5):
            n=s.shape[1]-h
            x,y=s[:,:n].flatten(0,1),s[:,h:].flatten(0,1)
            commands=a.unfold(1,h,1).transpose(-1,-2).flatten(0,1)
            stats=measure(model,x,commands,y,h)
            results[tag][h]=stats
            print(seed,tag,h,stats,flush=True)
        (out/'comparison.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--steps',type=int,default=3000)
    args=p.parse_args()
    torch.set_num_threads(1)
    compare(args.base,torch.device(args.device),args.seed,args.steps)
