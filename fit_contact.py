"""Fit only the five contact parameters to archived random PushT transitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contact_layer import ContactStep
from coordinate_train import optimize
from zero_demo import digest


def pose_error(a,b):
    def pivot(z):
        return z[:,2:4]+45*torch.stack((-z[:,4].sin(),z[:,4].cos()),-1)
    da=a[:,4]-b[:,4]
    return (pivot(a)-pivot(b)).norm(dim=-1), torch.atan2(da.sin(),da.cos()).abs()


def loss(net,data,idx):
    x,a,y=(d.index_select(0,idx) for d in data)
    dp,dr=pose_error(net(x,a),y)
    return (dp.square()+(52*dr).square()).mean()


@torch.no_grad()
def measure(model,x,a,y,steps):
    # Feed predictions back into the next step. Each action remains a relative command.
    pred=x
    if model is not None:
        for t in range(steps):
            pred=model(pred,a[:,t])
    dp,dr=pose_error(pred,y)
    result={}
    delta,angle=pose_error(x,y)
    for name,mask in [('all',delta>=0),('moving',delta+52*angle>.25)]:
        result[name]=[int(mask.sum()),round(dp[mask].mean().item(),4),
                      round(torch.rad2deg(dr[mask]).mean().item(),4)]
    return result


def run(base,device):
    source=base/'pool5'/'random.npz'
    with np.load(source) as f, np.load(base/'coordinates'/'velocities.npz') as v:
        if digest(source)!=v['source'].item():
            raise ValueError('Mismatch between positions and velocities')
        s=np.concatenate((f['states'],v['velocity'][...,:2]),-1)
        a=f['actions']
    ids=np.random.default_rng(872).permutation(len(s))
    test,train=ids[:419],ids[419:]
    tensor=lambda x: torch.as_tensor(x,dtype=torch.float32,device=device)
    states,actions=tensor(s[train]),tensor(a[train])
    data=states[:,:-1].flatten(0,1),actions.flatten(0,1),states[:,1:].flatten(0,1)
    dp,dr=pose_error(data[0],data[2])
    moving=torch.where(dp+52*dr>.25)[0].cpu().numpy()
    batch=np.random.default_rng(357).choice(moving,size=(1800,256))
    print('training on',len(moving),'moving transitions',flush=True)
    trained=optimize(ContactStep(),data,torch.as_tensor(batch,device=device),loss)
    out=base/'contact_layer'
    out.mkdir(exist_ok=True)
    torch.save(trained.state_dict(),out/'step.pt')
    results={'params':torch.nn.functional.softplus(trained.raw).detach().tolist(),
             'pool':digest(source),'training_transitions':len(moving),'held_out_episodes':len(test)}
    print('learned',results['params'],flush=True)
    s,a=tensor(s[test]),tensor(a[test])
    for steps in (1,5):
        n=s.shape[1]-steps
        x=s[:,:n].flatten(0,1)
        y=s[:,steps:].flatten(0,1)
        commands=a.unfold(1,steps,1).transpose(-1,-2).flatten(0,1)
        for tag,model in [('static',None),('initial',ContactStep().to(device)),('learned',trained.to(device))]:
            key=f'{tag}_{steps}'
            results[key]=measure(model,x,commands,y,steps)
            print(key,results[key],flush=True)
    (out/'metrics.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.base,torch.device(args.device))
