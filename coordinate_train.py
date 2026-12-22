"""Matched offline training and evaluation of direct and world-model PushT controllers."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from autonomous import coverage, blocks
from chunks import SEEDS, UPDATES, BATCH
from contact_runs import useful
from coordinates import (DirectCoordinates, direct_data, estimated, exact, observe,
                         relative, world_features)
from experiment import write_csv
from hindsight import encode
from models import Video, World, UNIT, advance
from rotation import load_weights, measure, rollout, suite, SUB
from train import UNROLL
from zero_demo import WIDTH, digest, windows

ARMS = ('relative_vision','relative_exact','full_vision','full_exact','full_motion',
        'world_latent','world_vision','world_exact')
DYNAMIC_ARMS = ('dynamics_exact', 'dynamics_motion')


def direct_loss(model, data, ids):
    x, hold, target = [t.index_select(0,ids) for t in data]
    predicted, stop = model.net(torch.cat((x,hold))).chunk(2)
    return (predicted-target).square().mean() + .75*stop.square().mean()


def world_loss(model, data, indices):
    z, actions = data
    t = indices[:,2]
    history = z[indices[:,:3]]
    losses = []
    for j in range(UNROLL):
        pred = model(history, actions[t+j])
        diff = pred-z[t+j+1]
        losses.append(diff[:,:2].square().sum(-1)+4*diff[:,2:].square().sum(-1))
        history = advance(history,pred)
    return torch.stack(losses).mean()


def optimize(model, data, indices, objective, capture=True):
    device = indices.device
    model.to(device)
    gpu = device.type=='cuda'
    graph = torch.cuda.CUDAGraph() if gpu and capture else None
    rates = .0002 + .0009*(1+np.cos(np.pi*np.arange(len(indices))/len(indices)))
    rates = torch.as_tensor(rates, device=device, dtype=torch.float32)
    current, rate = indices[0].clone(), rates[0].clone()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.0001,
                            fused=gpu, capturable=gpu)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = objective(model,data,current)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        return loss,norm

    stream = torch.cuda.Stream() if gpu else None
    if gpu:
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j,(row,lr) in enumerate(zip(indices.unbind(),rates.unbind())):
            current.copy_(row)
            rate.copy_(lr)
            if graph is None or j<4:
                loss,norm = step()
            else:
                if j==4:
                    with torch.cuda.graph(graph,stream=stream):
                        loss,norm = step()
                graph.replay()
        if not torch.isfinite(loss+norm).item():
            raise FloatingPointError('Nonfinite optimization')
        if opt.state[next(model.parameters())]['step'].item()!=len(indices):
            raise ValueError('Update count mismatch')
    if gpu:
        torch.cuda.current_stream().wait_stream(stream)
    return model.eval().cpu()


def errors(video, states, seed, name):
    """Estimate geometric error directly in pixels and degrees."""
    s = torch.tensor(states, dtype=torch.float32)
    expected = exact(s)
    actual = observe('vision',video,False)(s,None)
    a, b = relative(actual)[:,4:], relative(expected)[:,4:]
    cosine = (a*b).sum(-1)
    sine = a[:,0]*b[:,1]-a[:,1]*b[:,0]
    angle = torch.rad2deg(torch.atan2(sine.abs(),cosine))
    distances = (actual[:,:8]-expected[:,:8]).view(-1,4,2).norm(dim=-1)*UNIT
    result = dict(seed=seed,suite=name,n=len(s))
    for key,v in zip(('dot','pivot','top','tip','angle'),(*distances.T,angle)):
        result[key+'_mae'] = v.mean().item()
        result[key+'_p95'] = v.quantile(.95).item()
        result[key+'_max'] = v.max().item()
    return result


def evaluate(dest, name, model, video, seed, tests, device):
    family,mode = name.split('_')
    plan = family in ('world','dynamics')
    observer = observe(mode,video,family=='world')
    all_rows = []
    for label,(tasks,starts,goals) in tests.items():
        trace,cmd = rollout(video,model,starts,goals,seed,plan,device,state_observer=observer,
                            score_dims=8 if family=='dynamics' else None)
        np.savez_compressed(dest/f'{name}_{label}.npz',states=trace,commands=cmd,goals=goals)
        if label=='rotation':
            rows = measure(trace,goals,tasks,seed,name)
        else:
            scores = coverage(blocks(trace[::SUB]),blocks(goals))
            rows = [dict(seed=seed,model=name,task=task,initial=s[0],best=s.max(),final=s[-1],
                         ever=int(s.max()>.95),end=int(s[-1]>.95),under=-1,push_under=-1)
                    for task,s in zip(tasks,scores.T)]
        for r in rows:
            all_rows.append(dict(suite=label, **{k:r[k] for k in
                        ('seed','model','task','initial','best','final','ever','end','under','push_under')}))
        print(label,seed,name,*(round(100*np.mean([r[k] for r in rows]),2) for k in ('best','final')),
              *(sum(r[k] for r in rows) for k in ('ever','end','under','push_under')),flush=True)
    return all_rows


def run(base, seed, device, arms=ARMS, group='coordinates'):
    dest = base/group/f'seed{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    pool,test = base/'pool5'/'random.npz',base/'test200.npz'
    cfg = json.loads((pool.parent/'counts.json').read_text())
    pool_hash = digest(pool)
    if cfg['random']['sha']!=pool_hash or cfg['test_sha']!=digest(test):
        raise ValueError('Input mismatch')
    with np.load(pool) as f:
        s,a = f['states'],f['actions']
    with np.load(test) as f:
        assert np.array_equal(f['test_ids'],np.arange(200))
        tests = dict(rotation=suite(),fresh=(range(100,200),f['starts'][100:],f['goals'][100:]))
    video_path = base.parent/f'seed{seed}'/'video.pt'
    video = load_weights(Video(),video_path)
    assert a.shape==(4185,24,2) and s.shape==(4185,25,5)
    vpath = base/'coordinates'/'velocities.npz'
    if any(tag.endswith('_motion') for tag in arms):
        with np.load(vpath) as f:
            if f['source'].item()!=pool_hash:
                raise ValueError('Wrong velocity replay')
            vel=torch.as_tensor(f['velocity'],device=device)
    print('Preparing',seed,device,flush=True)
    # The video supplies the original sampling mask, shared by all direct arms.
    need_direct = any(not tag.startswith(('world_', 'dynamics_')) for tag in arms)
    need_video = need_direct or any(tag in ('world_latent','world_vision') for tag in arms)
    latent = encode(video,s) if need_video else None
    pairs = useful(latent) if need_direct else np.empty((0,3),dtype=np.int64)
    pairs_gpu = torch.as_tensor(pairs,device=device)
    if need_direct:
        batches = np.random.default_rng(seed+10).integers(len(pairs),size=(UPDATES,BATCH))
        ids = torch.as_tensor(batches,device=device)
    planner_ids = torch.as_tensor(windows(seed,len(s),UPDATES),device=device)
    states = torch.as_tensor(s,dtype=torch.float32,device=device)
    actions = torch.as_tensor(a,dtype=torch.float32,device=device)
    features = {'exact':exact(states)}
    if need_video:
        features['latent'] = latent.to(device)
        features['vision'] = torch.cat([estimated(video,x) for x in latent.split(128)]).to(device)
    if any(tag.endswith('_motion') for tag in arms):
        features['motion'] = exact(states,vel)
    estimates = [errors(video,np.concatenate([start,goal]),seed,label)
                 for label,(_,start,goal) in tests.items()]
    write_csv(dest/'visual_errors.csv',estimates)
    print('Rotation angle MAE',estimates[0]['angle_mae'],flush=True)
    meta = dict(seed=seed,pool=pool_hash,test=digest(test),video=digest(video_path),
                steps=a.shape[0]*a.shape[1],updates=UPDATES,batch=BATCH,pairs=len(pairs),
                params={},device=str(device))
    rows=[]
    for name in arms:
        started=perf_counter()
        family,mode=name.split('_')
        z=features[mode]
        torch.manual_seed(seed+73)
        if family in ('world','dynamics'):
            code = z if mode=='latent' or family=='dynamics' else world_features(z)
            data = (code.flatten(0,1),F.pad(actions,(0,0,0,1)).flatten(0,1))
            model=optimize(World(WIDTH,dim=code.shape[-1]),data,planner_ids,world_loss)
        else:
            full = family=='full'
            data = direct_data(z,actions,pairs_gpu,full)
            model=optimize(DirectCoordinates(full),data,ids,direct_loss)
        meta['params'][name]=sum(p.numel() for p in model.parameters())
        print('Trained',seed,name,round(perf_counter()-started,2),'seconds',flush=True)
        torch.save(model.state_dict(),dest/f'{name}.pt')
        rows.extend(evaluate(dest,name,model,video,seed,tests,device))
        write_csv(dest/'trials.csv',rows)
        del data
    (dest/'done.json').write_text(json.dumps(meta,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--dynamics',action='store_true',help='Run matched 13-channel dynamics controls')
    args=p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        if args.dynamics:
            run(args.base,seed,torch.device(args.device),DYNAMIC_ARMS,'coordinate_dynamics')
        else:
            run(args.base,seed,torch.device(args.device),args.arms)
    print('Coordinate runs complete',flush=True)
