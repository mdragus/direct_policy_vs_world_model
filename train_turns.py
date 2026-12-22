"""Mix searched rotations into the existing exact T-relative policy's training batches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from autonomous import blocks, coverage
from chunks import SEEDS, BATCH, UPDATES
from contact_runs import useful
from coordinate_train import direct_loss, evaluate, optimize
from coordinates import DirectCoordinates, direct_data, exact
from experiment import write_csv
from hindsight import encode
from models import Video
from rotation import MOVES, load_weights, suite
from turn_data import check_split
from zero_demo import digest

SLOTS = (0, 16, 4, 32, 64)


def training_data(s, a, pairs, device):
    z = exact(torch.as_tensor(s,dtype=torch.float32,device=device))
    actions = torch.as_tensor(a,dtype=torch.float32,device=device)
    return direct_data(z,actions,torch.as_tensor(pairs,device=device),False)


def rotations(s, a, g, device):
    """Pair each action with its requested turn. History is causal, including at t=0."""
    n = len(s)
    if s.shape!=(n,MOVES+1,5) or a.shape!=(n,MOVES,2) or g.shape!=(n,5):
        raise ValueError('Unexpected training shapes')
    check_split(s[:,0],g)
    if not (coverage(blocks(s[:,-1]),blocks(g)) > .95).all():
        raise ValueError('Unsolved example')
    if not np.isfinite(a).all() or np.max(np.abs(a))>2.0001:
        raise ValueError('Bad action')
    i,t = np.indices((n,MOVES)).reshape(2,-1)
    pairs = np.stack((i,t,np.full_like(t,MOVES+1)),axis=1)
    return training_data(np.concatenate((s,g[:,None]),axis=1),a,pairs,device)


def batches(seed, original, extra, slots, updates=UPDATES):
    if not 0 <= slots <= BATCH:
        raise ValueError('Invalid mix')
    size = (updates,BATCH)
    ids = np.random.default_rng(seed+10).integers(original,size=size)
    if slots:
        ids[:,:slots] = np.random.default_rng(seed+1254).integers(original,original+extra,size=size)[:,:slots]
    return ids


def train(base, device, seeds, slots, source='turns', group='rot_train'):
    out = base/group
    out.mkdir(parents=True,exist_ok=True)
    pool,test = base/'pool5'/'random.npz',base/'test200.npz'
    cfg = json.loads((pool.parent/'counts.json').read_text())
    pool_hash, test_hash = digest(pool),digest(test)
    if cfg['random']['sha']!=pool_hash or cfg['test_sha']!=test_hash:
        raise ValueError('Baseline inputs have changed')
    with np.load(pool) as f:
        s,a = f['states'],f['actions']
    with np.load(test) as f:
        assert np.array_equal(f['test_ids'],np.arange(200))
        tests = dict(rotation=suite(),fresh=(range(100,200),f['starts'][100:],f['goals'][100:]))
    src = base/'rot_train'/(source+'.npz')
    with np.load(src) as f:
        extra = rotations(f['states'],f['actions'],f['goals'],device)
        angles,counts = np.unique(np.round(np.rad2deg(f['goals'][:,4]),3),return_counts=True)
        meta = dict(training_angles=angles.tolist(),counts=counts.tolist(),extra_steps=int(f['steps']),
                    extra_digest=digest(src),steps=int(np.prod(a.shape[:2])),slots=slots,updates=UPDATES,
                    pool=pool_hash,test=test_hash,batch=BATCH,device=str(device))
    print('Extra examples',len(extra[0]),'from',meta['extra_steps'],'moves',flush=True)
    for seed in seeds:
        dest = out/f'seed{seed}'
        dest.mkdir(exist_ok=True)
        video_path = base.parent/f'seed{seed}'/'video.pt'
        cache = base/'rot_train'/f'pairs{seed}.npz'
        key = pool_hash+digest(video_path)
        if cache.exists():
            with np.load(cache) as f:
                if f['key'].item()!=key:
                    raise ValueError('Stale pair cache')
                pairs = f['pairs']
        else:
            # Preserve the previous replay filter. The policy only sees coordinates.
            video = load_weights(Video(),video_path)
            pairs = useful(encode(video,s))
            np.savez(cache,key=key,pairs=pairs)
        original = training_data(s,a,pairs,device)
        data = tuple(torch.cat((x,y)) for x,y in zip(original,extra))
        results = []
        for k in slots:
            name = f'mix{k}_exact'
            ids = torch.as_tensor(batches(seed,len(pairs),len(extra[0]),k),device=device)
            torch.manual_seed(seed+73)
            model = optimize(DirectCoordinates(False),data,ids,direct_loss)
            torch.save(model.state_dict(),dest/(name+'.pt'))
            results.extend(evaluate(dest,name,model,None,seed,tests,device))
            write_csv(dest/'trials.csv',results)
        info = dict(meta,seed=seed,pairs=len(pairs),video=digest(video_path))
        (dest/'done.json').write_text(json.dumps(info,indent=2))
        del original,data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    parser.add_argument('--slots',nargs='+',type=int,default=SLOTS)
    parser.add_argument('--source',default='turns')
    parser.add_argument('--group',default='rot_train')
    args=parser.parse_args()
    torch.set_num_threads(1)
    train(args.base,torch.device(args.device),args.seeds,args.slots,args.source,args.group)
