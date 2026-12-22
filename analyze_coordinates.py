"""Audit saved coordinate experiments and compute paired, task-level comparisons."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from autonomous import blocks, coverage
from coordinate_train import ARMS, DYNAMIC_ARMS
from coordinates import observe, relative, UNIT
from chunks import SEEDS, UPDATES, BATCH
from experiment import write_csv
from models import Video
from prepare import LAG
from rotation import angle_error, center, classify, load_weights, suite, SUB
from zero_demo import digest

PAIRS = [('dynamics_motion','dynamics_exact'),('relative_exact','relative_vision'), ('full_exact','full_vision'),
         ('full_motion','full_exact'), ('world_exact','world_vision'),
         ('world_vision','world_latent'), ('world_exact','world_latent')]
KEYS = ('best','final','ever','end','under','push_under')


def training_support(states):
    """Count eligible hindsight intervals before the per-seed visual motion filter."""
    t,f=np.triu_indices(states.shape[1],k=1)
    ok=(t<=21)&(f-t<=LAG)
    t,f=t[ok],f[ok]
    pivots=center(states)
    distance=np.linalg.norm(pivots[:,t]-pivots[:,f],axis=-1)
    rotation=np.rad2deg(angle_error(states[:,t,4],states[:,f,4]))
    return [dict(intervals=distance.size,minimum_deg=deg,maximum_px=px,
                 turned=int((rotation>=deg).sum()),near_pure=int(((distance<=px)&(rotation>=deg)).sum()))
            for deg in (5,15,30,45,90) for px in (2,5)]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def angle_diagnostics(video, seed, starts, goals):
    # Check the relative error actually relevant to this rotation task.
    visual = observe('vision',video,False)
    current,target = [visual(s,None) for s in (starts,goals)]
    a,b = [relative(z)[:,4:].numpy() for z in (current,target)]
    predicted = np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(axis=1))
    actual = goals[:,4]-starts[:,4]
    err = np.rad2deg(angle_error(actual,predicted))
    shift = (current[:,2:4]-target[:,2:4]).norm(dim=-1).numpy()*UNIT
    return [dict(seed=seed,task=i,degrees=round(np.rad2deg(truth)),estimated=np.rad2deg(pred),
                 error=de,apparent_shift=ds)
            for i,(truth,pred,de,ds) in enumerate(zip(actual,predicted,err,shift))]


def summarize(rows):
    summary,paired=[],[]
    for label,n in [('rotation',95),('fresh',100)]:
        metrics=KEYS if label=='rotation' else KEYS[:4]
        values={}
        for name in ARMS+DYNAMIC_ARMS:
            group=[r for r in rows if r['suite']==label and r['model']==name]
            assert len(group)==len(SEEDS)*n
            a=np.asarray([[r[k] for k in metrics] for r in group],dtype=float).reshape(len(SEEDS),n,-1)
            values[name]=a
            result=dict(suite=label,model=name,trials=len(group),best=100*a[:,:,0].mean(),
                        final=100*a[:,:,1].mean(),ever=int(a[:,:,2].sum()),end=int(a[:,:,3].sum()),
                        under=int(a[:,:,4].sum()) if label=='rotation' else '',
                        push_under=int(a[:,:,5].sum()) if label=='rotation' else '',
                        **{f'final_{s}':100*a[j,:,1].mean() for j,s in enumerate(SEEDS)})
            summary.append(result)
        draws=np.random.default_rng(392).integers(n,size=(10000,n))
        for left,right in PAIRS:
            diff=100*(values[left]-values[right]).mean(axis=0)
            lo,hi=np.quantile(diff[draws].mean(axis=1),[.025,.975],axis=0)
            for k,d,l,h in zip(metrics,diff.mean(axis=0),lo,hi):
                paired.append(dict(suite=label,model=left,reference=right,metric=k,pp=d,low=l,high=h))
    return summary,paired


def audit(base):
    out=base/'coordinates'
    torch.set_num_threads(1)
    rot,rs,rg=suite()
    with np.load(base/'test200.npz') as data:
        fs,fg=data['starts'][100:],data['goals'][100:]
    with np.load(base/'pool5'/'random.npz') as data:
        support=training_support(data['states'])
    pool_hash=digest(base/'pool5'/'random.npz')
    suite_hash=digest(base/'test200.npz')
    trials,angles,errors=[],[],[]
    for seed in SEEDS:
        folder=out/f'seed{seed}'
        extra=base/'coordinate_dynamics'/f'seed{seed}'
        vp=base.parent/f'seed{seed}'/'video.pt'
        expected=dict(pool=pool_hash,test=suite_hash,video=digest(vp),steps=100440,
                      updates=UPDATES,batch=BATCH,seed=seed)
        for location,names in [(folder,ARMS),(extra,DYNAMIC_ARMS)]:
            meta=json.loads((location/'done.json').read_text())
            if not all(meta[k]==v for k,v in expected.items()) or set(meta['params'])!=set(names):
                raise ValueError('Incomplete training metadata')
            for left,right in PAIRS:
                if left in names:
                    assert meta['params'][left]==meta['params'][right]
        errors.extend(read(folder/'visual_errors.csv'))
        with torch.no_grad():
            angles.extend(angle_diagnostics(load_weights(Video(),vp),seed,rs,rg))
        records=read(folder/'trials.csv')+read(extra/'trials.csv')
        for name in ARMS+DYNAMIC_ARMS:
            src=extra if name in DYNAMIC_ARMS else folder
            for label,starts,goals,first in [('rotation',rs,rg,0),('fresh',fs,fg,100)]:
                with np.load(src/f'{name}_{label}.npz') as trace:
                    states=trace['states']
                    np.testing.assert_array_equal(goals,trace['goals'])
                    np.testing.assert_allclose(starts,states[0],atol=.005)
                    commands=trace['commands']
                    assert states.shape==(241,len(starts),5)
                    assert commands.shape==(24,len(starts),2)
                    assert (commands>=0).all() and (commands<=512).all()
                    assert np.abs(commands-states[:-1:SUB,:,:2]).max()<=96.001
                curves=coverage(blocks(states[::SUB]),blocks(goals))
                source=[r for r in records if r['suite']==label and r['model']==name]
                assert len(source)==len(starts)
                for i,(r,c) in enumerate(zip(source,curves.T)):
                    assert int(r['task'])==first+i and int(r['seed'])==seed
                    np.testing.assert_allclose([float(r[k]) for k in ('initial','best','final')],
                                               [c[0],c.max(),c[-1]],rtol=0,atol=1e-6)
                    assert int(r['ever'])==int(c.max()>.95) and int(r['end'])==int(c[-1]>.95)
                    if label=='rotation':
                        q=classify(states[:,i])
                        assert all(int(r[k])==q[k] for k in ('under','push_under'))
                    trials.append(r)
    summary,paired=summarize(trials)
    for key,rows in [('summary',summary),('comparisons',paired),('errors',errors),
                     ('angle_errors',angles),('support',support),('trials',trials)]:
        write_csv(out/f'{key}.csv',rows)
    for r in summary:
        print(r['suite'],r['model'],round(r['best'],2),round(r['final'],2),
              r['ever'],r['end'],r['under'],r['push_under'])
    print('Verified',len(trials),'trials')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    audit(parser.parse_args().base)
