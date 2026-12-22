"""Audit the saved control trajectories and compare controllers on paired tasks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from autonomous import blocks,coverage
from experiment import write_csv
from gate_control import ARMS,SEEDS
from rotation import SUB,suite,classify
from zero_demo import digest


def audit(base):
    out=base/'gate_control'
    _,starts,goals=suite()
    with np.load(base/'test200.npz') as f:
        tests=dict(fresh=(f['starts'][100:],f['goals'][100:],100),rotation=(starts,goals,0))
    data=[]
    for seed in SEEDS:
        folder=out/f'seed{seed}'
        meta=json.loads((folder/'meta.json').read_text())
        assert meta['pool']==digest(base/'pool5'/'random.npz') and meta['test']==digest(base/'test200.npz')
        assert (meta['seed'],meta['train_moves'],meta['steps'],meta['batch'])==(seed,90384,3000,256)
        assert set(meta['models'])==set(ARMS)
        for i in (1,2):
            key='relu' if i==1 else 'relu2'
            checkpoint=base/'contact_layer'/f'seed{seed}'/(key+'.pt')
            for prefix in ('frozen','plan'):
                assert meta['models'][prefix+str(i)]['checkpoint']==digest(checkpoint)
        with (folder/'trials.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(ARMS)*195
        for arm in ARMS:
            for label,(initial,target,offset) in tests.items():
                with np.load(folder/f'{arm}_{label}.npz') as f:
                    s,c=f['states'],f['commands']
                    np.testing.assert_array_equal(f['goals'],target)
                assert s.shape==(241,len(initial),5) and c.shape==(24,len(initial),2)
                np.testing.assert_allclose(initial,s[0],atol=.005)
                assert np.isfinite(s).all() and c.min()>=0 and c.max()<=512
                assert np.abs(c-s[:-1:SUB,:,:2]).max()<=96.001
                scores=coverage(blocks(s[::SUB]),blocks(target))
                group=[r for r in rows if r['arm']==arm and r['suite']==label]
                for j,(r,curve) in enumerate(zip(group,scores.T,strict=True)):
                    assert int(r['task'])==offset+j and int(r['seed'])==seed
                    np.testing.assert_allclose([float(r[k]) for k in ('initial','best','final')],
                                               [curve[0],curve.max(),curve[-1]],atol=1e-7)
                    assert int(r['ever'])==int(curve.max()>.95) and int(r['end'])==int(curve[-1]>.95)
                    if label=='rotation':
                        assert int(r['under'])==classify(s[:,j])['under']
                    data.append(r)
    write_csv(out/'trials.csv',data)
    print('Verified',len(data),'trials')
    return data


def summarize(data):
    table,comparisons=[],[]
    for label,n in [('fresh',100),('rotation',95)]:
        metrics=['ever','end','best','final']+(['under'] if label=='rotation' else [])
        results={}
        for arm in ARMS:
            rows=[r for r in data if r['arm']==arm and r['suite']==label]
            a=np.array([[float(r[k]) for k in metrics] for r in rows]).reshape(len(SEEDS),n,-1)
            results[arm]=a
            table.append(dict(arm=arm,suite=label,n=len(rows),ever=int(a[:,:,0].sum()),
                              end=int(a[:,:,1].sum()),best_pct=round(100*a[:,:,2].mean(),3),
                              final_pct=round(100*a[:,:,3].mean(),3),
                              under=int(a[:,:,4].sum()) if label=='rotation' else '',
                              **{f'solved_{s}':int(a[i,:,0].sum()) for i,s in enumerate(SEEDS)}))
        draws=np.random.default_rng(9801).integers(n,size=(10000,n))
        for left,right in [('plan1','direct1'),('plan2','direct2'),('plan2','plan1'),
                           ('direct2','direct1'),('plan1','frozen1'),('plan2','frozen2'),
                           ('frozen1','plain'),('frozen2','plain'),('geometry','plan2')]:
            d=100*(results[left]-results[right]).mean(axis=0)
            low,high=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            for metric,m,lo,hi in zip(metrics,d.mean(0),low,high):
                comparisons.append(dict(suite=label,left=left,right=right,metric=metric,
                                        delta=round(m,3),low=round(lo,3),high=round(hi,3)))
    return table,comparisons


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    base=p.parse_args().base
    table,ci=summarize(audit(base))
    write_csv(base/'gate_control'/'summary.csv',table)
    write_csv(base/'gate_control'/'comparisons.csv',ci)
