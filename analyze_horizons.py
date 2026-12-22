"""Recompute physical scores, verify the 24-step reference and compare paired trials."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from experiment import write_csv
from horizon_control import check_trace,score,test_sets,LIMITS,HORIZONS,SEEDS
from zero_demo import digest


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(rows):
    table,comparisons=[],[]
    for label,n in [('fresh',100),('rotation',95)]:
        metrics=['ever','end','best','final']+(['under'] if label=='rotation' else [])
        values={}
        for h in sorted(HORIZONS):
            for limit in LIMITS:
                group=[r for r in rows if r['suite']==label and int(r['horizon'])==h and int(r['limit'])==limit]
                group.sort(key=lambda r:(int(r['seed']),int(r['task'])))
                first=100 if label=='fresh' else 0
                assert [(int(r['seed']),int(r['task'])) for r in group]==[
                    (seed,i+first) for seed in SEEDS for i in range(n)]
                a=np.array([[float(r[k]) for k in metrics] for r in group]).reshape(len(SEEDS),n,-1)
                values[(h,limit)]=a
                hit=[int(r['first']) for r in group if int(r['ever'])]
                assert all(0<=j<=limit for j in hit)
                table.append(dict(suite=label,horizon=h,moves=limit,n=len(group),
                    solved=int(a[:,:,0].sum()),end=int(a[:,:,1].sum()),
                    best_pct=round(100*a[:,:,2].mean(),3),final_pct=round(100*a[:,:,3].mean(),3),
                    median_first=float(np.median(hit)) if hit else '',
                    under=int(a[:,:,4].sum()) if label=='rotation' else '',
                    **{f'seed{seed}':int(a[i,:,0].sum()) for i,seed in enumerate(SEEDS)}))
        draw=np.random.default_rng(5411).integers(n,size=(10000,n))
        for left,right in [((15,120),(5,24)),((15,120),(5,120)),((15,24),(5,24)),
                           ((15,120),(15,24)),((5,120),(5,24))]:
            change=values[left]-values[right]
            d=100*change.mean(0)
            lo,hi=np.percentile(d[draw].mean(1),[2.5,97.5],axis=0)
            for j,k in enumerate(metrics):
                comparisons.append(dict(suite=label,horizon=left[0],moves=left[1],
                    ref_horizon=right[0],ref_moves=right[1],metric=k,
                    delta_pp=round(d[:,j].mean(),3),low=round(lo[j],3),high=round(hi[j],3),
                    improved=int((change[:,:,j]>0).sum()),worse=int((change[:,:,j]<0).sum())))
    return table,comparisons


def audit(base):
    out=base/'horizon_control'
    tests=test_sets(base)
    all_rows=[]
    by_step={(label,h):[] for label in tests for h in HORIZONS}
    for seed in SEEDS:
        old=base/'gate_control'/f'seed{seed}'
        ck=digest(base/'contact_layer'/f'seed{seed}'/'relu2.pt')
        assert ck==json.loads((old/'meta.json').read_text())['models']['plan2']['checkpoint']
        for h in HORIZONS:
            src=out/f'seed{seed}'/f'h{h}'
            meta=json.loads((src/'meta.json').read_text())
            expected=dict(seed=seed,horizon=h,moves=120,samples=64,iterations=3,
                          checkpoint=ck,test=digest(base/'test200.npz'))
            assert all(meta[k]==v for k,v in expected.items())
            saved=read(src/'trials.csv')
            rebuilt=[]
            for label,(tasks,starts,goals) in tests.items():
                with np.load(src/f'{label}.npz') as f:
                    np.testing.assert_array_equal(f['goals'],goals)
                    s=f['states']
                    check_trace(s,f['commands'],starts,goals,old/f'plan2_{label}.npz' if h==5 else None)
                    scores,rows=score(s,goals,tasks,label,seed,h)
                    np.testing.assert_allclose(scores,f['scores'],atol=1e-10,rtol=0)
                rebuilt.extend(rows)
                by_step[label,h].append(scores)
            assert [{k:str(v) for k,v in row.items()} for row in rebuilt]==saved
            all_rows.extend(saved)
    curves=[]
    for (label,h),scores in by_step.items():
        c=np.concatenate(scores,axis=1)
        best=np.maximum.accumulate(c,axis=0)
        for t in range(len(c)):
            curves.append(dict(suite=label,horizon=h,move=t,n=c.shape[1],
                               solved=int((best[t]>.95).sum()),current=int((c[t]>.95).sum()),
                               best_pct=round(100*best[t].mean(),4),current_pct=round(100*c[t].mean(),4)))
    summary,paired=summarize(all_rows)
    for name,records in [('trials',all_rows),('summary',summary),('comparisons',paired),('curves',curves)]:
        write_csv(out/(name+'.csv'),records)
    print('Verified',len(all_rows)//len(LIMITS),'trajectories and',len(all_rows),'budget scores')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    audit(p.parse_args().base)
