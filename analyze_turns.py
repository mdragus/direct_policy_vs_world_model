"""Check the matched baseline and summarize the rotation data intervention."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from experiment import write_csv
from rotation import suite
from train_turns import SLOTS,SEEDS,UPDATES,BATCH


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def analyze(root):
    folder=root/'rot_train'
    tasks,_,_=suite()
    data=[]
    for seed in SEEDS:
        dest=folder/f'seed{seed}'
        meta=json.loads((dest/'done.json').read_text())
        assert (meta['seed'],meta['updates'],meta['batch'],meta['slots'])==(seed,UPDATES,BATCH,list(SLOTS))
        old=root/'coordinates'/f'seed{seed}'/'trials.csv'
        if not old.exists():
            old=root/'coordinates'/'trials.csv'
        ref={(r['suite'],r['task']):r for r in read(old)
             if r['model']=='relative_exact' and int(r['seed'])==seed}
        assert len(ref)==195
        rows=read(dest/'trials.csv')
        assert len(rows)==195*len(SLOTS)
        assert len({(r['model'],r['suite'],r['task']) for r in rows})==len(rows)
        for r in rows:
            original=ref[r['suite'],r['task']]
            assert int(r['seed'])==seed and r['initial']==original['initial']
            if r['model']=='mix0_exact':
                assert all(v==original[k] for k,v in r.items() if k!='model')
            assert int(r['ever'])==int(float(r['best'])>.95)
            assert int(r['end'])==int(float(r['final'])>.95)
            r['degrees']=tasks[int(r['task'])]['degrees'] if r['suite']=='rotation' else ''
            data.append(r)
    summary=[]
    for slots in sorted(SLOTS):
        for label,n in [('rotation',95),('fresh',100)]:
            group=[r for r in data if r['suite']==label and r['model']==f'mix{slots}_exact']
            assert len(group)==n*len(SEEDS)
            row=dict(rotation_pct=100*slots/BATCH,suite=label,trials=len(group))
            for k in ['ever','end','under','push_under']:
                row[k]=sum(int(r[k]) for r in group) if label=='rotation' or k in ('ever','end') else ''
            for k in ['best','final']:
                row[k+'_pct']=round(100*np.mean([float(r[k]) for r in group]),3)
            for seed in SEEDS:
                row[f'solves_{seed}']=sum(int(r['ever']) for r in group if int(r['seed'])==seed)
            summary.append(row)
    write_csv(folder/'summary.csv',summary)
    write_csv(folder/'trials.csv',data)
    print('Verified',len(data),'evaluations including all 585 baseline results')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    analyze(p.parse_args().base)
