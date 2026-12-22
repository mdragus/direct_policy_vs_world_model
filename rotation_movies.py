"""Render physical substep traces for the PushT rotation test."""
import argparse
import json
from pathlib import Path

import numpy as np

from autonomous import blocks, coverage
from movies import (Art, BG, GRAY, INK, ORANGE, PANELS, PW, RULE, TEAL,
                    camera, encode_video, extent, pct, polygon)
from rotation import CENTER, SUB, angle_error, center, classify, suite

CASES = [
    (17,47,'Routes','local','local_wide','Two routes to the stem',16,
     'The target is the gold outline. Both policies start directly above the T.',
     'The direct policy cuts in from the side. The wider RL policy goes under the tip.',
     'Wider RL gets closer to the target angle, but the center drifts 19 pixels.'),
    (17,43,'Planner','local','planner','Getting around is only half the job',12,
     'Both pucks travel around the left end of the crossbar.',
     'The planner reaches the tip and pushes. The direct policy takes a wider arc.',
     'The planner reaches 85.1% overlap. The direct policy never moves the T.'),
    (17,44,'Replan','synthetic_r1','synthetic_r10','One model, two schedules',16,
     'Both policies use the same autoregressive model trained on synthetic actions.',
     'Only the policy on the left has reached the stem. Its first push is just starting.',
     'Frequent replanning helps here. Executing ten moves at a time leaves the T untouched.'),
    (7,31,'Wrong-way','hybrid','planner','More overlap, wrong direction',17,
     'The goal is a clockwise quarter turn. Watch the angle error as well as overlap.',
     'The hybrid reaches the bottom. The planner has already pushed from above.',
     'Both increase overlap, yet both finish farther from the desired angle.'),
    (7,25,'Solution','mixed_r1','reference','A rotation that works',14,
     'The reference used 864 simulator trials to search for a path. It is a feasibility check.',
     'The reference goes underneath, pushes up on the left and returns over the top.',
     'A second push restores the center. The reference reaches 98.3% overlap in 24 moves.')
]
NAMES = {'local':'Direct MLP', 'local_wide':'Wider RL hybrid', 'planner':'World model + planner',
         'synthetic_r1':'Replan every move', 'synthetic_r10':'Replan every 10 moves',
         'hybrid':'RL hybrid','mixed_r1':'Autoregressive · mixed data','reference':'Simulator search'}
BLUE='#2854ce'


def collect(folder):
    tasks,starts,goals=suite()
    clips=[]
    for seed,i,_,left,right,*_ in CASES:
        record=dict(**tasks[i],goal=goals[i].tolist(),seed=seed,tracks=[])
        for name in (left,right):
            if name=='reference':
                with np.load(folder/f'reference{i}.npz') as data:
                    trace=data['trace']
                    if int(data['search_rollouts'])!=864:
                        raise ValueError('Update search budget in caption')
            else:
                with np.load(folder/f'seed{seed}'/(name+'.npz')) as data:
                    trace=data['trace'][:,i]
            np.testing.assert_allclose(trace[0],starts[i],atol=.005)
            curve=coverage(blocks(trace),blocks(goals[i]))
            record['tracks'].append(dict(model=name,states=trace.tolist(),overlap=curve.tolist()))
        clips.append(record)
    (folder/'replays.json').write_text(json.dumps(clips,separators=(',',':')))
    return clips


def render(record,case,preview=False,expected=None,*,moves=24,captions=None):
    seed,task,slug,left,right,title,pause,intro,inside,end=case
    tracks=record['tracks']
    assert (seed,task,left,right)==(record['seed'],record['task'],*(t['model'] for t in tracks))
    goal=np.asarray(record['goal'])
    target=polygon(goal)
    states=[np.asarray(t['states']) for t in tracks]
    curves=[np.asarray(t['overlap']) for t in tracks]
    stamps=[classify(st)['onset'] for st in states]
    for st,curve in zip(states,curves):
        np.testing.assert_allclose(st[0],states[0][0])
        np.testing.assert_allclose(coverage(blocks(st),blocks(goal)),curve,atol=1e-6)
    last=moves*SUB
    assert all(len(st)==last+1 for st in states)
    if expected is None:
        expected = {'Routes':[40.7,60.9],'Planner':[72.4,85.1],'Replan':[66.6,49.9],
                    'Wrong-way':[35.6,55.4],'Solution':[54.8,98.3]}[slug]
    assert [round(100*curve[-1],1) for curve in curves]==expected
    # Use the same fixed camera, pivot and scale in the two panels.
    pts=[target]+extent(states[0])+extent(states[1])
    cams=[camera(x,pts,height=495,cy=436) for x in PANELS]
    a=record['degrees']
    direction='CLOCKWISE' if a>0 else 'COUNTERCLOCKWISE'
    base=Art()
    base.header(title,f'{abs(a)}° {direction}    /    TASK {task}    /    SEED {seed}')
    for (x,(project,scale),name,pal) in zip(PANELS,cams,(left,right),(TEAL,ORANGE)):
        base.field(x,98,PW,696)
        base.box((x+3,99,x+PW-3,182),BG,14)
        base.box((x+3,691,x+PW-3,792),BG,14)
        base.box((x+23,122,x+30,156),pal[0],4)
        base.txt(x+45,141,NAMES[name],29,INK,'bold')
        base.line([(x+22,180),(x+PW-22,180)],RULE,1.5)
        base.line([(x+22,692),(x+PW-22,692)],RULE,1.5)
        base.target(project(target))
        for xx,label in [(24,'MOVE'),(174,'ANGLE ERROR'),(378,'CENTER DRIFT'),(580,'FIRST PUSH')]:
            base.txt(x+xx,719,label,16,GRAY,'bold')
    base.dot((60,850),9,'#7096ff')
    base.txt(83,851,'PATH',18,'#b9ceff','bold')
    base.line([(151,829),(151,873)],'#526772',1.5)
    ticks=range(last+1) if moves==24 else np.rint(np.linspace(0,last,moves*3+1)).astype(int)
    for j in ticks:
        if preview and j not in (0,pause*SUB,last):
            continue
        art=Art(base.image)
        for x,(project,scale),st,curve,onset,pal in zip(PANELS,cams,states,curves,stamps,(TEAL,ORANGE)):
            s=st[j]
            k=j//SUB
            # For long runs, show the last 20 moves to avoid obscuring the action.
            begin=0 if moves==24 else max(0,k-20)*SUB
            path=project(st[begin:j+1,:2])
            if j:
                art.line(path,(255,255,255,205),5.7)
                art.line(path,(36,81,190,185),3)
            art.dot(path[0],8.5,BLUE)
            art.dot(path[0],5.3,BG)
            for p in path[SUB::SUB]:
                art.dot(p,3.9,'#4068bc')
            art.block(project(polygon(s)),pal)
            art.dashed(project(target),'#6f5718',2.6)
            art.puck(path[-1],15*scale)
            hit=curve[j if moves==24 else k*SUB]>.95
            art.txt(x+PW-26,141,pct(curve[j if moves==24 else k*SUB]),36,'#087258' if hit else INK,'bold','r')
            art.txt(x+PW-175,141,'SOLVED' if hit else 'OVERLAP',16,GRAY,'bold','r')
            angle=np.rad2deg(angle_error(s[4],goal[4]))
            delta=np.linalg.norm(center(s)-CENTER)
            mark='—' if j<onset or onset<0 else f'{onset/SUB:.1f}'
            for xx,label in [(24,f'{k:02} / {moves}'),(174,f'{angle:.1f}°'),
                             (378,f'{delta:.1f} px'),(580,mark)]:
                art.txt(x+xx,756,label,27,INK,'semi')
            art.box((x+18,780,x+PW-18,786),'#d3dedb',3)
            if j:
                art.box((x+18,780,x+18+(PW-36)*j/last,786),pal[0],3)
        text=end if j==last else inside if j>=pause*SUB else intro
        if captions is not None and j!=last:
            text=captions[max(t for t in captions if t<=k)]
        art.txt(178,850,text,25,'#f7faf8','semi')
        yield art.image, (44 if j==0 else 82 if j==last else 39 if j==pause*SUB else 1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='rotation folder on the evaluation host or replays.json')
    p.add_argument('--out',type=Path,default=Path('runs/rotation'))
    p.add_argument('--preview',action='store_true')
    p.add_argument('--case',choices=[case[2] for case in CASES])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    data=collect(args.source) if args.source.is_dir() else json.loads(args.source.read_text())
    for item,case in zip(data,CASES,strict=True):
        if args.case and case[2]!=args.case:
            continue
        imgs=render(item,case,args.preview)
        if args.preview:
            for count,(image,_) in enumerate(imgs):
                image.resize((880,495)).save(args.out/f'{case[2]}-{count}.png')
        else:
            encode_video(args.out/f'PushT-rotation-{case[2]}.mp4',imgs)
