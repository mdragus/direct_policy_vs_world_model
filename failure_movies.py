"""Replay a few failures of local_both and the random paths which defined those targets.

Run with the contact experiment directory to save replays, or use replays.json
on the rendering machine. Requires Pillow and ffmpeg with libx264 for rendering.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from reward_shaping import angle_error, separation, DIAMETER

CASES = [
    (17,198,'Lost-target','On target for one move',9,
     'Watch the overlap as the T moves into place. Can it stay above 95%?',
     'At 95.7% on move 9, the T starts drifting away on the very next move.',
     'The T finishes just 0.1° off, but its center is 4 pixels out of place.'),
    (7,113,'Wrong-turn','Turning the wrong way',12,
     'The blue dot spends the first ten moves getting into position.',
     'Once the T starts turning, its angle moves farther from the target.',
     'The angle error grows from 35.3° to 60.7°. All three seeds missed this goal.'),
    (27,145,'Offset','Correct angle, wrong position',20,
     'The policy needs to slide the T across the board and rotate it.',
     'The angle is nearly right. The two crossbars are still offset.',
     'Only 1.2° of rotation remains, but the centers are 17 pixels apart.'),
    (17,197,'Overshoot','Past the best position',16,
     'The two shapes start with no overlap. Watch the lower edge of the target.',
     'The policy peaks at 51.2% on move 16, then keeps sliding past the target.',
     'Overlap falls to 22.1%. This was the lowest finish in the 300 trials.'),
    (27,122,'Detour','The long way around',8,
     'The dotted circle marks one T diameter from the center of the block.',
     'The dot goes outside on moves 7 and 8. Overlap stays flat through move 12.',
     'The dot returns and the T reaches 85.4% by the last move.'),
]


def capture(base, dest):
    from prepare import simulator, reset_at
    from autonomous import blocks, coverage
    with np.load(base/'test200.npz') as f:
        tests = dict(f)

    def replay(i, commands):
        env = simulator()
        poses = [reset_at(env, tests['starts'][i])]
        env.goal_pose = tests['goals'][i, 2:].astype(float)
        original = env.space.step

        def substep(dt):
            original(dt)
            poses.append(env.get_obs().copy())

        env.space.step = substep
        try:
            for c in commands:
                env.step(c)
        finally:
            env.space.step = original
            env.close()
        if len(poses) != 1 + 10*len(commands):
            raise ValueError('Unexpected simulation rate')
        states = np.asarray(poses)
        return np.column_stack((states, coverage(blocks(states), blocks(tests['goals'][i]))))

    rows = []
    for seed, i, *_ in CASES:
        folder = base/'pool5'/f'seed{seed}'/'random'/'actor'
        with np.load(folder/'local_both.npz') as f:
            policy = replay(i, f['commands'][:, i])
            witness = replay(i, tests['witness'][i])
            np.testing.assert_allclose(policy[::10,:5], f['states'][:, i], atol=1e-5, rtol=0)
            np.testing.assert_allclose(policy[::10,5], f['coverage'][:, i], atol=1e-5, rtol=0)
            if witness[-1,5] < .999 or policy[-1,5] > .95:
                raise ValueError('Selected failure or reference path changed')
            rows.append(dict(task=i, seed=seed, n=10, goal=tests['goals'][i].tolist(),
                             policy=policy.round(7).tolist(), witness=witness.round(7).tolist()))
    dest.write_text(json.dumps(rows, separators=(',', ':')))


def midpoint(pose):
    return pose[2:4] + 45*np.array([-np.sin(pose[4]), np.cos(pose[4])])


def render_clip(record, case, preview=False):
    from movies import (Art, PANELS, PW, TEAL, ORANGE, SOFT, RULE, GRAY, INK, BG,
                        camera, extent, polygon, trail, pct)
    seed, task, slug, title, pause, before, during, after = case
    n = record['n']
    goal = np.array(record['goal'])
    target = polygon(goal)
    tracks = [np.asarray(record[k]) for k in ('policy','witness')]
    for track in tracks:
        np.testing.assert_allclose(track[0], tracks[0][0])
    pts = [target]+extent(tracks[0])+extent(tracks[1])
    ring = task == 122
    if ring:
        for s in tracks[0]:
            pts.extend([midpoint(s)-DIAMETER, midpoint(s)+DIAMETER])
    cams = [camera(x, pts, height=530, cy=439) for x in PANELS]
    b = Art()
    b.header(title,f'TASK {task}   /   SEED {seed}   /   SOLVE ABOVE 95%')
    for x, name, pal in zip(PANELS,('RL with both rewards','Path that set the goal'),(ORANGE, TEAL)):
        b.field(x,98,PW,697)
        b.box((x+4,100,x+PW-4,182),BG,18)
        b.box((x+3,699,x+PW-3,793),BG,18)
        b.box((x+23,122,x+30,156),pal[0],4)
        b.txt(x+45,140,name,30,INK,'bold')
        b.line([(x+22,180),(x+PW-22,180)],RULE,1.5)
        b.line([(x+22,700),(x+PW-22,700)],RULE,1.5)
        for h, label in [(24,'MOVE'),(188,'ANGLE ERROR'),(402,'OFFSET'),(575,'PEAK')]:
            b.txt(x+h,727,label,16,GRAY,'bold')
    b.dot((60,850),10,'#ff9855')
    b.txt(83,851,'POLICY',18,'#ffb47e','bold')
    b.line([(175,829),(175,873)],'#526772',1.5)
    for j in range(24*n+1):
        if preview and j not in (0,pause*n,24*n):
            continue
        art=Art(b.image)
        for col,(x,(proj,z),track,pal) in enumerate(zip(PANELS,cams,tracks,(ORANGE,TEAL))):
            i = min(j,len(track)-1)
            k = i//n
            cur = track[i]
            s = track[k*n]
            hit = s[5]>.95
            if ring and not col:
                th=np.linspace(0,2*np.pi,100,endpoint=False)
                outside=separation(s)>DIAMETER
                center=proj(midpoint(cur))
                art.dashed(center+z*DIAMETER*np.column_stack([np.cos(th),np.sin(th)]),
                           '#b44224' if outside else '#899eac',2.5,9)
            art.target(proj(target))
            trail(art,track[::n],i/n,proj,proj(cur[:2]))
            art.block(proj(polygon(cur)),pal)
            art.dashed(proj(target),'#443e29',2.6)
            art.puck(proj(cur[:2]),15*z)
            art.txt(x+PW-26,141,pct(s[5]),36,'#007a59' if hit else INK,'bold','r')
            label='SOLVED' if hit else 'OVERLAP'
            art.txt(x+PW-174,141,label,17,'#007a59' if hit else GRAY,'bold','r')
            a = np.rad2deg(angle_error(s[4],goal[4]))
            d = np.linalg.norm(midpoint(goal)-midpoint(s))
            for h,v in [(24,f'{k:02} / {(len(track)-1)//n}'),(188,f'{a:.1f}°'),
                        (402,f'{d:.1f} px'), (575,pct(track[:i+1:n,5].max()))]:
                art.txt(x+h,762,v,26,INK,'semi')
            art.box((x+16,785,x+PW-16,791),'#d3dedb',3)
            if i:
                art.box((x+16,785,x+16+(PW-32)*i/(len(track)-1),791),pal[0],3)
        text=after if j==24*n else during if j>=pause*n else before
        art.txt(203,851,text,26,'#f7faf8','semi')
        copies = 34 if j==0 else 71 if j==24*n else 40 if j==pause*n else 1
        yield art.image,copies


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--out',type=Path,default=Path('runs/failure'))
    parser.add_argument('--capture-only',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--task',type=int,choices=[r[1] for r in CASES])
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.source
    if path.is_dir():
        path=args.out/'replays.json'
        capture(args.source,path)
    if not args.capture_only:
        from movies import encode_video
        rows={(r['seed'], r['task']):r for r in json.loads(path.read_text())}
        for case in CASES:
            if args.task and case[1]!=args.task:
                continue
            frames=render_clip(rows[case[:2]],case,args.preview)
            if args.preview:
                for i,(im,_) in enumerate(frames):
                    im.resize((960,540)).save(args.out/f'view-{case[1]}-{i}.png')
            else:
                encode_video(args.out/f'PushT-{case[2]}.mp4',frames)
