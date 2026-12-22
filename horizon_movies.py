"""Render the only two rotation solves of the 120-action horizon comparison."""
import argparse
from pathlib import Path

import numpy as np

from autonomous import blocks,coverage
from rotation import suite,SUB
from rotation_movies import NAMES,render,encode_video

SCENES=[
    (7,29,'A 60° turn on move 116',116,[78.7,96.6],
     {0:'Two planners, one target. Each blue trail shows up to 20 recent moves.',
      24:'At the old limit of 24 moves, both planners have reached about 38% overlap.',
      65:'Watch the angle error and center drift. Turning the T can also move it off target.',
      95:'The longer planner is within 6° of the target. It still needs to adjust the center.',
      116:'Move 116. The longer planner crosses 95% overlap and stays there.'},
     'The 15-move planner finishes at 96.6% overlap. This was its only solve in 285 rotation trials.'),
    (17,18,'A half turn on move 96',96,[95.8,42.9],
     {0:'Now the target is upside down. The gold outline shows where the T should end up.',
      24:'At move 24 neither planner has pushed the T. Watch the left side.',
      44:'Overlap drops as the T turns. The shorter planner keeps working around the block.',
      78:'On the right, the blue dot has yet to move the T.',
      96:'Move 96. The shorter planner completes the half turn.'},
     'The 5-move planner finishes at 95.8% overlap. Each planner solved one of 285 rotation trials.')
]


def frames(folder,preview=False):
    tasks,starts,goals=suite()
    NAMES.update(h5='5-move horizon',h15='15-move horizon')
    for seed,i,title,pause,expected,captions,final in SCENES:
        data=dict(**tasks[i],goal=goals[i],seed=seed,tracks=[])
        for h in (5,15):
            path=folder/f'seed{seed}'/f'h{h}'/'rotation.npz'
            if path.exists():
                with np.load(path) as f:
                    trace=f['states'][:,i].astype(np.float32).astype(float)
            else:
                trace=np.load(folder/f's{seed}-h{h}.npy')
            np.testing.assert_allclose(trace[0],starts[i],atol=.005)
            curve=coverage(blocks(trace),blocks(goals[i]))
            hits=np.flatnonzero(curve[::SUB]>.95)
            if expected[h==15]>95:
                assert hits[0]==pause
            else:
                assert not len(hits)
            data['tracks'].append(dict(model=f'h{h}',states=trace,overlap=curve))
        case=(seed,i,'long','h5','h15',title,pause,captions[0],captions[pause],final)
        yield from render(data,case,preview,expected,moves=120,captions=captions)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=Path('PushT-horizons.mp4'))
    args=p.parse_args()
    encode_video(args.out,frames(args.folder))
