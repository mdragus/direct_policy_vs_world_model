"""Side-by-side excerpts from the same seed on two held-out rotations."""
import argparse
from pathlib import Path
import numpy as np

from autonomous import blocks, coverage
from rotation import suite
from rotation_movies import NAMES, render, encode_video

SCENES = [
    (78,'Two pushes for a 10° turn',15,[81.,98.],
     'Both dots go around the T. Only the policy on the right trained on turns in place.',
     'The first push turns the T about 5° and shifts its center. Watch the dot go back over the top.',
     'The second push brings the center back. This was the only final solve in 285 trials at this mix.'),
    (62,'A turn that overshoots',22,[72.4,87.9],
     'The target now calls for a 15° turn in the opposite direction.',
     'At move 22 the policy reaches 96.0% overlap. Two moves remain.',
     'The next push undoes the solve. Final overlap falls to 87.9%.')
]


def frames(folder, preview=False):
    tasks,starts,goals = suite()
    NAMES.update(mix0='Original policy',mix16='12.5% rotation data')
    for j,(i,title,pause,expected,*captions) in enumerate(SCENES):
        record=dict(**tasks[i],goal=goals[i],seed=7,tracks=[])
        for tag in ('mix0','mix16'):
            path=folder/'seed7'/f'{tag}_exact_rotation.npz'
            if path.exists():
                with np.load(path) as f:
                    track=f['states'][:,i]
            else:
                track=np.load(folder/'seed7'/f'{tag}.npy')[:,j]
            np.testing.assert_allclose(track[0],starts[i],atol=.005)
            curve=coverage(blocks(track),blocks(goals[i]))
            record['tracks'].append(dict(model=tag,states=track,overlap=curve))
        case=(7,i,'Turn','mix0','mix16',title,pause,*captions)
        yield from render(record,case,preview,expected)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=Path('PushT-turns.mp4'))
    args=p.parse_args()
    encode_video(args.out,frames(args.folder))
