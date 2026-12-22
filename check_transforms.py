"""Separate the representability of a rigid pose update from learning a dynamics function."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from autonomous import VERTICES
from contact_layer import ContactStep, rotate
from fit_contact import pose_error
from prepare import SCALE
from zero_demo import digest


def rigid_delta(current,target):
    """Exact oracle labels from two poses. This function is never used at inference."""
    offset=current.new_tensor([0.,45.])
    t=current[...,4]
    pivot=current[...,2:4]+rotate(offset,t)
    next_pivot=target[...,2:4]+rotate(offset,target[...,4])
    da=target[...,4]-t
    return torch.cat([rotate(next_pivot-pivot,-t),torch.atan2(da.sin(),da.cos())[...,None]],-1)


def apply_delta(current,delta):
    """Map local translation (pixels) and rotation (radians) back to world coordinates."""
    offset=current.new_tensor([0.,45.])
    angle=current[...,4]
    pivot=current[...,2:4]+rotate(offset,angle)
    next_angle=angle+delta[...,2]
    next_pivot=pivot+rotate(delta[...,:2],angle)
    return torch.cat([current[...,:2],next_pivot-rotate(offset,next_angle),next_angle[...,None]],-1)


def at_wall(poses):
    # PushT walls have centerlines at 5 and 506, each with radius 2.
    corners=poses[:,None,2:4]+rotate(poses.new_tensor(VERTICES),poses[:,None,4])
    return ((corners<=7)|(corners>=504)).any(2).any(1)


def max_depth(layer,x,v,a):
    # Test whether a near-contact gate can activate, holding the initial T fixed
    # until contact. Only current state, velocity and the candidate action enter.
    b=x[:,:2]
    pivot=x[:,2:4]+rotate(layer.offset,x[:,4])
    command=(b+SCALE*a.clamp(-2,2)).clamp(0,512)
    depth=[]
    for j in range(11):
        d,_,_=layer.geometry(rotate(b-pivot,-x[:,4]))
        depth.append(15.-d)
        if j<10:
            v=.8*v+command-b
            b=b+.01*v
    depths=torch.stack(depth)
    return depths[1:].amax(0),depths.amax(0)


@torch.no_grad()
def audit(base):
    src=base/'pool5'/'random.npz'
    with np.load(src) as f,np.load(base/'coordinates'/'velocities.npz') as vel:
        assert digest(src)==vel['source'].item()
        s=torch.from_numpy(f['states']).double()
        a=torch.from_numpy(f['actions']).double().flatten(0,1)
        v=torch.from_numpy(vel['velocity'][:,:-1,:2]).double().flatten(0,1)
    x,y=s[:,:-1].flatten(0,1),s[:,1:].flatten(0,1)
    oracle=rigid_delta(x,y)
    reconstructed=apply_delta(x,oracle)
    dp,dr=pose_error(reconstructed,y)
    assert dp.max()<1e-9 and dr.max()<1e-9
    shift,spin=pose_error(x,y)
    moving=shift+52*spin>.25
    depth,including_start=max_depth(ContactStep().double(),x,v,a)
    wall=at_wall(x)
    supported=(including_start>0)|wall
    metrics=dict(transitions=len(x),moving=int(moving.sum()),max_pivot_error_px=float(dp.max()),
                 max_angle_error_rad=float(dr.max()),missed_by_depth=int((moving&(depth<=0)).sum()),
                 starting_contact_only=int((moving&(depth<=0)&(including_start>0)).sum()),
                 missed_including_start=int((moving&(including_start<=0)).sum()),
                 missed_including_start_and_wall=int((moving&~supported).sum()),
                 quiet_with_possible_contact=int((~moving&supported).sum()),
                 missed_with_two_px_margin=int((moving&(depth<=-2)).sum()),
                 max_gap_on_motion=float(-depth[moving].min()),
                 still_with_positive_depth=int((~moving&(depth>0)).sum()))
    print(json.dumps(metrics,indent=2))
    out=base/'contact_layer'
    out.mkdir(exist_ok=True)
    (out/'support.json').write_text(json.dumps(metrics,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    torch.set_num_threads(1)
    audit(p.parse_args().base)
