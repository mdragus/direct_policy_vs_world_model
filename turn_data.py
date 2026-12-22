"""Search for in-place turns on training poses and replay with diverse approaches."""
import argparse
from pathlib import Path
import numpy as np

from autonomous import blocks, coverage
from prepare import SCALE, reset_at, simulator
from rotation import ANGLES, CENTER, MOVES, STARTS, SUB, angle_error, center
from rotation_reference import STD, WAYPOINTS, controls, replay, response

# No test angles, offsets or saved solutions. Positive angles in screen coordinates
# are clockwise. Mirror the desired waypoints and run physics for both directions.
DEGREES = (7, 12, 19, 25, 33, 39, 49, 56, 67)
PIVOT = np.array([232., 249.])


def poses(dx, gap, degrees):
    theta = np.deg2rad(degrees)
    start = np.r_[PIVOT + [dx,-60.-gap], PIVOT - [0.,45.], 0.]
    goal = np.r_[64.,64.,PIVOT + 45*np.array([np.sin(theta),-np.cos(theta)]),theta]
    return start,goal


def commands(start, paths, matrix):
    # Aim for the same point on the right (or left) after a variable approach.
    paths = paths.copy()
    delta = start[:2]-PIVOT
    paths[:,0] = delta + np.clip(paths[:,2]-delta, -28., 28.)*[1.,.4]
    paths[:,0,1] = np.minimum(paths[:,0,1],-72.)
    paths[:,1] = .5*(paths[:,0]+paths[:,2])
    paths[:,1,1] = np.minimum(paths[:,1,1],-76.)
    return controls(start,paths+PIVOT-CENTER,matrix)


def search(env, matrix, degrees, rng):
    start, goal = poses(3.,35.,degrees)
    mean, std = WAYPOINTS[10:].copy(),STD.astype(float)
    best, path = float('inf'), None
    for j in range(22):
        points = np.tile(WAYPOINTS,(48,1,1))
        points[:,10:] = rng.normal(mean,std,(48,len(std),2))
        points[0,10:] = mean
        batch = commands(start,points,matrix)
        ends = np.stack([replay(env,start,c,goal) for c in batch])
        score = np.linalg.norm(center(ends)-PIVOT,axis=1)**2 + (52*angle_error(ends[:,4],goal[4]))**2
        elite = np.argsort(score)[:7]
        if score[elite[0]] < best:
            best, path = score[elite[0]], points[elite[0]].copy()
        if best < .48:
            break
        mean = points[elite,10:].mean(0)
        std = np.maximum(.18,points[elite,10:].std(0)*.95)
    return path,(j+1)*len(points),best


def check_split(starts, goals):
    dxgap = np.stack([starts[:,0]-PIVOT[0],PIVOT[1]-60-starts[:,1]],1)
    if np.any(np.linalg.norm(dxgap[:,None]-np.asarray(STARTS),axis=-1) < 1.):
        raise ValueError('Probe start too close')
    if np.min(np.abs(np.rad2deg(goals[:,4,None])-np.asarray(ANGLES))) < .5:
        raise ValueError('Probe angle too close')
    np.testing.assert_allclose(center(starts),center(goals),atol=.002)


def generate(base, per_side=40):
    dest = base/'rot_train'
    dest.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(31853)
    env = simulator()
    states,actions,goals,overlap,paths,counts = [],[],[],[],[],[]
    try:
        reset_at(env,poses(3,35,DEGREES[0])[0])
        matrix = response(env)
        for deg in DEGREES:
            path, n, error = search(env,matrix,deg,rng)
            paths.append(path)
            counts.append(n)
            retained = []
            for sign in [1,-1]:
                before = len(states)
                for _ in range(per_side):
                    while True:
                        offset = rng.uniform([-44.,3.],[44.,70.])
                        if np.min(np.linalg.norm(offset-STARTS,axis=1)) > 1.1:
                            break
                    start, goal = poses(*offset,sign*deg)
                    route = path.copy()
                    route[2:10] += rng.normal(0,1.6,(8,2))
                    route[:,0] *= sign
                    cmd = commands(start,route[None],matrix)[0]
                    s = replay(env,start,cmd,goal,True)[::SUB]
                    a = (cmd-s[:-1,:2])/SCALE
                    if np.max(np.abs(a))>2.0001 or cmd.min()<0 or cmd.max()>512:
                        raise ValueError('Unreachable command')
                    final = coverage(blocks(s[-1]),blocks(goal))
                    if final>.95:
                        states.append(s)
                        actions.append(a)
                        goals.append(goal)
                        overlap.append(final)
                retained.append(len(states)-before)
            print('degrees',deg,'search',n,'error',round(error,2),'kept +/-',*retained,flush=True)
    finally:
        env.close()
    if not states:
        raise RuntimeError('Search failed')
    check_split(np.array(states)[:,0],np.asarray(goals))
    steps = MOVES*(sum(counts)+2*per_side*len(DEGREES))
    np.savez_compressed(dest/'turns.npz',states=states,actions=actions,goals=goals,
                        overlap=overlap,paths=paths,counts=counts,steps=steps,per_side=per_side)
    print('retained',len(states),'mean final',np.mean(overlap),'additional moves',steps,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('--per-side',type=int,default=40)
    args=parser.parse_args()
    generate(args.base,args.per_side)
