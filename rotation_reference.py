"""Search for a feasible under-the-stem path. This is a privileged simulator reference only."""
import argparse
from pathlib import Path
import numpy as np

from autonomous import blocks, coverage
from prepare import simulator, reset_at
from rotation import CENTER, MOVES, SUB, angle_error, center, classify, suite

# In screen coordinates relative to the T pivot, one desired puck location per move.
# Travel around the right end and under the tip, push the lower face of the bar,
# then reach the top face to correct translation.
WAYPOINTS = np.array([
    [27,-84], [63,-78], [94,-60], [100,-26], [100,10], [98,46],
    [89,82], [55,104], [20,107], [-15,105], [-46,83], [-48,48],
    [-48,14], [-48,-8], [-79,-3], [-95,-34], [-95,-69], [-75,-100],
    [-39,-115], [-3,-110], [30,-90], [44,-64], [43,-51], [43,-51]], dtype=float)
STD = np.array([[2,4],[4,6],[5,8],[6,10],[6,9],[4,6],[4,6],[4,6],[6,6],[9,7],[11,9],
                [11,9],[12,10],[12,8]])


def response(e):
    # The kinematic puck is unaffected by contacts. Compute the exact 10-tick response.
    out = []
    for target, speed in [(1.,0.),(0.,1.)]:
        x=0.
        for _ in range(SUB):
            speed += e.dt*(e.k_p*(target-x)-e.k_v*speed)
            x += e.dt*speed
        out.append([x,speed])
    return np.array(out).T


def controls(start, points, matrix):
    pos = np.tile(start[:2], (len(points),1))
    velocity = np.zeros_like(pos)
    targets = []
    for desired in points.transpose(1,0,2)+CENTER:
        delta = np.clip((desired-pos-matrix[0,1]*velocity)/matrix[0,0], -95.99,95.99)
        targets.append(pos+delta)
        pos = pos + matrix[0,0]*delta + matrix[0,1]*velocity
        velocity = matrix[1,0]*delta + matrix[1,1]*velocity
    return np.stack(targets,1)


def replay(env,start,commands,goal,full=False):
    initial=reset_at(env,start)
    env.goal_pose=goal[2:].copy()
    original=env.space.step
    states=[initial]
    if full:
        def tick(dt):
            original(dt)
            states.append(env.get_obs().copy())
        env.space.step=tick
    try:
        for c in commands:
            if full:
                env.step(c)
            else:
                for _ in range(SUB):
                    e=env.agent
                    a=env.k_p*(c-e.position)-env.k_v*np.array(e.velocity)
                    e.velocity += a*env.dt
                    original(env.dt)
        return np.stack(states) if full else env.get_obs().copy()
    finally:
        env.space.step=original


def search(base, task):
    tasks, starts, goals = suite()
    start, goal = starts[task], goals[task]
    env=simulator()
    reset_at(env,start)
    matrix=response(env)
    rng=np.random.default_rng(146)
    mean, std=WAYPOINTS[10:].copy(),STD.astype(float)
    best, solution=1e9,None
    try:
        for j in range(32):
            points=np.tile(WAYPOINTS,(72,1,1))
            points[:,10:]=rng.normal(mean,std,(72,len(std),2))
            points[0,10:]=mean
            commands=controls(start,points,matrix)
            poses=np.stack([replay(env,start,c,goal) for c in commands])
            score=np.linalg.norm(center(poses)-CENTER,axis=1)**2+(52*angle_error(poses[:,4],goal[4]))**2
            elite=np.argsort(score)[:10]
            if score[elite[0]] < best:
                best=score[elite[0]]
                solution=commands[elite[0]]
                print('round',j,'error',round(best,3),'coverage',
                      round(coverage(blocks(poses[elite[0]]),blocks(goal)),4),flush=True)
            if best<.6:
                break
            mean=points[elite,10:].mean(0)
            std=np.maximum(.22,points[elite,10:].std(0)*.95)
        trace=replay(env,start,solution,goal,True)
        assert len(trace)==MOVES*SUB+1
        assert np.max(np.abs(trace[:-1:SUB,:2]-solution))<=96.001
        assert np.all((solution>=0)&(solution<=512))
        stats=classify(trace)
        final=coverage(blocks(trace[-1]),blocks(goal))
        print(tasks[task],stats,final,'search rollouts',(j+1)*len(points),flush=True)
        if final<=.95 or not stats['under']:
            raise ValueError('No valid reference found')
        np.savez(base/'rotation'/f'reference{task}.npz',trace=trace,commands=solution,
                 task=task,search_rollouts=(j+1)*len(points))
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('--task',type=int,default=25)
    args=p.parse_args()
    search(args.base,args.task)
