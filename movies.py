"""Render matched PushT trajectories and a five-command planning diagnostic.

After the README's block-only run, install Pillow and ffmpeg with libx264.
Use Avenir Next and Menlo on macOS or install the DejaVu fonts on Linux.

    python movies.py runs/block --out runs/movies

Run on the same device type as training to replay the seeded planner. To
separate collection from rendering, add --capture-only and copy record.json
to the machine with ffmpeg. Run python movies.py path/to/record.json there.

These are selected, held-out examples. The comparison interpolates recorded
poses for playback and reports the last completed step's actual overlap.
The planner diagnostic deliberately executes a single five-command sequence
open loop. In evaluation only the first command is applied before replanning.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1600, 900, 30
S = 1.5
DARK = '#10212b'
INK = '#102834'
BG = '#f4f6f3'
SOFT = '#b9c9cf'
GRAY = '#526872'
RULE = '#d2dbdb'
TEAL = ('#0ca997', '#006b60', '#67d8c2')
ORANGE = ('#f58041', '#ad421b', '#ffb67a')
BASE = np.array([[-60,0],[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]],float)
PANELS = (44, 812)
PW = 744
LENGTH = 24
INTRO = 35
STEP = 8
END = 53


def scaled(a):
    return tuple(round(t*S) for t in a)


@lru_cache(None)
def font(size, weight):
    face = 'Avenir Next' if weight != 'mono' else 'Menlo'
    path = Path('/System/Library/Fonts')/(face+'.ttc')
    if path.exists():
        idx = dict(bold=0, semi=2, normal=5, mono=0)[weight]
        return ImageFont.truetype(str(path), round(size*S), index=idx)
    face = {'bold':'DejaVuSans-Bold', 'semi':'DejaVuSans-Bold',
            'normal':'DejaVuSans', 'mono':'DejaVuSansMono'}[weight]
    return ImageFont.truetype(face+'.ttf', round(size*S*.92))


class Art:
    def __init__(self, image=None):
        self.image = Image.new('RGB', scaled((W,H)), DARK) if image is None else image.copy()
        self.d = ImageDraw.Draw(self.image, 'RGBA')

    def txt(self,x,y,text,size,fill=INK,w='normal',align='l'):
        self.d.text(scaled((x,y)), str(text), font=font(size,w), fill=fill, anchor=align+'m')

    def line(self,ps,fill,width=1):
        self.d.line([scaled(p) for p in ps], fill, width=max(1,round(width*S)),joint='curve')

    def dot(self,p,r,fill):
        x,y=p
        self.d.ellipse(scaled((x-r,y-r,x+r,y+r)),fill=fill)

    def box(self,coords,fill,r=0):
        self.d.rounded_rectangle(scaled(coords),round(S*r),fill=fill)

    def polygon(self,ps,fill):
        self.d.polygon([scaled(p) for p in ps],fill=fill)

    def field(self,x,y,w,h):
        self.box((x,y,x+w,y+h),BG,20)
        for i in np.arange(x+24,x+w-10,24):
            for j in np.arange(y+19,y+h-12,24):
                self.dot((i,j),1.05,'#d6dedb')

    def dashed(self,points,color,width=2.5,period=14):
        for a,b in zip(points,np.roll(points,-1,axis=0)):
            n=max(1,round(np.linalg.norm(b-a)/period))
            for i in range(n):
                self.line([a+(b-a)*(i+.1)/n,a+(b-a)*(i+.68)/n],color,width)

    def header(self,title,detail):
        self.box((44,29,85,41),'#5ae0c7',2)
        self.box((58.5,40,70.5,70),'#5ae0c7',2)
        self.txt(101,51,'PushT',38,'white','bold')
        self.line([(238,30),(238,70)],'#526772',1.5)
        self.txt(266,53,title,32,'#f7faf8','semi')
        self.txt(1554,52,detail,20,SOFT,'mono','r')

    def target(self,ps):
        self.polygon(ps,'#f3df9e')
        self.dashed(ps,'#80662a',2.5)

    def block(self,ps,pal):
        for offset,alpha in [(13,13),(10,18),(8,26)]:
            self.polygon(ps+[2,offset],(12,32,40,alpha))
        for i in range(5,0,-1):
            self.polygon(ps+[0,i],pal[1])
        self.polygon(ps,pal[0])
        self.line(list(ps)+[ps[0]],pal[1],1.6)
        self.line(ps[:2]+[0,1.6],pal[2],2)
        self.line(ps[2:4]+[0,-1.5],(255,255,255,80),1.5)
        mid=ps[:2].mean(0)*.7+ps[4:6].mean(0)*.3
        self.dot(mid,4,(0,0,0,40))
        self.dot(mid,2.3,(255,255,255,175))

    def puck(self,p,r):
        self.dot(p+[0,5],r+2,(4,22,47,42))
        self.dot(p,r+2,'#ffffff')
        self.dot(p,r,'#172f55')
        self.dot(p+[0,-1],r*.83,'#2854ce')
        self.dot(p-[.23*r,.29*r],r*.34,(255,255,255,42))
        self.dot(p,3.3,'white')


def polygon(state):
    a=state[4]
    c,s=np.cos(a),np.sin(a)
    return BASE@np.array([[c,s],[-s,c]])+state[2:4]


def camera(x,pts,width=PW,height=526,cy=440):
    p=np.vstack(pts)
    lo,hi=p.min(0),p.max(0)
    z=min((width-95)/(hi[0]-lo[0]),(height-60)/(hi[1]-lo[1]),2.35)
    center=(lo+hi)/2
    return lambda a:(np.array(a)-center)*z + [x+width/2,cy],z


def extent(states):
    return ([polygon(r) for r in states]+[states[:,:2]-15,states[:,:2]+15])


def motion_frame(states,t):
    k=int(t)
    initial=states[k].copy()
    if k==len(states)-1:
        return initial
    delta=states[k+1]-initial
    delta[4]=(delta[4]+np.pi)%(2*np.pi)-np.pi
    return initial+(t-k)*delta


def pct(v):
    return f'{100*v:.1f}%'


def panel_header(art,x,title,pal,score=None,label='Overlap'):
    art.box((x+25,122,x+33,155),pal[0],4)
    art.txt(x+49,141,title,33,INK,'bold')
    if score is not None:
        art.txt(x+PW-172,143,label,20,GRAY,'semi','r')
        art.txt(x+PW-25,141,score,34,pal[1],'bold','r')
    art.line([(x+24,179),(x+PW-24,179)],RULE,1.3)


def timeline(art,x,steps,idx,color):
    y=751
    x0=x+27
    x1=x+440
    art.line([(x+25,704),(x+PW-25,704)],RULE,1.3)
    art.line([(x0,y+20),(x1,y+20)],'#ccd9d9',1.5)
    for i in range(0,25,4):
        xx=x0+(x1-x0)*i/24
        art.line([(xx,y-21),(xx,y+20)],'#dae1e0')
    points=[(x0+(x1-x0)*i/24,y+20-44*n) for i,n in enumerate(steps[:idx+1,5])]
    if len(points)>1:
        art.line(points,color[1],3)
    art.dot(points[-1],5,color[1])
    best=steps[:idx+1,5].max()
    art.txt(x+PW-182,y+1,'Best',22,GRAY,'semi','r')
    if best>.95:
        art.dot((x+PW-260,y),15,'#087c66')
        art.line([(x+PW-267,y),(x+PW-262,y+5),(x+PW-253,y-6)],'white',3)
    art.txt(x+PW-25,y,pct(best),32,'#076d58' if best>.95 else INK,'bold','r')


def trail(art,states,t,proj,now):
    k=int(t)
    a=list(proj(states[max(0,k-7):k+1,:2]))+[now]
    for j,(p,q) in enumerate(zip(a,a[1:])):
        art.line([p,q],(34,72,166,20+int(110*(j+1)/len(a))),2.8)
        art.dot(p,3.1,(23,59,143,38+int(130*(j+1)/len(a))))


def comparison(sample):
    task=sample['task']
    goal=polygon(sample['goal'])
    tracks=[np.asarray(sample[name]) for name in ['direct','world']]
    pts=[goal]+extent(tracks[0])+extent(tracks[1])
    cameras=[camera(x,pts) for x in PANELS]
    art=Art()
    mix=sample['pct']
    source={0:'All random',100:'All human',50:'50% human, 50% random'}[mix]
    art.header('Controller data  /  '+source,f'BLOCK-ONLY GOAL    /    TRIAL {task}    /    SEED {sample["seed"]}')
    for x in PANELS:
        art.field(x,98,PW,702)
        art.box((x+4,100,x+PW-4,178),BG,18)
        art.box((x+4,705,x+PW-4,798),BG,18)
    art.puck(np.array([62,850]),12)
    art.txt(89,851,'Pusher',23,'#e5edef','semi')
    art.box((221,839,255,861),'#f3df9e',2)
    art.dashed(np.array([[221,839],[255,839],[255,861],[221,861]]),'#80662a',2,10)
    art.txt(270,851,'Target',23,'#e5edef','semi')
    art.txt(411,851,'Success above 95% overlap',22,SOFT)
    base=art.image
    for i in range(LENGTH*STEP+1):
        t=i/STEP
        idx=int(t)
        art=Art(base)
        for x,(proj,z),track,pal,title in zip(PANELS,cameras,tracks,[TEAL,ORANGE],
                                               ['Direct policy','World model + planner']):
            model=motion_frame(track,t)
            panel_header(art,x,title,pal,pct(track[idx,5]))
            art.target(proj(goal))
            art.block(proj(polygon(model)),pal)
            art.dashed(proj(goal),'#443e29',2.5)
            point=proj(model[:2])
            trail(art,track,t,proj,point)
            art.puck(point,15*z)
            timeline(art,x,track,idx,pal)
        for j in range(24):
            a=914+17.2*j
            art.box((a,845,a+12,855),'#8ae5d5' if j<idx else '#41525c',1.4)
        art.txt(1554,851,f'STEP {idx:02d} / 24',22,'#f7fcfc','mono','r')
        yield art.image, 1+(INTRO if i==0 else END-1 if i==LENGTH*STEP else 0)


def encode_video(path, frames):
    """Write the high-resolution artwork over a pipe. Keep the original on failure."""
    tmp=path.with_suffix('.tmp.mp4')
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo',
         '-pixel_format','rgb24','-video_size','%dx%d'%scaled((W,H)),
         '-framerate',str(FPS),'-i','pipe:0','-vf',
         f'scale={W}:{H}:flags=lanczos:out_color_matrix=bt709,format=yuv420p',
         '-color_primaries','bt709','-colorspace','bt709','-color_trc','bt709',
         '-c:v','libx264','-threads','6','-preset','veryfast','-crf','16',
         '-movflags','+faststart','-an',str(tmp)]
    count=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for im,n in frames:
                data=im.tobytes()
                for _ in range(n):
                    proc.stdin.write(data)
                count+=n
    if proc.returncode or not count:
        raise RuntimeError('Could not encode '+str(path))
    tmp.replace(path)
    print(f'{path}   {count} frames   {count/FPS:.1f}s',flush=True)


def trials(record):
    for sample in sorted(record['samples'],key=lambda v:-v['pct']):
        yield from comparison(sample)


def path_until(points,t):
    k=int(t)
    out=list(points[:k+1])
    if k+1<len(points):
        out.append(points[k]+(t-k)*(points[k+1]-points[k]))
    return out


def search_scene(sample,plan):
    initial=np.array(sample['world'][0])
    goal=polygon(sample['goal'])
    rounds=plan['rounds']
    paths=[np.asarray(r['paths']) for r in rounds]
    pts=[goal,polygon(initial),initial[:2]-15,initial[:2]+15]
    proj,z=camera(44,pts+[p.reshape(-1,2) for p in paths],840,630,480)
    start=proj(initial[:2])
    base=Art()
    base.header('Inside the planner',f'ALL RANDOM    /    TRIAL {sample["task"]}    /    FIRST DECISION')
    base.field(44,98,840,702)
    base.box((49,100,879,180),BG,17)
    base.line([(68,179),(860,179)],RULE,1.3)
    base.txt(69,141,'Predicted pusher paths',32,INK,'bold')
    base.target(proj(goal))
    base.polygon(proj(polygon(initial)),'#c8d6d6')
    base.line(proj(np.vstack([polygon(initial),polygon(initial)[0]])),'#779095',2)
    base.dashed(proj(goal),'#80662a',2)
    info=[('64 candidate paths','Each path shows where five commands',
           'might take the blue pusher.','#a4bbff'),
          ('8 finalists','The planner ranks paths by how close',
           'the predicted T gets to the target.','#ffb77d'),
          ('1 leading path','The best path in the final round',
           'supplies the next command.','#67e5c6')]
    for j,(title,l1,l2,c) in enumerate(info):
        y=192+j*211
        base.line([(942,y),(982,y)],c,5)
        base.dot((982,y),6,c)
        base.txt(1005,y,title,38,'#fafcfc','bold')
        base.txt(942,y+58,l1,27,'#c9d8de')
        base.txt(942,y+94,l2,27,'#c9d8de')
        if j!=2:
            base.line([(942,y+153),(1556,y+153)],'#344b56',1.6)
    notes=['The planner starts with a broad range of possible moves.',
           'It samples new commands around the top eight sequences.',
           'Now we can test the winning sequence in the simulator.']
    for j,(r,p) in enumerate(zip(rounds,paths)):
        top=r['top']
        lines=np.concatenate((np.tile(start,(len(p),1,1)),proj(p)),axis=1)
        for i in range(49):
            art=Art(base.image)
            art.txt(857,143,f'ROUND {j+1} / 3',21,GRAY,'mono','r')
            art.txt(45,852,notes[j],27,'white','semi')
            for a in range(3):
                x=1416+49*a
                art.box((x,847,x+39,854),'#67e5c6' if a<=j else '#485e68',3)
            t=min(5,i/5)
            fade=min(1,max(0,(i-25)/10))
            for path in lines:
                seg=path_until(path,t)
                art.line(seg,(41,84,186,round(108-53*fade)),2.6)
                art.dot(seg[-1],3.8,(41,84,186,round(156-69*fade)))
            if fade:
                for path in lines[top]:
                    art.line(path,(225,92,27,round(170*fade)),4)
                    art.dot(path[-1],5.5,(213,74,11,round(235*fade)))
            if i>=35:
                best=path_until(lines[top[0]],min(5,(i-35)*5/13))
                art.line(best,'white',10)
                art.line(best,'#007864',6)
                for q in best[1:]:
                    art.dot(q,6.5,'white')
                    art.dot(q,4.5,'#007864')
            art.puck(start,15*z)
            yield art.image,1+(8 if i==0 else (31 if j==2 else 22) if i==48 else 0)


def mask(art,cells,center,z):
    # A 24 x 24 decoder cell grid spans 192 simulator pixels.
    for y,x in np.argwhere(cells>0):
        u,v=center+(np.array([x,y])-12)*8*z
        art.box((u,v,u+8*z,v+8*z),(241,116,53,int(cells[y,x])))


def forecast_scene(sample,plan):
    import torch
    from models import render,pixels
    goal=polygon(sample['goal'])
    frames=np.asarray(plan['frames'])
    actual=np.vstack([sample['world'][0],frames[:,4:10]])
    centers,_=pixels(render(torch.tensor(actual[:,:5],dtype=torch.float32)))
    block=centers.numpy()[:,2:]*64+256
    pred=np.vstack([np.r_[actual[0,:2],block[0]],frames[:,:4]])
    masks=np.asarray(plan['masks'])
    pts=extent(actual)+[goal,pred[:,:2]-15,pred[:,:2]+15,pred[:,2:]-88,pred[:,2:]+88]
    cameras=[camera(x,pts,height=512,cy=435) for x in PANELS]
    base=Art()
    base.header('Testing the winning plan',f'TRIAL {sample["task"]}    /    FIVE MOVES WITHOUT REPLANNING')
    for x,title,pal in zip(PANELS,['World model forecast','Simulator replay'],[ORANGE,TEAL]):
        base.field(x,98,PW,598)
        base.box((x+4,100,x+PW-4,178),BG,18)
        panel_header(base,x,title,pal)
    base.txt(44,751,'Center error',28,'white','bold')
    base.txt(44,792,'In simulator pixels',21,SOFT)
    base.line([(44,822),(1556,822)],'#3c525c',1.4)
    base.txt(44,860,'In the experiment, the planner observes the result after every move and plans again.',25,'#ecf3f6','semi')
    for idx in range(6):
        art=Art(base.image)
        for j,(x,(proj,z)) in enumerate(zip(PANELS,cameras)):
            art.txt(x+PW-27,143,'START' if idx==0 else f'MOVE {idx} / 5',21,GRAY,'mono','r')
            art.target(proj(goal))
            if j==0 and idx:
                mask(art,masks[idx-1],proj(pred[idx,2:]),z)
            else:
                art.block(proj(polygon(actual[idx])),TEAL if j else ORANGE)
            art.dashed(proj(goal),'#534525',2)
            track=actual if j else pred
            point=proj(track[idx,:2])
            trail(art,track,idx,proj,point)
            art.puck(point,15*z)
        err_p=np.linalg.norm(pred[idx,:2]-actual[idx,:2])
        err_t=np.linalg.norm(pred[idx,2:]-block[idx])
        for x,label,err,color in [(379,'Pusher',err_p,'#88a9ff'),(1016,'T block',err_t,'#ffb77d')]:
            art.txt(x,749,label,26,'white','semi')
            art.txt(x+536,749,f'{err:.1f} px',26,color,'mono','r')
            art.box((x,781,x+536,795),'#394e5b',7)
            if err>0:
                art.box((x,781,x+min(100,err)*5.36,795),color,3)
        yield art.image,46 if not idx else 104 if idx==5 else 37


def planning(record):
    sample=next(s for s in record['samples'] if s['task']==51 and s['pct']==0)
    yield from search_scene(sample,record['plan'])
    yield from forecast_scene(sample,record['plan'])


def first_decision(folder, cfg, trace, idx, seed):
    """Replay CEM on the original batch to preserve its random-number stream."""
    import torch
    from models import Video, World, HISTORY, UNIT, cem, distance, render, pixels
    from prepare import reset_at, simulator, SCALE
    from train import hide_pusher

    device = torch.device(cfg['device'])
    torch.set_num_threads(cfg['threads'])
    video = Video().to(device).eval()
    world = World(cfg['width']).to(device).eval()
    video.load_state_dict(torch.load(folder/'video.pt', map_location=device, weights_only=True))
    weights = torch.load(folder/'expert000'/'heads.pt', map_location=device, weights_only=True)
    world.load_state_dict(weights['world'])

    def embed(poses):
        poses = torch.as_tensor(poses, device=device, dtype=torch.float32)
        return video.encode(*pixels(render(poses)))

    commands, latents, rounds = [], [], []

    def observe(module, args, result):
        commands.append(args[1][idx].clone())
        latents.append(result.clone())

    start = trace['states'][0]
    with torch.inference_mode():
        hist = embed(start)[:, None].expand(-1, HISTORY, -1)
        goal = hide_pusher(embed(trace['goals']))
        rng = torch.Generator(device=device).manual_seed(seed+881)
        with world.register_forward_hook(observe):
            first = cem(world, hist, goal, 64, 5, 3, rng, pusher_weight=0.)
        replayed = np.clip(start[:, :2]+SCALE*first.cpu().numpy(), 0, 512)
        np.testing.assert_allclose(replayed, trace['commands'][0], atol=1e-4, rtol=0)
        for t in range(0, 15, 5):
            cost = distance(latents[t+4], goal[:, None], pusher_weight=0.)
            top = cost.topk(8, largest=False, dim=1).indices[idx].tolist()
            paths = torch.stack([v[idx] for v in latents[t:t+5]], 1)
            rounds.append(dict(paths=(paths[:, :, :2]*UNIT+256).tolist(), top=top))
        winner = rounds[-1]['top'][0]
        actions = torch.stack(commands[-5:])[:, winner].cpu().numpy()
        np.testing.assert_allclose(actions[0], first[idx].cpu().numpy())
        best = paths[winner]
        masks = video.decoder(best[:, 4:]).sigmoid().view(5, 24, 24)
        predicted = (best[:, :4]*UNIT+256).cpu().numpy()

    # Evaluate just this sequence without allowing any replanning.
    actual = []
    env = simulator()
    try:
        state = reset_at(env, start[idx])
        env.goal_pose = trace['goals'][idx, 2:].astype(float)
        for action in actions:
            state, _, _, _, info = env.step(np.clip(state[:2]+SCALE*action, 0, 512))
            actual.append([*state, info['coverage']])
    finally:
        env.close()
    np.testing.assert_allclose(actual[0][:5], trace['states'][1, idx], atol=.005, rtol=0)
    frames = np.column_stack([predicted, np.asarray(actual), actions])
    return dict(frames=frames.tolist(), rounds=rounds, masks=(masks*255).round().int().tolist())


def capture(run, seed):
    cfg = json.loads((run/'config.json').read_text())
    if (not cfg['block_only'] or cfg['budget'] != LENGTH or cfg['horizon'] != 5
            or cfg['iters'] != 3 or 64 not in cfg['samples']):
        raise ValueError('Use the block-only pilot with its default planning settings')
    folder = run / f'seed{seed}'
    samples = []
    for mix, task in [(100, 101), (50, 193), (0, 51)]:
        root = folder / f'expert{mix:03}'
        with np.load(root/'direct.npz') as direct, np.load(root/'cem64.npz') as world:
            np.testing.assert_array_equal(direct['test_ids'], world['test_ids'])
            np.testing.assert_array_equal(direct['goals'], world['goals'])
            np.testing.assert_allclose(direct['states'][0], world['states'][0])
            idx = world['test_ids'].tolist().index(task)
            sample = dict(task=task, seed=seed, pct=mix, goal=world['goals'][idx].tolist())
            for method, data in [('direct', direct), ('world', world)]:
                sample[method] = np.column_stack(
                    [data['states'][:, idx], data['coverage'][:, idx]]).tolist()
            samples.append(sample)
            if mix == 0:
                plan = first_decision(folder, cfg, world, idx, seed)
    return dict(samples=samples, plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path, help='Block-only run directory or captured record.json')
    parser.add_argument('--seed', type=int, default=17, help='Training seed to load from a run directory')
    parser.add_argument('--out', type=Path, default=Path('runs/movies'))
    parser.add_argument('--capture-only', action='store_true', help='Save the compact replay without rendering')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source.is_dir():
        record = capture(args.source, args.seed)
        (args.out/'record.json').write_text(json.dumps(record, allow_nan=False))
    else:
        if args.capture_only:
            parser.error('--capture-only needs a run directory')
        record = json.loads(args.source.read_text())
    if not args.capture_only:
        encode_video(args.out/'PushT-trials.mp4', trials(record))
        encode_video(args.out/'PushT-planning.mp4', planning(record))


if __name__ == '__main__':
    main()
