"""Write an offline side-by-side replay of the executed PushT trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PushT · Direct policy vs. world model</title>
<style>
*{box-sizing:border-box}body{max-width:1024px;margin:auto;padding:4vw;font:16px system-ui;color:#19282c;background:#f3f3ef}
h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.04em;margin:.3em 0}small{color:#4e6266}
section,header,footer,nav{display:flex;align-items:center;gap:16px;flex-wrap:wrap}nav{margin:22px 0}
label{display:grid;gap:4px;font-size:13px}select,button{font:inherit;padding:9px;border:1px solid #bac9cd;border-radius:6px;background:white;color:inherit}
button{cursor:pointer;background:#143e45;color:white;min-width:80px}article{flex:1 1 280px;background:#fff;border-radius:12px;padding:2%}
header{justify-content:space-between;font-weight:650}canvas{width:100%;border:1px solid #ccd9db;margin:12px 0;background:#fbfbf9}
footer{margin:18px 0}input{flex:1;accent-color:#116356}output{font-variant-numeric:tabular-nums}p{line-height:1.5}
</style>
<small>PUSH T &nbsp; / &nbsp; HELD-OUT SIMULATOR REPLAYS</small><h1>Direct policy vs. world model</h1>
<p id="goal"></p>
<nav><label>Human demonstrations<select id="mix"></select></label>
<label>Test episode<select id="task"></select></label><label>Training seed<select id="seed"></select></label></nav>
<section><article><header>Direct policy<output id="dp"></output></header><canvas width="512" height="512"></canvas>
<small id="dstat"></small></article>
<article><header>World model + CEM<output id="wm"></output></header><canvas width="512" height="512"></canvas>
<small id="wstat"></small></article></section>
<footer><button id="play">Play</button><input id="time" type="range" min="0" value="0" aria-label="Simulator step"><output id="step"></output></footer>
<small>Dashed outlines show the target. The blue dot is the pusher. Percentages measure T-shaped block overlap.
Both panels show the simulator after execution. Success requires over 95% overlap at any step.</small>
<script>
const D=DATA_HERE, el=id=>document.getElementById(id), slider=el('time');
const pct=x=>(100*x).toFixed(1)+'%';
for(const [id,values] of Object.entries({mix:[0,25,50,75,100],task:D.tasks,seed:D.seeds})){
  for(const x of values)el(id).add(new Option(x+(id==='mix'?'%':''),x));
  el(id).onchange=()=>{stop();slider.value=0;draw()};
}
el('goal').textContent=D.block?'Goal shows the block alone.':'Goal shows both the block and the pusher.';
slider.max=D.steps;
function shape(ctx,s,target,color){
  let [x,y,a,b,r]=s;
  ctx.save();ctx.translate(a,b);ctx.rotate(r);
  ctx.beginPath();ctx.moveTo(-60,0);
  for(const [u,v] of [[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]])ctx.lineTo(u,v);
  ctx.closePath();
  if(target){ctx.strokeStyle='#233639';ctx.lineWidth=2;ctx.setLineDash([5,4]);ctx.stroke()}
  else{ctx.fillStyle=color;ctx.fill()}
  ctx.restore();
  if(!target||!D.block){
    ctx.save();ctx.beginPath();ctx.arc(x,y,15,0,2*Math.PI);
    if(target){ctx.strokeStyle='#29538a';ctx.setLineDash([5,4]);ctx.lineWidth=2;ctx.stroke()}
    else{ctx.fillStyle='#3564af';ctx.fill()}
    ctx.restore();
  }
}
function draw(){
  let k=+slider.value, i=el('task').selectedIndex;
  let pair=D.runs[el('seed').value+'-'+el('mix').value];
  document.querySelectorAll('canvas').forEach((canvas,j)=>{
    let ctx=canvas.getContext('2d'), [states,score]=pair[j][i];
    ctx.clearRect(0,0,512,512);
    ctx.strokeStyle='#b7c9dd';ctx.lineWidth=3;ctx.beginPath();
    for(const [x,y] of states.slice(0,k+1))ctx.lineTo(x,y);
    ctx.stroke();
    shape(ctx,states[k],false,j?'#cd7441':'#188879');
    shape(ctx,D.goals[i],true);
    el(j?'wm':'dp').textContent=pct(score[k]);
    el(j?'wstat':'dstat').textContent='Best so far '+pct(Math.max(...score.slice(0,k+1)))+' · Final '+pct(score[D.steps]);
  });
  el('step').textContent='Step '+k+' / '+D.steps;
}
let timer;
function stop(){clearInterval(timer);timer=null;el('play').textContent='Play'}
slider.oninput=()=>{stop();draw()};
el('play').onclick=()=>{
  if(timer){stop();return}
  if(+slider.value===D.steps)slider.value=0;
  draw();el('play').textContent='Pause';
  timer=setInterval(()=>{slider.stepUp();draw();if(+slider.value===D.steps)stop()},160);
};draw();
</script></html>"""


def export(folder, samples=64):
    config = json.loads((folder/"config.json").read_text())
    data = dict(tasks=config["test_ids"], steps=config["budget"], seeds=config["seeds"],
                block=config.get("block_only", False), runs={})
    for seed in config["seeds"]:
        for pct in range(0, 101, 25):
            pair = []
            for name in ("direct", f"cem{samples}"):
                path = folder/f"seed{seed}"/f"expert{pct:03}"/f"{name}.npz"
                with np.load(path, allow_pickle=False) as f:
                    if f["test_ids"].tolist() != data["tasks"]:
                        raise ValueError("Inconsistent task order")
                    data["goals"] = f["goals"].astype(float).round(5).tolist()
                    states = f["states"].transpose(1, 0, 2).round(5).tolist()
                    scores = f["coverage"].T.round(6).tolist()
                    pair.append(list(zip(states, scores)))
            data["runs"][f"{seed}-{pct}"] = pair
    page = PAGE.replace("DATA_HERE", json.dumps(data, separators=(",", ":"), allow_nan=False))
    path = folder/"replays.html"
    path.write_text(page, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--samples", type=int, default=64)
    args = p.parse_args()
    export(args.folder, args.samples)
