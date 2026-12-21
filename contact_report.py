"""Build a standalone, offline comparison from export_contact.py outputs."""
import csv
import json
from pathlib import Path
import argparse

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PushT | How to keep the T on target</title>
<style>
:root{font:16px/1.5 system-ui,-apple-system,sans-serif;--fg:#152e37;--muted:#52686f;--rule:#d6e1de;--accent:#006f60;--paper:#f3f6f4}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--fg);font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:auto;padding:clamp(12px,3.8vw,44px)}
header,nav,.controls,.key,.playback,.headline,.between{display:flex;align-items:center;flex-wrap:wrap;gap:10px 16px}header,.between,.headline{justify-content:space-between}
header b,.tag{font:700 12px/1.4 system-ui;letter-spacing:1.6px;color:var(--muted)}
header b{display:flex;align-items:center;gap:12px}header b:before{content:'';height:21px;width:21px;background:var(--accent);clip-path:polygon(0 0,100% 0,100% 25%,63% 25%,63% 100%,37% 100%,37% 25%,0 25%)}
a{color:#006958;text-underline-offset:3px;font-size:14px;font-weight:570}h1{font-size:clamp(34px,4.6vw,55px);letter-spacing:-.05em;line-height:1.09;margin:.55em 0 .28em}h2{font-size:clamp(21px,2vw,24px);line-height:1.2;letter-spacing:-.025em;margin:.1em 0 .24em}h3{font-size:17px;margin:0 0 8px}p{max-width:78ch;margin:.4em 0 .8em}p.lead{font-size:18px}
.light,small,footer,details p{font-size:14px;color:var(--muted)}.light{max-width:92ch}
section,article{background:white;border:1px solid var(--rule);border-radius:17px;padding:clamp(14px,2.3vw,26px);margin:20px 0}
article p,section p:last-child{margin-bottom:0}.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}.cols article{margin:0}
.controls{margin:18px 0 10px}label{display:grid;gap:4px;font-size:13px;color:var(--muted);font-weight:600}
button,select{font:550 14px system-ui;border:1px solid #c7d6d2;border-radius:8px;background:white;color:var(--fg);padding:9px 12px;cursor:pointer;max-width:100%}
button{background:#12323b;color:white;border-color:transparent;min-width:80px}button:hover{background:var(--accent)}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;text-align:right}th,td{padding:9px;border-bottom:1px solid #e5eae9}
th:first-child{text-align:left;padding-left:2px}th{font-weight:550}thead th{font-size:12px;color:var(--muted)}tbody tr:hover{background:#f4f8f7}
tbody th{color:#17323e}tr:last-child td,tr:last-child th{border-bottom:0}
td.meter{position:relative;min-width:145px;width:30%}td.meter:before{content:'';height:58%;width:var(--fill);display:block;position:absolute;top:21%;left:0;background:var(--color);opacity:.18;border-radius:3px}
td.meter b{isolation:isolate;color:var(--color)}.dash{color:#688087}.big{font-size:28px;font-weight:700;letter-spacing:-.04em}
.plate{border-radius:14px;overflow:hidden;background:#f1f5f4;border:1px solid var(--rule)}
.plate canvas{display:block;width:100%;height:auto}.plate .between{margin:12px 14px 0;gap:8px}.plate select{background:#f9fbfa;padding:7px 8px}
.playback{margin:16px 0 0}.playback input{flex:1;min-width:75px;accent-color:var(--accent)}
.key{font-size:13px;color:var(--muted);align-items:center}.key span:before{display:inline-block;content:'';background:var(--c);width:11px;height:11px;margin-right:6px;border-radius:3px}.key span:first-child:before{border-radius:50%}
.em{color:var(--accent);font-weight:680}details{border-top:1px solid var(--rule);margin-top:20px;padding:15px 0}summary{font-weight:640;cursor:pointer}footer{margin-top:8px;padding:12px 0}
@media(max-width:710px){.cols{grid-template-columns:1fr}.plate .between{margin:9px 12px 0}.plate canvas{height:224px;object-fit:contain}.big{font-size:23px}.plate select{font-size:13px}th,td{padding:8px 7px}td.meter{min-width:90px}.controls{gap:8px}label{max-width:100%}.headline{gap:5px}.key{gap:4px 10px}header{gap:7px}header b{font-size:10px}.controls select{padding:7px}}
</style></head><body><main>
<header><b>PUSHT / EXPLORATION STUDY</b><a href="https://github.com/mdragus/direct_policy_vs_world_model">Experiment code ↗</a></header>
<h1>Keeping the T on target</h1>
<p class="lead">Can a robot learn to push and then stop, using only its own interactions? We varied how it explored, which actions it learned from, and whether it described a push relative to the T.</p>
<p class="light">Zero human demonstrations · Three seeds · Two sets of 100 goals · 24 moves per trial</p>
<section><div class="headline"><h2>Compare controllers</h2><span class="tag" id="testN"></span></div>
<div class="controls">
<label>Controller training steps<select id="budget"><option value="20088">20,088</option><option value="100440">100,440</option></select></label>
<label>Evaluation goals<select id="suite"><option value="fresh">Additional 100</option><option value="original">Original 100</option></select></label>
<label>Data collection<select id="pool"><option value="random">Random waypoints</option><option value="aimed">Aimed pushes</option></select></label>
<label>Sort by<select id="metric"><option value="final">Final overlap</option><option value="best">Best overlap</option><option value="success">Solved at any step</option><option value="final_success">Solved at step 24</option></select></label></div>
<p id="takeaway"></p>
<div class="scroll"><table><thead><tr><th>Controller</th><th>Best overlap</th><th>Final overlap</th><th>Solved</th><th>Solved at end</th></tr></thead><tbody id="board"></tbody></table></div>
<p class="light">Best is the highest T overlap in each trial, averaged across trials. Final uses move 24. Solved counts trials that exceeded 95% overlap. Plain TD3 and the T-relative RL variants use random data. T-relative TD3 without imitation was tested only at 20,088 steps.</p>
</section>
<div class="cols"><article><h3>Does rotating the coordinates help?</h3><p id="axes"></p><p class="light">Both policies estimate the T stem from its decoded silhouette. One rotates all vectors into that frame and converts its chosen move back to the simulator coordinates.</p></article>
<article><h3>Does teaching a stop help?</h3><p id="brake"></p><p class="light">The hold loss asks the actor for zero displacement if its current T is already the goal. These paired intervals resample tasks after averaging seeds.</p></article></div>
<section><div class="headline"><h2>Replay the same task</h2><div class="key"><span style="--c:#3057ca">Pusher</span><span style="--c:#f1d990">Goal</span><span style="--c:#00a391">Left T</span><span style="--c:#ee7e3e">Right T</span></div></div>
<p class="light">Recordings use seed 17 and random exploration on the additional goals. Cases rank 25th, 50th and 90th out of 100 by the final overlap of the higher-budget T-relative policy with slowdown, in ascending order.</p>
<div class="controls"><label>Case<select id="example"></select></label><label>Training steps<select id="size"><option value="5">100,440</option><option value="1">20,088</option></select></label></div>
<div class="cols">
<div class="plate"><div class="between"><select id="left" aria-label="Left policy"></select><span class="big" id="lscore"></span></div><canvas width="960" height="678" id="a" aria-label="Left policy replay"></canvas></div>
<div class="plate"><div class="between"><select id="right" aria-label="Right policy"></select><span class="big" id="rscore"></span></div><canvas width="960" height="678" id="b" aria-label="Right policy replay"></canvas></div>
</div>
<div class="playback"><button id="play">Play</button><input type="range" id="frame" aria-label="Replay step" min="0" max="24" value="0"><b id="counter"></b></div>
</section>
<details><summary>What did each policy learn?</summary>
<p><strong>Direct</strong> copies an action given the current observations and a future T. <strong>Filtered</strong> keeps pairs with an appreciable change in T features. <strong>Filtered + hold</strong> adds the zero-displacement target. <strong>Planner</strong> searches for five moves using a learned action-conditioned model, executes one and plans again.</p>
<p><strong>TD3</strong> uses two critics, a curriculum of 3, 6, 12 and 24 move targets, and hindsight experience replay (HER). The reward is the change in overlap plus a one-time success bonus. <strong>Hybrid</strong> also imitates actions on hindsight goals. <strong>Hybrid + hold</strong> adds the stop loss. T-relative RL actors and critics use the estimated block axes.</p>
<p><strong>Centered</strong> and <strong>T-relative</strong> are direct policies trained on filtered actions with the hold loss. Centered removes the absolute position. T-relative also rotates the observations and action. <strong>Slowdown</strong> tapers the same checkpoint’s action near the estimated target.</p></details>
<details><summary>Budgets, controls and limits</summary>
<p>Each seed shares a frozen visual encoder pretrained on 15,360 additional random transitions. Training uses 20,088 or 100,440 controller transitions. In the larger condition the number of updates also grows fivefold. RL spends a third of the budget generating reachable goals and the rest interacting online. The other policies train on the full chosen exploration pool. Planner search consumes extra inference compute.</p>
<p>The aimed collector pushes near the visible block with random offsets. Neither collector sees the goal. The evaluation goals come from independent 12-step random waypoint sequences. Each has a verified solution and less than 55% initial overlap. Trial scoring continues through move 24 after a success.</p>
<p>This is an exploratory study. The additional tasks were generated separately from training. Some follow-ups were inspired by earlier scores. Intervals reflect task variation for three particular seeds without adjustment for multiple comparisons. The results apply to this short simulated task with separate object masks.</p></details>
<footer>Controller scores are measured from simulator poses. The replay moves between recorded steps for display. Scores update on completed steps.</footer>
</main><script>
const data=__DATA__, by=id=>document.getElementById(id);
const names={direct:'Direct',focused:'Filtered',hold:'Filtered + hold',planner:'World model + planner',hybrid:'Hybrid',hybrid_hold:'Hybrid + hold',td3:'TD3 + HER',local_td3:'T-relative TD3 + HER',local_hybrid:'T-relative hybrid + hold',local:'T-relative',local_slow:'T-relative + slowdown',translated:'Centered'};
const pct=x=>Number(x).toFixed(1)+'%',num=x=>Math.round(Number(x)*3)+'/300';
function update(){
 const filter=r=>r.steps==by('budget').value&&r.suite==by('suite').value&&r.data==by('pool').value;
 const chosen=by('metric').value,rows=data.scores.filter(filter).sort((a,b)=>b[chosen]-a[chosen]),first=rows[0];
 by('testN').textContent='300 TRIALS PER POLICY';
 by('takeaway').textContent=names[first.method]+' leads this view with '+(chosen.includes('success')?num(first[chosen])+' trials solved':pct(first[chosen])+' mean '+chosen+' overlap')+'.';
 by('board').innerHTML=rows.map(r=>'<tr><th>'+names[r.method]+'</th>'+['best','final','success','final_success'].map(m=>{
 const score=m.includes('success')?num(r[m]):pct(r[m]);let color=r.method.startsWith('local')?'#006f60':r.method==='planner'?'#a34b18':'#2b528b';
 return m===chosen?'<td class="meter" style="--color:'+color+';--fill:'+r[m]+'%"><b>'+score+'</b></td>':'<td>'+score+'</td>';
 }).join('')+'</tr>').join('');
 const find=m=>rows.find(r=>r.method===m);
 for(const [where,m,ctrl,k] of [['axes','local','translated','effect_of_rotation'],['brake','hybrid_hold','hybrid','effect_of_stopping']]){
 let gap=data.deltas.find(r=>filter(r)&&r.method===m&&r.contrast===k);
 by(where).innerHTML='Final overlap changed from <strong>'+pct(find(ctrl).final)+'</strong> to <strong>'+pct(find(m).final)+'</strong>. The paired difference was <span class="em">'+gap.final_pp.split(' [')[0]+' points</span> with a 95% interval of ['+gap.final_pp.split(' [')[1]+'.';
 }
}
for(const id of ['budget','suite','pool','metric'])by(id).onchange=update;
update();
let time=0,playing=false,token,startTime;
const sample=()=>data.samples[Number(by('example').value)];
data.samples.forEach((v,i)=>by('example').add(new Option(['25th','50th','90th'][i]+' · Task '+v.id,i)));
by('example').value='1';
const get=k=>sample().runs[by('size').value+'_'+by(k).value];
function controls(){
 const prefix=by('size').value+'_';
 for(const id of ['left','right']){
 let el=by(id);el.innerHTML='';
 Object.keys(sample().runs).filter(k=>k.startsWith(prefix)).forEach(k=>{let m=k.slice(prefix.length);el.add(new Option(names[m],m));});
 el.value=id==='left'?'direct':(prefix==='1_'?'local':'local_slow');
 }
 reset();
}
const corners=[[-60,0],[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]];
function polygon(s){
 let c=Math.cos(s[4]),v=Math.sin(s[4]);
 return corners.map(([x,y])=>[s[2]+c*x-v*y,s[3]+v*x+c*y]);
}
function draw(){
 const t=Math.floor(time),g=polygon(sample().goal),tracks=[get('left'),get('right')];
 const all=g.concat(...tracks.flat().map(s=>polygon(s).concat([[s[0]-16,s[1]-16],[s[0]+16,s[1]+16]])));
 const extent=i=>[Math.min(...all.map(p=>p[i])),Math.max(...all.map(p=>p[i]))];
 const [x1,x2]=extent(0),[y1,y2]=extent(1),zoom=Math.min(880/(x2-x1),590/(y2-y1));
 tracks.forEach((trace,j)=>{
 const ctx=by(j?'b':'a').getContext('2d'),s=trace[t].slice(),next=trace[Math.min(24,t+1)];
 for(let k=0;k<5;k++){let d=next[k]-s[k];s[k]+=(time-t)*(k===4?Math.atan2(Math.sin(d),Math.cos(d)):d);}
 by(j?'rscore':'lscore').textContent=pct(100*s[5]);
 ctx.clearRect(0,0,960,678);ctx.save();ctx.translate(480,332);ctx.scale(zoom,zoom);ctx.translate(-(x1+x2)/2,-(y1+y2)/2);
 function shape(ps,fill,edge,dashed){
 ctx.beginPath();ps.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
 ctx.setLineDash(dashed?[12/zoom,9/zoom]:[]);ctx.lineWidth=3.5/zoom;
 if(fill){ctx.fillStyle=fill;ctx.fill()}if(edge){ctx.strokeStyle=edge;ctx.stroke()}ctx.setLineDash([]);
 }
 shape(g,'#f2db92',null,false);shape(polygon(s),j?'#f38345':'#0cab97',j?'#ad431e':'#047269',false);
 shape(g,null,'#624d24',true);
 ctx.beginPath();trace.slice(Math.max(0,t-6),t+1).forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.lineTo(s[0],s[1]);ctx.strokeStyle='#3057ca88';ctx.lineWidth=4/zoom;ctx.stroke();
 ctx.beginPath();ctx.arc(s[0],s[1],15,0,2*Math.PI);ctx.fillStyle='#3057ca';ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=4/zoom;ctx.stroke();
 ctx.restore();
 });
 by('frame').value=t;by('counter').textContent='Step '+t+' / 24';
}
function pause(){playing=false;cancelAnimationFrame(token);by('play').textContent=time===24?'Replay':'Play'}
function tick(now){if(!playing)return;time=Math.min(24,Math.max(0,(now-startTime)/320));draw();if(time>=24)pause();else token=requestAnimationFrame(tick)}
function reset(){time=0;pause();draw()}
by('size').onchange=controls;by('example').onchange=reset;
for(const id of ['left','right'])by(id).onchange=draw;
by('frame').oninput=()=>{time=Number(by('frame').value);pause();draw()};
by('play').onclick=()=>{if(playing){pause();return}if(time===24)time=0;startTime=performance.now()-time*320;playing=true;by('play').textContent='Pause';token=requestAnimationFrame(tick)};
controls();
</script></body></html>"""


def build(base, out):
    def rows(name):
        with (base/name).open() as f:
            return list(csv.DictReader(f))
    data = dict(scores=rows('results.csv'), deltas=rows('contrasts.csv'),
                samples=json.loads((base/'replays.json').read_text()))
    if len(data['scores']) not in (78, 82) or len(data['samples']) != 3:
        raise ValueError('Incomplete result set')
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    out.write_text(TEMPLATE.replace('__DATA__', payload), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--out', type=Path, default=Path('PushT-overnight.html'))
    a = p.parse_args()
    build(a.base, a.out)
