// Pose-level regression checks. World values are in the model's 1024px canvas.
const assert = require('node:assert/strict');
require('../web/motion.js');
require('../web/hair.js');require('../web/rig.js');
const atlas = require('../native/atlas.json').placed;
global.YeFace = () => ({draw(){}});
global.YeSoftware = class {};
const model = new YeModel(null,null,atlas,null,true);
const face = model.meshes.find(m => m.name==='face');
const crown = model.meshes.find(m => m.name==='crown');
const jaw = model.meshes.find(m => m.name==='jaw');
const nape = model.meshes.find(m => m.name==='nape');
const shadow = model.meshes.find(m => m.name==='shadow');
assert.equal(shadow.blend,'source-atop');
assert.equal(nape.blend,'destination-over');
assert(model.meshes.indexOf(nape)<model.meshes.indexOf(jaw));
assert(model.meshes.indexOf(jaw)<model.meshes.indexOf(face));
assert(model.meshes.indexOf(face)<model.meshes.indexOf(crown));
assert.deepEqual(model.meshes.slice(model.meshes.indexOf(crown)).map(m=>m.name),YeHair.front);
const pointer = x => ({pointer:{x,y:0,age:0}});
const nose = Array.from(face.base.keys()).filter(i => i%4===0)
  .sort((a,b)=>distance(a)-distance(b))[0];
function distance(i){return Math.hypot(face.base[i]-529,face.base[i+1]-616)}
function series(seconds, fps, input) {
  const motion=new YeMotion(), result=[];
  for(let n=0;n<fps*seconds;n++){
    const e=motion.frame(1/fps,input(n/fps));
    model.pose(e);
    result.push(face.vertices[nose]);
  }
  return result;
}
const span=arr=>Math.max(...arr)-Math.min(...arr);
const rest=span(series(13,60,()=>({})).slice(60));
assert(rest<4,'Excessive idle head motion');
for(const fps of [30,60,120]) {
  const trial=series(3,fps,t=>pointer(t<1?-.8:.8)).slice(fps);
  const goal=series(2,fps,()=>pointer(.8)).at(-1);
  assert(trial.every((v,i)=>!i||v>=trial[i-1]-.001),'Rebound after a sudden pointer reversal');
  const settle=(trial.findLastIndex(v=>Math.abs(v-goal)>2)+1)/fps;
  assert(settle<.32&&span(trial.slice(fps))<.01,'Head failed to settle');
  assert(trial.at(-1)-trial[0]>20,'Pointer must still turn the head');
  console.log(fps+' fps: settled in '+settle.toFixed(3)+' s, held drift '+span(trial.slice(fps)).toFixed(3)+' px');
}
// Every strand has one free tip and a fixed root. Check both, including
// the inverted attachment of the small curl at the top of the head.
const e = new YeMotion().frame(1/60);
const signals=Object.keys(e.strands);
assert.deepEqual(signals,Object.keys(YeHair.parts).filter(name=>YeHair.parts[name]));
assert.equal(signals.length,10);
model.pose(e);
const neutral=new Map(model.meshes.map(m=>[m.name,m.vertices.slice()]));
for(const name of signals){
  const [start,end,,travel]=YeHair.parts[name];
  model.pose({...e,strands:{...e.strands,[name]:1}});
  for(const m of model.meshes){
    const ref=neutral.get(m.name);
    if(m.name!==name){assert.deepEqual(m.vertices,ref,name+' moved '+m.name);continue}
    let attached=0,tip=0;
    for(let i=0;i<ref.length;i+=4){
      const delta=Math.hypot(ref[i]-m.vertices[i],ref[i+1]-m.vertices[i+1]);
      if((m.base[i+1]-start)/(end-start)<=0){
        assert.equal(delta,0,name+' moved at root');attached++;
      }else tip=Math.max(tip,delta);
    }
    assert(attached>0&&tip>=travel-.01,name+' range or attachment failed');
  }
}
const springDemo=new YeMotion();
let response;
for(let i=0;i<10;i++) response=springDemo.frame(1/60,{pointer:{x:.76,y:.4,age:0}});
assert.equal(new Set(Object.values(response.strands)).size,10);
console.log('10 independent hair responses. Roots held fixed.');
// Check that the intermediate joints bend their own mesh without moving
// either endpoint. This isolates the extra curvature from total tip travel.
assert.deepEqual(Object.keys(e.midStrands),['sideL','sideR','lockL','lockR']);
for(const name of Object.keys(e.midStrands)){
  const [start,end]=YeHair.parts[name];
  model.pose({...e,midStrands:{...e.midStrands,[name]:1}});
  for(const m of model.meshes){
    const ref=neutral.get(m.name);
    if(m.name!==name){assert.deepEqual(m.vertices,ref);continue}
    let bend=0;
    for(let i=0;i<ref.length;i+=4){
      const y=m.base[i+1],dx=m.vertices[i]-ref[i];
      if(y<=start||y>=end)assert.equal(dx,0,name+' detached from root or tip');
      bend=Math.max(bend,dx);
    }
    assert(bend>2,name+' missing intermediate bend');
  }
}
for(const fps of [30,60,120]){
  const motion=new YeMotion();
  let peak=0,settling=0,lag=0;
  for(let i=0;i<fps*6;i++){
    const time=i/fps, state=motion.frame(1/fps,{pointer:YeMotion.preview(time)});
    for(const [key,mid] of Object.entries(state.midStrands)){
      const tip=state.strands[key],shift=Math.abs(tip*YeHair.parts[key][3]);
      assert(Math.abs(mid)<=1&&Math.abs(tip)<=1);
      peak=Math.max(peak,shift);
      lag=Math.max(lag,Math.abs(mid-tip));
      if(i===Math.round(1.6*fps))settling=Math.max(settling,shift);
      if(time>=1.95&&time<2)assert(shift<.2,'Excessive overshoot on hold');
    }
  }
  assert(peak>5&&peak<10&&settling>.25&&lag>.05,'Hair lag or range regression');
  console.log(fps+' fps: peak hair offset '+peak.toFixed(2)+' px, at 1.6 s '+settling.toFixed(2)+' px');
}
for(const turn of [-1,0,1])for(const nod of [-1,0,1]){
  const pose={...e,turn,nod,roll:turn*.7};
  const extreme=v=>({...pose,strands:Object.fromEntries(signals.map(k=>[k,v])),left:v,right:v});
  const fixed=[face,jaw,shadow,crown,model.meshes.find(m=>m.name==='pin')];
  model.pose(extreme(-1));
  const refs=fixed.map(m=>m.vertices.slice());
  model.pose(extreme(1));
  fixed.forEach((m,i)=>assert.deepEqual(m.vertices,refs[i],m.name+' influenced by hair or ear'));
}
console.log('12s idle peak-to-peak '+rest.toFixed(2)+' px. No hair or ear influence on face.');

// An affine pan would move chin and face together and keep the same
// relative widths of the eyes. Sample the actual meshes at both extremes.
function mark(m,x,y){
  let index=0,dist=Infinity;
  for(let i=0;i<m.base.length;i+=4){
    const d=Math.hypot(x-m.base[i],y-m.base[i+1]);
    if(d<dist){dist=d;index=i}
  }
  return ()=>m.vertices[index]-m.base[index];
}
const chin=mark(jaw,535,773),back=mark(nape,522,790),bridge=mark(face,529,611);
const shade=mark(shadow,535,773),part=mark(crown,528,190);
const sides=['sideL','sideR'].map((name,i)=>mark(model.meshes.find(m=>m.name===name),i?843:187,525));
const ears=['earL','earR'].map((name,i)=>{
  const m=model.meshes.find(v=>v.name===name);
  return {tip:mark(m,i?782:242,80),root:mark(m,i?728:290,272)};
});
const eyes=[417,625].map((x,i)=>{
  const y=i?535:554, outer=mark(face,x+50,y),inner=mark(face,x-50,y);
  return ()=>1+(outer()-inner())/100;
});
for(const turn of [-1,1]){
  for(const nod of [-1,0,1]){
    model.pose({...e,turn,nod,roll:0,sway:0,left:0,right:0,hair:0,fringe:0});
    const [near,far]=turn>0?eyes:eyes.slice().reverse();
    assert(near()>1 && far()>.52 && far()/near()<.70,'Eye foreshortening lost');
    // Looking up brings the chin closer to the camera. The bridge still
    // leads the chin even before the tip's additional texture displacement.
    const lead=turn*(bridge()-chin());
    assert(turn*back()<0 && turn*chin()>60 && lead>(nod<0?4:12),'Depth order lost');
    assert(Math.abs(shade()-chin())<2,'Cast shadow detached from chin');
    const close=turn>0?0:1,away=1-close;
    assert(turn*part()>48 && turn*part()<75 && turn*sides[close]()>6,'Crown or side hair turn changed');
    for(const point of ['root','tip']){
      const a=turn*ears[close][point](), b=turn*ears[away][point]();
      assert(a>30 && a>b+12 && (point==='root'?b>6:Math.abs(b)<9),'Ear perspective lost at '+point);
    }
    if(!nod)console.log('Yaw',turn,'near/far eye width ratios',near().toFixed(2),far().toFixed(2),
      'ear tips (px)',...ears.map(q=>q.tip().toFixed(1)),'part (px)',part().toFixed(1));
  }
}
const demo=new YeMotion(),sweep=[];
for(let i=0;i<=360;i++)sweep.push(demo.frame(1/60,{pointer:YeMotion.preview(i/60)}).turn);
assert(Math.min(...sweep)<-.99 && Math.max(...sweep)>.99 && Math.abs(sweep.at(-1))<.01);
assert.equal(YeMotion.preview(6),null);
// Jitter replay and a brief loss of tracking. No camera is accessed.
const live=new YeMotion();
const camera={x:0,y:0,roll:0,eyeL:1,eyeR:1,smile:0,mouth:0};
for(let i=0;i<180;i++){
  const jitter=.018*Math.sin(i*.48);
  const e=live.frame(1/60,{camera:{...camera,x:jitter,y:-jitter,roll:jitter}});
  assert.equal(e.turn,0);assert.equal(e.roll,0);assert.equal(e.nod,0);
}
let pose;
for(let i=0;i<60;i++)pose=live.frame(1/60,{camera:{...camera,x:.8,roll:-.5,mouth:.7}});
assert(pose.turn>.75&&pose.roll<-.46&&pose.mouth>.68);
for(let i=0;i<15;i++)pose=live.frame(1/60,{trackingLost:true,pointer:{x:-1,y:.3,age:0}});
assert(pose.turn>.75&&pose.roll<-.46);
for(let i=0;i<60;i++)pose=live.frame(1/60,{trackingLost:true,pointer:{x:-1,y:.3,age:0}});
assert(Math.abs(pose.turn)<.06&&Math.abs(pose.roll)<.01);
console.log('Simulated small camera jitter, head turn, lip movement and short / long dropouts passed.');
