// Project the authored hair guides and the measured skeleton into the same
// animated triangles used to shade the portrait. No synthetic motion paths.
const fs=require('node:fs'),path=require('node:path');
const {createCanvas,GlobalFonts}=require('@napi-rs/canvas');
const {actor,encoderFor}=require('./live2d-video.cjs');
const [dir,ffmpeg]=process.argv.slice(2);
const file=n=>path.join(dir,n);
const {names,ticks,guide,joints,low,high,face,unit,label,quick,title,previous}=JSON.parse(fs.readFileSync(file('meta.json')));
GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf','Malgun');
const ink='#122534', mint='#5de0c3',gold='#ffc465',white='#fafbf8', paper='#f5f2ec',navy='#233b4b';
const height=866, y0=147;
const wire=names.map(n=>n.startsWith('FrontHair')?[70,245,208]:n.startsWith('BackHair')?[189,164,255]:
  n.startsWith('jawShadow')||n.includes('Shadow')?null:[110,155,183]);
const stage=createCanvas(1920,1080),c=stage.getContext('2d');
function rect(x,y,w,h,fill){c.fillStyle=fill;c.fillRect(x,y,w,h)}
function text(str,x,y,size,color=white,align='center'){
  c.textBaseline='middle';c.textAlign=align;c.font=size+'px Malgun';c.fillStyle=color;c.fillText(str,x,y);
}
function poly(points,col,width){
  if(points.some(p=>!p))return;
  c.beginPath();c.moveTo(...points[0]);
  for(const p of points.slice(1))c.lineTo(...p);
  c.lineWidth=width;c.lineJoin='round';c.lineCap='round';c.strokeStyle=col;c.stroke();
}
function dot(p,col,r=6){
  if(!p)return;
  c.beginPath();c.arc(...p,r,0,2*Math.PI);c.fillStyle=col;c.fill();c.strokeStyle=ink;c.lineWidth=2;c.stroke();
}
function bind(actor,scale,cx,cy,overlay,width=640){
  let project;
  const art=actor.draw(scale,cx,cy,(meshes,verts)=>{
    project=pin=>{
      if(!pin)return null;
      const [id,ix,wt]=pin;
      return [0,1].map(d=>ix.reduce((v,k,j)=>v+wt[j]*verts[meshes[id].start+2*k+d],0));
    };
  });
  c.save();c.beginPath();c.rect(0,0,width,height);c.clip();
  c.globalAlpha=.70;c.drawImage(art,0,0);c.globalAlpha=1;overlay(project);c.restore();
}
const average=(a,b)=>a&&b?a.map((v,i)=>(v+b[i])/2):null;
function skeleton(p){
  const a=Object.fromEntries(Object.entries(joints).map(([k,v])=>[k,p(v)]));
  a.hip=average(a.Lhip,a.Rhip);a.collar=average(a.Lshoulder,a.Rshoulder);
  const bones=[['Lhip','Rhip'],['Lshoulder','Rshoulder'],['head','neck','collar','waist','hip']];
  for(const s of 'LR'){
    bones.push(['shoulder','elbow','wrist'].map(k=>s+k),['hip','knee','ankle'].map(k=>s+k));
  }
  for(const b of bones){
    const pts=b.map(k=>a[k]).filter(Boolean);
    if(pts.length<2)continue;
    poly(pts,ink,8);poly(pts,gold,4);
  }
  for(const point of Object.values(a))dot(point,gold,7);
}
const fringe=guide.filter(v=>v.region==='Fringe').sort((a,b)=>b.span-a.span);
const long=guide.filter(v=>v.front&&v.region!=='Fringe'&&v.exposure>.18).sort((a,b)=>b.span-a.span);
const selected=[...long.slice(0,2),...fringe.slice(0,2)];
function rig(p,locks=guide,context=true){
  const focus=selected.map(g=>locks.find(l=>l.name===g.name)).filter(Boolean);
  if(context)for(const g of locks.filter(v=>v.front&&!focus.includes(v)&&v.exposure>.2))
    poly(g.line.map(p),'#d7f1ff60',1.25);
  for(const g of focus){
    const line=g.line.map(p),color=g.region==='Fringe'?gold:mint;
    poly(line,ink,7);poly(line,color,3.5);
    dot(line[0],white,6);
    for(const t of g.parts){
      const u=t*(line.length-1),i=Math.min(line.length-2,Math.floor(u));
      dot(line[i].map((v,j)=>v+(u-i)*(line[i+1][j]-v)),color,t>.999?8:6);
    }
  }
}
const all=[Math.min(594/(high[0]-low[0]),840/(high[1]-low[1])),(high[0]+low[0])/2,(high[1]+low[1])/2];
const head=[height/(5.35*unit),face[0],face[1]+.13*unit];
const close=[Math.min(640/(4.74*unit),height/(5.1*unit)),face[0],face[1]+.4*unit];
const source=file('1');
const old=actor(file('0'),960,height),next=actor(source,960,height);
const body=actor(source,640,height),hair=actor(source,640,height),mesh=actor(source,640,height,null,wire);
function frame(i,technical){
  const t=ticks[i]/60, replay=i>=360;
  const heading=replay?'좌우 회전  ·  0.5배속':t<3.4?'좌우 회전':t<5.66?'고개 기울이기':t<7.9?'고개 끄덕이기':'전신 이동과 정지';
  rect(0,0,1920,1080,ink);
  text(label+'    /    '+(technical?'움직임의 구조':'앞머리와 긴 머리'),36,41,31,white,'left');
  text(heading,1880,41,27,mint,'right');
  const columns=technical?3:2,w=1920/columns;
  for(let j=0;j<columns;j++){
    const x=j*w;
    rect(x+2,83,w-4,64,navy);
    text((technical?['01    스켈레톤','02    리깅','03    메쉬']:['이전     '+previous.title,'수정 후     '+title])[j],x+w/2,114,27,
      (technical?j===0:j===1)?(technical?gold:mint):white);
    c.save();c.translate(x,y0);c.beginPath();c.rect(2,0,w-4,height);c.clip();
    rect(0,0,w,height,technical?'#415769':paper);
    if(!technical&&replay)bind(j?next:old,...head,p=>rig(p,j?guide:previous.guide,false),w);
    else if(!technical)c.drawImage((j?next:old).draw(...head),0,0);
    else if(!j)bind(body,...all,skeleton);
    else if(j===1)bind(hair,...close,rig);
    else c.drawImage(mesh.draw(...close),0,0);
    c.restore();
    if(technical)text(['어깨 · 골반 · 무릎 · 발목','뿌리 · 중간 · 끝  /  주요 가닥','실제 삼각형과 표면'][j],x+w/2,1041,22,'#d6e5ec');
  }
  if(!technical){
    text(replay?'주요 가닥의 물리 구간     흰색  뿌리     노랑  앞머리     민트  옆머리':'같은 입력 동작  /  기본 강도 60',35,1041,21,'#cce0e7','left');
    text(replay?'0.5×   REPLAY':'1.0×',1882,1041,22,mint,'right');
  }
  rect(0,1072,1920*(i+1)/ticks.length,8,mint);
}
async function render(){
  const sinks=['compare','structure'].map(n=>quick?null:encoderFor(ffmpeg,file(n+'.mp4'),1920,1080,30,15));
  try{
    for(let i=0;i<ticks.length;i++){
      for(const k of [0,1]){
        frame(i,k===1);
        if(quick)fs.writeFileSync(file((k?'structure':'compare')+i+'.png'),stage.toBuffer('image/png'));
        else await sinks[k].write(c);
      }
    }
  }finally{
    for(const a of [body,hair,mesh,old,next])a.close();
    if(!quick)await Promise.all(sinks.map(s=>s.finish()));
  }
}
render().catch(e=>{console.error(e);process.exitCode=1});
