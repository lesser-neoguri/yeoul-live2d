// From project root: FFMPEG=/path/to/ffmpeg node tools/hair-preview.cjs [output.mp4]
// Render one pose per frame. Both views use exactly the same deformed meshes.
const {createCanvas,GlobalFonts}=require('@napi-rs/canvas');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {existsSync}=require('node:fs');
const load=require('./load.cjs');
require('../web/scene.js');

const font='/System/Library/Fonts/AppleSDGothicNeo.ttc';
if(existsSync(font)) GlobalFonts.registerFromPath(font,'SD');
const ffmpeg=process.env.FFMPEG || 'ffmpeg';
const output=process.argv[2] || 'Yeoul-hair.mp4';
const width=1280,height=820,portrait=692,fps=30,duration=13.4;
const view={scale:.73,dx:portrait/2-512*.73,dy:7};
const frame=createCanvas(width,height),g=frame.getContext('2d');
const bg=createCanvas(width,height),back=bg.getContext('2d');
const paper='#fffaf2',center=972;
const korean='"Apple SD Gothic Neo", SD, "Noto Sans KR", sans-serif';
const all=Object.keys(YeHair.parts);

// Each slot contains the name, offset from the centre and viewing scale.
// Split paired pieces symmetrically to expose the parts that normally overlap.
const scenes=[
  [0,   '뒷머리와 정수리', [['nape',0,99,.61],['crown',0,-112,.71]]],
  [2,   '양쪽 웨이브', [['sideL',-118,0,.65],['sideR',118,0,.65]]],
  [3.9, '양쪽 옆머리', [['lockL',-112,0,1.10],['lockR',112,0,1.10]]],
  [5.8, '세 갈래 앞머리', [['fringeL',-145,-15,.56],['fringeC',0,75,.56],['fringeR',143,-15,.56]]],
  [7.9, '가르마 웨이브와 삐침머리', [['forelock',-94,56,1.10],['curl',103,-61,1.10]]],
  [9.8, '꽃과 머리핀', [['pin',0,0,2.25]]],
  [11.4,'머리카락 11개 · 장식 1개', all.map((name,i)=>[name,119*(i%4-1.5),137*(Math.floor(i/4)-1)])],
].map(([time,label,slots],i)=>({time,label,slots,i}));

function smooth(x){x=Math.max(0,Math.min(1,x));return x*x*(3-2*x)}
function type(c,str,x,y,size,ink,weight=700,family=korean){
  c.font=weight+' '+size+'px '+family; c.fillStyle=ink; c.textAlign='center';
  c.textBaseline='alphabetic'; c.fillText(str,x,y);
}
function backdrop(){
  YeScene.field(back,portrait,height);
  const wash=back.createLinearGradient(0,0,0,height);
  wash.addColorStop(0,'#ffe2ce');wash.addColorStop(.5,'#ffecdf');wash.addColorStop(1,'#fbd6c3');
  back.fillStyle=wash;back.fillRect(portrait,0,width-portrait,height);
  const merge=back.createLinearGradient(portrait-90,0,portrait,0);
  merge.addColorStop(0,'#ffe3d000'); merge.addColorStop(1,'#ffe3d0');
  back.fillStyle=merge;back.fillRect(portrait-90,0,90,height);
  back.fillStyle=paper;back.beginPath();back.roundRect(center-270,42,540,736,34);back.fill();

  YeScene.flower(back,center-158,108,22,-.18,1,paper,true);
  YeScene.sparkle(back,center-136,89,7,'#e7946d');
  type(back,'여울의 헤어 레이어',center+25,122,38,'#613a34');
  back.fillStyle='#f2dacc';back.fillRect(center-224,157,448,1.5);
  back.fillRect(center-224,597,448,1.5);
  back.fillStyle=paper;back.fillRect(center-18,584,36,27);
  YeScene.sparkle(back,center,598,12,'#e9a37e');
  for(const [x,y,r] of [[-200,222,9],[201,498,11],[181,511,5],[158,194,5],[-174,548,6]]){
    YeScene.sparkle(back,center+x,y,r,'#f5ceac');
  }
}

// Small registration silhouettes stay still to give the moving pieces context.
function location(model,names) {
  const c=createCanvas(208,192),ctx=c.getContext('2d');
  const transform={scale:.24,dx:104-512*.24,dy:96-440*.24};
  for(const [which,fill] of [[all,'#e7cfc0'],[names,'#bc503c']]){
    const mask=createCanvas(208,192),m=mask.getContext('2d');
    model.renderer.render(model.meshes.filter(part=>which.includes(part.name)),transform);
    m.drawImage(model.canvas,0,0);
    m.globalCompositeOperation='source-in';m.fillStyle=fill;m.fillRect(0,0,208,192);
    ctx.drawImage(mask,0,0);
  }
  return c;
}

function prepare(model){
  const meshes=new Map(model.meshes.map(m=>[m.name,m]));
  const sequence=scenes.slice(0,-1).flatMap(scene=>scene.slots.map(([k])=>k));
  if(sequence.join()!==all.join())throw Error('The preview must cover each hair mesh exactly once.');
  for(const scene of scenes){
    const names=scene.slots.map(([k])=>k);
    scene.map=location(model,names);
    scene.keys=names.join('  ·  ');
    scene.pieces=scene.slots.map(([name,x,y,scale])=>{
      const mesh=meshes.get(name),b=mesh.base;
      const w=b[b.length-4]-b[0],h=b[b.length-3]-b[1];
      const cx=b[0]+w/2,cy=b[1]+h/2;
      let mid=0,best=Infinity;
      for(let j=0;j<b.length;j+=4){
        const d=(b[j]-cx)**2+(b[j+1]-cy)**2;
        if(d<best){best=d;mid=j}
      }
      return {...mesh,source:mesh.vertices,vertices:new Float32Array(mesh.vertices.length),x,y,cx,cy,mid,
        scale:scale??Math.min(97/w,105/h)};
    });
  }
}

// A fixed zoom per cutout, with a gently following camera for the smallest
// elements. Never normalize frame-by-frame to the changing width of a lock.
function isolate(model,scene,alpha,slide){
  const complete=scene.i===scenes.length-1;
  for(const part of scene.pieces){
    const {vertices:v,source:p,base,x,y,scale,mid,cx,cy}=part;
    const follow=complete?.9:Math.max(0,1-.25/scale);
    const dx=cx+follow*(p[mid]-base[mid]),dy=cy+follow*(p[mid+1]-base[mid+1]);
    for(let j=0;j<p.length;j+=4){
      v[j]=portrait/2+x+(p[j]-dx)*scale;
      v[j+1]=378+y+(p[j+1]-dy)*scale;
      v[j+2]=p[j+2];v[j+3]=p[j+3];
    }
  }
  model.renderer.render(scene.pieces,{scale:1,dx:0,dy:0});
  g.save();g.globalAlpha=alpha;
  g.translate(center+slide,0);
  g.save();g.shadowColor='#873c2c1b';g.shadowOffsetY=7;g.shadowBlur=12;
  g.drawImage(model.canvas,-portrait/2,0);
  g.restore();
  // Finish fading the outgoing text before drawing the next caption.
  g.globalAlpha=smooth((alpha-.5)*2);
  if(complete){
    type(g,scene.label,0,678,34,'#633b31');
  }else{
    const titleSize=scene.i===4?28:33;
    g.font='700 '+titleSize+'px '+korean;
    const titleWidth=g.measureText(scene.label).width;
    g.font='400 19px Menlo, monospace';
    const textWidth=Math.max(titleWidth,g.measureText(scene.keys).width);
    const left=-(textWidth+116)/2;
    g.drawImage(scene.map,left,621,98,91);
    type(g,scene.label,58,658,titleSize,'#633b31');
    type(g,scene.keys,58,693,19,'#975c4a',400,'Menlo, monospace');
  }
  g.restore();
}

function panels(model,t){
  const ease=.16;
  for(const scene of scenes){
    const next=scenes[scene.i+1];
    const enter=scene.i?smooth((t-scene.time+ease)/(ease*2)):1;
    const leave=next?smooth((t-next.time+ease)/(ease*2)):0;
    if(enter>leave) isolate(model,scene,enter-leave,23*(1-enter-leave));
  }
  // The seven short strokes follow the chapters rather than a fixed timer.
  for(const s of scenes){
    const x=center-177+52*s.i;
    g.lineWidth=6;g.lineCap='round';
    const line=(fraction,color)=>{
      g.strokeStyle=color;g.beginPath();g.moveTo(x,738);g.lineTo(x+42*fraction,738);g.stroke();
    };
    line(1,'#f2ddce');
    if(t>s.time)line(Math.min(1,(t-s.time)/((scenes[s.i+1]?.time||duration)-s.time)),'#db7758');
  }
}

const poses=[[0,0,0],[.95,.75,-.26],[1.35,.75,-.26],[2.8,-.87,.15],[3.15,-.87,.15],
  [4.5,.78,.13],[5,.78,.13],[6.24,-.68,-.24],[6.55,-.68,-.24],[7.52,.3,.28],
  [8.35,.75,-.25],[9.32,-.43,.27],[9.70,-.43,.27],[10.65,.56,-.12],
  [11.09,.56,-.12],[12.03,-.56,.08],[12.9,0,0],[duration,0,0]];
function pointer(t){
  let [a,x,y]=poses[0];
  for(const [b,u,v] of poses.slice(1)) {
    if(t<=b){const k=smooth((t-a)/(b-a));return {x:x+(u-x)*k,y:y+(v-y)*k,age:0}}
    a=b;x=u;y=v;
  }
}
(async()=>{
  const {model,canvas,motion}=await load(portrait,height);
  backdrop(); prepare(model);
  const cues=[[3.9,2],[4.85,0],[8.1,3],[8.95,0],[11.74,1],[12.65,0]];
  const encoder=spawn(ffmpeg,['-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba',
    '-s',width+'x'+height,'-r',String(fps),'-i','-','-an','-c:v','libx264','-threads','4',
    '-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',output],{stdio:['pipe','inherit','inherit']});
  const done=once(encoder,'close');
  try{
    for(let i=0;i<Math.round(duration*fps);i++){
      const t=i/fps;
      if(cues.length && t>=cues[0][0])motion.choose(cues.shift()[1]);
      let e;
      for(let j=0;j<2;j++) e=motion.frame(.5/fps,{pointer:pointer(t+j*.5/fps)});
      model.draw(e,view);
      g.drawImage(bg,0,0);YeScene.drift(g,portrait,height,t);g.drawImage(canvas,0,0);
      panels(model,t);
      const bytes=Buffer.from(g.getImageData(0,0,width,height).data.buffer);
      if(!encoder.stdin.write(bytes))await once(encoder.stdin,'drain');
    }
  }finally{encoder.stdin.end()}
  const [code]=await done;
  if(code)throw Error('FFmpeg exited with code '+code);
  console.log('Saved '+output+' ('+duration+'s, '+width+' × '+height+')');
})().catch(error=>{console.error(error);process.exitCode=1});
