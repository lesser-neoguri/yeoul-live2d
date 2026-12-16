// One colour per compiled hair deformer. Project the root guides onto live mesh triangles.
const fs=require('node:fs'),path=require('node:path');
const {createCanvas,GlobalFonts}=require('@napi-rs/canvas');
const {actor,encoderFor}=require('./live2d-video.cjs');
const [dir,ffmpeg]=process.argv.slice(2);
const file=n=>path.join(dir,n);
const next=JSON.parse(fs.readFileSync(file('meta.json')));
const {previous,ticks,label,quick}=next;
const W=1600,H=900,w=W/2,h=682,top=142;
const ink='#102034',white='#f5f8fc',aqua='#76ffe4';
GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf','Malgun');
const stage=createCanvas(W,H),c=stage.getContext('2d');
const sheet=createCanvas(800,1350),summary=sheet.getContext('2d');
function text(s,x,y,size,color=white,align='center'){
  c.font=size+'px Malgun';c.fillStyle=color;c.textAlign=align;c.textBaseline='middle';c.fillText(s,x,y);
}
function rect(x,y,a,b,color){c.fillStyle=color;c.fillRect(x,y,a,b)}
function dot([x,y],size,color){
  c.beginPath();c.arc(x,y,size,0,2*Math.PI);c.fillStyle=color;c.fill();
  c.lineWidth=2;c.strokeStyle=ink;c.stroke();
}
function surface(meta,index,mode){
  const prefix=mode===1?'FrontHair':'BackHair';
  const roots=[...new Set(Object.values(meta.families))].filter(k=>!mode||k.startsWith(prefix));
  const guides=meta.guide.filter(g=>roots.includes(g.name));
  const colors=new Map(roots.map((k,i)=>[k,[0,1,2].map(j=>
    Math.round(169+84*Math.cos(2*Math.PI*(i*.618+j/3+.41))))]));
  const palette=meta.names.map(k=>!k.startsWith(prefix)?null:colors.get(meta.families[k])||[65,89,115]);
  const view=actor(file(String(index)),w,h,mode?palette:null);
  const [x,y]=meta.face;
  const zoom=h/([5.1,4.75,5.75][mode]*meta.unit);
  const controls=mode?'독립 줄기 '+roots.length+'개':'줄기 '+roots.length+'개   +   곁가지 '+(Object.keys(meta.families).length-roots.length)+'개';
  return {
    close:()=>view.close(),
    draw(){
      c.save();c.translate(w*index,0);
      rect(3,77,w-6,top-77,'#233b54');
      text((index?'수정 후      ':'기존      ')+controls,w/2,109,27,index?aqua:white);
      c.translate(0,top);c.beginPath();c.rect(3,0,w-6,h);c.clip();
      rect(0,0,w,h,mode?'#1b3046':'#faf6ef');
      let pt;
      const art=view.draw(zoom,x,y+[.16,.03,.62][mode]*meta.unit,(meshes,verts)=>{
        pt=([id,ids,weights])=>[0,1].map(d=>ids.reduce((s,k,j)=>s+weights[j]*verts[meshes[id].start+2*k+d],0));
      });
      c.drawImage(art,0,0);
      if(mode){
        const lines=guides.map(g=>g.line.map(pt));
        for(const line of lines){
          c.beginPath();c.moveTo(...line[0]);for(const p of line.slice(1))c.lineTo(...p);
          c.lineJoin='round';c.lineCap='round';
          c.lineWidth=4.4;c.strokeStyle='#0a2334df';c.stroke();
          c.lineWidth=1.7;c.strokeStyle=white;c.stroke();
        }
        for(const line of lines){dot(line[0],5.2,white);dot(line.at(-1),4.7,'#ffca50')}
      }
      c.restore();
    }
  };
}
async function render(){
  const encoder=quick?null:encoderFor(ffmpeg,file('stems.mp4'),W,H,30,15);
  for(let mode=0;mode<3;mode++){
    const pair=[surface(previous,0,mode),surface(next,1,mode)];
    try{
      for(let i=0;i<ticks.length;i++){
        rect(0,0,W,H,ink);
        text(label+'    /    '+['전체 움직임','앞머리와 옆머리','뒷머리'][mode],35,38,30,white,'left');
        text(['01    원화','02    앞쪽 줄기','03    뒤쪽 줄기'][mode],W-35,38,24,aqua,'right');
        for(const tile of pair)tile.draw();
        text(mode?'같은 색은 같은 줄기와 곁가지      /      흰 점은 뿌리      ·      노란 점은 끝':'같은 모델과 동작    /    머리카락 흔들림 60',W/2,860,23);
        if(!i)summary.drawImage(stage,0,0,W,H,0,450*mode,800,450);
        if(i===1&&quick)fs.writeFileSync(file('turn'+mode+'.png'),stage.toBuffer('image/png'));
        rect(0,H-6,W*(mode+(i+1)/ticks.length)/3,6,aqua);
        if(encoder)await encoder.write(c);
      }
    }finally{for(const tile of pair)tile.close()}
  }
  if(encoder)await encoder.finish();
  fs.writeFileSync(file('stems.png'),sheet.toBuffer('image/png'));
}
render().catch(error=>{console.error(error);process.exitCode=1});
