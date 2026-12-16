const fs = require('node:fs');
const path = require('node:path');
const {actor,encoderFor} = require('./live2d-video.cjs');
const {createCanvas,GlobalFonts} = require('@napi-rs/canvas');
require('../web/scene.js');
const temp = process.argv[2];
const json = name => JSON.parse(fs.readFileSync(path.join(temp,name),'utf8'));
const {fps,seconds,frames,preview,output,ffmpeg,replayStart,replayEnd} = json('info.json');
const w=800, h=876, top=124, W=2*w, H=top+h;

const fonts=process.env.WINDIR || 'C:/Windows';
for(const [file,family] of [['malgunbd.ttf','BoldKR'],['malgun.ttf','FontKR'],['segoeuib.ttf','Sans']]){
  const src=path.join(fonts,'Fonts',file);
  if(fs.existsSync(src))GlobalFonts.registerFromPath(src,family);
}
const sheet=createCanvas(W,H),c=sheet.getContext('2d');
const paper=createCanvas(w,h);
YeScene.field(paper.getContext('2d'),w,h);
const ink='#422e2a', rust='#ae4c35', mute='#876259',white='#fff9f2';

function label(s,x,y,size,fill=ink,align='left',font='BoldKR'){
  c.textAlign=align;c.textBaseline='middle';c.fillStyle=fill;c.font=size+'px '+font;c.fillText(s,x,y);
}
function overlay(t){
  c.fillStyle=white;c.fillRect(0,0,W,top);
  YeScene.flower(c,48,52,21,-.12,1,white,true);
  label('여울',83,52,34);
  label('Live2D',165,55,25,rust,'left','Sans');
  label('공통 모션  ·  물리 시뮬레이션',W-43,54,22,mute,'right');
  const stages=[[0,'시선과 눈썹'],[2.48,'눈 깜빡임과 윙크'],[5.18,'입 모양'],
    [8.95,'고개 들기와 끄덕임'],[11.28,'좌우 회전과 옆머리의 관성'],[14.06,'기울이기와 정지'],
    [replayStart/fps,'옆머리 확대  ·  0.5배속 다시 보기'],[replayEnd/fps,'기울이기와 정지'],[18.83,'웃음과 기본 표정']];
  const section=stages.findLastIndex(([start])=>t>=start);
  if(section===2){
    label('입 모양',w-212,51,30);
    const current=Math.max(0,Math.min(4,Math.floor((t-5.23)/.73)));
    for(let i=0;i<5;i++){
      const x=w-50+60*i;
      if(current===i){
        c.fillStyle=rust;c.beginPath();c.arc(x,53,26,0,2*Math.PI);c.fill();
      }
      label('아이우에오'[i],x,51,27,i===current?white:mute,'center');
    }
  }else label(stages[section][1],w,51,34,ink,'center');
  c.fillStyle='#efd9cd';c.fillRect(0,top-8,W,8);
  c.fillStyle='#c56951';c.fillRect(0,top-8,W*t/seconds,8);
  c.fillStyle=white;c.fillRect(w-2,top,4,h);
  for(let i=0;i<2;i++){
    const x=i*w+22,y=top+13;
    c.fillStyle=i?rust:'#fff9f2f8';
    c.beginPath();c.roundRect(x,y,173,51,26);c.fill();
    label(i?'자동 생성 모델':'기존 여울 모델',x+86,y+24,22,i?white:ink,'center');
  }
}

const ease=t=>{const u=Math.max(0,Math.min(1,t));return u*u*(3-2*u)};
async function main(){
  const pair=['left','right'].map(side=>actor(path.join(temp,side),w,h));
  const encoder=preview?null:encoderFor(ffmpeg,output,W,H,fps);
  const start=Date.now();
  try{
    for(const i of frames){
      const t=i/fps,zoom=ease((t-.13)/.68)-ease((t-8.52)/.77);
      const replay=i>=replayStart && i<replayEnd;
      const [scale,focus,pan]=replay?[1.42,553,211]:[.836+.52*zoom,435+53*zoom,7];
      for(const [side,model] of pair.entries()){
        c.drawImage(paper,side*w,top);
        // Account for the left model's 76px top margin and the right model's side padding.
        const [width,height]=model.size;
        c.drawImage(model.draw(scale,width/2+pan,height-1536+focus),side*w,top);
      }
      overlay(t);
      if(preview){
        const name=path.join(path.dirname(temp),'frame-'+String(i).padStart(3,'0')+'.png');
        fs.writeFileSync(name,sheet.toBuffer('image/png'));
      }else{
        await encoder.write(c);
      }
      if(!(i%120))console.log(i+'/'+frames.length,Math.round((Date.now()-start)/100)/10,'s');
    }
  }finally{
    for(const model of pair)model.close();
    if(encoder)await encoder.finish();
  }
}
main().catch(err=>{console.error(err);process.exitCode=1});
