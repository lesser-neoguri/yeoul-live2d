// CPU rendering for compare-trio.py. Only the native geometry changes per column.
const fs = require('node:fs');
const path = require('node:path');
const {createCanvas,GlobalFonts} = require('@napi-rs/canvas');
const {actor,encoderFor} = require('./live2d-video.cjs');
require('../web/scene.js');

const temp = process.argv[2];
const {width:w,height:h,cameras,title,tags,frames,cut,ticks,fps,ffmpeg,output,stills,fringe,stopCut,holds,power,versions,centers,baseline} =
  JSON.parse(fs.readFileSync(path.join(temp,'info.json'),'utf8'));
const W = w*3, H = h+152, top = 80;
const paper = '#fffcf7', ink = '#153637', muted = '#54706d', teal = '#086d62';
for(const [file,family] of [['malgunbd.ttf','Korean'],['consolab.ttf','Clock']]){
  const font = path.join(process.env.WINDIR||'C:/Windows','Fonts',file);
  if(fs.existsSync(font))GlobalFonts.registerFromPath(font,family);
}

const sheet = createCanvas(W,H), c = sheet.getContext('2d');
const bg = createCanvas(w,h);
YeScene.field(bg.getContext('2d'),w,h);

function label(text,x,y,size,color=ink,align='left',family='Korean'){
  c.textBaseline='middle';c.textAlign=align;c.font=size+'px '+family;
  c.fillStyle=color;c.fillText(text,x,y);
}

function labels(){
  c.fillStyle=paper;c.fillRect(0,0,W,H);
  YeScene.flower(c,49,36,20,-.12,1,paper,true);
  label(title,85,35,31);
  const line=top+h+35;
  const names=power?[
    ['기존',versions[0],baseline == null ? '' : String(baseline)].filter(Boolean).join('  ·  '),
    ['강하게',versions[1],'60'].filter(Boolean).join('  ·  '),
    ['매우 과하게',versions[2],'100'].filter(Boolean).join('  ·  ')
  ]:fringe?['현재','강도만 2배','깊이 + 관성']:['초기','직전','새 리깅'];
  for(const [j,name] of names.entries()){
    const center=w*(j+.5),accent=j===2?teal:ink;
    c.font='27px Korean';
    const dot=center-(fringe||power?(14+c.measureText(name).width)/2:(j===2?54:40));
    c.fillStyle=j===2?teal:'#e4edea';
    c.beginPath();c.arc(dot,line,20,0,Math.PI*2);c.fill();
    label(String(j+1),dot,line,25,j===2?paper:ink,'center','Clock');
    label(name,dot+34,line-1,27,accent);
  }
}

function header(i,close){
  c.fillStyle=paper;c.fillRect(W/2-320,0,W/2+320,73);
  const replay=power?'방향 전환과 정지  ·  0.5배속':fringe?'앞머리 확대  ·  0.5배속':'얼굴과 옆머리 확대  ·  0.5배속';
  const test=i>=stopCut, tick=i-stopCut;
  const held=test && ((tick>=holds[0] && tick<=holds[1]) || tick>=holds[2]);
  const testTitle=held?'고개 정지  ·  앞머리 관성  ·  0.5배속':'좌우 회전만  ·  0.5배속';
  label(test?testTitle:close?replay:'전체 동작  ·  기본 속도',W/2,35,28,held?teal:ink,'center');
  label(test?'실험':'동작',W-430,36,21,muted);
  label(((test?tick:ticks[i])/60).toFixed(2),W-360,37,27,teal,'left','Clock');
  label('초',W-284,36,21,muted);
  label('재생',W-216,36,21,muted);
  label((i/fps).toFixed(2).padStart(5,'0'),W-148,37,27,ink,'left','Clock');
  label('초',W-54,36,21,muted);
  c.fillStyle='#dce9e5';c.fillRect(0,73,W,7);
  c.fillStyle=teal;c.fillRect(0,73,W*(i+1)/ticks.length,7);
  c.fillStyle=paper;c.fillRect(W*cut/ticks.length-2,73,4,7);
  if(fringe)c.fillRect(W*stopCut/ticks.length-2,73,4,7);
  for(const x of [w,2*w])c.fillRect(x-2,top,4,h);
}

async function main(){
  const models=tags.map(tag=>actor(path.join(temp,tag),w,h));
  if(models.some(model=>model.size.some((v,i)=>v!==models[0].size[i])))
    throw Error('All three models must share the same source dimensions');
  const proof=stills?createCanvas(W*2/3,H*2/3*frames.length):null;
  const encoder=stills?null:encoderFor(ffmpeg,output,W,H,fps,17);
  labels();
  try{
    for(const [n,i] of frames.entries()){
      const close=i>=cut, camera=cameras[Number(close)].slice();
      if(power && close){
        const center=centers[ticks[i]];
        camera[1]+=center[0];
        camera[2]+=center[1];
      }
      for(const [j,model] of models.entries()){
        if(close){c.fillStyle='#fff1e7';c.fillRect(j*w,top,w,h)}
        else c.drawImage(bg,j*w,top);
        c.drawImage(model.draw(...camera),j*w,top);
      }
      header(i,close);
      if(stills)proof.getContext('2d').drawImage(sheet,0,n*H*2/3,W*2/3,H*2/3);
      else await encoder.write(c);
      if(!stills && !(i%100))console.log(title,i+'/'+ticks.length);
    }
    if(stills)fs.writeFileSync(output,proof.toBuffer('image/png'),{flag:'wx'});
  }finally{
    for(const model of models)model.close();
    if(encoder)await encoder.finish();
  }
}
main().catch(err=>{console.error(err);process.exitCode=1});
