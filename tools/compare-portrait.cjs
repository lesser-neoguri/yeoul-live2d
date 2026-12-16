// Synchronized before/after renderer for compare-portrait.py.
const fs=require('node:fs'), path=require('node:path');
const {createCanvas,GlobalFonts}=require('@napi-rs/canvas');
const {actor,encoderFor}=require('./live2d-video.cjs');
require('../web/scene.js');

const temp=process.argv[2];
const {width:w,height:h,fps,ticks,cuts,cameras,side,frames,stills,ffmpeg,output,body,neck,torso}=
  JSON.parse(fs.readFileSync(path.join(temp,'info.json'),'utf8'));
const W=w*2,H=h+96, surface=createCanvas(W,H), c=surface.getContext('2d');
const bg=createCanvas(w,h);
YeScene.field(bg.getContext('2d'),w,h);
const ink='#183935',muted='#55716a',teal='#147669',paper='#fffdfa';
const sections=torso?['상체와 허리','방향 전환','제자리 호흡']:
  neck?['어깨와 턱선','고개 들기 · 장식 켬','고개 들기 · 장식 끔']:
  body?['전신 움직임','어깨와 팔','골반과 무릎']:['전체 동작','정수리와 앞머리',(side==='left'?'왼쪽':'오른쪽')+' 귀와 옆머리'];
for(const [file,name] of [['malgunbd.ttf','KR'],['consolab.ttf','Clock']]){
  const src=path.join(process.env.WINDIR||'C:/Windows','Fonts',file);
  if(fs.existsSync(src))GlobalFonts.registerFromPath(src,name);
}
function text(s,x,size,fill=ink,family='KR',align='left'){
  c.font=size+'px '+family;c.fillStyle=fill;c.textBaseline='middle';c.textAlign=align;
  c.fillText(s,x,43);
}
function time(t){
  return '00:'+t.toFixed(2).padStart(5,'0');
}
function header(i,section){
  c.fillStyle=paper;c.fillRect(0,0,W,96);
  for(const x of [0,w]){
    c.fillStyle=x?teal:'#ecf0ed';c.beginPath();c.roundRect(x+26,19,140,50,25);c.fill();
    text(x?'수정 후':'수정 전',x+96,24,x?paper:ink,'KR','center');
  }
  text(sections[section],202,28);
  const speed=torso?(section===1?'0.5배속':'기본 속도'):section?(neck?'확대':'0.5배속 확대'):'기본 속도';
  text(speed,w-34,21,muted,'KR','right');
  if(neck || torso)text('동일한 동작과 배율',w+210,21,muted);
  else {text('원본',w+209,20,muted);text(time(ticks[i]/60),w+269,27,teal,'Clock')}
  text('재생',w+468,20,muted);text(time(i/fps),w+528,27,ink,'Clock');
  c.fillStyle='#e3eae7';c.fillRect(0,89,W,7);
  c.fillStyle=teal;c.fillRect(0,89,W*(i+1)/ticks.length,7);
  c.fillStyle=paper;
  for(const cut of cuts.slice(1,-1))c.fillRect(W*cut/ticks.length-2,89,4,7);
  c.fillRect(w-2,96,4,h);
}
async function main(){
  const pair=['before','after'].map(tag=>actor(path.join(temp,tag),w,h));
  if(pair[0].size.some((s,i)=>s!==pair[1].size[i]))throw Error('Both models must share the same canvas');
  const proof=stills?createCanvas(W,H*3/2):null;
  const encoder=stills?null:encoderFor(ffmpeg,output,W,H,fps);
  try{
    for(const [n,i] of frames.entries()){
      const section=cuts.findLastIndex(start=>i>=start);
      for(const [j,model] of pair.entries()){
        if(section===0){
          c.drawImage(bg,j*w,96);
          // Match the studio master's looping highlights in both halves.
          for(const [x,y,r,k] of [[.095,.22,12,0],[.89,.14,8,1],[.9,.77,11,2],[.07,.58,9,4]]){
            const s=Math.sin(4*Math.PI*i/cuts[1]+k);
            YeScene.sparkle(c,(j+x)*w,96+y*h+6*s,r*(1+.3*s),'#fffdf6');
          }
        }else {c.fillStyle='#fff1e7';c.fillRect(j*w,96,w,h)}
        c.drawImage(model.draw(...cameras[section]),j*w,96);
      }
      header(i,section);
      if(stills)proof.getContext('2d').drawImage(surface,n%2*w,Math.floor(n/2)*H/2,w,H/2);
      else await encoder.write(c);
      if(!stills && !(i%120))console.log(i+'/'+ticks.length);
    }
    if(stills)fs.writeFileSync(output,proof.toBuffer('image/png'));
  }finally{
    for(const model of pair)model.close();
    if(encoder)await encoder.finish();
  }
}
main().catch(err=>{console.error(err);process.exitCode=1});
