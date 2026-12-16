// Render the actual compiled meshes at matched framing and sampling.
const fs=require('node:fs'),path=require('node:path');
const {createCanvas,GlobalFonts}=require('@napi-rs/canvas');
const {actor,encoderFor}=require('./live2d-video.cjs');
const [dir,ffmpeg]=process.argv.slice(2);
const file=name=>path.join(dir,name);
const meta=JSON.parse(fs.readFileSync(file('meta.json')));
const {movie,center,unit,detail,parts,frames,bands,version}=meta;
const W=1920,H=1080,ink='#152132',soft='#bacbd7',paper='#f5f4ef',light='#f8fafb',accent='#73ebd7';
GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf','Malgun');
const canvas=createCanvas(W,H),c=canvas.getContext('2d');
function box(x,y,w,h,color){c.fillStyle=color;c.fillRect(x,y,w,h)}
function text(s,x,y,size,color=light,align='left'){
  c.font=size+'px Malgun';c.textAlign=align;c.textBaseline='middle';c.fillStyle=color;c.fillText(s,x,y);
}
const names={RearLining:'뒷머리 밑그림',RearOuter:'뒷머리 바깥',RearInner:'뒷머리 안쪽',Nape:'목덜미',Crown:'정수리',
  Temple:'관자놀이',FringeLining:'앞머리 밑그림',SideInner:'옆머리 안쪽',SideOuter:'옆머리 바깥',
  FringeInner:'앞머리 안쪽',FringeOuter:'앞머리 바깥'};
const order=Object.keys(names).filter(k=>bands.includes(k));
if(parts&&order.length!==bands.length)throw Error('Unmapped depth group');
const flags=order.map(id=>meta.groups.map(row=>row[0]==='Hair'&&row[1]===id));
const x=center[0],y=center[1]-.065*unit;
const eyeMode=meta.inspection?.length===2;
const actors=eyeMode ? [0,1].map(i=>actor(file(String(i)),640,772))
  : meta.face ? [actor(file('1'),640,852)] : parts ? [actor(file('1'),742,892)] : [0,1].map(i=>actor(file(String(i)),960,892));
const masks=[meta.names.map(n=>n==='jaw'),
  meta.names.map((n,i)=>meta.groups[i][0]==='Face'&&!/^(ear|jawShadow)/.test(n)),null];
const samples=[];
function aperture(plane){
  return plane.getContext('2d').getImageData(0,0,plane.width,plane.height).data;
}
function eyeFrame(frame){
  const row=[];
  text(meta.label+'    /    가려진 눈 추적',47,57,36);
  text('앞머리 밖으로 보이는 눈의 면적',1870,57,26,soft,'right');
  for(const [j,view] of meta.inspection.entries()){
    const [cx,cy]=view.track[frame],side=view.side;
    const drawMask=fn=>actors[j].draw(640/(1.22*unit),cx,cy,null,fn&&view.names.map(fn));
    const eye=aperture(drawMask(n=>n==='white'+side));
    const hair=aperture(drawMask(n=>n.startsWith('FrontHair')));
    let total=0,visible=0;
    for(let k=3;k<eye.length;k+=4){
      total+=eye[k]; visible+=eye[k]*(1-hair[k]/255);
    }
    const share=frames[frame][`ParamEye${side}Open`]<.65 || !total ? null : Math.round(1000*visible/total)/10;
    row.push(share);
    const left=j*640,tag=j?'수정 후':'기존';
    box(left,121,640,772,paper); c.drawImage(drawMask(null),left,121);
    text(tag+'   v'+version[j],left+36,954,32,j?accent:light);
    text(share===null?'깜빡임':share.toFixed(1)+'%',left+601,954,35,j?accent:light,'right');
    box(left+36,1006,565,8,'#34465b');
    if(share!==null)box(left+36,1006,5.65*share,8,j?accent:soft);
    if(j){
      box(1280,121,640,772,paper);
      c.drawImage(drawMask(n=>!n.startsWith('FrontHair')&&!/^(fringeShadow|crownLight|FringeLining)/.test(n)),1280,121);
      text('v'+version[j]+'   앞머리 숨김',1317,954,32);
      text('같은 시점의 눈과 눈꺼풀',1317,1009,25,soft);
    }
  }
  for(const x of [638,1278])box(x,121,4,772,ink);
  samples.push({seconds:frame/30,before:row[0],after:row[1]});
}
function draw(frame){
  const f=frames[frame],t=frame/30;
  box(0,0,W,H,ink);
  if(eyeMode){
    eyeFrame(frame);
  }else if(meta.face){
    text(meta.label+'    /    얼굴 파츠 합성 순서',52,51,36);
    text('동일한 시점의 실제 메시',1870,51,25,soft,'right');
    for(let i=0;i<3;i++){
      const left=i*640;
      box(left,109,640,852,paper);
      const image=actors[0].draw(640/(3.22*unit),x,y,null,masks[i]);
      c.drawImage(image,left,109);
      if(i)box(left-2,109,4,852,ink);
      text('0'+(i+1),left+35,1016,32,accent);
      text(['얼굴 바탕','눈 · 눈썹 · 코 · 입 추가','머리카락과 나머지 파츠 합성'][i],left+103,1016,29);
    }
  }else if(!parts){
    const lo=(meta.previous.face_atlas_px||detail.face_base_px).join(' × '),hi=detail.face_atlas_px.join(' × ');
    for(let i=0;i<2;i++){
      const left=i*960;
      box(left,100,960,892,paper);
      text((i?'수정 후':'기존')+'   v'+version[i],left+50,50,37,i?accent:light);
      const tag=version[i]>=19 ? '원화 머릿결 복원' : version[i]>=18 ? '머리카락 윤곽과 가림 보정'
        : version[i]>=17 ? '파츠별 독립 복원' : '얼굴 텍스처';
      text(tag+'   '+(i?hi:lo)+' px',left+907,50,27,soft,'right');
      const view=meta.fringe ? 2.45 : 4.20;
      c.drawImage(actors[i].draw(892/(view*unit),x,y),left,100);
    }
    box(958,100,4,892,ink);
    text(meta.label,50,1033,30);
    text(meta.fringe?'앞머리 확대':t<3.33?'좌우 회전':t<5.66?'고개 기울이기':'위아래 회전',960,1033,29,accent,'center');
    text('같은 원화  ·  같은 동작  ·  흔들림 60',1870,1033,25,soft,'right');
  }else{
    text(meta.label+'     /     깊이별 머리카락 분리',42,50,36);
    text('실제 모델의 메시를 그룹별로 표시',1877,50,26,soft,'right');
    box(0,100,742,892,paper);
    c.drawImage(actors[0].draw(892/(4.6*unit),x,y),0,100);
    const cols=4,rows=Math.ceil((order.length+1)/cols);
    const w=292,h=Math.floor(892/rows),hh=h-50;
    const s=Math.min(w,hh)/(5.4*unit);
    for(let i=0;i<order.length;i++){
      const n=order[i],col=i%cols,row=Math.floor(i/cols);
      const l=752+col*w,t=100+row*h;
      const view=actors[0].draw(s,x,y+.25*unit,null,flags[i]);
      c.save();c.beginPath();c.rect(l,t,w-5,hh);c.clip();
      box(l,t,w-5,hh,'#d2dce3');c.drawImage(view,l+(w-5-view.width)/2,t+(hh-view.height)/2);c.restore();
      text(String(i+1).padStart(2,'0'),l+10,t+hh+24,20,accent);
      text(names[n],l+54,t+hh+24,23);
    }
    text('합성 결과',40,1034,28);
    text('깊이 그룹 '+bands.length+'개     /     같은 시점의 레이어',754,1034,27,accent);
    text('좌우 '+Math.round(f.ParamAngleX)+'°     상하 '+Math.round(f.ParamAngleY)+'°',1873,1034,24,soft,'right');
  }
  box(0,1074,W*(frame+1)/frames.length,6,accent);
}
async function main(){
  const encoder=encoderFor(ffmpeg,movie,W,H,30,15);
  for(let i=0;i<frames.length;i++){
    draw(i);
    if(i===(meta.fringe?0:111))fs.writeFileSync(movie.replace(/\.mp4$/,'.png'),canvas.toBuffer('image/png'));
    await encoder.write(c);
  }
  for(const a of actors)a.close();
  await encoder.finish();
  if(eyeMode)fs.writeFileSync(movie.replace(/\.mp4$/,'.json'),
    JSON.stringify({side:meta.inspection[0].side,version,samples},null,2));
}
main().catch(err=>{console.error(err);process.exit(1)});
