// Two-column CPU renderer and frame proof for compare-volume.py.
const fs = require('node:fs');
const path = require('node:path');
const {createCanvas,GlobalFonts} = require('@napi-rs/canvas');
const {actor,encoderFor} = require('./live2d-video.cjs');

const temp=process.argv[2];
const {fps,count,width:w,height:h,frames,camera,title,poses,output,ffmpeg,stills,versions,performance,layers=[]} =
  JSON.parse(fs.readFileSync(path.join(temp,'info.json'),'utf8'));
const W=2*w, top=88, H=top+h+76;
const ink='#173637', teal='#09665c', muted='#5a716c', paper='#fffdf9';
for(const [file,name] of [['malgunbd.ttf','KR'],['consolab.ttf','Digits']]){
  const font=path.join(process.env.WINDIR||'C:/Windows','Fonts',file);
  if(fs.existsSync(font))GlobalFonts.registerFromPath(font,name);
}
const sheet=createCanvas(W,H), c=sheet.getContext('2d');
// Both panels use the same plain light background; nothing touches the hairline.
const bg=createCanvas(w,h), b=bg.getContext('2d');
const fill=b.createRadialGradient(w*.5,h*.42,0,w*.5,h*.42,h*.8);
fill.addColorStop(0,'#fffdf7');fill.addColorStop(1,'#f1e5dc');
b.fillStyle=fill;b.fillRect(0,0,w,h);

function text(value,x,y,size,color=ink,align='center',family='KR'){
  c.fillStyle=color;c.font=size+'px '+family;
  c.textAlign=align;c.textBaseline='middle';c.fillText(value,x,y);
}
function section(t){
  if(layers.length)return t<5.16?'좌우 이동  ·  오른쪽이 +':'상하 이동  ·  아래쪽이 +';
  if(performance){
    if(t<2.65)return '시선과 인사';
    if(t<3.78)return '가볍게 끄덕이기';
    if(t<7.36)return '시선을 따라 회전';
    return '미소와 눈 깜빡임';
  }
  if(t<.55 || t>=11.74)return '정면';
  if(t<5.16)return '좌우 회전';
  if(t<6.4)return '고개 숙이기';
  if(t<7.98)return '고개 들기';
  return '대각선 회전';
}
function degrees(angle){
  const v=Math.round(angle);
  return (v>0?'+':'')+v+'°';
}
function overlay(i,pose){
  const t=i/fps;
  c.fillStyle=paper;c.fillRect(0,0,W,top);c.fillRect(0,top+h,W,H-top-h);
  c.fillRect(w-2,top,4,h);
  text(title+(layers.length?'  ·  얼굴과 뒷머리':performance?'  ·  대화 동작 비교':'  ·  정수리와 뒷머리'),38,39,29,ink,'left');
  text(section(t),w,39,30,teal);
  text(t.toFixed(2).padStart(5,'0')+' / '+(count/fps).toFixed(2),W-73,41,27,muted,'right','Digits');
  text('초',W-39,39,22,muted,'right');
  c.fillStyle='#dce6e2';c.fillRect(0,top-7,W,7);
  c.fillStyle=teal;c.fillRect(0,top-7,W*(i+1)/count,7);
  c.fillStyle=paper;
  for(const s of (layers.length?[5.16]:performance?[2.65,3.78,7.36]:[5.16,7.98]))c.fillRect(s*fps*W/count-2,top-7,4,7);
  const y=H-38;
  if(layers.length){
    for(const [j,layer] of layers.entries()){
      const x=w*j,axis=Number(t>=5.16);
      text(versions[j],x+61,y,32,j?teal:muted,'center','Digits');
      const shifts=layer.frames[i];
      for(const k of [0,1]){
        const delta=shifts[k][axis], label=k?'뒷머리':'얼굴', color=k?'#b44241':'#155e92';
        const left=x+170+302*k;
        text(label,left,y,26,color,'left');
        text((Math.round(delta)>0?'+':'')+Math.round(delta)+' px',left+221,y,28,color,'right','Digits');
      }
      // The two markers use a common zero on the measured axis. Keep the
      // other coordinate fixed to make a reversal easy to read.
      const cx=x+w/2,cy=top+h*.53;
      c.save();
      c.translate(cx,cy);
      if(axis)c.rotate(Math.PI/2);
      c.strokeStyle='#fffdfa';c.lineWidth=3;c.setLineDash([8,8]);
      c.beginPath();c.moveTo(0,-h*.35);c.lineTo(0,h*.33);c.stroke();c.setLineDash([]);
      for(const k of [1,0]){
        const amt=shifts[k][axis]*camera[0], row=k ? -h*(axis ? .24 : .30) : 0;
        c.strokeStyle=k?'#b44241':'#155e92';c.lineWidth=6;
        c.beginPath();c.moveTo(0,row);c.lineTo(amt,row);c.stroke();
        c.fillStyle=c.strokeStyle;c.strokeStyle='#fffdfa';c.lineWidth=3;
        c.beginPath();c.arc(amt,row,10,0,Math.PI*2);c.fill();c.stroke();
      }
      c.restore();
    }
    return;
  }
  for(const j of [0,1]){
    const x=w*(j+.5);
    c.fillStyle=j?teal:'#e1eae6';c.beginPath();c.roundRect(x-100,y-22,77,44,22);c.fill();
    text(versions[j],x-61,y,28,j?paper:ink,'center','Digits');
    text(j?'새 리깅':'기존 리깅',x-8,y-1,26,j?teal:ink,'left');
  }
  text('좌우',w-138,y-1,20,muted);text(degrees(pose.ParamAngleX),w-68,y,26,ink,'center','Digits');
  text('상하',w+47,y-1,20,muted);text(degrees(pose.ParamAngleY),w+118,y,26,ink,'center','Digits');
}

async function main(){
  const colors={face:[88,176,225],rear:[237,102,96]};
  const pair=['before','after'].map((tag,i)=>actor(path.join(temp,tag),w,h,
    layers[i]?.colors.map(key=>colors[key])));
  if(pair[0].size.some((v,i)=>v!==pair[1].size[i]))
    throw Error('Both rigs must use the same portrait canvas');
  const proof=stills?createCanvas(W,H*2):null;
  const encoder=stills?null:encoderFor(ffmpeg,output,W,H,fps,16);
  try{
    for(const [n,i] of frames.entries()){
      for(const [j,model] of pair.entries()){
        c.drawImage(bg,j*w,top);
        c.drawImage(model.draw(...camera),j*w,top);
      }
      overlay(i,poses[n]);
      if(stills)proof.getContext('2d').drawImage(sheet,n%2*w,Math.floor(n/2)*H/2,w,H/2);
      else await encoder.write(c);
      if(!stills && !(i%90))console.log(title,i+'/'+count);
    }
    if(stills)fs.writeFileSync(output,proof.toBuffer('image/png'),{flag:'wx'});
  }finally{
    for(const model of pair)model.close();
    if(encoder)await encoder.finish();
  }
}
main().catch(err=>{console.error(err);process.exitCode=1});
