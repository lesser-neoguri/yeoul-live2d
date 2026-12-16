// Side-by-side rig inspection. Both models use the same camera at every frame.
const fs = require('node:fs');
const path = require('node:path');
const {createCanvas,GlobalFonts} = require('@napi-rs/canvas');
const {actor,encoderFor} = require('./live2d-video.cjs');

async function main(){
  const dir=process.argv[2];
  const {cameras,fps,panels,ffmpeg,output}=JSON.parse(fs.readFileSync(path.join(dir,'info.json'),'utf8'));
  GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf','Malgun');
  const w=720,h=800,H=932;
  const models=panels.map((_,i)=>actor(path.join(dir,String(i)),w,h));
  const ctx=createCanvas(2*w,H).getContext('2d');
  const encode=encoderFor(ffmpeg,output,w*2,H,fps,16);
  ctx.textBaseline='middle';
  const labels=['이전 리깅','얼굴·깊이·골격 자동 분석'];
  const colors=['#594c68','#11736a'];
  try{
    for(let i=0;i<cameras.length;i++){
      ctx.fillStyle='#fffaf6';ctx.fillRect(0,0,2*w,H);
      for(let j=0;j<2;j++){
        const x=j*w;
        ctx.fillStyle=colors[j];ctx.font='bold 28px Malgun';ctx.textAlign='center';
        ctx.fillText(labels[j],x+w/2,34);
        ctx.fillRect(x,66,w,4);
        ctx.fillStyle='#f4efea';ctx.fillRect(x,70,w,h);
        ctx.drawImage(models[j].draw(...cameras[i]),x,70);
        ctx.font='bold 21px Malgun';ctx.fillStyle=colors[j];
        const text=panels[j].length?'볼과 손끝의 접점 오차   '+panels[j][i].toFixed(1)+' px':'동일한 동작 입력';
        ctx.fillText(text,x+w/2,H-32);
      }
      ctx.fillStyle='#ded8d4';ctx.fillRect(w-1,70,2,h);
      ctx.fillStyle='#229c91';ctx.fillRect(0,H-5,w*2*(i+1)/cameras.length,5);
      await encode.write(ctx);
    }
  } finally {
    models.forEach(m=>m.close());
    await encode.finish();
  }
}
main().catch(err=>{console.error(err);process.exitCode=1});
