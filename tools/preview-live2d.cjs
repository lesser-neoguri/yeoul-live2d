// Single portrait loop. Python has already evaluated each pose and fitted
// a fixed camera to the moving head. No model-specific coordinates here.
const fs = require('node:fs');
const path = require('node:path');
const {createCanvas,GlobalFonts} = require('@napi-rs/canvas');
const {actor,encoderFor} = require('./live2d-video.cjs');
require('../web/scene.js');

// Keep the backdrop, captions and encoder common to both renderers.
// Frames from the local CUDA rasterizer are unassociated RGBA.
function streamedModel(w,h) {
  const input=process.stdin[Symbol.asyncIterator]();
  const surface=createCanvas(w,h),ctx=surface.getContext('2d');
  const frame=ctx.createImageData(w,h);
  let data=Buffer.alloc(0);
  return {
    async draw(){
      let offset=0;
      while(offset<frame.data.length){
        if(!data.length){
          const chunk=await input.next();
          if(chunk.done)throw Error('Truncated RGBA stream');
          data=chunk.value;
        }
        const n=Math.min(data.length,frame.data.length-offset);
        frame.data.set(data.subarray(0,n),offset);
        offset+=n;
        data=data.subarray(n);
      }
      ctx.putImageData(frame,0,0);
      return surface;
    },
    close(){process.stdin.destroy()}
  };
}

async function main(){
  const directory=process.argv[2];
  const {width:w,height:h,camera,fps,frames,ffmpeg,output,labels=[],ratio=1} =
    JSON.parse(fs.readFileSync(path.join(directory,'info.json'),'utf8'));
  if(labels.length)GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf','MalgunBd');
  const model=process.argv[3]==='--rgba'?streamedModel(w,h):actor(path.join(directory,'model'),w,h);
  const ctx=createCanvas(w,h).getContext('2d');
  const backdrop=createCanvas(w,h);
  YeScene.field(backdrop.getContext('2d'),w,h);
  const encoder=encoderFor(ffmpeg,output,w,h,fps,16);
  try{
    for(let i=0;i<frames;i++){
      const phase=2*Math.PI*i/frames;
      ctx.drawImage(backdrop,0,0);
      for(const [x,y,r,k] of [[.095,.22,12,0],[.89,.14,8,1],[.9,.77,11,2],[.07,.58,9,4]]){
        const s=Math.sin(phase*2+k);
        YeScene.sparkle(ctx,x*w,y*h+6*ratio*s,ratio*r*(1+.3*s),'#fffdf6');
      }
      ctx.drawImage(await model.draw(...camera),0,0);
      if(labels.length){
        ctx.save();ctx.scale(ratio,ratio);
        const width=w/ratio,height=h/ratio;
        const n=Math.floor(i*labels.length/frames),label=labels[n];
        ctx.fillStyle='#fffaf6';ctx.fillRect(0,height-84,width,84);
        ctx.fillStyle='#b64d66';ctx.fillRect(0,height-84,width*(i+1)/frames,4);
        ctx.textBaseline='middle';ctx.font='bold 26px MalgunBd';ctx.textAlign='left';
        ctx.fillText(String(n+1).padStart(2,'0')+' / '+labels.length,55,height-40);
        ctx.fillStyle='#412a34';ctx.font='bold 34px MalgunBd';ctx.textAlign='center';
        ctx.fillText(label.label,width/2,height-40);
        ctx.fillStyle='#925469';ctx.font='bold 26px MalgunBd';ctx.textAlign='right';
        ctx.fillText(label.key,width-55,height-40);
        ctx.restore();
      }
      await encoder.write(ctx);
    }
  }finally{
    model.close();
    await encoder.finish();
  }
}

main().catch(error=>{console.error(error);process.exitCode=1});
