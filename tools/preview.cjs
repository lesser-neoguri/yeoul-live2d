// Deterministic offline demo. Uses the same motion and textures as index.html.
const {createCanvas}=require('@napi-rs/canvas');
const {spawn}=require('node:child_process'),{once}=require('node:events'),fs=require('node:fs');
const load=require('./load.cjs');
require('../web/scene.js');
(async()=>{
 const w=960,h=1200, fps=30;
 const {model,canvas,motion}=await load(w,h);
 const layer=createCanvas(w,h), bg=layer.getContext('2d');
 YeScene.field(bg,w,h);
 const plate=createCanvas(w,h),ctx=plate.getContext('2d');
 const view={scale:h/1205,dx:w/2-512*h/1205,dy:-.014*h};
 let video;
 if(!process.argv.includes('--still')){
   video=spawn(process.env.FFMPEG||'ffmpeg',['-hide_banner','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-s',w+'x'+h,'-pix_fmt','rgba','-r',''+fps,'-i','-','-an','-c:v','libx264','-threads','4','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','Yeoul.mp4'],{stdio:['pipe','inherit','inherit']});
 }
 const cues=[[0,0],[4.53,2],[5.82,0],[6.27,3],[7.22,4],[8.12,1],[9.38,0]];
 let next=0;
 for(let i=0;i<(video?fps*10:15);i++){
   const t=i/fps;
   if(next<cues.length&&t>=cues[next][0])motion.choose(cues[next++][1]);
   const amplitude=Math.sin((t-6)*Math.PI/4)**2;
   const pointer=YeMotion.preview(t)||{x:.55*Math.sin((t-6)*2.75)*amplitude,
     y:.6*Math.cos((t-6)*3.3)*amplitude,age:0};
   let e;
   for(let k=0;k<2;k++)e=motion.frame(1/(fps*2),{pointer});
   model.draw(e,view);
   ctx.drawImage(layer,0,0);YeScene.drift(ctx,w,h,t);ctx.drawImage(canvas,0,0);
   if(i===6) fs.writeFileSync('Yeoul.png',plate.toBuffer('image/png'));
   if(video&&!video.stdin.write(Buffer.from(ctx.getImageData(0,0,w,h).data.buffer)))await once(video.stdin,'drain');
 }
 if(video){video.stdin.end();const [code]=await once(video,'close');if(code)throw Error('ffmpeg exited '+code)}
})();
