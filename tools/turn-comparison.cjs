// Run from the project root with a snapshot containing JS, atlas.json and Yeoul/.
// YEOUL_BEFORE=/path/to/v3 FFMPEG=/path/to/ffmpeg node tools/turn-comparison.cjs [output.mp4]
const {createCanvas, loadImage, GlobalFonts} = require('@napi-rs/canvas');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {existsSync} = require('node:fs');
const {resolve} = require('node:path');
require('../web/software.js');
require('../web/scene.js');

const previous = process.env.YEOUL_BEFORE || process.env.YEOUL_V2;
if (!previous) throw new Error('Set YEOUL_BEFORE to the previous model source folder.');
const snapshot = resolve(previous);
const ffmpeg = process.env.FFMPEG || 'ffmpeg';
const output = process.argv[2] || 'Yeoul-head-turn.mp4';
const font = '/System/Library/Fonts/AppleSDGothicNeo.ttc';
if (existsSync(font)) GlobalFonts.registerFromPath(font, 'SD');

const w = 800, h = 960, fps = 30, duration = 9.5;
const view = {scale: .816, dx: w / 2 - 512 * .816, dy: 56};
const video = createCanvas(w*2,h), ctx = video.getContext('2d');

// Finish building the reference before loading the new model's globals.
async function reference() {
  const map = require(snapshot+(existsSync(snapshot+'/native/atlas.json')?'/native/atlas.json':'/atlas.json'));
  const atlas = createCanvas(map.size, map.size);
  const img = await loadImage(snapshot+'/Yeoul/Yeoul.'+map.size+'/texture_00.png');
  atlas.getContext('2d').drawImage(img, 0, 0);
  const scripts = existsSync(snapshot+'/web/rig.js') ? snapshot+'/web' : snapshot;
  if (existsSync(scripts+'/hair.js')) require(scripts+'/hair.js');
  for (const name of ['face','motion','rig']) require(scripts+'/'+name+'.js');
  const canvas = createCanvas(w,h);
  return {canvas, model:new YeModel(canvas,atlas,map.placed,createCanvas,true)};
}

function track(t, keys) {
  let [start,a] = keys[0];
  for (const [end,b] of keys.slice(1)) {
    if (t <= end) return a + (b-a) * (.5 - .5*Math.cos(Math.PI*(t-start)/(end-start)));
    start = end; a = b;
  }
  return a;
}
// The two faces receive exactly the same normalized yaw, pitch and expression.
// Pause at the halves and endpoints, then sweep once without a midpoint stop.
const turn = [[0,0],[.42,0],[1.12,-.5],[1.38,-.5],[2.06,-1],[2.78,-1],
  [3.77,0],[4.12,0],[4.81,.5],[5.07,.5],[5.75,1],[6.47,1],[8.05,-1],[8.27,-1],[9.2,0]];
const nod = [[0,0],[1.48,0],[2.15,.2],[2.64,.2],[3.65,0],[4.95,0],[5.8,-.19],[6.29,-.19],[7.9,.1],[9.2,0]];
function pose(motion,t) {
  const x = track(t,turn), y = track(t,nod);
  let e;
  for (let i=0;i<2;i++) e = motion.frame(1/(fps*2),{pointer:{x,y,age:0}});
  const blink = track(t,[[0,1],[.5,1],[.575,0],[.61,0],[.72,1],[3.2,1],[3.29,0],[3.33,0],
    [3.44,1],[6.83,1],[6.91,0],[6.95,0],[7.07,1]]);
  return {...e,turn:x,nod:y,sway:x*.68,roll:0,eyeL:blink,eyeR:blink};
}

function pill(x,y,width,height,color) {
  ctx.save();
  ctx.shadowColor='#82352220'; ctx.shadowBlur=15; ctx.shadowOffsetY=4;
  ctx.fillStyle=color; ctx.beginPath(); ctx.roundRect(x-width/2,y-height/2,width,height,height/2);
  ctx.fill(); ctx.restore();
}
function text(label,x,y,px,color) {
  ctx.font='bold '+px+'px "Apple SD Gothic Neo", SD, sans-serif';
  ctx.textAlign='center'; ctx.textBaseline='middle'; ctx.fillStyle=color;
  ctx.fillText(label,x,y+px*.095);
}
function heading(x,after) {
  const y = 51;
  pill(x,y,after?154:121,54,after?'#a24c3e':'#fffaf5');
  YeScene.flower(ctx,x-(after?47:32),y,12,.2,1,'#fff8e6',!after);
  text(after?'수정 후':'이전',x+16,y,28,after?'#fffaf3':'#754a3e');
}
function circle(x,y,r,color) {
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
}
function gauge(x) {
  const y=h-57, r=122;
  pill(w,y,464,62,'#fffaf4');
  text('왼쪽',w-176,y,23,x<-.1?'#a24838':'#947066');
  text('오른쪽',w+176,y,23,x>.1?'#a24838':'#947066');
  ctx.lineCap='round';ctx.lineWidth=4;
  ctx.strokeStyle='#e9d2c5';ctx.beginPath();ctx.moveTo(w-r,y);ctx.lineTo(w+r,y);ctx.stroke();
  for(const n of [-1,-.5,0,.5,1]) circle(w+n*r,y,n===0?6:4,'#d5a998');
  ctx.strokeStyle='#cb7360';ctx.beginPath();ctx.moveTo(w,y);ctx.lineTo(w+x*r,y);ctx.stroke();
  circle(w+x*r,y,14,'#fffaf3');circle(w+x*r,y,11,'#b95544');
  YeScene.sparkle(ctx,w+x*r,y,7,'#fffaf3');
}
(async()=>{
  const before = await reference();
  const after = await require('./load.cjs')(w,h);
  const bg = createCanvas(w,h);
  YeScene.field(bg.getContext('2d'),w,h);
  const encoder = spawn(ffmpeg,['-hide_banner','-loglevel','error','-y','-f','rawvideo',
    '-s',2*w+'x'+h,'-pix_fmt','rgba','-r',String(fps),'-i','-','-an','-c:v','libx264',
    '-threads','4','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',
    output],{stdio:['pipe','inherit','inherit']});
  const done = once(encoder,'close');
  try {
    for(let i=0;i<fps*duration;i++){
      const e=pose(after.motion,i/fps);
      for(const [j,{canvas,model}] of [before,after].entries()) {
        model.draw(e,view);
        ctx.drawImage(bg,j*w,0);ctx.drawImage(canvas,j*w,0);
        heading((j+.5)*w,j===1);
      }
      ctx.fillStyle='#fffaf4';ctx.fillRect(w-1.5,0,3,h);
      gauge(e.turn);
      const rgba=Buffer.from(ctx.getImageData(0,0,w*2,h).data.buffer);
      if(!encoder.stdin.write(rgba)) await once(encoder.stdin,'drain');
    }
  } finally { encoder.stdin.end(); }
  const [code]=await done;
  if(code) throw Error('ffmpeg exited with code '+code);
})().catch(err=>{console.error(err);process.exitCode=1});
