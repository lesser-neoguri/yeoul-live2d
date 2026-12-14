// node tools/hair-sheet.cjs [output.png] [layers-directory]
// Each large cutout is fitted independently. The small location maps all
// share one scale, registration and orientation (viewer left/right).
const {createCanvas, loadImage, GlobalFonts} = require('@napi-rs/canvas');
const {existsSync, writeFileSync} = require('node:fs');
const {resolve} = require('node:path');
require('../web/scene.js');

const project = resolve(__dirname, '..');
const output = process.argv[2] || resolve(project, 'Yeoul-hair.png');
const layers = process.argv[3] || resolve(project, 'layers');
const font = '/System/Library/Fonts/AppleSDGothicNeo.ttc';
if (existsSync(font)) GlobalFonts.registerFromPath(font, 'SD');

const parts = [
  ['nape', '뒷머리'], ['crown', '정수리'],
  ['sideL', '왼쪽 웨이브'], ['sideR', '오른쪽 웨이브'],
  ['lockL', '왼쪽 옆머리'], ['lockR', '오른쪽 옆머리'],
  ['fringeL', '왼쪽 앞머리'], ['fringeC', '가운데 앞머리'],
  ['fringeR', '오른쪽 앞머리'], ['forelock', '가르마 웨이브'],
  ['curl', '삐침머리'], ['pin', '꽃과 머리핀'],
];
const w = 1920, h = 1660, margin = 64, top = 160;
const column = (w - 2 * margin) / 4, row = 484;
const sheet = createCanvas(w,h);
const ctx = sheet.getContext('2d');
const korean = '"Apple SD Gothic Neo", SD, "Noto Sans KR", sans-serif';

function text(s,x,y,size,ink,align='left',family=korean,weight=700) {
  ctx.fillStyle=ink;
  ctx.textAlign=align;
  ctx.textBaseline='alphabetic';
  ctx.font=weight+' '+size+'px '+family;
  ctx.fillText(s,x,y);
}

function page() {
  const wash=ctx.createLinearGradient(0,0,0,h);
  wash.addColorStop(0,'#ffe5d2'); wash.addColorStop(.29,'#fff2e6'); wash.addColorStop(1,'#ffdec9');
  ctx.fillStyle=wash; ctx.fillRect(0,0,w,h);
  ctx.fillStyle='#fffaf2';
  ctx.beginPath(); ctx.roundRect(32,top,w-64,h-top-32,42); ctx.fill();
  YeScene.flower(ctx,102,82,43,-.25,1,'#fffaf2',true);
  YeScene.sparkle(ctx,145,52,13,'#fffef5');
  text('여울의 헤어 레이어',170,108,66,'#613a34');
  text('머리카락 11개  ·  장식 1개',w-margin-12,98,36,'#904e42','right');

  ctx.strokeStyle='#efd8c8'; ctx.lineWidth=2;
  ctx.beginPath();
  for(let i=1;i<4;i++) {
    const x=margin+column*i;
    ctx.moveTo(x,top+32);ctx.lineTo(x,h-64);
  }
  for(let j=1;j<3;j++) {
    const y=top+row*j;
    ctx.moveTo(margin,y);ctx.lineTo(w-margin,y);
  }
  ctx.stroke();
  for(let i=1;i<4;i++) for(let j=1;j<3;j++){
    const x=margin+column*i, y=top+row*j;
    ctx.fillStyle='#fffaf2'; ctx.fillRect(x-13,y-13,26,26);
    YeScene.sparkle(ctx,x,y,13,'#edb292');
  }
}

async function cutout([name,label]) {
  const image=await loadImage(resolve(layers,name+'.png'));
  const {width,height}=image;
  if(width!==1024 || height!==1612) throw Error(name+' must use the registered 1024 × 1612 canvas');
  const tmp=createCanvas(width,height).getContext('2d');
  tmp.drawImage(image,0,0);
  const px=tmp.getImageData(0,0,width,height).data;
  let l=width,t=height,r=-1,b=-1;
  // Ignore almost invisible edge noise and restore a small antialiasing gutter.
  for(let y=0,i=3;y<height;y++) for(let x=0;x<width;x++,i+=4) {
    if(px[i]<8) continue;
    l=Math.min(l,x); r=Math.max(r,x); t=Math.min(t,y); b=y;
  }
  if(r<0) throw Error('Empty hair layer: '+name);
  l=Math.max(0,l-3); t=Math.max(0,t-3);
  return {name,label,image,l,t,w:Math.min(width,r+4)-l,h:Math.min(height,b+4)-t};
}

function tint(images,box,fill) {
  const mask=createCanvas(376,376), g=mask.getContext('2d');
  g.imageSmoothingQuality='high';
  for(const {image} of images) g.drawImage(image,...box,0,0,376,376);
  g.globalCompositeOperation='source-in'; g.fillStyle=fill; g.fillRect(0,0,376,376);
  return mask;
}

function panel(layer,i,map) {
  const {name,label,image,l,t,w,h}=layer;
  const cx=margin+column*(i%4+.5), y=top+row*Math.floor(i/4);
  const scale=Math.min((column-60)/w,316/h,2.35);
  const dw=w*scale, dh=h*scale;
  ctx.imageSmoothingQuality='high';
  ctx.save();
  ctx.shadowColor='#8b40251d';ctx.shadowBlur=12;ctx.shadowOffsetY=7;
  ctx.drawImage(image,l,t,w,h,cx-dw/2,y+190-dh/2,dw,dh);
  ctx.restore();

  const x=cx-135;
  const {box,base}=map;
  ctx.drawImage(base,x,y+372,94,94);
  ctx.drawImage(tint([layer],box,'#c4523d'),x,y+372,94,94);
  text(label,x+112,y+412,30,'#593a32');
  text(name,x+113,y+448,24,'#9c6553','left','Menlo, monospace',400);
}

(async()=>{
  const items=[];
  for(const p of parts) items.push(await cutout(p));
  const l=Math.min(...items.map(p=>p.l)), t=Math.min(...items.map(p=>p.t));
  const r=Math.max(...items.map(p=>p.l+p.w)), b=Math.max(...items.map(p=>p.t+p.h));
  const side=Math.max(r-l,b-t);
  const box=[(l+r-side)/2,(t+b-side)/2,side,side];
  const map={base:tint(items,box,'#e7cfc0'),box};
  page();
  items.forEach((item,i)=>panel(item,i,map));
  writeFileSync(output,sheet.toBuffer('image/png'));
  console.log('Saved '+output+' ('+items.length+' layers)');
})().catch(error=>{ console.error(error); process.exitCode=1; });
