// Photoshop-compatible registered source artwork. Clipped pupils follow the
// corresponding visible white layer; alternate eye and mouth poses start hidden.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {initializeCanvas,writePsdBuffer,readPsd}=require('ag-psd');
const {createCanvas,loadImage}=require('@napi-rs/canvas');
initializeCanvas(createCanvas);
require('../web/hair.js');
const width=1024,height=1612;
const parts=['nape','body','shadow','earL','earR','jaw','cheeks','blush','browL','browR','whiteL','irisL','lashL','blinkL','whiteR','irisR','lashR','blinkR','nose','mouth','mouthOpen',...YeHair.front];
(async()=>{
 const composite=createCanvas(width,height), g=composite.getContext('2d');
 const children=[];
 for(const name of parts){
   const image=await loadImage('layers/'+name+'.png');
   assert.deepEqual([image.width,image.height],[width,height],name+' lost registration');
   const hidden=['blinkL','blinkR','blush','mouthOpen'].includes(name);
   const clipping=name.startsWith('iris')||name==='shadow';
   const layer=createCanvas(width,height);
   layer.getContext('2d').drawImage(image,0,0);
   children.push({name,canvas:layer,hidden,clipping});
   if(name==='shadow'){
     const torso=createCanvas(width,height),t=torso.getContext('2d');
     t.drawImage(children.at(-2).canvas,0,0);
     t.globalCompositeOperation='source-atop';t.drawImage(image,0,0);
     g.drawImage(torso,0,0);
   }else if(name!=='body'&&!hidden&&!clipping&&!name.startsWith('white')&&!name.startsWith('lash'))g.drawImage(image,0,0);
   if(name.startsWith('lash'))g.drawImage(await loadImage('layers/eye'+name.at(-1)+'.png'),0,0);
 }
 const front=Object.fromEntries(children.splice(-YeHair.front.length).map(layer=>[layer.name,layer]));
 const group=(name,...children)=>({name,children,opened:true});
 children.push(group('머리카락',front.crown,
     group('바깥 웨이브',front.sideL,front.sideR),
     group('볼 옆머리',front.lockL,front.lockR),
     group('앞머리',front.fringeL,front.fringeC,front.fringeR),
     front.forelock,front.curl),front.pin);
 const buf=writePsdBuffer({width,height,canvas:composite,children},{trimImageData:true,noBackground:true});
 const check=readPsd(buf,{useImageData:true});
 assert.equal(check.width,width);assert.equal(check.height,height);
 const flatten=c=>c.children?c.children.flatMap(flatten):[c];
 const leaves=flatten(check);
 assert.deepEqual(leaves.map(c=>c.name),parts);
 assert.deepEqual(leaves.filter(c=>c.clipping).map(c=>c.name),['shadow','irisL','irisR']);
 assert.equal(leaves.filter(c=>c.hidden).length,4);
 assert(leaves.every(c=>c.imageData && c.imageData.data.length>0));
 fs.writeFileSync('Yeoul.psd',buf);
 console.log('Verified',leaves.length,'PSD layers, 2 iris masks, a clipped chin shadow and 4 hidden alternatives.');
})();
