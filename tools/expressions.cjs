const {createCanvas}=require('@napi-rs/canvas');
const fs=require('node:fs'), load=require('./load.cjs');
(async()=>{
 const sheet=createCanvas(1500,1080),d=sheet.getContext('2d');
 const {canvas,model,motion}=await load(500,540);
 d.fillStyle='#fff1df';d.fillRect(0,0,1500,1080);
 for(let k=0;k<6;k++) {
   const id=k%5;
   motion.choose(id);
   let e;
   for(let i=0;i<60;i++) e=motion.frame(1/60,{pointer:{age:0,x:k===5?-.96:0,y:k===5?.84:0}});
   const v={scale:.51,dx:250-.51*512,dy:-13};
   model.draw(e,v);d.drawImage(canvas,k%3*500,Math.floor(k/3)*540);
   if(k<5){
     const icon=createCanvas(210,210),g=icon.getContext('2d');
     const center=model.meshes.find(m=>m.name==='face'),index=Array.from(center.base).findIndex((x,i)=>i%4===0&&Math.abs(x-525)<7&&Math.abs(center.base[i+1]-538)<7);
     const x=center.vertices[index]*v.scale+v.dx, y=center.vertices[index+1]*v.scale+v.dy;
     g.drawImage(canvas,x-146,y-169,287,287,0,0,210,210);
     fs.writeFileSync('art/mood'+k+'.png',icon.toBuffer('image/png'));
   }
 }
 fs.writeFileSync(require('node:os').tmpdir()+'/ye-webtest.png',sheet.toBuffer('image/png'));
})();
