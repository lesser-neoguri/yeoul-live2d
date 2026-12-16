// Bake optional, art-directed SVG regions into registered Cubism part textures.
// The base PSD is inferred from the underpaint. Extra cuts come only from the dressed plate.
'use strict';
const fs=require('node:fs'),path=require('node:path');
const {createCanvas,loadImage,Path2D}=require('@napi-rs/canvas');
async function main(){
  const [source,layout,target,underpaint,alternate]=process.argv.slice(2);
  const spec=JSON.parse(fs.readFileSync(layout,'utf8')),img=await loadImage(source);
  const [w,h]=spec.size;
  if(img.width!==w||img.height!==h)throw Error('The region layout and dressed canvas must match');
  const out={size:spec.size,joints:spec.joints,parts:[]};
  fs.mkdirSync(target,{recursive:true});
  const base=underpaint?await loadImage(underpaint):img;
  const rest=alternate?await loadImage(alternate):null;
  if(base.width!==w||base.height!==h)throw Error('Underpaint canvas must match');
  for(const [name,group,anchor,region,child,transform] of spec.parts){
    if(!/^[A-Za-z][A-Za-z0-9]*$/.test(name))throw Error('Bad mesh name');
    const canvas=createCanvas(w,h),ctx=canvas.getContext('2d');
    if(transform)ctx.transform(...transform);
    ctx.clip(new Path2D(region));
    const art=child==='base'?base:child==='rest'?rest:img;
    if(!art||art.width!==w||art.height!==h)throw Error('Missing or misaligned '+child);
    ctx.drawImage(art,0,0);
    fs.writeFileSync(path.join(target,name+'.png'),canvas.toBuffer('image/png'));
    out.parts.push({name,group,anchor});
  }
  fs.writeFileSync(path.join(target,'manifest.json'),JSON.stringify(out,null,2));
}
main().catch(e=>{console.error(e);process.exitCode=1});
