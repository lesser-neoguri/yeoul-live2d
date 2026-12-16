// Video path for native/render.cjs's textured triangles. Render directly at
// the requested crop, reuse frame buffers and read Purism's packed floats.
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {PNG} = require('pngjs');
const {pyramid,level,sample}=require('../native/sampler.cjs');
const {createCanvas} = require('@napi-rs/canvas');
function actor(directory,w,h,palette=null,wire=null){
  const rig = JSON.parse(fs.readFileSync(path.join(directory,'stage.json'),'utf8'));
  const textures=rig.textures.map(src=>pyramid(PNG.sync.read(fs.readFileSync(src))));
  const pixel=new Float64Array(4);
  const len = rig.meshes.length;
  let start = len;
  for(const mesh of rig.meshes){
    const tex=(mesh.levels=textures[mesh.texture])[0];
    mesh.uv=Float32Array.from(mesh.uv.flatMap(([u,v])=>[u*tex.width-.5,(1-v)*tex.height-.5]));
    mesh.tri=Uint32Array.from(mesh.tri,x=>x*2);
    mesh.start=start;
    start+=mesh.uv.length;
  }
  const packet=Buffer.alloc((len+start)*4);
  const order=new Int32Array(packet.buffer,packet.byteOffset,len);
  const state=new Float32Array(packet.buffer,packet.byteOffset+len*4,start);
  const source=fs.openSync(path.join(directory,'poses.bin'),'r');
  const canvas=createCanvas(w,h),g=canvas.getContext('2d'),image=g.createImageData(w,h);
  const out=image.data, seen=new Uint16Array(w*h), vertices=new Float32Array(start);
  const visible=palette ? rig.meshes.filter((m,i)=>palette[i]) : rig.meshes;
  const stencil=new Map([...new Set(visible.flatMap(m=>m.masks))].map(i=>[i,new Uint8Array(w*h)]));
  let stamp=0;
  function raster(i,mask){
    const {levels,uv,tri,masks,inverted,start}=rig.meshes[i];
    const opacity=state[i], tint=palette?.[i], line=wire?.[i];
    if(palette && !mask && !tint)return;
    if(!mask && opacity<=0)return;
    if(mask)mask.fill(0);
    if(++stamp===65536){seen.fill(0);stamp=1}
    const p=vertices.subarray(start);
    for(let j=0;j<tri.length;j+=3){
      const a=tri[j],b=tri[j+1],c=tri[j+2];
      const ax=p[a],ay=p[a+1],bx=p[b],by=p[b+1],cx=p[c],cy=p[c+1];
      const x0=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),x1=Math.min(w-1,Math.floor(Math.max(ax,bx,cx)));
      const y0=Math.max(0,Math.ceil(Math.min(ay,by,cy))),y1=Math.min(h-1,Math.floor(Math.max(ay,by,cy)));
      if(y0>y1||x0>x1)continue;
      const inv=1/((by-cy)*(ax-cx)+(cx-bx)*(ay-cy));
      if(!Number.isFinite(inv))continue;
      const uvArea=(uv[b]-uv[a])*(uv[c+1]-uv[a+1])-(uv[c]-uv[a])*(uv[b+1]-uv[a+1]);
      const lod=level(Math.abs(uvArea*inv),levels);
      // Screen-space altitudes convert barycentric weights to edge distance.
      // Shade before compositing so hair in front hides the mesh behind it.
      const area=line?Math.abs(1/inv):0;
      const ha=line?area/Math.hypot(bx-cx,by-cy):0;
      const hb=line?area/Math.hypot(cx-ax,cy-ay):0;
      const hc=line?area/Math.hypot(ax-bx,ay-by):0;
      for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
        const k=x+y*w;
        if(seen[k]===stamp)continue;
        const r=((by-cy)*(x-cx)+(cx-bx)*(y-cy))*inv;
        const s=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))*inv,t=1-r-s;
        if(r< -1e-7||s< -1e-7||t< -1e-7)continue;
        seen[k]=stamp;
        const u=uv[a]*r+uv[b]*s+uv[c]*t,v=uv[a+1]*r+uv[b+1]*s+uv[c+1]*t;
        const alpha=sample(pixel,levels,lod,u,v);
        if(alpha<.001)continue;
        if(mask){mask[k]=Math.round(alpha);continue}
        let weight=opacity;
        if(masks.length){
          let uncovered=1;
          for(const id of masks)uncovered*=1-stencil.get(id)[k]/255;
          weight*=inverted?uncovered:1-uncovered;
        }
        if(!weight)continue;
        const o=4*k,under=out[o+3]*(1-weight*alpha/255),sum=weight*alpha+under;
        const edge=line?Math.min(1,Math.max(0,1.28-Math.min(ha*r,hb*s,hc*t))):0;
        for(let ch=0;ch<3;ch++){
          const src=pixel[ch];
          const color=line ? (.59-.44*edge)*src+(.09+.76*edge)*line[ch]*alpha
                           : tint ? .28*src+.72*tint[ch]*alpha : src;
          out[o+ch]=(color*weight+under*out[o+ch])/sum;
        }
        out[o+3]=sum;
      }
    }
  }
  return {
    size:rig.size,
    draw(scale,centerX,centerY,inspect,include){
      if(fs.readSync(source,packet)!==packet.length)throw Error('Incomplete pose');
      const dx=w/2+(rig.origin[0]-centerX)*scale-.5;
      const dy=h/2+(rig.origin[1]-centerY)*scale-.5;
      const factor=scale*rig.ppu;
      for(let i=len;i<state.length;i+=2){
        vertices[i]=dx+factor*state[i];
        vertices[i+1]=dy-factor*state[i+1];
      }
      out.fill(0);
      for(const [i,mask] of stencil)raster(i,mask);
      for(const i of order)if(!include||include[i])raster(i,null);
      if(inspect)inspect(rig.meshes,vertices,state);
      g.putImageData(image,0,0);
      return canvas;
    },
    close(){fs.closeSync(source)}
  }
}

function encoderFor(ffmpeg,output,W,H,fps,crf=16){
  const encoder=spawn(ffmpeg,['-hide_banner','-loglevel','error','-n','-f','rawvideo','-s',W+'x'+H,
      '-pix_fmt','rgba','-r',String(fps),'-i','pipe:0','-an',
      '-vf','scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p',
      '-colorspace','bt709','-c:v','libx264','-threads','3','-preset','veryfast','-crf',String(crf),
      '-movflags','+faststart',output],{stdio:['pipe','inherit','inherit'],windowsHide:true});
  const done=once(encoder,'close');
  return {
    async write(context){
      const data=context.getImageData(0,0,W,H).data;
      if(!encoder.stdin.write(Buffer.from(data.buffer)))await once(encoder.stdin,'drain');
    },
    async finish(){
      encoder.stdin.end();
      const [status]=await done;
      if(status!==0)throw Error('FFmpeg exit '+status);
      console.log('Saved',output,fs.statSync(output).size,'bytes');
    }
  };
}

module.exports={actor,encoderFor};
