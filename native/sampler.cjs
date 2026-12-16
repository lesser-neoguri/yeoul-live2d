// The PNGs are straight-alpha. Integrate RGBA in premultiplied space for
// minification, including clipping stencils. Never mix transparent matte RGB.
function half(tex) {
  const {width:w,height:h,data:src}=tex
  const width=w>>1,height=h>>1,data=new Uint8ClampedArray(width*height*4)
  for(let y=0,k=0;y<height;y++)for(let x=0;x<width;x++,k+=4){
    const a=(2*y*w+2*x)*4,b=a+4,c=a+4*w,d=c+4
    const A=src[a+3],B=src[b+3],C=src[c+3],D=src[d+3],sum=A+B+C+D
    if(!sum)continue
    data[k+3]=sum*.25
    for(let i=0;i<3;i++)
      data[k+i]=(A*src[a+i]+B*src[b+i]+C*src[c+i]+D*src[d+i])/sum
  }
  return {width,height,data}
}

function pyramid(tex,maxLevel=3) {
  const levels=[tex]
  while(levels.length<=maxLevel&&tex.width>=2&&tex.height>=2&&
        !(tex.width%2||tex.height%2)){
    tex=half(tex)
    levels.push(tex)
  }
  return levels
}

// A continuous LOD avoids a sharpness change at every integer scale. Bias
// slightly toward line detail. The area ratio is constant on each triangle.
function level(area,levels) {
  return area<1.42?0:Math.min(levels.length-1,.5*Math.log2(area)-.25)
}

function tap(out,tex,u,v,step,gain) {
  const {data,width:w,height:h}=tex
  const x=Math.min(w-1,Math.max(0,(u+.5)*step-.5))
  const y=Math.min(h-1,Math.max(0,(v+.5)*step-.5))
  const ix=x|0,iy=y|0,fx=x-ix,fy=y-iy
  const tl=4*(iy*w+ix),tr=ix+1<w?tl+4:tl
  const bl=iy+1<h?tl+4*w:tl,br=bl+tr-tl
  const A=(1-fx)*(1-fy)*data[tl+3],B=fx*(1-fy)*data[tr+3]
  const C=(1-fx)*fy*data[bl+3],D=fx*fy*data[br+3]
  const sum=A+B+C+D
  if(!sum)return
  out[3]+=gain*sum
  for(let i=0;i<3;i++)out[i]+=gain*(A*data[tl+i]+B*data[tr+i]+C*data[bl+i]+D*data[br+i])
}

function sample(out,levels,lod,u,v) {
  out[0]=out[1]=out[2]=out[3]=0
  const i=lod|0,t=lod-i,step=1/(1<<i)
  tap(out,levels[i],u,v,step,1-t)
  if(t>0)tap(out,levels[i+1],u,v,step*.5,t)
  return out[3]
}

module.exports={pyramid,level,sample}
