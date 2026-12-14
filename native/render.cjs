// Small CPU texture renderer for checking the runtime's actual projected
// triangles and clipping, independent of the browser preview's animator.
const fs = require('node:fs')
const path = require('node:path')
const {PNG} = require('pngjs')
const {createCanvas,loadImage} = require('@napi-rs/canvas')
const rig = JSON.parse(fs.readFileSync(0,'utf8'))
const modelDir=path.resolve(__dirname,'../Yeoul')
const tex=PNG.sync.read(fs.readFileSync(path.join(modelDir,rig.texture)))
const w=1024,h=1612
function drawPose(pose) {
  const surface = new PNG({width:w,height:h})
  surface.data.fill(0)
  const out = surface.data, masks = new Map()
  const required = new Set(rig.meshes.flatMap(x=>x.masks))
  for(const i of rig.order) {
    const alpha=pose.opacity[i], points=pose.xy[i]
    const {masks:clip, uv, tri} = rig.meshes[i]
    const stencil = required.has(i) ? new Uint8Array(w*h) : null
    if(stencil) masks.set(i,stencil)
    if(alpha<=0)continue
    const vertices=points.map(([x,y],k)=>[512+x*1024,806-y*1024,
             uv[k][0]*tex.width-.5,(1-uv[k][1])*tex.height-.5])
    const touched = new Uint8Array(w*h)
    for(const [a,b,c] of tri) {
      const [ax,ay,au,av] = vertices[a], [bx,by,bu,bv]=vertices[b], [cx,cy,cu,cv]=vertices[c]
      const xmin=Math.max(0,Math.floor(Math.min(ax,bx,cx))),xmax=Math.min(w,Math.ceil(Math.max(ax,bx,cx)))
      const ymin=Math.max(0,Math.floor(Math.min(ay,by,cy))),ymax=Math.min(h,Math.ceil(Math.max(ay,by,cy)))
      const inv=1/((by-cy)*(ax-cx)+(cx-bx)*(ay-cy))
      for(let y=ymin;y<ymax;y++) for(let x=xmin;x<xmax;x++) {
        const k=x+y*w
        if(touched[k]) continue
        const r=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))*inv
        const s=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))*inv
        const t=1-r-s
        if(r< -1e-8||s< -1e-8||t< -1e-8)continue
        touched[k]=1
        const u=au*r+bu*s+cu*t, v=av*r+bv*s+cv*t
        const u0=Math.floor(u), v0=Math.floor(v)
        const du=u-u0,dv=v-v0
        let R=0,G=0,B=0,A=0
        for(let j=0;j<4;j++){
          const q=(u0+(j&1)+(v0+(j>>1))*tex.width)*4
          const wt=(j&1?du:1-du)*(j&2?dv:1-dv)*tex.data[q+3]/255
          A+=wt; R+=tex.data[q]*wt; G+=tex.data[q+1]*wt; B+=tex.data[q+2]*wt
        }
        if(!A) continue
        if(stencil)stencil[k]=Math.round(A*255)
        const aFactor=clip.length?alpha*masks.get(clip[0])[k]/255:alpha
        if(!aFactor)continue
        const bg=(1-A*aFactor)*out[k*4+3]/255
        const aOut=A*aFactor+bg
        out[k*4]=Math.round((R*aFactor+bg*out[k*4])/aOut)
        out[k*4+1]=Math.round((G*aFactor+bg*out[k*4+1])/aOut)
        out[k*4+2]=Math.round((B*aFactor+bg*out[k*4+2])/aOut)
        out[k*4+3]=Math.round(255*aOut)
      }
    }
  }
  return surface
}
async function run(){
  if(rig.seams) {
    // At zero roll this rectangle is always inside the silhouette. A hole
    // in the opaque interior indicates a seam between two moving pieces.
    let failures = 0
    for(const [i,pose] of rig.poses.entries()){
      const {data}=drawPose(pose)
      let count=0, first=''
      for(let y=245;y<625;y++) for(let x=260;x<755;x++) {
        if(data[4*(y*w+x)+3]>=125)continue
        if(!count)first='('+x+', '+y+')'
        count++
      }
      if(count) {
        failures++
        console.error('Pose',i,'has',count,'low-alpha pixels starting at',first)
      }
    }
    if(failures)throw Error('Interior gaps in '+failures+' poses')
    console.log('Interior alpha checks passed for',rig.poses.length,'poses')
    return
  }
  const row = rig.hair ? 420 : 512
  const panel = createCanvas(1440,row*2)
  const ctx=panel.getContext('2d')
  ctx.fillStyle='#f7ebdc'
  ctx.fillRect(0,0,panel.width,panel.height)
  for(const [i,pose] of rig.poses.entries()){
    const raw=PNG.sync.write(drawPose(pose))
    const image=await loadImage(raw)
    if(i===0 && rig.icon) {
      const icon = createCanvas(512,512), g=icon.getContext('2d')
      g.fillStyle='#fbefdf'
      g.fillRect(0,0,512,512)
      g.drawImage(image,37,16,950,950,0,0,512,512)
      fs.writeFileSync(path.join(modelDir,'icon.png'),icon.toBuffer('image/png'))
    }
    ctx.drawImage(image,8,12,1008,Math.round(row*2.1),(i%3)*480,Math.floor(i/3)*row,480,row)
  }
  fs.writeFileSync(process.argv[2],panel.toBuffer('image/png'))
}
run().catch(error=>{console.error(error);process.exitCode=1})
