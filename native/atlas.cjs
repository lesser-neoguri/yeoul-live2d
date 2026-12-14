// Pack registered, unaltered PNG layers into a square texture. Each mesh
// includes two pixels of padding; empty gutters isolate it from neighbours.
const fs = require('node:fs')
const path = require('node:path')
const {PNG} = require('pngjs')
const root = path.resolve(__dirname, '..')
const size = 2048, inset = 2, gap = 10
const atlas = new PNG({width:size,height:size})
atlas.data.fill(0)
const entries = process.argv.slice(2).map(name=>{
  const image = PNG.sync.read(fs.readFileSync(path.join(root, 'layers', name + '.png')))
  const {width:w,height:h,data} = image
  if (w !== 1024 || h !== 1612) throw new Error('Unexpected canvas for '+name)
  let x0=w, y0=h, x1=0, y1=0
  for(let y=0;y<h;y++) for (let x=0;x<w;x++) {
    if (data[4*(x+y*w)+3] < 8) continue
    x0=Math.min(x0,x); y0=Math.min(y0,y)
    x1=Math.max(x1,x+1); y1=Math.max(y1,y+1)
  }
  if (x1<=x0 || y1<=y0) throw new Error('Empty '+name)
  return {name,image,x0,y0,w:x1-x0,h:y1-y0}
}).sort((a,b)=>b.h-a.h)
const placed = {}
// Tallest first. Fill an earlier row's free space before starting another
// row, so the smaller locks and facial features share the same 2K atlas.
const shelves=[]
let bottom=gap
for(const {name,image,x0,y0,w,h} of entries) {
  let shelf=shelves.find(s=>s.x+w+gap<=size)
  if(!shelf){
    shelf={x:gap,y:bottom}
    shelves.push(shelf)
    bottom+=h+gap
  }
  const {x:ax,y:ay}=shelf
  if(bottom>size||ax+w+gap>size) throw new Error('Layers exceed atlas size at '+name)
  PNG.bitblt(image,atlas,x0,y0,w,h,ax,ay)
  placed[name] = {x:x0-inset, y:y0-inset, w:w+2*inset, h:h+2*inset, u:ax-inset, v:ay-inset}
  shelf.x+=w+gap
}
const dir=path.join(root,'Yeoul','Yeoul.'+size)
fs.mkdirSync(dir,{recursive:true})
fs.writeFileSync(path.join(dir,'texture_00.png'),PNG.sync.write(atlas))
process.stdout.write(JSON.stringify({size,placed}))
