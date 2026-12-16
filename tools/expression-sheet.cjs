// Render the compiled portrait once per candidate. The same frames that were
// scored locally are used on the finished contact sheet.
const fs = require('node:fs');
const path = require('node:path');
const {createCanvas,GlobalFonts,loadImage} = require('@napi-rs/canvas');
const {actor} = require('./live2d-video.cjs');
const [dir,output] = process.argv.slice(2);
const read = name => JSON.parse(fs.readFileSync(path.join(dir,name),'utf8'));
const frame = i => path.join(dir,i+'.png');

function render(){
  const {count,camera,size} = read('camera.json');
  const model=actor(path.join(dir,'model'),size,size);
  const c=createCanvas(size,size), g=c.getContext('2d');
  try{
    for(let i=0;i<count;i++){
      g.fillStyle='#fdf2ea'; g.fillRect(0,0,size,size);
      g.drawImage(model.draw(...camera),0,0);
      fs.writeFileSync(frame(i),c.toBuffer('image/png'));
    }
  } finally { model.close(); }
}

async function sheet(){
  const items=read('items.json');
  GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf','MalgunBd');
  const size=300, gap=16, row=size+64, cols=items.length===24 ? 6 : 5;
  const c=createCanvas(cols*(size+gap)+gap,Math.ceil(items.length/cols)*row+gap);
  const g=c.getContext('2d');
  g.fillStyle='#fffaf6';g.fillRect(0,0,c.width,c.height);
  for(const [n,item] of items.entries()){
    const x=gap+n%cols*(size+gap), y=gap+Math.floor(n/cols)*row;
    g.save();
    g.beginPath();g.roundRect(x,y,size,size,14);g.clip();
    g.drawImage(await loadImage(frame(item.frame)),x,y,size,size);
    g.restore();
    g.textBaseline='middle';g.textAlign='left';g.fillStyle='#432c38';
    g.font='22px MalgunBd';g.fillText(item.label,x+4,y+size+25);
    g.font='18px MalgunBd';g.textAlign='right';g.fillStyle='#96536b';
    g.fillText(item.key,x+size-4,y+size+26);
  }
  fs.writeFileSync(output,c.toBuffer('image/png'));
}
if(output)sheet().catch(e=>{console.error(e);process.exitCode=1;});
else render();
