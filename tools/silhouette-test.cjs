// Run from the project root. Pass a saved rig directory to inspect an older version.
// All landmarks in the solid interior of the painted v3 model are in model pixels.
const {createCanvas, loadImage} = require('@napi-rs/canvas');
const fs = require('node:fs'), path = require('node:path');
const root = path.resolve(__dirname,'..');
const source = process.argv[2] ? path.resolve(process.argv[2]) : root;
const scale = .625, w = 640, h = 600;
async function load() {
  if (source === root) return require('./load.cjs')(w,h);
  require('../web/software.js');
  const scripts=fs.existsSync(path.join(source,'web/rig.js'))?path.join(source,'web'):source;
  if(fs.existsSync(path.join(scripts,'hair.js')))require(path.join(scripts,'hair.js'));
  for (const name of ['motion','face','rig']) require(path.join(scripts,name+'.js'));
  const map = require(path.join(source,'native/atlas.json'));
  const atlas = createCanvas(map.size,map.size);
  const image = await loadImage(path.join(source,'Yeoul','Yeoul.'+map.size,'texture_00.png'));
  atlas.getContext('2d').drawImage(image,0,0);
  const canvas = createCanvas(w,h);
  return {canvas,model:new YeModel(canvas,atlas,map.placed,createCanvas,true),motion:new YeMotion()};
}

// Probe moving bridges between layers rather than the outline. In particular the
// open ring of hair above the crown and cutouts between curls stay outside them.
const zones = {
  earL: [['earL',254,147,327,174],['head',429,209,420,321,263,370],['earL',247,258]],
  earR: [['earR',701,176,770,147,777,255],['head',758,364,608,329,588,205]],
  crown: [['head',408,194,536,161,637,198,761,330,780,512,246,517,266,328]],
  hair: [['head',239,421,789,425,797,579],['nape',751,666,668,727,344,724,252,665],['head',222,571]],
  jaw: [['jaw',399,626,660,601],['nape',661,736,600,752,436,752,386,721]],
  chin: [['jaw',490,723,575,718],['body',598,770,598,813,469,813,469,771]],
  neck: [['body',466,684,607,684,604,876,473,875]],
  collar: [['body',467,795,605,795,631,839,645,879,718,899,842,928,187,928,314,896,426,877,438,835]]
};

// Precompute barycentric coordinates once for each source landmark. The moving
// polygons then use the same interpolation as the renderer, including ear twitch.
function bind(meshes,name,x,y) {
  if(name==='head'&&!meshes.some(m=>m.name==='head'))name=x<330?'sideL':x>686?'sideR':'crown';
  const {base,indices,vertices} = meshes.find(m=>m.name===name);
  for(let i=0;i<indices.length;i+=3) {
    const a=4*indices[i], b=4*indices[i+1], c=4*indices[i+2];
    const bx=base[b]-base[a], by=base[b+1]-base[a+1];
    const cx=base[c]-base[a], cy=base[c+1]-base[a+1];
    const u=x-base[a], v=y-base[a+1], det=bx*cy-by*cx;
    const s=(u*cy-v*cx)/det, t=(v*bx-u*by)/det;
    if(s < -1e-5 || t < -1e-5 || s+t > 1.00001) continue;
    const sample = k => scale*((1-s-t)*vertices[a+k]+s*vertices[b+k]+t*vertices[c+k]);
    return ()=>[sample(0),sample(1)];
  }
  throw Error('Missing landmark on '+name+' at '+x+', '+y);
}

// A solid region may open out to the background, so a flood-fill looking only
// for enclosed islands would miss a crack extending from the hairline.
function inspect(data,points) {
  const holes=[];
  const rows=points.map(p=>p[1]);
  for(let y=Math.floor(Math.min(...rows));y<Math.max(...rows);y++){
    const line=y+.5, cuts=[];
    for(let i=0;i<points.length;i++) {
      const [x0,y0]=points[i], [x1,y1]=points[(i+1)%points.length];
      if((y0>line)!==(y1>line)) cuts.push(x0+(x1-x0)*(line-y0)/(y1-y0));
    }
    cuts.sort((a,b)=>a-b);
    for(let k=0;k<cuts.length;k+=2) {
      for(let x=Math.ceil(cuts[k]-.5);x<cuts[k+1]-.5;x++){
        if(data[(w*y+x)*4+3]<164) holes.push(w*y+x);
      }
    }
  }
  return holes;
}
function diagnostic(canvas,points,holes) {
  const out=createCanvas(w,h), c=out.getContext('2d');
  c.fillStyle='#14676e';c.fillRect(0,0,w,h);c.drawImage(canvas,0,0);
  c.beginPath();for(const p of points)c.lineTo(...p);
  c.closePath();c.strokeStyle='#31ecfb';c.stroke();
  c.fillStyle='#ff0077';
  for(const i of holes)c.fillRect(i%w-1,Math.floor(i/w)-1,3,3);
  return out;
}
(async()=>{
  const {canvas,model,motion}=await load();
  const base = motion.frame(1/60);
  const checks = Object.entries(zones).map(([name,poly])=>{
    const vertices=[];
    for(const [layer,...coords] of poly) {
      for(let n=0;n<coords.length;n+=2) vertices.push(bind(model.meshes,layer,coords[n],coords[n+1]));
    }
    return {name,vertices,failed:0,max:0};
  });

  let count=0;
  // Compare a sustained sweep with neighbouring locks pulled apart in
  // both directions. Zero is a shared neutral pose for all three patterns.
  const stress=[[0,'rest']];
  for(const t of [-1,1])for(const pattern of ['together','alternating','inner'])stress.push([t,pattern]);
  for(const turn of [-1,-.5,0,.5,1]) for(const nod of [-1,0,1])
    for(const roll of [-1,0,1]) for(const [twitch,pattern] of stress){
      const strands=Object.fromEntries(Object.keys(base.strands||{}).map((name,i)=>{
        const invert=pattern==='alternating'?i%2:pattern==='inner'&&/^(lock|fringe)/.test(name);
        return [name,invert?-twitch:twitch];
      }));
      const pose={...base,turn,nod,roll,strands,sway:.68*turn+.32*roll,left:twitch,right:-twitch,
        hair:twitch,fringe:-twitch,breath:.5*twitch};
      model.draw(pose,{dx:0,dy:0,scale});
      const rgba=model.renderer.frame.data;
      count++;
      for(const c of checks){
        const points=c.vertices.map(v=>v()), holes=inspect(rgba,points);
        if(holes.length<3)continue; // ignore isolated antialiasing pixels
        c.failed++;
        if(holes.length>c.max){
          c.max=holes.length;
          c.sample={turn,nod,roll,twitch,pattern};
          c.image=diagnostic(canvas,points,holes);
        }
      }
    }
  console.log('Silhouette:',count,'poses at',w+'x'+h,'pixels.');
  for(const {name,max,failed,sample,image} of checks) {
    if(!failed) {console.log(name,'OK');continue;}
    const file=require('node:os').tmpdir()+'/yeoul-hole-'+name+'.png';
    fs.writeFileSync(file,image.toBuffer('image/png'));
    console.error(name,failed,'poses, worst',max,'low-alpha pixels',sample,file);
    process.exitCode=1;
  }
})().catch(error=>{ console.error(error); process.exitCode=1; });
