const assert=require('node:assert/strict');
const fs=require('node:fs'),crypto=require('node:crypto');
const load=require('./load.cjs');
const digest=b=>crypto.createHash('sha256').update(b).digest('hex');
(async()=>{
  const {model,canvas,motion}=await load(450,550);
  const renders=new Set();
  let minArea=1e9, frames=0;
  for(let id=0;id<5;id++){
    motion.choose(id);
    for(let k=0;k<102;k++){
      const t=frames++/60;
      const pointer={x:Math.sin(t*5),y:Math.cos(t*4),age:0};
      const state=motion.frame(1/60,{pointer,mic:k>90?.5:undefined});
      model.pose(state);
      for(const {vertices:v,indices:i,name} of model.meshes){
        for(let j=0;j<i.length;j+=3){
          const a=4*i[j],b=4*i[j+1],c=4*i[j+2];
          const area=(v[b+1]-v[a+1])*(v[c]-v[a])-(v[b]-v[a])*(v[c+1]-v[a+1]);
          minArea=Math.min(minArea,area);
          assert(area>.01,'Invalid or flipped triangle in '+name);
        }
      }
      if(k===75){
        model.draw(state,{dx:225-.43*512,dy:0,scale:.43});
        const bytes=canvas.getContext('2d').getImageData(0,0,450,550).data;
        assert(bytes[3]===0 && bytes[4*(225+242*450)+3]>230);
        renders.add(digest(bytes));
      }
    }
  }
  assert.equal(renders.size,5);
  const baseline=new YeMotion().frame(1/60);
  const render=()=>{
    model.draw(baseline,{dx:225-.43*512,dy:0,scale:.43});
    return digest(canvas.getContext('2d').getImageData(0,0,450,550).data);
  };
  const full=render(),versions=new Set([full]);
  assert(!model.meshes.some(m=>m.name==='head'));
  for(const name of Object.keys(YeHair.parts)){
    model.hiddenHair.add(name);
    const result=render();
    assert(!versions.has(result),name+' visibility has no unique effect');
    versions.add(result);
    model.hiddenHair.clear();
  }
  assert.equal(render(),full);
  console.log('Verified 12 separate layer switches and full restoration.');
  require('../art/model.js');
  const png=fs.readFileSync('Yeoul/Yeoul.2048/texture_00.png');
  assert.equal(digest(png),digest(Buffer.from(YeArt.src.split(',')[1],'base64')));
  const standalone=fs.readFileSync('Yeoul.html','utf8');
  assert.deepEqual([...standalone.matchAll(/data-hair="(\w+)"/g)].map(m=>m[1]),Object.keys(YeHair.parts).reverse());
  assert(standalone.includes(YeArt.src)&&!standalone.includes('<script src='));
  assert(standalone.includes('window.YeLandmarkerData = {'));
  const refs=require('../Yeoul/Yeoul.model3.json').FileReferences;
  for(const path of [refs.Moc,refs.Physics,refs.DisplayInfo,...refs.Textures,...refs.Expressions.map(e=>e.File),...Object.values(refs.Motions).flat().map(e=>e.File)])assert(fs.existsSync('Yeoul/'+path));
  console.log('Web rig OK:',frames,'frames, smallest triangle area',minArea/2,'5 poses. Native and bundled art match.');
})();
