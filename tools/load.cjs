const {createCanvas,loadImage}=require('@napi-rs/canvas');
require('../web/software.js');require('../web/motion.js');require('../web/face.js');require('../web/hair.js');require('../web/rig.js');
const meta=require('../native/atlas.json');
module.exports=async(w,h)=>{
  const atlas=createCanvas(meta.size,meta.size);
  const png=await loadImage('Yeoul/Yeoul.'+meta.size+'/texture_00.png');
  atlas.getContext('2d').drawImage(png,0,0);
  const canvas=createCanvas(w,h);
  return {canvas,model:new YeModel(canvas,atlas,meta.placed,createCanvas,true), motion:new YeMotion()};
};
