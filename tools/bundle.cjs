const fs=require('node:fs'),meta=require('../native/atlas.json');
const png=fs.readFileSync('Yeoul/Yeoul.'+meta.size+'/texture_00.png');
fs.writeFileSync('art/model.js','globalThis.YeArt='+JSON.stringify({...meta,src:'data:image/png;base64,'+png.toString('base64')})+';\n');
