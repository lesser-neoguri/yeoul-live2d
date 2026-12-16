// The third view consumes the same projected vertices as the textured draw.
const fs=require('node:fs');
const path=require('node:path');
const {createCanvas,GlobalFonts}=require('@napi-rs/canvas');
const {actor,encoderFor}=require('./live2d-video.cjs');

async function render(folder,ffmpeg){
  const {camera,frames,label,joints,groups}=JSON.parse(fs.readFileSync(path.join(folder,'info.json'),'utf8'));
  const w=640,h=894;
  const models=[0,1].map(i=>actor(path.join(folder,String(i)),w,h));
  const ctx=createCanvas(w*3,1080).getContext('2d');
  GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf','MalgunBd');
  const enc=encoderFor(ffmpeg,path.join(folder,'output.mp4'),w*3,1080,30,16);
  const colors=['#657c98','#45d8c3','#c1a6fa'];
  function text(s,x,y,size,color,align='center'){
    ctx.textAlign=align;
    ctx.textBaseline='middle';
    ctx.font=size+'px MalgunBd';
    ctx.fillStyle=color;
    ctx.fillText(s,x,y);
  }
  function rect(x,y,a,b,c){ctx.fillStyle=c;ctx.fillRect(x,y,a,b);}
  const links=['Lshoulder Rshoulder','Lhip Rhip'];
  for(const s of 'LR'){
    for(const pair of ['shoulder elbow','elbow wrist','shoulder hip','hip knee','knee ankle']){
      links.push(pair.split(' ').map(k=>s+k).join(' '));
    }
  }
  let edges;
  function topology(meshes){
    // Omit padding triangles and reduce density on narrow overlapping locks.
    return meshes.map(({tri,tex,uv,start},i)=>{
      const points=[],step=groups[i]===2?5:2;
      for(let k=0;k<tri.length;k+=3*step){
        const a=tri[k],b=tri[k+1],c=tri[k+2];
        const u=Math.round((uv[a]+uv[b]+uv[c])/3),v=Math.round((uv[a+1]+uv[b+1]+uv[c+1])/3);
        if(tex.data[4*(v*tex.width+u)+3]<110)continue;
        points.push(a+start,b+start,c+start);
      }
      return points;
    });
  }
  function inspect(meshes,vertices,state){
    edges??=topology(meshes);
    ctx.save();ctx.translate(w*2,147);
    ctx.beginPath();ctx.rect(0,0,w,h);ctx.clip();
    for(const g of [0,2,1]){
      ctx.beginPath();
      for(let i=0;i<meshes.length;i++){
        if(g!==groups[i]||state[i]<.4)continue;
        const a=edges[i];
        for(let k=0;k<a.length;k+=3){
          const p=a[k],q=a[k+1],r=a[k+2];
          ctx.moveTo(vertices[p],vertices[p+1]);ctx.lineTo(vertices[q],vertices[q+1]);
          ctx.lineTo(vertices[r],vertices[r+1]);ctx.closePath();
        }
      }
      ctx.fillStyle=colors[g]+'24';ctx.fill();
      ctx.strokeStyle=colors[g]+(g===2?'9c':'b0');ctx.lineWidth=.85;ctx.stroke();
    }
    const nodes={};
    for(const [k,[i,j]] of Object.entries(joints)){
      const n=meshes[i].start+j*2;nodes[k]=[vertices[n],vertices[n+1]];
    }
    ctx.beginPath();
    for(const pair of links){
      const [a,b]=pair.split(' ');
      if(!nodes[a]||!nodes[b])continue;
      ctx.moveTo(...nodes[a]);ctx.lineTo(...nodes[b]);
    }
    ctx.strokeStyle='#172737';ctx.lineWidth=7;ctx.stroke();
    ctx.strokeStyle='#ffca72';ctx.lineWidth=3.5;ctx.stroke();
    for(const pt of Object.values(nodes)){
      ctx.beginPath();ctx.arc(...pt,6,0,Math.PI*2);ctx.fillStyle='#ffca72';ctx.fill();
      ctx.strokeStyle='#162c38';ctx.lineWidth=2;ctx.stroke();
    }
    ctx.restore();
  }
  try{
    for(let i=0;i<frames;i++){
      rect(0,0,w*3,1080,'#182a38');
      rect(0,84,w*2,975,'#f7f4ef');
      rect(w-1,84,2,975,'#d8dad8');
      text(label,38,42,30,'#ffffff','left');
      for(const [k,c] of ['관절','옷감','머리카락'].entries()){
        const x=1455+k*134;
        rect(x,34,16,16,['#ffca72',colors[1],colors[2]][k]);
        text(c,x+29,42,23,'#eff4f8','left');
      }
      text('이전',w*.5,126,28,'#5b666f');
      text('수정 후',w*1.5,126,28,'#08796e');
      text('수정 후  /  메쉬와 관절',w*2.5,126,26,'#c6ece5');
      ctx.drawImage(models[0].draw(...camera),0,147);
      ctx.drawImage(models[1].draw(...camera,inspect),w,147);
      rect(0,1064,w*3*(i+1)/frames,6,'#61cabb');
      await enc.write(ctx);
    }
  }finally{
    for(const model of models)model.close();
    await enc.finish();
  }
}
render(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
