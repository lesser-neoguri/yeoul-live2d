// Replay face controls without a webcam, using the same software renderer
// and the registered 1024px model coordinates as the preview tools.
const assert=require('node:assert/strict');
const load=require('./load.cjs');

(async()=>{
  const {model,canvas}=await load(440,380);
  const camera={x:0,y:0,roll:0,eyeL:1,eyeR:1,smile:0,mouth:0};
  const hold=(extra={},mic)=>{
    const motion=new YeMotion();
    const input={camera:{...camera,...extra},mic};
    let pose;
    for(let i=0;i<60;i++)pose=motion.frame(1/60,input);
    return pose;
  };
  const neutral=hold();
  assert.equal(neutral.smile,.54);
  assert(hold({smile:.35}).smile>neutral.smile);
  assert(hold({x:.8,gazeX:0}).lookX===0 && hold({x:.8}).lookX>.7);
  const controls=hold({gazeX:-1,gazeY:1,browL:.8,browR:-.6,cornerL:-1,cornerR:1,pucker:1},.65);
  assert(controls.turn===0 && controls.nod===0 && controls.lookX<-.95 && controls.lookY>.9);
  assert(controls.browL>.7 && controls.browR<-.5 && controls.cornerL<-.95 && controls.cornerR>.95);
  assert(controls.pucker>.95 && Math.abs(controls.mouth-.65)<.001);

  // Sample the final image so that disconnected parameters also fail.
  const pixels=(pose,x,y,w,h)=>{
    model.draw(pose,{scale:1,dx:-302,dy:-410});
    return canvas.getContext('2d').getImageData(x-302,y-410,w,h).data;
  };
  function iris(pose){
    const data=pixels(pose,346,520,132,72);
    let count=0,sum=0;
    for(let i=0;i<data.length;i+=4)if(data[i+1]>data[i]+10){count++;sum+=i/4%132}
    return {count,x:sum/count};
  }
  assert(iris(hold({gazeX:1})).x-iris(hold({gazeX:-1})).x>18);
  assert.equal(iris({...neutral,eyeL:.14}).count,0);
  assert(iris({...neutral,eyeL:.4}).count>150);
  const brow=pose=>pixels(pose,550,415,140,65);
  assert.notDeepEqual(brow(neutral),brow(hold({browR:1})));
  assert.deepEqual(brow(neutral),brow(hold({browL:1})));
  function width(pose){
    const data=pixels(pose,467,656,130,57),x=[];
    for(let i=0;i<data.length;i+=4)if(data[i]<191 && data[i+1]<125)x.push(i/4%130);
    return Math.max(...x)-Math.min(...x);
  }
  const spoken=hold({mouth:.65}),rounded=hold({mouth:.65,pucker:1});
  assert(width(rounded)>20 && width(rounded)<width(spoken)*.65);
  const lips=pose=>pixels(pose,467,656,130,57);
  assert.notDeepEqual(lips(spoken),lips(hold({mouth:.65,cornerR:-1})));

  model.pose(neutral);
  const mesh=name=>model.meshes.find(m=>m.name===name);
  const fixed=mesh('body').vertices.slice();
  const rest={jaw:mesh('jaw').vertices.slice(),shadow:mesh('shadow').vertices.slice()};
  model.pose({...neutral,mouth:1});
  assert.deepEqual(mesh('body').vertices,fixed);
  for(const name of ['jaw','shadow']){
    const dy=mesh(name).vertices.filter((_,i)=>i%4===1).map((v,i)=>v-rest[name][4*i+1]);
    assert(Math.max(...dy)>7.8 && Math.max(...dy)<8.1,name+' opening');
  }
  const {vertices:v,indices:tri}=mesh('face');
  for(const turn of [-1,0,1])for(const nod of [-1,0,1])
  for(const mouth of [0,1])for(const pucker of [0,1])
  for(const cornerL of [-1,0,1])for(const cornerR of [-1,0,1]){
    model.pose({...neutral,turn,nod,mouth,pucker,cornerL,cornerR});
    for(let i=0;i<tri.length;i+=3){
      const a=tri[i]*4,b=tri[i+1]*4,c=tri[i+2]*4;
      const area=(v[b+1]-v[a+1])*(v[c]-v[a])-(v[b]-v[a])*(v[c+1]-v[a+1]);
      assert(area>.01,'Flipped face triangle during speech');
    }
  }
  console.log('Face: independent gaze, brows, lips, blink, jaw and shadow, 324 combined poses OK.');
})();
