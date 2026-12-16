// Yeoul / pose controller. Units: seconds, normalized angles and expression weights.
(() => {
  const clamp=(v,lo=-1,hi=1)=>Math.min(hi,Math.max(lo,v));
  const smooth=v=>{v=clamp(v,0,1);return v*v*(3-2*v)};
  const mix=(a,b,f)=>a+(b-a)*f;
  const settings=[
    {smile:.54},
    {smile:1,bright:1,eyeL:0,eyeR:0,mouth:.74,blush:.63,roll:-.24,bounce:1},
    {smile:.96,bright:.79,eyeR:0,blush:.5,roll:.44,spark:1,mouth:.43,bounce:.42},
    {smile:.03,eyeL:.8,eyeR:.8,shy:1,blush:1,roll:-.28},
    {smile:0,mouth:.78,shock:1,spark:.42,bounce:1}
  ].map(o=>({eyeL:1,eyeR:1,bright:0,blush:0,shy:0,shock:0,roll:0,spark:0,bounce:0,mouth:0,...o}));
  const keys=Object.keys(settings[0]);
  class Dynamics {
    constructor() {
      this.v={};this.x={};this.age=10;this.time=0;this.patAge=10;
      this.preset=0;this.mood={...settings[0]};this.nextBlink=2.48;this.blink=-1;this.seed=9;
    }
    random(){this.seed=(Math.imul(this.seed,1664525)+1013904223)>>>0;return this.seed/4294967296}
    choose(id) {this.preset=id;this.age=0}
    pat(){this.patAge=0}
    // One guided sweep using the same input path as a pointer, with time
    // to see each three-quarter pose. No extra motion in normal idle mode.
    static preview(t) {
      if(t>=6)return null;
      const ease=(start,length)=>smooth((t-start)/length);
      const left=ease(.28,1.08)-ease(2,1.53);
      const right=ease(2,1.53)-ease(4.35,1.15);
      return {x:.93*(right-left),y:.21*left-.18*right,age:0};
    }
    // A small hysteresis band keeps sub-degree landmark noise from constantly
    // retargeting the neck. Eyelids, lips and the smile remain independent.
    cameraInput(sample, lost, dt) {
      if(sample){
        const held=this.tracked||{x:0,y:0,roll:0};
        const hold=(axis,r)=>clamp(held[axis],sample[axis]-r,sample[axis]+r);
        this.missing=0;
        return this.tracked={...sample,x:hold('x',.025),y:hold('y',.03),roll:hold('roll',.022)};
      }
      // Hold a short dropout rather than jumping to the pointer when the
      // landmark detector momentarily loses the face.
      if(lost && this.tracked && (this.missing+=dt)<.35) return this.tracked;
      this.tracked=null;
      return null;
    }
    // Closed form critical damping. Discard momentum when the target changes
    // direction, and limit it for small corrections so the head never rebounds.
    follow(name,target,rate,dt) {
      const x=this.x[name]??0, delta=target-x;
      const speed=Math.sign(delta)*clamp(Math.sign(delta)*(this.v[name]??0),0,rate*Math.abs(delta));
      const decay=Math.exp(-rate*dt), change=(rate*delta-speed)*dt;
      this.v[name]=(speed+rate*change)*decay;
      return this.x[name]=target-(delta+change)*decay;
    }
    spring(name,target,rate,damp,dt) {
      let v=this.v[name]||0,x=this.x[name]||0;
      const steps=Math.ceil(dt*120);
      for(let i=0;i<steps;i++){
        v+=(rate*rate*(target-x)-2*rate*damp*v)*dt/steps;
        x+=v*dt/steps;
      }
      this.v[name]=v;return this.x[name]=x;
    }
    frame(dt,input={}){
      dt=clamp(dt,0.00001,.08);
      let t=this.time+=dt;
      this.age+=dt;this.patAge+=dt;
      const target=settings[this.preset],e=this.mood;
      for(const k of keys) e[k]=mix(e[k],target[k],1-Math.exp(-dt*(k.startsWith('eye')?23:12)));
      const pointer=input.trackingLost?null:input.pointer;
      const cam=this.cameraInput(input.camera,input.trackingLost,dt);
      const pet=smooth(this.patAge*7)*smooth((1.15-this.patAge)*3.2);
      // Glance briefly, then hold. Eyes can move without turning the skull.
      const phase=t%13.7;
      const glance=(start,length)=>smooth((phase-start)/.24)*smooth((start+length-phase)/.32);
      const idleX=.28*glance(2.6,1.45)-.24*glance(8.3,1.86);
      const idleY=.12*glance(2.6,1.45)-.09*glance(8.3,1.86);
      const w=pointer?smooth((5.5-pointer.age)/1.65):0;
      const x=cam?(cam.gazeX??cam.x):mix(idleX,pointer?.x||0,w);
      const y=cam?(cam.gazeY??cam.y):mix(idleY,pointer?.y||0,w);
      const flick=(z)=>Math.exp(-z*5)*Math.sin(z*19);
      const bounce=flick(this.age)*e.bounce+flick(this.patAge);
      const headX=cam?clamp(cam.x*1.12):mix(idleX*.042,1.1*(pointer?.x||0),w);
      const headY=cam?cam.y:mix(idleY*.07,.78*(pointer?.y||0),w);
      const turn=this.follow('turn',clamp(headX+.025*e.shy),24,dt);
      const nod=this.follow('nod',clamp(headY+.24*e.shy+.14*pet-.16*e.shock),21,dt);
      const roll=this.follow('roll',clamp((cam?cam.roll:.044*headX)+e.roll-.13*pet),20,dt);
      // The neck and shoulders share the turn. Only free strands and ears lag.
      const sway=turn*.68+roll*.32;
      const lag=clamp(-.093*this.v.turn-.165*this.v.roll);
      const strands={},midStrands={};
      for(const [name,part] of Object.entries(YeHair.parts)){
        if(!part)continue;
        const side=name.endsWith('L')?-1:name.endsWith('R')?1:0;
        const target=clamp(lag-.025*side*this.v.nod);
        if(YeHair.twoStage.has(name)){
          // Speed drives the first bend, then a slower, damped tip follows it.
          // Neither signal feeds back into the neck or the attachment point.
          const drive=clamp(-.19*this.v.turn-.24*this.v.roll-.055*side*this.v.nod);
          const mid=clamp(this.spring('mid_'+name,drive,part[4],part[5],dt));
          const tip=clamp(this.spring('strand_'+name,mid,part[4]*.58,.62,dt));
          midStrands[name]=mid;
          strands[name]=mix(tip,mid,YeHair.midWeight);
        }else{
          strands[name]=clamp(this.spring('strand_'+name,target,part[4],part[5],dt));
        }
      }
      const twitch=(t,period)=>flick(t%period);
      const left=this.spring('earL',clamp(.29*lag-.16*nod+.27*e.shock-.58*pet-.4*e.shy-.55*bounce-.78*twitch(t+3.35,5.21)),24,.64,dt);
      const right=this.spring('earR',clamp(.29*lag+.16*nod-.27*e.shock+.58*pet+.4*e.shy+.51*bounce+.8*twitch(t+1.56,4.35)),21,.64,dt);
      if (t>this.nextBlink) {
        this.blink=t;this.nextBlink=t+2.6+this.random()*3.33;
        if(this.random()>.86)this.nextBlink=t+.32;
      }
      const b=t-this.blink,blink=1-smooth(b/.075)*smooth((.218-b)/.11);
      const live=(v)=>smooth((v-.05)/.88);
      const leftOpen=cam?live(cam.eyeL):blink,rightOpen=cam?live(cam.eyeR):blink;
      let speak=input.mic??cam?.mouth;
      const mouth=this.spring('mouth',speak!=null?clamp(speak,0,1):e.mouth*(.96+.04*Math.cos(t*4))+pet*.23,34,.84,dt);
      const lookX=this.follow('lookX',clamp(x-.6*e.shy),43,dt);
      const lookY=this.follow('lookY',clamp(y*.94+.46*e.shy),42,dt);
      // Ease the tracked expression back to the preset on tracking loss.
      // A microphone controls only opening, leaving lip shape independent.
      const track=key=>this.follow(key,cam?.[key]??0,32,dt);
      const smile=mix(e.smile,1,track('smile'));
      return {
        ...e, turn,nod,roll,sway,strands,midStrands,left,right,lookX,lookY,
        hair:strands.sideL,fringe:strands.fringeC,
        breath:(Math.sin(t*1.52)+.15*Math.sin(t*3.04))/2.1,pet,
        eyeL:clamp(leftOpen*e.eyeL*(1-pet),0,1),eyeR:clamp(rightOpen*e.eyeR*(1-pet),0,1),
        bright:Math.max(pet,e.bright),smile:Math.max(smile,pet),
        browL:track('browL'),browR:track('browR'),
        cornerL:track('cornerL'),cornerR:track('cornerR'),pucker:track('pucker'),
        blush:Math.max(e.blush,pet*.85),mouth:clamp(mouth,0,1),time:t
      }
    }
  }
  globalThis.YeMotion=Dynamics;
})();
