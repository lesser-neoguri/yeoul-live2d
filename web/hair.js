// Mesh depths and attachment points in the registered illustration.
// "start" and "end" bound the flexible length below each part's anchor.
// depth is relative to the common scalp surface, travel is tip deflection
// at full spring extension. Angular rate (rad/s) and damping ratio set the response.
(() => {
  const parts={
    nape:    [574,790,   0,  8, 13, .80],
    crown:   null,
    sideL:   [310,683,  -8, 15, 15, .76],
    sideR:   [321,664,  -8, 14, 16, .77],
    lockL:   [396,689,  16, 19, 18, .73],
    lockR:   [414,673,  16, 18, 19, .74],
    fringeL: [283,506,   8,  8, 21, .80],
    fringeC: [271,540,  14, 10, 19, .78],
    fringeR: [441,555,   6,  6, 23, .82],
    forelock:[215,374,   9,  6, 24, .83],
    curl:    [157, 82,   7,  9, 17, .70],
    pin:     null
  };
  const front=Object.keys(parts).slice(1);
  // The cheek locks and outer waves have two flexible segments. Match
  // native/export.py's weights, including the overlap between the bends.
  const twoStage=new Set(['sideL','sideR','lockL','lockR']);
  const midWeight=.46;
  const smooth=x=>{x=Math.max(0,Math.min(1,x));return x*x*(3-2*x)};
  function project(name,x,y,a,b,sy,cy,sp,cp,spring,mid){
    const u=x-522,d=Math.abs(u),side=a*u/350;
    // Keep the lighter silhouette of the short bob. A little depth at
    // the crown carries the roots with the face without pulling the rim.
    const dome=1-smooth((d-5)/352), rise=.36+.64*smooth((y-118)/302);
    const cap=1-smooth((y-232)/275),outer=smooth((d-305)/125);
    const frontZ=210-188*smooth((d-5)/330);
    const roundZ=frontZ+(177-108*smooth(d/364)-frontZ)*cap;
    const z=.72*(218*dome*rise-17)+.28*roundZ;
    const along=.72*.041*a*a*(1-smooth((d-220)/200))+.28*(1-cy)*(.46+.48*cap)*(1-.94*outer);
    const pinned=Math.exp(-(((x-710)/86)**2+((y-385)/111)**2));
    let dx=z*sy-u*along+(x-710)*(.33*a+.027*a*a)*pinned;
    let dy=(y-550)*(cp-1)+z*sp-.06*dx-side*(y-397)*.015;
    if(name==='nape'){
      const back=1-.45*smooth((d-120)/200);
      dx+=(-15*a-dx)*back;
      dy+=(4*b-dy)*back;
    }
    const part=parts[name];
    if(part){
      const [start,end,depth,travel]=part;
      const t=(y-start)/(end-start),free=smooth(t);
      let bend=free*spring;
      if(mid!=null && twoStage.has(name)){
        // 'spring' is the total tip excursion, including the first bend.
        const tip=smooth((t-.32)/.68);
        bend=tip*spring+midWeight*(smooth(t/.66)-tip)*mid;
      }
      dx+=free*depth*sy+travel*bend;
      dy+=free*depth*sp+travel*bend*(name==='curl'?-.18:.11*u/300);
    }
    return [dx,dy];
  }
  globalThis.YeHair={parts,front,project,twoStage,midWeight};
})();
