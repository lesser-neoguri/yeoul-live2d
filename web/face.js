// Face compositing: the pupils slide under the sclera masks. Eyelids contract
// towards their own sloping axis, then cross-fade to the closed lashes.
(() => {
  const smooth=t=>{t=Math.max(0,Math.min(1,t));return t*t*(3-2*t)};
  function setup(atlas, map, make) {
    const face=make(440,320), c=face.getContext('2d',{willReadFrequently:true});
    const lids=make(180,128),clip=lids.getContext('2d');
    const stamp=(g,k,x=0,y=0)=>{
      const b=map[k];g.drawImage(atlas,b.u,b.v,b.w,b.h,b.x+x,b.y+y,b.w,b.h);
    };
    function eye(k,x,y,dir,e){
      const open=e['eye'+k]*(1+.2*e.shock);
      // Match the closed lash's span and sloping hinge before the short
      // hand-off. A broad dissolve leaves a second eyelid over the iris.
      const fade=smooth((open-.12)/.04);
      const closing=smooth((.64-open)/.50);
      const slope=k==='L'?-.104:.075;
      const lidF=.025+.975*open;
      function lid(g,name){
        g.save();g.translate(x-3*dir*closing,y+8+(4-4*e.bright)*closing);
        g.rotate(slope-.048*dir*closing);g.scale(1-.18*closing,lidF);
        g.rotate(-slope);g.translate(-x,-y-8);
        stamp(g,name+k);g.restore();
      }
      c.save();
      const brow=e['brow'+k]??0;
      c.translate(x,y-90+2*e.bright-4*e.shock-8*brow);
      c.rotate(dir*(-.073*e.shy+.026*e.shock-.045*brow));c.translate(-x,-y+90);
      stamp(c,'brow'+k);c.restore();
      if(fade>0){
        clip.clearRect(0,0,180,128);clip.save();
        clip.translate(90-x,64-y);lid(clip,'white');
        clip.globalCompositeOperation='source-atop';
        const ix=x+e.lookX*12+dir*e.shock*1.6, iy=y+e.lookY*6+(1-open)*1.6;
        clip.translate(ix,iy);clip.scale(1-e.shock*.12,1-e.shock*.12);clip.translate(-x,-y);
        stamp(clip,'iris'+k);
        if(e.spark>0.01){
          clip.translate(x+10,y+7);clip.scale(e.spark,e.spark);
          clip.beginPath();clip.moveTo(0,-8);clip.quadraticCurveTo(1,-1,7,0);
          clip.quadraticCurveTo(1,1,0,8);clip.quadraticCurveTo(-1,1,-7,0);
          clip.quadraticCurveTo(-1,-1,0,-8);clip.fillStyle='#fffde0';clip.fill();
        }
        clip.restore();
        // Hide the last sliver of iris before the closed stroke takes over.
        c.save();c.globalAlpha=smooth((open-.14)/.08);c.drawImage(lids,x-90,y-64);
        c.globalAlpha=fade;lid(c,'lash');c.restore();
      }
      if(fade<1){c.save();c.globalAlpha=1-fade;stamp(c,'blink'+k,0,4-4*e.bright);c.restore()}
    }
    function draw(e){
      c.clearRect(0,0,440,320);c.save();c.translate(-302,-410);
      stamp(c,'cheeks');
      c.globalAlpha=e.blush;stamp(c,'blush');c.globalAlpha=1;
      eye('L',417,554,1,e);eye('R',625,535,-1,e);
      // The tip projects beyond the cheek plane. Let its small penumbra
      // fall back towards the bridge as it moves away from the viewer.
      const tip=19*e.turn;
      if(Math.abs(tip)>.1){
        c.save();c.translate(529+tip*.67,622+3*e.nod);
        c.scale(15,10);const shade=c.createRadialGradient(0,0,0,0,0,1);
        shade.addColorStop(0,'#d16e4366');shade.addColorStop(1,'#dd724300');
        c.fillStyle=shade;c.globalAlpha=e.turn*e.turn;c.fillRect(-1,-1,2,2);c.restore();
      }
      stamp(c,'nose',tip,3*e.nod);
      const gate=smooth((e.mouth-.02)/.115);
      c.translate(533+6*e.turn,677);c.rotate(-.076);
      const w=Math.max(.38,(.93+e.smile*.125-e.shock*.53-e.shy*.13)*(1-.56*(e.pucker??0)));
      c.scale(w,1);
      if(gate<1){
        c.save();c.globalAlpha=1-gate;c.scale(1,1.02-e.shy*.42);c.rotate(.076);c.translate(-533,-677);stamp(c,'mouth');c.restore();
      }
      if(gate>.001){
        c.save();c.globalAlpha=gate;c.scale(1,.08+e.mouth*.97);c.rotate(.076);c.translate(-533,-677);stamp(c,'mouthOpen');c.restore();
      }
      c.restore();
    }
    return {face,draw};
  }
  globalThis.YeFace=setup;
})();
