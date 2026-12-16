// Registered layers share a neck pivot. Coordinates in pixels, positive Y down.
(() => {
  const smooth=x=>{x=Math.max(0,Math.min(1,x));return x*x*(3-2*x)};
  function mesh(name,{x,y,w,h,u,v},step,blend='source-over'){
    const nx=Math.ceil(w/step), ny=Math.ceil(h/step);
    const vertices=new Float32Array((nx+1)*(ny+1)*4);
    const indices=new Uint16Array(nx*ny*6);
    let j=0,k=0;
    for(let row=0;row<=ny;row++) for(let col=0;col<=nx;col++){
      const i=row*(nx+1)+col,rx=col/nx*w,ry=row/ny*h;
      vertices[j++]=x+rx;vertices[j++]=y+ry;vertices[j++]=u+rx;vertices[j++]=v+ry;
      if(col<nx && row<ny){
        const next=i+nx+1;
        indices[k++]=i;indices[k++]=next;indices[k++]=i+1;
        indices[k++]=next;indices[k++]=next+1;indices[k++]=i+1;
      }
    }
    return {name,vertices,indices,base:vertices.slice(),texture:name==='face'?'face':'atlas',blend};
  }
  class Model {
    constructor(canvas,atlas,map,make,software=false) {
      this.canvas=canvas;
      this.hiddenHair=new Set();
      this.features=YeFace(atlas,map,make);
      const textures={atlas,face:this.features.face};
      if(!software && globalThis.YeWebGL) {
        try{this.renderer=new YeWebGL(canvas,textures)}catch(err){console.warn(err)}
      }
      this.renderer ||= new YeSoftware(canvas,textures);
      // First shade only the painted neck, then draw the nape behind it.
      // The silhouette of the front locks cuts across the far eye.
      this.meshes=[
        mesh('body',map.body,24),mesh('shadow',map.shadow,14,'source-atop'),
        mesh('nape',map.nape,16,'destination-over'),
        mesh('earL',map.earL,13),mesh('earR',map.earR,13),
        mesh('jaw',map.jaw,14),
        mesh('face',{x:302,y:410,w:440,h:320,u:0,v:0},10),
        ...YeHair.front.map(name=>mesh(name,map[name],name==='pin'?7:12))
      ];
    }
    pose(e) {
      this.features.draw(e);
      // Rotate the face in local space, with a small fixed tilt matching
      // the line through both pupils in the source drawing. Pitch before yaw.
      const a=e.turn,b=e.nod,tilt=e.roll*.14;
      const yaw=a*.55, pitch=b*.153;
      const sy=Math.sin(yaw),cy=Math.cos(yaw),sp=Math.sin(pitch),cp=Math.cos(pitch);
      const st=Math.sin(tilt),ct=Math.cos(tilt);
      const arc=10*sy;
      const px=535+e.sway*10,py=741-e.breath*1.65;
      const round=Math.max(e.pucker??0,e.shock??0);
      for(const m of this.meshes){
        const {vertices:v,base}=m,body=m.name==='body',ear=m.name==='earL'?-1:m.name==='earR'?1:0;
        for(let i=0; i<base.length;i+=4){
          const x=base[i],y=base[i+1];
          if(body){
            const s=smooth((1612-y)/815), r=(x-535)/500;
            const rib=smooth((y-790)/165)*smooth((1520-y)/375);
            const neck=smooth((881-y)/169)*smooth((208-Math.abs(x-535))/90);
            v[i]=x+s*((px-535)*(1-r*r*.62)+4*e.breath*r*rib-3*r*a*a)+neck*arc*.78;
            v[i+1]=y+s*((py-741)+e.sway*r*6-e.breath*(4*r*r+3*rib));
            continue;
          }
          const u=x-522,v0=y-550;
          let dx,dy;
          if(m.name==='face'||m.name==='jaw'||m.name==='shadow'){
            const X=.9972*(u-.075*v0),Y=.9972*(v0+.075*u);
            let tx,ty;
            if(m.name==='face'){
              // Both orbits, the cheekbones and lips lie on a convex shell.
              // d(screen X)/dX decreases on the side that turns away.
              const z=186-X*X/540-.00045*Y*Y;
              tx=X*(cy-1)+(z*cp-Y*sp)*sy;
              ty=Y*(cp-1)+z*sp;
              // Curve each lip corner independently, fading the displacement
              // to zero before the nose, cheek marks and lower texture edge.
              const lip=x-533-6*a, corner=lip<0?e.cornerL:e.cornerR;
              if((corner||round) && y>638 && Math.abs(lip)<70){
                const weight=smooth((y-638)/29)*smooth((730-y)/32)*smooth((70-Math.abs(lip))/23);
                const lift=(corner??0)*(corner>0?5:13)*Math.min(1,(lip/44)**2);
                const oval=round*(4+6*e.mouth)*(smooth(Math.abs(lip)/22)-.5)*smooth((707-y)/21);
                ty+=(oval-lift)*weight;
              }
            }else{
              // A contour is a moving tangent, not a fixed point on the
              // face. Keep the cheek width, swing the chin round the neck.
              const chin=smooth((Y-15)/210), z=155-36*chin-.0016*X*X;
              tx=(24+57*chin)*sy/.523-X*.045*a*a-Y*sp*sy*.65;
              // The jaw and its cast shadow share the same opening curve.
              ty=Y*(cp-1)+z*sp-3*chin*a*a+8*e.mouth*smooth((y-640)/135);
            }
            dx=.9972*(tx+.075*ty);
            dy=.9972*(ty-.075*tx);
          }else{
            const spring=e.strands?.[m.name]??(m.name.startsWith('fringe')?e.fringe:e.hair);
            [dx,dy]=YeHair.project(m.name,x,y,a,b,sy,cy,sp,cp,spring,e.midStrands?.[m.name]);
          }
          if(ear){
            const hx=ear<0?290:726,hy=ear<0?275:270;
            const root=smooth((ear*(hx-x)+44)/126),weight=smooth((hy-y)/183)*(1-root);
            const angle=(ear<0?e.left:e.right)*.157*weight,ca=Math.cos(angle),sa=Math.sin(angle);
            dx+=(x-hx)*(ca-1)-(y-hy)*sa-ear*root*smooth((237-y)/48)*10;
            const recede=ear*a;
            // The far ear foreshortens behind the crown. Only its free
            // tip can twitch, keeping the root stitched to the hairline.
            const blade=smooth((hy+12-y)/132)*(1-smooth((ear*(hx-x)-25)/80));
            dx+=blade*(3*a-(x-hx)*(.033*recede+.015*a*a));
            dy+=(y-hy)*(ca-1)+(x-hx)*sa+blade*(9*recede+4*a*a-10*b);
          }
          const rx=x+dx+arc-535,ry=y+dy-741;
          v[i]=px+rx*ct-ry*st;v[i+1]=py+rx*st+ry*ct;
        }
      }
    }
    draw(e,view){
      this.pose(e);
      const visible=this.hiddenHair.size?this.meshes.filter(m=>!this.hiddenHair.has(m.name)):this.meshes;
      this.renderer.render(visible,view);
    }
  }
  globalThis.YeModel=Model;
})();
