// Soft paper backdrop, spring flowers and drifting petals.
(() => {
  function flower(c,x,y,r,angle,opacity,paper,coral=false){
    c.save();c.translate(x,y);c.rotate(angle);c.scale(r,r);c.globalAlpha=opacity;
    for(let i=0;i<5;i++){
      c.rotate(2*Math.PI/5);c.beginPath();c.moveTo(-.1,.05);
      c.bezierCurveTo(-.55,-.47,-.43,-1.07,0,-1);
      c.bezierCurveTo(.46,-1,.51,-.49,.1,.05);c.closePath();
      c.fillStyle=coral?'#f99b8c':paper;c.fill();
      c.strokeStyle=coral?'#ffe3cb88':'#ffcdac66';c.lineWidth=.019;c.stroke();
    }
    c.fillStyle=coral?'#fff6de':'#ffc064';c.beginPath();c.arc(0,0,.25,0,2*Math.PI);c.fill();
    c.restore();
  }
  function sparkle(c,x,y,r,color) {
    c.save();c.translate(x,y);c.scale(r*.83,r);
    c.fillStyle=color;c.beginPath();
    for(let i=0;i<4;i++){c.moveTo(0,0);c.lineTo(0,-1);c.quadraticCurveTo(.1,-.12,1,0);c.lineTo(0,0);c.rotate(Math.PI/2)}
    c.fill();c.restore();
  }
  function field(c,w,h,mode=0) {
    c.clearRect(0,0,w,h);
    if(mode===2){c.fillStyle='#00ff00';c.fillRect(0,0,w,h);return}
    if(mode===3)return;
    const night=mode===1, narrow=w/h<.95;
    const u=Math.min(w/.78,h);
    const g=c.createLinearGradient(0,0,w*.12,h);
    (night?['#273348','#4d5276','#98697b']:['#ffdfcd','#ffede1','#fcd6c3']).forEach((v,i)=>g.addColorStop(i/2,v));
    c.fillStyle=g;c.fillRect(0,0,w,h);
    const aura=c.createRadialGradient(w*.49,h*.46,0,w*.48,h*.5,h*.82);
    aura.addColorStop(0,night?'#fff7aa42':'#fffaf0');aura.addColorStop(1,night?'#ffb3ba00':'#fff4dd00');
    c.fillStyle=aura;c.fillRect(0,0,w,h);
    // Low contrast, regularly ruled paper.
    const step=Math.max(22,u*.044);
    c.fillStyle=night?'#fff8fa25':'#dc805628';
    for(let x=w/2%step;x<w;x+=step)for(let y=h/2%step;y<h;y+=step){
      c.beginPath();c.arc(x,y,Math.max(.86,u*.00122),0,2*Math.PI);c.fill();
    }
    const radius=Math.min(w*.424,(narrow?.505:.48)*u);
    c.save();c.translate(w*.5,h*(narrow?.465:.526));
    c.fillStyle=night?'#fff6fb09':'#fffdf56e';
    c.beginPath();c.arc(0,0,radius,0,Math.PI*2);c.fill();
    c.beginPath();c.setLineDash([u*.005,u*.009]);c.lineCap='round';
    c.arc(0,0,radius+u*.015,0,Math.PI*2);c.lineWidth=u*.00165;c.strokeStyle=night?'#ffe8c663':'#fffdf8de';c.stroke();
    c.restore();
    for(const [x,y,s,r] of [[.168,.28,32,-.5],[.841,.67,43,.35],[.072,.735,21,-.18],[.73,.18,16,-.3],[.928,.366,14,.35],[.275,.81,12,-.45]]){
      flower(c,w*x,h*y,s*u*.00108,r,night?.42:.81,'#fffef3');
    }
    for(const [x,y,k] of [[.205,.216,10],[.122,.586,11],[.78,.325,16],[.805,.348,6],[.912,.754,10],[.26,.439,17],[.222,.71,9],[.296,.167,5],[.729,.72,11],[.098,.451,6],[.75,.858,8]]){
      sparkle(c,x*w,y*h,k*u*.00118,night?'#ffeab6ba':'#fffdf6');
    }
  }
  function drift(c,w,h,t,mode=0) {
    if(mode>1)return;
    c.save();
    const n=22;
    for(let i=0;i<n;i++){
      const f=i*13.42,k=i%5, phase=t*.34+f;
      const y=h*((i*.716+t*(.019+(k%3)*.008))%1.1-.05);
      const x=w*((i*.618+.16)%1)+Math.sin(phase)*h*.044;
      if(Math.abs(x-w*.5)<h*.265)continue;
      c.save();c.translate(x,y);c.rotate(phase*.7+1);
      c.globalAlpha=.36+.12*Math.sin(phase);
      if(i%3===1) {
        const r=h*(.007+k*.00135);c.fillStyle=mode?'#f5aec8':i%2?'#f7aa8e':'#fffdf9';
        c.beginPath();c.ellipse(0,0,r*(.5+.3*Math.sin(phase*1.4)),r,0,0,Math.PI*2);c.fill();
      }else if(i%3===2)sparkle(c,0,0,h*.009,'#fffef5');
      else{c.fillStyle='#fff';c.beginPath();c.arc(0,0,h*.004,.01,Math.PI*2);c.fill()}
      c.restore();
    }
    c.restore();
  }
  globalThis.YeScene={flower,field,drift,sparkle};
})();
