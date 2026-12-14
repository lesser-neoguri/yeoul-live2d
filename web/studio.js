(() => {
  'use strict';
  const $=id=>document.getElementById(id), make=(w,h)=>Object.assign(document.createElement('canvas'),{width:w,height:h});
  const modelCanvas=$('model'),bg=$('bg'),petals=$('petals'),over=$('emotes');
  const motion=new YeMotion(), params=new URLSearchParams(location.search);
  const toasts=$('toast'), pickers=[...document.querySelectorAll('[data-mood]')];
  const backgrounds=[...document.querySelectorAll('[data-bg]')];
  let theme=Number(params.get('bg'))||0, state, model, view, noteTimer;
  let pointer=null, camera, tracking='off', zoom=1,goal=1, particles=[],drag;
  let turnTime=null;
  function preview(on){
    turnTime=on?0:null;
    pointer=null;
    $('turn').setAttribute('aria-pressed',String(on));
    $('turn').querySelector('span').textContent=on?'회전 중지':'회전 보기';
    $('turn').title=on?'회전 미리보기 중지  T':'좌우 회전 미리보기  T';
  }
  $('turn').onclick=()=>preview(turnTime===null);
  let width,height,dpr,aspect,hideTimer,toolbarBottom;
  const message=(text,duration=2450)=>{
    clearTimeout(noteTimer);toasts.textContent=text;toasts.classList.add('show');
    noteTimer=setTimeout(()=>toasts.classList.remove('show'),duration);
  };
  function resize(){
    const box=$('stage').getBoundingClientRect();
    dpr=Math.min(devicePixelRatio||1,2,2000/box.width,1800/box.height);
    if(model?.renderer instanceof YeSoftware)dpr=Math.min(dpr,1024/box.width,1120/box.height);
    for(const c of [modelCanvas,bg,petals,over]){
      c.width=Math.round(box.width*dpr);c.height=Math.round(box.height*dpr);
    }
    width=bg.width;height=bg.height;aspect=width/height;
    toolbarBottom=document.querySelector('.tools').getBoundingClientRect().bottom*dpr;
    YeScene.field(bg.getContext('2d'),width,height,theme);
  }
  function poseView(){
    const scale=Math.max(height/1730,Math.min(height/1160,width/910))*zoom;
    // Leave space for the raised ear under the preview control at the
    // default zoom. A clean broadcast view retains its original framing.
    const top=(aspect<.84?.128:aspect<1.12?.073:.016)*height;
    const edge=params.has('clean')?top:Math.max(top,toolbarBottom-52*scale/zoom);
    const dy=Math.max(height-scale*1608,edge+(1-zoom)*105*scale);
    view={scale,dx:width/2-518*scale,dy};
  }
  function mood(n){
    motion.choose(n);
    for(const b of pickers)b.setAttribute('aria-pressed',String(Number(b.dataset.mood)===n));
  }
  for(const b of pickers)b.onclick=()=>mood(Number(b.dataset.mood));
  const layers=$('layers'), hairPanel=$('hairPanel');
  const hairButtons=[...$('hairParts').querySelectorAll('[data-hair]')];
  function syncHair(){
    const hidden=model.hiddenHair;
    layers.classList.toggle('filtered',hidden.size>0);
    $('showHair').disabled=!hidden.size;
    for(const button of hairButtons){
      const visible=!hidden.has(button.dataset.hair);
      button.setAttribute('aria-pressed',String(visible));
      button.querySelector('use').setAttribute('href',visible?'#eye':'#eyeOff');
      button.title=button.textContent+(visible?' 숨기기':' 표시');
    }
  }
  function toggleHair(open){
    if(open)togglePalette(false);
    hairPanel.hidden=!open;
    layers.setAttribute('aria-expanded',String(open));
  }
  for(const button of hairButtons){
    button.insertAdjacentHTML('afterbegin','<svg aria-hidden="true"><use href="#eye"/></svg>');
    button.onclick=()=>{
      const key=button.dataset.hair,hidden=model.hiddenHair;
      if(hidden.has(key))hidden.delete(key);else hidden.add(key);
      syncHair();
    };
  }
  layers.onclick=()=>toggleHair(hairPanel.hidden);
  $('showHair').onclick=()=>{model.hiddenHair.clear();syncHair()};
  $('closeHair').onclick=()=>{toggleHair(false);layers.focus()};
  function togglePalette(open){
    if(open)toggleHair(false);
    $('backgrounds').hidden=!open;$('palette').setAttribute('aria-expanded',String(open));
  }
  function background(id){
    theme=((id%4)+4)%4;
    document.body.dataset.theme=theme;
    for(const b of backgrounds)b.setAttribute('aria-pressed',String(+b.dataset.bg===theme));
    togglePalette(false);
    YeScene.field(bg.getContext('2d'),bg.width,bg.height,theme);
  }
  $('palette').onclick=()=>togglePalette($('backgrounds').hidden);
  backgrounds.forEach(b=>b.onclick=()=>background(+b.dataset.bg));
  document.addEventListener('pointerdown',e=>{if(!e.target.closest('.view'))togglePalette(false)});
  function zoomBy(value){
    goal=Math.min(1.32,Math.max(.74,Math.round((goal+value)*100)/100));
    $('larger').disabled=goal>=1.32;$('smaller').disabled=goal<=.74;
  }
  $('larger').onclick=()=>zoomBy(.1);$('smaller').onclick=()=>zoomBy(-.1);
  $('stage').addEventListener('wheel',e=>{if(!e.ctrlKey)zoomBy(-Math.sign(e.deltaY)*.04)},{passive:true});
  function reveal(){
    if($('back').hidden)return;
    clearTimeout(hideTimer);$('back').classList.add('show');hideTimer=setTimeout(()=>$('back').classList.remove('show'),1350);
  }
  function clean(on){
    document.body.classList.toggle('hidden',on);
    for(const el of document.querySelectorAll('.ui'))el.inert=on;
    $('back').hidden=!on;togglePalette(false);
    if(on){toggleHair(false);reveal()}
  }
  $('clean').onclick=()=>clean(true);$('back').onclick=()=>clean(false);
  $('help').onclick=()=>$('how').showModal();$('dismiss').onclick=()=>$('how').close();
  $('how').onclick=e=>{if(e.target===$('how')&&e.target.getBoundingClientRect){
    const b=e.target.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)e.target.close();
  }};
  function move(e){
    if(!view)return;
    reveal();
    const x=e.clientX*dpr,y=e.clientY*dpr;
    pointer={x:Math.tanh((x-width*.5)/Math.min(width*.35,height*.43)),y:Math.tanh((y-view.dy-540*view.scale)/(height*.32)),age:0};
    const near=((x-width/2)/(390*view.scale))**2+((y-view.dy-441*view.scale)/(364*view.scale))**2<1;
    over.style.cursor=near?'pointer':'default';return near;
  }
  over.onpointermove=move;
  // Crossings over the controls should never reset a held pose abruptly.
  over.onpointerleave=()=>{if(pointer)pointer.age=Math.max(pointer.age,3.85)};
  over.onpointerdown=e=>{
    if(turnTime!==null)preview(false);
    if(move(e)){drag={x:e.clientX,y:e.clientY};over.setPointerCapture(e.pointerId)}
  };
  over.onpointercancel=()=>drag=null;
  over.onpointerup=e=>{
    if(drag&&Math.hypot(drag.x-e.clientX,drag.y-e.clientY)<13){
      motion.pat();
      for(let i=0;i<7;i++)particles.push({x:e.clientX*dpr,y:e.clientY*dpr,t:0,dx:Math.sin(i*2.4)*55*dpr,dy:(42+Math.random()*60)*dpr,i});
    }
    drag=null;
  };
  function snap(){
    if(!state)return;
    const w=modelCanvas.width,h=modelCanvas.height;
    const saved={...view};
    modelCanvas.width=1200;modelCanvas.height=1612;
    model.draw(state,{scale:1,dx:88,dy:0});
    const output=make(1200,1612);output.getContext('2d').drawImage(modelCanvas,0,0);
    modelCanvas.width=w;modelCanvas.height=h;model.draw(state,saved);
    output.toBlob(blob=>{
      if(!blob)return message('이미지를 저장할 수 없어요.');
      const url=URL.createObjectURL(blob),link=document.createElement('a');
      link.href=url;link.download='Yeoul-'+Date.now()+'.png';link.click();setTimeout(()=>URL.revokeObjectURL(url),10000);
      message('투명 PNG를 저장했어요.');
    },'image/png');
  }
  $('snap').onclick=snap;
  function trackStatus(s){
    tracking=s;if(s!=='active')camera=null;
    $('cam').setAttribute('aria-pressed',String(s!=='off'));
    $('cam').classList.toggle('busy',s==='waiting'||s==='lost');
    const name={lost:'얼굴을 찾는 중',active:'얼굴 추적 중',waiting:'준비 중',off:'얼굴 추적'}[s];
    $('cam').querySelector('span').textContent=name;
    $('cam').title=s==='off'?'카메라 얼굴 추적  C':name+' · 클릭하면 종료';
  }
  $('cam').onclick=async()=>{
    if(turnTime!==null)preview(false);
    if(tracking!=='off'){YeTracking.stop();return}
    try{await YeTracking.start(v=>camera=v,trackStatus)}
    catch(e){if(e.name!=='AbortError')message(e.message,5000)}
  };
  let mic=null;
  function stopMic(){
    const m=mic;mic=null;
    m?.stream?.getTracks().forEach(t=>t.stop());m?.ctx?.close().catch(()=>{});
    $('mic').setAttribute('aria-pressed','false');$('mic').classList.remove('busy');
    $('mic').querySelector('i').style.boxShadow='';
  }
  $('mic').onclick=async()=>{
    if(mic)return stopMic();
    if(!navigator.mediaDevices?.getUserMedia)return message('마이크는 최신 Chrome이나 localhost에서 켤 수 있어요.');
    const session=mic={};
    $('mic').classList.add('busy');$('mic').setAttribute('aria-pressed','true');
    try{
      const ctx=session.ctx=new AudioContext();
      const stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true},video:false});
      if(mic!==session){stream.getTracks().forEach(t=>t.stop());return}
      session.stream=stream;stream.getAudioTracks()[0].onended=()=>{if(mic===session)stopMic()};
      await ctx.resume();if(mic!==session)return;
      const a=session.analyser=ctx.createAnalyser();a.fftSize=1024;
      session.samples=new Float32Array(a.fftSize);
      ctx.createMediaStreamSource(stream).connect(a);
      $('mic').classList.remove('busy');
    }catch(e){
      if(mic===session){
        stopMic();message(e.name==='NotAllowedError'?'브라우저에서 마이크 권한을 허용해 주세요.':'마이크를 연결할 수 없어요. 입력 기기를 확인해 주세요.',4300);
      }
    }
  };
  window.addEventListener('pagehide',stopMic);
  function level(){
    if(!mic?.analyser)return;
    const {samples,analyser}=mic;analyser.getFloatTimeDomainData(samples);
    let rms=0;for(const x of samples)rms+=x*x;
    const value=Math.min(1,Math.sqrt(Math.max(0,Math.sqrt(rms/samples.length)-.011)*7.4));
    $('mic').querySelector('i').style.boxShadow='0 0 0 '+Math.round(value*5)+'px #a7f49355';
    return value;
  }
  window.onkeydown=e=>{
    if(e.ctrlKey||e.metaKey||e.altKey||$('how').open||e.repeat)return;
    const key=e.key.toLowerCase();
    if('12345'.includes(key))mood(+key-1);
    else if(key==='h')clean($('back').hidden);
    else if(key==='l'||e.code==='KeyL'){
      if(!$('back').hidden)clean(false);
      layers.click();layers.focus();
    }
    else if(key==='escape'&&!hairPanel.hidden)$('closeHair').click();
    else if(key==='escape'){clean(false);togglePalette(false);if(turnTime!==null)preview(false)}
    else if(key==='t'||e.code==='KeyT')$('turn').click();
    else if(key==='+'||key==='=')zoomBy(.1);
    else if(key==='-')zoomBy(-.1);
    else if(key==='b')background(theme+1);
    else if(key==='?')$('help').click();
    else if(key==='s')snap();
    else if(key==='m')$('mic').click();
    else if(key==='c')$('cam').click();
    else if(key==='0'){zoomBy(1-goal);mood(0);preview(false)}
  };
  let then=0,prevMotion=0,prevDrift=-1,prevParticles=0;
  function frame(now){
    requestAnimationFrame(frame);
    if(now-then<(model.renderer instanceof YeSoftware?30:14))return;
    const dt=Math.min(.08,(now-then)*.001);then=now;
    if(pointer)pointer.age+=dt;
    zoom+=(goal-zoom)*(1-Math.exp(-dt*11));poseView();
    const demo=turnTime===null?null:YeMotion.preview(turnTime+=dt);
    if(!demo&&turnTime!==null)preview(false);
    state=motion.frame(dt,{pointer:demo||pointer,camera:demo?null:camera,
      trackingLost:!demo&&tracking==='lost',mic:level()});
    model.draw(state,view);
    if(now-prevDrift>40||prevMotion!==theme){
      const c=petals.getContext('2d');c.clearRect(0,0,width,height);
      YeScene.drift(c,width,height,state.time,theme);prevDrift=now;prevMotion=theme;
    }
    if(particles.length||prevParticles){
      const c=over.getContext('2d');c.clearRect(0,0,width,height);
      for(const s of particles){
        s.t+=dt;
        const x=s.x+s.dx*Math.sin(s.t*2.2),y=s.y-s.t*s.dy,r=Math.max(0,Math.sin(s.t*Math.PI))*11*dpr;
        if(s.i%2)YeScene.flower(c,x,y,r,s.t*2,.94,'white',true);
        else YeScene.sparkle(c,x,y,r,'#fff8cd');
      }
      particles=particles.filter(s=>s.t<1);prevParticles=1;
      if(!particles.length){c.clearRect(0,0,width,height);prevParticles=0}
    }
  }
  async function start(){
    const img=new Image();img.src=YeArt.src;await img.decode();
    const atlas=make(img.width,img.height);atlas.getContext('2d').drawImage(img,0,0);
    model=new YeModel(modelCanvas,atlas,YeArt.placed,make,params.has('software'));
    layers.disabled=false;syncHair();
    if(params.has('turn'))preview(true);
    resize();background(theme);if(params.has('clean'))clean(true);
    else if(params.has('layers'))toggleHair(true);
    window.addEventListener('resize',resize);requestAnimationFrame(frame);
  }
  start().catch(err=>{console.error(err);message('모델을 열 수 없어요. 파일을 모두 풀고 Chrome에서 다시 열어 주세요.',60000)});
})();
