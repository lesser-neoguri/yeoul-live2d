'use strict';
(() => {
  const $ = id => document.getElementById('live'+id);
  const views = [...$('Stage').querySelectorAll('[data-view]')];
  const clamp = (v,lo=-1,hi=1) => Math.min(hi,Math.max(lo,v));
  const dialog=$('Stage'), canvas=$('Canvas'), ctx=canvas.getContext('2d',{alpha:false});
  const bg = {mist:'#dde5ee',slate:'#2c364b',paper:'#f9f8f3',green:'#42b288'};
  let player;
  const current = s => player === s && dialog.open;

  async function send(s,action,data={}) {
    const response = await fetch('/api/jobs/'+s.job.id+'/stage/'+action,{
      method:'POST',headers:{'Content-Type':'application/json','x-yeoul':'studio'},
      body:JSON.stringify({token:s.token,...data}),keepalive:action==='close'
    });
    if (!response.ok) throw new Error((await response.json()).error);
    return action==='frame'||action==='download' ? response.blob() : response.json();
  }

  function release(s) {
    if (s?.token) send(s,'close').catch(()=>{});
  }

  function move(x=0,y=0) {
    $('Move').checked=false;
    player.x=clamp(x);
    player.y=clamp(y);
  }
  function pan(x=0,y=0) {
    player.panX=clamp(x,-3,3);
    player.panY=clamp(y,-3,3);
  }
  function setView(view) {
    player.view=view;
    views.forEach(b => b.setAttribute('aria-pressed',String(view===b.dataset.view)));
    $('Zoom').value=100;
    pan();
  }
  function power() {
    for (const key of ['Hair','Cloth']) {
      const value = player.meta.defaults['Param'+key+'Power'];
      $(key).parentElement.hidden = value == null;
      $(key).value = value ?? 0;
      $(key+'Value').textContent = $(key).value;
    }
    $('Apply').disabled = $('Hair').parentElement.hidden && $('Cloth').parentElement.hidden;
    $('Save').disabled = !!player.saving || $('Apply').disabled;
  }
  function setupPose(s) {
    const switches=$('Switches'), axes=$('Axes');
    switches.replaceChildren();
    axes.replaceChildren();
    s.pose={};
    const options=s.meta.posePreview ? s.meta.pose || {} : {};
    for (const [key,control] of Object.entries(options)) {
      const input=document.createElement('input'), label=document.createElement('label');
      input.id='live'+key;
      label.htmlFor=input.id;
      label.textContent=control.label;
      if (control.kind==='axis') {
        const row=document.createElement('div'), out=document.createElement('output');
        row.className='liveRange';
        input.type='range';
        input.min=-100;
        input.max=100;
        input.value=Math.round(control.initial*100);
        out.setAttribute('for',input.id);
        input.oninput=()=>{
          s.pose[key]=input.valueAsNumber/100;
          out.textContent=input.value;
        };
        row.append(label,input,out);
        axes.append(row);
      } else {
        input.type='checkbox';
        input.checked=control.initial>=.5;
        input.oninput=()=>{s.pose[key]=Number(input.checked);};
        label.prepend(input);
        switches.append(label);
      }
      input.oninput();
    }
    $('Pose').hidden=!Object.keys(s.pose).length;
    $('PoseLabel').textContent=axes.childElementCount
      ? switches.childElementCount ? '소품·장식과 손동작' : '손동작'
      : '소품과 장식';
  }
  function setInspection(s) {
    $('Inspect').hidden=!s.meta.inspectPreview;
    $('Wire').checked=$('Hold').checked=false;
    const menu=Object.entries(s.meta.layers || {});
    $('Layer').replaceChildren(new Option('완성 모습',''),
      ...menu.filter(([,v])=>!v.parent).map(([key,v])=>new Option(`${v.label} (${v.count})`,key)));
    $('Layer').onchange=()=>{
      const items=menu.filter(([,v])=>v.parent===$('Layer').value)
        .sort((a,b)=>a[1].number-b[1].number);
      $('Lock').replaceChildren(new Option('모두',''),
        ...items.map(([key,v])=>new Option(v.label,key)));
      $('Lock').parentElement.hidden=!items.length;
    };
    $('Hold').onchange=()=>{
      $('InspectionTip').textContent=$('Hold').checked
        ? '이 자세에서 부위와 배경을 바꿔 보세요. 표정과 동작은 재생하면 반영돼요.'
        : '파츠를 따로 보면 가려졌던 부분이 드러나요. 이 메뉴를 닫으면 완성 모습으로 돌아가요.';
    };
    $('Layer').onchange();
    $('Hold').onchange();
  }

  function inspect(s) {
    if (!s.meta.inspectPreview || !$('Inspect').open) return {};
    return {layer:$('Lock').value || $('Layer').value,
            wire:$('Wire').checked,hold:$('Hold').checked};
  }

  function visualError(s,err) {
    if (!current(s)) return;
    $('Message').textContent = err.message || '모델을 불러올 수 없어요. 다시 시도해 주세요.';
    $('Controls').disabled = true;
    release(s);
  }

  async function show(s) {
    // Only one request may be in flight. Accumulate real time rather than
    // advancing a fixed number of ticks per browser refresh.
    if (!current(s)) return;
    const now=performance.now();
    const elapsed=Math.min(8,(now-s.last)*.06+s.remainder);
    if (elapsed<1) {
      requestAnimationFrame(()=>show(s));
      return;
    }
    const ticks=Math.floor(elapsed);
    s.remainder=elapsed-ticks;
    s.last=now;
    const preview=inspect(s);
    if (!preview.hold) s.time+=ticks/60;
    if (!preview.hold && $('Move').checked) {
      s.x=.91*Math.sin(1.76*s.time)*Math.cos(.29*s.time);
      s.y=.41*Math.sin(2.9*s.time);
    }
    const {x,y,view,panX,panY}=s;
    try {
      // While paused, changes to camera, part or backdrop still redraw the
      // frozen model. Keep the local session alive without streaming repeats.
      const camera=JSON.stringify([view,panX,panY,$('Zoom').value,$('Bg').value,preview]);
      if (preview.hold && camera===s.rendered && now-s.sent<8000) {
        requestAnimationFrame(()=>show(s));
        return;
      }
      s.sent=now;
      const data=await send(s,'frame',{x,y,view,panX,panY,ticks,...preview,zoom:$('Zoom').value/100,
        bg:$('Bg').value,expression:$('Expression').value,blink:$('Blink').checked,
        ...(s.meta.posePreview ? {pose:s.pose,intensity:$('Intensity').valueAsNumber/100} : {}),
        talk:$('Talk').checked,hair:Number($('Hair').value),cloth:Number($('Cloth').value)});
      if (!current(s)) return;
      const image=await createImageBitmap(data);
      if (current(s)) {
        ctx.drawImage(image,0,0);
        s.rendered=camera;
        if (!s.started) {
          $('Message').textContent='';
          s.started=true;
          $('Controls').disabled=false;
        }
      }
      image.close();
      if (current(s)) show(s);
    } catch (err) { visualError(s,err); }
  }

  async function start(s) {
    $('Controls').disabled=true;
    $('Message').textContent='로컬 GPU에서 모델을 불러오고 있어요.';
    ctx.fillStyle=bg[$('Bg').value];
    ctx.fillRect(0,0,canvas.width,canvas.height);
    try {
      const meta=await send(s,'open');
      s.token=meta.token;
      if (!current(s)) return release(s);
      s.meta=meta;
      canvas.width=meta.width;
      canvas.height=meta.height;
      $('Expression').replaceChildren(new Option('기본',''),
        ...Object.entries(meta.expressions).map(([id,title]) => new Option(title,id)));
      power();
      setupPose(s);
      setInspection(s);
      $('Intensity').value=100;
      $('IntensityValue').textContent='100';
      $('Expression').onchange();
      s.last=performance.now()-17;
      s.time=s.remainder=0;
      await show(s);
    } catch (err) { visualError(s,err); }
  }

  window.openPortraitStage = (job,done) => {
    if (dialog.open) return;
    player={job,done,x:0,y:0};
    $('SaveStatus').textContent='머리와 옷의 강도만 바꾼 새 모델을 받아요. 원본은 유지돼요.';
    $('Inspect').open=false;
    $('Inspect').hidden=true;
    $('Pose').open=false;
    $('Pose').hidden=true;
    $('Intensity').parentElement.hidden=true;
    setView('chest');
    $('Pan').setAttribute('aria-pressed','false');
    $('Blink').checked=true;
    $('Talk').checked=false;
    $('Move').checked=!matchMedia('(prefers-reduced-motion:reduce)').matches;
    $('Bg').onchange();
    dialog.showModal();
    start(player);
  };

  function finish() {
    const s=player;
    if (!s) return;
    player=null;
    release(s);
    s.done(s.update);
  }
  $('Close').onclick=()=>dialog.close();
  dialog.onclose=finish;
  document.addEventListener('visibilitychange',()=>{
    if (document.hidden && dialog.open) dialog.close();
  });
  $('Bg').onchange=()=>{canvas.parentElement.style.background=bg[$('Bg').value];};
  $('Save').onclick=async()=>{
    const s=player;
    if (!s || s.saving) return;
    const hair=Number($('Hair').value),cloth=Number($('Cloth').value);
    $('Save').disabled=s.saving=true;
    $('SaveStatus').textContent='조정한 모델을 검사하고 있어요. 원본은 그대로 보관해요.';
    try {
      const blob=await send(s,'download',{hair,cloth});
      if (!current(s)) return;
      const link=document.createElement('a');
      link.download='Yeoul-'+s.job.id.slice(0,8)+'-H'+hair+'-C'+cloth+'.zip';
      link.href=URL.createObjectURL(blob);
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),60000);
      $('SaveStatus').textContent='다운로드를 시작했어요. 머리 '+hair+' · 옷 '+cloth;
    } catch (err) {
      if (current(s)) $('SaveStatus').textContent=err.message;
    } finally {
      if (current(s)) $('Save').disabled=s.saving=false;
    }
  };
  $('Apply').onclick=()=>{
    player.update={hair:$('Hair').parentElement.hidden?null:Number($('Hair').value),
                   cloth:$('Cloth').parentElement.hidden?null:Number($('Cloth').value)};
    dialog.close();
  };
  $('Expression').onchange=()=>{
    $('Intensity').parentElement.hidden=!player?.meta?.posePreview || !$('Expression').value;
  };
  $('Intensity').oninput=()=>{$('IntensityValue').textContent=$('Intensity').value;};
  $('PoseReset').onclick=()=>setupPose(player);
  $('Reset').onclick=power;
  for (const key of ['Hair','Cloth']) {
    $(key).oninput=()=>{$(key+'Value').textContent=$(key).value;};
  }
  views.forEach(btn=>{btn.onclick=()=>setView(btn.dataset.view);});
  $('Center').onclick=()=>{move();setView(player.view);};
  $('Inspect').ontoggle=()=>{
    if (!$('Inspect').open && player?.started) setInspection(player);
  };
  const panning=()=>$('Inspect').open && $('Hold').checked || $('Pan').getAttribute('aria-pressed')==='true';
  $('Pan').onclick=()=>$('Pan').setAttribute('aria-pressed',String(!panning()));
  canvas.onwheel=e=>{
    if (!player?.started) return;
    e.preventDefault();
    $('Zoom').value=clamp(Number($('Zoom').value)-Math.sign(e.deltaY)*10,60,500);
  };
  canvas.onkeydown=e=>{
    if (!player?.started) return;
    const dx={ArrowLeft:-1,ArrowRight:1}[e.key]||0;
    const dy={ArrowUp:1,ArrowDown:-1}[e.key]||0;
    if (dx||dy) {
      e.preventDefault();
      if (panning() || e.shiftKey) pan(player.panX+.06*dx,player.panY-.06*dy);
      else move(player.x+.1*dx,player.y+.1*dy);
    } else if (e.key==='Home') {
      e.preventDefault();
      $('Center').click();
    }
  };
  canvas.onpointerdown=e=>{
    if (!player?.started || !e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    player.drag={x:e.clientX,y:e.clientY,a:player.panX,b:player.panY,pan:panning()||e.shiftKey};
    canvas.onpointermove(e);
  };
  canvas.onpointermove=e=>{
    if (!player?.drag || !canvas.hasPointerCapture(e.pointerId)) return;
    const r=canvas.getBoundingClientRect(),d=player.drag;
    if (d.pan) pan(d.a+(e.clientX-d.x)/r.width,d.b+(e.clientY-d.y)/r.height);
    else move(2.4*((e.clientX-r.left)/r.width-.5),2.4*(.5-(e.clientY-r.top)/r.height));
  };
  canvas.onlostpointercapture=()=>{if (player) player.drag=null;};
})();
