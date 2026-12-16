'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const examples = [
    '청록색 단발머리와 반짝이는 금색 눈, 왼쪽 앞머리의 작은 금빛 별 머리핀, 아이보리색 골지 터틀넥 니트를 입은 26세 성인 여성. 따뜻하고 차분한 분위기.',
    '은색 웨이브 머리와 보랏빛 눈의 성인 남성 기사. 짙은 남색 제복의 높은 옷깃과 은빛 초승달 브로치, 차분하고 신비로운 인상.',
    '분홍빛 중단발과 커다란 여우 귀, 녹색 눈의 성인 여성. 머리에 벚꽃 장식을 하고 크림색 블라우스와 빨간 리본을 착용한 모습.'
  ];
  const stages = {generate:'원화 생성', tailor:'의상 제작', prepare:'배경 처리', split:'부위 분리', rig:'리깅', package:'파일 저장', preview:'영상 제작'};
  const labels = {complete:'완료', error:'확인 필요', running:'제작 중', cancelled:'중단됨'};
  const titles = {'original.png':'원본', 'body-base.png':'기본 몸', 'outfit.png':'의상', 'portrait.png':'원화', 'completed.png':'확장', 'underpaint.png':'밑그림',
    'poses.png':'기본 자세', 'draft.png':'표정', 'expressions.png':'표정표', 'expressions.mp4':'표정 시연',
    'performance.mp4':'제스처', 'comparison.mp4':'전후 비교', 'preview.mp4':'동작'};
  const files = {'model.zip':'Live2D 모델', 'portrait.png':'PNG 원화', 'artwork.zip':'PSD · 파츠',
    'expressions.png':'표정·단축키', 'expressions.mp4':'표정 영상', 'performance.mp4':'제스처 영상',
    'comparison.mp4':'전후 비교', 'completed.png':'확장 원화', 'underpaint.png':'장식 없는 밑그림',
    'body-base.png':'기본 몸 PNG', 'outfit.png':'의상 PNG', 'design.json':'체형과 검증 기록',
    'portrait.cmo3':'편집 초안', 'preview.mp4':'MP4 영상', 'original.png':'원본 PNG', 'layers.psd':'분리 PSD'};
  const engines = {qwen:'Qwen Image 2.1 Turbo',h3:'MiniMax H3 Image',anima:'Anima Base 1.0'};
  const mediaUrl = (job,name) => '/api/jobs/'+job.id+'/'+name;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let caps = {}, jobs = [], current = null, active = null, submitting = false, online = false;
  let mode = 'prompt', resolution = 1280, upload = null, selectedView = '', displayed = null;
  const message = (id,text='') => { $(id).textContent = text; $(id).hidden = !text; };
  const notice = text => message('notice',text);
  function icon(id) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    const use = document.createElementNS(svg.namespaceURI,'use');
    svg.setAttribute('aria-hidden','true');
    use.setAttribute('href','#'+id);
    svg.append(use);
    return svg;
  }
  async function request(url, payload) {
    const options = payload ? {method:'POST',headers:{'Content-Type':'application/json','X-Yeoul':'studio'},
      body:JSON.stringify(payload)} : {};
    const response = await fetch(url, {...options, cache:'no-store'});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '제작 서버가 응답하지 않습니다.');
    return result;
  }
  function count() { $('charCount').textContent = $('prompt').value.length+' / 800'; }
  function setMode(next) {
    mode = next;
    $('fromPrompt').hidden = $('seedOption').hidden = mode !== 'prompt';
    $('fromUpload').hidden = mode !== 'upload';
    all('[data-mode]').forEach(b => b.setAttribute('aria-pressed',b.dataset.mode === mode));
    controls();
  }
  function setSize(size) {
    resolution = size;
    all('[data-size]').forEach(b => b.setAttribute('aria-pressed',Number(b.dataset.size) === resolution));
  }
  let catalog=[], libraryRequest=0, loadingLora=false;
  function engineReady(key) {
    return key==='qwen' ? caps.generate : caps[key];
  }
  function strengthLabel() {
    $('strengthValue').textContent=Number($('loraStrength').value).toFixed(2);
  }
  function pickLora(saved) {
    const item=catalog.find(entry=>entry.id===$('lora').value);
    $('loraEdit').hidden=!item;
    $('loraTrigger').value=saved?.trigger ?? item?.trigger ?? '';
    $('loraStrength').value=saved?.strength ?? .8;
    strengthLabel();
    message('loraHint',item?'트리거는 캐릭터 설명 앞에 자동으로 붙어요.':
      '이 모델용 .safetensors 파일을 가져오면 다음 작업에도 사용할 수 있어요.');
  }
  async function library(saved=null,file=null) {
    const engine=$('generator').value;
    const version=++libraryRequest;
    catalog=[];
    $('lora').replaceChildren(new Option('적용 안 함',''));
    $('loraEdit').hidden=true;
    loadingLora=Boolean(caps.lora && ['anima','h3'].includes(engine));
    controls();
    if (!loadingLora) return;
    $('loraLinks').replaceChildren();
    message('loraHint',file?'파일을 가져오고 있어요.':'파일 목록을 확인하고 있어요.');
    try {
      const url='/api/loras/'+engine;
      let data;
      if (file) {
        if (!/\.safetensors$/i.test(file.name) || !file.size || file.size>1024**3)
          throw new Error('1 GB 이하의 .safetensors 파일을 선택하세요.');
        const response=await fetch(url,{method:'POST',body:file,headers:{
          'Content-Type':'application/octet-stream','X-Yeoul':'studio','X-Filename':encodeURIComponent(file.name)}});
        data=await response.json();
        if (!response.ok) throw new Error(data.error || '파일을 가져올 수 없습니다.');
      } else data=await request(url);
      if (version!==libraryRequest) return;
      catalog=data.files;
      for (const item of catalog) $('lora').add(new Option(item.name,item.id));
      $('loraLinks').append('Civitai');
      for (const preset of data.presets) {
        const a=document.createElement('a');
        a.href='https://civitai.com/models/'+preset.model+'?modelVersionId='+preset.version;
        a.target='_blank'; a.rel='noopener noreferrer';
        a.textContent=preset.title+' ↗';
        $('loraLinks').append(a);
      }
      $('lora').value=data.id || saved?.id || '';
      if ($('lora').selectedIndex<0) {
        $('lora').selectedIndex=0;
        message('loraHint','이전 파일을 찾지 못했어요. 다시 가져와 주세요. '+saved?.name);
      } else pickLora(saved);
    } catch (err) {
      if (version===libraryRequest) {
        if (file) {
          await library();
          if (version+1!==libraryRequest) return;
        }
        message('loraHint',err.message);
      }
    } finally {
      if (version===libraryRequest) { loadingLora=false; controls(); }
    }
  }
  function redrawHint() {
    if (!online) return '';
    if (!caps.partRedraw) return '파츠별 AI 재생성을 사용하려면 YeoulStudio.cmd를 다시 실행하세요.';
    if (!caps.h3 && !caps.generate) return '로컬 H3·Qwen 모델을 찾지 못해 기존 파츠로 제작합니다.';
    const method = caps.h3 ? (caps.generate ? '앞머리는 H3로, 나머지 파츠는 Qwen으로' : '앞머리만 H3로') : '분리한 파츠를 Qwen으로';
    return method+' 다시 그립니다. 로컬 생성에 시간이 더 걸리며 품질 검사를 통과하지 못한 파츠는 기존 그림을 유지합니다.';
  }
  const outfits = {
    uniform:'짙은 청록색 항해사 제복. 아이보리 블라우스에 주황색 타이와 작은 금색 브로치, 금색 선이 있는 짧은 망토, 주름이 있는 청록색 무릎 아래 치마와 갈색 앵클부츠.',
    casual:'넉넉한 크림색 후드 집업에 하늘색 티셔츠, 짙은 청바지와 흰색 하이탑 운동화.',
    formal:'은색 단추가 달린 짙은 남색 테일러드 재킷, 흰색 셔츠와 와인색 넥타이, 일자 정장 바지와 검은 로퍼.'
  };
  const parameters = {
    cloth_power:['옷자락 흔들림','소매와 밑단이 움직이는 폭을 정해요.'],
    cloth_lag:['옷자락 지연','값이 클수록 몸이 멈춘 뒤에도 옷자락이 늦게 따라와요.'],
    buoyancy:['몸의 탄력','숨쉬기와 체중 이동에 가벼운 반동을 더해요.'],
    hair_layers:['머리카락 깊이','머릿결을 따라 겹치는 층과 독립 줄기를 조절해요.'],
    gaze:['눈동자 이동','눈꺼풀 안에서 시선이 움직일 범위를 정해요.'],
    ink:['테두리 강조','머리와 옷, 작은 장식의 외곽선을 또렷하게 해요.']
  };
  function currentParameters() {
    return Object.fromEntries(all('#parameters input').map(i => [i.id,Number(i.value)]));
  }
  function setParameters(values={}) {
    let modified = 0;
    for (const [key,value] of Object.entries(values || {})) {
      if ($(key) && Object.hasOwn(parameters,key)) $(key).value = value;
    }
    for (const [key,value] of Object.entries(currentParameters())) {
      $(key+'Value').textContent = value;
      if (caps.controls?.[key] !== value) modified++;
    }
    $('modified').textContent = modified ? modified+'개 조정' : '';
  }
  function createParameters() {
    $('physics').hidden = !caps.controls;
    if (!caps.controls || $('parameters').childElementCount) return;
    for (const [key,[title,description]] of Object.entries(parameters)) {
      if (!Object.hasOwn(caps.controls,key)) continue;
      const row = document.createElement('div');
      row.className = 'row label';
      const label = document.createElement('label');
      label.htmlFor = key;
      label.textContent = title;
      const output = document.createElement('output');
      output.setAttribute('for',key);
      output.id = key+'Value';
      row.append(label,output);
      const note = document.createElement('p');
      note.id = key+'Hint';
      note.className = 'hint';
      note.textContent = description;
      const range = document.createElement('input');
      Object.assign(range,{type:'range',min:0,max:100,step:1,id:key});
      range.setAttribute('aria-describedby',note.id);
      range.oninput = () => setParameters();
      $('parameters').append(row,range,note);
    }
    setParameters(caps.controls);
  }
  function wardrobe(busy) {
    $('wardrobe').hidden = !online;
    $('dress').disabled = !caps.tailoring;
    const enabled = caps.tailoring && $('dress').checked;
    $('dressFields').hidden = !enabled;
    $('outfitCount').textContent = $('outfit').value.length+' / 500';
    $('redress').hidden = !current?.files.includes('portrait.png');
    $('redress').disabled = busy || !caps.rig;
    $('redress').textContent = current?.design ? '저장한 기본 몸으로 다시 입히기' : '선택한 원화에 새 옷 입히기';
    $('fitHint').textContent = !caps.creatorVersion ? '새 기능은 YeoulStudio.cmd를 다시 실행하면 사용할 수 있어요.' :
      !caps.tailoring ? '로컬 Qwen 편집과 골격 분석 모델이 필요해요.' :
      enabled ? '기본 몸을 먼저 만들고 옷을 입혀요. 키는 전신 비율에 반영되며 원화의 자세나 구도가 달라질 수 있어요.' :
      '기본 몸을 저장하면 의상만 바꿔 다시 만들 수 있어요.';
  }
  function restoreSettings(job) {
    setParameters(job?.controls || caps.controls);
    $('dress').checked = !!(job?.design && caps.tailoring);
    $('height').value = job?.design?.height ?? 168;
    $('bodyType').value = job?.design?.build || 'balanced';
    $('outfit').value = job?.design?.outfit || '';
  }
  function controls() {
    const prompt = mode === 'prompt', busy = !!active || submitting;
    $('tryStage').hidden = !caps.liveStage || current?.state !== 'complete' || current.rig !== 'portrait';
    $('tryStage').disabled = !online || busy;
    wardrobe(busy);
    const generator = $('generator').value;
    $('h3Tip').hidden = generator === 'qwen';
    $('loraSettings').hidden = !caps.lora || generator==='qwen';
    $('loraImport').disabled=$('lora').disabled=loadingLora;
    $('loraImport').disabled ||= !online;
    $('repair').disabled = !caps.repair || busy;
    const canRedraw = caps.partRedraw && caps.rig && (caps.generate || caps.h3);
    $('redraw').disabled = !online || !canRedraw || busy;
    if (online && !canRedraw) $('redraw').checked = false;
    $('redrawHint').textContent = redrawHint();
    $('repairHint').textContent = !online ? '' : caps.repair ?
      '모델 제작 시 로컬 Qwen으로 잘린 가장자리와 장식 뒤를 그립니다. 등록된 파츠가 있으면 우선 사용합니다.' :
      caps.repair === undefined ? '자동 복원 설정을 불러오려면 제작 서버를 다시 시작하세요.' :
        '로컬 편집 모델이 없어 기본 분리로 진행합니다.';
    $('seedSummary').textContent = prompt ? '시드 '+($('seed').value || '무작위') : '';
    $('resume').hidden = !active || active === current?.id;
    const can = online && !busy && (prompt ? !loadingLora && engineReady(generator) : caps.prepare);
    $('build').disabled = !can || !caps.rig;
    $('only').disabled = !can;
    $('useArt').disabled = $('upgrade').disabled = !online || busy || !caps.rig;
    $('build').querySelector('span').textContent = busy ? '작업 진행 중' : prompt ? '원화부터 Live2D까지 만들기' : '이 이미지로 Live2D 만들기';
    $('only').textContent = caps.tailoring && $('dress').checked ? '의상 입힌 원화만 먼저 만들기' : prompt ? '원화만 먼저 만들기' : '배경 처리만 먼저 하기';
    $('engine').textContent = (prompt ? engines[generator]+' · ' : '')+'See-through · GPU 0'+(caps.editor ? ' · PSD2Live' : '');
    $('connection').textContent = online ? (active ? '로컬 작업 중' : '로컬 연결됨') : '연결 확인 중';
    $('connection').classList.toggle('online',online);
    $('new').hidden = !current && !upload && !$('prompt').value;
    $('cancel').disabled = !active || submitting;
  }
  function renderMedia(url, title, kind='') {
    if (url === displayed) return;
    displayed = url;
    const old = $('media').querySelector('video');
    if (old) old.pause();
    $('media').replaceChildren();
    $('stage').className = 'stage '+kind;
    $('play').hidden = $('fullscreen').hidden = !url;
    $('waiting').hidden = !!url;
    if (!url) return;
    if (url.endsWith('.mp4')) {
      const video = document.createElement('video');
      video.setAttribute('aria-label',title);
      video.loop = video.muted = video.playsInline = true;
      video.autoplay = !reduced;
      $('play').textContent = '재생';
      video.onplay = () => { if (video.isConnected) $('play').textContent = '일시 정지'; };
      video.onpause = () => { if (video.isConnected) $('play').textContent = '재생'; };
      video.onerror = () => message('warning','브라우저에서 영상을 재생할 수 없습니다. MP4를 내려받아 확인하세요.');
      $('play').onclick = () => video.paused ? video.play() : video.pause();
      video.src = url;
      $('media').append(video);
    } else {
      $('play').hidden = true;
      const image = new Image();
      image.alt = title; image.src = url;
      $('media').append(image);
    }
  }
  function views(job) {
    const available = Object.keys(titles).filter(name => job.files.includes(name));
    if (!available.includes(selectedView)) {
      selectedView = job.reusedLayers && available.includes('expressions.mp4') ? 'expressions.mp4' : available.at(-1);
    }
    const buttons = $('views');
    $('tag').hidden = available.length > 1;
    buttons.replaceChildren();
    if (available.length > 1) {
      for (const name of available) {
        const button = document.createElement('button');
        button.textContent = titles[name];
        button.setAttribute('aria-pressed',name === selectedView);
        button.onclick = () => { selectedView = name; views(job); };
        buttons.append(button);
      }
    } else $('tag').textContent = available.length ? '원화 미리보기' : '제작 중';
    const kind = ['portrait.png','completed.png','underpaint.png'].includes(selectedView) ?
      'transparent' : selectedView?.endsWith('png') ? 'opaque' : '';
    renderMedia(selectedView ? mediaUrl(job,selectedView) : '', titles[selectedView],kind);
    if (!selectedView) {
      $('waiting').querySelector('strong').textContent = job.state === 'running' ?
        (job.stage === 'generate' ? '원화를 그리고 있어요' : job.stage === 'tailor' ? '옷을 입히고 있어요' : '배경을 처리하고 있어요') : labels[job.state];
      $('tag').textContent = labels[job.state];
    }
  }
  function downloadLinks(job) {
    $('downloads').replaceChildren();
    $('sourceLinks').replaceChildren();
    const primary = job.files.includes('model.zip')
      ? ['model.zip','preview.mp4','artwork.zip','expressions.png','comparison.mp4']
      : ['portrait.png','body-base.png','outfit.png','layers.psd'];
    for (const [name,label] of Object.entries(files)) {
      if (!job.files.includes(name)) continue;
      const link = document.createElement('a');
      link.href = mediaUrl(job,name);
      link.download = 'Yeoul-'+job.id.slice(0,8)+'-'+name;
      if (name === 'model.zip') link.className = 'main';
      link.append(icon('download'),job.rig === 'draft' && name === 'model.zip' ? '기본 모델 초안' : label);
      if (name === 'portrait.cmo3') link.title = 'PSD2Live로 만든 별도 편집 초안입니다. 가닥별 모델과 구조가 다릅니다.';
      $(primary.includes(name) ? 'downloads' : 'sourceLinks').append(link);
    }
    $('downloads').hidden = !$('downloads').childElementCount;
    $('sources').hidden = !$('sourceLinks').childElementCount;
  }
  function elapsed(job) {
    const seconds = Math.max(0, Math.round(((job.finishedAt || Date.now())-job.createdAt)/1000));
    return (seconds >= 60 ? Math.floor(seconds/60)+'분 ' : '')+(seconds%60)+'초';
  }
  function progress(job) {
    const steps = Object.keys(stages).filter(s => (!job.reusedLayers || s !== 'split') &&
      (job.mode === 'prompt' || s !== 'generate') &&
      (job.dressRequested || s !== 'tailor') && (job.mode !== 'reuse' || job.dressRequested || s !== 'prepare') &&
      (job.model || ['prepare','generate','tailor'].includes(s)));
    const index = steps.indexOf(job.stage);
    $('activity').textContent = [stages[job.stage]+' 중',job.step,elapsed(job)].filter(Boolean).join(' · ');
    $('steps').replaceChildren(...steps.map((s,i) => {
      const item = document.createElement('li');
      item.textContent = stages[s]; item.className = i === index ? 'active' : i < index ? 'past' : '';
      return item;
    }));
  }
  function redrawSummary(redraw) {
    if (redraw.status === 'disabled') return '파츠별 AI 재생성 꺼짐';
    if (redraw.status === 'skipped') return '파츠별 AI 재생성 건너뜀';
    const names = {FrontHair:'앞머리',BackHair:'뒷머리'};
    const groups = (redraw.groups || []).map(key => names[key] || key);
    const summary = redraw.status === 'applied'
      ? ['AI 재생성 적용',...groups,redraw.parts ? '개별 파츠 '+redraw.parts+'개' : '']
      : ['AI 재생성 후 기존 파츠 유지'];
    if (redraw.attempts > 1) summary.push(redraw.attempts+'회 시도');
    if (redraw.rejected) summary.push('검사에서 '+redraw.rejected+'개 제외');
    return summary.filter(Boolean).join(' · ');
  }
  function showReport(groups) {
    const body = $('reportBody');
    body.replaceChildren();
    for (const [title,lines] of groups) {
      if (!lines.length) continue;
      const term = document.createElement('dt'), value = document.createElement('dd');
      term.textContent = title;
      for (const line of lines) {
        const span = document.createElement('span');
        span.textContent = line;
        value.append(span);
      }
      body.append(term,value);
    }
    $('report').hidden = !body.childElementCount;
  }
  function render() {
    const job = current, running = job?.state === 'running';
    $('summary').hidden = !!running;
    $('progress').hidden = !running;
    $('report').hidden = $('sources').hidden = true;
    $('useArt').hidden = $('upgrade').hidden = true;
    message('warning');
    controls();
    if (!job) {
      const local = mode === 'upload' && upload;
      $('tag').hidden = false;
      $('tag').textContent = local ? '불러온 이미지' : '여울 예시';
      $('views').replaceChildren();
      $('downloads').hidden = true;
      renderMedia(local ? upload.image : caps.example ? '/api/example.mp4' : '/art/yeoul.png',
        local ? upload.name : '여울 캐릭터 예시',local?'transparent':'');
      $('resultTitle').textContent = local ? upload.name : caps.example ? '동작 미리보기' : '원화 미리보기';
      $('info').textContent = local ? '제작을 시작하면 선택한 설정에 맞춰 배경을 처리합니다.' :
        caps.example ? '여울 모델의 고개 회전과 눈, 입, 머리카락 움직임을 확인해 보세요.' : '만든 원화와 동작 영상이 여기에 표시됩니다.';
      return;
    }
    views(job);
    downloadLinks(job);
    if (running) { progress(job); return; }
    const hasModel = job.files.includes('model.zip');
    const groups = [], brief = [], issues = [];
    let details = [job.prompt ? engines[job.generator || 'qwen'] : '가져온 이미지'];
    function section(title) {
      groups.push([title,details]);
      details = [];
    }
    if (job.meshes) brief.push('메시 '+job.meshes+'개');
    if (job.faceCount) brief.push('표정 '+job.faceCount+'종');
    if (job.hairStems) brief.push('머리카락 줄기 '+job.hairStems+'개');
    const qa = job.bodyMotion?.inspection;
    // Older jobs retained the first split's warning even after a successful
    // redraw. Keep that history separate from the final model's checks.
    const resolved = job.redraw?.status === 'applied' && qa?.verified && qa.issues?.length === 0 &&
      job.repair?.review?.attempts?.some(attempt => attempt.issues?.length);
    const warnings = (job.warnings || []).filter(w => !(resolved && w.startsWith('두 차례 검사 후에도 얼굴 위치')));
    const meshV3 = job.faceRig?.model === 'head_mesh_v3';
    if (meshV3) brief.push(job.faceRig.chin ? '이마·턱 보정 적용' : '턱선 원형 유지');
    else if (job.rig === 'portrait' && job.faceRig) brief.push('이마·턱 보정 미적용');
    else if (job.rig === 'portrait' && hasModel && !(caps.creatorVersion >= 51)) {
      issues.push('이전 버전의 서버에서는 얼굴 보정 여부를 표시할 수 없어요. YeoulStudio.cmd를 다시 열어 제작 기록을 확인하세요.');
    }
    const collar = qa?.collar_coverage;
    const attention = Boolean(qa?.issues?.length || qa?.scalp_skin_poses || qa?.hole_poses || collar?.affected ||
      job.outfitReview?.missing?.length || job.outfitReview?.uncertain?.length ||
      job.bodyMotion?.fabric?.reconstruction?.status === 'review');
    if (job.verified) brief.push(attention ? '확인할 부분 있음' : '메시 검사 완료');
    if (job.lora) details.push('LoRA '+job.lora.name+' × '+job.lora.strength+(job.lora.trigger?' · '+job.lora.trigger:''));
    if (job.design) {
      const build = [...$('bodyType').options].find(o => o.value === job.design.build)?.textContent;
      brief.unshift(job.design.height+'cm · '+build);
      details.push('기본 몸 '+job.design.height+'cm · '+build+(job.fitCheck?' · 관절 위치 확인':''));
      details.push(job.design.outfit);
      const check = job.outfitReview;
      if (check?.checked) details.push('로컬 모델로 의상 '+check.checked+'개 항목 비교');
      if (check?.attempts>1) details.push('의상 후보 '+check.attempts+'개 중 '+check.chosen+'번 적용');
      if (check?.regions) details.push('의상 세부 위치 '+check.regions+'곳 확대 검사');
      if (check?.missing?.length) issues.push('요청과 다르게 그려졌을 수 있어요. '+check.missing.join(', '));
      if (check?.uncertain?.length) issues.push('그림에서 확인하기 어려웠어요. '+check.uncertain.join(', '));
      if (check?.status==='unavailable') issues.push('의상 세부 묘사 검사를 완료하지 못했어요.');
    }
    if (job.keepBody) details.push('저장한 기본 몸 유지');
    if (job.bodyDesign?.bound) details.push('기본 몸과 의상 메시 분리');
    if (job.controls && job.meshes) details.push('옷자락 흔들림 '+job.controls.cloth_power+' · 지연 '+job.controls.cloth_lag);
    section('원화와 의상');
    const recovered = job.bodyMotion?.fabric?.reconstruction;
    if (recovered) {
      const sides = Object.entries(recovered.sides || {});
      for (const [side,item] of sides) {
        const where = side === 'L' ? '왼쪽' : '오른쪽';
        if (item.status === 'bound') {
          details.push(item.merged_px ? '팔에 붙은 '+where+' 소매 분리 · SAM 2.1' : '원화에서 '+where+' 소매 복원 · SAM 2.1');
          if (item.folded) details.push('팔꿈치 기준으로 위팔과 손목 분리');
        } else {
          issues.push(where+' 소매가 원화와 다를 수 있어요. 미리보기에서 어깨와 손목을 확인해 주세요.');
        }
      }
      if (recovered.status === 'missing_checkpoint') {
        issues.push('누락된 소매가 감지됐지만 로컬 SAM 2.1 모델이 없어 복원하지 못했어요.');
      }
    }
    if (job.headDetail?.carried_rim_px?.objects) details.push('손에 든 소품의 윤곽 정리');
    if (job.recoveredEye) details.push('윙크 원화에서 뜬 눈 복원');
    if (job.layers) details.push('원화 분리 '+job.layers+'개 레이어');
    if (job.redraw) details.push(redrawSummary(job.redraw));
    if (job.meshes) details.push('모델 메시 '+job.meshes+'개');
    if (job.model && job.resolution) details.push(job.resolution+' px');
    section('파츠 분리');
    if (job.hairRigVersion) details.push((job.hairRigVersion >= 9 ? '입체 헤어 v' : '헤어 리깅 v')+job.hairRigVersion);
    if (job.hairStems) details.push('머리카락 독립 줄기 '+job.hairStems+'개 · 곁가지 '+(job.strands-job.hairStems)+'개');
    else if (job.strands) details.push('머리카락 '+job.strands+'가닥');
    if (job.hairBands?.length) details.push('머리카락 깊이 그룹 '+job.hairBands.length+'개');
    const hd = job.headDetail;
    if (hd?.scalp_cap) details.push('정수리와 옆머리에 머리색 안감 적용');
    if (hd?.hairline?.poses) {
      const result=hd.hairline.trimmed_pixels ? '경계 보정' : '원래 경계 유지';
      details.push('가르마 '+hd.hairline.poses+'개 자세 확인 · '+result);
    }
    const plates=Object.values(hd?.redraw || {});
    if (plates.some(plate=>plate?.wisp_colour_px)) details.push('잔머리에 섞인 배경색 보정');
    if (plates.some(plate=>plate?.contour_aa_px)) details.push('머릿결을 따라 외곽선 정리');
    if (Object.keys(hd?.ear_root_texels || {}).length) details.push('귓불의 작은 빈틈 보완');
    if (hd?.contours?.trim?.aligned_texels) details.push('장식의 윤곽선을 따라 테두리 정리');
    if (hd?.garment_seam_px > 0) details.push('상의와 가슴 메시의 경계 색상 맞춤');
    if (hd?.wisps) details.push('BEN3 · 원화 잔머리 '+hd.wisps.restored+'개 복원');
    if (hd?.covered_eyes?.length) {
      const sides = hd.covered_eyes.map(eye => (eye.side === 'L' ? '왼눈 ' : '오른눈 ')+Math.round(100*eye.coverage)+'%');
      details.push('앞머리 가림 감지 · 화면 기준 '+sides.join(' / '));
    }
    if (hd?.restored_iris) details.push('가려진 홍채 중심부 보완');
    if (hd?.factor > 1) {
      const isolated = hd.method === 'isolated_rgba' && hd.isolated_features > 0;
      const method = isolated ? '파츠별 복원' : hd.model === 'original' ? '원화 복원' : '원화 복원 · 로컬 초해상도';
      if (isolated) details.push('파츠 '+hd.isolated_features+'개 독립 초해상도 · 색상과 투명도 분리');
      details.push('얼굴 텍스처 '+hd.face_base_px.join('×')+' → '+hd.face_atlas_px.join('×')+' px ('+method+')');
    }
    if (job.hairJoints) details.push('길이별 굽힘 제어 '+job.hairJoints+'개');
    else if (job.hairRigVersion >= 13) details.push('앞머리 굽힘 · 길이에 따른 머리끝 반응');
    if (job.hairRigVersion >= 11) details.push('흔들림 '+(job.hairPower ?? 60)+'/100 · Ctrl+F1~F3으로 강도 전환');
    if (job.hairRigVersion >= 10 && job.verified) details.push('물리 강도 자동 조정');
    if (job.hairRigVersion >= 10 && job.files.includes('performance.mp4')) details.push('제스처 탭에서 체중 이동과 인사 확인');
    section('얼굴과 머리');
    if (job.faceCount) {
      details.push('얼굴 표정 '+job.faceCount+'종');
      if(job.faceCount>=24) details.push('추가 표정 Alt+1~0 · Shift+F4~F8');
      if (job.controlCount) details.push('장식·동작 '+job.controlCount+'종');
      if (job.expressionEngine==='dinov2-large') details.push('DINOv2 강도 조정');
    } else if (job.expressions) details.push((job.expressions>9 ? '표정·동작 설정 ' : '표정 ')+job.expressions+'종');
    section('표정과 단축키');
    if (meshV3) {
      details.push('입체 얼굴 v3 · 이마와 턱의 회전 깊이 분리');
      details.push(job.faceRig.chin ? '확대한 얼굴 파츠에서 기본 턱선 보정' :
        '입과 턱의 경계를 확실히 측정하기 어려워 원래 턱선을 유지했습니다.');
      const travel = qa?.profile_motion;
      if (travel) {
        const pct = value => (value*100).toFixed(1)+'%';
        details.push('좌우 회전 −30° → +30° · 이마 '+pct(travel.forehead)+' · 턱 '+pct(travel.chin)+' (두 눈 중점 기준, 눈 간격 대비)');
      } else if (job.faceRig.chin) details.push('이마와 턱의 상대 이동량 기록 없음');
      section('얼굴 회전');
    } else if (job.rig === 'portrait' && job.faceRig) {
      if (['registered_relief_v8','contour_relief_v7'].includes(job.faceRig.model)) {
        details.push('얼굴 입체 메시를 안정적으로 맞추기 어려워 기존 방식으로 리깅했습니다. 이마와 턱의 깊이 보정은 적용되지 않았습니다.');
      } else {
        details.push('기존 얼굴 리깅 · 이마와 턱의 깊이 보정 미적용');
        if (job.upgradeReady) details.push('저장한 파츠로 업데이트하면 원본을 유지한 채 새 모델을 만듭니다.');
      }
      section('얼굴 회전');
    }
    if (job.bodyMotion) {
      const rig=job.bodyMotion;
      const fit=rig.structure;
      if (fit) {
        if (fit.landmarks_used) {
          const angles=[fit.yaw,fit.pitch,fit.roll].map(v=>v.toFixed(1)+'°');
          details.push('얼굴 좌우·상하·기울기 '+angles.join(' / '));
        } else details.push('얼굴 기준점 불확실 · 파츠 위치 사용');
        details.push('상대 깊이 분석');
        if (fit.pelvis_used) details.push('어깨·골반 추정 비율 적용');
        if (Object.values(rig.arms || {}).some(arm=>arm.touch)) details.push('손끝과 볼 연결');
      }
      details.push(rig.planted?'전신 체중 이동':'상체 체중 이동');
      if (rig.version>=13) {
        details.push('어깨·허리·골반 연동');
        if (rig.collar?.lift > 0) details.push('목 길이·옷깃 보정');
        if (rig.neck_socket?.samples) details.push('턱선을 따라 목 윗부분 연결');
        if (rig.leg_axes) details.push('다리 길이에 맞춘 체중 이동');
        if (rig.chest) details.push(rig.chest.sides ? '가슴 좌우 독립 · 의상별 관성' : '가슴 호흡·관성');
        if (rig.chest?.surface) details.push('상의 입체 메쉬 · 회전 시 옆면 노출');
        if (rig.fabric?.meshes && Object.keys(rig.fabric.meshes).length) {
          details.push('독립 의상 메쉬 '+Object.keys(rig.fabric.meshes).length+'개');
          if (rig.fabric.sleeves?.length) details.push('손과 소매 분리');
          if (rig.fabric.channels?.Rear) details.push('앞뒤 옷자락 관성');
        }
        if (rig.cropped) details.push('허리까지 체중 이동');
        const arms=Object.values(rig.arms || {});
        if (arms.length===2) details.push('양팔 독립 움직임');
        if (arms.some(arm=>arm.contact)) details.push('손과 옷자락 연결');
        if (rig.fabric?.front_hands?.length) details.push('원화에 맞춰 손을 옷 앞으로 배치');
        if (Object.values(rig.fabric?.palm_support || {}).some(hand=>hand.folded)) {
          details.push('팔꿈치를 굽힌 자세의 손목과 소매 연결');
        }
      }
    }
    section('신체 움직임');
    if (job.repair?.extended) details.push('원화 확장');
    const generations = job.repair?.review?.generations;
    if (generations) details.push('하체 생성 '+generations+'회');
    if (job.repair?.parts) details.push('장식·소품 '+job.repair.parts+'개 분리');
    const profile = job.repair?.review?.head_profile;
    if (profile) {
      details.push(profile.retried ? '원화의 귀 형태로 밑그림 재검사' : '원화와 밑그림의 귀 형태 비교');
      if (profile.conflict) details.push(profile.conflict==='missing' ? '귀가 가려졌는지 확인 필요' : '머리 위 윤곽 확인 필요');
    }
    const pins = job.repair?.review?.pin_crops;
    if (pins?.checked) details.push('작은 장식 확대 검사 '+pins.checked+'곳 · 경계 보완 '+pins.accepted+'곳');
    const supports = job.repair?.review?.supports;
    if (supports?.checked) details.push('소품 뒤 손 모양 '+supports.completed+' / '+supports.checked+'곳 복원');
    const fingers = job.repair?.review?.fingertips;
    if (fingers?.checked) details.push('손끝과 머리 장식 경계 '+fingers.completed+' / '+fingers.checked+'곳 보완');
    if (job.repair?.review?.cords) details.push('헤드폰 선을 옷에서 분리');
    const locks = job.repair?.review?.shoulder_locks;
    if (locks?.completed) details.push('옷깃에 겹친 머리카락 '+locks.completed+'곳 연결');
    if (locks?.status === 'unavailable') details.push('머리 끝을 확인하지 못해 기존 분리 결과 유지');
    const ornaments = job.repair?.review?.accessories;
    if (ornaments?.corrected) details.push('장식 '+ornaments.corrected+'개 윤곽 보완 · SAM 2.1');
    if (ornaments?.merged) details.push('나뉜 조각을 원래 장식 '+ornaments.merged+'개로 연결');
    if (job.repair?.duplicates) details.push('이미 그려진 부위와 겹치는 중복 파츠 '+job.repair.duplicates+'개 제외');
    if (job.repair?.attempts > 1) details.push('복원 재시도');
    if (job.repair?.review?.attempts?.length > 1) details.push('재분리 검사');
    if (resolved) details.push('초기 분리 때 발견된 문제가 파츠 재생성 후 최종 검사에서는 감지되지 않았습니다.');
    const body = job.repair?.review?.body;
    if (body?.status === 'measured') details.push('전신 약 '+body.heights.toFixed(1)+'등신 · 다리 비율 측정');
    else if (body?.status === 'estimated') details.push('전신 약 '+body.heights.toFixed(1)+'등신 · 겹친 다리 폭 추정');
    else if (body?.status === 'height_only') details.push(body.joints?.status === 'measured'
      ? '전신 약 '+body.heights.toFixed(1)+'등신 · 관절 확인 · 종아리 폭 미확인' : '전신 높이만 측정');
    else if (body?.status === 'original') details.push('원본 구도 유지');
    else if (job.repair?.extended) details.push('전신 비율 미검사');
    if (job.repair?.review?.seam_retries) details.push('잘린 윤곽이 맞지 않아 '+job.repair.review.seam_retries+'회 재생성');
    if (body?.seams?.length) details.push('원화와 확장부 경계 '+body.seams.length+'곳 확인');
    if (qa?.hair_poses && Number.isFinite(qa.scalp_skin_poses)) {
      details.push('고개 회전 '+qa.hair_poses+'자세 중 정수리 피부 노출 '+qa.scalp_skin_poses+'자세');
      if (qa.hole_poses) issues.push('머리카락 사이에 새 틈이 감지된 자세가 '+qa.hole_poses+'개 있어요. 얼굴 보기에서 양쪽으로 돌려 보세요.');
      if (qa.scalp_skin_poses) issues.push('일부 각도에서 정수리에 피부색이 보여요. 직접 움직이기에서 고개를 돌려 확인해 주세요.');
    } else if (qa) {
      issues.push('머리카락 사이의 틈과 피부 노출을 검사하지 못했어요.');
    }
    if (collar?.status==='measured' && collar.poses) {
      details.push('목 주변 '+collar.poses+'개 자세 검사 · 틈 감지 '+collar.affected+'개');
      if (collar.affected) issues.push('일부 자세에서 목 주변에 작은 틈이 감지됐어요. 상반신을 확대해 귀와 옷깃 주변을 확인해 주세요.');
    } else if (collar?.status==='unavailable') {
      issues.push('목 주변의 틈을 검사하지 못했어요.');
    }
    if (qa?.face_poses && Number.isFinite(qa.jaw_rms_fraction)) {
      details.push('얼굴 '+qa.face_poses+'자세 · 턱선 변형 최대 '+(100*qa.jaw_rms_fraction).toFixed(2)+'% (얼굴 폭 기준 RMS)');
    }
    const reaction = job.bodyMotion?.response;
    if (reaction?.frames) {
      details.push('머리와 옷의 강도 변경 시 턱 이동 최대 '+reaction.jaw_peak_px.toFixed(2)+' px');
      const regions = reaction.regions || {};
      const times = [];
      for (const [id, label] of [['FrontHair','앞머리'],['BackHair','뒷머리'],['Panel','치마'],['Upper','상의'],
                                 ['SleeveL','왼소매'],['SleeveR','오른소매']]) {
        if (regions[id]) times.push(label+' '+(regions[id].settle_ms/1000).toFixed(2)+'초');
      }
      if (times.length) details.push('테스트 동작이 멈춘 뒤 잔동작 시간 · '+times.join(' / '));
    }
    if (job.verified) details.push('메시 변형 검사 완료');
    details.push(job.reusedLayers ? '저장된 PSD 사용' : elapsed(job));
    section('복원과 검증');
    showReport(groups);
    if (job.state==='complete') brief.push(job.reusedLayers ? '저장한 PSD 사용' : elapsed(job));
    $('info').textContent = brief.join(' · ');
    $('resultTitle').textContent = job.state !== 'complete' ? (job.state === 'error' ? '작업 확인 필요' : '작업 중단') :
      hasModel ? (job.rig === 'draft' ? '기본 모델 초안 완성' :
        attention ? '모델 생성 완료 · 확인 필요' : 'Live2D 모델 완성') : '원화 완성';
    $('upgrade').hidden = !job.upgradeReady;
    $('upgrade').textContent = hasModel?'저장한 파츠로 업데이트':'저장한 파츠로 이어서 만들기';
    $('useArt').hidden = !job.files.includes('portrait.png');
    $('useArt').firstChild.textContent = hasModel ? '원화부터 다시 만들기 ' : '이 원화로 모델 만들기 ';
    message('warning',[job.error,...warnings,...issues].filter(Boolean).join(' '));
  }
  function setHairPower(value) {
    const n=Number(value);
    const label=n===0?'기존':n<35?'살짝 더':n<75?'강하게':n<95?'과하게':'매우 과하게';
    $('hairPower').value=n;
    $('hairPowerLabel').textContent=label+' · '+n;
    $('hairPower').setAttribute('aria-valuetext',label+' '+n);
    all('[data-power]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.power)===n)));
  }
  function choose(job, populate=true) {
    if (current?.id!==job?.id) $('sources').open = $('report').open = false;
    current = job;
    selectedView = '';
    if (job?.id) history.replaceState(null,'','#'+job.id);
    else history.replaceState(null,'',location.pathname);
    if (job && populate) {
      upload = null;
      $('fileName').textContent = '클릭하거나 이미지를 놓으세요';
      setMode(job.prompt ? 'prompt':'upload');
      $('prompt').value = job.prompt;
      $('generator').value = job.generator || 'qwen';
      library(job.lora);
      $('seed').value = job.prompt ? job.seed : '';
      $('background').value = job.background;
      $('repair').checked = job.repairRequested !== false;
      $('redraw').checked = job.redrawRequested !== false;
      restoreSettings(job);
      setHairPower(job.hairPower ?? 60);
      setSize(job.resolution);
      count();
    }
    notice();
    render();
  }
  function reset() {
    library();
    $('prompt').value = $('file').value = $('seed').value = '';
    $('fileName').textContent = '클릭하거나 이미지를 놓으세요';
    $('background').value = 'auto';
    $('repair').checked = !caps.lowVram;
    $('redraw').checked = !caps.lowVram;
    setHairPower(60);
    restoreSettings();
    upload = null;
    setSize(caps.lowVram ? 1024 : 1280);
    count();
    choose(null);
  }
  function showResult() {
    if (matchMedia('(max-width:850px)').matches) document.querySelector('.result').scrollIntoView({behavior:reduced?'instant':'smooth'});
  }
  async function submit(model,source,reuseLayers=false,redress=false) {
    if (active || submitting) return;
    const payload = {mode:source?'reuse':mode, resolution, model, background:$('background').value,
      repair:$('repair').checked, redraw:$('redraw').checked, hairPower:Number($('hairPower').value)};
    if (caps.controls) payload.controls = currentParameters();
    if ((!source || redress) && caps.tailoring && $('dress').checked) {
      if (!$('height').reportValidity()) return;
      if (!$('outfit').value.trim()) {
        $('outfit').focus();
        return notice('입힐 의상을 입력하거나 의상 예시를 골라 주세요.');
      }
      payload.design = {height:Number($('height').value),build:$('bodyType').value,outfit:$('outfit').value.trim()};
    }
    if (source) Object.assign(payload,{source:source.id,reuseLayers});
    else if (mode === 'prompt') {
      payload.prompt = $('prompt').value.trim();
      if (!payload.prompt) { $('prompt').focus(); return notice('캐릭터의 특징을 입력하거나 예시를 선택하세요.'); }
      if (!$('seed').validity.valid) { $('options').open = true; $('seed').reportValidity(); return; }
      payload.seed = $('seed').value ? Number($('seed').value) : null;
      payload.generator = $('generator').value;
      if (loadingLora) return;
      if ($('lora').value && !$('loraSettings').hidden) {
        payload.lora={id:$('lora').value,strength:Number($('loraStrength').value),trigger:$('loraTrigger').value.trim()};
      }
    } else {
      if (!upload) return notice('먼저 원화 한 장을 선택하세요.');
      Object.assign(payload,upload);
    }
    submitting = true; controls(); notice();
    try {
      const job = await request('/api/jobs',payload);
      active = job.id;
      jobs.unshift(job);
      choose(job,false);
      showResult();
    } catch (err) { notice(err.message); }
    finally { submitting = false; controls(); }
  }
  async function pickFile(file) {
    if (!file) return;
    if (!['image/png','image/jpeg','image/webp'].includes(file.type)) return notice('PNG, JPG, WebP만 불러올 수 있습니다.');
    if (file.size > 20*1024**2) return notice('20 MB 이하의 파일을 선택하세요.');
    const reader = new FileReader();
    reader.onerror = () => notice('파일을 읽지 못했습니다.');
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => notice('이미지를 읽을 수 없습니다.');
      img.onload = () => {
        if (Math.max(img.width,img.height)>8192 || img.width*img.height>24000000) return notice('긴 변 8192px, 2400만 픽셀 이하의 이미지를 선택하세요.');
        upload = {image:reader.result,name:file.name};
        $('fileName').textContent = file.name;
        setMode('upload');
        choose(null);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  }
  function listHistory() {
    const list = $('historyList');
    list.replaceChildren();
    if (!jobs.length) list.textContent = '아직 제작 기록이 없습니다.';
    for (const job of jobs) {
      const button = document.createElement('button');
      if (job.files.includes('portrait.png')) {
        const image = new Image();
        image.loading = 'lazy'; image.alt = ''; image.src = mediaUrl(job,'portrait.png'); button.append(image);
      } else button.append(icon('spark'));
      const label = document.createElement('span'), title = document.createElement('strong'), sub = document.createElement('small');
      title.textContent = job.name;
      const date = new Date(job.createdAt).toLocaleString('ko-KR',{month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});
      const engine = job.prompt ? ({h3:'H3',anima:'Anima',qwen:'Qwen'}[job.generator] || 'Qwen')+(job.lora?' + LoRA':'') : '파일';
      const hair = job.hairRigVersion ? '헤어 v'+job.hairRigVersion : 'Live2D';
      const kind = job.faceCount ? '표정 '+job.faceCount+'종' : job.strands ? hair+' '+job.strands+'가닥' : job.model ? 'Live2D' : '원화';
      const face = job.faceRig?.model === 'head_mesh_v3' ? '입체 얼굴 v3' : '';
      sub.textContent = [date,engine,kind,face,labels[job.state]].filter(Boolean).join(' · ');
      label.append(title,sub);
      button.append(label);
      button.onclick = () => { $('historyDialog').close(); choose(job); showResult(); };
      list.append(button);
    }
  }
  function connectionError() {
    online = false;
    controls();
    notice('제작 서버와 연결이 끊겼습니다. 실행 창을 확인하세요. 자동으로 다시 연결합니다.');
  }
  async function refresh(first=false) {
    const result = await request('/api/studio');
    jobs = result.jobs;
    caps = result.capabilities;
    active = jobs.find(job => job.state === 'running')?.id;
    if (!online) notice();
    online = true;
    createParameters();
    $('matteHint').hidden = !caps.matting?.includes('hybrid');
    for (const option of all('#background [data-matte]')) {
      option.disabled = !caps.matting?.includes(option.value);
      option.textContent = option.dataset.matte + (!option.disabled ? '' :
        caps.matting ? ' (미설치)' : ' (서버 재시작)');
    }
    $('hairPower').disabled = !caps.hairPower;
    all('[data-power]').forEach(b=>b.disabled = !caps.hairPower);
    if (!caps.hairPower) $('hairHelp').textContent='현재 서버에서는 기본 강도만 적용돼요. YeoulStudio.cmd를 다시 실행하면 강도를 바꿀 수 있어요.';
    for (const option of $('generator').options) {
      option.disabled=!engineReady(option.value);
      option.textContent=engines[option.value]+(option.disabled?' (미설치)':'');
    }
    if (first && jobs.length) choose(jobs.find(j => j.id === location.hash.slice(1)) || jobs.find(j => j.id === active) || jobs[0]);
    else if (first || current) {
      if (current) {
        const next = jobs.find(j => j.id === current.id) || null;
        if (next?.files.includes('preview.mp4') && !current.files.includes('preview.mp4')) selectedView = 'preview.mp4';
        current = next;
      }
      render();
    }
    const fallback=Object.keys(engines).find(engineReady);
    if (!engineReady($('generator').value) && fallback) {
      $('generator').value=fallback;
      library();
    }
    if (first && caps.lowVram) {
      setSize(1024);
      $('repair').checked = $('redraw').checked = false;
      if (caps.prepare) setMode('upload');
    } else if (!fallback && caps.prepare) setMode('upload');
    if (!caps.prepare || !caps.rig) notice('분리 도구가 준비되지 않았습니다. 로컬 모델 경로와 Python 환경을 확인하세요.');
    else if (caps.lowVram) notice('저메모리 모드 · 파츠 분리와 깊이 계산을 따로 실행합니다. 처음에는 1024px 원화 업로드를 권장합니다.');
    else if (!fallback) notice('이미지 생성 모델을 찾지 못했습니다. 원화 파일을 불러올 수 있습니다.');
    controls();
  }
  async function poll() {
    try {
      if (!online) await refresh(!current && !upload && !$('prompt').value);
      else if (active) {
        const job = await request('/api/jobs/'+active);
        const index = jobs.findIndex(j => j.id === job.id);
        if (index !== -1) jobs[index] = job;
        if (job.state !== 'running') active = null;
        if (current?.id === job.id) {
          if (job.files.includes('preview.mp4') && !current.files.includes('preview.mp4')) selectedView = 'preview.mp4';
          else if (job.files.includes('portrait.png') && !current.files.includes('portrait.png')) selectedView = 'portrait.png';
          current = job; render();
        } else controls();
        if ($('historyDialog').open) listHistory();
      }
    } catch { connectionError(); }
    finally { setTimeout(poll,active ? 1200 : 3000); }
  }
  all('[data-mode]').forEach(b => b.onclick = () => {
    setMode(b.dataset.mode); notice();
    if (!current || (mode === 'upload' && upload)) choose(null);
  });
  all('[data-size]').forEach(b => b.onclick = () => setSize(Number(b.dataset.size)));
  all('[data-example]').forEach(b => b.onclick = () => {
    $('prompt').value = examples[Number(b.dataset.example)]; $('seed').value = '';
    notice(); count(); controls();
  });
  $('new').onclick = reset;
  $('resume').onclick = () => { choose(jobs.find(j => j.id === active)); showResult(); };
  $('prompt').oninput = () => { count(); notice(); controls(); };
  $('generator').onchange = () => library();
  $('lora').onchange = () => pickLora();
  $('loraStrength').oninput = strengthLabel;
  $('loraImport').onclick = () => $('loraFile').click();
  $('loraFile').onchange = () => {
    const [file]=$('loraFile').files;
    $('loraFile').value='';
    if (file) library(null,file);
  };
  $('defaults').onclick = () => setParameters(caps.controls);
  $('dress').onchange = controls;
  $('outfit').oninput = controls;
  all('[data-style]').forEach(b => b.onclick = () => {
    $('outfit').value = outfits[b.dataset.style];
    notice();
    controls();
  });
  $('redress').onclick = () => submit(true,current,false,true);
  $('seed').oninput = controls;
  $('hairPower').oninput = event=>setHairPower(event.target.value);
  all('[data-power]').forEach(b=>b.onclick=()=>setHairPower(b.dataset.power));
  $('random').onclick = () => { $('seed').value = ''; controls(); };
  $('build').onclick = () => submit(true);
  $('only').onclick = () => submit(false);
  $('useArt').onclick = () => submit(true,current);
  $('upgrade').onclick = () => submit(true,current,true);
  $('tryStage').onclick = () => {
    const job = current;
    const video = $('media').querySelector('video');
    const resume = video && !video.paused;
    video?.pause();
    window.openPortraitStage(job,values => {
      if (current?.id !== job.id) return;
      if (values) {
        if (values.hair!=null) setHairPower(values.hair);
        if (values.cloth!=null) setParameters({cloth_power:values.cloth});
        notice('흔들림 설정을 가져왔어요. 저장한 파츠로 업데이트하면 새 모델에 반영돼요.');
      }
      if (resume && video.isConnected) video.play().catch(()=>{});
    });
  };
  $('drop').onclick = () => $('file').click();
  $('file').onchange = e => { pickFile(e.target.files[0]); e.target.value = ''; };
  $('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('drag'); };
  $('drop').ondragleave = () => $('drop').classList.remove('drag');
  $('drop').ondrop = e => { e.preventDefault(); $('drop').classList.remove('drag'); pickFile(e.dataTransfer.files[0]); };
  $('showHistory').onclick = async () => {
    try { await refresh(); listHistory(); $('historyDialog').showModal(); }
    catch { connectionError(); }
  };
  $('closeHistory').onclick = () => $('historyDialog').close();
  $('cancel').onclick = async () => {
    if (!active || !confirm('진행 중인 작업을 중단할까요? 이미 완성된 파일은 유지됩니다.')) return;
    try { await request('/api/jobs/'+active+'/cancel',{}); }
    catch (err) { notice(err.message); }
  };
  $('fullscreen').onclick = () => document.fullscreenElement ? document.exitFullscreen() : $('stage').requestFullscreen();
  document.addEventListener('visibilitychange',() => {
    if (!document.hidden && !active && !submitting) refresh().catch(connectionError);
  });
  window.addEventListener('hashchange',() => {
    const match = jobs.find(job => job.id === location.hash.slice(1));
    if (match) choose(match);
  });
  poll();
})();
