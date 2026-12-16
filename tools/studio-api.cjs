'use strict';
// One GPU worker per local server. A browser may disconnect and rejoin mid-job.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {creatorVersion} = require('./studio-port.cjs');
const {spawn, execFile} = require('node:child_process');

const root = path.resolve(__dirname, '..');
const local = path.join(root, '.local');
const studio = path.join(local, 'studio');
const jobs = path.join(studio, 'jobs');
const python = path.join(local, 'seethrough-venv', 'Scripts', 'python.exe');
const stagePlayer = require('./studio-stage.cjs').player(python,root);
const lowVram = process.env.YEOUL_LOW_VRAM === '1';
const liveReady = () => exists(python) && exists(path.join(root,'.venv','psm.dll'))
  && exists(path.join(__dirname,'portrait_stage.py'));
const matteModels = ['ben3','birefnet','hybrid'];
const imagePython = process.env.YEOUL_IMAGE_PYTHON || path.join(local, 'image-venv', 'Scripts', 'python.exe');
const qwenRoot = process.env.ATUBER_IMAGE_MODEL || 'I:/MODELS/Qwen-Image-2.1-Turbo';
const comfy = process.env.ATUBER_COMFY_DIR || path.join(process.env.LOCALAPPDATA || '',
  'Comfy-Desktop/ComfyUI-Installs/ComfyUI/ComfyUI');
const h3Root = process.env.ATUBER_H3_MODELS || 'I:/MODELS/H3';
const animaRoot = process.env.ATUBER_ANIMA_MODELS || 'I:/MODELS/Anima';
const loras = require('./studio-loras.cjs').library(animaRoot,h3Root);
const h3Python = process.env.YEOUL_H3_PYTHON || path.join(comfy,'.venv/Scripts/python.exe');
const h3Precision = process.env.ATUBER_H3_PRECISION === 'int8_convrot' ? 'int8_convrot' : 'bf16';
const lockFile = path.join(studio,'worker.lock');
const models = process.env.SEETHROUGH_MODELS || 'I:/models/see-through';
const uuid = /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/;
const assets = {
  'original.png': 'original.png', 'portrait.png': 'portrait.png',
  'body-base.png':'tailor/body-base.png', 'outfit.png':'tailor/outfit.png',
  'design.json':'tailor/design.json',
  'completed.png':'run/repair/dressed.png', 'underpaint.png':'run/repair/underpaint.png',
  'preview.mp4': 'preview.mp4', 'model.zip': 'model.zip', 'artwork.zip': 'artwork.zip',
  'poses.png': 'run/portrait-rig/preview.png', 'draft.png': 'run/rig/preview.png',
  'expressions.png':'run/portrait-rig/expressions.png','expressions.mp4':'expressions.mp4',
  'performance.mp4':'performance.mp4','comparison.mp4':'comparison.mp4',
  'portrait.cmo3': 'run/rig/portrait.cmo3', 'layers.psd': 'run/portrait.psd'
};
const types = {'.png':'image/png', '.mp4':'video/mp4', '.zip':'application/zip', '.json':'application/json'};
const controls = Object.freeze({cloth_power:70,cloth_lag:60,buoyancy:60,ink:45,gaze:60,hair_layers:68});
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const jobPath = (job, file) => path.join(jobs, job.id, file);
const exists = file => fs.statSync(file, {throwIfNoEntry:false})?.isFile() || false;
let active = null;
function requireInput(ok, reason, status = 400) {
  if (!ok) throw Object.assign(new Error(reason), {status});
}
function capability() {
  const layers = ['seethroughv0.0.2_layerdiff3d', 'seethroughv0.0.1_marigold']
    .every(folder => exists(path.join(models,folder,'model_index.json')));
  const prepare = exists(python) && exists(path.join(__dirname, 'prepare-portrait.py'));
  const ort = prepare && exists(path.join(local,'seethrough-venv/Lib/site-packages/onnxruntime/__init__.py'));
  const matting = matteModels.filter(name => ort && (name==='hybrid'
    ? exists(path.join(local,'matting/ben3.onnx')) && exists(path.join(local,'anime-seg/isnetis.onnx'))
      && exists(path.join(__dirname,'portrait_wisps.py'))
    : exists(path.join(local,'matting',name+'.onnx'))));
  const generate = prepare && exists(imagePython) && exists(path.join(__dirname, 'generate-portrait.py'))
    && exists(path.join(qwenRoot,'model_index.json'));
  const h3 = prepare && exists(h3Python) && exists(path.join(__dirname,'generate-h3-portrait.py'))
    && exists(path.join(comfy,'comfy_extras/nodes_minimax_h3.py'))
    && ['diffusion_models/minimax_h3_image_pruned_'+h3Precision+'.safetensors',
      'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors',
      'vae/minimax_h3_image_vae_fp16.safetensors'].every(file => exists(path.join(h3Root,file)));
  const anima = prepare && exists(h3Python) && exists(path.join(__dirname,'generate-anima-portrait.py'))
    && exists(path.join(comfy,'comfy/text_encoders/anima.py'))
    && ['diffusion_models/anima-base-v1.0.safetensors','text_encoders/qwen_3_06b_base.safetensors',
        'vae/qwen_image_vae.safetensors'].every(file => exists(path.join(animaRoot,file)));
  const rig = prepare && layers && exists(path.join(local,'see-through/inference/scripts/inference_psd.py'));
  const editor = exists(path.join(local,'psd2live/runtime/bin/java.exe'));
  const tailoring = generate && exists(path.join(__dirname,'portrait_tailor.py'))
    && exists(path.join(__dirname,'restore-portrait.py')) && exists(path.join(local,'structure-ort/onnxruntime/__init__.py'))
    && exists(path.join(process.env.YEOUL_STRUCTURE_MODELS || 'I:/MODELS/Yeoul-Structure','dw-ll_ucoco_384.onnx'));
  return {generate, h3, anima, lora:true, resumeSplit:true, prepare, rig, editor, repair:generate && exists(path.join(root,'tools/restore-portrait.py')),
    matting, hairWisps:true, hairPower:true, partRedraw:true, creatorVersion, controls, tailoring,
    liveStage:liveReady(), lowVram,
    expressions:exists(path.join(__dirname,'portrait_expressions_fit.py')),
    example:exists(path.join(studio,'example.mp4'))};
}
// Avoid running a second worker if a second viewer was started on another port.
function alive(pid) {
  if (!Number.isSafeInteger(pid) || pid < 1) return false;
  try { process.kill(pid, 0); return true; } catch (err) { return err.code === 'EPERM'; }
}
function acquire(job) {
  fs.mkdirSync(studio, {recursive:true});
  if (exists(lockFile)) {
    let lock;
    try { lock = read(lockFile); } catch { /* An interrupted write or concurrent startup. */ }
    requireInput(lock ? !alive(lock.pid) : Date.now()-fs.statSync(lockFile).mtimeMs > 30000,
      '다른 창에서 제작 중입니다. 작업이 끝난 뒤 다시 시도하세요.',409);
    fs.unlinkSync(lockFile);
  }
  try { fs.writeFileSync(lockFile,JSON.stringify({pid:process.pid,id:job.id}),{flag:'wx'}); }
  catch (err) {
    if (err.code !== 'EEXIST') throw err;
    requireInput(false,'다른 창에서 제작 중입니다.',409);
  }
}
function release(job) {
  if (exists(lockFile) && read(lockFile).id === job.id) fs.unlinkSync(lockFile);
}
function save(job, updates) {
  Object.assign(job, updates);
  const file = jobPath(job, 'job.json');
  fs.writeFileSync(file + '.tmp', JSON.stringify(job, null, 2), 'utf8');
  fs.renameSync(file + '.tmp', file);
}
function load(id) {
  requireInput(uuid.test(id), '작업을 찾을 수 없습니다.', 404);
  if (active?.job.id === id) return active.job;
  const file = path.join(jobs, id, 'job.json');
  requireInput(exists(file), '작업을 찾을 수 없습니다.', 404);
  const job = read(file);
  requireInput(job.id === id, '작업 기록이 올바르지 않습니다.');
  if (job.state === 'running' && !alive(job.owner)) {
    save(job, {state:'error', finishedAt:Date.now(), error:'서버가 종료되어 중단됐습니다. 저장된 원화로 다시 시작할 수 있습니다.'});
  }
  return job;
}
function upgradeReady(job) {
  const done=job.state==='complete' && job.rig==='portrait';
  const savedRetry=job.state==='complete' && job.rig==='draft' &&
    ['portrait.psd','portrait.psd.json','portrait_depth.psd','portrait.png','run.json',
     'portrait-rig/rig.json','portrait-rig/motion-checks.json','portrait-rig/geometry-checks.json',
     'portrait-rig/hair-checks.json'].every(name=>exists(jobPath(job,'run/retry/'+name)));
  const interrupted=['error','cancelled'].includes(job.state) || savedRetry;
  if (!(done || interrupted) || !job.files.includes('portrait.png')) return false;
  return ['portrait.psd','portrait.psd.json','portrait_depth.psd',done?'portrait-rig/rig.json':'run.json',
          ...(interrupted?['portrait.png']:[])].every(name=>exists(jobPath(job,'run/'+name)));
}
// Read the winning rig, not the installed generator version. The first split
// can be replaced by a retry or by an approved redraw.
function faceRig(report) {
  const surface = report.face_surface;
  if (!surface?.model) return;
  const offset = surface.mesh?.chin_offset_px;
  const chin = Array.isArray(offset) && offset.length === 2 && offset.every(Number.isFinite);
  return {model:surface.model,chin};
}
function describe(job) {
  const result={...job, upgradeReady:upgradeReady(job)};
  // Earlier Studio releases stored this only in run.json. Keep their
  // archives immutable and never label a PSD2Live fallback as a mesh rig.
  if (!result.faceRig && job.rig==='portrait' && job.state==='complete') {
    try { result.faceRig=faceRig(read(jobPath(job,'run/run.json'))); }
    catch { /* Partial history can still be viewed. */ }
  }
  if (result.upgradeReady && job.error?.includes('".join(sorted(')) {
    result.error='눈 파츠를 좌우로 구분하지 못해 리깅 단계에서 멈췄습니다. 저장한 파츠로 이어서 만들 수 있어요.';
  }
  return result;
}
function history() {
  if (!fs.existsSync(jobs)) return [];
  const all = [];
  for (const id of fs.readdirSync(jobs).filter(id => uuid.test(id))) {
    try { all.push(describe(load(id))); } catch { /* Keep other jobs available if one manifest is unreadable. */ }
  }
  return all.sort((a,b) => b.createdAt - a.createdAt);
}
function publish(job, ...names) {
  const files = names.filter(name => exists(jobPath(job, assets[name])));
  save(job, {files:[...new Set([...job.files, ...files])]});
}
async function body(req,limit=28 * 1024 ** 2) {
  const chunks = [];
  let bytes = 0;
  requireInput(req.headers['content-type']?.split(';')[0] === 'application/json' &&
    req.headers['x-yeoul'] === 'studio', '제작 화면에서 다시 시도하세요.', 403);
  requireInput(!(Number(req.headers['content-length']) > limit), '20 MB 이하의 이미지를 선택하세요.', 413);
  for await (const chunk of req) {
    bytes += chunk.length;
    requireInput(bytes <= limit, '20 MB 이하의 이미지를 선택하세요.', 413);
    chunks.push(chunk);
  }
  try { return JSON.parse(Buffer.concat(chunks).toString('utf8')); }
  catch { requireInput(false, '입력 형식을 확인하세요.'); }
}
function settings(input,base=controls) {
  const values=input===undefined?{}:input;
  requireInput(values && !Array.isArray(values) && typeof values==='object' &&
    Object.keys(values).every(k=>Object.hasOwn(controls,k)), '제작 옵션을 확인하세요.');
  const out={};
  for (const key of Object.keys(controls)) {
    const n=Object.hasOwn(values,key) ? values[key] : (base?.[key]??controls[key]);
    requireInput(Number.isInteger(n) && n>=0 && n<=100,'움직임과 선명도는 0~100 사이의 정수로 선택하세요.');
    out[key]=n;
  }
  return out;
}
function designFor(input, caps) {
  if (input==null) return null;
  requireInput(Number.isInteger(input.height) && input.height>=145 && input.height<=205,
    '키는 145~205cm 사이의 정수로 입력하세요.');
  requireInput(['slim','balanced','athletic','soft'].includes(input.build),'기본 체형을 선택하세요.');
  requireInput(typeof input.outfit==='string' && input.outfit.trim() && input.outfit.length<=500,
    '만들 의상을 500자 이내로 입력하세요.');
  requireInput(caps.tailoring,'맞춤 의상에는 로컬 Qwen 편집 모델과 골격 분석 모델이 필요해요.',503);
  return {height:input.height,build:input.build,outfit:input.outfit.trim()};
}
function create(input) {
  requireInput(!active, '진행 중인 작업이 끝난 뒤 다시 시도하세요.', 409);
  const caps = capability();
  const {mode, model = true, resolution = lowVram ? 1024 : 1280, background = 'auto', reuseLayers=false} = input || {};
  requireInput(typeof reuseLayers==='boolean' && (!reuseLayers || (mode==='reuse' && model===true)),
    '저장된 모델에서만 파츠를 재사용할 수 있습니다.');
  const design=designFor(input?.design,caps);
  requireInput(!design || !reuseLayers,'의상을 다시 만들 때는 파츠도 새로 분리해야 해요.');
  const hairPower=input?.hairPower===undefined ? 60 : input.hairPower;
  requireInput(Number.isInteger(hairPower) && hairPower>=0 && hairPower<=100,'머리카락 강도는 0~100 사이의 정수로 선택하세요.');
  requireInput(['prompt','upload','reuse'].includes(mode), '입력 방식을 선택하세요.');
  requireInput(input.repair===undefined || typeof input.repair==='boolean','복원 설정을 확인하세요.');
  requireInput(input.redraw===undefined || typeof input.redraw==='boolean','파츠별 AI 재생성 설정을 확인하세요.');
  requireInput(typeof model === 'boolean' && [1024,1280,1536].includes(resolution)
    && ['auto','keep','remove',...matteModels].includes(background), '제작 설정을 다시 확인하세요.');
  if (mode !== 'reuse' && matteModels.includes(background))
    requireInput(caps.matting.includes(background), '선택한 배경 제거 모델과 ONNX Runtime 설치를 확인하세요.', 503);
  requireInput(caps.prepare && (!model || caps.rig), '로컬 분리 환경이 없습니다. 설치 안내를 확인하세요.', 503);
  let prompt = '', name = '', upload, source, previous;
  let generator = null, matte = background, adapter;
  requireInput(input.lora==null || mode==='prompt','원화를 생성할 때만 LoRA를 지정할 수 있습니다.');
  let seed = input.seed ?? crypto.randomInt(1, 2147483647);
  requireInput(Number.isInteger(seed) && seed >= 0 && seed <= 2147483647, '시드는 0~2147483647 사이의 정수입니다.');
  if (mode === 'prompt') {
    generator = input.generator ?? 'qwen';
    requireInput(['h3','anima','qwen'].includes(generator),'사용할 수 없는 원화 생성 모델입니다.');
    requireInput(generator === 'qwen' ? caps.generate : caps[generator], '선택한 원화 생성 환경을 찾지 못했습니다.', 503);
    if (input.lora!=null) adapter=loras.resolve(generator,input.lora);
    requireInput(typeof input.prompt === 'string' && input.prompt.trim() && input.prompt.length <= 800,
      '캐릭터 설명을 800자 이내로 입력하세요.');
    prompt = input.prompt.trim();
    name = prompt.replace(/\s+/g, ' ').slice(0, 60);
  } else if (mode === 'upload') {
    requireInput(typeof input.image === 'string' && /^data:image\/(?:png|webp|jpeg);base64,/.test(input.image),
      'PNG, JPG, WebP 파일을 선택하세요.');
    const [mime,encoded,...extra] = input.image.split(',');
    requireInput(!extra.length && encoded.length%4 === 0 && !/[^A-Za-z0-9+/=]/.test(encoded),
      '파일 인코딩을 확인하세요.');
    upload = Buffer.from(encoded, 'base64');
    requireInput(upload.length > 0 && upload.length <= 20 * 1024 ** 2, '20 MB 이하의 이미지를 선택하세요.', 413);
    const signature = upload.subarray(0,12).toString('hex');
    const format = {'data:image/png;base64':/^89504e470d0a1a0a/, 'data:image/jpeg;base64':/^ffd8ff/,
      'data:image/webp;base64':/^52494646.{8}57454250/};
    requireInput(format[mime].test(signature) && upload.toString('base64') === encoded, '이미지 파일이 올바르지 않습니다.');
    name = typeof input.name === 'string' && input.name.trim() ? path.basename(input.name).slice(0,80) : '가져온 원화';
  } else {
    requireInput(typeof input.source === 'string', '저장된 원화를 선택하세요.');
    const prev = previous = load(input.source);
    if (reuseLayers) requireInput(upgradeReady(prev),'저장된 PSD와 분리 정보를 확인하세요.');
    requireInput(prev.files.includes('portrait.png') && exists(jobPath(prev,'portrait.png')), '원화가 아직 준비되지 않았습니다.');
    source = jobPath(prev, 'portrait.png');
    name = prev.name;
    prompt = prev.prompt;
    seed = prev.seed;
    generator = prev.generator || (prompt ? 'qwen' : null);
    matte = design ? background : prev.background;
  }
  const job = {id:crypto.randomUUID(), mode, generator, prompt, name, seed, resolution, background:matte, model, owner:process.pid,
    repairRequested:input.repair??!lowVram, redrawRequested:input.redraw??!lowVram, hairPower,
    controls:settings(input.controls,previous?.controls),design:design || previous?.design || undefined,
    dressRequested:Boolean(design),
    createdAt:Date.now(), state:'running', stage: mode === 'prompt' ? 'generate' : design ? 'tailor' : 'prepare', files:[]};
  if (previous) job.source = previous.id;
  if (adapter || previous?.lora) job.lora = adapter?.item ?? previous.lora;
  if (reuseLayers) Object.assign(job,{reusedLayers:true,resolution:previous.resolution,
    repairRequested:previous.repairRequested!==false});
  acquire(job);
  try {
    stagePlayer.dispose();
    fs.mkdirSync(path.join(jobs, job.id), {recursive:true});
    if (upload) fs.writeFileSync(jobPath(job, 'upload.bin'), upload);
    if (design) {
      fs.writeFileSync(jobPath(job,'body-spec.json'),JSON.stringify(design),'utf8');
      if (source) {
        const base=jobPath(previous,'tailor/body-base.png');
        job.useFittedBase=Boolean(previous.design && exists(base));
        if (job.useFittedBase && previous.design.height===design.height && previous.design.build===design.build) {
          fs.copyFileSync(jobPath(previous,assets['design.json']),jobPath(job,'previous-body.json'),fs.constants.COPYFILE_EXCL);
          job.keepBody=true;
        }
        fs.copyFileSync(job.useFittedBase?base:source,jobPath(job,'reference.png'),fs.constants.COPYFILE_EXCL);
      }
    } else if (source) {
      fs.copyFileSync(source,jobPath(job,'portrait.png'),fs.constants.COPYFILE_EXCL);
      if (previous.design) {
        job.fitCheck=previous.fitCheck;
        job.outfitReview=previous.outfitReview;
        fs.mkdirSync(jobPath(job,'tailor'));
        for (const asset of ['body-base.png','outfit.png','design.json']) {
          const from=jobPath(previous,assets[asset]);
          if (exists(from)) fs.copyFileSync(from,jobPath(job,assets[asset]),fs.constants.COPYFILE_EXCL);
        }
      }
    }
    if (!design && previous && exists(jobPath(previous,'portrait.wisps.json')))
      fs.copyFileSync(jobPath(previous,'portrait.wisps.json'),jobPath(job,'portrait.wisps.json'),fs.constants.COPYFILE_EXCL);
    if (mode === 'prompt') fs.writeFileSync(jobPath(job,'prompt.txt'), prompt, 'utf8');
    save(job, {});
  } catch (err) { release(job); throw err; }
  active = {job, child:null, cancelled:false, adapter:adapter?.file};
  run(active, caps).catch(err => console.error('[studio]', err));
  return job;
}

function cancel(id) {
  requireInput(active && id === active.job.id, '이미 종료된 작업입니다.', 409);
  const {child, job} = active;
  active.cancelled = true;
  if (child?.pid && child.exitCode === null && child.signalCode === null) {
    // Only the PID returned by spawn for this running job can be terminated.
    if (process.platform === 'win32') {
      execFile(path.join(process.env.SystemRoot, 'System32/taskkill.exe'),
        ['/PID', String(child.pid), '/T', '/F'], {windowsHide:true}, error => {
          if (error && child.exitCode === null) console.error('[studio] cancellation',error.message);
        });
    } else child.kill();
  }
  return job;
}
function execute(worker, stage, script, args, exe = python) {
  const {job} = worker;
  if (worker.cancelled) throw new Error('cancelled');
  save(job, {stage, step:null});
  const env = {...process.env, PYTHONUTF8:'1', HF_HUB_OFFLINE:'1', HF_HUB_DISABLE_TELEMETRY:'1',
    YEOUL_HAIR_POWER:String(job.hairPower), YEOUL_PART_REDRAW:job.redrawRequested?'1':'0',
    ...Object.fromEntries(Object.keys(controls).map(k=>['YEOUL_'+k.toUpperCase(),String(job.controls[k])])),
    YEOUL_FITTED_BODY:job.design ? jobPath(job,'tailor') : '',
    CUDA_DEVICE_ORDER:'PCI_BUS_ID', CUDA_VISIBLE_DEVICES:'0', PATH:path.dirname(process.execPath)+path.delimiter+process.env.PATH};
  const log = fs.createWriteStream(jobPath(job, 'worker.log'), {flags:'a'});
  log.on('error', err => console.error('[studio]',err.message));
  log.write('\n--- '+stage+' ---\n');
  return new Promise((resolve,reject) => {
    const child = worker.child = spawn(exe, ['-X','utf8','-B','-u',path.join(__dirname,script),...args.map(String)],
      {cwd:root, env, windowsHide:true, stdio:['ignore','pipe','pipe']});
    let tail = '', pass = 1, previous = -1;
    function onData(chunk) {
      log.write(chunk);
      const line = chunk.toString('utf8');
      tail = (tail+line).slice(-14000);
      if (stage === 'tailor') {
        if (line.includes('Fitting measured base')) job.step='골격과 체형 분석';
        if (line.includes('Refitting base')) job.step='골격 비율 보정';
        if (line.includes('Fitting local outfit')) {
          job.step='기본 몸에 의상 맞추기';
          publish(job,'body-base.png');
        }
        if (line.includes('Refitting garment')) job.step='관절 위치에 맞춰 의상 보정';
      }
      if (stage === 'generate') {
        if (/encoding character brief/.test(line)) job.step = '설명 해석';
        if (/Loading LoRA/.test(line)) job.step = 'LoRA 적용';
        if (/Generating portrait|sampling six steps/.test(line)) job.step = '이미지 생성';
        if (/decoding portrait/.test(line)) job.step = '이미지 변환';
      }
      if (line.includes('Fitting expressions')) job.step='로컬 DINOv2 · 표정 강도 조정';
      if (/Fitted \d+ new expressions/.test(line)) job.step='표정과 전신 자세 검사';
      // Both fresh splits and saved-PSD upgrades can run the redraw passes.
      if (stage !== 'split' && stage !== 'rig') return;
      if (line.includes('Measuring face, skeleton')) job.step = '얼굴 각도·골격·상대 깊이 분석';
      if (line.includes('Checking forehead and chin')) job.step = '이마와 턱의 회전 검사';
      const step = redrawStep(line);
      if (step) return save(job,{stage:'rig',step});
      if (stage !== 'split') return;
      if (line.includes('Measuring source anatomy')) job.step = '원화 신체 비율 추정';
      if (line.includes('Local repair pass')) job.step = line.includes('pass 2')?'복원 다시 시도':'원화 복원 준비';
      if (line.includes('Editing extended.png')) job.step = '잘린 영역 확장';
      if (line.includes('Editing labels.png')) job.step = '장식과 소품 찾기';
      if (line.includes('Editing clean.png')) job.step = '가려진 부분 복원';
      if (line.includes('Checking occluded support')) job.step = '소품 뒤 손가락과 손목 복원';
      if (/Editing hand\d+\.png/.test(line)) job.step = '소품을 내려놓은 손 비교';
      if (line.includes('Checking shoulder locks')) job.step = '옷깃과 겹친 머리카락 확인';
      if (line.includes('Editing fabric.png')) job.step = '머리카락에 가려진 옷깃 복원';
      if (line.includes('Editing locks.png')) job.step = '어깨에 닿는 머리 끝 연결';
      if (line.includes('Repair review')) job.step = '복원 검수 및 재분리';
      // Two diffusion passes, followed by the depth pass. Report real steps only.
      for (const match of job.stage === 'split' ? line.matchAll(/(\d+)\/30 \[/g) : []) {
        const value = Number(match[1]);
        if (value < previous) pass++;
        previous = value;
        job.step = '분리 '+pass+'차 · '+value+' / 30';
      }
      if (/\d+ layers: /.test(line)) save(job,{stage:'rig',step:null});
      if (line.includes('running marigold')) job.step = '깊이 추정';
      if (line.includes('PSD2Live') && job.stage === 'rig') job.step = '편집용 초안';
    }
    child.stdout.on('data',onData);
    child.stderr.on('data',onData);
    child.on('error',err => { tail += err.message; });
    child.on('close', code => {
      worker.child = null;
      log.end();
      if (code === 0 && !worker.cancelled) resolve();
      else reject(new Error(tail));
    });
  });
}
function redrawStep(line) {
  let step;
  for (const event of line.matchAll(/Redraw pass(?: +(\d+))?|Redraw QA|Redraw validation|Rebuilding rig/g)) {
    if (event[0].startsWith('Redraw pass')) step = '파츠별 AI 재생성'+(event[1]?' '+event[1]+'차':'');
    if (event[0] === 'Redraw QA') step = '재생성한 파츠의 모양과 색상 검사';
    if (event[0] === 'Redraw validation') step = '재생성한 파츠의 동작 검사';
    if (event[0] === 'Rebuilding rig') step = '검사 결과를 반영해 다시 리깅';
  }
  return step;
}
function message(stage, tail) {
  if (/LoRA incompatible|Missing LoRA/.test(tail)) return 'LoRA를 적용할 수 없습니다. 생성 모델에 맞는 파일을 다시 선택하세요.';
  if (/out of memory/i.test(tail)) return 'GPU 메모리가 부족합니다. 다른 GPU 작업을 종료하거나 분리 해상도를 낮춰 보세요.';
  const missing=tail.match(/^ValueError: Missing portrait layers: (.+)/m);
  if (missing) return '분리하지 못한 부위가 있습니다. '+missing[1].slice(0,160);
  return ({
    generate:'원화 생성에 실패했습니다. 로컬 이미지 모델과 실행 환경을 확인하세요.',
    tailor:'체형과 의상 정합 검사를 통과하지 못했습니다. 기본 몸과 제작 기록을 확인하세요.',
    prepare:'배경을 처리하지 못했습니다. 정면 캐릭터 한 명이 있는 투명 PNG 또는 단색 배경 그림을 사용하세요.',
    split:'자동 분리에 실패했습니다. 원화와 로컬 분리 모델을 확인하세요.',
    rig:'모델이 동작 검사를 통과하지 못했습니다. 양쪽 눈과 입이 보이는 그림을 사용해 보세요.',
    package:'내보내기 파일을 만들 수 없습니다. 남은 디스크 용량과 작업 기록을 확인하세요.'
  })[stage] || '작업을 완료하지 못했습니다. 작업 기록을 확인하세요.';
}
async function run(worker, caps) {
  const {job} = worker;
  const file = name => jobPath(job,name);
  const warnings = [];
  let state = 'complete', error;
  try {
    if (job.mode === 'prompt') {
      const script = {anima:'generate-anima-portrait.py',h3:'generate-h3-portrait.py',qwen:'generate-portrait.py'}[job.generator];
      const args = ['--prompt-file',file('prompt.txt'),'--output',file('original.png'),'--seed',job.seed,'--gpu',0];
      if (job.dressRequested) args.push('--body-spec',file('body-spec.json'));
      if (job.generator==='h3') args.push('--precision',h3Precision);
      if (job.lora) args.push('--lora',worker.adapter,'--strength',job.lora.strength,'--trigger='+job.lora.trigger);
      await execute(worker,'generate',script,args,job.generator==='qwen'?imagePython:h3Python);
      publish(job,'original.png');
    }
    const original = job.mode==='upload'?'upload.bin':job.mode==='reuse'?'reference.png':'original.png';
    if (job.dressRequested) {
      const args=[file(original),file('tailor'),'--body-spec',file('body-spec.json'),'--seed',job.seed,'--gpu',0];
      if (job.keepBody) args.push('--fitted-record',file('previous-body.json'));
      else if (job.mode==='prompt' || job.useFittedBase) args.push('--generated-base');
      await execute(worker,'tailor','portrait_tailor.py',args);
      const fitted=read(file('tailor/design.json'));
      if (!fitted.accepted) throw new Error('Unverified garment');
      const attempts=fitted.outfit_attempts;
      const chosen=fitted.chosen_attempt ?? attempts.length;
      const fit=attempts[chosen-1];
      if (!fit?.displacement || fit.issues?.length) throw new Error('Unverified clothing alignment');
      const outfitReview={chosen,attempts:attempts.length,status:fit.review?.status ?? 'unavailable',
        checked:Object.keys(fit.review?.votes || {}).length,missing:fitted.review_items || [],
        regions:fit.review?.locations?.filter(c=>c.vote>=0).length || 0,uncertain:fitted.uncertain_items || []};
      save(job,{fitCheck:fit.displacement,outfitReview});
    }
    if (job.design) publish(job,'body-base.png','outfit.png','design.json');
    if (job.mode !== 'reuse' || job.dressRequested) {
      await execute(worker,'prepare','prepare-portrait.py',[file(job.design?'tailor/outfit.png':original),
        file('portrait.png'),'--background',job.design && job.background==='keep'?'auto':job.background]);
    }
    if (!exists(file('portrait.png'))) throw new Error('Missing portrait');
    publish(job,'portrait.png');
    if (!job.model) return;

    try {
      if (job.reusedLayers) {
        await execute(worker,'rig','studio-upgrade.py',[jobPath(load(job.source),'run'),'--output',file('run')]);
      } else {
        await execute(worker,'split','auto-avatar.py',[file('portrait.png'),'--output',file('run'),
          '--rig',caps.editor?'both':'portrait','--resolution',job.resolution,'--seed',42,'--gpu',0,
          ...(job.repairRequested?[]:['--no-repair'])]);
      }
    } catch (err) {
      if (worker.cancelled || !exists(file('run/run.json'))) throw err;
      const result = read(file('run/run.json'));
      if (!result.portrait_model || result.portrait_error) throw err;
      warnings.push('편집용 초안은 만들지 못했습니다.');
    }
    const result = read(file('run/run.json'));
    const native = Boolean(result.portrait_model && !result.portrait_error);
    if (!native && !result.draft_model) throw new Error('Missing rig');
    const model = native ? 'run/portrait-rig/AutoAvatar.model3.json' : 'run/rig/portrait.model3.json';
    const verified = native && exists(file('run/portrait-rig/geometry-checks.json'));
    if (!native) warnings.push('자동 리깅에 실패해 PSD2Live 기본 초안을 제공합니다. 이 초안에는 이마와 턱의 깊이 보정이 적용되지 않았습니다.');
    else if (!verified) warnings.push('이 환경에서는 모델 동작 검사를 건너뛰었습니다.');
    const fitted = native && result.expression_fit;
    if (result.rebuild_warning) warnings.push(result.rebuild_warning);
    if (result.body_design && !result.body_design.bound) warnings.push('기본 몸과 새 의상의 관절을 맞추기 어려워 옷을 입은 원화에서 측정한 골격을 사용했어요.');
    if (result.structure_warning) warnings.push('분석 모델 또는 정렬된 원화가 없어 파츠 기준으로 리깅했습니다.');
    if (fitted?.warning) warnings.push(fitted.warning);
    if (native && !fitted) warnings.push('표정 미리보기와 로컬 강도 조정을 건너뛰었습니다.');
    const redraw = result.redraw;
    if (redraw?.warnings?.length) warnings.push(...redraw.warnings);
    const repair = result.repair;
    if (repair) {
      warnings.push(...(repair.warnings || []));
      if (repair.extension) publish(job,'completed.png');
      if (native && result.pose_guide) publish(job,'underpaint.png');
    }
    save(job, {layers:result.layers.length, strands:native ? result.moving_strands : null, verified, redraw,
      repair:repair ? {extended:Boolean(repair.extension),
        parts:native && result.pose_guide ? (result.registered_parts ?? repair.parts.length) : 0,
        duplicates:native ? Object.keys(result.excluded_duplicates || {}).length : 0,
        attempts:repair.attempts?.length || 0,review:repair.review} : undefined,
      hairRigVersion:native ? result.hair_rig_version : null,
      faceRig:native ? faceRig(result) : undefined,
      hairJoints:native ? result.hair_joints : null,
      hairStems:native ? result.hair_stems : null,
      hairBands:native ? result.hair_bands : null,
      headDetail:native ? result.head_detail : null,
      poseGuide:native && Boolean(result.pose_guide),
      meshes:native ? result.meshes : null, expressions:native ? result.expressions : null,
      faceCount:fitted?.faces, controlCount:fitted?.controls, expressionEngine:fitted?.engine,
      bodyMotion:native ? result.body_motion : undefined,
      bodyDesign:native ? result.body_design : undefined,
      recoveredEye:native ? result.recovered_eye : undefined,
      rig:native?'portrait':'draft'});
    if (fitted) publish(job,'expressions.png');
    publish(job, native?'poses.png':'draft.png', 'portrait.cmo3');
    await execute(worker,'package','studio-pack.py',[file(''),job.rig]);
    publish(job,'model.zip','artwork.zip');
    try {
      const clips = [['preview.mp4',[], '동작']];
      if (fitted) clips.push(['expressions.mp4',['--expressions'],'표정']);
      if (native && result.body_motion) clips.push(['performance.mp4',['--performance'],'제스처']);
      for (const [name,args,label] of clips) {
        try {
          await execute(worker,'preview','preview-live2d.py',['--model',file(model),'--output',file(name),...args]);
          publish(job,name);
        } catch (err) {
          if (worker.cancelled) throw err;
          warnings.push(label+' 영상을 만들지 못했습니다. 저장한 모델은 사용할 수 있습니다.');
        }
      }
      if (job.source && job.files.includes('preview.mp4')) {
        const prev = load(job.source);
        if (prev.files.includes('preview.mp4')) {
          await execute(worker,'preview','studio-compare.py',[jobPath(prev,'preview.mp4'),file('preview.mp4'),file('comparison.mp4')]);
          publish(job,'comparison.mp4');
        }
      }
    } catch (err) {
      if (worker.cancelled) throw err;
      warnings.push('이전 모델과의 비교 영상을 만들지 못했습니다.');
    }
  } catch (err) {
    state = worker.cancelled ? 'cancelled':'error';
    if (!worker.cancelled) error = message(job.stage,err.message);
    if (exists(file('run/run.json'))) publish(job,'layers.psd');
  } finally {
    active = null;
    try { save(job,{state, owner:undefined, step:null, error, warnings, finishedAt:Date.now()}); }
    finally { release(job); }
  }
}

function media(req, res, file, name, id) {
  requireInput(exists(file) && fs.realpathSync(file) === file, '파일을 찾을 수 없습니다.',404);
  const size = fs.statSync(file).size;
  const headers = {'Content-Type':types[path.extname(name)] || 'application/octet-stream',
    'Content-Length':size,'Accept-Ranges':'bytes'};
  if (!/\.(mp4|png)$/.test(name)) headers['Content-Disposition']='attachment; filename="Yeoul-'+id.slice(0,8)+'-'+name+'"';
  let start=0, end=size-1, status=200;
  if (req.headers.range) {
    const parts = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range);
    if (parts) {
      start = parts[1] ? Number(parts[1]) : Math.max(0, size-Number(parts[2]));
      if (parts[1] && parts[2]) end = Math.min(end, Number(parts[2]));
    }
    if (!parts || start > end) return res.writeHead(416,{'Content-Range':'bytes */'+size}).end();
    headers['Content-Length']=end-start+1;
    headers['Content-Range']='bytes '+start+'-'+end+'/'+size;
    status=206;
  }
  res.writeHead(status,headers);
  if (req.method === 'HEAD') return res.end();
  const stream = fs.createReadStream(file,{start,end});
  stream.on('error',() => res.destroy());
  res.on('close',() => stream.destroy());
  stream.pipe(res);
}

async function route(req,res,route) {
  res.setHeader('Cache-Control','no-store');
  function json(data, status=200) {
    res.writeHead(status,{'Content-Type':'application/json; charset=utf-8'});
    res.end(req.method === 'HEAD' ? undefined : JSON.stringify(data));
  }
  try {
    const host = req.headers.host, port = req.socket.localPort;
    requireInput(['127.0.0.1:'+port,'localhost:'+port].includes(host)
      && (!req.headers.origin || req.headers.origin === 'http://'+host)
      && (!req.headers['sec-fetch-site'] || ['none','same-origin'].includes(req.headers['sec-fetch-site'])),
      '로컬 제작 화면에서만 요청할 수 있습니다.',403);
    const library = route.match(/^\/api\/loras\/(anima|h3)$/);
    if (library && req.method==='GET') return json(loras.list(library[1]));
    if (library && req.method==='POST') return json(await loras.upload(req,library[1]),201);
    if (req.method === 'POST') {
      const stage = route.match(/^\/api\/jobs\/([a-f0-9-]+)\/stage\/(open|close|frame|download)$/);
      const input = await body(req,stage ? 2048 : undefined);
      if (stage) {
        const [,id,action]=stage;
        if (action==='open') {
          const job = load(id);
          requireInput(job.state==='complete' && job.rig==='portrait' && liveReady(),
            'Live2D 모델이 완성된 뒤에 열 수 있어요.',409);
          requireInput(!active,'제작이 끝난 뒤에 열 수 있어요.',409);
          const folder = jobPath(job,'run/portrait-rig');
          requireInput(exists(path.join(folder,'AutoAvatar.model3.json')),'완성한 모델을 찾을 수 없어요.',404);
          return json(await stagePlayer.open(id,folder));
        }
        if (action==='close') {
          stagePlayer.close(id,input);
          return json({closed:true});
        }
        if (action==='download') return await stagePlayer.download(id,input,res);
        const jpeg = await stagePlayer.render(id,input);
        res.writeHead(200,{'Content-Type':'image/jpeg','Content-Length':jpeg.length});
        return res.end(jpeg);
      }
      if (route === '/api/jobs') return json(create(input),202);
      const stop = route.match(/^\/api\/jobs\/([a-f0-9-]+)\/cancel$/);
      if (stop) return json(cancel(stop[1]),202);
    } else if (['GET','HEAD'].includes(req.method)) {
      if (route === '/api/studio/status') return json({app:'yeoul',creatorVersion,...(lowVram ? {lowVram} : {})});
      if (route === '/api/studio') return json({app:'yeoul',capabilities:capability(),jobs:history()});
      if (route === '/api/example.mp4') return media(req,res,path.join(studio,'example.mp4'),'example.mp4');
      const match = route.match(/^\/api\/jobs\/([a-f0-9-]+)(?:\/([a-z0-9.-]+))?$/);
      if (match) {
        const job = load(match[1]), name = match[2];
        if (!name) return json(describe(job));
        if (Object.hasOwn(assets,name) && job.files.includes(name)) {
          return media(req,res,jobPath(job,assets[name]),name,job.id);
        }
      }
    }
    json({error:'경로를 찾을 수 없습니다.'},404);
  } catch (err) {
    if (!err.status) console.error('[studio]',err);
    if (res.headersSent) return res.destroy();
    json({error:err.status ? err.message : '작업 폴더와 남은 디스크 용량을 확인하세요.'},err.status || 500);
  }
}
module.exports = {route};
