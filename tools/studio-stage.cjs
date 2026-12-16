'use strict';
// One local pose player per Studio. The render worker receives a path chosen
// by the server only at startup. Frame packets contain bounded numbers and enums.
const {spawn,execFile} = require('node:child_process');
const {promisify} = require('node:util');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');

function check(condition, message='미리보기 설정을 확인하세요.', status=400) {
  if (!condition) throw Object.assign(new Error(message), {status});
}

function packet(input, meta) {
  const {x,y,hair,cloth,view,bg,expression,talk,blink,ticks,zoom,panX,panY} = input;
  const ok = (v,min,max) => Number.isFinite(v) && v>=min && v<=max;
  check(ok(x,-1,1) && ok(y,-1,1) && ok(hair,0,100) && ok(cloth,0,100) &&
        Number.isInteger(ticks) && ok(ticks,1,8) && ok(zoom,.6,5) &&
        ok(panX,-3,3) && ok(panY,-3,3) && typeof talk==='boolean' &&
        typeof blink==='boolean' && ['full','chest','head'].includes(view) &&
        ['mist','slate','paper','green'].includes(bg) &&
        typeof expression==='string' && (!expression || Object.hasOwn(meta.expressions,expression)));
  const frame={x,y,hair,cloth,view,bg,expression,talk,blink,ticks,zoom,panX,panY};
  if (input.layer!==undefined) {
    check(typeof input.layer==='string' && (!input.layer || Object.hasOwn(meta.layers || {},input.layer)));
    frame.layer=input.layer;
  }
  for (const k of ['wire','hold']) if (input[k]!==undefined) {
    check(typeof input[k]==='boolean');
    frame[k]=input[k];
  }
  if (input.intensity!==undefined) {
    check(ok(input.intensity,0,1));
    frame.intensity=input.intensity;
  }
  if (input.pose!==undefined) {
    check(input.pose && typeof input.pose==='object' && !Array.isArray(input.pose));
    const available=meta.pose || {};
    frame.pose={};
    for (const [key,value] of Object.entries(input.pose)) {
      check(Object.hasOwn(available,key));
      check(available[key].kind==='axis' ? ok(value,-1,1) : value===0 || value===1);
      frame.pose[key]=value;
    }
  }
  return frame;
}

function player(python, root) {
  let live,exporting=false;
  const failure = message => Object.assign(new Error(message), {status:503});
  function dispose(session=live, why) {
    if (!session || session !== live) return;
    live = null;
    clearTimeout(session.timer);
    session.wait?.reject(why || failure('미리보기가 닫혔어요. 창을 다시 열어주세요.'));
    session.wait = null;
    session.child.stdin.destroy();
    session.child.kill();
  }
  function receive(session) {
    check(!session.wait, '직전 프레임을 그리는 중이에요.', 409);
    clearTimeout(session.timer);
    return new Promise((resolve,reject) => {
      session.wait = {resolve,reject};
      session.timer = setTimeout(() => dispose(session,
        failure('GPU 응답이 늦어 미리보기를 닫았어요. 저장한 모델에는 영향이 없어요.')),30000);
      session.timer.unref();
    });
  }
  async function open(id, folder) {
    dispose();
    const child = spawn(python, ['-u','-B',path.join(__dirname,'portrait_stage.py'),folder], {
      cwd:root, stdio:['pipe','pipe','pipe'], windowsHide:true,
      env:{...process.env, CUDA_DEVICE_ORDER:'PCI_BUS_ID',CUDA_VISIBLE_DEVICES:'0',
           PYTHONUTF8:'1',HF_HUB_OFFLINE:'1',OPENBLAS_NUM_THREADS:'1',OMP_NUM_THREADS:'2'}
    });
    const token = crypto.randomUUID();
    const session = live = {child,id,folder,token,meta:null,wait:null,timer:null};
    const startup = receive(session);
    let buf=Buffer.alloc(0), diagnostic='';
    const lost = () => {
      if (live!==session) return;
      console.warn('[studio/preview]', diagnostic.slice(-900));
      dispose(session,failure('실시간 화면을 열 수 없어요. GPU와 모델을 확인하세요. 저장한 영상은 그대로 볼 수 있어요.'));
    };
    child.once('error',lost);
    child.once('exit',lost);
    child.stdin.on('error',lost);
    child.stdout.on('error',lost);
    child.stderr.on('data',bytes => { diagnostic = (diagnostic+bytes).slice(-1000); });
    child.stdout.on('data',bytes => {
      if (live!==session) return;
      if (!session.wait) return lost();
      buf = buf.length ? Buffer.concat([buf,bytes]) : bytes;
      if (buf.length<4) return;
      const length=buf.readUInt32LE(0);
      if (!length || length>4*1024*1024 || buf.length>length+4) return lost();
      if (buf.length<length+4) return;
      clearTimeout(session.timer);
      session.timer = setTimeout(() => dispose(session), 20000);
      session.timer.unref();
      session.wait.resolve(buf.subarray(4));
      session.wait=null;
      buf=Buffer.alloc(0);
    });
    const description = await startup;
    try {
      session.meta = JSON.parse(description.toString('utf8'));
      if (!session.meta.expressions || !session.meta.defaults) throw new Error();
    } catch {
      lost();
      throw failure('이 모델의 표정 목록을 열지 못했어요.');
    }
    return {...session.meta,token,posePreview:true,inspectPreview:!!session.meta.layers};
  }
  function current(id, input) {
    check(live?.meta && live.id===id && live.token===input?.token,
          '미리보기가 끝났어요. 다시 열어주세요.',410);
    return live;
  }
  function close(id, input) { dispose(current(id,input)); }
  function render(id, input) {
    const session = current(id,input);
    const params = packet(input,session.meta);
    const response = receive(session);
    session.child.stdin.write(JSON.stringify(params)+'\n');
    return response;
  }
  async function download(id,input,res) {
    const session=current(id,input);
    const {hair,cloth}=input;
    check([hair,cloth].every(v=>Number.isInteger(v) && v>=0 && v<=100));
    check(!exporting,'이미 저장하고 있어요.',409);
    exporting=true;
    const target=path.join(root,'.local','studio','motion-'+crypto.randomUUID()+'.zip');
    const clean=()=>fs.promises.unlink(target).catch(()=>{});
    try {
      await promisify(execFile)(python,['-B',path.join(__dirname,'portrait_tune.py'),
        path.resolve(session.folder,'..','..'),target,String(hair),String(cloth)],{
        windowsHide:true,cwd:root,timeout:90000,
        env:{...process.env,PYTHONUTF8:'1',OPENBLAS_NUM_THREADS:'1',OMP_NUM_THREADS:'2'}
      });
      if (res.destroyed) return clean();
      const size=fs.statSync(target).size;
      const file='Yeoul-'+id.slice(0,8)+'-H'+hair+'-C'+cloth+'.zip';
      res.writeHead(200,{'Content-Type':'application/zip','Content-Length':size,
                        'Content-Disposition':'attachment; filename="'+file+'"'});
      const stream=fs.createReadStream(target);
      stream.on('error',()=>res.destroy());
      stream.on('close',clean);
      res.on('close',()=>stream.destroy());
      stream.pipe(res);
    } catch (err) {
      await clean();
      console.warn('[studio/tuning]',err.message);
      throw failure('조정한 모델을 검증하지 못했어요. 기존 모델은 그대로 유지돼요.');
    } finally { exporting=false; }
  }
  return {open,close,render,dispose,download};
}

module.exports = {player,packet};
