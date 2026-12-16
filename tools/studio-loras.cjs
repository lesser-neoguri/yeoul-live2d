'use strict';
// A client submits a library id, never a path or a URL for the worker to open.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {pipeline} = require('node:stream/promises');
const {Transform} = require('node:stream');

const limit = 1024 ** 3;
const presets = [
  {engine:'anima', title:'Femme Soule', version:3509920, model:3078977, trigger:'f3mm3s0ul3',
   sha:'d4f6f2cba23de0a81c9f719adeef1381887380331898d806c252010fb90a1f5f'},
  {engine:'h3', title:'ningenmame', version:3469574, model:3010902, trigger:'@ningen_mame',
   sha:'c499a5feae2b47ac5f548e689140c8731e2b62a15cefa32d8e071dcea1aad7b2'},
  {engine:'h3', title:'Frieren 스타일', version:3495503, model:3045273, trigger:'2d anime style, Frieren style',
   sha:'039285777bbd082cbf79f42ff78322d2cf79f0a83b17b575233d76238c882636'}
];

function check(ok, message, status=400) {
  if (!ok) throw Object.assign(new Error(message), {status});
}
function validName(name) {
  return name.length <= 180 && /^[^<>:"/\\|?*\x00-\x1f]+\.safetensors$/i.test(name) &&
    !/^(?:\.| |(?:con|prn|aux|nul|com\d|lpt\d)\.)/i.test(name);
}
// Reject checkpoints, truncated files and mismatched families before starting a GPU job.
// H3 video shares some tensor shapes with Image, so a mixed folder needs explicit Image metadata.
function inspect(file, engine, mixed=false) {
  const stat=fs.lstatSync(file);
  check(stat.isFile() && stat.size>10 && stat.size<=limit,'1 GB 이하의 LoRA 파일을 선택하세요.');
  const fd=fs.openSync(file,'r');
  let header;
  try {
    const size=Buffer.alloc(8);
    fs.readSync(fd,size);
    const n=Number(size.readBigUInt64LE());
    if (n<2 || n>8*1024**2 || n+8>=stat.size) throw Error();
    const bytes=Buffer.alloc(n);
    if (fs.readSync(fd,bytes)!==n) throw Error();
    header=JSON.parse(bytes.toString('utf8'));
    const entries=Object.entries(header).filter(([k])=>k!=='__metadata__');
    const total=stat.size-n-8;
    let end=0;
    for (const [,v] of entries) {
      const [a,b]=v.data_offsets;
      if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b) || a<0 || b<a || b>total ||
          !Array.isArray(v.shape)) throw Error();
      end=Math.max(end,b);
    }
    if (end!==total) throw Error();
  } catch {
    check(false,'손상되었거나 불완전한 safetensors 파일입니다.');
  } finally { fs.closeSync(fd); }
  const meta=header.__metadata__ || {};
  const base=[meta.ss_base_model_version,meta['modelspec.architecture'],meta.ss_network_module].join(' ').toLowerCase();
  const pairs=Object.keys(header).filter(k=>/\.lora_(?:down|A)(?:\.default)?\.weight$/.test(k) &&
    Object.hasOwn(header,k.replace(/\.lora_(down|A)\./,(_,kind)=>kind==='A'?'.lora_B.':'.lora_up.')));
  check(pairs.length,'LoRA 가중치 쌍을 찾지 못했습니다. 일반 LoRA 형식의 파일을 선택하세요.');
  const anima=/\banima\b|lora_anima|anima_/.test(base) ||
    pairs.some(k=>/blocks[._]\d+[._](self|cross)_attn[._]/.test(k) && [1024,2048].includes(header[k].shape[1]));
  const h3Image=/h3[ _-]?(?:image|img)/.test(base);
  const h3=h3Image || (!mixed && !/h3|video|fl2v|t2v|i2v/.test(base) &&
    pairs.some(k=>/blocks[._]\d+[._]attn[._]/.test(k) && [5376,7168].includes(header[k].shape[1])));
  check(engine==='anima'?anima&&!h3:h3&&!anima,
    '선택한 생성 모델과 호환되지 않아요. '+(engine==='anima'?'Anima':'H3 Image')+'용 LoRA를 선택하세요.');
  return stat;
}

function library(animaRoot,h3Root) {
  const folders={anima:path.join(animaRoot,'loras'),h3:path.join(h3Root,'loras','image')};
  const cache=new Map();
  function scan(engine) {
    check(Object.hasOwn(folders,engine),'이 모델에서는 LoRA를 사용할 수 없습니다.');
    const entries=new Map();
    const dirs=[folders[engine]];
    if (engine==='h3') dirs.push(path.join(h3Root,'loras'));
    for (const dir of dirs) {
      if (!fs.existsSync(dir)) continue;
      for (const entry of fs.readdirSync(dir,{withFileTypes:true})) {
        if (!entry.isFile() || !validName(entry.name)) continue;
        const file=path.join(dir,entry.name);
        try {
          const st=fs.lstatSync(file), mark=[st.size,st.mtimeMs,st.ctimeMs].join(':');
          let info=cache.get(file);
          if (info?.mark!==mark) {
            inspect(file,engine,dir!==folders[engine]);
            const hash=crypto.createHash('sha256'), fd=fs.openSync(file,'r');
            try {
              const buf=Buffer.allocUnsafe(1024**2);
              for (let n; (n=fs.readSync(fd,buf));) hash.update(buf.subarray(0,n));
            } finally {fs.closeSync(fd);}
            const id=hash.digest('hex');
            const preset=presets.find(p=>p.sha===id && p.engine===engine);
            info={mark,item:{id,name:entry.name,trigger:preset?.trigger || ''}};
            cache.set(file,info);
          }
          entries.set(info.item.id,{file,item:info.item});
        } catch { /* Skip other architectures and files still being copied. */ }
      }
    }
    return entries;
  }
  function list(engine) {
    return {files:[...scan(engine).values()].map(v=>v.item).sort((a,b)=>a.name.localeCompare(b.name)),
      presets:presets.filter(p=>p.engine===engine)};
  }
  function resolve(engine,selection) {
    const found=scan(engine).get(selection?.id);
    check(found,'LoRA 파일이 바뀌었거나 목록에 없습니다. 파일을 다시 선택하세요.');
    const {strength=.8,trigger=found.item.trigger}=selection;
    check(Number.isFinite(strength) && strength>0 && strength<=1.5,'LoRA 강도는 0 초과 1.5 이하로 선택하세요.');
    check(typeof trigger==='string' && trigger.length<=160 && !/[\x00-\x1f]/.test(trigger),'트리거 단어를 확인하세요.');
    return {file:found.file,item:{...found.item,strength,trigger:trigger.trim()}};
  }
  async function upload(req,engine) {
    check(req.headers['x-yeoul']==='studio' && req.headers['content-type']==='application/octet-stream',
      '제작 화면에서 파일을 선택하세요.',403);
    const length=Number(req.headers['content-length']);
    check(Number.isSafeInteger(length) && length>0 && length<=limit,'1 GB 이하의 LoRA 파일을 선택하세요.',413);
    let name;
    try { name=decodeURIComponent(req.headers['x-filename'] || ''); } catch {name='';}
    check(validName(name),'파일 이름을 확인하세요. .safetensors만 가져올 수 있습니다.');
    const dir=folders[engine];
    const dest=path.join(dir,name);
    fs.mkdirSync(dir,{recursive:true});
    const temp=path.join(dir,'.'+crypto.randomUUID()+'.partial');
    const hash=crypto.createHash('sha256');
    let received=0;
    try {
      await pipeline(req,new Transform({transform(chunk,enc,done) {
        received+=chunk.length;
        hash.update(chunk);
        done(null,chunk);
      }}),fs.createWriteStream(temp,{flags:'wx'}));
      check(received===length,'전송이 중단되었습니다.');
      inspect(temp,engine);
      const id=hash.digest('hex');
      if (!scan(engine).has(id)) {
        try {fs.linkSync(temp,dest);}
        catch (e) {
          check(e.code!=='EEXIST','이름이 같은 다른 파일이 있어요. 파일명을 변경해 주세요.',409);
          throw e;
        }
      }
      return {id,...list(engine)};
    } finally { fs.rmSync(temp,{force:true}); }
  }
  return {list,resolve,upload};
}
module.exports={library};
