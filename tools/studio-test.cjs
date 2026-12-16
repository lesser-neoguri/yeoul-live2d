'use strict';
// Run with Node 22 alone. Serve a temporary copy on an OS-assigned loopback
// port. Neither the installed workers nor the user's jobs are in this copy.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const {spawn, execFileSync} = require('node:child_process');
const {once} = require('node:events');
const {createInterface} = require('node:readline');
const {randomUUID} = require('node:crypto');
const {test} = require('node:test');
const {Script} = require('node:vm');

const root = path.resolve(__dirname, '..');
const fixture = (dir, file, data='') => {
  const dest = path.join(dir,file);
  fs.mkdirSync(path.dirname(dest),{recursive:true});
  fs.writeFileSync(dest,data);
};

// Preloaded only by the temporary server. No worker or taskkill can run.
function installMockWorkers() {
  const cp = require('node:child_process'), fs = require('node:fs'), path = require('node:path');
  const {EventEmitter} = require('node:events');
  cp.execFile = () => { throw Error('Unexpected process launch'); };
  cp.spawn = (exe,argv,{env}) => {
    const proc = Object.assign(new EventEmitter(),{stdout:new EventEmitter(),stderr:new EventEmitter()});
    const script = path.basename(argv[4]), args = argv.slice(5);
    const flag = key => args[args.indexOf(key)+1], out = flag('--output');
    setImmediate(() => {
      if (['generate-portrait.py','generate-h3-portrait.py','generate-anima-portrait.py'].includes(script)) {
        if (flag('--gpu')!=='0') throw Error('Expected GPU 0');
        const prompt = fs.readFileSync(flag('--prompt-file'),'utf8');
        if (prompt === 'fail') return proc.emit('close',1);
        fs.writeFileSync(out,[path.basename(exe),script,prompt,flag('--seed'),
          args.includes('--precision') ? flag('--precision') : '',
          ...(args.includes('--lora') ? [path.basename(flag('--lora')),flag('--strength'),
             args.find(v=>v.startsWith('--trigger='))] : [])].join('|'));
      } else if (script==='portrait_tailor.py') {
        const spec=JSON.parse(fs.readFileSync(flag('--body-spec'),'utf8'));
        if (flag('--gpu')!=='0') throw Error('Wrong device for the fitted body');
        const dir=args[1];
        fs.mkdirSync(dir,{recursive:true});
        const prior=args.includes('--fitted-record');
        if (prior && (!fs.existsSync(flag('--fitted-record')) || fs.readFileSync(args[0],'utf8')!=='base')) {
          throw Error('Expected the accepted body, not the dressed image');
        }
        if (prior===args.includes('--generated-base')) throw Error('Ambiguous fitting mode');
        fs.writeFileSync(path.join(dir,'body-base.png'),'base');
        fs.writeFileSync(path.join(dir,'outfit.png'),spec.outfit);
        fs.writeFileSync(path.join(dir,'design.json'),JSON.stringify({
          accepted:true,design:spec,chosen_attempt:1,keepBody:prior,
          outfit_attempts:[
            {issues:[],displacement:{wrists:.014},review:{status:'checked',votes:{cuffs:1}}},
            {issues:['failed late attempt'],displacement:{wrists:.2}}
          ]
        }));
      } else if (script === 'prepare-portrait.py') {
        fs.copyFileSync(args[0],args[1]);
      } else if (script === 'auto-avatar.py' || script === 'studio-upgrade.py') {
        const update = script==='studio-upgrade.py';
        if (update && !fs.existsSync(path.join(args[0],'portrait.psd'))) throw Error('Missing previous layers');
        fs.mkdirSync(path.join(out,'portrait-rig'),{recursive:true});
        const stored=JSON.parse(fs.readFileSync(path.join(out,'../job.json'),'utf8'));
        for (const [key,value] of Object.entries(stored.controls)) {
          if (env['YEOUL_'+key.toUpperCase()]!==String(value)) throw Error('Lost rig control '+key);
        }
        if (stored.design && !fs.existsSync(path.join(env.YEOUL_FITTED_BODY,'design.json'))) {
          throw Error('Missing fitted frame');
        }
        const enabled = env.YEOUL_PART_REDRAW;
        if (!['0','1'].includes(enabled)) throw Error('Missing redraw setting');
        const redraw = {status:'disabled',groups:[],parts:0,rejected:0,attempts:0,warnings:[]};
        if (enabled==='1') {
          for (const step of ['Redraw pass 1','Redraw QA','Redraw validation','Rebuilding rig']) {
            proc.stdout.emit('data',Buffer.from(step+'\n'));
            const job = JSON.parse(fs.readFileSync(path.join(out,'../job.json'),'utf8'));
            if (job.stage!=='rig' || !job.step) throw Error('Missing progress for '+step);
          }
          if (update && fs.existsSync(path.join(args[0],'mock-rejection'))) {
            Object.assign(redraw,{status:'fallback',attempts:2,rejected:1,warnings:['기존 파츠를 유지합니다.']});
          } else Object.assign(redraw,{status:'applied',attempts:1,parts:3,groups:['FrontHair']});
        }
        const withRepair = !args.includes('--no-repair');
        if (withRepair) {
          fs.mkdirSync(path.join(out,'repair'));
          for (const image of ['dressed.png','underpaint.png']) fs.writeFileSync(path.join(out,'repair',image),image);
        }
        fs.writeFileSync(path.join(out,'run.json'), JSON.stringify({
          ...(withRepair ? {repair:{parts:[{}],extension:{},attempts:['accepted']},pose_guide:'pose/manifest.json'} : {}),
          redraw,layers:['face','hair'],portrait_model:'portrait-rig/AutoAvatar.model3.json',moving_strands:3,
          face_surface:{model:'head_mesh_v3',mesh:{chin_offset_px:[0,-2.1]}},
          hair_rig_version:9,meshes:28,expressions:26,body_motion:{planted:true},
          expression_fit:{engine:'dinov2-large',faces:19,controls:7}}));
        for (const file of ['portrait.psd','portrait.psd.json','portrait_depth.psd','portrait-rig/rig.json','portrait-rig/expressions.png']){
          fs.writeFileSync(path.join(out,file),'mock');
        }
        fs.writeFileSync(path.join(out,'portrait-rig/geometry-checks.json'),'{}');
      } else if (script === 'studio-pack.py') {
        for (const file of ['model.zip','artwork.zip']) fs.writeFileSync(path.join(args[0],file),'fixture');
      } else if (script === 'preview-live2d.py') fs.writeFileSync(out,'preview');
      else if (script === 'studio-compare.py') fs.writeFileSync(args[2],'comparison');
      else throw Error('Unexpected worker '+script);
      proc.emit('close',0);
    });
    return proc;
  };
}

function prepare(dir) {
  fixture(dir,'mock.cjs','('+installMockWorkers.toString()+')();');
  const web = fs.readdirSync(path.join(root,'web')).filter(s => /\.(js|css|html)$/.test(s));
  for (const file of ['tools/serve.cjs','tools/studio-port.cjs','tools/launch-studio.cjs','tools/studio-api.cjs','tools/studio-loras.cjs','tools/studio-stage.cjs','tools/standalone.cjs','index.html',
                      ...web.map(s => 'web/'+s)]) {
    fixture(dir,file,fs.readFileSync(path.join(root,file)));
  }
}

function offlineViewer(dir) {
  // Exercise the real offline builder without duplicating its large binary assets.
  fixture(dir,'art/model.js','window.YeArt = {};');
  for (let n=0;n<5;n++) fixture(dir,'art/mood'+n+'.png','png');
  fixture(dir,'tracking/landmarker.js','window.YeLandmarkerData = {};');
  for (const name of ['ATTRIBUTION.md','LICENSE','NOTICE']) fixture(dir,'tracking/'+name,name);
  execFileSync(process.execPath,['tools/standalone.cjs'],{cwd:dir,windowsHide:true});
  const offline = fs.readFileSync(path.join(dir,'Yeoul.html'),'utf8');
  assert(offline.includes('window.YeArt = {}'));
  assert(!/id="createAvatar"|href="\/create|\/api\/(?:studio|jobs)|web\/create\.|<script src=/.test(offline));
}

function client(port) {
  const origin = 'http://127.0.0.1:'+port;
  function request(route,status=200,{method='GET',headers={},body}={}) {
    // Preserve the exact path supplied by the test, including dot segments.
    return new Promise((resolve,reject) => {
      const req = http.request({host:'127.0.0.1',port,path:route,method,headers,agent:false},res => {
        const chunks = [];
        res.on('error',reject);
        res.on('data',chunk => chunks.push(chunk));
        res.on('end',() => resolve({status:res.statusCode,headers:res.headers,
          text:Buffer.concat(chunks).toString('utf8')}));
      });
      req.on('error',reject);
      req.setTimeout(5000,() => req.destroy(new Error('Timeout for '+route)));
      req.end(body);
    }).then(result => {
      assert.equal(result.status,status,method+' '+route+' returned '+result.status+' '+result.text.slice(0,100));
      assert.equal(result.headers['x-content-type-options'],'nosniff');
      if (route.startsWith('/api/')) assert.equal(result.headers['cache-control'],'no-store');
      return result;
    });
  }
  function post(input,status,headers={},route='/api/jobs') {
    return request(route,status,{method:'POST',headers:{
      origin,'content-type':'application/json; charset=utf-8','x-yeoul':'studio',...headers
    },body:Buffer.isBuffer(input) ? input : JSON.stringify(input)});
  }
  return {request,post,origin};
}

async function api(dir,{request,post,origin}) {
  const studio = async () => JSON.parse((await request('/api/studio')).text);
  const initial = await studio();
  assert.equal(initial.app,'yeoul');
  assert.equal(initial.capabilities.partRedraw,true);
  assert.deepEqual(initial.jobs,[]);
  assert.equal(initial.capabilities.prepare,false);
  await post({mode:'prompt',prompt:'test'},503);
  for (const headers of [{origin:'https://other.invalid'},{origin:'null'},
                         {host:'other.invalid'},{'sec-fetch-site':'cross-site'}]) {
    await request('/api/studio',403,{headers});
    await post({},403,headers);
  }
  await request('/api/studio',200,{headers:{origin,'sec-fetch-site':'same-origin'}});
  await post({},403,{'content-type':'text/plain'});
  await post({},403,{'x-yeoul':''});
  await post(Buffer.from('{'),400);
  await post(Buffer.alloc(0),413,{'content-length':28*1024**2+1});

  // Presence checks only. Empty files cannot run any inference or launch a GPU worker.
  for (const file of ['.local/seethrough-venv/Scripts/python.exe','tools/prepare-portrait.py',
                      'tools/generate-portrait.py','image-python.exe','qwen/model_index.json']) fixture(dir,file);
  const caps = (await studio()).capabilities;
  assert(caps.generate && caps.prepare && !caps.rig);
  assert.equal(caps.repair,false);
  fixture(dir,'tools/restore-portrait.py');
  assert.equal((await studio()).capabilities.repair,true);
  const prompt = {mode:'prompt',prompt:'test',model:false};
  assert.deepEqual(caps.matting,[]);
  fixture(dir,'.local/matting/ben3.onnx');
  await post({...prompt,background:'ben3'},503);
  fixture(dir,'.local/seethrough-venv/Lib/site-packages/onnxruntime/__init__.py');
  assert.deepEqual((await studio()).capabilities.matting,['ben3']);
  await post({...prompt,background:'birefnet'},503);
  fixture(dir,'.local/matting/birefnet.onnx');
  assert.deepEqual((await studio()).capabilities.matting,['ben3','birefnet']);
  await post({...prompt,background:'hybrid'},503);
  fixture(dir,'.local/anime-seg/isnetis.onnx');
  fixture(dir,'tools/portrait_wisps.py');
  assert.deepEqual((await studio()).capabilities.matting,['ben3','birefnet','hybrid']);
  await post({...prompt,repair:'on'},400);
  for (const redraw of [0,'false',null]) await post({...prompt,redraw},400);
  for (const hairPower of [-1,101,null,3.5,'60']) await post({...prompt,hairPower},400);
  await post({...prompt,generator:'h3'},503);
  await post({...prompt,generator:'anima'},503);
  await post({...prompt,generator:'unknown'},400);
  await post({mode:'upload',model:false,image:'data:image/jpeg;base64,iVBORw0KGgo='},400);
  for (const input of [null,{}, {mode:'bad'}, {...prompt,model:'yes'}, {...prompt,resolution:512},
                       {...prompt,background:'bad'}, {...prompt,prompt:'  '}, {...prompt,prompt:'a'.repeat(801)},
                       ...[-1,2147483648,.5,'7',true].map(seed => ({...prompt,seed})),
                       {mode:'upload',model:false,image:'data:text/plain;base64,YWJj'},
                       {mode:'upload',model:false,image:'data:image/png;base64,YWJj'},
                       {mode:'reuse',model:false,source:42}]) await post(input,400);
  await post({mode:'reuse',model:false,source:'../private'},404);
  await post({mode:'reuse',model:false,source:randomUUID()},404);
  // A 20 MiB + 1 decoded image still fits inside the 28 MiB JSON transport cap.
  const prefix = '{"mode":"upload","model":false,"image":"data:image/png;base64,';
  const large = Buffer.alloc(prefix.length+4*Math.ceil((20*1024**2+1)/3)+2,65);
  large.write(prefix+'iVBORw0KGgo');
  large.write('"}',large.length-2);
  await post(large,413);
  assert.deepEqual((await studio()).jobs,[]);
  const jobs = path.join(dir,'.local/studio/jobs');
  if (fs.existsSync(jobs)) assert.deepEqual(fs.readdirSync(jobs),[]);
}

async function files(dir,{request,post}) {
  const id = randomUUID(), folder='.local/studio/jobs/'+id+'/', url='/api/jobs/'+id;
  const job = {id,state:'complete',files:['preview.mp4','model.zip'],createdAt:1};
  fixture(dir,folder+'job.json',JSON.stringify(job));
  fixture(dir,folder+'preview.mp4','0123456789');
  fixture(dir,folder+'model.zip','zip');
  fixture(dir,folder+'portrait.png','unpublished');
  fixture(dir,folder+'worker.log','private');
  fixture(dir,'.local/studio/example.mp4','example');
  fixture(dir,'art/prompt.txt','private');
  fixture(dir,'.venv/private.txt','private');
  assert.deepEqual(JSON.parse((await request(url)).text),{...job,upgradeReady:false});
  const history = JSON.parse((await request('/api/studio')).text);
  assert.deepEqual(history.jobs,[{...job,upgradeReady:false}]);
  assert.equal(history.capabilities.example,true);
  // Updating Studio must not relabel a previous rig or an editor fallback.
  fixture(dir,folder+'job.json',JSON.stringify({...job,rig:'portrait'}));
  fixture(dir,folder+'run/run.json',JSON.stringify({face_surface:{model:'head_mesh_v2'}}));
  assert.deepEqual(JSON.parse((await request(url)).text).faceRig,{model:'head_mesh_v2',chin:false});
  fixture(dir,folder+'run/run.json',JSON.stringify({face_surface:{model:'head_mesh_v3',mesh:{chin_offset_px:null}}}));
  assert.deepEqual(JSON.parse((await request(url)).text).faceRig,{model:'head_mesh_v3',chin:false});
  fixture(dir,folder+'job.json',JSON.stringify({...job,rig:'draft'}));
  assert.equal(JSON.parse((await request(url)).text).faceRig,undefined);
  fixture(dir,folder+'job.json',JSON.stringify(job));
  assert.equal((await request('/api/example.mp4')).text,'example');
  await post({},409,{},url+'/cancel');
  const head = await request(url+'/preview.mp4',200,{method:'HEAD'});
  assert.equal(head.text,'');
  assert.equal(head.headers['content-type'],'video/mp4');
  assert.equal(head.headers['content-length'],'10');
  for (const [range,expected] of [['bytes=2-5','2345'],['bytes=-3','789'],['bytes=8-','89']]) {
    const res = await request(url+'/preview.mp4',206,{headers:{range}});
    assert.equal(res.text,expected);
    assert.equal(Number(res.headers['content-length']),expected.length);
  }
  await request(url+'/preview.mp4',416,{headers:{range:'bytes=10-'}});
  assert.match((await request(url+'/model.zip')).headers['content-disposition'],/^attachment;/);
  for (const route of ['/'+folder+'preview.mp4','/.venv/private.txt','/art/prompt.txt',
                       '/tools/serve.cjs','/web/../art/prompt.txt','/web/%2e%2e/art/prompt.txt',
                       '/web/create.html',url+'/job.json',url+'/worker.log',url+'/portrait.png',
                       url+'/../job.json',url+'/%2e%2e%2fjob.json']) await request(route,404);
}

async function pages({request}) {
  assert.match((await request('/')).text,/id="createAvatar"[^>]*href="\/create"/);
  const page = await request('/create');
  assert.match(page.text,/id="redraw"[^>]*checked/);
  assert.match(page.headers['content-security-policy'],/default-src 'self'/);
  assert.equal((await request('/create/')).text,page.text);
  await request('/create',405,{method:'POST'});
  for (const [resource,mime] of [['/web/create.css','text/css'],['/web/create.js','text/javascript'],
                                ['/web/portrait-stage.css','text/css'],['/web/portrait-stage.js','text/javascript']]) {
    assert(page.text.includes('"'+resource+'"'),resource+' not linked');
    const result = await request(resource);
    assert(result.headers['content-type'].startsWith(mime));
    assert(result.text.trim().length > 0);
    if (resource.endsWith('.js')) {
      new Script(result.text,{filename:resource});
      const ids = new Set([...page.text.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
      for (const [,id] of result.text.matchAll(/\$\('([\w-]+)'\)/g)) {
        const tag=(resource.endsWith('portrait-stage.js')?'live':'') + id;
        assert(ids.has(tag),'Missing #'+tag+' in the builder HTML');
      }
    }
  }
}

test('live stage accepts bounded controls and known expressions only', () => {
  const {packet}=require('./studio-stage.cjs');
  const data={x:-1,y:1,hair:100,cloth:0,view:'full',bg:'paper',expression:'Wink',blink:true,
              talk:false,ticks:2,zoom:1.,panX:0,panY:0};
  const meta={expressions:{Wink:'윙크'}};
  assert.deepEqual(packet({...data,notAControl:'x'},meta),data);
  const inspection={...data,layer:'part9',wire:true,hold:true};
  assert.deepEqual(packet(inspection,{...meta,layers:{part9:{parent:'front'}}}),inspection);
  for (const extra of [{wire:0},{hold:1},{layer:1},{layer:'toString'},{layer:'part9'}]) {
    assert.throws(()=>packet({...data,...extra},{...meta,layers:{face:{}}}),{status:400});
  }
  const model={...meta,pose:{ParamGestureR:{kind:'axis'},ParamShowProp:{kind:'switch'}}};
  const good={...data,intensity:.75,pose:{ParamGestureR:-.58,ParamShowProp:0}};
  assert.deepEqual(packet(good,model),good);
  for (const extra of [{intensity:-.2},{intensity:1.1},{pose:null},{pose:[]},
                       {pose:{ParamEyeLOpen:0}},{pose:{ParamGestureR:-1.1}},
                       {pose:{ParamShowProp:.5}},{pose:{ParamShowProp:true}},
                       {pose:{toString:0}},{pose:{ParamGestureL:1}}]) {
    assert.throws(()=>packet({...data,...extra},model),{status:400});
  }
  for (const invalid of [{x:Infinity},{hair:101},{ticks:0},{talk:'false'},{expression:'toString'},
                         {view:'other'},{zoom:0},{panX:5},{bg:'blue'},{cloth:null}]) {
    assert.throws(()=>packet({...data,...invalid},meta),{status:400});
  }
});

async function workflow(dir,{request,post}) {
  for (const file of ['h3-python.exe','tools/generate-h3-portrait.py','comfy/comfy_extras/nodes_minimax_h3.py',
    'h3/diffusion_models/minimax_h3_image_pruned_bf16.safetensors','h3/vae/minimax_h3_image_vae_fp16.safetensors',
    'h3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors',
    'models/seethroughv0.0.2_layerdiff3d/model_index.json','models/seethroughv0.0.1_marigold/model_index.json',
    '.local/see-through/inference/scripts/inference_psd.py']) fixture(dir,file);
  async function submit(input,expected='complete') {
    const {id} = JSON.parse((await post({model:false,...input},202)).text);
    for (let i=0;i<100;i++) {
      const job = JSON.parse((await request('/api/jobs/'+id)).text);
      if (job.state !== 'running') {
        assert.equal(job.state,expected,job.error);
        assert(!fs.existsSync(path.join(dir,'.local/studio/worker.lock')));
        return job;
      }
      await new Promise(resolve => setTimeout(resolve,10));
    }
    assert.fail('Mock worker did not finish');
  }
  const prompt = {mode:'prompt',prompt:' 여울 ',seed:0};
  for (const background of ['ben3','birefnet','hybrid']) {
    const matte = await submit({...prompt,background});
    assert.equal(matte.background,background);
  }
  const design={height:173,build:'athletic',outfit:'짙은 초록색 코트'};
  const custom={cloth_lag:100,cloth_power:0,gaze:91,ink:0,hair_layers:97,buoyancy:62};
  await post({...prompt,design},503);
  for (const file of ['tools/portrait_tailor.py','tools/restore-portrait.py',
    '.local/structure-ort/onnxruntime/__init__.py','structure/dw-ll_ucoco_384.onnx']) fixture(dir,file);
  assert(JSON.parse((await request('/api/studio')).text).capabilities.tailoring);
  for (const change of [{height:206},{height:167.5},{build:'??'},{outfit:'   '}])
    await post({...prompt,design:{...design,...change}},400);
  for (const controls of [{gaze:-1},{hair_layers:101},{ink:2.5},{x:77},[],null])
    await post({...prompt,controls},400);
  const tailored=await submit({...prompt,design,controls:custom,model:true});
  const fileOf=async (job,file) => (await request('/api/jobs/'+job.id+'/'+file)).text;
  assert.deepEqual(tailored.controls,custom);
  assert.deepEqual(tailored.fitCheck,{wrists:.014});
  assert.equal(tailored.outfitReview.chosen,1);
  assert.equal(await fileOf(tailored,'body-base.png'),'base');
  assert.equal(await fileOf(tailored,'portrait.png'),design.outfit);
  const refit={mode:'reuse',source:tailored.id,design:{...design,outfit:'짧은 파란 재킷'}};
  const changed=await submit(refit);
  assert.equal(JSON.parse(await fileOf(changed,'design.json')).keepBody,true);
  assert.equal(await fileOf(changed,'portrait.png'),refit.design.outfit);
  const taller=await submit({...refit,design:{...design,height:183}});
  assert.equal(JSON.parse(await fileOf(taller,'design.json')).keepBody,false);
  await post({...refit,model:true,reuseLayers:true},400);
  const refitted=await submit({mode:'reuse',source:tailored.id,model:true,reuseLayers:true,controls:{buoyancy:2}});
  assert.equal(await fileOf(refitted,'body-base.png'),'base');
  assert.deepEqual(refitted.controls,{...custom,buoyancy:2});
  const failure = await submit({...prompt,prompt:'fail'},'error');
  assert(failure.error && failure.stage==='generate');
  const qwen = await submit(prompt);
  const h3 = await submit({...prompt,generator:'h3'});
  for (const [job,engine,contents] of [[qwen,'qwen','image-python.exe|generate-portrait.py|여울|0|'],
    [h3,'h3','h3-python.exe|generate-h3-portrait.py|여울|0|bf16']]) {
    assert.equal(job.generator,engine);
    assert.equal((await request('/api/jobs/'+job.id+'/portrait.png')).text,contents);
  }
  for (const file of ['tools/generate-anima-portrait.py','comfy/comfy/text_encoders/anima.py',
    'anima/diffusion_models/anima-base-v1.0.safetensors','anima/vae/qwen_image_vae.safetensors',
    'anima/text_encoders/qwen_3_06b_base.safetensors']) fixture(dir,file);
  assert(JSON.parse((await request('/api/studio')).text).capabilities.anima);
  const headers={'content-type':'application/octet-stream','x-filename':encodeURIComponent('선화.safetensors')};
  function weights(base) {
    const header=Buffer.from(JSON.stringify({__metadata__:{ss_base_model_version:base},
      'blocks.1.lora_A.weight':{shape:[1,1],dtype:'F16',data_offsets:[0,2]},
      'blocks.1.lora_B.weight':{shape:[1,1],dtype:'F16',data_offsets:[2,4]}}));
    const size=Buffer.alloc(8);
    size.writeBigUInt64LE(BigInt(header.length));
    return Buffer.concat([size,header,Buffer.alloc(4)]);
  }
  const data=weights('anima');
  const endpoint='/api/loras/anima';
  await post(data,403,{...headers,'x-yeoul':''},endpoint);
  await post(data,400,{...headers,'x-filename':'..%2Ffake.safetensors'},endpoint);
  await post(data,400,{...headers,'x-filename':'fake.ckpt'},endpoint);
  await post(data.subarray(0,-1),400,headers,endpoint);
  await post(data,400,headers,'/api/loras/h3');
  await post(weights('illustrious'),400,headers,endpoint);
  const library=JSON.parse((await post(data,201,headers,endpoint)).text);
  const {id}=library;
  assert.equal(id,library.files[0].id);
  assert.match(id,/^[0-9a-f]{64}$/);
  assert.equal(JSON.parse((await post(data,201,headers,endpoint)).text).files.length,1);
  await post(weights('anima_base'),409,headers,endpoint);
  assert.deepEqual(fs.readdirSync(path.join(dir,'anima/loras')),['선화.safetensors']);
  assert.equal(JSON.parse((await request('/api/loras/h3')).text).files.length,0);
  const lora={id,strength:.65,trigger:'한국어 tag'};
  for (const generator of ['qwen','h3']) await post({...prompt,model:false,generator,lora},400);
  const anima={...prompt,model:false,generator:'anima'};
  for (const invalid of [{id:'../adapter'},...[-1,0,1.51,'1'].map(strength=>({id,strength})),
                         {id,trigger:'x'.repeat(161)}]) await post({...anima,lora:invalid},400);
  const art=await submit({...anima,lora});
  assert.deepEqual(art.lora,{...lora,name:'선화.safetensors'});
  assert.equal((await request('/api/jobs/'+art.id+'/portrait.png')).text,
    'h3-python.exe|generate-anima-portrait.py|여울|0||선화.safetensors|0.65|--trigger=한국어 tag');
  const copy=await submit({mode:'reuse',source:art.id});
  assert.deepEqual(copy.lora,art.lora);
  const style=JSON.parse((await post(weights('minimax_h3_image'),201,headers,'/api/loras/h3')).text);
  const styled=await submit({...prompt,generator:'h3',lora:{id:style.id}});
  assert.equal(styled.lora.strength,.8);
  assert.equal((await request('/api/jobs/'+styled.id+'/portrait.png')).text,
    'h3-python.exe|generate-h3-portrait.py|여울|0|bf16|선화.safetensors|0.8|--trigger=');
  const upload = await submit({mode:'upload',background:'keep',name:'test.png',seed:37,
    image:'data:image/png;base64,iVBORw0KGgo='});
  fixture(dir,'.local/studio/jobs/'+upload.id+'/portrait.wisps.json');
  const reused = await submit({mode:'reuse',model:true,source:upload.id});
  assert(fs.existsSync(path.join(dir,'.local/studio/jobs',reused.id,'portrait.wisps.json')));
  assert.notEqual(reused.id,upload.id);
  assert.deepEqual([reused.name,reused.seed,reused.background],['test.png',37,'keep']);
  const portrait = id => fs.readFileSync(path.join(dir,'.local/studio/jobs',id,'portrait.png'));
  assert.deepEqual(portrait(upload.id),portrait(reused.id));
  assert.deepEqual([reused.verified,reused.layers,reused.strands],[true,2,3]);
  assert.deepEqual([reused.repairRequested,reused.repair.extended,reused.repair.parts],[true,true,1]);
  assert.equal(reused.redrawRequested,true);
  assert.deepEqual(reused.redraw,{status:'applied',groups:['FrontHair'],parts:3,rejected:0,attempts:1,warnings:[]});
  assert.equal((await request('/api/jobs/'+reused.id+'/completed.png')).text,'dressed.png');
  assert.equal((await request('/api/jobs/'+reused.id+'/underpaint.png')).text,'underpaint.png');
  assert.equal(reused.hairPower,60);
  const basic = await submit({mode:'reuse',model:true,source:upload.id,repair:false,hairPower:0});
  assert.equal(basic.hairPower,0);
  assert.equal(basic.repairRequested,false);
  assert.equal(basic.redraw.status,'applied');
  const originalParts = await submit({mode:'reuse',model:true,source:upload.id,redraw:false});
  assert.deepEqual([originalParts.repairRequested,originalParts.redrawRequested,originalParts.redraw.status],[true,false,'disabled']);
  assert(!basic.repair && !basic.files.includes('underpaint.png'));
  assert.deepEqual([reused.hairRigVersion,reused.meshes,reused.expressions],[9,28,26]);
  assert.deepEqual([reused.faceCount,reused.controlCount,reused.upgradeReady],[19,7,true]);
  assert(reused.bodyMotion.planted);
  await post({mode:'reuse',reuseLayers:true,source:upload.id},400);
  await post({...prompt,model:true,reuseLayers:true},400);
  // A failed rig keeps its saved separation. Rebuilding creates a new job.
  const failed=randomUUID(), base='.local/studio/jobs/'+failed+'/';
  fixture(dir,base+'job.json',JSON.stringify({id:failed,state:'error',stage:'rig',createdAt:1,
    seed:42,resolution:1536,name:'wink.png',files:['portrait.png']}));
  fixture(dir,base+'portrait.png','wink');
  for (const item of ['portrait.png','portrait.psd','portrait.psd.json','run.json']) fixture(dir,base+'run/'+item,'mock');
  const resume={mode:'reuse',model:true,reuseLayers:true,source:failed};
  await post(resume,400);
  fixture(dir,base+'run/portrait_depth.psd','depth');
  // If the last filesystem swap failed, a draft must not bury the
  // already-checked second split. Python verifies the source at reuse.
  const fallback=randomUUID(), folder='.local/studio/jobs/'+fallback+'/';
  fixture(dir,folder+'job.json',JSON.stringify({id:fallback,state:'complete',rig:'draft',createdAt:1,
    seed:42,resolution:1536,name:'draft.png',files:['portrait.png']}));
  fixture(dir,folder+'portrait.png','ink');
  for (const item of ['portrait.png','portrait.psd','portrait.psd.json','portrait_depth.psd','run.json']){
    fixture(dir,folder+'run/'+item,'mock');
    fixture(dir,folder+'run/retry/'+item,'mock');
  }
  const saved=async()=>JSON.parse((await request('/api/jobs/'+fallback)).text).upgradeReady;
  assert.equal(await saved(),false);
  for (const f of ['rig','motion-checks','geometry-checks','hair-checks'])
    fixture(dir,folder+'run/retry/portrait-rig/'+f+'.json','mock');
  assert.equal(await saved(),true);
  const recovered=await submit(resume);
  assert.equal(recovered.redraw.status,'applied');
  assert.deepEqual([recovered.reusedLayers,recovered.resolution,recovered.source],[true,1536,failed]);
  assert.deepEqual(portrait(failed),portrait(recovered.id));
  assert.equal(JSON.parse((await request('/api/jobs/'+failed)).text).state,'error');
  const upgrade = {mode:'reuse',model:true,reuseLayers:true,source:reused.id,hairPower:100};
  const updated = await submit(upgrade);
  assert.deepEqual(updated.faceRig,{model:'head_mesh_v3',chin:true});
  assert.equal(updated.redraw.status,'applied');
  assert.equal((await submit({...upgrade,redraw:false})).redraw.status,'disabled');
  fixture(dir,'.local/studio/jobs/'+originalParts.id+'/run/mock-rejection');
  const retry = await submit({...upgrade,source:originalParts.id});
  assert.equal(retry.redraw.status,'fallback');
  assert(retry.warnings.includes('기존 파츠를 유지합니다.'));
  assert.equal(updated.hairPower,100);
  assert.equal(updated.source,reused.id);
  assert.equal(updated.reusedLayers,true);
  assert.deepEqual(portrait(updated.id),portrait(reused.id));
  for (const name of ['expressions.png','expressions.mp4','performance.mp4','comparison.mp4']) {
    assert(updated.files.includes(name));
    await request('/api/jobs/'+updated.id+'/'+name);
  }
  for (const name of ['model.zip','artwork.zip','preview.mp4']) assert(reused.files.includes(name));
  for (const input of [prompt,{...prompt,generator:'h3'},
    {mode:'upload',name:'portrait.png',image:'data:image/png;base64,iVBORw0KGgo='}]) {
    const model = await submit({...input,model:true});
    assert.deepEqual(model.faceRig,{model:'head_mesh_v3',chin:true});
    assert.deepEqual([model.rig,model.hairRigVersion,model.verified],['portrait',9,true]);
  }
}

test('launcher reuses the current studio across gaps and respects explicit ports',async () => {
  const {choose}=require('./studio-port.cjs');
  const inspect=async port => ({8765:'busy',8778:'current'}[port] || 'available');
  assert.deepEqual(await choose(null,8778,inspect),{port:8778,running:true});
  assert.deepEqual(await choose(null,8888,inspect),{port:8766,running:false});
  assert.deepEqual(await choose('8768',8778,inspect),{port:8768,running:false});
  await assert.rejects(choose('8765',null,async () => 'busy'),/left running/);
  await assert.rejects(choose('-1',null,inspect),/Invalid/);
});

test('isolated studio',async t => {
  const parent = fs.realpathSync(os.tmpdir());
  const dir = fs.mkdtempSync(path.join(parent,'yeoul-studio-'));
  try {
    prepare(dir);
    await t.test('offline viewer has no builder link or API dependency',() => offlineViewer(dir));
    const server = spawn(process.execPath,['--require','./mock.cjs','tools/serve.cjs'],{
      cwd:dir,windowsHide:true,stdio:['ignore','pipe','inherit'],
      env:{...process.env,PORT:'0',SEETHROUGH_MODELS:path.join(dir,'models'),
           ATUBER_ANIMA_MODELS:path.join(dir,'anima'),
           ATUBER_H3_MODELS:path.join(dir,'h3'),ATUBER_COMFY_DIR:path.join(dir,'comfy'),
           ATUBER_H3_PRECISION:'bf16',YEOUL_H3_PYTHON:path.join(dir,'h3-python.exe'),
           YEOUL_STRUCTURE_MODELS:path.join(dir,'structure'),
           ATUBER_IMAGE_MODEL:path.join(dir,'qwen'),YEOUL_IMAGE_PYTHON:path.join(dir,'image-python.exe')}
    });
    const closed = once(server,'close');
    try {
      const lines = createInterface({input:server.stdout});
      const [ready] = await once(lines,'line',{signal:AbortSignal.timeout(5000)});
      const port = Number(ready.match(/127\.0\.0\.1:(\d+)\//)?.[1]);
      assert(port>0 && port!==8765 && port!==8766);
      const local = client(port);
      await t.test('launcher reconnects without opening a second worker or loading history',async () => {
        assert(!fs.existsSync(path.join(dir,'.local','studio','active-port')));
        const api = require(path.join(dir,'tools','studio-port.cjs'));
        api.record(port);
        const status = await fetch('http://127.0.0.1:'+port+'/api/studio/status');
        assert.deepEqual(await status.json(),{app:'yeoul',creatorVersion:api.creatorVersion});
        const output=execFileSync(process.execPath,['tools/launch-studio.cjs','--check'],
          {cwd:dir,windowsHide:true,encoding:'utf8',env:{...process.env,PORT:''}});
        assert(output.includes('127.0.0.1:'+port+'/create'));
      });
      await t.test('capabilities, request limits and input validation',() => api(dir,local));
      await t.test('history, private files and media ranges',() => files(dir,local));
      await t.test('viewer link, builder and static resources',() => pages(local));
      await t.test('worker recovery, Qwen, H3, Anima, LoRA import and reuse',() => workflow(dir,local));
    } finally {
      server.kill();
      await closed;
    }
  } finally {
    assert.equal(path.dirname(fs.realpathSync(dir)),parent);
    fs.rmSync(dir,{recursive:true,maxRetries:3});
  }
});
