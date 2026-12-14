import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
const code=fs.readFileSync('web/tracking.js','utf8');
const bundle=fs.readFileSync('tracking/landmarker.js','utf8');
const env={window:{}};
vm.runInNewContext(bundle,env);
const data=env.window.YeLandmarkerData;
const binary=name=>gunzipSync(Buffer.from(data[name],'base64'));
assert.equal(createHash('sha256').update(binary('model')).digest('hex'),'64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff');
assert.equal(WebAssembly.validate(binary('wasm')),true);
const read=vm.runInNewContext('('+code.slice(code.indexOf('function readPose('),code.indexOf('// Run synchronous'))+')');
let matrix=[1,.2,0,0, 0,1,0,0, -.25,-.2,.9,0, 0,0,0,1];
const result={facialTransformationMatrixes:[{data:matrix}],faceBlendshapes:[{categories:Object.entries({eyeBlinkLeft:1,eyeBlinkRight:.05,mouthSmileLeft:.95,mouthSmileRight:.95,jawOpen:.4}).map(([categoryName,score])=>({categoryName,score}))}]};
let pose=read(result);
assert.equal(pose.eyeL,0);assert.equal(pose.eyeR,1);assert.equal(pose.smile,1);assert(pose.x>0&&pose.y>0&&pose.roll>0&&pose.mouth>.5);
assert.equal(read({facialTransformationMatrixes:[],faceBlendshapes:[]}),null);
console.log('Bundle and pose checks passed',pose);
let worker,activation=0,ended=0,frame,priv,clock=0;
const track={stop:()=>ended++},stream={getTracks:()=>[track],getVideoTracks:()=>[track]};
const allow=async()=>{activation++;return stream;};
const getUserMedia=()=>priv();
const main={isSecureContext:true,console,Blob,URL,document:{baseURI:'file:///example/index.html',currentScript:{src:'file:///example/web/tracking.js'},head:{appendChild(s){assert.equal(s.src.href||s.src,"file:///example/tracking/landmarker.js");main.YeLandmarkerData=data;s.onload()}},createElement(n){return n==='video'?{play:async()=>{},readyState:2,currentTime:1}:{remove(){}}}},navigator:{mediaDevices:{getUserMedia}},performance:{now:()=>clock},DOMException,Worker:class{constructor(url){worker=this;this.src=fetch(url).then(r=>r.text())} postMessage(d){if(d.assets)this.onmessage({data:{ready:true}})} terminate(){this.stopped=true}},requestAnimationFrame:()=>1,cancelAnimationFrame:()=>{},createImageBitmap:async()=>({close(){}}),OffscreenCanvas:class{},DecompressionStream,addEventListener(){}};
main.window=main;
vm.runInNewContext(code,main);
const statuses=[];
const onFrame=p=>frame=p;
const onStatus=s=>statuses.push(s);
const tracking=main.YeTracking;
assert.equal(activation,0);
priv=allow;
await tracking.start(onFrame,onStatus);
assert.equal(activation,1);
worker.onmessage({data:{pose}});
clock=700;
worker.onmessage({data:{pose:null}});
assert.equal(frame,pose);
tracking.stop();
assert.deepEqual(statuses,['waiting','active','lost','off']);assert.equal(ended,1);
assert(worker.stopped);
const src=await worker.src;
new vm.Script(src);
priv=()=>Promise.reject(new DOMException('no','NotAllowedError'));
await assert.rejects(tracking.start(onFrame,onStatus),/허용/);
let resolve;
priv=()=>new Promise(r=>resolve=r);
const pending=tracking.start(onFrame,onStatus);
tracking.stop();
await assert.rejects(pending,/중지/);
resolve(stream);
await new Promise(r=>setTimeout(r,1));
assert.equal(ended,2);
assert.deepEqual(statuses.slice(-4),['waiting','off','waiting','off']);
console.log('Camera mock tests passed');
const files=new Map();
const createObjectURL=blob=>{const url=URL.createObjectURL(blob);files.set(url,blob);return url};
class WebGLRenderingContext{}
class WebGL2RenderingContext{
  getSupportedExtensions(){return []}
  getExtension(){return null}
  getError(){return 0}
  getParameter(index){if(index===7938)return 'WebGL 2.0';if(index===35724)return 'WebGL GLSL ES 3.00'; if(index===7937||index===7936)return 'mock';return 128;}
  getContextAttributes(){return {majorVersion:2}}
  getShaderParameter(){return true}
  getProgramParameter(program,pname){return pname===35714?true:0}
  checkFramebufferStatus(){return 36053}
}
function createGl(canvas){const gl=new Proxy(new WebGL2RenderingContext(),{get(t,k){if(k in t)return t[k];if(k==='canvas')return canvas;if(k.startsWith('create'))return ()=>({});if(k==='getUniformLocation')return ()=>({}); return ()=>0}});return gl}
const wk={WebGLRenderingContext,WebGL2RenderingContext,console,fetch,atob,DecompressionStream,WebAssembly,TextEncoder,TextDecoder,Response,Blob,DOMException,performance,Uint8Array,ArrayBuffer,URL:class extends URL{static createObjectURL=createObjectURL},setTimeout,clearTimeout,setInterval,clearInterval,WorkerGlobalScope:class{},location:{href:'blob:null/specific'},navigator:{userAgent:'chrome'},postMessage(d){console.log(d);if(d.error)process.exitCode=1;},OffscreenCanvas:class{constructor(w,h){this.width=w;this.height=h}getContext(){return this.gl??=createGl(this);}},importScripts(url){const entry=files.get(url);if(!entry)throw Error('Unknown URL');const js=binary(entry.size>220000?'loader':'sdk');assert.equal(entry.size,js.length);vm.runInContext(js.toString(),wk);}};
wk.self=wk;
vm.createContext(wk);
vm.runInContext(src.replace('String(error)','String(error.stack)'),wk);
await wk.onmessage({data:{assets:data}});
if(!process.exitCode)await wk.onmessage({data:{frame:{width:320,height:320,close(){}},time:1}});
process.exit();
