'use strict';
// Keep the active Studio discoverable when an older server is still exporting
// and a temporary gap opens in the usual sequence of loopback ports.
const fs = require('node:fs');
const path = require('node:path');
const creatorVersion = 52;
const file = path.join(__dirname,'..','.local','studio','active-port');
const valid = port => Number.isSafeInteger(port) && port>0 && port<=65535;

function record(port) {
  if (!valid(port)) return;
  try {
    fs.mkdirSync(path.dirname(file),{recursive:true});
    const pending = file+'.'+process.pid;
    fs.writeFileSync(pending,String(port));
    fs.renameSync(pending,file);
  } catch (error) {
    console.warn('Could not remember this Studio port:',error.message);
  }
}

function previous() {
  try {
    const port = Number(fs.readFileSync(file,'utf8'));
    return valid(port) ? port : null;
  } catch { return null; }
}

async function probe(port) {
  try {
    const response = await fetch('http://127.0.0.1:'+port+'/api/studio/status',
      {redirect:'error',signal:AbortSignal.timeout(1500)});
    if (!response.ok) {
      await response.body?.cancel();
      return 'busy';
    }
    const info = await response.json();
    return info.app==='yeoul' && Boolean(info.lowVram)===(process.env.YEOUL_LOW_VRAM==='1') &&
      Number.isInteger(info.creatorVersion) &&
      info.creatorVersion>=creatorVersion ? 'current' : 'busy';
  } catch (err) {
    return err.cause?.code==='ECONNREFUSED' ? 'available' : 'busy';
  }
}

async function choose(requested, last=previous(), inspect=probe) {
  const port = Number(requested || 8765);
  if (!valid(port)) throw new Error('Invalid Studio port');
  if (!requested && valid(last) && last!==port && await inspect(last)==='current') {
    return {port:last,running:true};
  }
  for (let i=port;i<=Math.min(65535,port+16);i++) {
    const status = await inspect(i);
    if (status==='current') return {port:i,running:true};
    if (status==='available') return {port:i,running:false};
  }
  throw new Error('No free local Studio port. Existing processes were left running.');
}
module.exports = {creatorVersion,record,choose};
