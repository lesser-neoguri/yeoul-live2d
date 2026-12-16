'use strict';
// Double-click launcher for the local Windows workstation.
const fs = require('node:fs');
const path = require('node:path');
const {spawn, execFileSync} = require('node:child_process');
const {choose} = require('./studio-port.cjs');
const check = process.argv.includes('--check');
let url;
function open() {
  console.log('Yeoul Studio  '+url+'/create');
  if (!check && process.platform === 'win32') {
    const browser = spawn(path.join(process.env.SystemRoot,'explorer.exe'),[url+'/create'],
      {stdio:'ignore',windowsHide:true,detached:true});
    browser.on('error',() => console.log('Open the address above in a browser.'));
    browser.unref();
  }
}
async function main() {
  const {port,running} = await choose(process.env.PORT);
  url = 'http://127.0.0.1:'+port;
  if (running) return open();
  process.env.PORT = String(port);
  if (check) throw new Error('Yeoul Studio is not running.');
  if (!fs.existsSync('art/model.js') || !fs.existsSync('art/mood4.png')) {
    for (const tool of ['bundle','expressions']) {
      execFileSync(process.execPath,['tools/'+tool+'.cjs'],{stdio:'inherit',windowsHide:true});
    }
  }
  const server = require('./serve.cjs');
  server.once('error',error => {
    console.error(error.code === 'EADDRINUSE' ? 'Port '+port+' is in use. Check the existing local server.' : error.message);
    process.exitCode = 1;
  });
  server.once('listening',() => {
    console.log('Keep this window open while generating an avatar.');
    open();
  });
}
main().catch(err => { console.error(err.message); process.exitCode=1; });
