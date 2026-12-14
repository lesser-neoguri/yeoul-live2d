// Serve only the demo and its browser assets, even in a private checkout.
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const allowed = /^\/(?:index\.html|Yeoul(?:-v[34])?\.html|web\/[\w-]+\.(?:js|css)|art\/(?:model\.js|mood[0-4]\.png)|tracking\/landmarker\.js)$/;
const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.png': 'image/png'
};

const server = http.createServer(async (req, res) => {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    return res.writeHead(405, {Allow: 'GET, HEAD'}).end();
  }
  const route = req.url.split('?', 1)[0];
  const file = route === '/' ? '/index.html' : route;
  if (!allowed.test(file)) return res.writeHead(404).end();

  try {
    const filename = path.join(root, file);
    if (await fs.realpath(filename) !== filename) return res.writeHead(404).end();
    const data = await fs.readFile(filename);
    res.writeHead(200, {
      'Content-Type': types[path.extname(file)],
      'Content-Length': data.length,
      'Cache-Control': 'no-cache'
    });
    res.end(req.method === 'HEAD' ? undefined : data);
  } catch {
    res.writeHead(404).end();
  }
});
server.listen(Number(process.env.PORT || 8765), '127.0.0.1', () => {
  console.log('Yeoul · http://127.0.0.1:' + server.address().port + '/');
});
