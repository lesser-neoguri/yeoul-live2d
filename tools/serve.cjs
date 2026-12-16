// Loopback only. Keep both the viewer and the builder on an explicit allowlist.
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const studio = require('./studio-api.cjs');

const root = path.resolve(__dirname, '..');
const allowed = /^\/(?:index\.html|Yeoul(?:-v[34])?\.html|web\/[\w-]+\.(?:js|css)|art\/(?:model\.js|mood[0-4]\.png|yeoul\.png)|tracking\/landmarker\.js)$/;
const types = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.png': 'image/png'
};

const server = http.createServer(async (req, res) => {
  const route = req.url.split('?', 1)[0];
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  if (route.startsWith('/api/')) return studio.route(req, res, route);
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    return res.writeHead(405, {Allow: 'GET, HEAD'}).end();
  }
  const builder = route === '/create' || route === '/create/';
  const file = builder ? '/web/create.html' : route === '/' ? '/index.html' : route;
  if (!builder && !allowed.test(file)) return res.writeHead(404).end();
  if (builder) res.setHeader('Content-Security-Policy',
    "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");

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
  if (process.env.PORT!=='0') require('./studio-port.cjs').record(server.address().port);
  console.log('Yeoul · http://127.0.0.1:' + server.address().port + '/');
});
module.exports = server;
