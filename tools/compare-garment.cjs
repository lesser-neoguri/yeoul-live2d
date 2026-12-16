// Draw complete, independently evaluated rigs. Both views share the same crop and clock.
const fs = require('node:fs');
const path = require('node:path');
const { createCanvas, GlobalFonts } = require('@napi-rs/canvas');
const { actor, encoderFor } = require('./live2d-video.cjs');

async function render(folder, ffmpeg) {
  const { ticks, rows, label, cameras } = JSON.parse(fs.readFileSync(path.join(folder, 'info.json'), 'utf8'));
  const width = 1920, height = 1080, half = width / 2;
  GlobalFonts.registerFromPath('C:/Windows/Fonts/malgunbd.ttf', 'MalgunBd');
  const ctx = createCanvas(width, height).getContext('2d');
  const models = rows.map((_, i) => actor(path.join(folder, String(i)), half, 850));
  const encoder = encoderFor(ffmpeg, path.join(folder, 'output.mp4'), width, height, 30, 16);
  const ink = '#20333d', teal = '#08786e', plum = '#ae4772', dim = '#566671';
  function rect(x, y, w, h, color) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  }
  function title(str, x, y, size, color = ink, align = 'left') {
    ctx.textBaseline = 'middle';
    ctx.textAlign = align;
    ctx.font = size + 'px MalgunBd';
    ctx.fillStyle = color;
    ctx.fillText(str, x, y);
  }
  function graph(row, x, tick) {
    const start = x + 223, span = 462, y = 1019;
    const colors = row.signals.length === 1 ? [dim] : [teal, plum];
    title('세로 관성', x + 40, y - 20, 22);
    colors.forEach((color, i) => {
      title(colors.length === 1 ? '공통' : ['왼쪽', '오른쪽'][i], x + 40 + i * 74, y + 16, 22, color);
    });
    const cursor = k => start + span * k / 324;
    rect(start, y, span, 1, '#ccd4d7');
    rect(cursor(252), y - 44, 2, 88, '#c1cace');
    for (const [i, signal] of row.signals.entries()) {
      ctx.strokeStyle = colors[i];
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (let k = 0; k < 324; k++) ctx.lineTo(cursor(k), y - 67 * signal[k]);
      ctx.stroke();
    }
    rect(cursor(tick), y - 44, 2, 88, ink);
    title('정지 후 여운', x + 914, y - 23, 21, dim, 'right');
    title(row.stats.settle_ms + ' ms', x + 914, y + 16, 36, colors[0], 'right');
  }
  try {
    for (let i = 0; i < ticks.length; i++) {
      const zoom = i >= 162, tick = ticks[i];
      rect(0, 0, width, height, '#ffffff');
      rect(0, 0, width, 83, ink);
      title(label, 40, 40, 32, '#ffffff');
      title(zoom ? '상반신  /  0.5배속' : '전신  /  1배속', width - 42, 40, 27, '#d0efe7', 'right');
      for (let j = 0; j < 2; j++) {
        const x = j * half;
        rect(x, 83, half, 857, '#f6f4f0');
        ctx.drawImage(models[j].draw(...cameras[Number(zoom)]), x, 86);
        title(j ? '수정 후' : '수정 전', x + 40, 139, 32, j ? teal : dim);
        title(j ? '좌우 독립' : '공통 제어', x + 40, 182, 22, j ? teal : dim);
        graph(rows[j], x, tick);
      }
      rect(half - 1, 83, 2, height - 83, '#dce0df');
      rect(0, 940, width, 5, '#e3e8e8');
      rect(0, 940, width * (i + 1) / ticks.length, 5, '#47a293');
      if (tick >= 252) title('동작 정지', half, 41, 26, '#ffd597', 'center');
      await encoder.write(ctx);
    }
  } finally {
    for (const m of models) m.close();
    await encoder.finish();
  }
}

render(...process.argv.slice(2)).catch(e => { console.error(e); process.exitCode = 1; });
