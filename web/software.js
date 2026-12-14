// Canvas2D renderer shared by the local preview exporter and non-WebGL browsers.
(() => {
  'use strict';

  function read(canvas) {
    const {width, height} = canvas;
    return canvas.getContext('2d', {willReadFrequently: true}).getImageData(0, 0, width, height);
  }

  function meshToPixels(target, source, mesh, view) {
    const {scale, dx, dy} = view;
    const {width: w, height: h, data: dst} = target;
    const {width: tw, height: th, data: src} = source;
    const {vertices: p, indices} = mesh;
    const behind=mesh.blend==='destination-over', clipped=mesh.blend==='source-atop';
    const stride = tw * 4;

    for (let i = 0; i < indices.length; i += 3) {
      let a = indices[i] * 4, b = indices[i+1] * 4, c = indices[i+2] * 4;
      if (p[a+1] > p[b+1]) { const t = a; a = b; b = t; }
      if (p[b+1] > p[c+1]) { const t = b; b = c; c = t; }
      if (p[a+1] > p[b+1]) { const t = a; a = b; b = t; }

      // Offset by half a pixel so integer output coordinates are sample centers.
      const ax = p[a] * scale + dx - .5, ay = p[a+1] * scale + dy - .5;
      const bx = p[b] * scale + dx - .5, by = p[b+1] * scale + dy - .5;
      const cx = p[c] * scale + dx - .5, cy = p[c+1] * scale + dy - .5;
      const y0 = Math.max(0, Math.ceil(ay)), y1 = Math.min(h, Math.ceil(cy));
      const det = (bx-ax)*(cy-ay) - (cx-ax)*(by-ay);
      if (y0 >= y1 || Math.abs(det) < 1e-10) continue;
      const ac = (cx-ax)/(cy-ay), ab = (bx-ax)/(by-ay), bc = (cx-bx)/(cy-by);
      const u0 = p[a+2] - .5, v0 = p[a+3] - .5;
      const bu = p[b+2] - p[a+2], bv = p[b+3] - p[a+3];
      const cu = p[c+2] - p[a+2], cv = p[c+3] - p[a+3];
      const ux = (bu*(cy-ay) - cu*(by-ay))/det, uy = (cu*(bx-ax) - bu*(cx-ax))/det;
      const vx = (bv*(cy-ay) - cv*(by-ay))/det, vy = (cv*(bx-ax) - bv*(cx-ax))/det;

      for (let y = y0; y < y1; ++y) {
        // Evaluate each shared edge from the same (upper) endpoint and include
        // only its left/top boundary. This also works for translucent triangles.
        const long = ax + (y-ay)*ac;
        const short = y < by ? ax + (y-ay)*ab : bx + (y-by)*bc;
        const left = Math.max(0, Math.ceil(det > 0 ? long : short));
        const right = Math.min(w, Math.ceil(det > 0 ? short : long));
        let u = u0 + (left-ax)*ux + (y-ay)*uy;
        let v = v0 + (left-ax)*vx + (y-ay)*vy;
        let j = (y*w+left)*4;
        for (let x = left; x < right; ++x, j += 4, u += ux, v += vx) {
          const tx = Math.max(0, Math.min(tw-1, u)), ty = Math.max(0, Math.min(th-1, v));
          const ix = tx | 0, iy = ty | 0;
          const tl = iy*stride + ix*4, tr = ix+1 < tw ? tl+4 : tl;
          const bl = iy+1 < th ? tl+stride : tl, br = bl + (tr-tl);

          // Canvas stores straight RGBA. Weighting each texel by its alpha
          // before filtering prevents color fringes around transparent hair.
          const fx = tx-ix, fy = ty-iy;
          const A = (1-fx)*(1-fy)*src[tl+3], B = fx*(1-fy)*src[tr+3];
          const C = (1-fx)*fy*src[bl+3], D = fx*fy*src[br+3];
          const alpha = A+B+C+D;
          if (alpha < .001) continue;
          const weight=behind?1-dst[j+3]/255:clipped?dst[j+3]/255:1;
          if(!weight)continue;
          const under = dst[j+3] * (behind?1:1-alpha/255);
          const out=alpha*weight+under, norm=1/out;
          dst[j]   = (weight*(A*src[tl]   + B*src[tr]   + C*src[bl]   + D*src[br])   + under*dst[j])   * norm;
          dst[j+1] = (weight*(A*src[tl+1] + B*src[tr+1] + C*src[bl+1] + D*src[br+1]) + under*dst[j+1]) * norm;
          dst[j+2] = (weight*(A*src[tl+2] + B*src[tr+2] + C*src[bl+2] + D*src[br+2]) + under*dst[j+2]) * norm;
          dst[j+3] = out;
        }
      }
    }
  }

  globalThis.YeSoftware = class {
    constructor(canvas, textures) {
      this.canvas = canvas;
      this.context = canvas.getContext('2d');
      this.textures = textures;
      this.atlas = read(textures.atlas);
    }

    render(meshes, view) {
      const {width, height} = this.canvas;
      if (!width || !height) return;
      if (!this.frame || this.frame.width !== width || this.frame.height !== height) {
        this.frame = this.context.createImageData(width, height);
      } else {
        this.frame.data.fill(0);
      }
      const face = read(this.textures.face);
      for (const mesh of meshes) {
        meshToPixels(this.frame, mesh.texture === 'face' ? face : this.atlas, mesh, view);
      }
      this.context.putImageData(this.frame, 0, 0);
    }
  };
})();
