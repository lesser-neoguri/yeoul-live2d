// Textured 2D triangle meshes in model pixels, shared with the software renderer.
(() => {
  'use strict';

  function makeProgram(gl) {
    const program = gl.createProgram();
    const precision = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT).precision ? 'highp' : 'mediump';
    function attach(type, source) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    attach(gl.VERTEX_SHADER, `
      attribute vec4 point;
      uniform vec4 transform;
      uniform vec2 texel;
      varying ${precision} vec2 uv;
      void main() {
        gl_Position = vec4(point.xy * transform.xy + transform.zw, 0., 1.);
        uv = point.zw * texel;
      }`);
    attach(gl.FRAGMENT_SHADER, `
      precision ${precision} float;
      varying ${precision} vec2 uv;
      uniform sampler2D image;
      void main() { gl_FragColor = texture2D(image, uv); }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    return program;
  }

  globalThis.YeWebGL = class {
    constructor(canvas, textures) {
      this.gl = canvas.getContext('webgl', {
        alpha: true, premultipliedAlpha: true, antialias: true,
        preserveDrawingBuffer: true, depth: false, stencil: false
      });
      if (!this.gl) throw Error('WebGL unavailable');
      this.textures = textures;
      this.init();
      canvas.addEventListener('webglcontextlost', e => e.preventDefault());
      canvas.addEventListener('webglcontextrestored', () => this.init());
    }

    init() {
      const gl = this.gl;
      const program = makeProgram(gl);
      gl.useProgram(program);
      this.transform = gl.getUniformLocation(program, 'transform');
      this.texel = gl.getUniformLocation(program, 'texel');
      const attrib = gl.getAttribLocation(program, 'point');
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.enableVertexAttribArray(attrib);
      gl.vertexAttribPointer(attrib, 4, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());

      // Keep texture filtering, compositing and the output canvas premultiplied.
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      this.maps = {};
      for (const name of ['atlas', 'face']) {
        const source = this.textures[name];
        const map = this.maps[name] = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, map);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      }
    }

    render(meshes, {scale, dx, dy}) {
      const gl = this.gl;
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      if (!w || !h || gl.isContextLost()) return;
      gl.viewport(0, 0, w, h);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform4f(this.transform, 2*scale/w, -2*scale/h, 2*dx/w - 1, 1 - 2*dy/h);
      gl.bindTexture(gl.TEXTURE_2D, this.maps.face);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, this.textures.face);

      let bound, mode;
      for (const {texture, vertices, indices, blend} of meshes) {
        if(mode!==blend){
          if(blend==='source-atop') gl.blendFunc(gl.DST_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
          else if(blend==='destination-over') gl.blendFunc(gl.ONE_MINUS_DST_ALPHA,gl.ONE);
          else gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
          mode=blend;
        }
        if (bound !== texture) {
          const {width, height} = this.textures[texture];
          gl.bindTexture(gl.TEXTURE_2D, this.maps[texture]);
          gl.uniform2f(this.texel, 1/width, 1/height);
          bound = texture;
        }
        gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STREAM_DRAW);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STREAM_DRAW);
        gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0);
      }
    }
  };
})();
