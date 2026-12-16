// Optional, offline webcam controller. No camera access or model loading on page load.
(() => {
  'use strict';
  const assetURL = new URL('tracking/landmarker.js', document.baseURI);
  let assets;
  let current;

  // Classic scripts can be loaded by a double-clicked file:// page as well as HTTP.
  function loadAssets() {
    if (!assets) assets = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = assetURL;
      script.onerror = () => {
        script.remove();
        assets = null;
        reject(new Error('tracking/landmarker.js 파일을 찾을 수 없어요.'));
      };
      script.onload = () => {
        script.remove();
        resolve(window.YeLandmarkerData);
        delete window.YeLandmarkerData;
      };
      document.head.appendChild(script);
    });
    return assets;
  }

  // MediaPipe reports the camera pose in column-major 3D coordinates.
  // Mirror the pose for a selfie view. Anatomical left is then on screen left.
  function readPose(result) {
    const m = result.facialTransformationMatrixes[0]?.data;
    const shapes = result.faceBlendshapes[0]?.categories;
    if (!m || !shapes) return null;
    const values = Object.fromEntries(shapes.map(c => [c.categoryName, c.score]));
    const clamp = (n, min = 0) => Math.max(min, Math.min(1, n));
    const open = blink => 1 - clamp((blink - 0.10) / 0.60);
    // Optional blendshapes can be absent on older trackers. A small dead
    // zone keeps the painted resting expression steady around neutral.
    const score = key => values[key] ?? 0;
    const signed = (v, range) => Math.sign(v) * clamp((Math.abs(v) - .06) / range);
    const brow = side => signed(.55 * score('browInnerUp') +
      .75 * score('browOuterUp' + side) - score('browDown' + side), .55);
    const corner = side => signed(score('mouthSmile' + side) - score('mouthFrown' + side), .68);
    const pose = {
      x: clamp(-Math.atan2(m[8], m[10]) / 0.55, -1),
      y: clamp(-Math.atan2(m[9], Math.hypot(m[8], m[10])) / 0.45, -1),
      roll: clamp(Math.atan2(m[1], m[0]) / 0.5, -1),
      eyeL: open(values.eyeBlinkLeft),
      eyeR: open(values.eyeBlinkRight),
      browL: brow('Left'),
      browR: brow('Right'),
      mouth: clamp((values.jawOpen - 0.025) / 0.53),
      smile: clamp((values.mouthSmileLeft + values.mouthSmileRight - 0.12) / 1.38),
      cornerL: corner('Left'),
      cornerR: corner('Right'),
      pucker: clamp((Math.max(score('mouthPucker'), score('mouthFunnel')) - .08) / .68),
    };
    // In mirror view the left eye looking inward and the right looking
    // outward both move the irises to screen right. Y increases downward.
    if (shapes.some(c => c.categoryName.startsWith('eyeLook'))) {
      pose.gazeX = signed((score('eyeLookInLeft') + score('eyeLookOutRight') -
        score('eyeLookOutLeft') - score('eyeLookInRight')) / 2, .43);
      pose.gazeY = signed((score('eyeLookDownLeft') + score('eyeLookDownRight') -
        score('eyeLookUpLeft') - score('eyeLookUpRight')) / 2, .43);
    }
    return Object.values(pose).every(Number.isFinite) ? pose : null;
  }

  // Run synchronous inference off the animation thread. All code, the model
  // and the WASM binary are unpacked locally. Do not send SDK usage metrics.
  function trackerWorker() {
    const localFetch = self.fetch.bind(self);
    self.fetch = (resource, options) => {
      const url = String(resource?.url ?? resource);
      if (!url.startsWith('blob:')) return Promise.reject(new Error('Offline tracker'));
      return localFetch(resource, options);
    };

    async function unpack(encoded) {
      const bytes = Uint8Array.fromBase64
        ? Uint8Array.fromBase64(encoded)
        : Uint8Array.from(atob(encoded), ch => ch.charCodeAt(0));
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return new Uint8Array(await new Response(stream).arrayBuffer());
    }

    async function load(data) {
      const [sdk, loader, wasm, model] = await Promise.all(
        [data.sdk, data.loader, data.wasm, data.model].map(unpack)
      );
      const blob = (bytes, type) => URL.createObjectURL(new Blob([bytes], {type}));
      const script = blob(sdk, 'text/javascript');
      const wasmLoaderPath = blob(loader, 'text/javascript');
      const wasmBinaryPath = blob(wasm, 'application/wasm');
      try {
        importScripts(script);
        return await self.Vision.FaceLandmarker.createFromOptions(
          {wasmLoaderPath, wasmBinaryPath},
          {
            baseOptions: {modelAssetBuffer: model, delegate: 'CPU'},
            numFaces: 1,
            runningMode: 'VIDEO',
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: true,
          }
        );
      } finally {
        [script, wasmLoaderPath, wasmBinaryPath].forEach(url => URL.revokeObjectURL(url));
      }
    }

    let detector;
    self.onmessage = async ({data}) => {
      try {
        if (data.assets) {
          detector = await load(data.assets);
          self.postMessage({ready: true});
        } else {
          const result = detector.detectForVideo(data.frame, data.time);
          self.postMessage({pose: readPose(result)});
        }
      } catch (error) {
        self.postMessage({error: String(error)});
      } finally {
        data.frame?.close();
      }
    };
  }

  function status(session, name) {
    if (session.status !== name) {
      session.status = name;
      session.onStatus(name);
    }
  }

  function stop() {
    const s = current;
    if (!s) return;
    current = null;
    s.cancel();
    cancelAnimationFrame(s.raf);
    s.worker?.terminate();
    s.stream?.getTracks().forEach(track => track.stop());
    s.video.srcObject = null;
    status(s, 'off');
  }

  async function openCamera(s) {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {facingMode: 'user', width: {ideal: 640}, height: {ideal: 480}, frameRate: {ideal: 30}},
        audio: false,
      });
    } catch (error) {
      if (error.name === 'NotAllowedError') throw new Error('브라우저에서 카메라 사용을 허용해 주세요.');
      if (error.name === 'NotFoundError') throw new Error('연결된 카메라를 찾을 수 없어요.');
      throw new Error('카메라를 열 수 없어요. 다른 앱에서 사용 중인지 확인해 주세요.');
    }
    // A permission prompt can resolve after the user has switched modes.
    if (s !== current) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    s.stream = stream;
    stream.getVideoTracks()[0].onended = () => { if (s === current) stop(); };
    s.video.srcObject = stream;
    try { await s.video.play(); }
    catch { throw new Error('카메라 영상을 재생할 수 없어요.'); }
  }

  async function initWorker(s, onFrame) {
    const data = await loadAssets();
    if (s !== current) return;
    const code = [readPose.toString(), '\n(', trackerWorker.toString(), ')()'];
    const url = URL.createObjectURL(new Blob(code, {type: 'text/javascript'}));
    try { s.worker = new Worker(url); }
    finally { URL.revokeObjectURL(url); }
    return new Promise((resolve, reject) => {
      const fail = reason => {
        if (s !== current) return;
        console.warn('Face Landmarker', reason);
        if (s.ready) stop();
        else reject(new Error('얼굴 추적기를 시작할 수 없어요. 최신 Chrome에서 다시 열어 주세요.'));
      };
      s.worker.onerror = event => fail(event.message);
      s.worker.onmessage = ({data}) => {
        if (s !== current) return;
        if (data.error) return fail(data.error);
        if (data.ready) {
          s.ready = true;
          resolve();
        } else {
          s.busy = false;
          const now = performance.now();
          if (data.pose) {
            s.lastFace = now;
            status(s, 'active');
            onFrame(data.pose);
          } else if (now - s.lastFace > 400) {
            status(s, 'lost');
          }
        }
      };
      s.worker.postMessage({assets: data});
    });
  }

  function loop(s) {
    if (s !== current) return;
    const video = s.video;
    s.raf = requestAnimationFrame(() => loop(s));
    if (s.busy || video.readyState < 2 || s.lastTime === video.currentTime) return;
    s.lastTime = video.currentTime;
    s.busy = true;
    // Never queue a second frame behind a slow detection.
    createImageBitmap(video).then(frame => {
      if (s !== current) return frame.close();
      s.worker.postMessage({frame, time: performance.now()}, [frame]);
    }).catch(() => { if (s === current) stop(); });
  }

  async function start(onFrame, onStatus = () => {}) {
    stop();
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw new Error('카메라는 localhost 또는 HTTPS에서 사용할 수 있어요.');
    }
    if (!window.Worker || !window.OffscreenCanvas || !window.DecompressionStream || !window.createImageBitmap) {
      throw new Error('얼굴 추적은 최신 Chrome에서 사용해 주세요.');
    }
    const s = {onStatus, video: document.createElement('video')};
    s.video.muted = true;
    s.video.playsInline = true;
    const cancelled = new Promise((_, reject) => {
      s.cancel = () => reject(new DOMException('얼굴 추적을 중지했어요.', 'AbortError'));
    });
    current = s;
    status(s, 'waiting');
    try {
      await Promise.race([cancelled, Promise.all([openCamera(s), initWorker(s, onFrame)])]);
      if (s !== current) return;
      s.lastFace = performance.now();
      loop(s);
    } catch (error) {
      if (s === current) stop();
      if (error.name === 'AbortError' || /[가-힣]/.test(error.message)) throw error;
      throw new Error('얼굴 추적을 시작하지 못했어요. 최신 Chrome에서 다시 시도해 주세요.');
    }
  }

  window.addEventListener('pagehide', stop);
  window.YeTracking = {start, stop};
})();
