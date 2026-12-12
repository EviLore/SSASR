/**
 * SSASR Interactive 4x Super-Resolution Lab Controller:
 *  - Mode 1: 2D Split-Screen Wipe + Synchronized 8x Pixel Loupe + Live Local Patch Y-PSNR
 *  - Mode 2: Three.js WebGL 3D Self-Supervised Attention Terrain
 *  - Mode 3: Live Client-Side PyTorch ONNX 4x Upscaler (64x64 -> 256x256)
 */

import { OnnxSuperResEngine, infernoRGB } from './onnx_sr.js';
import { AttentionTerrain3D } from './terrain3d.js';

const LAYER_LABELS = {
  bicubic: 'Bicubic (4×)',
  rcan: 'Official RCAN (4×)',
  lr: 'LR Input (Nearest)',
  hr: 'Ground Truth HR',
  ssasr: 'SSASR (4×)',
  attn: 'Learned Attention Map',
  residual: 'SSASR − RCAN Residual',
  error: 'Error Reduction',
};

const state = {
  data: null,
  mode: 'compare', // 'compare' | 'terrain' | 'onnx'
  sceneIdx: 0,
  leftLayer: 'bicubic',
  rightLayer: 'ssasr',
  attnBlend: 0,
  resGain: 14,
  wipeRatio: 0.5,
  draggingWipe: false,
  loupePos: { u: 0.5, v: 0.5 }, // normalized [0..1]
  loupeLocked: false,
  // Loaded image & derived pixel buffers for active scene
  imgs: null,
  pix: null,
  derivedCanvases: null,
  // ONNX Lab state
  onnxSourceImg: null,
  onnxCrop: { x: 0, y: 0 }, // top-left in source LR coordinates
  onnxDraggingCrop: false,
  onnxLastSrCanvas: null,
};

const el = {
  sceneList: document.getElementById('scene-list'),
  statPsnrWins: document.getElementById('stat-psnr-wins'),
  statSsimWins: document.getElementById('stat-ssim-wins'),
  statPsnrGain: document.getElementById('stat-psnr-gain'),
  panelCompare: document.getElementById('panel-compare'),
  panelTerrain: document.getElementById('panel-terrain'),
  panelOnnx: document.getElementById('panel-onnx'),
  selectLeft: document.getElementById('select-left'),
  selectRight: document.getElementById('select-right'),
  sliderAttnBlend: document.getElementById('slider-attn-blend'),
  valAttnBlend: document.getElementById('val-attn-blend'),
  sliderResGain: document.getElementById('slider-res-gain'),
  valResGain: document.getElementById('val-res-gain'),
  compareWrap: document.getElementById('compare-wrap'),
  compareCanvas: document.getElementById('compare-canvas'),
  wipeHandle: document.getElementById('wipe-handle'),
  wipeKnob: document.getElementById('wipe-knob'),
  badgeLeft: document.getElementById('badge-left'),
  badgeRight: document.getElementById('badge-right'),
  loupeLeft: document.getElementById('loupe-left'),
  loupeRight: document.getElementById('loupe-right'),
  loupeAttn: document.getElementById('loupe-attn'),
  loupeLeftLbl: document.getElementById('loupe-left-lbl'),
  loupeRightLbl: document.getElementById('loupe-right-lbl'),
  telemSceneTitle: document.getElementById('telem-scene-title'),
  telemLockHint: document.getElementById('telem-lock-hint'),
  tBicPsnr: document.getElementById('t-bic-psnr'),
  tBicSsim: document.getElementById('t-bic-ssim'),
  tRcanPsnr: document.getElementById('t-rcan-psnr'),
  tRcanSsim: document.getElementById('t-rcan-ssim'),
  tSsasrPsnr: document.getElementById('t-ssasr-psnr'),
  tSsasrSsim: document.getElementById('t-ssasr-ssim'),
  tCropDelta: document.getElementById('t-crop-delta'),
  tCropSub: document.getElementById('t-crop-sub'),
  terrainCanvas: document.getElementById('terrain-canvas'),
  terrainSceneName: document.getElementById('terrain-scene-name'),
  slider3dHeight: document.getElementById('slider-3d-height'),
  onnxFileInput: document.getElementById('onnx-file-input'),
  onnxSourceCanvas: document.getElementById('onnx-source-canvas'),
  btnRunOnnx: document.getElementById('btn-run-onnx'),
  onnxProg: document.getElementById('onnx-prog'),
  onnxStatusText: document.getElementById('onnx-status-text'),
  onnxPill: document.getElementById('onnx-pill'),
  onnxLatencyBadge: document.getElementById('onnx-latency-badge'),
  onnxOutLr: document.getElementById('onnx-out-lr'),
  onnxOutBic: document.getElementById('onnx-out-bic'),
  onnxOutSr: document.getElementById('onnx-out-sr'),
  onnxOutAttn: document.getElementById('onnx-out-attn'),
  btnDownloadSr: document.getElementById('btn-download-sr'),
};

const terrain = new AttentionTerrain3D(el.terrainCanvas);
const onnxEngine = new OnnxSuperResEngine();

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load ${src}`));
    img.src = src;
  });
}

function imageToPixels(img, w, h, smooth = true) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = smooth;
  ctx.drawImage(img, 0, 0, w, h);
  return { canvas: c, data: ctx.getImageData(0, 0, w, h).data };
}

function buildDerivedCanvases(w, h) {
  const { rcan, ssasr, hr, attn } = state.pix;
  const gain = state.resGain;

  // 1. Inferno Attention Map canvas
  const attnC = document.createElement('canvas');
  attnC.width = w;
  attnC.height = h;
  const attnCtx = attnC.getContext('2d');
  const attnImgData = attnCtx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const [r, g, b] = infernoRGB(attn[i * 4] / 255);
    attnImgData.data[i * 4] = r;
    attnImgData.data[i * 4 + 1] = g;
    attnImgData.data[i * 4 + 2] = b;
    attnImgData.data[i * 4 + 3] = 255;
  }
  attnCtx.putImageData(attnImgData, 0, 0);

  // 2. Amplified (SSASR - RCAN) High-Frequency Residual canvas centered at 128
  const resC = document.createElement('canvas');
  resC.width = w;
  resC.height = h;
  const resCtx = resC.getContext('2d');
  const resImgData = resCtx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const idx = i * 4;
    resImgData.data[idx] = Math.max(0, Math.min(255, Math.round(128 + (ssasr[idx] - rcan[idx]) * gain)));
    resImgData.data[idx + 1] = Math.max(0, Math.min(255, Math.round(128 + (ssasr[idx + 1] - rcan[idx + 1]) * gain)));
    resImgData.data[idx + 2] = Math.max(0, Math.min(255, Math.round(128 + (ssasr[idx + 2] - rcan[idx + 2]) * gain)));
    resImgData.data[idx + 3] = 255;
  }
  resCtx.putImageData(resImgData, 0, 0);

  // 3. Error Reduction Heatmap (Emerald Green where SSASR is closer to HR than RCAN; Coral where worse)
  const errC = document.createElement('canvas');
  errC.width = w;
  errC.height = h;
  const errCtx = errC.getContext('2d');
  const errImgData = errCtx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const idx = i * 4;
    const eRcan =
      (Math.abs(rcan[idx] - hr[idx]) +
        Math.abs(rcan[idx + 1] - hr[idx + 1]) +
        Math.abs(rcan[idx + 2] - hr[idx + 2])) /
      3;
    const eSsasr =
      (Math.abs(ssasr[idx] - hr[idx]) +
        Math.abs(ssasr[idx + 1] - hr[idx + 1]) +
        Math.abs(ssasr[idx + 2] - hr[idx + 2])) /
      3;
    const diff = (eRcan - eSsasr) * (gain * 0.65); // positive = SSASR win
    const t = Math.max(-1, Math.min(1, diff / 28));
    // Dark slate neutral -> Emerald green win / Coral loss
    let r = 18, g = 24, b = 38;
    if (t >= 0) {
      r = Math.round(18 + (16 - 18) * t);
      g = Math.round(24 + (215 - 24) * t);
      b = Math.round(38 + (142 - 38) * t);
    } else {
      const a = -t;
      r = Math.round(18 + (248 - 18) * a);
      g = Math.round(24 + (95 - 24) * a);
      b = Math.round(38 + (120 - 38) * a);
    }
    errImgData.data[idx] = r;
    errImgData.data[idx + 1] = g;
    errImgData.data[idx + 2] = b;
    errImgData.data[idx + 3] = 255;
  }
  errCtx.putImageData(errImgData, 0, 0);

  state.derivedCanvases = { attn: attnC, residual: resC, error: errC };
}

function getLayerDrawable(key) {
  if (key === 'bicubic') return state.imgs.bicubic;
  if (key === 'rcan') return state.imgs.rcan;
  if (key === 'lr') return state.pix.lrCanvas;
  if (key === 'hr') return state.imgs.hr;
  if (key === 'ssasr') return state.imgs.ssasr;
  return state.derivedCanvases[key];
}

async function selectScene(idx) {
  state.sceneIdx = idx;
  state.loupeLocked = false;
  el.telemLockHint.textContent = 'Hover image to inspect 8× pixels · Click to lock loupe';

  document.querySelectorAll('.scene-card').forEach((card, i) => {
    card.classList.toggle('active', i === idx);
  });

  const scene = state.data.scenes[idx];
  const base = `./assets/scenes/${scene.id}`;
  const [lr, bicubic, rcan, ssasr, hr, attn] = await Promise.all([
    loadImage(`${base}/lr.png`),
    loadImage(`${base}/bicubic.png`),
    loadImage(`${base}/rcan.png`),
    loadImage(`${base}/ssasr.png`),
    loadImage(`${base}/hr.png`),
    loadImage(`${base}/attn.png`),
  ]);

  const w = scene.hr_w;
  const h = scene.hr_h;
  state.imgs = { lr, bicubic, rcan, ssasr, hr, attn, w, h };

  const lrP = imageToPixels(lr, w, h, false);
  const rcanP = imageToPixels(rcan, w, h, true);
  const ssasrP = imageToPixels(ssasr, w, h, true);
  const hrP = imageToPixels(hr, w, h, true);
  const attnP = imageToPixels(attn, w, h, true);

  state.pix = {
    lrCanvas: lrP.canvas,
    rcan: rcanP.data,
    ssasr: ssasrP.data,
    hr: hrP.data,
    attn: attnP.data,
  };

  buildDerivedCanvases(w, h);

  // Update telemetry cards
  el.telemSceneTitle.textContent = `${scene.bench} · ${scene.title} (${w}×${h})`;
  el.tBicPsnr.textContent = `${scene.bicubic_psnr.toFixed(2)} dB`;
  el.tBicSsim.textContent = `SSIM ${scene.bicubic_ssim.toFixed(4)}`;
  el.tRcanPsnr.textContent = `${scene.rcan_psnr.toFixed(2)} dB`;
  el.tRcanSsim.textContent = `SSIM ${scene.rcan_ssim.toFixed(4)}`;
  el.tSsasrPsnr.textContent = `${scene.ssasr_psnr.toFixed(2)} dB`;
  el.tSsasrSsim.textContent = `${scene.psnr_gain >= 0 ? '+' : ''}${scene.psnr_gain.toFixed(4)} dB · SSIM ${scene.ssasr_ssim.toFixed(4)}`;

  // Push textures to Three.js 3D Attention Terrain
  el.terrainSceneName.textContent = `${scene.bench} · ${scene.title} (+${scene.psnr_gain.toFixed(4)} dB)`;
  terrain.setSceneTextures({
    ssasrImg: ssasr,
    attnImg: attn,
    residualCanvas: state.derivedCanvases.residual,
    errCanvas: state.derivedCanvases.error,
    aspect: w / h,
  });

  renderCompareCanvas();
  renderLoupes();
}

function renderCompareCanvas() {
  if (!state.imgs) return;
  const { w, h } = state.imgs;
  const canvas = el.compareCanvas;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  const splitX = Math.round(w * state.wipeRatio);

  // Left half
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, splitX, h);
  ctx.clip();
  ctx.imageSmoothingEnabled = state.leftLayer !== 'lr';
  ctx.drawImage(getLayerDrawable(state.leftLayer), 0, 0, w, h);
  ctx.restore();

  // Right half
  ctx.save();
  ctx.beginPath();
  ctx.rect(splitX, 0, w - splitX, h);
  ctx.clip();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(getLayerDrawable(state.rightLayer), 0, 0, w, h);
  ctx.restore();

  // Optional live attention overlay across full canvas
  if (state.attnBlend > 0) {
    ctx.save();
    ctx.globalAlpha = state.attnBlend / 100;
    ctx.globalCompositeOperation = 'screen';
    ctx.drawImage(state.derivedCanvases.attn, 0, 0, w, h);
    ctx.restore();
  }

  // Draw crisp loupe target square on the image
  const patchSize = 32;
  const cx = Math.max(patchSize / 2, Math.min(w - patchSize / 2, Math.round(state.loupePos.u * w)));
  const cy = Math.max(patchSize / 2, Math.min(h - patchSize / 2, Math.round(state.loupePos.v * h)));
  ctx.save();
  ctx.strokeStyle = state.loupeLocked ? '#10b981' : 'rgba(56, 189, 248, 0.9)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(cx - patchSize / 2, cy - patchSize / 2, patchSize, patchSize);
  ctx.restore();

  el.wipeHandle.style.left = `${(state.wipeRatio * 100).toFixed(2)}%`;
  el.badgeLeft.textContent = LAYER_LABELS[state.leftLayer];
  el.badgeRight.textContent = LAYER_LABELS[state.rightLayer];
}

function calcLocalPatchYPsnr(dataA, dataB, w, x0, y0, size) {
  let mse = 0;
  const count = size * size;
  for (let dy = 0; dy < size; dy++) {
    const rowOff = (y0 + dy) * w;
    for (let dx = 0; dx < size; dx++) {
      const i = (rowOff + x0 + dx) * 4;
      // ITU-R BT.601 Y-channel matching official RCAN/SSASR evaluation
      const yA = (65.481 * dataA[i] + 128.553 * dataA[i + 1] + 24.966 * dataA[i + 2]) / 255 + 16;
      const yB = (65.481 * dataB[i] + 128.553 * dataB[i + 1] + 24.966 * dataB[i + 2]) / 255 + 16;
      const d = yA - yB;
      mse += d * d;
    }
  }
  mse /= count;
  if (mse < 1e-10) return 99.0;
  return 10 * Math.log10((255 * 255) / mse);
}

function renderLoupes() {
  if (!state.imgs) return;
  const { w, h } = state.imgs;
  const patchSize = 28;
  const x0 = Math.max(0, Math.min(w - patchSize, Math.round(state.loupePos.u * w - patchSize / 2)));
  const y0 = Math.max(0, Math.min(h - patchSize, Math.round(state.loupePos.v * h - patchSize / 2)));

  const drawPatch = (canvas, drawable) => {
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(drawable, x0, y0, patchSize, patchSize, 0, 0, canvas.width, canvas.height);
  };

  drawPatch(el.loupeLeft, getLayerDrawable(state.leftLayer));
  drawPatch(el.loupeRight, getLayerDrawable(state.rightLayer));
  drawPatch(el.loupeAttn, state.derivedCanvases.attn);

  el.loupeLeftLbl.textContent = `${LAYER_LABELS[state.leftLayer].split(' ')[0]} (8×)`;
  el.loupeRightLbl.textContent = `${LAYER_LABELS[state.rightLayer].split(' ')[0]} (8×)`;

  const pRcan = calcLocalPatchYPsnr(state.pix.rcan, state.pix.hr, w, x0, y0, patchSize);
  const pSsasr = calcLocalPatchYPsnr(state.pix.ssasr, state.pix.hr, w, x0, y0, patchSize);
  const delta = pSsasr - pRcan;
  el.tCropDelta.textContent = `${delta >= 0 ? '+' : ''}${delta.toFixed(3)} dB`;
  el.tCropDelta.style.color = delta >= 0 ? 'var(--emerald)' : 'var(--coral)';
  el.tCropSub.textContent = `Patch (${x0},${y0}): RCAN ${pRcan.toFixed(2)} → ${pSsasr.toFixed(2)}`;
}

/* ==================== Mode 3: Live ONNX 4x Upscaler ==================== */

async function loadOnnxSample(sceneId) {
  const img = await loadImage(`./assets/scenes/${sceneId}/lr.png`);
  setOnnxSourceImage(img);
}

function setOnnxSourceImage(img) {
  // Normalize large uploaded photos down so LR source width/height is in [64..180] for crisp 64x64 cropping
  const maxDim = 180;
  let sw = img.naturalWidth || img.width;
  let sh = img.naturalHeight || img.height;
  if (Math.max(sw, sh) > maxDim) {
    const scale = maxDim / Math.max(sw, sh);
    sw = Math.max(64, Math.round(sw * scale));
    sh = Math.max(64, Math.round(sh * scale));
  } else if (Math.min(sw, sh) < 64) {
    const scale = 64 / Math.min(sw, sh);
    sw = Math.round(sw * scale);
    sh = Math.round(sh * scale);
  }

  const off = document.createElement('canvas');
  off.width = sw;
  off.height = sh;
  const octx = off.getContext('2d');
  octx.drawImage(img, 0, 0, sw, sh);
  state.onnxSourceImg = off;
  state.onnxCrop = {
    x: Math.max(0, Math.floor((sw - 64) / 2)),
    y: Math.max(0, Math.floor((sh - 64) / 2)),
  };
  renderOnnxSourceCanvas();
  previewOnnxInputCrop();
}

function renderOnnxSourceCanvas() {
  if (!state.onnxSourceImg) return;
  const src = state.onnxSourceImg;
  const scale = 2; // crisp 2x display scale
  const c = el.onnxSourceCanvas;
  c.width = src.width * scale;
  c.height = src.height * scale;
  const ctx = c.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(src, 0, 0, c.width, c.height);

  // Dim outside crop
  ctx.fillStyle = 'rgba(4, 7, 13, 0.48)';
  ctx.fillRect(0, 0, c.width, c.height);

  const cx = state.onnxCrop.x * scale;
  const cy = state.onnxCrop.y * scale;
  const cs = 64 * scale;
  ctx.drawImage(src, state.onnxCrop.x, state.onnxCrop.y, 64, 64, cx, cy, cs, cs);

  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.strokeRect(cx + 1, cy + 1, cs - 2, cs - 2);
}

function getCurrentOnnxCropImageData() {
  const tmp = document.createElement('canvas');
  tmp.width = 64;
  tmp.height = 64;
  const ctx = tmp.getContext('2d');
  ctx.drawImage(state.onnxSourceImg, state.onnxCrop.x, state.onnxCrop.y, 64, 64, 0, 0, 64, 64);
  return { canvas: tmp, imageData: ctx.getImageData(0, 0, 64, 64) };
}

function previewOnnxInputCrop() {
  if (!state.onnxSourceImg) return;
  const { canvas } = getCurrentOnnxCropImageData();

  const lrCtx = el.onnxOutLr.getContext('2d');
  lrCtx.imageSmoothingEnabled = false;
  lrCtx.drawImage(canvas, 0, 0, 256, 256);

  const bicCtx = el.onnxOutBic.getContext('2d');
  bicCtx.imageSmoothingEnabled = true;
  bicCtx.imageSmoothingQuality = 'high';
  bicCtx.drawImage(canvas, 0, 0, 256, 256);
}

async function runLiveOnnxSuperRes() {
  if (!state.onnxSourceImg) return;
  el.btnRunOnnx.disabled = true;

  try {
    await onnxEngine.init((status, msg, pct) => {
      el.onnxStatusText.textContent = msg;
      el.onnxProg.style.width = `${pct}%`;
      if (status === 'ready') {
        el.onnxPill.textContent = 'ONNX WASM Ready';
        el.onnxPill.style.color = 'var(--emerald)';
      }
    });

    el.onnxStatusText.textContent = 'Running 16.6M-param RCAN + SSASR 4× inference in WebAssembly…';
    // Yield one frame so UI updates cleanly before WASM compute
    await new Promise((r) => setTimeout(r, 30));

    const { imageData } = getCurrentOnnxCropImageData();
    const res = await onnxEngine.upscale64(imageData);

    // Paint 256x256 SSASR output
    const srCtx = el.onnxOutSr.getContext('2d');
    srCtx.putImageData(res.srImageData, 0, 0);

    // Paint 64x64 attention map upsampled smoothly to 256x256
    const tmpAttn = document.createElement('canvas');
    tmpAttn.width = 64;
    tmpAttn.height = 64;
    tmpAttn.getContext('2d').putImageData(res.attnImageData, 0, 0);
    const attnCtx = el.onnxOutAttn.getContext('2d');
    attnCtx.imageSmoothingEnabled = true;
    attnCtx.drawImage(tmpAttn, 0, 0, 256, 256);

    el.onnxLatencyBadge.textContent = `WASM · ${(res.latencyMs / 1000).toFixed(2)}s · Attn μ=${res.attnMean.toFixed(3)}`;
    el.onnxStatusText.textContent = `Completed 64×64 → 256×256 super-resolution in ${(res.latencyMs / 1000).toFixed(2)}s (exact PyTorch FP16 weights).`;
    el.btnDownloadSr.disabled = false;
  } catch (err) {
    console.error(err);
    el.onnxStatusText.textContent = `Inference error: ${err.message}`;
  } finally {
    el.btnRunOnnx.disabled = false;
  }
}

/* ==================== Event Binding ==================== */

function switchMode(mode) {
  state.mode = mode;
  document.querySelectorAll('.mode-tab').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  el.panelCompare.classList.toggle('hidden', mode !== 'compare');
  el.panelTerrain.classList.toggle('hidden', mode !== 'terrain');
  el.panelOnnx.classList.toggle('hidden', mode !== 'onnx');

  terrain.setActive(mode === 'terrain');
  if (mode === 'onnx' && !state.onnxSourceImg) {
    loadOnnxSample('Set14_img_014');
  }
}

function bindEvents() {
  document.querySelectorAll('.mode-tab').forEach((btn) => {
    btn.addEventListener('click', () => switchMode(btn.dataset.mode));
  });

  el.selectLeft.addEventListener('change', () => {
    state.leftLayer = el.selectLeft.value;
    renderCompareCanvas();
    renderLoupes();
  });
  el.selectRight.addEventListener('change', () => {
    state.rightLayer = el.selectRight.value;
    renderCompareCanvas();
    renderLoupes();
  });

  el.sliderAttnBlend.addEventListener('input', () => {
    state.attnBlend = Number(el.sliderAttnBlend.value);
    el.valAttnBlend.textContent = `${state.attnBlend}%`;
    renderCompareCanvas();
  });

  el.sliderResGain.addEventListener('input', () => {
    state.resGain = Number(el.sliderResGain.value);
    el.valResGain.textContent = `${state.resGain}×`;
    if (state.imgs) {
      buildDerivedCanvases(state.imgs.w, state.imgs.h);
      renderCompareCanvas();
      renderLoupes();
    }
  });

  // Wipe knob drag & canvas hover/click for 8x loupe
  el.wipeKnob.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    state.draggingWipe = true;
  });

  window.addEventListener('pointerup', () => {
    state.draggingWipe = false;
    state.onnxDraggingCrop = false;
  });

  window.addEventListener('pointermove', (e) => {
    if (!state.draggingWipe) return;
    const rect = el.compareCanvas.getBoundingClientRect();
    state.wipeRatio = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width));
    renderCompareCanvas();
  });

  el.compareCanvas.addEventListener('pointermove', (e) => {
    if (state.draggingWipe || state.loupeLocked) return;
    const rect = el.compareCanvas.getBoundingClientRect();
    state.loupePos.u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    state.loupePos.v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    renderCompareCanvas();
    renderLoupes();
  });

  el.compareCanvas.addEventListener('click', (e) => {
    if (state.draggingWipe) return;
    const rect = el.compareCanvas.getBoundingClientRect();
    state.loupePos.u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    state.loupePos.v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    state.loupeLocked = !state.loupeLocked;
    el.telemLockHint.textContent = state.loupeLocked
      ? 'Loupe locked (click image again to unlock)'
      : 'Hover image to inspect 8× pixels · Click to lock loupe';
    renderCompareCanvas();
    renderLoupes();
  });

  // 3D Terrain controls
  el.slider3dHeight.addEventListener('input', () => {
    terrain.setHeightScale(Number(el.slider3dHeight.value));
  });
  document.querySelectorAll('[data-hmode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-hmode]').forEach((b) => b.classList.toggle('active', b === btn));
      terrain.setHeightMode(btn.dataset.hmode);
    });
  });
  document.querySelectorAll('[data-smode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-smode]').forEach((b) => b.classList.toggle('active', b === btn));
      terrain.setShaderMode(btn.dataset.smode);
    });
  });
  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => terrain.setCameraPreset(btn.dataset.cam));
  });

  // ONNX Lab controls
  document.querySelectorAll('[data-sample]').forEach((btn) => {
    btn.addEventListener('click', () => loadOnnxSample(btn.dataset.sample));
  });

  el.onnxFileInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    loadImage(url).then((img) => {
      setOnnxSourceImage(img);
      URL.revokeObjectURL(url);
    });
  });

  const updateCropFromPointer = (e) => {
    if (!state.onnxSourceImg) return;
    const rect = el.onnxSourceCanvas.getBoundingClientRect();
    const u = (e.clientX - rect.left) / rect.width;
    const v = (e.clientY - rect.top) / rect.height;
    const sw = state.onnxSourceImg.width;
    const sh = state.onnxSourceImg.height;
    state.onnxCrop.x = Math.max(0, Math.min(sw - 64, Math.round(u * sw - 32)));
    state.onnxCrop.y = Math.max(0, Math.min(sh - 64, Math.round(v * sh - 32)));
    renderOnnxSourceCanvas();
    previewOnnxInputCrop();
  };

  el.onnxSourceCanvas.addEventListener('pointerdown', (e) => {
    state.onnxDraggingCrop = true;
    updateCropFromPointer(e);
  });
  el.onnxSourceCanvas.addEventListener('pointermove', (e) => {
    if (state.onnxDraggingCrop) updateCropFromPointer(e);
  });

  el.btnRunOnnx.addEventListener('click', runLiveOnnxSuperRes);

  el.btnDownloadSr.addEventListener('click', () => {
    const a = document.createElement('a');
    a.download = 'ssasr_4x_output.png';
    a.href = el.onnxOutSr.toDataURL('image/png');
    a.click();
  });
}

async function init() {
  bindEvents();

  const resp = await fetch('./data/scenes.json');
  if (!resp.ok) {
    throw new Error(`Failed to load ./data/scenes.json (HTTP ${resp.status})`);
  }
  state.data = await resp.json();

  const s = state.data.summary;
  el.statPsnrWins.textContent = `${s.psnr_wins}/${s.pooled_n}`;
  el.statSsimWins.textContent = `${s.ssim_wins}/${s.pooled_n}`;
  el.statPsnrGain.textContent = `+${s.psnr_gain.toFixed(3)}`;

  el.sceneList.innerHTML = state.data.scenes
    .map(
      (sc, idx) => `
    <button class="scene-card ${idx === 0 ? 'active' : ''}" data-sidx="${idx}">
      <img class="scene-thumb" src="./assets/scenes/${sc.id}/ssasr.png" alt="${sc.title}" loading="lazy" />
      <div>
        <div class="scene-name">
          <span>${sc.title}</span>
          <span class="scene-gain">+${sc.psnr_gain.toFixed(3)} dB</span>
        </div>
        <div class="scene-meta">${sc.bench} · ${sc.hr_w}×${sc.hr_h} · ${sc.ssasr_psnr.toFixed(2)} dB</div>
      </div>
    </button>`
    )
    .join('');

  el.sceneList.querySelectorAll('.scene-card').forEach((btn) => {
    btn.addEventListener('click', () => selectScene(Number(btn.dataset.sidx)));
  });

  await selectScene(0);
}

init();
