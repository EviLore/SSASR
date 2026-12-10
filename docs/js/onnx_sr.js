/**
 * Lazy-loaded client-side PyTorch -> ONNX 4x Super-Resolution engine (onnxruntime-web WASM).
 * Executes the full 16.6M-parameter RCAN_BIX4 + SSASR model directly in the browser on
 * 64x64 LR crops -> 256x256 HR RGB + 64x64 learned self-supervised attention map.
 */

const ORT_VERSION = '1.21.0';
const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

export class OnnxSuperResEngine {
  constructor() {
    this.ready = false;
    this.loading = false;
    this.session = null;
    this._ort = null;
    this._initPromise = null;
  }

  async init(onProgress) {
    if (this.ready) return;
    if (this._initPromise) return this._initPromise;

    this.loading = true;
    this._initPromise = (async () => {
      try {
        onProgress?.('loading', 'Loading ONNX WebAssembly runtime…', 10);
        const ort = await this._loadOrtScript();
        this._ort = ort;
        ort.env.wasm.wasmPaths = ORT_CDN_BASE;
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;

        onProgress?.('loading', 'Downloading SSASR 4× FP16 weights (~33 MB)…', 25);
        const buf = await this._fetchWithProgress('./models/ssasr_x4_fp16.onnx', (pct) => {
          onProgress?.('loading', `Downloading SSASR 4× weights (${pct}%)…`, 25 + pct * 0.55);
        });

        onProgress?.('loading', 'Compiling 16.6M-param graph in WASM…', 85);
        this.session = await ort.InferenceSession.create(buf, {
          executionProviders: ['wasm'],
        });

        this.ready = true;
        this.loading = false;
        onProgress?.('ready', 'SSASR 4× ONNX Ready (WASM)', 100);
      } catch (err) {
        this.loading = false;
        this._initPromise = null;
        onProgress?.('error', `ONNX error: ${err.message}`, 0);
        throw err;
      }
    })();

    return this._initPromise;
  }

  _loadOrtScript() {
    if (window.ort) return Promise.resolve(window.ort);
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = `${ORT_CDN_BASE}ort.wasm.min.js`;
      script.async = true;
      script.onload = () => (window.ort ? resolve(window.ort) : reject(new Error('window.ort missing')));
      script.onerror = () => reject(new Error('Failed to load onnxruntime-web'));
      document.head.appendChild(script);
    });
  }

  async _fetchWithProgress(url, onPct) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${url}`);
    const total = Number(resp.headers.get('content-length') || 0);
    if (!resp.body || !total) {
      const ab = await resp.arrayBuffer();
      onPct?.(100);
      return new Uint8Array(ab);
    }

    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      onPct?.(Math.min(100, Math.round((received / total) * 100)));
    }
    const out = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    return out;
  }

  /**
   * Upscale a 64x64 RGBA ImageData -> { srImageData (256x256), attnImageData (64x64), latencyMs }.
   */
  async upscale64(lrImageData) {
    if (!this.ready) await this.init();
    const ort = this._ort;
    const W = 64;
    const H = 64;
    const chw = new Float32Array(3 * H * W);
    const data = lrImageData.data;

    for (let i = 0; i < H * W; i++) {
      chw[i] = data[i * 4]; // R [0..255]
      chw[H * W + i] = data[i * 4 + 1]; // G
      chw[2 * H * W + i] = data[i * 4 + 2]; // B
    }

    const tensor = new ort.Tensor('float32', chw, [1, 3, H, W]);
    const t0 = performance.now();
    const outputs = await this.session.run({ lr_rgb: tensor });
    const latencyMs = performance.now() - t0;

    const srArr = outputs.sr_rgb.data; // [1, 3, 256, 256]
    const attnArr = outputs.attn_map.data; // [1, 1, 64, 64]

    const hrW = 256;
    const hrH = 256;
    const srRgba = new Uint8ClampedArray(hrW * hrH * 4);
    const plane = hrW * hrH;
    for (let i = 0; i < plane; i++) {
      srRgba[i * 4] = Math.max(0, Math.min(255, Math.round(srArr[i])));
      srRgba[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(srArr[plane + i])));
      srRgba[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(srArr[2 * plane + i])));
      srRgba[i * 4 + 3] = 255;
    }

    const attnRgba = new Uint8ClampedArray(W * H * 4);
    let sum = 0;
    for (let i = 0; i < W * H; i++) {
      const v = Math.max(0, Math.min(1, attnArr[i]));
      sum += v;
      const [r, g, b] = infernoRGB(v);
      attnRgba[i * 4] = r;
      attnRgba[i * 4 + 1] = g;
      attnRgba[i * 4 + 2] = b;
      attnRgba[i * 4 + 3] = 255;
    }

    return {
      srImageData: new ImageData(srRgba, hrW, hrH),
      attnImageData: new ImageData(attnRgba, W, H),
      attnMean: sum / (W * H),
      latencyMs,
    };
  }
}

export function infernoRGB(t) {
  const x = Math.max(0, Math.min(1, t));
  const stops = [
    [5, 5, 24],
    [87, 16, 110],
    [188, 55, 84],
    [249, 142, 9],
    [252, 255, 164],
  ];
  const scaled = x * 4;
  const idx = Math.min(3, Math.floor(scaled));
  const f = scaled - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}
