/**
 * Three.js WebGL 3D Self-Supervised Attention Relief Engine.
 * Displaces a high-resolution 256x256 mesh vertically by SSASR's learned spatial attention
 * field (or high-frequency edge residual), draped with the 4x super-resolved RGB texture.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const TERRAIN_VERT = /* glsl */ `
uniform sampler2D uAttnTex;
uniform sampler2D uResidualTex;
uniform float uHeightScale;
uniform float uHeightMode; // 0 = attention, 1 = residual magnitude

varying vec2 vUv;
varying float vElev;
varying vec3 vNormal;
varying vec3 vWorldPos;

float sampleHeight(vec2 uv) {
  if (uHeightMode < 0.5) {
    return texture2D(uAttnTex, uv).r;
  } else {
    vec3 r = texture2D(uResidualTex, uv).rgb;
    return clamp(length(r - 0.5) * 3.8, 0.0, 1.0);
  }
}

void main() {
  vUv = uv;
  float h = sampleHeight(uv);
  vElev = h;

  // Finite-difference surface normal for crisp topographic lighting
  vec2 eps = vec2(1.0 / 256.0, 0.0);
  float hL = sampleHeight(uv - eps.xy);
  float hR = sampleHeight(uv + eps.xy);
  float hD = sampleHeight(uv - eps.yx);
  float hU = sampleHeight(uv + eps.yx);

  vec3 pos = position;
  pos.z += h * uHeightScale;

  vec3 n = normalize(vec3((hL - hR) * uHeightScale * 22.0, (hD - hU) * uHeightScale * 22.0, 1.0));
  vNormal = normalize(mat3(modelMatrix) * n);

  vec4 wp = modelMatrix * vec4(pos, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const TERRAIN_FRAG = /* glsl */ `
uniform sampler2D uColorTex;
uniform sampler2D uAttnTex;
uniform sampler2D uErrTex;
uniform float uShaderMode; // 0 = RGB+glow, 1 = pure RGB, 2 = Inferno attention, 3 = Error reduction
uniform float uContourOpacity;

varying vec2 vUv;
varying float vElev;
varying vec3 vNormal;
varying vec3 vWorldPos;

vec3 inferno(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.02, 0.02, 0.09);
  vec3 c1 = vec3(0.34, 0.06, 0.43);
  vec3 c2 = vec3(0.73, 0.21, 0.33);
  vec3 c3 = vec3(0.98, 0.55, 0.04);
  vec3 c4 = vec3(0.99, 0.99, 0.64);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

void main() {
  vec3 rgb = texture2D(uColorTex, vUv).rgb;
  float attn = texture2D(uAttnTex, vUv).r;
  vec3 errCol = texture2D(uErrTex, vUv).rgb;

  vec3 baseCol = rgb;
  if (uShaderMode > 1.5 && uShaderMode < 2.5) {
    baseCol = inferno(attn);
  } else if (uShaderMode >= 2.5) {
    baseCol = errCol;
  } else if (uShaderMode < 0.5) {
    // RGB draped with subtle luminous emerald/cyan attention highlight on peaks
    vec3 peakGlow = mix(vec3(0.06, 0.72, 0.51), vec3(0.22, 0.74, 0.97), smoothstep(0.45, 0.9, attn));
    baseCol = mix(rgb, peakGlow, smoothstep(0.35, 0.95, attn) * 0.34);
  }

  // Topographic elevation contour lines
  float contour = abs(fract(vElev * 10.0) - 0.5);
  float line = smoothstep(0.06, 0.015, contour) * uContourOpacity * smoothstep(0.08, 0.25, vElev);
  baseCol = mix(baseCol, vec3(0.22, 0.85, 0.98), line * 0.65);

  // Clean observatory directional + rim lighting
  vec3 N = normalize(vNormal);
  vec3 L = normalize(vec3(0.45, 0.75, 0.65));
  vec3 V = normalize(cameraPosition - vWorldPos);
  float diff = max(dot(N, L), 0.0);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.14;

  vec3 col = baseCol * (0.58 + 0.48 * diff) + vec3(0.7, 0.88, 1.0) * spec;
  gl_FragColor = vec4(col, 1.0);
}
`;

export class AttentionTerrain3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.active = false;
    this.camAnim = null;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#04070d');

    const w = canvas.clientWidth || 960;
    const h = canvas.clientHeight || 640;
    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.05, 120);
    this.camera.position.set(0, -8.8, 7.6);
    this.camera.up.set(0, 0, 1);

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 2.8;
    this.controls.maxDistance = 28;
    this.controls.maxPolarAngle = Math.PI * 0.49;

    // Subtle reference floor grid underneath the relief surface
    const grid = new THREE.GridHelper(18, 18, 0x1e3a5f, 0x0f1f36);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -0.05;
    this.scene.add(grid);

    this.uniforms = {
      uColorTex: { value: null },
      uAttnTex: { value: null },
      uResidualTex: { value: null },
      uErrTex: { value: null },
      uHeightScale: { value: 1.65 },
      uHeightMode: { value: 0.0 },
      uShaderMode: { value: 0.0 },
      uContourOpacity: { value: 0.35 },
    };

    this.mesh = null;
    this.frameMesh = null;

    canvas.addEventListener('pointerdown', () => {
      this.camAnim = null;
    });
    window.addEventListener('resize', () => this.resize());
    this._animate();
  }

  setActive(isActive) {
    this.active = isActive;
    if (isActive) this.resize();
  }

  resize() {
    const w = this.canvas.clientWidth || window.innerWidth;
    const h = this.canvas.clientHeight || window.innerHeight;
    if (w <= 0 || h <= 0) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  /**
   * Load textures for the selected scene (SSASR RGB, Attention Map, Residual Canvas, Error Reduction Canvas).
   */
  setSceneTextures({ ssasrImg, attnImg, residualCanvas, errCanvas, aspect }) {
    const makeTex = (src, isSRGB = false) => {
      const tex = new THREE.Texture(src);
      tex.needsUpdate = true;
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      if (isSRGB) tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    };

    ['uColorTex', 'uAttnTex', 'uResidualTex', 'uErrTex'].forEach((k) => {
      if (this.uniforms[k].value) this.uniforms[k].value.dispose();
    });

    this.uniforms.uColorTex.value = makeTex(ssasrImg, true);
    this.uniforms.uAttnTex.value = makeTex(attnImg, false);
    this.uniforms.uResidualTex.value = makeTex(residualCanvas, false);
    this.uniforms.uErrTex.value = makeTex(errCanvas, true);

    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.geometry.dispose();
    }
    if (this.frameMesh) {
      this.scene.remove(this.frameMesh);
      this.frameMesh.geometry.dispose();
    }

    const baseH = 7.2;
    const baseW = baseH * aspect;
    const geo = new THREE.PlaneGeometry(baseW, baseH, 240, 240);
    const mat = new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      vertexShader: TERRAIN_VERT,
      fragmentShader: TERRAIN_FRAG,
      side: THREE.DoubleSide,
    });
    this.mesh = new THREE.Mesh(geo, mat);
    this.scene.add(this.mesh);

    // Subtle glowing border frame at Z=0
    const hw = baseW / 2;
    const hh = baseH / 2;
    const fPts = [
      new THREE.Vector3(-hw, -hh, 0.01),
      new THREE.Vector3(hw, -hh, 0.01),
      new THREE.Vector3(hw, hh, 0.01),
      new THREE.Vector3(-hw, hh, 0.01),
      new THREE.Vector3(-hw, -hh, 0.01),
    ];
    const fGeo = new THREE.BufferGeometry().setFromPoints(fPts);
    const fMat = new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.45 });
    this.frameMesh = new THREE.Line(fGeo, fMat);
    this.scene.add(this.frameMesh);
  }

  setHeightScale(val) {
    this.uniforms.uHeightScale.value = val;
  }

  setHeightMode(mode) {
    this.uniforms.uHeightMode.value = mode === 'residual' ? 1.0 : 0.0;
  }

  setShaderMode(mode) {
    const map = { rgb_glow: 0.0, rgb: 1.0, inferno: 2.0, error: 3.0 };
    this.uniforms.uShaderMode.value = map[mode] ?? 0.0;
  }

  setContourOpacity(val) {
    this.uniforms.uContourOpacity.value = val;
  }

  setCameraPreset(preset) {
    let pos;
    if (preset === 'top') pos = new THREE.Vector3(0, -0.01, 11.8);
    else if (preset === 'horizon') pos = new THREE.Vector3(0, -10.5, 2.7);
    else pos = new THREE.Vector3(3.8, -8.8, 6.8); // isometric

    this.camAnim = {
      startPos: this.camera.position.clone(),
      endPos: pos,
      startLook: this.controls.target.clone(),
      endLook: new THREE.Vector3(0, 0, 0.4),
      startTime: performance.now(),
      duration: 650,
    };
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    if (!this.active) return;

    if (this.camAnim) {
      const p = Math.min((performance.now() - this.camAnim.startTime) / this.camAnim.duration, 1.0);
      const ease = 1.0 - Math.pow(1.0 - p, 3);
      this.camera.position.lerpVectors(this.camAnim.startPos, this.camAnim.endPos, ease);
      this.controls.target.lerpVectors(this.camAnim.startLook, this.camAnim.endLook, ease);
      if (p >= 1.0) this.camAnim = null;
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
