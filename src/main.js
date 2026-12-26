import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { Pass, FullScreenQuad } from 'three/examples/jsm/postprocessing/Pass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { SMAAPass } from 'three/examples/jsm/postprocessing/SMAAPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';

import { createSkyAndLighting } from './world/skyAndLighting.js';
import { createTerrain } from './world/terrain.js';
import { createWater } from './world/water.js';
import { createFoliageSea } from './world/foliageSea.js';
import { assembleWorldAssets } from './world/sceneAssembler.js';
import { createAtmosphereParticles } from './systems/particles.js';
import { createCameraController } from './systems/cameraController.js';
import { createSoundscape } from './systems/audio.js';
import { createHUD } from './ui/hud.js';

// Zero-Extra-Draw-Call Hardware-Depth Paired-Symmetric SSAO + Occluded Volumetric Crepuscular God-Rays Pass
// Reads exact post-alphaTest, post-wind-shader hardware DepthTexture from RenderPass!
class AtmosphericOpticsPass extends Pass {
  constructor(camera) {
    super();
    this.camera = camera;
    this.needsSwap = true;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tDiffuse: { value: null },
        tDepth: { value: null },
        uNear: { value: camera.near },
        uFar: { value: camera.far },
        uAspect: { value: camera.aspect },
        uAOStrength: { value: 0.54 },
        uSunScreenPos: { value: new THREE.Vector2(0.25, 0.85) },
        uSunRayColor: { value: new THREE.Color('#ffcc84') },
        uSunRayWeight: { value: 0.0 }
      },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        #include <packing>

        uniform sampler2D tDiffuse;
        uniform sampler2D tDepth;
        uniform float uNear;
        uniform float uFar;
        uniform float uAspect;
        uniform float uAOStrength;
        uniform vec2 uSunScreenPos;
        uniform vec3 uSunRayColor;
        uniform float uSunRayWeight;

        varying vec2 vUv;

        float getLinearDepth(vec2 uv) {
          float fragDepth = texture2D(tDepth, clamp(uv, 0.001, 0.999)).x;
          return -perspectiveDepthToViewZ(fragDepth, uNear, uFar);
        }

        void main() {
          vec4 base = texture2D(tDiffuse, vUv);
          float rawDepth = texture2D(tDepth, vUv).x;
          vec3 col = base.rgb;

          // Interleaved Gradient Noise per-pixel rotation (eliminates banding with just 6 symmetric pairs)
          float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));

          // 1. Paired-Symmetric Opposite-Tap Hardware-Depth SSAO
          // Identically 0.0 on any flat sloped plane (zero false slope darkening, zero normal facets,
          // zero alpha-card boxes!), while cleanly darkening concave architectural corners, eaves,
          // mortar recesses, boulder bases, grass roots, and grape cluster crevices!
          if (rawDepth < 0.9996) {
            float z0 = -perspectiveDepthToViewZ(rawDepth, uNear, uFar);
            if (z0 < 360.0) {
              float distFade = 1.0 - smoothstep(140.0, 340.0, z0);
              float radiusUV = clamp(0.68 / max(z0, 1.2), 0.0022, 0.024);
              float maxJump = max(0.42, z0 * 0.048);

              float baseAng = ign * 3.14159265;
              float occ = 0.0;

              for (int i = 0; i < 6; i++) {
                float fi = float(i);
                float ang = baseAng + fi * 0.5235988; // pi / 6 covers full 180 deg symmetric pairs
                float rScale = (0.32 + 0.68 * ((fi + 0.5) / 6.0)) * radiusUV;
                vec2 off = vec2(cos(ang) / uAspect, sin(ang)) * rScale;

                float zPlus = getLinearDepth(vUv + off);
                float zMinus = getLinearDepth(vUv - off);

                // Silhouette halo guard: replace cross-boundary depth jumps with z0
                if (abs(zPlus - z0) > maxJump) zPlus = z0;
                if (abs(zMinus - z0) > maxJump) zMinus = z0;

                // Concavity: positive ONLY when surrounding surface sits closer to camera than z0
                float concavity = z0 - 0.5 * (zPlus + zMinus);
                float normConcav = concavity / max(0.06, rScale * z0 * 1.45);
                occ += clamp(normConcav, 0.0, 1.0);
              }

              occ = (occ / 6.0) * distFade;
              float ao = clamp(1.0 - occ * uAOStrength, 0.44, 1.0);
              // Natural warm-earth / cool-shadow tint in occluded crevices instead of dead grey
              vec3 aoColor = mix(vec3(0.38, 0.36, 0.35), vec3(1.0), ao);
              col *= aoColor;
            }
          }

          // 2. Occluded Screen-Space Volumetric Crepuscular God-Rays (Tyndall Sunlight Shafts)
          if (uSunRayWeight > 0.004) {
            vec2 delta = (uSunScreenPos - vUv);
            float distToSun = length(vec2(delta.x * uAspect, delta.y));
            float radialMask = exp(-distToSun * 1.95);
            if (radialMask > 0.01) {
              vec2 stepUV = delta * (0.88 / 14.0);
              vec2 sampleUV = vUv + stepUV * ign;
              float accum = 0.0;
              float decay = 1.0;

              for (int s = 0; s < 14; s++) {
                sampleUV += stepUV;
                if (sampleUV.x < 0.0 || sampleUV.x > 1.0 || sampleUV.y < 0.0 || sampleUV.y > 1.0) {
                  break;
                }
                float sd = texture2D(tDepth, sampleUV).x;
                // Unoccluded sky pixel lets golden crepuscular ray stream past mountains, castle & trees!
                float isSky = step(0.9996, sd);
                vec2 dSun = sampleUV - uSunScreenPos;
                float sunProx = exp(-dot(vec2(dSun.x * uAspect, dSun.y), vec2(dSun.x * uAspect, dSun.y)) * 6.5);
                accum += isSky * (0.32 + 0.68 * sunProx) * decay;
                decay *= 0.935;
              }

              float shaft = (accum / 14.0) * radialMask * uSunRayWeight;
              col += uSunRayColor * shaft;
            }
          }

          gl_FragColor = vec4(col, base.a);
        }
      `,
      depthTest: false,
      depthWrite: false
    });

    this.fsQuad = new FullScreenQuad(this.material);
    this._sunWorld = new THREE.Vector3();
    this._camFwd = new THREE.Vector3();
  }

  updateSun(camera, skyState) {
    const u = this.material.uniforms;
    u.uNear.value = camera.near;
    u.uFar.value = camera.far;
    u.uAspect.value = camera.aspect;

    if (!skyState || !skyState.sunDir) {
      u.uSunRayWeight.value = 0.0;
      return;
    }

    camera.getWorldDirection(this._camFwd);
    const cosSun = this._camFwd.dot(skyState.sunDir);
    const nightFactor = skyState.nightFactor ?? 0.0;
    const sunsetFactor = skyState.sunsetFactor ?? 0.5;
    const sunUp = THREE.MathUtils.smoothstep(skyState.sunDir.y, -0.02, 0.14);

    if (cosSun <= 0.05 || nightFactor > 0.85 || sunUp <= 0.001) {
      u.uSunRayWeight.value = 0.0;
      return;
    }

    this._sunWorld.copy(camera.position).addScaledVector(skyState.sunDir, 1000.0);
    this._sunWorld.project(camera);
    u.uSunScreenPos.value.set(this._sunWorld.x * 0.5 + 0.5, this._sunWorld.y * 0.5 + 0.5);

    if (skyState.sunColor) {
      u.uSunRayColor.value.copy(skyState.sunColor).multiplyScalar(1.12);
    }
    const lookWeight = THREE.MathUtils.smoothstep(cosSun, 0.05, 0.72);
    u.uSunRayWeight.value = lookWeight * sunUp * (1.0 - nightFactor) * (0.16 + 0.30 * sunsetFactor);
  }

  render(renderer, writeBuffer, readBuffer) {
    this.material.uniforms.tDiffuse.value = readBuffer.texture;
    this.material.uniforms.tDepth.value = readBuffer.depthTexture;
    if (this.renderToScreen) {
      renderer.setRenderTarget(null);
    } else {
      renderer.setRenderTarget(writeBuffer);
    }
    this.fsQuad.render(renderer);
  }

  dispose() {
    this.material.dispose();
    this.fsQuad.dispose();
  }
}

// Subtle optical micro-contrast clarity + full-frame photographic lens vignette
const PhotographicLensShader = {
  uniforms: {
    tDiffuse: { value: null },
    uResolution: { value: new THREE.Vector2(1440, 900) },
    uClarity: { value: 0.20 },
    uVignette: { value: 0.18 }
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uResolution;
    uniform float uClarity;
    uniform float uVignette;
    varying vec2 vUv;

    void main() {
      vec2 texel = 1.0 / max(uResolution, vec2(1.0));
      vec4 center = texture2D(tDiffuse, vUv);
      vec3 n = texture2D(tDiffuse, vUv + vec2(0.0, texel.y)).rgb;
      vec3 s = texture2D(tDiffuse, vUv - vec2(0.0, texel.y)).rgb;
      vec3 e = texture2D(tDiffuse, vUv + vec2(texel.x, 0.0)).rgb;
      vec3 w = texture2D(tDiffuse, vUv - vec2(texel.x, 0.0)).rgb;
      vec3 blur = (n + s + e + w) * 0.25;

      vec3 col = center.rgb + (center.rgb - blur) * uClarity;

      vec2 d = vUv - 0.5;
      float r2 = dot(d, d);
      float vig = 1.0 - r2 * uVignette * 1.45;
      col *= clamp(vig, 0.68, 1.0);

      gl_FragColor = vec4(max(col, vec3(0.0)), center.a);
    }
  `
};

function attachHardwareDepthTextures(composer, width, height) {
  for (const rt of [composer.renderTarget1, composer.renderTarget2]) {
    if (rt.depthTexture) rt.depthTexture.dispose();
    const dt = new THREE.DepthTexture(width, height, THREE.UnsignedIntType);
    dt.format = THREE.DepthFormat;
    dt.minFilter = THREE.NearestFilter;
    dt.magFilter = THREE.NearestFilter;
    rt.depthTexture = dt;
  }
}

async function bootstrap() {
  const container = document.getElementById('app') || document.body;

  // 1. Photorealistic WebGL2 Renderer — AgX Cinema Tone Mapping + High-Precision Soft Shadows
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const renderer = new THREE.WebGLRenderer({
    antialias: false, // Handled cleanly at end of HDR+SSAO pipeline by SMAAPass!
    powerPreference: 'high-performance',
    stencil: false
  });
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.AgXToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
  container.appendChild(renderer.domElement);

  // 2. Scene & Extended-Horizon Camera
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    44,
    window.innerWidth / window.innerHeight,
    0.45,
    2500
  );

  // 3. Fast HalfFloat + Hardware-Depth Post-Processing Pipeline:
  //    RenderPass -> AtmosphericOpticsPass (SSAO + Volumetric God-Rays) -> HDR Bloom -> AgX Output -> SMAA -> Lens Clarity
  const rtWidth = Math.floor(window.innerWidth * pixelRatio);
  const rtHeight = Math.floor(window.innerHeight * pixelRatio);
  const baseTarget = new THREE.WebGLRenderTarget(rtWidth, rtHeight, {
    type: THREE.HalfFloatType,
    depthBuffer: true,
    stencilBuffer: false
  });

  const composer = new EffectComposer(renderer, baseTarget);
  attachHardwareDepthTextures(composer, rtWidth, rtHeight);

  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  const opticsPass = new AtmosphericOpticsPass(camera);
  composer.addPass(opticsPass);

  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.15,
    0.42,
    1.16
  );
  composer.addPass(bloomPass);

  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  const smaaPass = new SMAAPass(rtWidth, rtHeight);
  composer.addPass(smaaPass);

  const lensPass = new ShaderPass(PhotographicLensShader);
  lensPass.uniforms.uResolution.value.set(rtWidth, rtHeight);
  composer.addPass(lensPass);

  // 4. World State (Golden Hour 17:39)
  const appState = {
    hour: 17.65,
    autoTime: false,
    windStrength: 0.46,
    mistLevel: 0.25
  };

  // 5. Soundscape & Camera Controller
  const soundscape = createSoundscape();
  const camCtrl = createCameraController(camera, renderer.domElement);

  // 6. Gallery HUD
  const hud = createHUD({
    onTimeChange: (h) => {
      appState.hour = h;
    },
    onAutoTimeChange: (enabled) => {
      appState.autoTime = enabled;
    },
    onBookmark: (id) => {
      if (camCtrl.getMode() !== 'orbit') {
        camCtrl.setMode('orbit');
        hud.syncMode?.('orbit');
      }
      camCtrl.goToBookmark(id);
    },
    onModeChange: (mode) => {
      camCtrl.setMode(mode);
    },
    onWindChange: (w) => {
      appState.windStrength = w;
    },
    onMistChange: (m) => {
      appState.mistLevel = m;
    },
    onAudioToggle: () => {
      const active = soundscape.toggle();
      hud.syncAudio?.(active);
      return active;
    },
    onRingBell: () => {
      soundscape.ringAbbeyBell();
    }
  });

  hud.setLoadProgress?.(8, '构建物理大气散射、SSAO 与体积光场...');

  // 7. Build Photorealistic Core World
  const sky = createSkyAndLighting(scene, renderer);
  const terrain = createTerrain(scene);
  hud.setLoadProgress?.(22, '注入实时镜面反射湖泊与天鹅绒草甸...');
  const water = createWater(scene);
  const foliage = createFoliageSea(scene);

  // 8. Stream & Assemble Photorealistic Blender 5.2 Assets
  const worldAssets = await assembleWorldAssets(scene, renderer, (pct, key) => {
    const mapped = 25 + Math.round(pct * 0.68);
    hud.setLoadProgress?.(mapped, `加载高精度资产: ${key}...`);
  });

  hud.setLoadProgress?.(96, '校准屏幕空间环境光遮蔽、丁达尔体积光与水面反射...');
  const particles = createAtmosphereParticles(scene, worldAssets.villaChimneyWorldPos);

  sky.update(appState.hour, 0, appState.windStrength, appState.mistLevel);
  terrain.update(sky.state, 0, appState.mistLevel);
  water.update(sky.state, 0, appState.windStrength);
  foliage.update(sky.state, 0, appState.windStrength);
  worldAssets.update(sky.state, 0, 0.016, appState.windStrength);
  particles.update(sky.state, 0, 0.016, appState.windStrength);
  opticsPass.updateSun(camera, sky.state);

  hud.setLoadProgress?.(100, '欢迎步入黄金山谷');
  setTimeout(() => hud.hideLoader?.(), 60);

  window.addEventListener('resize', () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const pr = Math.min(window.devicePixelRatio || 1, 2);
    const rw = Math.floor(w * pr);
    const rh = Math.floor(h * pr);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(pr);
    renderer.setSize(w, h);
    composer.setSize(w, h);
    attachHardwareDepthTextures(composer, rw, rh);
    bloomPass.setSize(w, h);
    smaaPass.setSize(rw, rh);
    lensPass.uniforms.uResolution.value.set(rw, rh);
  });

  window.__ARCADIA__ = {
    ready: true,
    scene,
    camera,
    renderer,
    appState,
    camCtrl,
    setTime(h) {
      appState.hour = ((h % 24) + 24) % 24;
      hud.syncTime?.(appState.hour);
    },
    setCameraPose(pos, target) {
      camCtrl.setMode('orbit');
      hud.syncMode?.('orbit');
      camera.position.set(pos[0], pos[1], pos[2]);
      camCtrl.controls.target.set(target[0], target[1], target[2]);
      camCtrl.controls.update();
      camera.lookAt(camCtrl.controls.target);
    },
    goToBookmark(id, instant = false) {
      camCtrl.setMode('orbit');
      hud.syncMode?.('orbit');
      camCtrl.goToBookmark(id);
      if (instant) {
        for (let i = 0; i < 140; i++) camCtrl.update(0.05, i * 0.05);
      }
    },
    setMode(mode) {
      camCtrl.setMode(mode);
      hud.syncMode?.(mode);
    },
    setZen(hidden) {
      document.body.classList.toggle('zen-mode', !!hidden);
      const hudRoot = document.getElementById('hud-root');
      if (hudRoot) hudRoot.style.opacity = hidden ? '0' : '1';
    },
    getStats() {
      return {
        calls: renderer.info.render.calls,
        triangles: renderer.info.render.triangles,
        geometries: renderer.info.memory.geometries,
        textures: renderer.info.memory.textures,
        hour: appState.hour
      };
    }
  };

  let lastTime = performance.now();
  let elapsed = 0;
  let frameCount = 0;
  let lastShadowHour = -999;

  function animate(now) {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) * 0.001));
    lastTime = now;
    elapsed += dt;

    if (appState.autoTime) {
      appState.hour = (appState.hour + dt * 0.22) % 24;
      hud.syncTime?.(appState.hour);
    }

    const sunsetBoost = sky.state.sunsetFactor || 0;
    const nightFactor = sky.state.nightFactor || 0;
    renderer.toneMappingExposure = 1.08 + sunsetBoost * 0.06 - nightFactor * 0.10;
    bloomPass.strength = 0.14 + sunsetBoost * 0.04 + nightFactor * 0.12;

    camCtrl.update(dt, elapsed);
    sky.update(appState.hour, elapsed, appState.windStrength, appState.mistLevel);
    terrain.update(sky.state, elapsed, appState.mistLevel);
    water.update(sky.state, elapsed, appState.windStrength);
    foliage.update(sky.state, elapsed, appState.windStrength);
    worldAssets.update(sky.state, elapsed, dt, appState.windStrength);
    particles.update(sky.state, elapsed, dt, appState.windStrength);
    soundscape.update(camera.position, sky.state, appState.windStrength, dt);
    opticsPass.updateSun(camera, sky.state);

    // Smart 4096x4096 shadow refresh: instant whenever sun hour moves, plus 10Hz ambient motion refresh
    frameCount++;
    if (frameCount <= 3 || Math.abs(appState.hour - lastShadowHour) > 0.0012 || frameCount % 6 === 0) {
      renderer.shadowMap.needsUpdate = true;
      lastShadowHour = appState.hour;
    }

    // Real-time planar 3D mirror reflection pass on the lake (20Hz MSAA reflection refresh + skip micro-turf/cobbles for silky 60fps, while keeping shoreline reeds reflected!)
    if (water.renderReflection && (frameCount <= 2 || frameCount % 3 === 0)) {
      if (foliage.grassMesh) foliage.grassMesh.visible = false;
      if (foliage.wildOatsMesh) foliage.wildOatsMesh.visible = false;
      if (foliage.wildflowersMesh) foliage.wildflowersMesh.visible = false;
      if (foliage.waterLiliesMesh) foliage.waterLiliesMesh.visible = false;
      if (terrain.cobbles) terrain.cobbles.visible = false;
      water.renderReflection(renderer, scene, camera);
      if (foliage.grassMesh) foliage.grassMesh.visible = true;
      if (foliage.wildOatsMesh) foliage.wildOatsMesh.visible = true;
      if (foliage.wildflowersMesh) foliage.wildflowersMesh.visible = true;
      if (foliage.waterLiliesMesh) foliage.waterLiliesMesh.visible = true;
      if (terrain.cobbles) terrain.cobbles.visible = true;
    }

    composer.render();
  }

  requestAnimationFrame(animate);
}

bootstrap().catch((err) => {
  console.error('[Arcadia Valley Fatal Error]', err);
});
