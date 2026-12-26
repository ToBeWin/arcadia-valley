import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import {
  getHeight,
  getNormal,
  getVineyardMask,
  getLavenderMask,
  getRoadMask,
  getWaterMask,
  distToPolyline,
  distToSegment,
  MAIN_ROAD,
  ABBEY_PATH,
  PERGOLA_PATH
} from './terrainMath.js';
import {
  LANDMARKS,
  BALLOONS,
  ROMAN_BUSTS,
  HORSES,
  SHEEP
} from './layout.js';

const MODEL_MANIFEST = [
  ['castle', './models/castle.glb?v=11'],
  ['abbey', './models/abbey.glb?v=11'],
  ['aqueduct', './models/aqueduct.glb?v=11'],
  ['bridge', './models/bridge.glb?v=11'],
  ['windmill', './models/windmill.glb?v=11'],
  ['villa', './models/villa.glb?v=11'],
  ['belvedere', './models/belvedere.glb?v=11'],
  ['fountain', './models/fountain.glb?v=11'],
  ['wooden_pier', './models/wooden_pier.glb?v=11'],
  ['grapevine_row', './models/grapevine_row.glb?v=11'],
  ['pergola_bay', './models/pergola_bay.glb?v=11'],
  ['cypress_a', './models/cypress_a.glb?v=11'],
  ['cypress_b', './models/cypress_b.glb?v=11'],
  ['olive_tree', './models/olive_tree.glb?v=11'],
  ['olive_tree_b', './models/olive_tree_b.glb?v=11'],
  ['olive_tree_c', './models/olive_tree_c.glb?v=11'],
  ['pine_tree', './models/pine_tree.glb?v=11'],
  ['pine_tree_b', './models/pine_tree_b.glb?v=11'],
  ['roman_bust_a', './models/roman_bust_a.glb?v=11'],
  ['roman_bust_b', './models/roman_bust_b.glb?v=11'],
  ['hot_air_balloon', './models/hot_air_balloon.glb?v=11'],
  ['white_horse', './models/white_horse.glb?v=11'],
  ['sheep', './models/sheep.glb?v=11'],
  ['oak_barrel', './models/oak_barrel.glb?v=11'],
  ['wine_cart', './models/wine_cart.glb?v=11'],
  ['rowboat', './models/rowboat.glb?v=11'],
  ['garden_lamp', './models/garden_lamp.glb?v=11'],
  ['stone_bench', './models/stone_bench.glb?v=11']
];

// Authentic sun-weathered European woven ripstop/linen balloon palettes
const BALLOON_PALETTES = [
  { primary: 0x8f2926, secondary: 0xeae0cb, accent: 0xb98a39 }, // Aged Venetian Madder & Ecru
  { primary: 0x203a5c, secondary: 0xe8e1cf, accent: 0xbc8e3e }, // Prussian Navy & Natural Linen
  { primary: 0x264838, secondary: 0xe7ddca, accent: 0xb57a30 }, // Forest Cypress & Warm Ochre
  { primary: 0x58263b, secondary: 0xeadfce, accent: 0xc29544 }, // Antique Claret & Champagne
  { primary: 0x944827, secondary: 0xe6dfd0, accent: 0x2b506b }  // Tuscan Sienna & Slate Blue
];

function seededRand(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// Procedural high-detail dressed-stone & weathered-plank PBR maps for custom bastion & pier
function createBastionStonePBR() {
  const size = 512;
  const colData = new Uint8Array(size * size * 4);
  const nrmData = new Uint8Array(size * size * 4);
  const hBuf = new Float32Array(size * size);
  const rand = seededRand(90210);

  const rows = 14;
  const cols = 7;
  const blockTones = new Float32Array(rows * cols);
  for (let i = 0; i < blockTones.length; i++) blockTones[i] = 0.88 + rand() * 0.22;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const ry = v * rows;
    const rId = Math.floor(ry) % rows;
    const fy = ry - Math.floor(ry);
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const rx = (u * cols + (rId % 2) * 0.5);
      const cId = Math.floor(rx) % cols;
      const fx = rx - Math.floor(rx);

      const ey = Math.min(fy, 1 - fy);
      const ex = Math.min(fx, 1 - fx);
      const mortar = Math.min(Math.min(1, ey / 0.045), Math.min(1, ex / 0.03));
      const grain = (Math.sin(x * 0.37 + y * 0.23) * 0.5 + 0.5) * 0.08 + (rand() - 0.5) * 0.05;
      const tone = blockTones[rId * cols + cId];

      const idx = y * size + x;
      hBuf[idx] = mortar * (0.75 + grain);

      const baseR = (176 * tone * (0.94 + grain)) * mortar + 132 * (1 - mortar);
      const baseG = (164 * tone * (0.94 + grain)) * mortar + 123 * (1 - mortar);
      const baseB = (144 * tone * (0.94 + grain)) * mortar + 109 * (1 - mortar);

      colData[idx * 4] = Math.max(0, Math.min(255, baseR));
      colData[idx * 4 + 1] = Math.max(0, Math.min(255, baseG));
      colData[idx * 4 + 2] = Math.max(0, Math.min(255, baseB));
      colData[idx * 4 + 3] = 255;
    }
  }

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const hL = hBuf[y * size + ((x - 1 + size) % size)];
      const hR = hBuf[y * size + ((x + 1) % size)];
      const hD = hBuf[((y - 1 + size) % size) * size + x];
      const hU = hBuf[((y + 1) % size) * size + x];
      const dx = (hL - hR) * 2.2;
      const dy = (hD - hU) * 2.2;
      const len = Math.hypot(dx, dy, 1.0);
      const idx = (y * size + x) * 4;
      nrmData[idx] = Math.round(((dx / len) * 0.5 + 0.5) * 255);
      nrmData[idx + 1] = Math.round(((dy / len) * 0.5 + 0.5) * 255);
      nrmData[idx + 2] = Math.round(((1.0 / len) * 0.5 + 0.5) * 255);
      nrmData[idx + 3] = 255;
    }
  }

  const map = new THREE.DataTexture(colData, size, size, THREE.RGBAFormat);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(6, 1.6);
  map.needsUpdate = true;

  const normalMap = new THREE.DataTexture(nrmData, size, size, THREE.RGBAFormat);
  normalMap.wrapS = normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(6, 1.6);
  normalMap.needsUpdate = true;

  return { map, normalMap };
}

// Inject species-aware backlit botanical chlorophyll subsurface scattering + optional wind flutter
function enhanceBotanicalFoliageMaterial(mat, sharedSunUniforms, windAmp = 0.045, instanced = false) {
  const m = mat.clone();
  m.alphaTest = 0.36;
  m.transparent = false;
  m.alphaToCoverage = true;
  m.side = THREE.DoubleSide;
  m.shadowSide = THREE.DoubleSide;
  m.depthWrite = true;

  const mName = (m.name || '').toLowerCase();
  const isConiferOrIvy = mName.includes('pine') || mName.includes('cypress') || mName.includes('ivy');
  const isOlive = mName.includes('olive');
  // Dense dark Mediterranean needles & waxy evergreen ivy keep deep rich core shadows (never washed-out lime!);
  // thin summer grapevine leaves transmit warm golden-green dappled sunlight.
  const sssStrength = isConiferOrIvy ? 0.16 : isOlive ? 0.28 : 0.50;
  const upStrength = isConiferOrIvy ? 0.025 : isOlive ? 0.045 : 0.065;
  const sssTintVec = isConiferOrIvy
    ? new THREE.Vector3(0.96, 1.08, 0.72)
    : isOlive
      ? new THREE.Vector3(1.10, 1.16, 0.82)
      : new THREE.Vector3(1.18, 1.24, 0.68);

  const uTime = { value: 0 };
  const uWind = { value: 0.5 };

  m.onBeforeCompile = (shader) => {
    shader.uniforms.uSwayTime = uTime;
    shader.uniforms.uSwayWind = uWind;
    shader.uniforms.uSwayAmp = { value: windAmp };
    shader.uniforms.uFolSunDir = sharedSunUniforms.uSunDir;
    shader.uniforms.uFolSunCol = sharedSunUniforms.uSunColor;
    shader.uniforms.uFolDay = sharedSunUniforms.uDayVis;
    shader.uniforms.uFolSssStrength = { value: sssStrength };
    shader.uniforms.uFolUpStrength = { value: upStrength };
    shader.uniforms.uFolSssTint = { value: sssTintVec };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform float uSwayTime;
         uniform float uSwayWind;
         uniform float uSwayAmp;
         varying vec3 vFolWorldPos;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
         #ifdef USE_INSTANCING
           vec3 instOrig = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
         #else
           vec3 instOrig = vec3(modelMatrix[3][0], modelMatrix[3][1], modelMatrix[3][2]);
         #endif
         if (uSwayAmp > 0.0001) {
           float hMask = clamp(position.y * 0.16, 0.0, 1.35);
           float flutter = sin(uSwayTime * 3.1 + position.x * 3.4 + position.z * 3.1 + instOrig.x * 0.5) * 0.014 * uSwayWind;
           float gust = sin(uSwayTime * 1.35 + instOrig.x * 0.11 + instOrig.z * 0.09)
                      + 0.45 * cos(uSwayTime * 2.15 + instOrig.z * 0.17);
           transformed.x += gust * uSwayAmp * uSwayWind * hMask * hMask + flutter;
           transformed.z += gust * uSwayAmp * 0.65 * uSwayWind * hMask * hMask + flutter;
           transformed.y += flutter * 0.45;
         }`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
         #ifdef USE_INSTANCING
           vFolWorldPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
         #else
           vFolWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
         #endif`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform vec3 uFolSunDir;
         uniform vec3 uFolSunCol;
         uniform float uFolDay;
         uniform float uFolSssStrength;
         uniform float uFolUpStrength;
         uniform vec3 uFolSssTint;
         varying vec3 vFolWorldPos;`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
         // Species-calibrated backlit leaf chlorophyll subsurface transmission
         vec3 folViewDir = normalize(cameraPosition - vFolWorldPos);
         float backScatter = pow(clamp(dot(folViewDir, -uFolSunDir), 0.0, 1.0), 3.0);
         float upWrap = clamp(0.35 + 0.65 * uFolSunDir.y, 0.15, 1.0);
         vec3 sssTint = diffuseColor.rgb * uFolSssTint;
         reflectedLight.directDiffuse += sssTint * uFolSunCol * (backScatter * uFolSssStrength + uFolUpStrength * upWrap) * uFolDay;`
      );
  };
  m.customProgramCacheKey = () =>
    `fol-sss-v4-${instanced ? 'i' : 's'}-${sssStrength.toFixed(2)}-${windAmp.toFixed(3)}`;

  return { mat: m, swayUniform: { uTime, uWind } };
}

// Inject internal directional pulp translucency + optional vine wind sway onto physical grape berry materials
// (Eliminates artificial 360-deg white Fresnel outline rings in favor of true sun-wrap & cluster-AO scatter!)
function attachGrapeBerryShader(mat, sharedSunUniforms, windAmp = 0.0, instanced = false) {
  const isPurple = !!mat.userData?.isPurple;
  const uTime = { value: 0 };
  const uWind = { value: 0.5 };
  // Warm ruby-garnet pulp scatter for purple Cabernet; warm honey-chartreuse pulp scatter for golden Muscat
  const glowTint = new THREE.Color(isPurple ? 0x4d071d : 0x768f1a);

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uBerrySwayTime = uTime;
    shader.uniforms.uBerrySwayWind = uWind;
    shader.uniforms.uBerrySwayAmp = { value: windAmp };
    shader.uniforms.uBerrySunDir = sharedSunUniforms.uSunDir;
    shader.uniforms.uBerrySunCol = sharedSunUniforms.uSunColor;
    shader.uniforms.uBerryDay = sharedSunUniforms.uDayVis;
    shader.uniforms.uBerryGlowTint = { value: glowTint };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform float uBerrySwayTime;
         uniform float uBerrySwayWind;
         uniform float uBerrySwayAmp;
         varying vec3 vBerryWorldPos;
         varying vec3 vBerryWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
         #ifdef USE_INSTANCING
           vec3 bInstPos = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
         #else
           vec3 bInstPos = vec3(0.0);
         #endif
         if (uBerrySwayAmp > 0.0001) {
           float bHMask = clamp(position.y * 0.12, 0.0, 1.2);
           float bGust = sin(uBerrySwayTime * 1.35 + bInstPos.x * 0.11 + bInstPos.z * 0.09);
           transformed.x += bGust * uBerrySwayAmp * uBerrySwayWind * bHMask * bHMask;
           transformed.z += bGust * uBerrySwayAmp * 0.65 * uBerrySwayWind * bHMask * bHMask;
         }`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
         #ifdef USE_INSTANCING
           vBerryWorldPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
           vBerryWorldN = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * objectNormal);
         #else
           vBerryWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
           vBerryWorldN = normalize(mat3(modelMatrix) * objectNormal);
         #endif`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform vec3 uBerrySunDir;
         uniform vec3 uBerrySunCol;
         uniform float uBerryDay;
         uniform vec3 uBerryGlowTint;
         varying vec3 vBerryWorldPos;
         varying vec3 vBerryWorldN;`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
         // True internal directional pulp subsurface scatter ONLY when genuinely backlit/sun-wrapped (zero white rim halo!)
         vec3 bViewDir = normalize(cameraPosition - vBerryWorldPos);
         vec3 bWn = normalize(vBerryWorldN);
         float bNdotL = dot(bWn, uBerrySunDir);
         float sunWrap = smoothstep(-0.08, 0.84, bNdotL);
         float backSun = pow(clamp(dot(bViewDir, -uBerrySunDir), 0.0, 1.0), 3.4);
         float viewCore = smoothstep(0.12, 0.70, abs(dot(bViewDir, bWn)));
         float backlitGate = smoothstep(-0.32, 0.52, bNdotL) * backSun;
         float clusterAO = clamp(dot(diffuseColor.rgb, vec3(1.6, 2.0, 1.2)), 0.12, 1.0);
         float pulpGlow = (0.05 * sunWrap + 0.25 * backlitGate) * viewCore * clusterAO * uBerryDay;
         reflectedLight.directDiffuse += uBerryGlowTint * uBerrySunCol * pulpGlow;`
      );
  };
  mat.customProgramCacheKey = () =>
    `grape-berry-phys-v5-${isPurple ? 'p' : 'g'}-${instanced ? 'i' : 's'}-${windAmp.toFixed(3)}`;

  return { uTime, uWind };
}

function buildInstancedFromTemplate(
  scene,
  templateRoot,
  transforms,
  sharedSunUniforms,
  { castShadow = true, receiveShadow = true, windSway = 0.0, grapeBerryMaterials = null } = {}
) {
  if (!templateRoot || transforms.length === 0) return { meshes: [], swayUniforms: [] };
  templateRoot.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(templateRoot.matrixWorld).invert();

  const parts = [];
  templateRoot.traverse((child) => {
    if (child.isMesh && child.geometry) {
      const relMat = new THREE.Matrix4().multiplyMatrices(invRoot, child.matrixWorld);
      parts.push({
        geometry: child.geometry,
        material: child.material,
        relMat
      });
    }
  });

  const created = [];
  const dummy = new THREE.Matrix4();
  const finalMat = new THREE.Matrix4();
  const swayUniforms = [];

  for (const part of parts) {
    let mat = part.material;
    const mName = (mat?.name || '').toLowerCase();
    const isTinyBerry = mName.includes('grape_purple') || mName.includes('grape_green') || !!mat?.userData?.isGrapeBerry;
    const isFoliage =
      mName.includes('leaf') ||
      mName.includes('twig') ||
      mName.includes('foliage');

    if (isTinyBerry && mat) {
      const isPurple = mat.userData?.isPurple ?? mName.includes('purple');
      mat = mat.clone();
      mat.userData.isGrapeBerry = true;
      mat.userData.isPurple = isPurple;
      const swayU = attachGrapeBerryShader(mat, sharedSunUniforms, windSway * 0.35, true);
      if (windSway > 0) swayUniforms.push(swayU);
      if (grapeBerryMaterials) grapeBerryMaterials.push({ mat, isPurple });
    } else if (isFoliage && mat) {
      const enhanced = enhanceBotanicalFoliageMaterial(mat, sharedSunUniforms, windSway, true);
      mat = enhanced.mat;
      swayUniforms.push(enhanced.swayUniform);
    } else if (windSway > 0 && mat && mat.isMeshStandardMaterial) {
      mat = mat.clone();
      const uTime = { value: 0 };
      const uWind = { value: 0.5 };
      swayUniforms.push({ uTime, uWind });
      mat.onBeforeCompile = (shader) => {
        shader.uniforms.uSwayTime = uTime;
        shader.uniforms.uSwayWind = uWind;
        shader.uniforms.uSwayAmp = { value: windSway * 0.35 };
        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            `#include <common>
             uniform float uSwayTime;
             uniform float uSwayWind;
             uniform float uSwayAmp;`
          )
          .replace(
            '#include <begin_vertex>',
            `#include <begin_vertex>
             #ifdef USE_INSTANCING
               vec3 instPos = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
             #else
               vec3 instPos = vec3(0.0);
             #endif
             float hMask = clamp(position.y * 0.12, 0.0, 1.2);
             float gust = sin(uSwayTime * 1.35 + instPos.x * 0.11 + instPos.z * 0.09);
             transformed.x += gust * uSwayAmp * uSwayWind * hMask * hMask;
             transformed.z += gust * uSwayAmp * 0.65 * uSwayWind * hMask * hMask;`
          );
      };
      mat.customProgramCacheKey = () => `trunk-sway-${windSway.toFixed(3)}`;
    }

    const inst = new THREE.InstancedMesh(part.geometry, mat, transforms.length);
    inst.castShadow = castShadow && !isTinyBerry;
    inst.receiveShadow = receiveShadow;

    for (let i = 0; i < transforms.length; i++) {
      const t = transforms[i];
      dummy.compose(t.pos, t.quat, t.scale);
      finalMat.multiplyMatrices(dummy, part.relMat);
      inst.setMatrixAt(i, finalMat);
    }
    inst.instanceMatrix.needsUpdate = true;
    scene.add(inst);
    created.push(inst);
  }

  return { meshes: created, swayUniforms };
}

function toLandmarkLocalXZ(x, z, lm) {
  const dx = x - lm.pos[0];
  const dz = z - lm.pos[2];
  const c = Math.cos(lm.rotY || 0);
  const s = Math.sin(lm.rotY || 0);
  return [dx * c - dz * s, dx * s + dz * c];
}

function isInsideTightBuildingPad(x, z, pad = 0.0) {
  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.castle);
    if (Math.abs(lx) < 16.6 + pad && Math.abs(lz) < 11.4 + pad) return true;
    if (Math.abs(lx) < 8.7 + pad && lz >= 10.8 - pad && lz < 21.2 + pad) return true;
  }
  if (distToSegment(x, z, -4.45, -42.80, -5.05, -47.07) < 2.65 + pad) return true;
  if (Math.hypot((x + 8.0) / (10.4 + pad), (z + 43.0) / (6.8 + pad)) < 1.0) return true;

  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.abbey);
    if (Math.abs(lx) < 7.6 + pad && lz > -9.8 - pad && lz < 9.4 + pad) return true;
    if (lx > -9.25 - pad && lx < 8.65 + pad && Math.abs(lz) < 7.3 + pad) return true;
  }

  if (Math.hypot(x - LANDMARKS.windmill.pos[0], z - LANDMARKS.windmill.pos[2]) < 5.3 + pad) return true;

  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.villa);
    if (Math.abs(lx) < 7.9 + pad && lz > -4.85 - pad && lz < 6.1 + pad) return true;
  }

  if (Math.hypot((x - 21.6) / (8.55 + pad), (z - 5.85) / (6.55 + pad)) < 1.0) return true;

  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.bridge);
    if (Math.abs(lx) < 6.6 + pad && Math.abs(lz) < 2.6 + pad) return true;
  }

  if (Math.hypot(x - LANDMARKS.pier.pos[0], z - (LANDMARKS.pier.pos[2] + 2.05)) < 1.75 + pad) return true;
  if (distToPolyline(x, z, PERGOLA_PATH) < 2.35 + pad) return true;
  return false;
}

// World-space metric triplanar box UV projection for crisp ashlar stone blocks on all procedural masonry
function boxProjectGeometryUVs(inputGeo, uvScale = 0.38, sx = 1, sy = 1, sz = 1) {
  const geo = inputGeo.index ? inputGeo.toNonIndexed() : inputGeo;
  const pos = geo.attributes.position;
  const uvs = new Float32Array(pos.count * 2);
  const ax = new THREE.Vector3(), bx = new THREE.Vector3(), cx = new THREE.Vector3();
  const e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), fn = new THREE.Vector3();
  for (let i = 0; i < pos.count; i += 3) {
    ax.set(pos.getX(i) * sx, pos.getY(i) * sy, pos.getZ(i) * sz);
    bx.set(pos.getX(i + 1) * sx, pos.getY(i + 1) * sy, pos.getZ(i + 1) * sz);
    cx.set(pos.getX(i + 2) * sx, pos.getY(i + 2) * sy, pos.getZ(i + 2) * sz);
    fn.crossVectors(e1.subVectors(bx, ax), e2.subVectors(cx, ax));
    const nx = Math.abs(fn.x), ny = Math.abs(fn.y), nz = Math.abs(fn.z);
    const verts = [ax, bx, cx];
    for (let k = 0; k < 3; k++) {
      const v = verts[k];
      const o = (i + k) * 2;
      if (ny >= nx && ny >= nz) { uvs[o] = v.x * uvScale; uvs[o + 1] = v.z * uvScale; }
      else if (nx >= nz) { uvs[o] = v.z * uvScale; uvs[o + 1] = v.y * uvScale; }
      else { uvs[o] = v.x * uvScale; uvs[o + 1] = v.y * uvScale; }
    }
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  return geo;
}

function getSmoothedCourtyardHeight(wx, wz) {
  const hC = getHeight(wx, wz);
  const e = 0.75;
  const hAvg =
    0.44 * hC +
    0.14 * (getHeight(wx - e, wz) + getHeight(wx + e, wz) + getHeight(wx, wz - e) + getHeight(wx, wz + e));
  return Math.max(hC + 0.042, hAvg + 0.055);
}

// Build a subdivided terrain-conforming dressed-flagstone courtyard + 0.42m buried stone edge curb skirt
function addTerrainConformingCourtyard(parentGroup, centerX, centerZ, rotY, halfW, zMin, zMax, mat, curbMat) {
  const segX = 10;
  const segZ = 10;
  const cosY = Math.cos(rotY);
  const sinY = Math.sin(rotY);
  const toWorld = (lx, lz) => [
    centerX + lx * cosY + lz * sinY,
    centerZ - lx * sinY + lz * cosY
  ];

  // 1. 10x10 subdivided dressed-flagstone deck with metric planar UVs (0.42 repeats/m)
  const deckPos = [];
  const deckUvs = [];
  const deckIdx = [];
  const gridWorld = [];

  for (let iz = 0; iz <= segZ; iz++) {
    const tz = iz / segZ;
    const lz = zMin + (zMax - zMin) * tz;
    const row = [];
    for (let ix = 0; ix <= segX; ix++) {
      const tx = ix / segX;
      const lx = -halfW + 2.0 * halfW * tx;
      const [wx, wz] = toWorld(lx, lz);
      const wy = getSmoothedCourtyardHeight(wx, wz);
      deckPos.push(wx, wy, wz);
      deckUvs.push(lx * 0.42, lz * 0.42);
      row.push({ lx, lz, wx, wy, wz, rawH: getHeight(wx, wz) });
    }
    gridWorld.push(row);
  }

  const cols = segX + 1;
  for (let iz = 0; iz < segZ; iz++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iz * cols + ix;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      deckIdx.push(a, c, b, b, c, d);
    }
  }

  const deckGeo = new THREE.BufferGeometry();
  deckGeo.setAttribute('position', new THREE.Float32BufferAttribute(deckPos, 3));
  deckGeo.setAttribute('uv', new THREE.Float32BufferAttribute(deckUvs, 2));
  deckGeo.setIndex(deckIdx);
  deckGeo.computeVertexNormals();

  const deckMesh = new THREE.Mesh(deckGeo, mat);
  deckMesh.receiveShadow = true;
  deckMesh.castShadow = false;
  parentGroup.add(deckMesh);

  // 2. Chiseled stone perimeter border curb + 0.42m buried stone skirt
  const perim = [];
  for (let ix = 0; ix <= segX; ix++) perim.push({ ...gridWorld[segZ][ix], ox: 0, oz: 1 });
  for (let iz = segZ; iz >= 0; iz--) perim.push({ ...gridWorld[iz][segX], ox: 1, oz: 0 });
  for (let ix = segX; ix >= 0; ix--) perim.push({ ...gridWorld[0][ix], ox: 0, oz: -1 });
  for (let iz = 0; iz <= segZ; iz++) perim.push({ ...gridWorld[iz][0], ox: -1, oz: 0 });

  const curbW = 0.22;
  const curbPos = [];
  const curbUvs = [];
  const curbIdx = [];
  let arc = 0;

  for (let i = 0; i < perim.length; i++) {
    const p = perim[i];
    if (i > 0) {
      arc += Math.hypot(p.wx - perim[i - 1].wx, p.wz - perim[i - 1].wz);
    }
    const [owx, owz] = toWorld(p.lx + p.ox * curbW, p.lz + p.oz * curbW);
    const [bwx, bwz] = toWorld(p.lx + p.ox * (curbW + 0.08), p.lz + p.oz * (curbW + 0.08));
    const botY = Math.min(p.rawH, getHeight(bwx, bwz)) - 0.42;

    curbPos.push(p.wx, p.wy - 0.005, p.wz);
    curbUvs.push(arc * 0.42, 0.0);

    curbPos.push(p.wx, p.wy + 0.032, p.wz);
    curbUvs.push(arc * 0.42, 0.06);

    curbPos.push(owx, p.wy + 0.028, owz);
    curbUvs.push(arc * 0.42, 0.16);

    curbPos.push(bwx, botY, bwz);
    curbUvs.push(arc * 0.42, 0.48);
  }

  for (let i = 0; i < perim.length - 1; i++) {
    if (Math.hypot(perim[i + 1].wx - perim[i].wx, perim[i + 1].wz - perim[i].wz) < 1e-4) continue;
    const r0 = i * 4;
    const r1 = (i + 1) * 4;
    for (let j = 0; j < 3; j++) {
      const a = r0 + j;
      const b = r1 + j;
      const c = r0 + j + 1;
      const d = r1 + j + 1;
      curbIdx.push(a, c, b, b, c, d);
    }
  }

  const curbGeo = new THREE.BufferGeometry();
  curbGeo.setAttribute('position', new THREE.Float32BufferAttribute(curbPos, 3));
  curbGeo.setAttribute('uv', new THREE.Float32BufferAttribute(curbUvs, 2));
  curbGeo.setIndex(curbIdx);
  curbGeo.computeVertexNormals();

  const curbMesh = new THREE.Mesh(curbGeo, curbMat);
  curbMesh.receiveShadow = true;
  curbMesh.castShadow = true;
  parentGroup.add(curbMesh);
}

// Build a terrain-conforming circular/20-gon dressed-flagstone plinth apron + 0.42m buried stone curb skirt
function addTerrainConformingCircularApron(parentGroup, centerX, centerZ, radius, mat, curbMat) {
  const radialSegs = 20;
  const ringSegs = 5;
  const pos = [];
  const uvs = [];
  const idx = [];
  const outerRing = [];

  for (let ir = 0; ir <= ringSegs; ir++) {
    const rFrac = 0.08 + 0.92 * (ir / ringSegs);
    const rad = radius * rFrac;
    for (let ia = 0; ia <= radialSegs; ia++) {
      const ang = (ia / radialSegs) * Math.PI * 2;
      const lx = Math.cos(ang) * rad;
      const lz = Math.sin(ang) * rad;
      const wx = centerX + lx;
      const wz = centerZ + lz;
      const wy = getSmoothedCourtyardHeight(wx, wz);
      pos.push(wx, wy, wz);
      uvs.push(lx * 0.42, lz * 0.42);
      if (ir === ringSegs) {
        outerRing.push({ ang, wx, wy, wz, rawH: getHeight(wx, wz) });
      }
    }
  }

  const stride = radialSegs + 1;
  for (let ir = 0; ir < ringSegs; ir++) {
    for (let ia = 0; ia < radialSegs; ia++) {
      const a = ir * stride + ia;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, b, c, b, d, c);
    }
  }

  const apronGeo = new THREE.BufferGeometry();
  apronGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  apronGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  apronGeo.setIndex(idx);
  apronGeo.computeVertexNormals();

  const apronMesh = new THREE.Mesh(apronGeo, mat);
  apronMesh.receiveShadow = true;
  apronMesh.castShadow = false;
  parentGroup.add(apronMesh);

  const curbW = 0.20;
  const cPos = [];
  const cUvs = [];
  const cIdx = [];
  for (let ia = 0; ia <= radialSegs; ia++) {
    const p = outerRing[ia];
    const ca = Math.cos(p.ang);
    const sa = Math.sin(p.ang);
    const owx = centerX + ca * (radius + curbW);
    const owz = centerZ + sa * (radius + curbW);
    const bwx = centerX + ca * (radius + curbW + 0.08);
    const bwz = centerZ + sa * (radius + curbW + 0.08);
    const botY = Math.min(p.rawH, getHeight(bwx, bwz)) - 0.42;
    const uArc = (ia / radialSegs) * (2.0 * Math.PI * radius * 0.42);

    cPos.push(p.wx, p.wy - 0.005, p.wz);
    cUvs.push(uArc, 0.0);
    cPos.push(p.wx, p.wy + 0.030, p.wz);
    cUvs.push(uArc, 0.06);
    cPos.push(owx, p.wy + 0.026, owz);
    cUvs.push(uArc, 0.16);
    cPos.push(bwx, botY, bwz);
    cUvs.push(uArc, 0.48);
  }
  for (let ia = 0; ia < radialSegs; ia++) {
    const r0 = ia * 4;
    const r1 = (ia + 1) * 4;
    for (let j = 0; j < 3; j++) {
      const a = r0 + j;
      const b = r1 + j;
      const c = r0 + j + 1;
      const d = r1 + j + 1;
      cIdx.push(a, b, c, b, d, c);
    }
  }
  const cGeo = new THREE.BufferGeometry();
  cGeo.setAttribute('position', new THREE.Float32BufferAttribute(cPos, 3));
  cGeo.setAttribute('uv', new THREE.Float32BufferAttribute(cUvs, 2));
  cGeo.setIndex(cIdx);
  cGeo.computeVertexNormals();

  const cMesh = new THREE.Mesh(cGeo, curbMat);
  cMesh.receiveShadow = true;
  cMesh.castShadow = true;
  parentGroup.add(cMesh);
}

function createWoodenPierAndStoneBastion(scene, templates = {}) {
  const group = new THREE.Group();
  const { map: stoneMap, normalMap: stoneNrm } = createBastionStonePBR();

  // Metric (1:1 repeat) dressed-ashlar stone PBR maps paired with boxProjectGeometryUVs (0.38 tiles/m)
  const metricStoneMap = stoneMap.clone();
  metricStoneMap.repeat.set(1, 1);
  metricStoneMap.needsUpdate = true;
  const metricStoneNrm = stoneNrm.clone();
  metricStoneNrm.repeat.set(1, 1);
  metricStoneNrm.needsUpdate = true;

  const bastionMat = new THREE.MeshStandardMaterial({
    map: metricStoneMap,
    normalMap: metricStoneNrm,
    normalScale: new THREE.Vector2(0.9, 0.9),
    roughness: 0.86
  });
  const trimMat = new THREE.MeshStandardMaterial({
    color: 0xbcb09b,
    normalMap: metricStoneNrm,
    normalScale: new THREE.Vector2(0.42, 0.42),
    roughness: 0.76
  });

  // 1. Lakeside Weathered Timber Pier at LANDMARKS.pier (`wooden_pier.glb` includes dressed-stone abutment & mossy boulders!)
  if (templates.wooden_pier) {
    const pierObj = templates.wooden_pier.clone(true);
    pierObj.position.set(...LANDMARKS.pier.pos);
    pierObj.rotation.y = LANDMARKS.pier.rotY;
    group.add(pierObj);
  } else {
    const woodMat = new THREE.MeshStandardMaterial({
      color: 0x5c4028,
      roughness: 0.86,
      normalMap: metricStoneNrm,
      normalScale: new THREE.Vector2(0.35, 0.35)
    });
    const postMat = new THREE.MeshStandardMaterial({
      color: 0x3e2a1a,
      roughness: 0.90
    });
    const pierGroup = new THREE.Group();
    pierGroup.position.set(...LANDMARKS.pier.pos);
    pierGroup.rotation.y = LANDMARKS.pier.rotY;

    const plankGeo = new THREE.BoxGeometry(2.4, 0.08, 0.25);
    for (let i = 0; i < 25; i++) {
      const plank = new THREE.Mesh(plankGeo, woodMat);
      plank.position.set((i % 2 - 0.5) * 0.03, 0.22, 1.5 - i * 0.29);
      plank.castShadow = true;
      plank.receiveShadow = true;
      pierGroup.add(plank);
    }
    const stringerGeo = new THREE.BoxGeometry(0.14, 0.16, 7.4);
    for (const sx of [-1.02, 1.02]) {
      const beam = new THREE.Mesh(stringerGeo, postMat);
      beam.position.set(sx, 0.10, -2.0);
      pierGroup.add(beam);
    }
    const postGeo = new THREE.CylinderGeometry(0.11, 0.12, 2.3, 12);
    for (let i = 0; i < 5; i++) {
      const z = 1.2 - i * 1.65;
      for (const sx of [-1.08, 1.08]) {
        const p = new THREE.Mesh(postGeo, postMat);
        p.position.set(sx, -0.35, z);
        p.castShadow = true;
        pierGroup.add(p);
      }
    }
    const bollardGeo = new THREE.CylinderGeometry(0.11, 0.125, 0.68, 12);
    const bollardCapGeo = new THREE.SphereGeometry(0.12, 12, 8);
    for (const [bx, bz] of [[-1.08, -5.3], [1.08, -5.3], [-1.08, -1.8], [1.08, -1.8]]) {
      const bol = new THREE.Mesh(bollardGeo, postMat);
      bol.position.set(bx, 0.56, bz);
      bol.castShadow = true;
      pierGroup.add(bol);
      const bCap = new THREE.Mesh(bollardCapGeo, postMat);
      bCap.scale.set(1, 0.55, 1);
      bCap.position.set(bx, 0.90, bz);
      pierGroup.add(bCap);
    }
    const ropeMat = new THREE.MeshStandardMaterial({ color: 0x9c845d, roughness: 0.92 });
    for (let r = 0; r < 3; r++) {
      const rope = new THREE.Mesh(new THREE.TorusGeometry(0.145, 0.024, 8, 20), ropeMat);
      rope.rotation.x = Math.PI * 0.5;
      rope.position.set(-1.08, 0.32 + r * 0.045, -5.3);
      pierGroup.add(rope);
    }
    const abutmentCurb = new THREE.Mesh(
      boxProjectGeometryUVs(new THREE.BoxGeometry(2.56, 0.44, 0.82), 0.38),
      bastionMat
    );
    abutmentCurb.position.set(0, 0.03, 2.02);
    abutmentCurb.castShadow = true;
    abutmentCurb.receiveShadow = true;
    pierGroup.add(abutmentCurb);
    group.add(pierGroup);
  }

  // 2. Dressed-Limestone Bastion Retaining Wall, Paved Piazza, Classical Balustrade
  //    & Grand Stepped Stone Approach Stairway up to Castle Gatehouse!
  const pavingMat = new THREE.MeshStandardMaterial({
    map: metricStoneMap,
    normalMap: metricStoneNrm,
    normalScale: new THREE.Vector2(0.75, 0.75),
    color: 0xd8ceb8,
    roughness: 0.84
  });

  const bastionGroup = new THREE.Group();
  bastionGroup.position.set(-8.0, 14.2, -43.0);

  // Paved Travertine-Cobble Overlook Piazza floor capping the bastion drum
  const piazzaDeck = new THREE.Mesh(
    boxProjectGeometryUVs(new THREE.CylinderGeometry(9.88, 9.96, 0.22, 24), 0.42),
    pavingMat
  );
  piazzaDeck.position.y = 0.03;
  piazzaDeck.receiveShadow = true;
  bastionGroup.add(piazzaDeck);

  // Faceted 12-sided battered masonry bastion wall
  const bastionWall = new THREE.Mesh(
    boxProjectGeometryUVs(new THREE.CylinderGeometry(9.8, 11.4, 3.6, 12, 1, false), 0.38),
    bastionMat
  );
  bastionWall.position.y = -1.78;
  bastionWall.castShadow = true;
  bastionWall.receiveShadow = true;
  bastionGroup.add(bastionWall);

  // Moulded stone cornice stringcourse
  const cornice = new THREE.Mesh(
    boxProjectGeometryUVs(new THREE.CylinderGeometry(10.15, 9.95, 0.28, 12), 0.38),
    trimMat
  );
  cornice.position.y = 0.04;
  cornice.castShadow = true;
  cornice.receiveShadow = true;
  bastionGroup.add(cornice);

  // 7 Battered Stone Buttress Pilasters along the front south arc
  const buttressGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.75, 3.7, 0.85), 0.38);
  for (let i = -3; i <= 3; i++) {
    const ang = i * 0.42;
    const bx = Math.sin(ang) * 10.25;
    const bz = Math.cos(ang) * 10.25;
    const bMesh = new THREE.Mesh(buttressGeo, bastionMat);
    bMesh.position.set(bx, -1.75, bz);
    bMesh.rotation.y = ang;
    bMesh.rotation.x = -0.14;
    bMesh.castShadow = true;
    bMesh.receiveShadow = true;
    bastionGroup.add(bMesh);
  }

  // Classical Stone Balusters & Top Coping Rail around the south overlook rim
  const balusterGeo = boxProjectGeometryUVs(new THREE.CylinderGeometry(0.08, 0.11, 0.72, 8), 0.38);
  const railPostGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.36, 0.92, 0.36), 0.38);
  for (let i = -14; i <= 14; i++) {
    const ang = i * 0.095;
    const rx = Math.sin(ang) * 9.65;
    const rz = Math.cos(ang) * 9.65;
    const isPier = i % 4 === 0;
    const m = new THREE.Mesh(isPier ? railPostGeo : balusterGeo, trimMat);
    m.position.set(rx, isPier ? 0.56 : 0.48, rz);
    m.rotation.y = ang;
    m.castShadow = true;
    m.receiveShadow = true;
    bastionGroup.add(m);
  }
  const topRail = new THREE.Mesh(
    new THREE.TorusGeometry(9.65, 0.13, 8, 32, 2.75),
    trimMat
  );
  topRail.rotation.x = Math.PI * 0.5;
  topRail.rotation.z = Math.PI * 0.5 - 1.375;
  topRail.position.y = 0.88;
  topRail.castShadow = true;
  bastionGroup.add(topRail);

  group.add(bastionGroup);

  // 2b. Grand Stepped Limestone Approach Stairway & Solid Masonry Spine
  //     Centered dead-on Castle's local axis (lx = 0, yaw = +0.14) with metric ashlar UVs & bullnose treads!
  {
    const stairGroup = new THREE.Group();
    const stepMat = new THREE.MeshStandardMaterial({
      map: metricStoneMap,
      normalMap: metricStoneNrm,
      normalScale: new THREE.Vector2(0.80, 0.80),
      color: 0xd8ceb8,
      roughness: 0.83
    });
    const nosingMat = new THREE.MeshStandardMaterial({
      map: metricStoneMap,
      normalMap: metricStoneNrm,
      normalScale: new THREE.Vector2(0.65, 0.65),
      color: 0xe0d6c2,
      roughness: 0.79
    });

    const castleYaw = LANDMARKS.castle.rotY || 0.14;
    const cosY = Math.cos(castleYaw);
    const sinY = Math.sin(castleYaw);
    const stairSteps = 20;
    // Bottom on Overlook Bastion Piazza (lz_castle = +25.80) -> Top flush against Castle Forecourt cornice (lz_castle = +21.38)
    const x0 = LANDMARKS.castle.pos[0] + 25.80 * sinY;
    const z0 = LANDMARKS.castle.pos[2] + 25.80 * cosY;
    const y0 = 14.36;
    const x1 = LANDMARKS.castle.pos[0] + 21.38 * sinY;
    const z1 = LANDMARKS.castle.pos[2] + 21.38 * cosY;
    const y1 = 21.70;
    const stairYaw = castleYaw;
    const stepW = 3.92;
    const stepGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(stepW, 0.44, 0.52), 0.38);
    const bullnoseGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(stepW + 0.06, 0.056, 0.56), 0.38);

    for (let s = 0; s <= stairSteps; s++) {
      const t = s / stairSteps;
      const sx = THREE.MathUtils.lerp(x0, x1, t);
      const sz = THREE.MathUtils.lerp(z0, z1, t);
      // Gentle convex arch camber lifts upper-middle steps cleanly proud (>0.30m) of underlying cliff rock!
      const sy = THREE.MathUtils.lerp(y0, y1, t) + Math.sin(t * Math.PI) * 0.28;
      const stepMesh = new THREE.Mesh(stepGeo, stepMat);
      stepMesh.position.set(sx, sy - 0.19, sz);
      stepMesh.rotation.y = stairYaw;
      stepMesh.castShadow = true;
      stepMesh.receiveShadow = true;
      stairGroup.add(stepMesh);

      // Overhanging bullnose tread slab casting a crisp architectural shadow line over each ashlar riser
      const nosingMesh = new THREE.Mesh(bullnoseGeo, nosingMat);
      nosingMesh.position.set(sx + sinY * 0.020, sy + 0.032, sz + cosY * 0.020);
      nosingMesh.rotation.y = stairYaw;
      nosingMesh.castShadow = true;
      nosingMesh.receiveShadow = true;
      stairGroup.add(nosingMesh);
    }

    // Solid dressed-limestone under-carriage spine grounding the steps into the cliff & battered forecourt wall
    const fullHoriz = Math.hypot(x1 - x0, z1 - z0);
    const fullLen3D = Math.hypot(fullHoriz, y1 - y0);
    const fullPitch = Math.atan2(y1 - y0, fullHoriz);
    const spine = new THREE.Mesh(
      boxProjectGeometryUVs(new THREE.BoxGeometry(stepW + 0.36, 1.55, fullLen3D + 0.25), 0.38),
      bastionMat
    );
    spine.position.set((x0 + x1) * 0.5, (y0 + y1) * 0.5 - 0.72, (z0 + z1) * 0.5);
    spine.rotation.order = 'YXZ';
    spine.rotation.y = stairYaw;
    spine.rotation.x = fullPitch;
    spine.castShadow = true;
    spine.receiveShadow = true;
    stairGroup.add(spine);

    // Symmetrical left & right sloped stone cheek-wall parapets + bottom & top landing newel piers
    const railT1 = 0.96;
    const rx1 = THREE.MathUtils.lerp(x0, x1, railT1);
    const ry1 = THREE.MathUtils.lerp(y0, y1, railT1);
    const rz1 = THREE.MathUtils.lerp(z0, z1, railT1);
    const rHoriz = Math.hypot(rx1 - x0, rz1 - z0);
    const stairLen3D = Math.hypot(rHoriz, ry1 - y0);
    const pitch = Math.atan2(ry1 - y0, rHoriz);
    const cxMid = (x0 + rx1) * 0.5;
    const cyMid = (y0 + ry1) * 0.5 + 0.16;
    const czMid = (z0 + rz1) * 0.5;

    const cheekGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.42, 1.12, stairLen3D + 0.10), 0.38);
    const cheekCapGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.52, 0.14, stairLen3D + 0.14), 0.38);
    const botNewelGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.62, 1.14, 0.62), 0.38);
    const topNewelGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.60, 1.06, 0.60), 0.38);
    const pierCapSlabGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.70, 0.09, 0.70), 0.38);
    const orbGeo = new THREE.SphereGeometry(0.185, 14, 10);

    for (const side of [-1, 1]) {
      const lat = side * (stepW * 0.5 + 0.23);
      const cheek = new THREE.Mesh(cheekGeo, bastionMat);
      cheek.position.set(cxMid + cosY * lat, cyMid - 0.16, czMid - sinY * lat);
      cheek.rotation.order = 'YXZ';
      cheek.rotation.y = stairYaw;
      cheek.rotation.x = pitch;
      cheek.castShadow = true;
      cheek.receiveShadow = true;
      stairGroup.add(cheek);

      const cap = new THREE.Mesh(cheekCapGeo, trimMat);
      cap.position.set(cxMid + cosY * lat, cyMid + 0.43, czMid - sinY * lat);
      cap.rotation.order = 'YXZ';
      cap.rotation.y = stairYaw;
      cap.rotation.x = pitch;
      cap.castShadow = true;
      cap.receiveShadow = true;
      stairGroup.add(cap);

      // Bottom landing newel pier + cornice cap + stone orb finial
      const bxN = x0 + cosY * lat;
      const bzN = z0 - sinY * lat;
      const newel = new THREE.Mesh(botNewelGeo, bastionMat);
      newel.position.set(bxN, y0 + 0.48, bzN);
      newel.rotation.y = stairYaw;
      newel.castShadow = true;
      newel.receiveShadow = true;
      stairGroup.add(newel);

      const botCap = new THREE.Mesh(pierCapSlabGeo, trimMat);
      botCap.position.set(bxN, y0 + 1.06, bzN);
      botCap.rotation.y = stairYaw;
      botCap.castShadow = true;
      botCap.receiveShadow = true;
      stairGroup.add(botCap);

      const orb = new THREE.Mesh(orbGeo, trimMat);
      orb.position.set(bxN, y0 + 1.24, bzN);
      orb.castShadow = true;
      stairGroup.add(orb);

      // Top forecourt landing newel pier + cornice cap + stone orb finial at (x1, y1, z1)
      const txN = x1 + cosY * lat;
      const tzN = z1 - sinY * lat;
      const topNewel = new THREE.Mesh(topNewelGeo, bastionMat);
      topNewel.position.set(txN, y1 + 0.42, tzN);
      topNewel.rotation.y = stairYaw;
      topNewel.castShadow = true;
      topNewel.receiveShadow = true;
      stairGroup.add(topNewel);

      const topCap = new THREE.Mesh(pierCapSlabGeo, trimMat);
      topCap.position.set(txN, y1 + 0.97, tzN);
      topCap.rotation.y = stairYaw;
      topCap.castShadow = true;
      topCap.receiveShadow = true;
      stairGroup.add(topCap);

      const topOrb = new THREE.Mesh(orbGeo, trimMat);
      topOrb.position.set(txN, y1 + 1.15, tzN);
      topOrb.castShadow = true;
      stairGroup.add(topOrb);
    }
    group.add(stairGroup);
  }

  // 3. Terrain-Conforming Dressed-Flagstone Garden Promenade under Grapevine Pergola (PERGOLA_PATH)
  {
    const pCurve = new THREE.CatmullRomCurve3(
      [[-8.8, 46.6], ...PERGOLA_PATH, [-36.4, 33.1]].map(([x, z]) => new THREE.Vector3(x, 0, z))
    );
    const segs = 46;
    const halfW = 1.92;
    const curbW = 0.24;
    const pos = [];
    const uvs = [];
    const idx = [];
    let arc = 0;
    let prevPt = null;

    // 6-point cross-section: left buried skirt -> left curb -> left walk -> right walk -> right curb -> right buried skirt
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const pt = pCurve.getPoint(t);
      const tan = pCurve.getTangent(t);
      const inv = 1.0 / Math.max(1e-5, Math.hypot(tan.x, tan.z));
      const rx = -tan.z * inv;
      const rz = tan.x * inv;
      if (prevPt) arc += Math.hypot(pt.x - prevPt.x, pt.z - prevPt.z);
      prevPt = pt;

      // Level the walkway cross-slope gently around centerline height so tilted hillsides don't slant the promenade!
      const hC = getHeight(pt.x, pt.z);
      const hL = getHeight(pt.x - rx * halfW, pt.z - rz * halfW);
      const hR = getHeight(pt.x + rx * halfW, pt.z + rz * halfW);
      const deckY = Math.max(hC, 0.5 * (hL + hR)) + 0.045;

      const profile = [
        { off: -(halfW + curbW + 0.14), y: hL - 0.36, u: -0.25 },
        { off: -(halfW + curbW), y: deckY + 0.075, u: 0.0 },
        { off: -halfW, y: deckY + 0.015, u: 0.12 },
        { off: halfW, y: deckY + 0.015, u: 1.88 },
        { off: halfW + curbW, y: deckY + 0.075, u: 2.0 },
        { off: halfW + curbW + 0.14, y: hR - 0.36, u: 2.25 }
      ];
      for (const p of profile) {
        pos.push(pt.x + rx * p.off, p.y, pt.z + rz * p.off);
        uvs.push(p.u, arc * 0.42);
      }
    }
    for (let i = 0; i < segs; i++) {
      const r0 = i * 6;
      const r1 = (i + 1) * 6;
      for (let j = 0; j < 5; j++) {
        const a = r0 + j;
        const b = r1 + j;
        const c = r0 + j + 1;
        const d = r1 + j + 1;
        idx.push(a, b, c, b, d, c);
      }
    }
    const promGeo = new THREE.BufferGeometry();
    promGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    promGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    promGeo.setIndex(idx);
    promGeo.computeVertexNormals();

    const promMat = new THREE.MeshStandardMaterial({
      map: metricStoneMap,
      normalMap: metricStoneNrm,
      normalScale: new THREE.Vector2(0.85, 0.85),
      color: 0xd9cfb9,
      roughness: 0.83
    });
    const promMesh = new THREE.Mesh(promGeo, promMat);
    promMesh.receiveShadow = true;
    promMesh.castShadow = true;
    group.add(promMesh);
  }

  // 4. Classical Lake Como Travertine Parterre Plaza (Y_world = 2.76m), Turned-Stone Waterfront Balustrade
  //    & Descending Lakefront Water-Landing Stairway linking Belvedere (24.5, 5.5) & Fountain (18.5, 6.2)!
  {
    const parterreGroup = new THREE.Group();
    parterreGroup.position.set(21.6, 2.52, 5.85);

    // Raised 0.34m travertine deck centered at local y = 0.16 -> top Y_world = 2.43 + 0.16 + 0.17 = 2.76m
    // (100% buries the 2.66m bare green terrain dome around the Fountain with crisp metric planar travertine UVs!)
    const seawallDeck = new THREE.Mesh(
      boxProjectGeometryUVs(new THREE.CylinderGeometry(7.28, 7.42, 0.34, 48), 0.42, 1.18, 1.0, 0.90),
      pavingMat
    );
    seawallDeck.scale.set(1.18, 1.0, 0.90);
    seawallDeck.position.y = 0.16;
    seawallDeck.receiveShadow = true;
    parterreGroup.add(seawallDeck);

    const seawallSkirt = new THREE.Mesh(
      boxProjectGeometryUVs(new THREE.CylinderGeometry(7.34, 9.25, 2.95, 48), 0.38, 1.18, 1.0, 0.90),
      bastionMat
    );
    seawallSkirt.scale.set(1.18, 1.0, 0.90);
    seawallSkirt.position.y = -1.30;
    seawallSkirt.receiveShadow = true;
    seawallSkirt.castShadow = true;
    parterreGroup.add(seawallSkirt);

    const rimCurb = new THREE.Mesh(
      new THREE.TorusGeometry(7.26, 0.12, 10, 48),
      trimMat
    );
    rimCurb.rotation.x = Math.PI * 0.5;
    rimCurb.scale.set(1.18, 0.90, 1.0);
    rimCurb.position.y = 0.31;
    rimCurb.receiveShadow = true;
    parterreGroup.add(rimCurb);

    // Turned Renaissance Vase-Profile Stone Baluster (height = 0.52m between plinth curb & coping rail)
    const vaseProfile = [
      new THREE.Vector2(0.000, 0.00),
      new THREE.Vector2(0.095, 0.00),
      new THREE.Vector2(0.095, 0.045),
      new THREE.Vector2(0.056, 0.085),
      new THREE.Vector2(0.098, 0.175),
      new THREE.Vector2(0.088, 0.255),
      new THREE.Vector2(0.046, 0.325),
      new THREE.Vector2(0.066, 0.385),
      new THREE.Vector2(0.048, 0.445),
      new THREE.Vector2(0.088, 0.480),
      new THREE.Vector2(0.088, 0.520),
      new THREE.Vector2(0.000, 0.520)
    ];
    const lakeBalusterGeo = new THREE.LatheGeometry(vaseProfile, 12);
    const pierPostGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.36, 0.78, 0.36), 0.38);
    const pierCapGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.44, 0.085, 0.44), 0.38);
    const finialNeckGeo = new THREE.CylinderGeometry(0.065, 0.095, 0.08, 12);
    const finialOrbGeo = new THREE.SphereGeometry(0.135, 14, 10);

    const RxBal = 7.03 * 1.18; // 8.295m
    const RzBal = 7.03 * 0.90; // 6.327m
    const deckTopLocal = 0.33; // Y_world = 2.48m

    // Helper building a curved moulded plinth & coping rail + turned balusters + square stone piers every 5 balusters
    const buildCurvedRailStrip = (theta0, theta1, segs, profilePts) => {
      const rPos = [];
      const rUvs = [];
      const rIdx = [];
      const pCount = profilePts.length;
      let arcLen = 0;
      let prevX = 0, prevZ = 0;

      for (let i = 0; i <= segs; i++) {
        const th = theta0 + (theta1 - theta0) * (i / segs);
        const cx = Math.cos(th) * RxBal;
        const cz = Math.sin(th) * RzBal;
        if (i > 0) arcLen += Math.hypot(cx - prevX, cz - prevZ);
        prevX = cx;
        prevZ = cz;

        // Outward unit normal to ellipse (cx / Rx^2, cz / Rz^2)
        const gx = cx / (RxBal * RxBal);
        const gz = cz / (RzBal * RzBal);
        const invG = 1.0 / Math.max(1e-5, Math.hypot(gx, gz));
        const nx = gx * invG;
        const nz = gz * invG;

        for (let p = 0; p < pCount; p++) {
          const [offR, offY, vOff] = profilePts[p];
          rPos.push(cx + nx * offR, deckTopLocal + offY, cz + nz * offR);
          rUvs.push(arcLen * 0.38, vOff * 0.38);
        }
      }

      for (let i = 0; i < segs; i++) {
        const a0 = i * pCount;
        const b0 = (i + 1) * pCount;
        for (let p = 0; p < pCount - 1; p++) {
          const pNext = p + 1;
          rIdx.push(a0 + p, b0 + p, a0 + pNext);
          rIdx.push(b0 + p, b0 + pNext, a0 + pNext);
        }
      }

      const rGeo = new THREE.BufferGeometry();
      rGeo.setAttribute('position', new THREE.Float32BufferAttribute(rPos, 3));
      rGeo.setAttribute('uv', new THREE.Float32BufferAttribute(rUvs, 2));
      rGeo.setIndex(rIdx);
      rGeo.computeVertexNormals();
      const mesh = new THREE.Mesh(rGeo, trimMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      parterreGroup.add(mesh);
    };

    const plinthProfile = [
      [-0.14, 0.00, 0.00],
      [-0.14, 0.12, 0.12],
      [-0.11, 0.135, 0.16],
      [ 0.11, 0.135, 0.38],
      [ 0.14, 0.12, 0.42],
      [ 0.14, 0.00, 0.54],
      [-0.14, 0.00, 0.82]
    ];
    const copingProfile = [
      [-0.13, 0.645, 0.00],
      [-0.165, 0.680, 0.05],
      [-0.165, 0.745, 0.12],
      [-0.11, 0.770, 0.18],
      [ 0.11, 0.770, 0.40],
      [ 0.165, 0.745, 0.46],
      [ 0.165, 0.680, 0.53],
      [ 0.13, 0.645, 0.58],
      [-0.13, 0.645, 0.84]
    ];

    const addBalustradeArc = (theta0, theta1, nBays) => {
      const totalSlots = nBays * 6; // Pier post at slot 0, 6, 12.. with 5 turned balusters per bay!
      buildCurvedRailStrip(theta0, theta1, totalSlots, plinthProfile);
      buildCurvedRailStrip(theta0, theta1, totalSlots, copingProfile);

      for (let slot = 0; slot <= totalSlots; slot++) {
        const th = theta0 + (theta1 - theta0) * (slot / totalSlots);
        const cx = Math.cos(th) * RxBal;
        const cz = Math.sin(th) * RzBal;
        const gx = cx / (RxBal * RxBal);
        const gz = cz / (RzBal * RzBal);
        const yaw = Math.atan2(gx, gz);

        if (slot % 6 === 0) {
          const pier = new THREE.Mesh(pierPostGeo, bastionMat);
          pier.position.set(cx, deckTopLocal + 0.39, cz);
          pier.rotation.y = yaw;
          pier.castShadow = true;
          pier.receiveShadow = true;
          parterreGroup.add(pier);

          const cap = new THREE.Mesh(pierCapGeo, trimMat);
          cap.position.set(cx, deckTopLocal + 0.80, cz);
          cap.rotation.y = yaw;
          cap.castShadow = true;
          cap.receiveShadow = true;
          parterreGroup.add(cap);

          // Crown the 4 portal terminal piers flanking the lakefront stairs & shoreward entrance with classical stone orbs
          if (slot === 0 || slot === totalSlots) {
            const neck = new THREE.Mesh(finialNeckGeo, trimMat);
            neck.position.set(cx, deckTopLocal + 0.87, cz);
            neck.castShadow = true;
            parterreGroup.add(neck);

            const orb = new THREE.Mesh(finialOrbGeo, trimMat);
            orb.position.set(cx, deckTopLocal + 1.02, cz);
            orb.castShadow = true;
            parterreGroup.add(orb);
          }
        } else {
          const bal = new THREE.Mesh(lakeBalusterGeo, trimMat);
          bal.position.set(cx, deckTopLocal + 0.13, cz);
          bal.castShadow = true;
          bal.receiveShadow = true;
          parterreGroup.add(bal);
        }
      }
    };

    // Arc 1: South-West Lakefront Balustrade (leaves +X/+Z shoreward promenade opening at theta = 0.10..0.76)
    addBalustradeArc(0.76, Math.PI - 0.19, 6);
    // Arc 2: North-West & North Lakefront Balustrade (leaves -X lakefront water-stair portal at theta = PI +/- 0.19)
    addBalustradeArc(Math.PI + 0.19, Math.PI * 2 + 0.10, 8);

    // 4a. 4 Descending Dressed-Stone Water-Landing Steps on the -X Lakefront (stepping right into Mirror Lake!)
    const waterStepW = 2.28;
    const wStepBlockGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.62, 0.56, waterStepW), 0.38);
    const wStepNoseGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.67, 0.058, waterStepW + 0.06), 0.38);
    for (let s = 0; s < 4; s++) {
      const lx = -8.38 - s * 0.50;
      const topLocalY = deckTopLocal - (s + 1) * 0.52; // Y_world: 1.96 -> 1.44 -> 0.92 -> 0.40m (base reaches -0.18m underwater!)
      const blockH = 0.62 + (3 - s) * 0.15;
      const blockMesh = new THREE.Mesh(
        s === 3 ? boxProjectGeometryUVs(new THREE.BoxGeometry(0.66, 0.96, waterStepW), 0.38) : wStepBlockGeo,
        bastionMat
      );
      blockMesh.position.set(lx, topLocalY - (s === 3 ? 0.50 : 0.30), 0.0);
      blockMesh.castShadow = true;
      blockMesh.receiveShadow = true;
      parterreGroup.add(blockMesh);

      const noseMesh = new THREE.Mesh(wStepNoseGeo, trimMat);
      noseMesh.position.set(lx - 0.024, topLocalY - 0.025, 0.0);
      noseMesh.castShadow = true;
      noseMesh.receiveShadow = true;
      parterreGroup.add(noseMesh);
    }
    // Flanking stepped horizontal-course ashlar cheek parapets framing the 4 water-landing steps
    for (let s = 0; s < 4; s++) {
      const lx = -8.38 - s * 0.50;
      const cheekTopY = deckTopLocal + 0.24 - s * 0.44;
      const cheekBotY = -2.36;
      const cheekH = cheekTopY - cheekBotY;
      const cBlockGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.54, cheekH, 0.32), 0.38);
      const cCapGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(0.60, 0.085, 0.38), 0.38);
      for (const side of [-1, 1]) {
        const cz = side * (waterStepW * 0.5 + 0.16);
        const wCheek = new THREE.Mesh(cBlockGeo, bastionMat);
        wCheek.position.set(lx, (cheekTopY + cheekBotY) * 0.5, cz);
        wCheek.castShadow = true;
        wCheek.receiveShadow = true;
        parterreGroup.add(wCheek);

        const wCap = new THREE.Mesh(cCapGeo, trimMat);
        wCap.position.set(lx, cheekTopY + 0.04, cz);
        wCap.castShadow = true;
        wCap.receiveShadow = true;
        parterreGroup.add(wCap);
      }
    }

    // 4b. Broad 2-Step Dressed-Travertine Threshold Apron at the +X/+Z Shoreward Entrance (theta = 0.43)
    const entTheta = 0.43;
    const entCx = Math.cos(entTheta) * (RxBal + 0.28);
    const entCz = Math.sin(entTheta) * (RzBal + 0.28);
    const entGx = Math.cos(entTheta) / RxBal;
    const entGz = Math.sin(entTheta) / RzBal;
    const entInv = 1.0 / Math.hypot(entGx, entGz);
    const entNx = entGx * entInv;
    const entNz = entGz * entInv;
    const entYaw = Math.atan2(entNx, entNz);
    for (let s = 0; s < 2; s++) {
      const thrGeo = boxProjectGeometryUVs(new THREE.BoxGeometry(3.85 + s * 0.24, 0.36, 0.56), 0.38);
      const thrMesh = new THREE.Mesh(thrGeo, pavingMat);
      const outD = s * 0.42;
      thrMesh.position.set(entCx + entNx * outD, deckTopLocal - 0.18 - (s + 1) * 0.11, entCz + entNz * outD);
      thrMesh.rotation.y = entYaw;
      thrMesh.receiveShadow = true;
      thrMesh.castShadow = true;
      parterreGroup.add(thrMesh);
    }

    group.add(parterreGroup);
  }

  // 5. Terrain-Conforming Dressed-Flagstone Courtyards for Tuscan Villa, Romanesque Abbey & Windmill
  {
    const courtyardMap = stoneMap.clone();
    courtyardMap.repeat.set(1, 1);
    courtyardMap.needsUpdate = true;
    const courtyardNrm = stoneNrm.clone();
    courtyardNrm.repeat.set(1, 1);
    courtyardNrm.needsUpdate = true;
    const courtyardMat = new THREE.MeshStandardMaterial({
      map: courtyardMap,
      normalMap: courtyardNrm,
      normalScale: new THREE.Vector2(0.82, 0.82),
      color: 0xd9cfb9,
      roughness: 0.84
    });

    // 5a. Tuscan Winery Villa Forecourt extending in front of the arched +Z_local loggia porch
    addTerrainConformingCourtyard(
      group,
      LANDMARKS.villa.pos[0],
      LANDMARKS.villa.pos[2],
      LANDMARKS.villa.rotY,
      7.7,
      -4.3,
      5.9,
      courtyardMat,
      trimMat
    );

    // 5b. Romanesque Abbey Parvis Courtyard connecting ABBEY_PATH seamlessly into portal steps
    addTerrainConformingCourtyard(
      group,
      LANDMARKS.abbey.pos[0],
      LANDMARKS.abbey.pos[2],
      LANDMARKS.abbey.rotY,
      7.4,
      -9.5,
      9.2,
      courtyardMat,
      trimMat
    );

    // 5c. Country Windmill Circular Dressed-Stone Plinth Apron (radius = 5.2m)
    addTerrainConformingCircularApron(
      group,
      LANDMARKS.windmill.pos[0],
      LANDMARKS.windmill.pos[2],
      5.2,
      courtyardMat,
      trimMat
    );
  }

  scene.add(group);
  return { group, stoneMap, stoneNrm };
}

// ============================================================================
// Authentic Tuscan Dry-Stone Field Walls ("Muretto a Secco")
// Height ~ 0.72m, Thickness ~ 0.48m, Battered Profile + 3D Irregular Coping Stones
// ============================================================================

function buildChiseledCapstoneGeometry() {
  const geo = new THREE.BoxGeometry(1.0, 1.0, 1.0, 2, 2, 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    // Natural weathered hand-dressed limestone bevel & organic stone irregularity
    const edgeDist = Math.max(Math.abs(x), Math.abs(z));
    if (y > 0.1 && edgeDist > 0.2) {
      x *= 0.90;
      z *= 0.90;
    }
    const n = Math.sin(x * 7.3 + y * 5.1 + z * 9.7) * 0.045 + Math.cos(x * 11.1 - z * 8.3) * 0.03;
    pos.setXYZ(i, x + n, y + n * 0.55, z + n);
  }
  geo.computeVertexNormals();
  return boxProjectGeometryUVs(geo, 0.22, 0.42, 0.12, 0.50);
}

function sampleOffsetRoadSegment(curve, t0, t1, offset, count = 10) {
  const pts = [];
  for (let i = 0; i <= count; i++) {
    const t = t0 + (t1 - t0) * (i / count);
    const pt = curve.getPoint(t);
    const tan = curve.getTangent(t);
    const nx = -tan.z;
    const nz = tan.x;
    pts.push([pt.x + nx * offset, pt.z + nz * offset]);
  }
  return pts;
}

function createTuscanDryStoneWalls(scene) {
  const group = new THREE.Group();
  group.name = 'ArcadiaTuscanDryStoneWalls';

  // Textured directly with createBastionStonePBR() using 1:1 physical metric UVs
  const { map: wallMap, normalMap: wallNrm } = createBastionStonePBR();
  wallMap.repeat.set(1, 1);
  wallNrm.repeat.set(1, 1);

  const wallMat = new THREE.MeshStandardMaterial({
    map: wallMap,
    normalMap: wallNrm,
    normalScale: new THREE.Vector2(1.18, 1.18),
    roughness: 0.89,
    metalness: 0.0,
    vertexColors: true
  });

  const capMat = new THREE.MeshStandardMaterial({
    map: wallMap,
    normalMap: wallNrm,
    normalScale: new THREE.Vector2(1.05, 1.05),
    roughness: 0.86,
    metalness: 0.0
  });

  const mainRoadCurve = new THREE.CatmullRomCurve3(
    MAIN_ROAD.map(([x, z]) => new THREE.Vector3(x, 0, z))
  );
  const abbeyRoadCurve = new THREE.CatmullRomCurve3(
    ABBEY_PATH.map(([x, z]) => new THREE.Vector3(x, 0, z))
  );

  // Curated dry-stone wall runs framing foreground & midground Strada Bianca (leaving clean openings
  // at pasture gateways, Pergola Promenade, Stone Bridge & Abbey) + 3 sunlit Vineyard Terrace Lips!
  const wallRuns = [
    // Foreground Hero Opening Vista ([25, 22, 71]) — Upslope South-East road border (2 segments w/ pasture gate)
    { pts: sampleOffsetRoadSegment(mainRoadCurve, 0.026, 0.142, -3.42, 10), height: 0.72, thick: 0.48, seed: 1.1 },
    { pts: sampleOffsetRoadSegment(mainRoadCurve, 0.172, 0.284, -3.42, 10), height: 0.72, thick: 0.48, seed: 2.4 },
    // Foreground Hero Opening Vista — Downslope Meadow-Overlook road border (2 segments w/ meadow gate)
    { pts: sampleOffsetRoadSegment(mainRoadCurve, 0.038, 0.158, 3.38, 10), height: 0.70, thick: 0.48, seed: 3.7 },
    { pts: sampleOffsetRoadSegment(mainRoadCurve, 0.196, 0.292, 3.38, 9), height: 0.70, thick: 0.48, seed: 5.0 },
    // Midground West Hillside road curve descending past Villa toward Stone Bridge (open at Pergola & Bridge)
    { pts: sampleOffsetRoadSegment(mainRoadCurve, 0.518, 0.635, -3.45, 10), height: 0.74, thick: 0.50, seed: 6.3 },
    { pts: sampleOffsetRoadSegment(mainRoadCurve, 0.526, 0.610, 3.38, 8), height: 0.68, thick: 0.46, seed: 7.8 },
    // North-West Castle Approach road climbing above Aqueduct Gorge (stops clear of Bridge & Castle Bastion)
    { pts: sampleOffsetRoadSegment(mainRoadCurve, 0.768, 0.890, -3.42, 10), height: 0.74, thick: 0.50, seed: 9.1 },
    // Midground Abbey Lane border flanking the Provence Lavender slope (with rustic field gateway)
    { pts: sampleOffsetRoadSegment(abbeyRoadCurve, 0.24, 0.45, 3.28, 8), height: 0.70, thick: 0.46, seed: 10.5 },
    { pts: sampleOffsetRoadSegment(abbeyRoadCurve, 0.54, 0.78, 3.28, 9), height: 0.70, thick: 0.46, seed: 11.9 },
    // 3 Stepping South-West Vineyard Terrace Retaining Lips
    { pts: [[-39.0, 45.4], [-33.5, 46.5], [-27.8, 47.6], [-21.8, 48.3]], height: 0.74, thick: 0.50, seed: 13.2 },
    { pts: [[-41.5, 51.4], [-35.0, 52.7], [-28.0, 53.5], [-20.8, 53.8]], height: 0.74, thick: 0.50, seed: 14.6 },
    { pts: [[-57.0, 57.0], [-49.0, 57.9], [-41.0, 58.6], [-33.0, 59.1], [-25.5, 59.4]], height: 0.76, thick: 0.52, seed: 16.0 }
  ];

  const positions = [];
  const uvs = [];
  const colors = [];
  const indices = [];
  const capInstances = [];
  const wallPolylines = [];
  const rand = seededRand(60419);

  // 7-point battered dry-stone wall cross-section (buried 0.32m underground so slopes never gap)
  // [lateralFactor (-0.5..+0.5), heightMode, uProfileOffset, baseAO]
  const PROFILE_COUNT = 7;

  let vBase = 0;

  for (const run of wallRuns) {
    const curve = new THREE.CatmullRomCurve3(
      run.pts.map(([x, z]) => new THREE.Vector3(x, 0, z))
    );
    const totalLen = curve.getLength();
    const steps = Math.max(8, Math.ceil(totalLen / 0.62));
    const densePts = [];

    let arcDist = 0;
    let prevX = 0;
    let prevZ = 0;

    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const pt = curve.getPoint(t);
      const tan = curve.getTangent(t);
      const invT = 1.0 / Math.max(1e-5, Math.hypot(tan.x, tan.z));
      const tx = tan.x * invT;
      const tz = tan.z * invT;
      // Rightward perpendicular R = (-tz, 0, tx)
      const rx = -tz;
      const rz = tx;

      if (s > 0) {
        arcDist += Math.hypot(pt.x - prevX, pt.z - prevZ);
      }
      prevX = pt.x;
      prevZ = pt.z;

      // Subtle hand-laid organic meander & undulating weathered crest height
      const meander =
        (Math.sin(arcDist * 1.25 + run.seed) * 0.55 + Math.cos(arcDist * 2.9 - run.seed * 1.7) * 0.45) * 0.032;
      const cx = pt.x + rx * meander;
      const cz = pt.z + rz * meander;
      densePts.push([cx, cz]);

      const gY = getHeight(cx, cz);
      const hUndul =
        run.height +
        Math.sin(arcDist * 1.1 + run.seed * 2.1) * 0.036 +
        Math.cos(arcDist * 2.6 + run.seed) * 0.022;
      const halfBase = run.thick * 0.56;
      const halfMid = run.thick * 0.50;
      const halfTop = run.thick * 0.43;

      // Warm sun-bleached Tuscan limestone & subtle lichen mottling along wall length
      const weatherTone = 0.90 + 0.16 * (0.5 + 0.5 * Math.sin(arcDist * 0.85 + run.seed * 3.1));
      const lichenWarm = 0.96 + 0.06 * Math.cos(arcDist * 1.7 - run.seed);

      const stationRing = [
        { lat: -halfBase, y: gY - 0.32, v: -0.35, ao: 0.48 },
        { lat: -halfMid, y: gY + 0.06, v: 0.07, ao: 0.62 },
        { lat: -halfTop, y: gY + hUndul - 0.07, v: 0.82, ao: 0.96 },
        { lat: 0.0, y: gY + hUndul, v: 0.96, ao: 1.04 },
        { lat: halfTop, y: gY + hUndul - 0.07, v: 1.10, ao: 0.96 },
        { lat: halfMid, y: gY + 0.06, v: 1.85, ao: 0.62 },
        { lat: halfBase, y: gY - 0.32, v: 2.25, ao: 0.48 }
      ];

      const uCoord = arcDist / 2.15;
      for (let p = 0; p < PROFILE_COUNT; p++) {
        const sp = stationRing[p];
        positions.push(cx + rx * sp.lat, sp.y, cz + rz * sp.lat);
        uvs.push(uCoord, sp.v);
        const cr = sp.ao * weatherTone * lichenWarm;
        const cg = sp.ao * weatherTone * 0.98;
        const cb = sp.ao * weatherTone * 0.93;
        colors.push(cr, cg, cb);
      }
    }

    wallPolylines.push(densePts);

    // Stitch outward-facing CCW quads along the wall run
    for (let s = 0; s < steps; s++) {
      const rowA = vBase + s * PROFILE_COUNT;
      const rowB = vBase + (s + 1) * PROFILE_COUNT;
      for (let p = 0; p < PROFILE_COUNT - 1; p++) {
        const a = rowA + p;
        const b = rowB + p;
        const c = rowA + p + 1;
        const d = rowB + p + 1;
        indices.push(a, c, b);
        indices.push(b, c, d);
      }
    }

    // End caps
    for (let p = 1; p < PROFILE_COUNT - 1; p++) {
      indices.push(vBase, vBase + p, vBase + p + 1);
    }
    const endBase = vBase + steps * PROFILE_COUNT;
    for (let p = 1; p < PROFILE_COUNT - 1; p++) {
      indices.push(endBase, endBase + p + 1, endBase + p);
    }

    vBase += (steps + 1) * PROFILE_COUNT;

    // 1. Rustic weathered stone terminal end-piers ("pilastrini") at both ends of each wall segment
    for (const endT of [0.0, 1.0]) {
      const ePt = curve.getPoint(endT);
      const eTan = curve.getTangent(endT);
      const yaw = Math.atan2(-eTan.z, eTan.x);
      const ey = getHeight(ePt.x, ePt.z);
      const pierH = run.height + 0.14 + (rand() - 0.5) * 0.05;
      capInstances.push({
        x: ePt.x,
        y: ey + pierH * 0.5 - 0.14,
        z: ePt.z,
        rx: (rand() - 0.5) * 0.04,
        ry: yaw + (rand() - 0.5) * 0.08,
        rz: (rand() - 0.5) * 0.04,
        sx: run.thick * 1.24,
        sy: pierH + 0.28,
        sz: run.thick * 1.24,
        tint: 0.88 + rand() * 0.22
      });
    }

    // 2. Irregular overhanging dressed limestone coping slabs ("copertina") along top crest
    const capSpacing = 0.44;
    const capCount = Math.max(2, Math.floor((totalLen - 0.65) / capSpacing));
    for (let c = 0; c < capCount; c++) {
      const ct = (0.35 + (c + 0.5) * capSpacing) / totalLen;
      if (ct <= 0.02 || ct >= 0.98) continue;
      const cPt = curve.getPoint(ct);
      const cTan = curve.getTangent(ct);
      const invCT = 1.0 / Math.max(1e-5, Math.hypot(cTan.x, cTan.z));
      const tx = cTan.x * invCT;
      const tz = cTan.z * invCT;
      const rx = -tz;
      const rz = tx;
      const dEst = ct * totalLen;
      const meander =
        (Math.sin(dEst * 1.25 + run.seed) * 0.55 + Math.cos(dEst * 2.9 - run.seed * 1.7) * 0.45) * 0.032;
      const wx = cPt.x + rx * (meander + (rand() - 0.5) * 0.022);
      const wz = cPt.z + rz * (meander + (rand() - 0.5) * 0.022);
      const wy = getHeight(wx, wz);
      const hUndul =
        run.height +
        Math.sin(dEst * 1.1 + run.seed * 2.1) * 0.036 +
        Math.cos(dEst * 2.6 + run.seed) * 0.022;
      const yaw = Math.atan2(-tz, tx);
      const slabH = 0.095 + rand() * 0.045;

      capInstances.push({
        x: wx,
        y: wy + hUndul + slabH * 0.30,
        z: wz,
        rx: (rand() - 0.5) * 0.06,
        ry: yaw + (rand() - 0.5) * 0.09,
        rz: (rand() - 0.5) * 0.06,
        sx: 0.36 + rand() * 0.12,
        sy: slabH,
        sz: run.thick * (1.02 + rand() * 0.14),
        tint: 0.86 + rand() * 0.26
      });
    }
  }

  const wallGeo = new THREE.BufferGeometry();
  wallGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  wallGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  wallGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  wallGeo.setIndex(indices);
  wallGeo.computeVertexNormals();

  const wallMesh = new THREE.Mesh(wallGeo, wallMat);
  wallMesh.name = 'TuscanDryStoneWallRibbon';
  wallMesh.castShadow = true;
  wallMesh.receiveShadow = true;
  group.add(wallMesh);

  if (capInstances.length > 0) {
    const capGeo = buildChiseledCapstoneGeometry();
    const capInst = new THREE.InstancedMesh(capGeo, capMat, capInstances.length);
    capInst.name = 'TuscanDryStoneCapstones';
    capInst.castShadow = true;
    capInst.receiveShadow = true;

    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    for (let i = 0; i < capInstances.length; i++) {
      const ci = capInstances[i];
      dummy.position.set(ci.x, ci.y, ci.z);
      dummy.rotation.set(ci.rx, ci.ry, ci.rz);
      dummy.scale.set(ci.sx, ci.sy, ci.sz);
      dummy.updateMatrix();
      capInst.setMatrixAt(i, dummy.matrix);

      col.setRGB(ci.tint, ci.tint * 0.98, ci.tint * 0.93);
      capInst.setColorAt(i, col);
    }
    capInst.instanceMatrix.needsUpdate = true;
    if (capInst.instanceColor) capInst.instanceColor.needsUpdate = true;
    group.add(capInst);
  }

  scene.add(group);
  return { group, wallPolylines };
}

// ============================================================================
// 2,200 Instanced Mediterranean Maquis / Boxwood / Wild-Rosemary Undergrowth Shrubs
// Crisp 256x256 Leafy-Sprig DataTexture (alphaTest: 0.38) + 3D Dome Normals + Backlit SSS
// ============================================================================

function createMaquisShrubTexture(maxAniso = 8) {
  const N = 256;
  const data = new Uint8Array(N * N * 4);
  const rand = seededRand(3141592);

  // Dilated deep Mediterranean olive background RGB so bilinear mip edges never bleed dark halos
  for (let i = 0; i < N * N; i++) {
    data[i * 4] = 62;
    data[i * 4 + 1] = 82;
    data[i * 4 + 2] = 40;
    data[i * 4 + 3] = 0;
  }

  // 1. Woody branching Mediterranean twigs radiating from root base (128, 10)
  const branches = [
    [128, 8, 128, 198, 3.2],
    [128, 22, 74, 178, 2.5],
    [128, 22, 184, 176, 2.5],
    [128, 46, 44, 136, 2.0],
    [128, 46, 212, 138, 2.0],
    [102, 88, 66, 214, 1.7],
    [154, 88, 192, 212, 1.7]
  ];
  for (const [x0, y0, x1, y1, rad] of branches) {
    const steps = 64;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const bx = x0 + (x1 - x0) * t + Math.sin(t * 7.5 + x1 * 0.1) * 3.5;
      const by = y0 + (y1 - y0) * t;
      const rCur = rad * (1.0 - t * 0.48);
      const bnd = Math.ceil(rCur) + 1;
      for (let dy = -bnd; dy <= bnd; dy++) {
        const py = Math.round(by) + dy;
        if (py < 0 || py >= N) continue;
        for (let dx = -bnd; dx <= bnd; dx++) {
          const px = Math.round(bx) + dx;
          if (px < 0 || px >= N) continue;
          const d = Math.hypot(dx, dy);
          if (d <= rCur + 0.6) {
            const idx4 = (py * N + px) * 4;
            const a = Math.round(Math.max(0, Math.min(1, (rCur + 0.6 - d) * 1.6)) * 245);
            if (a > data[idx4 + 3]) {
              data[idx4] = 86;
              data[idx4 + 1] = 73;
              data[idx4 + 2] = 54;
              data[idx4 + 3] = a;
            }
          }
        }
      }
    }
  }

  // 2. ~195 crisp ovate/lanceolate Boxwood, Myrtle & Wild-Rosemary leaves in botanical whorls
  for (let i = 0; i < 195; i++) {
    // Organic domed bush-sprig silhouette with airy serrated leaf margins
    const theta = rand() * Math.PI * 2;
    const radRoll = Math.pow(rand(), 0.64);
    const cx = 128 + Math.cos(theta) * radRoll * 94;
    const cy = 114 + Math.sin(theta) * radRoll * 96 + (1.0 - radRoll) * 8;
    if (cy < 14 || cy > 244 || cx < 14 || cx > 242) continue;

    // Orient leaves outward/upward along radiating sprig shoots
    const outAng = Math.atan2(cy - 34, cx - 128) + (rand() - 0.5) * 0.85;
    const ca = Math.cos(outAng);
    const sa = Math.sin(outAng);

    const leafLen = 9.5 + rand() * 11.5;
    const leafWid = 4.2 + rand() * 4.8;
    const bnd = Math.ceil(leafLen) + 2;

    // Botanical hue variation: deep glossy boxwood base -> sunlit olive-chartreuse upper shoot tips
    const heightLight = Math.max(0, Math.min(1, (cy - 24) / 205));
    const speciesRoll = rand();
    let lr = 54 + heightLight * 34 + (speciesRoll - 0.5) * 20;
    let lg = 76 + heightLight * 42 + (speciesRoll - 0.5) * 18;
    let lb = 36 + heightLight * 18 + (1.0 - speciesRoll) * 12;

    // Inner-crown self-occlusion near stem base
    const innerShade = 0.74 + 0.30 * Math.min(1.0, Math.hypot(cx - 128, (cy - 88) * 0.85) / 88);
    lr *= innerShade;
    lg *= innerShade;
    lb *= innerShade;

    for (let dy = -bnd; dy <= bnd; dy++) {
      const py = Math.round(cy) + dy;
      if (py < 0 || py >= N) continue;
      for (let dx = -bnd; dx <= bnd; dx++) {
        const px = Math.round(cx) + dx;
        if (px < 0 || px >= N) continue;

        const along = (dx * ca + dy * sa) / leafLen; // [-1, 1]
        if (along < -1.0 || along > 1.05) continue;
        // Pointed botanical leaf apex & tapered petiole
        const profileW = Math.max(0.12, (1.0 - along * along) * (1.0 - 0.22 * along));
        const across = (-dx * sa + dy * ca) / (leafWid * profileW);
        const dist = Math.abs(across);
        if (dist < 1.0) {
          const edgeAlpha = Math.max(0, Math.min(1, (1.0 - dist) * 2.4 * Math.min(1, (1.05 - Math.abs(along)) * 3.5)));
          const aByte = Math.round(edgeAlpha * 255);
          const idx4 = (py * N + px) * 4;
          if (aByte >= data[idx4 + 3] - 18) {
            // Subtle pale midrib vein & waxy upper leaf sheen
            const vein = Math.exp(-across * across * 16.0) * 0.14;
            const sheen = (1.0 - dist * 0.22) + vein;
            data[idx4] = Math.max(0, Math.min(255, Math.round(lr * sheen)));
            data[idx4 + 1] = Math.max(0, Math.min(255, Math.round(lg * sheen)));
            data[idx4 + 2] = Math.max(0, Math.min(255, Math.round(lb * sheen)));
            data[idx4 + 3] = Math.max(data[idx4 + 3], aByte);
          }
        }
      }
    }
  }

  const tex = new THREE.DataTexture(data, N, N, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

function buildMaquisBushGeometry() {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  let vOff = 0;

  // Add a curved 2x2 botanical sprig quad with smooth hemispherical dome normals
  const addCurvedSprig = (azimuth, tilt, baseR, width, height, baseY, cupBend) => {
    const ca = Math.cos(azimuth);
    const sa = Math.sin(azimuth);
    // Outward radial direction (rx, rz) and lateral tangent (tx, tz)
    const rx = ca;
    const rz = sa;
    const tx = -sa;
    const tz = ca;

    const sinT = Math.sin(tilt);
    const cosT = Math.cos(tilt);

    for (let iy = 0; iy <= 2; iy++) {
      const v = iy / 2;
      const arch = v * height;
      const outReach = baseR + arch * sinT + v * v * cupBend;
      const wyBase = baseY + arch * cosT;

      for (let ix = 0; ix <= 2; ix++) {
        const u = ix / 2;
        const lat = (u - 0.5) * width * (0.72 + 0.36 * Math.sin(v * Math.PI * 0.75));
        // Slight outward cylindrical cupping so cards never look flat edge-on
        const cupR = outReach - Math.abs(u - 0.5) * width * 0.16;

        const px = rx * cupR + tx * lat;
        const py = wyBase;
        const pz = rz * cupR + tz * lat;

        positions.push(px, py, pz);
        uvs.push(u, v);

        // Dome-blended upward botanical normal for velvety volumetric bush lighting
        const dnx = px;
        const dny = Math.max(0.45, py + 0.48);
        const dnz = pz;
        const inv = 1.0 / Math.max(1e-5, Math.hypot(dnx, dny, dnz));
        normals.push(dnx * inv, dny * inv, dnz * inv);
      }
    }

    for (let iy = 0; iy < 2; iy++) {
      for (let ix = 0; ix < 2; ix++) {
        const a = vOff + iy * 3 + ix;
        const b = a + 1;
        const c = a + 3;
        const d = c + 1;
        indices.push(a, b, c);
        indices.push(b, d, c);
      }
    }
    vOff += 9;
  };

  // Tier 1: 5 low-sweeping outer skirt sprigs (hug slopes & bury tree-trunk bases completely)
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + 0.18;
    addCurvedSprig(a, 0.78, 0.08, 0.96, 0.78, -0.09, 0.16);
  }
  // Tier 2: 4 mid-crown sprigs filling full 3D bush volume
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + 0.54;
    addCurvedSprig(a, 0.44, 0.04, 0.92, 0.86, -0.04, 0.12);
  }
  // Tier 3: 2 arched top-canopy cap sprigs so steep overhead vista views look lush & solid
  addCurvedSprig(0.35, 1.12, -0.26, 0.94, 0.76, 0.42, 0.08);
  addCurvedSprig(1.92, 1.12, -0.26, 0.94, 0.76, 0.44, 0.08);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  return geo;
}

function createMaquisUndergrowth(
  scene,
  sharedSunUniforms,
  maxAniso,
  { treeBases = [], groveNuclei = [], wallPolylines = [] } = {}
) {
  const TARGET_SHRUBS = 2200;
  const rand = seededRand(812345);

  const shrubTex = createMaquisShrubTexture(maxAniso);
  const shrubGeo = buildMaquisBushGeometry();

  const uTime = { value: 0 };
  const uWind = { value: 0.5 };

  const shrubMat = new THREE.MeshStandardMaterial({
    map: shrubTex,
    color: 0xffffff,
    roughness: 0.79,
    metalness: 0.0,
    alphaTest: 0.38,
    transparent: false,
    alphaToCoverage: true,
    side: THREE.DoubleSide,
    shadowSide: THREE.DoubleSide,
    depthWrite: true
  });

  shrubMat.onBeforeCompile = (shader) => {
    shader.uniforms.uShrubTime = uTime;
    shader.uniforms.uShrubWind = uWind;
    shader.uniforms.uShrubSunDir = sharedSunUniforms.uSunDir;
    shader.uniforms.uShrubSunCol = sharedSunUniforms.uSunColor;
    shader.uniforms.uShrubDay = sharedSunUniforms.uDayVis;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform float uShrubTime;
         uniform float uShrubWind;
         varying vec3 vShrubWorldPos;
         varying vec3 vShrubDomeWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
         #ifdef USE_INSTANCING
           vec3 shOrig = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
           vShrubDomeWorldN = normalize(mat3(modelMatrix) * (mat3(instanceMatrix) * objectNormal));
         #else
           vec3 shOrig = vec3(modelMatrix[3][0], modelMatrix[3][1], modelMatrix[3][2]);
           vShrubDomeWorldN = normalize(mat3(modelMatrix) * objectNormal);
         #endif
         float shH = clamp((position.y + 0.08) * 1.15, 0.0, 1.25);
         float shFlutter = sin(uShrubTime * 3.2 + position.x * 4.5 + position.z * 4.1 + shOrig.x * 0.7) * 0.016 * uShrubWind;
         float shGust = sin(uShrubTime * 1.45 + shOrig.x * 0.12 + shOrig.z * 0.10);
         transformed.x += (shGust * 0.032 * uShrubWind * shH * shH) + shFlutter * shH;
         transformed.z += (shGust * 0.022 * uShrubWind * shH * shH) + shFlutter * shH;`
      )
      .replace(
        '#include <project_vertex>',
        `#include <project_vertex>
         #ifdef USE_INSTANCING
           vShrubWorldPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
         #else
           vShrubWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
         #endif`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
         uniform vec3 uShrubSunDir;
         uniform vec3 uShrubSunCol;
         uniform float uShrubDay;
         varying vec3 vShrubWorldPos;
         varying vec3 vShrubDomeWorldN;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
         // Preserve continuous 3D upward botanical dome normal on both sides of DoubleSide leaf cards!
         normal = normalize((viewMatrix * vec4(normalize(vShrubDomeWorldN), 0.0)).xyz);`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
         // Warm Mediterranean backlit leaf chlorophyll subsurface scattering
         vec3 shViewDir = normalize(cameraPosition - vShrubWorldPos);
         float shBack = pow(clamp(dot(shViewDir, -uShrubSunDir), 0.0, 1.0), 2.6);
         float shUp = clamp(0.34 + 0.66 * uShrubSunDir.y, 0.15, 1.0);
         vec3 shSssTint = diffuseColor.rgb * vec3(1.24, 1.30, 0.66);
         reflectedLight.directDiffuse += shSssTint * uShrubSunCol * (shBack * 0.70 + 0.09 * shUp) * uShrubDay;`
      );
  };
  shrubMat.customProgramCacheKey = () => 'arcadia-maquis-undergrowth-v3';

  const isValidShrubSpot = (x, z, allowSteep = false) => {
    if (getWaterMask(x, z) > 0.05) return false;
    if (getRoadMask(x, z) > 0.20) return false;
    if (getLavenderMask(x, z) > 0.34) return false;
    // Tight oriented local-box / ellipse architectural & courtyard clearances (+0.32m bush skirt margin)
    if (isInsideTightBuildingPad(x, z, 0.32)) return false;

    const h = getHeight(x, z);
    if (h < 0.48 || h > 88.0) return false;
    const nrm = getNormal(x, z);
    if (nrm.y < (allowSteep ? 0.50 : 0.65)) return false;
    return true;
  };

  const placements = [];
  const pushShrub = (x, z, minS = 0.65, maxS = 1.25, allowSteep = false) => {
    if (placements.length >= TARGET_SHRUBS) return false;
    if (!isValidShrubSpot(x, z, allowSteep)) return false;
    const y = getHeight(x, z);
    const nrm = getNormal(x, z);
    const sXZ = minS + rand() * (maxS - minS);
    const sY = sXZ * (0.72 + rand() * 0.38);
    // Sink slightly deeper on slopes so upslope/downslope bush skirts hug the ground cleanly
    const sink = 0.06 + (1.0 - nrm.y) * 0.34;
    placements.push({
      x,
      y: y - sink,
      z,
      sXZ,
      sY,
      rotY: rand() * Math.PI * 2,
      tiltX: (rand() - 0.5) * 0.12,
      tiltZ: (rand() - 0.5) * 0.12,
      species: rand()
    });
    return true;
  };

  // 1. Tree-Trunk Collars & Forest-Edge Undergrowth (~760 shrubs) — hides bare trunk-to-terrain seams!
  for (let i = 0; i < treeBases.length && placements.length < 760; i++) {
    const tb = treeBases[i];
    const rDist = Math.hypot(tb.x, tb.z);
    if (rDist > 265) continue;
    const collarCount = tb.kind === 'olive' ? 3 : rand() < 0.68 ? 2 : 1;
    const baseAng = rand() * Math.PI * 2;
    for (let c = 0; c < collarCount; c++) {
      const ang = baseAng + c * 2.15 + (rand() - 0.5) * 0.7;
      const off = (tb.kind === 'cypress' ? 0.52 : 0.68) + rand() * 1.15;
      pushShrub(tb.x + Math.cos(ang) * off, tb.z + Math.sin(ang) * off, 0.68, 1.38, true);
    }
  }

  // Foothill woodland grove sunny perimeter evergreen maquis & holm-oak scrub skirts (r < 265m)
  for (const g of groveNuclei) {
    if (placements.length >= 1220) break;
    if (Math.hypot(g.x, g.z) > 265.0) continue;
    const skirtCount = 7 + Math.floor(rand() * 5);
    for (let k = 0; k < skirtCount; k++) {
      const ang = rand() * Math.PI * 2;
      const rad = (0.72 + rand() * 0.48) * g.rx;
      const sx = g.x + Math.cos(ang) * rad;
      const sz = g.z + Math.sin(ang) * rad;
      if (Math.hypot(sx, sz) < 265.0) {
        pushShrub(sx, sz, 0.85, 1.65, true);
      }
    }
  }

  // 2. Flanking Strada Bianca Gravel Road Verges & Tuscan Dry-Stone Wall Borders (~300 shrubs)
  for (const poly of wallPolylines) {
    if (placements.length >= 1520) break;
    const clumpCount = Math.max(3, Math.floor(poly.length / 2.2));
    for (let k = 0; k < clumpCount; k++) {
      const idx = Math.min(poly.length - 1, Math.floor(rand() * poly.length));
      const [wx, wz] = poly[idx];
      const ang = rand() * Math.PI * 2;
      const off = 0.55 + rand() * 1.15;
      const sx = wx + Math.cos(ang) * off;
      const sz = wz + Math.sin(ang) * off;
      if (getVineyardMask(sx, sz) > 0.45 && distToPolyline(sx, sz, poly) > 0.95) continue;
      pushShrub(sx, sz, 0.58, 1.12);
    }
  }

  // Additional wild-rosemary & boxwood clumps along open Strada Bianca & Abbey Lane shoulders
  const roadCurves = [
    new THREE.CatmullRomCurve3(MAIN_ROAD.map(([x, z]) => new THREE.Vector3(x, 0, z))),
    new THREE.CatmullRomCurve3(ABBEY_PATH.map(([x, z]) => new THREE.Vector3(x, 0, z)))
  ];
  for (let attempt = 0; attempt < 480 && placements.length < 1600; attempt++) {
    const curve = roadCurves[attempt % 3 === 0 ? 1 : 0];
    const t = rand();
    const pt = curve.getPoint(t);
    const tan = curve.getTangent(t);
    const side = rand() < 0.5 ? -1 : 1;
    const lat = 3.25 + rand() * 2.6;
    const cx = pt.x - tan.z * side * lat + (rand() - 0.5) * 0.8;
    const cz = pt.z + tan.x * side * lat + (rand() - 0.5) * 0.8;
    pushShrub(cx, cz, 0.56, 1.15);
  }

  // 3. Steep Valley Banks, Courtyard Wall Flanks, Cliff Bases, Castle Talus & Waterfall/Aqueduct Gorge (~300 shrubs)
  for (let attempt = 0; attempt < 1100 && placements.length < 1900; attempt++) {
    let sx, sz;
    const zone = rand();
    if (zone < 0.36) {
      // Castle cliff base & rocky talus ring
      const ang = rand() * Math.PI * 2;
      const rx = 18.5 + rand() * 14.0;
      const rz = 13.5 + rand() * 12.0;
      sx = LANDMARKS.castle.pos[0] + Math.cos(ang) * rx;
      sz = LANDMARKS.castle.pos[2] + Math.sin(ang) * rz;
    } else if (zone < 0.62) {
      // Waterfall gorge & Roman Aqueduct steep rocky banks
      sx = -88 + rand() * 56;
      sz = -50 + rand() * 44;
    } else if (zone < 0.84) {
      // Abbey parvis walls, Windmill plinth banks & Villa courtyard walls
      const pick = rand();
      const lm = pick < 0.42 ? LANDMARKS.abbey.pos : pick < 0.72 ? LANDMARKS.villa.pos : LANDMARKS.windmill.pos;
      const ang = rand() * Math.PI * 2;
      const rad = 5.6 + rand() * 9.8;
      sx = lm[0] + Math.cos(ang) * rad;
      sz = lm[2] + Math.sin(ang) * rad;
    } else {
      // Steep lakeside & Belvedere hillsides
      sx = -46 + rand() * 96;
      sz = -40 + rand() * 68;
    }
    const nrm = getNormal(sx, sz);
    if (nrm.y < 0.92) {
      pushShrub(sx, sz, 0.78, 1.54, true);
    }
  }

  // 4. Foothill Scrub Belts, Vineyard Terrace Edges & Sunlit Rocky Pasture Copses (fill to 2,200)
  for (let attempt = 0; attempt < 2400 && placements.length < TARGET_SHRUBS; attempt++) {
    let sx, sz;
    const roll = rand();
    if (roll < 0.34) {
      // Vineyard perimeter & Villa sunny bank (only on outer/retaining margins, not blocking vine alleys)
      sx = -74 + rand() * 60;
      sz = 22 + rand() * 46;
      const vm = getVineyardMask(sx, sz);
      if (vm > 0.48) continue;
    } else if (roll < 0.72) {
      // Dark evergreen maquis/holm-oak scrub clusters across foothill forest transition (r = 80..255m)
      const ang = rand() * Math.PI * 2;
      const rad = 80 + Math.pow(rand(), 0.78) * 175;
      sx = Math.cos(ang) * rad;
      sz = Math.sin(ang) * rad;
    } else {
      // Natural clustered 2-3 shrub wild-rosemary outcrops on rolling valley banks
      const ang = rand() * Math.PI * 2;
      const rad = 30 + Math.pow(rand(), 0.85) * 95;
      sx = Math.cos(ang) * rad;
      sz = Math.sin(ang) * rad;
    }
    const isFoothillScrub = Math.hypot(sx, sz) > 78.0;
    if (pushShrub(sx, sz, isFoothillScrub ? 0.85 : 0.62, isFoothillScrub ? 1.65 : 1.32, true)) {
      if (rand() < 0.68 && placements.length < TARGET_SHRUBS) {
        const cAng = rand() * Math.PI * 2;
        const off = 0.80 + rand() * 1.15;
        pushShrub(
          sx + Math.cos(cAng) * off,
          sz + Math.sin(cAng) * off,
          isFoothillScrub ? 0.85 : 0.54,
          isFoothillScrub ? 1.55 : 1.16,
          true
        );
      }
    }
  }

  const shrubInst = new THREE.InstancedMesh(shrubGeo, shrubMat, placements.length);
  shrubInst.name = 'ArcadiaMaquisUndergrowth';
  shrubInst.castShadow = false;
  shrubInst.receiveShadow = true;

  const dummy = new THREE.Object3D();
  const cTint = new THREE.Color();
  for (let i = 0; i < placements.length; i++) {
    const p = placements[i];
    dummy.position.set(p.x, p.y, p.z);
    dummy.rotation.set(p.tiltX, p.rotY, p.tiltZ);
    dummy.scale.set(p.sXZ, p.sY, p.sXZ);
    dummy.updateMatrix();
    shrubInst.setMatrixAt(i, dummy.matrix);

    // Botanical species tint: glossy Boxwood/Myrtle, glaucous Wild Rosemary, or warm Golden Lentisk
    if (p.species < 0.45) {
      cTint.setRGB(0.88 + (p.species * 0.18), 0.96, 0.82);
    } else if (p.species < 0.80) {
      cTint.setRGB(0.79, 0.91, 0.86); // dusty silvery-sage wild rosemary
    } else {
      cTint.setRGB(1.02, 0.96, 0.76); // sun-warmed golden maquis
    }
    shrubInst.setColorAt(i, cTint);
  }
  shrubInst.instanceMatrix.needsUpdate = true;
  if (shrubInst.instanceColor) shrubInst.instanceColor.needsUpdate = true;
  scene.add(shrubInst);

  return { mesh: shrubInst, swayUniform: { uTime, uWind } };
}

// ============================================================================
// Soft Ground Contact-Shadow AO Decals (Terrain-Conforming Biquadratic PlaneGeometry Discs)
// Single Lightweight InstancedMesh (opacity ~ 0.38, depthWrite: false) under Trees, Props & Animals
// ============================================================================

function createContactAODecals(scene, decalSpecs, sharedSunUniforms) {
  if (!decalSpecs || decalSpecs.length === 0) return null;

  const geo = new THREE.PlaneGeometry(2.0, 2.0, 6, 6);
  geo.rotateX(-Math.PI / 2);

  const count = decalSpecs.length;
  const slopeAttr = new Float32Array(count * 4); // sU, sV, opacity, seed
  const curvAttr = new Float32Array(count * 3); // cUU, cVV, cUV

  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uDayVis: sharedSunUniforms.uDayVis
    },
    transparent: true,
    depthWrite: false,
    depthTest: true,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    vertexShader: /* glsl */ `
      attribute vec4 aDecalSlope;
      attribute vec3 aDecalCurv;
      varying vec2 vLocalXZ;
      varying float vOpacity;
      varying float vSeed;
      varying vec3 vWorldPos;

      void main() {
        float u = position.x;
        float v = position.z;
        vLocalXZ = vec2(u, v);
        vOpacity = aDecalSlope.z;
        vSeed = aDecalSlope.w;

        // Exact 9-point biquadratic terrain conformation so discs hug slopes, ditches & ridges with zero clipping
        float dy = aDecalSlope.x * u + aDecalSlope.y * v
                 + aDecalCurv.x * u * u + aDecalCurv.y * v * v + aDecalCurv.z * u * v;
        vec3 localPos = vec3(u, dy, v);

        #ifdef USE_INSTANCING
          vec4 wp = modelMatrix * instanceMatrix * vec4(localPos, 1.0);
        #else
          vec4 wp = modelMatrix * vec4(localPos, 1.0);
        #endif
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uDayVis;
      varying vec2 vLocalXZ;
      varying float vOpacity;
      varying float vSeed;
      varying vec3 vWorldPos;

      void main() {
        float r2 = dot(vLocalXZ, vLocalXZ);
        if (r2 >= 1.0) discard;

        // Subtle organic tuft/foliage edge modulation
        float ang = atan(vLocalXZ.y, vLocalXZ.x);
        float dapple = 0.93 + 0.07 * sin(ang * 5.0 + vSeed * 6.2831) * cos(ang * 3.0 - vSeed * 4.1);
        float rNorm = clamp(sqrt(r2) / dapple, 0.0, 1.0);

        // Tight grounded contact core + soft ambient occlusion falloff
        float core = exp(-rNorm * rNorm * 5.4);
        float soft = pow(1.0 - rNorm * rNorm, 2.2);
        float kernel = core * 0.58 + soft * 0.42;

        float camDist = length(vWorldPos - cameraPosition);
        float distFade = 1.0 - smoothstep(265.0, 390.0, camDist);

        float alpha = clamp(kernel * vOpacity * distFade * (0.62 + 0.38 * uDayVis), 0.0, 0.54);
        if (alpha < 0.004) discard;

        // Warm dark humus-earth contact occlusion
        gl_FragColor = vec4(vec3(0.024, 0.020, 0.013), alpha);
      }
    `
  });

  const mesh = new THREE.InstancedMesh(geo, mat, count);
  mesh.name = 'ArcadiaContactAODecals';
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  mesh.renderOrder = 1;

  const dummy = new THREE.Object3D();

  const setDecalTransform = (idx, x, z, rx, rz, yaw, opacity, seed) => {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    // Flat architectural plaza support so busts/lamps on the 2.48m Parterre or 14.34m Bastion cast visible contact AO!
    const onFlatParterre =
      Math.hypot((x - 21.6) / 7.9, (z - 5.85) / 5.9) < 1.0 &&
      Math.hypot(x - LANDMARKS.belvedere.pos[0], z - LANDMARKS.belvedere.pos[2]) > 5.0;
    const onFlatBastion = Math.hypot((x + 8.0) / 9.2, (z + 43.0) / 9.2) < 1.0;

    const sampleWorld = (u, v) => {
      if (onFlatParterre) return 2.48;
      if (onFlatBastion) return 14.34;
      const wx = x + u * rx * cy + v * rz * sy;
      const wz = z - u * rx * sy + v * rz * cy;
      return getHeight(wx, wz);
    };

    const h0 = sampleWorld(0, 0);
    const hUp = sampleWorld(1, 0);
    const hUn = sampleWorld(-1, 0);
    const hVp = sampleWorld(0, 1);
    const hVn = sampleWorld(0, -1);
    const hPP = sampleWorld(1, 1);
    const hPN = sampleWorld(1, -1);
    const hNP = sampleWorld(-1, 1);
    const hNN = sampleWorld(-1, -1);

    const i4 = idx * 4;
    slopeAttr[i4] = 0.5 * (hUp - hUn);
    slopeAttr[i4 + 1] = 0.5 * (hVp - hVn);
    slopeAttr[i4 + 2] = opacity;
    slopeAttr[i4 + 3] = seed;

    const i3 = idx * 3;
    curvAttr[i3] = 0.5 * (hUp + hUn) - h0;
    curvAttr[i3 + 1] = 0.5 * (hVp + hVn) - h0;
    curvAttr[i3 + 2] = 0.25 * (hPP - hPN - hNP + hNN);

    dummy.position.set(x, h0 + 0.036, z);
    dummy.rotation.set(0, yaw, 0);
    dummy.scale.set(rx, 1.0, rz);
    dummy.updateMatrix();
    mesh.setMatrixAt(idx, dummy.matrix);
  };

  for (let i = 0; i < count; i++) {
    const d = decalSpecs[i];
    setDecalTransform(i, d.x, d.z, d.rx, d.rz, d.yaw || 0, d.opacity ?? 0.38, d.seed ?? ((i * 0.618034) % 1));
  }

  const instSlope = new THREE.InstancedBufferAttribute(slopeAttr, 4);
  const instCurv = new THREE.InstancedBufferAttribute(curvAttr, 3);
  geo.setAttribute('aDecalSlope', instSlope);
  geo.setAttribute('aDecalCurv', instCurv);
  mesh.instanceMatrix.needsUpdate = true;

  scene.add(mesh);

  return {
    mesh,
    updateDecal(idx, x, z, rx, rz, yaw, opacity = 0.38, seed = 0.5) {
      setDecalTransform(idx, x, z, rx, rz, yaw, opacity, seed);
      instSlope.needsUpdate = true;
      instCurv.needsUpdate = true;
      mesh.instanceMatrix.needsUpdate = true;
    }
  };
}

export async function assembleWorldAssets(scene, renderer, onProgress = () => {}) {
  const loader = new GLTFLoader();
  const maxAniso = Math.min(16, renderer.capabilities.getMaxAnisotropy());
  const templates = {};
  const emissiveMaterials = [];
  const grapeBerryMaterials = [];
  const heroFoliageSways = [];
  const seenMaterials = new Set();

  const sharedSunUniforms = {
    uSunDir: { value: new THREE.Vector3(-0.63, 0.31, -0.71).normalize() },
    uSunColor: { value: new THREE.Color('#ffe0b2') },
    uDayVis: { value: 1.0 }
  };

  let loadedCount = 0;
  const totalCount = MODEL_MANIFEST.length;

  await Promise.all(
    MODEL_MANIFEST.map(async ([key, url]) => {
      try {
        const gltf = await loader.loadAsync(url);
        const root = gltf.scene;
        root.traverse((node) => {
          if (node.isMesh) {
            node.castShadow = true;
            node.receiveShadow = true;

            const origMats = Array.isArray(node.material) ? node.material : [node.material];
            const upgradedMats = origMats.map((m) => {
              if (!m) return m;
              for (const mapKey of ['map', 'normalMap', 'roughnessMap', 'emissiveMap']) {
                if (m[mapKey]) {
                  m[mapKey].anisotropy = maxAniso;
                }
              }

              const matName = (m.name || '').toLowerCase();

              // Upgrade grape berry materials to jewel-like waxy translucent MeshPhysicalMaterial (zero sheen halo!)
              if (matName.includes('grape_purple') || matName.includes('grape_green')) {
                const isPurple = matName.includes('purple');
                const baseCol = m.color ? m.color.clone() : new THREE.Color(isPurple ? 0x360824 : 0x9cb83b);
                const phys = new THREE.MeshPhysicalMaterial({
                  name: m.name,
                  color: baseCol,
                  map: m.map || null,
                  roughnessMap: m.roughnessMap || null,
                  roughness: 0.26,
                  metalness: 0.0,
                  ior: 1.46,
                  vertexColors: !!m.vertexColors,
                  clearcoat: 0.42,
                  clearcoatRoughness: 0.24,
                  sheen: 0.0,
                  envMapIntensity: 0.85,
                  emissive: new THREE.Color(isPurple ? 0x16020e : 0x1e2805),
                  emissiveIntensity: 0.008
                });
                phys.userData.isGrapeBerry = true;
                phys.userData.isPurple = isPurple;
                attachGrapeBerryShader(phys, sharedSunUniforms, 0.0, false);
                grapeBerryMaterials.push({ mat: phys, isPurple });
                return phys;
              }

              // Ensure botanical alpha-cutout materials (including hero architectural climbing ivy!) get SSS & crisp alphaToCoverage
              if (
                matName.includes('leaf') ||
                matName.includes('twig') ||
                matName.includes('foliage') ||
                matName.includes('ivy')
              ) {
                const enhanced = enhanceBotanicalFoliageMaterial(m, sharedSunUniforms, 0.018, false);
                heroFoliageSways.push(enhanced.swayUniform);
                return enhanced.mat;
              }

              if (!seenMaterials.has(m)) {
                seenMaterials.add(m);
                if (
                  matName.includes('stained_glass') ||
                  matName.includes('window_warm') ||
                  matName.includes('glow')
                ) {
                  // Crisp sky reflection on antique leaded exterior window glass in daylight!
                  m.envMapIntensity = 1.45;
                  emissiveMaterials.push({
                    mat: m,
                    isStained: matName.includes('stained')
                  });
                }
              }
              return m;
            });

            node.material = Array.isArray(node.material) ? upgradedMats : upgradedMats[0];
          }
        });
        templates[key] = root;
      } catch (err) {
        console.warn(`[Arcadia] Optional model failed to load: ${key} (${url})`, err);
      } finally {
        loadedCount++;
        onProgress(Math.round((loadedCount / totalCount) * 100), key);
      }
    })
  );

  const animated = {
    windmillBlades: null,
    abbeyBell: null,
    rowboat: null,
    balloons: [],
    horses: [],
    sheep: [],
    swayUniforms: [...heroFoliageSways],
    nightLights: []
  };

  const placeHero = (key, pos, rotY = 0, scale = 1.0) => {
    const tpl = templates[key];
    if (!tpl) return null;
    const obj = tpl.clone(true);
    obj.position.set(pos[0], pos[1], pos[2]);
    obj.rotation.y = rotY;
    obj.scale.setScalar(scale);
    scene.add(obj);
    return obj;
  };

  // 1. Hero Landmarks
  const castleObj = placeHero('castle', LANDMARKS.castle.pos, LANDMARKS.castle.rotY, LANDMARKS.castle.scale);
  const abbeyObj = placeHero('abbey', LANDMARKS.abbey.pos, LANDMARKS.abbey.rotY, LANDMARKS.abbey.scale);
  const windmillObj = placeHero('windmill', LANDMARKS.windmill.pos, LANDMARKS.windmill.rotY, LANDMARKS.windmill.scale);
  const villaObj = placeHero('villa', LANDMARKS.villa.pos, LANDMARKS.villa.rotY, LANDMARKS.villa.scale);
  const belvedereObj = placeHero('belvedere', LANDMARKS.belvedere.pos, LANDMARKS.belvedere.rotY, LANDMARKS.belvedere.scale);
  const fountainObj = placeHero('fountain', LANDMARKS.fountain.pos, LANDMARKS.fountain.rotY, LANDMARKS.fountain.scale);
  const bridgeObj = placeHero('bridge', LANDMARKS.bridge.pos, LANDMARKS.bridge.rotY, LANDMARKS.bridge.scale);

  // Roman Aqueduct spanning waterfall gorge
  if (templates.aqueduct) {
    const aq = templates.aqueduct.clone(true);
    const [sx, sz] = LANDMARKS.aqueduct.start;
    const [ex, ez] = LANDMARKS.aqueduct.end;
    const mx = (sx + ex) * 0.5;
    const mz = (sz + ez) * 0.5;
    const spanLen = Math.hypot(ex - sx, ez - sz);
    const yaw = Math.atan2(-(ez - sz), ex - sx);
    aq.position.set(mx, LANDMARKS.aqueduct.deckY, mz);
    aq.rotation.y = yaw;
    aq.scale.set(spanLen / 54.0, 1.0, 1.0);
    scene.add(aq);
  }

  if (windmillObj) {
    windmillObj.traverse((n) => {
      if (!animated.windmillBlades && /PIVOT_WindmillBlades|WindmillBlades|Blades/i.test(n.name)) {
        animated.windmillBlades = n;
      }
    });
  }
  if (abbeyObj) {
    abbeyObj.traverse((n) => {
      if (!animated.abbeyBell && /PIVOT_AbbeyBell|AbbeyBell/i.test(n.name)) {
        animated.abbeyBell = n;
      }
    });
  }

  const villaChimneyWorldPos = new THREE.Vector3(
    LANDMARKS.villa.pos[0] + 3.2,
    LANDMARKS.villa.pos[1] + 9.6,
    LANDMARKS.villa.pos[2] - 1.0
  );
  if (villaObj) {
    villaObj.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(villaObj);
    villaChimneyWorldPos.y = Math.max(LANDMARKS.villa.pos[1] + 8.8, box.max.y - 0.15);
  }

  // 2. Wooden Pier, Dressed-Stone Bastion Terrace, Paved Courtyards, Tuscan Dry-Stone Field Walls & Bobbing Rowboat
  createWoodenPierAndStoneBastion(scene, templates);
  const { wallPolylines } = createTuscanDryStoneWalls(scene);
  const distToAnyWall = (x, z) => {
    let best = 1e9;
    for (let i = 0; i < wallPolylines.length; i++) {
      const d = distToPolyline(x, z, wallPolylines[i]);
      if (d < best) best = d;
    }
    return best;
  };
  if (templates.rowboat) {
    animated.rowboat = placeHero('rowboat', LANDMARKS.rowboat.pos, LANDMARKS.rowboat.rotY, 1.0);
  }

  // Shared Ground Contact-AO Decal registry (trees, pedestals, lamps, barrels, carts, benches, horses, sheep)
  const contactDecalSpecs = [];

  // 3. Sun-Dappled Grapevine Pergola Promenade Tunnel (7 contiguous bays along PERGOLA_PATH)
  if (templates.pergola_bay) {
    const pCurve = new THREE.CatmullRomCurve3(
      PERGOLA_PATH.map(([x, z]) => new THREE.Vector3(x, getHeight(x, z), z))
    );
    const bayCount = 7;
    const pergolaTransforms = [];
    for (let i = 0; i < bayCount; i++) {
      const t = (i + 0.5) / bayCount;
      const pt = pCurve.getPoint(t);
      const tan = pCurve.getTangent(t);
      const yaw = Math.atan2(-tan.z, tan.x);
      pt.y = getHeight(pt.x, pt.z);
      const quat = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yaw);
      pergolaTransforms.push({
        pos: pt,
        quat,
        scale: new THREE.Vector3(1.02, 1.0, 1.0)
      });
    }
    const res = buildInstancedFromTemplate(scene, templates.pergola_bay, pergolaTransforms, sharedSunUniforms, {
      windSway: 0.035,
      grapeBerryMaterials
    });
    animated.swayUniforms.push(...res.swayUniforms);
  }

  // 4. Terraced Tuscan Vineyards (~40 rows stepping neatly down the sunlit hillside)
  if (templates.grapevine_row) {
    const vineTransforms = [];
    const rand = seededRand(20261225);
    for (let z = 26; z <= 66; z += 3.5) {
      for (let x = -70; x <= -18; x += 6.2) {
        const jx = x + (rand() - 0.5) * 0.6;
        const jz = z + (rand() - 0.5) * 0.4;
        if (getVineyardMask(jx, jz) < 0.34) continue;
        if (jx > -39 && jx < -7 && Math.abs(jz - (46 - (jx + 10) * 0.48)) < 5.5) continue;
        if (distToAnyWall(jx, jz) < 1.35) continue;
        const y = getHeight(jx, jz);
        const nrm = getNormal(jx, jz);
        if (nrm.y < 0.78) continue;
        const contourYaw = Math.atan2(nrm.x, -nrm.z) + (rand() - 0.5) * 0.06;
        const quat = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), contourYaw);
        const sc = 0.94 + rand() * 0.14;
        vineTransforms.push({
          pos: new THREE.Vector3(jx, y - 0.08, jz),
          quat,
          scale: new THREE.Vector3(1.0, sc, sc)
        });
      }
    }
    const res = buildInstancedFromTemplate(scene, templates.grapevine_row, vineTransforms, sharedSunUniforms, {
      windSway: 0.048,
      grapeBerryMaterials
    });
    animated.swayUniforms.push(...res.swayUniforms);
  }

  // 5. Mediterranean Cypress Alley, Ancient Olive Groves, 26 Clustered Woodland Groves & 1,300 Maquis Shrubs
  {
    const rand = seededRand(778899);
    const cypressATransforms = [];
    const cypressBTransforms = [];
    const oliveATransforms = [];
    const oliveBTransforms = [];
    const oliveCTransforms = [];
    const pineATransforms = [];
    const pineBTransforms = [];
    const treeBases = [];
    const groveNuclei = [];

    const pushOliveVariant = (item) => {
      const rVar = rand();
      if (rVar < 0.36 || (!templates.olive_tree_b && !templates.olive_tree_c)) {
        oliveATransforms.push(item);
      } else if (rVar < 0.70 && templates.olive_tree_b) {
        oliveBTransforms.push(item);
      } else if (templates.olive_tree_c) {
        oliveCTransforms.push(item);
      } else {
        oliveATransforms.push(item);
      }
    };

    const pushPineVariant = (item) => {
      if (templates.pine_tree_b && rand() < 0.48) {
        pineBTransforms.push(item);
      } else {
        pineATransforms.push(item);
      }
    };

    const addCypress = (x, z, scaleMul = 1.0) => {
      if (getWaterMask(x, z) > 0.15) return;
      if (distToAnyWall(x, z) < 0.80) return;
      if (distToSegment(x, z, -4.45, -42.80, -5.05, -49.5) < 4.4) return;
      if (Math.hypot(x + 8.0, z + 43.0) < 11.2) return;
      if (Math.hypot(x - LANDMARKS.belvedere.pos[0], z - LANDMARKS.belvedere.pos[2]) < 9.5) return;
      if (Math.hypot(x - LANDMARKS.fountain.pos[0], z - LANDMARKS.fountain.pos[2]) < 7.5) return;
      const y = getHeight(x, z);
      const quat = new THREE.Quaternion().setFromEuler(
        new THREE.Euler((rand() - 0.5) * 0.04, rand() * Math.PI * 2, (rand() - 0.5) * 0.04)
      );
      const s = (0.88 + rand() * 0.34) * scaleMul;
      const item = {
        pos: new THREE.Vector3(x, y - 0.14, z),
        quat,
        scale: new THREE.Vector3(s, s * (0.95 + rand() * 0.15), s)
      };
      if (rand() < 0.55) cypressATransforms.push(item);
      else cypressBTransforms.push(item);

      treeBases.push({ x, z, scale: s, kind: 'cypress' });
      contactDecalSpecs.push({ x, z, rx: 1.45 * s, rz: 1.45 * s, yaw: rand() * Math.PI, opacity: 0.39 });
    };

    const roadCurve = new THREE.CatmullRomCurve3(
      MAIN_ROAD.map(([x, z]) => new THREE.Vector3(x, 0, z))
    );
    for (let i = 0; i <= 20; i++) {
      const t = i / 20;
      const pt = roadCurve.getPoint(t);
      const tan = roadCurve.getTangent(t);
      const nx = -tan.z;
      const nz = tan.x;
      if (Math.hypot(pt.x + 38, pt.z + 4) < 11) continue;
      for (const side of [-1, 1]) {
        const cx = pt.x + nx * side * 4.75 + (rand() - 0.5) * 0.6;
        const cz = pt.z + nz * side * 4.75 + (rand() - 0.5) * 0.6;
        if (cx > 4 && cx < 32 && cz > 42 && cz < 68) continue;
        if (getRoadMask(cx, cz) < 0.3) addCypress(cx, cz, 0.96);
      }
    }

    const abbeyCurve = new THREE.CatmullRomCurve3(
      ABBEY_PATH.map(([x, z]) => new THREE.Vector3(x, 0, z))
    );
    for (let i = 1; i <= 8; i++) {
      const t = i / 9;
      const pt = abbeyCurve.getPoint(t);
      const tan = abbeyCurve.getTangent(t);
      for (const side of [-1, 1]) {
        addCypress(pt.x - tan.z * side * 4.35, pt.z + tan.x * side * 4.35, 0.92);
      }
    }

    const accentSpots = [
      [48, -42], [52, -46], [67, -30], [69, -40], [64, -46],
      [-62, 48], [-59, 36], [-44, 52], [-26, -56], [10, -58],
      [15, -52], [-22, -62], [32, 12], [28, -4]
    ];
    for (const [ax, az] of accentSpots) addCypress(ax, az, 1.04);

    // Inner-valley gnarled Tuscan Olive Groves (3 distinct asymmetric variants!)
    let olivePlaced = 0;
    for (let i = 0; i < 190 && olivePlaced < 48; i++) {
      const ox = -82 + rand() * 172;
      const oz = -58 + rand() * 140;
      if (getWaterMask(ox, oz) > 0.05 || getRoadMask(ox, oz) > 0.15) continue;
      if (getVineyardMask(ox, oz) > 0.45 || distToAnyWall(ox, oz) < 1.2) continue;
      const y = getHeight(ox, oz);
      const nrm = getNormal(ox, oz);
      if (y < 2.2 || y > 23.0 || nrm.y < 0.80) continue;
      if (Math.hypot(ox + 8, oz + 68) < 25) continue;
      if (Math.hypot(ox - 58, oz + 36) < 15) continue;
      if (Math.hypot(ox + 52, oz - 44) < 12) continue;
      if (Math.hypot(ox - 24, oz - 6) < 12) continue;
      if (Math.hypot(ox - 36, oz - 33) < 13) continue;
      const s = 0.85 + rand() * 0.42;
      const yaw = rand() * Math.PI * 2;
      pushOliveVariant({
        pos: new THREE.Vector3(ox, y - 0.16, oz),
        quat: new THREE.Quaternion().setFromEuler(
          new THREE.Euler((rand() - 0.5) * 0.05, yaw, (rand() - 0.5) * 0.05)
        ),
        scale: new THREE.Vector3(s * (0.94 + rand() * 0.14), s * (0.92 + rand() * 0.16), s * (0.94 + rand() * 0.14))
      });
      olivePlaced++;
      treeBases.push({ x: ox, z: oz, scale: s, kind: 'olive' });
      contactDecalSpecs.push({ x: ox, z: oz, rx: 2.45 * s, rz: 2.45 * s, yaw, opacity: 0.40 });
    }

    // Naturalistic Clustered Mediterranean Foothill Woodland Groves & Ridge-Line Forest Belts:
    // 72 multi-scale grove nuclei across r = 84..338m, each tightly clustering 14-19 overlapping
    // Stone Pines, Tuscan Cypresses & Skirt Olives (~1,150+ foothill trees total) framing the hero vistas!
    const GROVE_TARGET = 72;
    const radialBands = [
      [84, 138],
      [132, 205],
      [198, 275],
      [265, 338]
    ];
    for (let gIdx = 0; gIdx < GROVE_TARGET; gIdx++) {
      const band = radialBands[gIdx % radialBands.length];
      let placedNucleus = null;
      for (let attempt = 0; attempt < 72; attempt++) {
        // Focus ~78% of groves on northern/western/eastern mountain flanks visible in hero vistas (z < 45)
        let ang;
        if (gIdx % 5 !== 4 && attempt < 36) {
          const uArc = (Math.floor(gIdx * 0.8) + 0.15 + rand() * 0.70) / Math.ceil(GROVE_TARGET * 0.8);
          ang = -Math.PI * 1.15 + uArc * (Math.PI * 1.30) + (attempt > 6 ? (rand() - 0.5) * 0.45 : 0);
        } else {
          ang = ((gIdx + 0.15 + rand() * 0.70) / GROVE_TARGET) * Math.PI * 2 + (attempt > 6 ? (rand() - 0.5) * 0.65 : 0);
        }
        const rad = band[0] + rand() * (band[1] - band[0]);
        const gx = Math.cos(ang) * rad;
        const gz = Math.sin(ang) * rad;

        if (Math.hypot(gx + 8, gz + 68) < 30.5) continue;
        if (Math.hypot(gx + 8, gz + 43) < 20.0) continue;
        if (Math.hypot(gx - LANDMARKS.abbey.pos[0], gz - LANDMARKS.abbey.pos[2]) < 18.5) continue;
        if (Math.hypot(gx - LANDMARKS.windmill.pos[0], gz - LANDMARKS.windmill.pos[2]) < 15.0) continue;
        if (distToSegment(gx, gz, -86, -15, -38, -42) < 13.5) continue;
        if (getWaterMask(gx, gz) > 0.05 || getRoadMask(gx, gz) > 0.15) continue;

        const gy = getHeight(gx, gz);
        const gn = getNormal(gx, gz);
        if (gy < 7.2 || gy > 86.0 || gn.y < 0.58) continue;

        let tooClose = false;
        for (const prev of groveNuclei) {
          if (Math.hypot(gx - prev.x, gz - prev.z) < 16.5) {
            tooClose = true;
            break;
          }
        }
        if (tooClose) continue;

        placedNucleus = {
          x: gx,
          z: gz,
          rx: 11.2 + rand() * 8.4,
          rz: 9.0 + rand() * 6.8,
          yaw: rand() * Math.PI * 2,
          treeCount: 15 + Math.floor(rand() * 5) // 15..19 overlapping trees per grove (within 13..19!)
        };
        break;
      }
      if (placedNucleus) groveNuclei.push(placedNucleus);
    }

    for (const g of groveNuclei) {
      const cy = Math.cos(g.yaw);
      const sy = Math.sin(g.yaw);
      let inGrove = 0;
      for (let attempt = 0; attempt < g.treeCount * 6 && inGrove < g.treeCount; attempt++) {
        // Concentrated radial distribution so tree crowns overlap into dense dark Mediterranean copses
        const u = Math.pow(rand(), 0.70);
        const theta = rand() * Math.PI * 2;
        const lx = Math.cos(theta) * u * g.rx;
        const lz = Math.sin(theta) * u * g.rz;
        const px = g.x + lx * cy - lz * sy;
        const pz = g.z + lx * sy + lz * cy;

        const rDist = Math.hypot(px, pz);
        if (rDist < 80.0 || rDist > 346.0) continue;
        // Skip unseen rear-horizon trees behind primary southern camera hemisphere
        if (pz > 105.0 && rDist > 142.0) continue;
        if (Math.hypot(px + 8, pz + 68) < 28.5) continue;
        if (Math.hypot(px + 8, pz + 43) < 18.0) continue;
        if (distToSegment(px, pz, -86, -15, -38, -42) < 12.0) continue;
        if (getWaterMask(px, pz) > 0.05 || getRoadMask(px, pz) > 0.15) continue;
        if (getVineyardMask(px, pz) > 0.25 || getLavenderMask(px, pz) > 0.25) continue;
        if (distToAnyWall(px, pz) < 1.2) continue;

        // De-duplicate triple-stacked trees inside groves (4.1m spacing keeps 100% lush canopy with half the overdraw!)
        let crowded = false;
        for (let ti = Math.max(0, treeBases.length - 48); ti < treeBases.length; ti++) {
          if (Math.hypot(px - treeBases[ti].x, pz - treeBases[ti].z) < 4.1) {
            crowded = true;
            break;
          }
        }
        if (crowded) continue;

        const y = getHeight(px, pz);
        const nrm = getNormal(px, pz);
        if (y < 6.8 || y > 90.0 || nrm.y < 0.55) continue;

        inGrove++;
        // Taller dominant canopy near grove center, gracefully tapering multi-scale skirt at copse edge
        const crownHierarchy = (1.15 - u * 0.28) * 1.10;
        const yaw = rand() * Math.PI * 2;
        const quat = new THREE.Quaternion().setFromEuler(
          new THREE.Euler((rand() - 0.5) * 0.05, yaw, (rand() - 0.5) * 0.05)
        );
        const slopeSink = 0.24 + (1.0 - nrm.y) * 0.92;

        const spRoll = rand();
        if (u > 0.50 && y < 48.0 && rDist < 205.0 && spRoll < 0.32) {
          // Sunlit lower grove-edge gnarled Olive trees forming a billowy woodland skirt
          const s = (0.86 + rand() * 0.38) * crownHierarchy;
          pushOliveVariant({
            pos: new THREE.Vector3(px, y - slopeSink * 0.75, pz),
            quat,
            scale: new THREE.Vector3(s * (0.94 + rand() * 0.14), s * (0.92 + rand() * 0.16), s * (0.94 + rand() * 0.14))
          });
          treeBases.push({ x: px, z: pz, scale: s, kind: 'olive' });
          contactDecalSpecs.push({
            x: px,
            z: pz,
            rx: 2.35 * s,
            rz: 2.35 * s,
            yaw,
            opacity: rDist > 185.0 ? 0.43 : 0.39
          });
        } else if (spRoll < (u < 0.65 ? 0.28 : 0.22)) {
          // Dark Tuscan Cypress spires punctuating the pine copse
          const s = (0.90 + rand() * 0.42) * crownHierarchy;
          const item = {
            pos: new THREE.Vector3(px, y - slopeSink * 0.8, pz),
            quat,
            scale: new THREE.Vector3(s, s * (0.94 + rand() * 0.16), s)
          };
          if (rand() < 0.58) cypressATransforms.push(item);
          else cypressBTransforms.push(item);
          if (rDist < 265.0) {
            treeBases.push({ x: px, z: pz, scale: s, kind: 'cypress' });
          }
          contactDecalSpecs.push({
            x: px,
            z: pz,
            rx: 1.55 * s,
            rz: 1.55 * s,
            yaw,
            opacity: rDist > 185.0 ? 0.43 : 0.38
          });
        } else {
          // Overlapping Multi-Variant Umbrella Stone Pines forming dense dark woodland canopy
          const s = (0.92 + rand() * 0.56) * crownHierarchy;
          pushPineVariant({
            pos: new THREE.Vector3(px, y - slopeSink, pz),
            quat,
            scale: new THREE.Vector3(s * (0.92 + rand() * 0.18), s * (0.90 + rand() * 0.20), s * (0.92 + rand() * 0.18))
          });
          if (u > 0.32 && rDist < 265.0) {
            treeBases.push({ x: px, z: pz, scale: s, kind: 'pine' });
          }
          contactDecalSpecs.push({
            x: px,
            z: pz,
            rx: 2.65 * s,
            rz: 2.65 * s,
            yaw,
            opacity: rDist > 185.0 ? 0.45 : 0.37
          });
        }
      }
    }

    const splitByShadowRange = (arr) => {
      const near = [];
      const far = [];
      for (let i = 0; i < arr.length; i++) {
        const p = arr[i].pos;
        if (Math.abs(p.x) <= 198.0 && Math.abs(p.z) <= 198.0) near.push(arr[i]);
        else far.push(arr[i]);
      }
      return [near, far];
    };

    if (templates.cypress_a) {
      const [near, far] = splitByShadowRange(cypressATransforms);
      const r1 = buildInstancedFromTemplate(scene, templates.cypress_a, near, sharedSunUniforms, { windSway: 0.042, castShadow: true });
      const r2 = buildInstancedFromTemplate(scene, templates.cypress_a, far, sharedSunUniforms, { windSway: 0.042, castShadow: false });
      animated.swayUniforms.push(...r1.swayUniforms, ...r2.swayUniforms);
    }
    if (templates.cypress_b) {
      const [near, far] = splitByShadowRange(cypressBTransforms);
      const r1 = buildInstancedFromTemplate(scene, templates.cypress_b, near, sharedSunUniforms, { windSway: 0.048, castShadow: true });
      const r2 = buildInstancedFromTemplate(scene, templates.cypress_b, far, sharedSunUniforms, { windSway: 0.048, castShadow: false });
      animated.swayUniforms.push(...r1.swayUniforms, ...r2.swayUniforms);
    }
    if (templates.olive_tree) {
      const r = buildInstancedFromTemplate(scene, templates.olive_tree, oliveATransforms, sharedSunUniforms, { windSway: 0.042 });
      animated.swayUniforms.push(...r.swayUniforms);
    }
    if (templates.olive_tree_b) {
      const r = buildInstancedFromTemplate(scene, templates.olive_tree_b, oliveBTransforms, sharedSunUniforms, { windSway: 0.044 });
      animated.swayUniforms.push(...r.swayUniforms);
    }
    if (templates.olive_tree_c) {
      const r = buildInstancedFromTemplate(scene, templates.olive_tree_c, oliveCTransforms, sharedSunUniforms, { windSway: 0.040 });
      animated.swayUniforms.push(...r.swayUniforms);
    }
    if (templates.pine_tree) {
      const [near, far] = splitByShadowRange(pineATransforms);
      const r1 = buildInstancedFromTemplate(scene, templates.pine_tree, near, sharedSunUniforms, { windSway: 0.036, castShadow: true });
      const r2 = buildInstancedFromTemplate(scene, templates.pine_tree, far, sharedSunUniforms, { windSway: 0.036, castShadow: false });
      animated.swayUniforms.push(...r1.swayUniforms, ...r2.swayUniforms);
    }
    if (templates.pine_tree_b) {
      const [near, far] = splitByShadowRange(pineBTransforms);
      const r1 = buildInstancedFromTemplate(scene, templates.pine_tree_b, near, sharedSunUniforms, { windSway: 0.038, castShadow: true });
      const r2 = buildInstancedFromTemplate(scene, templates.pine_tree_b, far, sharedSunUniforms, { windSway: 0.038, castShadow: false });
      animated.swayUniforms.push(...r1.swayUniforms, ...r2.swayUniforms);
    }

    // 5b. 2,200 Instanced Mediterranean Maquis / Boxwood / Wild-Rosemary Undergrowth Shrubs
    const maquis = createMaquisUndergrowth(scene, sharedSunUniforms, maxAniso, {
      treeBases,
      groveNuclei,
      wallPolylines
    });
    animated.swayUniforms.push(maquis.swayUniform);
  }

  // Helper lifting props cleanly onto dressed-flagstone courtyard aprons or Belvedere's stepped marble plinth
  const parterreDeckTopY = 2.85;
  if (belvedereObj) belvedereObj.position.y = parterreDeckTopY - 0.02;
  if (fountainObj) fountainObj.position.y = parterreDeckTopY - 0.02;
  const getPavedPropY = (px, pz) => {
    const baseBelvY = parterreDeckTopY - 0.02;
    const dBelv = Math.hypot(px - LANDMARKS.belvedere.pos[0], pz - LANDMARKS.belvedere.pos[2]);
    if (dBelv < 3.78) return baseBelvY + 0.60;
    if (dBelv < 4.08) return baseBelvY + 0.40;
    if (dBelv < 4.38) return baseBelvY + 0.20;
    if (Math.hypot((px - 21.6) / 8.45, (pz - 5.85) / 6.45) < 1.0) return parterreDeckTopY;
    if (Math.hypot((px + 8.0) / 9.75, (pz + 43.0) / 9.75) < 1.0) return 14.34;
    const [vlx, vlz] = toLandmarkLocalXZ(px, pz, LANDMARKS.villa);
    if (Math.abs(vlx) <= 7.9 && vlz >= -4.5 && vlz <= 6.1) return getSmoothedCourtyardHeight(px, pz);
    const [alx, alz] = toLandmarkLocalXZ(px, pz, LANDMARKS.abbey);
    if (Math.abs(alx) <= 7.6 && alz >= -9.7 && alz <= 9.4) return getSmoothedCourtyardHeight(px, pz);
    if (Math.hypot(px - LANDMARKS.windmill.pos[0], pz - LANDMARKS.windmill.pos[2]) <= 5.3) {
      return getSmoothedCourtyardHeight(px, pz);
    }
    return getHeight(px, pz);
  };

  // 6. Ancient Roman Marble Busts on Fluted Pedestals
  for (const bustCfg of ROMAN_BUSTS) {
    const key = bustCfg.variant === 1 && templates.roman_bust_b ? 'roman_bust_b' : 'roman_bust_a';
    const y = getPavedPropY(bustCfg.x, bustCfg.z);
    placeHero(key, [bustCfg.x, y, bustCfg.z], bustCfg.rotY, 1.0);
    contactDecalSpecs.push({
      x: bustCfg.x,
      z: bustCfg.z,
      rx: 0.96,
      rz: 0.96,
      yaw: bustCfg.rotY,
      opacity: 0.40
    });
  }

  // 7. 5 Ornate Drifting Hot Air Balloons
  if (templates.hot_air_balloon) {
    BALLOONS.forEach((bCfg, idx) => {
      const balloon = templates.hot_air_balloon.clone(true);
      const pal = BALLOON_PALETTES[bCfg.palette % BALLOON_PALETTES.length];
      let flameMesh = null;

      balloon.traverse((n) => {
        if (n.isMesh && n.material) {
          const mName = (n.material.name || '').toLowerCase();
          if (mName.includes('balloon_primary')) {
            n.material = n.material.clone();
            n.material.color.setHex(pal.primary);
          } else if (mName.includes('balloon_secondary')) {
            n.material = n.material.clone();
            n.material.color.setHex(pal.secondary);
          } else if (mName.includes('balloon_accent')) {
            n.material = n.material.clone();
            n.material.color.setHex(pal.accent);
          } else if (mName.includes('burner_flame') || /flame/i.test(n.name)) {
            n.material = n.material.clone();
            flameMesh = n;
          }
        }
      });

      balloon.position.set(...bCfg.base);
      balloon.scale.setScalar(bCfg.scale);
      scene.add(balloon);

      animated.balloons.push({ obj: balloon, cfg: bCfg, flameMesh, idx });
    });
  }

  // Conform grazing/walking quadrupeds to meadow hillside pitch & roll (glTF Y-up, +Z forward)
  const applyAnimalSlopePose = (obj, ax, az, yaw, extraY = 0) => {
    const hy = getHeight(ax, az);
    const nrm = getNormal(ax, az);
    const sinY = Math.sin(yaw);
    const cosY = Math.cos(yaw);
    // Project terrain normal onto yawed forward (sinY, 0, cosY) and local +X (cosY, 0, -sinY)
    const fwdDot = nrm.x * sinY + nrm.z * cosY;
    const sideDot = nrm.x * cosY - nrm.z * sinY;
    const pitch = Math.asin(THREE.MathUtils.clamp(fwdDot, -0.32, 0.32)) * 0.78;
    const roll = -Math.asin(THREE.MathUtils.clamp(sideDot, -0.28, 0.28)) * 0.65;
    const slopePlant = -0.015 * (1.0 - nrm.y);

    obj.position.set(ax, hy + slopePlant + extraY, az);
    obj.rotation.order = 'YXZ';
    obj.rotation.set(pitch, yaw, roll);
  };

  // 8. 5 Sculpted White Andalusian Horses (with 4-beat articulated leg pivots & slope conformation)
  if (templates.white_horse) {
    HORSES.forEach((hCfg, idx) => {
      const horse = templates.white_horse.clone(true);
      horse.scale.setScalar(hCfg.scale);
      let headPivot = null;
      let tailPivot = null;
      let legFL = null;
      let legFR = null;
      let legHL = null;
      let legHR = null;
      horse.traverse((n) => {
        if (!headPivot && /PIVOT_HorseHead|HorseHead/i.test(n.name)) headPivot = n;
        if (!tailPivot && /PIVOT_HorseTail|HorseTail/i.test(n.name)) tailPivot = n;
        if (!legFL && /PIVOT_HorseFL/i.test(n.name)) legFL = n;
        if (!legFR && /PIVOT_HorseFR/i.test(n.name)) legFR = n;
        if (!legHL && /PIVOT_HorseHL/i.test(n.name)) legHL = n;
        if (!legHR && /PIVOT_HorseHR/i.test(n.name)) legHR = n;
      });

      const isWalking = hCfg.walkRadius > 0.1;
      const initX = isWalking ? hCfg.x + Math.cos(hCfg.phase) * hCfg.walkRadius : hCfg.x;
      const initZ = isWalking ? hCfg.z + Math.sin(hCfg.phase) * hCfg.walkRadius * 0.72 : hCfg.z;
      const initYaw = isWalking
        ? Math.atan2(-Math.sin(hCfg.phase) * hCfg.walkRadius, Math.cos(hCfg.phase) * hCfg.walkRadius * 0.72)
        : hCfg.rotY;

      applyAnimalSlopePose(horse, initX, initZ, initYaw, 0);

      // Relaxed asymmetric grazing stance for stationary pasture horses (negative rotX = forward protraction)
      const stanceLead = idx % 2 === 0 ? 1 : -1;
      const grazeStance = {
        fl: stanceLead > 0 ? -0.075 : 0.045,
        fr: stanceLead > 0 ? 0.045 : -0.075,
        hl: stanceLead > 0 ? 0.035 : -0.065,
        hr: stanceLead > 0 ? -0.065 : 0.035
      };
      if (!isWalking) {
        if (legFL) legFL.rotation.x = grazeStance.fl;
        if (legFR) legFR.rotation.x = grazeStance.fr;
        if (legHL) legHL.rotation.x = grazeStance.hl;
        if (legHR) legHR.rotation.x = grazeStance.hr;
      }

      scene.add(horse);

      const decalIdx = contactDecalSpecs.length;
      contactDecalSpecs.push({
        x: initX,
        z: initZ,
        rx: 0.94 * hCfg.scale,
        rz: 1.65 * hCfg.scale,
        yaw: initYaw,
        opacity: 0.39,
        seed: 0.25 + idx * 0.17
      });

      animated.horses.push({
        obj: horse,
        cfg: hCfg,
        headPivot,
        tailPivot,
        legFL,
        legFR,
        legHL,
        legHR,
        grazeStance,
        prevX: initX,
        prevZ: initZ,
        gaitPhase: hCfg.phase * 2.1,
        baseHeadRotX: headPivot ? headPivot.rotation.x : 0,
        baseTailRotX: tailPivot ? tailPivot.rotation.x : 0,
        baseTailRotZ: tailPivot ? tailPivot.rotation.z : 0,
        decalIdx,
        idx
      });
    });
  }

  // 9. 18 Woolly Grazing Sheep (conformed to hillside meadow pitch & roll)
  if (templates.sheep) {
    SHEEP.forEach((sCfg, idx) => {
      const sheep = templates.sheep.clone(true);
      sheep.scale.setScalar(sCfg.scale);
      let headPivot = null;
      sheep.traverse((n) => {
        if (!headPivot && /PIVOT_SheepHead|SheepHead/i.test(n.name)) headPivot = n;
      });
      applyAnimalSlopePose(sheep, sCfg.x, sCfg.z, sCfg.rotY, 0);
      scene.add(sheep);

      contactDecalSpecs.push({
        x: sCfg.x,
        z: sCfg.z,
        rx: 0.58 * sCfg.scale,
        rz: 0.88 * sCfg.scale,
        yaw: sCfg.rotY,
        opacity: 0.38
      });

      animated.sheep.push({
        obj: sheep,
        cfg: sCfg,
        headPivot,
        baseHeadRotX: headPivot ? headPivot.rotation.x : 0,
        phase: idx * 1.37
      });
    });
  }

  // 10. Western Props: Wine Carts, Stacked Oak Barrels, Garden Lamps & Marble Benches
  const wineCartSpots = [
    [-44.5, 42.5, 0.95, 1.0],
    [-11.5, 50.5, -0.55, 0.95]
  ];
  for (const [cx, cz, ry, sc] of wineCartSpots) {
    if (templates.wine_cart) {
      placeHero('wine_cart', [cx, getPavedPropY(cx, cz), cz], ry, sc);
    }
    contactDecalSpecs.push({
      x: cx,
      z: cz,
      rx: 1.48 * sc,
      rz: 2.15 * sc,
      yaw: ry,
      opacity: 0.42
    });
  }

  const barrelSpots = [
    [-47.2, 39.8, 0.2], [-46.3, 39.5, 1.1], [-46.8, 40.5, 2.0],
    [-56.5, 40.2, 0.5], [-55.7, 39.8, 1.7],
    [-9.0, 44.2, 0.4], [-8.2, 44.5, 1.4], [-36.2, 31.8, 0.8]
  ];
  for (const [bx, bz, rot] of barrelSpots) {
    contactDecalSpecs.push({ x: bx, z: bz, rx: 0.82, rz: 0.82, yaw: rot, opacity: 0.42 });
  }
  if (templates.oak_barrel) {
    const bTransforms = barrelSpots.map(([bx, bz, rot]) => ({
      pos: new THREE.Vector3(bx, getPavedPropY(bx, bz), bz),
      quat: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), rot),
      scale: new THREE.Vector3(1, 1, 1)
    }));
    buildInstancedFromTemplate(scene, templates.oak_barrel, bTransforms, sharedSunUniforms);
  }

  const benchSpots = [
    [21.2, 3.0, -2.35],
    [21.5, 9.2, -0.85],
    [-14.2, -41.2, 0.22],
    [-1.8, -41.2, -0.22],
    [-23.5, 44.6, -0.42]
  ];
  for (const [bx, bz, ry] of benchSpots) {
    if (templates.stone_bench) {
      placeHero('stone_bench', [bx, getPavedPropY(bx, bz), bz], ry, 1.0);
    }
    contactDecalSpecs.push({ x: bx, z: bz, rx: 1.16, rz: 0.72, yaw: ry, opacity: 0.38 });
  }

  // Garden lamps separated cleanly (> 2.5m) from all ROMAN_BUSTS silhouettes & sightlines
  const lampSpots = [
    [-7.2, 47.0], [-19.2, 41.9], [-34.2, 35.8],
    [-33.0, -2.5], [-43.0, -5.5],
    [15.8, 8.2], [19.4, 2.4], [26.8, 1.5],
    [-14.1, -44.2], [2.4, -44.2],
    [-45.5, 45.5], [49.8, -26.8]
  ];
  for (let i = 0; i < lampSpots.length; i++) {
    const [lx, lz] = lampSpots[i];
    contactDecalSpecs.push({ x: lx, z: lz, rx: 0.74, rz: 0.74, yaw: i * 0.8, opacity: 0.39 });
  }
  if (templates.garden_lamp) {
    const lampTransforms = lampSpots.map(([lx, lz], i) => ({
      pos: new THREE.Vector3(lx, getPavedPropY(lx, lz), lz),
      quat: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), i * 0.8),
      scale: new THREE.Vector3(1, 1, 1)
    }));
    buildInstancedFromTemplate(scene, templates.garden_lamp, lampTransforms, sharedSunUniforms);
  }

  // 11. Single InstancedMesh of Terrain-Conforming Soft Ground Contact-Shadow AO Decals
  const contactDecals = createContactAODecals(scene, contactDecalSpecs, sharedSunUniforms);

  // Warm dusk/night architectural lighting
  const warmLightPositions = [
    { pos: [-8, 30.0, -58], color: 0xffbc6e, maxInt: 45, dist: 52 },
    { pos: [-8, 17.5, -43], color: 0xffb056, maxInt: 20, dist: 28 },
    { pos: [-22, 9.6, 41], color: 0xffb052, maxInt: 18, dist: 26 },
    { pos: [21.5, 5.2, 6.0], color: 0xffbe72, maxInt: 20, dist: 28 },
    { pos: [-49, 14.0, 42], color: 0xffac4c, maxInt: 22, dist: 30 },
    { pos: [55, 22.0, -34], color: 0xffb662, maxInt: 26, dist: 36 }
  ];
  for (const cfg of warmLightPositions) {
    const pl = new THREE.PointLight(cfg.color, 0, cfg.dist, 1.6);
    pl.position.set(...cfg.pos);
    scene.add(pl);
    animated.nightLights.push({ light: pl, maxInt: cfg.maxInt });
  }

  function update(skyState, elapsed, dt, windStrength = 0.5) {
    const nightGlow = skyState?.nightGlow ?? 0.20;
    const nightFactor = skyState?.nightFactor ?? 0.0;
    const sunsetFactor = skyState?.sunsetFactor ?? 0.85;

    if (skyState?.sunDir) sharedSunUniforms.uSunDir.value.copy(skyState.sunDir);
    if (skyState?.sunColor) sharedSunUniforms.uSunColor.value.copy(skyState.sunColor);
    sharedSunUniforms.uDayVis.value = Math.max(0.05, 1.0 - nightFactor * 0.92);

    for (const g of grapeBerryMaterials) {
      g.mat.emissiveIntensity = (0.006 + 0.014 * (1.0 - nightFactor)) * (g.isPurple ? 1.0 : 0.85);
    }

    // Realistic exterior window & leaded stained glass emission:
    // Dark sky-reflecting leaded glass in daylight/sunset (nightFactor ~ 0), glowing warmly with candlelight at dusk/night!
    const windowGlow = Math.pow(Math.max(0, nightFactor), 1.45);
    for (const item of emissiveMaterials) {
      item.mat.emissiveIntensity = item.isStained
        ? 0.025 + windowGlow * 2.55
        : 0.012 + windowGlow * 3.15;
    }
    for (const nl of animated.nightLights) {
      nl.light.intensity = nl.maxInt * Math.pow(Math.max(0, nightFactor), 1.35);
    }

    for (const u of animated.swayUniforms) {
      u.uTime.value = elapsed;
      u.uWind.value = 0.35 + windStrength * 0.95;
    }

    if (animated.windmillBlades) {
      const spinSpeed = 0.42 + windStrength * 0.55;
      animated.windmillBlades.rotation.z += dt * spinSpeed;
    }

    if (animated.abbeyBell) {
      animated.abbeyBell.rotation.z = Math.sin(elapsed * 1.65) * 0.16;
    }

    if (animated.rowboat) {
      const base = LANDMARKS.rowboat.pos;
      animated.rowboat.position.y = base[1] + Math.sin(elapsed * 1.4) * 0.04;
      animated.rowboat.rotation.z = Math.sin(elapsed * 1.1 + 0.6) * 0.028;
      animated.rowboat.rotation.x = Math.cos(elapsed * 1.3) * 0.018;
    }

    for (const b of animated.balloons) {
      const { base, ampY, driftR, speed, phase } = b.cfg;
      const t = elapsed * speed + phase;
      b.obj.position.x = base[0] + Math.cos(t) * driftR;
      b.obj.position.z = base[2] + Math.sin(t * 0.75) * driftR * 0.8;
      b.obj.position.y = base[1] + Math.sin(t * 1.6 + phase) * ampY;
      b.obj.rotation.y = t * 0.22;
      b.obj.rotation.z = Math.sin(t * 1.9) * 0.022 * (0.5 + windStrength);

      if (b.flameMesh && b.flameMesh.material) {
        const pulse = Math.max(0, Math.sin(elapsed * 0.85 + b.idx * 2.1));
        const firing = Math.pow(pulse, 4.0);
        b.flameMesh.material.emissiveIntensity = 1.6 + firing * 9.0 + nightGlow * 2.4;
        const s = 0.72 + firing * 0.52;
        b.flameMesh.scale.set(s, 0.75 + firing * 0.72, s);
      }
    }

    const legSwingCurve = (p, amp) => -Math.sin(p) * amp - Math.sin(2.0 * p) * (amp * 0.14);

    for (const h of animated.horses) {
      const { x, z, walkRadius, walkSpeed, phase, grazing, scale } = h.cfg;
      if (walkRadius > 0.1) {
        // Gentle meadow walk pace calibrated so 4-beat stride cycle matches exact ground travel
        const effWalkSpeed = walkSpeed * 2.35;
        const ang = elapsed * effWalkSpeed + phase;
        const hx = x + Math.cos(ang) * walkRadius;
        const hz = z + Math.sin(ang) * walkRadius * 0.72;
        const dx = -Math.sin(ang) * walkRadius;
        const dz = Math.cos(ang) * walkRadius * 0.72;
        const v = Math.hypot(dx, dz) * effWalkSpeed;

        // Zero-foot-sliding stride length matched to ~0.96m leg pivot height & ±0.245 rad stance sweep
        const swingAmp = 0.245;
        const strideLen = 0.86 * scale;
        const stepDist = Math.hypot(hx - h.prevX, hz - h.prevZ);
        if (stepDist > 0.0 && stepDist < 1.2) {
          h.gaitPhase = (h.gaitPhase + (stepDist / strideLen) * Math.PI * 2.0) % (Math.PI * 200.0);
        } else if (stepDist >= 1.2) {
          h.gaitPhase = ((elapsed * v / strideLen) * Math.PI * 2.0 + phase * 2.1) % (Math.PI * 200.0);
        }
        h.prevX = hx;
        h.prevZ = hz;

        const gp = h.gaitPhase;
        // Authentic 4-beat lateral equine walk sequence: HL (0) -> FL (0.5π) -> HR (π) -> FR (1.5π)
        if (h.legHL) h.legHL.rotation.x = legSwingCurve(gp, swingAmp * 0.96);
        if (h.legFL) h.legFL.rotation.x = legSwingCurve(gp - Math.PI * 0.5, swingAmp);
        if (h.legHR) h.legHR.rotation.x = legSwingCurve(gp - Math.PI, swingAmp * 0.96);
        if (h.legFR) h.legFR.rotation.x = legSwingCurve(gp - Math.PI * 1.5, swingAmp);

        // Subtle double-frequency torso vault (~0.022m) so hooves plant cleanly without sinking
        const strideBob = (0.5 - 0.5 * Math.cos(gp * 2.0)) * 0.022 * scale;
        const yaw = Math.atan2(dx, dz);
        applyAnimalSlopePose(h.obj, hx, hz, yaw, strideBob);

        if (contactDecals && typeof h.decalIdx === 'number') {
          contactDecals.updateDecal(
            h.decalIdx,
            hx,
            hz,
            0.94 * scale,
            1.65 * scale,
            yaw,
            0.39,
            0.25 + h.idx * 0.17
          );
        }
        if (h.headPivot) {
          // Rhythmic 2-beat equine head-and-neck balance nod per stride cycle
          h.headPivot.rotation.x = h.baseHeadRotX + 0.06 + Math.sin(gp * 2.0 - 0.55) * 0.068;
        }
        if (h.tailPivot) {
          h.tailPivot.rotation.z =
            h.baseTailRotZ + Math.sin(gp + 0.4) * 0.13 + Math.sin(elapsed * 2.1 + h.idx * 1.7) * 0.06;
          h.tailPivot.rotation.x = h.baseTailRotX + 0.07 + Math.sin(gp * 2.0 + 0.5) * 0.042;
        }
      } else {
        // Stationary grazing horse: relaxed asymmetric split stance + subtle breathing weight shift
        const weightShift = Math.sin(elapsed * 0.48 + phase + h.idx) * 0.012;
        if (h.legFL) h.legFL.rotation.x = h.grazeStance.fl + weightShift;
        if (h.legFR) h.legFR.rotation.x = h.grazeStance.fr - weightShift;
        if (h.legHL) h.legHL.rotation.x = h.grazeStance.hl - weightShift * 0.75;
        if (h.legHR) h.legHR.rotation.x = h.grazeStance.hr + weightShift * 0.75;

        if (h.headPivot) {
          const grazeCycle = Math.sin(elapsed * 0.55 + phase);
          const dip = grazeCycle > -0.2 ? 0.42 + Math.sin(elapsed * 2.6 + phase) * 0.05 : 0.06;
          h.headPivot.rotation.x = h.baseHeadRotX + (grazing ? dip : 0.1);
        }
        if (h.tailPivot) {
          h.tailPivot.rotation.z = h.baseTailRotZ + Math.sin(elapsed * 2.4 + h.idx * 1.7) * 0.18;
          h.tailPivot.rotation.x = h.baseTailRotX + Math.sin(elapsed * 1.3 + h.idx) * 0.025;
        }
      }
    }

    for (const s of animated.sheep) {
      if (s.headPivot) {
        const dip = 0.25 + Math.max(0, Math.sin(elapsed * 0.7 + s.phase)) * 0.28
                  + Math.sin(elapsed * 4.2 + s.phase) * 0.03;
        s.headPivot.rotation.x = s.baseHeadRotX + dip;
      }
    }
  }

  return {
    templates,
    villaChimneyWorldPos,
    animated,
    update
  };
}
