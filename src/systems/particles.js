// Living Atmospheric Particles & Boids for Arcadia Valley:
//   1) 32 Animated White Doves (InstancedMesh + custom GLSL vertex wing-flapping + organic thermal orbits)
//   2) 120 Fluttering 3D Tuscan Meadow Butterflies (3 Mediterranean species, diurnal floral hovering)
//   3) 750 Golden Sunset Pollen -> Starry Night Emerald-Gold Fireflies (Points + soft radial GLSL glow)
//   4) Winery Villa & Romantic Castle Keep Hearth Chimney Smoke (curling translucent sunlit wisps)
//   5) Waterfall Plunge Mist (billowing sun-tinted mist rising from LANDMARKS.waterfall.bottom)

import * as THREE from 'three';
import { LANDMARKS } from '../world/layout.js';
import {
  getHeight,
  getWaterMask,
  getLavenderMask,
  getVineyardMask,
  PERGOLA_PATH,
  WATER_Y,
  smoothstep
} from '../world/terrainMath.js';

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

// Deterministic seeded PRNG for repeatable poetic distribution
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function parseSkyInfo(skyState) {
  const sunDir = new THREE.Vector3(-0.65, 0.28, -0.7).normalize();
  const sunColor = new THREE.Color(0xffc97a);
  const ambientColor = new THREE.Color(0x9cb4d6);
  const fogColor = new THREE.Color(0xe8c49a);

  if (!skyState) {
    return { dayFactor: 0.72, nightFactor: 0.14, sunsetFactor: 0.85, sunDir, sunColor, ambientColor, fogColor };
  }

  const sDir = skyState.sunDir || skyState.sunDirection || skyState.sunPosition;
  if (sDir && typeof sDir.x === 'number') {
    sunDir.set(sDir.x, sDir.y, sDir.z).normalize();
  }
  if (skyState.sunColor) {
    sunColor.set(skyState.sunColor);
  }
  if (skyState.ambientColor || skyState.hemiSkyColor) {
    ambientColor.set(skyState.ambientColor || skyState.hemiSkyColor);
  }
  if (skyState.fogColor) {
    fogColor.set(skyState.fogColor);
  }

  const hour = typeof skyState.timeOfDay === 'number'
    ? skyState.timeOfDay
    : (typeof skyState.hour === 'number'
      ? skyState.hour
      : (typeof skyState.time === 'number' ? skyState.time : null));

  let dayFactor;
  if (typeof skyState.dayFactor === 'number') {
    dayFactor = clamp(skyState.dayFactor, 0, 1);
  } else if (typeof skyState.dayAmount === 'number') {
    dayFactor = clamp(skyState.dayAmount, 0, 1);
  } else if (sDir) {
    dayFactor = smoothstep(-0.08, 0.28, sunDir.y);
  } else if (hour !== null) {
    const h = ((hour % 24) + 24) % 24;
    dayFactor = smoothstep(5.2, 7.2, h) * (1.0 - smoothstep(18.0, 20.2, h));
  } else {
    dayFactor = 0.75;
  }

  let nightFactor;
  if (typeof skyState.nightFactor === 'number') {
    nightFactor = clamp(skyState.nightFactor, 0, 1);
  } else if (typeof skyState.nightAmount === 'number') {
    nightFactor = clamp(skyState.nightAmount, 0, 1);
  } else if (typeof skyState.starOpacity === 'number') {
    nightFactor = clamp(skyState.starOpacity, 0, 1);
  } else {
    nightFactor = 1.0 - smoothstep(0.08, 0.55, dayFactor);
  }

  let sunsetFactor;
  if (typeof skyState.sunsetFactor === 'number') {
    sunsetFactor = clamp(skyState.sunsetFactor, 0, 1);
  } else if (typeof skyState.goldenFactor === 'number') {
    sunsetFactor = clamp(skyState.goldenFactor, 0, 1);
  } else if (sDir) {
    sunsetFactor = 1.0 - smoothstep(0.04, 0.42, Math.abs(sunDir.y - 0.12));
  } else if (hour !== null) {
    const h = ((hour % 24) + 24) % 24;
    sunsetFactor = Math.min(1, Math.exp(-Math.pow((h - 6.3) / 1.15, 2)) + Math.exp(-Math.pow((h - 17.8) / 1.35, 2)));
  } else {
    sunsetFactor = 0.7;
  }

  return { dayFactor, nightFactor, sunsetFactor, sunDir, sunColor, ambientColor, fogColor };
}

// ---------------------------------------------------------------------------
// 1. Custom Lightweight Sculpted White Dove Geometry (Body + Tail + Swept Wings)
//    Forward direction is +Z, wingspan along ±X, dorsal up is +Y.
// ---------------------------------------------------------------------------
function buildDoveGeometry() {
  const positions = [];
  const normals = [];
  const wingWeights = [];
  const shades = [];

  const pushTri = (a, b, c, wa, wb, wc, sa, sb, sc) => {
    positions.push(...a, ...b, ...c);
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    normals.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
    wingWeights.push(wa, wb, wc);
    shades.push(sa, sb, sc);
  };

  // Streamlined diamond fuselage (head tip at +0.52, chest at +0.12, tail base at -0.28)
  const beak = [0, 0.05, 0.56];
  const crown = [0, 0.14, 0.24];
  const belly = [0, -0.10, 0.14];
  const chestL = [-0.11, 0.02, 0.12];
  const chestR = [0.11, 0.02, 0.12];
  const tailBase = [0, 0.02, -0.32];

  // Upper & lower front body
  pushTri(beak, chestL, crown, 0, 0, 0, 1.0, 0.94, 1.0);
  pushTri(beak, crown, chestR, 0, 0, 0, 1.0, 1.0, 0.94);
  pushTri(beak, belly, chestL, 0, 0, 0, 0.95, 0.80, 0.88);
  pushTri(beak, chestR, belly, 0, 0, 0, 0.95, 0.88, 0.80);

  // Rear body tapering to tail
  pushTri(crown, chestL, tailBase, 0, 0, 0, 1.0, 0.92, 0.94);
  pushTri(crown, tailBase, chestR, 0, 0, 0, 1.0, 0.94, 0.92);
  pushTri(chestL, belly, tailBase, 0, 0, 0, 0.86, 0.78, 0.85);
  pushTri(belly, chestR, tailBase, 0, 0, 0, 0.78, 0.86, 0.85);

  // Fanned dove tail
  const tailL = [-0.19, 0.03, -0.62];
  const tailC = [0, 0.04, -0.68];
  const tailR = [0.19, 0.03, -0.62];
  pushTri(tailBase, tailL, tailC, 0, 0.08, 0.05, 0.92, 0.98, 1.0);
  pushTri(tailBase, tailC, tailR, 0, 0.05, 0.08, 0.92, 1.0, 0.98);

  // Articulated 2-segment swept wings (inner forearm + outer primary tips)
  for (const s of [-1, 1]) {
    const shF = [s * 0.09, 0.05, 0.22];
    const shB = [s * 0.09, 0.03, -0.14];
    const midF = [s * 0.56, 0.09, 0.14];
    const midB = [s * 0.52, 0.05, -0.22];
    const tipF = [s * 1.08, 0.06, -0.06];
    const tipB = [s * 0.94, 0.03, -0.28];

    if (s > 0) {
      pushTri(shF, shB, midF, 0.05, 0.05, 0.54, 1.0, 0.94, 1.0);
      pushTri(shB, midB, midF, 0.05, 0.50, 0.54, 0.94, 0.95, 1.0);
      pushTri(midF, midB, tipF, 0.54, 0.50, 1.0, 1.0, 0.96, 1.0);
      pushTri(midB, tipB, tipF, 0.50, 0.92, 1.0, 0.95, 0.97, 1.0);
    } else {
      pushTri(shF, midF, shB, 0.05, 0.54, 0.05, 1.0, 1.0, 0.94);
      pushTri(shB, midF, midB, 0.05, 0.54, 0.50, 0.94, 1.0, 0.95);
      pushTri(midF, tipF, midB, 0.54, 1.0, 0.50, 1.0, 1.0, 0.96);
      pushTri(midB, tipF, tipB, 0.50, 1.0, 0.92, 0.95, 1.0, 0.97);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('aWingWeight', new THREE.Float32BufferAttribute(wingWeights, 1));
  geo.setAttribute('aShade', new THREE.Float32BufferAttribute(shades, 1));
  return geo;
}

function createDoveFlock(scene) {
  const COUNT = 32;
  const rand = mulberry32(4109);
  const geo = buildDoveGeometry();

  const phases = new Float32Array(COUNT);
  const flapFreqs = new Float32Array(COUNT);
  const glideBiases = new Float32Array(COUNT);

  for (let i = 0; i < COUNT; i++) {
    phases[i] = rand() * Math.PI * 2;
    flapFreqs[i] = 7.2 + rand() * 2.4;
    glideBiases[i] = rand() * Math.PI * 2;
  }

  geo.setAttribute('aPhase', new THREE.InstancedBufferAttribute(phases, 1));
  geo.setAttribute('aFlapFreq', new THREE.InstancedBufferAttribute(flapFreqs, 1));
  geo.setAttribute('aGlideBias', new THREE.InstancedBufferAttribute(glideBiases, 1));

  const mat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: new THREE.Vector3(-0.6, 0.3, -0.7).normalize() },
      uSunColor: { value: new THREE.Color(0xffcf88) },
      uAmbientColor: { value: new THREE.Color(0x9fb8db) },
      uNightFactor: { value: 0.14 },
      uFogColor: { value: new THREE.Color(0xe6c39b) }
    },
    vertexShader: /* glsl */ `
      attribute float aWingWeight;
      attribute float aShade;
      attribute float aPhase;
      attribute float aFlapFreq;
      attribute float aGlideBias;

      uniform float uTime;
      uniform float uNightFactor;

      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying float vShade;

      void main() {
        vec3 p = position;
        vec3 n = normal;

        // Smooth alternation between energetic wingbeats and serene thermal gliding
        float glideCycle = smoothstep(-0.35, 0.45, sin(uTime * 0.55 + aGlideBias));
        float flapStrength = mix(0.18, 0.72, glideCycle) * mix(1.0, 0.18, uNightFactor);

        // Articulated wingbeat: inner wing leads, wingtip lags slightly for organic feather flex
        float wave = sin(uTime * aFlapFreq + aPhase - aWingWeight * 0.65);
        float angle = wave * flapStrength;

        // Hinge around x = 0 preserving wingspan arc
        float side = sign(p.x);
        float distX = abs(p.x);
        float flex = aWingWeight;
        float lift = sin(angle) * distX * flex;
        float tuck = (1.0 - cos(angle)) * distX * flex * 0.62;

        p.y += lift;
        p.x -= side * tuck;
        // Subtle counter-phase fuselage bob
        p.y -= sin(uTime * aFlapFreq + aPhase) * 0.045 * (1.0 - flex) * flapStrength;

        // Approximate bent wing normal for warm sunlit catchlights
        n = normalize(n + vec3(-side * sin(angle) * flex * 0.65, 0.0, 0.0));

        vec4 worldPos = modelMatrix * instanceMatrix * vec4(p, 1.0);
        mat3 instNormMat = mat3(modelMatrix) * mat3(instanceMatrix);
        vWorldNormal = normalize(instNormMat * n);
        vWorldPos = worldPos.xyz;
        vShade = aShade;

        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uAmbientColor;
      uniform float uNightFactor;
      uniform vec3 uFogColor;

      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying float vShade;

      void main() {
        vec3 N = normalize(vWorldNormal);
        if (!gl_FrontFacing) N = -N;
        vec3 L = normalize(uSunDir);
        vec3 V = normalize(cameraPosition - vWorldPos);

        float ndl = max(dot(N, L), 0.0);
        // Translucent sunlit feather scatter when backlit
        float backScatter = pow(max(dot(-V, L), 0.0), 3.0) * 0.42 * (1.0 - uNightFactor);
        float rim = pow(1.0 - max(dot(N, V), 0.0), 2.2) * 0.35;

        // Warm creamy dove ivory plumage
        vec3 basePlumage = vec3(0.98, 0.96, 0.91) * vShade;
        vec3 dayLight = uAmbientColor * (0.48 + 0.25 * max(N.y, 0.0))
                      + uSunColor * (ndl * 0.95 + backScatter + rim * 0.55);
        vec3 nightLight = vec3(0.24, 0.30, 0.44) * (0.55 + 0.35 * max(N.y, 0.0));
        vec3 color = basePlumage * mix(dayLight, nightLight, uNightFactor);

        // Gentle atmospheric aerial perspective matching valley haze
        float dist = length(cameraPosition - vWorldPos);
        float fogAmt = smoothstep(55.0, 260.0, dist) * 0.58;
        color = mix(color, uFogColor, fogAmt);

        gl_FragColor = vec4(color, 1.0);
      }
    `
  });

  const mesh = new THREE.InstancedMesh(geo, mat, COUNT);
  mesh.frustumCulled = false;
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  scene.add(mesh);

  // Configure 3 graceful flocks circling Lake/Belvedere, Castle Spires, and Abbey Bell Tower
  const flocks = [
    { center: new THREE.Vector3(-2, 22, 6), rx: 32, rz: 24, figure8: true, altSpan: 5.5, roost: new THREE.Vector3(24, 9.5, 5.5) },
    { center: new THREE.Vector3(-8, 41, -64), rx: 25, rz: 20, figure8: false, altSpan: 6.0, roost: new THREE.Vector3(-8, 29.0, -64) },
    { center: new THREE.Vector3(54, 30, -30), rx: 21, rz: 18, figure8: true, altSpan: 4.5, roost: new THREE.Vector3(58, 24.5, -36) }
  ];

  const doves = [];
  for (let i = 0; i < COUNT; i++) {
    const flockIdx = i < 12 ? 0 : (i < 22 ? 1 : 2);
    const f = flocks[flockIdx];
    doves.push({
      flockIdx,
      angle: rand() * Math.PI * 2,
      speed: (0.14 + rand() * 0.09) * (rand() > 0.2 ? 1 : -1),
      radiusMul: 0.72 + rand() * 0.48,
      altOffset: (rand() - 0.5) * f.altSpan * 2,
      bobFreq: 0.35 + rand() * 0.4,
      bobPhase: rand() * Math.PI * 2,
      scale: 0.52 + rand() * 0.24,
      pos: new THREE.Vector3(),
      prevPos: new THREE.Vector3(),
      vel: new THREE.Vector3(0, 0, 1),
      initialized: false
    });
  }

  const dummy = new THREE.Object3D();
  const upVec = new THREE.Vector3(0, 1, 0);
  const lookTarget = new THREE.Vector3();
  const rollAxis = new THREE.Vector3(0, 0, 1);
  const bankQuat = new THREE.Quaternion();

  function update(sky, elapsed, dt, windStrength) {
    mat.uniforms.uTime.value = elapsed;
    mat.uniforms.uSunDir.value.copy(sky.sunDir);
    mat.uniforms.uSunColor.value.copy(sky.sunColor);
    mat.uniforms.uAmbientColor.value.copy(sky.ambientColor);
    mat.uniforms.uNightFactor.value = sky.nightFactor;
    mat.uniforms.uFogColor.value.copy(sky.fogColor);

    const nightRoost = smoothstep(0.45, 0.92, sky.nightFactor);
    const speedMul = 1.0 - nightRoost * 0.68;
    const windDrift = (windStrength - 0.5) * 2.5;

    for (let i = 0; i < COUNT; i++) {
      const d = doves[i];
      const f = flocks[d.flockIdx];
      d.angle += d.speed * speedMul * dt;

      const t = d.angle;
      const rx = f.rx * d.radiusMul * (1.0 - nightRoost * 0.62);
      const rz = f.rz * d.radiusMul * (1.0 - nightRoost * 0.62);

      // Organic figure-8 lemniscate or soaring thermal ellipse
      let ox, oz;
      if (f.figure8) {
        ox = Math.sin(t) * rx;
        oz = Math.sin(t * 2.0) * 0.52 * rz + Math.cos(t) * 0.35 * rz;
      } else {
        ox = Math.cos(t) * rx + Math.sin(t * 2.0 + d.bobPhase) * 3.2;
        oz = Math.sin(t) * rz + Math.cos(t * 1.5) * 2.6;
      }

      const cx = THREE.MathUtils.lerp(f.center.x, f.roost.x, nightRoost);
      const cy = THREE.MathUtils.lerp(f.center.y, f.roost.y, nightRoost);
      const cz = THREE.MathUtils.lerp(f.center.z, f.roost.z, nightRoost);

      const x = cx + ox + Math.sin(elapsed * 0.12 + i) * windDrift;
      const z = cz + oz;
      const groundFloor = Math.max(getHeight(x, z), WATER_Y) + 4.5;
      const rawY = cy + d.altOffset * (1.0 - nightRoost * 0.55) + Math.sin(elapsed * d.bobFreq + d.bobPhase) * 1.85;
      const y = Math.max(groundFloor, rawY);

      if (!d.initialized) {
        d.pos.set(x, y, z);
        d.prevPos.set(x - 0.1, y, z - 0.1);
        d.initialized = true;
      } else {
        d.prevPos.copy(d.pos);
        d.pos.lerp(lookTarget.set(x, y, z), Math.min(1, dt * 3.2));
      }

      d.vel.subVectors(d.pos, d.prevPos);
      if (d.vel.lengthSq() > 1e-6) {
        d.vel.normalize();
      } else {
        d.vel.set(0, 0, 1);
      }

      dummy.position.copy(d.pos);
      lookTarget.copy(d.pos).add(d.vel);
      dummy.up.copy(upVec);
      dummy.lookAt(lookTarget);

      // Graceful banking roll into curved flight path
      const bank = clamp(Math.cos(t) * 0.38 * Math.sign(d.speed), -0.45, 0.45) * (1.0 - nightRoost * 0.7);
      bankQuat.setFromAxisAngle(rollAxis, bank);
      dummy.quaternion.multiply(bankQuat);
      dummy.scale.setScalar(d.scale);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }

    mesh.instanceMatrix.needsUpdate = true;
  }

  return { mesh, update };
}

// ---------------------------------------------------------------------------
// 1B. 120 Fluttering 3D Tuscan Meadow Butterflies (3 Mediterranean Species)
//     4-triangle V-hinged wing geometry + 8.5-12.5 Hz vertex wingbeat +
//     procedural alpha-cutout wing silhouettes (Swallowtail, White, Adonis Blue)
// ---------------------------------------------------------------------------
function buildButterflyGeometry() {
  // Base wingspan = 0.132m (±0.066m), longitudinal chord = 0.112m (-0.058..+0.054m).
  // Per-instance scale (0.84..1.13) yields realistic 0.11m - 0.15m wingspan.
  const halfSpan = 0.066;
  const zRear = -0.058;
  const zFront = 0.054;

  const positions = [];
  const normals = [];
  const uvs = [];
  const sides = [];

  const pushTri = (a, b, c, uva, uvb, uvc, sideVal) => {
    positions.push(...a, ...b, ...c);
    normals.push(0, 1, 0, 0, 1, 0, 0, 1, 0);
    uvs.push(...uva, ...uvb, ...uvc);
    sides.push(sideVal, sideVal, sideVal);
  };

  // Left wing panel (x <= 0, 2 triangles covering left forewing + hindwing)
  const spF = [0.0, 0.0, zFront];
  const spR = [0.0, 0.0, zRear];
  const lTipF = [-halfSpan, 0.0, zFront];
  const lTipR = [-halfSpan, 0.0, zRear];
  pushTri(spF, lTipF, spR, [0.0, 1.0], [1.0, 1.0], [0.0, 0.0], -1.0);
  pushTri(spR, lTipF, lTipR, [0.0, 0.0], [1.0, 1.0], [1.0, 0.0], -1.0);

  // Right wing panel (x >= 0, 2 triangles covering right forewing + hindwing)
  const rTipF = [halfSpan, 0.0, zFront];
  const rTipR = [halfSpan, 0.0, zRear];
  pushTri(spF, spR, rTipF, [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], 1.0);
  pushTri(spR, rTipR, rTipF, [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], 1.0);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aSide', new THREE.Float32BufferAttribute(sides, 1));
  return geo;
}

function createMeadowButterflies(scene) {
  const COUNT = 120;
  const rand = mulberry32(72941);
  const geo = buildButterflyGeometry();

  const phases = new Float32Array(COUNT);
  const flapFreqs = new Float32Array(COUNT);
  const glidePhases = new Float32Array(COUNT);
  const speciesArr = new Float32Array(COUNT);

  for (let i = 0; i < COUNT; i++) {
    phases[i] = rand() * Math.PI * 2.0;
    // 8.5 Hz to 12.5 Hz angular wingbeat frequency (rad/s)
    flapFreqs[i] = (8.5 + rand() * 4.0) * Math.PI * 2.0;
    glidePhases[i] = rand() * Math.PI * 2.0;
    // 0: Scarce/Old World Swallowtail, 1: Tuscan Cabbage White, 2: Adonis Blue
    const spPick = rand();
    speciesArr[i] = spPick < 0.36 ? 0.0 : (spPick < 0.72 ? 1.0 : 2.0);
  }

  geo.setAttribute('aPhase', new THREE.InstancedBufferAttribute(phases, 1));
  geo.setAttribute('aFlapFreq', new THREE.InstancedBufferAttribute(flapFreqs, 1));
  geo.setAttribute('aGlidePhase', new THREE.InstancedBufferAttribute(glidePhases, 1));
  geo.setAttribute('aSpecies', new THREE.InstancedBufferAttribute(speciesArr, 1));

  const mat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    transparent: false,
    depthWrite: true,
    uniforms: {
      uTime: { value: 0 },
      uSunDir: { value: new THREE.Vector3(-0.6, 0.3, -0.7).normalize() },
      uSunColor: { value: new THREE.Color(0xffcf88) },
      uAmbientColor: { value: new THREE.Color(0x9fb8db) },
      uNightFactor: { value: 0.14 },
      uFogColor: { value: new THREE.Color(0xe6c39b) }
    },
    vertexShader: /* glsl */ `
      attribute float aSide;
      attribute float aPhase;
      attribute float aFlapFreq;
      attribute float aGlidePhase;
      attribute float aSpecies;

      uniform float uTime;

      varying vec2 vUv;
      varying float vSpecies;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;

      void main() {
        vec3 p = position;
        float r = abs(p.x);

        // Occasional brief sun-basking gliding pauses modulating rapid 8.5-12.5 Hz flutter
        float glideWave = sin(uTime * 1.45 + aGlidePhase) + 0.45 * sin(uTime * 3.1 + aGlidePhase * 1.7);
        float flapAmp = mix(0.10, 1.0, smoothstep(-0.88, -0.18, glideWave));

        // Slight aero-elastic wingtip phase lag along u = uv.x
        float stroke = sin(uTime * aFlapFreq + aPhase - uv.x * 0.26);
        float theta = mix(0.28, 0.22 + stroke * 0.96, flapAmp);

        // Rotate left (x < 0) and right (x > 0) wings symmetrically around longitudinal z spine
        p.x = aSide * r * cos(theta);
        p.y = r * sin(theta) - stroke * 0.008 * flapAmp;

        vec3 localN = normalize(vec3(-aSide * sin(theta), cos(theta), 0.0));
        vec4 worldPos = modelMatrix * instanceMatrix * vec4(p, 1.0);
        mat3 instNormMat = mat3(modelMatrix) * mat3(instanceMatrix);

        vUv = uv;
        vSpecies = aSpecies;
        vWorldNormal = normalize(instNormMat * localN);
        vWorldPos = worldPos.xyz;

        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uAmbientColor;
      uniform float uNightFactor;
      uniform vec3 uFogColor;

      varying vec2 vUv;
      varying float vSpecies;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;

      void main() {
        float u = vUv.x;
        float v = vUv.y;

        bool isSwallow = (vSpecies < 0.5);
        bool isWhite = (vSpecies >= 0.5 && vSpecies < 1.5);

        // 1. Slender velvet thorax & abdomen along u = 0 centerline
        float bT = clamp((v - 0.18) / 0.60, 0.0, 1.0);
        float bodyW = (0.030 + 0.025 * exp(-pow((bT - 0.72) / 0.22, 2.0))) * sin(bT * 3.14159265);
        float dBody = bodyW - u;

        // 2. Forewing silhouette (swept costal apex + curved outer & posterior margins)
        float uN = clamp(u / 0.93, 0.0, 1.0);
        float fwTop = 0.71 + 0.225 * sin(pow(uN, 0.72) * 1.92);
        float fwBot = 0.46 - 0.035 * sin(clamp(u / 0.76, 0.0, 1.0) * 3.14159265);
        float fwScallop = (isSwallow ? 0.010 : 0.004) * sin(v * 42.0);
        float fwOuter = 0.71 + 0.215 * sin(clamp((v - 0.40) / 0.56, 0.0, 1.0) * 2.15) + fwScallop;
        float dFw = min(min(fwTop - v, v - fwBot), fwOuter - u);

        // 3. Hindwing silhouette (scalloped margin + delicate Swallowtail streamer on species 0)
        float hwTop = 0.52 - 0.05 * smoothstep(0.0, 0.68, u);
        float hwBot = 0.36 - 0.25 * sin(clamp((u - 0.02) / 0.66, 0.0, 1.0) * 2.38);
        float hwScallop = (isSwallow ? 0.022 : 0.008) * sin(v * 48.0);
        float hwOuter = 0.66 * sin(clamp((v - 0.09) / 0.46, 0.0, 1.0) * 2.22) + hwScallop;
        float dHwMain = min(min(hwTop - v, v - hwBot), hwOuter - u);

        float tailAxis = 0.35 + (0.15 - v) * 0.28;
        float tailHalfW = 0.024 * smoothstep(0.035, 0.13, v) * (1.0 - smoothstep(0.14, 0.17, v));
        float dTail = isSwallow ? (tailHalfW - abs(u - tailAxis)) : -1.0;
        float dHw = max(dHwMain, dTail);

        float dWing = max(dFw, dHw);
        if (max(dWing, dBody) < 0.0) discard;

        vec3 N = normalize(vWorldNormal);
        if (!gl_FrontFacing) N = -N;
        vec3 L = normalize(uSunDir);
        vec3 V = normalize(cameraPosition - vWorldPos);

        // Paint 3 authentic Mediterranean butterfly wing patterns
        vec3 wingCol;
        if (dBody > 0.0 && dBody > dWing * 0.25) {
          wingCol = isWhite ? vec3(0.22, 0.22, 0.20) : vec3(0.14, 0.13, 0.12);
        } else if (isSwallow) {
          // 1) Scarce / Old World Swallowtail: creamy-butter yellow + charcoal tiger stripes & scalloped margin
          vec3 creamYellow = mix(vec3(0.96, 0.84, 0.36), vec3(1.0, 0.94, 0.56), smoothstep(0.08, 0.72, u));
          float stripeCoord = (u * 1.18 - (v - 0.52) * 0.42) * 32.0;
          float tigerBar = smoothstep(0.56, 0.86, sin(stripeCoord))
                         * smoothstep(0.47, 0.56, v)
                         * (1.0 - smoothstep(0.76, 0.86, u))
                         * smoothstep(0.52, 0.88, v + u * 0.25);
          float darkMargin = 1.0 - smoothstep(0.018, 0.052, dWing);
          // Cream sub-marginal lunules embedded along the dark scalloped border
          float lunules = smoothstep(0.018, 0.030, dWing) * (1.0 - smoothstep(0.036, 0.050, dWing))
                        * smoothstep(0.25, 0.75, 0.5 + 0.5 * sin(v * 48.0));
          vec3 charcoal = vec3(0.13, 0.11, 0.10);
          wingCol = mix(creamYellow, charcoal, clamp(tigerBar * 0.92 + darkMargin * 0.94, 0.0, 1.0));
          wingCol = mix(wingCol, vec3(1.0, 0.93, 0.54), lunules * 0.85);
          // Tiny cobalt & terracotta anal eyespot on hindwing
          float eyeD = length(vec2(u - 0.20, v - 0.18));
          wingCol = mix(wingCol, vec3(0.84, 0.28, 0.14), 1.0 - smoothstep(0.022, 0.036, eyeD));
          wingCol = mix(wingCol, vec3(0.22, 0.48, 0.92), 1.0 - smoothstep(0.010, 0.020, eyeD));
        } else if (isWhite) {
          // 2) Tuscan Cabbage White / Marbled White: luminous ivory-white + charcoal-tipped forewings
          vec3 ivory = mix(vec3(0.92, 0.91, 0.82), vec3(0.99, 0.98, 0.94), smoothstep(0.05, 0.35, u));
          float apexTip = smoothstep(1.38, 1.50, u * 0.95 + v * 0.92) * step(0.55, v);
          float spot1 = 1.0 - smoothstep(0.024, 0.040, length(vec2(u - 0.52, v - 0.63)));
          float spot2 = 1.0 - smoothstep(0.018, 0.032, length(vec2(u - 0.46, v - 0.52)));
          float veinHint = smoothstep(0.88, 0.99, sin((v - 0.48) * 36.0 - u * 6.0)) * 0.10;
          vec3 tipCharcoal = vec3(0.18, 0.17, 0.16);
          wingCol = ivory * (1.0 - veinHint);
          wingCol = mix(wingCol, tipCharcoal, clamp(apexTip + (spot1 + spot2) * 0.85, 0.0, 1.0));
        } else {
          // 3) Adonis Blue / Tuscan Meadow Blue: iridescent sky-azure + delicate white fringe border
          float irid = pow(1.0 - max(dot(N, V), 0.0), 1.6);
          vec3 rootCobalt = vec3(0.16, 0.44, 0.92);
          vec3 skyAzure = mix(vec3(0.18, 0.64, 0.99), vec3(0.38, 0.82, 1.0), irid);
          wingCol = mix(rootCobalt, skyAzure, smoothstep(0.06, 0.58, u));
          // Dark sub-marginal hairline + crisp snow-white outer cilia fringe
          float subLine = smoothstep(0.012, 0.020, dWing) * (1.0 - smoothstep(0.024, 0.036, dWing));
          float whiteFringe = 1.0 - smoothstep(0.009, 0.018, dWing);
          wingCol = mix(wingCol, vec3(0.12, 0.16, 0.24), subLine * 0.85);
          wingCol = mix(wingCol, vec3(0.98, 0.99, 1.0), whiteFringe);
        }

        // Sunlit wing-scale illumination + warm translucent backlighting when flying against golden sun
        float ndl = max(dot(N, L), 0.0);
        float backScatter = pow(max(dot(-V, L), 0.0), 2.4) * 0.58 * (1.0 - uNightFactor);
        float wrap = 0.35 + 0.65 * ndl;
        vec3 litLight = uAmbientColor * (0.54 + 0.26 * max(N.y, 0.0))
                      + uSunColor * (wrap * 0.96 + backScatter);
        vec3 color = wingCol * litLight;

        float dist = length(cameraPosition - vWorldPos);
        float fogAmt = smoothstep(50.0, 220.0, dist) * 0.55;
        color = mix(color, uFogColor, fogAmt);

        gl_FragColor = vec4(color, 1.0);
      }
    `
  });

  const mesh = new THREE.InstancedMesh(geo, mat, COUNT);
  mesh.frustumCulled = false;
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  scene.add(mesh);

  const pergolaCurve = new THREE.CatmullRomCurve3(
    PERGOLA_PATH.map(([px, pz]) => new THREE.Vector3(px, 0, pz))
  );

  // Sample 120 floral home anchors across the 5 sunlit Mediterranean flower habitats
  const pickHomeAnchor = (idx) => {
    for (let attempt = 0; attempt < 40; attempt++) {
      let x = 0;
      let z = 0;
      if (idx < 30) {
        // 1) Provence Lavender Field (eastern terraced lavender rows around x=62, z=-6)
        x = 46 + rand() * 30;
        z = -22 + rand() * 30;
        if (attempt < 30 && getLavenderMask(x, z) < 0.18) continue;
      } else if (idx < 52) {
        // 2) Belvedere & Fountain Flower Parterre (around Belvedere [24.5, 5.5] & Fountain [18.5, 6.2])
        const ang = rand() * Math.PI * 2.0;
        const rad = 2.4 + rand() * 6.4;
        x = 21.2 + Math.cos(ang) * rad;
        z = 5.8 + Math.sin(ang) * rad * 0.85;
        if (Math.hypot(x - 18.5, z - 6.2) < 2.2) continue;
      } else if (idx < 76) {
        // 3) Sun-Dappled Pergola Promenade (along & flanking PERGOLA_PATH [-10,46] -> [-35,34])
        const pt = pergolaCurve.getPoint(rand());
        const latAng = rand() * Math.PI * 2.0;
        const latR = 0.8 + rand() * 4.4;
        x = pt.x + Math.cos(latAng) * latR;
        z = pt.z + Math.sin(latAng) * latR;
      } else if (idx < 98) {
        // 4) Villa Vineyard Terraces & Sunny Herb Courtyard (around x=-58..-24, z=30..60)
        x = -62 + rand() * 38;
        z = 30 + rand() * 28;
        if (attempt < 28 && getVineyardMask(x, z) < 0.22 && Math.hypot(x + 48, z - 42) > 9.5) continue;
      } else {
        // 5) Abbey Wildflower Meadow & Sunlit Pasture Slopes (between Abbey & eastern meadow)
        x = 30 + rand() * 26;
        z = -26 + rand() * 54;
        if (Math.hypot(x - 58, z + 36) < 12.5) continue;
      }

      if (getWaterMask(x, z) > 0.04) continue;
      if (getHeight(x, z) < WATER_Y + 0.45) continue;
      return { x, z };
    }
    return { x: 22.0 + (rand() - 0.5) * 4.0, z: 6.0 + (rand() - 0.5) * 4.0 };
  };

  const butterflies = [];
  for (let i = 0; i < COUNT; i++) {
    const home = pickHomeAnchor(i);
    butterflies.push({
      homeX: home.x,
      homeZ: home.z,
      radX: 1.05 + rand() * 2.35,
      radZ: 0.95 + rand() * 2.15,
      freqX: (0.42 + rand() * 0.46) * (rand() > 0.5 ? 1 : -1),
      freqZ: (0.38 + rand() * 0.44) * (rand() > 0.5 ? 1 : -1),
      phaseX: rand() * Math.PI * 2.0,
      phaseZ: rand() * Math.PI * 2.0,
      altBase: 0.44 + rand() * 0.52,
      altAmp: 0.22 + rand() * 0.42,
      bobFreq: 0.95 + rand() * 1.15,
      bobPhase: rand() * Math.PI * 2.0,
      // 0.84..1.13 of 0.132m base span -> exact 0.111m..0.149m wingspan
      baseScale: 0.84 + rand() * 0.29,
      pos: new THREE.Vector3(),
      prevPos: new THREE.Vector3(),
      vel: new THREE.Vector3(0, 0, 1),
      initialized: false
    });
  }

  const dummy = new THREE.Object3D();
  const upVec = new THREE.Vector3(0, 1, 0);
  const targetPos = new THREE.Vector3();
  const lookTarget = new THREE.Vector3();
  const rawVel = new THREE.Vector3();
  const rollAxis = new THREE.Vector3(0, 0, 1);
  const bankQuat = new THREE.Quaternion();

  function update(sky, elapsed, dt, windStrength) {
    // Diurnal visibility: active morning, midday & golden sunset; shrinks away at night when fireflies emerge
    const dayVis = 1.0 - smoothstep(0.18, 0.62, sky.nightFactor);
    if (dayVis <= 0.002) {
      mesh.visible = false;
      return;
    }
    mesh.visible = true;

    mat.uniforms.uTime.value = elapsed;
    mat.uniforms.uSunDir.value.copy(sky.sunDir);
    mat.uniforms.uSunColor.value.copy(sky.sunColor);
    mat.uniforms.uAmbientColor.value.copy(sky.ambientColor);
    mat.uniforms.uNightFactor.value = sky.nightFactor;
    mat.uniforms.uFogColor.value.copy(sky.fogColor);

    const windSway = (windStrength - 0.45) * 0.65;

    for (let i = 0; i < COUNT; i++) {
      const b = butterflies[i];
      const t = elapsed;

      // Lively figure-8 / Lissajous floral hovering trajectory
      const ox =
        Math.sin(t * b.freqX + b.phaseX) * b.radX +
        Math.sin(t * b.freqX * 2.15 + b.phaseZ) * (b.radX * 0.30) +
        Math.sin(t * 0.35 + i) * windSway;
      const oz =
        Math.sin(t * b.freqZ * 2.0 + b.phaseZ) * b.radZ * 0.68 +
        Math.cos(t * b.freqX + b.phaseX) * (b.radZ * 0.45);

      const bx = b.homeX + ox;
      const bz = b.homeZ + oz;
      const groundY = Math.max(getHeight(bx, bz), WATER_Y + 0.10);

      // Strictly 0.38m to 1.85m above local meadow ground during daytime, settling into flowers at dusk
      const rawHover =
        b.altBase +
        (0.5 + 0.5 * Math.sin(t * b.bobFreq + b.bobPhase)) * b.altAmp +
        Math.sin(t * 3.1 + b.phaseX) * 0.08;
      const hoverH = clamp(rawHover, 0.38, 1.85) * (0.28 + 0.72 * dayVis);
      const by = groundY + hoverH;

      targetPos.set(bx, by, bz);
      if (!b.initialized) {
        b.pos.copy(targetPos);
        b.prevPos.set(bx - 0.05, by, bz - 0.05);
        b.initialized = true;
      } else {
        b.prevPos.copy(b.pos);
        b.pos.lerp(targetPos, Math.min(1.0, dt * 6.5));
      }

      rawVel.subVectors(b.pos, b.prevPos);
      if (rawVel.lengthSq() > 1e-8) {
        rawVel.y *= 0.45; // Keep body pitch natural while climbing between flower heads
        rawVel.normalize();
        b.vel.lerp(rawVel, Math.min(1.0, dt * 8.0)).normalize();
      }

      dummy.position.copy(b.pos);
      lookTarget.copy(b.pos).add(b.vel);
      dummy.up.copy(upVec);
      dummy.lookAt(lookTarget);

      // Gentle banking roll into Lissajous floral turns
      const bank = clamp(Math.cos(t * b.freqX + b.phaseX) * 0.36, -0.42, 0.42);
      bankQuat.setFromAxisAngle(rollAxis, bank);
      dummy.quaternion.multiply(bankQuat);

      dummy.scale.setScalar(b.baseScale * dayVis);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }

    mesh.instanceMatrix.needsUpdate = true;
  }

  return { mesh, update };
}

// ---------------------------------------------------------------------------
// 2. 750 Golden Sunset Pollen & Starry Night Emerald-Gold Fireflies
// ---------------------------------------------------------------------------
function createPollenAndFireflies(scene) {
  const COUNT = 750;
  const rand = mulberry32(8217);

  const positions = new Float32Array(COUNT * 3);
  const phases = new Float32Array(COUNT);
  const scales = new Float32Array(COUNT);
  const drifts = new Float32Array(COUNT * 3);
  const fireflyZones = new Float32Array(COUNT);

  for (let i = 0; i < COUNT; i++) {
    let x, z, hOffset, zoneWeight;
    const pick = rand();

    if (pick < 0.30) {
      // Mirror Lake shoreline & Belvedere garden
      const ang = rand() * Math.PI * 2;
      const rad = 16 + rand() * 24;
      x = -4 + Math.cos(ang) * rad * 1.15;
      z = 7 + Math.sin(ang) * rad * 0.85;
      hOffset = 0.55 + rand() * 5.2;
      zoneWeight = 1.0;
    } else if (pick < 0.55) {
      // Sunlit eastern grazing meadow & cypress slopes
      x = 16 + rand() * 44;
      z = 14 + rand() * 34;
      hOffset = 0.45 + rand() * 4.5;
      zoneWeight = 1.0;
    } else if (pick < 0.75) {
      // Lavender fields & windmill slope
      x = 46 + rand() * 34;
      z = -18 + rand() * 38;
      hOffset = 0.4 + rand() * 4.0;
      zoneWeight = 0.95;
    } else if (pick < 0.90) {
      // Grapevine Pergola & terraced vineyards
      x = -52 + rand() * 46;
      z = 26 + rand() * 34;
      hOffset = 0.55 + rand() * 4.6;
      zoneWeight = 0.95;
    } else {
      // Upper valley golden atmospheric motes across foreground vista & castle terrace
      x = -36 + rand() * 82;
      z = -52 + rand() * 124;
      hOffset = 2.0 + rand() * 14.0;
      zoneWeight = 0.45;
    }

    const groundY = Math.max(getHeight(x, z), WATER_Y + 0.15);
    positions[i * 3] = x;
    positions[i * 3 + 1] = groundY + hOffset;
    positions[i * 3 + 2] = z;

    phases[i] = rand() * Math.PI * 2;
    scales[i] = 0.65 + rand() * 1.15;
    drifts[i * 3] = 1.4 + rand() * 3.2;     // X drift amplitude
    drifts[i * 3 + 1] = 0.45 + rand() * 1.25; // Y float amplitude
    drifts[i * 3 + 2] = 1.4 + rand() * 3.2;   // Z drift amplitude
    fireflyZones[i] = zoneWeight;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aPhase', new THREE.BufferAttribute(phases, 1));
  geo.setAttribute('aScale', new THREE.BufferAttribute(scales, 1));
  geo.setAttribute('aDrift', new THREE.BufferAttribute(drifts, 3));
  geo.setAttribute('aZone', new THREE.BufferAttribute(fireflyZones, 1));

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uPixelRatio: { value: typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1 },
      uNightFactor: { value: 0.14 },
      uSunsetFactor: { value: 0.85 },
      uWindStrength: { value: 0.6 }
    },
    vertexShader: /* glsl */ `
      attribute float aPhase;
      attribute float aScale;
      attribute vec3 aDrift;
      attribute float aZone;

      uniform float uTime;
      uniform float uPixelRatio;
      uniform float uNightFactor;
      uniform float uSunsetFactor;
      uniform float uWindStrength;

      varying float vAlpha;
      varying float vNight;
      varying float vHue;

      void main() {
        vec3 p = position;
        float t = uTime;

        // Gentle organic pollen drift by day; low hovering dance as fireflies at night
        float windAmp = mix(0.6 + uWindStrength * 0.75, 0.35, uNightFactor);
        p.x += sin(t * 0.28 + aPhase) * aDrift.x * windAmp
             + cos(t * 0.11 + aPhase * 1.7) * 1.4 * uWindStrength * (1.0 - uNightFactor * 0.7);
        p.z += cos(t * 0.24 + aPhase * 1.3) * aDrift.z * windAmp;

        // Gently settle lower over grass, shore, lavender & pergola at night
        float lowerShift = uNightFactor * aZone * 1.35;
        p.y += sin(t * 0.55 + aPhase * 2.1) * aDrift.y - lowerShift;

        vec4 mvPos = modelViewMatrix * vec4(p, 1.0);
        float dist = max(-mvPos.z, 1.0);

        // Day pollen: soft sunlit shimmer (peaks at Golden Sunset!)
        float pollenPulse = 0.58 + 0.42 * sin(t * 0.9 + aPhase * 3.1);
        float pollenAlpha = (0.28 + 0.42 * uSunsetFactor) * pollenPulse;

        // Night firefly: organic asynchronous bioluminescent blink
        float blinkWave = 0.5 + 0.5 * sin(t * (1.35 + fract(aPhase) * 1.65) + aPhase * 5.7);
        float fireflyPulse = pow(blinkWave, 2.6);
        float fireflyAlpha = (0.14 + 0.86 * fireflyPulse) * (0.45 + 0.55 * aZone);

        vAlpha = mix(pollenAlpha, fireflyAlpha, uNightFactor);
        // Distance fade so distant specks stay refined and never clutter the horizon
        vAlpha *= (1.0 - smoothstep(85.0, 175.0, dist)) * smoothstep(1.2, 4.5, dist);
        vNight = uNightFactor;
        vHue = fract(aPhase * 1.61803);

        float baseSize = mix(24.0, 36.0, uNightFactor) * aScale * mix(0.85, 1.25, fireflyPulse * uNightFactor);
        gl_PointSize = clamp((baseSize * uPixelRatio) / dist, 1.8, 34.0);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      varying float vAlpha;
      varying float vNight;
      varying float vHue;

      void main() {
        vec2 uv = gl_PointCoord - 0.5;
        float r = length(uv);
        if (r > 0.5) discard;

        // Crisp luminous core + silky soft radial halo
        float core = exp(-r * r * 28.0);
        float halo = smoothstep(0.5, 0.0, r);
        halo = halo * halo;

        // Golden honey sunlight pollen -> twinkling emerald-gold & warm amber fireflies
        vec3 pollenCol = mix(vec3(1.0, 0.87, 0.56), vec3(1.0, 0.74, 0.36), vHue);
        vec3 fireflyCol = mix(vec3(0.76, 1.0, 0.38), vec3(1.0, 0.86, 0.36), vHue);
        vec3 col = mix(pollenCol, fireflyCol, vNight);

        // Brighter white-gold core on night fireflies
        col = mix(col, vec3(1.0, 0.99, 0.86), core * mix(0.35, 0.78, vNight));

        float intensity = (halo * 0.62 + core * 0.92) * vAlpha;
        gl_FragColor = vec4(col * intensity, intensity);
      }
    `
  });

  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  scene.add(points);

  function update(sky, elapsed, _dt, windStrength) {
    mat.uniforms.uTime.value = elapsed;
    mat.uniforms.uNightFactor.value = sky.nightFactor;
    mat.uniforms.uSunsetFactor.value = sky.sunsetFactor;
    mat.uniforms.uWindStrength.value = windStrength;
  }

  return { points, update };
}

// ---------------------------------------------------------------------------
// 3. Hearth Chimney Smoke (Winery Villa & Romantic Castle Keep Stone Chimneys)
// ---------------------------------------------------------------------------
function createChimneySmoke(scene, chimneyOrigin, opts = {}) {
  const COUNT = opts.count ?? 56;
  const rand = mulberry32(opts.seed ?? 3191);
  const alphaScale = opts.alphaScale ?? 1.0;

  const positions = new Float32Array(COUNT * 3);
  const ages = new Float32Array(COUNT);
  const seeds = new Float32Array(COUNT);
  const sizes = new Float32Array(COUNT);

  const particles = [];
  for (let i = 0; i < COUNT; i++) {
    const life = (opts.lifeMin ?? 7.5) + rand() * (opts.lifeSpan ?? 3.5);
    const age = rand() * life;
    particles.push({
      age,
      life,
      riseSpeed: (opts.riseSpeedMin ?? 0.95) + rand() * (opts.riseSpeedSpan ?? 0.45),
      swirlAmp: (opts.swirlAmpMin ?? 0.45) + rand() * (opts.swirlAmpSpan ?? 0.75),
      swirlFreq: 0.55 + rand() * 0.5,
      seed: rand() * Math.PI * 2,
      baseSize: (opts.baseSizeMin ?? 1.5) + rand() * (opts.baseSizeSpan ?? 0.9)
    });
    seeds[i] = particles[i].seed;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aAge', new THREE.BufferAttribute(ages, 1));
  geo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    uniforms: {
      uPixelRatio: { value: typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1 },
      uSunColor: { value: new THREE.Color(0xffd29c) },
      uNightFactor: { value: 0.14 },
      uAlphaScale: { value: alphaScale }
    },
    vertexShader: /* glsl */ `
      attribute float aAge;
      attribute float aSeed;
      attribute float aSize;

      uniform float uPixelRatio;

      varying float vAge;
      varying float vSeed;

      void main() {
        vAge = aAge;
        vSeed = aSeed;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        float dist = max(-mvPos.z, 1.0);
        gl_PointSize = clamp((aSize * 210.0 * uPixelRatio) / dist, 3.0, 128.0);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunColor;
      uniform float uNightFactor;
      uniform float uAlphaScale;

      varying float vAge;
      varying float vSeed;

      void main() {
        vec2 uv = gl_PointCoord - 0.5;
        float ca = cos(vSeed + vAge * 1.4);
        float sa = sin(vSeed + vAge * 1.4);
        vec2 ruv = mat2(ca, -sa, sa, ca) * uv;

        // Multi-lobe painterly smoke puff silhouette
        float d1 = length(ruv - vec2(0.07, 0.04));
        float d2 = length(ruv + vec2(0.08, -0.03));
        float d3 = length(ruv - vec2(-0.02, 0.08));
        float puff = smoothstep(0.46, 0.06, d1) * 0.55
                   + smoothstep(0.42, 0.08, d2) * 0.45
                   + smoothstep(0.40, 0.10, d3) * 0.35;
        puff = clamp(puff, 0.0, 1.0);
        if (puff < 0.01) discard;

        float fadeIn = smoothstep(0.0, 0.14, vAge);
        float fadeOut = 1.0 - smoothstep(0.32, 1.0, vAge);
        float alpha = puff * fadeIn * fadeOut * mix(0.28, 0.16, uNightFactor) * uAlphaScale;

        // Warm sunlit hearth wisp by day/sunset, soft silvery-indigo at night
        vec3 warmSmoke = mix(vec3(0.86, 0.82, 0.78), uSunColor, 0.36);
        vec3 nightSmoke = vec3(0.34, 0.40, 0.52);
        vec3 col = mix(warmSmoke, nightSmoke, uNightFactor);

        gl_FragColor = vec4(col, alpha);
      }
    `
  });

  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  scene.add(points);

  function update(sky, elapsed, dt, windStrength) {
    mat.uniforms.uSunColor.value.copy(sky.sunColor);
    mat.uniforms.uNightFactor.value = sky.nightFactor;

    const posAttr = geo.attributes.position;
    const ageAttr = geo.attributes.aAge;
    const sizeAttr = geo.attributes.aSize;

    // Gentle prevailing breeze drifting across valley toward ENE
    const windX = (0.85 + windStrength * 1.35);
    const windZ = (-0.42 - windStrength * 0.65);

    for (let i = 0; i < COUNT; i++) {
      const p = particles[i];
      p.age += dt;
      if (p.age >= p.life) {
        p.age -= p.life;
      }

      const normAge = p.age / p.life;
      const height = p.age * p.riseSpeed;
      // Accelerating downwind curl as smoke rises out of sheltered chimney
      const driftFactor = Math.pow(normAge, 1.35) * p.life * 0.55;
      const curlX = Math.sin(elapsed * p.swirlFreq + p.seed + normAge * 4.5) * p.swirlAmp * normAge;
      const curlZ = Math.cos(elapsed * p.swirlFreq * 0.85 + p.seed + normAge * 4.0) * p.swirlAmp * normAge;

      posAttr.setXYZ(
        i,
        chimneyOrigin.x + windX * driftFactor + curlX,
        chimneyOrigin.y + height,
        chimneyOrigin.z + windZ * driftFactor + curlZ
      );
      ageAttr.setX(i, normAge);
      sizeAttr.setX(i, p.baseSize * (0.45 + normAge * 2.55));
    }

    posAttr.needsUpdate = true;
    ageAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
  }

  return { points, update };
}

// ---------------------------------------------------------------------------
// 4. Waterfall Plunge Mist (Billowing sun-tinted mist at LANDMARKS.waterfall.bottom)
// ---------------------------------------------------------------------------
function createWaterfallMist(scene) {
  const COUNT = 92;
  const rand = mulberry32(6619);

  const wfBottom = new THREE.Vector3(...LANDMARKS.waterfall.bottom);
  const wfTop = new THREE.Vector3(...LANDMARKS.waterfall.top);

  const positions = new Float32Array(COUNT * 3);
  const ages = new Float32Array(COUNT);
  const seeds = new Float32Array(COUNT);
  const sizes = new Float32Array(COUNT);

  const puffs = [];
  for (let i = 0; i < COUNT; i++) {
    const isSpray = i >= 72; // 20 finer spray wisps cascading along lower waterfall face
    const life = isSpray ? (2.2 + rand() * 1.4) : (4.2 + rand() * 2.8);
    puffs.push({
      isSpray,
      age: rand() * life,
      life,
      angle: rand() * Math.PI * 2,
      radialSpeed: isSpray ? (0.4 + rand() * 0.8) : (1.1 + rand() * 1.8),
      riseSpeed: isSpray ? (0.6 + rand() * 0.9) : (1.15 + rand() * 1.35),
      cascadeFrac: rand() * 0.42,
      seed: rand() * Math.PI * 2,
      baseSize: isSpray ? (1.8 + rand() * 1.2) : (3.4 + rand() * 2.6)
    });
    seeds[i] = puffs[i].seed;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aAge', new THREE.BufferAttribute(ages, 1));
  geo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 1));
  geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
    uniforms: {
      uPixelRatio: { value: typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1 },
      uSunColor: { value: new THREE.Color(0xffd093) },
      uNightFactor: { value: 0.14 },
      uSunsetFactor: { value: 0.85 }
    },
    vertexShader: /* glsl */ `
      attribute float aAge;
      attribute float aSeed;
      attribute float aSize;

      uniform float uPixelRatio;

      varying float vAge;
      varying float vSeed;

      void main() {
        vAge = aAge;
        vSeed = aSeed;
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        float dist = max(-mvPos.z, 1.0);
        gl_PointSize = clamp((aSize * 255.0 * uPixelRatio) / dist, 4.0, 170.0);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uSunColor;
      uniform float uNightFactor;
      uniform float uSunsetFactor;

      varying float vAge;
      varying float vSeed;

      void main() {
        vec2 uv = gl_PointCoord - 0.5;
        float ca = cos(vSeed + vAge * 0.9);
        float sa = sin(vSeed + vAge * 0.9);
        vec2 ruv = mat2(ca, -sa, sa, ca) * uv;

        float d1 = length(ruv - vec2(0.06, 0.04));
        float d2 = length(ruv + vec2(0.07, 0.03));
        float cloud = smoothstep(0.47, 0.05, d1) * 0.62
                    + smoothstep(0.44, 0.08, d2) * 0.52;
        cloud = clamp(cloud, 0.0, 1.0);
        if (cloud < 0.01) discard;

        float fadeIn = smoothstep(0.0, 0.22, vAge);
        float fadeOut = 1.0 - smoothstep(0.42, 1.0, vAge);
        float alpha = cloud * fadeIn * fadeOut * mix(0.32, 0.18, uNightFactor);

        // Luminous backlit waterfall mist tinted warm gold at sunset, pearlescent white at noon
        vec3 pearlMist = vec3(0.95, 0.97, 0.99);
        vec3 warmMist = mix(pearlMist, uSunColor, 0.28 + 0.30 * uSunsetFactor);
        vec3 nightMist = vec3(0.36, 0.46, 0.62);
        vec3 col = mix(warmMist, nightMist, uNightFactor);

        gl_FragColor = vec4(col, alpha);
      }
    `
  });

  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  scene.add(points);

  const tmpOrigin = new THREE.Vector3();

  function update(sky, elapsed, dt, windStrength) {
    mat.uniforms.uSunColor.value.copy(sky.sunColor);
    mat.uniforms.uNightFactor.value = sky.nightFactor;
    mat.uniforms.uSunsetFactor.value = sky.sunsetFactor;

    const posAttr = geo.attributes.position;
    const ageAttr = geo.attributes.aAge;
    const sizeAttr = geo.attributes.aSize;

    const driftX = (0.7 + windStrength * 0.85);
    const driftZ = (0.55 + windStrength * 0.55);

    for (let i = 0; i < COUNT; i++) {
      const p = puffs[i];
      p.age += dt;
      if (p.age >= p.life) {
        p.age -= p.life;
      }

      const normAge = p.age / p.life;
      if (p.isSpray) {
        tmpOrigin.lerpVectors(wfBottom, wfTop, p.cascadeFrac);
      } else {
        tmpOrigin.copy(wfBottom);
        tmpOrigin.y += 0.35;
      }

      const rad = p.age * p.radialSpeed;
      const x = tmpOrigin.x + Math.cos(p.angle) * rad * 0.85 + driftX * normAge * 4.5 + Math.sin(elapsed * 0.8 + p.seed) * 0.6;
      const y = tmpOrigin.y + p.age * p.riseSpeed * (1.0 - normAge * 0.28);
      const z = tmpOrigin.z + Math.sin(p.angle) * rad * 0.85 + driftZ * normAge * 4.5;

      posAttr.setXYZ(i, x, y, z);
      ageAttr.setX(i, normAge);
      sizeAttr.setX(i, p.baseSize * (0.55 + normAge * 1.95));
    }

    posAttr.needsUpdate = true;
    ageAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
  }

  return { points, update };
}

// ---------------------------------------------------------------------------
// Master Export: createAtmosphereParticles(scene, villaChimneyWorldPos)
// ---------------------------------------------------------------------------
export function createAtmosphereParticles(scene, villaChimneyWorldPos) {
  const group = new THREE.Group();
  group.name = 'ArcadiaAtmosphereParticles';
  scene.add(group);

  // Resolve chimney position gracefully (supports Vector3, [x,y,z], {x,y,z}, or fallback)
  let chimneyPos;
  if (villaChimneyWorldPos instanceof THREE.Vector3) {
    chimneyPos = villaChimneyWorldPos.clone();
  } else if (Array.isArray(villaChimneyWorldPos) && villaChimneyWorldPos.length >= 3) {
    chimneyPos = new THREE.Vector3(villaChimneyWorldPos[0], villaChimneyWorldPos[1], villaChimneyWorldPos[2]);
  } else if (villaChimneyWorldPos && typeof villaChimneyWorldPos.x === 'number') {
    chimneyPos = new THREE.Vector3(villaChimneyWorldPos.x, villaChimneyWorldPos.y, villaChimneyWorldPos.z);
  } else {
    const vp = LANDMARKS.villa.pos;
    chimneyPos = new THREE.Vector3(vp[0] + 2.4, vp[1] + 9.2, vp[2] - 1.6);
  }

  // Exact Romantic Castle Great Hall (Palas) terracotta chimney pot top in castle.glb:
  // Blender (ch_x = 3.49, ch_y = 4.60, pot_top_z = 24.64) -> Three.js local (3.49, 24.64, -4.60)
  const castleCfg = LANDMARKS.castle;
  const castleChimneyPos = new THREE.Vector3(3.49, 24.64, -4.60)
    .multiplyScalar(castleCfg.scale ?? 1.0)
    .applyAxisAngle(new THREE.Vector3(0, 1, 0), castleCfg.rotY ?? 0.0)
    .add(new THREE.Vector3(castleCfg.pos[0], castleCfg.pos[1], castleCfg.pos[2]));

  const doves = createDoveFlock(group);
  const butterflies = createMeadowButterflies(group);
  const pollenFireflies = createPollenAndFireflies(group);
  const chimneySmoke = createChimneySmoke(group, chimneyPos);
  const castleChimneySmoke = createChimneySmoke(group, castleChimneyPos, {
    count: 48,
    seed: 5743,
    lifeMin: 8.2,
    lifeSpan: 3.8,
    riseSpeedMin: 1.05,
    riseSpeedSpan: 0.48,
    swirlAmpMin: 0.52,
    swirlAmpSpan: 0.82,
    baseSizeMin: 1.65,
    baseSizeSpan: 1.05,
    alphaScale: 0.92
  });
  const waterfallMist = createWaterfallMist(group);

  let internalElapsed = 0;

  function update(skyState, elapsed, dt = 0.016, windStrength = 0.6) {
    const safeDt = clamp(Number.isFinite(dt) ? dt : 0.016, 0.001, 0.1);
    const safeElapsed = Number.isFinite(elapsed) ? elapsed : (internalElapsed += safeDt);
    const safeWind = clamp(Number.isFinite(windStrength) ? windStrength : 0.6, 0, 2.0);
    const sky = parseSkyInfo(skyState);

    doves.update(sky, safeElapsed, safeDt, safeWind);
    butterflies.update(sky, safeElapsed, safeDt, safeWind);
    pollenFireflies.update(sky, safeElapsed, safeDt, safeWind);
    chimneySmoke.update(sky, safeElapsed, safeDt, safeWind);
    castleChimneySmoke.update(sky, safeElapsed, safeDt, safeWind);
    waterfallMist.update(sky, safeElapsed, safeDt, safeWind);
  }

  return { update, group };
}
