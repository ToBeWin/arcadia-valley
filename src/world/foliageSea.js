import * as THREE from 'three';
import {
  WATER_Y,
  noise2D,
  fbm,
  getHeight,
  getNormal,
  getRoadMask,
  getVineyardMask,
  getLavenderMask,
  getWaterMask,
  distToSegment,
  distToPolyline,
  MAIN_ROAD,
  ABBEY_PATH,
  PERGOLA_PATH,
  STREAM_INLET,
  STREAM_OUTLET
} from './terrainMath.js';
import { LANDMARKS } from './layout.js';

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================================
// 1. 112,000 Dense Velvet Tuscan Meadow Tufts (~448,000 Curved Botanical Blades!)
//    AAA Root-Matched Upward Normal Blending + World-Synced Pasture Palette
// ============================================================================

// Rich 9-blade slender graceful multi-height arched meadow grass tuft geometry
function buildGrassTuftGeometry() {
  const positions = [];
  const normals = [];
  const uvs = [];
  const bladeIds = [];
  const indices = [];

  // 7 slender botanical meadow blades (width = 0.025..0.035m, 35 tris/tuft: razor-delicate close-up + fast 60fps!)
  const bladeConfigs = [
    { id: 0.00, angle: 0.14, height: 0.60, width: 0.033, lean: 0.22, offsetX:  0.012, offsetZ:  0.010, tall: false },
    { id: 0.16, angle: 1.04, height: 0.52, width: 0.031, lean: 0.24, offsetX: -0.044, offsetZ:  0.032, tall: false },
    { id: 0.33, angle: 1.96, height: 0.43, width: 0.028, lean: 0.20, offsetX:  0.058, offsetZ: -0.026, tall: false },
    { id: 0.50, angle: 2.84, height: 0.57, width: 0.034, lean: 0.25, offsetX: -0.024, offsetZ: -0.052, tall: false },
    { id: 0.66, angle: 3.74, height: 0.38, width: 0.026, lean: 0.19, offsetX:  0.068, offsetZ:  0.046, tall: false },
    { id: 0.83, angle: 4.66, height: 0.50, width: 0.032, lean: 0.23, offsetX: -0.066, offsetZ: -0.016, tall: false },
    { id: 1.00, angle: 5.54, height: 0.41, width: 0.027, lean: 0.21, offsetX:  0.028, offsetZ:  0.070, tall: false }
  ];

  const rows4 = [
    { t: 0.00, w: 1.00 },
    { t: 0.27, w: 0.84 },
    { t: 0.55, w: 0.62 },
    { t: 0.80, w: 0.34 }
  ];
  const rows3 = [
    { t: 0.00, w: 1.00 },
    { t: 0.36, w: 0.74 },
    { t: 0.72, w: 0.40 }
  ];

  let vOffset = 0;

  for (const b of bladeConfigs) {
    const cosA = Math.cos(b.angle);
    const sinA = Math.sin(b.angle);
    const tx = cosA;
    const tz = sinA;
    const lx = -sinA;
    const lz = cosA;

    const rows = b.tall ? rows4 : rows3;

    for (const r of rows) {
      // Graceful botanical arch with gentle upper blade gravity droop
      const droop = Math.max(0.0, r.t - 0.65);
      const y = r.t * b.height - droop * droop * 0.14 * b.height;
      const curve = (0.24 * r.t + 0.76 * r.t * r.t) * b.lean;
      const halfW = b.width * 0.5 * r.w;
      const cx = b.offsetX + lx * curve;
      const cz = b.offsetZ + lz * curve;

      const slopeTan = (0.24 + 1.52 * r.t) * b.lean;
      const rawNx = -lx * b.height;
      const rawNy = slopeTan;
      const rawNz = -lz * b.height;
      const invLen = 1.0 / Math.hypot(rawNx, rawNy, rawNz);
      const nx = rawNx * invLen;
      const ny = rawNy * invLen;
      const nz = rawNz * invLen;

      // Subtle V-rib across slender blade width for crisp specular highlight
      positions.push(cx - tx * halfW, y, cz - tz * halfW);
      normals.push(nx - tx * 0.18, ny, nz - tz * 0.18);
      uvs.push(0.0, r.t);
      bladeIds.push(b.id);

      positions.push(cx + tx * halfW, y, cz + tz * halfW);
      normals.push(nx + tx * 0.18, ny, nz + tz * 0.18);
      uvs.push(1.0, r.t);
      bladeIds.push(b.id);
    }

    // Razor-slender arched tip vertex
    const tipY = b.height * (1.0 - 0.35 * 0.35 * 0.14);
    const tipSlope = 1.76 * b.lean;
    const tipInv = 1.0 / Math.hypot(b.height, tipSlope);
    positions.push(b.offsetX + lx * b.lean, tipY, b.offsetZ + lz * b.lean);
    normals.push(-lx * b.height * tipInv, tipSlope * tipInv, -lz * b.height * tipInv);
    uvs.push(0.5, 1.0);
    bladeIds.push(b.id);

    const nQuads = rows.length - 1;
    for (let q = 0; q < nQuads; q++) {
      const base = vOffset + q * 2;
      indices.push(base + 0, base + 1, base + 2);
      indices.push(base + 1, base + 3, base + 2);
    }
    const tipBase = vOffset + nQuads * 2;
    indices.push(tipBase + 0, tipBase + 1, tipBase + 2);

    vOffset += rows.length * 2 + 1;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aBladeId', new THREE.Float32BufferAttribute(bladeIds, 1));
  geo.setIndex(indices);
  return geo;
}

function toLandmarkLocalXZ(x, z, lm) {
  const dx = x - lm.pos[0];
  const dz = z - lm.pos[2];
  const c = Math.cos(lm.rotY || 0);
  const s = Math.sin(lm.rotY || 0);
  return [dx * c - dz * s, dx * s + dz * c];
}

function isInsideBuildingPad(x, z) {
  // Castle curtain walls, paved forecourt apron, grand stairway & bastion overlook drum
  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.castle);
    if (Math.abs(lx) < 16.6 && Math.abs(lz) < 11.4) return true;
    if (Math.abs(lx) < 8.7 && lz >= 10.8 && lz < 21.2) return true;
  }
  if (distToSegment(x, z, -4.45, -42.80, -5.05, -47.07) < 2.65) return true;
  if (Math.hypot((x + 8.0) / 10.4, (z + 43.0) / 6.8) < 1.0) return true;

  // Romanesque Abbey nave, cloister/campanile plinth & paved front parvis apron
  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.abbey);
    if (Math.abs(lx) < 7.6 && lz > -9.8 && lz < 9.4) return true;
    if (lx > -9.25 && lx < 8.65 && Math.abs(lz) < 7.3) return true;
  }

  // Country Windmill circular dressed-flagstone plinth apron
  if (Math.hypot(x - LANDMARKS.windmill.pos[0], z - LANDMARKS.windmill.pos[2]) < 5.3) return true;

  // Tuscan Winery Villa footprint & front stone loggia courtyard apron
  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.villa);
    if (Math.abs(lx) < 7.9 && lz > -4.85 && lz < 6.1) return true;
  }

  // Lakeside Belvedere + Classical Fountain travertine parterre ellipse
  if (Math.hypot((x - 21.6) / 8.55, (z - 5.85) / 6.55) < 1.0) return true;

  // Stone Bridge oriented masonry deck
  {
    const [lx, lz] = toLandmarkLocalXZ(x, z, LANDMARKS.bridge);
    if (Math.abs(lx) < 6.6 && Math.abs(lz) < 2.6) return true;
  }

  // Wooden Pier shoreward dressed-stone abutment & boulders pad
  if (Math.hypot(x - LANDMARKS.pier.pos[0], z - (LANDMARKS.pier.pos[2] + 2.05)) < 1.75) return true;

  // Grapevine Pergola dressed-flagstone walkway
  if (distToPolyline(x, z, PERGOLA_PATH) < 2.35) return true;
  return false;
}

function createGrassSea(scene, sharedUniforms) {
  const GRASS_COUNT = 92000;
  const rng = makeRng(133791);
  const grassGeo = buildGrassTuftGeometry();

  const seeds = new Float32Array(GRASS_COUNT * 4);
  const terrainNormals = new Float32Array(GRASS_COUNT * 3);

  const grassMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.78,
    metalness: 0.0,
    side: THREE.DoubleSide
  });
  grassMat.customProgramCacheKey = () => 'arcadia-velvet-grass-sea-v3';

  grassMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWindStrength = sharedUniforms.uWindStrength;
    shader.uniforms.uSunDir = sharedUniforms.uSunDir;
    shader.uniforms.uSunColor = sharedUniforms.uSunColor;
    shader.uniforms.uFogColor = sharedUniforms.uFogColor;
    shader.uniforms.uMistLevel = sharedUniforms.uMistLevel;
    shader.uniforms.uNightFactor = sharedUniforms.uNightFactor;
    shader.uniforms.uSunsetFactor = sharedUniforms.uSunsetFactor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aBladeId;
        attribute vec4 aGrassSeed;
        attribute vec3 aTerrainNormal;
        uniform float uTime;
        uniform float uWindStrength;
        varying float vTip;
        varying float vBladeId;
        varying vec4 vSeed;
        varying vec3 vGrassWorldPos;
        varying vec3 vTerrainWorldN;
        varying vec3 vBladeWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vTip = uv.y;
        vBladeId = aBladeId;
        vSeed = aGrassSeed;
        vTerrainWorldN = normalize(aTerrainNormal);

        // True world-space blade face normal before DoubleSide flip
        mat3 imG = mat3(instanceMatrix);
        vBladeWorldN = normalize(mat3(modelMatrix) * (imG * objectNormal));

        // World origin of this grass tuft for coherent sweeping valley wind waves
        vec3 instOrigin = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);

        // Distance-adaptive sub-pixel density preservation:
        // Close-up (< 22m) renders razor-slender 2.5cm botanical blades; distant slopes (> 22m) stay 100% lush velvet!
        float distToCam = length((modelMatrix * vec4(instOrigin, 1.0)).xyz - cameraPosition);
        float distGrow = smoothstep(22.0, 95.0, distToCam);
        transformed.xz *= 1.0 + 0.38 * distGrow;
        transformed.y  *= 1.0 + 0.22 * distGrow;

        float bend = uv.y * uv.y;

        vec2 windDir = normalize(vec2(0.84, 0.54));
        float waveCoord = dot(instOrigin.xz, windDir) * 0.11 - uTime * (1.42 + uWindStrength * 1.12);
        float gustPrimary = sin(waveCoord + sin(instOrigin.z * 0.055 + uTime * 0.45) * 1.6);
        float gustSecondary = cos(dot(instOrigin.xz, vec2(-0.45, 0.89)) * 0.24 - uTime * 2.25 + aGrassSeed.x * 6.2831 + aBladeId * 1.7);
        float swayAmt = (0.12 + 0.32 * uWindStrength) * (0.55 + 0.45 * gustPrimary + 0.20 * gustSecondary);

        vec2 worldDisp = windDir * swayAmt * bend;
        vec2 localDisp = vec2(
          worldDisp.x * instanceMatrix[0][0] + worldDisp.y * instanceMatrix[0][2],
          worldDisp.x * instanceMatrix[2][0] + worldDisp.y * instanceMatrix[2][2]
        );
        float invScale2 = 1.0 / max(dot(instanceMatrix[0].xz, instanceMatrix[0].xz), 0.1);
        transformed.x += localDisp.x * invScale2;
        transformed.z += localDisp.y * invScale2;
        transformed.y -= abs(swayAmt) * bend * 0.18;

        vec4 wpGrass = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        vGrassWorldPos = wpGrass.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uMistLevel;
        uniform float uNightFactor;
        uniform float uSunsetFactor;
        varying float vTip;
        varying float vBladeId;
        varying vec4 vSeed;
        varying vec3 vGrassWorldPos;
        varying vec3 vTerrainWorldN;
        varying vec3 vBladeWorldN;

        vec3 gSrgb(vec3 c) {
          return pow(max(c, vec3(0.0)), vec3(2.2));
        }

        float gHash(vec2 p) {
          vec3 p3 = fract(vec3(p.xyx) * 0.1031);
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.x + p3.y) * p3.z);
        }

        float gNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(gHash(i), gHash(i + vec2(1.0, 0.0)), u.x),
            mix(gHash(i + vec2(0.0, 1.0)), gHash(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }

        const mat2 G_ROT = mat2(0.80, -0.60, 0.60, 0.80);

        float gFbm(vec2 p) {
          float v = 0.0;
          float a = 0.5;
          for (int i = 0; i < 4; i++) {
            v += a * gNoise(p);
            p = G_ROT * p * 2.04 + vec2(7.3, -4.1);
            a *= 0.49;
          }
          return v;
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        vec2 gXZ = vGrassWorldPos.xz;
        float gH = vGrassWorldPos.y;

        // World-space macro pasture variation synced identically with terrain.js!
        float nBroad = gFbm(gXZ * 0.018 + vec2(3.1, 7.4));
        float nMacro = gNoise((G_ROT * gXZ) / 4.5);
        float sunFacing = clamp(dot(vTerrainWorldN.xz, uSunDir.xz) * 0.5 + 0.5, 0.0, 1.0);
        float hillWarmth = clamp(smoothstep(4.5, 23.0, gH) * 0.56 + nBroad * 0.44 + sunFacing * 0.14 + (vSeed.y - 0.5) * 0.16, 0.0, 1.15);

        // Exact root match to terrain.js 512x512 pasture olive-emerald & golden fescue ground palette
        vec3 rootEmerald = gSrgb(vec3(0.24, 0.37, 0.15));
        vec3 rootFescue  = gSrgb(vec3(0.42, 0.41, 0.19));
        vec3 rootCol = mix(rootEmerald, rootFescue, smoothstep(0.30, 0.88, hillWarmth));
        rootCol *= 0.88 + 0.24 * nMacro;

        // Mid-blade -> luminous sun-cured golden-olive tip
        vec3 midLush   = gSrgb(vec3(0.31, 0.47, 0.18));
        vec3 midFescue = gSrgb(vec3(0.54, 0.51, 0.23));
        vec3 tipLush   = gSrgb(vec3(0.52, 0.59, 0.24));
        vec3 tipGolden = gSrgb(vec3(0.73, 0.66, 0.31));

        vec3 midCol = mix(midLush, midFescue, smoothstep(0.26, 0.86, hillWarmth));
        vec3 tipCol = mix(tipLush, tipGolden, smoothstep(0.22, 0.84, hillWarmth));

        // Slight individual blade hue variation within each 4-blade clump
        float bladeVar = fract(vSeed.x * 7.13 + vBladeId * 2.31);
        midCol = mix(midCol, tipGolden * 0.84, smoothstep(0.74, 0.96, bladeVar) * 0.45);

        vec3 bladeCol = mix(rootCol, midCol, smoothstep(0.0, 0.52, vTip));
        bladeCol = mix(bladeCol, tipCol, smoothstep(0.44, 1.0, vTip));

        // Gentle subtle base contact grounding (0.90 -> 1.04) — NEVER dark black roots!
        bladeCol *= mix(0.90, 1.04, smoothstep(0.0, 0.45, vTip));

        // Delicate realistic tiny wildflower specks (~6% of clumps, on 1-2 slender upper tips only!)
        float flowerKind = vSeed.z;
        if (flowerKind > 0.01 && vBladeId < 0.38) {
          float petalMask = smoothstep(0.76, 0.88, vTip);
          if (petalMask > 0.001) {
            // White Chamomile (~52%), Meadow Buttercup (~30%), Tuscan Red Poppy (~18%)
            vec3 chamomilePetals = gSrgb(vec3(0.95, 0.93, 0.85));
            vec3 chamomileCenter = gSrgb(vec3(0.86, 0.64, 0.18));
            vec3 chamomile = mix(chamomilePetals, chamomileCenter, smoothstep(0.91, 0.99, vTip));

            vec3 buttercup = gSrgb(vec3(0.91, 0.71, 0.17));
            vec3 poppy     = mix(gSrgb(vec3(0.20, 0.12, 0.10)), gSrgb(vec3(0.77, 0.21, 0.14)), smoothstep(0.78, 0.86, vTip));

            vec3 flowerCol = chamomile;
            if (flowerKind > 0.82) {
              flowerCol = poppy;
            } else if (flowerKind > 0.52) {
              flowerCol = buttercup;
            }
            bladeCol = mix(bladeCol, flowerCol, petalMask * 0.92);
          }
        }

        diffuseColor.rgb *= bladeCol;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        // AAA Ghost-of-Tsushima / ArchViz Terrain-Matching Normal Blend:
        // Orient blade face normal two-sided BEFORE blending with upward terrain normal
        // so Three.js DoubleSide NEVER flips the upward (0,1,0) root normal underground!
        vec3 twoSidedBladeN = normalize(vBladeWorldN) * (gl_FrontFacing ? 1.0 : -1.0);
        twoSidedBladeN.y = max(twoSidedBladeN.y, 0.18);
        twoSidedBladeN = normalize(twoSidedBladeN);

        vec3 terrainUp = normalize(mix(vec3(0.0, 1.0, 0.0), vTerrainWorldN, 0.72));
        vec3 velvetWorldN = normalize(mix(terrainUp, twoSidedBladeN, vTip * 0.45));
        normal = normalize((viewMatrix * vec4(velvetWorldN, 0.0)).xyz);`
      )
      .replace(
        '#include <opaque_fragment>',
        `// Luminous golden backlit subsurface scattering translucency on sunlit grass tips
        vec3 gViewVec = vGrassWorldPos - cameraPosition;
        float gCamDist = length(gViewVec);
        vec3 gViewDir = gViewVec / max(gCamDist, 0.001);
        float backScatter = pow(max(dot(gViewDir, uSunDir), 0.0), 2.6);
        float sunVis = smoothstep(-0.05, 0.25, dot(vTerrainWorldN, uSunDir));
        float sss = (0.12 + 0.78 * backScatter) * pow(clamp(vTip, 0.0, 1.0), 1.55) * sunVis;
        outgoingLight += uSunColor * diffuseColor.rgb * sss * (0.55 + 0.65 * uSunsetFactor) * (1.0 - uNightFactor * 0.92);

        // Seamless valley mist sync so distant meadow grass blends naturally with terrain haze
        float gLowH = 1.0 - smoothstep(-1.0, 20.0, vGrassWorldPos.y);
        float gDistFade = smoothstep(24.0, 165.0, gCamDist);
        float gGorge = 1.0 + 0.65 * (1.0 - smoothstep(10.0, 32.0, length(vGrassWorldPos.xz - vec2(-74.0, -36.0))));
        float gMist = clamp(gLowH * gDistFade * (0.12 + 0.40 * uMistLevel) * gGorge, 0.0, 0.58);
        float gSunScat = pow(max(dot(gViewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 gMistTint = mix(uFogColor, uSunColor * 1.12, gSunScat * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, gMistTint, gMist);
        #include <opaque_fragment>`
      );
  };

  const grassMesh = new THREE.InstancedMesh(grassGeo, grassMat, GRASS_COUNT);
  grassMesh.name = 'ArcadiaGrassSea';
  grassMesh.castShadow = false;
  grassMesh.receiveShadow = true;
  grassMesh.frustumCulled = false;

  // Pre-build roadside anchor points along MAIN_ROAD & ABBEY_PATH for ultra-fast roadside verge sampling
  const roadAnchors = [];
  for (const path of [MAIN_ROAD, ABBEY_PATH]) {
    for (let i = 0; i < path.length - 1; i++) {
      const ax = path[i][0];
      const az = path[i][1];
      const bx = path[i + 1][0];
      const bz = path[i + 1][1];
      const segLen = Math.hypot(bx - ax, bz - az);
      const steps = Math.max(2, Math.ceil(segLen / 1.5));
      for (let s = 0; s < steps; s++) {
        const t = s / steps;
        roadAnchors.push([ax + (bx - ax) * t, az + (bz - az) * t]);
      }
    }
  }

  const dummy = new THREE.Object3D();
  let placed = 0;
  let attempts = 0;
  const maxAttempts = GRASS_COUNT * 16;

  while (placed < GRASS_COUNT && attempts < maxAttempts) {
    attempts++;
    let x, z;
    const zoneRoll = rng();

    if (zoneRoll < 0.25) {
      // Zone 1: Dense Foreground & Horse/Sheep Meadow Vista Carpet (including steep sheep banks)
      x = -46.0 + rng() * 114.0;
      z = 4.0 + rng() * 82.0;
    } else if (zoneRoll < 0.37) {
      // Zone 2: Lush Roadside & Pathway Verges (framing roads & lakeside promenades)
      const anc = roadAnchors[Math.floor(rng() * roadAnchors.length)];
      const ang = rng() * Math.PI * 2;
      const off = 2.4 + rng() * 9.5;
      x = anc[0] + Math.cos(ang) * off;
      z = anc[1] + Math.sin(ang) * off;
    } else if (zoneRoll < 0.46) {
      // Zone 3A: Central Castle-Bastion-to-Lake Olive Slope & Shoreline Banks
      x = -48.0 + rng() * 84.0;
      z = -42.0 + rng() * 38.0;
    } else if (zoneRoll < 0.54) {
      // Zone 3B: Steep Green Slopes behind Belvedere, Abbey Bluff & Windmill Flanks
      x = 18.0 + rng() * 64.0;
      z = -52.0 + rng() * 76.0;
    } else if (zoneRoll < 0.85) {
      // Zone 4: Rich Central Inner-Valley Bowl (r < 98m)
      const rad = Math.sqrt(rng()) * 98.0;
      const theta = rng() * Math.PI * 2;
      x = Math.cos(theta) * rad;
      z = Math.sin(theta) * rad;
    } else {
      // Zone 5: Outer Valley & Lower Foothill Transition (r = 94..124m)
      const rad = 94.0 + rng() * 30.0;
      const theta = rng() * Math.PI * 2;
      x = Math.cos(theta) * rad;
      z = Math.sin(theta) * rad;
    }

    const rDist = Math.hypot(x, z);
    if (rDist >= 124.0) continue;

    // Fast mask & landmark rejections first before sampling height/normal
    if (isInsideBuildingPad(x, z)) continue;
    if (getWaterMask(x, z) > 0.08) continue;

    const roadM = getRoadMask(x, z);
    if (roadM > 0.24) continue;
    if (getVineyardMask(x, z) > 0.22) continue;
    const lavM = getLavenderMask(x, z);
    if (lavM > 0.56) continue;

    const h = getHeight(x, z);
    if (h <= 0.26 || h >= 36.0) continue;

    const norm = getNormal(x, z);
    if (norm.y < 0.48) continue;

    // Smoothly scale tuft height across steep banks, road verges, lavender margin & outer 98..124m meadow ring
    const slopeScale = 0.56 + 0.44 * Math.min(1, Math.max(0, (norm.y - 0.48) / 0.28));
    const lavFade = lavM > 0.18 ? 1.0 - ((lavM - 0.18) / 0.38) * 0.46 : 1.0;
    const vergeScale = 1.0 - Math.max(0, (roadM - 0.03) / 0.21) * 0.48;
    const outerFade = rDist > 98.0 ? 1.0 - ((rDist - 98.0) / 26.0) * 0.36 : 1.0;
    const shoreLush = h < 6.5 ? 1.12 : 1.0;

    const scaleXZ = (0.82 + rng() * 0.74) * outerFade * (0.82 + 0.18 * slopeScale);
    const scaleY = (0.64 + rng() * 0.74) * shoreLush * vergeScale * outerFade * slopeScale * lavFade;
    const rootSink = 0.035 + (1.0 - norm.y) * 0.075;

    dummy.position.set(x, h - rootSink, z);
    dummy.rotation.set(
      (rng() - 0.5) * 0.12,
      rng() * Math.PI * 2,
      (rng() - 0.5) * 0.12
    );
    dummy.scale.set(scaleXZ, scaleY, scaleXZ);
    dummy.updateMatrix();
    grassMesh.setMatrixAt(placed, dummy.matrix);

    const i3 = placed * 3;
    terrainNormals[i3] = norm.x;
    terrainNormals[i3 + 1] = norm.y;
    terrainNormals[i3 + 2] = norm.z;

    const i4 = placed * 4;
    seeds[i4] = rng(); // wind phase & blade hue seed
    seeds[i4 + 1] = rng(); // local clump warmth jitter
    // ~6% delicate realistic wildflower specks (chamomile, buttercup, Tuscan poppy)
    const flowerRoll = rng();
    seeds[i4 + 2] = flowerRoll < 0.06 ? 0.05 + rng() * 0.95 : 0.0;
    seeds[i4 + 3] = scaleY;
    placed++;
  }

  grassGeo.setAttribute('aGrassSeed', new THREE.InstancedBufferAttribute(seeds, 4));
  grassGeo.setAttribute('aTerrainNormal', new THREE.InstancedBufferAttribute(terrainNormals, 3));
  grassMesh.count = placed;
  grassMesh.instanceMatrix.needsUpdate = true;
  scene.add(grassMesh);

  return grassMesh;
}

// ============================================================================
// 1B. 23,000 Tall Feathery Golden Wild-Oat / Meadow Fescue Seed-Head Plumes
//     (0.72-1.15m Tall Multi-Culm Arching Stems + Crossed 3D Panicle Plumes)
// ============================================================================

function buildWildOatPlumeGeometry() {
  const positions = [];
  const normals = [];
  const uvs = [];
  const oatParts = []; // 0.0 = olive-gold culm stem -> 1.0 = feathery golden panicle plume
  const culmIds = [];
  const indices = [];

  // 3 slender arching culms radiating organically per clump (36 tris total: 12 tris x 3 culms)
  const culmConfigs = [
    { id: 0.0, angle: 0.24, height: 0.96, lean: 0.28, plumeW: 0.124, ox: 0.022, oz: 0.014 },
    { id: 0.5, angle: 2.36, height: 0.87, lean: 0.31, plumeW: 0.116, ox: -0.026, oz: 0.018 },
    { id: 1.0, angle: 4.50, height: 0.79, lean: 0.26, plumeW: 0.108, ox: 0.006, oz: -0.028 }
  ];

  let vOff = 0;

  for (const c of culmConfigs) {
    const cosA = Math.cos(c.angle);
    const sinA = Math.sin(c.angle);
    const tx = -sinA;
    const tz = cosA;
    const lx = cosA;
    const lz = sinA;

    const spinePoint = (t) => {
      // Smooth parabolic arch + heavy seed-head gravity nod near tip
      const arch = t * t * c.lean + Math.max(0.0, t - 0.62) * 0.14 * c.lean;
      const nodDrop = Math.pow(Math.max(0.0, t - 0.58) / 0.42, 2.1) * 0.055 * c.height;
      return {
        x: c.ox + lx * arch,
        y: t * c.height - nodDrop,
        z: c.oz + lz * arch
      };
    };

    // 1. Slender arching culm stem: 3 stations -> 2 quads = 4 triangles (100% opaque, oatPart < 0.42)
    const stemRows = [
      { t: 0.0, halfW: 0.0115, part: 0.0 },
      { t: 0.30, halfW: 0.0080, part: 0.12 },
      { t: 0.59, halfW: 0.0052, part: 0.34 }
    ];

    const stemBase = vOff;
    for (const sr of stemRows) {
      const p = spinePoint(sr.t);
      const slope = 2.0 * sr.t * c.lean;
      const invN = 1.0 / Math.hypot(c.height, slope);
      const nx = -lx * c.height * invN;
      const ny = slope * invN;
      const nz = -lz * c.height * invN;

      positions.push(p.x - tx * sr.halfW, p.y, p.z - tz * sr.halfW);
      normals.push(nx - tx * 0.22, ny, nz - tz * 0.22);
      uvs.push(0.0, sr.t);
      oatParts.push(sr.part);
      culmIds.push(c.id);

      positions.push(p.x + tx * sr.halfW, p.y, p.z + tz * sr.halfW);
      normals.push(nx + tx * 0.22, ny, nz + tz * 0.22);
      uvs.push(1.0, sr.t);
      oatParts.push(sr.part);
      culmIds.push(c.id);
    }

    indices.push(stemBase + 0, stemBase + 1, stemBase + 2);
    indices.push(stemBase + 1, stemBase + 3, stemBase + 2);
    indices.push(stemBase + 2, stemBase + 3, stemBase + 4);
    indices.push(stemBase + 3, stemBase + 5, stemBase + 4);
    vOff += 6;

    // 2. Primary feathery panicle vane (full 0..1 rectangular UV width so procedural alpha-cutout carves crisp spikelets!)
    const p0 = spinePoint(0.57);
    const pMid = spinePoint(0.79);
    const pTip = spinePoint(1.0);
    const hw0 = c.plumeW * 0.36;
    const hwMid = c.plumeW * 0.54;
    const hwTip = c.plumeW * 0.30;

    const plumeBase = vOff;
    positions.push(p0.x - tx * hw0, p0.y, p0.z - tz * hw0);
    normals.push(-lx * 0.45 - tx * 0.35, 0.82, -lz * 0.45 - tz * 0.35);
    uvs.push(0.0, 0.57);
    oatParts.push(0.52);
    culmIds.push(c.id);

    positions.push(p0.x + tx * hw0, p0.y, p0.z + tz * hw0);
    normals.push(-lx * 0.45 + tx * 0.35, 0.82, -lz * 0.45 + tz * 0.35);
    uvs.push(1.0, 0.57);
    oatParts.push(0.52);
    culmIds.push(c.id);

    positions.push(pMid.x - tx * hwMid, pMid.y - 0.012, pMid.z - tz * hwMid);
    normals.push(-tx * 0.55, 0.83, -tz * 0.55);
    uvs.push(0.0, 0.79);
    oatParts.push(0.92);
    culmIds.push(c.id);

    positions.push(pMid.x + tx * hwMid, pMid.y - 0.012, pMid.z + tz * hwMid);
    normals.push(tx * 0.55, 0.83, tz * 0.55);
    uvs.push(1.0, 0.79);
    oatParts.push(0.92);
    culmIds.push(c.id);

    positions.push(pTip.x - tx * hwTip, pTip.y - 0.004, pTip.z - tz * hwTip);
    normals.push(lx * 0.32 - tx * 0.30, 0.90, lz * 0.32 - tz * 0.30);
    uvs.push(0.0, 1.0);
    oatParts.push(1.0);
    culmIds.push(c.id);

    positions.push(pTip.x + tx * hwTip, pTip.y - 0.004, pTip.z + tz * hwTip);
    normals.push(lx * 0.32 + tx * 0.30, 0.90, lz * 0.32 + tz * 0.30);
    uvs.push(1.0, 1.0);
    oatParts.push(1.0);
    culmIds.push(c.id);

    indices.push(plumeBase + 0, plumeBase + 1, plumeBase + 2);
    indices.push(plumeBase + 1, plumeBase + 3, plumeBase + 2);
    indices.push(plumeBase + 2, plumeBase + 3, plumeBase + 4);
    indices.push(plumeBase + 3, plumeBase + 5, plumeBase + 4);
    vOff += 6;

    // 3. Cross-plane perpendicular feathery panicle vane (full 0..1 rectangular UVs for 3D volume from all angles!)
    const pCrossBot = spinePoint(0.58);
    const pCrossMid = spinePoint(0.80);
    const pCrossTop = spinePoint(0.99);
    const hwCBot = c.plumeW * 0.32;
    const hwCMid = c.plumeW * 0.48;
    const hwCTop = c.plumeW * 0.26;

    const crossBase = vOff;
    positions.push(pCrossBot.x - lx * hwCBot, pCrossBot.y + 0.006, pCrossBot.z - lz * hwCBot);
    normals.push(-lx * 0.42 + tx * 0.62, 0.66, -lz * 0.42 + tz * 0.62);
    uvs.push(0.0, 0.58);
    oatParts.push(0.54);
    culmIds.push(c.id);

    positions.push(pCrossBot.x + lx * hwCBot, pCrossBot.y - 0.006, pCrossBot.z + lz * hwCBot);
    normals.push(lx * 0.42 + tx * 0.62, 0.66, lz * 0.42 + tz * 0.62);
    uvs.push(1.0, 0.58);
    oatParts.push(0.54);
    culmIds.push(c.id);

    positions.push(pCrossMid.x - lx * hwCMid, pCrossMid.y + 0.014, pCrossMid.z - lz * hwCMid);
    normals.push(-lx * 0.48 + tx * 0.52, 0.70, -lz * 0.48 + tz * 0.52);
    uvs.push(0.0, 0.80);
    oatParts.push(0.95);
    culmIds.push(c.id);

    positions.push(pCrossMid.x + lx * hwCMid, pCrossMid.y - 0.018, pCrossMid.z + lz * hwCMid);
    normals.push(lx * 0.48 + tx * 0.52, 0.70, lz * 0.48 + tz * 0.52);
    uvs.push(1.0, 0.80);
    oatParts.push(0.95);
    culmIds.push(c.id);

    positions.push(pCrossTop.x - lx * hwCTop, pCrossTop.y + 0.006, pCrossTop.z - lz * hwCTop);
    normals.push(-lx * 0.35 + tx * 0.62, 0.70, -lz * 0.35 + tz * 0.62);
    uvs.push(0.0, 0.99);
    oatParts.push(1.0);
    culmIds.push(c.id);

    positions.push(pCrossTop.x + lx * hwCTop, pCrossTop.y - 0.008, pCrossTop.z + lz * hwCTop);
    normals.push(lx * 0.35 + tx * 0.62, 0.70, lz * 0.35 + tz * 0.62);
    uvs.push(1.0, 0.99);
    oatParts.push(1.0);
    culmIds.push(c.id);

    indices.push(crossBase + 0, crossBase + 1, crossBase + 2);
    indices.push(crossBase + 1, crossBase + 3, crossBase + 2);
    indices.push(crossBase + 2, crossBase + 3, crossBase + 4);
    indices.push(crossBase + 3, crossBase + 5, crossBase + 4);
    vOff += 6;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aOatPart', new THREE.Float32BufferAttribute(oatParts, 1));
  geo.setAttribute('aCulmId', new THREE.Float32BufferAttribute(culmIds, 1));
  geo.setIndex(indices);
  return geo;
}

function createWildOatSea(scene, sharedUniforms) {
  const WILD_OAT_COUNT = 23000;
  const rng = makeRng(294713);
  const oatGeo = buildWildOatPlumeGeometry();

  const seeds = new Float32Array(WILD_OAT_COUNT * 4);
  const terrainNormals = new Float32Array(WILD_OAT_COUNT * 3);

  const oatMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.74,
    metalness: 0.0,
    alphaTest: 0.36,
    alphaToCoverage: true,
    transparent: false,
    depthWrite: true,
    side: THREE.DoubleSide
  });
  oatMat.customProgramCacheKey = () => 'arcadia-wild-oat-plumes-v2';

  oatMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWindStrength = sharedUniforms.uWindStrength;
    shader.uniforms.uSunDir = sharedUniforms.uSunDir;
    shader.uniforms.uSunColor = sharedUniforms.uSunColor;
    shader.uniforms.uFogColor = sharedUniforms.uFogColor;
    shader.uniforms.uMistLevel = sharedUniforms.uMistLevel;
    shader.uniforms.uNightFactor = sharedUniforms.uNightFactor;
    shader.uniforms.uSunsetFactor = sharedUniforms.uSunsetFactor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aOatPart;
        attribute float aCulmId;
        attribute vec4 aOatSeed;
        attribute vec3 aOatTerrainNormal;
        uniform float uTime;
        uniform float uWindStrength;
        varying vec2 vOatUv;
        varying float vOatPart;
        varying float vCulmId;
        varying vec4 vOatSeed;
        varying vec3 vOatWorldPos;
        varying vec3 vOatTerrainN;
        varying vec3 vOatWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vOatUv = uv;
        vOatPart = aOatPart;
        vCulmId = aCulmId;
        vOatSeed = aOatSeed;
        vOatTerrainN = normalize(aOatTerrainNormal);

        mat3 imO = mat3(instanceMatrix);
        vOatWorldN = normalize(mat3(modelMatrix) * (imO * objectNormal));

        vec3 instOrigin = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
        float bend = pow(clamp(uv.y, 0.0, 1.0), 1.88);

        // Sweeping golden meadow wind billows + delicate nodding panicle flutter
        vec2 windDir = normalize(vec2(0.84, 0.54));
        float waveCoord = dot(instOrigin.xz, windDir) * 0.105 - uTime * (1.36 + uWindStrength * 1.15);
        float gustPrimary = sin(waveCoord + sin(instOrigin.z * 0.052 + uTime * 0.42) * 1.65);
        float gustSecondary = cos(dot(instOrigin.xz, vec2(-0.45, 0.89)) * 0.22 - uTime * 2.15 + aOatSeed.x * 6.2831 + aCulmId * 2.1);
        float plumeFlutter = sin(uTime * 4.4 + aOatSeed.x * 15.7 + aCulmId * 3.7) * 0.045 * aOatPart * (0.4 + uWindStrength);
        float swayAmt = (0.16 + 0.42 * uWindStrength) * (0.56 + 0.44 * gustPrimary + 0.22 * gustSecondary) + plumeFlutter;

        vec2 worldDisp = windDir * swayAmt * bend;
        vec2 localDisp = vec2(
          worldDisp.x * instanceMatrix[0][0] + worldDisp.y * instanceMatrix[0][2],
          worldDisp.x * instanceMatrix[2][0] + worldDisp.y * instanceMatrix[2][2]
        );
        float invScale2 = 1.0 / max(dot(instanceMatrix[0].xz, instanceMatrix[0].xz), 0.1);
        transformed.x += localDisp.x * invScale2;
        transformed.z += localDisp.y * invScale2;
        transformed.y -= abs(swayAmt) * bend * 0.22;

        vec4 wpOat = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        vOatWorldPos = wpOat.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uMistLevel;
        uniform float uNightFactor;
        uniform float uSunsetFactor;
        varying vec2 vOatUv;
        varying float vOatPart;
        varying float vCulmId;
        varying vec4 vOatSeed;
        varying vec3 vOatWorldPos;
        varying vec3 vOatTerrainN;
        varying vec3 vOatWorldN;

        vec3 oSrgb(vec3 c) {
          return pow(max(c, vec3(0.0)), vec3(2.2));
        }

        float oHash(vec2 p) {
          vec3 p3 = fract(vec3(p.xyx) * 0.1031);
          p3 += dot(p3, p3.yzx + 33.33);
          return fract((p3.x + p3.y) * p3.z);
        }

        float oNoise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(oHash(i), oHash(i + vec2(1.0, 0.0)), u.x),
            mix(oHash(i + vec2(0.0, 1.0)), oHash(i + vec2(1.0, 1.0)), u.x),
            u.y
          );
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        vec2 oXZ = vOatWorldPos.xz;
        float nMacro = oNoise(mat2(0.80, -0.60, 0.60, 0.80) * oXZ / 4.5);
        float hillWarmth = clamp(smoothstep(3.5, 22.0, vOatWorldPos.y) * 0.55 + vOatSeed.y * 0.45, 0.0, 1.0);

        // Root-matched olive-emerald / fescue base melting seamlessly into short meadow carpet
        vec3 rootOlive  = oSrgb(vec3(0.27, 0.38, 0.16));
        vec3 rootFescue = oSrgb(vec3(0.44, 0.42, 0.20));
        vec3 rootCol = mix(rootOlive, rootFescue, hillWarmth) * (0.88 + 0.24 * nMacro);

        // Upper slender olive-gold culm stem
        vec3 culmGold = mix(oSrgb(vec3(0.50, 0.52, 0.22)), oSrgb(vec3(0.66, 0.58, 0.26)), hillWarmth);
        vec3 stemCol = mix(rootCol, culmGold, smoothstep(0.0, 0.58, vOatUv.y));

        // Luminous sun-bleached golden-wheat & champagne-amber feathery panicle seed-heads
        vec3 huskAmber    = oSrgb(vec3(0.74, 0.56, 0.24));
        vec3 goldenOat    = oSrgb(vec3(0.88, 0.74, 0.37));
        vec3 champagneTip = oSrgb(vec3(0.96, 0.86, 0.55));

        // Feathery chevron spikelet glume texture & procedural alpha-cutout herringbone oat panicle!
        float lat = abs(vOatUv.x - 0.5);
        float sidePhase = vOatUv.x > 0.5 ? 0.0 : 1.52;
        float chevCoord = vOatUv.y * 56.0 - lat * 22.0 + lat * lat * 16.0 + vCulmId * 3.7 + sidePhase;
        float spikeChevron = 0.5 + 0.5 * sin(chevCoord);

        if (vOatPart < 0.42) {
          diffuseColor.a = 1.0;
        } else {
          float panV = clamp((vOatUv.y - 0.56) / 0.44, 0.0, 1.0);
          float maxHalfW = 0.47 * sin(pow(clamp(panV, 0.02, 0.98), 0.70) * 3.00) + 0.06 * (1.0 - panV);
          // Solid hair-thin central rachis thread (abs(vOatUv.x - 0.5) < 0.075)
          float rachisW = mix(0.075, 0.040, panV);
          float rachisMask = 1.0 - smoothstep(rachisW * 0.78, rachisW, lat);

          // Radiating herringbone oat spikelets + plump mid-branch glumes + delicate drooping awns
          float envMask = 1.0 - smoothstep(maxHalfW * 0.80, maxHalfW, lat);
          float glumeSwell = smoothstep(0.06, 0.19, lat) * (1.0 - smoothstep(maxHalfW * 0.62, maxHalfW * 0.98, lat));
          float branchSin = sin(chevCoord);
          float thresh = mix(0.24, -0.06, glumeSwell);
          float spikeMask = smoothstep(thresh - 0.15, thresh + 0.18, branchSin) * envMask;

          float awnEnv = smoothstep(0.16, 0.28, lat) * (1.0 - smoothstep(maxHalfW * 0.90, maxHalfW * 1.08, lat));
          float awnMask = smoothstep(0.68, 0.90, sin(chevCoord * 2.0 + 0.85)) * awnEnv * 0.85;

          float panicleCutout = max(rachisMask, max(spikeMask, awnMask));
          // Fade cutout smoothly toward full tapered silhouette beyond 42m so distant golden meadows keep 100% mip density
          float oCutDist = length(vOatWorldPos - cameraPosition);
          float distSolid = smoothstep(38.0, 66.0, oCutDist);
          float farEnv = 1.0 - smoothstep(maxHalfW * 0.86, maxHalfW * 1.06, lat);
          diffuseColor.a = clamp(mix(panicleCutout, max(panicleCutout, farEnv * 0.86), distSolid), 0.0, 1.0);
        }

        vec3 plumeCol = mix(huskAmber, goldenOat, 0.35 + 0.65 * vOatSeed.z);
        plumeCol = mix(plumeCol, champagneTip, smoothstep(0.64, 0.98, vOatUv.y) * (0.45 + 0.55 * spikeChevron));
        // Deeper olive-gold central rachis vs luminous sun-bleached outer spikelet glumes
        plumeCol *= mix(0.84, 1.08, smoothstep(0.04, 0.18, lat)) * (0.90 + 0.18 * spikeChevron);

        vec3 finalOat = mix(stemCol, plumeCol, smoothstep(0.28, 0.60, vOatPart));
        finalOat *= mix(0.92, 1.06, smoothstep(0.0, 0.48, vOatUv.y));
        diffuseColor.rgb *= finalOat;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 twoSidedOatN = normalize(vOatWorldN) * (gl_FrontFacing ? 1.0 : -1.0);
        twoSidedOatN.y = max(twoSidedOatN.y, 0.20);
        twoSidedOatN = normalize(twoSidedOatN);

        vec3 oatUp = normalize(mix(vec3(0.0, 1.0, 0.0), vOatTerrainN, 0.70));
        vec3 oatBlendN = normalize(mix(oatUp, twoSidedOatN, 0.22 + 0.38 * vOatUv.y));
        normal = normalize((viewMatrix * vec4(oatBlendN, 0.0)).xyz);`
      )
      .replace(
        '#include <opaque_fragment>',
        `// Strong golden-hour backlit chaff & panicle subsurface scattering glow
        vec3 oViewVec = vOatWorldPos - cameraPosition;
        float oCamDist = length(oViewVec);
        vec3 oViewDir = oViewVec / max(oCamDist, 0.001);
        float oBack = pow(max(dot(oViewDir, uSunDir), 0.0), 2.1);
        float oWrap = max(dot(vOatTerrainN, uSunDir) * 0.65 + 0.35, 0.0);
        float plumeGlow = (0.18 + 1.08 * oBack) * (0.28 + 0.72 * vOatPart) * pow(clamp(vOatUv.y, 0.0, 1.0), 1.25) * oWrap;
        outgoingLight += uSunColor * diffuseColor.rgb * plumeGlow * (0.62 + 0.78 * uSunsetFactor) * (1.0 - uNightFactor * 0.92);

        float oLowH = 1.0 - smoothstep(-1.0, 20.0, vOatWorldPos.y);
        float oDistFade = smoothstep(24.0, 165.0, oCamDist);
        float oGorge = 1.0 + 0.65 * (1.0 - smoothstep(10.0, 32.0, length(vOatWorldPos.xz - vec2(-74.0, -36.0))));
        float oMist = clamp(oLowH * oDistFade * (0.12 + 0.40 * uMistLevel) * oGorge, 0.0, 0.58);
        float oSunScat = pow(max(dot(oViewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 oMistTint = mix(uFogColor, uSunColor * 1.12, oSunScat * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, oMistTint, oMist);
        #include <opaque_fragment>`
      );
  };

  const wildOatsMesh = new THREE.InstancedMesh(oatGeo, oatMat, WILD_OAT_COUNT);
  wildOatsMesh.name = 'ArcadiaWildOatPlumes';
  wildOatsMesh.castShadow = false;
  wildOatsMesh.receiveShadow = true;
  wildOatsMesh.frustumCulled = false;

  const roadAnchors = [];
  for (const path of [MAIN_ROAD, ABBEY_PATH]) {
    for (let i = 0; i < path.length - 1; i++) {
      const [ax, az] = path[i];
      const [bx, bz] = path[i + 1];
      const segLen = Math.hypot(bx - ax, bz - az);
      const steps = Math.max(2, Math.ceil(segLen / 1.6));
      for (let s = 0; s < steps; s++) {
        const t = s / steps;
        roadAnchors.push([ax + (bx - ax) * t, az + (bz - az) * t]);
      }
    }
  }

  const dummy = new THREE.Object3D();
  let placed = 0;
  let attempts = 0;
  const maxAttempts = WILD_OAT_COUNT * 28;

  while (placed < WILD_OAT_COUNT && attempts < maxAttempts) {
    attempts++;
    let x, z;
    const zoneRoll = rng();

    if (zoneRoll < 0.24) {
      // Unmown Strada Bianca & Abbey Path sunlit road verges
      const anc = roadAnchors[Math.floor(rng() * roadAnchors.length)];
      const ang = rng() * Math.PI * 2;
      const off = 2.5 + rng() * 8.8;
      x = anc[0] + Math.cos(ang) * off;
      z = anc[1] + Math.sin(ang) * off;
    } else if (zoneRoll < 0.52) {
      // Foreground & sunny south/east meadow & sheep slopes
      x = -48.0 + rng() * 116.0;
      z = 2.0 + rng() * 86.0;
    } else if (zoneRoll < 0.66) {
      // Central Castle-Bastion-to-Lake olive bank & Belvedere/Abbey hillsides
      if (rng() < 0.55) {
        x = -48.0 + rng() * 84.0;
        z = -42.0 + rng() * 38.0;
      } else {
        x = 18.0 + rng() * 62.0;
        z = -52.0 + rng() * 76.0;
      }
    } else {
      // Rolling valley hillsides (r < 120m)
      const rad = Math.sqrt(rng()) * 120.0;
      const theta = rng() * Math.PI * 2;
      x = Math.cos(theta) * rad;
      z = Math.sin(theta) * rad;
    }

    const rDist = Math.hypot(x, z);
    if (rDist >= 120.0) continue;
    if (isInsideBuildingPad(x, z)) continue;
    if (getWaterMask(x, z) > 0.08) continue;

    const roadM = getRoadMask(x, z);
    if (roadM > 0.20) continue;
    if (getVineyardMask(x, z) > 0.20) continue;
    const lavM = getLavenderMask(x, z);
    if (lavM > 0.56) continue;

    // Organic noise-clustered drifts leaving open short-meadow clearings between tall fescue stands
    const vergeBoost = roadM > 0.02 ? 0.16 : 0.0;
    const drift =
      fbm(x * 0.042 + 13.7, z * 0.042 - 8.3, 3) * 0.68 +
      noise2D(x * 0.11 - 4.2, z * 0.11 + 7.1) * 0.32 +
      vergeBoost;
    if (drift < 0.48) continue;
    const driftProb = Math.min(1.0, (drift - 0.48) / 0.24);
    if (rng() > 0.22 + 0.78 * driftProb) continue;

    const h = getHeight(x, z);
    if (h <= 0.30 || h >= 34.5) continue;

    const norm = getNormal(x, z);
    if (norm.y < 0.52) continue;

    // Physical height 0.72m..1.15m tapered smoothly on steep banks & outer lavender field margin
    const slopeScale = 0.60 + 0.40 * Math.min(1, Math.max(0, (norm.y - 0.52) / 0.26));
    const lavFade = lavM > 0.18 ? 1.0 - ((lavM - 0.18) / 0.38) * 0.44 : 1.0;
    const driftHeight = 0.86 + 0.24 * driftProb;
    const scaleY = Math.min(1.20, Math.max(0.46, (0.76 + rng() * 0.34) * driftHeight * slopeScale * lavFade));
    const scaleXZ = (0.85 + rng() * 0.42) * (0.85 + 0.15 * slopeScale);
    const rootSink = 0.03 + (1.0 - norm.y) * 0.065;

    dummy.position.set(x, h - rootSink, z);
    dummy.rotation.set((rng() - 0.5) * 0.14, rng() * Math.PI * 2, (rng() - 0.5) * 0.14);
    dummy.scale.set(scaleXZ, scaleY, scaleXZ);
    dummy.updateMatrix();
    wildOatsMesh.setMatrixAt(placed, dummy.matrix);

    const i3 = placed * 3;
    terrainNormals[i3] = norm.x;
    terrainNormals[i3 + 1] = norm.y;
    terrainNormals[i3 + 2] = norm.z;

    const i4 = placed * 4;
    seeds[i4] = rng();
    seeds[i4 + 1] = rng();
    seeds[i4 + 2] = rng();
    seeds[i4 + 3] = scaleY;
    placed++;
  }

  oatGeo.setAttribute('aOatSeed', new THREE.InstancedBufferAttribute(seeds, 4));
  oatGeo.setAttribute('aOatTerrainNormal', new THREE.InstancedBufferAttribute(terrainNormals, 3));
  wildOatsMesh.count = placed;
  wildOatsMesh.instanceMatrix.needsUpdate = true;
  scene.add(wildOatsMesh);

  return wildOatsMesh;
}

// ============================================================================
// 1C. 9,500 True 3D Botanical Wildflower Clusters
//     (Tuscan Scarlet Poppies, White Oxeye Chamomile Daisies,
//      Golden Meadow Buttercups & Soft Azure Wild Cornflowers in Spatial Drifts)
// ============================================================================

function buildWildflowerClusterGeometry() {
  const positions = [];
  const normals = [];
  const uvs = []; // uv.x = radial 0..1 on petals, uv.y = vertical sway height 0..1
  const flowerParts = []; // 0.0 = stem/basal leaf, 1.0 = 3D cupped petal, 2.0 = raised flower center disc
  const indices = [];

  let vOff = 0;

  // 1. 4 radiating arched lanceolate basal leaves (4 triangles)
  for (let i = 0; i < 4; i++) {
    const ang = (i / 4) * Math.PI * 2 + 0.38;
    const dx = Math.cos(ang);
    const dz = Math.sin(ang);
    const tx = -dz;
    const tz = dx;
    const w = 0.028;
    const len = 0.125 + (i % 2) * 0.025;
    const hLeaf = 0.11 + (i % 2) * 0.035;

    positions.push(dx * 0.015 - tx * w, 0.018, dz * 0.015 - tz * w);
    normals.push(dx * 0.25, 0.96, dz * 0.25);
    uvs.push(0.0, 0.04);
    flowerParts.push(0.0);

    positions.push(dx * 0.015 + tx * w, 0.018, dz * 0.015 + tz * w);
    normals.push(dx * 0.25, 0.96, dz * 0.25);
    uvs.push(1.0, 0.04);
    flowerParts.push(0.0);

    positions.push(dx * len, hLeaf, dz * len);
    normals.push(dx * 0.38, 0.92, dz * 0.38);
    uvs.push(0.5, 0.24);
    flowerParts.push(0.0);

    indices.push(vOff, vOff + 1, vOff + 2);
    vOff += 3;
  }

  // 2. 3 slender arching stems + 3 true 3D cupped 6-petal flower heads (3 x (2 + 8) = 30 tris -> 34 tris total!)
  const stemSpecs = [
    { angle: 0.35, height: 0.44, lean: 0.075, radius: 0.078, tilt: 0.24, ox: 0.012, oz: 0.008 },
    { angle: 2.48, height: 0.37, lean: 0.105, radius: 0.070, tilt: 0.34, ox: -0.016, oz: 0.012 },
    { angle: 4.62, height: 0.31, lean: 0.115, radius: 0.064, tilt: 0.40, ox: 0.006, oz: -0.018 }
  ];

  for (const s of stemSpecs) {
    const dx = Math.cos(s.angle);
    const dz = Math.sin(s.angle);
    const tx = -dz;
    const tz = dx;

    const hx = s.ox + dx * s.lean;
    const hy = s.height;
    const hz = s.oz + dz * s.lean;

    // Slender tapered 2-triangle stem ribbon
    const wBot = 0.011;
    const wTop = 0.0065;
    const stemIdx = vOff;

    positions.push(s.ox - tx * wBot, 0.01, s.oz - tz * wBot);
    normals.push(-dx * 0.35, 0.93, -dz * 0.35);
    uvs.push(0.0, 0.02);
    flowerParts.push(0.0);

    positions.push(s.ox + tx * wBot, 0.01, s.oz + tz * wBot);
    normals.push(-dx * 0.35, 0.93, -dz * 0.35);
    uvs.push(1.0, 0.02);
    flowerParts.push(0.0);

    positions.push(hx - tx * wTop, hy - 0.008, hz - tz * wTop);
    normals.push(-dx * 0.35, 0.93, -dz * 0.35);
    uvs.push(0.0, 0.88);
    flowerParts.push(0.0);

    positions.push(hx + tx * wTop, hy - 0.008, hz + tz * wTop);
    normals.push(-dx * 0.35, 0.93, -dz * 0.35);
    uvs.push(1.0, 0.88);
    flowerParts.push(0.0);

    indices.push(stemIdx, stemIdx + 1, stemIdx + 2);
    indices.push(stemIdx + 1, stemIdx + 3, stemIdx + 2);
    vOff += 4;

    // Orthonormal local basis (U, N, V) for upward/outward tilted 3D cupped flower head
    const sinT = Math.sin(s.tilt);
    const cosT = Math.cos(s.tilt);
    const fnx = dx * sinT;
    const fny = cosT;
    const fnz = dz * sinT;

    // U = tx, 0, tz; V = N x U = (-fny*tz, fnz*tx - fnx*tz, fny*tx)
    const ux = tx;
    const uy = 0.0;
    const uz = tz;
    const vx = -fny * tz;
    const vy = fnz * tx - fnx * tz;
    const vz = fny * tx;

    const headPoint = (lu, lv, ln) => [
      hx + ux * lu + vx * lv + fnx * ln,
      hy + uy * lu + vy * lv + fny * ln,
      hz + uz * lu + vz * lv + fnz * ln
    ];

    // 6 distinct broad fan-wedge cupped petals around corolla center (6 triangles)
    const cupCenterIdx = vOff;
    const cPos = headPoint(0, 0, 0.0);
    positions.push(cPos[0], cPos[1], cPos[2]);
    normals.push(fnx, fny, fnz);
    uvs.push(0.0, 0.94);
    flowerParts.push(1.0);
    vOff += 1;

    const PETAL_COUNT = 6;
    const halfSpan = 0.40; // ~46 deg broad fan petal inside each 60 deg sector -> crisp inter-petal notches!
    const cupLift = s.radius * 0.36;

    for (let p = 0; p < PETAL_COUNT; p++) {
      const midA = (p / PETAL_COUNT) * Math.PI * 2 + s.angle * 0.5;
      const a1 = midA - halfSpan;
      const a2 = midA + halfSpan;

      const p1 = headPoint(Math.cos(a1) * s.radius, Math.sin(a1) * s.radius, cupLift);
      const p2 = headPoint(Math.cos(a2) * s.radius, Math.sin(a2) * s.radius, cupLift);

      // Slightly inward-cupped bowl normal for lush sunlit corolla shading
      const pnx = fnx * 0.86 - (ux * Math.cos(midA) + vx * Math.sin(midA)) * 0.32;
      const pny = fny * 0.86 - (uy * Math.cos(midA) + vy * Math.sin(midA)) * 0.32;
      const pnz = fnz * 0.86 - (uz * Math.cos(midA) + vz * Math.sin(midA)) * 0.32;
      const invPN = 1.0 / Math.hypot(pnx, pny, pnz);

      const pIdx = vOff;
      positions.push(p1[0], p1[1], p1[2]);
      normals.push(pnx * invPN, pny * invPN, pnz * invPN);
      uvs.push(1.0, 1.0);
      flowerParts.push(1.0);

      positions.push(p2[0], p2[1], p2[2]);
      normals.push(pnx * invPN, pny * invPN, pnz * invPN);
      uvs.push(1.0, 1.0);
      flowerParts.push(1.0);

      indices.push(cupCenterIdx, pIdx, pIdx + 1);
      vOff += 2;
    }

    // Raised 3D convex central stamen / disc dome (4-corner button = 2 triangles)
    const discR = s.radius * 0.31;
    const discLift = cupLift * 0.42 + 0.009;
    const dIdx = vOff;
    const discCorners = [
      [discR, 0, discLift],
      [0, discR, discLift + 0.004],
      [-discR, 0, discLift],
      [0, -discR, discLift + 0.004]
    ];
    for (const [du, dv, dn] of discCorners) {
      const dp = headPoint(du, dv, dn);
      positions.push(dp[0], dp[1], dp[2]);
      normals.push(fnx, fny, fnz);
      uvs.push(0.5, 0.96);
      flowerParts.push(2.0);
    }
    indices.push(dIdx, dIdx + 1, dIdx + 2);
    indices.push(dIdx, dIdx + 2, dIdx + 3);
    vOff += 4;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aFlowerPart', new THREE.Float32BufferAttribute(flowerParts, 1));
  geo.setIndex(indices);
  return geo;
}

function createWildflowerClusters(scene, sharedUniforms) {
  const WILDFLOWER_COUNT = 9500;
  const rng = makeRng(618033);
  const flowerGeo = buildWildflowerClusterGeometry();

  const seeds = new Float32Array(WILDFLOWER_COUNT * 4);
  const terrainNormals = new Float32Array(WILDFLOWER_COUNT * 3);

  const flowerMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.62,
    metalness: 0.0,
    side: THREE.DoubleSide
  });
  flowerMat.customProgramCacheKey = () => 'arcadia-wildflower-clusters-v1';

  flowerMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWindStrength = sharedUniforms.uWindStrength;
    shader.uniforms.uSunDir = sharedUniforms.uSunDir;
    shader.uniforms.uSunColor = sharedUniforms.uSunColor;
    shader.uniforms.uFogColor = sharedUniforms.uFogColor;
    shader.uniforms.uMistLevel = sharedUniforms.uMistLevel;
    shader.uniforms.uNightFactor = sharedUniforms.uNightFactor;
    shader.uniforms.uSunsetFactor = sharedUniforms.uSunsetFactor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aFlowerPart;
        attribute vec4 aFlowerSeed;
        attribute vec3 aFlowerTerrainNormal;
        uniform float uTime;
        uniform float uWindStrength;
        varying vec2 vFlUv;
        varying float vFlowerPart;
        varying vec4 vFlowerSeed;
        varying vec3 vFlWorldPos;
        varying vec3 vFlTerrainN;
        varying vec3 vFlWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vFlUv = uv;
        vFlowerPart = aFlowerPart;
        vFlowerSeed = aFlowerSeed;
        vFlTerrainN = normalize(aFlowerTerrainNormal);

        mat3 imF = mat3(instanceMatrix);
        vFlWorldN = normalize(mat3(modelMatrix) * (imF * objectNormal));

        vec3 instOrigin = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
        float bend = uv.y * uv.y;
        vec2 windDir = normalize(vec2(0.84, 0.54));
        float waveCoord = dot(instOrigin.xz, windDir) * 0.11 - uTime * (1.45 + uWindStrength * 1.10);
        float gust = sin(waveCoord + aFlowerSeed.x * 3.14159);
        float tremor = cos(uTime * 3.4 + aFlowerSeed.x * 12.56) * 0.18;
        float swayAmt = (0.08 + 0.24 * uWindStrength) * (0.50 + 0.50 * gust + tremor) * bend;

        vec2 worldDisp = windDir * swayAmt;
        vec2 localDisp = vec2(
          worldDisp.x * instanceMatrix[0][0] + worldDisp.y * instanceMatrix[0][2],
          worldDisp.x * instanceMatrix[2][0] + worldDisp.y * instanceMatrix[2][2]
        );
        float invScale2 = 1.0 / max(dot(instanceMatrix[0].xz, instanceMatrix[0].xz), 0.1);
        transformed.x += localDisp.x * invScale2;
        transformed.z += localDisp.y * invScale2;
        transformed.y -= abs(swayAmt) * 0.14;

        vec4 wpFl = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        vFlWorldPos = wpFl.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uMistLevel;
        uniform float uNightFactor;
        uniform float uSunsetFactor;
        varying vec2 vFlUv;
        varying float vFlowerPart;
        varying vec4 vFlowerSeed;
        varying vec3 vFlWorldPos;
        varying vec3 vFlTerrainN;
        varying vec3 vFlWorldN;

        vec3 fSrgb(vec3 c) {
          return pow(max(c, vec3(0.0)), vec3(2.2));
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float sp = vFlowerSeed.z;
        float hueJit = (vFlowerSeed.y - 0.5) * 0.10;
        float rPetal = clamp(vFlUv.x, 0.0, 1.0);

        vec3 stemGreen = mix(
          fSrgb(vec3(0.21, 0.34, 0.14)),
          fSrgb(vec3(0.32, 0.46, 0.19)),
          clamp(vFlUv.y, 0.0, 1.0)
        );

        vec3 petalCol = fSrgb(vec3(0.95, 0.93, 0.86));
        vec3 discCol  = fSrgb(vec3(0.88, 0.62, 0.13));

        if (sp < 0.5) {
          // Species 0: Tuscan Scarlet Poppy (Papaver rhoeas) - silky crimson petals + dark charcoal velvet center
          vec3 poppyBase = fSrgb(vec3(0.38, 0.04, 0.04));
          vec3 poppyRim  = fSrgb(vec3(0.83 + hueJit * 0.5, 0.14 + hueJit * 0.25, 0.10));
          petalCol = mix(poppyBase, poppyRim, smoothstep(0.08, 0.52, rPetal));
          discCol  = fSrgb(vec3(0.10, 0.085, 0.09));
        } else if (sp < 1.5) {
          // Species 1: White Oxeye Chamomile Daisy - warm ivory-white petals + golden-ochre convex disc
          vec3 daisyBase = fSrgb(vec3(0.86, 0.84, 0.74));
          vec3 daisyRim  = fSrgb(vec3(0.97, 0.95, 0.90 + hueJit * 0.2));
          petalCol = mix(daisyBase, daisyRim, smoothstep(0.10, 0.55, rPetal));
          discCol  = fSrgb(vec3(0.89, 0.63, 0.12));
        } else if (sp < 2.5) {
          // Species 2: Golden Meadow Buttercup - glossy butter-gold petals + deep saffron stamen center
          vec3 cupBase = fSrgb(vec3(0.82, 0.52, 0.06));
          vec3 cupRim  = fSrgb(vec3(0.96, 0.76 + hueJit * 0.4, 0.12));
          petalCol = mix(cupBase, cupRim, smoothstep(0.12, 0.62, rPetal));
          discCol  = fSrgb(vec3(0.70, 0.44, 0.07));
        } else {
          // Species 3: Soft Azure Wild Cornflower - periwinkle-azure florets + deep plum-indigo heart
          vec3 cornBase = fSrgb(vec3(0.22, 0.26, 0.58));
          vec3 cornRim  = fSrgb(vec3(0.29 + hueJit * 0.3, 0.49 + hueJit * 0.3, 0.85));
          petalCol = mix(cornBase, cornRim, smoothstep(0.12, 0.65, rPetal));
          discCol  = fSrgb(vec3(0.17, 0.14, 0.29));
        }

        vec3 flCol = stemGreen;
        if (vFlowerPart > 1.5) {
          flCol = discCol;
        } else if (vFlowerPart > 0.5) {
          // Blend subtle throat shadow right around the central disc
          flCol = mix(discCol, petalCol, smoothstep(0.08, 0.28, rPetal));
        }

        diffuseColor.rgb *= flCol;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 twoSidedFlN = normalize(vFlWorldN) * (gl_FrontFacing ? 1.0 : -1.0);
        twoSidedFlN.y = max(twoSidedFlN.y, 0.24);
        twoSidedFlN = normalize(twoSidedFlN);

        vec3 flUp = normalize(mix(vec3(0.0, 1.0, 0.0), vFlTerrainN, 0.65));
        float threeDWeight = vFlowerPart > 0.5 ? 0.68 : 0.32;
        vec3 flWorldN = normalize(mix(flUp, twoSidedFlN, threeDWeight));
        normal = normalize((viewMatrix * vec4(flWorldN, 0.0)).xyz);`
      )
      .replace(
        '#include <opaque_fragment>',
        `// Silky backlit petal translucency in golden sunset light
        vec3 fViewVec = vFlWorldPos - cameraPosition;
        float fCamDist = length(fViewVec);
        vec3 fViewDir = fViewVec / max(fCamDist, 0.001);
        if (vFlowerPart > 0.5 && vFlowerPart < 1.5) {
          float petalSSS = pow(max(dot(fViewDir, uSunDir), 0.0), 2.2) * (0.28 + 0.72 * vFlUv.x);
          outgoingLight += uSunColor * diffuseColor.rgb * (0.14 + 0.72 * petalSSS) * (0.55 + 0.60 * uSunsetFactor) * (1.0 - uNightFactor * 0.92);
        }

        float fLowH = 1.0 - smoothstep(-1.0, 20.0, vFlWorldPos.y);
        float fDistFade = smoothstep(24.0, 165.0, fCamDist);
        float fMist = clamp(fLowH * fDistFade * (0.12 + 0.40 * uMistLevel), 0.0, 0.58);
        float fSunScat = pow(max(dot(fViewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 fMistTint = mix(uFogColor, uSunColor * 1.12, fSunScat * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, fMistTint, fMist);
        #include <opaque_fragment>`
      );
  };

  const wildflowersMesh = new THREE.InstancedMesh(flowerGeo, flowerMat, WILDFLOWER_COUNT);
  wildflowersMesh.name = 'ArcadiaWildflowerClusters';
  wildflowersMesh.castShadow = false;
  wildflowersMesh.receiveShadow = true;
  wildflowersMesh.frustumCulled = false;

  const roadAnchors = [];
  for (const path of [MAIN_ROAD, ABBEY_PATH]) {
    for (let i = 0; i < path.length - 1; i++) {
      const [ax, az] = path[i];
      const [bx, bz] = path[i + 1];
      const segLen = Math.hypot(bx - ax, bz - az);
      const steps = Math.max(2, Math.ceil(segLen / 1.8));
      for (let s = 0; s < steps; s++) {
        const t = s / steps;
        roadAnchors.push([ax + (bx - ax) * t, az + (bz - az) * t]);
      }
    }
  }

  const dummy = new THREE.Object3D();
  let placed = 0;
  let attempts = 0;
  const maxAttempts = WILDFLOWER_COUNT * 28;

  while (placed < WILDFLOWER_COUNT && attempts < maxAttempts) {
    attempts++;
    let x, z;
    const zoneRoll = rng();

    if (zoneRoll < 0.25) {
      // Sunlit Strada Bianca & Abbey Path wildflower borders
      const anc = roadAnchors[Math.floor(rng() * roadAnchors.length)];
      const ang = rng() * Math.PI * 2;
      const off = 2.3 + rng() * 8.2;
      x = anc[0] + Math.cos(ang) * off;
      z = anc[1] + Math.sin(ang) * off;
    } else if (zoneRoll < 0.56) {
      // Foreground Hero Vista & sunny South-East pastures
      x = -46.0 + rng() * 114.0;
      z = 2.0 + rng() * 84.0;
    } else if (zoneRoll < 0.70) {
      // Central Castle-Bastion-to-Lake olive bank & Belvedere/Abbey/Lavender margins
      if (rng() < 0.52) {
        x = -48.0 + rng() * 84.0;
        z = -42.0 + rng() * 38.0;
      } else {
        x = 18.0 + rng() * 64.0;
        z = -50.0 + rng() * 74.0;
      }
    } else {
      // Rolling inner valley meadows (r < 118m)
      const rad = Math.sqrt(rng()) * 118.0;
      const theta = rng() * Math.PI * 2;
      x = Math.cos(theta) * rad;
      z = Math.sin(theta) * rad;
    }

    const rDist = Math.hypot(x, z);
    if (rDist >= 118.0) continue;
    if (isInsideBuildingPad(x, z)) continue;
    if (getWaterMask(x, z) > 0.08) continue;

    const roadM = getRoadMask(x, z);
    if (roadM > 0.18) continue;
    if (getVineyardMask(x, z) > 0.22) continue;
    const lavM = getLavenderMask(x, z);
    if (lavM > 0.56) continue;

    // Botanical colony clustering
    const colony = fbm(x * 0.054 - 3.8, z * 0.054 + 9.2, 3) + (roadM > 0.02 ? 0.12 : 0.0) + (lavM > 0.16 ? 0.08 : 0.0);
    if (colony < 0.44) continue;
    if (rng() > 0.25 + Math.min(0.75, (colony - 0.44) * 2.6)) continue;

    const h = getHeight(x, z);
    if (h <= 0.30 || h >= 33.5) continue;

    const norm = getNormal(x, z);
    if (norm.y < 0.54) continue;

    // Natural spatial species drifts across the valley
    const spA = fbm(x * 0.029 + 6.4, z * 0.029 - 4.9, 3) + (rng() - 0.5) * 0.14;
    const spB = fbm(x * 0.032 - 11.2, z * 0.032 + 5.7, 3) + (rng() - 0.5) * 0.14;
    let speciesId = 1.0; // White Oxeye Chamomile Daisy
    if (spA > 0.52 && spB > 0.47) {
      speciesId = 0.0; // Tuscan Scarlet Poppy
    } else if (spA <= 0.51 && spB <= 0.46) {
      speciesId = 2.0; // Golden Meadow Buttercup
    } else if (spA > 0.52 && spB <= 0.47) {
      speciesId = 3.0; // Soft Azure Wild Cornflower
    }

    const slopeScale = 0.65 + 0.35 * Math.min(1, Math.max(0, (norm.y - 0.54) / 0.24));
    const lavFade = lavM > 0.18 ? 1.0 - ((lavM - 0.18) / 0.38) * 0.42 : 1.0;
    const scaleXZ = (0.88 + rng() * 0.46) * (0.86 + 0.14 * slopeScale);
    const scaleY = (0.90 + rng() * 0.48) * slopeScale * lavFade;
    const rootSink = 0.025 + (1.0 - norm.y) * 0.055;

    dummy.position.set(x, h - rootSink, z);
    dummy.rotation.set((rng() - 0.5) * 0.12, rng() * Math.PI * 2, (rng() - 0.5) * 0.12);
    dummy.scale.set(scaleXZ, scaleY, scaleXZ);
    dummy.updateMatrix();
    wildflowersMesh.setMatrixAt(placed, dummy.matrix);

    const i3 = placed * 3;
    terrainNormals[i3] = norm.x;
    terrainNormals[i3 + 1] = norm.y;
    terrainNormals[i3 + 2] = norm.z;

    const i4 = placed * 4;
    seeds[i4] = rng();
    seeds[i4 + 1] = rng();
    seeds[i4 + 2] = speciesId;
    seeds[i4 + 3] = scaleY;
    placed++;
  }

  flowerGeo.setAttribute('aFlowerSeed', new THREE.InstancedBufferAttribute(seeds, 4));
  flowerGeo.setAttribute('aFlowerTerrainNormal', new THREE.InstancedBufferAttribute(terrainNormals, 3));
  wildflowersMesh.count = placed;
  wildflowersMesh.instanceMatrix.needsUpdate = true;
  scene.add(wildflowersMesh);

  return wildflowersMesh;
}

// ============================================================================
// 1D. 4,000 Shoreline Reeds, Cattails (Typha), & Water Sedges
//     (5 Tall Arching Ribbon Blades + 1-2 Cylindrical Stalks w/ Velvet Cattail Spikes)
// ============================================================================

function buildShorelineReedGeometry() {
  const positions = [];
  const normals = [];
  const uvs = [];
  const reedParts = []; // 0.0 = green reed blade, 1.0 = woody stalk & terminal spike, 2.0 = dark-velvet brown Typha cattail head
  const stalkGroups = []; // 0.0 = sedge/reed blades, 1.0 = primary cattail stalk, 2.0 = optional second cattail stalk
  const indices = [];

  let vOff = 0;

  // 1. 5 tall arching aquatic sedge / reed ribbon blades (5 x 5 = 25 tris)
  const bladeSpecs = [
    { angle: 0.18, height: 1.32, width: 0.048, lean: 0.28, ox: 0.032, oz: 0.015 },
    { angle: 1.42, height: 1.12, width: 0.044, lean: 0.34, ox: -0.025, oz: 0.035 },
    { angle: 2.68, height: 1.24, width: 0.046, lean: 0.30, ox: -0.038, oz: -0.016 },
    { angle: 3.95, height: 0.96, width: 0.042, lean: 0.36, ox: 0.012, oz: -0.038 },
    { angle: 5.18, height: 1.18, width: 0.045, lean: 0.26, ox: 0.036, oz: -0.022 }
  ];

  for (const b of bladeSpecs) {
    const cosA = Math.cos(b.angle);
    const sinA = Math.sin(b.angle);
    const tx = -sinA;
    const tz = cosA;
    const lx = cosA;
    const lz = sinA;

    const rows = [
      { t: 0.0, w: 1.0 },
      { t: 0.38, w: 0.82 },
      { t: 0.74, w: 0.46 }
    ];

    const base = vOff;
    for (const r of rows) {
      const y = r.t * b.height;
      const curve = r.t * r.t * b.lean;
      const hw = b.width * 0.5 * r.w;
      const cx = b.ox + lx * curve;
      const cz = b.oz + lz * curve;

      const slope = 2.0 * r.t * b.lean;
      const inv = 1.0 / Math.hypot(b.height, slope);
      const nx = -lx * b.height * inv;
      const ny = slope * inv;
      const nz = -lz * b.height * inv;

      positions.push(cx - tx * hw, y, cz - tz * hw);
      normals.push(nx - tx * 0.18, ny, nz - tz * 0.18);
      uvs.push(0.0, r.t);
      reedParts.push(0.0);
      stalkGroups.push(0.0);

      positions.push(cx + tx * hw, y, cz + tz * hw);
      normals.push(nx + tx * 0.18, ny, nz + tz * 0.18);
      uvs.push(1.0, r.t);
      reedParts.push(0.0);
      stalkGroups.push(0.0);
    }

    const tipSlope = 2.0 * b.lean;
    const tipInv = 1.0 / Math.hypot(b.height, tipSlope);
    positions.push(b.ox + lx * b.lean, b.height - 0.02, b.oz + lz * b.lean);
    normals.push(-lx * b.height * tipInv, tipSlope * tipInv, -lz * b.height * tipInv);
    uvs.push(0.5, 1.0);
    reedParts.push(0.0);
    stalkGroups.push(0.0);

    indices.push(base + 0, base + 1, base + 2);
    indices.push(base + 1, base + 3, base + 2);
    indices.push(base + 2, base + 3, base + 4);
    indices.push(base + 3, base + 5, base + 4);
    indices.push(base + 4, base + 5, base + 6);
    vOff += 7;
  }

  // 2. Helper to build a slender cylindrical stalk + plump 3D velvety Typha cattail spike
  const addCattailStalk = (groupId, angle, totalH, lean, ox, oz) => {
    const lx = Math.cos(angle);
    const lz = Math.sin(angle);
    const tx = -lz;
    const tz = lx;

    const spine = (t) => ({
      x: ox + lx * (t * t * lean),
      y: t * totalH,
      z: oz + lz * (t * t * lean)
    });

    // A. Stiff 3-sided cylindrical woody stalk from t = 0.0 to t = 0.74 (6 tris)
    const stalkRBot = 0.011;
    const stalkRTop = 0.008;
    const pBot = spine(0.0);
    const pTop = spine(0.745);
    const stBase = vOff;

    for (let k = 0; k < 3; k++) {
      const a = (k / 3) * Math.PI * 2 + angle;
      const rx = Math.cos(a);
      const rz = Math.sin(a);
      positions.push(pBot.x + rx * stalkRBot, pBot.y, pBot.z + rz * stalkRBot);
      normals.push(rx, 0.12, rz);
      uvs.push(k / 3, 0.0);
      reedParts.push(1.0);
      stalkGroups.push(groupId);
    }
    for (let k = 0; k < 3; k++) {
      const a = (k / 3) * Math.PI * 2 + angle;
      const rx = Math.cos(a);
      const rz = Math.sin(a);
      positions.push(pTop.x + rx * stalkRTop, pTop.y, pTop.z + rz * stalkRTop);
      normals.push(rx, 0.12, rz);
      uvs.push(k / 3, 0.745);
      reedParts.push(1.0);
      stalkGroups.push(groupId);
    }
    for (let k = 0; k < 3; k++) {
      const kn = (k + 1) % 3;
      indices.push(stBase + k, stBase + kn, stBase + 3 + k);
      indices.push(stBase + kn, stBase + 3 + kn, stBase + 3 + k);
    }
    vOff += 6;

    // B. Plump 5-sided closed cylindrical velvety dark-brown Typha seed spike (t = 0.735..0.915, 20 tris)
    const SIDES = 5;
    const headR = 0.031;
    const hBot = spine(0.735);
    const hLow = spine(0.755);
    const hHigh = spine(0.895);
    const hCap = spine(0.915);

    const headBase = vOff;
    positions.push(hBot.x, hBot.y, hBot.z);
    normals.push(0, -0.95, 0);
    uvs.push(0.5, 0.735);
    reedParts.push(2.0);
    stalkGroups.push(groupId);

    for (const [sp, nyBias, tv] of [
      [hLow, -0.25, 0.755],
      [hHigh, 0.25, 0.895]
    ]) {
      for (let k = 0; k < SIDES; k++) {
        const a = (k / SIDES) * Math.PI * 2 + angle;
        const rx = Math.cos(a);
        const rz = Math.sin(a);
        const inv = 1.0 / Math.hypot(1.0, nyBias);
        positions.push(sp.x + rx * headR, sp.y, sp.z + rz * headR);
        normals.push(rx * inv, nyBias * inv, rz * inv);
        uvs.push(k / SIDES, tv);
        reedParts.push(2.0);
        stalkGroups.push(groupId);
      }
    }

    positions.push(hCap.x, hCap.y, hCap.z);
    normals.push(0, 0.95, 0);
    uvs.push(0.5, 0.915);
    reedParts.push(2.0);
    stalkGroups.push(groupId);

    const ringLow = headBase + 1;
    const ringHigh = headBase + 1 + SIDES;
    const capTop = headBase + 1 + SIDES * 2;
    for (let k = 0; k < SIDES; k++) {
      const kn = (k + 1) % SIDES;
      indices.push(headBase, ringLow + kn, ringLow + k);
      indices.push(ringLow + k, ringLow + kn, ringHigh + k);
      indices.push(ringLow + kn, ringHigh + kn, ringHigh + k);
      indices.push(ringHigh + k, ringHigh + kn, capTop);
    }
    vOff += 2 + SIDES * 2;

    // C. Slender terminal pale-ochre male spike tip protruding from top of cattail head (2 crossed tris)
    const tipBot = spine(0.91);
    const tipTop = spine(1.0);
    const wSpike = 0.0065;
    const spIdx = vOff;

    positions.push(tipBot.x - tx * wSpike, tipBot.y, tipBot.z - tz * wSpike);
    normals.push(-lx, 0.2, -lz);
    uvs.push(0.0, 0.91);
    reedParts.push(1.0);
    stalkGroups.push(groupId);

    positions.push(tipBot.x + tx * wSpike, tipBot.y, tipBot.z + tz * wSpike);
    normals.push(-lx, 0.2, -lz);
    uvs.push(1.0, 0.91);
    reedParts.push(1.0);
    stalkGroups.push(groupId);

    positions.push(tipTop.x, tipTop.y, tipTop.z);
    normals.push(0, 1.0, 0);
    uvs.push(0.5, 1.0);
    reedParts.push(1.0);
    stalkGroups.push(groupId);

    positions.push(tipBot.x - lx * wSpike, tipBot.y, tipBot.z - lz * wSpike);
    normals.push(tx, 0.2, tz);
    uvs.push(0.0, 0.91);
    reedParts.push(1.0);
    stalkGroups.push(groupId);

    positions.push(tipBot.x + lx * wSpike, tipBot.y, tipBot.z + lz * wSpike);
    normals.push(tx, 0.2, tz);
    uvs.push(1.0, 0.91);
    reedParts.push(1.0);
    stalkGroups.push(groupId);

    indices.push(spIdx, spIdx + 1, spIdx + 2);
    indices.push(spIdx + 3, spIdx + 4, spIdx + 2);
    vOff += 5;
  };

  addCattailStalk(1.0, 0.85, 1.38, 0.12, 0.014, 0.012);
  addCattailStalk(2.0, 3.55, 1.16, 0.15, -0.018, -0.014);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aReedPart', new THREE.Float32BufferAttribute(reedParts, 1));
  geo.setAttribute('aStalkGroup', new THREE.Float32BufferAttribute(stalkGroups, 1));
  geo.setIndex(indices);
  return geo;
}

function isClearForAquaticFlora(x, z, isLily = false) {
  // 1. Stone Bridge roadway, masonry abutments & central stream arch at [-38, -4], rotY = 0.85
  const bPos = LANDMARKS.bridge.pos;
  const bCos = Math.cos(LANDMARKS.bridge.rotY);
  const bSin = Math.sin(LANDMARKS.bridge.rotY);
  const dbx = x - bPos[0];
  const dbz = z - bPos[2];
  const localBX = dbx * bCos - dbz * bSin;
  const localBZ = dbx * bSin + dbz * bCos;
  if (Math.abs(localBX) < 8.2 && Math.abs(localBZ) < 3.05) return false;
  if (!isLily && Math.hypot(dbx, dbz) < 3.4) return false;

  // 2. Wooden Pier deck & pilings at [8.0, 0.28, 26.5], rotY = 0.12
  const pPos = LANDMARKS.pier.pos;
  const pCos = Math.cos(LANDMARKS.pier.rotY);
  const pSin = Math.sin(LANDMARKS.pier.rotY);
  const dpx = x - pPos[0];
  const dpz = z - pPos[2];
  const localPX = dpx * pCos - dpz * pSin;
  const localPZ = dpx * pSin + dpz * pCos;
  const pierPadX = isLily ? 2.0 : 2.15;
  if (Math.abs(localPX) < pierPadX && localPZ > -6.65 && localPZ < 2.35) return false;

  // 3. Moored Rowboat hull clearance at [4.2, 0.04, 21.8]
  const rbPos = LANDMARKS.rowboat.pos;
  if (Math.hypot(x - rbPos[0], z - rbPos[2]) < (isLily ? 2.45 : 2.75)) return false;

  // 4. Belvedere pavilion, Fountain terrace & western peninsula tip reflection window
  if (Math.hypot(x - LANDMARKS.belvedere.pos[0], z - LANDMARKS.belvedere.pos[2]) < 6.8) return false;
  if (Math.hypot(x - LANDMARKS.fountain.pos[0], z - LANDMARKS.fountain.pos[2]) < 5.2) return false;
  if (!isLily && x > 13.2 && x < 18.8 && z > 3.2 && z < 8.2) return false;

  // 5. Turbulent waterfall plunge-pool core
  if (Math.hypot(x - LANDMARKS.waterfall.bottom[0], z - LANDMARKS.waterfall.bottom[2]) < 6.5) return false;

  return true;
}

function createShorelineReeds(scene, sharedUniforms) {
  const REED_COUNT = 4000;
  const rng = makeRng(449107);
  const reedGeo = buildShorelineReedGeometry();

  const seeds = new Float32Array(REED_COUNT * 4);

  const reedMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.72,
    metalness: 0.0,
    side: THREE.DoubleSide
  });
  reedMat.customProgramCacheKey = () => 'arcadia-shoreline-reeds-typha-v1';

  reedMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWindStrength = sharedUniforms.uWindStrength;
    shader.uniforms.uSunDir = sharedUniforms.uSunDir;
    shader.uniforms.uSunColor = sharedUniforms.uSunColor;
    shader.uniforms.uFogColor = sharedUniforms.uFogColor;
    shader.uniforms.uMistLevel = sharedUniforms.uMistLevel;
    shader.uniforms.uNightFactor = sharedUniforms.uNightFactor;
    shader.uniforms.uSunsetFactor = sharedUniforms.uSunsetFactor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aReedPart;
        attribute float aStalkGroup;
        attribute vec4 aReedSeed;
        uniform float uTime;
        uniform float uWindStrength;
        varying vec2 vReedUv;
        varying float vReedPart;
        varying vec4 vReedSeed;
        varying vec3 vReedWorldPos;
        varying vec3 vReedWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vReedUv = uv;
        vReedPart = aReedPart;
        vReedSeed = aReedSeed;

        // Gate 1-2 cattail stalks per clump via aReedSeed.z so clumps vary organically
        float stalkActive = 1.0;
        if (aStalkGroup > 1.5 && aReedSeed.z < 0.52) {
          stalkActive = 0.0;
        } else if (aStalkGroup > 0.5 && aReedSeed.z < 0.12) {
          stalkActive = 0.0;
        }
        transformed *= stalkActive;

        mat3 imR = mat3(instanceMatrix);
        vReedWorldN = normalize(mat3(modelMatrix) * (imR * objectNormal));

        vec3 instOrigin = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
        // Woody cattail stalks sway more stiffly than supple ribbon sedge blades
        float stiffness = aReedPart > 0.5 ? 0.58 : 1.0;
        float bend = pow(clamp(uv.y, 0.0, 1.0), 1.75) * stiffness * stalkActive;

        vec2 windDir = normalize(vec2(0.84, 0.54));
        float wave = sin(dot(instOrigin.xz, windDir) * 0.13 - uTime * (1.28 + uWindStrength * 0.95) + aReedSeed.x * 6.2831);
        float ripple = cos(uTime * 2.35 + instOrigin.x * 0.25 + aReedSeed.y * 6.2831) * 0.24;
        float swayAmt = (0.10 + 0.28 * uWindStrength) * (0.52 + 0.48 * wave + ripple) * bend;

        vec2 worldDisp = windDir * swayAmt;
        vec2 localDisp = vec2(
          worldDisp.x * instanceMatrix[0][0] + worldDisp.y * instanceMatrix[0][2],
          worldDisp.x * instanceMatrix[2][0] + worldDisp.y * instanceMatrix[2][2]
        );
        float invScale2 = 1.0 / max(dot(instanceMatrix[0].xz, instanceMatrix[0].xz), 0.1);
        transformed.x += localDisp.x * invScale2;
        transformed.z += localDisp.y * invScale2;
        transformed.y -= abs(swayAmt) * 0.14;

        vec4 wpReed = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        vReedWorldPos = wpReed.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uMistLevel;
        uniform float uNightFactor;
        uniform float uSunsetFactor;
        varying vec2 vReedUv;
        varying float vReedPart;
        varying vec4 vReedSeed;
        varying vec3 vReedWorldPos;
        varying vec3 vReedWorldN;
        float rCustomRough = 0.72;

        vec3 rSrgb(vec3 c) {
          return pow(max(c, vec3(0.0)), vec3(2.2));
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        vec3 rViewVec = cameraPosition - vReedWorldPos;
        vec3 rV = normalize(rViewVec);
        vec3 rN = normalize(vReedWorldN) * (gl_FrontFacing ? 1.0 : -1.0);

        vec3 reedCol;
        float rough = 0.68;

        if (vReedPart > 1.5) {
          // Velvety dark umber-brown Typha cattail seed spike with warm cinnamon grazing fuzz sheen
          vec3 umberCore   = rSrgb(vec3(0.17, 0.095, 0.052));
          vec3 velvetFuzz  = rSrgb(vec3(0.41, 0.23, 0.115));
          float fresnelFuzz = pow(1.0 - clamp(abs(dot(rN, rV)), 0.0, 1.0), 2.0);
          reedCol = mix(umberCore, velvetFuzz, clamp(fresnelFuzz * 0.85 + (vReedSeed.y - 0.5) * 0.15, 0.0, 1.0));
          rough = 0.94;
        } else if (vReedPart > 0.5) {
          // Stiff cylindrical olive-ochre woody culm & pale straw terminal male spike
          vec3 stalkOlive = rSrgb(vec3(0.36, 0.42, 0.19));
          vec3 stalkStraw = rSrgb(vec3(0.68, 0.60, 0.33));
          reedCol = mix(stalkOlive, stalkStraw, smoothstep(0.45, 0.95, vReedUv.y));
          rough = 0.74;
        } else {
          // Aquatic sedge & Phragmites reed ribbon blades: deep viridian-olive base -> warm golden-straw tips
          vec3 baseGreen = rSrgb(vec3(0.19, 0.34, 0.13));
          vec3 midReed   = mix(rSrgb(vec3(0.30, 0.47, 0.18)), rSrgb(vec3(0.43, 0.49, 0.21)), vReedSeed.y);
          vec3 tipStraw  = rSrgb(vec3(0.67, 0.59, 0.29));
          reedCol = mix(baseGreen, midReed, smoothstep(0.0, 0.55, vReedUv.y));
          reedCol = mix(reedCol, tipStraw, smoothstep(0.62, 1.0, vReedUv.y));
          rough = 0.64;
        }

        // Capillary wet root darkening & glistening sheen right at WATER_Y = 0.0
        float wetBand = 1.0 - smoothstep(${WATER_Y.toFixed(2)} - 0.06, ${WATER_Y.toFixed(2)} + 0.32, vReedWorldPos.y);
        reedCol *= mix(1.0, 0.50, wetBand);
        rCustomRough = mix(rough, 0.20, wetBand);

        diffuseColor.rgb *= reedCol;`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = rCustomRough;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 twoSidedRN = normalize(vReedWorldN) * (gl_FrontFacing ? 1.0 : -1.0);
        twoSidedRN.y = max(twoSidedRN.y, 0.16);
        twoSidedRN = normalize(twoSidedRN);

        // Preserve full 3D cylindrical normal on plump cattail heads, softer upward blend on ribbon blades
        float cylWeight = vReedPart > 1.5 ? 0.86 : (0.34 + 0.30 * vReedUv.y);
        vec3 reedWorldN = normalize(mix(vec3(0.0, 1.0, 0.0), twoSidedRN, cylWeight));
        normal = normalize((viewMatrix * vec4(reedWorldN, 0.0)).xyz);`
      )
      .replace(
        '#include <opaque_fragment>',
        `vec3 rEyeVec = vReedWorldPos - cameraPosition;
        float rCamDist = length(rEyeVec);
        vec3 rViewDir = rEyeVec / max(rCamDist, 0.001);

        // Translucent sunlit chlorophyll glow on reed blades (not on opaque dark cattail spikes)
        if (vReedPart < 0.5) {
          float rBack = pow(max(dot(rViewDir, uSunDir), 0.0), 2.3);
          float rSss = (0.12 + 0.76 * rBack) * pow(clamp(vReedUv.y, 0.0, 1.0), 1.3);
          outgoingLight += uSunColor * diffuseColor.rgb * rSss * (0.55 + 0.65 * uSunsetFactor) * (1.0 - uNightFactor * 0.92);
        }

        float rLowH = 1.0 - smoothstep(-1.0, 20.0, vReedWorldPos.y);
        float rDistFade = smoothstep(24.0, 165.0, rCamDist);
        float rMist = clamp(rLowH * rDistFade * (0.12 + 0.40 * uMistLevel), 0.0, 0.58);
        float rSunScat = pow(max(dot(rViewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 rMistTint = mix(uFogColor, uSunColor * 1.12, rSunScat * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, rMistTint, rMist);
        #include <opaque_fragment>`
      );
  };

  // Pre-scan valid shallow-water & wet-bank marsh anchor cells so all 4,000 clumps place fast & organically
  const shorelineAnchors = [];
  for (let z = -48.0; z <= 94.0; z += 0.85) {
    for (let x = -92.0; x <= 92.0; x += 0.85) {
      const rDist = Math.hypot(x, z);
      if (rDist >= 104.5) continue;
      const h = getHeight(x, z);
      if (h < WATER_Y - 0.22 || h > WATER_Y + 0.45) continue;
      if (getWaterMask(x, z) < 0.04) continue;
      if (getRoadMask(x, z) > 0.08) continue;
      if (!isClearForAquaticFlora(x, z, false)) continue;

      // Coherent marsh clumping + boosted cove pockets, leaving ~40% open shoreline for crystal-clear lake reflections!
      let marshScore =
        fbm(x * 0.082 + 5.7, z * 0.082 - 3.9, 3) * 0.72 +
        noise2D(x * 0.21 - 2.4, z * 0.21 + 6.8) * 0.28;

      // Boost around Stone Bridge banks, Wooden Pier margins, Belvedere north/south flanks, and stream edges
      const dBridge = Math.hypot(x - LANDMARKS.bridge.pos[0], z - LANDMARKS.bridge.pos[2]);
      if (dBridge > 3.5 && dBridge < 13.5) marshScore += 0.16;

      const dPier = Math.hypot(x - LANDMARKS.pier.pos[0], z - LANDMARKS.pier.pos[2]);
      if (dPier > 3.2 && dPier < 13.0) marshScore += 0.15;

      const dBelv = Math.hypot(x - 23.0, z - 5.8);
      if (dBelv > 6.8 && dBelv < 15.5 && Math.abs(z - 5.8) > 3.4) marshScore += 0.15;

      const dStream = Math.min(distToPolyline(x, z, STREAM_INLET), distToPolyline(x, z, STREAM_OUTLET));
      if (dStream > 2.2 && dStream < 6.8) marshScore += 0.13;

      if (marshScore < 0.49) continue;
      shorelineAnchors.push({ x, z, score: Math.min(1.0, (marshScore - 0.49) / 0.30) });
    }
  }

  const reedsMesh = new THREE.InstancedMesh(reedGeo, reedMat, REED_COUNT);
  reedsMesh.name = 'ArcadiaShorelineReeds';
  reedsMesh.castShadow = false;
  reedsMesh.receiveShadow = true;
  reedsMesh.frustumCulled = false;

  const dummy = new THREE.Object3D();
  let placed = 0;
  let attempts = 0;
  const maxAttempts = REED_COUNT * 18;

  while (placed < REED_COUNT && shorelineAnchors.length > 0 && attempts < maxAttempts) {
    attempts++;
    const anc = shorelineAnchors[Math.floor(rng() * shorelineAnchors.length)];
    if (rng() > 0.25 + 0.75 * anc.score) continue;

    const x = anc.x + (rng() - 0.5) * 1.15;
    const z = anc.z + (rng() - 0.5) * 1.15;
    if (Math.hypot(x, z) >= 105.0) continue;

    const h = getHeight(x, z);
    if (h < WATER_Y - 0.22 || h > WATER_Y + 0.45) continue;
    if (getWaterMask(x, z) < 0.03 || getRoadMask(x, z) > 0.08) continue;
    if (!isClearForAquaticFlora(x, z, false)) continue;

    // Deeper wet-footed reeds grow taller (0.85m..1.60m), upper dry-bank sedges taper shorter
    const waterBonus = h < WATER_Y + 0.10 ? 1.06 : 0.90;
    const scaleY = Math.min(1.22, Math.max(0.66, (0.74 + rng() * 0.42) * waterBonus * (0.88 + 0.18 * anc.score)));
    const scaleXZ = 0.84 + rng() * 0.42;

    dummy.position.set(x, h - 0.04, z);
    dummy.rotation.set((rng() - 0.5) * 0.10, rng() * Math.PI * 2, (rng() - 0.5) * 0.10);
    dummy.scale.set(scaleXZ, scaleY, scaleXZ);
    dummy.updateMatrix();
    reedsMesh.setMatrixAt(placed, dummy.matrix);

    const i4 = placed * 4;
    seeds[i4] = rng();
    seeds[i4 + 1] = rng();
    // Outer drier bank edges favor pure sedge blades; wet water margins favor 1-2 plump cattail spikes
    seeds[i4 + 2] = h > WATER_Y + 0.26 ? rng() * 0.58 : 0.14 + rng() * 0.86;
    seeds[i4 + 3] = scaleY;
    placed++;
  }

  reedGeo.setAttribute('aReedSeed', new THREE.InstancedBufferAttribute(seeds, 4));
  reedsMesh.count = placed;
  reedsMesh.instanceMatrix.needsUpdate = true;
  scene.add(reedsMesh);

  return reedsMesh;
}

// ============================================================================
// 1E. 260 Floating Water-Lily Pads & Nymphaea Lotus Blossoms
//     (3D V-Notched Upturned-Rim Pads + 30% Ivory/Blush-Pink Blossoms w/ Wave Bobbing)
// ============================================================================

function buildWaterLilyGeometry() {
  const positions = [];
  const normals = [];
  const uvs = []; // uv.x = normalized radial 0..1, uv.y = angular / petal progress
  const lilyParts = []; // 0.0 = floating notched lily pad, 1.0 = cupped lotus petals, 2.0 = golden stamen center
  const indices = [];

  let vOff = 0;

  // 1. 3D V-Notched Circular Floating Lily-Pad Disc (radius = 0.22m, upturned 1.4cm rim, 42 tris)
  const SECTORS = 14;
  const notchHalf = 0.27; // classic ~31 deg basal V-notch sinus cleft
  const startA = notchHalf;
  const spanA = Math.PI * 2.0 - notchHalf * 2.0;
  const rInner = 0.162;
  const rOuter = 0.225;
  const rimLift = 0.015;

  const centerIdx = vOff;
  positions.push(0.0, 0.002, 0.0);
  normals.push(0.0, 1.0, 0.0);
  uvs.push(0.0, 0.5);
  lilyParts.push(0.0);
  vOff += 1;

  const innerStart = vOff;
  for (let i = 0; i <= SECTORS; i++) {
    const t = i / SECTORS;
    const a = startA + t * spanA;
    positions.push(Math.cos(a) * rInner, 0.001, Math.sin(a) * rInner);
    normals.push(0.0, 1.0, 0.0);
    uvs.push(0.72, t);
    lilyParts.push(0.0);
    vOff += 1;
  }

  const outerStart = vOff;
  for (let i = 0; i <= SECTORS; i++) {
    const t = i / SECTORS;
    const a = startA + t * spanA;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    // Upturned waxy rim with slightly inward-tilted bowl normal to catch low golden-hour sun glints
    positions.push(ca * rOuter, rimLift, sa * rOuter);
    normals.push(-ca * 0.24, 0.97, -sa * 0.24);
    uvs.push(1.0, t);
    lilyParts.push(0.0);
    vOff += 1;
  }

  for (let i = 0; i < SECTORS; i++) {
    indices.push(centerIdx, innerStart + i + 1, innerStart + i);
    indices.push(innerStart + i, innerStart + i + 1, outerStart + i);
    indices.push(innerStart + i + 1, outerStart + i + 1, outerStart + i);
  }

  // 2. Multi-Petal Cupped Nymphaea Water-Lily Blossom (scaled in vertex shader by aHasFlower!)
  const addPetalWhorl = (count, rotOffset, rMid, rTip, yBase, yMid, yTip, halfW) => {
    for (let k = 0; k < count; k++) {
      const a = (k / count) * Math.PI * 2.0 + rotOffset;
      const dx = Math.cos(a);
      const dz = Math.sin(a);
      const tx = -dz;
      const tz = dx;

      const pBase = vOff;
      // Base attachment at blossom receptacle
      positions.push(dx * 0.014, yBase, dz * 0.014);
      normals.push(-dx * 0.2, 0.98, -dz * 0.2);
      uvs.push(0.0, 0.0);
      lilyParts.push(1.0);

      // Left & right sculpted diamond petal flanks
      positions.push(dx * rMid - tx * halfW, yMid, dz * rMid - tz * halfW);
      normals.push(dx * 0.35 - tx * 0.22, 0.91, dz * 0.35 - tz * 0.22);
      uvs.push(0.55, 0.0);
      lilyParts.push(1.0);

      positions.push(dx * rMid + tx * halfW, yMid, dz * rMid + tz * halfW);
      normals.push(dx * 0.35 + tx * 0.22, 0.91, dz * 0.35 + tz * 0.22);
      uvs.push(0.55, 1.0);
      lilyParts.push(1.0);

      // Upturned cupped petal tip
      positions.push(dx * rTip, yTip, dz * rTip);
      normals.push(dx * 0.48, 0.88, dz * 0.48);
      uvs.push(1.0, 0.5);
      lilyParts.push(1.0);

      indices.push(pBase, pBase + 2, pBase + 1);
      indices.push(pBase + 1, pBase + 2, pBase + 3);
      vOff += 4;
    }
  };

  // Outer whorl of 8 broad cupped tepals + inner whorl of 6 steeper lotus petals (28 tris)
  addPetalWhorl(8, 0.15, 0.052, 0.092, 0.008, 0.022, 0.044, 0.022);
  addPetalWhorl(6, 0.48, 0.036, 0.064, 0.011, 0.034, 0.066, 0.017);

  // 3. Central Golden Stamen Crown (6-sided raised dome = 6 tris)
  const stCenter = vOff;
  positions.push(0.0, 0.044, 0.0);
  normals.push(0.0, 1.0, 0.0);
  uvs.push(0.0, 0.5);
  lilyParts.push(2.0);
  vOff += 1;

  const stRing = vOff;
  for (let k = 0; k < 6; k++) {
    const a = (k / 6) * Math.PI * 2.0;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    positions.push(ca * 0.024, 0.020, sa * 0.024);
    normals.push(ca * 0.45, 0.89, sa * 0.45);
    uvs.push(1.0, k / 6);
    lilyParts.push(2.0);
    vOff += 1;
  }
  for (let k = 0; k < 6; k++) {
    indices.push(stCenter, stRing + ((k + 1) % 6), stRing + k);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aLilyPart', new THREE.Float32BufferAttribute(lilyParts, 1));
  geo.setIndex(indices);
  return geo;
}

function createWaterLilies(scene, sharedUniforms) {
  const LILY_COUNT = 260;
  const rng = makeRng(731925);
  const lilyGeo = buildWaterLilyGeometry();

  // aLilySeed: .x = phase, .y = bronze/blush hue, .z = aHasFlower (0.0 or 0.9..1.2), .w = waterDepth
  const seeds = new Float32Array(LILY_COUNT * 4);

  const lilyMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.34,
    metalness: 0.0,
    side: THREE.DoubleSide
  });
  lilyMat.customProgramCacheKey = () => 'arcadia-floating-water-lilies-v1';

  lilyMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWindStrength = sharedUniforms.uWindStrength;
    shader.uniforms.uSunDir = sharedUniforms.uSunDir;
    shader.uniforms.uSunColor = sharedUniforms.uSunColor;
    shader.uniforms.uFogColor = sharedUniforms.uFogColor;
    shader.uniforms.uMistLevel = sharedUniforms.uMistLevel;
    shader.uniforms.uNightFactor = sharedUniforms.uNightFactor;
    shader.uniforms.uSunsetFactor = sharedUniforms.uSunsetFactor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aLilyPart;
        attribute vec4 aLilySeed;
        uniform float uTime;
        uniform float uWindStrength;
        varying vec2 vLilyUv;
        varying float vLilyPart;
        varying vec4 vLilySeed;
        varying vec3 vLilyWorldPos;
        varying vec3 vLilyWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vLilyUv = uv;
        vLilyPart = aLilyPart;
        vLilySeed = aLilySeed;

        // Scale optional Nymphaea lotus blossom vertices by aHasFlower (aLilySeed.z):
        // ~30% bloom proudly while ~70% collapse cleanly into pure glossy lily pads!
        if (aLilyPart > 0.5) {
          transformed *= aLilySeed.z;
        }

        vec3 instOrigin = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
        float shoreDamp = smoothstep(0.0, 0.60, aLilySeed.w);
        float windAmp = 0.55 + uWindStrength * 0.75;

        // Sync vertical bobbing & gentle wave-slope tilt directly with Mirror Lake gravity swell!
        float ph1 = instOrigin.x * 0.44 + instOrigin.z * 0.30 - uTime * 1.40;
        float ph2 = instOrigin.x * 0.82 - instOrigin.z * 0.66 - uTime * 1.88;
        float bobY = (sin(ph1) * 0.015 + cos(ph2) * 0.010) * shoreDamp * windAmp;
        bobY += sin(uTime * 1.75 + aLilySeed.x * 6.2831) * 0.004;

        float tiltX = (cos(ph1) * 0.015 * 0.44 - sin(ph2) * 0.010 * 0.82) * shoreDamp * windAmp * 1.9;
        float tiltZ = (cos(ph1) * 0.015 * 0.30 + sin(ph2) * 0.010 * 0.66) * shoreDamp * windAmp * 1.9;

        transformed.y += bobY - transformed.x * tiltX - transformed.z * tiltZ;

        mat3 imLily = mat3(instanceMatrix);
        vec3 baseWN = normalize(mat3(modelMatrix) * (imLily * objectNormal));
        vLilyWorldN = normalize(baseWN + vec3(tiltX, 0.0, tiltZ));

        vec4 wpLily = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        vLilyWorldPos = wpLily.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uMistLevel;
        uniform float uNightFactor;
        uniform float uSunsetFactor;
        varying vec2 vLilyUv;
        varying float vLilyPart;
        varying vec4 vLilySeed;
        varying vec3 vLilyWorldPos;
        varying vec3 vLilyWorldN;
        float lCustomRough = 0.30;

        vec3 nlSrgb(vec3 c) {
          return pow(max(c, vec3(0.0)), vec3(2.2));
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        vec3 lilyCol;
        if (vLilyPart > 1.5) {
          // Luminous saffron-gold Nymphaea stamen crown
          lilyCol = mix(nlSrgb(vec3(0.86, 0.52, 0.06)), nlSrgb(vec3(0.98, 0.78, 0.16)), vLilyUv.x);
          lCustomRough = 0.55;
        } else if (vLilyPart > 0.5) {
          // Ivory-white & soft blush-rose lotus blossom petals
          vec3 ivoryTip  = nlSrgb(vec3(0.98, 0.96, 0.92));
          vec3 blushHeart = mix(
            nlSrgb(vec3(0.93, 0.88, 0.78)),
            nlSrgb(vec3(0.94, 0.68, 0.74)),
            smoothstep(0.32, 0.88, vLilySeed.y)
          );
          lilyCol = mix(blushHeart, ivoryTip, smoothstep(0.08, 0.85, vLilyUv.x));
          lCustomRough = 0.44;
        } else {
          // Glossy waxy olive-emerald floating lily pad with sun-bronzed burgundy rim & subtle radial veins
          vec3 deepViridian = nlSrgb(vec3(0.15, 0.28, 0.11));
          vec3 olivePad     = nlSrgb(vec3(0.24, 0.36, 0.14));
          vec3 bronzeRim    = nlSrgb(vec3(0.35, 0.22, 0.12));

          float vein = 0.5 + 0.5 * sin(vLilyUv.y * 44.0);
          lilyCol = mix(deepViridian, olivePad, smoothstep(0.10, 0.72, vLilyUv.x));
          lilyCol = mix(lilyCol, bronzeRim, smoothstep(0.68, 1.0, vLilyUv.x) * (0.42 + 0.48 * vLilySeed.y));
          lilyCol *= 0.94 + 0.10 * vein * vLilyUv.x;
          lCustomRough = 0.26;
        }

        diffuseColor.rgb *= lilyCol;`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = lCustomRough;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 twoSidedLN = normalize(vLilyWorldN) * (gl_FrontFacing ? 1.0 : -1.0);
        twoSidedLN.y = max(twoSidedLN.y, 0.22);
        twoSidedLN = normalize(twoSidedLN);
        normal = normalize((viewMatrix * vec4(twoSidedLN, 0.0)).xyz);`
      )
      .replace(
        '#include <opaque_fragment>',
        `vec3 nlEye = vLilyWorldPos - cameraPosition;
        float nlDist = length(nlEye);
        vec3 nlViewDir = nlEye / max(nlDist, 0.001);

        // Translucent golden-hour glow through waxy lotus petals
        if (vLilyPart > 0.5 && vLilyPart < 1.5) {
          float lotusBack = pow(max(dot(nlViewDir, uSunDir), 0.0), 2.0);
          outgoingLight += uSunColor * diffuseColor.rgb * (0.18 + 0.78 * lotusBack) * (0.55 + 0.65 * uSunsetFactor) * (1.0 - uNightFactor * 0.92);
        }

        float nlLowH = 1.0 - smoothstep(-1.0, 20.0, vLilyWorldPos.y);
        float nlDistFade = smoothstep(24.0, 165.0, nlDist);
        float nlMist = clamp(nlLowH * nlDistFade * (0.12 + 0.40 * uMistLevel), 0.0, 0.58);
        float nlSunScat = pow(max(dot(nlViewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 nlMistTint = mix(uFogColor, uSunColor * 1.12, nlSunScat * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, nlMistTint, nlMist);
        #include <opaque_fragment>`
      );
  };

  // 3 Calm Shallow Lake Cove Zones (depth = WATER_Y - getHeight(x,z) in [0.18m, 1.45m], avoiding fast stream channels)
  const coveZones = [
    { x0: -6.0, x1: 18.0, z0: 14.0, z1: 32.0, quota: 100 }, // Wooden Pier & Rowboat quiet cove
    { x0: 10.0, x1: 27.0, z0: -5.0, z1: 15.0, quota: 85 },  // Belvedere quiet bay
    { x0: -32.0, x1: -14.0, z0: -8.0, z1: 10.0, quota: 75 } // Quiet lake inlet eddy east of Stone Bridge
  ];

  const isValidLilySpot = (x, z) => {
    const depth = WATER_Y - getHeight(x, z);
    if (depth < 0.18 || depth > 1.45) return -1;
    if (distToPolyline(x, z, STREAM_INLET) < 5.4) return -1;
    if (distToPolyline(x, z, STREAM_OUTLET) < 5.0) return -1;
    if (!isClearForAquaticFlora(x, z, true)) return -1;
    return depth;
  };

  const placements = [];
  for (const zone of coveZones) {
    // Seed 5 organic mother-colony nuclei inside each calm cove
    const validCells = [];
    for (let z = zone.z0; z <= zone.z1; z += 0.65) {
      for (let x = zone.x0; x <= zone.x1; x += 0.65) {
        const d = isValidLilySpot(x, z);
        if (d > 0) validCells.push({ x, z, depth: d });
      }
    }
    if (validCells.length === 0) continue;

    const nuclei = [];
    for (let n = 0; n < 5; n++) {
      nuclei.push(validCells[Math.floor(rng() * validCells.length)]);
    }

    let inZone = 0;
    let tries = 0;
    while (inZone < zone.quota && tries < zone.quota * 45) {
      tries++;
      let x, z;
      if (rng() < 0.84) {
        const nuc = nuclei[Math.floor(rng() * nuclei.length)];
        const ang = rng() * Math.PI * 2;
        const rad = Math.pow(rng(), 0.72) * 3.6;
        x = nuc.x + Math.cos(ang) * rad;
        z = nuc.z + Math.sin(ang) * rad;
      } else {
        const cell = validCells[Math.floor(rng() * validCells.length)];
        x = cell.x + (rng() - 0.5) * 0.7;
        z = cell.z + (rng() - 0.5) * 0.7;
      }

      if (x < zone.x0 || x > zone.x1 || z < zone.z0 || z > zone.z1) continue;
      const depth = isValidLilySpot(x, z);
      if (depth < 0) continue;

      // Prevent ugly pad-on-pad z-fighting overlap
      let overlapping = false;
      for (let j = 0; j < placements.length; j++) {
        const prev = placements[j];
        if (Math.hypot(x - prev.x, z - prev.z) < 0.34) {
          overlapping = true;
          break;
        }
      }
      if (overlapping) continue;

      placements.push({ x, z, depth });
      inZone++;
    }
  }

  // Top up to exact 260 if any cove was tighter than quota
  if (placements.length < LILY_COUNT) {
    let extraTries = 0;
    while (placements.length < LILY_COUNT && extraTries < 4000) {
      extraTries++;
      const zone = coveZones[extraTries % coveZones.length];
      const x = zone.x0 + rng() * (zone.x1 - zone.x0);
      const z = zone.z0 + rng() * (zone.z1 - zone.z0);
      const depth = isValidLilySpot(x, z);
      if (depth < 0) continue;
      let overlapping = false;
      for (let j = 0; j < placements.length; j++) {
        if (Math.hypot(x - placements[j].x, z - placements[j].z) < 0.30) {
          overlapping = true;
          break;
        }
      }
      if (!overlapping) placements.push({ x, z, depth });
    }
  }

  const count = Math.min(LILY_COUNT, placements.length);
  const waterLiliesMesh = new THREE.InstancedMesh(lilyGeo, lilyMat, count);
  waterLiliesMesh.name = 'ArcadiaWaterLilies';
  waterLiliesMesh.castShadow = false;
  waterLiliesMesh.receiveShadow = true;
  waterLiliesMesh.frustumCulled = false;

  const dummy = new THREE.Object3D();
  for (let i = 0; i < count; i++) {
    const p = placements[i];
    const padScale = 0.76 + rng() * 0.52;
    dummy.position.set(p.x, WATER_Y + 0.016, p.z);
    dummy.rotation.set(0, rng() * Math.PI * 2, 0);
    dummy.scale.set(padScale, padScale, padScale);
    dummy.updateMatrix();
    waterLiliesMesh.setMatrixAt(i, dummy.matrix);

    const i4 = i * 4;
    seeds[i4] = rng();
    seeds[i4 + 1] = rng();
    // ~30% of pads bear an ivory / blush-pink Nymphaea lotus blossom + golden stamen crown
    seeds[i4 + 2] = rng() < 0.30 ? 0.90 + rng() * 0.28 : 0.0;
    seeds[i4 + 3] = p.depth;
  }

  lilyGeo.setAttribute('aLilySeed', new THREE.InstancedBufferAttribute(seeds, 4));
  waterLiliesMesh.instanceMatrix.needsUpdate = true;
  scene.add(waterLiliesMesh);

  return waterLiliesMesh;
}

// ============================================================================
// 2. Photorealistic Provence Lavender (Silvery-Green Woody Bushes + Muted Dusty-Violet Spikes)
// ============================================================================

function buildLavenderBushGeometry() {
  const positions = [];
  const normals = [];
  const parts = []; // 0.0 = woody stem / silvery-green foliage, 1.0 = muted dusty-violet flower spike
  const sways = []; // 0.0 = root -> 1.0 = swaying flower spike tip
  const indices = [];

  let vOff = 0;

  // Slender glaucous silvery-green Provençal lavender leaf spray
  const addFoliageBlade = (ox, oz, dirX, dirZ, height, width, baseY = 0.0) => {
    const tx = -dirZ;
    const tz = dirX;
    const lean = height * 0.52;

    positions.push(ox - tx * width, baseY, oz - tz * width);
    normals.push(dirX * 0.35, 0.90, dirZ * 0.35);
    parts.push(0.0);
    sways.push(0.05);

    positions.push(ox + tx * width, baseY, oz + tz * width);
    normals.push(dirX * 0.35, 0.90, dirZ * 0.35);
    parts.push(0.0);
    sways.push(0.05);

    positions.push(ox + dirX * lean, baseY + height, oz + dirZ * lean);
    normals.push(dirX * 0.42, 0.88, dirZ * 0.42);
    parts.push(0.12);
    sways.push(0.45);

    indices.push(vOff, vOff + 1, vOff + 2);
    vOff += 3;
  };

  // Slender flower stalk topped with tapered botanical Lavandula flower spike
  const addBloomSpike = (angle, tilt, stalkH, spikeH, radius, ox = 0, oz = 0) => {
    const dx = Math.cos(angle);
    const dz = Math.sin(angle);
    const tx = -dz;
    const tz = dx;

    const bx = ox + dx * stalkH * tilt;
    const by = stalkH;
    const bz = oz + dz * stalkH * tilt;
    const stemW = 0.015;

    positions.push(ox - tx * stemW, 0.02, oz - tz * stemW);
    normals.push(dx * 0.25, 0.94, dz * 0.25);
    parts.push(0.0);
    sways.push(0.05);

    positions.push(ox + tx * stemW, 0.02, oz + tz * stemW);
    normals.push(dx * 0.25, 0.94, dz * 0.25);
    parts.push(0.0);
    sways.push(0.05);

    positions.push(bx, by, bz);
    normals.push(dx * 0.28, 0.93, dz * 0.28);
    parts.push(0.28);
    sways.push(0.56);

    indices.push(vOff, vOff + 1, vOff + 2);
    vOff += 3;

    // 4-sided tapered botanical flower spike (muted dusty-violet / slate-lavender)
    const mx = bx + dx * spikeH * tilt * 0.52;
    const my = by + spikeH * 0.46;
    const mz = bz + dz * spikeH * tilt * 0.52;
    const tipX = bx + dx * spikeH * tilt * 1.05;
    const tipY = by + spikeH;
    const tipZ = bz + dz * spikeH * tilt * 1.05;

    const baseIdx = vOff;
    positions.push(bx, by, bz);
    normals.push(0, 0.45, 0);
    parts.push(0.72);
    sways.push(0.58);

    const ringOffsets = [
      [dx * radius, dz * radius],
      [tx * radius, tz * radius],
      [-dx * radius, -dz * radius],
      [-tx * radius, -tz * radius]
    ];
    for (const [rx, rz] of ringOffsets) {
      positions.push(mx + rx, my, mz + rz);
      const nl = Math.hypot(rx, radius * 0.85, rz) || 1;
      normals.push(rx / nl, (radius * 0.85) / nl, rz / nl);
      parts.push(0.95);
      sways.push(0.80);
    }

    positions.push(tipX, tipY, tipZ);
    normals.push(dx * 0.2, 0.98, dz * 0.2);
    parts.push(1.0);
    sways.push(1.0);

    for (let k = 0; k < 4; k++) {
      const kNext = (k + 1) % 4;
      indices.push(baseIdx, baseIdx + 1 + kNext, baseIdx + 1 + k);
      indices.push(baseIdx + 1 + k, baseIdx + 1 + kNext, baseIdx + 5);
    }
    vOff += 6;
  };

  // 10 radiating silvery-green woody cushion foliage sprays (dense herbaceous Provençal mound)
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2 + 0.22;
    const tier = i % 2;
    const rOff = 0.025 + tier * 0.022;
    addFoliageBlade(
      Math.cos(a) * rOff,
      Math.sin(a) * rOff,
      Math.cos(a),
      Math.sin(a),
      0.20 + tier * 0.065,
      0.046,
      tier * 0.02
    );
  }

  // 9 slender flower stalks crowned with muted dusty-violet spikes
  const spikes = [
    { angle: 0.0, tilt: 0.07, stalkH: 0.28, spikeH: 0.21, radius: 0.042, rOff: 0.0 },
    { angle: 0.78, tilt: 0.34, stalkH: 0.25, spikeH: 0.20, radius: 0.040, rOff: 0.02 },
    { angle: 1.56, tilt: 0.38, stalkH: 0.26, spikeH: 0.20, radius: 0.041, rOff: 0.02 },
    { angle: 2.35, tilt: 0.33, stalkH: 0.24, spikeH: 0.19, radius: 0.039, rOff: 0.02 },
    { angle: 3.14, tilt: 0.39, stalkH: 0.26, spikeH: 0.20, radius: 0.040, rOff: 0.02 },
    { angle: 3.92, tilt: 0.35, stalkH: 0.25, spikeH: 0.19, radius: 0.039, rOff: 0.02 },
    { angle: 4.71, tilt: 0.40, stalkH: 0.24, spikeH: 0.19, radius: 0.038, rOff: 0.02 },
    { angle: 5.50, tilt: 0.36, stalkH: 0.25, spikeH: 0.20, radius: 0.040, rOff: 0.02 },
    { angle: 2.05, tilt: 0.18, stalkH: 0.29, spikeH: 0.21, radius: 0.042, rOff: 0.01 }
  ];
  for (const s of spikes) {
    addBloomSpike(
      s.angle,
      s.tilt,
      s.stalkH,
      s.spikeH,
      s.radius,
      Math.cos(s.angle) * s.rOff,
      Math.sin(s.angle) * s.rOff
    );
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('aPart', new THREE.Float32BufferAttribute(parts, 1));
  geo.setAttribute('aSway', new THREE.Float32BufferAttribute(sways, 1));
  geo.setIndex(indices);
  return geo;
}

function createLavenderField(scene, sharedUniforms) {
  const TARGET_COUNT = 10500;
  const rng = makeRng(88421);
  const lavGeo = buildLavenderBushGeometry();

  const cosR = Math.cos(0.32);
  const sinR = Math.sin(0.32);
  const candidates = [];

  const rowSpacing = 1.15;
  const stepAlong = 0.26;
  for (let u = -22.5; u <= 22.5; u += rowSpacing) {
    for (let v = -22.5; v <= 22.5; v += stepAlong) {
      for (let lane = -1; lane <= 1; lane++) {
        const uLocal = u + lane * 0.20 + (rng() - 0.5) * 0.10;
        const vLocal = v + (rng() - 0.5) * 0.14;

        const z = -6.0 + uLocal * sinR + vLocal * cosR;
        const curveShift = Math.sin((z + 6.0) * 0.085) * 2.4;
        const uCurved = uLocal - curveShift;
        const x = 62.0 + uCurved * cosR - vLocal * sinR;

        const mask = getLavenderMask(x, z);
        if (mask <= 0.24) continue;
        if (getRoadMask(x, z) > 0.06 || getWaterMask(x, z) > 0.05) continue;
        if (isInsideBuildingPad(x, z)) continue;

        const norm = getNormal(x, z);
        if (norm.y < 0.72) continue;

        const h = getHeight(x, z);
        candidates.push({
          x,
          y: h - 0.04,
          z,
          nx: norm.x,
          ny: norm.y,
          nz: norm.z,
          scaleXZ: (0.86 + rng() * 0.42) * (0.78 + 0.28 * mask),
          scaleY: (0.84 + rng() * 0.46) * (0.76 + 0.28 * mask),
          rotY: rng() * Math.PI * 2,
          phase: rng(),
          hueShift: rng()
        });
      }
    }
  }

  for (let i = candidates.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = candidates[i];
    candidates[i] = candidates[j];
    candidates[j] = tmp;
  }

  const count = Math.min(TARGET_COUNT, candidates.length);
  const lavSeeds = new Float32Array(count * 2);
  const lavTerrainNormals = new Float32Array(count * 3);

  const lavMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.86,
    metalness: 0.0,
    side: THREE.DoubleSide
  });
  lavMat.customProgramCacheKey = () => 'arcadia-provence-lavender-v2';

  lavMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWindStrength = sharedUniforms.uWindStrength;
    shader.uniforms.uSunDir = sharedUniforms.uSunDir;
    shader.uniforms.uSunColor = sharedUniforms.uSunColor;
    shader.uniforms.uFogColor = sharedUniforms.uFogColor;
    shader.uniforms.uMistLevel = sharedUniforms.uMistLevel;
    shader.uniforms.uNightFactor = sharedUniforms.uNightFactor;
    shader.uniforms.uSunsetFactor = sharedUniforms.uSunsetFactor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aPart;
        attribute float aSway;
        attribute vec2 aLavSeed;
        attribute vec3 aLavTerrainNormal;
        uniform float uTime;
        uniform float uWindStrength;
        varying float vPart;
        varying float vSway;
        varying vec2 vLavSeed;
        varying vec3 vLavWorldPos;
        varying vec3 vLavTerrainN;
        varying vec3 vLavPartWorldN;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vPart = aPart;
        vSway = aSway;
        vLavSeed = aLavSeed;
        vLavTerrainN = normalize(aLavTerrainNormal);

        mat3 imL = mat3(instanceMatrix);
        vLavPartWorldN = normalize(mat3(modelMatrix) * (imL * objectNormal));

        vec3 instOrigin = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
        float bend = aSway * aSway;
        vec2 windDir = normalize(vec2(0.84, 0.54));
        float wave = sin(dot(instOrigin.xz, windDir) * 0.14 - uTime * (1.65 + uWindStrength * 1.05) + aLavSeed.x * 2.4);
        float flutter = cos(uTime * 2.85 + aLavSeed.x * 12.56) * 0.22;
        float sway = (0.045 + 0.15 * uWindStrength) * (0.45 + 0.55 * wave + flutter) * bend;

        vec2 worldDisp = windDir * sway;
        vec2 localDisp = vec2(
          worldDisp.x * instanceMatrix[0][0] + worldDisp.y * instanceMatrix[0][2],
          worldDisp.x * instanceMatrix[2][0] + worldDisp.y * instanceMatrix[2][2]
        );
        float invS = 1.0 / max(dot(instanceMatrix[0].xz, instanceMatrix[0].xz), 0.1);
        transformed.x += localDisp.x * invS;
        transformed.z += localDisp.y * invS;
        transformed.y -= abs(sway) * 0.15;

        vec4 wpLav = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
        vLavWorldPos = wpLav.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uFogColor;
        uniform float uMistLevel;
        uniform float uNightFactor;
        uniform float uSunsetFactor;
        varying float vPart;
        varying float vSway;
        varying vec2 vLavSeed;
        varying vec3 vLavWorldPos;
        varying vec3 vLavTerrainN;
        varying vec3 vLavPartWorldN;

        vec3 lSrgb(vec3 c) {
          return pow(max(c, vec3(0.0)), vec3(2.2));
        }`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        // Natural Provençal woody base & glaucous silvery-green sage foliage
        vec3 woodyBase   = lSrgb(vec3(0.32, 0.33, 0.27));
        vec3 silverSage1 = lSrgb(vec3(0.41, 0.48, 0.40));
        vec3 silverSage2 = lSrgb(vec3(0.54, 0.61, 0.51));
        vec3 stemCol = mix(woodyBase, silverSage1, smoothstep(0.0, 0.35, vSway));
        stemCol      = mix(stemCol, silverSage2, smoothstep(0.25, 0.68, vSway));

        // Authentic muted dusty-violet / slate-lavender flower spikes (#5d5278 to #7c6d9c) — ZERO neon magenta!
        vec3 slateVioletDeep = lSrgb(vec3(0.365, 0.322, 0.471)); // #5d5278
        vec3 dustyLavender   = lSrgb(vec3(0.427, 0.373, 0.545)); // #6d5f8b
        vec3 sunDustedLilac  = lSrgb(vec3(0.486, 0.427, 0.612)); // #7c6d9c
        vec3 silveryCalyx    = lSrgb(vec3(0.535, 0.495, 0.635)); // soft sun-bleached Provence tip

        vec3 bloomCol = mix(slateVioletDeep, dustyLavender, 0.30 + 0.70 * vLavSeed.y);
        bloomCol = mix(bloomCol, sunDustedLilac, smoothstep(0.58, 0.90, vSway));
        bloomCol = mix(bloomCol, silveryCalyx, smoothstep(0.86, 1.0, vSway) * 0.55);

        vec3 col = mix(stemCol, bloomCol, smoothstep(0.22, 0.82, vPart));
        // Soft natural cushion occlusion inside lower woody mound
        col *= mix(0.80, 1.05, smoothstep(0.0, 0.72, vSway));
        diffuseColor.rgb *= col;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        // DoubleSide-safe upward cushion normal blending for velvety sun-dusted Provence shrubs
        vec3 twoSidedLavN = normalize(vLavPartWorldN) * (gl_FrontFacing ? 1.0 : -1.0);
        twoSidedLavN.y = max(twoSidedLavN.y, 0.22);
        twoSidedLavN = normalize(twoSidedLavN);

        vec3 lavUp = normalize(mix(vec3(0.0, 1.0, 0.0), vLavTerrainN, 0.70));
        vec3 lavWorldN = normalize(mix(lavUp, twoSidedLavN, 0.30 + 0.22 * vSway));
        normal = normalize((viewMatrix * vec4(lavWorldN, 0.0)).xyz);`
      )
      .replace(
        '#include <opaque_fragment>',
        `// Subtle natural golden-hour sunlit fuzz scatter (zero artificial magenta tint!)
        vec3 lViewVec = vLavWorldPos - cameraPosition;
        float lCamDist = length(lViewVec);
        vec3 lViewDir = lViewVec / max(lCamDist, 0.001);
        float rim = pow(max(dot(lViewDir, uSunDir), 0.0), 2.8) * vSway;
        outgoingLight += uSunColor * diffuseColor.rgb * rim * (0.24 + 0.28 * uSunsetFactor) * (1.0 - uNightFactor * 0.92);

        float lLowH = 1.0 - smoothstep(-1.0, 20.0, vLavWorldPos.y);
        float lDistFade = smoothstep(24.0, 165.0, lCamDist);
        float lMist = clamp(lLowH * lDistFade * (0.12 + 0.40 * uMistLevel), 0.0, 0.56);
        float lSunScat = pow(max(dot(lViewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 lMistTint = mix(uFogColor, uSunColor * 1.12, lSunScat * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, lMistTint, lMist);
        #include <opaque_fragment>`
      );
  };

  const lavenderMesh = new THREE.InstancedMesh(lavGeo, lavMat, count);
  lavenderMesh.name = 'ArcadiaProvenceLavender';
  lavenderMesh.castShadow = false;
  lavenderMesh.receiveShadow = true;
  lavenderMesh.frustumCulled = false;

  const dummy = new THREE.Object3D();
  for (let i = 0; i < count; i++) {
    const c = candidates[i];
    dummy.position.set(c.x, c.y, c.z);
    dummy.rotation.set(0, c.rotY, 0);
    dummy.scale.set(c.scaleXZ, c.scaleY, c.scaleXZ);
    dummy.updateMatrix();
    lavenderMesh.setMatrixAt(i, dummy.matrix);

    lavSeeds[i * 2] = c.phase;
    lavSeeds[i * 2 + 1] = c.hueShift;

    lavTerrainNormals[i * 3] = c.nx;
    lavTerrainNormals[i * 3 + 1] = c.ny;
    lavTerrainNormals[i * 3 + 2] = c.nz;
  }

  lavGeo.setAttribute('aLavSeed', new THREE.InstancedBufferAttribute(lavSeeds, 2));
  lavGeo.setAttribute('aLavTerrainNormal', new THREE.InstancedBufferAttribute(lavTerrainNormals, 3));
  lavenderMesh.instanceMatrix.needsUpdate = true;
  scene.add(lavenderMesh);

  return lavenderMesh;
}

// ============================================================================
// 3. Fluttering Castle Banners (5 Tapered Swallowtail Pennants with GLSL Wind)
// ============================================================================

function buildSwallowtailBannerGeometry(length, height) {
  const segX = 24;
  const segY = 6;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let iy = 0; iy <= segY; iy++) {
    const v = iy / segY;
    const centeredV = (v - 0.5) * 2.0;
    const absV = Math.abs(centeredV);
    const rowMaxLen = length * (0.78 + 0.22 * absV);

    for (let ix = 0; ix <= segX; ix++) {
      const u = ix / segX;
      const x = u * rowMaxLen;
      const taper = THREE.MathUtils.lerp(1.0, 0.68, u);
      const y = centeredV * (height * 0.5) * taper;

      positions.push(x, y, 0.0);
      uvs.push(u, v);
    }
  }

  const cols = segX + 1;
  for (let iy = 0; iy < segY; iy++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iy * cols + ix;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.push(a, b, c);
      indices.push(b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

export function createCastleBanners(
  scene,
  castlePos = LANDMARKS.castle.pos,
  castleRotY = LANDMARKS.castle.rotY
) {
  const group = new THREE.Group();
  group.name = 'ArcadiaCastleBanners';
  group.position.set(castlePos[0], castlePos[1], castlePos[2]);
  group.rotation.y = castleRotY;

  const poleMat = new THREE.MeshStandardMaterial({
    color: '#9e824c',
    roughness: 0.36,
    metalness: 0.72
  });
  const finialMat = new THREE.MeshStandardMaterial({
    color: '#e6be5c',
    roughness: 0.24,
    metalness: 0.88
  });

  const towerSpecs = [
    { pos: [0.0, 24.5, -1.5], length: 4.5, height: 1.08, isBlue: false, phase: 0.0, poleH: 4.6 },
    { pos: [-9.2, 18.2, 6.2], length: 3.5, height: 0.86, isBlue: true, phase: 1.4, poleH: 3.8 },
    { pos: [9.2, 18.2, 6.2], length: 3.5, height: 0.86, isBlue: false, phase: 2.7, poleH: 3.8 },
    { pos: [-7.4, 21.5, -7.8], length: 3.8, height: 0.92, isBlue: true, phase: 3.9, poleH: 4.1 },
    { pos: [7.8, 20.8, -7.2], length: 3.8, height: 0.92, isBlue: false, phase: 5.1, poleH: 4.1 }
  ];

  const bannerUniformSets = [];

  for (let i = 0; i < towerSpecs.length; i++) {
    const spec = towerSpecs[i];
    const towerGroup = new THREE.Group();
    towerGroup.position.set(spec.pos[0], spec.pos[1], spec.pos[2]);

    const poleGeo = new THREE.CylinderGeometry(0.042, 0.068, spec.poleH, 8);
    const pole = new THREE.Mesh(poleGeo, poleMat);
    pole.position.y = -spec.poleH * 0.32;
    pole.castShadow = true;
    towerGroup.add(pole);

    const finialGeo = new THREE.SphereGeometry(0.14, 12, 10);
    const finial = new THREE.Mesh(finialGeo, finialMat);
    finial.position.y = spec.poleH * 0.18 + 0.12;
    towerGroup.add(finial);

    const uSet = {
      uTime: { value: 0 },
      uWindStrength: { value: 0.45 },
      uPhase: { value: spec.phase },
      uPrimaryColor: { value: new THREE.Color(spec.isBlue ? '#1b3f82' : '#9c1a24') },
      uTrimColor: { value: new THREE.Color('#eab949') }
    };
    bannerUniformSets.push(uSet);

    const clothMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.64,
      metalness: 0.12,
      side: THREE.DoubleSide
    });
    clothMat.customProgramCacheKey = () => `arcadia-castle-banner-${i}`;

    clothMat.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, uSet);

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uTime;
          uniform float uWindStrength;
          uniform float uPhase;
          varying vec2 vBannerUv;
          varying float vClothWave;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vBannerUv = uv;
          float u = uv.x;
          float v = uv.y;
          float flutterWeight = pow(u, 1.35);
          float wind = 0.55 + uWindStrength * 1.35;

          float wave1 = sin(u * 8.5 - uTime * (4.2 + uWindStrength * 2.6) + uPhase);
          float wave2 = cos(u * 15.0 + v * 3.4 - uTime * (6.8 + uWindStrength * 3.0) + uPhase * 1.7) * 0.36;
          float zWave = (wave1 + wave2) * 0.26 * flutterWeight * wind;
          float yDroop = -0.34 * u * u * (1.0 - clamp(uWindStrength, 0.0, 1.0) * 0.72);
          float yRipple = sin(u * 6.5 - uTime * 3.8 + uPhase) * 0.07 * flutterWeight * wind;

          transformed.z += zWave;
          transformed.y += yDroop + yRipple;
          transformed.x *= 1.0 - 0.045 * flutterWeight * wind;
          vClothWave = wave1 * flutterWeight;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform vec3 uPrimaryColor;
          uniform vec3 uTrimColor;
          varying vec2 vBannerUv;
          varying float vClothWave;`
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          float u = vBannerUv.x;
          float v = vBannerUv.y;

          float borderEdge = step(v, 0.12) + step(0.88, v) + step(u, 0.045) + step(0.94, u);
          float innerPipe = (step(0.15, v) * step(v, 0.19)) + (step(0.81, v) * step(v, 0.85));
          float diamond = 1.0 - smoothstep(0.11, 0.145, abs(u - 0.30) * 0.85 + abs(v - 0.5) * 0.65);
          float centerStripe = smoothstep(0.055, 0.032, abs(v - 0.5)) * smoothstep(0.40, 0.45, u) * (1.0 - smoothstep(0.82, 0.88, u));
          float goldMask = clamp(borderEdge + innerPipe * 0.7 + diamond + centerStripe * 0.85, 0.0, 1.0);

          float foldShade = 0.88 + 0.18 * vClothWave;
          vec3 fabric = mix(uPrimaryColor, uTrimColor, goldMask) * foldShade;
          diffuseColor.rgb *= fabric;`
        );
    };

    const clothGeo = buildSwallowtailBannerGeometry(spec.length, spec.height);
    const clothMesh = new THREE.Mesh(clothGeo, clothMat);
    clothMesh.position.set(0.04, spec.poleH * 0.18 - spec.height * 0.52, 0);
    clothMesh.rotation.y = -0.52 - castleRotY;
    clothMesh.castShadow = true;
    towerGroup.add(clothMesh);

    group.add(towerGroup);
  }

  scene.add(group);

  function updateBanners(skyState, elapsed = 0, windStrength = 0.45) {
    for (let i = 0; i < bannerUniformSets.length; i++) {
      bannerUniformSets[i].uTime.value = elapsed;
      bannerUniformSets[i].uWindStrength.value = windStrength;
    }
  }

  group.userData.update = updateBanners;
  return group;
}

export function createFoliageSea(scene) {
  const sharedUniforms = {
    uTime: { value: 0 },
    uWindStrength: { value: 0.45 },
    uSunDir: { value: new THREE.Vector3(-0.63, 0.29, -0.72).normalize() },
    uSunColor: { value: new THREE.Color('#ffa854') },
    uFogColor: { value: new THREE.Color('#e89e64') },
    uMistLevel: { value: 0.35 },
    uNightFactor: { value: 0.0 },
    uSunsetFactor: { value: 0.9 }
  };

  const grassMesh = createGrassSea(scene, sharedUniforms);
  const wildOatsMesh = createWildOatSea(scene, sharedUniforms);
  const wildflowersMesh = createWildflowerClusters(scene, sharedUniforms);
  const reedsMesh = createShorelineReeds(scene, sharedUniforms);
  const waterLiliesMesh = createWaterLilies(scene, sharedUniforms);
  const lavenderMesh = createLavenderField(scene, sharedUniforms);
  const banners = createCastleBanners(
    scene,
    LANDMARKS.castle.pos,
    LANDMARKS.castle.rotY
  );

  function update(skyState, elapsed = 0, windStrength = 0.45, mistLevel = 0.35) {
    sharedUniforms.uTime.value = elapsed;
    sharedUniforms.uWindStrength.value = windStrength;
    sharedUniforms.uMistLevel.value = mistLevel;

    if (skyState) {
      if (skyState.sunDir) sharedUniforms.uSunDir.value.copy(skyState.sunDir);
      if (skyState.sunColor) sharedUniforms.uSunColor.value.copy(skyState.sunColor);
      if (skyState.horizonColor) sharedUniforms.uFogColor.value.copy(skyState.horizonColor);
      if (typeof skyState.nightFactor === 'number') {
        sharedUniforms.uNightFactor.value = skyState.nightFactor;
      }
      if (typeof skyState.sunsetFactor === 'number') {
        sharedUniforms.uSunsetFactor.value = skyState.sunsetFactor;
      }
    }

    if (banners?.userData?.update) {
      banners.userData.update(skyState, elapsed, windStrength);
    }
  }

  return {
    grassMesh,
    wildOatsMesh,
    wildflowersMesh,
    reedsMesh,
    waterLiliesMesh,
    lavenderMesh,
    banners,
    bannersGroup: banners,
    update
  };
}
