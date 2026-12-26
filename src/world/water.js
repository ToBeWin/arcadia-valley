import * as THREE from 'three';
import {
  WATER_Y,
  getHeight,
  getWaterMask,
  distToPolyline,
  STREAM_INLET,
  STREAM_OUTLET
} from './terrainMath.js';
import { LANDMARKS } from './layout.js';

const WATER_NOISE_GLSL = /* glsl */ `
float wHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float wNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = wHash(i);
  float b = wHash(i + vec2(1.0, 0.0));
  float c = wHash(i + vec2(0.0, 1.0));
  float d = wHash(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

const mat2 W_ROT = mat2(0.80, -0.60, 0.60, 0.80);

float wFbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * wNoise(p);
    p = W_ROT * p * 2.05 + vec2(9.2, -5.7);
    a *= 0.48;
  }
  return v;
}

// Seamlessly periodic azimuthal value noise around 360-deg circular fountain veils
float wNoiseCyl(vec2 p, float periodX) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float ix0 = mod(i.x, periodX);
  float ix1 = mod(i.x + 1.0, periodX);
  float a = wHash(vec2(ix0, i.y));
  float b = wHash(vec2(ix1, i.y));
  float c = wHash(vec2(ix0, i.y + 1.0));
  float d = wHash(vec2(ix1, i.y + 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
`;

// Compute local downstream flow vector along inlet stream -> lake -> outlet stream
function getWaterFlow(x, z) {
  const dIn = distToPolyline(x, z, STREAM_INLET);
  const dOut = distToPolyline(x, z, STREAM_OUTLET);
  let fx = 0.22;
  let fz = 0.16;

  if (dIn < 11.0) {
    const w = Math.max(0, 1.0 - dIn / 11.0);
    fx += 0.85 * w;
    fz += 0.68 * w;
  }
  if (dOut < 11.0) {
    const w = Math.max(0, 1.0 - dOut / 11.0);
    fx += 0.78 * w;
    fz += 0.78 * w;
  }
  return [fx, fz];
}

// Build subdivided lake + stream surface covering x: -88..88, z: -48..92,
// retaining ONLY triangles touching water/shoreline so zero triangles bleed under dry hills.
function buildWaterSurfaceGeometry() {
  const minX = -88;
  const maxX = 88;
  const minZ = -48;
  const maxZ = 92;
  const nx = 220;
  const nz = 176;
  const cols = nx + 1;
  const rows = nz + 1;
  const totalGrid = cols * rows;

  const gridDepth = new Float32Array(totalGrid);
  const gridMask = new Float32Array(totalGrid);
  const gridX = new Float32Array(totalGrid);
  const gridZ = new Float32Array(totalGrid);

  for (let iz = 0; iz <= nz; iz++) {
    const z = minZ + (iz / nz) * (maxZ - minZ);
    for (let ix = 0; ix <= nx; ix++) {
      const x = minX + (ix / nx) * (maxX - minX);
      const idx = iz * cols + ix;
      gridX[idx] = x;
      gridZ[idx] = z;
      gridDepth[idx] = WATER_Y - getHeight(x, z);
      gridMask[idx] = getWaterMask(x, z);
    }
  }

  const remap = new Int32Array(totalGrid).fill(-1);
  const positions = [];
  const depths = [];
  const flows = [];
  const indices = [];

  const getOrAddVertex = (gIdx) => {
    let vIdx = remap[gIdx];
    if (vIdx !== -1) return vIdx;
    vIdx = positions.length / 3;
    remap[gIdx] = vIdx;
    const x = gridX[gIdx];
    const z = gridZ[gIdx];
    positions.push(x, WATER_Y, z);
    depths.push(Math.max(0.0, gridDepth[gIdx]));
    const [fx, fz] = getWaterFlow(x, z);
    flows.push(fx, fz);
    return vIdx;
  };

  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      const a = iz * cols + ix;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;

      const maxD = Math.max(gridDepth[a], gridDepth[b], gridDepth[c], gridDepth[d]);
      const maxM = Math.max(gridMask[a], gridMask[b], gridMask[c], gridMask[d]);
      if (maxD > -0.55 && (maxM > 0.005 || maxD > -0.1)) {
        const va = getOrAddVertex(a);
        const vb = getOrAddVertex(b);
        const vc = getOrAddVertex(c);
        const vd = getOrAddVertex(d);
        indices.push(va, vc, vb);
        indices.push(vb, vc, vd);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('aWaterDepth', new THREE.Float32BufferAttribute(depths, 1));
  geo.setAttribute('aFlowDir', new THREE.Float32BufferAttribute(flows, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

const LAKE_VERT = /* glsl */ `
#include <fog_pars_vertex>

attribute float aWaterDepth;
attribute vec2 aFlowDir;

uniform float uTime;
uniform float uWindStrength;
uniform mat4 uMirrorMatrix;

varying vec3 vWorldPos;
varying vec4 vMirrorCoord;
varying float vDepth;
varying vec2 vFlowDir;

void main() {
  // Exact planar mirror coordinate evaluated on flat reflection plane y = WATER_Y
  // (mathematically exact from ANY camera position, pitch, yaw, and roll!)
  vec4 flatWp = modelMatrix * vec4(position, 1.0);
  vMirrorCoord = uMirrorMatrix * flatWp;

  vec3 pos = position;
  float shoreDamp = smoothstep(0.0, 0.60, aWaterDepth);
  float windAmp = 0.55 + uWindStrength * 0.75;

  // Gentle physical gravity-wave swell damped cleanly to zero at the shoreline
  float w1 = sin(pos.x * 0.44 + pos.z * 0.30 - uTime * 1.40) * 0.015;
  float w2 = cos(pos.x * 0.82 - pos.z * 0.66 - uTime * 1.88) * 0.010;
  float w3 = sin((pos.x * aFlowDir.x + pos.z * aFlowDir.y) * 1.40 - uTime * 2.65) * 0.007;
  pos.y += (w1 + w2 + w3) * shoreDamp * windAmp;

  vec4 wp = modelMatrix * vec4(pos, 1.0);
  vWorldPos = wp.xyz;
  vDepth = aWaterDepth;
  vFlowDir = aFlowDir;

  vec4 mvPosition = viewMatrix * wp;
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}
`;

const LAKE_FRAG = /* glsl */ `
#include <fog_pars_fragment>

uniform float uTime;
uniform float uWindStrength;
uniform sampler2D uReflectionMap;
uniform float uHasReflection;
uniform vec3 uSunDir;
uniform vec3 uMoonDir;
uniform vec3 uSunColor;
uniform vec3 uHorizonColor;
uniform vec3 uZenithColor;
uniform float uNightFactor;
uniform float uSunsetFactor;

varying vec3 vWorldPos;
varying vec4 vMirrorCoord;
varying float vDepth;
varying vec2 vFlowDir;

${WATER_NOISE_GLSL}

// Subtle organic water meniscus around bobbing wooden rowboat (zero artificial radar bullseye rings!)
float contactRippleHeight(vec2 p, float t) {
  vec2 dBoat = p - vec2(4.2, 21.8);
  if (dot(dBoat, dBoat) < 18.0) {
    vec2 boatLocal = vec2(
      dBoat.x * 0.813878 - dBoat.y * 0.581035,
      dBoat.x * 0.581035 + dBoat.y * 0.813878
    );
    float eBoat = length(boatLocal / vec2(0.76, 2.06));
    float dHull = max(0.0, (eBoat - 1.0) * 1.2);
    float nBreak = wNoise(p * 2.4 + vec2(t * 0.25, -t * 0.20));
    float boatWave = sin(dHull * 5.2 - t * 1.8 + nBreak * 2.6) * exp(-dHull * 2.4) * smoothstep(0.0, 0.12, dHull);
    return boatWave * 0.022 * (0.5 + 0.5 * nBreak);
  }
  return 0.0;
}

// Multi-scale physical capillary & gravity wave height field with calm glassy mirror pockets
float waveHeight(vec2 p, vec2 flow, float t, float wind, float rifflePatch) {
  vec2 drift1 = flow * t * 0.48;
  vec2 drift2 = vec2(-flow.y, flow.x) * t * 0.20 + flow * t * 0.32;

  // Broad gentle gravity swell
  float g1 = sin(dot(p, vec2(0.58, 0.38)) - t * 1.55) * 0.095;
  float g2 = sin(dot(p, vec2(-0.50, 0.74)) - t * 1.95) * 0.068;
  float g3 = sin(dot(p, vec2(1.22, -0.90)) - t * 2.65) * 0.038;

  // Fine wind-driven capillary wavelets concentrated in natural breeze riffle bands
  float capAmp = mix(0.42, 1.0, rifflePatch);
  float f1 = wFbm(p * 0.48 - drift1) * 0.26 * capAmp;
  float f2 = wFbm(p * 1.38 - drift2 * 1.35 + vec2(4.7, -3.1)) * 0.145 * capAmp;
  float f3 = wNoise(p * 3.85 - drift1 * 2.2) * 0.052 * capAmp;

  return (g1 + g2 + g3 + f1 + f2 + f3) * (0.48 + wind * 0.72) + contactRippleHeight(p, t);
}

// Physical analytical Rayleigh+Mie+Cloud fallback reflection if renderReflection hasn't run yet
// or when extreme edge wave ripples graze the outer 2% frustum border
vec3 sampleAnalyticSkyFallback(vec3 R) {
  float ry = clamp(R.y, 0.0, 1.0);
  vec3 midBlue = mix(uHorizonColor, uZenithColor, 0.52);
  vec3 sky = mix(uHorizonColor, midBlue, pow(smoothstep(0.0, 0.35, ry), 0.75));
  sky = mix(sky, uZenithColor, pow(smoothstep(0.20, 0.90, ry), 0.85));

  float sunDot = max(dot(R, uSunDir), 0.0);
  sky += uSunColor * pow(sunDot, 10.0) * 0.28 * (1.0 - uNightFactor * 0.9);

  float cloudN = smoothstep(0.46, 0.78, wFbm(R.xz / (ry + 0.20) * 0.45 + vec2(uTime * 0.008, 0.0)));
  vec3 cloudCol = mix(vec3(0.88, 0.91, 0.95), uSunColor * 0.95, 0.30 * uSunsetFactor) * mix(0.85, 0.08, uNightFactor);
  sky = mix(sky, cloudCol, cloudN * smoothstep(0.02, 0.22, ry) * 0.52);
  return sky;
}

void main() {
  vec2 p = vWorldPos.xz;
  vec3 viewVec = cameraPosition - vWorldPos;
  float camDist = length(viewVec);
  vec3 V = viewVec / max(camDist, 1e-4);

  // Natural wind-riffle patches alternating with glassy calm mirror zones
  float rifflePatch = smoothstep(0.32, 0.72, wFbm(p * 0.048 + vec2(uTime * 0.025, -uTime * 0.015)));

  float eps = mix(0.14, 0.32, smoothstep(10.0, 140.0, camDist));
  float hC = waveHeight(p, vFlowDir, uTime, uWindStrength, rifflePatch);
  float hX = waveHeight(p + vec2(eps, 0.0), vFlowDir, uTime, uWindStrength, rifflePatch);
  float hZ = waveHeight(p + vec2(0.0, eps), vFlowDir, uTime, uWindStrength, rifflePatch);

  // Distance normal filtering prevents distant sub-pixel aliasing while keeping foreground waves crisp
  float flowSpeed = length(vFlowDir);
  float streamRough = clamp((flowSpeed - 0.32) * 0.95, 0.0, 1.0);
  float distAtten = 1.0 / (1.0 + camDist * 0.010);
  float normalScale = mix(0.18, 0.44, streamRough) * distAtten * smoothstep(0.0, 0.14, vDepth);
  vec3 N = normalize(vec3((hC - hX) * normalScale / eps, 1.0, (hC - hZ) * normalScale / eps));

  vec3 R = reflect(-V, N);
  R.y = max(R.y, 0.005);

  // 1. Physical Schlick Fresnel for Air -> Water (IOR = 1.333 => F0 = 0.020)
  // Grazing angles -> ~96% mirror reflection; steep downward angles -> crystal-clear Beer-Lambert transmission
  float ndotv = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = clamp(0.02 + 0.96 * pow(1.0 - ndotv, 5.0), 0.02, 0.98);

  // 2. Real-Time 1536x960 4x MSAA Planar Mirror Reflection with 5-Tap Anisotropic Wave-Roughness Filtering
  float distFade = smoothstep(14.0, 115.0, camDist);
  float shoreRippleDamp = smoothstep(0.0, 0.30, vDepth);
  vec2 baseUV = vMirrorCoord.xy / max(vMirrorCoord.w, 1e-4) * 0.5 + 0.5;
  vec2 rawUV = baseUV + N.xz * (0.022 + 0.025 * distFade) * shoreRippleDamp;

  vec3 analyticRefl = sampleAnalyticSkyFallback(R);
  vec3 reflectionCol = analyticRefl;
  if (uHasReflection > 0.5) {
    const vec2 uvMin = vec2(0.002);
    const vec2 uvMax = vec2(0.998);
    vec2 texel = vec2(1.0 / 1536.0, 1.0 / 960.0);
    float waveSlope = length(N.xz);
    float grazingStretch = mix(0.96, 1.18, 1.0 - ndotv);
    float blurTexels = clamp(0.55 + waveSlope * 7.5 + distFade * 0.20, 0.55, 2.35);
    vec2 blurStep = texel * vec2(0.85, 1.45 * grazingStretch) * blurTexels;

    vec2 reflUV0 = clamp(rawUV, uvMin, uvMax);
    vec2 reflUV1 = clamp(rawUV + vec2( 0.8944,  0.4472) * blurStep, uvMin, uvMax);
    vec2 reflUV2 = clamp(rawUV + vec2(-0.8944, -0.4472) * blurStep, uvMin, uvMax);
    vec2 reflUV3 = clamp(rawUV + vec2(-0.4472,  0.8944) * blurStep, uvMin, uvMax);
    vec2 reflUV4 = clamp(rawUV + vec2( 0.4472, -0.8944) * blurStep, uvMin, uvMax);

    vec3 planarRefl =
      texture2D(uReflectionMap, reflUV0).rgb * 0.36 +
      (
        texture2D(uReflectionMap, reflUV1).rgb +
        texture2D(uReflectionMap, reflUV2).rgb +
        texture2D(uReflectionMap, reflUV3).rgb +
        texture2D(uReflectionMap, reflUV4).rgb
      ) * 0.16;

    float inFrustum =
      smoothstep(0.0, 0.022, rawUV.x) *
      smoothstep(1.0, 0.978, rawUV.x) *
      smoothstep(0.0, 0.022, rawUV.y) *
      smoothstep(1.0, 0.978, rawUV.y) *
      step(0.001, vMirrorCoord.w);
    reflectionCol = mix(analyticRefl, planarRefl, inFrustum);
  }

  // 3. Beer-Lambert Water Volume Absorption & Shallow Shore Transmission
  // Deep water (vDepth > 1.8m): rich dark alpine-emerald / deep navy absorption (linear)
  vec3 shallowScatter = vec3(0.036, 0.092, 0.088);
  vec3 deepAbsorption = vec3(0.015, 0.055, 0.065);
  float depthMix = 1.0 - exp(-vDepth * 1.15);
  vec3 waterInscatter = mix(shallowScatter, deepAbsorption, smoothstep(0.25, 1.85, vDepth));

  // Physical sky + sun volume irradiance scaling (never neon or muddy orange)
  vec3 skyAmbient = mix(uHorizonColor, uZenithColor, 0.48);
  float sunUp = max(uSunDir.y, 0.0);
  vec3 volumeLight = skyAmbient * 0.85 + uSunColor * (0.32 * sunUp) + vec3(0.18, 0.22, 0.26);
  volumeLight *= mix(1.0, 0.12, uNightFactor);
  vec3 waterBody = waterInscatter * volumeLight * (0.65 + 0.35 * depthMix);

  // Subtle refracted sunlit caustics dancing in crystal-clear shallow water (vDepth < 1.1m)
  float shallowVis = (1.0 - smoothstep(0.15, 1.15, vDepth)) * smoothstep(0.02, 0.12, vDepth);
  if (shallowVis > 0.001 && uNightFactor < 0.85) {
    float c1 = wNoise(p * 3.4 + N.xz * 2.2 + vec2(uTime * 0.65, -uTime * 0.45));
    float c2 = wNoise(p * 3.7 - N.xz * 1.8 - vec2(uTime * 0.52, uTime * 0.60));
    float caustic = pow(clamp(c1 * c2 * 2.4, 0.0, 1.0), 3.0);
    waterBody += uSunColor * caustic * 0.11 * shallowVis * (1.0 - uNightFactor);
  }

  // Combine Beer-Lambert water volume with real 3D planar mirror reflection via physical Schlick Fresnel
  vec3 color = mix(waterBody, reflectionCol, fresnel);

  // 4. Pinpoint HDR Solar Specular Glints (and Crisp Silvery Lunar Glints at Night)
  float dayVis = 1.0 - smoothstep(0.22, 0.72, uNightFactor);
  float microFacet = smoothstep(0.35, 0.88, wNoise(p * 5.2 - uTime * vec2(0.95, 0.68)));
  float sunGlintPinpoint = pow(max(dot(R, uSunDir), 0.0), 450.0) * 6.0;
  float sunGlintSparkle  = pow(max(dot(R, uSunDir), 0.0), 140.0) * (0.45 + 0.95 * microFacet);
  vec3 sunSpec = uSunColor * (sunGlintPinpoint + sunGlintSparkle) * dayVis;
  color += sunSpec;

  float moonVis = smoothstep(0.30, 0.85, uNightFactor) * smoothstep(0.0, 0.12, uMoonDir.y);
  float moonGlint = pow(max(dot(R, uMoonDir), 0.0), 320.0) * 2.4 + pow(max(dot(R, uMoonDir), 0.0), 90.0) * 0.32 * microFacet;
  color += vec3(0.66, 0.80, 1.0) * moonGlint * moonVis;

  // 5. Delicate Natural White-Silver Capillary Shoreline Foam & Plunge Pool Aeration
  float foamNoise = wFbm(p * 2.15 - vFlowDir * uTime * 0.75);
  float fineBubbles = wNoise(p * 7.5 + vec2(uTime * 0.4, -uTime * 0.5));
  float shoreLap = 0.5 + 0.5 * sin(vDepth * 30.0 - uTime * 1.9 + foamNoise * 3.8);
  float shoreZone = (1.0 - smoothstep(0.02, 0.24, vDepth)) * smoothstep(0.0, 0.035, vDepth);
  float shoreFoam = shoreZone * smoothstep(0.52, 0.84, shoreLap * 0.52 + foamNoise * 0.34 + fineBubbles * 0.26);

  // Waterfall plunge pool aerated whitewater around (-74, -35.8)
  float dPlunge = length(p - vec2(-74.0, -35.8));
  float plungeZone = 1.0 - smoothstep(1.8, 9.2, dPlunge);
  float plungeRipple = 0.5 + 0.5 * sin(dPlunge * 3.6 - uTime * 4.0 + foamNoise * 4.6);
  float plungeFoam = plungeZone * smoothstep(0.38, 0.78, plungeRipple * 0.48 + foamNoise * 0.38 + fineBubbles * 0.24);

  // Rapid stream riffle froth
  float streamFoam = smoothstep(0.75, 1.28, flowSpeed) * smoothstep(0.62, 0.86, foamNoise * 0.7 + fineBubbles * 0.3) * 0.28;

  // Whisper-subtle organic meniscus right against rowboat hull & pier pilings (zero glowing circles!)
  float contactFoam = 0.0;
  vec2 dBoatF = p - vec2(4.2, 21.8);
  if (dot(dBoatF, dBoatF) < 12.0) {
    vec2 boatLF = vec2(dBoatF.x * 0.813878 - dBoatF.y * 0.581035, dBoatF.x * 0.581035 + dBoatF.y * 0.813878);
    float eBoatF = length(boatLF / vec2(0.75, 2.05));
    float hullRing = exp(-pow((eBoatF - 1.03) / 0.065, 2.0)) * smoothstep(0.95, 1.01, eBoatF);
    contactFoam += hullRing * smoothstep(0.45, 0.85, fineBubbles * 0.65 + foamNoise * 0.35) * 0.24;
  }

  float totalFoam = clamp(shoreFoam * 0.52 + plungeFoam * 0.78 + streamFoam + contactFoam, 0.0, 0.86);
  vec3 aeratedWhite = vec3(0.88, 0.92, 0.95);
  vec3 foamLight = mix(uSunColor * 0.45 + skyAmbient * 0.55, vec3(0.24, 0.34, 0.50), uNightFactor * 0.86);
  vec3 foamCol = aeratedWhite * max(foamLight, vec3(0.10));
  color = mix(color, foamCol, totalFoam);

  // 6. Crystal-Clear Shallow Shore Transmission -> Rich Opaque Deep Lake
  // Shallow shore (vDepth < 0.8m) stays genuinely transparent at steep angles so real wet pebbles & sand show through!
  float edgeFeather = smoothstep(0.0, 0.08, vDepth);
  float transAlpha = edgeFeather * mix(0.28, 0.96, smoothstep(0.04, 1.4, vDepth));
  float reflPresence = clamp(fresnel * 0.95 + length(sunSpec) * 0.25 + totalFoam * 0.88, 0.0, 0.98) * smoothstep(0.0, 0.045, vDepth);
  float alpha = clamp(max(transAlpha, reflPresence), 0.0, 0.985);

  gl_FragColor = vec4(color, alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}
`;

// Build a curved multi-segment parametric waterfall ribbon between top and bottom
function buildWaterfallRibbonGeometry(top, bottom, widthTop, widthBottom, depthOffset, lateralOffset, archBoost) {
  const segX = 28;
  const segY = 42;
  const dx = bottom[0] - top[0];
  const dz = bottom[2] - top[2];
  const horizDist = Math.hypot(dx, dz) || 1;
  const fwdX = dx / horizDist;
  const fwdZ = dz / horizDist;
  const rightX = -fwdZ;
  const rightZ = fwdX;

  const positions = [];
  const uvs = [];
  const indices = [];

  for (let iy = 0; iy <= segY; iy++) {
    const v = iy / segY; // 0 = crest, 1 = plunge pool
    const y = THREE.MathUtils.lerp(top[1], bottom[1], Math.pow(v, 1.48)) + Math.sin(v * Math.PI) * (1.0 - v) * archBoost;
    const hAdvance = horizDist * Math.pow(v, 0.74) + depthOffset;
    const halfW = THREE.MathUtils.lerp(widthTop, widthBottom, v) * 0.5;

    for (let ix = 0; ix <= segX; ix++) {
      const u = ix / segX;
      const side = (u - 0.5) * 2.0;
      // Organic rock-ledge breakup across waterfall width (avoids uniform geometric cone look)
      const curveOut =
        Math.cos(side * Math.PI * 0.5) * 0.72 +
        Math.sin(side * 5.2 + v * 2.6) * 0.16 +
        Math.cos(side * 9.5 - v * 1.8) * 0.07;
      const px = top[0] + fwdX * (hAdvance + curveOut) + rightX * (side * halfW + lateralOffset);
      const pz = top[2] + fwdZ * (hAdvance + curveOut) + rightZ * (side * halfW + lateralOffset);

      positions.push(px, y, pz);
      uvs.push(u, v);
    }
  }

  const rowLen = segX + 1;
  for (let iy = 0; iy < segY; iy++) {
    for (let ix = 0; ix < segX; ix++) {
      const a = iy * rowLen + ix;
      const b = a + 1;
      const c = a + rowLen;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

const WATERFALL_VERT = /* glsl */ `
#include <fog_pars_vertex>
varying vec2 vUv;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

void main() {
  vUv = uv;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vWorldNormal = normalize(mat3(modelMatrix) * normal);
  vec4 mvPosition = viewMatrix * wp;
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}
`;

// Photographic Translucent White-Water Cascade Shader:
// Cool crisp aerated white-silver water droplets & threads with genuine transparent gaps
// (alpha 0.15..0.82) so dark wet cliff rock shows behind the falling water sheet!
const WATERFALL_FRAG = /* glsl */ `
#include <fog_pars_fragment>

uniform float uTime;
uniform float uSpeed;
uniform float uOpacity;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uHorizonColor;
uniform vec3 uZenithColor;
uniform float uNightFactor;
uniform float uSunsetFactor;

varying vec2 vUv;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

${WATER_NOISE_GLSL}

void main() {
  // Gravity acceleration stretches water threads vertically as they fall
  float accelY = vUv.y * (0.95 + 0.65 * vUv.y);
  float t = uTime * uSpeed;

  // Macro rock-split chutes (carves distinct natural water channels & rock-revealing gaps!)
  float chuteSplit = wFbm(vec2(vUv.x * 6.5 + 1.7, vUv.y * 0.65));
  float chuteMask = smoothstep(0.24, 0.64, chuteSplit);

  // High-frequency scrolling fine droplet streaks & aerated filaments
  float ribbon1  = wFbm(vec2(vUv.x * 18.0, accelY * 4.5 - t * 1.45));
  float filament = wFbm(vec2(vUv.x * 42.0 + 3.7, accelY * 10.5 - t * 2.35));
  float droplets = wNoise(vec2(vUv.x * 78.0 - 5.1, accelY * 22.0 - t * 3.55));
  float microMist = wNoise(vec2(vUv.x * 115.0 + 2.4, accelY * 32.0 - t * 4.4));

  float waterDensity = ribbon1 * 0.38 + filament * 0.32 + droplets * 0.20 + microMist * 0.10;
  float aeratedCore = smoothstep(0.36, 0.78, waterDensity);
  float fineSpray = smoothstep(0.54, 0.88, droplets * 0.6 + microMist * 0.4);

  // Feathered lateral & crest/plunge transitions
  float edgeX = sin(clamp(vUv.x, 0.0, 1.0) * 3.14159265);
  edgeX = pow(max(edgeX, 0.0), 0.72);
  float crestJoin = smoothstep(0.0, 0.08, vUv.y);
  // Coherent water lip at crest -> shredded aerated droplets mid/lower drop
  float crestCoherence = (1.0 - smoothstep(0.04, 0.28, vUv.y)) * 0.32;
  float plungeDissolve = 1.0 - smoothstep(0.84, 1.0, vUv.y) * 0.35;

  // Cool crisp aerated white-silver water droplets & clear dark-slate water threads (NEVER yellow!)
  vec3 clearThreadCol = vec3(0.20, 0.30, 0.36);
  vec3 aeratedSilver  = vec3(0.88, 0.92, 0.95);
  vec3 dropletBase = mix(clearThreadCol, aeratedSilver, clamp(0.38 + 0.62 * aeratedCore + fineSpray * 0.25, 0.0, 1.0));

  // Physical illumination: uSunColor * 0.45 + skyAmbient * 0.55 + subtle terrain shadow modulation
  vec3 skyAmbient = mix(uHorizonColor, uZenithColor, 0.52);
  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(cameraPosition - vWorldPos);
  float sunFacing = 0.55 + 0.45 * clamp(dot(N, uSunDir) * 0.5 + 0.5, 0.0, 1.0);
  vec3 dayIrradiance = uSunColor * (0.45 * sunFacing) + skyAmbient * 0.55;
  vec3 nightIrradiance = vec3(0.16, 0.24, 0.38);
  vec3 litWater = dropletBase * mix(dayIrradiance, nightIrradiance, uNightFactor * 0.90);

  // Subtle crisp white-silver droplet specular glints (restrained so UnrealBloom never turns it neon)
  vec3 H = normalize(uSunDir + V);
  float dropletGlint = pow(max(dot(N, H), 0.0), 42.0) * fineSpray * (1.0 - uNightFactor);
  litWater += mix(vec3(0.92, 0.95, 0.98), uSunColor, 0.30) * dropletGlint * 0.32;

  // Transparent gaps (0.14..0.82) reveal wet dark limestone cliff behind the falling cascade
  float sheetStructure = mix(0.16, 0.84, aeratedCore * (0.42 + 0.58 * chuteMask) + crestCoherence);
  float alpha = edgeX * crestJoin * plungeDissolve * sheetStructure * uOpacity;
  alpha = clamp(alpha, 0.0, 0.82);
  if (alpha < 0.02) discard;

  gl_FragColor = vec4(litWater, alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}
`;

// Dedicated Soft Radial Plunge-Pool Spray Mist Shader (zero rectangular plane edges!)
const WATERFALL_MIST_FRAG = /* glsl */ `
#include <fog_pars_fragment>

uniform float uTime;
uniform float uOpacity;
uniform vec3 uSunColor;
uniform vec3 uHorizonColor;
uniform vec3 uZenithColor;
uniform float uNightFactor;

varying vec2 vUv;

${WATER_NOISE_GLSL}

void main() {
  vec2 centered = vUv * 2.0 - 1.0;
  float r = length(centered * vec2(0.95, 1.12));
  if (r > 1.0) discard;

  // Soft billowing radial FBM vapor cloud drifting upward
  float n1 = wFbm(vUv * 3.4 - vec2(uTime * 0.09, uTime * 0.22));
  float n2 = wFbm(vUv * 6.8 + vec2(uTime * 0.12, -uTime * 0.16));
  float vapor = smoothstep(0.28, 0.78, n1 * 0.65 + n2 * 0.35);
  float radialEnvelope = pow(1.0 - smoothstep(0.12, 0.98, r), 1.65);

  vec3 skyAmbient = mix(uHorizonColor, uZenithColor, 0.50);
  vec3 mistLight = mix(uSunColor * 0.42 + skyAmbient * 0.58, vec3(0.16, 0.24, 0.38), uNightFactor * 0.90);
  vec3 col = vec3(0.90, 0.93, 0.96) * mistLight;

  float alpha = clamp(vapor * radialEnvelope * uOpacity, 0.0, 0.30);
  if (alpha < 0.008) discard;

  gl_FragColor = vec4(col, alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}
`;

const PLUNGE_FOAM_FRAG = /* glsl */ `
#include <fog_pars_fragment>

uniform float uTime;
uniform vec3 uSunColor;
uniform vec3 uHorizonColor;
uniform vec3 uZenithColor;
uniform float uNightFactor;

varying vec2 vUv;

${WATER_NOISE_GLSL}

void main() {
  vec2 centered = vUv * 2.0 - 1.0;
  float r = length(centered);
  if (r > 1.0) discard;
  float ang = atan(centered.y, centered.x);

  // Crisp aerated whitewater boil & radiating lacy foam filaments in plunge pool
  float n1 = wFbm(vec2(ang * 2.6, r * 5.8 - uTime * 1.55));
  float n2 = wFbm(centered * 6.5 - vec2(0.0, uTime * 0.75));
  float fine = wNoise(centered * 18.0 - vec2(uTime * 0.5, uTime * 0.8));
  float rings = 0.5 + 0.5 * sin(r * 18.0 - uTime * 3.6 + n1 * 4.4);

  float radialFade = (1.0 - smoothstep(0.30, 1.0, r)) * smoothstep(0.02, 0.15, r);
  float centerBoil = (1.0 - smoothstep(0.0, 0.38, r)) * smoothstep(0.28, 0.76, n2 * 0.65 + fine * 0.35);
  float lacyRings  = radialFade * smoothstep(0.42, 0.82, rings * 0.46 + n1 * 0.34 + fine * 0.24);
  float foam = clamp(centerBoil * 0.85 + lacyRings * 0.72, 0.0, 1.0);

  vec3 skyAmbient = mix(uHorizonColor, uZenithColor, 0.50);
  vec3 lightCol = mix(uSunColor * 0.45 + skyAmbient * 0.55, vec3(0.18, 0.26, 0.42), uNightFactor * 0.88);
  vec3 col = vec3(0.89, 0.93, 0.96) * max(lightCol, vec3(0.10));

  float alpha = foam * 0.74 * (1.0 - smoothstep(0.70, 1.0, r));
  if (alpha < 0.01) discard;

  gl_FragColor = vec4(col, alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}
`;

// Build a slender curved 3D tube following a parabolic fountain water arc
function buildParabolicArcGeometry(r0, y0, r1, y1, peakExtra, angleRad, radiusStart, radiusEnd) {
  const segs = 20;
  const radialSegs = 10;
  const ca = Math.cos(angleRad);
  const sa = Math.sin(angleRad);

  const curvePts = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const r = THREE.MathUtils.lerp(r0, r1, t);
    const y = THREE.MathUtils.lerp(y0, y1, t * t) + Math.sin(t * Math.PI) * peakExtra;
    curvePts.push(new THREE.Vector3(r * ca, y, r * sa));
  }

  const positions = [];
  const uvs = [];
  const indices = [];
  const tangent = new THREE.Vector3();
  const side = new THREE.Vector3(-sa, 0, ca);
  const normal = new THREE.Vector3();
  const azSeed = ((angleRad / (Math.PI * 2)) % 1 + 1) % 1;

  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const p = curvePts[i];
    const pPrev = curvePts[Math.max(0, i - 1)];
    const pNext = curvePts[Math.min(segs, i + 1)];
    tangent.subVectors(pNext, pPrev).normalize();
    normal.crossVectors(side, tangent).normalize();

    const rad = THREE.MathUtils.lerp(radiusStart, radiusEnd, t);
    for (let j = 0; j <= radialSegs; j++) {
      const a = (j / radialSegs) * Math.PI * 2;
      const cosA = Math.cos(a);
      const sinA = Math.sin(a);
      const vx = p.x + (side.x * cosA + normal.x * sinA) * rad;
      const vy = p.y + (side.y * cosA + normal.y * sinA) * rad;
      const vz = p.z + (side.z * cosA + normal.z * sinA) * rad;
      positions.push(vx, vy, vz);
      uvs.push(azSeed + (j / radialSegs) * 0.08, t);
    }
  }

  const ring = radialSegs + 1;
  for (let i = 0; i < segs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * ring + j;
      const b = a + 1;
      const c = a + ring;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

// Build a scalloped translucent cascading water veil spilling over a circular fountain bowl rim
function buildFountainVeilGeometry(rTop, yTop, rBot, yBot, segs = 56, heightSegs = 18) {
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let iy = 0; iy <= heightSegs; iy++) {
    const v = iy / heightSegs;
    const baseR = THREE.MathUtils.lerp(rTop, rBot, Math.pow(v, 0.72));
    const y = THREE.MathUtils.lerp(yTop, yBot, Math.pow(v, 1.38));
    for (let ix = 0; ix <= segs; ix++) {
      const u = ix / segs;
      const a = u * Math.PI * 2;
      let r = baseR;
      r *= 1.0 + 0.012 * Math.sin(a * 18.0);
      positions.push(Math.cos(a) * r, y, Math.sin(a) * r);
      uvs.push(u, v);
    }
  }

  const row = segs + 1;
  for (let iy = 0; iy < heightSegs; iy++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iy * row + ix;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

// Photographic Translucent Silver-White Fountain Jets & 35:1 Velocity-Stretched Cascading Filaments
const FOUNTAIN_STREAM_FRAG = /* glsl */ `
#include <fog_pars_fragment>

uniform float uTime;
uniform float uSpeed;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uHorizonColor;
uniform vec3 uZenithColor;
uniform float uNightFactor;

varying vec2 vUv;
varying vec3 vWorldPos;
varying vec3 vWorldNormal;

${WATER_NOISE_GLSL}

void main() {
  // True 35:1 gravity-accelerated vertical stretch vs high-frequency azimuthal filaments (zero round polka-dots!)
  float accelFlow = vUv.y * (2.6 + 1.8 * vUv.y) - uTime * uSpeed * 0.55;
  float streakPrimary = wNoiseCyl(vec2(vUv.x * 95.0, accelFlow), 95.0);
  float streakFine    = wNoiseCyl(vec2(vUv.x * 210.0 + 17.0, accelFlow * 1.35 - uTime * uSpeed * 0.25), 210.0);
  float filaments     = streakPrimary * 0.54 + streakFine * 0.46;

  // Fine high-frequency aerated break-up droplets concentrated in lower half (vUv.y > 0.42)
  float lowerMask = smoothstep(0.36, 0.72, vUv.y);
  float breakup1 = wNoiseCyl(vec2(vUv.x * 260.0 + 31.0, vUv.y * 38.0 - uTime * uSpeed * 2.2), 260.0);
  float breakup2 = wNoiseCyl(vec2(vUv.x * 165.0 + 7.0, vUv.y * 26.0 - uTime * uSpeed * 1.75), 165.0);
  float dropletStreaks = smoothstep(0.46, 0.88, breakup1 * 0.62 + breakup2 * 0.38) * lowerMask;

  // Frothy lacy splash mist right at the bottom impact rim
  float impactRim = smoothstep(0.78, 0.98, vUv.y);
  float rimLace = smoothstep(0.34, 0.82, breakup1 * 0.55 + streakFine * 0.45) * impactRim;

  // Coherent glassy spillover sheet near bowl lip -> silky vertical liquid threads & aerated streaks below
  float lipSheet = (1.0 - smoothstep(0.02, 0.30, vUv.y)) * 0.32;
  float threadMask = smoothstep(0.32, 0.78, filaments);
  float density = clamp(threadMask * (1.0 - 0.26 * lowerMask) + dropletStreaks * 0.72 + rimLace * 0.55 + lipSheet, 0.0, 1.0);
  float sparkle = smoothstep(0.68, 0.95, breakup1) * lowerMask + smoothstep(0.74, 0.96, streakFine) * 0.45;

  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 N = normalize(vWorldNormal);
  float fresnel = pow(1.0 - abs(dot(N, V)), 2.4);
  vec3 H = normalize(uSunDir + V);
  float specGlint = pow(max(dot(N, H), 0.0), 84.0) * (1.0 - uNightFactor);

  // Cool crisp translucent liquid glass & aerated silver-white filaments (NEVER yellow!)
  vec3 clearGlass = vec3(0.26, 0.39, 0.46);
  vec3 silverDrop = vec3(0.90, 0.94, 0.97);
  vec3 skyAmbient = mix(uHorizonColor, uZenithColor, 0.52);
  vec3 lightCol = mix(uSunColor * 0.44 + skyAmbient * 0.56, vec3(0.20, 0.30, 0.48), uNightFactor * 0.88);

  vec3 col = mix(clearGlass, silverDrop, clamp(0.22 + 0.78 * density, 0.0, 1.0)) * max(lightCol, vec3(0.10));
  col += mix(vec3(0.95, 0.98, 1.0), uSunColor, 0.26) * (sparkle * 0.28 + specGlint * 0.48) * (1.0 - uNightFactor * 0.85);

  float endFade = smoothstep(0.0, 0.05, vUv.y) * (1.0 - smoothstep(0.90, 1.0, vUv.y) * 0.28);
  float alpha = clamp((0.08 + 0.58 * density + 0.14 * fresnel) * endFade, 0.0, 0.80);
  if (alpha < 0.02) discard;

  gl_FragColor = vec4(col, alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}
`;

const FOUNTAIN_POOL_FRAG = /* glsl */ `
#include <fog_pars_fragment>

uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uHorizonColor;
uniform vec3 uZenithColor;
uniform float uNightFactor;

varying vec2 vUv;
varying vec3 vWorldPos;

${WATER_NOISE_GLSL}

float poolRippleField(vec2 c, float t) {
  float r = length(c);
  float dOuter = abs(r - 0.72);
  float dInner = abs(r - 0.42);
  float wOuter = sin((r - 0.72) * 54.0 - t * 6.4) * exp(-dOuter * 5.2);
  float wOuterIn = sin((0.72 - r) * 42.0 - t * 5.4) * exp(-dOuter * 4.6) * 0.65;
  float wInner = sin(dInner * 48.0 - t * 5.9) * exp(-dInner * 5.8) * 0.82;
  float microCap = (wNoise(c * 15.0 + vec2(t * 0.7, -t * 0.55)) - 0.5) * 0.45
                 + (wNoise(c * 29.0 - vec2(t * 1.1, t * 0.85)) - 0.5) * 0.24;
  return wOuter + wOuterIn + wInner + microCap;
}

void main() {
  vec2 c = vUv * 2.0 - 1.0;
  float r = length(c);
  if (r > 1.0) discard;

  // Finite-difference normal from multi-tier concentric splash ripple rings (r = 0.42 & r = 0.72)
  const float e = 0.014;
  float h0 = poolRippleField(c, uTime);
  float hx = poolRippleField(c + vec2(e, 0.0), uTime);
  float hz = poolRippleField(c + vec2(0.0, e), uTime);
  vec3 N = normalize(vec3((h0 - hx) * 0.055 / e, 1.0, (h0 - hz) * 0.055 / e));

  vec3 V = normalize(cameraPosition - vWorldPos);
  vec3 R = reflect(-V, N);
  float fresnel = clamp(0.03 + 0.94 * pow(1.0 - max(dot(N, V), 0.0), 5.0), 0.03, 0.96);

  vec3 skyAmbient = mix(uHorizonColor, uZenithColor, 0.50);
  vec3 basinWater = vec3(0.024, 0.078, 0.084) * mix(skyAmbient * 0.82 + uSunColor * 0.36, vec3(0.08, 0.12, 0.20), uNightFactor);
  vec3 skyRefl = mix(uHorizonColor, uZenithColor, pow(clamp(R.y, 0.0, 1.0), 0.70)) * mix(1.0, 0.12, uNightFactor);
  vec3 col = mix(basinWater, skyRefl, fresnel);

  // Crisp normal specular glints + micro-sparkle across concentric splash wavelets
  float sunGlint = pow(max(dot(R, uSunDir), 0.0), 320.0) * 4.2 + pow(max(dot(R, uSunDir), 0.0), 72.0) * 0.45;
  col += uSunColor * sunGlint * (1.0 - uNightFactor * 0.88);

  // Lacy aerated bubble rings where the cascading veils & jets strike at r = 0.72 and r = 0.42
  float bubCoarse = wNoise(c * 24.0 - vec2(uTime * 1.15, -uTime * 0.85));
  float bubFine   = wNoise(c * 52.0 + vec2(uTime * 1.65, uTime * 1.25));
  float laceTex   = smoothstep(0.38, 0.84, bubCoarse * 0.55 + bubFine * 0.45);
  float ring72 = exp(-pow((r - 0.72) / 0.065, 2.0)) * laceTex;
  float ring42 = exp(-pow((r - 0.42) / 0.055, 2.0)) * laceTex * 0.82;
  float splashFoam = clamp(ring72 + ring42, 0.0, 1.0);

  vec3 foamCol = vec3(0.90, 0.94, 0.97) * mix(uSunColor * 0.45 + skyAmbient * 0.55, vec3(0.20, 0.30, 0.46), uNightFactor * 0.88);
  col = mix(col, foamCol, splashFoam * 0.62);

  gl_FragColor = vec4(col, 0.86);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  #include <fog_fragment>
}
`;

export function createWater(scene) {
  // Shared dynamic uniform references synchronized cleanly in update()
  const shared = {
    uTime: { value: 0 },
    uWindStrength: { value: 0.45 },
    uSunDir: { value: new THREE.Vector3(-0.63, 0.29, -0.72).normalize() },
    uMoonDir: { value: new THREE.Vector3(0.45, 0.45, -0.76).normalize() },
    uSunColor: { value: new THREE.Color('#ffe0b2') },
    uHorizonColor: { value: new THREE.Color('#d8bfa8') },
    uZenithColor: { value: new THREE.Color('#1c4282') },
    uNightFactor: { value: 0.0 },
    uSunsetFactor: { value: 0.9 }
  };

  // Real-Time 1536x960 4x MSAA Linear HDR Planar Mirror Reflection Target & Virtual Camera
  const reflectionRT = new THREE.WebGLRenderTarget(1536, 960, {
    samples: 4,
    type: THREE.HalfFloatType,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    generateMipmaps: false,
    depthBuffer: true,
    stencilBuffer: false
  });
  reflectionRT.texture.name = 'ArcadiaMirrorLakeReflection';

  const mirrorCamera = new THREE.PerspectiveCamera();
  const mirrorMatrix = new THREE.Matrix4();
  const clipPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -WATER_Y + 0.08);
  const clipPlanes = [clipPlane];

  // Scratch vectors for zero-allocation planar reflection update
  const camPos = new THREE.Vector3();
  const camRight = new THREE.Vector3();
  const camUp = new THREE.Vector3();
  const camBack = new THREE.Vector3();
  const mirrorPos = new THREE.Vector3();
  const targetPos = new THREE.Vector3();
  const mirrorTarget = new THREE.Vector3();
  const mirrorUp = new THREE.Vector3();
  let hasRenderedReflectionOnce = false;

  // 1. Mirror Lake & Winding Stream Surface
  const waterGeo = buildWaterSurfaceGeometry();
  const waterMat = new THREE.ShaderMaterial({
    vertexShader: LAKE_VERT,
    fragmentShader: LAKE_FRAG,
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uTime: { value: 0 },
        uWindStrength: { value: 0.45 },
        uMirrorMatrix: { value: new THREE.Matrix4() },
        uReflectionMap: { value: null },
        uHasReflection: { value: 0.0 },
        uSunDir: { value: shared.uSunDir.value.clone() },
        uMoonDir: { value: shared.uMoonDir.value.clone() },
        uSunColor: { value: shared.uSunColor.value.clone() },
        uHorizonColor: { value: shared.uHorizonColor.value.clone() },
        uZenithColor: { value: shared.uZenithColor.value.clone() },
        uNightFactor: { value: 0 },
        uSunsetFactor: { value: 0.9 }
      }
    ]),
    transparent: true,
    depthWrite: false,
    fog: true
  });
  // Assign live renderTarget texture AFTER UniformsUtils.merge (merge clones objects and breaks RT binding!)
  waterMat.uniforms.uReflectionMap.value = reflectionRT.texture;

  const waterMesh = new THREE.Mesh(waterGeo, waterMat);
  waterMesh.name = 'ArcadiaMirrorLake';
  waterMesh.renderOrder = 2;
  scene.add(waterMesh);

  // 2. Western Cliff Waterfall Group (LANDMARKS.waterfall)
  const waterfallGroup = new THREE.Group();
  waterfallGroup.name = 'ArcadiaCliffWaterfall';
  const wfTop = LANDMARKS.waterfall.top;
  const wfBot = LANDMARKS.waterfall.bottom;

  const makeWaterfallMat = (speed, opacity) =>
    new THREE.ShaderMaterial({
      vertexShader: WATERFALL_VERT,
      fragmentShader: WATERFALL_FRAG,
      uniforms: THREE.UniformsUtils.merge([
        THREE.UniformsLib.fog,
        {
          uTime: { value: 0 },
          uSpeed: { value: speed },
          uOpacity: { value: opacity },
          uSunDir: { value: shared.uSunDir.value.clone() },
          uSunColor: { value: shared.uSunColor.value.clone() },
          uHorizonColor: { value: shared.uHorizonColor.value.clone() },
          uZenithColor: { value: shared.uZenithColor.value.clone() },
          uNightFactor: { value: 0 },
          uSunsetFactor: { value: 0.9 }
        }
      ]),
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      fog: true
    });

  const wfMaterials = [];
  // Main aerated cascade sheet (with natural transparent rock-revealing gaps)
  const wfMainMat = makeWaterfallMat(2.25, 0.92);
  wfMaterials.push(wfMainMat);
  const wfMain = new THREE.Mesh(
    buildWaterfallRibbonGeometry(wfTop, wfBot, 4.8, 6.8, 0.0, 0.0, 0.52),
    wfMainMat
  );
  wfMain.renderOrder = 3;
  waterfallGroup.add(wfMain);

  // Outer fine droplet spray veil
  const wfVeilMat = makeWaterfallMat(2.95, 0.52);
  wfMaterials.push(wfVeilMat);
  const wfVeil = new THREE.Mesh(
    buildWaterfallRibbonGeometry(wfTop, wfBot, 5.5, 7.9, 0.55, 0.0, 0.78),
    wfVeilMat
  );
  wfVeil.renderOrder = 4;
  waterfallGroup.add(wfVeil);

  // Flanking secondary rock-ledge tendrils
  const wfSideMat = makeWaterfallMat(1.95, 0.74);
  wfMaterials.push(wfSideMat);
  const wfLeft = new THREE.Mesh(
    buildWaterfallRibbonGeometry(
      [wfTop[0], wfTop[1] - 1.4, wfTop[2]],
      wfBot,
      1.6,
      2.5,
      -0.15,
      -3.3,
      0.34
    ),
    wfSideMat
  );
  const wfRight = new THREE.Mesh(
    buildWaterfallRibbonGeometry(
      [wfTop[0], wfTop[1] - 2.1, wfTop[2]],
      wfBot,
      1.45,
      2.3,
      -0.1,
      3.1,
      0.28
    ),
    wfSideMat
  );
  wfLeft.renderOrder = 3;
  wfRight.renderOrder = 3;
  waterfallGroup.add(wfLeft, wfRight);

  // Plunge pool lacy aerated foam ring
  const plungeFoamMat = new THREE.ShaderMaterial({
    vertexShader: WATERFALL_VERT,
    fragmentShader: PLUNGE_FOAM_FRAG,
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uTime: { value: 0 },
        uSunColor: { value: shared.uSunColor.value.clone() },
        uHorizonColor: { value: shared.uHorizonColor.value.clone() },
        uZenithColor: { value: shared.uZenithColor.value.clone() },
        uNightFactor: { value: 0 }
      }
    ]),
    transparent: true,
    depthWrite: false,
    fog: true
  });
  const plungeFoamGeo = new THREE.PlaneGeometry(15.4, 15.4, 1, 1);
  plungeFoamGeo.rotateX(-Math.PI / 2);
  const plungeFoamMesh = new THREE.Mesh(plungeFoamGeo, plungeFoamMat);
  plungeFoamMesh.position.set(wfBot[0], WATER_Y + 0.05, wfBot[2]);
  plungeFoamMesh.renderOrder = 4;
  waterfallGroup.add(plungeFoamMesh);

  // Seamless radial billowing white water-vapor mist hovering over plunge pool
  const mistMat = new THREE.ShaderMaterial({
    vertexShader: WATERFALL_VERT,
    fragmentShader: WATERFALL_MIST_FRAG,
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uTime: { value: 0 },
        uOpacity: { value: 0.28 },
        uSunColor: { value: shared.uSunColor.value.clone() },
        uHorizonColor: { value: shared.uHorizonColor.value.clone() },
        uZenithColor: { value: shared.uZenithColor.value.clone() },
        uNightFactor: { value: 0 }
      }
    ]),
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    fog: true
  });
  wfMaterials.push(mistMat);

  const mistPuffs = [];
  for (let i = 0; i < 4; i++) {
    const puffGeo = new THREE.PlaneGeometry(9.5 + i * 1.6, 6.0 + i * 0.8, 1, 1);
    const puff = new THREE.Mesh(puffGeo, mistMat);
    const angle = (i / 4) * Math.PI + 0.4;
    puff.position.set(
      wfBot[0] + Math.cos(angle) * 1.5,
      WATER_Y + 2.2 + i * 0.72,
      wfBot[2] + Math.sin(angle) * 1.5
    );
    puff.rotation.y = angle;
    puff.renderOrder = 5;
    waterfallGroup.add(puff);
    mistPuffs.push(puff);
  }

  scene.add(waterfallGroup);

  // 3. Classical 3-Tier Marble Fountain Water System (seated at 2.74m on 2.76m Parterre Plaza!)
  const fountainWaterGroup = new THREE.Group();
  fountainWaterGroup.name = 'ArcadiaFountainWater';
  const fPos = LANDMARKS.fountain.pos;
  const FOUNTAIN_BASE_Y = 2.83;
  fountainWaterGroup.position.set(fPos[0], FOUNTAIN_BASE_Y, fPos[2]);

  const fountainStreamMat = new THREE.ShaderMaterial({
    vertexShader: WATERFALL_VERT,
    fragmentShader: FOUNTAIN_STREAM_FRAG,
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uTime: { value: 0 },
        uSpeed: { value: 3.2 },
        uSunDir: { value: shared.uSunDir.value.clone() },
        uSunColor: { value: shared.uSunColor.value.clone() },
        uHorizonColor: { value: shared.uHorizonColor.value.clone() },
        uZenithColor: { value: shared.uZenithColor.value.clone() },
        uNightFactor: { value: 0 }
      }
    ]),
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    fog: true
  });

  const fountainPoolMat = new THREE.ShaderMaterial({
    vertexShader: WATERFALL_VERT,
    fragmentShader: FOUNTAIN_POOL_FRAG,
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uTime: { value: 0 },
        uSunDir: { value: shared.uSunDir.value.clone() },
        uSunColor: { value: shared.uSunColor.value.clone() },
        uHorizonColor: { value: shared.uHorizonColor.value.clone() },
        uZenithColor: { value: shared.uZenithColor.value.clone() },
        uNightFactor: { value: 0 }
      }
    ]),
    transparent: true,
    depthWrite: false,
    fog: true
  });

  const makePoolDisc = (radius, yLocal) => {
    const g = new THREE.PlaneGeometry(radius * 2, radius * 2, 1, 1);
    g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, fountainPoolMat);
    m.position.y = yLocal;
    m.renderOrder = 3;
    return m;
  };
  // Exact bowl water levels matching fountain.glb (Main Basin z=0.645, Tier 1 z=1.455, Tier 2 z=2.315, Tier 3 z=3.025)
  fountainWaterGroup.add(makePoolDisc(2.22, 0.645));
  fountainWaterGroup.add(makePoolDisc(1.12, 1.455));
  fountainWaterGroup.add(makePoolDisc(0.75, 2.315));
  fountainWaterGroup.add(makePoolDisc(0.43, 3.025));

  // Top bronze nozzle plume (z = 3.68 -> 4.32) & 8 upper crown jets into Tier 3 bowl
  const plumeGeo = buildFountainVeilGeometry(0.036, 3.68, 0.22, 4.32, 28, 12);
  const plumeMesh = new THREE.Mesh(plumeGeo, fountainStreamMat);
  plumeMesh.renderOrder = 4;
  fountainWaterGroup.add(plumeMesh);

  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const arcGeo = buildParabolicArcGeometry(0.04, 3.69, 0.38, 3.03, 0.52, a, 0.018, 0.030);
    const arc = new THREE.Mesh(arcGeo, fountainStreamMat);
    arc.renderOrder = 4;
    fountainWaterGroup.add(arc);
  }

  // Tier 3 (r=0.50, y=3.04) -> Tier 2 (y=2.32) veil & jets
  const topVeil = new THREE.Mesh(
    buildFountainVeilGeometry(0.50, 3.04, 0.68, 2.32, 56, 18),
    fountainStreamMat
  );
  topVeil.renderOrder = 3;
  fountainWaterGroup.add(topVeil);

  // Tier 2 (r=0.86, y=2.34) -> Tier 1 (y=1.46) veil & 12 parabolic jets
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2 + 0.13;
    const arcGeo = buildParabolicArcGeometry(0.85, 2.34, 1.08, 1.46, 0.20, a, 0.018, 0.032);
    const arc = new THREE.Mesh(arcGeo, fountainStreamMat);
    arc.renderOrder = 4;
    fountainWaterGroup.add(arc);
  }
  const upperVeil = new THREE.Mesh(
    buildFountainVeilGeometry(0.86, 2.34, 1.06, 1.46, 56, 18),
    fountainStreamMat
  );
  upperVeil.renderOrder = 3;
  fountainWaterGroup.add(upperVeil);

  // Tier 1 (r=1.28, y=1.49) -> Main Basin (y=0.645, striking at r ~ 0.72 of 2.22m pool!) veil & 16 jets
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    const arcGeo = buildParabolicArcGeometry(1.27, 1.49, 1.70, 0.645, 0.22, a, 0.020, 0.034);
    const arc = new THREE.Mesh(arcGeo, fountainStreamMat);
    arc.renderOrder = 4;
    fountainWaterGroup.add(arc);
  }
  const lowerVeil = new THREE.Mesh(
    buildFountainVeilGeometry(1.28, 1.49, 1.60, 0.645, 56, 18),
    fountainStreamMat
  );
  lowerVeil.renderOrder = 3;
  fountainWaterGroup.add(lowerVeil);

  scene.add(fountainWaterGroup);

  // Render real-time 1536x960 4x MSAA planar mirror reflection across horizontal plane y = WATER_Y
  function renderReflection(renderer, sceneRef, camera) {
    if (!renderer || !sceneRef || !camera || !waterMesh.visible) return;

    camera.updateMatrixWorld();
    camPos.setFromMatrixPosition(camera.matrixWorld);

    // Safely skip reflection if camera ever dips at/below water level
    if (camPos.y <= WATER_Y + 0.05) {
      waterMat.uniforms.uHasReflection.value = 0.0;
      return;
    }

    camera.matrixWorld.extractBasis(camRight, camUp, camBack);

    // Reflect camera eye, target, and up vector across plane y = WATER_Y
    // Produces a 100% right-handed (det = +1) virtual camera so backface culling never flips!
    mirrorPos.set(camPos.x, 2.0 * WATER_Y - camPos.y, camPos.z);
    targetPos.copy(camPos).sub(camBack);
    mirrorTarget.set(targetPos.x, 2.0 * WATER_Y - targetPos.y, targetPos.z);
    mirrorUp.set(camUp.x, -camUp.y, camUp.z);

    // 1.06x FOV guard band eliminates screen-edge clamping stretch when wave normals perturb UVs
    mirrorCamera.fov = Math.min(125, (camera.fov || 46) * 1.06);
    mirrorCamera.aspect = camera.aspect || 1;
    mirrorCamera.near = camera.near || 0.4;
    mirrorCamera.far = Math.max(camera.far || 750, 1400);
    mirrorCamera.position.copy(mirrorPos);
    mirrorCamera.up.copy(mirrorUp);
    mirrorCamera.lookAt(mirrorTarget);
    mirrorCamera.updateProjectionMatrix();
    mirrorCamera.updateMatrixWorld(true);

    // Exact proj * viewMirror projection matrix consumed in LAKE_VERT
    mirrorMatrix.multiplyMatrices(
      mirrorCamera.projectionMatrix,
      mirrorCamera.matrixWorldInverse
    );
    waterMat.uniforms.uMirrorMatrix.value.copy(mirrorMatrix);

    const prevRenderTarget = renderer.getRenderTarget();
    const prevClippingPlanes = renderer.clippingPlanes;
    const prevToneMapping = renderer.toneMapping;
    const prevXrEnabled = renderer.xr.enabled;
    const prevShadowAutoUpdate = renderer.shadowMap.autoUpdate;
    const prevAutoClear = renderer.autoClear;

    waterMesh.visible = false;
    renderer.xr.enabled = false;
    if (hasRenderedReflectionOnce) {
      renderer.shadowMap.autoUpdate = false;
    }
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.clippingPlanes = clipPlanes;
    renderer.autoClear = true;

    try {
      renderer.setRenderTarget(reflectionRT);
      renderer.clear(true, true, false);
      renderer.render(sceneRef, mirrorCamera);
      waterMat.uniforms.uHasReflection.value = 1.0;
      hasRenderedReflectionOnce = true;
    } finally {
      waterMesh.visible = true;
      renderer.setRenderTarget(prevRenderTarget);
      renderer.clippingPlanes = prevClippingPlanes;
      renderer.toneMapping = prevToneMapping;
      renderer.xr.enabled = prevXrEnabled;
      renderer.shadowMap.autoUpdate = prevShadowAutoUpdate;
      renderer.autoClear = prevAutoClear;
    }
  }

  function update(skyState, elapsed = 0, windStrength = 0.45) {
    if (skyState) {
      if (skyState.sunDir) shared.uSunDir.value.copy(skyState.sunDir);
      if (skyState.moonDir) shared.uMoonDir.value.copy(skyState.moonDir);
      if (skyState.sunColor) shared.uSunColor.value.copy(skyState.sunColor);
      if (skyState.horizonColor) shared.uHorizonColor.value.copy(skyState.horizonColor);
      if (skyState.zenithColor) shared.uZenithColor.value.copy(skyState.zenithColor);
      if (typeof skyState.nightFactor === 'number') shared.uNightFactor.value = skyState.nightFactor;
      if (typeof skyState.sunsetFactor === 'number') shared.uSunsetFactor.value = skyState.sunsetFactor;
    }

    const night = shared.uNightFactor.value;
    const sunset = shared.uSunsetFactor.value;

    const syncSkyUniforms = (u) => {
      if (u.uSunDir) u.uSunDir.value.copy(shared.uSunDir.value);
      if (u.uMoonDir) u.uMoonDir.value.copy(shared.uMoonDir.value);
      if (u.uSunColor) u.uSunColor.value.copy(shared.uSunColor.value);
      if (u.uHorizonColor) u.uHorizonColor.value.copy(shared.uHorizonColor.value);
      if (u.uZenithColor) u.uZenithColor.value.copy(shared.uZenithColor.value);
      if (u.uNightFactor) u.uNightFactor.value = night;
      if (u.uSunsetFactor) u.uSunsetFactor.value = sunset;
    };

    waterMat.uniforms.uTime.value = elapsed;
    waterMat.uniforms.uWindStrength.value = windStrength;
    syncSkyUniforms(waterMat.uniforms);

    for (let i = 0; i < wfMaterials.length; i++) {
      wfMaterials[i].uniforms.uTime.value = elapsed;
      syncSkyUniforms(wfMaterials[i].uniforms);
    }
    plungeFoamMat.uniforms.uTime.value = elapsed;
    syncSkyUniforms(plungeFoamMat.uniforms);

    // Gently breathe waterfall spray mist puffs
    for (let i = 0; i < mistPuffs.length; i++) {
      const puff = mistPuffs[i];
      const breathe = 0.94 + 0.12 * Math.sin(elapsed * (0.65 + i * 0.16) + i * 1.9);
      puff.scale.set(breathe, breathe, 1.0);
      puff.position.y = WATER_Y + 2.15 + i * 0.68 + Math.sin(elapsed * 0.50 + i * 1.3) * 0.30;
    }

    fountainStreamMat.uniforms.uTime.value = elapsed;
    syncSkyUniforms(fountainStreamMat.uniforms);

    fountainPoolMat.uniforms.uTime.value = elapsed;
    syncSkyUniforms(fountainPoolMat.uniforms);
  }

  function dispose() {
    waterGeo.dispose();
    waterMat.dispose();
    reflectionRT.dispose();
    for (let i = 0; i < wfMaterials.length; i++) wfMaterials[i].dispose();
    plungeFoamGeo.dispose();
    plungeFoamMat.dispose();
    fountainStreamMat.dispose();
    fountainPoolMat.dispose();
  }

  return {
    waterMesh,
    waterfallGroup,
    fountainWaterGroup,
    reflectionRT,
    renderReflection,
    update,
    dispose
  };
}
