import * as THREE from 'three';
import { mergeVertices, toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  WORLD_SIZE,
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

// Deterministic Mulberry32 PRNG for reproducible texture & rock synthesis
function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smooth01(e0, e1, x) {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

// 3D deterministic rock displacement helper for sculpted cliff outcrops
function hash3(x, y, z) {
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 2147483647);
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function noise3D(x, y, z) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const n000 = hash3(ix, iy, iz);
  const n100 = hash3(ix + 1, iy, iz);
  const n010 = hash3(ix, iy + 1, iz);
  const n110 = hash3(ix + 1, iy + 1, iz);
  const n001 = hash3(ix, iy, iz + 1);
  const n101 = hash3(ix + 1, iy, iz + 1);
  const n011 = hash3(ix, iy + 1, iz + 1);
  const n111 = hash3(ix + 1, iy + 1, iz + 1);

  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;

  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;
  return nxy0 + (nxy1 - nxy0) * uz;
}

// ============================================================================
// High-Resolution 512x512 Seamless Procedural PBR DataTexture Synthesis
// ============================================================================

const TEX_SIZE = 512;
const TEX_MASK = TEX_SIZE - 1;

function createPeriodicSampler(seed = 918273) {
  const rng = makeRng(seed);
  const lut = new Float32Array(256 * 256);
  for (let i = 0; i < lut.length; i++) lut[i] = rng();

  // Sample 100% periodic value noise on [0, 1)^2 with power-of-two cell frequency `cells <= 256`
  return function pNoise(u, v, cellsX, cellsY, ox = 0, oy = 0) {
    const mx = cellsX - 1;
    const my = cellsY - 1;
    const px = u * cellsX;
    const py = v * cellsY;
    const ix = Math.floor(px);
    const iy = Math.floor(py);
    const fx = px - ix;
    const fy = py - iy;
    const ux = fx * fx * (3.0 - 2.0 * fx);
    const uy = fy * fy * (3.0 - 2.0 * fy);

    const x0 = ((ix & mx) + ox) & 255;
    const x1 = (((ix + 1) & mx) + ox) & 255;
    const y0 = (((iy & my) + oy) & 255) << 8;
    const y1 = ((((iy + 1) & my) + oy) & 255) << 8;

    const a = lut[y0 + x0];
    const b = lut[y0 + x1];
    const c = lut[y1 + x0];
    const d = lut[y1 + x1];
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
  };
}

function makeDataTex(data, size, isSRGB) {
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.generateMipmaps = true;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = 16;
  tex.needsUpdate = true;
  return tex;
}

// Bake wrapped 3x3 Sobel tangent-space normal (RGB) + micro Ambient Occlusion (A) from periodic heightfield
function bakeNormalAndAO(heightBuf, aoBuf, normalStrength) {
  const out = new Uint8Array(TEX_SIZE * TEX_SIZE * 4);
  for (let y = 0; y < TEX_SIZE; y++) {
    const ym = ((y - 1) & TEX_MASK) * TEX_SIZE;
    const y0 = y * TEX_SIZE;
    const yp = ((y + 1) & TEX_MASK) * TEX_SIZE;

    for (let x = 0; x < TEX_SIZE; x++) {
      const xm = (x - 1) & TEX_MASK;
      const xp = (x + 1) & TEX_MASK;

      const tl = heightBuf[ym + xm];
      const tc = heightBuf[ym + x];
      const tr = heightBuf[ym + xp];
      const ml = heightBuf[y0 + xm];
      const mr = heightBuf[y0 + xp];
      const bl = heightBuf[yp + xm];
      const bc = heightBuf[yp + x];
      const br = heightBuf[yp + xp];

      const dX = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
      const dY = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);

      let nx = -dX * normalStrength;
      let ny = -dY * normalStrength;
      let nz = 1.0;
      const inv = 1.0 / Math.hypot(nx, ny, nz);
      nx *= inv;
      ny *= inv;
      nz *= inv;

      const idx4 = (y0 + x) * 4;
      out[idx4] = Math.round((nx * 0.5 + 0.5) * 255);
      out[idx4 + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      out[idx4 + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      out[idx4 + 3] = Math.round(clamp01(aoBuf[y0 + x]) * 255);
    }
  }
  return makeDataTex(out, TEX_SIZE, false);
}

// 1. Pasture Grass & Wild Clover 512x512 PBR Texture Pair
function buildPastureGrassPBR(pNoise) {
  const N = TEX_SIZE;
  const albedoRough = new Uint8Array(N * N * 4);
  const heightBuf = new Float32Array(N * N);
  const aoBuf = new Float32Array(N * N);
  const invN = 1.0 / N;

  for (let y = 0; y < N; y++) {
    const v = y * invN;
    for (let x = 0; x < N; x++) {
      const u = x * invN;
      const idx = y * N + x;

      // 3 integer-torus-rotated anisotropic fibrous grass blade layers (100% seamless!)
      const u1 = 3.0 * u + v;
      const v1 = -u + 3.0 * v;
      const blade1 = pNoise(u1, v1, 128, 16, 11, 27);

      const u2 = 2.0 * u - 3.0 * v;
      const v2 = 3.0 * u + 2.0 * v;
      const blade2 = pNoise(u2, v2, 128, 16, 53, 89);

      const u3 = u + 4.0 * v;
      const v3 = -4.0 * u + v;
      const dryFescue = pNoise(u3, v3, 128, 32, 131, 41);

      const soilPatch = pNoise(u, v, 8, 8, 7, 19) * 0.6 + pNoise(u, v, 16, 16, 37, 61) * 0.4;
      const cloverZone = smooth01(0.56, 0.78, pNoise(u, v, 8, 8, 97, 149));
      const cloverLeaf = smooth01(0.46, 0.76, pNoise(u, v, 64, 64, 173, 211)) * cloverZone;
      const microGrain = pNoise(u, v, 256, 256, 19, 223);

      // Composite micro-blade heightfield
      const b1 = smooth01(0.30, 0.86, blade1);
      const b2 = smooth01(0.34, 0.88, blade2);
      const bDry = smooth01(0.46, 0.90, dryFescue);
      const canopy = Math.max(b1 * 0.88, b2 * 0.94, bDry * 0.82, cloverLeaf * 0.96);

      heightBuf[idx] = canopy * 0.78 + soilPatch * 0.14 + microGrain * 0.08;
      aoBuf[idx] = 0.54 + 0.46 * smooth01(0.08, 0.78, canopy);

      // Rich Tuscan pasture palette: humus soil -> olive-emerald blades -> sun-cured golden fescue -> wild clover
      let r = lerp(42, 68, soilPatch);
      let g = lerp(52, 86, soilPatch);
      let b = lerp(26, 38, soilPatch);

      // Healthy olive-emerald grass blades
      const lushMix = clamp01(Math.max(b1, b2) * 1.12);
      const bladeTone = 0.82 + 0.34 * (b2 - b1 * 0.35);
      r = lerp(r, 74 * bladeTone, lushMix);
      g = lerp(g, 106 * bladeTone, lushMix);
      b = lerp(b, 43 * bladeTone, lushMix);

      // Interwoven sun-cured warm golden fescue blades (~26%)
      const fescueMask = smooth01(0.54, 0.86, dryFescue) * (0.45 + 0.55 * (1.0 - cloverZone));
      r = lerp(r, 146, fescueMask * 0.76);
      g = lerp(g, 134, fescueMask * 0.76);
      b = lerp(b, 64, fescueMask * 0.76);

      // Deep emerald wild clover trefoil patches + rare tiny ivory clover blossoms
      if (cloverLeaf > 0.02) {
        r = lerp(r, 52, cloverLeaf * 0.78);
        g = lerp(g, 92, cloverLeaf * 0.78);
        b = lerp(b, 37, cloverLeaf * 0.78);
        const blossom = smooth01(0.89, 0.96, microGrain) * smooth01(0.68, 0.85, cloverZone);
        if (blossom > 0.01) {
          r = lerp(r, 226, blossom * 0.75);
          g = lerp(g, 221, blossom * 0.75);
          b = lerp(b, 196, blossom * 0.75);
        }
      }

      const grit = 0.93 + 0.14 * microGrain;
      const roughness = lerp(0.93, 0.74, lushMix) + fescueMask * 0.07 - cloverLeaf * 0.05;

      const i4 = idx * 4;
      albedoRough[i4] = Math.round(clamp01((r * grit) / 255) * 255);
      albedoRough[i4 + 1] = Math.round(clamp01((g * grit) / 255) * 255);
      albedoRough[i4 + 2] = Math.round(clamp01((b * grit) / 255) * 255);
      albedoRough[i4 + 3] = Math.round(clamp01(roughness) * 255);
    }
  }

  return {
    albedoRough: makeDataTex(albedoRough, N, true),
    normalAO: bakeNormalAndAO(heightBuf, aoBuf, 0.95)
  };
}

// 2. Triplanar Fractured Sedimentary Limestone Cliff 512x512 PBR Texture Pair
function buildLimestoneCliffPBR(pNoise) {
  const N = TEX_SIZE;
  const albedoRough = new Uint8Array(N * N * 4);
  const heightBuf = new Float32Array(N * N);
  const aoBuf = new Float32Array(N * N);
  const invN = 1.0 / N;

  for (let y = 0; y < N; y++) {
    const v = y * invN;
    for (let x = 0; x < N; x++) {
      const u = x * invN;
      const idx = y * N + x;

      // Warp horizontal strata slightly for natural geological folding
      const warpL = pNoise(u, v, 8, 8, 17, 43) - 0.5;
      const warpM = pNoise(u, v, 16, 16, 73, 109) - 0.5;
      const vStrata = v + warpL * 0.085 + warpM * 0.032;

      // 10 major sharp Dolomite / limestone sedimentary shelves + 26 crisp bedding laminae
      const shelfPos = ((vStrata * 10.0) % 1.0 + 1.0) % 1.0;
      const shelfLedge = smooth01(0.035, 0.18, shelfPos) * (1.0 - 0.32 * smooth01(0.74, 0.98, shelfPos));
      const beddingSeam = Math.pow(1.0 - Math.abs(shelfPos * 2.0 - 1.0), 7.0);
      const fineLamina = 0.5 + 0.5 * Math.sin((vStrata * 26.0 + warpM * 0.6) * Math.PI * 2.0);

      // Sharp vertical & steep diagonal tectonic rock fractures (integer torus rotations)
      const c1Raw = pNoise(2.0 * u + v, -u + 2.0 * v, 16, 8, 141, 59);
      const crackMajor = Math.pow(clamp01(1.0 - Math.abs(c1Raw * 2.0 - 1.0) * 2.4), 2.4);

      const c2Raw = pNoise(3.0 * u - v, u + 3.0 * v, 32, 16, 29, 193);
      const crackMinor = Math.pow(clamp01(1.0 - Math.abs(c2Raw * 2.0 - 1.0) * 2.8), 2.2);

      // Stepped cleavage blocks + fine pitted travertine/dolomite rock grain
      const blockStep = smooth01(0.32, 0.68, pNoise(u, v, 16, 8, 83, 167));
      const rockPits = pNoise(u, v, 64, 64, 199, 31) * 0.55 + pNoise(u, v, 128, 128, 47, 151) * 0.45;
      const microGrit = pNoise(u, v, 256, 256, 113, 241);

      const fissure = clamp01(crackMajor * 0.45 + crackMinor * 0.28 + (1.0 - smooth01(0.0, 0.12, shelfPos)) * 0.55);
      const hVal =
        shelfLedge * 0.52 +
        blockStep * 0.26 +
        fineLamina * 0.10 +
        rockPits * 0.18 +
        microGrit * 0.06 -
        fissure * 0.36;

      heightBuf[idx] = hVal;
      const creviceAO = clamp01(1.0 - fissure * 0.42 - (1.0 - shelfLedge) * 0.15);
      aoBuf[idx] = 0.52 + 0.48 * creviceAO;

      // Italian Dolomite & Tuscan limestone palette: warm ochre-travertine, cool ash grey, sienna seams, dark damp crevices
      const bedTint = pNoise(0.25 * u, vStrata, 4, 16, 67, 137);
      let r = lerp(124, 164, bedTint);
      let g = lerp(118, 148, bedTint);
      let b = lerp(110, 122, bedTint);

      // Iron-ochre mineral staining along sedimentary bands
      const ochreBand = smooth01(0.55, 0.88, fineLamina * 0.6 + bedTint * 0.4) * (1.0 - beddingSeam * 0.4);
      r = lerp(r, 152, ochreBand * 0.42);
      g = lerp(g, 124, ochreBand * 0.42);
      b = lerp(b, 92, ochreBand * 0.42);

      // Pale calcite mineral veins & weathered face highlights
      const mineral = smooth01(0.68, 0.92, rockPits);
      r = lerp(r, 182, mineral * 0.28);
      g = lerp(g, 173, mineral * 0.28);
      b = lerp(b, 156, mineral * 0.28);

      // Soft weathered limestone crevices (no harsh black spiderweb lines!)
      r = lerp(r, 88, fissure * 0.42);
      g = lerp(g, 83, fissure * 0.42);
      b = lerp(b, 75, fissure * 0.42);

      const grain = 0.90 + 0.20 * microGrit;
      const roughness = clamp01(0.83 - mineral * 0.10 + fissure * 0.12 + (microGrit - 0.5) * 0.08);

      const i4 = idx * 4;
      albedoRough[i4] = Math.round(clamp01((r * grain) / 255) * 255);
      albedoRough[i4 + 1] = Math.round(clamp01((g * grain) / 255) * 255);
      albedoRough[i4 + 2] = Math.round(clamp01((b * grain) / 255) * 255);
      albedoRough[i4 + 3] = Math.round(roughness * 255);
    }
  }

  return {
    albedoRough: makeDataTex(albedoRough, N, true),
    normalAO: bakeNormalAndAO(heightBuf, aoBuf, 1.74)
  };
}

// 3. Authentic Tuscan Strada Bianca Sun-Baked Golden Travertine Gravel & Dressed Flagstone Road (512x512)
function buildCountryRoadPBR(pNoise) {
  const N = TEX_SIZE;
  const rng = makeRng(55109);
  const albedoRough = new Uint8Array(N * N * 4);
  const heightBuf = new Float32Array(N * N);
  const aoBuf = new Float32Array(N * N);
  const stoneHue = new Float32Array(N * N);
  const stoneType = new Uint8Array(N * N); // 0 = terra-gialla ochre binder, 1 = travertine gravel, 2 = dressed flagstone/cobble clast
  const invN = 1.0 / N;

  // Base compacted warm Tuscan terra-gialla sandy-limestone roadbed
  for (let y = 0; y < N; y++) {
    const v = y * invN;
    for (let x = 0; x < N; x++) {
      const u = x * invN;
      const idx = y * N + x;
      const baseUndul = pNoise(u, v, 16, 16, 23, 71) * 0.52 + pNoise(u, v, 64, 64, 91, 13) * 0.32;
      const sandGrit = pNoise(u, v, 256, 256, 157, 43);
      heightBuf[idx] = baseUndul * 0.22 + sandGrit * 0.08;
      aoBuf[idx] = 0.76;
      stoneHue[idx] = baseUndul;
    }
  }

  // A. Embedded weathered flat-dressed 16-28cm Tuscan travertine flagstones & rounded cobble clasts
  // Physical tile ~ 1.45m -> 16-28cm stone = radius 16..35px
  for (let i = 0; i < 58; i++) {
    const cx = rng() * N;
    const cy = rng() * N;
    const isCobbleClast = i >= 40;
    const rx = isCobbleClast ? 11 + rng() * 12 : 16 + rng() * 19;
    const ry = isCobbleClast ? 9 + rng() * 10 : 13 + rng() * 16;
    const ang = rng() * Math.PI;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const hue = rng();
    const topH = isCobbleClast ? 0.31 + rng() * 0.09 : 0.29 + rng() * 0.09;
    const power = isCobbleClast ? 2.2 : 3.2;
    const bound = Math.ceil(Math.max(rx, ry)) + 2;

    for (let dy = -bound; dy <= bound; dy++) {
      const py = (Math.round(cy) + dy) & TEX_MASK;
      for (let dx = -bound; dx <= bound; dx++) {
        const px = (Math.round(cx) + dx) & TEX_MASK;
        const idx = py * N + px;
        const lx = (dx * ca + dy * sa) / rx;
        const ly = (-dx * sa + dy * ca) / ry;
        const chip = (pNoise(px * invN, py * invN, 64, 64, 17, 99) - 0.5) * 0.24;
        const dist = Math.pow(Math.abs(lx), power) + Math.pow(Math.abs(ly), power) + chip;
        if (dist < 1.0) {
          const edgeBevel = smooth01(0.0, 0.36, 1.0 - dist);
          const wear = (pNoise(px * invN, py * invN, 128, 128, 63, 181) - 0.5) * 0.045;
          const hS = topH * (0.34 + 0.66 * edgeBevel) + wear;
          if (hS > heightBuf[idx]) {
            heightBuf[idx] = hS;
            stoneHue[idx] = hue;
            stoneType[idx] = 2;
            aoBuf[idx] = 0.46 + 0.54 * edgeBevel;
          }
        }
      }
    }
  }

  // B. 4,800 crisp 1.5-6.0cm crushed golden travertine & cream limestone gravel chips (radius 2.1..8.8px)
  for (let i = 0; i < 4800; i++) {
    const cx = rng() * N;
    const cy = rng() * N;
    const sizeRoll = Math.pow(rng(), 1.75);
    const rx = 2.1 + sizeRoll * 6.7;
    const ry = rx * (0.68 + rng() * 0.52);
    const ang = rng() * Math.PI;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const hue = rng();
    const peak = 0.19 + sizeRoll * 0.25;
    const bound = Math.ceil(Math.max(rx, ry)) + 1;

    for (let dy = -bound; dy <= bound; dy++) {
      const py = (Math.round(cy) + dy) & TEX_MASK;
      for (let dx = -bound; dx <= bound; dx++) {
        const px = (Math.round(cx) + dx) & TEX_MASK;
        const idx = py * N + px;
        if (stoneType[idx] === 2 && heightBuf[idx] > 0.30 && sizeRoll > 0.34) continue;

        const lx = (dx * ca + dy * sa) / rx;
        const ly = (-dx * sa + dy * ca) / ry;
        const r2 = lx * lx + ly * ly;
        if (r2 < 1.0) {
          const dome = Math.pow(1.0 - r2, 0.60);
          const hG = 0.11 + peak * dome;
          if (hG > heightBuf[idx]) {
            heightBuf[idx] = hG;
            stoneHue[idx] = hue;
            stoneType[idx] = 1;
            aoBuf[idx] = 0.45 + 0.55 * smooth01(0.0, 0.55, dome);
          }
        }
      }
    }
  }

  for (let y = 0; y < N; y++) {
    const v = y * invN;
    for (let x = 0; x < N; x++) {
      const u = x * invN;
      const idx = y * N + x;
      const micro = pNoise(u, v, 256, 256, 211, 77);
      const t = stoneType[idx];
      const hue = stoneHue[idx];

      let r, g, b, rough;
      if (t === 2) {
        // Sun-baked honey-cream & golden-ochre Tuscan travertine flagstones / cobble clasts
        if (hue < 0.74) {
          const k = hue / 0.74;
          r = lerp(186, 224, k);
          g = lerp(160, 195, k);
          b = lerp(116, 148, k);
        } else {
          const k = (hue - 0.74) / 0.26;
          r = lerp(172, 202, k);
          g = lerp(138, 164, k);
          b = lerp(96, 118, k);
        }
        rough = 0.68 + (micro - 0.5) * 0.08;
      } else if (t === 1) {
        // Crushed sun-baked Tuscan travertine & golden-ochre limestone gravel (zero cold cement grey!)
        if (hue < 0.68) {
          const k = hue / 0.68;
          r = lerp(174, 220, k);
          g = lerp(148, 190, k);
          b = lerp(106, 142, k);
        } else {
          const k = (hue - 0.68) / 0.32;
          r = lerp(154, 186, k);
          g = lerp(126, 154, k);
          b = lerp(88, 112, k);
        }
        rough = 0.80 + (micro - 0.5) * 0.08;
      } else {
        // Compacted warm Tuscan terra-gialla golden-ochre limestone dust binder
        r = lerp(156, 182, hue);
        g = lerp(128, 151, hue);
        b = lerp(88, 108, hue);
        rough = 0.88;
      }

      const shade = (0.80 + 0.26 * aoBuf[idx]) * (0.93 + 0.14 * micro);
      const i4 = idx * 4;
      albedoRough[i4] = Math.round(clamp01((r * shade) / 255) * 255);
      albedoRough[i4 + 1] = Math.round(clamp01((g * shade) / 255) * 255);
      albedoRough[i4 + 2] = Math.round(clamp01((b * shade) / 255) * 255);
      albedoRough[i4 + 3] = Math.round(clamp01(rough) * 255);
    }
  }

  return {
    albedoRough: makeDataTex(albedoRough, N, true),
    normalAO: bakeNormalAndAO(heightBuf, aoBuf, 1.58)
  };
}

// 4. Wet River Gravel & Fine Rippled Sand Shoreline (512x512, tiny 3-8cm smooth river pebbles, ZERO giant polygons!)
function buildShorelinePBR(pNoise) {
  const N = TEX_SIZE;
  const rng = makeRng(77341);
  const albedoRough = new Uint8Array(N * N * 4);
  const heightBuf = new Float32Array(N * N);
  const aoBuf = new Float32Array(N * N);
  const pebHue = new Float32Array(N * N);
  const isPebble = new Uint8Array(N * N);
  const invN = 1.0 / N;

  // Base rippled fine alluvial river sand
  for (let y = 0; y < N; y++) {
    const v = y * invN;
    for (let x = 0; x < N; x++) {
      const u = x * invN;
      const idx = y * N + x;
      const w = pNoise(u, v, 8, 8, 31, 97) - 0.5;
      const ripple = 0.5 + 0.5 * Math.sin((u * 5.0 + v * 2.0 + w * 0.42) * Math.PI * 2.0);
      const sandFine = pNoise(u, v, 256, 256, 101, 179);
      heightBuf[idx] = 0.14 + ripple * 0.065 + sandFine * 0.045;
      aoBuf[idx] = 0.84 + ripple * 0.12;
      pebHue[idx] = pNoise(u, v, 32, 32, 53, 19);
    }
  }

  // Splat 3,200 water-polished 2.5-7.5cm rounded river pebbles nestled in the sand (tile ~ 0.90m -> 3-7cm = radius 8..19px)
  for (let i = 0; i < 3200; i++) {
    const cx = rng() * N;
    const cy = rng() * N;
    // Cluster pebbles naturally into alluvial gravel bars leaving pockets of pure rippled sand
    const barDensity = pNoise((cx * invN) % 1, (cy * invN) % 1, 4, 4, 149, 67);
    if (rng() > 0.28 + barDensity * 0.82) continue;

    const sizeRoll = Math.pow(rng(), 1.55);
    const rx = 4.2 + sizeRoll * 13.5;
    const ry = rx * (0.65 + rng() * 0.48);
    const ang = rng() * Math.PI;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const hue = rng();
    const embed = 0.06 + rng() * 0.09;
    const thick = 0.14 + sizeRoll * 0.22;
    const bound = Math.ceil(Math.max(rx, ry)) + 1;

    for (let dy = -bound; dy <= bound; dy++) {
      const py = (Math.round(cy) + dy) & TEX_MASK;
      for (let dx = -bound; dx <= bound; dx++) {
        const px = (Math.round(cx) + dx) & TEX_MASK;
        const lx = (dx * ca + dy * sa) / rx;
        const ly = (-dx * sa + dy * ca) / ry;
        const r2 = lx * lx + ly * ly;
        if (r2 < 1.0) {
          // Smooth water-worn ellipsoidal river pebble dome
          const dome = Math.sqrt(1.0 - r2);
          const hP = embed + thick * dome;
          const idx = py * N + px;
          if (hP > heightBuf[idx]) {
            const collar = clamp01((hP - heightBuf[idx]) * 10.0);
            heightBuf[idx] = hP;
            pebHue[idx] = hue;
            isPebble[idx] = 1;
            aoBuf[idx] = lerp(0.42, 0.98, smooth01(0.0, 0.7, dome)) * (0.65 + 0.35 * collar);
          }
        }
      }
    }
  }

  for (let y = 0; y < N; y++) {
    const v = y * invN;
    for (let x = 0; x < N; x++) {
      const u = x * invN;
      const idx = y * N + x;
      const speckle = pNoise(u, v, 128, 128, 191, 29) * 0.5 + pNoise(u, v, 256, 256, 71, 233) * 0.5;
      const hue = pebHue[idx];

      let r, g, b, rough;
      if (isPebble[idx]) {
        // Natural Italian river pebbles: blue-grey slate, warm ochre chert, pale quartz, mossy olive stone
        if (hue < 0.34) {
          const k = hue / 0.34;
          r = lerp(108, 138, k);
          g = lerp(106, 134, k);
          b = lerp(100, 126, k);
        } else if (hue < 0.68) {
          const k = (hue - 0.34) / 0.34;
          r = lerp(142, 178, k);
          g = lerp(126, 160, k);
          b = lerp(102, 132, k);
        } else if (hue < 0.86) {
          const k = (hue - 0.68) / 0.18;
          r = lerp(176, 204, k);
          g = lerp(168, 196, k);
          b = lerp(150, 176, k);
        } else {
          const k = (hue - 0.86) / 0.14;
          r = lerp(96, 118, k);
          g = lerp(104, 124, k);
          b = lerp(80, 96, k);
        }
        rough = 0.58 + (speckle - 0.5) * 0.12;
      } else {
        // Fine warm river sand & mica grains
        r = lerp(154, 176, hue);
        g = lerp(138, 158, hue);
        b = lerp(112, 130, hue);
        rough = 0.78 + (speckle - 0.5) * 0.08;
      }

      const shade = (0.80 + 0.25 * aoBuf[idx]) * (0.91 + 0.18 * speckle);
      const i4 = idx * 4;
      albedoRough[i4] = Math.round(clamp01((r * shade) / 255) * 255);
      albedoRough[i4 + 1] = Math.round(clamp01((g * shade) / 255) * 255);
      albedoRough[i4 + 2] = Math.round(clamp01((b * shade) / 255) * 255);
      albedoRough[i4 + 3] = Math.round(clamp01(rough) * 255);
    }
  }

  return {
    albedoRough: makeDataTex(albedoRough, N, true),
    normalAO: bakeNormalAndAO(heightBuf, aoBuf, 1.45)
  };
}

// 5. 700m Analytical Ray-Marched Solar Horizon Shadow Map (256x256 RGBA8 DataTexture across [-700, 700]^2)
// Exact horizontal solar azimuths matching skyAndLighting.js computeCelestialDirs for hours [6.8, 10.0, 14.5, 17.65]
function getSolarAzimuthForHour(hour) {
  const t = ((hour - 12.0) / 24.0) * Math.PI * 2.0;
  const lat = (40.0 * Math.PI) / 180.0;
  const decl = (22.0 * Math.PI) / 180.0;
  const xRaw = -Math.cos(decl) * Math.sin(t);
  const zRaw = Math.sin(lat) * Math.cos(decl) * Math.cos(t) - Math.cos(lat) * Math.sin(decl);
  const ca = Math.cos(0.60);
  const sa = Math.sin(0.60);
  const x = xRaw * ca - zRaw * sa;
  const z = xRaw * sa + zRaw * ca;
  const len = Math.hypot(x, z) || 1.0;
  let az = Math.atan2(z, x);
  if (az < 0.0) az += Math.PI * 2.0;
  return { dx: x / len, dz: z / len, az };
}

function buildHorizonShadowMap() {
  // Pre-sample heightfield once on a fast 320x320 grid covering [-704, 704]^2 (~4.4m spacing, <35ms)
  const H_RES = 320;
  const H_HALF = 704.0;
  const H_SPAN = H_HALF * 2.0;
  const hScale = (H_RES - 1) / H_SPAN;
  const hCache = new Float32Array(H_RES * H_RES);
  for (let iz = 0; iz < H_RES; iz++) {
    const wz = -H_HALF + (iz / (H_RES - 1)) * H_SPAN;
    const row = iz * H_RES;
    for (let ix = 0; ix < H_RES; ix++) {
      const wx = -H_HALF + (ix / (H_RES - 1)) * H_SPAN;
      hCache[row + ix] = getHeight(wx, wz);
    }
  }

  const sampleFastH = (wx, wz) => {
    const gx = (wx + H_HALF) * hScale;
    const gz = (wz + H_HALF) * hScale;
    const x0 = Math.max(0, Math.min(H_RES - 2, gx | 0));
    const z0 = Math.max(0, Math.min(H_RES - 2, gz | 0));
    const fx = gx - x0;
    const fz = gz - z0;
    const r0 = z0 * H_RES + x0;
    const r1 = r0 + H_RES;
    const a = hCache[r0];
    const b = hCache[r0 + 1];
    const c = hCache[r1];
    const d = hCache[r1 + 1];
    return a + (b - a) * fx + (c - a) * fz + (a - b - c + d) * fx * fz;
  };

  const solarDirs = [
    getSolarAzimuthForHour(6.8),
    getSolarAzimuthForHour(10.0),
    getSolarAzimuthForHour(14.5),
    getSolarAzimuthForHour(17.65)
  ];
  const marchDists = [10, 18, 28, 42, 60, 84, 114, 150, 192, 240, 295, 355, 420, 490];
  const N = 256;
  const halfWorld = WORLD_SIZE * 0.5; // 700m
  const data = new Uint8Array(N * N * 4);

  for (let iz = 0; iz < N; iz++) {
    const wz = -halfWorld + ((iz + 0.5) / N) * WORLD_SIZE;
    for (let ix = 0; ix < N; ix++) {
      const wx = -halfWorld + ((ix + 0.5) / N) * WORLD_SIZE;
      const idx4 = (iz * N + ix) * 4;

      // Inside +-122m farShadowBlend is strictly 0.0 (handled by 4096^2 sunLight shadow map)
      if (Math.abs(wx) < 122.0 && Math.abs(wz) < 122.0) continue;

      const h0 = sampleFastH(wx, wz);
      for (let c = 0; c < 4; c++) {
        const dx = solarDirs[c].dx;
        const dz = solarDirs[c].dz;
        let maxSin = 0.0;
        for (let s = 0; s < marchDists.length; s++) {
          const d = marchDists[s];
          const sx = wx + dx * d;
          const sz = wz + dz * d;
          if (sx < -703.0 || sx > 703.0 || sz < -703.0 || sz > 703.0) break;
          const dh = sampleFastH(sx, sz) - h0;
          if (dh > 0.0) {
            const sinA = dh / Math.hypot(d, dh);
            if (sinA > maxSin) maxSin = sinA;
          }
        }
        data[idx4 + c] = Math.round(clamp01(maxSin) * 255);
      }
    }
  }

  const tex = new THREE.DataTexture(data, N, N, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;

  return {
    texture: tex,
    azimuths: new THREE.Vector4(solarDirs[0].az, solarDirs[1].az, solarDirs[2].az, solarDirs[3].az)
  };
}

function buildRoadFieldMap() {
  const N = 512;
  const HALF = 88.0;
  const SPAN = HALF * 2.0; // [-88, 88]^2 covers 100% of MAIN_ROAD & ABBEY_PATH at 0.34m texels
  const out = new Uint8Array(N * N * 4);
  const paths = [MAIN_ROAD, ABBEY_PATH];

  for (let iz = 0; iz < N; iz++) {
    const pz = -HALF + ((iz + 0.5) / N) * SPAN;
    for (let ix = 0; ix < N; ix++) {
      const px = -HALF + ((ix + 0.5) / N) * SPAN;

      let bestD2 = 1e9;
      let bestDX = 0.0;
      let bestDZ = 0.0;
      for (let p = 0; p < paths.length; p++) {
        const pts = paths[p];
        for (let i = 0; i < pts.length - 1; i++) {
          const ax = pts[i][0], az = pts[i][1];
          const bx = pts[i + 1][0], bz = pts[i + 1][1];
          const sdx = bx - ax, sdz = bz - az;
          const len2 = sdx * sdx + sdz * sdz;
          const t = len2 > 1e-6 ? Math.max(0.0, Math.min(1.0, ((px - ax) * sdx + (pz - az) * sdz) / len2)) : 0.0;
          const dx = px - (ax + t * sdx);
          const dz = pz - (az + t * sdz);
          const d2 = dx * dx + dz * dz;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestDX = dx;
            bestDZ = dz;
          }
        }
      }

      const dRoad = Math.sqrt(bestD2);
      // Smoothly attenuate outward normal across centerline (dRoad < 0.28m) so bilinear filter never jumps!
      const denom = Math.max(dRoad, 0.28);
      const outX = bestDX / denom;
      const outZ = bestDZ / denom;
      const rNorm = clamp01(dRoad / 5.2); // rOff = rNorm * (5.2 / 2.6) = rNorm * 2.0
      const roadM = clamp01(getRoadMask(px, pz));

      const i4 = (iz * N + ix) * 4;
      out[i4] = Math.round(rNorm * 255);
      out[i4 + 1] = Math.round(clamp01(outX * 0.5 + 0.5) * 255);
      out[i4 + 2] = Math.round(clamp01(outZ * 0.5 + 0.5) * 255);
      out[i4 + 3] = Math.round(roadM * 255);
    }
  }

  const tex = new THREE.DataTexture(out, N, N, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

function generateTerrainPBRTextures() {
  const pNoise = createPeriodicSampler(20261225);
  const horizon = buildHorizonShadowMap();
  const roadFieldMap = buildRoadFieldMap();
  return {
    grass: buildPastureGrassPBR(pNoise),
    cliff: buildLimestoneCliffPBR(pNoise),
    road: buildCountryRoadPBR(pNoise),
    shore: buildShorelinePBR(pNoise),
    horizonMap: horizon.texture,
    horizonAzimuths: horizon.azimuths,
    roadFieldMap
  };
}

// ============================================================================
// Shared GLSL Triplanar & PBR Splatting Helpers
// ============================================================================

const TERRAIN_GLSL_HELPERS = /* glsl */ `
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uFogColor;
uniform float uMistLevel;
uniform float uNightFactor;
uniform float uSunsetFactor;

uniform sampler2D uGrassAlbedoRough;
uniform sampler2D uGrassNormalAO;
uniform sampler2D uCliffAlbedoRough;
uniform sampler2D uCliffNormalAO;
uniform sampler2D uRoadAlbedoRough;
uniform sampler2D uRoadNormalAO;
uniform sampler2D uShoreAlbedoRough;
uniform sampler2D uShoreNormalAO;
uniform sampler2D uHorizonMap;
uniform vec4 uHorizonAzimuths;
uniform sampler2D uRoadFieldMap;

varying vec3 vWorldPos;
varying vec3 vWorldNormal;
varying vec4 vMasks;
varying vec2 vTerrainExtra;

// 700m Analytical Ray-Marched Solar Horizon Mountain Shadows across Distant Foothills & Dolomites
float computeMacroHorizonSunVis(vec3 wp, vec3 sunDirW, float nightFac) {
  float boxR = max(max(abs(wp.x), abs(wp.z)), length(wp.xz) * 0.86);
  float farShadowBlend = smoothstep(148.0, 194.0, boxR);
  if (farShadowBlend <= 0.001 || nightFac >= 0.96) return 1.0;

  vec2 hUV = clamp((wp.xz + 700.0) / 1400.0, 0.00195, 0.99805);
  vec4 hSin4 = texture2D(uHorizonMap, hUV);

  float sunAz = atan(sunDirW.z, sunDirW.x);
  if (sunAz < 0.0) sunAz += 6.2831853;

  float horizonSin;
  if (sunAz <= uHorizonAzimuths.y) {
    float tAz = clamp((sunAz - uHorizonAzimuths.x) / max(uHorizonAzimuths.y - uHorizonAzimuths.x, 1e-4), 0.0, 1.0);
    horizonSin = mix(hSin4.r, hSin4.g, tAz);
  } else if (sunAz <= uHorizonAzimuths.z) {
    float tAz = clamp((sunAz - uHorizonAzimuths.y) / max(uHorizonAzimuths.z - uHorizonAzimuths.y, 1e-4), 0.0, 1.0);
    horizonSin = mix(hSin4.g, hSin4.b, tAz);
  } else {
    float tAz = clamp((sunAz - uHorizonAzimuths.z) / max(uHorizonAzimuths.w - uHorizonAzimuths.z, 1e-4), 0.0, 1.0);
    horizonSin = mix(hSin4.b, hSin4.a, tAz);
  }

  float macroSunVis = smoothstep(horizonSin - 0.035, horizonSin + 0.045, sunDirW.y);
  macroSunVis = mix(macroSunVis, 1.0, smoothstep(0.62, 0.94, nightFac));
  return mix(1.0, macroSunVis, farShadowBlend);
}

vec3 tSrgb(vec3 c) {
  return pow(max(c, vec3(0.0)), vec3(2.2));
}

float tHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float tNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = tHash(i);
  float b = tHash(i + vec2(1.0, 0.0));
  float c = tHash(i + vec2(0.0, 1.0));
  float d = tHash(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

const mat2 T_ROT = mat2(0.80, -0.60, 0.60, 0.80);
const mat2 T_ROT_INV = mat2(0.80, 0.60, -0.60, 0.80);

float tFbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * tNoise(p);
    p = T_ROT * p * 2.04 + vec2(7.3, -4.1);
    a *= 0.49;
  }
  return v;
}

// Convert planar XZ tangent-space normal perturbation (nx along +X, ny along +Z) onto world normal wn
vec3 applyPlanarWorldNormal(vec3 wn, vec2 dXZ, float strength) {
  vec3 T = normalize(vec3(1.0, 0.0, 0.0) - wn * wn.x);
  vec3 B = normalize(cross(T, wn));
  return normalize(wn + (T * dXZ.x + B * dXZ.y) * strength);
}

// 3-Axis Triplanar World Projection for Stratified Limestone & Alpine Granite Cliffs
void sampleTriplanarCliff(
  vec3 wp,
  vec3 wn,
  float scaleMajor,
  float scaleDetail,
  float bumpStrength,
  out vec3 outAlbedo,
  out float outRough,
  out float outAO,
  out vec3 outWorldN
) {
  vec3 w = pow(abs(wn), vec3(5.0));
  w /= max(w.x + w.y + w.z, 1e-5);

  vec2 uvX1 = wp.zy * scaleMajor;
  vec2 uvY1 = wp.xz * scaleMajor;
  vec2 uvZ1 = wp.xy * scaleMajor;

  vec2 uvX2 = wp.zy * scaleDetail;
  vec2 uvY2 = wp.xz * scaleDetail;
  vec2 uvZ2 = wp.xy * scaleDetail;

  vec4 ar1 = texture2D(uCliffAlbedoRough, uvX1) * w.x
           + texture2D(uCliffAlbedoRough, uvY1) * w.y
           + texture2D(uCliffAlbedoRough, uvZ1) * w.z;

  vec4 ar2 = texture2D(uCliffAlbedoRough, uvX2) * w.x
           + texture2D(uCliffAlbedoRough, uvY2) * w.y
           + texture2D(uCliffAlbedoRough, uvZ2) * w.z;

  vec4 naX1 = texture2D(uCliffNormalAO, uvX1);
  vec4 naY1 = texture2D(uCliffNormalAO, uvY1);
  vec4 naZ1 = texture2D(uCliffNormalAO, uvZ1);

  vec4 naX2 = texture2D(uCliffNormalAO, uvX2);
  vec4 naY2 = texture2D(uCliffNormalAO, uvY2);
  vec4 naZ2 = texture2D(uCliffNormalAO, uvZ2);

  // Dual-scale rock modulation eliminates repetition across tall cliffs & distant mountains
  outAlbedo = ar1.rgb * mix(vec3(0.76), vec3(1.26), ar2.rgb);
  outRough = clamp(mix(ar1.a, ar2.a, 0.45), 0.35, 0.98);
  float ao1 = naX1.a * w.x + naY1.a * w.y + naZ1.a * w.z;
  float ao2 = naX2.a * w.x + naY2.a * w.y + naZ2.a * w.z;
  outAO = clamp(ao1 * (0.68 + 0.38 * ao2), 0.22, 1.0);

  vec2 nX = (naX1.xy * 2.0 - 1.0) * 0.72 + (naX2.xy * 2.0 - 1.0) * 0.48;
  vec2 nY = (naY1.xy * 2.0 - 1.0) * 0.72 + (naY2.xy * 2.0 - 1.0) * 0.48;
  vec2 nZ = (naZ1.xy * 2.0 - 1.0) * 0.72 + (naZ2.xy * 2.0 - 1.0) * 0.48;

  // Whiteout world-space derivative normal swizzle (exact on all +/-X, +/-Y, +/-Z faces!)
  vec3 dWorld = vec3(0.0, nX.y, nX.x) * w.x
              + vec3(nY.x, 0.0, nY.y) * w.y
              + vec3(nZ.x, nZ.y, 0.0) * w.z;

  outWorldN = normalize(wn + dWorld * bumpStrength);
}
`;

// ============================================================================
// High-Detail Sculpted Stratified Limestone Cliff Outcrops (2,420 smooth-creased tris/rock)
// ============================================================================

function buildBoulderGeometry() {
  // Subdivision detail=10 -> 2,420 triangles welded & creased for real chiseled Italian limestone crags
  const rawGeo = new THREE.IcosahedronGeometry(1.0, 10);
  const welded = mergeVertices(rawGeo, 1e-4);
  rawGeo.dispose();

  const pos = welded.attributes.position;

  // 7 deterministic tectonic cleavage planes for authentic angular limestone block facets
  const fracturePlanes = [
    [0.78, 0.48, 0.40, 0.84],
    [-0.72, 0.54, -0.43, 0.82],
    [0.24, 0.88, -0.41, 0.76],
    [-0.31, 0.36, 0.88, 0.83],
    [0.52, -0.35, -0.78, 0.85],
    [-0.84, 0.22, 0.49, 0.84],
    [0.12, -0.92, 0.37, 0.74]
  ];

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    const n1 = noise3D(x * 1.45 + 3.1, y * 1.45 + 1.7, z * 1.45 - 2.3);
    const n2 = noise3D(x * 3.2 - 5.2, y * 3.2 + 4.4, z * 3.2 + 1.1);
    const n3 = noise3D(x * 6.8 + 1.9, y * 6.8 - 3.7, z * 6.8 + 5.4);

    // Sharp 3D ridged rock fissures
    const ridge1 = 1.0 - Math.abs(n2 * 2.0 - 1.0);
    const ridge2 = 1.0 - Math.abs(n3 * 2.0 - 1.0);

    // Stepped horizontal sedimentary limestone strata shelves
    const sCoord = y * 4.4 + n1 * 1.35;
    const sFloor = Math.floor(sCoord);
    const sFrac = sCoord - sFloor;
    const strataShelf = ((sFloor + smooth01(0.12, 0.68, sFrac)) / 4.4 - y) * 0.38;
    const strataLip = Math.sin(sCoord * Math.PI * 2.0) * 0.038;

    let rad = 0.82 + (n1 - 0.5) * 0.34 + strataShelf + strataLip + ridge1 * 0.11 + (ridge2 - 0.5) * 0.045;

    // Soft-beveled planar tectonic fracture cuts for angular chiseled crag silhouettes
    for (let p = 0; p < fracturePlanes.length; p++) {
      const fp = fracturePlanes[p];
      const proj = x * fp[0] + y * fp[1] + z * fp[2];
      if (proj > 0.15) {
        const limit = (fp[3] + (n2 - 0.5) * 0.10) / proj;
        if (limit < rad) {
          rad = lerp(limit, rad, 0.18);
        }
      }
    }

    x *= rad;
    y *= rad * 0.82; // wide grounded limestone base
    z *= rad;
    pos.setXYZ(i, x, y, z);
  }

  welded.computeVertexNormals();
  // Preserve sharp rock cleavage creases (~44 deg) while keeping strata beds smoothly shaded!
  const creased = toCreasedNormals(welded, 0.76);
  welded.dispose();
  return creased;
}

// Lightweight chiseled limestone cobble geometry (~320 creased triangles) for 1,800 scattered stones
function buildCobbleGeometry() {
  const rawGeo = new THREE.IcosahedronGeometry(1.0, 3);
  const welded = mergeVertices(rawGeo, 1e-4);
  rawGeo.dispose();

  const pos = welded.attributes.position;
  const cobblePlanes = [
    [0.76, 0.52, 0.39, 0.82],
    [-0.70, 0.56, -0.44, 0.81],
    [0.21, 0.90, -0.38, 0.75],
    [-0.35, 0.34, 0.87, 0.83],
    [0.48, -0.39, -0.78, 0.84],
    [-0.82, 0.25, 0.51, 0.83]
  ];

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    const n1 = noise3D(x * 1.6 + 7.2, y * 1.6 - 2.4, z * 1.6 + 4.1);
    const n2 = noise3D(x * 3.5 - 3.1, y * 3.5 + 5.7, z * 3.5 - 1.9);
    const ridge = 1.0 - Math.abs(n2 * 2.0 - 1.0);

    let rad = 0.84 + (n1 - 0.5) * 0.28 + ridge * 0.09;
    for (let p = 0; p < cobblePlanes.length; p++) {
      const fp = cobblePlanes[p];
      const proj = x * fp[0] + y * fp[1] + z * fp[2];
      if (proj > 0.16) {
        const limit = (fp[3] + (n2 - 0.5) * 0.08) / proj;
        if (limit < rad) {
          rad = lerp(limit, rad, 0.22);
        }
      }
    }

    x *= rad;
    y *= rad * 0.72; // naturally settled flat-bedded cobble profile
    z *= rad;
    pos.setXYZ(i, x, y, z);
  }

  welded.computeVertexNormals();
  const creased = toCreasedNormals(welded, 0.74);
  welded.dispose();
  return creased;
}

function createCliffBoulders(scene, sharedUniforms) {
  const rng = makeRng(42071);
  const placements = [];

  // Exact Roman Aqueduct span & 7 battered lower pier centers so gorge crags never clip piers or block archways!
  const [aqSX, aqSZ] = LANDMARKS.aqueduct.start;
  const [aqEX, aqEZ] = LANDMARKS.aqueduct.end;
  const aqMX = (aqSX + aqEX) * 0.5;
  const aqMZ = (aqSZ + aqEZ) * 0.5;
  const aqSpan = Math.hypot(aqEX - aqSX, aqEZ - aqSZ);
  const aqYaw = Math.atan2(-(aqEZ - aqSZ), aqEX - aqSX);
  const aqScaleX = aqSpan / 54.0;
  const aqCos = Math.cos(aqYaw);
  const aqSin = Math.sin(aqYaw);
  const aqueductPiers = [];
  for (let i = 0; i <= 6; i++) {
    const lx = i === 0 ? -26.9 : i === 6 ? 26.9 : -27.0 + i * 9.0;
    aqueductPiers.push([aqMX + lx * aqScaleX * aqCos, aqMZ - lx * aqScaleX * aqSin]);
  }

  const hitsAqueduct = (x, z, maxR = 1.8) => {
    // Keep open semicircular lower archways & cutwater piers 100% unobstructed
    if (distToSegment(x, z, aqSX, aqSZ, aqEX, aqEZ) < 3.15 + maxR * 0.85) return true;
    for (let i = 0; i < aqueductPiers.length; i++) {
      if (Math.hypot(x - aqueductPiers[i][0], z - aqueductPiers[i][1]) < 4.1 + maxR * 0.85) return true;
    }
    return false;
  };

  // Waterfall chute local frame: keep 3.6m-wide central water chute lip & cascade 100% open!
  const wfTop = LANDMARKS.waterfall.top;
  const wfBottom = LANDMARKS.waterfall.bottom;
  const wfDX = wfBottom[0] - wfTop[0];
  const wfDZ = wfBottom[2] - wfTop[2];
  const wfChuteLen = Math.max(0.001, Math.hypot(wfDX, wfDZ));
  const wfFX = wfDX / wfChuteLen;
  const wfFZ = wfDZ / wfChuteLen;
  const wfRX = -wfFZ;
  const wfRZ = wfFX;

  const isInsideWaterfallChute = (x, yTop, z, horizRad) => {
    if (yTop <= WATER_Y + 0.35) return false;
    const relX = x - wfTop[0];
    const relZ = z - wfTop[2];
    const along = relX * wfFX + relZ * wfFZ;
    const lat = relX * wfRX + relZ * wfRZ;
    if (along > -1.05 - horizRad * 0.72 && along < wfChuteLen + 1.4) {
      if (Math.abs(lat) < 1.85 + horizRad * 0.88) return true;
    }
    return false;
  };

  const avoidLandmark = (x, z) => {
    if (getRoadMask(x, z) > 0.12) return true;
    if (distToPolyline(x, z, PERGOLA_PATH) < 4.5) return true;
    if (Math.hypot(x - LANDMARKS.fountain.pos[0], z - LANDMARKS.fountain.pos[2]) < 6.5) return true;
    if (Math.hypot(x - LANDMARKS.belvedere.pos[0], z - LANDMARKS.belvedere.pos[2]) < 8.5) return true;
    if (Math.hypot(x - LANDMARKS.pier.pos[0], z - LANDMARKS.pier.pos[2]) < 6.0) return true;
    if (Math.hypot(x - LANDMARKS.rowboat.pos[0], z - LANDMARKS.rowboat.pos[2]) < 5.0) return true;
    if (Math.hypot(x - LANDMARKS.bridge.pos[0], z - LANDMARKS.bridge.pos[2]) < 6.5) return true;
    return false;
  };

  const pushBoulderAtY = (x, y, z, sx, sy, sz, tiltAmt = 0.32, colorHex = null) => {
    placements.push({
      x,
      y,
      z,
      sx,
      sy,
      sz,
      rx: (rng() - 0.5) * tiltAmt,
      ry: rng() * Math.PI * 2,
      rz: (rng() - 0.5) * tiltAmt,
      tint: colorHex ?? (0.84 + rng() * 0.28)
    });
  };

  const pushBoulder = (x, z, sx, sy, sz, sinkFactor = 0.35, colorHex = null, tiltAmt = 0.38) => {
    const y = getHeight(x, z) - sy * sinkFactor;
    if (isInsideWaterfallChute(x, y + sy * 0.85, z, Math.max(sx, sz))) return false;
    pushBoulderAtY(x, y, z, sx, sy, sz, tiltAmt, colorHex);
    return true;
  };

  // A1. Waterfall Plunge Pool Outcrops around wfBottom
  for (let i = 0; i < 42; i++) {
    const angle = rng() * Math.PI * 2;
    const dist = 5.5 + rng() * 9.5;
    const x = wfBottom[0] + Math.cos(angle) * dist;
    const z = wfBottom[2] + Math.sin(angle) * dist;
    if (x > -69 && z > -33 && Math.hypot(x + 68, z + 30) < 5.5) continue;
    const base = 1.1 + rng() * 2.4;
    const sx = base * (0.9 + rng() * 0.6);
    const sy = base * (0.65 + rng() * 0.55);
    const sz = base * (0.85 + rng() * 0.55);
    if (hitsAqueduct(x, z, Math.max(sx, sz))) continue;
    pushBoulder(x, z, sx, sy, sz, 0.38);
  }
  for (let i = 0; i < 22; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const t = rng();
    const cx = -78 + t * 4.5 + side * (4.2 + rng() * 4.5);
    const cz = -39 + t * 3.8 - side * (3.0 + rng() * 4.0);
    const base = 1.6 + rng() * 2.8;
    if (!hitsAqueduct(cx, cz, base * 1.2)) {
      pushBoulder(cx, cz, base * 1.2, base * 0.9, base * 1.1, 0.42);
    }
  }

  // A2. Rugged Headwater Cliff Brow & Stacked Flanking Crag Buttresses framing LANDMARKS.waterfall.top!
  // Leaves the central 3.6m-wide water chute lip (|lat| < 1.85m) completely clear so water pours between jagged dark wet crags!
  {
    const chuteHalfClear = 1.92;
    // Twin stacked left & right flanking crag buttress columns anchored from cliff talus up past wfTop[1] + 2.3m
    const buttressSlots = [
      { along: -0.55, extraLat: 0.15, radScale: 1.15, topBoost: 1.9 },
      { along: 0.85, extraLat: 0.35, radScale: 1.05, topBoost: 0.7 },
      { along: -1.85, extraLat: 0.65, radScale: 1.30, topBoost: 2.5 },
      { along: -0.15, extraLat: 2.55, radScale: 1.25, topBoost: 1.4 },
      { along: 1.65, extraLat: 2.10, radScale: 1.10, topBoost: -1.2 }
    ];

    for (const side of [-1, 1]) {
      for (const slot of buttressSlots) {
        const baseR = (1.75 + rng() * 0.65) * slot.radScale;
        const latCenter = side * (chuteHalfClear + baseR * 0.92 + slot.extraLat + rng() * 0.35);
        const cx = wfTop[0] + wfFX * slot.along + wfRX * latCenter;
        const cz = wfTop[2] + wfFZ * slot.along + wfRZ * latCenter;
        const groundY = Math.max(WATER_Y - 0.4, Math.min(getHeight(cx, cz), wfTop[1] - 9.5));
        const targetTop = wfTop[1] + slot.topBoost + (rng() - 0.5) * 0.6;

        let curY = groundY;
        while (curY < targetTop) {
          const sx = baseR * (0.92 + rng() * 0.28);
          const sz = baseR * (0.88 + rng() * 0.28);
          const sy = 1.65 + rng() * 0.95;
          // Guarantee inner rock face never intrudes inside |lat| < 1.85m
          const safeLat = side * Math.max(Math.abs(latCenter), chuteHalfClear + Math.max(sx, sz) * 0.90);
          const bx = wfTop[0] + wfFX * (slot.along + (rng() - 0.5) * 0.45) + wfRX * safeLat;
          const bz = wfTop[2] + wfFZ * (slot.along + (rng() - 0.5) * 0.45) + wfRZ * safeLat;
          pushBoulderAtY(bx, curY, bz, sx, sy, sz, 0.16, 0.76 + rng() * 0.22);
          curY += sy * 1.12;
        }
      }
    }

    // Recessed dark wet limestone spillway sill tucked strictly UNDER & BEHIND the waterfall chute lip
    for (let k = -1; k <= 1; k++) {
      const lat = k * 1.05;
      const along = -1.95 - Math.abs(k) * 0.18;
      const sx = 1.65 + rng() * 0.4;
      const sy = 1.35 + rng() * 0.35;
      const sz = 1.55 + rng() * 0.4;
      const bx = wfTop[0] + wfFX * along + wfRX * lat;
      const bz = wfTop[2] + wfFZ * along + wfRZ * lat;
      pushBoulderAtY(bx, wfTop[1] - sy * 0.95 - 0.55, bz, sx, sy, sz, 0.12, 0.72 + rng() * 0.16);
    }

    // Upper headwater cliff brow ledges crowning the rounded slope behind & flanking the waterfall crest
    for (let i = 0; i < 16; i++) {
      const side = i % 2 === 0 ? -1 : 1;
      const latMag = 3.2 + (i >> 1) * 1.35 + rng() * 0.8;
      const along = -2.4 - rng() * 3.8;
      const bx = wfTop[0] + wfFX * along + wfRX * (side * latMag);
      const bz = wfTop[2] + wfFZ * along + wfRZ * (side * latMag);
      const sx = 2.1 + rng() * 1.8;
      const sy = 1.05 + rng() * 1.15;
      const sz = 1.9 + rng() * 1.6;
      if (!hitsAqueduct(bx, bz, Math.max(sx, sz))) {
        pushBoulder(bx, bz, sx, sy, sz, 0.34, 0.84 + rng() * 0.24, 0.16);
      }
    }
  }

  // A3. ~90 Multi-Scale Stratified Limestone Cliff Outcrops & Overhanging Ledges along BOTH Steep Gorge Walls
  // Flanking STREAM_INLET across x: -84..-48, z: -44..-12 (ny < 0.88, distToStream > 3.4m, clear of Aqueduct!)
  {
    const placeGorgeWallOutcrops = (isRightBank, targetCount) => {
      let added = 0;
      let tries = 0;
      while (added < targetCount && tries < targetCount * 65) {
        tries++;
        const x = -84.0 + rng() * 36.0;
        const z = -44.0 + rng() * 32.0;

        // Partition left (NW/SW: z > streamZ) vs right (SE/NE: z < streamZ) canyon walls for balanced coverage!
        const streamRefZ = -36.0 + ((x + 74.0) / 36.0) * 32.0;
        if (isRightBank && z > streamRefZ - 1.0) continue;
        if (!isRightBank && z < streamRefZ + 1.0) continue;

        const norm = getNormal(x, z);
        if (norm.y >= 0.88) continue;

        const isOverhangLedge = rng() < 0.38;
        const base = isOverhangLedge ? 1.8 + rng() * 2.1 : 1.5 + rng() * 2.4;
        const sx = base * (isOverhangLedge ? 1.25 + rng() * 0.45 : 0.95 + rng() * 0.50);
        const sy = base * (isOverhangLedge ? 0.36 + rng() * 0.24 : 0.65 + rng() * 0.48);
        const sz = base * (isOverhangLedge ? 1.05 + rng() * 0.40 : 0.90 + rng() * 0.45);
        const maxR = Math.max(sx, sz);

        const dStream = distToPolyline(x, z, STREAM_INLET);
        if (dStream <= 3.4 + maxR * 0.58) continue;
        if (avoidLandmark(x, z)) continue;
        if (hitsAqueduct(x, z, maxR)) continue;

        const h = getHeight(x, z);
        if (h < 0.35 || h > 25.5) continue;

        const sink = isOverhangLedge ? 0.24 + rng() * 0.10 : 0.38 + rng() * 0.10;
        const tilt = isOverhangLedge ? 0.11 : 0.20; // keep sedimentary limestone strata nearly horizontal!
        if (pushBoulder(x, z, sx, sy, sz, sink, 0.84 + rng() * 0.26, tilt)) {
          added++;
        }
      }
    };

    placeGorgeWallOutcrops(true, 46);  // Steep Right-hand (NE/Castle-road side) gorge wall
    placeGorgeWallOutcrops(false, 44); // Steep Left-hand (SW/Aqueduct-abutment side) gorge wall
  }

  // B. Dramatic Castle Cliff Drop-Off Outcrops around (-8, -68)
  const castlePos = LANDMARKS.castle.pos;
  for (let i = 0; i < 110; i++) {
    const angle = rng() * Math.PI * 2;
    const rx = 20.0 + rng() * 12.5;
    const rz = 16.0 + rng() * 10.5;
    const x = castlePos[0] + Math.cos(angle) * rx;
    const z = castlePos[2] + Math.sin(angle) * rz;
    if (avoidLandmark(x, z)) continue;
    const h = getHeight(x, z);
    const n = getNormal(x, z);
    if (h < 21.5 && n.y < 0.90) {
      const base = 1.4 + rng() * 2.9;
      pushBoulder(x, z, base * (1.0 + rng() * 0.6), base * (0.7 + rng() * 0.7), base * (0.9 + rng() * 0.5), 0.45);
    }
  }

  // C. Lake Shoreline & Inlet Stream Water-Worn Outcrops
  let shoreOutcrops = 0;
  for (let i = 0; i < 420 && shoreOutcrops < 58; i++) {
    const x = -64 + rng() * 105;
    const z = -26 + rng() * 72;
    if (avoidLandmark(x, z)) continue;
    const h = getHeight(x, z);
    if (h > -0.35 && h < 1.35) {
      const wm = getWaterMask(x, z);
      if (wm > 0.08 && wm < 0.88) {
        const base = 0.55 + rng() * 1.35;
        if (hitsAqueduct(x, z, base * 1.5)) continue;
        if (pushBoulder(x, z, base * (1.1 + rng() * 0.5), base * (0.5 + rng() * 0.35), base * (0.9 + rng() * 0.5), 0.36)) {
          shoreOutcrops++;
        }
      }
    }
  }

  // C2. 30 Wet Mossy Gorge Stream Boulders & Bank Shoal Clusters along STREAM_INLET (z = -46..-10)
  // Organically breaks up both straight stream banks approaching LANDMARKS.bridge while keeping bridge arches & center nav clear!
  {
    const streamSegs = [];
    let totalStreamLen = 0;
    for (let i = 0; i < STREAM_INLET.length - 1; i++) {
      const [ax, az] = STREAM_INLET[i];
      const [bx, bz] = STREAM_INLET[i + 1];
      const len = Math.hypot(bx - ax, bz - az);
      streamSegs.push({ ax, az, bx, bz, len, startS: totalStreamLen });
      totalStreamLen += len;
    }

    const sampleStreamFrame = (s) => {
      const clampedS = Math.max(0, Math.min(totalStreamLen - 0.01, s));
      let seg = streamSegs[streamSegs.length - 1];
      for (let i = 0; i < streamSegs.length; i++) {
        if (clampedS <= streamSegs[i].startS + streamSegs[i].len) {
          seg = streamSegs[i];
          break;
        }
      }
      const t = (clampedS - seg.startS) / Math.max(1e-4, seg.len);
      const cx = seg.ax + (seg.bx - seg.ax) * t;
      const cz = seg.az + (seg.bz - seg.az) * t;
      const tx = (seg.bx - seg.ax) / seg.len;
      const tz = (seg.bz - seg.az) / seg.len;
      return { cx, cz, nx: -tz, nz: tx, tx, tz };
    };

    const bridgeX = LANDMARKS.bridge.pos[0];
    const bridgeZ = LANDMARKS.bridge.pos[2];
    let streamRocksAdded = 0;
    let streamTries = 0;

    while (streamRocksAdded < 30 && streamTries < 750) {
      streamTries++;
      const u = 0.06 + rng() * 0.88;
      const frame = sampleStreamFrame(u * totalStreamLen);
      const bankSide = streamRocksAdded % 2 === 0 ? 1 : -1;
      const isShoalStone = rng() < 0.30;
      const base = isShoalStone ? 0.56 + rng() * 0.52 : 0.76 + rng() * 0.72;
      const sx = base * (1.05 + rng() * 0.42);
      const sy = base * (0.44 + rng() * 0.28);
      const sz = base * (0.92 + rng() * 0.40);
      const maxR = Math.max(sx, sz);

      // Keep central WATER_Y stream channel (|lat| < 2.25m) open while straddling the waterline & grassy bank
      const latOff = bankSide * ((isShoalStone ? 2.30 : 2.95) + maxR * 0.52 + rng() * 1.65);
      const alongJit = (rng() - 0.5) * 2.4;
      const x = frame.cx + frame.nx * latOff + frame.tx * alongJit;
      const z = frame.cz + frame.nz * latOff + frame.tz * alongJit;

      if (z < -46.5 || z > -7.5) continue;
      if (Math.hypot(x - bridgeX, z - bridgeZ) < 6.8 + maxR) continue;
      if (getRoadMask(x, z) > 0.08) continue;
      if (hitsAqueduct(x, z, maxR)) continue;
      if (distToPolyline(x, z, STREAM_INLET) < 2.20 + maxR * 0.48) continue;

      const h = getHeight(x, z);
      if (h < -0.45 || h > 1.55) continue;

      const sink = isShoalStone ? 0.34 + rng() * 0.10 : 0.38 + rng() * 0.10;
      if (pushBoulder(x, z, sx, sy, sz, sink, 0.78 + rng() * 0.26, 0.22)) {
        streamRocksAdded++;

        // Pair ~1/3 of river boulders with a smaller nestled companion boulder for organic alluvial clustering
        if (streamRocksAdded < 30 && rng() < 0.42) {
          const cAng = rng() * Math.PI * 2;
          const cBase = base * (0.48 + rng() * 0.24);
          const csx = cBase * (1.0 + rng() * 0.35);
          const csy = cBase * (0.42 + rng() * 0.24);
          const csz = cBase * (0.9 + rng() * 0.35);
          const cDist = maxR * 0.72 + Math.max(csx, csz) * 0.55;
          const cx2 = x + Math.cos(cAng) * cDist;
          const cz2 = z + Math.sin(cAng) * cDist;
          const h2 = getHeight(cx2, cz2);
          if (
            cz2 >= -46.5 &&
            cz2 <= -7.5 &&
            h2 >= -0.45 &&
            h2 <= 1.60 &&
            getRoadMask(cx2, cz2) <= 0.08 &&
            Math.hypot(cx2 - bridgeX, cz2 - bridgeZ) >= 6.8 + Math.max(csx, csz) &&
            distToPolyline(cx2, cz2, STREAM_INLET) >= 2.20 + Math.max(csx, csz) * 0.48 &&
            !hitsAqueduct(cx2, cz2, Math.max(csx, csz))
          ) {
            if (pushBoulder(cx2, cz2, csx, csy, csz, 0.38, 0.80 + rng() * 0.24, 0.24)) {
              streamRocksAdded++;
            }
          }
        }
      }
    }
  }

  // D. Abbey Bluff Rock Clusters
  for (let i = 0; i < 26; i++) {
    const angle = rng() * Math.PI * 2;
    const x = LANDMARKS.abbey.pos[0] + Math.cos(angle) * (13.5 + rng() * 7.5);
    const z = LANDMARKS.abbey.pos[2] + Math.sin(angle) * (12.0 + rng() * 7.0);
    if (avoidLandmark(x, z)) continue;
    if (getNormal(x, z).y < 0.9) {
      const base = 1.1 + rng() * 1.9;
      pushBoulder(x, z, base * 1.2, base * 0.72, base, 0.42);
    }
  }

  const wfMidX = ((wfTop[0] + wfBottom[0]) * 0.5).toFixed(2);
  const wfMidZ = ((wfTop[2] + wfBottom[2]) * 0.5).toFixed(2);
  const wfCrestY = (wfTop[1] + 1.8).toFixed(2);

  const boulderGeo = buildBoulderGeometry();
  const boulderMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.88,
    metalness: 0.02
  });
  boulderMat.customProgramCacheKey = () => 'arcadia-triplanar-boulders-v4';

  boulderMat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, sharedUniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        #ifdef USE_INSTANCING
          vec4 wpRock = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
          mat3 imRock = mat3(instanceMatrix);
          vec3 nCorr = objectNormal / max(vec3(dot(imRock[0], imRock[0]), dot(imRock[1], imRock[1]), dot(imRock[2], imRock[2])), vec3(1e-5));
          vWorldNormal = normalize(mat3(modelMatrix) * (imRock * nCorr));
        #else
          vec4 wpRock = modelMatrix * vec4(transformed, 1.0);
          vWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        #endif
        vWorldPos = wpRock.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        ${TERRAIN_GLSL_HELPERS}
        float bCustomRoughness = 0.88;
        float bCustomAO = 1.0;
        vec3 bFinalWorldNormal = vec3(0.0, 1.0, 0.0);`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        vec3 wn = normalize(vWorldNormal);
        vec3 cliffCol;
        float cliffRough;
        float cliffAO;
        vec3 cliffWorldN;

        // World-space 3-axis Triplanar Limestone matches the adjacent cliff strata & fissures seamlessly!
        sampleTriplanarCliff(vWorldPos, wn, 0.16, 0.68, 0.95, cliffCol, cliffRough, cliffAO, cliffWorldN);

        // Lush velvety moss accumulation on upward-facing river & cliff limestone shelves
        float mossNoise = tFbm(vWorldPos.xz * 0.45);
        float mossMask = smoothstep(0.58, 0.86, wn.y) * smoothstep(0.18, 1.15, vWorldPos.y) * smoothstep(0.36, 0.70, mossNoise);
        if (mossMask > 0.001) {
          vec4 mossTex = texture2D(uGrassAlbedoRough, vWorldPos.xz * 1.4);
          cliffCol = mix(cliffCol, mossTex.rgb * vec3(0.84, 0.94, 0.78), mossMask * 0.74);
          cliffRough = mix(cliffRough, 0.86, mossMask * 0.74);
        }

        // Glistening capillary water darkening near Mirror Lake, Streams & Waterfall Spray Chute!
        float lakeWet = 1.0 - smoothstep(-0.05, 0.72, vWorldPos.y);
        float wfDist = length(vWorldPos.xz - vec2(${wfMidX}, ${wfMidZ}));
        float wfSprayWet = (1.0 - smoothstep(3.4, 8.6, wfDist)) * (1.0 - smoothstep(${wfCrestY} - 2.5, ${wfCrestY} + 1.5, vWorldPos.y)) * 0.88;
        float wetRock = max(lakeWet, wfSprayWet);
        cliffCol *= mix(1.0, 0.46, wetRock);
        cliffRough = mix(cliffRough, 0.18, wetRock);

        diffuseColor.rgb *= cliffCol;
        bCustomRoughness = cliffRough;
        bCustomAO = cliffAO;
        bFinalWorldNormal = cliffWorldN;`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = bCustomRoughness;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        normal = normalize((viewMatrix * vec4(bFinalWorldNormal, 0.0)).xyz);`
      )
      .replace(
        '#include <aomap_fragment>',
        `#include <aomap_fragment>
        reflectedLight.indirectDiffuse *= bCustomAO;
        reflectedLight.directDiffuse *= mix(1.0, bCustomAO, 0.58);
        reflectedLight.indirectSpecular *= bCustomAO;`
      )
      .replace(
        '#include <opaque_fragment>',
        `vec3 bViewVec = vWorldPos - cameraPosition;
        float bCamDist = length(bViewVec);
        vec3 bViewDir = bViewVec / max(bCamDist, 0.001);
        float bLowH = 1.0 - smoothstep(-1.0, 18.0, vWorldPos.y);
        float bDistFade = smoothstep(22.0, 165.0, bCamDist);
        float bGorge = 1.0 + 0.65 * (1.0 - smoothstep(10.0, 32.0, length(vWorldPos.xz - vec2(-74.0, -36.0))));
        float bMist = clamp(bLowH * bDistFade * (0.14 + 0.42 * uMistLevel) * bGorge, 0.0, 0.58);
        float bSunScat = pow(max(dot(bViewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 bMistTint = mix(uFogColor, uSunColor * 1.15, bSunScat * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, bMistTint, bMist);
        #include <opaque_fragment>`
      );
  };

  const boulders = new THREE.InstancedMesh(boulderGeo, boulderMat, placements.length);
  boulders.name = 'ArcadiaCliffBoulders';
  boulders.castShadow = true;
  boulders.receiveShadow = true;
  boulders.frustumCulled = false;

  const dummy = new THREE.Object3D();
  const cInst = new THREE.Color();
  for (let i = 0; i < placements.length; i++) {
    const p = placements[i];
    dummy.position.set(p.x, p.y, p.z);
    dummy.rotation.set(p.rx, p.ry, p.rz);
    dummy.scale.set(p.sx, p.sy, p.sz);
    dummy.updateMatrix();
    boulders.setMatrixAt(i, dummy.matrix);

    const t = p.tint;
    cInst.setRGB(t, t * 0.98, t * 0.94);
    boulders.setColorAt(i, cInst);
  }
  boulders.instanceMatrix.needsUpdate = true;
  if (boulders.instanceColor) boulders.instanceColor.needsUpdate = true;

  scene.add(boulders);
  return { boulders, boulderMat };
}

function createFieldCobbles(scene, boulderMat) {
  const COBBLE_COUNT = 1980;
  const rng = makeRng(905317);
  const cobbleGeo = buildCobbleGeometry();

  // Pre-build road shoulder anchor points along Strada Bianca & Abbey Path
  const roadAnchors = [];
  for (const path of [MAIN_ROAD, ABBEY_PATH]) {
    for (let i = 0; i < path.length - 1; i++) {
      const [ax, az] = path[i];
      const [bx, bz] = path[i + 1];
      const segLen = Math.hypot(bx - ax, bz - az);
      const steps = Math.max(2, Math.ceil(segLen / 1.4));
      for (let s = 0; s < steps; s++) {
        const t = s / steps;
        roadAnchors.push([ax + (bx - ax) * t, az + (bz - az) * t]);
      }
    }
  }

  // Pre-build gorge stream bank anchors along STREAM_INLET for natural pebble/cobble shoal bars
  const streamBankAnchors = [];
  for (let i = 0; i < STREAM_INLET.length - 1; i++) {
    const [ax, az] = STREAM_INLET[i];
    const [bx, bz] = STREAM_INLET[i + 1];
    const segLen = Math.hypot(bx - ax, bz - az);
    const nx = -(bz - az) / segLen;
    const nz = (bx - ax) / segLen;
    const steps = Math.max(3, Math.ceil(segLen / 0.9));
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      streamBankAnchors.push({ x: ax + (bx - ax) * t, z: az + (bz - az) * t, nx, nz });
    }
  }

  const clearOfPads = (x, z) => {
    if (distToPolyline(x, z, PERGOLA_PATH) < 3.1) return false;
    if (Math.hypot(x - LANDMARKS.fountain.pos[0], z - LANDMARKS.fountain.pos[2]) < 4.8) return false;
    if (Math.hypot(x - LANDMARKS.belvedere.pos[0], z - LANDMARKS.belvedere.pos[2]) < 6.4) return false;
    if (Math.hypot(x - LANDMARKS.pier.pos[0], z - LANDMARKS.pier.pos[2]) < 3.8) return false;
    if (Math.hypot(x - LANDMARKS.rowboat.pos[0], z - LANDMARKS.rowboat.pos[2]) < 2.8) return false;
    if (Math.hypot(x - LANDMARKS.bridge.pos[0], z - LANDMARKS.bridge.pos[2]) < 5.6) return false;
    if (Math.hypot(x - LANDMARKS.abbey.pos[0], z - LANDMARKS.abbey.pos[2]) < 13.5) return false;
    if (Math.hypot(x - LANDMARKS.villa.pos[0], z - LANDMARKS.villa.pos[2]) < 11.2) return false;
    if (Math.hypot(x - LANDMARKS.windmill.pos[0], z - LANDMARKS.windmill.pos[2]) < 8.4) return false;
    if (Math.hypot((x + 8) / 19.5, (z + 68) / 15.5) < 1.0) return false;
    if (Math.hypot((x + 8) / 10.8, (z + 43) / 6.0) < 1.0) return false;
    return true;
  };

  const cobbles = new THREE.InstancedMesh(cobbleGeo, boulderMat, COBBLE_COUNT);
  cobbles.name = 'ArcadiaFieldCobbles';
  cobbles.castShadow = false;
  cobbles.receiveShadow = true;
  cobbles.frustumCulled = false;

  const dummy = new THREE.Object3D();
  const cInst = new THREE.Color();
  let placed = 0;
  let attempts = 0;
  const maxAttempts = COBBLE_COUNT * 40;

  while (placed < COBBLE_COUNT && attempts < maxAttempts) {
    attempts++;
    let x, z;
    let isShoreCobble = false;
    const habitat = rng();

    if (habitat < 0.11) {
      // Habitat 0: Dense gorge stream pebble & cobble bank breakup along STREAM_INLET (z = -46..-9)
      const anc = streamBankAnchors[Math.floor(rng() * streamBankAnchors.length)];
      const side = rng() < 0.5 ? -1 : 1;
      const lat = side * (2.5 + rng() * 2.9);
      const jitAngle = rng() * Math.PI * 2;
      const jitR = rng() * 0.9;
      x = anc.x + anc.nx * lat + Math.cos(jitAngle) * jitR;
      z = anc.z + anc.nz * lat + Math.sin(jitAngle) * jitR;
      if (z < -46.5 || z > -8.5) continue;
      const h = getHeight(x, z);
      if (h < -0.26 || h > 1.15) continue;
      if (getRoadMask(x, z) > 0.12) continue;
      if (distToPolyline(x, z, STREAM_INLET) < 2.25) continue;
      isShoreCobble = true;
    } else if (habitat < 0.44) {
      // Habitat 1: Lake & stream wet pebble/cobble shorelines (h in [-0.18, 0.72])
      x = -82.0 + rng() * 170.0;
      z = -44.0 + rng() * 134.0;
      if (Math.hypot(x, z) > 112.0) continue;
      const h = getHeight(x, z);
      if (h < -0.18 || h > 0.72) continue;
      if (getWaterMask(x, z) < 0.04) continue;
      if (getRoadMask(x, z) > 0.20) continue;
      // Cluster naturally into alluvial cobble bars
      if (fbm(x * 0.12 + 3.4, z * 0.12 - 7.1, 3) < 0.43) continue;
      isShoreCobble = true;
    } else if (habitat < 0.70) {
      // Habitat 2: Strada Bianca & Abbey path gravel shoulders (roadMask in [0.04, 0.32])
      const anc = roadAnchors[Math.floor(rng() * roadAnchors.length)];
      const ang = rng() * Math.PI * 2;
      const off = 2.1 + rng() * 1.8;
      x = anc[0] + Math.cos(ang) * off;
      z = anc[1] + Math.sin(ang) * off;
      const rm = getRoadMask(x, z);
      if (rm < 0.04 || rm > 0.32) continue;
      if (getWaterMask(x, z) > 0.05) continue;
    } else {
      // Habitat 3: Rocky meadow outcrops, sheep/horse pasture margins & Castle cliff plateau edges
      const subZone = rng();
      if (subZone < 0.32) {
        // Castle cliff plateau rim & rocky upper talus edges
        const ang = rng() * Math.PI * 2;
        const rx = 20.0 + rng() * 9.5;
        const rz = 16.0 + rng() * 8.0;
        x = LANDMARKS.castle.pos[0] + Math.cos(angleSafe(ang)) * rx;
        z = LANDMARKS.castle.pos[2] + Math.sin(angleSafe(ang)) * rz;
      } else if (subZone < 0.64) {
        // Sheep & Horse pasture margins on sunny eastern/southern slopes
        x = 18.0 + rng() * 52.0;
        z = 14.0 + rng() * 44.0;
      } else {
        // Natural rocky meadow outcrops across inner valley
        const rad = 18.0 + Math.sqrt(rng()) * 94.0;
        const ang = rng() * Math.PI * 2;
        x = Math.cos(ang) * rad;
        z = Math.sin(ang) * rad;
      }
      if (Math.hypot(x, z) > 114.0) continue;
      if (getWaterMask(x, z) > 0.04 || getRoadMask(x, z) > 0.24) continue;
      if (getVineyardMask(x, z) > 0.35 || getLavenderMask(x, z) > 0.35) continue;
      if (fbm(x * 0.085 - 6.2, z * 0.085 + 4.9, 3) < 0.46) continue;
    }

    if (!clearOfPads(x, z)) continue;
    const h = getHeight(x, z);
    if (h < -0.20 || h > 29.0) continue;

    // Power-law size distribution in 0.14m..0.58m diameter/length range
    const diam = 0.14 + Math.pow(rng(), 1.55) * 0.44;
    const rBase = diam * 0.56;
    const sx = rBase * (0.90 + rng() * 0.45);
    const sy = rBase * (isShoreCobble ? 0.46 + rng() * 0.26 : 0.56 + rng() * 0.38);
    const sz = rBase * (0.85 + rng() * 0.42);

    const norm = getNormal(x, z);
    const slopeTiltX = -norm.z * 0.35 + (rng() - 0.5) * 0.34;
    const slopeTiltZ = norm.x * 0.35 + (rng() - 0.5) * 0.34;

    dummy.position.set(x, h - sy * 0.30, z);
    dummy.rotation.set(slopeTiltX, rng() * Math.PI * 2, slopeTiltZ);
    dummy.scale.set(sx, sy, sz);
    dummy.updateMatrix();
    cobbles.setMatrixAt(placed, dummy.matrix);

    const t = 0.84 + rng() * 0.28;
    cInst.setRGB(t, t * 0.98, t * 0.94);
    cobbles.setColorAt(placed, cInst);
    placed++;
  }

  function angleSafe(a) {
    return a;
  }

  cobbles.count = placed;
  cobbles.instanceMatrix.needsUpdate = true;
  if (cobbles.instanceColor) cobbles.instanceColor.needsUpdate = true;

  scene.add(cobbles);
  return cobbles;
}

// ============================================================================
// Non-Uniform 448x448 Valley & Dolomite Terrain Mesh (401,408 Static Tris in 1 Draw Call)
// ============================================================================

const GRID_SEGMENTS = 448;

// C1-continuous non-linear coordinate warp u in [-1, 1] -> [-700, 700]:
// - Dense ~0.85m..1.02m sub-meter vertex spacing across [-115m, 115m] inner valley (innerShare = 0.55)
// - Outer 45% allocates >2x finer geometric ridge density across r = 180..650m Dolomite/Alpine peaks,
//   completely eliminating straight polygon segments along mountain crests!
function warpGridCoord(u) {
  const s = u < 0 ? -1.0 : 1.0;
  const a = Math.abs(u);
  const innerShare = 0.55;
  const halfWorld = WORLD_SIZE * 0.5; // 700m
  if (a <= innerShare) {
    return s * (190.0 * a + 35.0 * a * a);
  }
  const g0 = 190.0 * innerShare + 35.0 * innerShare * innerShare; // ~115.088m
  const slope0 = (190.0 + 70.0 * innerShare) * (1.0 - innerShare); // exact C1 tangent match
  const t = (a - innerShare) / (1.0 - innerShare);
  const rem = halfWorld - g0 - slope0;
  return s * (g0 + slope0 * t + rem * Math.pow(t, 1.80));
}

export function createTerrain(scene) {
  const geometry = new THREE.PlaneGeometry(2.0, 2.0, GRID_SEGMENTS, GRID_SEGMENTS);
  geometry.rotateX(-Math.PI / 2);

  const posAttr = geometry.attributes.position;
  const normAttr = geometry.attributes.normal;
  const count = posAttr.count;
  const masks = new Float32Array(count * 4);
  const extra = new Float32Array(count * 2); // .x = normalized road cross-offset, .y = hydraulic gully concavity

  const COLS = GRID_SEGMENTS + 1;
  const xCoords = new Float32Array(COLS);
  const zCoords = new Float32Array(COLS);
  const hGrid = new Float32Array(count);

  // Pass 1: Evaluate warped (x, z) and height ONCE per vertex (~110ms instead of 9x redundant calls!)
  for (let iz = 0; iz < COLS; iz++) {
    zCoords[iz] = warpGridCoord(posAttr.getZ(iz * COLS));
  }
  for (let ix = 0; ix < COLS; ix++) {
    xCoords[ix] = warpGridCoord(posAttr.getX(ix));
  }

  for (let iz = 0; iz < COLS; iz++) {
    const z = zCoords[iz];
    const row = iz * COLS;
    for (let ix = 0; ix < COLS; ix++) {
      const x = xCoords[ix];
      const idx = row + ix;
      const y = getHeight(x, z);
      hGrid[idx] = y;
      posAttr.setXYZ(idx, x, y, z);

      const i4 = idx * 4;
      const roadM = getRoadMask(x, z);
      masks[i4] = roadM;
      masks[i4 + 1] = getVineyardMask(x, z);
      masks[i4 + 2] = getLavenderMask(x, z);
      masks[i4 + 3] = getWaterMask(x, z);

      const i2 = idx * 2;
      if (Math.abs(x) < 76.0 && Math.abs(z) < 88.0) {
        const dRoad = Math.min(distToPolyline(x, z, MAIN_ROAD), distToPolyline(x, z, ABBEY_PATH));
        extra[i2] = Math.min(2.0, dRoad / 2.6);
      } else {
        extra[i2] = 2.0;
      }
    }
  }

  // Pass 2: Exact non-uniform central-difference vertex normals + multi-ring gully concavity (< 5ms!)
  for (let iz = 0; iz < COLS; iz++) {
    const izL = Math.max(0, iz - 1);
    const izR = Math.min(GRID_SEGMENTS, iz + 1);
    const dz = Math.max(1e-4, zCoords[izR] - zCoords[izL]);
    const row = iz * COLS;

    for (let ix = 0; ix < COLS; ix++) {
      const ixL = Math.max(0, ix - 1);
      const ixR = Math.min(GRID_SEGMENTS, ix + 1);
      const dx = Math.max(1e-4, xCoords[ixR] - xCoords[ixL]);
      const idx = row + ix;

      const dhdx = (hGrid[row + ixR] - hGrid[row + ixL]) / dx;
      const dhdz = (hGrid[izR * COLS + ix] - hGrid[izL * COLS + ix]) / dz;
      const nx = -dhdx;
      const ny = 1.0;
      const nz = -dhdz;
      const inv = 1.0 / Math.hypot(nx, ny, nz);
      normAttr.setXYZ(idx, nx * inv, ny * inv, nz * inv);

      const y = hGrid[idx];
      if (y > 52.0) {
        const step = 3;
        const jL = Math.max(0, ix - step);
        const jR = Math.min(GRID_SEGMENTS, ix + step);
        const kL = Math.max(0, iz - step);
        const kR = Math.min(GRID_SEGMENTS, iz + step);
        const hAvg =
          0.25 *
          (hGrid[row + jL] + hGrid[row + jR] + hGrid[kL * COLS + ix] + hGrid[kR * COLS + ix]);
        extra[idx * 2 + 1] = Math.max(-1.0, Math.min(1.0, (hAvg - y) * 0.24));
      } else {
        extra[idx * 2 + 1] = 0.0;
      }
    }
  }

  posAttr.needsUpdate = true;
  normAttr.needsUpdate = true;
  geometry.setAttribute('aMasks', new THREE.BufferAttribute(masks, 4));
  geometry.setAttribute('aTerrainExtra', new THREE.BufferAttribute(extra, 2));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  const pbrMaps = generateTerrainPBRTextures();

  const uniforms = {
    uTime: { value: 0 },
    uSunDir: { value: new THREE.Vector3(-0.63, 0.29, -0.72).normalize() },
    uSunColor: { value: new THREE.Color('#ffa854') },
    uFogColor: { value: new THREE.Color('#e89e64') },
    uMistLevel: { value: 0.35 },
    uNightFactor: { value: 0.0 },
    uSunsetFactor: { value: 0.9 },

    uGrassAlbedoRough: { value: pbrMaps.grass.albedoRough },
    uGrassNormalAO: { value: pbrMaps.grass.normalAO },
    uCliffAlbedoRough: { value: pbrMaps.cliff.albedoRough },
    uCliffNormalAO: { value: pbrMaps.cliff.normalAO },
    uRoadAlbedoRough: { value: pbrMaps.road.albedoRough },
    uRoadNormalAO: { value: pbrMaps.road.normalAO },
    uShoreAlbedoRough: { value: pbrMaps.shore.albedoRough },
    uShoreNormalAO: { value: pbrMaps.shore.normalAO },
    uHorizonMap: { value: pbrMaps.horizonMap },
    uHorizonAzimuths: { value: pbrMaps.horizonAzimuths },
    uRoadFieldMap: { value: pbrMaps.roadFieldMap }
  };

  const material = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.88,
    metalness: 0.02
  });

  material.customProgramCacheKey = () => 'arcadia-valley-terrain-pbr-v4';

  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute vec4 aMasks;
        attribute vec2 aTerrainExtra;
        varying vec3 vWorldPos;
        varying vec3 vWorldNormal;
        varying vec4 vMasks;
        varying vec2 vTerrainExtra;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vec4 wpTerrain = modelMatrix * vec4(transformed, 1.0);
        vWorldPos = wpTerrain.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
        vMasks = aMasks;
        vTerrainExtra = aTerrainExtra;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        ${TERRAIN_GLSL_HELPERS}
        float tCustomRoughness = 0.88;
        float tCustomAO = 1.0;
        float tMacroSunShadowFactor = 1.0;
        vec3 tFinalWorldNormal = vec3(0.0, 1.0, 0.0);`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        vec3 wn = normalize(vWorldNormal);
        float slope = 1.0 - clamp(wn.y, 0.0, 1.0);
        vec2 xz = vWorldPos.xz;
        float h = vWorldPos.y;
        float radialDist = length(xz);

        // Macro world variation fields (shared seamlessly with 3D velvet meadow grass roots!)
        float nBroad = tFbm(xz * 0.018 + vec2(3.1, 7.4));
        float nMid   = tFbm(xz * 0.095 - vec2(5.2, 2.8));
        float nFine  = tFbm(xz * 0.52 + vec2(11.4, -8.3));

        // ====================================================================
        // 1. Pasture Grass & Wild Clover (512x512 Tri-Scale Aperiodic 0.38m + 1.37m + 4.7m)
        // ====================================================================
        vec2 grassWarp = vec2(nFine - 0.5, nMid - 0.5) * 0.14;
        vec2 uvGrassMicro = (xz + grassWarp) / 0.39;
        vec2 uvGrassMid   = (T_ROT * xz + grassWarp * 1.7) / 1.37;
        vec2 uvGrassMacro = (T_ROT * (T_ROT * xz)) / 4.7;

        vec4 grassAR_mic = texture2D(uGrassAlbedoRough, uvGrassMicro);
        vec4 grassAR_mid = texture2D(uGrassAlbedoRough, uvGrassMid);
        vec4 grassAR_mac = texture2D(uGrassAlbedoRough, uvGrassMacro);
        vec4 grassNA_mic = texture2D(uGrassNormalAO, uvGrassMicro);
        vec4 grassNA_mid = texture2D(uGrassNormalAO, uvGrassMid);
        vec4 grassNA_mac = texture2D(uGrassNormalAO, uvGrassMacro);

        // Eliminate any directional micro-stripe repetition via 3-scale rotated modulation
        vec3 grassDetailCol = mix(grassAR_mic.rgb, grassAR_mid.rgb, 0.46);
        vec3 grassTexCol = grassDetailCol * mix(vec3(0.82), vec3(1.20), grassAR_mac.rgb);

        // Natural Tuscan pasture gradient: lush olive-emerald valley floor -> sun-cured golden fescue hills
        float sunFacing = clamp(dot(wn.xz, uSunDir.xz) * 0.5 + 0.5, 0.0, 1.0);
        float hillWarmth = smoothstep(4.5, 23.0, h) * 0.56 + nBroad * 0.44 + sunFacing * 0.14;
        vec3 tintValley  = vec3(0.88, 1.02, 0.84);
        vec3 tintFescue  = vec3(1.18, 1.06, 0.78);
        vec3 tintFoothill = vec3(0.70, 0.85, 0.64); // rich Mediterranean maquis/pine forest tone on distant foothills
        vec3 pastureTint = mix(tintValley, tintFescue, smoothstep(0.32, 0.86, hillWarmth));
        pastureTint = mix(pastureTint, tintFoothill, smoothstep(98.0, 215.0, radialDist) * 0.70);

        vec3 albedo = grassTexCol * pastureTint;
        float customRoughness = clamp(mix(mix(grassAR_mic.a, grassAR_mid.a, 0.45), grassAR_mac.a, 0.32), 0.68, 0.96);
        float customAO = clamp(mix(grassNA_mic.a, grassNA_mid.a, 0.45) * (0.82 + 0.24 * grassNA_mac.a), 0.48, 1.0);

        vec2 gNormMic = grassNA_mic.xy * 2.0 - 1.0;
        vec2 gNormMid = T_ROT_INV * (grassNA_mid.xy * 2.0 - 1.0);
        vec2 gNormMac = T_ROT_INV * (T_ROT_INV * (grassNA_mac.xy * 2.0 - 1.0));
        vec3 surfaceWorldN = applyPlanarWorldNormal(wn, gNormMic * 0.52 + gNormMid * 0.44 + gNormMac * 0.36, 0.64);

        // ====================================================================
        // 2. Warm Tilled Umber Vineyard Terrace Soil & Grassy Lips (aMasks.y)
        // ====================================================================
        float vineMask = smoothstep(0.05, 0.45, vMasks.y);
        if (vineMask > 0.001) {
          float furrowWave = sin(h * 4.8 + xz.y * 0.55 + nMid * 2.8);
          float grassStrip = smoothstep(0.05, 0.55, furrowWave);
          vec4 soilDetail = texture2D(uRoadAlbedoRough, (T_ROT * xz) * 1.15);
          vec4 soilNorm   = texture2D(uRoadNormalAO, (T_ROT * xz) * 1.15);
          vec3 tilledEarth = soilDetail.rgb * tSrgb(vec3(0.56, 0.39, 0.26));
          vec3 vineGround = mix(tilledEarth, albedo * 0.95, grassStrip * 0.52);
          float vBlend = vineMask * 0.92;
          albedo = mix(albedo, vineGround, vBlend);
          customRoughness = mix(customRoughness, 0.93, vBlend * (1.0 - grassStrip * 0.4));
          customAO = mix(customAO, soilNorm.a, vBlend * 0.7);
          vec2 sN = T_ROT_INV * (soilNorm.xy * 2.0 - 1.0);
          surfaceWorldN = normalize(mix(surfaceWorldN, applyPlanarWorldNormal(wn, sN, 0.78), vBlend));
        }

        // ====================================================================
        // 3. Stony Provençal Limestone-Ochre Lavender Hillside Earth (aMasks.z)
        // ====================================================================
        float lavFray = (grassDetailCol.g - 0.30) * 0.28 + (nMid - 0.5) * 0.26;
        float lavMask = smoothstep(0.14, 0.64, vMasks.z + lavFray * smoothstep(0.02, 0.48, vMasks.z));
        if (lavMask > 0.001) {
          float rowDir = (xz.x - 62.0) * 0.949 + (xz.y + 6.0) * 0.314 + sin((xz.y + 6.0) * 0.085) * 2.4;
          float bushShadow = 0.5 + 0.5 * cos(rowDir * 5.46);
          float interRowGrass = smoothstep(0.55, 0.95, 1.0 - bushShadow) * (0.35 + 0.45 * nFine);
          vec4 stonyAR = texture2D(uRoadAlbedoRough, (T_ROT * xz) * 0.92);
          vec4 stonyNA = texture2D(uRoadNormalAO, (T_ROT * xz) * 0.92);
          // Warm sun-baked Provençal Valensole ochre-limestone soil + natural inter-row fescue turf wisps
          vec3 provenceSoil = stonyAR.rgb * tSrgb(vec3(0.92, 0.75, 0.54));
          provenceSoil *= mix(1.04, 0.70, bushShadow * 0.68);
          provenceSoil = mix(provenceSoil, albedo * 0.94, interRowGrass * 0.55);
          float lBlend = lavMask * 0.80;
          albedo = mix(albedo, provenceSoil, lBlend);
          customRoughness = mix(customRoughness, 0.91, lBlend);
          customAO = mix(customAO, stonyNA.a, lBlend * 0.72);
          vec2 lN = T_ROT_INV * (stonyNA.xy * 2.0 - 1.0);
          surfaceWorldN = normalize(mix(surfaceWorldN, applyPlanarWorldNormal(wn, lN, 0.70), lBlend));
        }

        // ====================================================================
        // 4. 3D Normal-Mapped Tuscan Strada Bianca Sunken Wheel Ruts & Golden Travertine Gravel
        //    Uses 512x512 0.34m analytical SDF uRoadFieldMap -> zero vertex-grid triangle sawtooths!
        // ====================================================================
        float inRoadBounds = step(abs(xz.x), 87.2) * step(abs(xz.y), 87.2);
        vec4 roadSDF = texture2D(uRoadFieldMap, clamp((xz + 88.0) / 176.0, 0.001, 0.999));
        float rOff = mix(vTerrainExtra.x, roadSDF.r * 2.0, inRoadBounds);
        vec2 outwardXZ = (roadSDF.gb * 2.0 - 1.0) * inRoadBounds;
        float baseRoadMask = mix(vMasks.x, roadSDF.a, inRoadBounds);

        float edgeFray = (grassAR_mic.g - 0.32) * 0.22 + (nFine - 0.5) * 0.20;
        float rawRoadField = baseRoadMask + edgeFray * smoothstep(0.02, 0.45, baseRoadMask);
        float roadMask = smoothstep(0.11, 0.60, rawRoadField);

        // Dark damp-earth Tuscan humus & crushed-stone verge along roadMask ~ 0.08..0.34 (rOff ~ 0.72..1.38)
        float vergeMask = smoothstep(0.04, 0.20, rawRoadField) * (1.0 - smoothstep(0.30, 0.58, rawRoadField));

        if (vergeMask > 0.001 || roadMask > 0.001) {
          vec2 uvRoadMain = xz / 1.45;
          vec2 uvRoadFine = (T_ROT * xz) / 0.52;

          vec4 roadAR1 = texture2D(uRoadAlbedoRough, uvRoadMain);
          vec4 roadAR2 = texture2D(uRoadAlbedoRough, uvRoadFine);
          vec4 roadNA1 = texture2D(uRoadNormalAO, uvRoadMain);
          vec4 roadNA2 = texture2D(uRoadNormalAO, uvRoadFine);

          float derivFade = (1.0 - smoothstep(135.0, 260.0, length(vWorldPos - cameraPosition)))
                          * smoothstep(0.06, 0.20, rOff) * (1.0 - smoothstep(1.18, 1.52, rOff));

          // Outer damp-earth humus verge framing the sunken Tuscan country lane
          if (vergeMask > 0.001) {
            vec3 humusEarth = mix(tSrgb(vec3(0.20, 0.15, 0.10)), roadAR1.rgb * tSrgb(vec3(0.55, 0.44, 0.30)), 0.30 + 0.25 * nFine);
            albedo = mix(albedo, humusEarth, vergeMask * 0.72);
            customRoughness = mix(customRoughness, 0.89, vergeMask * 0.65);
            customAO *= mix(1.0, 0.72, vergeMask * 0.78);
            // Outer bank slopes gently down toward the sunken gravel roadbed
            float bankInwardSlope = exp(-pow((rOff - 0.96) / 0.24, 2.0)) * 0.30 * derivFade;
            surfaceWorldN = applyPlanarWorldNormal(surfaceWorldN, -outwardXZ * bankInwardSlope, vergeMask);
          }

          if (roadMask > 0.001) {
            // 4.8m & 14m meso-scale weathered travertine, ochre dust & cobble-clast variation (never mipmaps to grey!)
            float roadMeso4  = tNoise((T_ROT * xz) / 4.8 + vec2(4.3, -2.7));
            float roadMeso14 = tFbm(xz / 14.0 - vec2(1.9, 6.4));

            vec3 roadCol = mix(roadAR1.rgb, roadAR2.rgb * 1.05, 0.34 + 0.20 * roadMeso4);
            vec3 creamTravertineTint = vec3(1.10, 1.02, 0.87);
            vec3 goldenOchreTint     = vec3(1.00, 0.86, 0.67);
            roadCol *= mix(goldenOchreTint, creamTravertineTint, smoothstep(0.24, 0.76, roadMeso14 * 0.65 + roadMeso4 * 0.35));
            roadCol *= 0.90 + 0.20 * nMid;

            // Sunken dual cart-wheel ruts (rOff ~ 0.43, i.e. twin tracks around roadMask ~ 0.58..0.78)
            // + slightly crowned dusty/grassy center median strip (rOff < 0.20, roadMask > 0.86)
            float rutDelta = (rOff - 0.43) / 0.155;
            float wheelRut = exp(-rutDelta * rutDelta);
            float centerCrown = exp(-pow(rOff / 0.19, 2.0));
            float outerShoulder = exp(-pow((rOff - 0.74) / 0.16, 2.0));

            // Compacted darker warm ochre-stone wheel ruts + brighter sun-bleached dusty center crown & shoulder lips
            roadCol = mix(roadCol, roadCol * vec3(0.78, 0.71, 0.59), wheelRut * 0.76);
            roadCol = mix(roadCol, roadCol * vec3(1.10, 1.06, 0.95), (centerCrown * 0.55 + outerShoulder * 0.35) * (0.65 + 0.35 * roadMeso4));

            // Sparse Mediterranean grass & clover median tufts crowning the center strip
            float medianTufts = centerCrown * smoothstep(0.38, 0.70, nFine * 0.58 + roadMeso4 * 0.42);
            roadCol = mix(roadCol, mix(roadCol, grassTexCol * vec3(0.95, 1.00, 0.82), 0.52), medianTufts);

            float roadRough = clamp(mix(roadAR1.a, roadAR2.a, 0.42) - wheelRut * 0.13 + centerCrown * 0.04, 0.60, 0.94);
            float roadAO = clamp(roadNA1.a * (0.78 + 0.28 * roadNA2.a) * mix(1.0, 0.79, wheelRut), 0.38, 1.0);

            // Analytical 3D cross-section normal of sunken twin wheel ruts + crowned median + dished roadbed:
            // H(rOff) = -dRut * exp(-((rOff - 0.43)/0.155)^2) + dCrown * exp(-(rOff/0.19)^2) -> normal tilt = -dH/drOff * outwardXZ
            float dRut_dr = 2.0 * rutDelta * wheelRut;
            float dCrown_dr = -2.0 * (rOff / 0.19) * centerCrown * 0.32;
            float dDish_dr = smoothstep(0.54, 0.86, rOff) * 0.45;
            float rutCrossTilt = -(dRut_dr * 0.46 + dCrown_dr + dDish_dr) * derivFade;

            vec2 rN1 = roadNA1.xy * 2.0 - 1.0;
            vec2 rN2 = T_ROT_INV * (roadNA2.xy * 2.0 - 1.0);
            float cobblePatchBump = 0.88 + 0.32 * smoothstep(0.45, 0.80, roadMeso4);
            vec2 roadBump = (rN1 * 0.78 + rN2 * 0.48) * cobblePatchBump * (1.0 - wheelRut * 0.30) + outwardXZ * rutCrossTilt;

            albedo = mix(albedo, roadCol, roadMask);
            customRoughness = mix(customRoughness, roadRough, roadMask);
            customAO = mix(customAO, roadAO, roadMask);
            surfaceWorldN = normalize(mix(surfaceWorldN, applyPlanarWorldNormal(wn, roadBump, 0.88), roadMask));
          }
        }

        // ====================================================================
        // 5. Triplanar Fractured Sedimentary Limestone Cliffs & High Alpine Granite Crags
        // ====================================================================
        // Only true steep cliffs (slope > 0.36, ~50 deg+) in inner valley so grassy riverbanks stay lush green!
        float cliffSlope = smoothstep(0.35, 0.55, slope + (nMid - 0.5) * 0.06);
        float highMountainRock = smoothstep(48.0, 82.0, h + (nBroad - 0.5) * 14.0) * smoothstep(0.08, 0.25, slope + 0.06);
        float cliffMask = clamp(max(cliffSlope, highMountainRock), 0.0, 1.0);

        if (cliffMask > 0.001) {
          vec3 triCol;
          float triRough;
          float triAO;
          vec3 triWorldN;

          // Scale adapts smoothly from ultra-crisp inner valley cliffs to grand stratified Dolomite faces
          float distScaleFade = 1.0 - 0.42 * smoothstep(130.0, 420.0, radialDist);
          sampleTriplanarCliff(
            vWorldPos,
            wn,
            0.145,
            0.62,
            1.02 * distScaleFade + 0.44,
            triCol,
            triRough,
            triAO,
            triWorldN
          );

          // Transition above y > 58m into razor-crisp stratified Italian Dolomite carbonate ledges & charcoal marl seams!
          float dolomiteMix = smoothstep(58.0, 102.0, h + (nBroad - 0.5) * 14.0);
          if (dolomiteMix > 0.001) {
            float strataCoord = h * 0.118 + nBroad * 2.35 + nMid * 0.52 + xz.x * 0.0042 - xz.y * 0.0030;
            float majorBed = fract(strataCoord);
            float bedLedge = smoothstep(0.04, 0.20, majorBed) * (1.0 - 0.34 * smoothstep(0.76, 0.96, majorBed));
            float fineStrata = 0.5 + 0.5 * sin(strataCoord * 18.85 + nFine * 1.35);
            float rockLuma = clamp(dot(triCol, vec3(0.333)) * 2.45, 0.0, 1.0);

            vec3 darkMarlSeam  = tSrgb(vec3(0.16, 0.17, 0.19));
            vec3 ashDolomite   = tSrgb(vec3(0.33, 0.34, 0.35));
            vec3 paleCarbonate = tSrgb(vec3(0.54, 0.49, 0.44));

            vec3 doloCol = mix(darkMarlSeam, ashDolomite, clamp(rockLuma * 0.72 + bedLedge * 0.42, 0.0, 1.0));
            doloCol = mix(
              doloCol,
              paleCarbonate,
              smoothstep(0.44, 0.88, bedLedge * 0.68 + fineStrata * 0.32) * (0.44 + 0.56 * rockLuma)
            );

            // Chiseled horizontal sedimentary shelf normal accent on steep Dolomite tower faces
            float strataStepN = (smoothstep(0.015, 0.13, majorBed) - smoothstep(0.13, 0.26, majorBed)) * 0.48;
            triWorldN = normalize(triWorldN + vec3(0.0, strataStepN * clamp(slope * 1.4, 0.0, 1.0), 0.0));

            triCol = mix(triCol, doloCol, dolomiteMix * 0.88);
            triRough = mix(triRough, clamp(triRough - 0.06, 0.58, 0.91), dolomiteMix);
          }

          // Velvety moss ledges on gentler shelves of lower inner-valley cliffs
          float mossShelf = smoothstep(0.46, 0.20, slope) * (1.0 - smoothstep(14.0, 32.0, h)) * smoothstep(0.44, 0.72, nMid);
          triCol = mix(triCol, grassTexCol * 0.85, mossShelf * 0.58);

          albedo = mix(albedo, triCol, cliffMask);
          customRoughness = mix(customRoughness, triRough, cliffMask);
          customAO = mix(customAO, triAO, cliffMask);
          surfaceWorldN = normalize(mix(surfaceWorldN, triWorldN, cliffMask));
        }

        // ====================================================================
        // 6. Wet River Gravel & Fine Rippled Sand Shoreline (512x512, roughness = 0.18 near WATER_Y)
        // ====================================================================
        float shoreEdgeNoise = (nFine - 0.5) * 0.28 + (nMid - 0.5) * 0.25;
        float shoreHeightMask = 1.0 - smoothstep(-0.25, 1.08, h + shoreEdgeNoise);
        float shoreMask = clamp(max(shoreHeightMask, vMasks.w * 0.94), 0.0, 1.0) * (1.0 - smoothstep(130.0, 165.0, radialDist));

        if (shoreMask > 0.001) {
          vec2 uvShore1 = xz / 0.88;
          vec2 uvShore2 = (T_ROT * xz) / 2.35;

          vec4 shAR1 = texture2D(uShoreAlbedoRough, uvShore1);
          vec4 shAR2 = texture2D(uShoreAlbedoRough, uvShore2);
          vec4 shNA1 = texture2D(uShoreNormalAO, uvShore1);
          vec4 shNA2 = texture2D(uShoreNormalAO, uvShore2);

          vec3 bedCol = shAR1.rgb * mix(vec3(0.84), vec3(1.16), shAR2.rgb);
          float shRough = mix(shAR1.a, shAR2.a, 0.30);
          float shAO = clamp(shNA1.a * (0.80 + 0.25 * shNA2.a), 0.38, 1.0);

          // Deep mossy river silt under deep lake bed
          vec3 deepSilt = tSrgb(vec3(0.13, 0.18, 0.15));
          float deepMask = smoothstep(-0.35, -2.4, h);
          bedCol = mix(bedCol, deepSilt, deepMask * 0.85);

          // Capillary waterline wetness band right near WATER_Y = 0.0: porous darkening + glistening roughness = 0.18!
          float wetBand = (1.0 - smoothstep(-0.05, 0.62, h)) * (1.0 - deepMask * 0.5);
          bedCol *= mix(1.0, 0.48, wetBand);
          shRough = mix(shRough, 0.18, wetBand);

          vec2 shN = (shNA1.xy * 2.0 - 1.0) * 0.82 + (T_ROT_INV * (shNA2.xy * 2.0 - 1.0)) * 0.35;
          // Thin water film slightly smooths micro-sand normals right at water's edge
          vec3 shoreWorldN = applyPlanarWorldNormal(wn, shN, mix(0.88, 0.52, wetBand));

          albedo = mix(albedo, bedCol, shoreMask);
          customRoughness = mix(customRoughness, shRough, shoreMask);
          customAO = mix(customAO, shAO, shoreMask);
          surfaceWorldN = normalize(mix(surfaceWorldN, shoreWorldN, shoreMask));
        }

        // ====================================================================
        // 6b. Meso-Scale Foothill Clearing Relief (r = 90..450m) & Alpine Crag Bump
        // ====================================================================
        float distReliefWeight = smoothstep(82.0, 165.0, radialDist);
        if (distReliefWeight > 0.001) {
          // Analytical 4-octave ridged Dolomite crag & forested foothill bump at 14m..55m scale
          vec2 pM0 = xz * 0.038;
          vec2 pMx = (xz + vec2(0.85, 0.0)) * 0.038;
          vec2 pMz = (xz + vec2(0.0, 0.85)) * 0.038;

          float r0 = 1.0 - abs(tFbm(pM0) * 2.0 - 1.0);
          float rx = 1.0 - abs(tFbm(pMx) * 2.0 - 1.0);
          float rz = 1.0 - abs(tFbm(pMz) * 2.0 - 1.0);

          float f0 = tFbm(xz * 0.135);
          float fx = tFbm((xz + vec2(0.85, 0.0)) * 0.135);
          float fz = tFbm((xz + vec2(0.0, 0.85)) * 0.135);

          // 18m & 52m aperiodic Mediterranean maquis/pasture clearing patchwork across r = 90..450m
          float clearingZone = smoothstep(90.0, 132.0, radialDist)
                             * (1.0 - smoothstep(385.0, 460.0, radialDist))
                             * (1.0 - roadMask) * (1.0 - shoreMask);
          float patch52 = tFbm((T_ROT * xz) / 52.0 + vec2(5.7, -3.4));
          vec2 p18Base  = (xz + vec2(patch52 - 0.5) * 9.5) / 18.0 - vec2(8.2, 4.1);
          float patch18 = tFbm(p18Base);
          float p18x    = tFbm(p18Base + vec2(1.05 / 18.0, 0.0));
          float p18z    = tFbm(p18Base + vec2(0.0, 1.05 / 18.0));

          float cragBoost = mix(0.68, 2.05, smoothstep(48.0, 112.0, h));
          float h0 = (r0 * r0 * 0.72 + f0 * 0.28) * cragBoost;
          float hx = (rx * rx * 0.72 + fx * 0.28) * cragBoost;
          float hz = (rz * rz * 0.72 + fz * 0.28) * cragBoost;

          vec2 clearingGrad = vec2(patch18 - p18x, patch18 - p18z) * 1.85 * clearingZone * (1.0 - cliffMask);
          vec2 mesoGrad = vec2(h0 - hx, h0 - hz) * 2.65 * distReliefWeight + clearingGrad;
          surfaceWorldN = applyPlanarWorldNormal(surfaceWorldN, mesoGrad, 1.0);

          float forestBelt = (1.0 - smoothstep(55.0, 92.0, h + (nBroad - 0.5) * 16.0)) * (1.0 - cliffMask * 0.75);
          float treeClumps = smoothstep(0.38, 0.72, f0 * 0.65 + nFine * 0.35);

          if (clearingZone > 0.001) {
            float openMeadow = clearingZone * forestBelt * (1.0 - treeClumps * 0.78);

            // A. Sun-cured golden fescue drifts sweeping across open foothill pastures
            float fescueDrift = smoothstep(0.42, 0.76, patch52 * 0.58 + patch18 * 0.42 + sunFacing * 0.14);
            vec3 goldenFescueCol = mix(grassTexCol * vec3(1.36, 1.20, 0.74), tSrgb(vec3(0.56, 0.48, 0.25)), 0.46);
            albedo = mix(albedo, goldenFescueCol, openMeadow * fescueDrift * 0.68);
            customRoughness = mix(customRoughness, 0.89, openMeadow * fescueDrift * 0.45);

            // B. Subtle Mediterranean wildflower / heather & wild-thyme scrub tint patches
            float heatherField = tFbm((T_ROT_INV * xz) / 21.0 + vec2(12.3, 6.8));
            float heatherMask = smoothstep(0.55, 0.83, heatherField) * smoothstep(0.30, 0.70, 1.0 - patch18 * 0.75);
            vec3 heatherCol = mix(tSrgb(vec3(0.34, 0.28, 0.35)), tSrgb(vec3(0.47, 0.40, 0.22)), smoothstep(0.40, 0.76, nFine));
            albedo = mix(albedo, mix(albedo, heatherCol, 0.52), openMeadow * heatherMask * 0.64);

            // C. Exposed Tuscan limestone scree & outcrop veins on steeper foothill slopes (wn.y < 0.82)
            float steepFoothill = smoothstep(0.83, 0.66, wn.y) * (1.0 - cliffMask);
            if (steepFoothill > 0.001) {
              float veinRaw = 1.0 - abs(tNoise((T_ROT * xz) / 13.5 + vec2(patch18 * 1.35)) * 2.0 - 1.0);
              float screeMask = clearingZone * steepFoothill * smoothstep(0.40, 0.75, veinRaw * 0.64 + patch18 * 0.36);
              if (screeMask > 0.001) {
                vec4 screeAR = texture2D(uCliffAlbedoRough, (T_ROT * xz) * 0.34);
                vec4 screeNA = texture2D(uCliffNormalAO, (T_ROT * xz) * 0.34);
                vec3 screeCol = screeAR.rgb * mix(vec3(0.94, 0.90, 0.84), vec3(1.14, 1.08, 0.98), nFine);
                albedo = mix(albedo, screeCol, screeMask * 0.82);
                customRoughness = mix(customRoughness, clamp(screeAR.a, 0.68, 0.93), screeMask * 0.75);
                customAO = mix(customAO, customAO * (0.68 + 0.32 * screeNA.a), screeMask * 0.80);
                vec2 scN = T_ROT_INV * (screeNA.xy * 2.0 - 1.0);
                surfaceWorldN = normalize(mix(surfaceWorldN, applyPlanarWorldNormal(surfaceWorldN, scN, 0.75), screeMask * 0.78));
              }
            }
          }

          // Mottled Mediterranean dark pine-forest & maquis shrub canopy texture on mid-elevation foothills (h < 78m)
          vec3 maquisDark = tSrgb(vec3(0.11, 0.18, 0.09));
          albedo = mix(albedo, maquisDark, distReliefWeight * forestBelt * treeClumps * 0.62);
          customAO *= mix(1.0, 0.72 + 0.28 * r0, distReliefWeight * 0.75);
        }

        // ====================================================================
        // 7. Photorealistic Slope- & Gully-Aware Alpine Snow (y > 75m ONLY!)
        // ====================================================================
        // Accumulates ONLY in carved couloirs/gullies and fractured rock shelves, NEVER smooth white paint!
        if (h > 72.0) {
          float gullyConcavity = vTerrainExtra.y;
          float cragNoise = tFbm(xz * 0.085) * 0.65 + tFbm(xz * 0.26) * 0.35;
          float altSnow = smoothstep(82.0, 142.0, h + gullyConcavity * 22.0 + (cragNoise - 0.5) * 28.0);
          // Use perturbed meso-crag normal surfaceWorldN.y so steep micro-ridges stay stark dark Dolomite rock!
          float slopeThreshold = 0.66 + (cragNoise - 0.5) * 0.22 - clamp(gullyConcavity, -0.35, 0.55) * 0.28;
          float snowMask = clamp(altSnow * smoothstep(slopeThreshold - 0.06, slopeThreshold + 0.08, surfaceWorldN.y), 0.0, 1.0);

          if (snowMask > 0.001) {
            vec3 snowShadow = tSrgb(vec3(0.66, 0.76, 0.90));
            vec3 snowSun    = tSrgb(vec3(0.95, 0.93, 0.89));
            float sunHit = clamp(dot(surfaceWorldN, uSunDir) * 0.5 + 0.5, 0.0, 1.0);
            vec3 snowCol = mix(snowShadow, snowSun, sunHit) * (0.92 + 0.12 * nFine);

            albedo = mix(albedo, snowCol, snowMask);
            customRoughness = mix(customRoughness, 0.56, snowMask);
            customAO = mix(customAO, 0.95, snowMask);
          }
        }

        diffuseColor.rgb *= albedo;
        tCustomRoughness = customRoughness;
        tCustomAO = customAO;
        tMacroSunShadowFactor = computeMacroHorizonSunVis(vWorldPos, uSunDir, uNightFactor);
        tFinalWorldNormal = surfaceWorldN;`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = tCustomRoughness;`
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        normal = normalize((viewMatrix * vec4(tFinalWorldNormal, 0.0)).xyz);`
      )
      .replace(
        '#include <lights_fragment_begin>',
        THREE.ShaderChunk.lights_fragment_begin.replace(
          'getDirectionalLightInfo( directionalLight, directLight );',
          `getDirectionalLightInfo( directionalLight, directLight );
          if (dot(normalize((vec4(directionalLight.direction, 0.0) * viewMatrix).xyz), uSunDir) > 0.25) {
            directLight.color *= tMacroSunShadowFactor;
          }`
        )
      )
      .replace(
        '#include <aomap_fragment>',
        `#include <aomap_fragment>
        reflectedLight.indirectDiffuse *= tCustomAO;
        reflectedLight.directDiffuse *= mix(1.0, tCustomAO, 0.55);
        reflectedLight.indirectSpecular *= tCustomAO;`
      )
      .replace(
        '#include <opaque_fragment>',
        `vec3 viewVec = vWorldPos - cameraPosition;
        float camDist = length(viewVec);
        vec3 viewDir = viewVec / max(camDist, 0.001);

        // Warm rose-gold Alpenglow on high sunlit Alpine granite & snow peaks (y > 85m, occluded cleanly in mountain shadow)
        float peakGlow = smoothstep(82.0, 165.0, vWorldPos.y) * max(dot(normalize(vWorldNormal), uSunDir), 0.0) * tMacroSunShadowFactor;
        outgoingLight += uSunColor * vec3(1.12, 0.74, 0.64) * peakGlow * 0.20 * uSunsetFactor * (1.0 - uNightFactor);

        // 1. Low-altitude golden valley & waterfall gorge mist
        float lowHeight = 1.0 - smoothstep(-1.0, 20.0, vWorldPos.y);
        float distFade = smoothstep(24.0, 165.0, camDist);
        float gorgeBoost = 1.0 + 0.65 * (1.0 - smoothstep(10.0, 32.0, length(vWorldPos.xz - vec2(-74.0, -36.0))));
        float valleyMist = clamp(lowHeight * distFade * (0.12 + 0.40 * uMistLevel) * gorgeBoost, 0.0, 0.58);
        float mistSunScatter = pow(max(dot(viewDir, uSunDir), 0.0), 4.0) * (1.0 - uNightFactor);
        vec3 mistTint = mix(uFogColor, uSunColor * 1.12, mistSunScatter * (0.35 + 0.45 * uSunsetFactor));
        outgoingLight = mix(outgoingLight, mistTint, valleyMist);

        // 2. Physical Blue-Gold Rayleigh Aerial Perspective across distant Foothills & Alpine Ranges (160m..780m)
        float aerialDepth = smoothstep(145.0, 760.0, camDist) * (1.0 - exp(-camDist * 0.0022));
        float sunForward = pow(max(dot(viewDir, uSunDir), 0.0), 2.4) * (1.0 - uNightFactor);
        // Cool Rayleigh sky-blue scatter in shadow azimuths warming into golden-amber Mie haze toward the sun
        vec3 rayleighBlue = mix(vec3(0.30, 0.40, 0.58), uFogColor * vec3(0.78, 0.86, 1.08), 0.55);
        rayleighBlue = mix(rayleighBlue, vec3(0.05, 0.08, 0.16), uNightFactor * 0.82);
        vec3 aerialColor = mix(rayleighBlue, mix(uFogColor, uSunColor * 1.05, 0.42), sunForward * (0.45 + 0.45 * uSunsetFactor) + 0.22 * uSunsetFactor);
        // High peaks remain crisper in thin upper mountain air than low foothill bases
        float altClarity = 1.0 - 0.34 * smoothstep(90.0, 240.0, vWorldPos.y);
        outgoingLight = mix(outgoingLight, aerialColor, clamp(aerialDepth * altClarity * 0.68, 0.0, 0.66));

        #include <opaque_fragment>`
      );
  };

  const terrainMesh = new THREE.Mesh(geometry, material);
  terrainMesh.name = 'ArcadiaTerrain';
  terrainMesh.receiveShadow = true;
  terrainMesh.castShadow = true;
  scene.add(terrainMesh);

  const { boulders, boulderMat } = createCliffBoulders(scene, uniforms);
  const cobbles = createFieldCobbles(scene, boulderMat);

  function update(skyState, elapsed = 0, mistLevel = 0.35) {
    uniforms.uTime.value = elapsed;
    uniforms.uMistLevel.value = mistLevel;
    if (skyState) {
      if (skyState.sunDir) uniforms.uSunDir.value.copy(skyState.sunDir);
      if (skyState.sunColor) uniforms.uSunColor.value.copy(skyState.sunColor);
      if (skyState.horizonColor) uniforms.uFogColor.value.copy(skyState.horizonColor);
      if (typeof skyState.nightFactor === 'number') uniforms.uNightFactor.value = skyState.nightFactor;
      if (typeof skyState.sunsetFactor === 'number') uniforms.uSunsetFactor.value = skyState.sunsetFactor;
    }
  }

  return {
    mesh: terrainMesh,
    terrainMesh,
    boulders,
    cobbles,
    pbrMaps,
    update
  };
}
