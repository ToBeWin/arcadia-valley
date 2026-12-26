// Deterministic 2D value/gradient noise + FBM + SDF-sculpted Arcadia Valley terrain field.
// Every building, tree, vineyard terrace, bridge, road, horse, and sheep samples getHeight(x, z)
// so everything grounds to the millimeter with zero floating or clipping.
// Inner valley (r <= 100m) is 100% bit-identical; outer world (r = 100m..700m, WORLD_SIZE = 1400)
// expands into sweeping forested Tuscan foothills and distant razor-crisp eroded Alpine massifs.

export const WORLD_SIZE = 1400;
export const WATER_Y = 0.0;

function hash2(ix, iz) {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) * 1274126177;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

export function noise2D(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uz = fz * fz * (3.0 - 2.0 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

export function fbm(x, z, octaves = 5) {
  let val = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    val += amp * noise2D(x * freq, z * freq);
    norm += amp;
    freq *= 2.03;
    amp *= 0.49;
  }
  return val / norm;
}

export function ridgedFbm(x, z, octaves = 4) {
  let val = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    const n = 1.0 - Math.abs(noise2D(x * freq, z * freq) * 2.0 - 1.0);
    val += amp * n * n;
    norm += amp;
    freq *= 2.07;
    amp *= 0.48;
  }
  return val / norm;
}

// Musgrave-style rotated heterogeneous ridged multifractal + dendritic erosion gullies
// for distant razor-crisp Alpine / Dolomite mountain massifs (used only for r > 100m).
function erodedAlpineRelief(x, z) {
  // Large-scale tectonic domain warp so ridge spines curve organically like real faulted massifs
  const wx = (fbm(x * 0.0023 + 17.4, z * 0.0023 - 8.9, 3) - 0.5) * 92.0;
  const wz = (fbm(x * 0.0023 - 13.1, z * 0.0023 + 21.7, 3) - 0.5) * 92.0;

  let px = (x + wx) * 0.0044 + 3.7;
  let pz = (z + wz) * 0.0044 - 5.2;

  let sum = 0.0;
  let amp = 0.54;
  let weight = 1.0;
  let norm = 0.0;

  // 6 octave rotated sharp arête ridges with valley damping (smooth U-valleys, razor-sharp peaks)
  for (let i = 0; i < 6; i++) {
    const raw = noise2D(px, pz);
    let ridge = 1.0 - Math.abs(raw * 2.0 - 1.0);
    // Sharpen primary & secondary arête crests
    ridge = i < 3 ? Math.pow(ridge, 1.72) : ridge * ridge;
    const signal = ridge * weight;
    sum += signal * amp;
    norm += amp;

    // Heterogeneous erosion: damp high-frequency crags in low glacial troughs, keep full detail on peaks
    weight = Math.max(0.20, Math.min(1.0, ridge * 1.42));

    // 36.87° rotation per octave eliminates all X/Z bilinear grid alignment artifacts
    const nx = (px * 0.80 - pz * 0.60) * 2.06 + 7.13;
    const nz = (px * 0.60 + pz * 0.80) * 2.06 - 4.37;
    px = nx;
    pz = nz;
    amp *= 0.485;
  }

  const massif = sum / norm;

  // Secondary dendritic fluvial erosion chutes / couloirs carved into mid-slopes
  const gx = (x * 0.76 + z * 0.65) * 0.0145 + wx * 0.009;
  const gz = (-x * 0.65 + z * 0.76) * 0.0145 + wz * 0.009;
  const chuteA = 1.0 - Math.abs(noise2D(gx + 4.2, gz - 2.8) * 2.0 - 1.0);
  const chuteB = 1.0 - Math.abs(noise2D(gx * 2.15 - 6.7, gz * 2.15 + 3.4) * 2.0 - 1.0);
  const gullyDepth = (Math.pow(chuteA, 2.8) * 0.68 + Math.pow(chuteB, 2.6) * 0.32);

  // Carve gullies deepest on mid-elevation mountain flanks while preserving sharp peak summits
  const flankMask = smoothstep(0.14, 0.48, massif) * (1.0 - 0.45 * smoothstep(0.76, 0.96, massif));
  return Math.max(0.0, massif - gullyDepth * 0.16 * flankMask);
}

export function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

export function mix(a, b, t) {
  return a + (b - a) * t;
}

// Distance from point (px, pz) to line segment (ax, az)-(bx, bz)
export function distToSegment(px, pz, ax, az, bx, bz) {
  const dx = bx - ax;
  const dz = bz - az;
  const len2 = dx * dx + dz * dz;
  if (len2 < 1e-6) return Math.hypot(px - ax, pz - az);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (pz - az) * dz) / len2));
  return Math.hypot(px - (ax + t * dx), pz - (az + t * dz));
}

// Distance to polyline
export function distToPolyline(px, pz, pts) {
  let best = 1e9;
  for (let i = 0; i < pts.length - 1; i++) {
    const d = distToSegment(px, pz, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
    if (d < best) best = d;
  }
  return best;
}

// Core Paths & Waterways (shared by terrain shader, roads, cypress alley, bridges)
export const STREAM_INLET = [
  [-74, -36],
  [-62, -22],
  [-50, -12],
  [-38, -4],
  [-28, 2]
];

export const STREAM_OUTLET = [
  [20, 22],
  [34, 34],
  [48, 48],
  [66, 66],
  [84, 88]
];

export const MAIN_ROAD = [
  [48, 72],
  [32, 58],
  [14, 48],
  [-4, 46],
  [-22, 42],
  [-38, 30],
  [-44, 14],
  [-38, -4],
  [-30, -22],
  [-18, -36],
  [-8, -46]
];

export const ABBEY_PATH = [
  [20, 22],
  [30, 8],
  [38, -8],
  [48, -24],
  [58, -36]
];

export const PERGOLA_PATH = [
  [-10, 46],
  [-22, 42],
  [-35, 34]
];

// Signed distance to lake basin (< 0 inside lake)
export function lakeSDF(x, z) {
  // Organic kidney lake centered near (-4, 6) with eastern peninsula carved out for Belvedere at (24, 6)
  const w1 = (noise2D(x * 0.045 + 3.1, z * 0.045 - 1.7) - 0.5) * 9.0;
  const dx = (x + 5.0) / 33.0;
  const dz = (z - 7.0) / 23.0;
  let d = (Math.hypot(dx, dz) - 1.0) * 26.0 + w1;

  // Carve out the Belvedere peninsula protruding from the East at (24, 6)
  const penDist = Math.hypot((x - 24.5) / 11.5, (z - 6.0) / 8.5) - 1.0;
  d = Math.max(d, -penDist * 10.5);

  // Small western inlet cove near bridge
  const cove = Math.hypot((x + 31.0) / 10.0, (z - 0.0) / 8.0) - 1.0;
  d = Math.min(d, cove * 8.0);
  return d;
}

export function getWaterMask(x, z) {
  const ld = lakeSDF(x, z);
  const dIn = distToPolyline(x, z, STREAM_INLET) - 4.2;
  const dOut = distToPolyline(x, z, STREAM_OUTLET) - 3.6;
  const dPool = Math.hypot(x + 74, z + 36) - 8.5;
  const d = Math.min(ld, dIn, dOut, dPool);
  return 1.0 - smoothstep(-1.5, 2.5, d);
}

export function getRoadMask(x, z) {
  const d1 = distToPolyline(x, z, MAIN_ROAD);
  const d2 = distToPolyline(x, z, ABBEY_PATH);
  const d = Math.min(d1, d2);
  // Don't paint road underwater
  const w = getWaterMask(x, z);
  return (1.0 - smoothstep(1.9, 3.8, d)) * (1.0 - w);
}

export function getVineyardMask(x, z) {
  // South-West sunlit terraced hillside
  const cx = (x + 42) / 30;
  const cz = (z - 48) / 22;
  const d = Math.hypot(cx, cz);
  const inZone = 1.0 - smoothstep(0.65, 1.05, d);
  // Exclude winery villa pad
  const dVilla = Math.hypot(x + 52, z - 44);
  const villaClear = smoothstep(10.5, 14.5, dVilla);
  const roadClear = 1.0 - getRoadMask(x, z);
  return inZone * villaClear * roadClear;
}

export function getLavenderMask(x, z) {
  // Eastern slope between Abbey and Windmill
  const cx = (x - 62) / 22;
  const cz = (z + 6) / 22;
  const d = Math.hypot(cx, cz);
  const zone = 1.0 - smoothstep(0.65, 1.0, d);
  const clearAbbey = smoothstep(13, 18, Math.hypot(x - 58, z + 36));
  const clearWind = smoothstep(10, 15, Math.hypot(x - 76, z - 14));
  const roadClear = 1.0 - getRoadMask(x, z);
  return zone * clearAbbey * clearWind * roadClear;
}

export function getHeight(x, z) {
  const r = Math.hypot(x, z);

  // 1. Base rolling Tuscan valley hills
  const nBroad = fbm(x * 0.0085 + 11.3, z * 0.0085 + 4.7, 4);
  const nDetail = fbm(x * 0.032 - 5.2, z * 0.032 + 8.1, 3);
  let h = 2.4 + nBroad * 10.5 + (nDetail - 0.5) * 2.2;

  // Gently lift north/west/east slopes into an amphitheater bowl
  const bowl = smoothstep(32, 118, r) * 18.0;
  h += bowl;

  // 2. Outer Sweeping Tuscan Foothills (100..220m) & Distant Eroded Alpine Mountain Range (180..700m)
  // Strictly zero for r <= 100.0 so inner valley (r < 98m) is 100% bit-identical!
  if (r > 100.0) {
    const invR = 1.0 / r;
    const ux = x * invR;
    const uz = z * invR;

    // A. Rolling forested Tuscan foothills (r = 100m..230m, rising gently to ~35..64m)
    const footBlend = smoothstep(100.0, 225.0, r);
    const fWarpX = (fbm(x * 0.005 + 4.3, z * 0.005 - 7.1, 3) - 0.5) * 42.0;
    const fWarpZ = (fbm(x * 0.005 - 8.6, z * 0.005 + 3.9, 3) - 0.5) * 42.0;
    const footRoll = fbm((x + fWarpX) * 0.0082 + 2.1, (z + fWarpZ) * 0.0082 - 4.8, 4);
    const footSpurs = ridgedFbm((x * 0.80 - z * 0.60) * 0.011, (x * 0.60 + z * 0.80) * 0.011, 3);
    const foothillH = 12.0 + footRoll * 24.0 + footSpurs * 13.0;

    // B. Distant razor-crisp eroded Alpine / Dolomite massifs (r = 180m..680m, peaks 110m..265m)
    const preAlpine = smoothstep(178.0, 345.0, r);
    const highAlpine = smoothstep(265.0, 560.0, r);
    const alpineRelief = erodedAlpineRelief(x, z);

    // Grand northern crown behind Castle & Abbey (z < 0), plus dramatic East/West flanks
    const northCrown = 1.0 + 0.34 * smoothstep(55.0, -240.0, z);

    // U-shaped WNW Glacial Sun-Col Pass along Golden Sunset azimuth (-0.662, -0.749)
    // Lets low golden-hour sunlight pour cleanly over a 95..135m Alpine saddle pass onto Mirror Lake
    // while towering 220..265m cathedral peaks frame both sides of the sun & Castle!
    const sunColAlign = ux * -0.662 + uz * -0.749;
    const sunColSaddle = 1.0 - 0.44 * smoothstep(0.90, 0.992, sunColAlign);

    // Natural South-East river outlet valley pass along (0.690, 0.724) so the stream drains into a misty gorge
    const riverOutAlign = ux * 0.690 + uz * 0.724;
    const riverGorgePass = 1.0 - 0.62 * smoothstep(0.88, 0.992, riverOutAlign);

    const azimuthScale = northCrown * sunColSaddle * riverGorgePass;

    // Layered pre-Alpine ridges + soaring distant snow-veined summits (reaching ~110..265m at r = 240..650m)
    const mtnBase = preAlpine * (18.0 + alpineRelief * 78.0);
    const mtnPeaks = highAlpine * (14.0 + Math.pow(alpineRelief, 1.22) * 82.0);

    h += (footBlend * foothillH + mtnBase + mtnPeaks) * azimuthScale;
  }

  // 3. Dramatic Castle Cliff Promontory at (-8, -68), plateau top y = 22.0m
  {
    const dx = (x + 8) / 24.5;
    const dz = (z + 68) / 19.5;
    const dCastle = Math.hypot(dx, dz);
    const cliffNoise = (noise2D(x * 0.08, z * 0.08) - 0.5) * 0.18;
    const plateau = 1.0 - smoothstep(0.78, 1.38, dCastle + cliffNoise);
    h = mix(h, 22.0, plateau);

    // Front castle promenade terrace at (-8, -43), y = 14.2m
    const dTerrace = Math.hypot((x + 8) / 14.0, (z + 43) / 7.5);
    const tBlend = 1.0 - smoothstep(0.65, 1.35, dTerrace);
    h = mix(h, 14.2, tBlend);
  }

  // 4. Waterfall Cliff & Gorge at (-78, -36)
  {
    // High rock cliff behind waterfall (-86, -42)
    const dCliff = Math.hypot((x + 88) / 18.0, (z + 44) / 18.0);
    const cliffMask = 1.0 - smoothstep(0.55, 1.25, dCliff);
    h = mix(h, 28.5, cliffMask);

    // Waterfall plunge pool at (-74, -36)
    const dPool = Math.hypot(x + 74, z + 36);
    const poolBlend = 1.0 - smoothstep(5.5, 13.5, dPool);
    h = mix(h, -1.8, poolBlend);
  }

  // 5. Monastery & Abbey Bell Tower Bluff at (58, -36), plateau y = 16.5m
  {
    const dAbbey = Math.hypot((x - 58) / 15.0, (z + 36) / 13.5);
    const aBlend = 1.0 - smoothstep(0.72, 1.35, dAbbey);
    h = mix(h, 16.5, aBlend);
  }

  // 6. Country Windmill Knoll at (76, 14), plateau y = 15.0m
  {
    const dWind = Math.hypot((x - 76) / 12.0, (z - 14) / 12.0);
    const wBlend = 1.0 - smoothstep(0.65, 1.4, dWind);
    h = mix(h, 15.0, wBlend);
  }

  // 7. Tuscan Winery Villa Pad at (-52, 44), plateau y = 10.5m
  {
    const dVilla = Math.hypot((x + 52) / 11.5, (z - 44) / 10.5);
    const vBlend = 1.0 - smoothstep(0.7, 1.35, dVilla);
    h = mix(h, 10.5, vBlend);
  }

  // 8. South-West Vineyard Terracing (sculpted gentle steps!)
  {
    const vMask = getVineyardMask(x, z);
    if (vMask > 0.001) {
      // Smooth stepped elevation (step height ~ 2.2m)
      const stepH = 2.2;
      const s = h / stepH;
      const frac = s - Math.floor(s);
      const terraced = (Math.floor(s) + smoothstep(0.18, 0.82, frac)) * stepH;
      h = mix(h, terraced, vMask * 0.72);
    }
  }

  // 9. Pergola Promenade Pad along (-10, 46) -> (-35, 34), gentle flat ridge y ~ 6.6m
  {
    const dPerg = distToPolyline(x, z, PERGOLA_PATH);
    const pBlend = 1.0 - smoothstep(3.2, 7.5, dPerg);
    h = mix(h, 6.6, pBlend * 0.85);
  }

  // 10. Gentle Meadow flattening for Horses & Sheep at East-South (36, 32)
  {
    const dMeadow = Math.hypot((x - 36) / 22.0, (z - 32) / 18.0);
    const mBlend = 1.0 - smoothstep(0.5, 1.2, dMeadow);
    h = mix(h, 3.6 + (nBroad - 0.5) * 3.0, mBlend * 0.65);
  }

  // 11. Carve Central Mirror Lake & Streams
  {
    const ld = lakeSDF(x, z);
    if (ld < 14.0) {
      const bank = smoothstep(-7.5, 11.0, ld);
      const lakeBed = -3.8 + (nDetail - 0.5) * 0.8;
      // Blend smoothly from lake bed through shore (y=0) up to surrounding terrain
      const shoreHeight = mix(lakeBed, Math.max(h, 1.2), bank);
      const lakeWeight = 1.0 - smoothstep(3.0, 14.0, ld);
      h = mix(h, shoreHeight, lakeWeight);
    }

    // Belvedere Peninsula plateau at (24, 6), y = 2.15m
    const dBelv = Math.hypot((x - 24.0) / 8.5, (z - 6.0) / 6.8);
    const bBlend = 1.0 - smoothstep(0.62, 1.15, dBelv);
    h = mix(h, 2.15, bBlend);

    // Inlet & Outlet Streams
    const dIn = distToPolyline(x, z, STREAM_INLET);
    if (dIn < 9.5) {
      const sBlend = 1.0 - smoothstep(2.6, 9.2, dIn);
      // Stream rises slightly toward waterfall pool
      const tUp = smoothstep(-28, -74, x);
      const bedY = mix(-1.4, -0.4, tUp);
      h = mix(h, bedY, sBlend);
    }

    const dOut = distToPolyline(x, z, STREAM_OUTLET);
    if (dOut < 9.0) {
      const sBlend = 1.0 - smoothstep(2.2, 8.8, dOut);
      h = mix(h, -1.25, sBlend);
    }
  }

  return h;
}

export function getNormal(x, z) {
  const r = Math.hypot(x, z);
  // Keep exact e = 0.6 inside r <= 115m; widen smoothly on outer mountains to prevent sub-grid aliasing
  const e = r <= 115.0 ? 0.6 : 0.6 + smoothstep(115.0, 380.0, r) * 1.5;
  const hL = getHeight(x - e, z);
  const hR = getHeight(x + e, z);
  const hD = getHeight(x, z - e);
  const hU = getHeight(x, z + e);
  const nx = hL - hR;
  const ny = 2.0 * e;
  const nz = hD - hU;
  const inv = 1.0 / Math.hypot(nx, ny, nz);
  return { x: nx * inv, y: ny * inv, z: nz * inv };
}
