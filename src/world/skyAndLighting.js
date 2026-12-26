import * as THREE from 'three';

const DEG = Math.PI / 180;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function lerpColor(out, a, b, t) {
  return out.copy(a).lerp(b, clamp(t, 0, 1));
}

// Compute continuous 24h solar & lunar directions tailored to Arcadia Valley's
// northern-summer Tuscan orientation so Golden Hour (17.65h, ~17.5° solar elevation)
// illuminates the cliffside castle, aqueduct, and terraced hills with crisp high-DR
// 4000K sunlight while casting tack-sharp architectural shadows and pinpoint lake glints.
function computeCelestialDirs(hour, outSunDir, outMoonDir) {
  const h = ((hour % 24) + 24) % 24;
  const t = ((h - 12.0) / 24.0) * Math.PI * 2.0;

  const lat = 40.0 * DEG;
  const decl = 22.0 * DEG;

  const sinElev =
    Math.sin(lat) * Math.sin(decl) +
    Math.cos(lat) * Math.cos(decl) * Math.cos(t);

  const xRaw = -Math.cos(decl) * Math.sin(t);
  const zRaw =
    Math.sin(lat) * Math.cos(decl) * Math.cos(t) -
    Math.cos(lat) * Math.sin(decl);

  // Compass azimuth rotation (+0.60 rad) places 17.65h sun in the WNW upper-left sky
  const azRot = 0.60;
  const ca = Math.cos(azRot);
  const sa = Math.sin(azRot);
  const x = xRaw * ca - zRaw * sa;
  const z = xRaw * sa + zRaw * ca;

  outSunDir.set(x, sinElev, z).normalize();

  // Opposing lunar orbit for Starry Night (21h–04h)
  const moonT = t + Math.PI * 0.92;
  const moonElev = clamp(
    0.22 + 0.34 * Math.cos(moonT) - 0.12 * sinElev,
    -0.35,
    0.58
  );
  const mxRaw = -0.78 * Math.sin(moonT) + 0.25;
  const mzRaw = -0.65 * Math.cos(moonT) - 0.35;
  const mx = mxRaw * ca - mzRaw * sa;
  const mz = mxRaw * sa + mzRaw * ca;
  outMoonDir.set(mx, moonElev, mz).normalize();

  return sinElev;
}

// Shared physical atmospheric scattering (Nishita / Rayleigh + Mie + Ozone Chappuis band
// + Hillaire multi-scattering) and 3D procedural cumulus noise helpers
const SKY_PHYSICAL_GLSL = /* glsl */ `
const float PI_SKY = 3.141592653589793;
const float R_EARTH = 6360000.0;
const float H_ATMOS = 60000.0;

// Sea-level Rayleigh (1/lambda^4) and Stratospheric Ozone Chappuis absorption (1/m)
const vec3 BETA_RAYLEIGH = vec3(5.80e-6, 13.55e-6, 33.10e-6);
const vec3 BETA_OZONE    = vec3(1.45e-6, 3.80e-6, 0.14e-6);
const vec3 BETA_MIE_SCA  = vec3(3.60e-6, 2.85e-6, 2.15e-6);
const vec3 BETA_MIE_EXT  = vec3(4.05e-6, 3.25e-6, 2.50e-6);

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float hash13(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}

float vnoise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash12(i);
  float b = hash12(i + vec2(1.0, 0.0));
  float c = hash12(i + vec2(0.0, 1.0));
  float d = hash12(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float vnoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  vec3 u = f * f * (3.0 - 2.0 * f);

  float n000 = hash13(i);
  float n100 = hash13(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash13(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash13(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash13(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash13(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash13(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash13(i + vec3(1.0, 1.0, 1.0));

  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);

  float nxy0 = mix(nx00, nx10, u.y);
  float nxy1 = mix(nx01, nx11, u.y);
  return mix(nxy0, nxy1, u.z);
}

const mat2 CLOUD_ROT2 = mat2(0.80, -0.60, 0.60, 0.80);

float fbmWeather2(vec2 p) {
  float v = 0.0;
  float a = 0.54;
  for (int i = 0; i < 4; i++) {
    v += a * vnoise2(p);
    p = CLOUD_ROT2 * p * 2.03 + vec2(17.3, -11.9);
    a *= 0.48;
  }
  return v;
}

// Numerically stable ray-to-spherical-shell distance from observer at altitude alt0:
// Solves |ro + t * rd|^2 = (R_EARTH + shellAlt)^2 without R_EARTH^2 float32 cancellation.
float intersectShell(float alt0, float cosZenith, float shellAlt) {
  float r0 = R_EARTH + alt0;
  float b = r0 * cosZenith;
  float dh = shellAlt - alt0;
  float c = dh * (2.0 * R_EARTH + shellAlt + alt0);
  float disc = max(0.0, b * b + c);
  float root = sqrt(disc);
  return (b >= 0.0) ? (c / max(b + root, 1.0)) : (-b + root);
}

float hgPhase(float mu, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * PI_SKY * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

float cornetteShanksMie(float mu, float g) {
  float g2 = g * g;
  return (3.0 / (8.0 * PI_SKY)) * ((1.0 - g2) * (1.0 + mu * mu)) /
         ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}

// Analytical + 8-step Nishita Rayleigh-Mie-Ozone Sky Scattering
vec3 computeNishitaSky(vec3 dir, vec3 sunDir, vec3 moonDir, float sunsetFactor, float nightFactor, float mistLevel) {
  // Elevated Tuscan mountain valley (~550m ASL) avoids over-integrating flat-ocean whiteout
  float effY = max(dir.y, 0.082);
  vec3 rd = normalize(vec3(dir.x, effY, dir.z));

  float tMax = intersectShell(550.0, rd.y, H_ATMOS);
  float dt = tMax / 8.0;

  float odR = 0.0;
  float odM = 0.0;
  float odO = 0.0;

  vec3 sumR = vec3(0.0);
  vec3 sumM = vec3(0.0);
  vec3 sumMS = vec3(0.0);

  float sunAirScale = 1.0 + 0.76 * sunsetFactor;
  float mieMistBoost = (0.72 + 0.38 * sunsetFactor) * (1.0 + 0.42 * mistLevel);

  for (int i = 0; i < 8; i++) {
    float t = (float(i) + 0.5) * dt;
    vec3 pos = vec3(0.0, R_EARTH + 550.0, 0.0) + rd * t;
    float r = length(pos);
    float h = max(0.0, r - R_EARTH);

    float dR = exp(-h / 8000.0) * dt;
    float dM = exp(-h / 1200.0) * mieMistBoost * dt;
    float dO = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0) * dt;

    odR += dR * 0.5;
    odM += dM * 0.5;
    odO += dO * 0.5;

    vec3 localUp = pos / r;
    float sunCos = dot(localUp, sunDir);
    if (sunCos > -0.22) {
      float sMax = intersectShell(h, sunCos, H_ATMOS);
      float sdt = sMax * 0.25;
      float sOdR = 0.0;
      float sOdM = 0.0;
      float sOdO = 0.0;
      bool earthBlocked = false;

      for (int j = 0; j < 4; j++) {
        float st = (float(j) + 0.5) * sdt;
        vec3 sPos = pos + sunDir * st;
        float sh = length(sPos) - R_EARTH;
        if (sh < -180.0) {
          earthBlocked = true;
          break;
        }
        float shClamped = max(0.0, sh);
        sOdR += exp(-shClamped / 8000.0) * sdt;
        sOdM += exp(-shClamped / 1200.0) * mieMistBoost * sdt;
        sOdO += max(0.0, 1.0 - abs(shClamped - 25000.0) / 15000.0) * sdt;
      }

      if (!earthBlocked) {
        vec3 tauView = BETA_RAYLEIGH * odR + BETA_MIE_EXT * odM + BETA_OZONE * odO;
        vec3 tauSun  = (BETA_RAYLEIGH * sOdR + BETA_MIE_EXT * sOdM + BETA_OZONE * sOdO) * sunAirScale;
        vec3 atten   = exp(-(tauView + tauSun));

        sumR += dR * atten;
        sumM += dM * atten;

        // Hillaire 2nd-order isotropic multiple-scattering sky bounce
        float sunVisHigh = clamp((sunCos + 0.14) / 0.48, 0.0, 1.0);
        vec3 msTrans = exp(-tauView * 0.45) * exp(-tauSun * 0.25);
        sumMS += (dR * BETA_RAYLEIGH) * msTrans * (sunVisHigh * 0.012);
      }
    }

    odR += dR * 0.5;
    odM += dM * 0.5;
    odO += dO * 0.5;
  }

  float mu = dot(dir, sunDir);
  float phaseR = (3.0 / (16.0 * PI_SKY)) * (1.0 + mu * mu);
  float phaseM = cornetteShanksMie(mu, 0.76);

  const float SOLAR_IRRADIANCE = 13.6;
  vec3 rayleighTint = mix(vec3(0.76, 0.94, 1.32), vec3(0.92, 0.98, 1.14), sunsetFactor);
  vec3 sky = SOLAR_IRRADIANCE * (sumR * BETA_RAYLEIGH * phaseR * rayleighTint + sumM * BETA_MIE_SCA * phaseM + sumMS);

  // Subtle natural low-horizon optical band: warm burnished amber-apricot toward sun,
  // rich twilight cobalt-lavender on the anti-solar horizon (Belt of Venus)
  float hBand = exp(-max(dir.y, 0.0) * 9.2) * smoothstep(-0.18, 0.12, sunDir.y);
  vec2 dirXZ = dir.xz / max(length(dir.xz), 1e-4);
  vec2 sunXZ = sunDir.xz / max(length(sunDir.xz), 1e-4);
  float azDot = dot(dirXZ, sunXZ);
  float sunSide = pow(clamp(azDot * 0.5 + 0.5, 0.0, 1.0), 1.75);
  float antiSide = pow(clamp(-azDot * 0.5 + 0.5, 0.0, 1.0), 1.4);

  vec3 paleChampagne = mix(vec3(0.52, 0.64, 0.80), vec3(1.22, 0.68, 0.31), sunsetFactor);
  vec3 coolLavender  = mix(vec3(0.38, 0.54, 0.78), vec3(0.24, 0.35, 0.58), sunsetFactor);
  vec3 horizScat = mix(coolLavender * (0.80 + 0.20 * antiSide), paleChampagne, sunSide);
  float hBlend = hBand * (0.20 + 0.48 * sunsetFactor);
  sky = mix(sky, horizScat, clamp(hBlend, 0.0, 0.68));

  // Lunar Rayleigh + Mie night sky scattering & subtle upper-atmosphere airglow
  if (nightFactor > 0.001) {
    float moonMu = max(dot(dir, moonDir), 0.0);
    float moonUp = smoothstep(-0.08, 0.22, moonDir.y);
    vec3 nightZenith = vec3(0.0024, 0.0052, 0.0145);
    vec3 nightHorizon = vec3(0.0075, 0.0135, 0.0280);
    vec3 nightBase = mix(nightHorizon, nightZenith, pow(clamp(max(dir.y, 0.0), 0.0, 1.0), 0.65));
    vec3 moonScatter = vec3(0.022, 0.036, 0.068) * (0.25 + 0.75 * pow(moonMu, 4.0)) * moonUp;
    sky += (nightBase + moonScatter) * nightFactor;
  }

  return max(sky, vec3(0.0));
}
`;

const SKY_VERT = /* glsl */ `
varying vec3 vWorldDir;

void main() {
  vWorldDir = normalize(position);
  // Center the 1800m sky dome on active cameraPosition (works identically for main camera,
  // planar reflection mirrorCamera, and PMREM cubemap bake) and clamp depth to far plane
  // so it never clips regardless of camera.far.
  vec4 clipPos = projectionMatrix * viewMatrix * vec4(cameraPosition + position, 1.0);
  gl_Position = clipPos.xyww;
  gl_Position.z = clipPos.w * 0.99995;
}
`;

const SKY_FRAG = /* glsl */ `
uniform vec3 uSunDir;
uniform vec3 uMoonDir;
uniform vec3 uGroundHazeColor;
uniform vec3 uFogColor;
uniform float uTime;
uniform float uWindOffset;
uniform float uNightFactor;
uniform float uSunsetFactor;
uniform float uSunElev;
uniform float uMistLevel;

varying vec3 vWorldDir;

${SKY_PHYSICAL_GLSL}

const float CLOUD_BOT = 440.0;
const float CLOUD_TOP = 1180.0;
const float CLOUD_THICK = 740.0;

// True 3D 5-Octave Procedural Cumulus Density Function:
// Flat condensation bases + razor-crisp convective cauliflower billow domes + fine fibrous rim wisps
float sampleCloudDensity(vec3 pos, float hFrac, vec2 windDrift, bool cheapShadow) {
  if (hFrac <= 0.0 || hFrac >= 1.0) return 0.0;

  vec2 macroUV = (pos.xz + vec2(1740.0, 860.0) + windDrift * 0.55) * 0.00124;
  float w1 = fbmWeather2(macroUV);
  float w2 = vnoise2(macroUV * 2.65 + vec2(6.1, -4.3));
  // Fair-weather Mediterranean cumulus clusters (~30% airy sculpted cauliflower puffs framing deep azure sky!)
  float coverage = smoothstep(0.51, 0.80, w1 * 0.60 + w2 * 0.40);
  if (coverage < 0.004) return 0.0;

  // Upper-level Tuscan wind shear leans cumulus tops gently downwind
  vec3 q = pos + vec3(windDrift.x + hFrac * 65.0, 0.0, windDrift.y + hFrac * 28.0);

  // Macro 3D Convective Cauliflower Turret Domes (~720m & ~310m billows) break up large cloud cones into clustered rounded heads!
  float m0 = vnoise3(q * 0.00138 + vec3(2.7, -1.9, 4.3));
  float dome0 = 1.0 - abs(m0 * 2.0 - 1.0);
  float m1 = vnoise3(q * 0.00285 - vec3(6.4, 3.1, -5.8));
  float dome1 = 1.0 - abs(m1 * 2.0 - 1.0);
  float macroTurret = mix(m0, dome0, 0.78) * 0.60 + mix(m1, dome1, 0.80) * 0.40;

  // Modulate towerTop directly by 3D convective domes so silhouettes form clustered cauliflower turrets instead of smooth cones
  float baseTower = mix(0.32, 0.96, smoothstep(0.08, 0.88, coverage));
  float towerTop = clamp(baseTower * mix(0.52, 1.08, smoothstep(0.18, 0.88, macroTurret)), 0.16, 1.0);
  if (hFrac >= towerTop) return 0.0;

  // Flat condensation base + multi-lobed rounded cumulus dome top
  float baseProfile = smoothstep(0.0, 0.13, hFrac);
  float topProfile  = 1.0 - smoothstep(towerTop * 0.44, towerTop, hFrac);
  float anvilBulge  = 1.0 + 0.14 * smoothstep(0.36, 0.78, hFrac);
  float shape = coverage * baseProfile * topProfile * anvilBulge;
  if (shape < 0.004) return 0.0;

  vec3 p3 = q * 0.0052;

  // Multi-octave convective spherical cauliflower florets
  float n1 = vnoise3(p3);
  float b1 = 1.0 - abs(n1 * 2.0 - 1.0);
  float detail = macroTurret * 0.34 + mix(n1, b1, 0.72) * 0.30;

  float n2 = vnoise3(p3 * 2.22 + vec3(13.7, -7.4, 5.1));
  float b2 = 1.0 - abs(n2 * 2.0 - 1.0);
  detail += mix(n2, b2, 0.76) * 0.18;

  // Secondary turret florets (included in self-shadow march for sculptural dome relief)
  float n3 = vnoise3(p3 * 4.65 - vec3(4.2, 9.8, -11.3));
  float b3 = 1.0 - abs(n3 * 2.0 - 1.0);
  detail += mix(n3, b3, 0.78) * 0.10;

  if (!cheapShadow) {
    // Fine wispy fibrous fringe & razor-crisp cauliflower rim erosion
    float n4 = vnoise3(p3 * 9.40 + vec3(7.9, 15.3, -6.4));
    float b4 = 1.0 - abs(n4 * 2.0 - 1.0);
    float n5 = vnoise3(p3 * 19.00 - vec3(11.4, -5.7, 9.2));
    detail += mix(n4, b4, 0.58) * 0.052 + n5 * 0.028;
  } else {
    detail += 0.044;
  }

  // Deep cauliflower cleft carving in upper towers preserves crisp billow florets & delicate silver-lined fringes
  float erosion = (1.0 - detail) * mix(0.42, 0.96, smoothstep(0.05, 0.85, hFrac));
  float rawD = clamp((shape - erosion * 0.74) / max(1.0 - erosion * 0.50, 0.18), 0.0, 1.0);
  float crispD = smoothstep(0.03, 0.68, rawD);
  return crispD * (0.34 + 0.66 * crispD) * 0.0052;
}

void main() {
  vec3 dir = normalize(vWorldDir);
  float y = dir.y;
  float yPos = max(y, 0.0);

  // 1. Physical Nishita / Rayleigh-Mie-Ozone Atmospheric Sky
  vec3 sky = computeNishitaSky(dir, uSunDir, uMoonDir, uSunsetFactor, uNightFactor, uMistLevel);
  vec3 horizonSkyRef = computeNishitaSky(normalize(vec3(dir.x, 0.02, dir.z) + vec3(1e-5, 0.0, 0.0)), uSunDir, uMoonDir, uSunsetFactor, uNightFactor, uMistLevel);

  // Lower hemisphere blends cleanly into valley ground bounce & haze (zero reflection seam)
  if (y < 0.02) {
    float belowH = smoothstep(0.02, -0.16, y);
    vec3 lowerHaze = mix(uFogColor, uGroundHazeColor, smoothstep(-0.02, -0.25, y));
    sky = mix(sky, lowerHaze, belowH);
  }

  // 2. High-DR Crisp Physical Solar Disc & Tight Circumsolar Corona
  float sunDot = dot(dir, uSunDir);
  float sunVis = smoothstep(-0.04, 0.03, uSunElev) * smoothstep(-0.015, 0.025, y);
  if (sunVis > 0.001 && sunDot > 0.96) {
    float corona = pow(max(sunDot, 0.0), 380.0) * 1.65;
    float sunDisc = smoothstep(0.99945, 0.99978, sunDot);
    // 4000K crisp warm-white solar disc at 17.65h -> 5600K pure white at noon -> 2800K amber at low horizon
    vec3 discCol = mix(vec3(6.5, 3.6, 1.6), vec3(11.0, 9.8, 8.2), smoothstep(0.04, 0.34, uSunElev));
    vec3 coronaCol = mix(vec3(1.25, 0.78, 0.42), vec3(1.35, 1.22, 1.02), smoothstep(0.06, 0.42, uSunElev));
    sky += coronaCol * corona * sunVis;
    sky = mix(sky, discCol, sunDisc * sunVis);
  }

  // 3. Delicate Crescent Moon & Silvery Halo (Twilight & Starry Night)
  float moonVis = smoothstep(0.10, 0.78, uNightFactor) * smoothstep(-0.04, 0.08, uMoonDir.y) * smoothstep(-0.01, 0.04, y);
  if (moonVis > 0.001) {
    float moonDot = dot(dir, uMoonDir);
    float moonHalo = pow(max(moonDot, 0.0), 28.0) * 0.12 + pow(max(moonDot, 0.0), 200.0) * 0.28;
    sky += vec3(0.32, 0.45, 0.70) * moonHalo * moonVis;

    if (moonDot > 0.998) {
      vec3 mUp = abs(uMoonDir.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
      vec3 mRight = normalize(cross(mUp, uMoonDir));
      vec3 mOrthoUp = cross(uMoonDir, mRight);
      vec2 mLocal = vec2(dot(dir, mRight), dot(dir, mOrthoUp));
      float mRadius = 0.021;
      float dMain = length(mLocal);
      float mainMask = 1.0 - smoothstep(mRadius * 0.92, mRadius * 1.02, dMain);
      float dShadow = length(mLocal - vec2(mRadius * 0.46, mRadius * 0.16));
      float shadowCut = smoothstep(mRadius * 0.80, mRadius * 0.95, dShadow);
      float crescent = mainMask * shadowCut;
      float earthshine = mainMask * (1.0 - shadowCut) * 0.045;
      sky += vec3(1.65, 1.75, 1.98) * crescent * moonVis;
      sky += vec3(0.20, 0.28, 0.44) * earthshine * moonVis;
    }
  }

  // 4. Pinpoint Twinkling Starfield + Diagonal Milky Way Galactic Band & Micro-Star Shimmer
  float starVis = smoothstep(0.30, 0.90, uNightFactor) * smoothstep(0.04, 0.22, yPos);
  vec3 starLight = vec3(0.0);
  if (starVis > 0.001) {
    // Tilted Galactic Plane arching diagonally from WNW Alpine peaks over Castle spires toward NNE
    const vec3 gNormal = vec3(-0.3123475, 0.8765915, 0.3659625);
    const vec3 gAxisX  = vec3( 0.9467190, 0.3204970, 0.0316975);
    const vec3 gAxisZ  = vec3(-0.0802005, 0.3586720, -0.9300120);

    float galLat = dot(dir, gNormal);
    float galLon = atan(dot(dir, gAxisZ), dot(dir, gAxisX));
    vec2 galUV = vec2(galLon * 1.65, galLat * 5.2);

    // Broad galactic star-cloud glow + Cygnus/Sagittarius core brightening + Great Rift dark dust lanes
    float mwCore = exp(-galLat * galLat * 26.0);
    float mwHalo = exp(-galLat * galLat * 6.5);
    float mwCloud1 = fbmWeather2(galUV * 1.35 + vec2(4.2, -1.8));
    float mwCloud2 = fbmWeather2(galUV * 3.10 - vec2(7.6, 3.4));
    float coreBulge = 0.65 + 0.55 * smoothstep(-0.3, 0.85, cos(galLon - 0.55));

    float riftWarp = (mwCloud1 - 0.5) * 0.075;
    float riftProfile = exp(-pow((galLat + riftWarp) * 21.0, 2.0));
    float riftDetail = smoothstep(0.36, 0.74, fbmWeather2(vec2(galLon * 3.8 + 2.1, galLat * 18.0 - 4.3)));
    float dustRift = clamp(riftProfile * riftDetail * 0.82, 0.0, 0.80);

    float starCloudLum = (mwCore * smoothstep(0.26, 0.82, mwCloud1 * 0.65 + mwCloud2 * 0.35) * 1.15
                        + mwHalo * smoothstep(0.32, 0.84, mwCloud1) * 0.36) * coreBulge;
    starCloudLum *= (1.0 - dustRift);

    vec3 mwInnerCol = mix(vec3(0.062, 0.078, 0.125), vec3(0.115, 0.102, 0.098), mwCore * mwCloud2);
    vec3 mwOuterCol = vec3(0.032, 0.052, 0.102);
    starLight += mix(mwOuterCol, mwInnerCol, mwCore) * starCloudLum;

    // Tier A: Bright primary navigational stars with warm/cool blackbody temperatures
    vec3 pA = dir * 145.0;
    vec3 cA = floor(pA);
    vec3 fA = fract(pA) - 0.5;
    float rndA = hash13(cA);
    if (rndA > 0.970) {
      vec3 jitter = vec3(
        hash13(cA + 11.7) - 0.5,
        hash13(cA + 27.3) - 0.5,
        hash13(cA + 43.1) - 0.5
      ) * 0.55;
      float dist = length(fA - jitter);
      float core = smoothstep(0.20, 0.015, dist);
      float twinkle = 0.70 + 0.30 * sin(uTime * (1.8 + fract(rndA * 91.3) * 3.0) + rndA * 62.83);
      float temp = hash13(cA + 71.9);
      vec3 starCol = mix(vec3(0.74, 0.85, 1.0), vec3(1.0, 0.91, 0.76), temp);
      starLight += starCol * core * twinkle * (0.78 + 0.88 * fract(rndA * 37.0));
    }

    // Tier B: Mid-magnitude constellation field stars (enriched toward Milky Way plane)
    vec3 pB = dir * 255.0;
    vec3 cB = floor(pB);
    vec3 fB = fract(pB) - 0.5;
    float rndB = hash13(cB + 101.3);
    if (rndB > mix(0.952, 0.912, mwCore)) {
      float coreB = smoothstep(0.22, 0.03, length(fB));
      float twinkleB = 0.74 + 0.26 * sin(uTime * 2.5 + rndB * 47.0);
      starLight += vec3(0.82, 0.89, 1.0) * coreB * twinkleB * 0.36;
    }

    // Tier C: Dense fine galactic diamond-dust micro-star shimmer concentrated along Milky Way band
    vec3 pC = dir * 420.0;
    vec3 cC = floor(pC);
    vec3 fC = fract(pC) - 0.5;
    float rndC = hash13(cC + 217.9);
    float microThresh = mix(0.968, 0.845, mwCore * (1.0 - dustRift * 0.65));
    if (rndC > microThresh) {
      vec3 jitC = vec3(hash13(cC + 5.3) - 0.5, hash13(cC + 19.1) - 0.5, hash13(cC + 31.7) - 0.5) * 0.45;
      float coreC = smoothstep(0.21, 0.025, length(fC - jitC));
      float shimmerC = 0.76 + 0.24 * sin(uTime * (2.8 + fract(rndC * 53.0) * 2.4) + rndC * 39.7);
      vec3 microCol = mix(vec3(0.76, 0.86, 1.0), vec3(1.0, 0.92, 0.80), fract(rndC * 83.1));
      starLight += microCol * coreC * shimmerC * (0.16 + 0.22 * mwCore) * (1.0 - dustRift * 0.55);
    }

    sky += starLight * starVis;
  }

  // 4b. High-Altitude (alt = 5800m) Wind-Swept Fibrous Ice-Crystal Cirrus Streak Layer
  if (y > 0.018) {
    float tCirrus = intersectShell(0.0, y, 5800.0);
    if (tCirrus < 52000.0) {
      vec3 cPos = dir * tCirrus;
      vec2 cWind = vec2(uWindOffset * 24.0, uWindOffset * 10.0);
      vec2 cUV = (cPos.xz + cWind) * 0.000135;

      // Anisotropic wind-sheared mares'-tail ice crystal filaments
      float cWarp = fbmWeather2(cUV * 0.85 + vec2(3.4, -2.1));
      vec2 streakUV = mat2(0.88, -0.47, 0.47, 0.88) * cUV;
      streakUV += vec2(cWarp * 1.35, (vnoise2(cUV * 2.2) - 0.5) * 0.30);

      float macroPatch = smoothstep(0.47, 0.82, fbmWeather2(cUV * 0.62 + vec2(-5.2, 8.7)));
      float fib1 = vnoise2(vec2(streakUV.x * 2.6, streakUV.y * 16.5));
      float fib2 = vnoise2(vec2(streakUV.x * 5.8 + 4.1, streakUV.y * 34.0 - cWarp * 3.2));
      float wisps = smoothstep(0.42, 0.88, fib1 * 0.60 + fib2 * 0.40) * macroPatch;
      float cirrusFade = smoothstep(0.018, 0.13, y) * exp(-tCirrus * 0.000026);
      float cirrusAlpha = clamp(wisps * cirrusFade * 0.40, 0.0, 0.36);

      if (cirrusAlpha > 0.002) {
        float cSunMu = dot(dir, uSunDir);
        float iceForward = 0.22 + 0.85 * pow(max(cSunMu, 0.0), 6.0);
        vec3 cirrusDay = vec3(1.22, 1.25, 1.30) + vec3(0.42) * iceForward;
        vec3 cirrusSunset = mix(vec3(1.30, 0.76, 0.46), vec3(1.85, 1.22, 0.70), clamp(cSunMu * 0.5 + 0.5, 0.0, 1.0))
                          + vec3(0.68, 0.44, 0.22) * iceForward;
        vec3 cirrusNight = vec3(0.015, 0.024, 0.046) + vec3(0.028, 0.042, 0.074) * pow(max(dot(dir, uMoonDir), 0.0), 5.0);

        vec3 cirrusCol = mix(cirrusDay, cirrusSunset, uSunsetFactor);
        cirrusCol = mix(cirrusCol, cirrusNight, smoothstep(0.22, 0.85, uNightFactor));
        cirrusCol = mix(cirrusCol, horizonSkyRef, clamp(1.0 - exp(-tCirrus * 0.000028), 0.0, 0.82));
        sky = mix(sky, cirrusCol, cirrusAlpha);
      }
    }
  }

  // 5. True 3D Raymarched Volumetric Cumulus Cloud Layer (24 steps + 5-octave cauliflower domes)
  float cloudTransmittance = 1.0;
  vec3 cloudScattered = vec3(0.0);
  float weightedHitDist = 0.0;
  float weightSum = 0.0;

  if (y > 0.015) {
    float tBot = intersectShell(0.0, y, CLOUD_BOT);
    float tTop = intersectShell(0.0, y, CLOUD_TOP);
    float shellSpan = min(tTop - tBot, 8800.0);

    // Distant horizon cutoff beyond 18 km where clouds merge into atmospheric curvature
    if (tBot < 18000.0 && shellSpan > 10.0) {
      const int STEPS = 24;
      float dtStep = shellSpan / float(STEPS);

      // Interleaved Gradient Noise jitter eliminates layer slicing with zero grain
      float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
      vec2 windDrift = vec2(uWindOffset * 46.0, uWindOffset * 19.0);

      vec3 lightDir = normalize(mix(uSunDir, uMoonDir, smoothstep(0.45, 0.88, uNightFactor)));
      float cosTheta = dot(dir, lightDir);

      // Dual-lobe Henyey-Greenstein phase (g1 = 0.65 forward silver-lining, g2 = -0.28 crisp back-scatter)
      float phase1 = mix(hgPhase(cosTheta, 0.65), hgPhase(cosTheta, -0.28), 0.32);
      float phase2 = mix(phase1, 1.0 / (4.0 * PI_SKY), 0.64);

      // Photographic Direct Cloud Irradiance: pure bright cream-white in morning/midday, warm champagne-gold at sunset,
      // and delicate silvery-blue lunar irradiance at night so dark cloud silhouettes never outshine the Milky Way
      float dayWhiteMix = smoothstep(0.24, 0.50, uSunElev) * (1.0 - 0.65 * uSunsetFactor);
      vec3 goldenIrr = mix(vec3(3.35, 1.72, 0.86), vec3(3.92, 2.98, 1.98), smoothstep(0.04, 0.28, uSunElev));
      vec3 sunIrr = mix(goldenIrr, vec3(4.25, 4.18, 4.04), dayWhiteMix);
      float nightCloudMix = smoothstep(0.28, 0.86, uNightFactor);
      sunIrr = mix(sunIrr, vec3(0.022, 0.034, 0.062), nightCloudMix);

      // Crisp Rayleigh sky-blue ambient + luminous white-ivory multi-scattering bounce (clamped to subtle nocturnal indigo at night)
      vec3 dayAmbTop = mix(vec3(0.54, 0.68, 0.92), vec3(0.80, 0.93, 1.14), smoothstep(0.24, 0.54, uSunElev));
      vec3 dayAmbBelly = mix(vec3(0.30, 0.42, 0.64), vec3(0.45, 0.58, 0.80), smoothstep(0.24, 0.56, uSunElev))
                       + vec3(0.22, 0.13, 0.06) * uSunsetFactor * (1.0 - nightCloudMix);
      vec3 nightAmbClamp = vec3(0.010, 0.016, 0.030);
      vec3 ambientTop = mix(dayAmbTop, nightAmbClamp, nightCloudMix);
      vec3 ambientBelly = mix(dayAmbBelly, vec3(0.005, 0.008, 0.016), nightCloudMix);
      ambientTop = mix(ambientTop, min(ambientTop, nightAmbClamp), uNightFactor);
      ambientBelly = mix(ambientBelly, min(ambientBelly, nightAmbClamp), uNightFactor);

      for (int i = 0; i < STEPS; i++) {
        float t = tBot + (float(i) + ign) * dtStep;
        vec3 pos = dir * t;
        // Exact curved-earth altitude above sea level
        float rSq = pos.x * pos.x + pos.z * pos.z;
        float earthDrop = rSq / (2.0 * R_EARTH);
        float alt = pos.y + earthDrop;
        float hFrac = (alt - CLOUD_BOT) / CLOUD_THICK;

        float density = sampleCloudDensity(pos, hFrac, windDrift, false);
        if (density > 0.000015) {
          // 3-step volumetric self-shadow march toward sun/moon (calibrated to 0.0046/m multi-step extinction)
          vec3 sPos0 = pos + lightDir * 64.0;
          float sAlt0 = sPos0.y + (sPos0.x * sPos0.x + sPos0.z * sPos0.z) / (2.0 * R_EARTH);
          float tauSun = sampleCloudDensity(sPos0, (sAlt0 - CLOUD_BOT) / CLOUD_THICK, windDrift, true) * 225.0;

          vec3 sPos1 = pos + lightDir * 175.0;
          float sAlt1 = sPos1.y + (sPos1.x * sPos1.x + sPos1.z * sPos1.z) / (2.0 * R_EARTH);
          tauSun += sampleCloudDensity(sPos1, (sAlt1 - CLOUD_BOT) / CLOUD_THICK, windDrift, true) * 385.0;

          vec3 sPos2 = pos + lightDir * 340.0;
          float sAlt2 = sPos2.y + (sPos2.x * sPos2.x + sPos2.z * sPos2.z) / (2.0 * R_EARTH);
          tauSun += sampleCloudDensity(sPos2, (sAlt2 - CLOUD_BOT) / CLOUD_THICK, windDrift, true) * 470.0;

          // Beer-Lambert + Beer-Powder + sculptural internal self-shadowing across cauliflower crevices
          float beer1 = exp(-tauSun * 1.15);
          float beer2 = exp(-tauSun * 0.34) * 0.72;
          float beerMS = exp(-tauSun * 0.085) * (0.08 + 0.14 * smoothstep(0.18, 0.90, hFrac));
          float forwardGlow = pow(max(cosTheta, 0.0), 6.0) * exp(-tauSun * 0.22) * 0.95;
          float powder = 1.0 - exp(-density * 720.0);
          float powderMix = mix(1.0, 0.56 + 0.78 * powder, 1.0 - 0.65 * max(cosTheta, 0.0));

          vec3 directScat = sunIrr * (beer1 * phase1 * powderMix * 5.25 + beer2 * phase2 * 2.95 + beerMS + forwardGlow);
          vec3 skyAmb = mix(ambientBelly, ambientTop, smoothstep(0.08, 0.88, hFrac));
          skyAmb *= mix(0.54, 1.0, exp(-tauSun * 0.34));

          vec3 stepRadiance = directScat + skyAmb;

          // Analytic energy-conserving step integration
          float stepExt = density;
          float stepTrans = exp(-stepExt * dtStep);
          float weight = cloudTransmittance * (1.0 - stepTrans);

          cloudScattered += cloudTransmittance * stepRadiance * (1.0 - stepTrans);
          weightedHitDist += t * weight;
          weightSum += weight;
          cloudTransmittance *= stepTrans;

          if (cloudTransmittance < 0.012) {
            cloudTransmittance = 0.0;
            break;
          }
        }
      }
    }
  }

  // Apply physical Rayleigh aerial perspective to distant horizon clouds
  float cloudAlpha = 1.0 - cloudTransmittance;
  if (cloudAlpha > 0.001) {
    float avgDist = weightedHitDist / max(weightSum, 1e-5);
    float aerialFade = 1.0 - exp(-avgDist * (0.000036 + uMistLevel * 0.000028));
    // Un-premultiply, blend distant cloud into atmospheric horizon sky, and composite cleanly
    vec3 cloudUnpremult = cloudScattered / max(cloudAlpha, 1e-4);
    cloudUnpremult = mix(cloudUnpremult, horizonSkyRef, clamp(aerialFade, 0.0, 0.86));
    // Soft horizon rim dissolve right above mountain silhouettes
    float horizonDissolve = smoothstep(0.015, 0.055, y);
    sky = mix(sky, cloudUnpremult, cloudAlpha * horizonDissolve);
  }

  // Subtle crystal-clear Rayleigh horizon haze continuity with scene.fog
  float mistBand = exp(-abs(y) * mix(26.0, 14.0, uMistLevel)) * (0.04 + 0.14 * uMistLevel);
  sky = mix(sky, uFogColor, clamp(mistBand, 0.0, 0.24));

  gl_FragColor = vec4(sky, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// Physical linear-HDR Nishita sky shader for PMREMGenerator IBL baking
const ENV_SKY_FRAG = /* glsl */ `
uniform vec3 uSunDir;
uniform vec3 uMoonDir;
uniform vec3 uGroundHazeColor;
uniform float uSunsetFactor;
uniform float uNightFactor;
uniform float uMistLevel;

varying vec3 vWorldDir;

${SKY_PHYSICAL_GLSL}

void main() {
  vec3 dir = normalize(vWorldDir);
  vec3 sky = computeNishitaSky(dir, uSunDir, uMoonDir, uSunsetFactor, uNightFactor, uMistLevel);

  // Subtle soft sun corona for crisp PBR specular highlights on marble, bronze & wet pebbles
  float sunDot = max(dot(dir, uSunDir), 0.0);
  float sunUp = smoothstep(-0.04, 0.10, uSunDir.y);
  sky += vec3(1.3, 1.08, 0.82) * pow(sunDot, 48.0) * 1.15 * sunUp;

  // Natural Tuscan valley limestone & emerald meadow bounce on lower IBL hemisphere
  vec3 groundCol = uGroundHazeColor * mix(0.48, 0.08, uNightFactor);
  sky = mix(sky, groundCol, smoothstep(0.04, -0.24, dir.y));

  gl_FragColor = vec4(sky, 1.0);
}
`;

// Photographic Physical Color Palettes across 24h (sRGB hex converted to linear by THREE.Color):
// Golden Hour (17.65h) uses crisp 4000K high-DR direct sunlight (#ffe0b2) against cool clear
// Rayleigh sky-blue ambient shadows (#7ea6dc) and crystal-clear pale blue-gold haze (#d8bfa8)!
const PALETTE = {
  night: {
    zenith: new THREE.Color('#091328'),
    mid: new THREE.Color('#132444'),
    horizon: new THREE.Color('#0d1526'),
    fog: new THREE.Color('#0d1526'),
    sunGlow: new THREE.Color('#4a6696'),
    groundHaze: new THREE.Color('#10192b'),
    sunLight: new THREE.Color('#9bb8eb'),
    hemiSky: new THREE.Color('#324d7d'),
    hemiGround: new THREE.Color('#151b24'),
    fillLight: new THREE.Color('#4c6b9e')
  },
  dawn: {
    zenith: new THREE.Color('#214685'),
    mid: new THREE.Color('#6c96c8'),
    horizon: new THREE.Color('#d6c2b2'),
    fog: new THREE.Color('#d4c1b2'),
    sunGlow: new THREE.Color('#ffe2ba'),
    groundHaze: new THREE.Color('#8e8474'),
    sunLight: new THREE.Color('#ffdcb0'),
    hemiSky: new THREE.Color('#84aad8'),
    hemiGround: new THREE.Color('#58513f'),
    fillLight: new THREE.Color('#8eb0e0')
  },
  day: {
    zenith: new THREE.Color('#1d4f9c'),
    mid: new THREE.Color('#588fd0'),
    horizon: new THREE.Color('#c9cfd8'),
    fog: new THREE.Color('#c9cfd8'),
    sunGlow: new THREE.Color('#fff9eb'),
    groundHaze: new THREE.Color('#8d9ba6'),
    sunLight: new THREE.Color('#fff6e5'),
    hemiSky: new THREE.Color('#88b6ea'),
    hemiGround: new THREE.Color('#5d6146'),
    fillLight: new THREE.Color('#94bcea')
  },
  sunset: {
    // 17.65h Tuscan Golden Hour: rich 3650K golden sun (#ffcf8e) + cool Rayleigh sky shadows (#7ca4dc)!
    zenith: new THREE.Color('#1a3f80'),
    mid: new THREE.Color('#688fc2'),
    horizon: new THREE.Color('#e2be9e'),
    fog: new THREE.Color('#dcc0a4'),
    sunGlow: new THREE.Color('#ffd8a2'),
    groundHaze: new THREE.Color('#8e7f6b'),
    sunLight: new THREE.Color('#ffcf8e'),
    hemiSky: new THREE.Color('#7ca4dc'),
    hemiGround: new THREE.Color('#5e533c'),
    fillLight: new THREE.Color('#86aae0')
  },
  dusk: {
    zenith: new THREE.Color('#13254d'),
    mid: new THREE.Color('#4b628c'),
    horizon: new THREE.Color('#9e8c88'),
    fog: new THREE.Color('#8d848a'),
    sunGlow: new THREE.Color('#f2a972'),
    groundHaze: new THREE.Color('#52484c'),
    sunLight: new THREE.Color('#f5aa6e'),
    hemiSky: new THREE.Color('#5c78ad'),
    hemiGround: new THREE.Color('#342f2b'),
    fillLight: new THREE.Color('#6582b8')
  }
};

export function createSkyAndLighting(scene, renderer) {
  const sunDir = new THREE.Vector3(-0.63, 0.29, -0.72).normalize();
  const moonDir = new THREE.Vector3(0.45, 0.45, -0.76).normalize();

  // Persistent shared state updated cleanly in-place every frame (zero GC churn, 100% backwards-compatible)
  const state = {
    hour: 17.65,
    sunElev: 0.30,
    dayFactor: 0.85,
    nightFactor: 0.0,
    sunsetFactor: 0.9,
    nightGlow: 0.16,
    horizonColor: new THREE.Color('#d8bfa8'),
    zenithColor: new THREE.Color('#1c4282'),
    midSkyColor: new THREE.Color('#6b93c4'),
    sunColor: new THREE.Color('#ffe0b2'),
    sunGlowColor: new THREE.Color('#ffe4bd'),
    hemiSkyColor: new THREE.Color('#7ea6dc'),
    ambientColor: new THREE.Color('#7ea6dc'),
    fogColor: new THREE.Color('#d8bfa8'),
    groundBounceColor: new THREE.Color('#5b533e'),
    fogDensity: 0.00068,
    sunDir,
    moonDir
  };

  // Scratch colors to avoid per-frame allocations
  const tmpGroundHaze = new THREE.Color();
  const tmpHemiSky = new THREE.Color();
  const tmpHemiGround = new THREE.Color();
  const tmpFill = new THREE.Color();
  const tmpFogColor = new THREE.Color();

  // 1. Deep Physical Nishita + 3D Raymarched Volumetric Cloud Sky Dome (1800m)
  const skyUniforms = {
    uSunDir: { value: sunDir },
    uMoonDir: { value: moonDir },
    uGroundHazeColor: { value: tmpGroundHaze },
    uFogColor: { value: state.fogColor },
    uTime: { value: 0 },
    uWindOffset: { value: 0 },
    uNightFactor: { value: 0 },
    uSunsetFactor: { value: 0.9 },
    uSunElev: { value: 0.30 },
    uMistLevel: { value: 0.35 }
  };

  const skyGeo = new THREE.SphereGeometry(1800, 64, 40);
  const skyMat = new THREE.ShaderMaterial({
    vertexShader: SKY_VERT,
    fragmentShader: SKY_FRAG,
    uniforms: skyUniforms,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: true,
    fog: false
  });
  const skyMesh = new THREE.Mesh(skyGeo, skyMat);
  skyMesh.name = 'ArcadiaSkyDome';
  skyMesh.frustumCulled = false;
  skyMesh.renderOrder = -100;
  scene.add(skyMesh);

  // 2. Primary High-DR Directional Sun / Moon Light with Cinema-Grade 4096x4096 Foothill-Wide Shadow Map
  const sunLight = new THREE.DirectionalLight('#ffe0b2', 4.0);
  sunLight.name = 'ArcadiaSunLight';
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(4096, 4096);
  sunLight.shadow.camera.left = -196;
  sunLight.shadow.camera.right = 196;
  sunLight.shadow.camera.top = 196;
  sunLight.shadow.camera.bottom = -196;
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 680;
  sunLight.shadow.bias = -0.00015;
  sunLight.shadow.normalBias = 0.024;
  sunLight.shadow.radius = 1.45;
  sunLight.shadow.camera.updateProjectionMatrix();
  sunLight.target.position.set(0, 10, 0);
  scene.add(sunLight);
  scene.add(sunLight.target);

  // 3. Cool Clear Rayleigh Sky-Blue Ambient Shadow HemisphereLight
  const hemiLight = new THREE.HemisphereLight('#7ea6dc', '#5b533e', 0.95);
  hemiLight.name = 'ArcadiaHemiLight';
  scene.add(hemiLight);

  // 4. Cool Rayleigh Sky Fill DirectionalLight (natural blue-slate shadow planes vs warm 4000K sun)
  const fillLight = new THREE.DirectionalLight('#88ace0', 0.56);
  fillLight.name = 'ArcadiaFillLight';
  fillLight.castShadow = false;
  fillLight.position.set(95, 58, 85);
  scene.add(fillLight);

  // 5. Crystal-Clear Valley Rayleigh Aerial-Perspective Fog
  const fog = new THREE.FogExp2('#d8bfa8', 0.00068);
  scene.fog = fog;

  // 6. Physical Nishita PMREM Environment Map (re-baked cleanly on >0.25h time shift)
  let pmremGenerator = null;
  let envScene = null;
  let envRT = null;
  let lastBakedHour = -999;

  if (renderer) {
    pmremGenerator = new THREE.PMREMGenerator(renderer);
    pmremGenerator.compileEquirectangularShader();

    envScene = new THREE.Scene();
    const envGeo = new THREE.SphereGeometry(20, 32, 20);
    const envMat = new THREE.ShaderMaterial({
      vertexShader: SKY_VERT,
      fragmentShader: ENV_SKY_FRAG,
      uniforms: {
        uSunDir: skyUniforms.uSunDir,
        uMoonDir: skyUniforms.uMoonDir,
        uGroundHazeColor: skyUniforms.uGroundHazeColor,
        uSunsetFactor: skyUniforms.uSunsetFactor,
        uNightFactor: skyUniforms.uNightFactor,
        uMistLevel: skyUniforms.uMistLevel
      },
      side: THREE.BackSide,
      depthWrite: false,
      fog: false
    });
    const envDome = new THREE.Mesh(envGeo, envMat);
    envScene.add(envDome);
  }

  function bakeEnvironment(hour) {
    if (!pmremGenerator || !envScene) return;
    const prevRT = envRT;
    envRT = pmremGenerator.fromScene(envScene, 0.03);
    scene.environment = envRT.texture;
    if (prevRT) prevRT.dispose();
    lastBakedHour = hour;
  }

  function samplePalette(key, out, sunElev, isMorning) {
    const goldenPalette = isMorning ? PALETTE.dawn : PALETTE.sunset;
    const duskPalette = isMorning ? PALETTE.dawn : PALETTE.dusk;

    if (sunElev >= 0.34) {
      const t = smoothstep(0.34, 0.68, sunElev);
      lerpColor(out, goldenPalette[key], PALETTE.day[key], t);
    } else if (sunElev >= 0.04) {
      const t = smoothstep(0.04, 0.26, sunElev);
      lerpColor(out, duskPalette[key], goldenPalette[key], t);
    } else {
      const t = smoothstep(-0.22, 0.04, sunElev);
      lerpColor(out, PALETTE.night[key], duskPalette[key], t);
    }
    return out;
  }

  let windAccum = 0;
  let lastElapsed = 0;

  function update(hour = 17.65, elapsed = 0, windStrength = 0.45, mistLevel = 0.35) {
    const h = ((hour % 24) + 24) % 24;
    const dt = clamp(elapsed - lastElapsed, 0, 0.1);
    lastElapsed = elapsed;
    windAccum += dt * (0.45 + windStrength * 1.25);

    const sunElev = computeCelestialDirs(h, sunDir, moonDir);
    const isMorning = h < 12.0;

    const nightFactor = 1.0 - smoothstep(-0.18, 0.10, sunElev);
    const dayFactor = smoothstep(-0.04, 0.32, sunElev);
    const sunsetFactor =
      smoothstep(-0.12, 0.16, sunElev) * (1.0 - smoothstep(0.32, 0.66, sunElev));
    const nightGlow = clamp(1.0 - smoothstep(0.02, 0.38, sunElev), 0.0, 1.0);

    state.hour = h;
    state.sunElev = sunElev;
    state.dayFactor = dayFactor;
    state.nightFactor = nightFactor;
    state.sunsetFactor = sunsetFactor;
    state.nightGlow = nightGlow;

    samplePalette('zenith', state.zenithColor, sunElev, isMorning);
    samplePalette('mid', state.midSkyColor, sunElev, isMorning);
    samplePalette('horizon', state.horizonColor, sunElev, isMorning);
    samplePalette('fog', tmpFogColor, sunElev, isMorning);
    samplePalette('sunGlow', state.sunGlowColor, sunElev, isMorning);
    samplePalette('groundHaze', tmpGroundHaze, sunElev, isMorning);
    samplePalette('sunLight', state.sunColor, sunElev, isMorning);
    samplePalette('hemiSky', tmpHemiSky, sunElev, isMorning);
    samplePalette('hemiGround', tmpHemiGround, sunElev, isMorning);
    samplePalette('fillLight', tmpFill, sunElev, isMorning);

    state.hemiSkyColor.copy(tmpHemiSky);
    state.ambientColor.copy(tmpHemiSky);
    state.fogColor.copy(tmpFogColor);
    state.groundBounceColor.copy(tmpHemiGround);

    // Update sky dome uniforms
    skyUniforms.uTime.value = elapsed;
    skyUniforms.uWindOffset.value = windAccum;
    skyUniforms.uNightFactor.value = nightFactor;
    skyUniforms.uSunsetFactor.value = sunsetFactor;
    skyUniforms.uSunElev.value = sunElev;
    skyUniforms.uMistLevel.value = mistLevel;

    // Update Primary Sun / Moon DirectionalLight (placed 310m from target (0, 10, 0) so
    // high foothill ridges & hot air balloons up to r=196m, y=110m never clip shadow near=10)
    const SHADOW_LIGHT_DIST = 310;
    const useMoon = sunElev < -0.045;
    if (!useMoon) {
      sunLight.position
        .copy(sunDir)
        .multiplyScalar(SHADOW_LIGHT_DIST)
        .add(sunLight.target.position);
      sunLight.position.y = Math.max(sunLight.position.y, sunLight.target.position.y + 20.0);
      sunLight.color.copy(state.sunColor);
      const sunStrength = smoothstep(-0.045, 0.14, sunElev);
      // Reaches 4.0 at 17.65h (sunElev ~0.30, dayFactor ~0.97, sunsetFactor ~0.96) and ~4.3 at midday
      sunLight.intensity = sunStrength * (3.85 + 0.55 * dayFactor + 0.22 * sunsetFactor);
    } else {
      sunLight.position
        .copy(moonDir)
        .multiplyScalar(SHADOW_LIGHT_DIST)
        .add(sunLight.target.position);
      sunLight.position.y = Math.max(sunLight.position.y, sunLight.target.position.y + 52.0);
      sunLight.color.copy(PALETTE.night.sunLight);
      const moonStrength = smoothstep(-0.045, -0.18, sunElev);
      sunLight.intensity = moonStrength * 0.76;
    }

    // Cool clear Rayleigh sky-blue ambient shadows (intensity ~0.95 at 17.65h)
    hemiLight.color.copy(tmpHemiSky);
    hemiLight.groundColor.copy(tmpHemiGround);
    hemiLight.intensity = 0.36 + 0.56 * dayFactor + 0.05 * sunsetFactor;

    // Opposing cool Rayleigh sky bounce fill (#88ace0)
    fillLight.position.set(-sunDir.x * 115, 62, -sunDir.z * 115);
    fillLight.color.copy(tmpFill);
    fillLight.intensity = 0.20 + 0.36 * dayFactor + 0.04 * sunsetFactor;

    // Crystal-Clear Valley Air: razor-sharp 150m foreground & valley, soft blue-gold haze on 500m+ peaks
    fog.color.copy(tmpFogColor);
    const baseDensity = 0.00032 + 0.00018 * sunsetFactor + 0.00014 * nightFactor;
    const mistDensity = baseDensity + mistLevel * 0.00055;
    fog.density = mistDensity;
    state.fogDensity = mistDensity;

    // Bake PMREM environment map on initial call or >0.25h solar change
    const hourDelta = Math.min(
      Math.abs(h - lastBakedHour),
      24.0 - Math.abs(h - lastBakedHour)
    );
    if (lastBakedHour < -100 || hourDelta > 0.25) {
      bakeEnvironment(h);
    }
  }

  function dispose() {
    skyGeo.dispose();
    skyMat.dispose();
    if (sunLight.shadow?.map) sunLight.shadow.map.dispose();
    if (envRT) envRT.dispose();
    if (pmremGenerator) pmremGenerator.dispose();
  }

  // Initialize immediately to Golden Hour (17.65h)
  update(17.65, 0, 0.45, 0.35);

  return {
    skyMesh,
    sunLight,
    hemiLight,
    fillLight,
    sunDir,
    state,
    update,
    dispose
  };
}
