// Procedural Web Audio API Soundscape for Arcadia Valley.
// Zero external audio assets — pure synthesis:
//   1) Stereo Valley Breeze (animated dual-bandpass pink/brown noise)
//   2) Brook, Lake, Fountain & Waterfall Murmur (proximity-reactive multi-band water)
//   3) Woodland Birdsong (FM melodic chirps by day/dawn/sunset) <-> Starry Night Cricket Hum
//   4) Distant Abbey Bronze Bell Chimes (inharmonic bronze partials + valley echo)

import { LANDMARKS } from '../world/layout.js';
import {
  WATER_Y,
  STREAM_INLET,
  STREAM_OUTLET,
  lakeSDF,
  distToPolyline,
  smoothstep
} from '../world/terrainMath.js';

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function parseSkyState(skyState) {
  if (!skyState) {
    return { hour: 17.65, dayFactor: 0.72, nightFactor: 0.14, sunsetFactor: 0.85 };
  }
  const hour = typeof skyState.timeOfDay === 'number'
    ? skyState.timeOfDay
    : (typeof skyState.hour === 'number'
      ? skyState.hour
      : (typeof skyState.time === 'number' ? skyState.time : null));

  let sunY = null;
  if (typeof skyState.sunElevation === 'number') {
    sunY = Math.sin(skyState.sunElevation);
  } else if (skyState.sunDir && typeof skyState.sunDir.y === 'number') {
    sunY = skyState.sunDir.y;
  } else if (skyState.sunDirection && typeof skyState.sunDirection.y === 'number') {
    sunY = skyState.sunDirection.y;
  } else if (skyState.sunPosition && typeof skyState.sunPosition.y === 'number') {
    const p = skyState.sunPosition;
    const len = Math.hypot(p.x, p.y, p.z) || 1;
    sunY = p.y / len;
  }

  let dayFactor;
  if (typeof skyState.dayFactor === 'number') {
    dayFactor = clamp(skyState.dayFactor, 0, 1);
  } else if (typeof skyState.dayAmount === 'number') {
    dayFactor = clamp(skyState.dayAmount, 0, 1);
  } else if (sunY !== null) {
    dayFactor = smoothstep(-0.08, 0.28, sunY);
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
  } else if (sunY !== null) {
    sunsetFactor = 1.0 - smoothstep(0.04, 0.42, Math.abs(sunY - 0.12));
  } else if (hour !== null) {
    const h = ((hour % 24) + 24) % 24;
    const dawn = Math.exp(-Math.pow((h - 6.3) / 1.15, 2));
    const dusk = Math.exp(-Math.pow((h - 17.8) / 1.35, 2));
    sunsetFactor = Math.min(1, dawn + dusk);
  } else {
    sunsetFactor = 0.7;
  }

  return { hour: hour ?? 17.65, dayFactor, nightFactor, sunsetFactor };
}

// Create a seamlessly crossfaded stereo noise buffer (pink/brown hybrid or crisp water noise)
function createSeamlessNoiseBuffer(ctx, durationSec, mode = 'pinkBrown') {
  const sampleRate = ctx.sampleRate;
  const length = Math.floor(sampleRate * durationSec);
  const fadeSamples = Math.floor(sampleRate * 0.65);
  const totalGen = length + fadeSamples;
  const buffer = ctx.createBuffer(2, length, sampleRate);

  for (let ch = 0; ch < 2; ch++) {
    const raw = new Float32Array(totalGen);
    // Paul Kellet pink noise state + brown integrator
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    let brown = 0;
    for (let i = 0; i < totalGen; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      const pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
      b6 = white * 0.115926;

      brown = (brown + 0.024 * white) / 1.024;

      if (mode === 'pinkBrown') {
        raw[i] = clamp(pink * 0.62 + brown * 2.25, -1, 1);
      } else {
        // Sparkling water bed: bright pink + subtle white shimmer
        raw[i] = clamp(pink * 0.85 + white * 0.16, -1, 1);
      }
    }

    // Equal-power crossfade tail into head for a seamless loop
    const out = buffer.getChannelData(ch);
    for (let i = 0; i < length; i++) {
      if (i < fadeSamples) {
        const t = i / fadeSamples;
        const wHead = Math.sin(t * Math.PI * 0.5);
        const wTail = Math.cos(t * Math.PI * 0.5);
        out[i] = raw[i] * wHead + raw[length + i] * wTail;
      } else {
        out[i] = raw[i];
      }
    }
  }
  return buffer;
}

export function createSoundscape() {
  let ctx = null;
  let initialized = false;
  let enabled = false;

  // Buses
  let outputCompressor = null;
  let ambientMasterGain = null;
  let oneShotGain = null;
  let valleyEchoInput = null;

  // Layer 1: Valley Breeze
  let breezeGain = null;
  let breezeFilterL = null;
  let breezeFilterR = null;
  let breezeSubFilter = null;
  let breezeSubGain = null;

  // Layer 2: Brook & Waterfall Murmur
  let waterfallGain = null;
  let waterfallFilter = null;
  let brookGain = null;
  let brookFilter = null;
  let waterPanner = null;

  // Layer 3: Night Crickets bed (day birds are scheduled per chirp)
  let cricketGain = null;

  // Timers & state
  let clockPhase = 0;
  let nextBirdTimer = 1.4;
  let nextBellTimer = 16.0;
  let lastCameraPos = { x: 34, y: 24.5, z: 76 };

  const wfBottom = LANDMARKS.waterfall.bottom;
  const wfTop = LANDMARKS.waterfall.top;
  const fountainPos = LANDMARKS.fountain.pos;
  const abbeyPos = LANDMARKS.abbey.pos;

  function ensureContext() {
    if (initialized && ctx) {
      if (ctx.state === 'suspended') {
        ctx.resume().catch(() => {});
      }
      return true;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return false;

    try {
      ctx = new AudioCtx();
    } catch {
      return false;
    }

    const now = ctx.currentTime;

    // Gentle master dynamics & warm tonal polish
    outputCompressor = ctx.createDynamicsCompressor();
    outputCompressor.threshold.setValueAtTime(-16, now);
    outputCompressor.knee.setValueAtTime(18, now);
    outputCompressor.ratio.setValueAtTime(3.2, now);
    outputCompressor.attack.setValueAtTime(0.015, now);
    outputCompressor.release.setValueAtTime(0.22, now);

    const warmthShelf = ctx.createBiquadFilter();
    warmthShelf.type = 'highshelf';
    warmthShelf.frequency.setValueAtTime(5200, now);
    warmthShelf.gain.setValueAtTime(-2.5, now);

    outputCompressor.connect(warmthShelf);
    warmthShelf.connect(ctx.destination);

    // Ambient bus (muted until enabled)
    ambientMasterGain = ctx.createGain();
    ambientMasterGain.gain.setValueAtTime(0.0001, now);
    ambientMasterGain.connect(outputCompressor);

    // One-shot bus (allows manual Abbey Bell chime even if ambient bed is off)
    oneShotGain = ctx.createGain();
    oneShotGain.gain.setValueAtTime(0.9, now);
    oneShotGain.connect(outputCompressor);

    // Procedural stereo valley echo (for birdsong & distant bronze bells)
    valleyEchoInput = ctx.createGain();
    valleyEchoInput.gain.setValueAtTime(0.45, now);

    const delayL = ctx.createDelay(1.2);
    const delayR = ctx.createDelay(1.2);
    delayL.delayTime.setValueAtTime(0.26, now);
    delayR.delayTime.setValueAtTime(0.39, now);

    const echoLPF = ctx.createBiquadFilter();
    echoLPF.type = 'lowpass';
    echoLPF.frequency.setValueAtTime(1450, now);

    const fbL = ctx.createGain();
    const fbR = ctx.createGain();
    fbL.gain.setValueAtTime(0.28, now);
    fbR.gain.setValueAtTime(0.26, now);

    const panEchoL = ctx.createStereoPanner();
    const panEchoR = ctx.createStereoPanner();
    panEchoL.pan.setValueAtTime(-0.55, now);
    panEchoR.pan.setValueAtTime(0.55, now);

    valleyEchoInput.connect(echoLPF);
    echoLPF.connect(delayL);
    echoLPF.connect(delayR);
    delayL.connect(fbL);
    fbL.connect(delayR);
    delayR.connect(fbR);
    fbR.connect(delayL);
    delayL.connect(panEchoL);
    delayR.connect(panEchoR);
    panEchoL.connect(outputCompressor);
    panEchoR.connect(outputCompressor);

    // ------------------------------------------------------------------
    // Layer 1: Valley Breeze (dual animated stereo bandpass pink/brown)
    // ------------------------------------------------------------------
    const breezeBuffer = createSeamlessNoiseBuffer(ctx, 6.0, 'pinkBrown');
    const breezeSrcA = ctx.createBufferSource();
    breezeSrcA.buffer = breezeBuffer;
    breezeSrcA.loop = true;

    const breezeSrcB = ctx.createBufferSource();
    breezeSrcB.buffer = breezeBuffer;
    breezeSrcB.loop = true;

    breezeFilterL = ctx.createBiquadFilter();
    breezeFilterL.type = 'bandpass';
    breezeFilterL.frequency.setValueAtTime(240, now);
    breezeFilterL.Q.setValueAtTime(1.45, now);

    breezeFilterR = ctx.createBiquadFilter();
    breezeFilterR.type = 'bandpass';
    breezeFilterR.frequency.setValueAtTime(460, now);
    breezeFilterR.Q.setValueAtTime(2.1, now);

    breezeSubFilter = ctx.createBiquadFilter();
    breezeSubFilter.type = 'lowpass';
    breezeSubFilter.frequency.setValueAtTime(135, now);

    breezeSubGain = ctx.createGain();
    breezeSubGain.gain.setValueAtTime(0.22, now);

    const panBreezeL = ctx.createStereoPanner();
    panBreezeL.pan.setValueAtTime(-0.52, now);
    const panBreezeR = ctx.createStereoPanner();
    panBreezeR.pan.setValueAtTime(0.52, now);

    breezeGain = ctx.createGain();
    breezeGain.gain.setValueAtTime(0.18, now);

    breezeSrcA.connect(breezeFilterL);
    breezeFilterL.connect(panBreezeL);
    panBreezeL.connect(breezeGain);

    breezeSrcB.connect(breezeFilterR);
    breezeFilterR.connect(panBreezeR);
    panBreezeR.connect(breezeGain);

    breezeSrcA.connect(breezeSubFilter);
    breezeSubFilter.connect(breezeSubGain);
    breezeSubGain.connect(breezeGain);

    breezeGain.connect(ambientMasterGain);
    breezeSrcA.start(now, 0);
    breezeSrcB.start(now, 2.7);

    // ------------------------------------------------------------------
    // Layer 2: Brook, Fountain & Waterfall Murmur (proximity-reactive)
    // ------------------------------------------------------------------
    const waterBuffer = createSeamlessNoiseBuffer(ctx, 5.2, 'water');
    const waterSrc = ctx.createBufferSource();
    waterSrc.buffer = waterBuffer;
    waterSrc.loop = true;

    // Deep waterfall cascade rumble
    waterfallFilter = ctx.createBiquadFilter();
    waterfallFilter.type = 'bandpass';
    waterfallFilter.frequency.setValueAtTime(320, now);
    waterfallFilter.Q.setValueAtTime(0.85, now);

    waterfallGain = ctx.createGain();
    waterfallGain.gain.setValueAtTime(0.03, now);

    // Sparkling brook / fountain mid-high babble
    brookFilter = ctx.createBiquadFilter();
    brookFilter.type = 'bandpass';
    brookFilter.frequency.setValueAtTime(1650, now);
    brookFilter.Q.setValueAtTime(1.25, now);

    // Gentle LFO rippling the brook cutoff frequency for sparkling babble
    const brookLfo = ctx.createOscillator();
    brookLfo.type = 'sine';
    brookLfo.frequency.setValueAtTime(0.65, now);
    const brookLfoDepth = ctx.createGain();
    brookLfoDepth.gain.setValueAtTime(340, now);
    brookLfo.connect(brookLfoDepth);
    brookLfoDepth.connect(brookFilter.frequency);
    brookLfo.start(now);

    brookGain = ctx.createGain();
    brookGain.gain.setValueAtTime(0.04, now);

    waterPanner = ctx.createStereoPanner();
    waterPanner.pan.setValueAtTime(0, now);

    waterSrc.connect(waterfallFilter);
    waterfallFilter.connect(waterfallGain);
    waterfallGain.connect(waterPanner);

    waterSrc.connect(brookFilter);
    brookFilter.connect(brookGain);
    brookGain.connect(waterPanner);

    waterPanner.connect(ambientMasterGain);
    waterSrc.start(now);

    // ------------------------------------------------------------------
    // Layer 3b: Starry Night Soft Cricket Hum (fades in smoothly at night)
    // ------------------------------------------------------------------
    cricketGain = ctx.createGain();
    cricketGain.gain.setValueAtTime(0.0001, now);

    const cricketConfigs = [
      { freq: 4120, pulseHz: 3.1, pan: -0.45, level: 0.48 },
      { freq: 4380, pulseHz: 3.85, pan: 0.48, level: 0.42 }
    ];

    for (const cfg of cricketConfigs) {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(cfg.freq, now);

      // Subtle harmonic shimmer
      const mod = ctx.createOscillator();
      mod.type = 'sine';
      mod.frequency.setValueAtTime(29, now);
      const modGain = ctx.createGain();
      modGain.gain.setValueAtTime(55, now);
      mod.connect(modGain);
      modGain.connect(osc.frequency);

      // Rhythmic pulse envelope via LFO -> GainNode
      const pulseGain = ctx.createGain();
      pulseGain.gain.setValueAtTime(0.0, now);
      const lfo = ctx.createOscillator();
      lfo.type = 'sine';
      lfo.frequency.setValueAtTime(cfg.pulseHz, now);
      const lfoScale = ctx.createGain();
      lfoScale.gain.setValueAtTime(cfg.level * 0.5, now);
      lfo.connect(lfoScale);
      lfoScale.connect(pulseGain.gain);

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(cfg.freq, now);
      bp.Q.setValueAtTime(6.0, now);

      const pan = ctx.createStereoPanner();
      pan.pan.setValueAtTime(cfg.pan, now);

      osc.connect(bp);
      bp.connect(pulseGain);
      pulseGain.connect(pan);
      pan.connect(cricketGain);

      osc.start(now);
      mod.start(now);
      lfo.start(now);
    }

    cricketGain.connect(ambientMasterGain);

    initialized = true;
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
    return true;
  }

  // Synthesize a single organic European woodland birdsong phrase (FM synthesis)
  function triggerBirdChirp(sunsetBoost = 0) {
    if (!ctx || !enabled || ctx.state !== 'running') return;
    const now = ctx.currentTime + 0.02;
    const panVal = (Math.random() * 2 - 1) * 0.72;
    const pan = ctx.createStereoPanner();
    pan.pan.setValueAtTime(panVal, now);

    const out = ctx.createGain();
    const baseLevel = (0.042 + Math.random() * 0.032) * (1.0 + sunsetBoost * 0.25);
    out.gain.setValueAtTime(baseLevel, now);
    out.connect(pan);
    pan.connect(ambientMasterGain);
    pan.connect(valleyEchoInput);

    const roll = Math.random();
    if (roll < 0.45) {
      // Melodic blackbird / nightingale 2-4 note lyrical flute phrase
      const notes = 2 + Math.floor(Math.random() * 3);
      let t = now;
      let baseF = 1850 + Math.random() * 750;
      for (let i = 0; i < notes; i++) {
        const dur = 0.13 + Math.random() * 0.12;
        const carrier = ctx.createOscillator();
        const mod = ctx.createOscillator();
        const modGain = ctx.createGain();
        const env = ctx.createGain();

        carrier.type = 'sine';
        mod.type = 'sine';
        const fStart = baseF * (0.9 + Math.random() * 0.28);
        const fEnd = fStart * (Math.random() > 0.45 ? 1.18 : 0.84);
        carrier.frequency.setValueAtTime(fStart, t);
        carrier.frequency.exponentialRampToValueAtTime(fEnd, t + dur);

        mod.frequency.setValueAtTime(18 + Math.random() * 14, t);
        modGain.gain.setValueAtTime(90 + Math.random() * 120, t);

        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(1.0, t + 0.025);
        env.gain.exponentialRampToValueAtTime(0.0001, t + dur);

        mod.connect(modGain);
        modGain.connect(carrier.frequency);
        carrier.connect(env);
        env.connect(out);

        carrier.start(t);
        mod.start(t);
        carrier.stop(t + dur + 0.03);
        mod.stop(t + dur + 0.03);

        baseF = fEnd * 0.96;
        t += dur + 0.045 + Math.random() * 0.06;
      }
    } else if (roll < 0.8) {
      // Skylark delicate shimmering trill
      const dur = 0.22 + Math.random() * 0.16;
      const carrier = ctx.createOscillator();
      const mod = ctx.createOscillator();
      const modGain = ctx.createGain();
      const env = ctx.createGain();

      const f0 = 2650 + Math.random() * 950;
      carrier.type = 'sine';
      carrier.frequency.setValueAtTime(f0, now);
      carrier.frequency.exponentialRampToValueAtTime(f0 * 1.14, now + dur * 0.6);
      carrier.frequency.exponentialRampToValueAtTime(f0 * 0.92, now + dur);

      mod.type = 'sine';
      mod.frequency.setValueAtTime(30 + Math.random() * 16, now);
      modGain.gain.setValueAtTime(240, now);

      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(0.82, now + 0.03);
      env.gain.exponentialRampToValueAtTime(0.0001, now + dur);

      mod.connect(modGain);
      modGain.connect(carrier.frequency);
      carrier.connect(env);
      env.connect(out);

      carrier.start(now);
      mod.start(now);
      carrier.stop(now + dur + 0.04);
      mod.stop(now + dur + 0.04);
    } else {
      // Distant rustic dove / cuckoo soft two-note call
      const fHigh = 690 + Math.random() * 70;
      const fLow = fHigh * 0.79;
      const freqs = [fHigh, fLow];
      const offsets = [0, 0.28];
      for (let i = 0; i < 2; i++) {
        const t = now + offsets[i];
        const dur = i === 0 ? 0.18 : 0.29;
        const osc = ctx.createOscillator();
        const env = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(freqs[i], t);
        osc.frequency.exponentialRampToValueAtTime(freqs[i] * 0.985, t + dur);

        env.gain.setValueAtTime(0.0001, t);
        env.gain.linearRampToValueAtTime(0.55, t + 0.04);
        env.gain.exponentialRampToValueAtTime(0.0001, t + dur);

        osc.connect(env);
        env.connect(out);
        osc.start(t);
        osc.stop(t + dur + 0.04);
      }
    }
  }

  // Layer 4: Distant Abbey Bronze Bell Chime (realistic inharmonic partials)
  function ringAbbeyBell() {
    if (!ensureContext()) return;
    const now = ctx.currentTime + 0.03;

    // Spatial distance attenuation & subtle stereo placement from Abbey bell tower
    const dx = abbeyPos[0] - lastCameraPos.x;
    const dy = (abbeyPos[1] + 18) - lastCameraPos.y;
    const dz = abbeyPos[2] - lastCameraPos.z;
    const dist = Math.hypot(dx, dy, dz);
    const proximity = clamp(1.0 - dist / 210, 0.38, 1.0);
    const panVal = clamp(dx / 95, -0.68, 0.68);

    const bellBus = ctx.createGain();
    bellBus.gain.setValueAtTime(0.24 * proximity, now);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    // Distant air absorbs brightest highs gently
    lp.frequency.setValueAtTime(1750 + proximity * 2400, now);

    const pan = ctx.createStereoPanner();
    pan.pan.setValueAtTime(panVal, now);

    bellBus.connect(lp);
    lp.connect(pan);
    // Route through oneShotGain so manual clicks ring warmly even when ambient is off
    pan.connect(oneShotGain);
    pan.connect(valleyEchoInput);

    // Classic bronze bell fundamental (warm D4 / C#4 slight pitch drift)
    const fundamental = 293.66;
    // Required authentic bronze ratios: 1.0, 2.0, 2.4, 3.0, 4.2 (+ subtle 0.5 hum tone)
    const partials = [
      { ratio: 0.5, amp: 0.22, decay: 6.4, detune: 0.0 },
      { ratio: 1.0, amp: 0.58, decay: 5.8, detune: 0.0 },
      { ratio: 1.0, amp: 0.24, decay: 5.5, detune: 0.42 }, // bronze beating shimmer
      { ratio: 2.0, amp: 0.36, decay: 4.3, detune: -0.35 },
      { ratio: 2.4, amp: 0.28, decay: 3.6, detune: 0.55 }, // iconic minor-third tierce
      { ratio: 3.0, amp: 0.19, decay: 2.8, detune: -0.6 },
      { ratio: 4.2, amp: 0.13, decay: 1.9, detune: 0.85 }
    ];

    for (const p of partials) {
      const osc = ctx.createOscillator();
      const env = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(fundamental * p.ratio + p.detune, now);

      env.gain.setValueAtTime(0.0001, now);
      env.gain.linearRampToValueAtTime(p.amp, now + 0.012);
      env.gain.exponentialRampToValueAtTime(0.0001, now + p.decay);

      osc.connect(env);
      env.connect(bellBus);
      osc.start(now);
      osc.stop(now + p.decay + 0.12);
    }

    // Soft distant bronze clapper strike transient
    const strikeOsc = ctx.createOscillator();
    const strikeEnv = ctx.createGain();
    strikeOsc.type = 'triangle';
    strikeOsc.frequency.setValueAtTime(fundamental * 4.2, now);
    strikeOsc.frequency.exponentialRampToValueAtTime(fundamental * 1.2, now + 0.065);
    strikeEnv.gain.setValueAtTime(0.0001, now);
    strikeEnv.gain.linearRampToValueAtTime(0.14, now + 0.005);
    strikeEnv.gain.exponentialRampToValueAtTime(0.0001, now + 0.08);
    strikeOsc.connect(strikeEnv);
    strikeEnv.connect(bellBus);
    strikeOsc.start(now);
    strikeOsc.stop(now + 0.1);
  }

  function setEnabled(bool) {
    const next = Boolean(bool);
    if (next) {
      if (!ensureContext()) {
        enabled = false;
        return false;
      }
      enabled = true;
      const now = ctx.currentTime;
      ambientMasterGain.gain.cancelScheduledValues(now);
      ambientMasterGain.gain.setTargetAtTime(0.88, now, 0.45);
      // Greet the user gently with a soft birdsong soon after unmuting
      nextBirdTimer = Math.min(nextBirdTimer, 1.2);
    } else {
      enabled = false;
      if (ctx && ambientMasterGain) {
        const now = ctx.currentTime;
        ambientMasterGain.gain.cancelScheduledValues(now);
        ambientMasterGain.gain.setTargetAtTime(0.0001, now, 0.25);
      }
    }
    return enabled;
  }

  function toggle() {
    return setEnabled(!enabled);
  }

  function isEnabled() {
    return enabled;
  }

  function update(cameraPos, skyState, windStrength = 0.6, dt = 0.016) {
    const safeDt = clamp(Number.isFinite(dt) ? dt : 0.016, 0.001, 0.12);
    if (cameraPos) {
      lastCameraPos = { x: cameraPos.x, y: cameraPos.y, z: cameraPos.z };
    }

    if (!initialized || !ctx || !enabled) return;

    const now = ctx.currentTime;
    const sky = parseSkyState(skyState);
    const wind = clamp(Number.isFinite(windStrength) ? windStrength : 0.6, 0, 2.0);
    clockPhase += safeDt;

    // 1. Valley Breeze animated dual bandpass sweeps
    const gust = 0.5 + 0.5 * Math.sin(clockPhase * 0.27) * Math.cos(clockPhase * 0.13 + 1.1);
    const altBoost = smoothstep(8, 56, lastCameraPos.y) * 0.35;
    const freqL = 165 + wind * 150 + gust * 125;
    const freqR = 340 + wind * 280 + (1.0 - gust) * 190;
    const targetBreezeGain = clamp(0.075 + wind * 0.145 + gust * 0.04 + altBoost * 0.08, 0.04, 0.42);

    breezeFilterL.frequency.setTargetAtTime(freqL, now, 0.35);
    breezeFilterR.frequency.setTargetAtTime(freqR, now, 0.35);
    breezeGain.gain.setTargetAtTime(targetBreezeGain, now, 0.35);

    // 2. Water proximity (Waterfall + Brook + Lake + Fountain)
    const cx = lastCameraPos.x;
    const cy = lastCameraPos.y;
    const cz = lastCameraPos.z;

    const dWfBot = Math.hypot(cx - wfBottom[0], (cy - wfBottom[1]) * 0.85, cz - wfBottom[2]);
    const dWfTop = Math.hypot(cx - wfTop[0], (cy - wfTop[1]) * 0.85, cz - wfTop[2]);
    const dWaterfall = Math.min(dWfBot, dWfTop);
    const wfProx = 1.0 - smoothstep(10, 88, dWaterfall);

    const dFountain = Math.hypot(cx - fountainPos[0], (cy - fountainPos[1]) * 1.1, cz - fountainPos[2]);
    const fountainProx = 1.0 - smoothstep(4, 34, dFountain);

    const dInlet = distToPolyline(cx, cz, STREAM_INLET);
    const dOutlet = distToPolyline(cx, cz, STREAM_OUTLET);
    const dStream = Math.min(dInlet, dOutlet);
    const dLake = Math.max(0, lakeSDF(cx, cz));
    const elevFade = 1.0 - smoothstep(6, 46, Math.max(0, cy - WATER_Y));
    const streamProx = (1.0 - smoothstep(3, 38, dStream)) * elevFade;
    const lakeProx = (1.0 - smoothstep(0, 42, dLake)) * elevFade;

    const sparkleProx = clamp(Math.max(fountainProx * 1.1, streamProx * 0.95, lakeProx * 0.55, wfProx * 0.9), 0.05, 1.0);
    const targetWfGain = clamp(0.018 + wfProx * wfProx * 0.34 + streamProx * 0.06, 0.015, 0.38);
    const targetBrookGain = clamp(0.02 + sparkleProx * 0.19, 0.018, 0.24);

    waterfallGain.gain.setTargetAtTime(targetWfGain, now, 0.22);
    waterfallFilter.frequency.setTargetAtTime(260 + wfProx * 210, now, 0.25);
    brookGain.gain.setTargetAtTime(targetBrookGain, now, 0.22);

    // Subtle stereo bias toward nearest dominant water source
    const waterFocusX = wfProx > fountainProx ? wfBottom[0] : fountainPos[0];
    const waterPan = clamp((waterFocusX - cx) / 70, -0.65, 0.65);
    waterPanner.pan.setTargetAtTime(waterPan, now, 0.3);

    // 3. Woodland Birdsong (day/dawn/sunset) <-> Starry Night Cricket Hum
    const targetCricket = smoothstep(0.28, 0.85, sky.nightFactor) * 0.028;
    cricketGain.gain.setTargetAtTime(Math.max(0.0001, targetCricket), now, 0.6);

    if (sky.dayFactor > 0.18) {
      nextBirdTimer -= safeDt;
      if (nextBirdTimer <= 0) {
        triggerBirdChirp(sky.sunsetFactor);
        // More lively around dawn & golden sunset, quieter at midday
        const cadence = 1.9 + Math.random() * 3.1 - sky.sunsetFactor * 0.65;
        nextBirdTimer = Math.max(1.1, cadence);
      }
    }

    // 4. Distant Abbey Bronze Bell gentle cadence
    nextBellTimer -= safeDt;
    if (nextBellTimer <= 0) {
      ringAbbeyBell();
      nextBellTimer = 28.0 + Math.random() * 14.0;
    }
  }

  return {
    toggle,
    setEnabled,
    isEnabled,
    ringAbbeyBell,
    update
  };
}
