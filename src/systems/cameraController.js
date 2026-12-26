// Camera Controller for Arcadia Valley:
//   - 'orbit' (default): Damped OrbitControls + eased bookmark transitions + ground clearance clamp
//   - 'tour': Closed CatmullRomCurve3 cinematic flythrough weaving through all iconic valley landmarks
//   - 'walk': First-person terrain-clamped stroll (WASD/Arrows + click-drag look + Shift brisk walk)

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { CAMERA_BOOKMARKS, LANDMARKS } from '../world/layout.js';
import { getHeight, lakeSDF, WATER_Y, WORLD_SIZE } from '../world/terrainMath.js';

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

// Check whether a ground coordinate is safely walkable (dry land, bridge, or wooden lakeside pier)
function isWalkable(x, z) {
  const r = Math.hypot(x, z);
  if (r > WORLD_SIZE * 0.36) return false;

  // Allow strolling across the stone arch bridge over the western stream
  const br = LANDMARKS.bridge.pos;
  if (Math.hypot(x - br[0], z - br[2]) < 7.5) return true;

  // Allow strolling out onto the wooden lakeside pier
  const pr = LANDMARKS.pier.pos;
  if (Math.hypot(x - pr[0], z - pr[2]) < 5.5) return true;

  const h = getHeight(x, z);
  if (h < WATER_Y + 0.14) return false;
  if (lakeSDF(x, z) < 0.4) return false;
  return true;
}

function getWalkSurfaceY(x, z) {
  const h = getHeight(x, z);
  // Keep footsteps gently on top of the stone bridge deck or pier planks
  const br = LANDMARKS.bridge.pos;
  const dBr = Math.hypot(x - br[0], z - br[2]);
  if (dBr < 7.2) {
    const arch = Math.cos((dBr / 7.2) * Math.PI * 0.5) * 1.45;
    return Math.max(h, WATER_Y + 0.75 + arch);
  }
  const pr = LANDMARKS.pier.pos;
  if (Math.hypot(x - pr[0], z - pr[2]) < 5.2) {
    return Math.max(h, pr[1] + 0.25);
  }
  return Math.max(h, WATER_Y + 0.15);
}

// Build closed cinematic tour spline (position + lookAt targets)
function buildTourSplines() {
  // Ordered scenic journey:
  // Vista -> Vineyards & Villa -> Grapevine Pergola -> Mirror Lake & Belvedere Fountain
  // -> Horses & Sheep Meadow -> Abbey Bell Tower -> Cliffside Castle & Balloons
  // -> Roman Aqueduct & Waterfall Gorge -> Back across Valley to Golden Vista
  const waypoints = [
    { pos: [34, 24.5, 76], target: [-6, 14.5, -24] },       // 0. Golden Overlook Vista
    { pos: [-18, 19.5, 68], target: [-46, 12.5, 42] },      // 1. Descending toward Terraced Vineyards & Villa
    { pos: [-12.5, 9.5, 47.0], target: [-30.0, 9.0, 36.0] },// 2. Entering Grapevine Pergola
    { pos: [-30.5, 9.6, 35.5], target: [-10.0, 7.5, 14.0] },// 3. Emerging from Pergola toward Mirror Lake
    { pos: [-12.0, 6.4, 17.5], target: [21.5, 4.8, 5.8] },  // 4. Skimming Mirror Lake toward Belvedere
    { pos: [9.5, 6.2, 16.5], target: [23.0, 5.0, 5.5] },    // 5. Belvedere & Marble Fountain closeup
    { pos: [26.0, 10.2, 34.0], target: [42.0, 7.5, 28.0] }, // 6. Rising over Grazing Horses & Sheep
    { pos: [44.0, 21.5, 10.0], target: [58.0, 22.0, -34.0] },// 7. Approaching Abbey Bell Tower & Lavender
    { pos: [38.0, 31.0, -28.0], target: [-8.0, 30.0, -68.0] },// 8. Sweeping from Abbey toward Castle Cliff
    { pos: [14.0, 36.5, -36.0], target: [-8.0, 34.0, -68.0] },// 9. Circling Cliffside Castle Spires
    { pos: [-26.0, 48.0, -42.0], target: [-12.0, 36.0, -60.0] },// 10. Soaring near Drifting Hot Air Balloons
    { pos: [-46.0, 25.0, -14.0], target: [-74.0, 13.0, -36.0] },// 11. Diving past Roman Aqueduct & Waterfall
    { pos: [-40.0, 14.5, 12.0], target: [-66.0, 11.5, -28.0] }, // 12. Waterfall Gorge & Stone Bridge vista
    { pos: [-4.0, 22.0, 58.0], target: [2.0, 14.5, -18.0] }     // 13. Returning smoothly to Golden Vista
  ];

  const posPts = waypoints.map((w) => new THREE.Vector3(...w.pos));
  const tgtPts = waypoints.map((w) => new THREE.Vector3(...w.target));

  const posCurve = new THREE.CatmullRomCurve3(posPts, true, 'centripetal', 0.5);
  const tgtCurve = new THREE.CatmullRomCurve3(tgtPts, true, 'centripetal', 0.5);
  return { posCurve, tgtCurve };
}

export function createCameraController(camera, domElement) {
  const hero = CAMERA_BOOKMARKS[0];
  camera.position.set(...hero.pos);

  const controls = new OrbitControls(camera, domElement);
  controls.target.set(...hero.target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI * 0.485;
  controls.minDistance = 4;
  controls.maxDistance = 165;
  controls.rotateSpeed = 0.72;
  controls.zoomSpeed = 0.85;
  controls.panSpeed = 0.75;
  controls.update();

  let mode = 'orbit'; // 'orbit' | 'tour' | 'walk'

  // Smooth bookmark transition state
  const transition = {
    active: false,
    elapsed: 0,
    duration: 1.8,
    startPos: new THREE.Vector3(),
    endPos: new THREE.Vector3(),
    startTarget: new THREE.Vector3(),
    endTarget: new THREE.Vector3()
  };

  // Cinematic spline tour state
  const { posCurve, tgtCurve } = buildTourSplines();
  const TOUR_DURATION = 78.0; // seconds per serene valley loop
  let tourU = 0;
  let tourBlend = 1.0;
  const tourBlendStartPos = new THREE.Vector3();
  const tourBlendStartTgt = new THREE.Vector3();

  // First-person walk state
  const walk = {
    yaw: 0,
    pitch: 0,
    dragging: false,
    lastX: 0,
    lastY: 0,
    eyeHeight: 1.85,
    bobPhase: 0,
    keys: Object.create(null)
  };

  const tmpPos = new THREE.Vector3();
  const tmpTgt = new THREE.Vector3();
  const tmpForward = new THREE.Vector3();
  const tmpRight = new THREE.Vector3();
  const walkEuler = new THREE.Euler(0, 0, 0, 'YXZ');

  // Cancel bookmark transition immediately if user interacts with OrbitControls
  function cancelTransition() {
    transition.active = false;
  }

  controls.addEventListener('start', cancelTransition);

  // Keyboard & pointer listeners for Walk mode
  function isTypingTarget(target) {
    if (!target) return false;
    const tag = target.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
  }

  function onKeyDown(e) {
    if (isTypingTarget(e.target)) return;
    walk.keys[e.code] = true;
  }

  function onKeyUp(e) {
    walk.keys[e.code] = false;
  }

  function onBlur() {
    for (const k of Object.keys(walk.keys)) walk.keys[k] = false;
    walk.dragging = false;
  }

  function onPointerDown(e) {
    if (mode === 'orbit') {
      cancelTransition();
      return;
    }
    if (mode === 'walk' && e.button === 0) {
      walk.dragging = true;
      walk.lastX = e.clientX;
      walk.lastY = e.clientY;
    }
  }

  function onPointerMove(e) {
    if (mode !== 'walk' || !walk.dragging) return;
    const dx = e.clientX - walk.lastX;
    const dy = e.clientY - walk.lastY;
    walk.lastX = e.clientX;
    walk.lastY = e.clientY;

    walk.yaw -= dx * 0.0042;
    walk.pitch = clamp(walk.pitch - dy * 0.0036, -1.12, 1.12);
  }

  function onPointerUp() {
    walk.dragging = false;
  }

  function onWheel() {
    if (mode === 'orbit') cancelTransition();
  }

  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', onBlur);
  domElement.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);
  domElement.addEventListener('wheel', onWheel, { passive: true });

  // Enforce terrain & lake ground clearance so camera never clips underground
  function clampCameraClearance(pos, minAboveGround = 1.2) {
    // Soft radial containment inside valley ring
    const r = Math.hypot(pos.x, pos.z);
    const maxR = WORLD_SIZE * 0.44;
    if (r > maxR) {
      const s = maxR / r;
      pos.x *= s;
      pos.z *= s;
    }
    const groundY = Math.max(getHeight(pos.x, pos.z), WATER_Y);
    if (pos.y < groundY + minAboveGround) {
      pos.y = groundY + minAboveGround;
    }
  }

  function enterWalkMode() {
    cancelTransition();
    controls.enabled = false;

    // Extract current yaw/pitch cleanly so orientation does not jump
    walkEuler.setFromQuaternion(camera.quaternion, 'YXZ');
    walk.yaw = walkEuler.y;
    walk.pitch = clamp(walkEuler.x, -0.85, 0.85);
    walk.bobPhase = 0;

    // If current camera is over water or far outside walkable valley, place gently at Grapevine Pergola entrance
    if (!isWalkable(camera.position.x, camera.position.z)) {
      const pergola = CAMERA_BOOKMARKS[1] || hero;
      camera.position.set(pergola.pos[0], getWalkSurfaceY(pergola.pos[0], pergola.pos[2]) + walk.eyeHeight, pergola.pos[2]);
      tmpTgt.set(...pergola.target);
      camera.lookAt(tmpTgt);
      walkEuler.setFromQuaternion(camera.quaternion, 'YXZ');
      walk.yaw = walkEuler.y;
      walk.pitch = clamp(walkEuler.x, -0.5, 0.5);
    } else {
      camera.position.y = getWalkSurfaceY(camera.position.x, camera.position.z) + walk.eyeHeight;
    }
  }

  function enterTourMode() {
    cancelTransition();
    controls.enabled = false;
    tourBlend = 0.0;
    tourBlendStartPos.copy(camera.position);
    tourBlendStartTgt.copy(controls.target);

    // Find closest curve parameter so entering tour feels seamless
    let bestU = 0;
    let bestD2 = Infinity;
    const SAMPLES = 72;
    for (let i = 0; i < SAMPLES; i++) {
      const u = i / SAMPLES;
      posCurve.getPointAt(u, tmpPos);
      const d2 = tmpPos.distanceToSquared(camera.position);
      if (d2 < bestD2) {
        bestD2 = d2;
        bestU = u;
      }
    }
    tourU = bestU;
  }

  function enterOrbitMode(prevMode) {
    controls.enabled = true;
    // Place OrbitControls target gracefully in front of camera if coming from walk mode
    if (prevMode === 'walk') {
      camera.getWorldDirection(tmpForward);
      controls.target.copy(camera.position).addScaledVector(tmpForward, 18.0);
      const tFloor = Math.max(getHeight(controls.target.x, controls.target.z), WATER_Y);
      controls.target.y = Math.max(controls.target.y, tFloor + 0.5);
    }
    controls.update();
  }

  function setMode(nextMode) {
    if (nextMode !== 'orbit' && nextMode !== 'tour' && nextMode !== 'walk') return mode;
    if (nextMode === mode) return mode;

    const prevMode = mode;
    mode = nextMode;

    if (nextMode === 'tour') {
      enterTourMode();
    } else if (nextMode === 'walk') {
      enterWalkMode();
    } else {
      enterOrbitMode(prevMode);
    }
    return mode;
  }

  function getMode() {
    return mode;
  }

  function goToBookmark(idOrIndex) {
    let bm = null;
    if (typeof idOrIndex === 'number') {
      bm = CAMERA_BOOKMARKS[idOrIndex];
    } else {
      bm = CAMERA_BOOKMARKS.find((b) => b.id === idOrIndex);
    }
    if (!bm) return false;

    if (mode !== 'orbit') {
      mode = 'orbit';
      controls.enabled = true;
    }

    transition.startPos.copy(camera.position);
    transition.endPos.set(...bm.pos);
    transition.startTarget.copy(controls.target);
    transition.endTarget.set(...bm.target);

    const dist = transition.startPos.distanceTo(transition.endPos);
    transition.duration = clamp(1.1 + dist * 0.012, 1.15, 2.35);
    transition.elapsed = 0;
    transition.active = true;
    return true;
  }

  function update(dt = 0.016, _elapsed = 0) {
    const safeDt = clamp(Number.isFinite(dt) ? dt : 0.016, 0.001, 0.1);

    if (mode === 'orbit') {
      if (transition.active) {
        transition.elapsed += safeDt;
        const rawT = clamp(transition.elapsed / transition.duration, 0, 1);
        const t = easeInOutCubic(rawT);

        camera.position.lerpVectors(transition.startPos, transition.endPos, t);
        controls.target.lerpVectors(transition.startTarget, transition.endTarget, t);

        // Gentle vertical arc clearance over intervening hills
        const groundY = Math.max(getHeight(camera.position.x, camera.position.z), WATER_Y);
        const clearance = groundY + 1.4;
        if (camera.position.y < clearance) {
          camera.position.y = THREE.MathUtils.lerp(camera.position.y, clearance, 0.6);
        }

        camera.lookAt(controls.target);
        if (rawT >= 1.0) {
          transition.active = false;
        }
      } else {
        controls.update();
      }

      clampCameraClearance(camera.position, 1.2);
      // Keep OrbitControls target softly bounded too
      const tgtGround = Math.max(getHeight(controls.target.x, controls.target.z), WATER_Y);
      if (controls.target.y < tgtGround - 2.0) {
        controls.target.y = tgtGround - 2.0;
      }
      return;
    }

    if (mode === 'tour') {
      tourU = (tourU + safeDt / TOUR_DURATION) % 1.0;
      posCurve.getPointAt(tourU, tmpPos);
      tgtCurve.getPointAt(tourU, tmpTgt);
      clampCameraClearance(tmpPos, 2.2);

      if (tourBlend < 1.0) {
        tourBlend = Math.min(1.0, tourBlend + safeDt * 0.72);
        const k = easeInOutCubic(tourBlend);
        camera.position.lerpVectors(tourBlendStartPos, tmpPos, k);
        controls.target.lerpVectors(tourBlendStartTgt, tmpTgt, k);
      } else {
        camera.position.lerp(tmpPos, Math.min(1, safeDt * 3.8));
        controls.target.lerp(tmpTgt, Math.min(1, safeDt * 3.8));
      }

      clampCameraClearance(camera.position, 1.8);
      camera.lookAt(controls.target);
      return;
    }

    if (mode === 'walk') {
      // Compute horizontal movement vector from WASD / Arrow keys
      let moveF = 0;
      let moveR = 0;
      if (walk.keys.KeyW || walk.keys.ArrowUp) moveF += 1;
      if (walk.keys.KeyS || walk.keys.ArrowDown) moveF -= 1;
      if (walk.keys.KeyD || walk.keys.ArrowRight) moveR += 1;
      if (walk.keys.KeyA || walk.keys.ArrowLeft) moveR -= 1;

      const moving = moveF !== 0 || moveR !== 0;
      const brisk = Boolean(walk.keys.ShiftLeft || walk.keys.ShiftRight);
      const speed = brisk ? 12.0 : 6.2;

      if (moving) {
        const len = Math.hypot(moveF, moveR);
        moveF /= len;
        moveR /= len;

        // Forward & right vectors in XZ plane from yaw
        tmpForward.set(-Math.sin(walk.yaw), 0, -Math.cos(walk.yaw));
        tmpRight.set(Math.cos(walk.yaw), 0, -Math.sin(walk.yaw));

        const stepX = (tmpForward.x * moveF + tmpRight.x * moveR) * speed * safeDt;
        const stepZ = (tmpForward.z * moveF + tmpRight.z * moveR) * speed * safeDt;

        const nextX = camera.position.x + stepX;
        const nextZ = camera.position.z + stepZ;

        // Slide smoothly along shoreline / water boundary instead of hard-stopping
        if (isWalkable(nextX, nextZ)) {
          camera.position.x = nextX;
          camera.position.z = nextZ;
        } else if (isWalkable(nextX, camera.position.z)) {
          camera.position.x = nextX;
        } else if (isWalkable(camera.position.x, nextZ)) {
          camera.position.z = nextZ;
        }

        walk.bobPhase += safeDt * (brisk ? 10.5 : 7.2);
      }

      const targetGroundY = getWalkSurfaceY(camera.position.x, camera.position.z) + walk.eyeHeight;
      const bobOffset = moving ? Math.sin(walk.bobPhase) * 0.045 : 0;
      camera.position.y = THREE.MathUtils.lerp(camera.position.y, targetGroundY + bobOffset, Math.min(1, safeDt * 12.0));

      walkEuler.set(walk.pitch, walk.yaw, 0, 'YXZ');
      camera.quaternion.setFromEuler(walkEuler);

      // Sync controls.target ahead of walker for seamless mode switch back to orbit
      camera.getWorldDirection(tmpForward);
      controls.target.copy(camera.position).addScaledVector(tmpForward, 18.0);
    }
  }

  function dispose() {
    controls.removeEventListener('start', cancelTransition);
    window.removeEventListener('keydown', onKeyDown);
    window.removeEventListener('keyup', onKeyUp);
    window.removeEventListener('blur', onBlur);
    domElement.removeEventListener('pointerdown', onPointerDown);
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerup', onPointerUp);
    domElement.removeEventListener('wheel', onWheel);
    controls.dispose();
  }

  return {
    controls,
    setMode,
    getMode,
    goToBookmark,
    update,
    dispose
  };
}
