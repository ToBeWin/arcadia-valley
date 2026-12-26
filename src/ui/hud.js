// Exquisite Museum / Classical Oil-Painting Gallery HUD for Arcadia Valley.
// Exports createHUD(callbacks) -> { setLoadProgress, hideLoader, syncTime, syncMode, syncAudio }

import { CAMERA_BOOKMARKS } from '../world/layout.js';

const LIGHTING_PRESETS = [
  { id: 'dawn', label: '破晓 06:20', hour: 6 + 20 / 60 },
  { id: 'noon', label: '托斯卡纳午后 11:30', hour: 11.5 },
  { id: 'sunset', label: '黄金日落 17:40', hour: 17 + 40 / 60 },
  { id: 'night', label: '星河月夜 22:30', hour: 22.5 }
];

const MODE_OPTIONS = [
  { id: 'orbit', label: '自由探索' },
  { id: 'tour', label: '电影巡游' },
  { id: 'walk', label: '第一人称漫步' }
];

function formatHour(hour) {
  const hNorm = ((Number(hour) || 0) % 24 + 24) % 24;
  let totalMin = Math.round(hNorm * 60);
  if (totalMin >= 24 * 60) totalMin = 0;
  const hh = Math.floor(totalMin / 60);
  const mm = totalMin % 60;
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}

function getPoeticTimeLabel(hour) {
  const h = ((Number(hour) || 0) % 24 + 24) % 24;
  if (h < 4.75) return '深夜星河';
  if (h < 6.0) return '黎明微熹';
  if (h < 7.5) return '晨曦破晓';
  if (h < 10.5) return '山谷清晓';
  if (h < 14.5) return '托斯卡纳午后';
  if (h < 16.75) return '斜阳鎏金';
  if (h < 18.6) return '黄金日落';
  if (h < 20.15) return '暮色余晖';
  return '星河月夜';
}

function isTypingTarget(target) {
  if (!target) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

// Crisp restrained gallery SVG icons
const ICON_SOUND_ON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5L6 9H3v6h3l5 4V5z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M18.6 5.6a9 9 0 0 1 0 12.8"/></svg>`;
const ICON_SOUND_OFF = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5L6 9H3v6h3l5 4V5z"/><line x1="22" y1="9" x2="16" y2="15"/><line x1="16" y1="9" x2="22" y2="15"/></svg>`;
const ICON_BELL = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>`;
const ICON_ATMO = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/><path d="M17.7 7.7A2.5 2.5 0 1 1 19.5 12H2"/></svg>`;
const ICON_ZEN = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="12" cy="12" r="2.6"/></svg>`;

export function createHUD(callbacks = {}) {
  const cb = callbacks || {};

  // Ensure root container exists
  let root = document.getElementById('hud-root');
  if (!root) {
    root = document.createElement('div');
    root.id = 'hud-root';
    root.className = 'hud-root';
    document.body.appendChild(root);
  }

  // Loader references (present in index.html; create fallback if needed)
  const loaderEl = document.getElementById('arcadia-loader');
  const loaderFillEl = document.getElementById('loader-progress-fill');
  const loaderLabelEl = document.getElementById('loader-label');
  const loaderPctEl = document.getElementById('loader-pct');

  // Local synchronized state
  let currentTime = 17.65;
  let currentMode = 'orbit';
  let currentBookmark = CAMERA_BOOKMARKS[0]?.id || 'vista';
  let audioEnabled = false;
  let zenMode = false;
  let popoverOpen = false;

  // Build clean semantic HUD DOM
  root.innerHTML = `
    <!-- Top-Left Museum Title Plaque -->
    <header class="hud-top-left glass-surface hud-interactive hud-fadeable" aria-label="Arcadia Valley Title">
      <div class="plaque-rule" aria-hidden="true"></div>
      <div class="plaque-text">
        <h1 class="plaque-title">ARCADIA VALLEY<span class="plaque-dot">·</span><span class="plaque-cn">黄金世外桃源</span></h1>
        <p id="hud-time-poetic" class="plaque-subtitle">${formatHour(currentTime)} · ${getPoeticTimeLabel(currentTime)}</p>
      </div>
    </header>

    <!-- Top-Right Compact Action Pills -->
    <div class="hud-top-right hud-interactive hud-fadeable">
      <div class="action-group glass-surface" role="group" aria-label="声景与钟声">
        <button id="btn-audio" type="button" class="hud-pill" title="开启/关闭山谷声景 (M)">
          <span id="btn-audio-icon" aria-hidden="true">${ICON_SOUND_OFF}</span>
          <span id="btn-audio-label">声景</span>
        </button>
        <span class="pill-divider" aria-hidden="true"></span>
        <button id="btn-bell" type="button" class="hud-pill hud-pill-icon" title="敲响修道院古钟" aria-label="敲响修道院古钟">
          ${ICON_BELL}
        </button>
      </div>

      <div class="atmo-anchor">
        <button id="btn-atmo" type="button" class="hud-pill hud-pill-standalone" aria-expanded="false" aria-controls="hud-atmo-popover" title="调节山谷风力、薄雾与昼夜流转">
          ${ICON_ATMO}
          <span>天象</span>
        </button>
        <div id="hud-atmo-popover" class="hud-popover" role="dialog" aria-label="天象与氛围调节">
          <h2 class="popover-heading">天象 · ATMOSPHERE</h2>
          <div class="popover-field">
            <div class="popover-label-row">
              <label for="slider-wind">山谷微风</label>
              <span id="val-wind" class="popover-val">60%</span>
            </div>
            <input id="slider-wind" class="gallery-slider" type="range" min="0" max="1.5" step="0.05" value="0.6" />
          </div>
          <div class="popover-field">
            <div class="popover-label-row">
              <label for="slider-mist">谷间薄雾</label>
              <span id="val-mist" class="popover-val">65%</span>
            </div>
            <input id="slider-mist" class="gallery-slider" type="range" min="0" max="1.5" step="0.05" value="0.65" />
          </div>
          <label class="popover-toggle-row" for="chk-auto-time">
            <span>昼夜自动流转</span>
            <span class="toggle-switch">
              <input id="chk-auto-time" type="checkbox" />
              <span class="toggle-track" aria-hidden="true"></span>
            </span>
          </label>
        </div>
      </div>

      <button id="btn-zen" type="button" class="hud-pill hud-pill-standalone" title="隐藏界面，沉浸画境 (H)">
        ${ICON_ZEN}
        <span>纯粹画境</span>
      </button>
    </div>

    <!-- Unobtrusive Zen Restore Pill -->
    <button id="btn-zen-restore" type="button" class="zen-restore-pill" title="恢复画廊界面 (H)">
      <span>显示界面 · H</span>
    </button>

    <!-- Walk Mode Subtle Hint -->
    <div id="hud-walk-hint" class="hud-walk-hint glass-surface" aria-live="polite">
      WASD / 方向键漫步 · 按住拖拽环顾 · Shift 疾行
    </div>

    <!-- Bottom Floating Scenic Bar -->
    <section class="hud-dock glass-surface hud-interactive hud-fadeable" aria-label="视角与时辰控制栏">
      <div class="dock-row dock-row-nav">
        <nav id="hud-bookmarks" class="dock-bookmarks" aria-label="山谷画境机位">
          ${CAMERA_BOOKMARKS.map((bm, idx) => `
            <button
              type="button"
              class="bm-pill${bm.id === currentBookmark ? ' is-active' : ''}"
              data-bookmark="${bm.id}"
              title="${bm.label} (快捷键 ${idx + 1})"
            >
              <span class="bm-idx">${idx + 1}</span>
              <span>${bm.label}</span>
            </button>
          `).join('')}
        </nav>

        <span class="dock-vsep" aria-hidden="true"></span>

        <div id="hud-modes" class="dock-modes" role="radiogroup" aria-label="游览模式">
          ${MODE_OPTIONS.map((m) => `
            <button
              type="button"
              class="mode-pill${m.id === currentMode ? ' is-active' : ''}"
              data-mode="${m.id}"
              aria-pressed="${m.id === currentMode ? 'true' : 'false'}"
              title="${m.id === 'tour' ? '电影巡游 (Space)' : m.label}"
            >
              ${m.label}
            </button>
          `).join('')}
        </div>
      </div>

      <div class="dock-row dock-row-time">
        <div class="time-slider-wrap">
          <span id="hud-time-clock" class="time-clock">${formatHour(currentTime)}</span>
          <input
            id="slider-time"
            class="time-slider"
            type="range"
            min="0"
            max="24"
            step="0.01"
            value="${currentTime}"
            aria-label="24小时天光时辰"
          />
        </div>
        <div id="hud-presets" class="time-presets" role="group" aria-label="经典光影预设">
          ${LIGHTING_PRESETS.map((p) => `
            <button type="button" class="preset-pill" data-hour="${p.hour}" data-preset="${p.id}">
              ${p.label}
            </button>
          `).join('')}
        </div>
      </div>
    </section>
  `;

  // Query elements
  const poeticEl = root.querySelector('#hud-time-poetic');
  const clockEl = root.querySelector('#hud-time-clock');
  const timeSliderEl = root.querySelector('#slider-time');
  const presetBtns = Array.from(root.querySelectorAll('.preset-pill'));
  const bookmarkBtns = Array.from(root.querySelectorAll('.bm-pill'));
  const modeBtns = Array.from(root.querySelectorAll('.mode-pill'));
  const walkHintEl = root.querySelector('#hud-walk-hint');

  const btnAudio = root.querySelector('#btn-audio');
  const btnAudioIcon = root.querySelector('#btn-audio-icon');
  const btnAudioLabel = root.querySelector('#btn-audio-label');
  const btnBell = root.querySelector('#btn-bell');
  const btnAtmo = root.querySelector('#btn-atmo');
  const popoverEl = root.querySelector('#hud-atmo-popover');
  const btnZen = root.querySelector('#btn-zen');
  const btnZenRestore = root.querySelector('#btn-zen-restore');

  const sliderWind = root.querySelector('#slider-wind');
  const valWind = root.querySelector('#val-wind');
  const sliderMist = root.querySelector('#slider-mist');
  const valMist = root.querySelector('#val-mist');
  const chkAutoTime = root.querySelector('#chk-auto-time');

  // Helper UI sync functions
  function updatePresetHighlight(hour) {
    const h = ((Number(hour) || 0) % 24 + 24) % 24;
    for (const btn of presetBtns) {
      const target = parseFloat(btn.dataset.hour);
      const diff = Math.min(Math.abs(h - target), 24 - Math.abs(h - target));
      btn.classList.toggle('is-active', diff <= 0.35);
    }
  }

  function highlightBookmark(id) {
    currentBookmark = id;
    for (const btn of bookmarkBtns) {
      btn.classList.toggle('is-active', btn.dataset.bookmark === id);
    }
  }

  function setPopoverOpen(open) {
    popoverOpen = Boolean(open);
    popoverEl.classList.toggle('is-open', popoverOpen);
    btnAtmo.classList.toggle('is-active', popoverOpen);
    btnAtmo.setAttribute('aria-expanded', popoverOpen ? 'true' : 'false');
  }

  function setZenMode(enabled) {
    zenMode = Boolean(enabled);
    document.body.classList.toggle('zen-mode', zenMode);
    if (zenMode) setPopoverOpen(false);
  }

  // Public API: syncTime, syncMode, syncAudio, setLoadProgress, hideLoader
  function syncTime(hour) {
    const h = ((Number(hour) || 0) % 24 + 24) % 24;
    currentTime = h;
    const formatted = formatHour(h);
    if (clockEl) clockEl.textContent = formatted;
    if (poeticEl) poeticEl.textContent = `${formatted} · ${getPoeticTimeLabel(h)}`;
    if (timeSliderEl && document.activeElement !== timeSliderEl) {
      timeSliderEl.value = h.toFixed(2);
    }
    updatePresetHighlight(h);
  }

  function syncMode(mode) {
    if (mode !== 'orbit' && mode !== 'tour' && mode !== 'walk') return;
    currentMode = mode;
    for (const btn of modeBtns) {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    if (walkHintEl) {
      walkHintEl.classList.toggle('is-visible', mode === 'walk');
    }
  }

  function syncAudio(enabled) {
    audioEnabled = Boolean(enabled);
    btnAudio.classList.toggle('is-active', audioEnabled);
    btnAudioIcon.innerHTML = audioEnabled ? ICON_SOUND_ON : ICON_SOUND_OFF;
    btnAudioLabel.textContent = audioEnabled ? '声景开' : '声景';
  }

  function setLoadProgress(pct, label) {
    const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    if (loaderFillEl) loaderFillEl.style.width = `${clamped}%`;
    if (loaderPctEl) loaderPctEl.textContent = `${clamped}%`;
    if (label && loaderLabelEl) loaderLabelEl.textContent = String(label);
  }

  function hideLoader() {
    setLoadProgress(100, '画卷已启，欢迎步入黄金山谷');
    if (!loaderEl) return;
    requestAnimationFrame(() => {
      loaderEl.classList.add('is-hidden');
    });
  }

  // Event Wiring
  btnAudio.addEventListener('click', () => {
    const result = cb.onAudioToggle?.();
    if (typeof result === 'boolean') {
      syncAudio(result);
    }
  });

  btnBell.addEventListener('click', () => {
    btnBell.classList.remove('is-ringing');
    // Force reflow to restart gentle chime swing animation
    void btnBell.offsetWidth;
    btnBell.classList.add('is-ringing');
    cb.onRingBell?.();
  });

  btnAtmo.addEventListener('click', (e) => {
    e.stopPropagation();
    setPopoverOpen(!popoverOpen);
  });

  popoverEl.addEventListener('click', (e) => e.stopPropagation());

  document.addEventListener('click', () => {
    if (popoverOpen) setPopoverOpen(false);
  });

  sliderWind.addEventListener('input', () => {
    const val = parseFloat(sliderWind.value);
    valWind.textContent = `${Math.round(val * 100)}%`;
    cb.onWindChange?.(val);
  });

  sliderMist.addEventListener('input', () => {
    const val = parseFloat(sliderMist.value);
    valMist.textContent = `${Math.round(val * 100)}%`;
    cb.onMistChange?.(val);
  });

  chkAutoTime.addEventListener('change', () => {
    cb.onAutoTimeChange?.(chkAutoTime.checked);
  });

  btnZen.addEventListener('click', () => setZenMode(true));
  btnZenRestore.addEventListener('click', () => setZenMode(false));

  // Bookmark Pills
  for (const btn of bookmarkBtns) {
    btn.addEventListener('click', () => {
      const id = btn.dataset.bookmark;
      highlightBookmark(id);
      if (currentMode !== 'orbit') syncMode('orbit');
      cb.onBookmark?.(id);
    });
  }

  // Mode Pills
  for (const btn of modeBtns) {
    btn.addEventListener('click', () => {
      const m = btn.dataset.mode;
      syncMode(m);
      cb.onModeChange?.(m);
    });
  }

  // 24h Time Slider
  timeSliderEl.addEventListener('input', () => {
    const h = parseFloat(timeSliderEl.value);
    currentTime = h;
    const formatted = formatHour(h);
    clockEl.textContent = formatted;
    poeticEl.textContent = `${formatted} · ${getPoeticTimeLabel(h)}`;
    updatePresetHighlight(h);
    cb.onTimeChange?.(h);
  });

  // 4 One-Click Lighting Presets
  for (const btn of presetBtns) {
    btn.addEventListener('click', () => {
      const h = parseFloat(btn.dataset.hour);
      syncTime(h);
      timeSliderEl.value = h.toFixed(2);
      cb.onTimeChange?.(h);
    });
  }

  // Keyboard Shortcuts: H (Zen), Space (Tour), 1-7 (Bookmarks), M (Sound), Escape
  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (isTypingTarget(e.target)) return;

    const key = e.key;
    if (key === 'h' || key === 'H') {
      e.preventDefault();
      setZenMode(!zenMode);
      return;
    }

    if (key === 'Escape') {
      if (popoverOpen) {
        setPopoverOpen(false);
      } else if (zenMode) {
        setZenMode(false);
      }
      return;
    }

    if (e.code === 'Space') {
      e.preventDefault();
      const nextMode = currentMode === 'tour' ? 'orbit' : 'tour';
      syncMode(nextMode);
      cb.onModeChange?.(nextMode);
      return;
    }

    if (key === 'm' || key === 'M') {
      e.preventDefault();
      const result = cb.onAudioToggle?.();
      if (typeof result === 'boolean') {
        syncAudio(result);
      }
      return;
    }

    if (key >= '1' && key <= '7') {
      const idx = Number(key) - 1;
      const bm = CAMERA_BOOKMARKS[idx];
      if (bm) {
        e.preventDefault();
        highlightBookmark(bm.id);
        if (currentMode !== 'orbit') syncMode('orbit');
        cb.onBookmark?.(bm.id);
      }
    }
  });

  // Initialize visual highlights on mount
  syncTime(currentTime);
  syncMode(currentMode);
  syncAudio(false);

  return {
    setLoadProgress,
    hideLoader,
    syncTime,
    syncMode,
    syncAudio
  };
}
