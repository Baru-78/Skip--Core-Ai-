// ─────────────────────────────────────────────────────────────────
//  content.js — YouTube Skipper
// ─────────────────────────────────────────────────────────────────

// Fallback used when no captions are found — wider range for visibility
const FALLBACK_SEGMENTS = [{ start: 5, end: 45 }];  // ← wider demo range
let SKIP_SEGMENTS       = [];
let skipButton          = null;
let progressBarMarkers  = [];

// ── Skip Button ───────────────────────────────────────────────────

function waitForControls() {
  return new Promise(resolve => {
    const el = document.querySelector('.ytp-right-controls');
    if (el) return resolve(el);
    const obs = new MutationObserver(() => {
      const el2 = document.querySelector('.ytp-right-controls');
      if (el2) { obs.disconnect(); resolve(el2); }
    });
    obs.observe(document.body, { childList: true, subtree: true });
  });
}

function createSkipButton() {
  if (skipButton) return skipButton;

  skipButton = document.createElement('button');
  skipButton.id = 'youtube-skipper-button';
  skipButton.textContent = '⏭ Skip Sponsor';

  Object.assign(skipButton.style, {
    position       : 'absolute',
    top            : '20px',
    right          : '20px',
    zIndex         : '2000',
    backgroundColor: 'rgba(0, 0, 0, 0.75)',
    color          : '#fff',
    border         : '1px solid rgba(255, 255, 255, 0.2)',
    borderRadius   : '8px',
    padding        : '12px 24px',
    fontSize       : '15px',
    fontFamily     : '"YouTube Noto", Roboto, Arial, sans-serif',
    fontWeight     : '500',
    cursor         : 'pointer',
    display        : 'none',
    transition     : 'background 0.2s ease, transform 0.1s ease',
    boxShadow      : '0 4px 12px rgba(0,0,0,0.5)',
    backdropFilter : 'blur(8px)',
  });

  skipButton.addEventListener('mouseenter', () => {
    skipButton.style.backgroundColor = 'rgba(255, 255, 255, 0.9)';
    skipButton.style.color = '#000';
    skipButton.style.transform = 'scale(1.02)';
  });
  skipButton.addEventListener('mouseleave', () => {
    skipButton.style.backgroundColor = 'rgba(0, 0, 0, 0.75)';
    skipButton.style.color = '#fff';
    skipButton.style.transform = 'scale(1)';
  });

  skipButton.addEventListener('click', () => {
    if (!video) return;
    const t = video.currentTime;
    for (const seg of SKIP_SEGMENTS) {
      if (t >= seg.start && t < seg.end) {
        console.log(`[Skipper] ⏭ Skipping: ${t.toFixed(1)}s → ${seg.end}s`);
        video.currentTime = seg.end;
        skipButton.style.display = 'none';
        break;
      }
    }
  });

  const player = document.getElementById('movie_player') || document.querySelector('.html5-video-player') || document.body;
  player.appendChild(skipButton);
  console.log('[Skipper] ✅ Skip button overlaid natively onto video player');

  return skipButton;
}

function updateSkipButton() {
  if (!skipButton || !video) return;
  const t = video.currentTime;
  const inSegment = SKIP_SEGMENTS.some(s => t >= s.start && t < s.end);
  skipButton.style.display = inSegment ? 'inline-block' : 'none';
}

// ── Progress Bar Markers ──────────────────────────────────────────

function createProgressBarMarkers() {
  removeProgressBarMarkers();
  if (!video || !SKIP_SEGMENTS.length) return;

  // Try the container first, fall back to the bar itself
  const container = document.querySelector('.ytp-progress-bar-container')
    || document.querySelector('.ytp-progress-bar');

  if (!container || !video.duration || isNaN(video.duration)) {
    console.warn('[Skipper] ⚠️ Progress bar or duration not ready — will retry');
    setTimeout(createProgressBarMarkers, 1000);
    return;
  }

  SKIP_SEGMENTS.forEach(seg => {
    const marker    = document.createElement('div');
    const startPct  = (seg.start / video.duration) * 100;
    const widthPct  = ((seg.end - seg.start) / video.duration) * 100;

    Object.assign(marker.style, {
      position       : 'absolute',
      bottom         : '0',
      left           : `${startPct}%`,
      width          : `${widthPct}%`,
      height         : '100%',
      backgroundColor: 'rgba(255, 50, 50, 0.65)',
      borderLeft     : '2px solid rgba(255,0,0,0.9)',
      borderRight    : '2px solid rgba(255,0,0,0.9)',
      borderRadius   : '2px',
      pointerEvents  : 'none',
      zIndex         : '30',
      boxSizing      : 'border-box',
    });

    marker.className = 'yt-skipper-marker';
    marker.title     = `Sponsor: ${seg.start.toFixed(0)}s – ${seg.end.toFixed(0)}s`;
    container.style.position = 'relative'; // ensure markers are positioned correctly
    container.appendChild(marker);
    progressBarMarkers.push(marker);
  });

  console.log(`[Skipper] ✅ ${progressBarMarkers.length} progress bar marker(s) added`);
}

function removeProgressBarMarkers() {
  progressBarMarkers.forEach(m => m.parentNode?.removeChild(m));
  progressBarMarkers = [];
}

// ── Caption Extraction ────────────────────────────────────────────

async function extractYouTubeCaptions() {
  console.group('[Skipper] extractYouTubeCaptions()');

  const utils = window.ytPlayerResponseUtils;
  if (!utils) {
    console.error('❌ ytPlayerResponseUtils missing — check manifest.json script order');
    console.groupEnd();
    return [];
  }

  console.log('⏳ Requesting captions from bridge…');
  const response = await utils.getYtInitialPlayerResponse();

  if (!response) {
    console.warn('❌ Bridge returned null');
    console.groupEnd();
    return [];
  }

  const { videoDetails, transcript } = response;
  const count = transcript?.length ?? 0;

  console.log('📦 Response:', {
    videoId : videoDetails?.videoId ?? '—',
    title   : videoDetails?.title   ?? '—',
    segments: count,
  });

  if (!transcript || count === 0) {
    console.warn('❌ Empty transcript — video may have no captions');
    console.groupEnd();
    return [];
  }

  console.log(`🎉 ${count} segments received!`);

  // Save to training store
  const videoId = videoDetails?.videoId
    ?? new URLSearchParams(window.location.search).get('v');

  if (videoId && window.trainingStore) {
    window.trainingStore.saveTrainingEntry({
      videoId,
      title        : videoDetails?.title        ?? document.title,
      author       : videoDetails?.author       ?? 'Unknown',
      lengthSeconds: Number(videoDetails?.lengthSeconds ?? 0),
      transcript,
    })
    .then(() => console.log(`💾 Saved — ${videoId}`))
    .catch(err => console.error('❌ Save failed:', err.message));
  }

  console.groupEnd();
  return transcript;
}

// ── Load Skip Segments ────────────────────────────────────────────

async function loadSkipSegments(transcript) {
  console.group('[Skipper] loadSkipSegments()');

  const detector = window.sponsorDetector;
  if (!detector) {
    console.warn('⚠️ sponsorDetector not found — using fallback');
    SKIP_SEGMENTS = [...FALLBACK_SEGMENTS];
    console.groupEnd();
    return;
  }

  let src = transcript;

  if (!src) {
    console.log('⏳ Fetching captions…');
    src = await extractYouTubeCaptions();
  }

  if (!src || src.length === 0) {
    console.warn('⚠️ No captions — using SAMPLE_TRANSCRIPT for demo');
    src = detector.SAMPLE_TRANSCRIPT;
  }

  console.log(`📊 Detecting sponsors in ${src.length} segments…`);
  const ranges = await detector.extractSkipRanges(src);
  SKIP_SEGMENTS = ranges.length > 0 ? ranges : [...FALLBACK_SEGMENTS];

  console.log(`✅ ${SKIP_SEGMENTS.length} skip segment(s):`);
  SKIP_SEGMENTS.forEach((s, i) =>
    console.log(`  ${i + 1}. ${s.start.toFixed(1)}s → ${s.end.toFixed(1)}s (${(s.end - s.start).toFixed(1)}s)`)
  );

  console.groupEnd();

  // Wait for video to have a duration, then draw markers
  ensureMarkersDrawn();
}

// Retry drawing markers until video.duration is available
function ensureMarkersDrawn(attempts = 0) {
  if (video?.duration && !isNaN(video.duration)) {
    createProgressBarMarkers();
  } else if (attempts < 10) {
    setTimeout(() => ensureMarkersDrawn(attempts + 1), 500);
  }
}

// ── Video Element & Listener ──────────────────────────────────────

let video         = null;
let skipAnimFrame = null;
let isPlaying     = false;

function waitForVideo() {
  return new Promise(resolve => {
    const v = document.querySelector('video');
    if (v) return resolve(v);
    const obs = new MutationObserver(() => {
      const el = document.querySelector('video');
      if (el) { obs.disconnect(); resolve(el); }
    });
    obs.observe(document.body, { childList: true, subtree: true });
  });
}

function rafLoop() {
  if (!video || !isPlaying) return;
  updateSkipButton();
  skipAnimFrame = requestAnimationFrame(rafLoop);
}

function onPlay() {
  isPlaying = true;
  if (!skipAnimFrame) skipAnimFrame = requestAnimationFrame(rafLoop);
}
function onPause() {
  isPlaying = false;
  if (skipAnimFrame) { cancelAnimationFrame(skipAnimFrame); skipAnimFrame = null; }
}

// Re-draw markers when duration becomes known (fires on metadata load)
function onMetadata() {
  console.log(`[Skipper] 📐 Duration known: ${video.duration.toFixed(1)}s — redrawing markers`);
  createProgressBarMarkers();
}

async function attachListener(el) {
  video = el;

  if (skipAnimFrame) { cancelAnimationFrame(skipAnimFrame); skipAnimFrame = null; }

  video.removeEventListener('play',             onPlay);
  video.removeEventListener('pause',            onPause);
  video.removeEventListener('loadedmetadata',   onMetadata);

  video.addEventListener('play',            onPlay);
  video.addEventListener('pause',           onPause);
  video.addEventListener('loadedmetadata',  onMetadata);

  isPlaying = !video.paused;

  await waitForControls();
  createSkipButton();

  // Draw markers — duration may or may not be ready yet
  ensureMarkersDrawn();

  if (isPlaying) skipAnimFrame = requestAnimationFrame(rafLoop);

  console.log('[Skipper] ✅ Listener attached —',
    `playing: ${isPlaying}, duration: ${video.duration?.toFixed(1) ?? '?'}s`);
}

// ── Init & SPA Navigation ─────────────────────────────────────────

async function init(transcript) {
  console.log('[Skipper] 🚀 Initializing…');
  await loadSkipSegments(transcript);
  const el = await waitForVideo();
  await attachListener(el);
  console.log('[Skipper] ✅ Ready');
}

document.addEventListener('yt-navigate-finish', () => {
  if (location.pathname === '/watch') {
    console.log('\n[Skipper] 📺 New video — reinitializing…');
    if (skipAnimFrame) { cancelAnimationFrame(skipAnimFrame); skipAnimFrame = null; }
    if (skipButton) { skipButton.remove(); skipButton = null; }
    removeProgressBarMarkers();
    SKIP_SEGMENTS = [];
    init();
  }
});

console.log('[Skipper] ✅ Extension loaded');
init();