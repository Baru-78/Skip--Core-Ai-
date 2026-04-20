// ─────────────────────────────────────────────────────────────────
//  utils/page-bridge.js  (FINAL — MAXIMUM CAPTION RETRIEVAL)
// ─────────────────────────────────────────────────────────────────

(function () {
  const REQ  = '__yt_skipper_request__';
  const RESP = '__yt_skipper_response__';

  function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

  // ── 1. Wait for player ─────────────────────────────────────────
  async function waitForPlayer(timeout = 15000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeout) {
      const player = window.ytInitialPlayerResponse;
      if (player) {
        const urlId    = new URLSearchParams(location.search).get('v');
        const playerId = player?.videoDetails?.videoId;

        if (!urlId || !playerId || urlId === playerId) {
          console.log(`[Bridge] ✅ Player ready — ${playerId}`);
          return player;
        }
      }
      await sleep(500);
    }
    console.warn('[Bridge] ❌ Timed out');
    return null;
  }

  // ── 2. Get caption track ───────────────────────────────────────
  function getTrackUrl(player) {
    try {
      const tracks =
        player?.captions?.playerCaptionsTracklistRenderer?.captionTracks ||
        player?.captions?.playerCaptionsRenderer?.captionTracks ||
        [];

      console.log('[Bridge] 🎯 Tracks:', tracks);

      if (!tracks.length) return null;

      const enManual = tracks.find(t => t.languageCode === 'en' && !t.kind);
      const enAuto   = tracks.find(t => t.languageCode === 'en');
      const track    = enManual || enAuto || tracks[0];

      return track.baseUrl;
    } catch (e) {
      console.warn('[Bridge] ❌ Track error:', e.message);
      return null;
    }
  }

  // ── 3. Parsers ────────────────────────────────────────────────
  function parseJson3(text) {
    const json = JSON.parse(text);
    return (json.events || [])
      .filter(e => e.segs)
      .map(e => ({
        text    : e.segs.map(s => s.utf8).join('').replace(/\n/g, ' ').trim(),
        start   : (e.tStartMs || 0) / 1000,
        duration: (e.dDurationMs || 0) / 1000,
      }))
      .filter(e => e.text);
  }

  function parseXml(text) {
    const doc = new DOMParser().parseFromString(text, 'text/xml');
    return Array.from(doc.querySelectorAll('text')).map(n => ({
      text    : n.textContent.trim(),
      start   : parseFloat(n.getAttribute('start') || '0'),
      duration: parseFloat(n.getAttribute('dur') || '0'),
    })).filter(e => e.text);
  }

  // ── 4. Fetch methods ──────────────────────────────────────────
  async function tryFetch(url, type) {
    try {
      const res = await fetch(url, { credentials: 'include' });
      const text = await res.text();
      if (!text.trim()) throw new Error('Empty');

      return type === 'json' ? parseJson3(text) : parseXml(text);
    } catch (e) {
      return null;
    }
  }

  // ── 5. ytplayer API fallback (🔥 KEY FIX) ─────────────────────
  async function getCaptionsViaPlayerAPI() {
    try {
      const player = document.querySelector('#movie_player');
      if (!player || !player.getOption) return null;

      const tracks = player.getOption('captions', 'tracklist', {});
      if (!tracks || !tracks.length) return null;

      const track = tracks.find(t => t.languageCode === 'en') || tracks[0];

      console.log('[Bridge] 🚀 ytplayer fallback');

      const url = track.baseUrl + '&fmt=json3';
      const res = await fetch(url);
      const text = await res.text();

      return parseJson3(text);
    } catch {
      return null;
    }
  }

  // ── 6. DOM captions fallback ──────────────────────────────────
  function getLiveCaptionsFromDOM() {
    const nodes = document.querySelectorAll('.ytp-caption-segment');
    if (!nodes.length) return null;

    console.log('[Bridge] 🧩 DOM fallback');

    const text = Array.from(nodes).map(n => n.textContent).join(' ');

    return [{
      text,
      start: 0,
      duration: 9999
    }];
  }

  // ── 7. Main transcript fetch ──────────────────────────────────
  async function fetchTranscript(trackUrl) {
    if (trackUrl) {
      const u1 = new URL(trackUrl);
      u1.searchParams.set('fmt', 'json3');
      const r1 = await tryFetch(u1, 'json');
      if (r1) return r1;

      const u2 = new URL(trackUrl);
      u2.searchParams.set('fmt', 'srv3');
      const r2 = await tryFetch(u2, 'xml');
      if (r2) return r2;

      const u3 = new URL(trackUrl);
      u3.searchParams.delete('fmt');
      const r3 = await tryFetch(u3, 'xml');
      if (r3) return r3;
    }

    // 🔥 fallback 1
    const ytPlayer = await getCaptionsViaPlayerAPI();
    if (ytPlayer) return ytPlayer;

    // 🔥 fallback 2
    const dom = getLiveCaptionsFromDOM();
    if (dom) return dom;

    return null;
  }

  // ── 8. Handle request ─────────────────────────────────────────
  async function handleRequest() {
    const player = await waitForPlayer();
    const trackUrl = player ? getTrackUrl(player) : null;
    const transcript = await fetchTranscript(trackUrl);

    const payload = player
      ? { videoDetails: player.videoDetails || null, transcript }
      : null;

    document.dispatchEvent(new CustomEvent(RESP, {
      detail: payload ? JSON.stringify(payload) : null,
    }));

    console.log('[Bridge] DONE:', transcript ? transcript.length : 'null');
  }

  document.addEventListener(REQ, handleRequest);
  console.log('[Bridge] 🚀 FINAL VERSION ACTIVE');
})();