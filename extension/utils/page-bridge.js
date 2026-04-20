// ─────────────────────────────────────────────────────────────────
//  utils/page-bridge.js  (MAIN world — declared in manifest.json)
//
//  Sends back: { videoDetails, transcript }
//  transcript = [{text, start, duration}] or null
// ─────────────────────────────────────────────────────────────────

(function () {
  const REQ  = '__yt_skipper_request__';
  const RESP = '__yt_skipper_response__';

  function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

  // ── 1. Wait for ytInitialPlayerResponse for this video ────────
  async function waitForPlayer(timeout = 15000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeout) {
      const player = window.ytInitialPlayerResponse;
      if (player) {
        const urlId    = new URLSearchParams(location.search).get('v');
        const playerId = player?.videoDetails?.videoId;

        // Accept player even without captions — dispatch null transcript
        if (!urlId || !playerId || urlId === playerId) {
          const hasCaptions = !!player.captions;
          console.log(`[Bridge] ✅ Player ready — videoId: ${playerId}, hasCaptions: ${hasCaptions}`);
          return player;
        }
        console.log(`[Bridge] ⏳ Stale (${playerId} ≠ ${urlId})`);
      }
      await sleep(500);
    }
    console.warn('[Bridge] ❌ Timed out');
    return null;
  }

  // ── 2. Get best caption track URL ─────────────────────────────
  function getTrackUrl(player) {
    try {
      const tracks = player.captions?.playerCaptionsTracklistRenderer?.captionTracks;
      if (!tracks?.length) {
        console.warn('[Bridge] ⚠️ No caption tracks found for this video');
        return null;
      }
      // Prefer manual English, then auto English, then first track
      const enManual = tracks.find(t => t.languageCode === 'en' && !t.kind);
      const enAuto   = tracks.find(t => t.languageCode === 'en');
      const track    = enManual || enAuto || tracks[0];
      console.log(`[Bridge] 🎙️ Track: ${track.languageCode} ${track.kind || 'manual'} — ${track.name?.simpleText}`);
      return track.baseUrl;
    } catch (e) {
      console.warn('[Bridge] ⚠️ Could not read caption tracks:', e.message);
      return null;
    }
  }

  // ── 3. Parsers ────────────────────────────────────────────────
  function parseJson3(text) {
    if (!text?.trim()) throw new Error('Empty response');
    const json = JSON.parse(text.trim());
    return (json.events || [])
      .filter(e => e.segs?.length)
      .map(e => ({
        text    : e.segs.map(s => s.utf8 || '').join('').replace(/\n/g, ' ').trim(),
        start   : (e.tStartMs    || 0) / 1000,
        duration: (e.dDurationMs || 0) / 1000,
      }))
      .filter(e => e.text);
  }

  function parseXml(text) {
    if (!text?.trim()) throw new Error('Empty response');
    const doc = new DOMParser().parseFromString(text, 'text/xml');
    // srv3 format: <p t="ms" d="ms">text</p>
    const pNodes = Array.from(doc.querySelectorAll('p'));
    if (pNodes.length) {
      return pNodes.map(n => ({
        text    : (n.textContent || '').trim(),
        start   : parseInt(n.getAttribute('t') || '0', 10) / 1000,
        duration: parseInt(n.getAttribute('d') || '0', 10) / 1000,
      })).filter(e => e.text);
    }
    // Legacy: <text start="s" dur="s">text</text>
    return Array.from(doc.querySelectorAll('text')).map(n => ({
      text    : (n.textContent || '').trim(),
      start   : parseFloat(n.getAttribute('start') || '0'),
      duration: parseFloat(n.getAttribute('dur')   || '0'),
    })).filter(e => e.text);
  }

  // ── 4. Fetch one URL ──────────────────────────────────────────
  async function tryFetch(url, fmt, label) {
    try {
      console.log(`[Bridge] 🔄 ${label}`);
      const res = await fetch(url, { credentials: 'include' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const text = await res.text();
      if (!text?.trim()) throw new Error('Empty body');
      console.log(`[Bridge] 📄 ${text.length} chars`);
      const segs = fmt === 'json' ? parseJson3(text) : parseXml(text);
      console.log(`[Bridge] ${segs.length > 0 ? '✅' : '⚠️'} ${segs.length} segments — ${label}`);
      return segs.length > 0 ? segs : null;
    } catch (err) {
      console.warn(`[Bridge] ❌ ${label}:`, err.message);
      return null;
    }
  }

  // ── 5. Try formats in order using the player's own baseUrl ────
  async function fetchTranscript(trackUrl) {
    if (!trackUrl) return null;

    // Strategy 1: baseUrl + json3 (most reliable — uses YouTube's signed URL)
    const u1 = new URL(trackUrl);
    u1.searchParams.set('fmt', 'json3');
    const r1 = await tryFetch(u1.toString(), 'json', 'baseUrl + json3');
    if (r1) return r1;

    // Strategy 2: baseUrl + srv3 XML
    const u2 = new URL(trackUrl);
    u2.searchParams.set('fmt', 'srv3');
    const r2 = await tryFetch(u2.toString(), 'xml', 'baseUrl + srv3/xml');
    if (r2) return r2;

    // Strategy 3: baseUrl with no fmt (raw XML — YouTube's default)
    const u3 = new URL(trackUrl);
    u3.searchParams.delete('fmt');
    const r3 = await tryFetch(u3.toString(), 'xml', 'baseUrl + no-fmt (raw)');
    if (r3) return r3;

    console.error('[Bridge] ❌ All strategies failed — video likely has no accessible captions');
    return null;
  }

  // ── 6. Handle request ─────────────────────────────────────────
  async function handleRequest() {
    console.log('[Bridge] 📨 Request received');
    const player   = await waitForPlayer();
    const trackUrl = player ? getTrackUrl(player) : null;
    const transcript = trackUrl ? await fetchTranscript(trackUrl) : null;

    const payload = player
      ? { videoDetails: player.videoDetails || null, transcript }
      : null;

    document.dispatchEvent(new CustomEvent(RESP, {
      detail: payload ? JSON.stringify(payload) : null,
    }));

    console.log('[Bridge] 📤 Done —',
      transcript ? `${transcript.length} segments` : 'null transcript');
  }

  document.addEventListener(REQ, handleRequest);
  console.log('[Bridge] ✅ Active (MAIN world)');
})();