// ─────────────────────────────────────────────────────────────────
//  background.js  (Service Worker)
//
//  Handles ONLY training data storage via chrome.storage.local.
//  Data is visible in:
//    chrome://extensions → YT Skipper → Service Worker → Inspect
//    → Application → Extension Storage → Local
//
//  Messages handled:
//    TRAINING_SAVE    — save one video's transcript
//    TRAINING_GET_ALL — return all saved entries
//    TRAINING_DELETE  — delete one entry by videoId
//    TRAINING_CLEAR   — wipe everything
// ─────────────────────────────────────────────────────────────────

const STORAGE_KEY = 'yt_skipper_training';

// ── Storage helpers ───────────────────────────────────────────────

function loadAll() {
  return new Promise((resolve) => {
    chrome.storage.local.get(STORAGE_KEY, (result) => {
      resolve(result[STORAGE_KEY] ?? {});
    });
  });
}

function saveAll(data) {
  return new Promise((resolve, reject) => {
    chrome.storage.local.set({ [STORAGE_KEY]: data }, () => {
      if (chrome.runtime.lastError)
        reject(new Error(chrome.runtime.lastError.message));
      else
        resolve();
    });
  });
}

// ── Message handler ───────────────────────────────────────────────

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  handleMessage(msg)
    .then(sendResponse)
    .catch((err) => {
      console.error('[Background] ❌ Error:', err.message);
      sendResponse({ error: err.message });
    });
  return true; // keep channel open for async sendResponse
});

async function handleMessage(msg) {
  switch (msg.type) {

    case 'TRAINING_SAVE': {
      const { videoId, title, author, lengthSeconds, transcript } = msg.payload;
      if (!videoId || !transcript?.length) {
        return { ok: false, reason: 'missing videoId or empty transcript' };
      }
      const data = await loadAll();
      data[videoId] = {
        videoId,
        title        : title         ?? 'Unknown',
        author       : author        ?? 'Unknown',
        lengthSeconds: lengthSeconds ?? 0,
        collectedAt  : new Date().toISOString(),
        transcript,
      };
      await saveAll(data);
      console.log(`[Background] ✅ Saved "${title}" (${transcript.length} segs)`);
      return { ok: true };
    }

    case 'TRAINING_GET_ALL': {
      const data = await loadAll();
      return { entries: Object.values(data) };
    }

    case 'TRAINING_DELETE': {
      const data = await loadAll();
      delete data[msg.videoId];
      await saveAll(data);
      console.log(`[Background] 🗑️ Deleted ${msg.videoId}`);
      return { ok: true };
    }

    case 'TRAINING_CLEAR': {
      await saveAll({});
      console.log('[Background] 🗑️ All data cleared');
      return { ok: true };
    }

    default:
      console.warn('[Background] Unknown message type:', msg.type);
      return { error: `Unknown type: ${msg.type}` };
  }
}

// ── Lifecycle ─────────────────────────────────────────────────────

chrome.runtime.onInstalled.addListener(() => {
  console.log('[Background] ✅ YouTube Skipper installed / updated');
});
