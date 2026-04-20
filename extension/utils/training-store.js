// ─────────────────────────────────────────────────────────────────
//  utils/training-store.js  (content script side)
//
//  Sends caption data to background.js via chrome.runtime.sendMessage.
//  Background stores it in chrome.storage.local — this means the
//  data lives under the EXTENSION origin, visible in the extension's
//  own DevTools (Application → Extension Storage).
//
//  WHY MESSAGE PASSING?
//  Content scripts can't reliably write to chrome.storage.local in
//  all MV3 configurations. Routing through background.js is the
//  correct MV3 pattern and keeps data in the extension's DevTools.
// ─────────────────────────────────────────────────────────────────

/**
 * Sends a message to background.js and returns the response.
 */
function _send(msg) {
  return new Promise((resolve, reject) => {
    chrome.runtime.sendMessage(msg, (response) => {
      if (chrome.runtime.lastError) {
        reject(new Error(chrome.runtime.lastError.message));
      } else {
        resolve(response);
      }
    });
  });
}

/**
 * Saves caption data for a video.
 */
async function saveTrainingEntry({ videoId, title, author, lengthSeconds, transcript }) {
  if (!videoId || !transcript?.length) {
    console.warn('[TrainingStore] Skipping save — missing videoId or empty transcript');
    return;
  }
  try {
    const res = await _send({
      type: 'TRAINING_SAVE',
      payload: { videoId, title, author, lengthSeconds, transcript },
    });
    console.log(`[TrainingStore] ✅ Saved "${title}" (${transcript.length} segments)`);
    return res;
  } catch (err) {
    console.error('[TrainingStore] ❌ Save failed:', err.message);
  }
}

/**
 * Retrieves all stored training entries.
 */
async function getAllEntries() {
  try {
    const res = await _send({ type: 'TRAINING_GET_ALL' });
    return res?.entries ?? [];
  } catch (err) {
    console.error('[TrainingStore] ❌ getAllEntries failed:', err.message);
    return [];
  }
}

/**
 * Returns summary stats.
 */
async function getStats() {
  const entries = await getAllEntries();
  return {
    videoCount    : entries.length,
    totalSegments : entries.reduce((s, e) => s + (e.transcript?.length ?? 0), 0),
    authors       : [...new Set(entries.map(e => e.author).filter(Boolean))],
  };
}

/**
 * Exports all data as a JSON string.
 */
async function exportAsJSON() {
  const entries = await getAllEntries();
  return JSON.stringify(entries, null, 2);
}

/**
 * Triggers a browser download of the dataset.
 */
async function downloadDataset() {
  const json     = await exportAsJSON();
  const blob     = new Blob([json], { type: 'application/json' });
  const url      = URL.createObjectURL(blob);
  const filename = `yt_skipper_training_${new Date().toISOString().slice(0, 10)}.json`;
  const a        = Object.assign(document.createElement('a'), { href: url, download: filename });
  a.click();
  URL.revokeObjectURL(url);
  console.log(`[TrainingStore] 📥 Downloaded: ${filename}`);
}

/**
 * Deletes a single entry by videoId.
 */
async function deleteEntry(videoId) {
  return _send({ type: 'TRAINING_DELETE', videoId });
}

/**
 * Clears ALL stored data.
 */
async function clearAllEntries() {
  return _send({ type: 'TRAINING_CLEAR' });
}

window.trainingStore = {
  saveTrainingEntry,
  getAllEntries,
  getStats,
  exportAsJSON,
  downloadDataset,
  deleteEntry,
  clearAllEntries,
};