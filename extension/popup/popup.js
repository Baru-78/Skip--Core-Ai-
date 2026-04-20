// ── popup.js ──────────────────────────────────────────────────────
const DB_NAME = "yt_skipper_training";
const DB_VERSION = 1;
const STORE_NAME = "captions";

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = (e) => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "videoId" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function getAllEntries() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const req = db.transaction(STORE_NAME, "readonly").objectStore(STORE_NAME).getAll();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function clearAllEntries() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const req = db.transaction(STORE_NAME, "readwrite").objectStore(STORE_NAME).clear();
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

// ── UI Listeners ──────────────────────────────────────────────────

async function updateStats() {
  try {
    const data = await getAllEntries();
    const countEl = document.getElementById("dataCount");
    if (countEl) {
      countEl.textContent = `${data.length} videos stored`;
    }
  } catch (err) {
    console.error("Failed to load DB stats:", err);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  updateStats();

  document.getElementById("exportBtn").addEventListener("click", async () => {
    const data = await getAllEntries();
    if (data.length === 0) {
      alert("No data to export!");
      return;
    }
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `skipcore_ai_training_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  document.getElementById("clearBtn").addEventListener("click", async () => {
    if (confirm("Are you sure you want to clear all SkipCore tracking data?")) {
      await clearAllEntries();
      await updateStats();
    }
  });
});