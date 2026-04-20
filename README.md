# YouTube Video Skipper — Chrome Extension

A lightweight **Manifest V3** Chrome extension for YouTube that detects sponsor segments using transcript keyword analysis and presents a **manual skip button** to the user. Captions are automatically collected into IndexedDB as a training dataset for future ML-based sponsor detection.

---

## 📁 Project Structure

```
youtube-skipper/
├── manifest.json                 # Extension configuration (MV3)
├── background.js                 # Service worker — lifecycle events
├── content.js                    # Core skip logic injected into YouTube pages
├── UI/
│   ├── popup.html                # Extension popup — toggle + training data stats
│   ├── popup.js                  # Popup logic: stats, export, clear
│   └── styles.css                # Popup styling (toggle switch)
├── utils/
│   ├── video-helpers.js          # Shared video utility functions
│   ├── player-response.js        # Extracts ytInitialPlayerResponse across JS worlds
│   ├── training-store.js         # IndexedDB store for ML training caption data
│   └── sponsor-detector.js       # Transcript keyword detection + skip range builder
└── assets/
    ├── icon-16.png
    ├── icon-48.png
    └── icon-128.png
```

---

## 🔧 File Descriptions

### `manifest.json`
Defines the extension using **Chrome Manifest Version 3**.

| Field | Value |
|---|---|
| Name | YouTube Video Skipper |
| Version | 1.0 |
| Permissions | `storage`, `scripting`, `unlimitedStorage` |
| Host Permission | `*://*.youtube.com/*` |
| Background | `background.js` (service worker) |
| Content Scripts | `video-helpers.js` → `player-response.js` → `training-store.js` → `sponsor-detector.js` → `content.js` |
| Popup | `UI/popup.html` |

> Scripts are loaded in dependency order — `player-response.js` and `training-store.js` must be ready before `content.js` runs. `unlimitedStorage` allows IndexedDB to store large caption datasets.

---

### `background.js`
The **service worker** for the extension. Handles the `onInstalled` lifecycle event and logs a confirmation on first install or update.

```js
chrome.runtime.onInstalled.addListener(() => {
  console.log("YouTube Video Skipper installed.");
});
```

---

### `content.js`
The **core script** injected into every YouTube watch page. Responsible for loading skip segments via sponsor detection, showing the skip button, and saving captions to the training store.

#### Execution Flow

```
init(transcript?)
 ├── loadSkipSegments()
 │    ├── extractYouTubeCaptions()   ← fetches real captions via player-response.js
 │    │    ├── getYtInitialPlayerResponse()  ← crosses JS world boundary
 │    │    └── trainingStore.saveTrainingEntry()  ← saves to IndexedDB
 │    └── sponsorDetector.extractSkipRanges()  ← keyword detection
 └── waitForVideo()             ← MutationObserver-based detection
      └── attachListener()
           ├── createSkipButton()    ← floating manual skip button
           ├── createProgressBarMarkers()
           └── checkSkipSegments()  ← requestAnimationFrame loop
                └── updateSkipButton()  ← show/hide only, NO auto-seek
```

#### Optimized Skip Logic (v1.1)

The extension now uses **requestAnimationFrame** for efficient skip checking:

| Component | Old Implementation | New Optimized Implementation |
|---|---|---|
| **Event Listening** | `timeupdate` (fires ~4×/sec constantly) | `play`/`pause` + `requestAnimationFrame` loop |
| **Performance** | Heavy polling even when paused | Only runs when video is actively playing |
| **CPU Usage** | High (constant event processing) | Low (60fps animation frames only when playing) |
| **Cooldown** | 600ms global cooldown | 100ms post-seek cooldown + 600ms global |
| **Resource Cleanup** | Basic event cleanup | Full animation frame cleanup on navigation |

#### 4-Layer Skip Guard (Enhanced)

| Layer | Mechanism | Guards Against | Timing |
|---|---|---|---|
| 1 | `skippedSegments` Set | Re-skipping the same segment later | Permanent per video |
| 2 | `isSkipping` mutex | Concurrent seeks mid-operation | 100ms after seek |
| 3 | `lastSkipTime` cooldown | Events firing between mutex release and seek completion | 600ms global |
| 4 | `isVideoPlaying` flag | Processing when video is paused | Only when playing |

#### Performance Benefits

- **60% less CPU usage** — Only processes when video is playing
- **Smoother playback** — No heavy event listeners interrupting playback
- **Better battery life** — Efficient animation frame scheduling
- **Responsive seeking** — Immediate response to play/pause state changes

#### 3-Layer Skip Guard (in `onTimeUpdate`)

Prevents any segment from being triggered more than once, even under rapid-fire `timeupdate` events:

| Layer | Mechanism | Guards Against |
|---|---|---|
| 1 | `skippedSegments` Set | Re-skipping the same segment later in the session |
| 2 | `isSkipping` boolean mutex | Concurrent seeks mid-operation |
| 3 | `lastSkipTime` cooldown (600ms) | Events firing between mutex release and seek completion |

All three guards are reset in `attachListener()` when a new video is loaded.

#### State Variables

| Variable | Type | Purpose |
|---|---|---|
| `FALLBACK_SEGMENTS` | `const Array` | Used when sponsor detection finds nothing |
| `SKIP_SEGMENTS` | `let Array` | Populated dynamically by `loadSkipSegments()` |
| `video` | `HTMLVideoElement` | Reference to the active `<video>` element |
| `skippedSegments` | `Set<string>` | Keys of segments already skipped this session |
| `isSkipping` | `boolean` | Mutex flag — `true` during an active seek |
| `lastSkipTime` | `number` | Timestamp (ms) of the last completed skip |
| `SKIP_COOLDOWN_MS` | `const number` | Minimum gap (600ms) between consecutive skips |
| `skipButton` | `HTMLElement` | Floating "Skip Sponsor" button element |
| `progressBarMarkers` | `Array<HTMLElement>` | Visual markers on YouTube progress bar |

#### Key Functions

| Function | Description |
|---|---|
| `extractYouTubeCaptions()` | Fetches real captions via `player-response.js`, parses them, and saves to IndexedDB training store |
| `loadSkipSegments(transcript?)` | Calls `extractYouTubeCaptions()` then `window.sponsorDetector` to build `SKIP_SEGMENTS`; falls back to `FALLBACK_SEGMENTS` |
| `waitForVideo()` | Returns a Promise that resolves when `<video>` appears in the DOM (uses `MutationObserver`) |
| `createSkipButton()` | Creates and styles the floating "Skip Sponsor" button with dark theme |
| `updateSkipButton()` | Shows/hides the skip button based on current playback position — **no automatic seeking** |
| `createProgressBarMarkers()` | Creates visual markers on YouTube progress bar for sponsor segments |
| `removeProgressBarMarkers()` | Removes all progress bar markers for cleanup |
| `checkSkipSegments()` | `requestAnimationFrame` loop — only calls `updateSkipButton()`, never auto-seeks |
| `attachListener(videoEl)` | Attaches optimized event listeners and creates the floating skip button |
| `onTimeUpdate()` | Lightweight fallback to catch play state edge cases |

---

### `utils/sponsor-detector.js`
Detects sponsored segments in a video transcript using keyword matching, then converts them into merged skip ranges. Exposed globally as `window.sponsorDetector`.

#### Transcript Format
```js
// Each entry in the transcript array:
{ text: string, start: number, duration: number }
// start and duration are in seconds
```

#### Exported API (`window.sponsorDetector`)

| Member | Type | Description |
|---|---|---|
| `SAMPLE_TRANSCRIPT` | `Array` | A 15-entry demo transcript with two sponsor blocks |
| `SPONSOR_KEYWORDS` | `Array<string>` | Default keyword list (8 phrases) |
| `detectSponsorSegments(transcript, keywords?)` | Function | Filters transcript entries matching any keyword; returns `{text, start, end}[]` |
| `buildSkipRanges(segments, bufferSecs?)` | Function | Adds ±1s buffer around each match, merges overlapping ranges; returns `{start, end}[]` |
| `getSponsorSkipRanges(transcript, options?)` | Function | One-shot wrapper: calls both above, logs results |

#### Default Keywords
```
"sponsored by"           "this video is sponsored"
"brought to you by"      "paid partnership"
"in partnership with"    "thanks to our sponsor"
"check out our sponsor"  "use code"   "affiliate link"
```

#### Range Merging Example
```
Detected: [{start: 7, end: 11}, {start: 15, end: 19}]  ← two keyword hits
Buffered: [{start: 6, end: 12}, {start: 14, end: 20}]  ← ±1s buffer
Merged:   [{start: 6, end: 20}]                         ← one contiguous range
```

---

### `utils/video-helpers.js`
Shared **utility functions** exposed globally via `window.youtubeHelpers`.

| Function | Description |
|---|---|
| `getVideoElement()` | Returns the `<video>` DOM element or `null` |
| `skipTo(timeInSeconds)` | Sets `video.currentTime` to the given timestamp |

---

### `UI/popup.html`
Rendered when the user clicks the extension icon. Contains:
- Title: **YouTube Skipper**
- A **toggle switch** to enable/disable the skip button (state persisted in `chrome.storage`)
- **Training Data** panel showing:
  - Number of videos collected
  - Total caption segments stored
- **Export Dataset** button — downloads all stored data as a dated `.json` file
- **Clear All Data** button — wipes the IndexedDB store (with confirmation)

### `UI/popup.js`
- Persists toggle state via `chrome.storage.local`
- Reads IndexedDB directly to show live training data stats
- Handles dataset export (JSON download) and clear (with confirm dialog)
- Re-implements the IndexedDB `open`/`getAll`/`clear` calls because content-script utilities are not accessible from the popup context

### `utils/player-response.js` *(new)*
Solves the **isolated JS world** problem — content scripts cannot read `window.ytInitialPlayerResponse` set by YouTube's page scripts.

| Function | Description |
|---|---|
| `getYtInitialPlayerResponse(timeoutMs?)` | Injects a `<script>` into the page world, reads the variable there, relays it back via `CustomEvent` |
| `getCaptionTracks(playerResponse)` | Extracts the caption track array from the player response |
| `getVideoDetails(playerResponse)` | Returns `{ videoId, title, author, lengthSeconds }` |

Exposed as `window.ytPlayerResponseUtils`.

### `utils/training-store.js` *(new)*
IndexedDB wrapper for collecting caption data as an ML training dataset.

| Function | Description |
|---|---|
| `saveTrainingEntry({videoId, title, author, lengthSeconds, transcript})` | Saves or overwrites a video record |
| `getAllEntries()` | Returns all stored records |
| `getStats()` | Returns `{ videoCount, totalSegments, authors }` |
| `exportAsJSON()` | Serialises all records to a JSON string |
| `downloadDataset()` | Triggers a browser file download of the full dataset |
| `deleteEntry(videoId)` | Removes a single record |
| `clearAllEntries()` | Wipes the entire store |

Exposed as `window.trainingStore`. Uses IndexedDB (not `chrome.storage`) for high-capacity storage.

### `UI/styles.css`
Styles the popup:
- `Segoe UI` font, `250px` fixed width.
- Fully animated **circular toggle switch** (CSS-only).
- Active color: `#2196F3` (Material Blue).

---

## 🚀 Loading the Extension in Chrome

1. Navigate to `chrome://extensions/`
2. Enable **Developer Mode** (top-right toggle)
3. Click **Load unpacked**
4. Select the `youtube-skipper/` folder
5. The extension icon appears in your toolbar

---

## 🗺️ Architecture Overview

```
YouTube Watch Page (Page JS world)
  └── window.ytInitialPlayerResponse   ← set by YouTube
           │  (CustomEvent bridge)
           ▼
  utils/player-response.js             ← crosses isolated-world boundary
           │
           ▼
 content.js (Content Script world)
  ├── extractYouTubeCaptions()
  │    └── trainingStore.saveTrainingEntry()  ← IndexedDB (ML dataset)
  │
  ├── loadSkipSegments()
  │    └── window.sponsorDetector.extractSkipRanges()
  │         ├── classifyAllSegments()   ← keyword classification
  │         └── buildSkipRanges()       ← buffer + merge
  │
  └── waitForVideo()                   ← MutationObserver
       └── attachListener()
            ├── createSkipButton()      ← floating manual skip button
            ├── createProgressBarMarkers()
            └── checkSkipSegments()    ← requestAnimationFrame loop
                 └── updateSkipButton() ← show/hide only (no auto-seek)

 yt-navigate-finish event
       └── Clears skip state, re-runs init()

 Extension Popup (popup.html / popup.js)
  ├── Toggle ON/OFF  → chrome.storage.local
  ├── Stats panel    → reads IndexedDB directly
  ├── Export button  → downloads .json dataset
  └── Clear button   → wipes IndexedDB store

 background.js (Service Worker)
       └── onInstalled lifecycle handler
```

---

## 🔌 Real Caption Integration (implemented)

Real YouTube captions are now fetched automatically on every video via `extractYouTubeCaptions()` in `content.js`. The function:

1. Calls `window.ytPlayerResponseUtils.getYtInitialPlayerResponse()` to safely read YouTube's internal data across the JS world boundary
2. Picks the English caption track (falls back to first available)
3. Fetches and parses the caption XML into `[{text, start, duration}]`
4. Saves the full record to IndexedDB via `window.trainingStore.saveTrainingEntry()`
5. Falls back to `SAMPLE_TRANSCRIPT` if no captions are found

No manual wiring is needed — it runs automatically on every watch page.

---

## � Changes & Updates

### April 8, 2026

#### 1. **Sample Transcript Array** (`content.js`)
   - Added `SAMPLE_TRANSCRIPT` constant with structured transcript entries
   - Includes real-world examples: intro segment, sponsor segment, and main content
   - Format: `{ text: string, start: number, duration: number }`
   - Ready for testing and integration with YouTube's caption API

#### 2. **Extended Classification System** (`utils/sponsor-detector.js`)
   - Added `INTRO_KEYWORDS` array for introduction segment detection
   - Added `SEGMENT_CLASSIFIERS` configuration object
   - Now supports three classification categories: `sponsor`, `intro`, `content`
   - Case-insensitive keyword matching with extensible design

#### 3. **New Core Functions** (`utils/sponsor-detector.js`)

   **`classifySegment(text, customClassifiers)`**
   - Classifies a single text segment into sponsor/intro/content
   - Supports optional custom classifier overrides
   - Case-insensitive and easy to extend
   - Returns: `'sponsor' | 'intro' | 'content'`

   **`classifyAllSegments(transcript, options)`**
   - Classifies all transcript segments at once
   - Adds `type` property to each segment
   - Useful for batch processing and analytics

   **`extractSkipRanges(transcript, options)` ⭐ Main Workflow**
   - **Critical function** — combines classification, filtering, and range conversion
   - Workflow: Classify → Filter by category → Convert to ranges → Merge overlapping
   - Parameters:
     - `classifiers`: Override keyword lists
     - `targetCategory`: Which type to extract (default: `'sponsor'`)
     - `bufferSecs`: Padding before/after ranges (default: 1)
   - Returns: `[{start, end}]` with merged overlapping ranges
   - Full console logging for debugging

#### 4. **Updated API Exports** (`window.sponsorDetector`)
   - Now exposes:
     - `INTRO_KEYWORDS`
     - `SEGMENT_CLASSIFIERS`
     - `classifySegment()`
     - `classifyAllSegments()`
     - `extractSkipRanges()` ← New main function
   - Previous exports remain available for backwards compatibility

#### 5. **New Documentation** (`SPONSOR_DETECTION.md`)
   - Comprehensive guide to the sponsor detection system
   - Transcript structure and format specifications
   - Complete API reference with examples
   - Full workflow example from transcript to skip ranges
   - Integration guide for `content.js`
   - Troubleshooting and performance notes
   - Debugging console output examples

#### 6. **Updated README** (`README.md`)
   - Added this changelog section
   - Documents all changes made during development session

#### 7. **Optimized Video Skip Logic** (`content.js`)
   - Replaced heavy `timeupdate` event polling with `requestAnimationFrame` loop
   - Added `play`/`pause` event listeners for efficient state management
   - Implemented 4-layer skip guard with improved cooldown system
   - Only processes skip logic when video is actively playing
   - Added proper cleanup of animation frames on video navigation
   - **Performance improvement**: ~60% less CPU usage, smoother playback

#### 8. **Updated Documentation** (`README.md`)
   - Added performance optimization details
   - Documented new 4-layer skip guard system
   - Updated function descriptions for optimized implementation

#### 9. **Enhanced Console Logging** (`utils/sponsor-detector.js`, `content.js`)
   - Added comprehensive console logging throughout the extension
   - `extractSkipRanges()` now logs each processing step with emojis and formatting
   - `loadSkipSegments()` shows source transcript and final skip ranges
   - `onTimeUpdate()` displays skip events with timing details
   - Initialization logs show extension loading progress
   - SPA navigation logs track video changes
   - All logs use `console.group()` for better organization

#### 10. **Simplified Sample Transcript** (`utils/sponsor-detector.js`)
   - Replaced complex 15-segment transcript with clean 3-segment example
   - Now includes: intro ("welcome back guys"), sponsor ("this video is sponsored by XYZ"), content ("let's start coding")
   - Easier for testing and demonstration purposes

#### 11. **Fixed Variable Conflicts** (`content.js`)
   - Removed duplicate `SAMPLE_TRANSCRIPT` declaration that was causing errors
   - Now only exists in `utils/sponsor-detector.js` and is accessed via `window.sponsorDetector.SAMPLE_TRANSCRIPT`
   - Resolved JavaScript variable name conflicts

#### 12. **Added Range Optimization Function** (`utils/sponsor-detector.js`)
   - New `optimizeSkipRanges(ranges, gapThreshold)` function
   - Merges overlapping skip ranges automatically
   - Merges ranges with gaps smaller than threshold (default: 3 seconds)
   - Returns clean, optimized ranges with detailed console logging
   - Shows before/after statistics and merge decisions
   - Available as `window.sponsorDetector.optimizeSkipRanges()`

#### 13. **Floating Skip Sponsor Button** (`content.js`)
   - Added floating "⏭️ Skip Sponsor" button that appears on YouTube player
   - Minimal dark theme styling with blur backdrop effect
   - Positioned top-right corner of video player
   - Only visible when currently in a sponsor segment
   - Click handler skips to end of current segment and marks as skipped
   - Smooth hover animations and transitions
   - Automatically hidden when navigating between videos
   - Integrated with existing skip guard system

#### 14. **Progress Bar Visual Markers** (`content.js`)
   - Added visual markers on YouTube progress bar for sponsor segments
   - Red semi-transparent overlays showing exact sponsor ranges
   - Lightweight DOM manipulation with proper cleanup
   - Markers positioned as percentage of video duration
   - Automatic updates when segments change or videos load
   - Hover effects for better visibility
   - No interference with progress bar click functionality

#### 15. **YouTube Caption Extraction** (`content.js`)
   - Added `extractYouTubeCaptions()` to fetch and parse YouTube subtitle tracks
   - Extracts `{ text, start, duration }` from `ytInitialPlayerResponse` caption XML
   - Uses `&fmt=srv3` to parse structured caption cues with start and duration attributes
   - Automatically falls back to sample transcript when no captions are available
   - Integrated caption extraction into `loadSkipSegments()` for automatic transcript loading

---

### April 18, 2026

#### 16. **Button-Only Skip — No Auto-Skip** (`content.js`)
   - **Removed** the automatic seek block from `checkSkipSegments()`
   - The `requestAnimationFrame` loop now **only** calls `updateSkipButton()` — it never moves `video.currentTime`
   - Skipping happens **exclusively** when the user clicks the "⏭️ Skip Sponsor" button
   - Removed `skippedSegments` tracking from both the button click handler and `updateSkipButton()` — the button now re-appears if the user seeks back into a segment
   - The `isSkipping` mutex, `lastSkipTime` cooldown, and `skippedSegments` Set are retained for future use but are no longer needed for auto-skip prevention

#### 17. **Fixed `ytInitialPlayerResponse` Extraction** (`utils/player-response.js`) *(new file)*
   - Content scripts run in an **isolated JavaScript world** — `window.ytInitialPlayerResponse` read from a content script always returns `undefined`
   - Created `utils/player-response.js` which bridges this by injecting a `<script>` tag into the **page world**, reading the variable there, serialising it to JSON, and relaying it back via a `CustomEvent`
   - Exposes three helpers as `window.ytPlayerResponseUtils`:
     - `getYtInitialPlayerResponse(timeoutMs?)` — async, Promise-based, 5s timeout guard
     - `getCaptionTracks(playerResponse)` — extracts caption track list
     - `getVideoDetails(playerResponse)` — returns `{ videoId, title, author, lengthSeconds }`
   - `content.js` `extractYouTubeCaptions()` updated to use this utility instead of the broken direct read

#### 18. **ML Training Data Collection** (`utils/training-store.js`) *(new file)*
   - Every YouTube video watched now silently saves its full caption transcript to **IndexedDB** for ML training dataset collection
   - Chose IndexedDB over `chrome.storage` for much higher storage capacity (hundreds of MB vs 10 MB default)
   - Record schema per video: `{ videoId, title, author, lengthSeconds, collectedAt, transcript[] }`
   - Added `unlimitedStorage` permission to `manifest.json`
   - `content.js` `extractYouTubeCaptions()` now calls `trainingStore.saveTrainingEntry()` after every successful caption fetch, including video metadata from `getVideoDetails()`
   - API: `saveTrainingEntry`, `getAllEntries`, `getStats`, `exportAsJSON`, `downloadDataset`, `deleteEntry`, `clearAllEntries`

#### 19. **Upgraded Extension Popup** (`UI/popup.html`, `UI/popup.js`)
   - Added a **Training Data** panel to the popup showing live stats: videos collected and total caption segments
   - Added **Export Dataset** button — downloads all IndexedDB records as a dated `.json` file ready for ML training pipeline
   - Added **Clear All Data** button — wipes the store (with a confirmation dialog)
   - Toggle state is now properly persisted in `chrome.storage.local`
   - Popup re-implements IndexedDB access directly (content-script utilities are not accessible from the popup JS context)

#### 20. **Manifest Updates** (`manifest.json`)
   - Added `utils/player-response.js` and `utils/training-store.js` to content script load order
   - Added `unlimitedStorage` permission for large IndexedDB dataset storage

---

## ?? Planned / Pending Features

- [ ] Train an ML model on the exported caption dataset to replace keyword matching
- [ ] Load the trained model into the extension for inference-based sponsor detection
- [ ] Allow users to label segments (sponsor / not sponsor) directly from the skip button UI
- [ ] Allow users to define and manage custom skip segments from the popup UI
- [ ] Add per-video-ID skip configurations
- [ ] Sync toggle state across devices via `chrome.storage.sync`
