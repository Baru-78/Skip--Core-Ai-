# Sponsor Detection & Segment Classification

This document covers the sponsor detection system and segment classification utilities in the YouTube Skipper extension.

---

## Transcript Array Structure

The core data structure for the sponsor detection system is a **transcript array** containing segment objects with the following properties:

```javascript
{
  text: string,      // The transcribed or provided text content
  start: number,     // Start time in seconds from video beginning
  duration: number   // Duration of the segment in seconds
}
```

### Example Transcript Array

```javascript
const SAMPLE_TRANSCRIPT = [
  // Intro segment
  {
    text: "Welcome to the channel! Thanks for tuning in.",
    start: 0,
    duration: 10
  },
  {
    text: "Today we're covering the best tech gadgets of 2024.",
    start: 10,
    duration: 8
  },
  // Sponsor segment
  {
    text: "This video is sponsored by TechMax. Get 20% off your first purchase with code TECH20 at techmax.com.",
    start: 18,
    duration: 20
  },
  {
    text: "Now back to the content.",
    start: 38,
    duration: 4
  },
  // Main content
  {
    text: "Let's start with the first gadget: the new A800 smartwatch.",
    start: 42,
    duration: 15
  },
  {
    text: "It features a stunning AMOLED display and 7-day battery life.",
    start: 57,
    duration: 12
  },
];
```

---

## Classification System

The extension uses a keyword-based classification system to categorize transcript segments into three types:

- **sponsor** — Promotional/advertisement content
- **intro** — Channel introduction and calls-to-action
- **content** — Main video content

### Classification Keywords

#### Sponsor Keywords
- "sponsored by"
- "this video is sponsored"
- "brought to you by"
- "paid partnership"
- "in partnership with"
- "thanks to our sponsor"
- "check out our sponsor"
- "use code"
- "affiliate link"

#### Intro Keywords
- "welcome"
- "thanks for watching"
- "subscribe"
- "hit the bell"
- "channel"
- "intro"
- "hey guys"
- "what's up"
- "thank you for tuning in"

### Extending Keywords

Add custom keywords by modifying the classifier objects:

```javascript
const customClassifiers = {
  sponsor: [...window.sponsorDetector.SPONSOR_KEYWORDS, "ad break", "advertisement"],
  intro: [...window.sponsorDetector.INTRO_KEYWORDS, "new video"],
};
```

---

## API Reference

### `classifySegment(text, customClassifiers)`

Classifies a single text segment into one of three categories.

**Parameters:**
- `text` (string) — The segment text to classify
- `customClassifiers` (object, optional) — Override default classifiers
  - Structure: `{ sponsor: [...], intro: [...] }`

**Returns:** One of `'sponsor'`, `'intro'`, or `'content'`

**Usage:**
```javascript
const detector = window.sponsorDetector;

detector.classifySegment("Welcome back to the channel!") 
// → 'intro'

detector.classifySegment("This video is sponsored by TechMax")
// → 'sponsor'

detector.classifySegment("Let's discuss the main topic")
// → 'content'

// With custom classifiers
const customClassifiers = {
  sponsor: ["ad", "sponsored"],
  intro: ["welcome", "hey everyone"],
};

detector.classifySegment("Hey everyone!", customClassifiers)
// → 'intro'
```

---

### `classifyAllSegments(transcript, options)`

Classifies all segments in a transcript array and adds a `type` property to each.

**Parameters:**
- `transcript` (array) — Array of segment objects with `{text, start, duration}`
- `options` (object, optional)
  - `classifiers` (object) — Custom classification keywords
  - `targetCategory` (string) — Category to extract (default: `'sponsor'`)

**Returns:** Array of classified segments with added `type` property

**Usage:**
```javascript
const transcript = window.sponsorDetector.SAMPLE_TRANSCRIPT;
const classified = window.sponsorDetector.classifyAllSegments(transcript);

console.log(classified);
// Output:
// [
//   { text: "Welcome...", start: 0, duration: 10, type: "intro" },
//   { text: "Today we're...", start: 10, duration: 8, type: "content" },
//   { text: "This video is sponsored...", start: 18, duration: 20, type: "sponsor" },
//   ...
// ]
```

---

### `extractSkipRanges(transcript, options)` ⭐

**Main workflow function** — Classifies segments, filters for sponsors, and converts to skip ranges.

**Parameters:**
- `transcript` (array) — Array of segment objects with `{text, start, duration}`
- `options` (object, optional)
  - `classifiers` (object) — Custom classification keywords
  - `targetCategory` (string) — Category to extract (default: `'sponsor'`)
  - `bufferSecs` (number) — Padding before/after ranges in seconds (default: `1`)

**Returns:** Array of skip ranges with `{start, end}` in seconds (overlapping ranges are merged)

**Usage:**
```javascript
const transcript = window.sponsorDetector.SAMPLE_TRANSCRIPT;

// Basic usage
const skipRanges = window.sponsorDetector.extractSkipRanges(transcript);
console.log(skipRanges);
// Output: [{ start: 17, end: 39 }]

// With custom buffer
const skipRangesBuffered = window.sponsorDetector.extractSkipRanges(transcript, {
  bufferSecs: 2
});

// Extract intro segments instead of sponsors
const introRanges = window.sponsorDetector.extractSkipRanges(transcript, {
  targetCategory: 'intro'
});

// With custom keywords
const customClassifiers = {
  sponsor: ["ad", "promotion", "brought to you"],
  intro: ["welcome", "hello everyone"],
};

const customRanges = window.sponsorDetector.extractSkipRanges(transcript, {
  classifiers: customClassifiers,
  bufferSecs: 1.5
});
```

---

## Complete Workflow Example

Here's a complete example showing the entire process from transcript to skip ranges:

```javascript
// 1. Get the transcript (from YouTube captions or API)
const transcript = [
  { text: "Welcome to the channel!", start: 0, duration: 5 },
  { text: "This video is sponsored by TechCorp.", start: 5, duration: 10 },
  { text: "Thanks to our sponsor for supporting the channel.", start: 15, duration: 5 },
  { text: "Now let's dive into the main content.", start: 20, duration: 5 },
  { text: "Here's the first important point...", start: 25, duration: 60 },
];

const detector = window.sponsorDetector;

// 2. Skip ranges for sponsors (main use case)
const sponsorSkipRanges = detector.extractSkipRanges(transcript, {
  targetCategory: 'sponsor',
  bufferSecs: 1
});
console.log("Sponsor ranges:", sponsorSkipRanges);
// Output: [{ start: 4, end: 21 }]

// 3. Skip ranges for intros
const introSkipRanges = detector.extractSkipRanges(transcript, {
  targetCategory: 'intro'
});
console.log("Intro ranges:", introSkipRanges);
// Output: [{ start: -1, end: 6 }]

// 4. Classified segments (for analytics or UI display)
const classified = detector.classifyAllSegments(transcript);
classified.forEach(seg => {
  console.log(`${seg.type.toUpperCase()}: "${seg.text}" (${seg.start}s - ${seg.start + seg.duration}s)`);
});
// Output:
// INTRO: "Welcome to the channel!" (0s - 5s)
// SPONSOR: "This video is sponsored by TechCorp." (5s - 15s)
// SPONSOR: "Thanks to our sponsor for supporting the channel." (15s - 20s)
// CONTENT: "Now let's dive into the main content." (20s - 25s)
// CONTENT: "Here's the first important point..." (25s - 85s)

// 5. Use skip ranges in the extension
const SKIP_SEGMENTS = sponsorSkipRanges.map(range => ({
  start: range.start,
  end: range.end
}));
```

---

## Console Output & Debugging

All functions provide detailed console logs for debugging:

```
[Sponsor Detector] Classified 5 segment(s):
  "Welcome to the channel!" → intro
  "This video is sponsored by TechCorp." → sponsor
  ...

[Sponsor Detector] No 'sponsor' segments found when empty

[Sponsor Detector] Extracted 1 skip range(s):
  [{ start: 4, end: 21 }]
```

---

## Integration with YouTube Skipper

Use `extractSkipRanges()` in `content.js` to automatically generate skip segments:

```javascript
// content.js
function loadSkipSegments(transcript) {
  const detector = window.sponsorDetector;
  
  if (!detector || !transcript) {
    console.warn("[YouTube Skipper] Using fallback segments.");
    SKIP_SEGMENTS = [...FALLBACK_SEGMENTS];
    return;
  }

  // Extract sponsor skip ranges
  const ranges = detector.extractSkipRanges(transcript, {
    targetCategory: 'sponsor',
    bufferSecs: 1
  });

  SKIP_SEGMENTS = ranges.length > 0 ? ranges : [...FALLBACK_SEGMENTS];
  console.log(`[YouTube Skipper] Loaded ${SKIP_SEGMENTS.length} skip segment(s):`, SKIP_SEGMENTS);
}
```

---

## Performance Notes

- **Classification is linear** — $O(n \times m)$ where $n$ = number of segments and $m$ = number of keywords
- **Range merging is efficient** — $O(n \log n)$ sort + $O(n)$ merge
- **Suitable for typical transcripts** — Most YouTube videos have 50-500 segments

---

## Troubleshooting

### No segments detected
- Verify transcript structure matches `{text, start, duration}`
- Check if custom keywords are being used and override defaults
- Review console logs for classification details

### Ranges are too large/small
- Adjust `bufferSecs` parameter (default: 1 second)
- Negative start times are clamped to 0

### Case sensitivity issues
- All keyword matching is case-insensitive
- Customize keywords if needed: `INTRO_KEYWORDS`, `SPONSOR_KEYWORDS`

---

## See Also

- [YouTube Skipper README](README.md)
- [Extension Manifest](manifest.json)
- Source files: `utils/sponsor-detector.js`, `content.js`

---

## Real Caption Integration

Previously, `content.js` used a hard-coded `SAMPLE_TRANSCRIPT`. Captions are now fetched automatically from YouTube on every watch page.

### The Isolated JS World Problem

Chrome extension content scripts run in a **separate JavaScript world** from the YouTube page. This means:

```
YouTube page world:    window.ytInitialPlayerResponse ✅ (set by YouTube)
Content script world:  window.ytInitialPlayerResponse ❌ (always undefined)
```

### The Fix — `utils/player-response.js`

A `<script>` tag is injected **into the page world** which reads the variable and fires a `CustomEvent` back to the content script:

```
Content script                    Page world
─────────────                     ──────────
listen for CustomEvent            <script> injected
     │                            reads ytInitialPlayerResponse
     │◄───── CustomEvent ─────────fires event with JSON data
resolve Promise
```

### Caption Fetch Flow (inside `extractYouTubeCaptions()`)

```
1. getYtInitialPlayerResponse()     ← reads YouTube's internal data safely
2. getCaptionTracks(playerResponse) ← gets list of subtitle tracks
3. Pick English track (or first)
4. fetch(track.baseUrl + &fmt=srv3) ← downloads caption XML
5. Parse XML into [{text, start, duration}]
6. trainingStore.saveTrainingEntry() ← save to IndexedDB
7. Return transcript to loadSkipSegments()
```

---

## Training Data Collection

Every video watched automatically builds a labelled dataset for future ML-based sponsor detection.

### Data Schema (IndexedDB — `yt_skipper_training` / `captions` store)

```json
{
  "videoId":       "dQw4w9WgXcQ",
  "title":         "Never Gonna Give You Up",
  "author":        "Rick Astley",
  "lengthSeconds": 213,
  "collectedAt":   "2026-04-18T02:52:00.000Z",
  "transcript": [
    { "text": "We're no strangers to love", "start": 18.5, "duration": 3.2 },
    { "text": "This video is sponsored by ...", "start": 42.0, "duration": 8.0 }
  ]
}
```

### Why IndexedDB (not `chrome.storage`)?

| | `chrome.storage.local` | IndexedDB |
|---|---|---|
| Default quota | 10 MB | Hundreds of MB |
| Async API | Yes | Yes |
| Suitable for bulk data | No | Yes |
| Used by `training-store.js` | — | ✅ |

### Exporting the Dataset

Click the extension icon → **Export Dataset** → downloads `yt_skipper_training_YYYY-MM-DD.json`

The JSON file contains all collected records and is ready to be used in a training pipeline (e.g. fine-tuning a text classifier to label transcript lines as `sponsor` / `content`).

### API (`window.trainingStore`)

```js
// Save a record (called automatically in extractYouTubeCaptions)
await window.trainingStore.saveTrainingEntry({ videoId, title, author, lengthSeconds, transcript });

// Get all records
const records = await window.trainingStore.getAllEntries();

// Stats
const { videoCount, totalSegments } = await window.trainingStore.getStats();

// Export
const json = await window.trainingStore.exportAsJSON();

// Download .json file
await window.trainingStore.downloadDataset();

// Delete one video
await window.trainingStore.deleteEntry('dQw4w9WgXcQ');

// Wipe everything
await window.trainingStore.clearAllEntries();
```
