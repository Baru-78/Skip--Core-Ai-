// ─────────────────────────────────────────────────────────────────
//  utils/sponsor-detector.js
// ─────────────────────────────────────────────────────────────────

const SPONSOR_KEYWORDS = [
  "sponsored by", "this video is sponsored", "brought to you by",
  "paid partnership", "in partnership with", "thanks to our sponsor",
  "check out our sponsor", "use code", "affiliate link",
  "promo code", "discount code", "coupon code",
];

const INTRO_KEYWORDS = [
  "welcome", "thanks for watching", "subscribe", "hit the bell",
  "hey guys", "what's up", "thank you for tuning in",
];

const SEGMENT_CLASSIFIERS = {
  sponsor: SPONSOR_KEYWORDS,
  intro  : INTRO_KEYWORDS,
};

const SAMPLE_TRANSCRIPT = [
  { text: "Welcome back to the channel!", start: 0,  duration: 3  },
  { text: "Today we're going to cover async JavaScript.", start: 3, duration: 4 },
  { text: "But first, this video is sponsored by TechCrate.", start: 7, duration: 4 },
  { text: "TechCrate is an all-in-one developer toolkit.", start: 11, duration: 4 },
  { text: "Use code SKIPPER for 20% off at techcrate.io.", start: 15, duration: 4 },
  { text: "Now back to the content.", start: 19, duration: 4 },
  { text: "A Promise represents a value that may be available later.", start: 23, duration: 5 },
  { text: "And don't forget — brought to you by DevVault.", start: 33, duration: 4 },
  { text: "Check out our sponsor link in the description.", start: 41, duration: 3 },
  { text: "Alright, let's look at async/await syntax.", start: 44, duration: 4 },
  { text: "Thanks for watching!", start: 58, duration: 4 },
];

// ── How many seconds to pad before AND after each detected segment ──
//  e.g. 5 = segment starts 5s earlier and ends 5s later on timeline
const DEFAULT_BUFFER_SECS = 5;   // ← change this to make highlights longer/shorter

// ─────────────────────────────────────────────────────────────────

function classifySegment(text, classifiers = SEGMENT_CLASSIFIERS) {
  if (!text || typeof text !== 'string') return 'content';
  const lower = text.toLowerCase();
  for (const [category, keywords] of Object.entries(classifiers)) {
    if (keywords.some(kw => lower.includes(kw.toLowerCase()))) return category;
  }
  return 'content';
}

function classifyAllSegments(transcript, { classifiers = SEGMENT_CLASSIFIERS } = {}) {
  return transcript.map(seg => ({
    ...seg,
    type: classifySegment(seg.text, classifiers),
  }));
}

/**
 * Merges overlapping / adjacent {start, end} ranges with buffer padding.
 * Nearby segments are also merged if gap between them < gapThreshold.
 */
function buildSkipRanges(segments, bufferSecs = DEFAULT_BUFFER_SECS, gapThreshold = 8) {
  if (!segments.length) return [];

  const buffered = segments
    .map(({ start, end }) => ({
      start: Math.max(0, start - bufferSecs),
      end  : end + bufferSecs,
    }))
    .sort((a, b) => a.start - b.start);

  const merged = [{ ...buffered[0] }];
  for (let i = 1; i < buffered.length; i++) {
    const cur  = buffered[i];
    const last = merged[merged.length - 1];
    // Merge if overlapping OR gap is small enough
    if (cur.start - last.end < gapThreshold) {
      last.end = Math.max(last.end, cur.end);
    } else {
      merged.push({ ...cur });
    }
  }

  return merged;
}

/**
 * Keyword-based fallback for skip ranges.
 */
function extractSkipRangesKeywords(
  transcript,
  { classifiers = SEGMENT_CLASSIFIERS, targetCategory = 'sponsor', bufferSecs = DEFAULT_BUFFER_SECS } = {}
) {
  if (!transcript?.length) return [];
  const classified = classifyAllSegments(transcript, { classifiers });
  const targets    = classified.filter(s => s.type === targetCategory);
  if (!targets.length) return [];
  const withEnd = targets.map(s => ({ start: s.start, end: s.start + (s.duration ?? 0) }));
  return buildSkipRanges(withEnd, bufferSecs);
}

/**
 * Main entry point — requests ML backend to classify transcript, extracts sponsor segments,
 * converts duration→end, applies buffer, merges overlapping ranges.
 */
async function extractSkipRanges(
  transcript,
  { targetCategory = 'sponsor', bufferSecs = DEFAULT_BUFFER_SECS } = {}
) {
  if (!transcript?.length) return [];

  console.log(`[SponsorDetector] Processing ${transcript.length} segments with ML backend (buffer: ±${bufferSecs}s)…`);

  // Prepare batch request
  const captions = transcript.map(s => s.text);
  
  try {
    const response = await fetch('http://localhost:8000/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ captions })
    });
    
    if (!response.ok) throw new Error(`Backend error: ${response.status} ${response.statusText}`);
    const data = await response.json();
    
    // Map ML predictions back to segments
    const classified = transcript.map((seg, i) => ({
      ...seg,
      type: data.predictions?.[i]?.label || 'content',
      confidence: data.predictions?.[i]?.confidence || 0
    }));

    const targets = classified.filter(s => s.type === targetCategory);

    console.log(`[SponsorDetector] ML found ${targets.length} '${targetCategory}' segment(s)`);
    if (!targets.length) return [];

    const withEnd = targets.map(s => ({
      start: s.start,
      end  : s.start + (s.duration ?? 0),
    }));

    const ranges = buildSkipRanges(withEnd, bufferSecs);
    ranges.forEach((r, i) =>
      console.log(`[SponsorDetector] Range ${i + 1}: ${r.start.toFixed(1)}s → ${r.end.toFixed(1)}s (${(r.end - r.start).toFixed(1)}s long)`)
    );

    return ranges;
  } catch (error) {
    console.warn('[SponsorDetector] ML failed, falling back to keywords', error);
    return extractSkipRangesKeywords(transcript, { targetCategory, bufferSecs });
  }
}

function detectSponsorSegments(transcript, keywords = SPONSOR_KEYWORDS) {
  const lower = keywords.map(k => k.toLowerCase());
  return transcript
    .filter(({ text }) => lower.some(kw => text.toLowerCase().includes(kw)))
    .map(({ text, start, duration }) => ({ text, start, end: start + (duration ?? 0) }));
}

function getSponsorSkipRanges(transcript, { keywords, bufferSecs = DEFAULT_BUFFER_SECS } = {}) {
  const segs = detectSponsorSegments(transcript, keywords);
  if (!segs.length) { console.log('[SponsorDetector] No matches'); return []; }
  return buildSkipRanges(segs, bufferSecs);
}

window.sponsorDetector = {
  SPONSOR_KEYWORDS,
  INTRO_KEYWORDS,
  SEGMENT_CLASSIFIERS,
  SAMPLE_TRANSCRIPT,
  DEFAULT_BUFFER_SECS,
  classifySegment,
  classifyAllSegments,
  buildSkipRanges,
  detectSponsorSegments,
  getSponsorSkipRanges,
  extractSkipRanges,
  extractSkipRangesKeywords,
};