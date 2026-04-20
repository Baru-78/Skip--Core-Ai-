#!/usr/bin/env python3
"""Quick visual summary of accuracy and overfitting findings."""

print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                    ACCURACY & OVERFITTING ANALYSIS                        ║
║                        YouTube Skipper Model                              ║
╚════════════════════════════════════════════════════════════════════════════╝

┌─ REAL DATA ACCURACY ─────────────────────────────────────────────────────┐
│                                                                           │
│  Sponsor  ████████████████████████████████████████████ 100% (10/10) ✅  │
│  Intro    ████████████████████████████░░░░░░░░░░░░░░░  80% ( 8/10) ⚠️  │
│  Content  ████████████████████████████████████████████ 100% (10/10) ✅  │
│  Outro    ████████████████████████████████████████████ 100% (10/10) ✅  │
│                                                                           │
│  OVERALL: 38/40 = 95% ACCURACY                                           │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘

┌─ RANDOM DATA OVERFITTING TEST ───────────────────────────────────────────┐
│                                                                           │
│  Sponsor  ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  4% (4/100)      │
│  Intro    ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  0% (0/100)      │
│  Content  ██████████████████████████████████████████████ 96% (96/100) ❌ │
│  Outro    ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  0% (0/100)      │
│                                                                           │
│  EXPECTED: 25% each = Uniform distribution                              │
│  ACTUAL:   Content dominates 96% = OVERFITTING DETECTED                 │
│  DEVIATION: 284% from expected (SEVERE BIAS)                            │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘

┌─ HOW THE OVERFITTING IS MASKED ──────────────────────────────────────────┐
│                                                                           │
│  Real YouTube Data Flow:                                                 │
│  ┌──────────────┐                                                        │
│  │ "subscribe"  │                                                        │
│  └──────┬───────┘                                                        │
│         ↓                                                                 │
│  ┌──────────────────────┐                                                │
│  │ PHASE 1: Rules       │  ← Finds "subscribe" keyword                  │
│  │ Check keywords       │                                                │
│  └──────┬───────────────┘                                                │
│         ↓                                                                │
│  Predict: "outro" (99% confident) ✅ EARLY RETURN                        │
│  (ML never gets called!)                                                 │
│                                                                           │
│  Random Gibberish Flow:                                                  │
│  ┌──────────────┐                                                        │
│  │ "qwerty123"  │                                                        │
│  └──────┬───────┘                                                        │
│         ↓                                                                 │
│  ┌──────────────────────┐                                                │
│  │ PHASE 1: Rules       │  ← No keywords found                           │
│  │ Check keywords       │                                                │
│  └──────┬───────────────┘                                                │
│         ↓                                                                 │
│  ┌──────────────────────────┐                                            │
│  │ PHASE 2: ML (Biased)     │  ← OVERFITTING EXPOSED                     │
│  │ Predicts: content (96%)  │                                            │
│  └──────────────────────────┘                                            │
│                                                                           │
│  KEY INSIGHT: Rules cover 80% of decisions on real data!                │
│  The overfitted ML model is rarely used in production! 🎭               │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘

┌─ WHY SO HIGH ACCURACY ON REAL DATA? ─────────────────────────────────────┐
│                                                                           │
│  1. HYBRID APPROACH
│     • Rules: Catch obvious keywords (80% of decisions)
│     • ML: Handle edge cases (20% of decisions)
│     → Result: Best of both worlds ✅
│                                                                           │
│  2. DOMAIN-SPECIFIC KEYWORDS ARE REAL
│     • Sponsor: "code", "discount", "link" → Unique & predictable       │
│     • Intro: "what is up", "welcome" → Recognizable patterns            │
│     • Content: "explain", "understand", "step" → Clear signals          │
│     • Outro: "subscribe", "like", "comment" → Standard CTAs            │
│     → These aren't memorized, they're GENUINE patterns ✅              │
│                                                                           │
│  3. GOOD FEATURE ENGINEERING
│     • TF-IDF: 1085 dimensions from 3,866 samples (good ratio)          │
│     • Pattern features: Class-specific indicators                       │
│     • No curse of dimensionality (1085 << 3,866)                        │
│     → Rich representation without overfitting risk ✅                  │
│                                                                           │
│  4. BALANCED TRAINING DATA
│     • 25% samples per class (no imbalance)                              │
│     • Stratified split (representative)                                 │
│     → Fair learning for all classes ✅                                 │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘

┌─ OVERFITTING ANALYSIS ───────────────────────────────────────────────────┐
│                                                                           │
│  FINDING: ML Model (Naive Bayes) has learned spurious patterns           │
│                                                                           │
│  ROOT CAUSE:                                                             │
│  • Training data had more "content" patterns in common words             │
│  • TF-IDF captured class-specific word frequencies                       │
│  • Random text accidentally matches "content" patterns                   │
│  → Model defaults to "content" when uncertain                            │
│                                                                           │
│  Why it's not visible on real data:                                      │
│  • Real YouTube data HAS keywords → Rules trigger first                  │
│  • ML only used when no keywords → Rare on real data                     │
│  • Average case: 80% rule-based, 20% ML                                  │
│  → Overfitting is masked by rule-based layer                             │
│                                                                           │
│  Severity: MEDIUM ⚠️                                                      │
│  • Not visible in production (rules mask it)                             │
│  • Could cause issues on truly ambiguous data                            │
│  • Should be fixed for robustness                                        │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘

┌─ CLASS-BY-CLASS BREAKDOWN ───────────────────────────────────────────────┐
│                                                                           │
│  SPONSOR:   ⭐⭐⭐⭐⭐  100% accuracy
│             • Keywords: 'code', 'discount', 'coupon', 'link'            │
│             • Very specific and unique patterns                          │
│             • Easy to distinguish from other classes                     │
│             • Risk: VERY LOW ✅                                         │
│                                                                           │
│  INTRO:     ⭐⭐⭐☆☆  80% accuracy  ← WEAK POINT
│             • Keywords: 'welcome', 'what is up', 'first time'           │
│             • Overlap with outro CTAs ('subscribe')                      │
│             • Mislassified as 'outro' in 2 cases                         │
│             • Risk: MEDIUM ⚠️                                            │
│                                                                           │
│  CONTENT:   ⭐⭐⭐⭐⭐  100% accuracy
│             • Keywords: 'explain', 'understand', 'step'                 │
│             • Clear explanation patterns                                 │
│             • Well-separated from other classes                          │
│             • Risk: VERY LOW ✅                                         │
│                                                                           │
│  OUTRO:     ⭐⭐⭐⭐⭐  100% accuracy
│             • Keywords: 'subscribe', 'like', 'comment'                  │
│             • Very specific engagement requests                          │
│             • Strong and recognizable patterns                           │
│             • Risk: VERY LOW ✅                                         │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘

┌─ PRODUCTION READINESS VERDICT ───────────────────────────────────────────┐
│                                                                           │
│  OVERALL SCORE: 7.5/10 - GOOD BUT NOT PERFECT                           │
│                                                                           │
│  ✅ STRENGTHS:
│     • 95% accuracy on real YouTube data
│     • 100% accuracy on sponsor/content/outro classes  
│     • High confidence predictions (82-99%)
│     • Interpretable decision process (rules + ML)
│     • Fast inference (<5ms per sample)
│                                                                           │
│  ❌ WEAKNESSES:
│     • ML component overfitted (96% 'content' bias on random data)        │
│     • Intro class weak (80% accuracy)
│     • Hidden dependency on rules for good performance
│     • Would fail on ambiguous edge cases without keywords
│                                                                           │
│  RECOMMENDATIONS:
│     1. ACCEPT: Use in production with monitoring (Intro class)           │
│     2. IMPROVE: Retrain ML with regularization                          │
│     3. ENHANCE: Add more intro-specific keywords                         │
│     4. MONITOR: Track intro vs outro misclassifications                  │
│                                                                           │
│  DEPLOYMENT STATUS: 🟡 CONDITIONAL (Suggested fixes above)              │
│                                                                           │
└───────────────────────────────────────────────────────────────────────────┘

╔════════════════════════════════════════════════════════════════════════════╗
║  For detailed analysis, see: ACCURACY_ANALYSIS_REPORT.md                  ║
║  For test script, see: analyze_accuracy_and_overfitting.py                ║
╚════════════════════════════════════════════════════════════════════════════╝
""")
