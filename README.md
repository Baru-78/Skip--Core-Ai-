# 🎬 YouTube Skipper

> Automatically detect and skip sponsor segments, intros, and outros on YouTube — powered by a hybrid Machine Learning + Deep Learning pipeline.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Chrome Extension](https://img.shields.io/badge/Chrome-Extension-4285F4?logo=googlechrome&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📖 Overview

YouTube Skipper is a Chrome Extension backed by a FastAPI server that classifies video caption segments in real time and automatically skips non-content portions. It uses a **3-tier hybrid classification pipeline** — rules first, ML second, Deep Learning as a final fallback — ensuring both speed and accuracy.

**Supported segment labels:** `sponsor` · `intro` · `outro` · `content`

---

## ✨ Features

- ⚡ **Sub-10ms inference** via a rule engine + stacking ML ensemble
- 🧠 **Bidirectional LSTM + Self-Attention** fallback for ambiguous segments
- 🔌 **Chrome Extension** that hooks directly into the YouTube player DOM
- 🚀 **FastAPI** backend with CORS support, ready to run locally
- 🛡️ **Adversarial robustness** — hardened against gibberish and out-of-distribution inputs

---

## 🏗️ System Architecture

The pipeline processes each caption segment through three stages in order, short-circuiting as early as possible:

```
Caption Text
     │
     ▼
┌─────────────────────┐
│   1. Rule Engine    │  ← Keyword match · O(1) · instant
└─────────┬───────────┘
          │ no match
          ▼
┌─────────────────────┐
│  2. ML Ensemble     │  ← Stacking classifier · ~8ms
│  (Scikit-Learn)     │  Returns if confidence > 0.75
└─────────┬───────────┘
          │ confidence ≤ 0.75
          ▼
┌─────────────────────┐
│  3. BiLSTM+Attention│  ← Deep Learning fallback
│  (TensorFlow/Keras) │
└─────────────────────┘
          │
          ▼
    label + confidence
```

---

## 🧩 Components

### 🔌 Chrome Extension (`/extension`)

| File | Role |
|---|---|
| `manifest.json` | Manifest V3, targets `localhost:8000` |
| `content.js` | Binds `MutationObserver` to the YouTube player DOM |
| `sponsor-detector.js` | Chunks timestamps, calls `POST /detect`, triggers skips |

The extension reads `<span class="ytp-caption-segment">` elements live and sends caption text to the backend for classification.

### 🤖 ML Engine (`/ml-model`)

A **Stacking Ensemble** with a 753-dimensional feature space:

- **Features:** TF-IDF (750 dims) + word count + char count + keyword flag (3 dims)
- **Base classifiers (Level 0):**
  - `MultinomialNB(alpha=3.0)`
  - `LogisticRegression(C=0.05, class_weight='balanced')`
  - `CalibratedClassifierCV(LinearSVC)`
  - `RandomForestClassifier(n_estimators=100, max_depth=15)`
- **Meta-learner (Level 1):** `GradientBoostingClassifier` over a 16-dimensional probability array (4 models × 4 classes)

### 🧠 Deep Learning Engine (`/dl-model`)

A **Bidirectional LSTM with Self-Attention** built on Keras Functional API:

```
Input (maxlen=100)
  → Embedding (vocab=10000, dim=128)
  → SpatialDropout1D (0.2)
  → BiLSTM (128) → Dropout (0.3)
  → BiLSTM (64, return_sequences=True)
  → Self-Attention
  → GlobalAveragePooling1D
  → Dense (64, ReLU) → Dropout (0.3)
  → Dense (4, Softmax)
```

Trained with `Adam(lr=0.001)` and `ReduceLROnPlateau` (factor=0.2) to avoid local minima.

### 🌐 Backend API (`/backend`)

Built with **FastAPI + Uvicorn** on `0.0.0.0:8000`.

**`POST /predict`**

```json
// Request
{ "text": "This video was brought to you by NordVPN" }

// Response
{
  "text": "This video was brought to you by NordVPN",
  "label": "sponsor",
  "confidence": 1.0,
  "method": "rule"   // "rule" | "ml" | "dl"
}
```

---

## 📊 Performance

| Engine | Accuracy | Speed |
|---|---|---|
| Rule Engine | — | O(1) |
| ML Stacking Ensemble | 97.6% | ~8ms |
| BiLSTM + Attention | 99.85% | ~40ms |

The Deep Learning model achieves **1.00 precision/recall/F1** across all four classes on a 20,000-sample held-out test set (5,000 per class), with a validation loss of **0.0026**.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Google Chrome
- Node.js (optional, for extension development)

### 1. Clone the repository

```bash
git clone https://github.com/your-username/youtube-skipper.git
cd youtube-skipper
```

### 2. Install Python dependencies

```bash
pip install fastapi==0.115 uvicorn==0.34 scikit-learn==1.6.1 \
            tensorflow==2.21 pandas numpy h5py
```

### 3. Start the backend server

```bash
cd backend
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Load the Chrome Extension

1. Open Chrome and navigate to `chrome://extensions`
2. Enable **Developer Mode** (top-right toggle)
3. Click **Load unpacked** and select the `/extension` folder
4. Navigate to any YouTube video — the extension activates automatically

---

## 📁 Project Structure

```
youtube-skipper/
├── backend/
│   └── app.py               # FastAPI server + prediction pipeline
├── ml-model/
│   ├── stacking_model.pkl   # Serialized stacking ensemble
│   └── tfidf_vectorizer.pkl # Serialized TF-IDF vectorizer
├── dl-model/
│   └── dl_model.h5          # Trained BiLSTM + Attention model
├── extension/
│   ├── manifest.json
│   ├── content.js
│   └── sponsor-detector.js
├── training/
│   └── train.py             # Model training scripts
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Browser Extension | Chrome MV3, JavaScript |
| Backend | FastAPI, Uvicorn |
| ML Framework | Scikit-Learn 1.6.1 |
| DL Framework | TensorFlow 2.21 / Keras 3 |
| Data Processing | NumPy, Pandas |
| Model Storage | Pickle (ML), HDF5 via h5py (DL) |

---

## 🤝 Contributing

Contributions are welcome! Please open an issue first to discuss what you'd like to change.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
