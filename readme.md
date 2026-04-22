# 🎯 Complaint Auto-Routing System

A **production-ready, fully offline AI/ML system** that processes multilingual complaints (text, audio, video) and automatically assigns them to the right officer, predicts priority, estimates resolution time, and retrieves similar past complaints — all using only local/open-source models.

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     INPUT LAYER                                  │
│   Text Input   │   Audio (.wav/.mp3)   │   Video (.mp4/.avi)     │
└────────────────┴──────────────────────┴─────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                 PREPROCESSING PIPELINE                           │
│  Text Cleaning │ Whisper ASR (offline) │ Video→Audio→Whisper     │
│  langdetect    │ Language Detection    │ OpenCV Frame Extraction  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│               FEATURE ENGINEERING PIPELINE                       │
│  sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2     │
│  (384-dim multilingual embedding)                                │
│  + Handcrafted tabular features (urgency, length, category, etc) │
└──────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼──────────────────┐
              ▼               ▼                  ▼
┌─────────────────┐ ┌─────────────────┐ ┌──────────────────────┐
│ PRIORITY CLF    │ │ ETA REGRESSOR   │ │ ROUTING ENGINE       │
│ Random Forest   │ │ XGBoost         │ │ Cosine Similarity    │
│ Low/Med/High    │ │ Days estimate   │ │ + Workload balancing │
└─────────────────┘ └─────────────────┘ └──────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │ FAISS INDEX      │
                    │ Similar Past     │
                    │ Complaints       │
                    └──────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                   STRUCTURED RESPONSE                            │
│  Assigned Officer │ Priority │ ETA │ Similar Complaints          │
│  Explanation      │ Confidence │ Alternatives │ Latency           │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
complaint_routing/
│
├── configs/
│   └── config.yaml              # All system configuration
│
├── src/
│   ├── schemas.py               # Pydantic data schemas (Complaint, Officer, etc.)
│   ├── data_generator.py        # Synthetic training data generation
│   │
│   ├── features/
│   │   └── feature_pipeline.py  # Text/Audio/Video feature extraction
│   │
│   ├── models/
│   │   └── ml_models.py         # PriorityClassifier, ETARegressor,
│   │                            # SimilaritySearcher, RoutingEngine
│   │
│   ├── pipeline/
│   │   └── inference.py         # End-to-end inference orchestrator
│   │
│   └── evaluation/
│       └── evaluator.py         # Full evaluation framework
│
├── scripts/
│   ├── train.py                 # Training pipeline
│   └── cli.py                   # Command-line interface
│
├── app.py                       # Streamlit web interface
├── requirements.txt
├── configs/config.yaml
└── README.md
```

---

## ⚙️ Installation (Offline Mode)

### 1. Clone / set up environment
```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set environment for offline mode (TF-IDF fallback)
```bash
# By default, the system uses TF-IDF embeddings instead of sentence-transformers
set USE_TFIDF_FALLBACK=1    # Windows
export USE_TFIDF_FALLBACK=1  # Linux/Mac
```

### 3. First-time setup
The default mode is offline (TF-IDF). For online mode with sentence-transformers:
```bash
# Install additional dependencies
pip install sentence-transformers faiss-cpu langdetect
# And set USE_TFIDF_FALLBACK=0
```

---

## 🚀 Quick Start (Offline Mode)

### Train models
```bash
set USE_TFIDF_FALLBACK=1
python scripts/train.py
```
This generates synthetic data, trains all models, builds the similarity index,
and saves everything to `data/models/`.

### Web Interface (Streamlit)
```bash
set USE_TFIDF_FALLBACK=1
streamlit run app.py
```
Opens at `http://localhost:8501`

### CLI Usage
```bash
# Route a text complaint
python scripts/cli.py route --text "Water supply cut off for 3 days in sector 7"

# Run full evaluation
python scripts/cli.py evaluate
```

---

## 🧠 Model Choices & Architecture Decisions

### Embedding Model: `paraphrase-multilingual-MiniLM-L12-v2`
- **Why**: 50+ language support, lightweight (22M params), 384-dim output
- **Trade-off**: Slightly lower quality than LaBSE, but 4× faster inference
- **Alternative**: `sentence-transformers/LaBSE` for higher multilingual quality

### Priority Classifier: Random Forest
- **Why**: Robust to feature scale, handles class imbalance with `balanced` weights,
  interpretable feature importances, fast inference
- **Alternative**: XGBoost (often marginal improvement, more tuning needed)
- **Input**: 384-dim embedding + ~30 tabular features

### ETA Regressor: XGBoost
- **Why**: Handles non-linear relationships in resolution time well,
  robust to outliers, competitive with neural regression at this scale
- **Fallback**: sklearn GradientBoostingRegressor if XGBoost unavailable

### Similarity Search: FAISS IndexFlatIP
- **Why**: Inner product on L2-normalized vectors = cosine similarity, exact search,
  no approximate error at < 10K complaints
- **Scaling path**: Switch to `IndexIVFFlat` for > 100K complaints (10× faster)
- **Fallback**: Pure NumPy brute-force if FAISS unavailable

### Routing: Cosine Similarity + Workload Penalty
- **Formula**: `score = semantic_sim - 0.1 × workload_ratio`
- **Why**: Avoids overloading a single officer just because they're the best match
- **Explainability**: Every match includes a human-readable explanation string

### ASR: OpenAI Whisper (local)
- **Why**: State-of-the-art multilingual transcription, runs fully offline
- **Model size**: `base` by default (74M params, ~0.5s/sec audio on CPU)
- **Upgrade**: Use `small` or `medium` for better accuracy

---

## 📊 Evaluation Metrics

| Task | Metric | Description |
|------|--------|-------------|
| Priority Classification | Accuracy, F1 (macro), Precision, Recall | Per-class + aggregated |
| ETA Regression | MAE, RMSE, R² | Days error |
| Similarity Retrieval | Recall@K, Precision@K | Retrieval quality |
| System | Latency (P50/P90/P99) | End-to-end ms |
| Robustness | Pass rate on edge cases | Noisy/multilingual/empty |

---

## ⚠️ Known Limitations

1. **Training data is synthetic** — Real-world deployment requires labelled historical data
2. **Whisper on CPU is slow** — ~1–2s per 5s audio clip. GPU recommended for production
3. **FAISS IndexFlatIP is O(N)** — Switch to IVF for >50K complaints
4. **Language detection accuracy** — `langdetect` can misclassify short texts
5. **Officer matching is offline** — No live workload sync; integrate with ticketing system in production
6. **Video requires ffmpeg** — External system dependency

---

## 🔄 Continuous Learning Loop

When feedback is submitted (via API or UI), it's appended to `data/models/feedback_log.jsonl`.
Set `feedback.retrain_threshold` in `config.yaml` to auto-trigger retraining once enough
feedback accumulates. The feedback includes:
- Actual officer ID (routing ground truth)
- Actual priority (classification ground truth)
- Actual resolution days (regression ground truth)
- Satisfaction score (1–5)

---

## 🔌 Production Deployment Notes

- Replace `SimilaritySearcher` with a persistent vector DB (Chroma, Qdrant, Milvus)
- Serve the pipeline behind FastAPI with async workers
- Store officers in PostgreSQL with live workload tracking
- Use `whisper.cpp` or `faster-whisper` for 4× faster CPU transcription
- Add Redis caching for embeddings of frequently-seen complaint texts

---

## 📜 License

MIT — Free to use, modify, and deploy.