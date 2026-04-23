# Complaint Auto-Routing System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue?style=flat&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License">
  <img src="https://img.shields.io/badge/AI-Local%20Only-red?style=flat" alt="AI Local Only">
</p>

An AI/ML-powered complaint routing system that automatically:
- Assigns complaints to optimal officers using semantic matching
- Predicts priority (High/Medium/Low) with confidence scores
- Estimates resolution time (ETA in days)
- Finds similar past complaints

**NO EXTERNAL APIs** - Everything runs locally using open-source models only.

---

## Project Summary

This is a complete end-to-end ML system for automating municipal complaint handling. Citizens submit complaints through text, audio, or video. The system automatically:

1. **Processes input** - Extracts text from any input format
2. **Detects language** - Supports multiple languages (English, Hindi, Odia, Urdu, French, Telugu, Tamil)
3. **Predicts priority** - Classifies as High/Medium/Low
4. **Estimates ETA** - Predicts resolution in days
5. **Routes to officer** - Assigns best available officer
6. **Finds similar** - Retrieves related past complaints

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           USER INPUT                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐ │
│  │  Text   │  │ Audio    │  │ Video    │  │    API Request     │ │
│  │ Input   │  │(Whisper) │  │(ffmpeg)  │  │   (REST JSON)      │ │
│  └────┬───┘  └────┬─────┘  └────┬─────┘  └──────────┬───────────┘ │
└───────┼───────────┼──────────────┼────────────────────┼──────────────┘
        │           │             │                    │
        └───────────┴─────┬──────┴──────────────────┘
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│                    FEATURE EXTRACTION PIPELINE                            │
│  ┌──────────────────────────────────────────────────────────────────────┐│
│  │                     TextProcessor                                  ││
│  │  • Language Detection                                           ││
│  │  • Text Cleaning (URLs, HTML, normalize)                        ││
│  │  • Embeddings (TF-IDF fallback for offline)                      ││
│  │  • Priority Keywords (urgency scoring)                             ││
│  │  • Department Keywords (category inference)                   ││
│  └──────────────────────────────────────────────────────────────────────┘│
└────────────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      ML MODELS                                        │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐  │
│  │ PRIORITY      │  │    ETA       │  │    SIMILARITY            │  │
│  │ Classifier   │  │  Regressor  │  │     Searcher            │  │
│  ├──────────────┤  ├──────────────┤  ├────────────────────────┤  │
│  │ RandomForest │  │   XGBoost    │  │    NumPy             │  │
│  │ (3-class)    │  │  (1-90 days) │  │   (cosine search)     │  │
│  └──────────────┘  └──────────────┘  └────────────────────────┘  │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    RoutingEngine                              │  │
│  │  • Department matching (keyword)                            │  │
│  │  • Semantic similarity (cosine)                              │  │
│  │  • Workload penalty (fair distribution)                    │  │
│  └──────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        OUTPUT                                         │
│  • Priority + confidence                                             │
│  • Department (Water, Electricity, Roads, etc.)                   │
│  • ETA in days                                                        │
│  • Assigned officer + alternatives                                 │
│  • Similar past complaints                                          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## User Flow

```
┌─────────┐     ┌─────────────┐     ┌──────────────┐     ┌────────────┐
│ Citizen │────▶│ Input Panel │────▶│ Submit Btn  │────▶│ Processing │
└─────────┘     └─────────────���     └──────────────┘     └────────────┘
                                                          │
                                                          ▼
┌─────────┐     ┌─────────────┐     ┌──────────────┐     ┌────────────┐
│  View   │◀────│  Results    │◀────│ Display Card │◀────│    ML      │
│  View   │     │   Panel     │     └──────────────┘     └────────────┘
└─────────┘     └─────────────┘
```

1. **User enters complaint** (text/audio/video)
2. **System processes input** → extracts text
3. **ML pipeline runs** → priority, department, ETA, routing
4. **Results displayed** → department, priority, officer, similar cases

---

## Quick Start

### Prerequisites
- Python 3.12+
- FFmpeg (for video/audio processing)

### Installation

```bash
# Clone/Go to project
cd complaint_routing

# Create virtual environment
python -m venv venv

# Activate
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
python scripts/train.py
```

This generates synthetic data, trains all models, and saves to `data/models/`.

### Running

**Streamlit Web UI**
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`

**CLI Usage**
```bash
# Route a text complaint
python scripts/cli.py route --text "Water supply cut off for 3 days"

# Run batch evaluation
python scripts/test_complaints.py
```

---

## Supported Features

| Feature | Status | Description |
|--------|--------|-------------|
| Text Input | ✅ | Multilingual text |
| Audio Input | ✅ | Whisper transcription (offline) |
| Video Input | ✅ | Audio extraction + transcription |
| Priority Prediction | ✅ | High/Medium/Low |
| Department Prediction | ✅ | Water, Electricity, Roads, etc. |
| ETA Estimation | ✅ | Days (1-90) |
| Officer Routing | ✅ | Similarity + workload balancing |
| Similarity Search | ✅ | Vector search |
| Language Detection | ✅ | Multiple languages |
| Local Models Only | ✅ | No external APIs |

---

## Project Structure

```
complaint_routing/
├── app.py                     # Streamlit web UI
├── readme.md                 # This file
├── requirements.txt          # Python dependencies
├── configs/
│   └── config.yaml          # Configuration
├── data/
│   └── models/             # Trained models (1500 complaints)
│       ├── priority_classifier.pkl
│       ├── department_classifier.pkl
│       ├── eta_regressor.pkl
│       ├── similarity_index/
│       └── officers.pkl
├── scripts/
│   ├── train.py            # Training pipeline
│   ├── test_complaints.py # Batch testing
│   └── cli.py            # Command-line interface
└── src/
    ├── schemas.py         # Data schemas
    ├── data_generator.py # Data generation
    ├── models/         # ML models
    ├── features/      # Feature pipeline
    ├── pipeline/     # Inference pipeline
    └── evaluation/   # Evaluation
```

---

## Configuration

Edit `config.yaml`:

```yaml
priority:
  model_type: random_forest
  n_estimators: 150

eta:
  model_type: xgboost

features:
  embedding_dim: 384
  use_tfidf_fallback: true

routing:
  workload_penalty: 0.1
  top_k_officers: 3
```

---

## API Reference

### POST /api/route (if using FastAPI)

```bash
curl -X POST http://localhost:8000/api/route \
  -H "Content-Type: application/json" \
  -d '{"text": "Water supply cut off for 3 days"}'
```

Response:
```json
{
  "complaint_id": "CABC123",
  "text": "Water supply cut off for 3 days",
  "language": "en",
  "priority": "High",
  "priority_confidence": 0.85,
  "department": "Water & Sanitation",
  "eta_days": 5.0,
  "assigned_officer": {
    "officer_id": "O001",
    "name": "John Doe",
    "department": "Water & Sanitation",
    "workload_adjusted_score": 0.82
  },
  "similar_complaints": [...]
}
```

---

## Performance

Training generates metrics saved to `data/models/training_metrics.json`:

```json
{
  "department_classification": {
    "accuracy": 0.94,
    "f1_macro": 0.94
  },
  "priority_classification": {
    "accuracy": 0.47,
    "f1_macro": 0.42,
    "cv_f1_mean": 0.39
  },
  "eta_regression": {
    "mae": 4.13,
    "rmse": 6.54,
    "r2": 0.45
  }
}
```

---

## Known Limitations

1. **Training data is synthetic** - Real-world deployment requires labelled historical data
2. **Whisper on CPU can be slow** - Consider faster-whisper for production
3. **Officer matching is offline** - No live workload sync
4. **Language detection** - May misclassify short texts

---

## License

MIT License - Feel free to use for any purpose.

---

## Contributing

Contributions welcome! Please open an issue or PR.

---

**Built with ❤️ using local AI/ML models only**