"""
src/pipeline/inference.py - End-to-end inference pipeline.

Accepts text / audio / video input and returns a structured RoutingResult.
"""

from __future__ import annotations
import time
import logging
import pickle
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

import numpy as np
import yaml

logger = logging.getLogger(__name__)


class ComplaintRoutingPipeline:
    """
    Orchestrates the full complaint routing pipeline:
      Input → Preprocessing → Embedding → Priority + ETA + Routing + Similarity
    """

    def __init__(self, config_path: str = "configs/config.yaml", models_dir: str = "data/models"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.models_dir = models_dir
        self._loaded = False

        # Components (lazy-loaded)
        self.feature_pipeline = None
        self.priority_clf = None
        self.eta_reg = None
        self.dept_clf = None
        self.officers: List = []
        self.routing_engine = None

    def load(self):
        """Load all models and components into memory."""
        if self._loaded:
            return
        logger.info("Loading ComplaintRoutingPipeline...")

        # Feature pipeline
        from src.features.feature_pipeline import FeaturePipeline
        self.feature_pipeline = FeaturePipeline(self.config)

        # ML models
        from src.models.ml_models import (
            PriorityClassifier, ETARegressor,
            SimilaritySearcher, RoutingEngine, DepartmentClassifier
        )
        clf_path = os.path.join(self.models_dir, "priority_classifier.pkl")
        reg_path = os.path.join(self.models_dir, "eta_regressor.pkl")
        faiss_path = os.path.join(self.models_dir, "similarity_index")
        officers_path = os.path.join(self.models_dir, "officers.pkl")
        dept_clf_path = os.path.join(self.models_dir, "department_classifier.pkl")

        if not os.path.exists(clf_path):
            raise FileNotFoundError(
                f"No trained models found at {self.models_dir}. "
                "Please run: python scripts/train.py"
            )

        self.priority_clf = PriorityClassifier.load(clf_path)
        self.eta_reg = ETARegressor.load(reg_path)
        self.searcher = SimilaritySearcher.load(faiss_path)
        
        if os.path.exists(dept_clf_path):
            self.dept_clf = DepartmentClassifier.load(dept_clf_path)
            logger.info("Department classifier loaded.")
        
        with open(officers_path, "rb") as f:
            self.officers = pickle.load(f)

        self.routing_engine = RoutingEngine(
            workload_penalty=self.config.get("routing", {}).get("workload_penalty", 0.1)
        )

        # Pre-warm TF-IDF for single inference
        dummy_texts = ["complaint text sample for initialization"]
        self.feature_pipeline.text_proc._ensure_tfidf(dummy_texts)

        self._loaded = True
        logger.info(f"Pipeline loaded: {len(self.officers)} officers, models ready.")

    def _build_features(self, text: str, category: Optional[str] = None,
                         language: Optional[str] = None) -> tuple:
        """Internal: text → (embedding, full_feature_vector)."""
        cleaned, embedding, detected_lang = self.feature_pipeline.process_complaint_text(text)
        lang = language or detected_lang or "en"

        tabular = self.feature_pipeline.extract_tabular_features(
            text=cleaned,
            category=category,
            language=lang,
            timestamp=datetime.utcnow(),
        )
        
        full_features = np.concatenate([embedding, tabular]).astype(np.float32)
        return embedding, full_features, cleaned, lang

    def process(
        self,
        text: Optional[str] = None,
        audio_path: Optional[str] = None,
        video_path: Optional[str] = None,
        complaint_id: Optional[str] = None,
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Main entry point. Accepts text, audio, or video.
        Returns a structured result dict.
        """
        if not self._loaded:
            self.load()

        t_start = time.perf_counter()

        # ── Source resolution ──────────────────────────────────────────
        transcript = None
        source_type = "text"

        if text:
            source_type = "text"
        elif audio_path:
            source_type = "audio"
            transcript_data = self.feature_pipeline.audio_proc.transcribe(audio_path)
            text = transcript_data.get("text", "")
            transcript = text
            if not text:
                return {"error": "Audio transcription yielded empty text."}
        elif video_path:
            source_type = "video"
            transcript_data = self.feature_pipeline.video_proc.process_video(video_path)
            text = transcript_data.get("text", "")
            transcript = text
            if not text:
                return {"error": "Video processing yielded empty transcript."}
        else:
            return {"error": "No input provided (text / audio_path / video_path)."}

        # ── Feature extraction ─────────────────────────────────────────
        embedding, full_features, cleaned_text, language = self._build_features(
            text, category=category
        )

        # ── Priority prediction ────────────────────────────────────────
        priority_label, priority_confidence = self.priority_clf.predict_single(full_features)

        # Rule-based priority override for high-urgency keywords
        high_priority_keywords = [
            "urgent", "emergency", "immediately", "critical", "danger", "fire", "burning",
            "accident", "accidents", "flood", "flooding", "outbreak", "attack", "burst", "gas leak",
            "collapsed", "collapse", "explosion", "toxic", "epidemic", "suspected", "risks",
            "death", "deaths", "injured", "injury", "casualty", "casualties", "trapped",
            "missing", "deadly", "dangerous", "hazard", "collision", "crash", "electrocuted",
            "sparking", "burning", "injured", "ambulance", "fire brigade",
        ]
        text_lower = text.lower()
        urgency_count = sum(1 for kw in high_priority_keywords if kw in text_lower)
        
        # Critical keyword overrides - single match is enough for certain urgent words
        critical_keywords = ["fire", "burning", "explosion", "gas leak", "collapsed", "trapped", "injured"]
        has_critical = any(kw in text_lower for kw in critical_keywords)
        
        # Fire override
        if "fire" in text_lower or "burning" in text_lower or "blaze" in text_lower:
            priority_label = "High"
            priority_confidence = max(priority_confidence, 0.90)
        
        if urgency_count >= 2:
            priority_label = "High"
            priority_confidence = max(priority_confidence, 0.85)
        elif has_critical:
            priority_label = "High"
            priority_confidence = max(priority_confidence, 0.80)
        elif urgency_count == 1 and ("accident" in text_lower or "outbreak" in text_lower):
            priority_label = "High"
            priority_confidence = max(priority_confidence, 0.75)
        
        # Low priority overrides for requests and suggestions
        LOW_PRIORITY_KEYWORDS = [
            "request", "suggestion", "recommend", "want to", "need to install",
            "repaint", "dustbin", "bench", "plant more trees", "name board faded",
            "bench please", "want", "can we get", "when will",
            "nice to have", "could we", "should we", "please add", "install a",
            "slightly damaged", "need repair", "need maintenance", "need replacement",
            "can be improved", "timing can be", "faded", "needs trimming",
        ]
        
        NOISE_NUISANCE_KEYWORDS = [
            "dogs barking", "dog barking", "noise", "loud music", "party",
            "dj", "speaker", "television", "tv", "barking dog", "nuisance",
            "annoying", "disturbing", " disturbance", "illegal parking",
            "hawker", "vendor", "encroachment", "illegal construction",
            "building rules", "violation", "complaint about", "wrong doing",
        ]
        
        IGNORED_KEYWORDS = [
            "dogs barking", "dog barking", "noise pollution", "loud music",
            "repeatedly", "same complaint", "already complained", "no action taken",
            "ignored", "not resolved", "matter of", "same issue",
        ]
        
        is_noise_nuisance = any(kw in text_lower for kw in NOISE_NUISANCE_KEYWORDS)
        is_ignored = any(kw in text_lower for kw in IGNORED_KEYWORDS)
        is_request = any(kw in text_lower for kw in LOW_PRIORITY_KEYWORDS)
        
        if is_request and urgency_count == 0:
            priority_label = "Low"
            priority_confidence = max(priority_confidence, 0.75)
        
        if is_ignored and urgency_count == 0:
            priority_label = "Low"
            priority_confidence = max(priority_confidence, 0.65)
        
        # ── Department prediction ─────────────────────────────────────
        predicted_department = None
        dept_confidence = 0.0
        if self.dept_clf is not None:
            predicted_department, dept_confidence = self.dept_clf.predict_single(text)
        
        # Critical keyword overrides for department
        text_lower = text.lower()
        if "fire" in text_lower or "burning" in text_lower or "blaze" in text_lower:
            predicted_department = "Fire Services"
        elif "electric" in text_lower or "wire" in text_lower or "power" in text_lower or "spark" in text_lower:
            predicted_department = "Electricity"
        elif "accident" in text_lower or "injured" in text_lower or "highway" in text_lower:
            predicted_department = "Emergency Services"
        elif "drain" in text_lower or "sewage" in text_lower or "garbage" in text_lower:
            predicted_department = "Water & Sanitation"
        
        # ── ETA prediction ─────────────────────────────────────────────
        eta_days = self.eta_reg.predict_single(full_features)

        # ── Officer routing ────────────────────────────────────────────
        officer_matches = self.routing_engine.rank_officers(
            complaint_embedding=embedding,
            officers=self.officers,
            top_k=self.config.get("routing", {}).get("top_k_officers", 3),
            department_filter=predicted_department,
        )

        # ── Similarity search ──────────────────────────────────────────
        similar_raw = self.searcher.search(
            query=embedding,
            top_k=self.config.get("similarity", {}).get("top_k", 5),
        )
        similar_complaints = [
            {
                "complaint_id": meta.get("complaint_id", "?"),
                "text_snippet":  meta.get("text", "")[:120] + "...",
                "similarity_score": round(score, 4),
                "priority": meta.get("priority"),
                "eta_days": meta.get("eta_days"),
                "resolution_notes": meta.get("resolution_notes", ""),
            }
            for meta, score in similar_raw
        ]

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000

        # ── Build structured result ───────────────────────────────────
        result = {
            "complaint_id": complaint_id or f"LIVE-{int(time.time())}",
            "source_type": source_type,
            "text": cleaned_text,
            "transcript": transcript,
            "language": language,
            "department": predicted_department,
            "department_confidence": round(dept_confidence, 4),
            "priority": priority_label,
            "priority_confidence": round(priority_confidence, 4),
            "eta_days": round(float(eta_days), 1),
            "assigned_officer": None,
            "alternative_officers": [],
            "similar_complaints": similar_complaints,
            "processing_time_ms": round(latency_ms, 2),
            "timestamp": datetime.utcnow().isoformat(),
        }

        if officer_matches:
            best = officer_matches[0]
            result["assigned_officer"] = self._format_officer(best)
            result["alternative_officers"] = [
                self._format_officer(m) for m in officer_matches[1:]
            ]

        return result

    def _format_officer(self, match: Dict) -> Dict:
        o = match["officer"]
        return {
            "officer_id": o.officer_id,
            "name": o.name,
            "department": o.department.value,
            "skills": o.skills,
            "availability": o.availability.value,
            "active_complaints": o.active_complaints,
            "avg_resolution_days": o.avg_resolution_days,
            "similarity_score": round(match["similarity_score"], 4),
            "workload_adjusted_score": round(match["workload_adjusted_score"], 4),
            "rank": match["rank"],
            "explanation": match["explanation"],
        }

    def submit_feedback(self, complaint_id: str, officer_id: str,
                         actual_priority: str, actual_eta: float,
                         satisfaction: int):
        """
        Record user feedback. Future: trigger retraining when threshold reached.
        Saves feedback to disk for the continuous-learning loop.
        """
        import json
        feedback_path = os.path.join(self.models_dir, "feedback_log.jsonl")
        entry = {
            "complaint_id": complaint_id,
            "officer_id": officer_id,
            "actual_priority": actual_priority,
            "actual_eta": actual_eta,
            "satisfaction": satisfaction,
            "timestamp": datetime.utcnow().isoformat(),
        }
        with open(feedback_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        logger.info(f"Feedback recorded for complaint {complaint_id}.")