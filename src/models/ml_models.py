"""
src/models/ml_models.py - All ML models for the complaint routing system.

Includes:
  - PriorityClassifier   (Random Forest / XGBoost)
  - ETARegressor         (XGBoost regression)
  - RoutingEngine        (cosine similarity + workload balancing)
  - SimilaritySearcher   (FAISS vector index)
"""

from __future__ import annotations
import os
import logging
import pickle
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, mean_absolute_error, mean_squared_error
)
import joblib

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Priority Classifier
# ─────────────────────────────────────────────

class PriorityClassifier:
    """
    Classifies complaint priority: Low / Medium / High.
    Uses combined embedding + tabular features.
    """

    LABELS = ["Low", "Medium", "High"]

    def __init__(self, model_type: str = "random_forest"):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self._is_trained = False

    def _build_model(self):
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
        elif self.model_type == "xgboost":
            try:
                from xgboost import XGBClassifier
                return XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    use_label_encoder=False,
                    eval_metric="mlogloss",
                    random_state=42,
                    n_jobs=-1,
                )
            except ImportError:
                logger.warning("XGBoost not found, falling back to RandomForest")
                return RandomForestClassifier(n_estimators=200, random_state=42)
        else:  # logistic_regression
            return LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                multi_class="multinomial",
                C=1.0,
                random_state=42,
            )

    def train(self, X: np.ndarray, y: List[str]) -> Dict[str, Any]:
        """Train on feature matrix X and label list y. Returns metrics dict."""
        self.label_encoder.fit(self.LABELS)
        y_enc = self.label_encoder.transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
        )

        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        self.model = self._build_model()
        self.model.fit(X_train_s, y_train)
        self._is_trained = True

        y_pred = self.model.predict(X_test_s)

        metrics = {
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall":    recall_score(y_test, y_pred, average="macro", zero_division=0),
            "f1":        f1_score(y_test, y_pred, average="macro", zero_division=0),
            "report":    classification_report(
                y_test, y_pred,
                target_names=self.label_encoder.classes_
            ),
        }

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_train_s, y_train, cv=cv, scoring="f1_macro")
        metrics["cv_f1_mean"] = float(cv_scores.mean())
        metrics["cv_f1_std"]  = float(cv_scores.std())

        return metrics

    def predict(self, X: np.ndarray) -> Tuple[List[str], np.ndarray]:
        """Return (label_list, probabilities_matrix)."""
        if not self._is_trained:
            raise RuntimeError("Model not trained yet.")
        X_s = self.scaler.transform(X)
        y_enc = self.model.predict(X_s)
        probs = self.model.predict_proba(X_s)
        labels = self.label_encoder.inverse_transform(y_enc).tolist()
        return labels, probs

    def predict_single(self, x: np.ndarray) -> Tuple[str, float]:
        labels, probs = self.predict(x.reshape(1, -1))
        label = labels[0]
        confidence = float(probs[0].max())
        return label, confidence

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "scaler": self.scaler,
            "label_encoder": self.label_encoder,
            "model_type": self.model_type,
        }, path)
        logger.info(f"PriorityClassifier saved → {path}")

    @classmethod
    def load(cls, path: str) -> "PriorityClassifier":
        data = joblib.load(path)
        obj = cls(model_type=data["model_type"])
        obj.model = data["model"]
        obj.scaler = data["scaler"]
        obj.label_encoder = data["label_encoder"]
        obj._is_trained = True
        return obj


# ─────────────────────────────────────────────
# ETA Regressor
# ─────────────────────────────────────────────

class ETARegressor:
    """
    Predicts estimated resolution time in days.
    """

    def __init__(self, model_type: str = "xgboost"):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self._is_trained = False

    def _build_model(self):
        if self.model_type == "xgboost":
            try:
                from xgboost import XGBRegressor
                return XGBRegressor(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                )
            except ImportError:
                logger.warning("XGBoost not found, using GradientBoosting")
                return GradientBoostingRegressor(n_estimators=200, random_state=42)
        else:
            return Ridge(alpha=1.0)

    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        y = np.array(y, dtype=np.float32)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        self.model = self._build_model()
        self.model.fit(X_train_s, y_train)
        self._is_trained = True

        y_pred = np.clip(self.model.predict(X_test_s), 1, 90)
        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - y_test.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)

        return {"mae": mae, "rmse": rmse, "r2": r2}

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._is_trained:
            raise RuntimeError("Model not trained yet.")
        X_s = self.scaler.transform(X)
        preds = self.model.predict(X_s)
        return np.clip(preds, 1, 90).astype(np.float32)

    def predict_single(self, x: np.ndarray) -> float:
        return float(self.predict(x.reshape(1, -1))[0])

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "model_type": self.model_type}, path)
        logger.info(f"ETARegressor saved → {path}")

    @classmethod
    def load(cls, path: str) -> "ETARegressor":
        data = joblib.load(path)
        obj = cls(model_type=data["model_type"])
        obj.model = data["model"]
        obj.scaler = data["scaler"]
        obj._is_trained = True
        return obj


# ─────────────────────────────────────────────
# FAISS Similarity Searcher
# ─────────────────────────────────────────────

class SimilaritySearcher:
    """
    Maintains a FAISS index of past complaint embeddings.
    Supports cosine similarity (via L2 on normalized vectors).
    """

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self._index = None
        self._metadata: List[Dict] = []

    def _init_index(self):
        try:
            import faiss
            self._index = faiss.IndexFlatIP(self.embedding_dim)  # inner product on normalized = cosine
        except ImportError:
            logger.warning("FAISS not available. Using brute-force NumPy search.")
            self._index = None

    def build(self, embeddings: np.ndarray, metadata: List[Dict]):
        """Build index from existing complaint embeddings."""
        assert embeddings.shape[1] == self.embedding_dim
        self._metadata = metadata

        try:
            import faiss
            self._index = faiss.IndexFlatIP(self.embedding_dim)
            faiss.normalize_L2(embeddings)
            self._index.add(embeddings)
            logger.info(f"FAISS index built with {len(metadata)} vectors.")
        except ImportError:
            # Fall back: store embeddings as numpy array
            self._numpy_store = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)
            self._index = "numpy"
            logger.warning("Using NumPy fallback for similarity search.")

    def add(self, embedding: np.ndarray, meta: Dict):
        """Add a single complaint to the index."""
        embedding = embedding.reshape(1, -1).astype(np.float32)
        self._metadata.append(meta)

        if self._index is None:
            self._init_index()

        if self._index == "numpy":
            norm = embedding / (np.linalg.norm(embedding) + 1e-10)
            self._numpy_store = np.vstack([self._numpy_store, norm]) \
                if hasattr(self, "_numpy_store") else norm
        else:
            import faiss
            faiss.normalize_L2(embedding)
            self._index.add(embedding)

    def search(self, query: np.ndarray, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """Return top-k (metadata, similarity_score) pairs."""
        if not self._metadata:
            return []

        query = query.reshape(1, -1).astype(np.float32)
        top_k = min(top_k, len(self._metadata))

        if self._index == "numpy" or self._index is None:
            # Brute-force cosine
            q_norm = query / (np.linalg.norm(query) + 1e-10)
            scores = (self._numpy_store @ q_norm.T).flatten()
            idx = np.argsort(scores)[::-1][:top_k]
            return [(self._metadata[i], float(scores[i])) for i in idx]
        else:
            import faiss
            q = query.copy()
            faiss.normalize_L2(q)
            scores, indices = self._index.search(q, top_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    results.append((self._metadata[idx], float(score)))
            return results

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {"metadata": self._metadata, "dim": self.embedding_dim}

        if self._index not in (None, "numpy"):
            import faiss
            faiss.write_index(self._index, path + ".faiss")
        elif hasattr(self, "_numpy_store"):
            payload["numpy_store"] = self._numpy_store

        with open(path + ".meta", "wb") as f:
            pickle.dump(payload, f)
        logger.info(f"SimilaritySearcher saved → {path}")

    @classmethod
    def load(cls, path: str) -> "SimilaritySearcher":
        with open(path + ".meta", "rb") as f:
            payload = pickle.load(f)
        obj = cls(embedding_dim=payload["dim"])
        obj._metadata = payload["metadata"]

        if os.path.exists(path + ".faiss"):
            import faiss
            obj._index = faiss.read_index(path + ".faiss")
        elif "numpy_store" in payload:
            obj._numpy_store = payload["numpy_store"]
            obj._index = "numpy"
        return obj


# ─────────────────────────────────────────────
# Department Classifier
# ─────────────────────────────────────────────

class DepartmentClassifier:
    """
    Classifies complaint into department (Water, Electricity, Roads, etc.)
    Uses TF-IDF + keyword matching for accurate lightweight classification.
    """

    DEPARTMENT_KEYWORDS = {
        "Water & Sanitation": [
            "water", "supply", "pipeline", "leak", "drainage", "sewage", "tanker",
            "drinking", "waterlogged", "overflow", "blocked drain", "no water",
            "low water", "dirty water", "smell", "sewer", "garbage", "dustbin",
            "waste", "collection", "sweeping", "clean", "public toilet",
        ],
        "Electricity": [
            "electricity", "power", "light", "electric", "generator", "transformer",
            "wire", "cable", "connection", "meter", "bill", "voltage", "outage",
            "pole", "pylon", "streetlight", "dark", "no power", "load shedding",
            "short circuit", "spark", "burning", "electrocut", "danger",
        ],
        "Roads & Infrastructure": [
            "road", "pothole", "road", "highway", "bridge", "footpath", "sidewalk",
            "drain", "culvert", "traffic", "signal", "sign", "roundabout",
            "median", "guardrail", "speed breaker", "bumper", "crack", "broken",
            "construction", "digging", "roadblock", "closure", "markings", "zebra",
        ],
        "Health Services": [
            "hospital", "clinic", "doctor", "medicine", "vaccine", "health",
            "medical", "disease", "dengue", "malaria", "fever", "illness",
            "outbreak", "epidemic", "sanitation", "toilet", "wash", "hygiene",
            "mosquito", "cleanliness", "stagnant water", "pool",
        ],
        "Environment": [
            "tree", "park", "garden", "forest", "air", "pollution", "smoke",
            "noise", "barking", "dog", "animal", "bird", "noise", "park",
            "nuisance", "dust", "construction noise", " loudspeaker",
            "illegal", "encroachment", "parking", "vendor", "hawker",
        ],
        "Public Safety": [
            "police", "crime", "theft", "accident", "fire", "safety", "security",
            "guard", "vandalism", "attack", "robbery", "stray", "missing",
            "child", "women safety", "traffic accident", "collision", "injury",
        ],
        "Fire Services": [
            "fire", "burning", "fire alarm", "fire brigade", "blaze",
            "flames", "smoke", "evacuation", "inferno",
        ],
        "Emergency Services": [
            "emergency", "ambulance", "rescue", "injured", "accident",
            "trapped", "casualty", "victim", "life threatening",
        ],
        "Parks & Gardens": [
            "park", "bench", "garden", "tree", "trimming", "plants",
            "greenery", "lawn", "grass", "landscaping",
        ],
        "Municipal Administration": [
            "municipal", "name board", "signage", "board", "certificate",
            "document", "office", "administration", "RTI",
        ],
    }

    def __init__(self):
        self.model = None
        self.tfidf = None
        self.label_encoder = LabelEncoder()
        self._is_trained = False
        self.vectorizer = None
        self.label_encoder.fit(list(self.DEPARTMENT_KEYWORDS.keys()))
    
    @property
    def AVAILABLE_DEPARTMENTS(self):
        return list(self.DEPARTMENT_KEYWORDS.keys())

    def _extract_keywords_features(self, texts: List[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(self.DEPARTMENT_KEYWORDS)), dtype=np.float32)
        dept_list = list(self.DEPARTMENT_KEYWORDS.keys())
        
        for i, text in enumerate(texts):
            text_lower = text.lower()
            words = set(text_lower.replace(",", " ").replace(".", " ").split())
            for j, dept in enumerate(dept_list):
                keywords = self.DEPARTMENT_KEYWORDS[dept]
                score = sum(1 for kw in keywords if kw in text_lower)
                if score > 0:
                    X[i, j] = score
        return X

    def train(self, X_texts: List[str], y: List[str], 
             X_additional: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Train department classifier using keyword extraction + optional TF-IDF."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        self.label_encoder.fit(list(self.DEPARTMENT_KEYWORDS.keys()))
        y_enc = self.label_encoder.transform(y)
        
        keyword_features = self._extract_keywords_features(X_texts)
        
        self.vectorizer = TfidfVectorizer(
            max_features=500, ngram_range=(1, 2), min_df=2
        )
        tfidf_features = self.vectorizer.fit_transform(X_texts).toarray()
        
        if X_additional is not None:
            full_X = np.hstack([keyword_features, tfidf_features, X_additional])
        else:
            full_X = np.hstack([keyword_features, tfidf_features])
        
        X_train, X_test, y_train, y_test = train_test_split(
            full_X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
        )
        
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        self.model.fit(X_train, y_train)
        self._is_trained = True
        
        y_pred = self.model.predict(X_test)
        
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        }
        
        return metrics

    def predict(self, texts: List[str], 
                X_additional: Optional[np.ndarray] = None) -> Tuple[List[str], np.ndarray]:
        """Predict departments for texts."""
        if not self._is_trained:
            raise RuntimeError("Model not trained.")
        
        keyword_features = self._extract_keywords_features(texts)
        tfidf_features = self.vectorizer.transform(texts).toarray()
        
        if X_additional is not None:
            full_X = np.hstack([keyword_features, tfidf_features, X_additional])
        else:
            full_X = np.hstack([keyword_features, tfidf_features])
        
        y_enc = self.model.predict(full_X)
        probs = self.model.predict_proba(full_X)
        labels = self.label_encoder.inverse_transform(y_enc).tolist()
        return labels, probs

    def predict_single(self, text: str, 
                     X_additional: Optional[np.ndarray] = None) -> Tuple[str, float]:
        """Predict department for single text."""
        labels, probs = self.predict([text], X_additional)
        label = labels[0]
        confidence = float(probs[0].max())
        return label, confidence

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": self.model,
            "vectorizer": self.vectorizer,
            "label_encoder": self.label_encoder,
        }, path)
        logger.info(f"DepartmentClassifier saved → {path}")

    @classmethod
    def load(cls, path: str) -> "DepartmentClassifier":
        data = joblib.load(path)
        obj = cls()
        obj.model = data["model"]
        obj.vectorizer = data["vectorizer"]
        obj.label_encoder = data["label_encoder"]
        obj._is_trained = True
        return obj

class RoutingEngine:
    """
    Matches complaints to officers using:
      1. Semantic similarity (embedding cosine)
      2. Workload penalty
      3. Availability filter
    Produces ranked officer list with explanations.
    """

    def __init__(self, workload_penalty: float = 0.1):
        self.workload_penalty = workload_penalty

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        a_n = a / (np.linalg.norm(a) + 1e-10)
        b_n = b / (np.linalg.norm(b) + 1e-10)
        return float(np.dot(a_n, b_n))

    def rank_officers(
        self,
        complaint_embedding: np.ndarray,
        officers: List,
        top_k: int = 3,
        department_filter: Optional[str] = None,
    ) -> List[Dict]:
        """
        Score and rank officers for a given complaint.
        Returns list of dicts sorted by adjusted score (descending).
        
        If department_filter is provided, only include officers from that department.
        """
        scored = []
        for officer in officers:
            if officer.embedding is None:
                continue
            
            # Department filtering
            if department_filter:
                if officer.department.value != department_filter:
                    continue
            
            if not officer.is_available:
                continue

            officer_emb = np.array(officer.embedding, dtype=np.float32)
            sim = self._cosine_similarity(complaint_embedding, officer_emb)

            # Workload penalty: reduce score as officer becomes busier
            workload = officer.workload_ratio
            adjusted = sim - self.workload_penalty * workload

            # Build explanation
            explanation = self._build_explanation(officer, sim, workload, adjusted)

            scored.append({
                "officer": officer,
                "similarity_score": sim,
                "workload_adjusted_score": adjusted,
                "explanation": explanation,
            })

        scored.sort(key=lambda x: x["workload_adjusted_score"], reverse=True)

        # Assign ranks
        for i, item in enumerate(scored[:top_k]):
            item["rank"] = i + 1

        return scored[:top_k]

    def _build_explanation(self, officer, sim: float, workload: float, adjusted: float) -> str:
        parts = [
            f"Semantic match: {sim:.2%} with '{officer.department.value}'",
            f"Skills: {', '.join(officer.skills[:2])}",
            f"Current workload: {officer.active_complaints}/{officer.max_complaints} cases",
            f"Workload-adjusted score: {adjusted:.3f}",
            f"Avg resolution time: {officer.avg_resolution_days:.1f} days",
        ]
        return " | ".join(parts)