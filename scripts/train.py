"""
scripts/train.py - End-to-end training pipeline.

Generates synthetic data, extracts features, trains all models,
evaluates performance, and saves everything to disk.
"""

from __future__ import annotations
import sys
import os
import json
import logging
import pickle
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_generator import generate_complaints, generate_officers, records_to_dataframe
from src.features.feature_pipeline import FeaturePipeline
from src.models.ml_models import (
    PriorityClassifier, ETARegressor, SimilaritySearcher, RoutingEngine,
    DepartmentClassifier
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_feature_matrix(
    df: pd.DataFrame,
    feature_pipeline: FeaturePipeline,
    save_path: Optional[str] = None
) -> tuple:
    """
    Build full feature matrix: [embedding | tabular features].
    Returns (X, embeddings_only, texts, languages).
    """
    logger.info(f"Extracting features for {len(df)} complaints...")
    
    all_texts = df["text"].tolist()
    embeddings, tabular_features, languages, texts_cleaned = feature_pipeline.process_batch(all_texts, df)

    logger.info(f"Feature matrix shape: {embeddings.shape}")
    logger.info(f"Embedding dim: {embeddings.shape[1]}, Tabular dim: {tabular_features.shape[1]}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, embeddings)

    X = np.hstack([embeddings, tabular_features])
    return X, embeddings, texts_cleaned, languages


def embed_officers(officers, feature_pipeline: FeaturePipeline):
    """Compute and assign embeddings to all officers."""
    logger.info(f"Embedding {len(officers)} officer profiles...")
    
    profile_texts = []
    for officer in officers:
        profile_text = (
            f"Department: {officer.department.value}. "
            f"Skills: {', '.join(officer.skills)}. "
            f"Expertise: {', '.join(officer.expertise_keywords)}. "
            f"Location: {officer.location.district if officer.location else 'unknown'}."
        )
        profile_texts.append(profile_text)
    
    feature_pipeline.text_proc._ensure_tfidf(profile_texts)
    embeddings = feature_pipeline.text_proc._tfidf_fallback.transform(profile_texts)
    
    for i, officer in enumerate(officers):
        officer.embedding = embeddings[i].tolist()
    
    logger.info("Officer embeddings complete.")
    return officers


def train_all_models(config: dict, save_dir: str = "data/models"):
    """
    Full training pipeline:
      1. Generate data
      2. Extract features
      3. Train PriorityClassifier + ETARegressor
      4. Build SimilaritySearcher (FAISS)
      5. Save all artifacts
    """
    os.makedirs(save_dir, exist_ok=True)

    logger.info("STEP 1: Generating Synthetic Data")
    complaints = generate_complaints(n=1500)  # Increased from 1000 to 1500
    officers = generate_officers(n=40)  # Increased from 30 to 40

    df = records_to_dataframe(complaints)
    logger.info(f"Complaints: {len(df)}")
    logger.info(f"Officers: {len(officers)}")
    logger.info(f"Priority distribution:\n{df['true_priority'].value_counts().to_string()}")

    df.to_csv(os.path.join(save_dir, "complaints_raw.csv"), index=False)

    logger.info("STEP 2: Feature Extraction")
    feature_pipeline = FeaturePipeline(config)

    X, embeddings, texts_cleaned, languages = build_feature_matrix(
        df, feature_pipeline,
        save_path=os.path.join(save_dir, "X_train.npy")
    )

    df["detected_language"] = languages
    df["text_cleaned"] = texts_cleaned

    officers = embed_officers(officers, feature_pipeline)

    logger.info("STEP 3: Training Priority Classifier")
    clf = PriorityClassifier(model_type=config["priority"]["model_type"])
    y_priority = df["true_priority"].fillna("Medium").tolist()
    priority_metrics = clf.train(X, y_priority)

    logger.info(f"Priority Accuracy: {priority_metrics['accuracy']:.4f}")
    logger.info(f"Priority F1 (macro): {priority_metrics['f1']:.4f}")
    logger.info(f"CV F1 mean: {priority_metrics['cv_f1_mean']:.4f} +/- {priority_metrics['cv_f1_std']:.4f}")

    clf.save(os.path.join(save_dir, "priority_classifier.pkl"))

    logger.info("STEP 4: Training Department Classifier")
    dept_clf = DepartmentClassifier()
    
    # Map old categories to new department keywords
    cat_map = {
        "Taxation": "Municipal Administration",
        "Education": "Municipal Administration",
        "Housing": "Municipal Administration",
        "General Administration": "Municipal Administration",
    }
    y_department = [cat_map.get(c, c) for c in df["category"].fillna("Municipal Administration").tolist()]
    dept_metrics = dept_clf.train(texts_cleaned, y_department)

    logger.info(f"Department Accuracy: {dept_metrics['accuracy']:.4f}")
    logger.info(f"Department F1: {dept_metrics['f1']:.4f}")

    dept_clf.save(os.path.join(save_dir, "department_classifier.pkl"))

    logger.info("STEP 5: Training ETA Regressor")
    reg = ETARegressor(model_type=config["eta"]["model_type"])
    y_eta = df["true_eta_days"].fillna(7.0).values
    eta_metrics = reg.train(X, y_eta)

    logger.info(f"MAE: {eta_metrics['mae']:.2f} days")
    logger.info(f"RMSE: {eta_metrics['rmse']:.2f} days")
    logger.info(f"R2: {eta_metrics['r2']:.4f}")

    reg.save(os.path.join(save_dir, "eta_regressor.pkl"))

    logger.info("STEP 6: Building Similarity Index")
    searcher = SimilaritySearcher(embedding_dim=embeddings.shape[1])
    metadata_list = []
    for i, row in df.iterrows():
        metadata_list.append({
            "complaint_id": row["complaint_id"],
            "text": row["text"][:200],
            "priority": row["true_priority"],
            "eta_days": row["true_eta_days"],
            "category": row["category"],
            "resolution_notes": f"Resolved in {row.get('actual_resolution_days', '?')} days",
        })

    searcher.build(embeddings, metadata_list)
    searcher.save(os.path.join(save_dir, "similarity_index"))
    logger.info(f"Similarity index built with {len(metadata_list)} complaints.")

    officers_path = os.path.join(save_dir, "officers.pkl")
    with open(officers_path, "wb") as f:
        pickle.dump(officers, f)
    logger.info(f"Officers saved to {officers_path}")

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "num_training_samples": len(df),
        "feature_dim": int(X.shape[1]),
        "priority_classification": {
            "accuracy": float(priority_metrics["accuracy"]),
            "f1_macro": float(priority_metrics["f1"]),
            "precision": float(priority_metrics["precision"]),
            "recall": float(priority_metrics["recall"]),
            "cv_f1_mean": float(priority_metrics["cv_f1_mean"]),
            "cv_f1_std": float(priority_metrics["cv_f1_std"]),
        },
        "department_classification": {
            "accuracy": float(dept_metrics["accuracy"]),
            "f1_macro": float(dept_metrics["f1"]),
        },
        "eta_regression": {
            "mae": float(eta_metrics["mae"]),
            "rmse": float(eta_metrics["rmse"]),
            "r2": float(eta_metrics["r2"]),
        },
    }
    with open(os.path.join(save_dir, "training_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("=== Training Complete! ===")
    logger.info(f"Department Accuracy: {metrics['department_classification']['accuracy']:.4f}")
    logger.info(f"Priority F1 (macro): {metrics['priority_classification']['f1_macro']:.4f}")
    logger.info(f"ETA MAE: {metrics['eta_regression']['mae']:.2f} days")
    logger.info(f"ETA R2: {metrics['eta_regression']['r2']:.4f}")

    return metrics


if __name__ == "__main__":
    config = load_config("configs/config.yaml")
    train_all_models(config)