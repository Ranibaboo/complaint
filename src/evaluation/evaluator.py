"""
src/evaluation/evaluator.py - Comprehensive evaluation framework.

Evaluates: classification, regression, retrieval, latency, robustness.
"""

from __future__ import annotations
import sys
import time
import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error
)

logger = logging.getLogger(__name__)


class SystemEvaluator:
    """Evaluates the entire routing system end-to-end."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    # ── Priority Classification ────────────────────────────────────────

    def evaluate_priority(self, texts: List[str], true_labels: List[str]) -> Dict:
        pred_labels = []
        pred_confidences = []
        latencies = []

        for text in texts:
            t0 = time.perf_counter()
            result = self.pipeline.process(text=text)
            latencies.append((time.perf_counter() - t0) * 1000)
            pred_labels.append(result.get("priority", "Medium"))
            pred_confidences.append(result.get("priority_confidence", 0.0))

        metrics = {
            "accuracy":  accuracy_score(true_labels, pred_labels),
            "precision": precision_score(true_labels, pred_labels, average="macro", zero_division=0),
            "recall":    recall_score(true_labels, pred_labels, average="macro", zero_division=0),
            "f1_macro":  f1_score(true_labels, pred_labels, average="macro", zero_division=0),
            "f1_weighted": f1_score(true_labels, pred_labels, average="weighted", zero_division=0),
            "report":    classification_report(true_labels, pred_labels, zero_division=0),
            "avg_confidence": float(np.mean(pred_confidences)),
            "avg_latency_ms": float(np.mean(latencies)),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
        }
        return metrics

    # ── ETA Regression ────────────────────────────────────────────────

    def evaluate_eta(self, texts: List[str], true_etas: List[float]) -> Dict:
        pred_etas = []
        for text in texts:
            result = self.pipeline.process(text=text)
            pred_etas.append(result.get("eta_days", 7.0))

        pred_etas = np.array(pred_etas)
        true_etas = np.array(true_etas)

        mae  = mean_absolute_error(true_etas, pred_etas)
        rmse = np.sqrt(mean_squared_error(true_etas, pred_etas))
        ss_res = np.sum((true_etas - pred_etas) ** 2)
        ss_tot = np.sum((true_etas - true_etas.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-10)

        return {"mae": mae, "rmse": rmse, "r2": r2,
                "mean_true": float(true_etas.mean()),
                "mean_pred": float(pred_etas.mean())}

    # ── Retrieval Evaluation ──────────────────────────────────────────

    def evaluate_retrieval(self, queries: List[str], relevant_ids: List[List[str]],
                            k: int = 5) -> Dict:
        """Compute Recall@K and Precision@K."""
        recalls, precisions = [], []
        for text, rel_ids in zip(queries, relevant_ids):
            result = self.pipeline.process(text=text)
            retrieved = [s["complaint_id"] for s in result.get("similar_complaints", [])][:k]
            hits = len(set(retrieved) & set(rel_ids))
            recalls.append(hits / max(len(rel_ids), 1))
            precisions.append(hits / max(k, 1))

        return {
            f"recall_at_{k}":    float(np.mean(recalls)),
            f"precision_at_{k}": float(np.mean(precisions)),
        }

    # ── Latency Benchmark ─────────────────────────────────────────────

    def benchmark_latency(self, texts: List[str], warmup: int = 3) -> Dict:
        """Measure per-query latency statistics."""
        # Warm-up
        for t in texts[:warmup]:
            self.pipeline.process(text=t)

        latencies = []
        for text in texts:
            t0 = time.perf_counter()
            self.pipeline.process(text=text)
            latencies.append((time.perf_counter() - t0) * 1000)

        return {
            "n_queries": len(latencies),
            "mean_ms":   float(np.mean(latencies)),
            "median_ms": float(np.median(latencies)),
            "p90_ms":    float(np.percentile(latencies, 90)),
            "p95_ms":    float(np.percentile(latencies, 95)),
            "p99_ms":    float(np.percentile(latencies, 99)),
            "min_ms":    float(np.min(latencies)),
            "max_ms":    float(np.max(latencies)),
        }

    # ── Robustness / Edge-case Tests ──────────────────────────────────

    def evaluate_robustness(self) -> Dict:
        """Test system behavior on edge cases."""
        test_cases = {
            "empty_text":       ("", "empty input"),
            "very_short":       ("water problem", "short input"),
            "very_long":        ("water " * 500, "long input"),
            "noisy_input":      ("w@t3r pr0bl3m!!! #@$%", "noisy text"),
            "multilingual_or": ("ଆମାରେ ପାନୀ ନାଇ, ଦୟା 3 ଦିନ ରୁ ପାନୀ ଆସୁ ନାହି", "Odia"),
            "multilingual_hi": ("हमारे इलाके में पानी नहीं है", "Hindi"),
            "multilingual_ur": ("پانی کی سپلائی بند ہے", "Urdu"),
            "mixed_lang":      ("Water problem - पानी नहीं है", "mixed language"),
            "numeric_only":    ("12345 67890", "numeric only"),
            "special_chars":   ("!!!! ???? .... ****", "special chars only"),
        }

        results = {}
        for case_id, (text, desc) in test_cases.items():
            try:
                t0 = time.perf_counter()
                result = self.pipeline.process(text=text if text else "test")
                latency = (time.perf_counter() - t0) * 1000
                results[case_id] = {
                    "description":  desc,
                    "success":      True,
                    "priority":     result.get("priority"),
                    "eta_days":     result.get("eta_days"),
                    "language":     result.get("language"),
                    "has_officer":  result.get("assigned_officer") is not None,
                    "latency_ms":   round(latency, 2),
                }
            except Exception as e:
                results[case_id] = {
                    "description": desc,
                    "success": False,
                    "error": str(e),
                }

        return results

    # ── Full Evaluation Report ────────────────────────────────────────

    def run_full_evaluation(self, test_texts: List[str],
                             true_priorities: List[str],
                             true_etas: List[float],
                             save_path: Optional[str] = None) -> Dict:
        """Run all evaluations and compile a report."""

        print("\n[Evaluator] Running priority evaluation...")
        priority_metrics = self.evaluate_priority(test_texts[:50], true_priorities[:50])

        print("[Evaluator] Running ETA evaluation...")
        eta_metrics = self.evaluate_eta(test_texts[:50], true_etas[:50])

        print("[Evaluator] Running latency benchmark...")
        latency_metrics = self.benchmark_latency(test_texts[:30])

        print("[Evaluator] Running robustness tests...")
        robustness = self.evaluate_robustness()

        report = {
            "priority_classification": {k: v for k, v in priority_metrics.items() if k != "report"},
            "eta_regression": eta_metrics,
            "latency": latency_metrics,
            "robustness": robustness,
        }

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(report, f, indent=2, default=str)
            print(f"[Evaluator] Report saved → {save_path}")

        return report


def print_evaluation_report(report: Dict):
    """Pretty-print the evaluation report."""
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # Priority table
    pc = report.get("priority_classification", {})
    t1 = Table(title="Priority Classification Metrics")
    t1.add_column("Metric", style="cyan")
    t1.add_column("Value", style="green")
    for k, v in pc.items():
        if isinstance(v, float):
            t1.add_row(k, f"{v:.4f}")
        else:
            t1.add_row(k, str(v))
    console.print(t1)

    # ETA table
    er = report.get("eta_regression", {})
    t2 = Table(title="ETA Regression Metrics")
    t2.add_column("Metric", style="cyan")
    t2.add_column("Value", style="green")
    for k, v in er.items():
        t2.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(t2)

    # Latency table
    lt = report.get("latency", {})
    t3 = Table(title="Latency Benchmark (ms)")
    t3.add_column("Metric", style="cyan")
    t3.add_column("Value", style="green")
    for k, v in lt.items():
        t3.add_row(k, f"{v:.2f}" if isinstance(v, float) else str(v))
    console.print(t3)

    # Robustness
    rb = report.get("robustness", {})
    t4 = Table(title="Robustness Tests")
    t4.add_column("Test Case", style="cyan")
    t4.add_column("Description")
    t4.add_column("Success", style="green")
    t4.add_column("Priority")
    t4.add_column("Language")
    for case_id, res in rb.items():
        t4.add_row(
            case_id,
            res.get("description", ""),
            "✓" if res.get("success") else "✗",
            str(res.get("priority", "-")),
            str(res.get("language", "-")),
        )
    console.print(t4)