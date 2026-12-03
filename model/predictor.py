"""
Inference wrapper that loads the saved scikit-learn vectorizer + classifier
artifacts without ever fitting a new vectorizer on prediction inputs.
Supports switching between the Original Notebook Model and an explicitly
trained Custom Model while keeping both strictly separated.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from preprocessing.text_preprocessor import preprocess
from model.train_from_notebook import ARTIFACTS_DIR, build_original_artifacts

CUSTOM_DIR = ARTIFACTS_DIR / "custom"


class SentimentPredictor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.pipeline = None
        self.vectorizer = None
        self.classifier = None
        self.metadata: Dict[str, Any] = {}
        self.load_original()

    def load_original(self) -> Dict[str, Any]:
        with self._lock:
            meta = build_original_artifacts(force=False)
            self.vectorizer = joblib.load(ARTIFACTS_DIR / "vectorizer.joblib")
            self.classifier = joblib.load(ARTIFACTS_DIR / "best_model.joblib")
            self.pipeline = joblib.load(ARTIFACTS_DIR / "best_pipeline.joblib")
            self.metadata = meta
            return self.metadata

    def load_custom(self) -> Dict[str, Any]:
        pipe_path = CUSTOM_DIR / "custom_pipeline.joblib"
        vec_path = CUSTOM_DIR / "custom_vectorizer.joblib"
        clf_path = CUSTOM_DIR / "custom_model.joblib"
        meta_path = CUSTOM_DIR / "custom_metadata.json"
        if not (pipe_path.exists() and vec_path.exists() and clf_path.exists() and meta_path.exists()):
            raise FileNotFoundError("No custom trained model artifacts exist yet.")
        with self._lock:
            self.vectorizer = joblib.load(vec_path)
            self.classifier = joblib.load(clf_path)
            self.pipeline = joblib.load(pipe_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            return self.metadata

    def custom_exists(self) -> bool:
        return (CUSTOM_DIR / "custom_metadata.json").exists()

    def get_custom_metadata(self) -> Optional[Dict[str, Any]]:
        meta_path = CUSTOM_DIR / "custom_metadata.json"
        if not meta_path.exists():
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def predict_batch(self, raw_texts: List[str]) -> List[Dict[str, Any]]:
        if self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Model artifacts are not loaded.")

        cleaned_texts = [preprocess(t) for t in raw_texts]
        with self._lock:
            vec = self.vectorizer
            clf = self.classifier
            supports_proba = bool(self.metadata.get("supports_probabilities", False))
            classes = list(getattr(clf, "classes_", ["negative", "neutral", "positive"]))

            # Transform using the pre-fitted vectorizer ONLY (never fit during inference)
            X_vec = vec.transform(cleaned_texts)
            preds = clf.predict(X_vec)

            probas = None
            if supports_proba and hasattr(clf, "predict_proba"):
                probas = clf.predict_proba(X_vec)

        results: List[Dict[str, Any]] = []
        for idx, (raw, clean, pred) in enumerate(zip(raw_texts, cleaned_texts, preds)):
            item: Dict[str, Any] = {
                "original_text": raw,
                "preprocessed_text": clean,
                "predicted_sentiment": str(pred),
                "probabilities": None,
            }
            if probas is not None:
                row_probs = probas[idx]
                item["probabilities"] = {
                    str(cls): round(float(p), 4) for cls, p in zip(classes, row_probs)
                }
            results.append(item)
        return results

    def predict_single(self, raw_text: str) -> Dict[str, Any]:
        return self.predict_batch([raw_text])[0]


_predictor_instance: Optional[SentimentPredictor] = None
_predictor_init_lock = threading.Lock()


def get_predictor() -> SentimentPredictor:
    global _predictor_instance
    if _predictor_instance is None:
        with _predictor_init_lock:
            if _predictor_instance is None:
                _predictor_instance = SentimentPredictor()
    return _predictor_instance
