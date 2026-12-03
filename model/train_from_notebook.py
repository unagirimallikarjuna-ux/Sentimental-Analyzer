"""
Reproducible artifact builder that executes the exact winning pipeline from
Sentiment_Analysis.ipynb on the uploaded notebook dataset tweets_preprocessed_c23f34cb.csv
when pre-exported .joblib artifacts are not already present in model/artifacts/.

Notebook specification (Section 7a & Section 8):
- Dataset: Twitter US Airline Sentiment (14,407 cleaned unique tweets)
- Split: stratified 80/20 with random_state=42 (11,525 train / 2,882 test)
- Pipeline:
    ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True))
    ("clf", LinearSVC(C=0.1, class_weight="balanced", random_state=42))
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "model" / "artifacts"
DEFAULT_DATA_CSV = ROOT_DIR / "public" / "assets" / "aistudio" / "tweets_preprocessed_c23f34cb.csv"
NOTEBOOK_RESULTS_JSON = ROOT_DIR / "public" / "assets" / "aistudio" / "results_fbfe5f4c.json"

CLASSES = ["negative", "neutral", "positive"]
RANDOM_STATE = 42


def build_original_artifacts(force: bool = False) -> Dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    pipe_path = ARTIFACTS_DIR / "best_pipeline.joblib"
    vec_path = ARTIFACTS_DIR / "vectorizer.joblib"
    clf_path = ARTIFACTS_DIR / "best_model.joblib"
    meta_path = ARTIFACTS_DIR / "model_metadata.json"

    if not force and pipe_path.exists() and vec_path.exists() and clf_path.exists() and meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if not DEFAULT_DATA_CSV.exists():
        raise FileNotFoundError(
            f"Preprocessed dataset not found at {DEFAULT_DATA_CSV}. "
            "Place best_pipeline.joblib, vectorizer.joblib, and best_model.joblib in model/artifacts/."
        )

    df = pd.read_csv(DEFAULT_DATA_CSV)
    df = df.dropna(subset=["clean_text", "label"]).copy()
    df["clean_text"] = df["clean_text"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.20,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    pipeline = Pipeline(
        [
            ("vec", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
            ("clf", LinearSVC(C=0.1, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    pm, rm, fm, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    rep = classification_report(y_test, y_pred, digits=4, output_dict=True)

    joblib.dump(pipeline.named_steps["clf"], clf_path)
    joblib.dump(pipeline.named_steps["vec"], vec_path)
    joblib.dump(pipeline, pipe_path)

    metadata = {
        "model_origin": "original",
        "model_name": "Linear SVM (tuned)",
        "classifier_type": "LinearSVC",
        "vectorizer_type": "TfidfVectorizer",
        "supports_probabilities": False,
        "probability_note": (
            "LinearSVC outputs uncalibrated hyperplane decision margins rather than calibrated "
            "probabilities; calibrated probability percentages are omitted."
        ),
        "classes": CLASSES,
        "random_state": RANDOM_STATE,
        "hyperparameters": {
            "clf__C": 0.1,
            "clf__class_weight": "balanced",
            "vec__min_df": 3,
            "vec__ngram_range": [1, 2],
            "vec__sublinear_tf": True,
        },
        "vocab_size": int(len(pipeline.named_steps["vec"].vocabulary_)),
        "dataset": {
            "name": "Twitter US Airline Sentiment",
            "final_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "test_metrics": {
            "accuracy": round(float(acc), 4),
            "precision_macro": round(float(pm), 4),
            "recall_macro": round(float(rm), 4),
            "f1_macro": round(float(fm), 4),
            "precision_weighted": round(float(pw), 4),
            "recall_weighted": round(float(rw), 4),
            "f1_weighted": round(float(fw), 4),
        },
        "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()},
        "classification_report": {
            k: ({kk: round(float(vv), 4) for kk, vv in v.items()} if isinstance(v, dict) else round(float(v), 4))
            for k, v in rep.items()
        },
        "artifact_files": {
            "pipeline": str(pipe_path.relative_to(ROOT_DIR)),
            "vectorizer": str(vec_path.relative_to(ROOT_DIR)),
            "classifier": str(clf_path.relative_to(ROOT_DIR)),
        },
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = build_original_artifacts(force=True)
    print(
        f"Built notebook model artifacts: {meta['model_name']} | "
        f"Accuracy={meta['test_metrics']['accuracy']:.4f} | "
        f"Macro F1={meta['test_metrics']['f1_macro']:.4f} | "
        f"Vocab={meta['vocab_size']}"
    )
