"""
Explicit, separate supervised training workflow for labelled datasets.
Never runs automatically on unlabeled user uploads. Keeps the original
notebook model artifacts untouched in model/artifacts/ and saves custom
trained artifacts in model/artifacts/custom/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from model.predictor import CUSTOM_DIR
from preprocessing.text_preprocessor import preprocess

CLASSES = ["negative", "neutral", "positive"]
RANDOM_STATE = 42

ALLOWED_ALGORITHMS = {
    "linear_svm": "Linear SVM (tuned notebook config)",
    "logistic_regression": "Logistic Regression (calibrated probabilities)",
    "naive_bayes": "Multinomial Naive Bayes (calibrated probabilities)",
}


def normalise_label(val: object) -> str:
    s = str(val).strip().lower()
    mapping = {
        "neg": "negative",
        "negative": "negative",
        "0": "negative",
        "-1": "negative",
        "neu": "neutral",
        "neutral": "neutral",
        "1": "neutral",
        "pos": "positive",
        "positive": "positive",
        "2": "positive",
    }
    return mapping.get(s, s)


def train_custom_model(
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    algorithm: str = "linear_svm",
    dataset_name: str = "uploaded_dataset",
) -> Dict[str, Any]:
    if algorithm not in ALLOWED_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose from: {list(ALLOWED_ALGORITHMS)}")
    if text_column not in df.columns or label_column not in df.columns:
        raise ValueError("Selected text or label column was not found in the uploaded dataset.")

    work = df[[text_column, label_column]].dropna().copy()
    work["raw_text"] = work[text_column].astype(str).str.strip()
    work["label"] = work[label_column].apply(normalise_label)
    work = work[(work["raw_text"].str.len() > 0) & (work["label"].isin(CLASSES))].copy()
    work = work.drop_duplicates(subset=["raw_text"]).reset_index(drop=True)

    if len(work) < 30:
        raise ValueError(
            f"Only {len(work)} valid unique labelled rows remain after cleaning. "
            "At least 30 labelled rows across sentiment classes are required for training."
        )

    class_counts = work["label"].value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < 3:
        raise ValueError(
            "Training requires at least 2 sentiment classes with at least 3 samples each "
            f"(found: {class_counts.to_dict()})."
        )

    work["clean_text"] = work["raw_text"].apply(preprocess)
    work = work[work["clean_text"].str.len() > 0].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        work["clean_text"],
        work["label"],
        test_size=0.20,
        stratify=work["label"],
        random_state=RANDOM_STATE,
    )

    if algorithm == "linear_svm":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3 if len(X_train) >= 500 else 1, sublinear_tf=True)
        clf = LinearSVC(C=0.1, class_weight="balanced", random_state=RANDOM_STATE)
        supports_probabilities = False
        prob_note = "LinearSVC outputs uncalibrated decision margins rather than calibrated probabilities."
        vec_type = "TfidfVectorizer"
        clf_type = "LinearSVC"
    elif algorithm == "logistic_regression":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2 if len(X_train) >= 300 else 1, sublinear_tf=True)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE)
        supports_probabilities = True
        prob_note = "LogisticRegression estimates calibrated multiclass softmax probabilities."
        vec_type = "TfidfVectorizer"
        clf_type = "LogisticRegression"
    else:
        vec = CountVectorizer(ngram_range=(1, 2), min_df=3 if len(X_train) >= 500 else 1)
        clf = MultinomialNB(alpha=0.5)
        supports_probabilities = True
        prob_note = "MultinomialNB outputs posterior class probabilities."
        vec_type = "CountVectorizer (BoW)"
        clf_type = "MultinomialNB"

    pipeline = Pipeline([("vec", vec), ("clf", clf)])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    present_labels: List[str] = [c for c in CLASSES if c in set(y_test.unique()) | set(y_pred)]
    acc = accuracy_score(y_test, y_pred)
    pm, rm, fm, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)
    rep = classification_report(y_test, y_pred, digits=4, output_dict=True, zero_division=0)

    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    pipe_path = CUSTOM_DIR / "custom_pipeline.joblib"
    vec_path = CUSTOM_DIR / "custom_vectorizer.joblib"
    clf_path = CUSTOM_DIR / "custom_model.joblib"
    meta_path = CUSTOM_DIR / "custom_metadata.json"

    joblib.dump(pipeline.named_steps["clf"], clf_path)
    joblib.dump(pipeline.named_steps["vec"], vec_path)
    joblib.dump(pipeline, pipe_path)

    metadata = {
        "model_origin": "custom_trained",
        "model_name": ALLOWED_ALGORITHMS[algorithm],
        "classifier_type": clf_type,
        "vectorizer_type": vec_type,
        "supports_probabilities": supports_probabilities,
        "probability_note": prob_note,
        "classes": present_labels,
        "random_state": RANDOM_STATE,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "vocab_size": int(len(pipeline.named_steps["vec"].vocabulary_)),
        "dataset": {
            "name": dataset_name,
            "final_rows": int(len(work)),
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
        "confusion_matrix": {"labels": present_labels, "matrix": cm.tolist()},
        "classification_report": {
            k: ({kk: round(float(vv), 4) for kk, vv in v.items()} if isinstance(v, dict) else round(float(v), 4))
            for k, v in rep.items()
        },
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata
