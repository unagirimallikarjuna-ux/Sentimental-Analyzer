"""
Analytics aggregation module:
- Auto-detects likely text, sentiment label, and date/time columns in uploaded DataFrames.
- Computes KPIs, class distributions, top words per predicted sentiment class,
  optional time-series sentiment trends (ONLY when valid date/time exists),
  optional confusion matrix & classification report (ONLY when ground-truth labels exist),
  and data-driven summary findings.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

CLASSES = ["negative", "neutral", "positive"]
VALID_LABEL_MAP = {
    "negative": "negative",
    "neg": "negative",
    "-1": "negative",
    "0": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "1": "neutral",
    "positive": "positive",
    "pos": "positive",
    "2": "positive",
}


def normalise_ground_truth(val: object) -> Optional[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip().lower()
    if not s or s == "nan":
        return None
    return VALID_LABEL_MAP.get(s)


def detect_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """Identify likely text, label, and datetime columns from column names and sample values."""
    cols = list(df.columns)
    text_candidates: List[str] = []
    label_candidates: List[str] = []
    date_candidates: List[str] = []

    text_hints = ("text", "tweet", "comment", "review", "message", "feedback", "content", "body", "sentence")
    label_hints = ("airline_sentiment", "sentiment", "label", "target", "class", "polarity", "actual")
    date_hints = ("created", "date", "time", "timestamp", "posted", "at")

    for col in cols:
        low = str(col).lower()
        is_date = any(h in low for h in date_hints)
        is_label = any(h in low for h in label_hints) and "confidence" not in low and "gold" not in low and "reason" not in low

        if is_label:
            label_candidates.append(col)
        if is_date:
            date_candidates.append(col)
        if (
            not is_date
            and not is_label
            and any(h in low for h in text_hints)
            and "clean" not in low
            and "stemmed" not in low
            and "id" not in low
        ):
            text_candidates.append(col)

    # Prefer exact "text" or longest average string content among text candidates
    if len(text_candidates) > 1:
        text_candidates.sort(
            key=lambda c: (
                0 if str(c).lower() == "text" else 1,
                -float(df[c].dropna().astype(str).head(100).str.len().mean() or 0),
            )
        )

    # Fallback heuristic for text column: highest average string length among object/string columns
    if not text_candidates:
        best_col = None
        best_len = 0.0
        for col in cols:
            if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
                sample = df[col].dropna().astype(str).head(100)
                if len(sample) > 0:
                    avg_len = float(sample.str.len().mean())
                    if avg_len > best_len:
                        best_len = avg_len
                        best_col = col
        if best_col:
            text_candidates.append(best_col)

    # Fallback heuristic for label column: low-cardinality column matching sentiment values
    if not label_candidates:
        for col in cols:
            sample = df[col].dropna().astype(str).str.lower().str.strip().head(200)
            if len(sample) > 0:
                matched = sample.isin(set(VALID_LABEL_MAP.keys())).mean()
                if matched >= 0.7:
                    label_candidates.append(col)

    # Validate date candidates by attempting parse on sample
    verified_dates: List[str] = []
    for col in date_candidates:
        sample = df[col].dropna().head(50)
        if len(sample) > 0:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.6:
                verified_dates.append(col)

    return {
        "suggested_text_column": text_candidates[0] if text_candidates else (cols[0] if cols else None),
        "suggested_label_column": label_candidates[0] if label_candidates else None,
        "suggested_date_column": verified_dates[0] if verified_dates else None,
        "all_columns": cols,
    }


def _compute_trends(records: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    dated = [r for r in records if r.get("timestamp")]
    if len(dated) < 2:
        return None
    df_t = pd.DataFrame(dated)
    parsed = pd.to_datetime(df_t["timestamp"], errors="coerce", utc=True)
    df_t = df_t[parsed.notna()].copy()
    if len(df_t) < 2:
        return None
    df_t["dt"] = parsed[parsed.notna()]

    unique_days = df_t["dt"].dt.strftime("%Y-%m-%d").nunique()
    if unique_days >= 2:
        df_t["bucket"] = df_t["dt"].dt.strftime("%Y-%m-%d")
    else:
        unique_hours = df_t["dt"].dt.strftime("%Y-%m-%d %H:00").nunique()
        if unique_hours < 2:
            return None
        df_t["bucket"] = df_t["dt"].dt.strftime("%Y-%m-%d %H:00")

    grouped = (
        df_t.groupby(["bucket", "predicted_sentiment"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .sort_values("bucket")
    )
    out = []
    for _, row in grouped.iterrows():
        pos = int(row.get("positive", 0))
        neg = int(row.get("negative", 0))
        neu = int(row.get("neutral", 0))
        out.append(
            {
                "date": str(row["bucket"]),
                "positive": pos,
                "negative": neg,
                "neutral": neu,
                "total": pos + neg + neu,
            }
        )
    return out


def _compute_evaluation(records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    pairs = [
        (r["true_label"], r["predicted_sentiment"])
        for r in records
        if r.get("true_label") in CLASSES
    ]
    if not pairs:
        return None

    y_true = [p[0] for p in pairs]
    y_pred = [p[1] for p in pairs]

    acc = accuracy_score(y_true, y_pred)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    rep = classification_report(y_true, y_pred, labels=CLASSES, digits=4, output_dict=True, zero_division=0)

    per_class = []
    for cls in CLASSES:
        cls_rep = rep.get(cls, {})
        per_class.append(
            {
                "label": cls,
                "precision": round(float(cls_rep.get("precision", 0.0)), 4),
                "recall": round(float(cls_rep.get("recall", 0.0)), 4),
                "f1_score": round(float(cls_rep.get("f1-score", 0.0)), 4),
                "support": int(cls_rep.get("support", 0)),
            }
        )

    return {
        "evaluated_count": len(pairs),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(pm), 4),
        "recall_macro": round(float(rm), 4),
        "f1_macro": round(float(fm), 4),
        "precision_weighted": round(float(pw), 4),
        "recall_weighted": round(float(rw), 4),
        "f1_weighted": round(float(fw), 4),
        "per_class": per_class,
        "confusion_matrix": {"labels": CLASSES, "matrix": cm.tolist()},
    }


def _compute_findings(
    records: List[Dict[str, Any]],
    dist: List[Dict[str, Any]],
    word_freqs: Dict[str, List[Dict[str, Any]]],
    evaluation: Optional[Dict[str, Any]],
    source_type: str,
) -> List[str]:
    total = len(records)
    if total == 0:
        return ["No valid records were processed."]

    findings: List[str] = []
    dominant = max(dist, key=lambda d: d["count"])
    findings.append(
        f"Dominant predicted sentiment is {dominant['sentiment']} with {dominant['count']:,} "
        f"of {total:,} {source_type} ({dominant['percentage']:.1f}%)."
    )

    negation_count = sum(
        1
        for r in records
        if any(w in r.get("preprocessed_text", "").split() for w in ("not", "no", "nor", "never"))
    )
    if negation_count > 0:
        findings.append(
            f"Negation terms (not, no, nor, never) were preserved in {negation_count:,} "
            f"records ({negation_count / total * 100:.1f}%) to prevent polarity inversion."
        )

    for cls in ("negative", "positive", "neutral"):
        top = word_freqs.get(cls, [])[:3]
        if top:
            words_str = ", ".join(f'"{w["word"]}" ({w["count"]})' for w in top)
            findings.append(f"Top terms in {cls} predictions: {words_str}.")

    if evaluation:
        findings.append(
            f"Against {evaluation['evaluated_count']:,} ground-truth labels, the model achieved "
            f"{evaluation['accuracy'] * 100:.2f}% accuracy and {evaluation['f1_macro']:.4f} macro F1."
        )
        non_empty_classes = [c for c in evaluation["per_class"] if c["support"] > 0]
        if non_empty_classes:
            hardest = min(non_empty_classes, key=lambda c: c["f1_score"])
            findings.append(
                f"Lowest per-class F1-score occurred on {hardest['label']} "
                f"(F1={hardest['f1_score']:.4f}, recall={hardest['recall']:.4f})."
            )
    return findings


def build_analysis_summary(
    analysis_id: str,
    source_type: str,
    source_name: str,
    records: List[Dict[str, Any]],
    model_info: Dict[str, Any],
    validation_stats: Optional[Dict[str, Any]] = None,
    errors: Optional[List[str]] = None,
) -> Dict[str, Any]:
    total = len(records)
    counts = Counter(r["predicted_sentiment"] for r in records)

    distribution = []
    for cls in CLASSES:
        cnt = int(counts.get(cls, 0))
        pct = round((cnt / total * 100.0), 2) if total > 0 else 0.0
        distribution.append({"sentiment": cls, "count": cnt, "percentage": pct})

    word_frequencies: Dict[str, List[Dict[str, Any]]] = {}
    for cls in CLASSES:
        tokens: List[str] = []
        for r in records:
            if r["predicted_sentiment"] == cls and r.get("preprocessed_text"):
                tokens.extend(r["preprocessed_text"].split())
        top = Counter(tokens).most_common(12)
        word_frequencies[cls] = [{"word": w, "count": int(c)} for w, c in top]

    trends = _compute_trends(records)
    evaluation = _compute_evaluation(records)
    findings = _compute_findings(records, distribution, word_frequencies, evaluation, source_type)

    return {
        "analysis_id": analysis_id,
        "source_type": source_type,
        "source_name": source_name,
        "status": "completed_with_warnings" if errors else "completed",
        "errors": errors or [],
        "model_info": {
            "model_origin": model_info.get("model_origin", "original"),
            "model_name": model_info.get("model_name", "Linear SVM (tuned)"),
            "supports_probabilities": bool(model_info.get("supports_probabilities", False)),
            "probability_note": model_info.get("probability_note", ""),
        },
        "validation": validation_stats or {
            "total_input_rows": total,
            "valid_rows": total,
            "skipped_empty_rows": 0,
            "duplicate_rows": 0,
        },
        "kpis": {
            "total_processed": total,
            "positive_count": int(counts.get("positive", 0)),
            "positive_pct": round(counts.get("positive", 0) / total * 100.0, 2) if total else 0.0,
            "negative_count": int(counts.get("negative", 0)),
            "negative_pct": round(counts.get("negative", 0) / total * 100.0, 2) if total else 0.0,
            "neutral_count": int(counts.get("neutral", 0)),
            "neutral_pct": round(counts.get("neutral", 0) / total * 100.0, 2) if total else 0.0,
        },
        "distribution": distribution,
        "word_frequencies": word_frequencies,
        "trends": trends,
        "evaluation": evaluation,
        "findings": findings,
        "records": records,
    }
