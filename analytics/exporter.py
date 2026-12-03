"""
Safe CSV and Excel export utilities writing processed results into exports/
with path confinement checks.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
EXPORTS_DIR = (ROOT_DIR / "exports").resolve()
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _safe_export_path(filename: str) -> Path:
    safe_name = os.path.basename(filename)
    resolved = (EXPORTS_DIR / safe_name).resolve()
    if not str(resolved).startswith(str(EXPORTS_DIR) + os.sep):
        raise ValueError("Invalid export path.")
    return resolved


def _records_to_dataframe(records: List[Dict[str, Any]], supports_probabilities: bool) -> pd.DataFrame:
    rows = []
    for r in records:
        row: Dict[str, Any] = {
            "row_index": r.get("row_index"),
            "original_text": r.get("original_text", ""),
            "preprocessed_text": r.get("preprocessed_text", ""),
            "predicted_sentiment": r.get("predicted_sentiment", ""),
        }
        if r.get("true_label") is not None:
            row["actual_sentiment"] = r.get("true_label")
            row["prediction_match"] = r.get("is_correct")
        if supports_probabilities and r.get("probabilities"):
            probs = r["probabilities"]
            row["prob_negative"] = probs.get("negative")
            row["prob_neutral"] = probs.get("neutral")
            row["prob_positive"] = probs.get("positive")
        if r.get("timestamp"):
            row["timestamp"] = r.get("timestamp")
        meta = r.get("metadata") or {}
        for k, v in meta.items():
            if k not in row and k != "image_data_url":
                row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def export_records_to_csv(
    analysis_id: str,
    records: List[Dict[str, Any]],
    supports_probabilities: bool = False,
) -> Path:
    out_path = _safe_export_path(f"sentiment_results_{analysis_id}.csv")
    df = _records_to_dataframe(records, supports_probabilities)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path


def export_records_to_excel(
    analysis_id: str,
    records: List[Dict[str, Any]],
    supports_probabilities: bool = False,
) -> Path:
    out_path = _safe_export_path(f"sentiment_results_{analysis_id}.xlsx")
    df = _records_to_dataframe(records, supports_probabilities)
    df.to_excel(out_path, index=False, engine="openpyxl")
    return out_path
