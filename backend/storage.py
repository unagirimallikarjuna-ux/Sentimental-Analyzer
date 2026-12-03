"""
SQLite persistence layer for analysis runs and prediction history.
Uses parameterized queries exclusively.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "backend" / "analysis_history.db"

_db_lock = threading.Lock()


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _db_lock:
        conn = _get_conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    model_origin TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    total_processed INTEGER NOT NULL,
                    positive_count INTEGER NOT NULL,
                    negative_count INTEGER NOT NULL,
                    neutral_count INTEGER NOT NULL,
                    has_evaluation INTEGER NOT NULL,
                    accuracy REAL,
                    summary_json TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


init_db()


def save_analysis(summary: Dict[str, Any]) -> Dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat()
    summary_with_ts = {**summary, "created_at": created_at}
    kpis = summary["kpis"]
    model_info = summary["model_info"]
    eval_data = summary.get("evaluation")

    with _db_lock:
        conn = _get_conn()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    analysis_id, created_at, source_type, source_name,
                    model_origin, model_name, total_processed,
                    positive_count, negative_count, neutral_count,
                    has_evaluation, accuracy, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary["analysis_id"],
                    created_at,
                    summary["source_type"],
                    summary["source_name"],
                    model_info.get("model_origin", "original"),
                    model_info.get("model_name", "Linear SVM (tuned)"),
                    int(kpis["total_processed"]),
                    int(kpis["positive_count"]),
                    int(kpis["negative_count"]),
                    int(kpis["neutral_count"]),
                    1 if eval_data else 0,
                    float(eval_data["accuracy"]) if eval_data else None,
                    json.dumps(summary_with_ts),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    return summary_with_ts


def get_analysis(analysis_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    with _db_lock:
        conn = _get_conn()
        try:
            if analysis_id:
                row = conn.execute(
                    "SELECT summary_json FROM analyses WHERE analysis_id = ?",
                    (analysis_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT summary_json FROM analyses ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
            if not row:
                return None
            return json.loads(row["summary_json"])
        finally:
            conn.close()


def list_history(limit: int = 50) -> List[Dict[str, Any]]:
    with _db_lock:
        conn = _get_conn()
        try:
            rows = conn.execute(
                """
                SELECT analysis_id, created_at, source_type, source_name,
                       model_origin, model_name, total_processed,
                       positive_count, negative_count, neutral_count,
                       has_evaluation, accuracy
                FROM analyses
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def delete_analysis(analysis_id: str) -> bool:
    with _db_lock:
        conn = _get_conn()
        try:
            cur = conn.execute(
                "DELETE FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def clear_history() -> None:
    with _db_lock:
        conn = _get_conn()
        try:
            conn.execute("DELETE FROM analyses")
            conn.commit()
        finally:
            conn.close()
