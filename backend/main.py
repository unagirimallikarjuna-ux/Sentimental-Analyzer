"""
FastAPI backend for Sentiment Analysis Using NLP.
Provides endpoints for health check, single-text prediction, OCR image analysis,
CSV/Excel dataset preview & batch sentiment analysis, model info, custom supervised
retraining, prediction history, and CSV/Excel result downloads.
"""

from __future__ import annotations

import base64
import json
import os
import re
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from analytics.aggregator import build_analysis_summary, detect_columns, normalise_ground_truth
from analytics.exporter import export_records_to_csv, export_records_to_excel
from model.predictor import get_predictor
from model.train_from_notebook import NOTEBOOK_RESULTS_JSON
from model.trainer import ALLOWED_ALGORITHMS, train_custom_model
from ocr.ocr_engine import check_ocr_available, extract_text_from_image

ROOT_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = (ROOT_DIR / "uploads").resolve()
SAMPLE_DIR = (ROOT_DIR / "sample_data").resolve()
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

MAX_IMAGE_BYTES = 10 * 1024 * 1024      # 10 MB per image
MAX_DATASET_BYTES = 25 * 1024 * 1024    # 25 MB per dataset
MAX_DATASET_ROWS = 50_000
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
ALLOWED_DATASET_EXTS = {".csv", ".xlsx", ".xls"}

app = FastAPI(title="Sentiment Analysis Using NLP API", version="1.0.0")

# Configure CORS cleanly for separate frontend/backend execution
allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
if os.environ.get("APP_URL"):
    allowed_origins.append(os.environ["APP_URL"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Import storage after app definition so DB initializes cleanly
from backend import storage  # noqa: E402


def _sanitize_display_name(filename: Optional[str], fallback: str = "upload") -> str:
    raw = os.path.basename(filename or fallback)
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", raw).strip()
    return cleaned[:120] or fallback


def _safe_upload_path(ext: str) -> Path:
    token = uuid.uuid4().hex
    resolved = (UPLOADS_DIR / f"{token}{ext}").resolve()
    if not str(resolved).startswith(str(UPLOADS_DIR) + os.sep):
        raise HTTPException(status_code=400, detail="Invalid upload path.")
    return resolved


def _read_tabular_bytes(content: bytes, ext: str) -> pd.DataFrame:
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")
    if len(content) > MAX_DATASET_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_DATASET_BYTES // (1024 * 1024)} MB.",
        )

    bio = BytesIO(content)
    try:
        if ext == ".csv":
            try:
                df = pd.read_csv(bio, encoding="utf-8")
            except UnicodeDecodeError:
                bio.seek(0)
                df = pd.read_csv(bio, encoding="latin-1")
        elif ext == ".xlsx":
            df = pd.read_excel(bio, engine="openpyxl")
        elif ext == ".xls":
            df = pd.read_excel(bio, engine="xlrd")
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Upload a .csv, .xlsx, or .xls file.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse the uploaded {ext} file. Verify it is a valid, uncorrupted file ({exc}).",
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise HTTPException(status_code=400, detail="Uploaded dataset contains no rows or columns.")
    if len(df) > MAX_DATASET_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"Dataset has {len(df):,} rows, exceeding the {MAX_DATASET_ROWS:,}-row safety limit.",
        )
    # Normalise column names to strings
    df.columns = [str(c) for c in df.columns]
    return df


def _validate_image_magic(content: bytes, ext: str) -> None:
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )
    if ext == ".png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise HTTPException(status_code=400, detail="File extension is .png, but file header is not a valid PNG.")
    if ext in {".jpg", ".jpeg"} and not content.startswith(b"\xff\xd8\xff"):
        raise HTTPException(status_code=400, detail="File extension is .jpg/.jpeg, but file header is not a valid JPEG.")


class AnalyzeTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class SwitchModelRequest(BaseModel):
    origin: str = Field(..., pattern="^(original|custom_trained)$")


@app.on_event("startup")
def startup_event() -> None:
    get_predictor()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    pred = get_predictor()
    ocr_status = check_ocr_available()
    return {
        "status": "ok",
        "model_loaded": pred.classifier is not None and pred.vectorizer is not None,
        "model_origin": pred.metadata.get("model_origin"),
        "model_name": pred.metadata.get("model_name"),
        "ocr": ocr_status,
    }


@app.post("/api/analyze-text")
def analyze_text(payload: AnalyzeTextRequest) -> Dict[str, Any]:
    raw = payload.text.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Please enter non-empty text to classify.")
    pred = get_predictor()
    result = pred.predict_single(raw)
    if not result["preprocessed_text"]:
        raise HTTPException(
            status_code=400,
            detail="Input contains only stop words, punctuation, or URLs with no analysable tokens.",
        )
    return {
        **result,
        "model_origin": pred.metadata.get("model_origin"),
        "model_name": pred.metadata.get("model_name"),
        "supports_probabilities": bool(pred.metadata.get("supports_probabilities", False)),
        "probability_note": pred.metadata.get("probability_note", ""),
    }


@app.post("/api/analyze-image")
async def analyze_image(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PNG, JPG, or JPEG image.")
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Maximum 20 images can be analysed in a single batch.")

    pred = get_predictor()
    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    temp_paths: List[Path] = []

    try:
        for idx, upload in enumerate(files):
            display_name = _sanitize_display_name(upload.filename, f"image_{idx + 1}.png")
            ext = Path(display_name).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXTS:
                errors.append(f"{display_name}: Unsupported image type '{ext}'. Allowed: PNG, JPG, JPEG.")
                continue

            content = await upload.read()
            try:
                _validate_image_magic(content, ext)
            except HTTPException as exc:
                errors.append(f"{display_name}: {exc.detail}")
                continue

            tmp_path = _safe_upload_path(ext)
            temp_paths.append(tmp_path)
            tmp_path.write_bytes(content)

            try:
                ocr_res = extract_text_from_image(str(tmp_path))
            except ValueError as exc:
                errors.append(f"{display_name}: {exc}")
                continue
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

            prediction = pred.predict_single(ocr_res.extracted_text)
            if not prediction["preprocessed_text"]:
                errors.append(
                    f"{display_name}: OCR extracted '{ocr_res.extracted_text[:60]}', "
                    "but no sentiment-bearing words remained after stop-word removal."
                )
                continue

            mime = "image/png" if ext == ".png" else "image/jpeg"
            b64_preview = f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"

            records.append(
                {
                    "id": f"img-{idx + 1}-{uuid.uuid4().hex[:6]}",
                    "row_index": idx + 1,
                    "original_text": ocr_res.extracted_text,
                    "preprocessed_text": prediction["preprocessed_text"],
                    "predicted_sentiment": prediction["predicted_sentiment"],
                    "probabilities": prediction["probabilities"],
                    "true_label": None,
                    "is_correct": None,
                    "timestamp": None,
                    "metadata": {
                        "filename": display_name,
                        "image_format": ocr_res.image_format,
                        "dimensions": f"{ocr_res.width}x{ocr_res.height}",
                        "ocr_confidence": ocr_res.mean_confidence,
                        "image_data_url": b64_preview,
                    },
                }
            )
    finally:
        for p in temp_paths:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    if not records:
        detail = errors[0] if len(errors) == 1 else "No readable text could be extracted from the uploaded image(s)."
        raise HTTPException(status_code=422, detail=detail)

    analysis_id = uuid.uuid4().hex[:12]
    source_name = (
        records[0]["metadata"]["filename"]
        if len(records) == 1
        else f"{len(records)} OCR images"
    )
    summary = build_analysis_summary(
        analysis_id=analysis_id,
        source_type="images",
        source_name=source_name,
        records=records,
        model_info=pred.metadata,
        validation_stats={
            "total_input_rows": len(files),
            "valid_rows": len(records),
            "skipped_empty_rows": len(errors),
            "duplicate_rows": 0,
        },
        errors=errors,
    )
    return storage.save_analysis(summary)


@app.post("/api/preview-dataset")
async def preview_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    display_name = _sanitize_display_name(file.filename, "dataset.csv")
    ext = Path(display_name).suffix.lower()
    if ext not in ALLOWED_DATASET_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Please upload .csv, .xlsx, or .xls.",
        )

    content = await file.read()
    df = _read_tabular_bytes(content, ext)
    detected = detect_columns(df)

    # Preview first 15 rows safely serialized
    preview_df = df.head(15).fillna("")
    preview_rows = preview_df.astype(str).to_dict(orient="records")
    missing_by_col = {str(col): int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows = int(df.duplicated().sum())

    return {
        "filename": display_name,
        "file_type": ext.lstrip("."),
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": detected["all_columns"],
        "suggested_text_column": detected["suggested_text_column"],
        "suggested_label_column": detected["suggested_label_column"],
        "suggested_date_column": detected["suggested_date_column"],
        "missing_by_column": missing_by_col,
        "duplicate_rows": duplicate_rows,
        "preview_rows": preview_rows,
    }


@app.post("/api/analyze-dataset")
async def analyze_dataset(
    file: UploadFile = File(...),
    text_column: str = Form(...),
    label_column: Optional[str] = Form(default=None),
    date_column: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    display_name = _sanitize_display_name(file.filename, "dataset.csv")
    ext = Path(display_name).suffix.lower()
    if ext not in ALLOWED_DATASET_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Please upload .csv, .xlsx, or .xls.",
        )

    content = await file.read()
    df = _read_tabular_bytes(content, ext)

    if text_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Selected text column '{text_column}' does not exist in {display_name}.",
        )

    use_label_col = label_column if label_column and label_column in df.columns else None
    use_date_col = date_column if date_column and date_column in df.columns else None

    total_input = int(len(df))
    duplicate_rows = int(df.duplicated().sum())
    missing_text_count = int(df[text_column].isna().sum())

    valid_mask = df[text_column].notna() & (df[text_column].astype(str).str.strip().str.len() > 0)
    df_valid = df[valid_mask].copy()
    empty_text_count = total_input - int(len(df_valid))

    if len(df_valid) == 0:
        raise HTTPException(
            status_code=422,
            detail=f"Column '{text_column}' contains no non-empty text rows to analyse.",
        )

    pred = get_predictor()
    raw_texts = df_valid[text_column].astype(str).tolist()
    predictions = pred.predict_batch(raw_texts)

    # Extra metadata columns to preserve (e.g., airline, name, retweet_count) up to 4 helpful columns
    skip_cols = {text_column}
    if use_label_col:
        skip_cols.add(use_label_col)
    if use_date_col:
        skip_cols.add(use_date_col)
    extra_cols = [c for c in df.columns if c not in skip_cols and c not in ("clean_text", "stemmed_text")][:4]

    errors: List[str] = []
    if empty_text_count > 0:
        errors.append(
            f"Skipped {empty_text_count:,} row(s) with missing or empty values in '{text_column}'."
        )

    records: List[Dict[str, Any]] = []
    skipped_post_clean = 0
    unmatched_labels = 0

    for idx, ((orig_idx, row), pred_item) in enumerate(zip(df_valid.iterrows(), predictions)):
        if not pred_item["preprocessed_text"]:
            skipped_post_clean += 1
            continue

        true_lbl = normalise_ground_truth(row[use_label_col]) if use_label_col else None
        if use_label_col and true_lbl is None:
            unmatched_labels += 1

        ts_val = None
        if use_date_col and pd.notna(row[use_date_col]):
            ts_val = str(row[use_date_col])

        row_meta: Dict[str, Any] = {}
        for ec in extra_cols:
            val = row[ec]
            row_meta[ec] = None if pd.isna(val) else str(val)

        records.append(
            {
                "id": f"row-{orig_idx}-{idx}",
                "row_index": int(orig_idx) + 1,
                "original_text": pred_item["original_text"],
                "preprocessed_text": pred_item["preprocessed_text"],
                "predicted_sentiment": pred_item["predicted_sentiment"],
                "probabilities": pred_item["probabilities"],
                "true_label": true_lbl,
                "is_correct": (true_lbl == pred_item["predicted_sentiment"]) if true_lbl else None,
                "timestamp": ts_val,
                "metadata": row_meta,
            }
        )

    if skipped_post_clean > 0:
        errors.append(
            f"Skipped {skipped_post_clean:,} row(s) whose text contained no analysable tokens after cleaning."
        )
    if use_label_col and unmatched_labels > 0:
        errors.append(
            f"{unmatched_labels:,} row(s) in '{use_label_col}' had non-standard or missing labels and were excluded from accuracy metrics."
        )

    if not records:
        raise HTTPException(
            status_code=422,
            detail="No valid analysable text records remained after preprocessing.",
        )

    analysis_id = uuid.uuid4().hex[:12]
    summary = build_analysis_summary(
        analysis_id=analysis_id,
        source_type="records",
        source_name=display_name,
        records=records,
        model_info=pred.metadata,
        validation_stats={
            "total_input_rows": total_input,
            "valid_rows": len(records),
            "skipped_empty_rows": empty_text_count + skipped_post_clean,
            "missing_text_values": missing_text_count,
            "duplicate_rows": duplicate_rows,
            "text_column": text_column,
            "label_column": use_label_col,
            "date_column": use_date_col,
        },
        errors=errors,
    )
    return storage.save_analysis(summary)


@app.get("/api/analysis-summary")
def get_analysis_summary(analysis_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    summary = storage.get_analysis(analysis_id)
    if not summary:
        return {"has_analysis": False, "analysis": None}
    return {"has_analysis": True, "analysis": summary}


@app.get("/api/history")
def get_history() -> Dict[str, Any]:
    return {"items": storage.list_history(limit=50)}


@app.delete("/api/history/{analysis_id}")
def remove_history_item(analysis_id: str) -> Dict[str, Any]:
    if not re.match(r"^[A-Za-z0-9_-]{4,64}$", analysis_id):
        raise HTTPException(status_code=400, detail="Invalid analysis ID.")
    deleted = storage.delete_analysis(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return {"deleted": True, "analysis_id": analysis_id}


@app.delete("/api/history")
def remove_all_history() -> Dict[str, Any]:
    storage.clear_history()
    return {"cleared": True}


@app.get("/api/model-info")
def get_model_info() -> Dict[str, Any]:
    pred = get_predictor()
    notebook_results = {}
    if NOTEBOOK_RESULTS_JSON.exists():
        with open(NOTEBOOK_RESULTS_JSON, "r", encoding="utf-8") as f:
            notebook_results = json.load(f)

    return {
        "active_model": pred.metadata,
        "custom_model_available": pred.custom_exists(),
        "custom_model": pred.get_custom_metadata(),
        "ocr": check_ocr_available(),
        "notebook_results": notebook_results,
        "retrain_algorithms": ALLOWED_ALGORITHMS,
    }


@app.post("/api/switch-model")
def switch_model(payload: SwitchModelRequest) -> Dict[str, Any]:
    pred = get_predictor()
    if payload.origin == "original":
        meta = pred.load_original()
    else:
        try:
            meta = pred.load_custom()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"active_model": meta}


@app.post("/api/train-model")
async def train_model_endpoint(
    file: UploadFile = File(...),
    text_column: str = Form(...),
    label_column: str = Form(...),
    algorithm: str = Form(default="linear_svm"),
) -> Dict[str, Any]:
    display_name = _sanitize_display_name(file.filename, "training_data.csv")
    ext = Path(display_name).suffix.lower()
    if ext not in ALLOWED_DATASET_EXTS:
        raise HTTPException(status_code=400, detail="Upload a .csv, .xlsx, or .xls labelled dataset.")

    content = await file.read()
    df = _read_tabular_bytes(content, ext)

    try:
        custom_meta = train_custom_model(
            df=df,
            text_column=text_column,
            label_column=label_column,
            algorithm=algorithm,
            dataset_name=display_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pred = get_predictor()
    active_meta = pred.load_custom()
    return {"trained": True, "active_model": active_meta, "custom_model": custom_meta}


@app.get("/api/download-results")
def download_results(
    analysis_id: Optional[str] = Query(default=None),
    format: str = Query(default="csv", pattern="^(csv|xlsx)$"),
):
    summary = storage.get_analysis(analysis_id)
    if not summary:
        raise HTTPException(status_code=404, detail="No analysis results found to export.")

    aid = re.sub(r"[^A-Za-z0-9_-]", "", summary["analysis_id"])
    supports_probs = bool(summary["model_info"].get("supports_probabilities", False))
    records = summary["records"]

    if format == "csv":
        out_path = export_records_to_csv(aid, records, supports_probs)
        media_type = "text/csv; charset=utf-8"
    else:
        out_path = export_records_to_excel(aid, records, supports_probs)
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    return FileResponse(
        path=str(out_path),
        filename=out_path.name,
        media_type=media_type,
    )


@app.get("/api/sample-file/{kind}")
def download_sample_file(kind: str):
    file_map = {
        "csv": (SAMPLE_DIR / "example_airline_tweets.csv", "text/csv; charset=utf-8"),
        "xlsx": (
            SAMPLE_DIR / "example_airline_tweets.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
        "png": (SAMPLE_DIR / "example_positive_review.png", "image/png"),
        "jpg": (SAMPLE_DIR / "example_negative_complaint.jpg", "image/jpeg"),
    }
    if kind not in file_map:
        raise HTTPException(status_code=404, detail="Unknown sample file type.")
    path, media_type = file_map[kind]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file is not generated yet.")
    return FileResponse(path=str(path), filename=path.name, media_type=media_type)
