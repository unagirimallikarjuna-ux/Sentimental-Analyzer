"""
End-to-end backend verification suite testing all 12 core scenarios:
- Health & model artifact verification
- Preprocessing negation retention & exact notebook sample predictions
- PNG OCR image upload -> positive sentiment
- JPG OCR image upload -> negative sentiment
- Blank PNG image -> helpful 422 error ("No readable English text...")
- CSV preview & analysis with ground-truth labels -> confusion matrix & metrics present
- Excel (.xlsx) analysis without ground-truth labels -> evaluation is null
- Empty & invalid file error handling
- CSV and Excel result exports
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)
SAMPLE_DIR = ROOT_DIR / "sample_data"


def run_all() -> None:
    # 1. Health & Model Info
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    h = r.json()
    assert h["status"] == "ok"
    assert h["model_loaded"] is True
    assert h["ocr"]["available"] is True

    # 2. Single-text prediction with negation preservation
    r = client.post(
        "/api/analyze-text",
        json={"text": "Not happy at all, the flight was delayed for five hours."},
    )
    assert r.status_code == 200, r.text
    d = r.json()
    assert "not" in d["preprocessed_text"].split()
    assert d["predicted_sentiment"] == "negative"
    assert d["supports_probabilities"] is False

    # Neutral & Positive checks
    r_pos = client.post(
        "/api/analyze-text",
        json={"text": "The flight was smooth and the crew were really friendly, thank you!"},
    )
    assert r_pos.json()["predicted_sentiment"] == "positive"

    r_neu = client.post(
        "/api/analyze-text",
        json={"text": "What time does the first flight to Boston leave tomorrow?"},
    )
    assert r_neu.json()["predicted_sentiment"] == "neutral"

    # 3. PNG image upload with readable text
    with open(SAMPLE_DIR / "example_positive_review.png", "rb") as f:
        r_png = client.post("/api/analyze-image", files=[("files", ("example_positive_review.png", f, "image/png"))])
    assert r_png.status_code == 200, r_png.text
    png_data = r_png.json()
    assert png_data["kpis"]["total_processed"] == 1
    assert png_data["kpis"]["positive_count"] == 1
    assert png_data["evaluation"] is None
    assert "smooth" in png_data["records"][0]["original_text"].lower()

    # 4. JPG image upload with readable text
    with open(SAMPLE_DIR / "example_negative_complaint.jpg", "rb") as f:
        r_jpg = client.post("/api/analyze-image", files=[("files", ("example_negative_complaint.jpg", f, "image/jpeg"))])
    assert r_jpg.status_code == 200, r_jpg.text
    jpg_data = r_jpg.json()
    assert jpg_data["kpis"]["total_processed"] == 1
    assert jpg_data["kpis"]["negative_count"] == 1
    assert "delayed" in jpg_data["records"][0]["original_text"].lower()

    # 5. Blank PNG image -> helpful 422 error
    with open(SAMPLE_DIR / "example_blank.png", "rb") as f:
        r_blank = client.post("/api/analyze-image", files=[("files", ("example_blank.png", f, "image/png"))])
    assert r_blank.status_code == 422, r_blank.text
    assert "no readable" in r_blank.json()["detail"].lower()

    # 6. CSV preview & labelled dataset analysis -> evaluation metrics + trends + downloads
    with open(SAMPLE_DIR / "example_airline_tweets.csv", "rb") as f:
        r_prev = client.post("/api/preview-dataset", files={"file": ("example_airline_tweets.csv", f, "text/csv")})
    assert r_prev.status_code == 200, r_prev.text
    prev = r_prev.json()
    assert prev["suggested_text_column"] == "text"
    assert prev["suggested_label_column"] == "airline_sentiment"
    assert prev["suggested_date_column"] == "tweet_created"

    with open(SAMPLE_DIR / "example_airline_tweets.csv", "rb") as f:
        r_csv = client.post(
            "/api/analyze-dataset",
            files={"file": ("example_airline_tweets.csv", f, "text/csv")},
            data={
                "text_column": "text",
                "label_column": "airline_sentiment",
                "date_column": "tweet_created",
            },
        )
    assert r_csv.status_code == 200, r_csv.text
    csv_sum = r_csv.json()
    kpis = csv_sum["kpis"]
    assert kpis["total_processed"] == 12
    assert kpis["positive_count"] + kpis["negative_count"] + kpis["neutral_count"] == len(csv_sum["records"])
    assert csv_sum["evaluation"] is not None
    assert csv_sum["evaluation"]["evaluated_count"] == 12
    assert csv_sum["trends"] is not None and len(csv_sum["trends"]) >= 2

    # 7. Excel (.xlsx) unlabeled dataset analysis -> evaluation MUST be null
    with open(SAMPLE_DIR / "example_airline_tweets.xlsx", "rb") as f:
        r_xlsx = client.post(
            "/api/analyze-dataset",
            files={
                "file": (
                    "example_airline_tweets.xlsx",
                    f,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
            data={"text_column": "text"},
        )
    assert r_xlsx.status_code == 200, r_xlsx.text
    xlsx_sum = r_xlsx.json()
    assert xlsx_sum["kpis"]["total_processed"] == 12
    assert xlsx_sum["evaluation"] is None
    assert xlsx_sum["trends"] is None

    # 8. Download CSV and Excel results
    aid = csv_sum["analysis_id"]
    dl_csv = client.get(f"/api/download-results?analysis_id={aid}&format=csv")
    assert dl_csv.status_code == 200
    assert "predicted_sentiment" in dl_csv.text

    dl_xlsx = client.get(f"/api/download-results?analysis_id={aid}&format=xlsx")
    assert dl_xlsx.status_code == 200
    assert dl_xlsx.content[:2] == b"PK"  # valid ZIP/XLSX container

    # 9. Empty and invalid files return clear 400 errors
    r_empty = client.post("/api/preview-dataset", files={"file": ("empty.csv", b"", "text/csv")})
    assert r_empty.status_code == 400

    r_bad = client.post("/api/preview-dataset", files={"file": ("bad.txt", b"hello", "text/plain")})
    assert r_bad.status_code == 400

    # 10. Model info endpoint includes notebook results
    r_mi = client.get("/api/model-info")
    assert r_mi.status_code == 200
    mi = r_mi.json()
    assert mi["active_model"]["test_metrics"]["accuracy"] == 0.7984
    assert mi["active_model"]["test_metrics"]["f1_macro"] == 0.7363

    print("ALL BACKEND E2E TESTS PASSED!")


if __name__ == "__main__":
    run_all()
