# Sentiment Analysis Using NLP

Web application for the **Sentiment Analysis Using NLP** internship project, built directly from `Sentiment_Analysis.ipynb` and `Internship_Report_AI_Engineer.pdf` using the **Twitter US Airline Sentiment** dataset.

## Verified Notebook Pipeline & Benchmarks
- **Dataset**: Twitter US Airline Sentiment (`14,640` raw tweets → `14,407` cleaned unique tweets; stratified 80/20 split: `11,525` train / `2,882` test, `random_state=42`).
- **Preprocessing (`preprocessing/text_preprocessor.py`)**: Exact NLTK pipeline from the notebook — HTML entity decoding, lowercasing, URL & `@mention` removal, hashtag word retention, contraction expansion (`n't` → `not`, `can't` → `can not`, `won't` → `will not`), punctuation/number removal, word tokenization, stop-word removal **preserving negation words** (`not`, `no`, `nor`, `never`, `n't`), and WordNet lemmatization.
- **Winning Model**: Tuned **Linear SVM (`LinearSVC`)** with **TF-IDF** (`C=0.1`, `class_weight="balanced"`, `min_df=3`, `ngram_range=(1, 2)`, `sublinear_tf=True`).
- **Verified Test Metrics**: **79.84% accuracy**, **0.7363 macro F1**, **0.7957 weighted F1**. Neutral sentiment is the hardest class (F1 `0.6121` vs `0.8764` negative and `0.7204` positive).

## Project Structure
- `preprocessing/` — NLTK text normalization, negation-preserving stop-word filtering, lemmatization, and stemming.
- `model/` — Reproducible notebook trainer (`train_from_notebook.py`), inference wrapper (`predictor.py`), separate supervised trainer (`trainer.py`), and saved `.joblib` artifacts in `model/artifacts/`.
- `ocr/` — Tesseract OCR engine (`ocr_engine.py`) for PNG, JPG, and JPEG images.
- `analytics/` — Pandas column auto-detection, KPI/distribution/word-frequency/trend/evaluation aggregation (`aggregator.py`), and CSV/Excel export (`exporter.py`).
- `backend/` — FastAPI server (`main.py`) and SQLite persistence (`storage.py`).
- `src/` — React + TypeScript + Tailwind CSS frontend (`pages/`, `dashboard/`, `components/`, `services/`, `utils/`).
- `uploads/` & `exports/` — Isolated temporary upload processing and generated CSV/Excel exports.
- `sample_data/` — Clearly marked example CSV, Excel, and image files for testing.

## System & OCR Installation
Tesseract OCR must be installed on the host OS so `pytesseract` can extract text from uploaded images:

- **Ubuntu / Debian**:
  ```bash
  sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
  ```
- **macOS (Homebrew)**:
  ```bash
  brew install tesseract
  ```
- **Windows**:
  Install Tesseract OCR from UB Mannheim (`https://github.com/UB-Mannheim/tesseract/wiki`) and add its installation folder to `PATH`.

## Python & Frontend Setup
1. **Create a Python virtual environment and install dependencies**:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   .venv/bin/python -c "import nltk; [nltk.download(p) for p in ('stopwords', 'punkt', 'punkt_tab', 'wordnet', 'omw-1.4')]"
   ```
2. **Build / verify the model artifacts**:
   If you already have `best_pipeline.joblib`, `vectorizer.joblib`, and `best_model.joblib` exported from the notebook, copy them into `model/artifacts/`. Otherwise, run the reproducible notebook training script against `tweets_preprocessed_c23f34cb.csv`:
   ```bash
   .venv/bin/python model/train_from_notebook.py
   ```
   *(Note: The optional Keras BiLSTM `bilstm_model.keras` and offline HuggingFace RoBERTa model from the notebook are documented in the Model Information view; inference uses the winning tuned Linear SVM pipeline.)*
3. **Install Node.js dependencies**:
   ```bash
   npm install
   ```

## Running the Application
### Single-Command Mode (Express Gateway + FastAPI + Vite on Port 3000)
```bash
npm run dev
```
This automatically spawns the Python FastAPI server on `127.0.0.1:8001` (if not already running), proxies `/api/*` requests, and serves the React application on `http://localhost:3000`.

### Separate Backend & Frontend Mode
Terminal 1 (FastAPI Backend):
```bash
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8001
```
Terminal 2 (React Frontend):
```bash
PYTHON_API_PORT=8001 npm run dev
```

## Running Tests
- **Frontend logic unit tests**:
  ```bash
  npx --yes tsx --test src/utils/dashboardHelpers.test.ts
  ```
- **Backend API & NLP/OCR integration tests**:
  ```bash
  .venv/bin/python tests/test_backend_api.py
  ```
