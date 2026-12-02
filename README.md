# ClauseGuard: Terms of Service Risk Analyzer

ClauseGuard reads a Terms of Service PDF and breaks it into clauses. It then sorts each clause into a category, rates its risk (Low, Medium or High) and flags clauses that work against the user. A local LLM explains each clause in plain language.

NLP course project, B.Tech CSE, RV University, Bengaluru.

> **Not legal advice.** ClauseGuard is a study aid. It can miss or misjudge clauses, so read the original document before relying on it.

---

## Features

- **PDF ingestion.** Text is extracted with pdfplumber, with pypdf as a fallback. Pages that are scanned images can be read with Tesseract OCR, which is optional.
- **Layout-aware clause segmentation.** Headers, footers and page numbers are removed. Headings, numbered lists and paragraphs are detected. Each clause is an exact slice of the document text, so the frontend can highlight it in place.
- **V7 hybrid classifier.** It combines sentence embeddings (all-MiniLM-L6-v2), TF-IDF features and hand-written legal cue features. It predicts three things for each clause:
  - category, using LinearSVC
  - risk level, using logistic regression
  - red flag, using logistic regression
- **Risk and red-flag reconciliation.** This guarantees the two outputs never contradict each other:
  - High risk → always a red flag
  - Low risk → never a red flag
  - Medium risk → a red flag if the classifier's probability is ≥ 0.45
- **Legal override rules.** Five rules catch patterns the model misses:
  - boilerplate
  - sharing data with affiliates
  - opt-out clauses
  - no refunds
  - class-action and jury-trial waivers
- **Plain-language summaries.** Qwen 2.5 7B runs locally through Ollama and returns, for each clause:
  - a summary
  - an explanation
  - what it means for the consumer
  - points to watch out for
  - anything the clause leaves unspecified
- **React dashboard.** It shows a risk overview, a category breakdown and red-flag cards. A reader view highlights each clause in the document, and a clause inspector shows the details for one clause.

## Architecture

```
PDF ─► pdf_extractor ─► layout ─► clause_segmenter ─► V7 classifier ─► reconcile + override rules ─► Qwen 2.5 (Ollama) ─► JSON ─► React UI
       (pdfplumber,    (headers,   (exact char spans)   (MiniLM + TF-IDF   (risk_engine/)               (llm/)
        OCR fallback)   headings)                         + legal cues)
```

| Layer | Folder | Stack |
|---|---|---|
| Frontend | `frontend/` | React 18, Vite, Recharts, React Router |
| API | `backend/` | FastAPI, Uvicorn; uploads are processed as background jobs that the frontend polls |
| Document processing | `document_processing/tos_pipeline/` | pdfplumber, pypdf, pytesseract |
| Classification | `inference/`, `models/v7_hybrid/` | scikit-learn, sentence-transformers |
| Rules | `risk_engine/` | Python regex rules and legal cue features |
| LLM | `llm/` | Ollama with `qwen2.5:7b` |
| Training | `training/train_v7.py` | scikit-learn, pandas |

## Results

The dataset has 490 labelled ToS clauses. The held-out test set has 98 clauses. All scores are macro-F1.

| Target | V5 (SBERT only), held-out | **V7 hybrid, held-out** | V7, 5-fold CV |
|---|---|---|---|
| Clause category | 0.706 | **0.773** | 0.721 |
| Risk level | 0.590 | **0.622** | 0.590 |
| Red flag | 0.699 | **0.752** | 0.746 |

- **Contradictions:** reconciliation brought the share of clauses where risk level and red flag disagree from 6.5% down to 0%.
- **High-risk recall:** 0.475 (5-fold CV).
- **Clause segmentation (boundary F1):** 0.845 on PDFs and 0.890 on plain text. The segmenter finds 99.8–99.9% of true clauses.

The full reports are in `reports/v7_validation/` and `reports/hybrid_validation/`. The segmentation evaluation is in `document_processing/eval/`.

## Project structure

```
backend/                 FastAPI app (main.py) and loader for the default demo document (data_adapter.py)
document_processing/     tos_pipeline v2: extraction, layout, segmentation, tests and evaluation
document_processing_v1/  first version of the pipeline, kept for comparison
frontend/                React + Vite dashboard
inference/               V7 production classifier, document analyzer, older V5 classifier and validation scripts
llm/                     Ollama client, prompts and output validation
models/                  v7_hybrid (in use), v5_sentence_bert (holds the MiniLM encoder), v3_tfidf (baseline)
reports/                 validation results and the default OpenAI ToS demo analysis
risk_engine/             legal cue features, override rules, risk/red-flag reconciliation
training/                train_v7.py
```

## Setup

### Prerequisites

- Python 3.10 or newer (developed on 3.13)
- Node.js 18 or newer
- [Ollama](https://ollama.com), for clause summaries
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki). This is optional and only needed for scanned PDFs. On Windows, install it to the default `C:\Program Files\Tesseract-OCR\` and it is found automatically.

### 1. Python backend

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Local LLM

```bash
ollama pull qwen2.5:7b
```

Keep Ollama running in the background. Its default address is `http://localhost:11434`; to change it, edit `llm/config.py`.

### 3. Frontend

```bash
cd frontend
npm install
```

## Running

Open two terminals.

**Terminal 1: backend.** Run this from the project root:

```bash
# Windows
.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
# macOS / Linux
python -m uvicorn backend.main:app --reload
```

**Terminal 2: frontend.** Run this from the `frontend` folder:

```bash
cd frontend
npm run dev
```

Then open http://localhost:5173.

The Vite dev server proxies `/api` to the backend on port 8000, so the browser makes no cross-origin requests. Brave Shields does not block it.

The "Previously analyzed" document on the home page is the OpenAI Terms of Use, loaded from `reports/demo_default/`.

## Tests and evaluation

```bash
python -m pytest -q document_processing/tests
python document_processing/eval/eval_segmentation.py
```

## Retraining the classifier

The training dataset is not included in this repo. Point the script at your copy:

```bash
python -m training.train_v7 --dataset path/to/tos_prime_dataset_v3_final.xlsx
```

The script reads the `Prime_Clauses` sheet. It writes the models to `models/v7_hybrid/` and the reports to `reports/v7_validation/`.

## Notes

- `models/v6_distilbert/` is not in the repo because each of its weight files is about 255 MB, above GitHub's 100 MB file limit. The running app uses only V7, so you don't need it. It was used only in the older comparison scripts (`inference/hybrid_classifier.py`, `inference/validate_hybrid.py`).
- `models/v5_sentence_bert/encoder/model.safetensors` (about 87 MB) is included because V7 needs it to compute embeddings. GitHub shows a size warning when you push it, but accepts it.
- Uploaded documents and their analyses are saved under `data/` and `reports/inference_results/`. Both folders are git-ignored.

## Limitations

- High-risk recall is 0.475, so some risky clauses are rated Medium or Low.
- The classifier was trained on only 490 clauses, so its accuracy varies across industries. For example, seller agreements differ from consumer ToS.
- Summarizing a clause with the local LLM takes a few seconds, so a long document can take several minutes.
- OCR quality depends on the quality of the scan.

## Team

Ayush · Aryav · Aniketh · Chaturvi P

Guide: Dr. Merin Thomas, RV University
