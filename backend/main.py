
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import re
import threading

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from backend.data_adapter import load_document_bundle
from document_processing.tos_pipeline.document_pipeline import process_pdf
from inference.document_analyzer import analyze_document


PROJECT_ROOT = Path(__file__).resolve().parent.parent

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
PROCESSED_DIR = PROJECT_ROOT / "reports" / "document_processing" / "uploads"
ANALYSIS_DIR = PROJECT_ROOT / "reports" / "inference_results" / "uploads"

MAX_UPLOAD_SIZE = 25 * 1024 * 1024  # 25 MB
MIN_CHARS_PER_PAGE = 200            # below this the PDF is (almost) blank, e.g. a failed web-page print

# Background analysis jobs. Uploads return at once with a job id and the browser polls
# /api/jobs/{id}; this keeps every HTTP request short (tunnels/proxies cut long requests,
# e.g. Cloudflare after ~100 s). One worker = one analysis at a time on the local GPU.
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
EXECUTOR = ThreadPoolExecutor(max_workers=1)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def update_job(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(fields, updated_at=_now())


def check_extraction_quality(processed: dict) -> dict | None:
    """Reject near-empty PDFs and describe OCR use so the UI can warn the reader."""
    pages = processed.get("pages") or []
    total_pages = processed.get("document", {}).get("total_pages") or len(pages) or 1
    text_chars = len(processed.get("document_text") or "")

    if text_chars / total_pages < MIN_CHARS_PER_PAGE:
        raise ValueError(
            "This PDF contains almost no readable text "
            f"({text_chars} characters across {total_pages} pages). It may be blank or a failed print of a web page. "
            "Open the terms in your browser, press Ctrl+P and choose 'Save as PDF', then upload that file."
        )

    ocr_pages = sum(1 for p in pages if p.get("extraction_method") == "ocr")
    if not ocr_pages:
        return None
    return {
        "type": "ocr",
        "ocr_pages": ocr_pages,
        "total_pages": total_pages,
        "message": (
            f"{ocr_pages} of {total_pages} pages had no text layer and were read with OCR, so some wording may be "
            "inaccurate. For best results upload a PDF saved with 'Save as PDF' (text you can select)."
        ),
    }

# In-memory document registry for the current backend session.
DOCUMENT_STORE = {}


app = FastAPI(
    title="Legal Terms & ToS Summarizer API",
    description="API for PDF upload, clause extraction and consumer risk analysis.",
    version="2.0.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_default_bundle():
    """Load the existing OpenAI ToS document."""
    try:
        return load_document_bundle()
    except Exception:
        return None


def get_bundle(document_id: str):
    """Retrieve an uploaded or default document."""
    if document_id in DOCUMENT_STORE:
        return DOCUMENT_STORE[document_id]

    default_bundle = get_default_bundle()

    if (
        default_bundle
        and default_bundle["document"].get("document_id") == document_id
    ):
        return default_bundle

    return None


def process_uploaded_pdf(pdf_path: Path, document_folder: Path, progress=None):
    """Run extraction, classification and clause simplification."""

    processed_folder = document_folder / "processed"
    analysis_folder = document_folder / "analysis"

    processed_folder.mkdir(parents=True, exist_ok=True)
    analysis_folder.mkdir(parents=True, exist_ok=True)

    # Step 1: PDF extraction and clause segmentation.
    if progress:
        progress("reading", 0, 0, "Reading the PDF and splitting it into clauses")
    processed = process_pdf(
        pdf_path,
        output_dir=processed_folder,
        save=True,
    )

    processed_path = Path(processed["processing"]["output_path"])
    quality_notice = check_extraction_quality(processed)

    # Step 2: Production ML classification and Ollama simplification.
    analysis_path = analysis_folder / (
        f"document_analysis_{processed['document']['document_id']}.json"
    )

    analyze_document(
        input_path=processed_path,
        output_path=analysis_path,
        enable_llm=True,
        progress=progress,
    )

    # Step 3: Combine source clauses and model predictions.
    bundle = load_document_bundle(
        processed_path=processed_path,
        analysis_path=analysis_path,
    )
    bundle["quality_notice"] = quality_notice

    return bundle


@app.get("/")
def root():
    return {
        "message": "Legal Terms & ToS Summarizer API is running.",
        "docs": "/docs",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "upload_enabled": True,
        "registered_documents": len(DOCUMENT_STORE),
    }


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and fully analyze a PDF document."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename was provided.",
        )

    safe_filename = Path(file.filename).name

    if Path(safe_filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF exceeds the 25 MB upload limit.",
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not appear to be a valid PDF.",
        )

    upload_id = uuid4().hex
    document_folder = UPLOAD_DIR / upload_id

    document_folder.mkdir(parents=True, exist_ok=True)

    pdf_path = document_folder / safe_filename
    pdf_path.write_bytes(content)

    job_id = upload_id
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "message": "Waiting for the analyzer",
            "done": 0,
            "total": 0,
            "file_name": safe_filename,
            "document_id": None,
            "error": None,
            "created_at": _now(),
            "updated_at": _now(),
        }
    EXECUTOR.submit(run_analysis_job, job_id, pdf_path, document_folder)

    return {"status": "queued", "job_id": job_id, "file_name": safe_filename}


def run_analysis_job(job_id: str, pdf_path: Path, document_folder: Path) -> None:
    """Runs in the background worker thread."""

    def progress(stage: str, done: int, total: int, message: str) -> None:
        update_job(job_id, status="running", stage=stage, done=done, total=total, message=message)

    update_job(job_id, status="running", stage="reading", message="Starting analysis")
    try:
        bundle = process_uploaded_pdf(pdf_path, document_folder, progress=progress)
        document_id = bundle["document"].get("document_id")
        if not document_id:
            raise ValueError("Document processing did not produce a document ID.")
        DOCUMENT_STORE[document_id] = bundle
        update_job(
            job_id,
            status="done",
            stage="done",
            message="Analysis complete",
            document_id=document_id,
            total_pages=bundle["document"].get("total_pages"),
            integration_summary=bundle["integration_summary"],
            risk_summary=bundle["risk_summary"],
            quality_notice=bundle.get("quality_notice"),
        )
    except ValueError as exc:
        update_job(job_id, status="failed", stage="failed", error=str(exc), error_code=422)
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        update_job(job_id, status="failed", stage="failed",
                   error=f"Document analysis failed: {exc}", error_code=500)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = dict(JOBS.get(job_id) or {})
        if job and job["status"] == "queued":
            job["queue_position"] = sum(
                1 for j in JOBS.values()
                if j["status"] in ("queued", "running") and j["created_at"] < job["created_at"]
            ) + 1
    if not job:
        raise HTTPException(status_code=404, detail="Analysis job not found (the backend may have restarted).")
    return job


@app.get("/api/documents")
def list_documents():
    documents = []

    default_bundle = get_default_bundle()

    if default_bundle:
        document = default_bundle["document"]
        documents.append({
            "document_id": document.get("document_id"),
            "file_name": document.get("file_name"),
            "title": document.get("metadata", {}).get("title"),
            "total_pages": document.get("total_pages"),
            "total_segments": len(default_bundle["clauses"]),
            "analyzed_clauses": default_bundle[
                "integration_summary"
            ]["analyzed_clauses"],
        })

    for document_id, bundle in DOCUMENT_STORE.items():
        if default_bundle and document_id == default_bundle["document"].get(
            "document_id"
        ):
            continue

        document = bundle["document"]

        documents.append({
            "document_id": document_id,
            "file_name": document.get("file_name"),
            "title": document.get("metadata", {}).get("title"),
            "total_pages": document.get("total_pages"),
            "total_segments": len(bundle["clauses"]),
            "analyzed_clauses": bundle[
                "integration_summary"
            ]["analyzed_clauses"],
        })

    return {"documents": documents}


@app.get("/api/documents/{document_id}")
def get_document(document_id: str):
    bundle = get_bundle(document_id)

    if bundle is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return bundle


@app.get("/api/documents/{document_id}/clauses/{clause_id}")
def get_clause(document_id: str, clause_id: str):
    bundle = get_bundle(document_id)

    if bundle is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    for clause in bundle["clauses"]:
        if clause["clause_id"] == clause_id:
            return clause

    raise HTTPException(
        status_code=404,
        detail="Clause not found.",
    )
