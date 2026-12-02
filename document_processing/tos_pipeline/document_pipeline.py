"""End-to-end document processing: PDF or pasted text -> clauses ready for analysis and highlighting.

    PDF / text -> extraction (+OCR) -> artifact removal -> layout blocks -> clause segmentation -> JSON

Usage
-----
    python -m tos_pipeline path/to/terms.pdf
    python -m tos_pipeline --text pasted_terms.txt
or from code::

    from tos_pipeline import process_pdf, process_text
    result = process_pdf("terms.pdf")
    for clause in result["clauses"]:
        print(clause["char_start"], clause["char_end"], clause["text"][:80])
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path

try:
    from .clause_segmenter import attach_links, attach_raw_offsets, segment_blocks
    from .config import PipelineConfig
    from .layout import build_blocks, pages_from_text, prepare_lines
    from .pdf_extractor import extract_pdf
except ImportError:  # pragma: no cover - run as a plain script
    from clause_segmenter import attach_links, attach_raw_offsets, segment_blocks
    from config import PipelineConfig
    from layout import build_blocks, pages_from_text, prepare_lines
    from pdf_extractor import extract_pdf

log = logging.getLogger("tos_pipeline")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "document_processing"
SCHEMA_VERSION = "2.0"


def _process_pages(pages: list[dict], cfg: PipelineConfig, *, document_id: str, raw_text: str | None) -> dict:
    lines, removed = prepare_lines(pages, cfg)
    if not any(not l.blank for l in lines):
        raise ValueError("No text left after removing headers, footers and navigation. "
                         "Inspect the extracted text (the PDF may be scanned: enable OCR).")
    blocks, stats = build_blocks(lines, cfg)
    seg = segment_blocks(blocks, cfg, document_id)
    if not seg["clauses"]:
        raise ValueError("No clauses could be identified. Inspect the extracted text.")
    if raw_text is not None:
        attach_raw_offsets(seg["clauses"], seg["blocks"], raw_text)
    unassigned = attach_links(seg["clauses"], seg["blocks"], lines, pages, seg["document_text"])

    page_spans = []
    for p in pages:
        n = p["page_number"]
        inside = [b for b in seg["blocks"] if b.page_start <= n <= b.page_end]
        page_spans.append({
            "page_number": n, "extraction_method": p.get("extraction_method"), "quality": p.get("quality"),
            "char_start": min((b.char_start for b in inside), default=None),
            "char_end": max((b.char_end for b in inside), default=None),
            "extracted_characters": len(p.get("text", ""))})
    for c in seg["clauses"]:
        c.pop("_blocks", None)

    by_type: dict[str, int] = {}
    for o in seg["other_segments"]:
        by_type[o["segment_type"]] = by_type.get(o["segment_type"], 0) + 1
    return {
        "document_text": seg["document_text"], "pages": page_spans, "clauses": seg["clauses"],
        "other_segments": seg["other_segments"], "dates": seg["dates"], "unassigned_links": unassigned,
        "removed_artifacts": {k: {"count": len(v), "examples": sorted(set(v))[:5]} for k, v in removed.items()},
        "layout": {"geometry": stats.geometry, "body_font_size": round(stats.body_size, 2) if stats.geometry else None,
                   "heading_font_sizes": stats.heading_sizes},
        "other_segment_counts": by_type,
    }


def _wrap(result: dict, document: dict, cfg: PipelineConfig, warnings: list[str]) -> dict:
    clauses = result["clauses"]
    review = sum(c["needs_review"] for c in clauses)
    out = {
        "project": "Legal Terms & ToS Summarizer",
        "schema_version": SCHEMA_VERSION,
        "document": {**document, "dates": result["dates"], "warnings": warnings},
        "processing": {
            "processed_at": datetime.now().astimezone().isoformat(),
            "total_clauses": len(clauses), "clauses_needing_review": review,
            "other_segments": result["other_segment_counts"],
            "removed_artifacts": result["removed_artifacts"], "layout": result["layout"],
            "config": cfg.to_dict(), "status": "success",
        },
        "document_text": result["document_text"], "pages": result["pages"],
        "clauses": clauses, "other_segments": result["other_segments"],
        "unassigned_links": result["unassigned_links"],
    }
    return out


def process_pdf(pdf_path: str | Path, config: PipelineConfig | None = None, *,
                output_dir: str | Path | None = None, save: bool = False) -> dict:
    """Process a PDF. Set ``save=True`` (or use the CLI) to write the JSON result to ``output_dir``."""
    cfg = config or PipelineConfig()
    extracted = extract_pdf(pdf_path, cfg)
    log.info("Extracted %s: %d pages, %d chars, methods=%s", extracted["file_name"], extracted["total_pages"],
             extracted["total_characters"], extracted["extraction_methods"])
    if extracted["total_characters"] == 0:
        raise ValueError("No text could be extracted from this PDF. It may be scanned: "
                         "install pytesseract + tesseract and use ocr='auto' or 'force'.")
    result = _process_pages(extracted["pages"], cfg, document_id=extracted["document_id"], raw_text=None)
    document = {k: extracted[k] for k in ("file_name", "file_path", "sha256", "document_id", "total_pages",
                                          "extracted_pages", "total_characters", "extraction_methods", "metadata")}
    document["input_type"] = "pdf"
    out = _wrap(result, document, cfg, extracted["warnings"])
    if cfg.keep_lines_in_output:
        out["lines"] = {p["page_number"]: p["lines"] for p in extracted["pages"]}
    if save:
        out["processing"]["output_path"] = str(save_result(out, output_dir))
    return out


def process_text(text: str, name: str = "pasted_text", config: PipelineConfig | None = None, *,
                 output_dir: str | Path | None = None, save: bool = False) -> dict:
    """Process pasted text. Clauses also carry ``raw_char_start/raw_char_end``: their position in ``text``."""
    cfg = config or PipelineConfig()
    if not text or not text.strip():
        raise ValueError("The text is empty.")
    raw = text.replace("\r\n", "\n").replace("\r", "\n")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    pages = pages_from_text(raw)
    result = _process_pages(pages, cfg, document_id=sha[:16], raw_text=raw)
    document = {"file_name": name, "file_path": None, "sha256": sha, "document_id": sha[:16], "input_type": "text",
                "total_pages": len(pages), "extracted_pages": len(pages), "total_characters": len(raw),
                "extraction_methods": {"text": len(pages)}, "metadata": {}}
    out = _wrap(result, document, cfg, [])
    if save:
        out["processing"]["output_path"] = str(save_result(out, output_dir))
    return out


def process_document(source: str | Path, config: PipelineConfig | None = None, **kwargs) -> dict:
    """Back-compatible entry point: a ``.pdf`` path is extracted, a ``.txt``/``.md`` path or raw text is segmented."""
    if isinstance(source, Path) or (isinstance(source, str) and len(source) < 400 and Path(source).suffix and Path(source).exists()):
        path = Path(source)
        if path.suffix.lower() == ".pdf":
            return process_pdf(path, config, **kwargs)
        return process_text(path.read_text(encoding="utf-8", errors="replace"), path.name, config, **kwargs)
    return process_text(str(source), config=config, **kwargs)


def save_result(result: dict, output_dir: str | Path | None = None) -> Path:
    folder = Path(output_dir) if output_dir else OUTPUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    doc = result["document"]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(doc["file_name"]).stem)
    path = folder / f"processed_{stem}_{doc['document_id'][:8]}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    return path


def clauses_to_records(result: dict, doc_slug: str | None = None) -> list[dict]:
    """Flat records matching the prime-dataset columns, ready for the classification / simplification models."""
    doc = result["document"]
    slug = doc_slug or Path(doc["file_name"]).stem.lower()
    rows = []
    for c in result["clauses"]:
        rows.append({
            "prime_id": f"{slug}-C{c['clause_order']:04d}", "doc_slug": slug, "document_id": doc["document_id"],
            "document_name": doc["file_name"], "clause_id": c["clause_id"], "clause_order": c["clause_order"],
            "page_number": c["page_number"], "chunk_number": c["page_number"], "section_heading": c["section_heading"],
            "clause_text": c["text"], "char_start": c["char_start"], "char_end": c["char_end"],
            "needs_review": c["needs_review"], "review_reasons": "; ".join(c["review_reasons"])})
    return rows


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Process a Terms of Service PDF or text file into clauses.")
    p.add_argument("path", help="PDF (or .txt) file to process")
    p.add_argument("--text", action="store_true", help="treat the file as plain text")
    p.add_argument("--out-dir", default=None, help=f"output folder (default {OUTPUT_DIR})")
    p.add_argument("--ocr", choices=("off", "auto", "force"), default="auto")
    p.add_argument("--max-clause-chars", type=int, default=None)
    p.add_argument("--jsonl", action="store_true", help="also write clauses as JSON Lines")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")
    cfg = PipelineConfig(ocr=a.ocr)
    if a.max_clause_chars:
        cfg.max_clause_chars = a.max_clause_chars
    path = Path(a.path)
    if a.text or path.suffix.lower() != ".pdf":
        result = process_text(path.read_text(encoding="utf-8", errors="replace"), path.name, cfg, output_dir=a.out_dir, save=True)
    else:
        result = process_pdf(path, cfg, output_dir=a.out_dir, save=True)
    pr = result["processing"]
    print(f"Clauses: {pr['total_clauses']}  (needing review: {pr['clauses_needing_review']})  "
          f"other segments: {pr['other_segments']}")
    for w in result["document"].get("warnings", []):
        print("warning:", w)
    print("Saved:", pr["output_path"])
    if a.jsonl:
        jl = Path(pr["output_path"]).with_suffix(".clauses.jsonl")
        with jl.open("w", encoding="utf-8") as fh:
            for row in clauses_to_records(result):
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("Saved:", jl)
    return result


if __name__ == "__main__":
    main()
