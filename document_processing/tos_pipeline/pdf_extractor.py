"""PDF text extraction with layout information.

Returns, for every page, a list of *lines* with geometry (position, font size, bold) in addition to
plain text. The layout step uses the geometry to find headings, paragraphs and running headers, which is
far more reliable than guessing from text alone.

Engines
-------
* pdfplumber  : primary, gives geometry.
* pypdf       : fallback / cross-check (no geometry). Chosen per page only if it is clearly better.
* Tesseract   : optional OCR for pages without a text layer (needs ``pytesseract`` + the tesseract binary).
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

try:
    from .config import PipelineConfig
    from .text_cleaner import normalize_line
except ImportError:  # pragma: no cover - executed as a plain script
    from config import PipelineConfig
    from text_cleaner import normalize_line

log = logging.getLogger(__name__)

_SYMBOL_FONT = re.compile(r"symbol|wingding|dingbat|webdings|marlett|bullet", re.I)
_BOLD_FONT = re.compile(r"bold|black|heavy|semibold|demibold|extrabold", re.I)


# ---------------------------------------------------------------------------------------------
# quality scoring
# ---------------------------------------------------------------------------------------------
def text_quality(text: str) -> float:
    """0..1 sanity score of extracted text. Length and newline count are NOT rewarded (the first version
    did that and preferred fragmented or duplicated extractions)."""
    stripped = "".join(text.split())
    if not stripped:
        return 0.0
    n = len(stripped)
    alpha = sum(ch.isalpha() for ch in stripped) / n
    bad = (text.count("\ufffd") + text.count("\x00") + len(re.findall(r"[\ue000-\uf8ff]", text))) / n
    tokens = text.split()
    singles = sum(1 for t in tokens if len(t) == 1 and t not in "aAI&0123456789-\u2022") / max(len(tokens), 1)
    glued = sum(1 for t in tokens if len(t) > 28 and "http" not in t.lower()) / max(len(tokens), 1)
    score = alpha * (1 - min(1.0, bad * 10)) * (1 - min(1.0, singles * 1.5)) * (1 - min(1.0, glued * 4))
    return round(max(0.0, min(1.0, score)), 4)


# ---------------------------------------------------------------------------------------------
# pdfplumber -> lines
# ---------------------------------------------------------------------------------------------
def _plumber_lines(page, cfg: PipelineConfig) -> list[dict]:
    try:
        words = page.extract_words(
            x_tolerance=cfg.x_tolerance, y_tolerance=cfg.y_tolerance, keep_blank_chars=False,
            use_text_flow=False, extra_attrs=["fontname", "size"])
    except Exception as exc:  # pragma: no cover
        log.warning("pdfplumber word extraction failed on page %s: %s", getattr(page, "page_number", "?"), exc)
        return []
    if not words:
        return []

    # Real space glyphs: some fonts (e.g. TikTok's bold) report almost no gap between words,
    # so the geometric gap alone would glue "In short:" into "Inshort:".
    spaces = [c for c in getattr(page, "chars", []) if c.get("text", "").isspace()]

    def _space_between(a: dict, b: dict) -> bool:
        mid = (a["top"] + a["bottom"]) / 2
        lo, hi = (a["x0"] + a["x1"]) / 2, b["x0"] + 1.0      # glyph boxes of bold fonts overlap, so use centres
        return any(lo < (c["x0"] + c["x1"]) / 2 <= hi and c["top"] - 1.0 <= mid <= c["bottom"] + 1.0
                   for c in spaces)

    words.sort(key=lambda w: (w["top"], w["x0"]))
    clusters: list[list[dict]] = []
    top = bottom = None
    for w in words:
        cy = (w["top"] + w["bottom"]) / 2
        if clusters and top - 1.0 <= cy <= bottom + 1.0:
            clusters[-1].append(w)
            top, bottom = min(top, w["top"]), max(bottom, w["bottom"])
        else:
            clusters.append([w])
            top, bottom = w["top"], w["bottom"]

    lines = []
    for idx, cluster in enumerate(clusters):
        cluster.sort(key=lambda w: w["x0"])
        parts, weights, bold_w, fonts = [], [], 0, {}
        prev = None
        for w in cluster:
            txt = w["text"]
            font = w.get("fontname") or ""
            if _SYMBOL_FONT.search(font) and len(txt) <= 2:
                txt = "\u2022"                      # symbol-font glyphs are list bullets
            size = float(w.get("size") or 0)
            if prev is not None and ((w["x0"] - prev["x1"]) > 0.12 * max(size, 1.0) or _space_between(prev, w)):
                parts.append(" ")
            parts.append(txt)
            n = len(txt)
            weights.append((size, n))
            fonts[font] = fonts.get(font, 0) + n
            if _BOLD_FONT.search(font):
                bold_w += n
            prev = w
        text = normalize_line("".join(parts))
        if not text:
            continue
        total = sum(n for _, n in weights) or 1
        lines.append({
            "text": text, "idx": len(lines),
            "x0": min(w["x0"] for w in cluster), "x1": max(w["x1"] for w in cluster),
            "top": min(w["top"] for w in cluster), "bottom": max(w["bottom"] for w in cluster),
            "size": round(sum(s * n for s, n in weights) / total, 2),
            "bold": bold_w / total >= 0.6,
            "font": max(fonts, key=fonts.get) if fonts else None,
        })
    for i, ln in enumerate(lines):
        ln["idx"] = i
    return lines


def _plumber_links(page) -> list[dict]:
    links = []
    for annotation in page.hyperlinks or []:
        url = annotation.get("uri")
        if not url:
            continue
        bbox = [annotation.get(k) for k in ("x0", "top", "x1", "bottom")]
        label = ""
        if all(v is not None for v in bbox):
            try:
                x0, top, x1, bottom = bbox
                crop = page.crop((max(0, x0), max(0, top), min(page.width, x1), min(page.height, bottom)))
                label = normalize_line(crop.extract_text() or "")
            except Exception:
                label = ""
        links.append({"text": label, "url": url,
                      "bbox": [round(v, 2) for v in bbox] if all(v is not None for v in bbox) else None})
    return links


# ---------------------------------------------------------------------------------------------
# pypdf fallback and OCR
# ---------------------------------------------------------------------------------------------
def _text_to_lines(text: str) -> list[dict]:
    lines = []
    for raw in (text or "").splitlines():
        t = normalize_line(raw)
        if t:
            lines.append({"text": t, "idx": len(lines), "x0": None, "x1": None, "top": None,
                          "bottom": None, "size": None, "bold": False, "font": None})
    return lines


_WINDOWS_TESSERACT = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def _ocr_available() -> bool:
    try:
        import pytesseract
    except ImportError:
        return False
    if shutil.which("tesseract"):
        return True
    for path in _WINDOWS_TESSERACT:          # default Windows installer location, often not on PATH
        if Path(path).exists():
            pytesseract.pytesseract.tesseract_cmd = path
            return True
    return False


def _ocr_lines(page, cfg: PipelineConfig) -> list[dict]:
    import pytesseract

    image = page.to_image(resolution=cfg.ocr_dpi).original
    data = pytesseract.image_to_data(image, lang=cfg.ocr_lang, output_type=pytesseract.Output.DICT)
    scale = 72.0 / cfg.ocr_dpi
    groups: dict[tuple, list[int]] = {}
    for i, word in enumerate(data["text"]):
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1
        if word.strip() and conf >= 0:
            groups.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(i)
    lines = []
    for idxs in groups.values():
        idxs.sort(key=lambda i: data["left"][i])
        text = normalize_line(" ".join(data["text"][i] for i in idxs))
        if not text:
            continue
        x0 = min(data["left"][i] for i in idxs) * scale
        x1 = max(data["left"][i] + data["width"][i] for i in idxs) * scale
        top = min(data["top"][i] for i in idxs) * scale
        bottom = max(data["top"][i] + data["height"][i] for i in idxs) * scale
        lines.append({"text": text, "x0": x0, "x1": x1, "top": top, "bottom": bottom,
                      "size": round((bottom - top) / 1.15, 2), "bold": False, "font": "ocr",
                      "ocr_confidence": sum(float(data["conf"][i]) for i in idxs) / len(idxs)})
    lines.sort(key=lambda l: (round(l["top"]), l["x0"]))
    for i, ln in enumerate(lines):
        ln["idx"] = i
    return lines


# ---------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pdf(pdf_path: str | Path, config: PipelineConfig | None = None) -> dict:
    """Extract a PDF page by page, with line geometry, hyperlinks and per-page quality.

    Raises FileNotFoundError, ValueError (not a PDF / password protected) or RuntimeError.
    """
    cfg = config or PipelineConfig()
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    warnings: list[str] = []
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read PDF using pypdf: {exc}") from exc
    if reader.is_encrypted:
        # pypdf reports a wrong/missing password through the return value, not an exception.
        if int(reader.decrypt("")) == 0:
            raise ValueError("The PDF is password-protected. Please provide an unlocked PDF.")
    meta = reader.metadata or {}
    metadata = {"title": _s(meta.get("/Title")), "author": _s(meta.get("/Author")),
                "creator": _s(meta.get("/Creator")), "producer": _s(meta.get("/Producer"))}

    ocr_ok = cfg.ocr != "off" and _ocr_available()
    if cfg.ocr != "off" and not ocr_ok:
        warnings.append("OCR requested but pytesseract/tesseract is not installed; scanned pages stay empty.")

    plumber = None
    try:
        plumber = pdfplumber.open(str(pdf_path))
    except Exception as exc:
        warnings.append(f"pdfplumber could not open the file ({exc}); using pypdf only.")

    pages: list[dict] = []
    try:
        for index, pypdf_page in enumerate(reader.pages):
            number = index + 1
            try:
                py_text = pypdf_page.extract_text() or ""
            except Exception as exc:
                py_text = ""
                warnings.append(f"pypdf failed on page {number}: {exc}")
            pl_page = plumber.pages[index] if plumber and index < len(plumber.pages) else None
            pl_lines = _plumber_lines(pl_page, cfg) if pl_page is not None else []
            pl_text = "\n".join(l["text"] for l in pl_lines)
            q_pl, q_py = text_quality(pl_text), text_quality(py_text)

            method, lines, quality = "none", [], 0.0
            if pl_lines and q_pl >= q_py - cfg.pdfplumber_preference:
                method, lines, quality = "pdfplumber", pl_lines, q_pl
            elif py_text.strip():
                method, lines, quality = "pypdf", _text_to_lines(py_text), q_py
            elif pl_lines:
                method, lines, quality = "pdfplumber", pl_lines, q_pl

            chars = sum(len(l["text"]) for l in lines)
            if ocr_ok and pl_page is not None and (
                cfg.ocr == "force" or chars < cfg.min_chars_for_text_page):
                try:
                    ocr_lines = _ocr_lines(pl_page, cfg)
                    if ocr_lines:
                        lines, method = ocr_lines, "ocr"
                        quality = text_quality("\n".join(l["text"] for l in ocr_lines))
                        warnings.append(f"Page {number}: text recovered with OCR; verify wording.")
                except Exception as exc:  # pragma: no cover
                    warnings.append(f"OCR failed on page {number}: {exc}")
            elif chars < cfg.min_chars_for_text_page and pl_page is not None and bool(pl_page.images):
                warnings.append(f"Page {number} looks scanned (images, no text layer); enable OCR.")

            pages.append({
                "page_number": number,
                "text": "\n".join(l["text"] for l in lines),
                "lines": lines,
                "links": _plumber_links(pl_page) if pl_page is not None else [],
                "extraction_method": method,
                "quality": quality,
                "width": float(pl_page.width) if pl_page is not None else float(pypdf_page.mediabox.width),
                "height": float(pl_page.height) if pl_page is not None else float(pypdf_page.mediabox.height),
            })
    finally:
        if plumber is not None:
            plumber.close()

    total_chars = sum(len(p["text"]) for p in pages)
    sha = _sha256(pdf_path)
    return {
        "file_name": pdf_path.name,
        "file_path": str(pdf_path.resolve()),
        "sha256": sha,
        "document_id": sha[:16],
        "total_pages": len(pages),
        "extracted_pages": sum(bool(p["text"].strip()) for p in pages),
        "total_characters": total_chars,
        "extraction_methods": {m: sum(p["extraction_method"] == m for p in pages)
                               for m in ("pdfplumber", "pypdf", "ocr", "none")},
        "metadata": metadata,
        "pages": pages,
        "warnings": warnings,
    }


def _s(value) -> str | None:
    return None if value is None else str(value)
