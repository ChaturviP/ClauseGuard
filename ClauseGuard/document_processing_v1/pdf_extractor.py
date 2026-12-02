
from pathlib import Path

import pdfplumber
from pypdf import PdfReader


def _extract_with_pypdf(pdf_path: Path) -> tuple[list[dict], dict]:
    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError(
                "The PDF is password-protected. "
                "Please provide an unlocked PDF."
            ) from exc

    metadata = reader.metadata or {}
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        pages.append({
            "page_number": page_number,
            "text": page.extract_text() or "",
            "links": [],
            "extraction_method": "pypdf",
        })

    document_metadata = {
        "title": metadata.get("/Title"),
        "author": metadata.get("/Author"),
        "creator": metadata.get("/Creator"),
    }

    return pages, document_metadata


def _extract_with_pdfplumber(pdf_path: Path) -> list[dict]:
    pages = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text(
                x_tolerance=2,
                y_tolerance=3,
                layout=False,
            ) or ""

            links = []

            for annotation in page.hyperlinks or []:
                url = annotation.get("uri")

                if not url:
                    continue

                label = ""

                try:
                    bbox = (
                        annotation.get("x0"),
                        annotation.get("top"),
                        annotation.get("x1"),
                        annotation.get("bottom"),
                    )

                    if all(value is not None for value in bbox):
                        label = (
                            page.crop(bbox)
                            .extract_text() or ""
                        ).strip()
                except Exception:
                    pass

                links.append({
                    "text": label,
                    "url": url,
                })

            pages.append({
                "page_number": page_number,
                "text": text,
                "links": links,
                "extraction_method": "pdfplumber",
            })

    return pages


def _quality_score(text: str) -> int:
    if not text:
        return 0

    score = len(text)

    # Prefer text with meaningful line boundaries.
    score += text.count("\n") * 15

    # Penalize common extraction artefacts.
    score -= text.count("\x00") * 100
    score -= text.count("\ufffd") * 20

    return score


def extract_pdf(pdf_path: str | Path) -> dict:
    """
    Extract a PDF page by page.

    Both pypdf and pdfplumber are evaluated. The better
    extraction is selected for each page independently.

    Hyperlink annotations are retained separately. Missing
    hyperlink labels are not guessed or inserted into text.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    try:
        pypdf_pages, metadata = _extract_with_pypdf(pdf_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read PDF using pypdf: {exc}"
        ) from exc

    try:
        plumber_pages = _extract_with_pdfplumber(pdf_path)
    except Exception as exc:
        print(
            f"pdfplumber extraction warning: {exc}"
        )
        plumber_pages = []

    pages = []

    for index, primary in enumerate(pypdf_pages):
        alternate = (
            plumber_pages[index]
            if index < len(plumber_pages)
            else None
        )

        selected = primary

        if alternate:
            if (
                _quality_score(alternate["text"])
                > _quality_score(primary["text"])
            ):
                selected = alternate

            # Keep hyperlink annotations even when pypdf text wins.
            if not selected.get("links"):
                selected["links"] = alternate.get("links", [])

        pages.append(selected)

    total_characters = sum(
        len(page["text"]) for page in pages
    )

    extracted_pages = sum(
        bool(page["text"].strip()) for page in pages
    )

    extraction_methods = {
        method: sum(
            page["extraction_method"] == method
            for page in pages
        )
        for method in ("pypdf", "pdfplumber")
    }

    return {
        "file_name": pdf_path.name,
        "file_path": str(pdf_path.resolve()),
        "total_pages": len(pages),
        "extracted_pages": extracted_pages,
        "total_characters": total_characters,
        "extraction_methods": extraction_methods,
        "metadata": metadata,
        "pages": pages,
    }
