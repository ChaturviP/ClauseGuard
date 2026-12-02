
import json
from pathlib import Path
from datetime import datetime

from .pdf_extractor import extract_pdf
from .clause_segmenter import segment_clauses


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "document_processing"
)


def process_document(pdf_path: str | Path) -> dict:
    """
    Complete PDF processing pipeline.

    PDF -> Extraction -> Segmentation -> Quality checks -> JSON
    """

    print("\n====================================")
    print("LEGAL DOCUMENT PROCESSING PIPELINE")
    print("====================================")

    # 1. Extract PDF.
    print("\n[1/3] Extracting PDF text...")

    extracted = extract_pdf(pdf_path)

    print(f"Document: {extracted['file_name']}")
    print(f"Total pages: {extracted['total_pages']}")
    print(f"Pages with extracted text: {extracted['extracted_pages']}")
    print(f"Extracted characters: {extracted['total_characters']}")
    print(f"Extraction methods: {extracted['extraction_methods']}")

    if extracted["total_characters"] == 0:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be a scanned document requiring OCR."
        )

    # 2. Preserve page structure for segmentation.
    print("\n[2/3] Preparing page-level text...")

    pages = extracted["pages"]

    # 3. Segment clauses.
    print("\n[3/3] Segmenting clauses...")

    clauses = segment_clauses(pages)

    if not clauses:
        raise ValueError(
            "No clauses could be identified. "
            "Inspect the extracted PDF text."
        )

    review_count = sum(
        clause.get("needs_review", False)
        for clause in clauses
    )

    result = {
        "project": "Legal Terms & ToS Summarizer",
        "document": {
            "file_name": extracted["file_name"],
            "file_path": extracted["file_path"],
            "total_pages": extracted["total_pages"],
            "extracted_pages": extracted["extracted_pages"],
            "total_characters": extracted["total_characters"],
            "extraction_methods": extracted["extraction_methods"],
            "metadata": extracted["metadata"],
        },
        "processing": {
            "processed_at": datetime.now().astimezone().isoformat(),
            "total_clauses": len(clauses),
            "clauses_needing_review": review_count,
            "status": "success",
        },
        "clauses": clauses,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        OUTPUT_DIR /
        f"processed_document_{timestamp}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n====================================")
    print("DOCUMENT PROCESSING COMPLETED")
    print("====================================")

    print(f"Total clauses identified: {len(clauses)}")
    print(f"Clauses needing review: {review_count}")
    print(f"Output saved to: {output_path.resolve()}")

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Process a Terms of Service PDF."
    )

    parser.add_argument(
        "pdf_path",
        help="Path to the PDF document.",
    )

    args = parser.parse_args()

    process_document(args.pdf_path)
