
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default document shown under "Previously analyzed" (survives backend restarts).
# OpenAI Terms of Use analysed with the final pipeline (V7 + rules + clause summaries), 2026-11-30.
DEFAULT_PROCESSED_PATH = (
    PROJECT_ROOT
    / "reports"
    / "demo_default"
    / "processed_Terms_of_Use___OpenAI_465b358d.json"
)

DEFAULT_ANALYSIS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "demo_default"
    / "document_analysis_465b358d93a1735b.json"
)


class DocumentDataError(Exception):
    """Raised when document and analysis data cannot be safely combined."""


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as exc:
        raise DocumentDataError(
            f"Invalid JSON in {path.name}: {exc}"
        ) from exc


def validate_document_identity(
    processed: dict,
    analysis: dict
) -> None:
    source_document = processed.get("document", {})
    analyzed_document = analysis.get("document", {})

    source_id = source_document.get("document_id")
    analysis_id = analyzed_document.get("document_id")

    if not source_id or source_id != analysis_id:
        raise DocumentDataError(
            "Document ID mismatch between processed document "
            "and analysis report."
        )

    source_hash = source_document.get("sha256")
    analysis_hash = analyzed_document.get("sha256")

    if source_hash and analysis_hash and source_hash != analysis_hash:
        raise DocumentDataError(
            "SHA256 mismatch: the analysis report may belong "
            "to a different source document."
        )


def build_analysis_lookup(analysis: dict) -> dict:
    predictions = analysis.get("predictions", [])

    lookup = {}

    for prediction in predictions:
        clause_id = prediction.get("clause_id")

        if not clause_id:
            raise DocumentDataError(
                "An analysis prediction is missing clause_id."
            )

        if clause_id in lookup:
            raise DocumentDataError(
                f"Duplicate analysis prediction: {clause_id}"
            )

        lookup[clause_id] = prediction

    return lookup


def validate_source_segments(
    document_text: str,
    clauses: list
) -> None:
    seen_ids = set()
    ranges = []

    for clause in clauses:
        clause_id = clause.get("clause_id")

        if not clause_id:
            raise DocumentDataError(
                "A source segment is missing clause_id."
            )

        if clause_id in seen_ids:
            raise DocumentDataError(
                f"Duplicate source clause ID: {clause_id}"
            )

        seen_ids.add(clause_id)

        start = clause.get("char_start")
        end = clause.get("char_end")
        original_text = clause.get("text", "")

        if not isinstance(start, int) or not isinstance(end, int):
            raise DocumentDataError(
                f"Invalid offsets for {clause_id}"
            )

        if start < 0 or end < start or end > len(document_text):
            raise DocumentDataError(
                f"Out-of-bounds offsets for {clause_id}: "
                f"{start}-{end}"
            )

        extracted_text = document_text[start:end]

        if extracted_text != original_text:
            raise DocumentDataError(
                f"Text-offset mismatch for {clause_id}"
            )

        ranges.append((start, end, clause_id))

    # Check for overlapping source segments.
    ranges.sort(key=lambda item: (item[0], item[1]))

    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            raise DocumentDataError(
                "Overlapping source segments detected: "
                f"{previous[2]} and {current[2]}"
            )


def load_document_bundle(
    processed_path: Path = DEFAULT_PROCESSED_PATH,
    analysis_path: Path = DEFAULT_ANALYSIS_PATH
) -> dict[str, Any]:

    processed = read_json(Path(processed_path))
    analysis = read_json(Path(analysis_path))

    validate_document_identity(processed, analysis)

    document_text = processed.get("document_text")

    if not isinstance(document_text, str):
        raise DocumentDataError(
            "Processed document is missing document_text."
        )

    source_clauses = processed.get("clauses", [])
    analysis_lookup = build_analysis_lookup(analysis)

    validate_source_segments(document_text, source_clauses)

    source_ids = {
        clause["clause_id"] for clause in source_clauses
    }

    analysis_ids = set(analysis_lookup)

    unmatched_analysis_ids = analysis_ids - source_ids

    if unmatched_analysis_ids:
        raise DocumentDataError(
            "Analysis contains clause IDs absent from the source: "
            f"{sorted(unmatched_analysis_ids)}"
        )

    combined_clauses = []

    for source_clause in source_clauses:
        clause_id = source_clause["clause_id"]
        prediction = analysis_lookup.get(clause_id)

        combined = {
            **source_clause,
            "analysis": None,
        }

        if prediction:
            combined["analysis"] = {
                "predictions": prediction.get("predictions", {}),
                "llm_analysis": prediction.get("llm_analysis"),
                "status": (
                    prediction.get("llm_analysis", {}).get("status")
                    if prediction.get("llm_analysis")
                    else "unavailable"
                ),
            }

        combined_clauses.append(combined)

    combined_clauses.sort(
        key=lambda clause: (
            clause.get("char_start", 0),
            clause.get("clause_order", 0)
        )
    )

    return {
        "document": processed.get("document", {}),
        "document_text": document_text,
        "pages": processed.get("pages", []),
        "clauses": combined_clauses,
        "risk_summary": analysis.get("risk_summary", {}),
        "processing_summary": analysis.get("processing_summary", {}),
        "models": analysis.get("models", {}),
        "device": analysis.get("device"),
        "limitations": analysis.get("limitations", []),
        "integration_summary": {
            "source_segments": len(source_clauses),
            "analyzed_clauses": len(analysis_ids),
            "unanalysed_segments": len(source_ids - analysis_ids),
            "matched_clauses": len(source_ids & analysis_ids),
        },
    }


if __name__ == "__main__":
    bundle = load_document_bundle()

    print("DOCUMENT DATA ADAPTER: SUCCESS")
    print("-" * 45)
    print("Document:", bundle["document"].get("file_name"))
    print("Pages:", bundle["document"].get("total_pages"))
    print("Text characters:", len(bundle["document_text"]))
    print("Segments:", len(bundle["clauses"]))
    print("Risk summary:", bundle["risk_summary"])
    print("Integration:", bundle["integration_summary"])

    analyzed = [
        clause for clause in bundle["clauses"]
        if clause["analysis"] is not None
    ]

    print("\nFirst analyzed clause:")
    print(json.dumps(analyzed[0], indent=2, ensure_ascii=False))
