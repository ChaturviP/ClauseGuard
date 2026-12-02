
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from inference.production_classifier import get_classifier
from llm import ClauseSimplifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "reports"
    / "document_processing"
    / "processed_Terms_of_Use___OpenAI_465b358d.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "inference_results"


def load_document(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Processed document not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if "clauses" not in data:
        raise ValueError("Input JSON does not contain a 'clauses' field.")

    return data


BLOCKING_REVIEW_REASONS = {
    "empty_text",
    "low_text_quality",
    "url_only_clause",
    "page_counter_leaked_into_clause",
}


def classification_text(clause: dict) -> str:
    """Split-mode bullets are classified with their lead-in sentence for context."""
    text = clause["text"]
    lead_in = (clause.get("lead_in") or "").strip()
    if lead_in and lead_in not in text:
        return f"{lead_in} {text}"
    return text


def select_clauses(document: dict) -> tuple[list[dict], list[dict]]:
    eligible = []
    skipped = []

    for clause in document["clauses"]:
        text = str(clause.get("text", "")).strip()
        review_reasons = set(clause.get("review_reasons") or [])

        # Only reasons that make the text unusable exclude a clause. Softer flags
        # (OCR, ends/starts mid-sentence, unbalanced quotes, hard split) are kept
        # as warnings on the clause but the clause is still analysed.
        manual_review_required = bool(review_reasons & BLOCKING_REVIEW_REASONS)

        if clause.get("segment_type") != "clause":
            reason = "not_a_clause"
        elif not clause.get("include_in_analysis", False):
            reason = "excluded_from_analysis"
        elif manual_review_required:
            reason = "needs_manual_review"
        elif len(text) < 25:
            reason = "text_too_short"
        else:
            eligible.append(clause)
            continue

        skipped.append({
            "clause_id": clause.get("clause_id"),
            "reason": reason
        })

    return eligible, skipped


def build_risk_summary(predictions: list[dict]) -> dict:
    categories = Counter()
    risk_levels = Counter()
    red_flags = 0

    for item in predictions:
        result = item["predictions"]

        categories[result["clause_category"]["prediction"]] += 1
        risk_levels[result["risk_level"]["prediction"]] += 1

        if result["red_flag"]["is_red_flag"]:
            red_flags += 1

    return {
        "category_distribution": dict(categories),
        "risk_level_distribution": dict(risk_levels),
        "red_flag_count": red_flags,
        "non_red_flag_count": len(predictions) - red_flags,
        "high_risk_count": risk_levels.get("High", 0),
        "medium_risk_count": risk_levels.get("Medium", 0),
        "low_risk_count": risk_levels.get("Low", 0)
    }


def run_llm_analysis(
    predictions: list[dict],
    enable_simplification: bool = True,
    progress=None,
) -> dict:

    successful = 0
    failed = 0

    if enable_simplification:
        simplifier = ClauseSimplifier()

        print("\nRunning clause-level LLM simplification...")

        for index, item in enumerate(predictions, start=1):
            clause_id = item.get("clause_id")

            print(
                f"Simplifying clause {index}/{len(predictions)} "
                f"({clause_id})..."
            )
            if progress:
                progress("explaining", index - 1, len(predictions),
                         f"Explaining clause {index} of {len(predictions)} in plain language")

            try:
                item["llm_analysis"] = simplifier.simplify(
                    item["clause_text"]
                )
                item["llm_analysis"]["status"] = "success"
                successful += 1

            except Exception as exc:
                item["llm_analysis"] = {
                    "status": "failed",
                    "error": str(exc)
                }
                failed += 1

    return {
        "enabled": enable_simplification,
        "clause_simplification": {
            "enabled": enable_simplification,
            "successful": successful,
            "failed": failed
        }
    }


def analyze_document(
    input_path: Path,
    output_path: Path | None = None,
    enable_llm: bool = True,
    progress=None,
) -> dict:

    print("\n========================================")
    print("LEGAL TOS DOCUMENT ANALYZER")
    print("========================================")

    document = load_document(input_path)
    eligible, skipped = select_clauses(document)

    if not eligible:
        raise ValueError(
            "No eligible clauses found. Check document-processing output."
        )

    print(f"\nDocument: {document.get('document', {}).get('file_name')}")
    print(f"Total extracted clauses: {len(document['clauses'])}")
    print(f"Eligible clauses: {len(eligible)}")
    print(f"Skipped clauses: {len(skipped)}")

    # V7 classifier, loaded once per process and reused across uploads.
    classifier = get_classifier()

    clause_texts = [classification_text(clause) for clause in eligible]
    clause_headings = [clause.get("section_heading") for clause in eligible]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    raw_output_path = (
        OUTPUT_DIR / f"raw_classifier_predictions_{timestamp}.json"
    )

    print("\nRunning production classification...")
    if progress:
        progress("classifying", 0, 0, "Classifying clauses by category and risk")

    raw_results = classifier.predict_clauses(
        clause_texts,
        output_path=raw_output_path,
        headings=clause_headings
    )

    enriched_predictions = []

    for clause, prediction in zip(
        eligible,
        raw_results["predictions"]
    ):
        enriched_predictions.append({
            "clause_id": clause.get("clause_id"),
            "clause_order": clause.get("clause_order"),
            "page_number": clause.get("page_number"),
            "end_page": clause.get("end_page"),
            "section_heading": clause.get("section_heading"),
            "section_path": clause.get("section_path"),
            "clause_text": clause.get("text"),
            "extraction_quality": clause.get("extraction_quality"),
            "links": clause.get("links", []),
            "predictions": prediction["predictions"]
        })

    risk_summary = build_risk_summary(enriched_predictions)

    # Clause-level LLM simplification only.
    if enable_llm:
        llm_results = run_llm_analysis(enriched_predictions, progress=progress)
    else:
        llm_results = {
            "enabled": False,
            "clause_simplification": {
                "enabled": False,
                "successful": 0,
                "failed": 0
            }
        }

    result = {
        "project": "Legal Terms & ToS Summarizer",
        "analysis_type": "document_level_production_inference",
        "generated_at": datetime.now().astimezone().isoformat(),

        "document": document.get("document", {}),

        "processing_summary": {
            "total_extracted_clauses": len(document["clauses"]),
            "clauses_analyzed": len(enriched_predictions),
            "clauses_skipped": len(skipped),
            "skipped_clause_details": skipped
        },

        "models": {
            **raw_results.get("models", {}),
            "llm": "Ollama Qwen 2.5 7B" if enable_llm else None
        },

        "device": raw_results.get("device"),

        "risk_summary": risk_summary,

        "llm_analysis": llm_results,

        "predictions": enriched_predictions,

        "limitations": [
            "Category scores are SVM decision margins, not probabilities.",
            "Risk and red-flag probabilities come from logistic regression and are only approximately calibrated.",
            "Red flags are reconciled with risk level (High = red flag, Low = not a red flag).",
            "Predictions are model outputs and require human review.",
            "LLM explanations may contain inaccuracies and require review.",
            "Structural validation does not guarantee legal accuracy.",
            "Clauses with unusable text (low quality, URL only) were excluded; other review flags are warnings."
        ]
    }

    if output_path is None:
        output_path = (
            OUTPUT_DIR / f"document_analysis_{timestamp}.json"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    print("\n========================================")
    print("DOCUMENT ANALYSIS COMPLETED")
    print("========================================")

    print(f"Clauses analyzed: {len(enriched_predictions)}")
    print(f"Clauses skipped: {len(skipped)}")
    print(f"High-risk clauses: {risk_summary['high_risk_count']}")
    print(f"Medium-risk clauses: {risk_summary['medium_risk_count']}")
    print(f"Low-risk clauses: {risk_summary['low_risk_count']}")
    print(f"Red flags: {risk_summary['red_flag_count']}")

    if enable_llm:
        print(
            "LLM simplifications successful: "
            f"{llm_results['clause_simplification']['successful']}"
        )
        print(
            "LLM simplifications failed: "
            f"{llm_results['clause_simplification']['failed']}"
        )

    print(f"\nFinal report: {output_path.resolve()}")
    print(f"Raw classifier report: {raw_output_path.resolve()}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run integrated production analysis on a processed ToS document."
    )

    parser.add_argument(
        "input",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Path to processed document JSON."
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON path."
    )

    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Run classifier only without LLM processing."
    )

    args = parser.parse_args()

    analyze_document(
        input_path=Path(args.input),
        output_path=Path(args.output) if args.output else None,
        enable_llm=not args.skip_llm
    )


if __name__ == "__main__":
    main()
