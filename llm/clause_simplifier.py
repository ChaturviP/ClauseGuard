from llm.ollama_client import OllamaClient
from llm.prompts import SYSTEM_PROMPT, build_clause_prompt
from llm.output_validator import validate_output
import re


def _fallback_summary(explanation: str) -> str:
    """First sentence of the explanation, used only if the model omits the summary."""
    first = re.split(r"(?<=[.!?])\s+", (explanation or "").strip(), maxsplit=1)[0]
    return first[:300]


class ClauseSimplifier:

    def __init__(self, client=None):
        self.client = client or OllamaClient()

    def simplify(self, clause: str) -> dict:

        if not isinstance(clause, str) or not clause.strip():
            raise ValueError("Clause cannot be empty.")

        original_clause = clause.strip()

        result = self.client.generate_json(
            SYSTEM_PROMPT,
            build_clause_prompt(original_clause)
        )

        validation = validate_output(result)

        if not validation["valid"]:
            raise ValueError(
                f"Invalid LLM output: {validation['errors']}"
            )

        summary = result.get("clause_summary")
        if not isinstance(summary, str) or not summary.strip():
            result["clause_summary"] = _fallback_summary(result.get("plain_language_explanation", ""))
            result["clause_summary_source"] = "fallback_first_sentence"
        else:
            result["clause_summary"] = summary.strip()
            result["clause_summary_source"] = "llm"

        return {
            "original_clause": original_clause,
            **result,
            "validation": validation
        }