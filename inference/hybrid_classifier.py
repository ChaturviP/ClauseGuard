
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

V3_DIR = MODEL_DIR / "v3_tfidf"
V5_DIR = MODEL_DIR / "v5_sentence_bert"
V6_DIR = MODEL_DIR / "v6_distilbert"

V5_ENCODER_DIR = V5_DIR / "encoder"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "inference_results"

TARGETS = [
    "clause_category",
    "risk_level",
    "red_flag",
]

MAX_LENGTH = 256

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# TEXT AND FILE UTILITIES
# ============================================================

def normalize_text(text: str) -> str:
    """Apply the same whitespace normalization used in training."""
    return re.sub(r"\s+", " ", str(text)).strip()


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Required metadata file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict, output_path: Path) -> None:
    """Save inference results as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# HYBRID CLASSIFIER
# ============================================================

class HybridClassifier:

    def __init__(self):

        print(
            f"Initializing Hybrid Classifier on {DEVICE}..."
        )

        self.v3_models = {}
        self.v3_metadata = {}

        self.v5_models = {}
        self.v5_metadata = {}

        self.v6_models = {}
        self.v6_tokenizers = {}

        self.label_maps = {}

        self._load_v3()
        self._load_v5()
        self._load_v6()

        print("\nAll nine classifiers loaded successfully.")

    # --------------------------------------------------------
    # V3: TF-IDF MODELS
    # --------------------------------------------------------

    def _load_v3(self):

        print("\nLoading V3 TF-IDF models...")

        for target in TARGETS:

            model_path = (
                V3_DIR / f"{target}_model.joblib"
            )

            metadata_path = (
                V3_DIR / f"{target}_metadata.json"
            )

            if not model_path.exists():
                raise FileNotFoundError(
                    f"V3 model not found: {model_path}"
                )

            metadata = read_json(metadata_path)
            model = joblib.load(model_path)

            self.v3_models[target] = model
            self.v3_metadata[target] = metadata

            self.label_maps[target] = metadata["classes"]

            print(f"  Loaded V3: {target}")

    # --------------------------------------------------------
    # V5: SENTENCE-BERT MODELS
    # --------------------------------------------------------

    def _load_v5(self):

        print("\nLoading V5 Sentence-BERT encoder...")

        if not V5_ENCODER_DIR.exists():
            raise FileNotFoundError(
                f"V5 encoder not found: {V5_ENCODER_DIR}"
            )

        self.v5_encoder = SentenceTransformer(
            str(V5_ENCODER_DIR),
            device=str(DEVICE)
        )

        for target in TARGETS:

            target_dir = V5_DIR / "artifacts" / target

            model_path = target_dir / "model.joblib"
            metadata_path = target_dir / "metadata.json"

            if not model_path.exists():
                raise FileNotFoundError(
                    f"V5 model not found: {model_path}"
                )

            self.v5_models[target] = joblib.load(model_path)

            self.v5_metadata[target] = read_json(
                metadata_path
            )

            print(f"  Loaded V5: {target}")

    # --------------------------------------------------------
    # V6: DISTILBERT MODELS
    # --------------------------------------------------------

    def _load_v6(self):

        print("\nLoading V6 DistilBERT models...")

        for target in TARGETS:

            model_dir = V6_DIR / target

            if not model_dir.exists():
                raise FileNotFoundError(
                    f"V6 model directory not found: {model_dir}"
                )

            tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir),
                local_files_only=True
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir),
                local_files_only=True
            )

            model.to(DEVICE)
            model.eval()

            self.v6_tokenizers[target] = tokenizer
            self.v6_models[target] = model

            id2label = {
                int(key): value
                for key, value in model.config.id2label.items()
            }

            v6_classes = [
                id2label[index]
                for index in sorted(id2label)
            ]

            if v6_classes != self.label_maps[target]:
                raise ValueError(
                    f"Label mismatch for {target}.\n"
                    f"V3 labels: {self.label_maps[target]}\n"
                    f"V6 labels: {v6_classes}"
                )

            print(f"  Loaded V6: {target}")

    # --------------------------------------------------------
    # V3 PREDICTION
    # --------------------------------------------------------

    def _predict_v3(
        self,
        target: str,
        text: str
    ) -> dict:

        model = self.v3_models[target]

        prediction = str(
            model.predict([text])[0]
        )

        result = {
            "prediction": prediction,
            "score_type": None,
            "scores": None
        }

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba([text])[0]

            result["score_type"] = "probability"

            result["scores"] = {
                str(label): float(score)
                for label, score in zip(
                    model.classes_,
                    probabilities
                )
            }

        elif hasattr(model, "decision_function"):

            decision = np.asarray(
                model.decision_function([text])
            )[0]

            if np.ndim(decision) == 0:

                scores = {
                    str(model.classes_[0]): float(-decision),
                    str(model.classes_[1]): float(decision)
                }

            else:

                scores = {
                    str(label): float(score)
                    for label, score in zip(
                        model.classes_,
                        decision
                    )
                }

            result["score_type"] = "decision_margin"
            result["scores"] = scores

        return result

    # --------------------------------------------------------
    # V5 PREDICTION
    # --------------------------------------------------------

    def _predict_v5(
        self,
        target: str,
        embedding: np.ndarray
    ) -> dict:

        model = self.v5_models[target]

        prediction = str(
            model.predict(embedding)[0]
        )

        decision = np.asarray(
            model.decision_function(embedding)
        )[0]

        if np.ndim(decision) == 0:

            scores = {
                str(model.classes_[0]): float(-decision),
                str(model.classes_[1]): float(decision)
            }

        else:

            scores = {
                str(label): float(score)
                for label, score in zip(
                    model.classes_,
                    decision
                )
            }

        return {
            "prediction": prediction,
            "score_type": "decision_margin",
            "scores": scores
        }

    # --------------------------------------------------------
    # V6 PREDICTION
    # --------------------------------------------------------

    @torch.inference_mode()
    def _predict_v6(
        self,
        target: str,
        text: str
    ) -> dict:

        tokenizer = self.v6_tokenizers[target]
        model = self.v6_models[target]

        inputs = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        predicted_id = int(
            torch.argmax(probabilities).item()
        )

        id2label = {
            int(key): value
            for key, value in model.config.id2label.items()
        }

        prediction = id2label[predicted_id]

        scores = {
            id2label[index]: float(
                probabilities[index].item()
            )
            for index in range(len(probabilities))
        }

        return {
            "prediction": prediction,
            "score_type": "softmax_probability",
            "scores": scores
        }

    # --------------------------------------------------------
    # MAJORITY VOTING
    # --------------------------------------------------------

    def _calculate_majority(
        self,
        predictions: dict
    ) -> dict:

        votes = [
            result["prediction"]
            for result in predictions.values()
        ]

        vote_counts = Counter(votes)

        majority_label, majority_count = (
            vote_counts.most_common(1)[0]
        )

        return {
            "model_predictions": predictions,

            "majority_prediction": (
                majority_label
                if majority_count >= 2
                else None
            ),

            "agreement_count": majority_count,

            "agreement_ratio": majority_count / 3,

            "unanimous": majority_count == 3
        }

    # --------------------------------------------------------
    # SINGLE CLAUSE INFERENCE
    # --------------------------------------------------------

    def _predict_with_embedding(
        self,
        text: str,
        embedding: np.ndarray
    ) -> dict:

        results = {}

        for target in TARGETS:

            v3_result = self._predict_v3(
                target,
                text
            )

            v5_result = self._predict_v5(
                target,
                embedding
            )

            v6_result = self._predict_v6(
                target,
                text
            )

            predictions = {
                "V3_TFIDF": v3_result,
                "V5_SENTENCE_BERT": v5_result,
                "V6_DISTILBERT": v6_result
            }

            results[target] = self._calculate_majority(
                predictions
            )

        return {
            "input_clause": text,
            "device": str(DEVICE),
            "results": results
        }

    # --------------------------------------------------------
    # PUBLIC SINGLE CLAUSE METHOD
    # --------------------------------------------------------

    def predict_clause(self, clause: str) -> dict:

        text = normalize_text(clause)

        if not text:
            raise ValueError(
                "Input clause cannot be empty."
            )

        embedding = self.v5_encoder.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype(np.float32)

        return self._predict_with_embedding(
            text,
            embedding
        )

    # --------------------------------------------------------
    # PUBLIC BATCH INFERENCE METHOD
    # --------------------------------------------------------

    def predict_clauses(
        self,
        clauses: list[str],
        output_path: str | Path | None = None
    ) -> dict:
        """
        Classify multiple clauses and optionally export JSON.

        Args:
            clauses:
                List of clause strings.

            output_path:
                Optional JSON output path.
                If omitted, a timestamped file is created
                inside reports/inference_results/.

        Returns:
            Dictionary containing all predictions.
        """

        if not isinstance(clauses, list) or not clauses:
            raise ValueError(
                "Please provide a non-empty list of clauses."
            )

        normalized_clauses = [
            normalize_text(clause)
            for clause in clauses
        ]

        for index, clause in enumerate(normalized_clauses):

            if not clause:
                raise ValueError(
                    f"Clause at position {index + 1} is empty."
                )

        total = len(normalized_clauses)

        print(
            f"\nStarting batch inference for {total} clauses..."
        )

        # Generate all Sentence-BERT embeddings together.
        print("\nGenerating Sentence-BERT embeddings...")

        embeddings = self.v5_encoder.encode(
            normalized_clauses,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        ).astype(np.float32)

        predictions = []

        for index, (text, embedding) in enumerate(
            zip(normalized_clauses, embeddings),
            start=1
        ):

            print(
                f"\nClassifying clause {index}/{total}..."
            )

            embedding_row = embedding.reshape(1, -1)

            result = self._predict_with_embedding(
                text,
                embedding_row
            )

            result["clause_number"] = index

            predictions.append(result)

        # Build complete batch output.
        batch_output = {
            "project": "Legal Terms & ToS Summarizer",
            "inference_type": "batch",
            "total_clauses": total,
            "device": str(DEVICE),
            "generated_at": datetime.now().astimezone().isoformat(),
            "voting_method": "simple_majority_vote",
            "predictions": predictions
        }

        # Generate a timestamped JSON file if no path is supplied.
        if output_path is None:

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            output_path = (
                OUTPUT_DIR /
                f"batch_predictions_{timestamp}.json"
            )

        else:

            output_path = Path(output_path)

            if not output_path.is_absolute():
                output_path = PROJECT_ROOT / output_path

        save_json(
            batch_output,
            output_path
        )

        print("\n========== BATCH SUMMARY ==========")

        print(f"Total clauses: {total}")
        print(f"Device: {DEVICE}")

        for result in predictions:

            clause_number = result["clause_number"]
            clause_text = result["input_clause"]

            category = result["results"]["clause_category"]
            risk = result["results"]["risk_level"]
            red_flag = result["results"]["red_flag"]

            print(f"\nClause {clause_number}: {clause_text}")

            print(
                "  Category:",
                category["majority_prediction"],
                f"({category['agreement_count']}/3 agreement)"
            )

            print(
                "  Risk:",
                risk["majority_prediction"],
                f"({risk['agreement_count']}/3 agreement)"
            )

            print(
                "  Red flag:",
                red_flag["majority_prediction"],
                f"({red_flag['agreement_count']}/3 agreement)"
            )

        print("\n===================================")
        print(f"JSON results saved to:\n{output_path.resolve()}")

        return batch_output


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    classifier = HybridClassifier()

    # Sample clauses for batch testing.
    sample_clauses = [

        (
            "We may terminate your account at any time "
            "without prior notice and without providing a reason."
        ),

        (
            "We collect personal information including your "
            "name, email address, location and device information."
        ),

        (
            "You agree to resolve all disputes through binding "
            "arbitration and waive your right to participate "
            "in a class action lawsuit."
        )

    ]

    output = classifier.predict_clauses(
        sample_clauses
    )

    print("\nBatch inference completed successfully.")
