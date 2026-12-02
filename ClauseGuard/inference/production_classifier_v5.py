
from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime
from typing import Any

import numpy as np
import torch
import joblib

from sentence_transformers import SentenceTransformer
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================
RED_FLAG_THRESHOLD = 0.58
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

V5_DIR = MODEL_DIR / "v5_sentence_bert"
V5_ENCODER_DIR = V5_DIR / "encoder"
V5_ARTIFACTS_DIR = V5_DIR / "artifacts"

V6_REDFLAG_DIR = MODEL_DIR / "v6_distilbert" / "red_flag"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "inference_results"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 256


# ============================================================
# UTILITIES
# ============================================================

def normalize_text(text: str) -> str:
    return " ".join(str(text).split())


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# PRODUCTION INFERENCE ENGINE
# ============================================================

class ProductionClassifier:

    def __init__(self):

        print(
            f"Initializing Production Classifier on {DEVICE}"
        )

        self._load_v5_models()
        self._load_v6_redflag()

        print("\nProduction models loaded successfully.")

    # --------------------------------------------------------
    # LOAD V5 SENTENCE-BERT MODELS
    # --------------------------------------------------------

    def _load_v5_models(self):

        if not V5_ENCODER_DIR.exists():
            raise FileNotFoundError(
                f"Sentence-BERT encoder not found: {V5_ENCODER_DIR}"
            )

        print("\nLoading Sentence-BERT encoder...")

        self.encoder = SentenceTransformer(
            str(V5_ENCODER_DIR),
            device=str(DEVICE)
        )

        self.v5_models = {}
        self.v5_metadata = {}

        for target in ["clause_category", "risk_level"]:

            target_dir = V5_ARTIFACTS_DIR / target

            model_path = target_dir / "model.joblib"
            metadata_path = target_dir / "metadata.json"

            if not model_path.exists():
                raise FileNotFoundError(
                    f"V5 model not found: {model_path}"
                )

            model = joblib.load(model_path)
            metadata = read_json(metadata_path)

            # Ensure the model and metadata describe
            # the same set of output labels.
            metadata_classes = set(metadata["classes"])
            model_classes = set(model.classes_)

            if metadata_classes != model_classes:
                raise ValueError(
                    f"Label mismatch for {target}.\n"
                    f"Metadata: {metadata_classes}\n"
                    f"Model: {model_classes}"
                )

            self.v5_models[target] = model
            self.v5_metadata[target] = metadata

            print(f"Loaded V5 model: {target}")

    # --------------------------------------------------------
    # LOAD V6 DISTILBERT RED-FLAG MODEL
    # --------------------------------------------------------

    def _load_v6_redflag(self):

        if not V6_REDFLAG_DIR.exists():
            raise FileNotFoundError(
                f"V6 red-flag model not found: {V6_REDFLAG_DIR}"
            )

        print("\nLoading DistilBERT red-flag model...")

        self.redflag_tokenizer = (
            AutoTokenizer.from_pretrained(
                str(V6_REDFLAG_DIR),
                local_files_only=True
            )
        )

        self.redflag_model = (
            AutoModelForSequenceClassification.from_pretrained(
                str(V6_REDFLAG_DIR),
                local_files_only=True
            )
        )

        self.redflag_model.to(DEVICE)
        self.redflag_model.eval()

        self.redflag_id2label = {
            int(key): value
            for key, value
            in self.redflag_model.config.id2label.items()
        }

        print("Loaded V6 model: red_flag")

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

        # Binary SVM returns one decision value.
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
    # V6 RED-FLAG PREDICTION
    # --------------------------------------------------------

    @torch.inference_mode()
    def _predict_redflag(self, text: str) -> dict:

        inputs = self.redflag_tokenizer(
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

        outputs = self.redflag_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        true_id = next(
        index
        for index, label in self.redflag_id2label.items()
        if label.strip().lower() == "true"
        )

        red_flag_probability = float(probabilities[true_id].item())

        is_red_flag = red_flag_probability >= RED_FLAG_THRESHOLD

        prediction = "true" if is_red_flag else "false"

        scores = {
            self.redflag_id2label[index]: float(
                probabilities[index].item()
            )
            for index in range(len(probabilities))
        }

        normalized_prediction = prediction.strip().lower()

        if normalized_prediction not in {"true", "false"}:
            raise ValueError(
                f"Unexpected red-flag label: {prediction}"
            )

        return {
                "prediction": prediction,
                "is_red_flag": is_red_flag,
                "red_flag_probability": red_flag_probability,
                "threshold": RED_FLAG_THRESHOLD,
                "score_type": "softmax_probability",
                "scores": scores
        }

    # --------------------------------------------------------
    # SINGLE CLAUSE PREDICTION
    # --------------------------------------------------------

    def predict_clause(self, clause: str) -> dict:

        text = normalize_text(clause)

        if not text:
            raise ValueError(
                "Input clause cannot be empty."
            )

        embedding = self.encoder.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        ).astype(np.float32)

        category = self._predict_v5(
            "clause_category",
            embedding
        )

        risk = self._predict_v5(
            "risk_level",
            embedding
        )

        red_flag = self._predict_redflag(text)

        return {
            "input_clause": text,
            "device": str(DEVICE),
            "predictions": {
                "clause_category": category,
                "risk_level": risk,
                "red_flag": red_flag
            }
        }

    # --------------------------------------------------------
    # BATCH PREDICTION
    # --------------------------------------------------------

    def predict_clauses(
        self,
        clauses: list[str],
        output_path: str | Path | None = None
    ) -> dict:

        if not isinstance(clauses, list) or not clauses:
            raise ValueError(
                "Provide a non-empty list of clauses."
            )

        normalized = [
            normalize_text(clause)
            for clause in clauses
        ]

        for index, clause in enumerate(normalized):

            if not clause:
                raise ValueError(
                    f"Clause {index + 1} is empty."
                )

        print(
            f"\nGenerating embeddings for {len(normalized)} clauses..."
        )

        embeddings = self.encoder.encode(
            normalized,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        ).astype(np.float32)

        predictions = []

        for index, (text, embedding) in enumerate(
            zip(normalized, embeddings),
            start=1
        ):

            print(
                f"Predicting clause {index}/{len(normalized)}..."
            )

            embedding = embedding.reshape(1, -1)

            result = {
                "clause_number": index,
                "input_clause": text,
                "predictions": {
                    "clause_category": self._predict_v5(
                        "clause_category",
                        embedding
                    ),
                    "risk_level": self._predict_v5(
                        "risk_level",
                        embedding
                    ),
                    "red_flag": self._predict_redflag(text)
                }
            }

            predictions.append(result)

        output = {
            "project": "Legal Terms & ToS Summarizer",
            "inference_type": "production",
            "total_clauses": len(predictions),
            "device": str(DEVICE),
            "generated_at": datetime.now().astimezone().isoformat(),
            "models": {
                "clause_category": "V5 Sentence-BERT",
                "risk_level": "V5 Sentence-BERT",
                "red_flag": "V6 DistilBERT"
            },
            "predictions": predictions
        }

        if output_path is None:

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            output_path = (
                OUTPUT_DIR /
                f"production_predictions_{timestamp}.json"
            )

        else:

            output_path = Path(output_path)

            if not output_path.is_absolute():
                output_path = PROJECT_ROOT / output_path

        save_json(output, output_path)

        print("\nProduction inference completed.")
        print(f"Clauses processed: {len(predictions)}")
        print(f"Device: {DEVICE}")
        print(f"Results saved to: {output_path.resolve()}")

        return output


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    classifier = ProductionClassifier()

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

    results = classifier.predict_clauses(sample_clauses)

    print("\n========== SAMPLE PREDICTIONS ==========")

    for item in results["predictions"]:

        predictions = item["predictions"]

        print(f"\nClause {item['clause_number']}")
        print(
            "Category:",
            predictions["clause_category"]["prediction"]
        )
        print(
            "Risk:",
            predictions["risk_level"]["prediction"]
        )
        print(
            "Red flag:",
            predictions["red_flag"]["is_red_flag"]
        )
