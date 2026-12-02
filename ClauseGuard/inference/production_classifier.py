"""Production inference (V7).

clause_category : V7 MiniLM(heading + clause) -> LinearSVC
risk_level      : V7 MiniLM + TF-IDF + legal cues -> LogisticRegression
red_flag        : V7 MiniLM + TF-IDF + legal cues -> LogisticRegression,
                  reconciled with risk_level by risk_engine.reconcile

The previous V5 + V6 DistilBERT classifier is kept in production_classifier_v5.py.
Output keys are unchanged so the document analyzer and frontend keep working.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

from inference.v7_features import build_matrix, normalize_text, with_heading, split_heading
from risk_engine import describe_cues, reconcile
from risk_engine.overrides import apply_overrides, rule_reason

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENCODER_DIR = PROJECT_ROOT / "models" / "v5_sentence_bert" / "encoder"
V7_DIR = PROJECT_ROOT / "models" / "v7_hybrid"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "inference_results"

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:  # torch is optional for V7
    DEVICE = "cpu"


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


class ProductionClassifier:

    def __init__(self):
        print(f"Initializing V7 Production Classifier on {DEVICE}")
        if not ENCODER_DIR.exists():
            raise FileNotFoundError(f"Sentence-BERT encoder not found: {ENCODER_DIR}")
        metadata_path = V7_DIR / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"V7 models not found in {V7_DIR}. Run: python -m training.train_v7 --dataset <prime xlsx>"
            )
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.medium_threshold = float(self.metadata["red_flag_medium_threshold"])
        self.encoder = SentenceTransformer(str(ENCODER_DIR), device=DEVICE)
        self.bundles = {t: joblib.load(V7_DIR / f"{t}.joblib") for t in ("clause_category", "risk_level", "red_flag")}
        print("V7 models loaded.")

    # ------------------------------------------------------------------
    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts, batch_size=16, convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False).astype(np.float32)

    def _scores(self, target: str, X) -> tuple[list, list[dict], str]:
        model = self.bundles[target]["model"]
        classes = [str(c) for c in model.classes_]
        if hasattr(model, "predict_proba"):
            values, kind = model.predict_proba(X), "probability"
        else:
            values, kind = np.atleast_2d(model.decision_function(X)), "decision_margin"
            if values.shape[1] == 1:
                values = np.hstack([-values, values])
        preds = [classes[i] for i in values.argmax(axis=1)]
        return preds, [{c: float(v) for c, v in zip(classes, row)} for row in values], kind

    def _predict(self, clauses: list[str], headings: list[str | None]) -> list[dict]:
        bodies = [split_heading(c, h)[1] for c, h in zip(clauses, headings)]
        headed = [with_heading(c, h) for c, h in zip(clauses, headings)]
        emb_body, emb_headed = self._encode(bodies), self._encode(headed)

        results = {}
        for target in ("clause_category", "risk_level", "red_flag"):
            bundle = self.bundles[target]
            config = bundle["config"]
            texts, emb = (headed, emb_headed) if config["use_heading"] else (bodies, emb_body)
            X, _ = build_matrix(emb, texts, config, vectorizers=bundle["vectorizers"])
            results[target] = self._scores(target, X)

        output = []
        for i in range(len(clauses)):
            cat_pred, cat_scores, cat_kind = (r[i] if isinstance(r, list) else r for r in results["clause_category"])
            risk_pred, risk_scores, risk_kind = (r[i] if isinstance(r, list) else r for r in results["risk_level"])
            _, rf_scores, _ = (r[i] if isinstance(r, list) else r for r in results["red_flag"])
            rf_prob = rf_scores.get("True", 0.0)
            decision = reconcile(risk_pred, rf_prob, self.medium_threshold)
            model_risk = risk_pred
            risk_pred, final_flag, fired = apply_overrides(clauses[i], risk_pred, decision["is_red_flag"])
            if fired:
                decision = {"is_red_flag": final_flag, "rule": f"override:{fired[0]}"}
            output.append({
                "clause_category": {"prediction": cat_pred, "score_type": cat_kind, "scores": cat_scores},
                "risk_level": {"prediction": risk_pred, "model_prediction": model_risk, "score_type": risk_kind,
                               "scores": risk_scores,
                               "override": ({"rule": fired[0], "reason": rule_reason(fired[0])} if fired else None)},
                "red_flag": {
                    "prediction": "true" if decision["is_red_flag"] else "false",
                    "is_red_flag": decision["is_red_flag"],
                    "red_flag_probability": rf_prob,
                    "threshold": self.medium_threshold,
                    "reconciliation_rule": decision["rule"],
                    "score_type": "probability",
                    "scores": rf_scores,
                },
                "signals": describe_cues(headed[i]),
            })
        return output

    # ------------------------------------------------------------------
    def predict_clause(self, clause: str, heading: str | None = None) -> dict:
        text = normalize_text(clause)
        if not text:
            raise ValueError("Input clause cannot be empty.")
        return {"input_clause": text, "device": DEVICE, "predictions": self._predict([text], [heading])[0]}

    def predict_clauses(self, clauses: list[str], output_path: str | Path | None = None,
                        headings: list[str | None] | None = None) -> dict:
        if not isinstance(clauses, list) or not clauses:
            raise ValueError("Provide a non-empty list of clauses.")
        normalized = [normalize_text(c) for c in clauses]
        for index, clause in enumerate(normalized):
            if not clause:
                raise ValueError(f"Clause {index + 1} is empty.")
        headings = headings or [None] * len(normalized)

        print(f"\nClassifying {len(normalized)} clauses with V7...")
        predictions = [
            {"clause_number": i, "input_clause": text, "predictions": pred}
            for i, (text, pred) in enumerate(zip(normalized, self._predict(normalized, headings)), start=1)
        ]

        output = {
            "project": "Legal Terms & ToS Summarizer",
            "inference_type": "production",
            "total_clauses": len(predictions),
            "device": DEVICE,
            "generated_at": datetime.now().astimezone().isoformat(),
            "models": {
                "clause_category": "V7 MiniLM + LinearSVC",
                "risk_level": "V7 MiniLM + TF-IDF + legal cues (LogReg)",
                "red_flag": "V7 MiniLM + TF-IDF + legal cues (LogReg), reconciled with risk",
            },
            "predictions": predictions,
        }

        if output_path is None:
            output_path = OUTPUT_DIR / f"production_predictions_{datetime.now():%Y%m%d_%H%M%S}.json"
        output_path = Path(output_path)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
        save_json(output, output_path)
        print(f"Results saved to: {output_path.resolve()}")
        return output


_SHARED = None


def get_classifier() -> ProductionClassifier:
    """Load the models once per process (the backend used to reload them on every upload)."""
    global _SHARED
    if _SHARED is None:
        _SHARED = ProductionClassifier()
    return _SHARED


if __name__ == "__main__":
    clf = get_classifier()
    samples = [
        ("We may terminate your account at any time without prior notice and without providing a reason.", "Termination"),
        ("We collect personal information including your name, email address, location and device information.", "Privacy"),
        ("You agree to resolve all disputes through binding arbitration and waive your right to participate in a class action lawsuit.", "Dispute resolution"),
        ("Small Claims Court. As an alternative to arbitration, you may bring an individual action in small claims court.", None),
    ]
    out = clf.predict_clauses([s for s, _ in samples], headings=[h for _, h in samples])
    for item in out["predictions"]:
        p = item["predictions"]
        print(f"\n{item['input_clause'][:70]}...\n  {p['clause_category']['prediction']} | {p['risk_level']['prediction']} | "
              f"red flag={p['red_flag']['is_red_flag']} ({p['red_flag']['reconciliation_rule']}) | {p['signals']}")
