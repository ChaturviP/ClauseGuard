"""Train the V7 classifiers.

1. Evaluation run: train on the original V3 train split, report on the untouched
   98-clause test split (same IDs as reports/hybrid_validation) and on 5-fold CV
   over all 490 clauses, next to the V5 baseline.
2. Production run: retrain on all 490 clauses and save to models/v7_hybrid.

Usage:
    python -m training.train_v7 --dataset path/to/tos_prime_dataset_v3_final.xlsx
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from inference.v7_features import TARGET_CONFIG, build_matrix, normalize_text, with_heading
from risk_engine.overrides import apply_overrides
from risk_engine.reconcile import reconcile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENCODER_DIR = PROJECT_ROOT / "models" / "v5_sentence_bert" / "encoder"
SPLIT_FILE = PROJECT_ROOT / "reports" / "hybrid_validation" / "validation_metadata.json"
MODEL_OUT = PROJECT_ROOT / "models" / "v7_hybrid"
REPORT_OUT = PROJECT_ROOT / "reports" / "v7_validation"
TARGETS = ["clause_category", "risk_level", "red_flag"]
SEED = 42


def make_model(target: str, baseline: bool = False):
    if baseline:  # V5: plain MiniLM embedding + LinearSVC
        return LinearSVC(C=10.0 if target == "clause_category" else 1.0)
    if target == "clause_category":
        return LinearSVC(C=1.0, class_weight="balanced")
    if target == "risk_level":
        return LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced")
    return LogisticRegression(C=1.0, max_iter=4000)


BASELINE_CONFIG = {"use_heading": False, "tfidf": False, "cues": False}


class Data:
    def __init__(self, dataset: Path, encoder: SentenceTransformer):
        df = pd.read_excel(dataset, sheet_name="Prime_Clauses")
        df = df[df["original_clause"].notna()].reset_index(drop=True)
        df["text"] = df["original_clause"].map(normalize_text)
        df["text_h"] = [with_heading(t, h) for t, h in zip(df["text"], df["section_heading"].fillna(""))]
        df["red_flag"] = df["red_flag"].astype(str)
        self.df = df
        enc = lambda texts: encoder.encode(list(texts), batch_size=16, normalize_embeddings=True,
                                           convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        print("Encoding clauses...")
        self.emb = {"text": enc(df["text"]), "text_h": enc(df["text_h"])}

    def columns(self, config):
        col = "text_h" if config["use_heading"] else "text"
        return col, self.emb[col]


def fit_predict(data: Data, target: str, train_idx, test_idx, baseline=False):
    config = BASELINE_CONFIG if baseline else TARGET_CONFIG[target]
    col, emb = data.columns(config)
    texts = data.df[col].tolist()
    y = data.df[target].astype(str).values
    Xa, vec = build_matrix(emb[train_idx], [texts[i] for i in train_idx], config, fit=True)
    Xb, _ = build_matrix(emb[test_idx], [texts[i] for i in test_idx], config, vectorizers=vec)
    model = make_model(target, baseline).fit(Xa, y[train_idx])
    proba = model.predict_proba(Xb) if hasattr(model, "predict_proba") else None
    return model, vec, model.predict(Xb), proba


def stratify_labels(y):
    counts = pd.Series(y).value_counts()
    return np.array([v if counts[v] >= 5 else "__rare__" for v in y])


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }


def choose_medium_threshold(data: Data, train_idx) -> float:
    """Pick the red-flag threshold for Medium-risk clauses by inner CV on training rows only."""
    df = data.df
    probs = np.zeros(len(train_idx))
    risks = np.empty(len(train_idx), dtype=object)
    y = df["risk_level"].values[train_idx]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(train_idx, y):
        _, _, risks[b], _ = fit_predict(data, "risk_level", train_idx[a], train_idx[b])
        m, _, _, p = fit_predict(data, "red_flag", train_idx[a], train_idx[b])
        probs[b] = p[:, list(m.classes_).index("True")]
    truth = df["red_flag"].values[train_idx]
    best = max(
        np.arange(0.2, 0.81, 0.05),
        key=lambda t: f1_score(truth, [str(reconcile(r, p, t)["is_red_flag"]) for r, p in zip(risks, probs)], average="macro"),
    )
    return round(float(best), 2)


def run_evaluation(data: Data, split: dict) -> tuple[pd.DataFrame, float]:
    df = data.df
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # A. Original held-out test split (per target, same IDs as the V3/V5/V6 reports).
    for target in TARGETS:
        is_test = df["prime_id"].isin(split[target]["test_prime_ids"]).values
        tr, te = np.where(~is_test)[0], np.where(is_test)[0]
        y = df[target].astype(str).values
        for name, baseline in [("V5_SENTENCE_BERT", True), ("V7_HYBRID", False)]:
            _, _, pred, _ = fit_predict(data, target, tr, te, baseline)
            rows.append({"evaluation": "held_out_test_98", "target": target, "model": name, **metrics(y[te], pred)})
            if not baseline:
                out = REPORT_OUT / target
                out.mkdir(exist_ok=True)
                pd.DataFrame(classification_report(y[te], pred, output_dict=True, zero_division=0)).T.to_csv(out / "classification_report.csv")
                labels = sorted(set(y))
                pd.DataFrame(confusion_matrix(y[te], pred, labels=labels), index=labels, columns=labels).to_csv(out / "confusion_matrix.csv")

    # B. 5-fold CV over all 490 clauses (less noisy than 98 test clauses).
    for target in TARGETS:
        y = df[target].astype(str).values
        for name, baseline in [("V5_SENTENCE_BERT", True), ("V7_HYBRID", False)]:
            pred = np.empty(len(y), dtype=object)
            for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, stratify_labels(y)):
                _, _, pred[b], _ = fit_predict(data, target, a, b, baseline)
            rows.append({"evaluation": "cv5_all_490", "target": target, "model": name, **metrics(y, pred)})

    # C. Joint system with reconciliation (5-fold CV): consistency and red-flag quality.
    y_risk, y_rf = df["risk_level"].values, df["red_flag"].values
    pred_risk = np.empty(len(df), dtype=object)
    rf_prob = np.zeros(len(df))
    thresholds = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(y_risk, y_risk):
        _, _, pred_risk[b], _ = fit_predict(data, "risk_level", a, b)
        m, _, _, p = fit_predict(data, "red_flag", a, b)
        rf_prob[b] = p[:, list(m.classes_).index("True")]
        thresholds.append(choose_medium_threshold(data, a))
    fold_threshold = float(np.median(thresholds))
    raw_rf = np.where(rf_prob >= 0.5, "True", "False")
    rec_rf = np.array([str(reconcile(r, p, fold_threshold)["is_red_flag"]) for r, p in zip(pred_risk, rf_prob)])
    inconsistent = lambda rf: float(np.mean(((pred_risk == "Low") & (rf == "True")) | ((pred_risk == "High") & (rf == "False"))))
    for name, rf in [("V7_independent", raw_rf), ("V7_reconciled", rec_rf)]:
        rows.append({"evaluation": "cv5_joint_system", "target": "red_flag", "model": name, **metrics(y_rf, rf),
                     "risk_redflag_contradictions": inconsistent(rf)})
    rows.append({"evaluation": "cv5_joint_system", "target": "risk_level", "model": "V7_HYBRID", **metrics(y_risk, pred_risk),
                 "high_risk_recall": recall_score(y_risk, pred_risk, labels=["High"], average="macro")})

    # D. Same system plus the narrow legal override rules (risk_engine/overrides.py).
    ruled = [apply_overrides(t, r, f == "True") for t, r, f in zip(df["text_h"], pred_risk, rec_rf)]
    r_risk = np.array([r for r, _, _ in ruled], dtype=object)
    r_rf = np.array([str(f) for _, f, _ in ruled])
    rows.append({"evaluation": "cv5_joint_system_with_rules", "target": "risk_level", "model": "V7_HYBRID+rules",
                 **metrics(y_risk, r_risk),
                 "high_risk_recall": recall_score(y_risk, r_risk, labels=["High"], average="macro"),
                 "clauses_changed_by_rules": int(sum((a != b) for a, b in zip(r_risk, pred_risk)))})
    rows.append({"evaluation": "cv5_joint_system_with_rules", "target": "red_flag", "model": "V7_reconciled+rules",
                 **metrics(y_rf, r_rf), "risk_redflag_contradictions": float(np.mean(
                     ((r_risk == "Low") & (r_rf == "True")) | ((r_risk == "High") & (r_rf == "False"))))})

    table = pd.DataFrame(rows)
    table.to_csv(REPORT_OUT / "model_comparison_v7.csv", index=False)
    return table, fold_threshold


def train_production(data: Data, medium_threshold: float):
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    all_idx = np.arange(len(data.df))
    for target in TARGETS:
        model, vec, _, _ = fit_predict(data, target, all_idx, all_idx[:1])
        joblib.dump({"model": model, "vectorizers": vec, "config": TARGET_CONFIG[target]}, MODEL_OUT / f"{target}.joblib")
    meta = {
        "version": "V7",
        "created_at": datetime.now().astimezone().isoformat(),
        "encoder": "models/v5_sentence_bert/encoder (all-MiniLM-L6-v2)",
        "training_rows": int(len(data.df)),
        "trained_on": "all 490 prime clauses (evaluation numbers come from the held-out split and 5-fold CV)",
        "targets": TARGET_CONFIG,
        "red_flag_medium_threshold": medium_threshold,
        "threshold_selection": "inner 5-fold CV on training rows only, macro-F1",
        "reconciliation": "High -> red flag, Low -> not red flag, Medium -> red-flag model >= threshold",
    }
    (MODEL_OUT / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved production models to {MODEL_OUT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    encoder = SentenceTransformer(str(ENCODER_DIR), device="cpu")
    data = Data(Path(args.dataset), encoder)
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["targets"]

    table, _ = run_evaluation(data, split)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))

    threshold = choose_medium_threshold(data, np.arange(len(data.df)))
    print(f"Medium-risk red-flag threshold: {threshold}")
    train_production(data, threshold)


if __name__ == "__main__":
    main()
