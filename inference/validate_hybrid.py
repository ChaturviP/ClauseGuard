
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Make the inference directory importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "inference"))

from hybrid_classifier import (
    HybridClassifier,
    normalize_text,
    DEVICE,
)


# ============================================================
# CONFIGURATION
# ============================================================

V3_ROOT = (
    PROJECT_ROOT.parent
    / "tos-ml-training-v3"
    / "tos-ml-training-v3"
)

DATASET_PATH = (
    V3_ROOT / "data" / "raw"
    / "tos_prime_dataset_v3_final.xlsx"
)

MANIFEST_DIR = (
    V3_ROOT / "reports" / "baseline_v3"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "hybrid_validation"
)

TARGETS = [
    "clause_category",
    "risk_level",
    "red_flag",
]

MODEL_NAMES = [
    "V3_TFIDF",
    "V5_SENTENCE_BERT",
    "V6_DISTILBERT",
    "HYBRID_MAJORITY",
]

NO_MAJORITY = "__NO_MAJORITY__"


# ============================================================
# DATA LOADING AND SPLIT VERIFICATION
# ============================================================

def load_test_data(target: str) -> pd.DataFrame:

    manifest_path = (
        MANIFEST_DIR
        / target
        / f"{target}_split_manifest.csv"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}"
        )

    manifest = pd.read_csv(
        manifest_path,
        dtype={"prime_id": str}
    )

    required_manifest = {"prime_id", "split"}

    if not required_manifest.issubset(manifest.columns):
        raise ValueError(
            f"Invalid manifest for {target}. "
            "Required columns: prime_id, split"
        )

    if manifest["prime_id"].duplicated().any():
        raise ValueError(
            f"Duplicate prime_id values in {target} manifest."
        )

    df = pd.read_excel(DATASET_PATH, sheet_name="Prime_Clauses")

    required_columns = {
        "prime_id",
        "original_clause",
        target,
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Dataset missing required columns for {target}: "
            f"{required_columns - set(df.columns)}"
        )

    work = df.loc[
        df[target].notna()
        & df["original_clause"].notna()
    ].copy()

    work["prime_id"] = work["prime_id"].astype(str)

    work["text"] = work["original_clause"].map(
        normalize_text
    )

    work["label"] = work[target].astype(str)

    work = work.loc[
        work["text"].str.len() > 0
    ].copy()

    if work["prime_id"].duplicated().any():
        raise ValueError(
            f"Duplicate prime_id values in dataset for {target}."
        )

    manifest["prime_id"] = (
        manifest["prime_id"].astype(str)
    )

    merged = work.merge(
        manifest[["prime_id", "split"]],
        on="prime_id",
        how="left",
        validate="one_to_one",
    )

    if merged["split"].isna().any():
        raise ValueError(
            f"Some eligible dataset rows are missing "
            f"from the {target} manifest."
        )

    if set(merged["split"].unique()) != {"train", "test"}:
        raise ValueError(
            f"Unexpected split values for {target}."
        )

    test = (
        merged.loc[merged["split"] == "test"]
        .copy()
        .reset_index(drop=True)
    )

    if test.empty:
        raise ValueError(
            f"No test rows found for {target}."
        )

    print(
        f"{target}: {len(test)} original test clauses verified."
    )

    return test


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    labels,
    model_name,
    target,
):

    return {
        "target": target,
        "model": model_name,
        "test_samples": int(len(y_true)),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),
    }


# ============================================================
# SAVE REPORTS
# ============================================================

def save_model_reports(
    target,
    model_name,
    y_true,
    y_pred,
    labels,
    output_dir,
):

    model_dir = output_dir / target / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    report_labels = list(labels)

    # Include unresolved majority votes as a separate
    # prediction class, so they count as incorrect.
    if NO_MAJORITY in y_pred:
        report_labels.append(NO_MAJORITY)

    report = classification_report(
        y_true,
        y_pred,
        labels=report_labels,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        model_dir / "classification_report.csv"
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=report_labels,
    )

    pd.DataFrame(
        matrix,
        index=report_labels,
        columns=report_labels,
    ).to_csv(
        model_dir / "confusion_matrix.csv"
    )


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    print("\n==========================================")
    print("      HYBRID CLASSIFIER VALIDATION")
    print("==========================================")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading the trained classifiers...")

    classifier = HybridClassifier()

    all_metrics = []
    validation_metadata = {
        "project": "Legal Terms & ToS Summarizer",
        "evaluation": "Untouched V3 test split",
        "device": str(DEVICE),
        "voting_method": "Simple majority vote",
        "dataset_modified": False,
        "targets": {},
    }

    # --------------------------------------------------------
    # Evaluate each target separately using its exact manifest
    # --------------------------------------------------------

    for target in TARGETS:

        print("\n------------------------------------------")
        print(f"Evaluating target: {target}")
        print("------------------------------------------")

        test = load_test_data(target)

        texts = test["text"].tolist()
        y_true = test["label"].tolist()

        labels = list(
            classifier.label_maps[target]
        )

        unknown_labels = set(y_true) - set(labels)

        if unknown_labels:
            raise ValueError(
                f"Unknown ground-truth labels for {target}: "
                f"{unknown_labels}"
            )

        # Confirm that all three model families use
        # the expected label vocabulary.
        for model_name, model in [
            ("V3", classifier.v3_models[target]),
            ("V5", classifier.v5_models[target]),
        ]:
            if set(map(str, model.classes_)) != set(labels):
                raise ValueError(
                    f"{model_name} class mismatch for {target}."
                )

        # Generate all V5 embeddings together.
        print("\nGenerating Sentence-BERT embeddings...")

        embeddings = classifier.v5_encoder.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype(np.float32)

        predictions_by_model = {
            name: [] for name in MODEL_NAMES
        }

        # ----------------------------------------------------
        # Predict every original test clause
        # ----------------------------------------------------

        for index, (text, embedding) in enumerate(
            zip(texts, embeddings),
            start=1
        ):

            if index % 10 == 0 or index == len(texts):
                print(
                    f"Processing {index}/{len(texts)}"
                )

            embedding_row = embedding.reshape(1, -1)

            v3 = classifier._predict_v3(
                target,
                text
            )["prediction"]

            v5 = classifier._predict_v5(
                target,
                embedding_row
            )["prediction"]

            v6 = classifier._predict_v6(
                target,
                text
            )["prediction"]

            individual_predictions = {
                "V3_TFIDF": v3,
                "V5_SENTENCE_BERT": v5,
                "V6_DISTILBERT": v6,
            }

            votes = list(
                individual_predictions.values()
            )

            vote_counts = pd.Series(votes).value_counts()

            highest_count = int(
                vote_counts.iloc[0]
            )

            if highest_count >= 2:

                hybrid_prediction = str(
                    vote_counts.index[0]
                )

            else:

                hybrid_prediction = NO_MAJORITY

            for model_name, prediction in (
                individual_predictions.items()
            ):
                predictions_by_model[model_name].append(
                    prediction
                )

            predictions_by_model[
                "HYBRID_MAJORITY"
            ].append(hybrid_prediction)

        # ----------------------------------------------------
        # Calculate and save evaluation metrics
        # ----------------------------------------------------

        target_dir = OUTPUT_DIR / target
        target_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        prediction_data = test.copy()

        prediction_data["true_label"] = y_true

        for model_name in MODEL_NAMES:

            y_pred = predictions_by_model[model_name]

            metric = calculate_metrics(
                y_true,
                y_pred,
                labels,
                model_name,
                target,
            )

            all_metrics.append(metric)

            save_model_reports(
                target,
                model_name,
                y_true,
                y_pred,
                labels,
                OUTPUT_DIR,
            )

            prediction_data[
                f"{model_name}_prediction"
            ] = y_pred

        prediction_data.to_csv(
            target_dir / "all_model_test_predictions.csv",
            index=False,
        )

        hybrid_predictions = predictions_by_model[
            "HYBRID_MAJORITY"
        ]

        no_majority_count = sum(
            prediction == NO_MAJORITY
            for prediction in hybrid_predictions
        )

        validation_metadata["targets"][target] = {
            "test_samples": len(test),
            "test_prime_ids": test["prime_id"].tolist(),
            "hybrid_no_majority_count": no_majority_count,
            "hybrid_coverage": (
                (len(test) - no_majority_count) / len(test)
            ),
            "labels": labels,
        }

        print(
            f"\nCompleted {target}: "
            f"{len(test)} test clauses."
        )

    # --------------------------------------------------------
    # Final comparison table
    # --------------------------------------------------------

    comparison = pd.DataFrame(all_metrics)

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
    )

    with (
        OUTPUT_DIR / "validation_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            validation_metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n==========================================")
    print("          VALIDATION RESULTS")
    print("==========================================")

    display_columns = [
        "target",
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]

    print(
        comparison[display_columns].to_string(
            index=False,
            formatters={
                column: "{:.4f}".format
                for column in [
                    "accuracy",
                    "macro_precision",
                    "macro_recall",
                    "macro_f1",
                    "weighted_f1",
                ]
            },
        )
    )

    print("\n==========================================")
    print("VALIDATION COMPLETED")
    print("==========================================")

    print(
        "\nReports saved in:\n"
        f"{OUTPUT_DIR.resolve()}"
    )

    print(
        "\nNo models were retrained. "
        "The original dataset was not modified."
    )


if __name__ == "__main__":
    main()

