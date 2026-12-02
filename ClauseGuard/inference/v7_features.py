"""Feature building shared by V7 training and inference.

Per target, V7 combines (chosen by training-only 5-fold CV):
  clause_category : MiniLM embedding of "heading. clause"            -> LinearSVC (balanced)
  risk_level      : MiniLM(clause) + word/char TF-IDF + legal cues    -> LogisticRegression (balanced)
  red_flag        : MiniLM(heading. clause) + TF-IDF + legal cues     -> LogisticRegression
"""

from __future__ import annotations

import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from risk_engine.legal_cues import cue_vector

EMBEDDING_WEIGHT = 2.0

TARGET_CONFIG = {
    "clause_category": {"use_heading": True, "tfidf": False, "cues": False},
    "risk_level": {"use_heading": False, "tfidf": True, "cues": True},
    "red_flag": {"use_heading": True, "tfidf": True, "cues": True},
}


def normalize_text(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def split_heading(text: str, heading: str | None) -> tuple[str, str]:
    """Return (heading, body). Production clauses may already start with their heading."""
    text = normalize_text(text)
    heading = normalize_text(heading)
    if heading and text.lower().startswith(heading.lower()):
        body = text[len(heading):].lstrip(" .:-")
        return heading, body or text
    return heading, text


def with_heading(text: str, heading: str | None) -> str:
    heading, body = split_heading(text, heading)
    return f"{heading}. {body}" if heading else body


def make_tfidf() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    return (
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
    )


def build_matrix(embeddings: np.ndarray, texts: list[str], config: dict, vectorizers=None, fit=False):
    parts = [csr_matrix(embeddings * EMBEDDING_WEIGHT)]
    if config["tfidf"]:
        if fit:
            vectorizers = make_tfidf()
            parts += [v.fit_transform(texts) for v in vectorizers]
        else:
            parts += [v.transform(texts) for v in vectorizers]
    if config["cues"]:
        parts.append(csr_matrix(np.array([cue_vector(t) for t in texts], dtype=np.float32)))
    return hstack(parts).tocsr(), vectorizers
