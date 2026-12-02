"""Measure clause-boundary quality against the prime dataset.

Each document is rebuilt from its curated clauses (in order) in three forms and pushed through the pipeline:
  pdf   : a real PDF (paragraph spacing, bullets, running header/footer with timestamp, URL and page counter)
  text  : pasted text, clauses separated by blank lines
  wrap  : pasted text hard-wrapped at 90 columns with NO blank lines (the hardest case)
Predicted clause starts are aligned to the gold token stream; we report boundary P/R/F1 and exact-clause match.

NOTE: this is a *synthetic* test. Real PDFs differ from rebuilt ones, and the gold boundaries come from LLM
chunking + curation, so treat the numbers as a regression benchmark, not as absolute accuracy.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import textwrap
from difflib import SequenceMatcher
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from reportlab.lib.pagesizes import letter                      # noqa: E402
from reportlab.lib.styles import ParagraphStyle                  # noqa: E402
from reportlab.pdfbase import pdfmetrics                         # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont                     # noqa: E402
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph  # noqa: E402

from tos_pipeline import PipelineConfig, process_pdf, process_text  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
pdfmetrics.registerFont(TTFont("DV", FONT))
BODY = ParagraphStyle("b", fontName="DV", fontSize=9.5, leading=12.5, spaceAfter=8)
BUL = ParagraphStyle("u", parent=BODY, leftIndent=16, bulletIndent=4, spaceAfter=3)


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def render_pdf(clauses: list[str], path: Path) -> None:
    def deco(c, d):
        c.saveState(); c.setFont("DV", 7.5)
        c.drawString(54, letter[1] - 30, "10/30/26, 12:18 AM Terms of Service | Example")
        c.drawString(54, 26, "https://example.com/terms?utm_source=chatgpt.com")
        c.drawRightString(letter[0] - 54, 26, f"{d.page}/30")
        c.restoreState()
    doc = BaseDocTemplate(str(path), pagesize=letter)
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(54, 54, letter[0] - 108, letter[1] - 108)], onPage=deco)])
    flow = []
    for clause in clauses:
        for line in clause.split("\n"):
            if line.startswith("\u2022 "):
                flow.append(Paragraph(escape(line[2:]), BUL, bulletText="\u2022"))
            elif line.strip():
                flow.append(Paragraph(escape(line), BODY))
    doc.build(flow)


def as_text(clauses: list[str], wrap: bool) -> str:
    if not wrap:
        return "\n\n".join(clauses)
    out = []
    for clause in clauses:
        for line in clause.split("\n"):
            out.append(textwrap.fill(line, 90, subsequent_indent="  " if line.startswith("\u2022") else ""))
    return "\n".join(out)


def align_starts(gold: list[list[str]], pred: list[list[str]]):
    g_stream = [t for c in gold for t in c]
    p_stream = [t for c in pred for t in c]
    sm = SequenceMatcher(None, p_stream, g_stream, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size]
    covered = sum(b.size for b in blocks) / max(len(g_stream), 1)

    def to_gold(p_idx: int) -> int:
        for b in blocks:
            if p_idx < b.a + b.size:
                return b.b + max(0, p_idx - b.a)
        return len(g_stream)

    g_starts, pos = [], 0
    for c in gold:
        g_starts.append(pos); pos += len(c)
    p_starts, pos = [], 0
    for c in pred:
        p_starts.append(to_gold(pos)); pos += len(c)
    return g_starts, p_starts, covered, len(g_stream)


def score(g_starts, p_starts, tol: int):
    g, p = list(g_starts), list(p_starts)
    used, hit = set(), 0
    for ps in p:
        for i, gs in enumerate(g):
            if i not in used and abs(ps - gs) <= tol:
                used.add(i); hit += 1; break
    prec, rec = hit / max(len(p), 1), hit / max(len(g), 1)
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def exact_clause_match(g_starts, p_starts, g_total):
    g_spans = set(zip(g_starts, g_starts[1:] + [g_total]))
    p_spans = set(zip(sorted(set(p_starts)), sorted(set(p_starts))[1:] + [g_total]))
    return len(g_spans & p_spans) / max(len(g_spans), 1)


def run(csv_path: str, only: list[str] | None = None, cfg: PipelineConfig | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rows = []
    for slug, g in df.groupby("doc_slug"):
        if only and slug not in only:
            continue
        g = g.sort_values("clause_order")
        gold_texts = [str(t) for t in g.clause_text]
        gold_tok = [tokens(t) for t in gold_texts]
        for mode in ("pdf", "text", "wrap"):
            if mode == "pdf":
                with tempfile.TemporaryDirectory() as d:
                    p = Path(d) / "doc.pdf"
                    render_pdf(gold_texts, p)
                    res = process_pdf(p, cfg)
            else:
                res = process_text(as_text(gold_texts, wrap=(mode == "wrap")), config=cfg)
            pred_tok = [tokens(c["text"]) for c in res["clauses"]]
            gs, ps, cov, total = align_starts(gold_tok, pred_tok)
            p0, r0, f0 = score(gs, ps, 0)
            _, _, f3 = score(gs, ps, 3)
            rows.append(dict(doc=slug, mode=mode, gold=len(gold_texts), pred=len(pred_tok), boundary_P=p0, boundary_R=r0,
                             boundary_F1=f0, F1_tol3=f3, exact_clause=exact_clause_match(gs, ps, total), text_recall=cov))
    out = pd.DataFrame(rows)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="tos_prime_clauses.csv")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-attach-headings", action="store_true", help="include_heading_in_clause=False")
    ap.add_argument("--list-mode", default="group", choices=["group", "split"])
    a = ap.parse_args()
    res = run(a.csv, a.only, PipelineConfig(include_heading_in_clause=not a.no_attach_headings, list_mode=a.list_mode))
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print("\nMEAN BY MODE")
    print(res.groupby("mode")[["gold", "pred", "boundary_P", "boundary_R", "boundary_F1", "F1_tol3", "exact_clause", "text_recall"]].mean().round(3).to_string())
