"""Tunable settings for the ToS document pipeline.

Every threshold used by the extractor, layout analysis and segmenter lives here so
it can be changed in one place (or overridden from the CLI / by the web app).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class PipelineConfig:
    # ---- extraction -------------------------------------------------------
    ocr: str = "auto"                 # "off" | "auto" (only pages with no text) | "force"
    ocr_dpi: int = 300
    ocr_lang: str = "eng"
    min_chars_for_text_page: int = 25  # below this a page counts as "no text"
    x_tolerance: float = 2.0           # pdfplumber word grouping
    y_tolerance: float = 3.0
    pdfplumber_preference: float = 0.05  # pdfplumber wins unless pypdf scores this much better

    # ---- artifact removal -------------------------------------------------
    header_footer_band: float = 0.09     # top/bottom fraction of the page searched for running headers
    repeat_page_fraction: float = 0.40   # a margin line repeated on this share of pages is an artifact
    repeat_min_pages: int = 3
    drop_navigation_pages: bool = True   # website menus accidentally printed into the PDF

    # ---- paragraph / heading analysis ------------------------------------
    paragraph_gap_factor: float = 0.45   # extra gap (x font size) that starts a new paragraph
    heading_size_ratio: float = 1.12     # line is a heading if size >= body size * ratio
    page_join_full_line: float = 0.93    # last line this full + no terminal punct => paragraph continues

    # ---- clause segmentation ---------------------------------------------
    min_clause_chars: int = 25
    max_clause_chars: int = 1800         # longer paragraphs are split at sentence boundaries
    target_chunk_chars: int = 1100       # preferred size of the pieces
    min_chunk_chars: int = 200           # tiny tails are merged into the previous piece
    group_list_items: bool = True        # keep "lead-in:" + bullets together
    list_mode: str = "group"             # "group": lead-in + items = one clause; "split": lead-in and each item separate
    include_heading_in_clause: bool = True   # the heading right before a clause is part of its text and offsets
    glossary_as_clauses: bool = False    # glossary / key-terms sections are not clauses by default
    keep_lines_in_output: bool = False   # include per-line geometry in the JSON (large)

    def to_dict(self) -> dict:
        return asdict(self)
