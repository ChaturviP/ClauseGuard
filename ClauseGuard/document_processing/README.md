# tos_pipeline v2: PDF / pasted text -> clauses ready for analysis and highlighting

Replaces `pdf_extractor.py`, `text_cleaner.py`, `clause_segmenter.py`, `document_pipeline.py`
(same file names, same entry points, plus `layout.py` and `config.py`).

```
PDF ──► pdf_extractor ──► layout ──────────────► clause_segmenter ──► JSON
text ─► (pages_from_text)  artifacts, headings,    clauses = exact slices of
        + OCR fallback     paragraphs, lists        document_text (char_start/char_end)
```

## Run

```bash
pip install -r requirements.txt            # + apt install tesseract-ocr  for scanned PDFs
python -m tos_pipeline terms.pdf --jsonl   # or: --text notes.txt
```
```python
from tos_pipeline import process_pdf, process_text, PipelineConfig, clauses_to_records
r = process_pdf("terms.pdf")                       # or process_text(pasted_string)
for c in r["clauses"]:
    print(c["char_start"], c["char_end"], c["section_heading"], c["text"][:60])
rows = clauses_to_records(r, doc_slug="netflix")   # columns match the prime dataset
```
The old call `segment_clauses(pages)` still works.

## What was wrong in v1 (each reproduced before fixing)

| Problem | Evidence | Fix |
|---|---|---|
| Segmenter hard-coded to the OpenAI terms (heading list, footer URL, `/13` counter, "page 13 is navigation") | A generic ToS with numbered sections became 1 giant "Introduction" clause + 2 stray ones; any doc's page 13 was dropped | Generic segmentation: font size/bold, numbering, caps and spacing find headings; repeated margin lines found statistically; navigation pages detected by content |
| No character offsets (text whitespace-collapsed) | Highlighting impossible | `document_text` + `char_start/char_end` for every clause (exact substring). Pasted text also gets `raw_char_start/end` into the user's original string |
| NFKC normalisation | `Netflix™` became `NetflixTM`, `℠` became `SM` | NFC + explicit ligature / invisible-char fixes |
| Hyphen join regex | `non-\nexclusive` became `nonexclusive`, `royalty-\nfree` became `royaltyfree` | Vocabulary + prefix aware join; `sub-\nlicensable` still becomes `sublicensable` |
| Control chars removed before line endings normalised | lone `\r` glued words (`line oneline two`) | Order fixed |
| `reader.decrypt("")` result ignored | wrong password is a return value, not an exception | Checked; clear error |
| Page choice by length + newline count | rewarded fragmented/duplicated text | Quality score (alpha ratio, exploded letters, glued words, bad glyphs) |
| Symbol-font bullets | come out as `e`, `°`, `¢`, `©`, `«` or `(cid:127)` | Detected from the font name / by consensus; written as `• ` |
| Relative imports | `python document_pipeline.py` crashed | Package + script-safe imports, `python -m tos_pipeline` |
| Scanned PDFs rejected with "needs OCR" but no OCR | | Tesseract fallback per page (`ocr="auto"`), results flagged `ocr_text` |
| Hyperlinks only "page-level unverified" | | Matched to the line (bounding box) and clause they sit on |

## Output (per clause)
`clause_id, clause_order, page_number, end_page, section_heading, section_path, text, char_start, char_end,
char_count, list_item_count, chunk_index/chunk_total, lead_in, heading_included, needs_review, review_reasons,
notes, extraction_quality, links, raw_char_start/raw_char_end (text input)`.
Also returned: `document_text`, per-page spans, `other_segments` (headings, table of contents, metadata lines,
glossary entries; not analysed as clauses), `document.dates` (effective / last updated), `removed_artifacts`
(what was stripped and how often), `unassigned_links`, extraction warnings.

Mapping from v1: `heading` -> `section_heading`, `section` -> first element of `section_path`.

## Design choices you may want to change (`PipelineConfig`)
| Option | Default | Meaning |
|---|---|---|
| `include_heading_in_clause` | True | heading directly before a clause is part of its text/offsets (matches how most prime-dataset rows look; gives the classifier context) |
| `list_mode` | "group" | lead-in + bullets form one clause; `"split"` makes the lead-in and each bullet separate clauses |
| `max_clause_chars` / `target_chunk_chars` | 1800 / 1100 | longer text is split at sentence boundaries (abbreviation-aware), never mid-sentence unless a sentence exceeds the limit |
| `glossary_as_clauses` | False | glossary / "Definitions" sections are labelled `glossary_definition`, not analysed |
| `ocr` | "auto" | `off` / `auto` (pages with no text layer) / `force` |

## Quality check
`pytest` (25 tests: cleaner, text segmentation, generated PDFs with running headers/links/bullets, password
PDF, OCR on a scanned page). `python eval/eval_segmentation.py tos_prime_clauses.csv` rebuilds all 9 documents from the
prime dataset as a PDF, as pasted text and as hard-wrapped text without blank lines, runs the pipeline and compares
clause boundaries (mean over 9 docs; text recall = share of gold words present in the output):

| input form | boundary F1 | exact clause match | text recall |
|---|---|---|---|
| rebuilt PDF | 0.89 | 0.82 | 1.00 |
| pasted text (blank lines) | 0.93 | 0.91 | 1.00 |
| hard-wrapped text, no blank lines | 0.88 | 0.77 | 1.00 |

Read these as a regression benchmark, not accuracy on real PDFs: the PDFs are synthetic, headings in them look like
short paragraphs, and the gold boundaries come from LLM chunking and curation, which is not consistent across
documents (some split every bullet, some group them; some include headings, some do not). The weakest documents
(Spotify, Reddit, Amazon, F1 about 0.7-0.8) are the ones whose gold convention differs most from the default.

## Known limits
Multi-column layouts and tables are read as lines in reading order (not table-aware); heading detection needs
a font or numbering cue (a plain short line styled like body text is treated as a paragraph, and flagged `very_short`);
run-in bold headings ("Termination. We may...") stay inside the clause text; OCR text should be verified.
Validate on a few of your real PDFs before relying on the thresholds (all live in `config.py`).
