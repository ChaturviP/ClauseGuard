"""Clause segmentation.

Takes the structural blocks from ``layout`` and produces:

* ``document_text``  - the canonical text of the document (headers/footers removed, lines re-flowed),
* ``clauses``        - individual provisions, each an *exact substring* ``document_text[char_start:char_end]``
                       so the UI can highlight it, with page, section heading and review flags,
* ``other_segments`` - headings, table of contents, metadata lines and glossary entries (kept for
                       traceability / the UI outline, but not analysed as clauses).

Nothing here is specific to one website. The first version hard-coded the OpenAI heading list, footer URL
and "page 13 is navigation", so every other document collapsed into a few giant clauses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

try:
    from .config import PipelineConfig
    from .layout import (Block, Line, SENT_END, TERM_END, _title_like, build_blocks, lines_from_pages,
                         pages_from_text, prepare_lines)
    from .pdf_extractor import text_quality
except ImportError:  # pragma: no cover
    from config import PipelineConfig
    from layout import (Block, Line, SENT_END, TERM_END, _title_like, build_blocks, lines_from_pages,
                        pages_from_text, prepare_lines)
    from pdf_extractor import text_quality

_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE_RE = re.compile(rf"\b{_MONTH}\.?\s+\d{{1,2}},?\s+\d{{4}}\b|\b\d{{1,2}}\s+{_MONTH}\.?,?\s+\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b", re.I)
META_RE = re.compile(r"^(?:effective(?:\s+(?:date|as of|from))?|last\s+(?:updated|revised|modified)|updated|published|revised|version)\b", re.I)
GLOSSARY_RE = re.compile(r"^(?:\d+[.)]?\s*)?(?:glossary|key terms|definitions?(?:\s+and\s+interpretation)?|terms used|plain[- ]language (?:glossary|terms))\s*:?$", re.I)
LEAD_IN_PHRASE = re.compile(r"(?:following|include|includes|including|such as|as follows|for example|e\.g\.)\W*$", re.I)
_ABBREV = {"inc", "ltd", "llc", "corp", "co", "no", "nos", "mr", "mrs", "ms", "dr", "st", "vs", "v", "etc", "e.g", "i.e",
           "u.s", "u.k", "sec", "art", "fig", "approx", "dept", "jr", "sr", "cf", "viz", "al", "ca", "p.m", "a.m", "u.s.a", "ph.d"}


# ----------------------------------------------------------------------------- sentence handling
def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence boundaries that survive legal abbreviations ("Inc.", "U.S.", "e.g.", "Section 5.2")."""
    cuts = [0]
    for m in re.finditer(r"([.!?])([\"\u201d\u2019')\]]*)(\s+)(?=[A-Z\u201c\"(\[\u2022\d])", text):
        before = text[:m.start(1)]
        token = re.search(r"(\S+)$", before)
        tok = (token.group(1).lower().strip("(\"'\u201c") if token else "")
        if m.group(1) == "." and (tok in _ABBREV or re.fullmatch(r"[a-z]", tok) or re.fullmatch(r"\d+(?:\.\d+)*", tok)):
            continue
        cuts.append(m.end())
    cuts.append(len(text))
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if text[a:b].strip()]


@dataclass
class Piece:
    start: int
    end: int
    hard: bool = False


def _pieces(blocks: list[Block], text: str, cfg: PipelineConfig) -> list[Piece]:
    out: list[Piece] = []
    for b in blocks:
        if b.char_end - b.char_start <= cfg.max_clause_chars:
            out.append(Piece(b.char_start, b.char_end))
            continue
        for a, e in sentence_spans(text[b.char_start:b.char_end]):
            s, en = b.char_start + a, b.char_start + e
            while text[s:en] != text[s:en].rstrip():
                en -= 1
            if en - s <= cfg.max_clause_chars:
                out.append(Piece(s, en))
            else:                                   # a single sentence longer than the limit: split on whitespace
                pos = s
                while en - pos > cfg.max_clause_chars:
                    cut = text.rfind(" ", pos + cfg.target_chunk_chars // 2, pos + cfg.target_chunk_chars)
                    cut = cut if cut > pos else pos + cfg.target_chunk_chars
                    out.append(Piece(pos, cut, hard=True))
                    pos = cut + (1 if text[cut:cut + 1] == " " else 0)
                out.append(Piece(pos, en, hard=True))
    return out


def _pack(pieces: list[Piece], cfg: PipelineConfig) -> list[list[Piece]]:
    groups: list[list[Piece]] = []
    cur: list[Piece] = []
    for p in pieces:
        if cur and (p.end - cur[0].start) > cfg.target_chunk_chars:
            groups.append(cur)
            cur = [p]
        else:
            cur.append(p)
    if cur:
        groups.append(cur)
    if len(groups) > 1:
        tail = groups[-1]
        if (tail[-1].end - tail[0].start) < cfg.min_chunk_chars and (tail[-1].end - groups[-2][0].start) <= cfg.max_clause_chars:
            groups[-2].extend(groups.pop())
    return groups


# ------------------------------------------------------------------------------- document text
def lead_in(prev: Block | None, nxt: Block) -> bool:
    if prev is None or nxt.kind != "list_item" or prev.kind not in ("paragraph", "numbered"):
        return False
    t = prev.text.rstrip()
    return t.endswith(":") or bool(LEAD_IN_PHRASE.search(t)) or not SENT_END.search(t)


def assemble_document(blocks: list[Block]) -> str:
    parts: list[str] = []
    pos = 0
    prev: Block | None = None
    for b in blocks:
        if prev is not None:
            sep = "\n" if (b.kind == "list_item" and (prev.kind == "list_item" or lead_in(prev, b))) else "\n\n"
            parts.append(sep)
            pos += len(sep)
        b.char_start = pos
        parts.append(b.text)
        pos += len(b.text)
        b.char_end = pos
        prev = b
    return "".join(parts)


# --------------------------------------------------------------------------------- review flags
_WARNING = {"starts_mid_sentence", "ends_mid_sentence", "very_short", "possible_missing_hyperlink_text",
            "possible_missing_verb_or_link_text", "empty_parentheses", "page_counter_leaked_into_clause",
            "url_only_clause", "low_text_quality", "ocr_text", "unbalanced_brackets_or_quotes", "hard_split"}


def review_reasons(text: str, *, min_chars: int, ocr: bool, hard: bool, has_list: bool) -> list[str]:
    r: list[str] = []
    s = text.strip()
    if not s:
        return ["empty_text"]
    first = re.sub(r"^[\u2022\-\u2013\u2014*(\[\d.)\s\"\u201c]+", "", s)[:1]
    if first.isalpha() and first.islower() and not re.match(r"^(?:\u2022|\(|[a-z]\))", s):
        r.append("starts_mid_sentence")
    if not has_list and not TERM_END.search(s) and not re.search(r"[\"\u201d\u2019')\]]$", s) \
            and not re.search(r"(?:https?://\S+|\S+@\S+\.\w+)$", s):
        r.append("ends_mid_sentence")
    if len(s) < min_chars:
        r.append("very_short")
    if re.search(r"\b(?:our|the|a|an|to|of|for|by|with)\s*\.$", s, re.I):
        r.append("possible_missing_hyperlink_text")
    if re.search(r"\b(?:can|may|must|should)\s+(?:your|our|the)?\s*\.", s, re.I):
        r.append("possible_missing_verb_or_link_text")
    if re.search(r"\(\s*\)", s):
        r.append("empty_parentheses")
    if re.search(r"\b\d{1,3}\s*/\s*\d{1,3}\s*$", s):
        r.append("page_counter_leaked_into_clause")
    if re.fullmatch(r"(?:https?://|www\.)\S+", s):
        r.append("url_only_clause")
    if len(s) > 60 and text_quality(s) < 0.75:
        r.append("low_text_quality")
    if s.count("(") != s.count(")") or s.count("\u201c") != s.count("\u201d"):
        r.append("unbalanced_brackets_or_quotes")
    if ocr:
        r.append("ocr_text")
    if hard:
        r.append("hard_split")
    return r


# --------------------------------------------------------------------------- structure helpers
_CONNECTOR_END = re.compile(r"\b(?:or|and|of|for|the|to|in|on|with|by|a|an|&|if|that|which|who|whose|where|when|than"
                            r"|as|at|from|into|under|any|such|our|your|their|its)\s*$", re.I)
TOC_HEADING_RE = re.compile(r"\b(?:table of contents|contents)\s*$", re.I)


def _strip_marker(text: str) -> str:
    return re.sub(r"^\s*(?:[\u2022\-\u2013\u2014*]|\(?[a-z0-9]{1,3}[.)])\s*", "", text.strip())


def is_noise(text: str) -> bool:
    """OCR debris from logos/images: few real words, mostly symbols."""
    chars = [c for c in text if not c.isspace() and not c.isdigit()]
    if not chars:
        return False                     # numbers only (e.g. a phone/fax line) are not OCR debris
    letters = sum(c.isalpha() for c in chars)
    words = re.findall(r"[A-Za-z]{3,}", text)
    real_words = [w for w in words if re.search(r"[aeiouy]", w, re.I)]
    if URL_FOOTER_RE.match(text.strip()):
        return True                      # "https://site/terms 7/16" printed by the browser
    tokens = [t for t in text.split() if not re.fullmatch(r"[\d.,;:/()%-]+", t)]
    wordlike = [t for t in tokens if re.fullmatch(r"[\"'(\u201c]*[A-Za-z][A-Za-z'\u2019-]{2,}[.,;:!?)\"\u201d']*", t)
                and re.search(r"[aeiouy]", t, re.I)]
    if len(tokens) >= 8 and len(wordlike) / len(tokens) < 0.3:
        return True                      # OCR of a logo/image: mostly symbol tokens, a few stray words
    if len(real_words) >= 6:
        return False
    return letters / len(chars) < 0.55 or (len(chars) >= 8 and len(real_words) < 2 and letters / len(chars) < 0.8)


def is_title_line(text: str) -> bool:
    """A short stand-alone title ("Third-Party Services", "\u2022 Limitation Of Liability"), not a provision."""
    body = _strip_marker(text)
    if "\n" in body.strip() or not body or len(body) > 90 or len(body.split()) > 12:
        return False
    if TERM_END.search(body) or body.endswith((",", ";", ":")) or _CONNECTOR_END.search(body):
        return False
    if re.search(r"[a-z\)]\.\s+[A-Z]", body):
        return False                     # a sentence break inside the line: "Title. Body text starts ..."
    if body.isupper() and len(body.split()) > 6:
        return False                     # a wrapped line of an ALL-CAPS disclaimer, not a title
    return _title_like(body)


URL_FOOTER_RE = re.compile(r"^(?:https?:/+|www\.|\S+\.(?:com|org|net)/)\S*(?:\s+\S{1,8}){0,2}$", re.I)
SUMMARY_BOX_RE = re.compile(r"^\s*(?:in short|in summary|in a nutshell|summary|tl;?dr|the short version|key takeaways?)\s*[:\-\u2013\u2014]",
                            re.I)
NAV_RE = re.compile(r"^\s*(?:back to top|return to top|top of page|skip to (?:main )?content|print this page)\s*$", re.I)


def is_short_line(text: str) -> bool:
    """Title lines plus address-like lines ("1 Meta Way,", "Menlo Park, CA 94025")."""
    body = _strip_marker(text)
    if META_RE.match(body):
        return False
    if is_title_line(text):
        return True
    return bool(body) and "\n" not in body.strip() and len(body) <= 40 and len(body.split()) <= 6 \
        and not TERM_END.search(body.rstrip(","))


def _continues_list(prev_text: str) -> bool:
    """The previous list item stops on a comma or connector word, so the next block is its continuation."""
    t = prev_text.rstrip()
    return bool(t) and (t.endswith(",") or bool(_CONNECTOR_END.search(t))) and not TERM_END.search(t)


def starts_lower(text: str) -> bool:
    first = next((c for c in re.sub(r"^\S*://\S*\s*", "", text.strip()) if c.isalpha()), "")
    return first.islower()


def ends_open(text: str) -> bool:
    """Paragraph stops mid-sentence (page break / OCR line split)."""
    t = text.rstrip()
    return bool(t) and not TERM_END.search(t) and not re.search(r"[\"\u201d\u2019')\]:]$", t)


# ------------------------------------------------------------------------------------- main API
def segment_blocks(blocks: list[Block], cfg: PipelineConfig, document_id: str = "doc") -> dict:
    text = assemble_document(blocks)
    other: list[dict] = []
    dates: dict[str, str] = {}
    stack: list[tuple[int, str]] = []
    glossary_level: int | None = None

    def section() -> tuple[str, str]:
        return (stack[-1][1] if stack else ""), " > ".join(h for _, h in stack)

    # ---- pass 0: fix structure the layout step gets wrong (mostly OCR / page breaks) ------------
    for bi, b in enumerate(blocks):
        if b.kind != "heading":
            continue
        words = b.text.split()
        nxt = blocks[bi + 1] if bi + 1 < len(blocks) else None
        caps_sentence = b.text.isupper() and len(words) >= 6 and ("," in b.text or _CONNECTOR_END.search(b.text))
        too_long = len(words) > 18 or len(b.text) > 140                  # a sentence, not a title
        run_in = not TERM_END.search(b.text.rstrip()) and (
            (len(words) >= 10 and _CONNECTOR_END.search(b.text))
            or (len(words) >= 6 and nxt is not None and starts_lower(nxt.text)))        # "14.3 Title. Text cut at a line"
        long_caps = b.text.isupper() and len(words) >= 8 and not re.match(r"^\s*\(?[\dIVX]+[.)]", b.text)
        ends_comma = b.text.rstrip(" \"'\u201d\u2019").endswith((",", ";"))
        if starts_lower(b.text) or ends_comma or caps_sentence or too_long or run_in or long_caps:
            b.kind = "paragraph"          # e.g. "and you each agree to waive ..." / "... RELATIONSHIP OR" after a page break
    special: dict[int, str] = {}
    line_group: dict[int, int] = {}      # block index -> first block of a short-line group
    heading_pages: dict[str, set[int]] = {}
    for b in blocks:
        if b.kind == "heading" and len(b.text.split()) <= 6:
            heading_pages.setdefault(re.sub(r"\W+", " ", b.text).strip().lower(), set()).add(b.page_start)
    norm = lambda t: re.sub(r"\W+", " ", t).strip().lower()
    title = next((norm(b.text) for b in blocks if b.kind == "heading"), "")
    first_heading = next((bi for bi, b in enumerate(blocks) if b.kind == "heading"), -1)
    for bi, b in enumerate(blocks):
        if b.kind != "heading" or bi == first_heading:
            continue
        key = norm(b.text)
        if len(heading_pages.get(key, ())) >= 3 or (b.page_start > 1 and len(key.split()) <= 6 and key and key in title):
            special[bi] = "running_header"      # e.g. the document title repeated at the top of a page
    toc_mode = False
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if i in special:
            i += 1
            continue
        if META_RE.match(_strip_marker(b.text)) and len(b.text) <= 120:
            if b.kind == "heading" and DATE_RE.search(b.text):
                b.kind = "paragraph"    # "Effective: January 1, 2026" is metadata, not a section
            i += 1
            continue
        if SUMMARY_BOX_RE.match(b.text):
            special[i] = "plain_summary"     # the publisher's own plain-language recap: kept, not analysed twice
            k = i + 1                        # the box often wraps onto following blocks ("... You should" + "read it.")
            while k < len(blocks) and k not in special and ends_open(blocks[k - 1].text) \
                    and (starts_lower(blocks[k].text) or blocks[k].kind != "heading") and len(blocks[k].text) < 400:
                special[k] = "plain_summary"
                k += 1
            i = k
            continue
        if NAV_RE.match(b.text):
            special[i] = "navigation"
            i += 1
            continue
        if b.kind != "heading" and is_noise(b.text):
            special[i] = "ocr_noise"
            i += 1
            continue
        if (b.kind == "heading" or is_title_line(b.text)) and TOC_HEADING_RE.search(b.text):
            special[i] = "toc"
            toc_mode = True
            i += 1
            continue
        # runs of short title-only lines: a table of contents, an address, a link list
        j = i
        early = toc_mode
        toc_ended = False
        while j < len(blocks) and not NAV_RE.match(blocks[j].text) and j not in special \
                and (early or blocks[j].kind != "heading") \
                and (is_short_line(blocks[j].text) or (j > i and is_noise(blocks[j].text))):
            nxt = blocks[j + 1] if j + 1 < len(blocks) else None
            seen_in_run = {_strip_marker(blocks[k].text).lower() for k in range(i, j)}
            if nxt is not None and _strip_marker(blocks[j].text).lower() in seen_in_run \
                    and not is_short_line(nxt.text) and not is_noise(nxt.text) and not NAV_RE.match(nxt.text):
                toc_ended = True
                break                   # a TOC entry repeated with text after it: the real section has started
            j += 1
        titles = sum(is_title_line(blocks[k].text) for k in range(i, j))
        if any(TOC_HEADING_RE.search(blocks[k].text) for k in range(i, j)):
            toc_mode = True              # "Table of Contents" inside the run (pasted text has no heading fonts)
        if (j - i >= 3 and titles >= 2) or (toc_mode and titles >= 1):
            if toc_mode:
                for k in range(i, j):
                    special[k] = "ocr_noise" if is_noise(blocks[k].text) else "toc"
                toc_mode = not toc_ended
            else:                        # a table, an address, a list of names: keep its content as one clause
                group_id = i
                for k in range(i, j):
                    if is_noise(blocks[k].text):
                        special[k] = "ocr_noise"
                    else:
                        line_group[k] = group_id
            i = j
            continue
        toc_mode = False
        if b.kind in ("paragraph", "list_item") and is_title_line(b.text):
            k = i + 1
            while k < len(blocks) and NAV_RE.match(blocks[k].text):
                k += 1
            nxt = blocks[k] if k < len(blocks) else None
            if nxt is not None and k == i + 1 and nxt.kind != "heading" and not is_short_line(nxt.text):
                b.kind, b.level = "heading", -1     # stand-alone title followed by its text (-1 = sibling level)
            else:
                special[i] = "short_line_block"
        i += 1

    # ---- pass 1: label every block ------------------------------------------------------------
    labelled: list[tuple[Block, str, str, str]] = []    # block, segment type, heading, path
    for bi, b in enumerate(blocks):
        if bi in special and special[bi] != "running_header":
            heading, path = section()
            labelled.append((b, special[bi], heading, path))
            continue
        if bi in special:   # running header: keep out of clauses and of the section path
            heading, path = section()
            labelled.append((b, "running_header", heading, path))
            continue
        if b.kind == "heading" and labelled and labelled[-1][1] == "heading" and stack \
                and _CONNECTOR_END.search(stack[-1][1]):
            stack[-1] = (stack[-1][0], f"{stack[-1][1]} {b.text.strip()}")
            heading, path = section()
            labelled.append((b, "heading", heading, path))
            continue
        if b.kind == "heading":
            level = (stack[-1][0] if stack else 1) if b.level == -1 else (b.level or 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, b.text))
            if glossary_level is not None and level <= glossary_level:
                glossary_level = None
            if GLOSSARY_RE.match(re.sub(r"^\d+[.)]?\s*", "", b.text).strip()):
                glossary_level = level
            heading, path = section()
            labelled.append((b, "heading", heading, path))
            continue
        heading, path = section()
        if b.kind == "toc":
            labelled.append((b, "toc", heading, path))
        elif b.kind == "paragraph" and b.page_start <= 2 and len(b.text) <= 120 and META_RE.match(b.text):
            for m in DATE_RE.finditer(b.text):
                key = "effective" if re.match(r"effective", b.text, re.I) else (
                    "last_updated" if re.match(r"(last|updated|revised)", b.text, re.I) else "published")
                dates.setdefault(key, m.group(0))
            labelled.append((b, "metadata", heading, path))
        elif glossary_level is not None and not cfg.glossary_as_clauses:
            labelled.append((b, "glossary_definition", heading, path))
        else:
            labelled.append((b, "clause", heading, path))

    # ---- pass 2: group clause blocks into units ------------------------------------------------
    clauses: list[dict] = []
    seq = [0]

    pending: list[Block] = []            # headings directly before the next clause

    def emit(unit: list[Block], heading: str, path: str, lead: bool, list_context: bool = False) -> None:
        if not unit:
            return
        total_len = unit[-1].char_end - unit[0].char_start
        if total_len <= cfg.max_clause_chars:
            groups = [[Piece(unit[0].char_start, unit[-1].char_end)]]
        else:
            groups = _pack(_pieces(unit, text, cfg), cfg)
        lead_text = unit[0].text if (lead and len(unit) > 1) else ""
        for gi, group in enumerate(groups):
            start, end = group[0].start, group[-1].end
            attach = cfg.include_heading_in_clause and gi == 0 and bool(pending)
            if attach:
                start = pending[0].char_start
            body = text[start:end]
            stripped = re.sub(r"^[\u2022\-\u2013\u2014*]\s*", "", body).strip()
            if len(stripped) < 12 and len(groups) == 1:
                other.append(_segment("fragment", body, start, end, unit[0], heading, path))
                continue
            member = [b for b in unit if b.char_end > group[0].start and b.char_start < end]
            reasons = review_reasons(body, min_chars=cfg.min_clause_chars, ocr=any(b.ocr for b in member),
                                     hard=any(p.hard for p in group),
                                     has_list=list_context or any(b.kind == "list_item" for b in member))
            notes = []
            first_page = pending[0].page_start if attach else _page_at(member[0], max(group[0].start, member[0].char_start))
            last_page = _page_at(member[-1], min(max(start, end - 1), member[-1].char_end - 1) if member[-1].char_end > 0 else start)
            if first_page != last_page:
                notes.append("spans_pages")
            if len(groups) > 1:
                notes.append("split_from_long_text")
            if len(member) > 1 and any(b.kind == "list_item" for b in member):
                notes.append("list_grouped")
            seq[0] += 1
            clauses.append({
                "clause_id": f"{document_id}-C{seq[0]:04d}", "clause_order": seq[0],
                "page_number": first_page, "end_page": last_page,
                "section_heading": heading, "section_path": path,
                "text": body, "char_start": start, "char_end": end, "char_count": end - start,
                "segment_type": "clause", "include_in_analysis": True,
                "chunk_index": gi + 1, "chunk_total": len(groups),
                "lead_in": lead_text if (gi > 0 or cfg.list_mode == "split") else "",
                "heading_included": attach,
                "list_item_count": sum(b.kind == "list_item" for b in member),
                "needs_review": any(x in _WARNING for x in reasons), "review_reasons": reasons, "notes": notes,
                "extraction_quality": round(min(b.quality for b in member), 3),
                "raw_char_start": None, "raw_char_end": None, "links": [],
                "_blocks": [blocks.index(b) for b in ((list(pending) if attach else []) + member)],
            })

    i, n = 0, len(labelled)
    while i < n:
        b, seg, heading, path = labelled[i]
        if seg != "clause":
            other.append(_segment(seg, b.text, b.char_start, b.char_end, b, heading, path, level=b.level))
            if seg == "heading":
                pending.append(b)
            else:
                pending.clear()
            i += 1
            continue
        if i in line_group:              # short lines kept together (table rows, an address block)
            unit, j = [b], i + 1
            while j < n and line_group.get(j) == line_group[i] and labelled[j][1] == "clause":
                unit.append(labelled[j][0])
                j += 1
            emit(unit, heading, path, False, list_context=True)
            pending.clear()
            i = j
            continue
        if b.kind in ("paragraph", "numbered"):
            unit, j, lead = [b], i + 1, False
            # re-join a sentence that was cut by a page break / OCR ("... important differences" + "between ...")
            while j < n and labelled[j][1] == "clause" and labelled[j][0].kind == "paragraph" \
                    and labelled[j][0].char_end - unit[0].char_start <= cfg.max_clause_chars and (
                        (ends_open(unit[-1].text) and starts_lower(labelled[j][0].text))
                        or _continues_list(unit[-1].text)                       # "... ACCURACY OR" / "... PLATFORM,"
                        or (unit[-1].text.isupper() and labelled[j][0].text.isupper()
                            and (unit[-1].text.rstrip().endswith((":", ";")) or ends_open(unit[-1].text)))  # ALL-CAPS items
                        or (unit[-1].text.rstrip().endswith((":", ";")) and starts_lower(labelled[j][0].text))
                        # lead-in "You must:" + items "be at least 18 ...;" whose bullets were images
                        or (ends_open(unit[-1].text) and labelled[j][0].page_start > unit[-1].page_end)):
                        # a sentence cut by a page break ("... TikTok USDS" / "Joint Venture or ...")
                unit.append(labelled[j][0])
                j += 1
            if cfg.group_list_items and j < n and labelled[j][1] == "clause" and lead_in(b, labelled[j][0]):
                lead = True
                while j < n and labelled[j][1] == "clause" and (
                        labelled[j][0].kind == "list_item"
                        or (labelled[j][0].kind == "paragraph" and _continues_list(unit[-1].text))):
                    unit.append(labelled[j][0]); j += 1
            if lead and cfg.list_mode == "split":
                emit([b], heading, path, False)
                pending.clear()
                for item in unit[1:]:
                    sub = len(clauses)
                    emit([item], heading, path, False, list_context=True)
                    for c in clauses[sub:]:
                        c["lead_in"] = b.text
            else:
                emit(unit, heading, path, lead)
            pending.clear()
            i = j
            continue
                # list items with no lead-in: short fragments are grouped, longer items stand alone
        run, j = [b], i + 1

        while j < n and labelled[j][1] == "clause" and labelled[j][0].kind == "list_item":
            run.append(labelled[j][0])
            j += 1

        buffer: list[Block] = []

        for item in run:
            if len(item.text) < 2 * cfg.min_clause_chars:
                buffer.append(item)
                continue

            if buffer:
                emit(buffer, heading, path, False)
                buffer = []
                pending.clear()

            emit([item], heading, path, False)
            pending.clear()

        if buffer:
            emit(buffer, heading, path, False)

        pending.clear()
        i = j

    return {"document_text": text, "clauses": clauses, "other_segments": other, "dates": dates, "blocks": blocks}
    


def _page_at(block: Block, pos: int) -> int:
    """Page on which absolute character ``pos`` of the document falls, using the block's line offsets."""
    rel, page = pos - block.char_start, block.line_refs[0][0]
    for (pg, _), off in zip(block.line_refs, block.line_offsets):
        if off <= rel:
            page = pg
        else:
            break
    return page


def _segment(kind: str, text: str, start: int, end: int, block: Block, heading: str, path: str, level: int = 0) -> dict:
    return {"segment_type": kind, "include_in_analysis": False, "text": text, "char_start": start, "char_end": end,
            "page_number": block.page_start, "end_page": block.page_end, "level": level,
            "section_heading": heading, "section_path": path}


# --------------------------------------------------------------------- raw offsets + hyperlinks
def _tokens_rx(tokens: list[str]) -> re.Pattern | None:
    toks = [re.sub(r"[^\w]", "", t) for t in tokens]
    toks = [t for t in toks if t]
    if not toks:
        return None
    return re.compile(r"[\s\-\u2022]*".join(re.escape(t) for t in toks), re.I)


def attach_raw_offsets(clauses: list[dict], blocks: list[Block], raw: str) -> None:
    """For pasted text: where each clause sits in the user's ORIGINAL string (for highlighting there)."""
    for c in clauses:
        member = [blocks[i] for i in c["_blocks"]]
        r0 = min((b.raw_start for b in member if b.raw_start is not None), default=None)
        r1 = max((b.raw_end for b in member if b.raw_end is not None), default=None)
        if r0 is None:
            continue
        words = c["text"].split()
        if c["chunk_total"] > 1 and len(words) >= 3:
            head, tail = _tokens_rx(words[:6]), _tokens_rx(words[-6:])
            region = raw[r0:r1]
            hm = head.search(region) if head else None
            tm = None
            if tail and hm:
                for tm in tail.finditer(region, hm.start()):
                    pass
            if hm and tm:
                r0, r1 = r0 + hm.start(), r0 + tm.end()
            else:
                c["notes"].append("raw_span_approximate")
        c["raw_char_start"], c["raw_char_end"] = r0, r1


def attach_links(clauses: list[dict], blocks: list[Block], lines: list[Line], pages: list[dict], text: str) -> list[dict]:
    """Associate hyperlink annotations with the clause whose line they sit on (bounding-box match)."""
    ref_to_block: dict[tuple[int, int], int] = {}
    for bi, b in enumerate(blocks):
        for ref in b.line_refs:
            ref_to_block[ref] = bi
    block_to_clauses: dict[int, list[dict]] = {}
    for c in clauses:
        for bi in c["_blocks"]:
            block_to_clauses.setdefault(bi, []).append(c)
    by_page: dict[int, list[Line]] = {}
    for l in lines:
        if l.has_geometry:
            by_page.setdefault(l.page, []).append(l)
    unassigned: list[dict] = []
    for page in pages:
        for link in page.get("links", []) or []:
            bbox, target = link.get("bbox"), None
            if bbox:
                x0, top, x1, bottom = bbox
                cy = (top + bottom) / 2
                best, best_overlap = None, 0.0
                for l in by_page.get(page["page_number"], []):
                    if l.top - 2 <= cy <= l.bottom + 2 and l.x0 < x1 and l.x1 > x0:
                        overlap = min(l.x1, x1) - max(l.x0, x0)
                        if overlap > best_overlap:
                            best, best_overlap = l, overlap
                if best is not None:
                    target = ref_to_block.get((best.page, best.idx))
            entry = {"text": link.get("text", ""), "url": link.get("url", ""), "page_number": page["page_number"]}
            cands = block_to_clauses.get(target, []) if target is not None else []
            if not cands:
                unassigned.append({**entry, "association": "unassigned"})
                continue
            clause = cands[0]
            label = entry["text"]
            for cand in cands:
                if label and label in cand["text"]:
                    clause = cand
                    break
            pos = clause["text"].find(label) if label else -1
            clause["links"].append({**entry, "association": "line_bbox",
                                    "char_start": clause["char_start"] + pos if pos >= 0 else None,
                                    "char_end": clause["char_start"] + pos + len(label) if pos >= 0 else None})
    return unassigned


# ------------------------------------------------------------------------ backward-compatible API
def segment_clauses(pages: list[dict], config: PipelineConfig | None = None) -> list[dict]:
    """Drop-in replacement for the first version: pages in, list of clause dicts out."""
    cfg = config or PipelineConfig()
    if not any(p.get("lines") for p in pages):
        pages = pages_from_text("\f".join(p.get("text", "") for p in pages))
    lines, _ = prepare_lines(pages, cfg)
    blocks, _ = build_blocks(lines, cfg)
    result = segment_blocks(blocks, cfg)
    for c in result["clauses"]:
        c.pop("_blocks", None)
    return result["clauses"]
