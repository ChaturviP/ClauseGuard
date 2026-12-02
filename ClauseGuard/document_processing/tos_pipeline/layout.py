"""Layout analysis: from extracted lines to structural blocks.

Pipeline:  lines -> remove artifacts (running headers/footers, page counters, website navigation)
                 -> mark table-of-contents lines
                 -> classify lines (heading / list item / numbered paragraph / body)
                 -> group lines into blocks (headings, paragraphs, list items, toc)

Works with geometry (PDF text layer or OCR) and without it (pasted text, pypdf fallback). When geometry
is present it is preferred: font size and bold identify headings, vertical gaps identify paragraphs.
"""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field

try:
    from .config import PipelineConfig
    from .text_cleaner import build_vocab, detect_glyph_bullets, join_lines, normalize_bullet
except ImportError:  # pragma: no cover
    from config import PipelineConfig
    from text_cleaner import build_vocab, detect_glyph_bullets, join_lines, normalize_bullet

TERM_END = re.compile(r"""[.!?:;]["\u201d\u2019')\]]*$""")
SENT_END = re.compile(r"""[.!?]["\u201d\u2019')\]]*$""")
PAGE_NUM = re.compile(r"^(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$", re.I)
URL_ONLY = re.compile(r"^(?:https?://|www\.)\S+$", re.I)
URL_COUNTER = re.compile(r"^(?:https?://|www\.)\S+\s+\d{1,3}\s*/\s*\d{1,3}$", re.I)
TIMESTAMP = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AP]M)?\b", re.I)
TOC_LEADER = re.compile(r"^.{3,100}?\s*(?:\.{3,}|\u2026+|(?:\.\s){3,})\s*\d{1,3}$")
TOC_PLAIN = re.compile(r"^(?P<title>[A-Z0-9].{2,80}?)\s+(?P<page>\d{1,3})$")
STOPWORDS = {"a", "an", "and", "or", "of", "the", "to", "in", "on", "for", "with", "by", "at", "from", "as", "your",
             "our", "you", "we", "if", "is", "are", "not", "this", "that", "these", "those", "us", "be"}

_BULLET_RE = re.compile(r"^(?P<m>\u2022)\s*(?P<rest>\S.*)?$")
_DASH_RE = re.compile(r"^(?P<m>[-\u2013\u2014*])\s+(?P<rest>\S.*)$")
_NUM_MULTI = re.compile(r"^(?P<m>\d{1,2}(?:\.\d{1,3})+\.?)\s+(?P<rest>\S.*)$")
_NUM_SIMPLE = re.compile(r"^(?P<m>\d{1,2}[.)])\s+(?P<rest>\S.*)$")
_PAREN_NUM = re.compile(r"^(?P<m>\(\d{1,2}\))\s+(?P<rest>\S.*)$")
_ALPHA = re.compile(r"^(?P<m>\([a-zA-Z]\)|[a-z]\))\s+(?P<rest>\S.*)$")
_ROMAN = re.compile(r"^(?P<m>\((?:ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)\))\s+(?P<rest>\S.*)$", re.I)
_SECTION_WORD = re.compile(r"^(?P<m>(?:article|section|part|chapter|schedule|annex|appendix)\s+[0-9IVXLC]+[.:]?)\s*(?P<rest>.*)$", re.I)
_ROMAN_HEAD = re.compile(r"^(?P<m>(?:[IVX]{1,5}|[A-Z])\.)\s+(?P<rest>[A-Z][^.!?]{2,70})$")


# ----------------------------------------------------------------------------------------- data
@dataclass
class Line:
    text: str
    page: int
    idx: int = 0
    x0: float | None = None
    x1: float | None = None
    top: float | None = None
    bottom: float | None = None
    size: float | None = None
    bold: bool = False
    font: str | None = None
    raw_start: int | None = None
    raw_end: int | None = None
    blank: bool = False
    toc: bool = False
    ocr: bool = False
    quality: float = 1.0
    page_height: float | None = None

    @property
    def has_geometry(self) -> bool:
        return self.top is not None and self.size is not None


@dataclass
class Block:
    kind: str                       # heading | paragraph | numbered | list_item | toc
    text: str
    page_start: int
    page_end: int
    level: int = 0
    marker_kind: str | None = None
    marker: str | None = None
    line_refs: list[tuple[int, int]] = field(default_factory=list)
    line_offsets: list[int] = field(default_factory=list)   # start of each line inside text (approx.)
    raw_start: int | None = None
    raw_end: int | None = None
    uncertain: bool = False
    ocr: bool = False
    quality: float = 1.0
    size: float | None = None
    char_start: int = 0
    char_end: int = 0


@dataclass
class Info:
    kind: str                       # heading | list_item | numbered | body
    level: int = 0
    marker_kind: str | None = None
    marker: str | None = None
    uncertain: bool = False


# ----------------------------------------------------------------------------------- conversion
def lines_from_pages(pages: list[dict]) -> list[Line]:
    out: list[Line] = []
    for page in pages:
        for ln in page.get("lines", []):
            out.append(Line(
                text=ln.get("text", ""), page=page["page_number"], idx=ln.get("idx", len(out)),
                x0=ln.get("x0"), x1=ln.get("x1"), top=ln.get("top"), bottom=ln.get("bottom"),
                size=ln.get("size"), bold=bool(ln.get("bold")), font=ln.get("font"),
                raw_start=ln.get("raw_start"), raw_end=ln.get("raw_end"), blank=bool(ln.get("blank")),
                ocr=page.get("extraction_method") == "ocr", quality=page.get("quality", 1.0) or 0.0,
                page_height=page.get("height")))
    return out


# ------------------------------------------------------------------------------ artifact removal
def _norm_key(text: str) -> str:
    text = re.sub(r"\d+", "#", text.lower())
    return re.sub(r"[^\w#]+", " ", text).strip()


def strip_artifacts(lines: list[Line], n_pages: int, cfg: PipelineConfig) -> tuple[list[Line], dict]:
    """Remove running headers/footers, page counters and print-to-PDF stamps.

    Generic: repeated margin lines (digits ignored) are detected statistically, so no per-site rules.
    """
    report: dict[str, list[str]] = {"running_header_footer": [], "page_number": [], "url_or_timestamp": []}
    by_page: dict[int, list[Line]] = {}
    for ln in lines:
        by_page.setdefault(ln.page, []).append(ln)

    candidates: set[int] = set()          # id() of margin candidate lines
    for page_lines in by_page.values():
        real = [l for l in page_lines if not l.blank]
        geo = [l for l in real if l.has_geometry and l.page_height]
        if geo:
            band = cfg.header_footer_band
            for l in geo:
                if l.top < band * l.page_height or (l.bottom or 0) > (1 - band) * l.page_height:
                    candidates.add(id(l))
        if len(by_page) >= 3:
            for l in real[:2] + real[-2:]:
                if not l.has_geometry:
                    candidates.add(id(l))

    drop: set[int] = set()
    # a) statistically repeated margin lines
    pages_per_key: Counter[str] = Counter()
    seen: dict[str, set[int]] = {}
    for page_no, page_lines in by_page.items():
        for l in page_lines:
            if id(l) in candidates and not l.blank:
                key = _norm_key(l.text)
                if key and len(key) <= 160:
                    seen.setdefault(key, set()).add(page_no)
    for key, pgs in seen.items():
        pages_per_key[key] = len(pgs)
    if n_pages >= 2:
        threshold = max(cfg.repeat_min_pages, math.ceil(cfg.repeat_page_fraction * n_pages)) \
            if n_pages >= cfg.repeat_min_pages else n_pages
        repeated = {k for k, c in pages_per_key.items() if c >= threshold}
        for l in lines:
            if id(l) in candidates and not l.blank and _norm_key(l.text) in repeated:
                drop.add(id(l))
                report["running_header_footer"].append(l.text)
    # b) patterns
    for l in lines:
        if l.blank or id(l) in drop:
            continue
        text = l.text.strip()
        in_margin = id(l) in candidates
        if URL_COUNTER.match(text) or (in_margin and (URL_ONLY.match(text) or TIMESTAMP.match(text))):
            drop.add(id(l)); report["url_or_timestamp"].append(text)
        elif in_margin and PAGE_NUM.match(text):
            drop.add(id(l)); report["page_number"].append(text)
        elif not any(x.has_geometry for x in (l,)) and TIMESTAMP.match(text) and re.search(r"\b\d{1,2}:\d{2}\b", text) \
                and len(text) < 110 and (l.raw_start is not None):
            drop.add(id(l)); report["url_or_timestamp"].append(text)       # pasted browser print header
    kept = [l for l in lines if id(l) not in drop]
    return kept, {k: v for k, v in report.items() if v}


def drop_navigation_pages(lines: list[Line], cfg: PipelineConfig) -> tuple[list[Line], list[int]]:
    """Remove pages that are website menus (many short lines, almost no sentences)."""
    if not cfg.drop_navigation_pages:
        return lines, []
    by_page: dict[int, list[Line]] = {}
    for l in lines:
        if not l.blank:
            by_page.setdefault(l.page, []).append(l)
    nav = []
    for page, ls in by_page.items():
        if len(ls) < 12:
            continue
        words = [len(l.text.split()) for l in ls]
        terminal = sum(bool(TERM_END.search(l.text)) for l in ls) / len(ls)
        digit_end = sum(bool(re.search(r"\d{1,3}$", l.text)) for l in ls) / len(ls)
        if terminal < 0.08 and statistics.mean(words) < 4.5 and max(words) < 12 and digit_end < 0.3:
            nav.append(page)
    return [l for l in lines if l.page not in nav], nav


def mark_toc_lines(lines: list[Line]) -> int:
    """Flag runs of >=5 table-of-contents style lines (dot leaders or trailing page numbers)."""
    run: list[Line] = []
    flagged = 0

    def flush():
        nonlocal run, flagged
        leaders = sum(bool(TOC_LEADER.match(l.text)) for l in run)
        if len(run) >= 5 and (leaders >= 3 or len(run) >= 6):
            for l in run:
                l.toc = True
            flagged += len(run)
        run = []

    for l in lines:
        t = l.text.strip()
        is_toc = bool(TOC_LEADER.match(t)) or (
            bool(TOC_PLAIN.match(t)) and len(t.split()) <= 12 and not TERM_END.search(t))
        if is_toc and not l.blank:
            run.append(l)
        elif l.blank and run:
            continue
        else:
            flush()
    flush()
    return flagged


# ------------------------------------------------------------------------------------ statistics
@dataclass
class Stats:
    geometry: bool = False
    body_size: float = 10.0
    gap0: float = 0.0
    left_margin: float = 0.0
    max_width: float = 0.0
    wrap_width: float | None = None
    heading_sizes: list[float] = field(default_factory=list)


def _weighted_median(pairs: list[tuple[float, int]]) -> float:
    pairs = sorted(pairs)
    total = sum(w for _, w in pairs)
    acc = 0
    for value, weight in pairs:
        acc += weight
        if acc >= total / 2:
            return value
    return pairs[-1][0]


def compute_stats(lines: list[Line], cfg: PipelineConfig) -> Stats:
    st = Stats()
    real = [l for l in lines if not l.blank]
    geo = [l for l in real if l.has_geometry]
    if real and len(geo) >= 0.6 * len(real) and len(geo) >= 5:
        st.geometry = True
        body = [(l.size, len(l.text)) for l in geo if len(l.text) >= 25 and l.size]
        st.body_size = _weighted_median(body) if body else statistics.median(l.size for l in geo)
        body_lines = [l for l in geo if abs((l.size or 0) - st.body_size) <= 0.6 and len(l.text) >= 25]
        gaps = [b.top - a.bottom for a, b in zip(geo, geo[1:])
                if a.page == b.page and abs((a.size or 0) - st.body_size) <= 0.6 and abs((b.size or 0) - st.body_size) <= 0.6
                and -1 <= b.top - a.bottom <= 1.2 * st.body_size]
        st.gap0 = statistics.median(gaps) if gaps else 0.2 * st.body_size
        if body_lines:
            st.left_margin = Counter(round(l.x0 / 2) * 2 for l in body_lines).most_common(1)[0][0]
            widths = sorted((l.x1 - l.x0) for l in body_lines if len(l.text) >= 40)
            st.max_width = widths[int(0.9 * (len(widths) - 1))] if widths else 0.0
    # wrap width for hard-wrapped text without geometry
    lens = []
    for a, b in zip(lines, lines[1:]):
        if not a.blank and not b.blank and not a.has_geometry:
            lens.append(len(a.text))
    if len(lens) >= 5:
        lens.sort()
        st.wrap_width = float(lens[int(0.9 * (len(lens) - 1))])
    return st


# --------------------------------------------------------------------------- line classification
def parse_marker(text: str) -> tuple[str, str, str] | None:
    for kind, rx in (("bullet", _BULLET_RE), ("multi", _NUM_MULTI), ("simple", _NUM_SIMPLE), ("paren_num", _PAREN_NUM),
                     ("roman", _ROMAN), ("alpha", _ALPHA), ("dash", _DASH_RE)):
        m = rx.match(text)
        if m:
            return kind, m.group("m"), (m.group("rest") or "")
    return None


def _title_like(text: str) -> bool:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\u2019-]*", text)]
    if not words or not words[0][0].isupper():
        return False
    significant = [w for w in words if w.lower() not in STOPWORDS]
    if not significant:
        return False
    return sum(w[0].isupper() for w in significant) / len(significant) >= 0.7


def _depth(marker: str) -> int:
    return marker.rstrip(".)").count(".") + 1


def classify_line(line: Line, prev: Line | None, nxt: Line | None, st: Stats, cfg: PipelineConfig) -> Info:
    text = line.text
    words = text.split()
    marker = parse_marker(text)
    new_visual_para = True
    if st.geometry and line.has_geometry and prev is not None and prev.has_geometry and prev.page == line.page:
        new_visual_para = (line.top - prev.bottom) > st.gap0 + cfg.paragraph_gap_factor * st.body_size
    elif prev is not None and not prev.blank and not st.geometry:
        new_visual_para = bool(TERM_END.search(prev.text))
    elif prev is not None and prev.blank:
        new_visual_para = True

    # ---- explicit section words ("Article IV", "Section 5. Termination")
    sw = _SECTION_WORD.match(text)
    if sw and len(words) <= 14 and not SENT_END.search(sw.group("rest") or ""):
        return Info("heading", level=1, marker=sw.group("m"), uncertain=True)

    # ---- bullets / letters: always list items
    if marker and marker[0] in ("bullet", "alpha", "roman", "paren_num", "dash"):
        if marker[0] == "dash" and st.geometry and line.size and line.size > st.body_size * cfg.heading_size_ratio:
            pass
        else:
            return Info("list_item", marker_kind=marker[0], marker=marker[1])

    # ---- a line that starts in lower case continues a sentence (e.g. after a page break); never a heading
    first_alpha = next((c for c in re.sub(r"^\S*://\S*", "", text) if c.isalpha()), "")
    if first_alpha.islower() and not marker:
        return Info("body")

    # ---- geometry-based headings
    if st.geometry and line.has_geometry:
        bigger = line.size >= st.body_size * cfg.heading_size_ratio
        boldshort = line.bold and len(words) <= 16 and not re.search(r"[.,;]$", text) and line.size >= st.body_size * 0.95
        if (bigger or boldshort) and len(text) <= 160 and not (marker and len(words) > 14):
            lvl = 0 if bigger else 99
            return Info("heading", level=lvl, marker=marker[1] if marker else None,
                        marker_kind=marker[0] if marker else None)

    # ---- numbered headings / numbered paragraphs
    if marker and marker[0] in ("multi", "simple"):
        rest = marker[2]
        rw = len(rest.split())
        if rw <= 10 and not TERM_END.search(rest.rstrip(".")) and not SENT_END.search(rest):
            return Info("heading", level=_depth(marker[1]), marker=marker[1], marker_kind=marker[0], uncertain=True)
        return Info("numbered", level=_depth(marker[1]), marker=marker[1], marker_kind=marker[0])
    rh = _ROMAN_HEAD.match(text)
    if rh and len(words) <= 10 and new_visual_para:
        return Info("heading", level=1, marker=rh.group("m"), uncertain=True)

    # ---- all-caps headings (but not all-caps disclaimers, which are full-width paragraphs)
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 4 and text.isupper() and len(words) <= 12 and not SENT_END.search(text):
        narrow = True
        if st.geometry and line.has_geometry and st.max_width:
            narrow = (line.x1 - line.x0) <= 0.8 * st.max_width
        if narrow and new_visual_para:
            return Info("heading", level=1, uncertain=True)

    # ---- short title-case line that stands alone
    if len(words) <= 8 and len(text) <= 80 and not TERM_END.search(text) and not text.endswith(",") \
            and _title_like(text) and new_visual_para:
        followed = nxt is not None and not nxt.blank and (not st.geometry or nxt.page == line.page or True)
        separated = prev is None or prev.blank or (prev.page != line.page) or new_visual_para
        if followed and separated and (nxt is None or nxt.text[:1].isupper() or parse_marker(nxt.text)):
            if st.geometry and line.has_geometry and nxt is not None and nxt.has_geometry and nxt.page == line.page:
                if (nxt.top - line.bottom) > st.gap0 + cfg.paragraph_gap_factor * st.body_size and not line.bold:
                    return Info("body")      # equally spaced short lines: probably items of a list, not a title
            return Info("heading", level=2, uncertain=True)
    return Info("body")


def _page_break_continues(prev: Line, line: Line, info: Info, st: Stats, cfg: PipelineConfig) -> bool:
    if info.kind != "body":
        return False
    if not TERM_END.search(prev.text) or line.text[:1].islower():
        return True
    if st.geometry and prev.x1 is not None and st.max_width:
        return (prev.x1 - prev.x0) >= cfg.page_join_full_line * st.max_width
    return False


def _continues(cur: Block, prev: Line, line: Line, info: Info, st: Stats, cfg: PipelineConfig, pending_break: bool) -> bool:
    if info.kind in ("heading", "list_item", "numbered") or pending_break:
        return False
    if cur.kind in ("toc", "heading"):          # a heading is closed by whatever follows it
        return False
    if prev.page != line.page:
        return _page_break_continues(prev, line, info, st, cfg)
    if st.geometry and prev.has_geometry and line.has_geometry:
        gap = line.top - prev.bottom
        if gap > st.gap0 + cfg.paragraph_gap_factor * st.body_size:
            return False
        if st.max_width and (prev.x1 - prev.x0) < 0.62 * st.max_width and SENT_END.search(prev.text) \
                and (line.text[:1].isupper() or line.text[:1].isdigit()):
            return False                                    # short last line of a paragraph
        if cur.kind == "paragraph" and prev.x0 is not None and line.x0 - prev.x0 > 1.2 * (line.size or st.body_size) \
                and TERM_END.search(prev.text):
            return False                                    # first-line indent
        return True
    # text without geometry
    if st.wrap_width is None:
        return False
    plen = len(prev.text)
    starts_sentence = line.text[:1].isupper() or line.text[:1].isdigit() or line.text[:1] in "\"\u201c("
    if SENT_END.search(prev.text) and starts_sentence:
        return plen >= 0.98 * st.wrap_width      # a sentence that ends exactly at the wrap limit is ambiguous
    if plen >= 0.82 * st.wrap_width:
        return True
    if TERM_END.search(prev.text):
        return False
    return line.text[:1].islower()


# ------------------------------------------------------------------------------------ block build
def build_blocks(lines: list[Line], cfg: PipelineConfig) -> tuple[list[Block], Stats]:
    st = compute_stats(lines, cfg)
    vocab = build_vocab([l.text for l in lines if not l.blank])

    infos: list[Info | None] = []
    for i, l in enumerate(lines):
        if l.blank or l.toc:
            infos.append(None)
            continue
        prev = lines[i - 1] if i > 0 else None
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        infos.append(classify_line(l, prev, nxt, st, cfg))

    # heading levels from font sizes (largest = level 1); bold-only headings go below
    sizes = sorted({round(l.size, 1) for l, inf in zip(lines, infos)
                    if inf and inf.kind == "heading" and inf.level == 0 and l.size}, reverse=True)
    st.heading_sizes = sizes
    for l, inf in zip(lines, infos):
        if inf and inf.kind == "heading" and st.geometry and l.size:
            if inf.level in (0, 99):
                rank = sizes.index(round(l.size, 1)) + 1 if round(l.size, 1) in sizes else len(sizes) + 1
                inf.level = rank if inf.level == 0 else len(sizes) + 1
            elif inf.marker and l.size >= st.body_size * cfg.heading_size_ratio:
                pass
        elif inf and inf.kind == "heading" and inf.level in (0, 99):
            inf.level = 2

    blocks: list[Block] = []
    cur: Block | None = None
    prev_line: Line | None = None
    pending_break = False

    def close():
        nonlocal cur
        if cur is not None:
            blocks.append(cur)
        cur = None

    def start(kind: str, line: Line, info: Info, text: str):
        nonlocal cur
        close()
        cur = Block(kind=kind, text=text, page_start=line.page, page_end=line.page, level=info.level if info else 0,
                    marker_kind=info.marker_kind if info else None, marker=info.marker if info else None,
                    line_refs=[(line.page, line.idx)], line_offsets=[0], raw_start=line.raw_start, raw_end=line.raw_end,
                    uncertain=info.uncertain if info else False, ocr=line.ocr, quality=line.quality, size=line.size)

    def extend(line: Line):
        cur.text = join_lines(cur.text, line.text, vocab)
        cur.page_end = line.page
        cur.line_refs.append((line.page, line.idx))
        cur.line_offsets.append(max(0, len(cur.text) - len(line.text)))
        if line.raw_end is not None:
            cur.raw_end = line.raw_end
        cur.ocr = cur.ocr or line.ocr
        cur.quality = min(cur.quality, line.quality)

    for line, info in zip(lines, infos):
        if line.blank:
            pending_break = True
            continue
        if line.toc:
            if cur is not None and cur.kind == "toc":
                cur.line_offsets.append(len(cur.text) + 1)
                cur.text += "\n" + line.text
                cur.page_end = line.page
                cur.line_refs.append((line.page, line.idx))
                if line.raw_end is not None:
                    cur.raw_end = line.raw_end
            else:
                start("toc", line, Info("body"), line.text)
            prev_line, pending_break = line, False
            continue
        if cur is None:
            start(_kind(info), line, info, line.text)
        elif info.kind == "heading" and cur.kind == "heading" and not pending_break and prev_line is not None \
                and st.geometry and line.has_geometry and prev_line.has_geometry \
                and abs((line.size or 0) - (prev_line.size or 0)) < 0.5 and (line.top - prev_line.bottom) <= st.gap0 + 0.6 * st.body_size:
            extend(line)                                    # wrapped, multi-line heading
        elif _continues(cur, prev_line, line, info, st, cfg, pending_break):
            extend(line)
        else:
            start(_kind(info), line, info, line.text)
        prev_line, pending_break = line, False
    close()
    # heading text: strip nothing; list/number markers stay in the text so highlighting shows what users see
    return blocks, st


def _kind(info: Info) -> str:
    return {"heading": "heading", "list_item": "list_item", "numbered": "numbered"}.get(info.kind, "paragraph")


# ----------------------------------------------------------------------------- pasted text input
def pages_from_text(text: str) -> list[dict]:
    """Turn raw pasted text into page dicts whose lines keep their offsets in the original string.

    Form feeds (\f) separate pages; otherwise the text is one page. Blank lines are kept as markers
    because they are the strongest paragraph signal in plain text.
    """
    try:
        from .text_cleaner import normalize_line
    except ImportError:  # pragma: no cover
        from text_cleaner import normalize_line
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    pages, offset = [], 0
    for number, chunk in enumerate(text.split("\f"), start=1):
        lines, pos = [], offset
        for raw in chunk.split("\n"):
            start, end = pos, pos + len(raw)
            norm = normalize_line(raw)
            if norm:
                lines.append({"text": norm, "idx": len(lines), "raw_start": start + (len(raw) - len(raw.lstrip())),
                              "raw_end": start + len(raw.rstrip()), "x0": None, "x1": None, "top": None,
                              "bottom": None, "size": None, "bold": False, "font": None})
            else:
                lines.append({"text": "", "idx": len(lines), "blank": True, "raw_start": start, "raw_end": end})
            pos = end + 1
        offset += len(chunk) + 1
        while lines and lines[-1].get("blank"):
            lines.pop()
        pages.append({"page_number": number, "text": "\n".join(l["text"] for l in lines), "lines": lines,
                      "links": [], "extraction_method": "text", "quality": 1.0, "width": None, "height": None})
    return pages


def prepare_lines(pages: list[dict], cfg: PipelineConfig) -> tuple[list[Line], dict]:
    """Lines -> glyph-bullet fix -> artifact removal -> navigation pages -> toc marking."""
    lines = lines_from_pages(pages)
    glyphs = detect_glyph_bullets([l.text for l in lines if not l.blank])
    for l in lines:
        if not l.blank:
            l.text = normalize_bullet(l.text, glyphs)
    lines, removed = strip_artifacts(lines, len(pages), cfg)
    lines, nav_pages = drop_navigation_pages(lines, cfg)
    if nav_pages:
        removed["navigation_pages"] = [f"page {p}" for p in nav_pages]
    toc = mark_toc_lines(lines)
    if toc:
        removed["table_of_contents_lines_flagged"] = [str(toc)]
    return lines, removed
