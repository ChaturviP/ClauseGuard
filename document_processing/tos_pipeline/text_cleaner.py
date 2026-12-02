"""Text normalisation helpers.

Design rules (each fixes a problem in the first version):
* NFC, not NFKC: NFKC rewrites (TM) as "TM", (SM) as "SM" and fractions/superscripts.
* Cleaning is done *per line*, so line structure and offsets survive for the layout step.
* Hyphen + line break is joined only when that is really typesetting hyphenation;
  "non-\\nexclusive" must stay "non-exclusive".
* Control characters are removed only after line endings are normalised.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl",
             "\ufb05": "st", "\ufb06": "st"}
_INVISIBLE = dict.fromkeys(
    map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff\u200e\u200f\u202a\u202b\u202c\u202d\u202e"), None)
_SPACES = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000\t]+")
_MOJIBAKE = {"\u00e2\u20ac\u2122": "\u2019", "\u00e2\u20ac\u0153": "\u201c", "\u00e2\u20ac\u009d": "\u201d",
             "\u00e2\u20ac\u201c": "\u2013", "\u00e2\u20ac\u201d": "\u2014", "\u00c2\u00a0": " ", "\u00c2\u00a9": "\u00a9"}
_PUA = re.compile(r"[\ue000-\uf8ff]")

BULLET_GLYPHS = "\u2022\u25cf\u25cb\u25aa\u25a0\u25a1\u25e6\u2023\u2219\u00b7\u25b8\u25ba\u27a2\u27a4"
_LEADING_BULLET = re.compile(rf"^[{re.escape(BULLET_GLYPHS)}]\s*(?=\S)")
# Glyphs that PDF text extraction often produces for Symbol/Wingdings bullets.
_ARTIFACT_BULLETS = {"e", "o", "\u00b0", "\u00a2", "\u00a9", "\u00ab", "*", "\u00a7"}

# Prefixes that almost always keep their hyphen in legal English ("non-exclusive", "royalty-free").
# Prefixes like "sub", "re" or "co" are deliberately absent: "sub-\nlicensable" is "sublicensable".
COMMON_PREFIXES = {"non", "anti", "self", "semi", "multi", "cross", "third", "first", "second", "well",
                   "high", "low", "full", "royalty", "ex", "all", "half", "quasi", "pro"}


def fix_mojibake(text: str) -> str:
    for bad, good in _MOJIBAKE.items():
        if bad in text:
            text = text.replace(bad, good)
    return text


def normalize_line(text: str) -> str:
    """Normalise one line of extracted text without altering its wording."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", fix_mojibake(text))
    for lig, rep in LIGATURES.items():
        text = text.replace(lig, rep)
    text = text.translate(_INVISIBLE)
    # "(cid:127)" is how pdfplumber prints a glyph it cannot map: at line start it is a bullet, elsewhere noise
    text = re.sub(r"^\s*(?:\(cid:\d+\)\s*)+", "\u2022 ", text)
    text = re.sub(r"\(cid:\d+\)", "", text)
    # a private-use glyph at the start of a line is a bullet from a symbol font; elsewhere it is an icon
    text = re.sub(r"^\s*[\ue000-\uf8ff]+\s*", "\u2022 ", text)
    text = _PUA.sub("", text)
    text = "".join(ch if (ch == "\t" or unicodedata.category(ch)[0] != "C") else " " for ch in text)
    text = _SPACES.sub(" ", text)
    return re.sub(r" {2,}", " ", text).strip()


def normalize_bullet(line: str, glyph_bullets: set[str] | frozenset[str] = frozenset()) -> str:
    """Return the line with its leading bullet marker written as '• '."""
    if _LEADING_BULLET.match(line):
        return "\u2022 " + _LEADING_BULLET.sub("", line, count=1).lstrip()
    if glyph_bullets and len(line) > 2 and line[0] in glyph_bullets and line[1] == " " and line[2:3].strip():
        return "\u2022 " + line[2:].lstrip()
    return line


def detect_glyph_bullets(lines: list[str], min_count: int = 3) -> set[str]:
    """Find artifact characters (e.g. 'e', '°') that repeatedly start lines: they are bullets
    rendered from a symbol font. Requires consensus so a real word is never rewritten."""
    counts: Counter[str] = Counter()
    for line in lines:
        if len(line) > 2 and line[0] in _ARTIFACT_BULLETS and line[1] == " " and line[2:3].strip():
            counts[line[0]] += 1
    return {glyph for glyph, n in counts.items() if n >= min_count}


_WORD = re.compile(r"[A-Za-z]{2,}")
_HYPHENATED = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")


def build_vocab(lines: list[str]) -> tuple[set[str], set[str]]:
    """(plain words, hyphenated compounds) seen inside lines, used to decide hyphen joins."""
    words, compounds = set(), set()
    for line in lines:
        body = line[:-1] if line.endswith("-") else line
        words.update(w.lower() for w in _WORD.findall(body))
        compounds.update(h.lower() for h in _HYPHENATED.findall(body))
    return words, compounds


def join_lines(prev: str, nxt: str, vocab: tuple[set[str], set[str]] | None = None) -> str:
    """Join two consecutive lines of one paragraph, resolving a trailing hyphen sensibly."""
    if not prev:
        return nxt
    if not nxt:
        return prev
    m_left = re.search(r"([A-Za-z]+)-$", prev)
    m_right = re.match(r"([A-Za-z]+)", nxt)
    if m_left and m_right and nxt[0].islower() and (len(prev) < 2 or prev[-2] != " "):
        left, right = m_left.group(1), m_right.group(1)
        words, compounds = vocab or (set(), set())
        joined, hyph = (left + right).lower(), f"{left}-{right}".lower()
        if hyph in compounds or left.lower() in COMMON_PREFIXES and joined not in words:
            return prev + nxt                 # real compound: keep the hyphen
        return prev[:-1] + nxt                # typesetting hyphenation: remove it
    return prev + " " + nxt


# ---- backward-compatible entry points --------------------------------------------------
def clean_text(text: str) -> str:
    """Clean a block of extracted text, keeping paragraph boundaries (blank lines)."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw = [normalize_line(line) for line in text.split("\n")]
    glyphs = detect_glyph_bullets([l for l in raw if l])
    lines = [normalize_bullet(l, glyphs) for l in raw]
    vocab = build_vocab([l for l in lines if l])
    out: list[str] = []
    for line in lines:
        if line and out and out[-1] and out[-1].endswith("-") and line[:1].islower():
            out.append(join_lines(out.pop(), line, vocab))
        else:
            out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_page_text(text: str) -> str:
    return clean_text(text)
