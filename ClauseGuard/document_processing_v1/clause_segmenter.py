
import re

from .text_cleaner import clean_page_text


# Parent headings and their subsection hierarchy.
PARENT_HEADINGS = {
    "Registration and access",
    "Using our Services",
    "Content",
    "Paid accounts",
    "Termination and suspension",
    "Dispute resolution",
    "General Terms",
}

SUBHEADINGS = {
    "Minimum age": "Registration and access",
    "Registration": "Registration and access",
    "What you can do": "Using our Services",
    "What you cannot do": "Using our Services",
    "Software": "Using our Services",
    "Corporate domains": "Using our Services",
    "Third party Services": "Using our Services",
    "Feedback": "Using our Services",
    "Your content": "Content",
    "Ownership of content": "Content",
    "Similarity of content": "Content",
    "Our use of content": "Content",
    "Opt out": "Content",
    "Accuracy": "Content",
    "Billing": "Paid accounts",
    "Service credits": "Paid accounts",
    "Cancellation": "Paid accounts",
    "Changes": "Paid accounts",
    "Termination": "Termination and suspension",
    "Appeals": "Termination and suspension",
    "Mandatory arbitration": "Dispute resolution",
    "Informal dispute resolution": "Dispute resolution",
    "Arbitration forum": "Dispute resolution",
    "Arbitration procedures": "Dispute resolution",
    "Exceptions": "Dispute resolution",
    "Class and jury trial waivers": "Dispute resolution",
    "Batch arbitration": "Dispute resolution",
    "Severability": "Dispute resolution",
    "Assignment": "General Terms",
    "Changes to these Terms or our Services": "General Terms",
    "Delay in enforcing these Terms": "General Terms",
    "Trade controls": "General Terms",
    "Entire agreement": "General Terms",
    "Governing law": "General Terms",
}

STANDALONE_HEADINGS = {
    "Who we are",
    "Our IP rights",
    "Discontinuation of Services",
    "Disclaimer of warranties",
    "Limitation of liability",
    "Indemnity",
    "Copyright complaints",
}

ALL_HEADINGS = sorted(
    PARENT_HEADINGS | set(SUBHEADINGS) | STANDALONE_HEADINGS,
    key=len,
    reverse=True,
)

HEADING_ALT = "|".join(
    re.escape(heading) for heading in ALL_HEADINGS
)

# Recognize headings at the start of a line or after sentence
# punctuation. This also handles uppercase PDF headings.
HEADING_PATTERN = re.compile(
    rf"(?P<heading>{HEADING_ALT})"
    rf"(?P<ending>\s*[:.]?)(?=\s|$)",
    re.IGNORECASE,
)


FOOTER_URL = re.compile(
    r"https?://openai\.com/policies/row-terms-of-use/?",
    re.IGNORECASE,
)

PAGE_COUNTER = re.compile(r"\b\d{1,2}\s*/\s*13\b")


def canonical_heading(value: str) -> str | None:
    for heading in ALL_HEADINGS:
        if heading.lower() == value.lower():
            return heading
    return None


def remove_pdf_artifacts(text: str, page_number: int) -> str:
    if not text:
        return ""

    # This PDF's final page is website navigation, not legal text.
    if page_number == 13:
        return ""

    text = FOOTER_URL.sub(" ", text)
    text = PAGE_COUNTER.sub(" ", text)

    cleaned = []

    navigation_phrases = [
        "Research Index",
        "Research Overview",
        "Economic Research",
        "Latest Advancements",
        "Safety Approach",
        "Customer Stories",
        "Contact Sales",
        "Developer Forum",
        "Manage Cookies",
        "English United States",
    ]

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line:
            cleaned.append("")
            continue

        lower = line.lower()

        if any(
            phrase.lower() in lower
            for phrase in navigation_phrases
        ):
            continue

        if re.fullmatch(r"https?://\S+", line, re.I):
            continue

        if re.fullmatch(r"\d{1,2}\s*/\s*13", line):
            continue

        if lower in {
            "published: january 1, 2026",
            "previous version",
        }:
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def find_heading_events(text: str):
    """
    Find recognized headings without splitting ordinary occurrences
    of words such as 'content', 'changes', or 'registration'.
    """

    matches = []

    for heading in ALL_HEADINGS:
        pattern = re.compile(
            rf"(?<!\w){re.escape(heading)}"
            rf"(?=\s*[:.]?(?:\s|$))",
            re.IGNORECASE,
        )

        for match in pattern.finditer(text):
            start = match.start()

            # A heading must be at a line start or follow sentence
            # punctuation. This avoids most ordinary-text matches.
            prefix = text[:start]
            stripped = prefix.rstrip()

            valid_position = (
                not stripped
                or stripped.endswith(("\n", ".", "!", "?", ":"))
            )

            if valid_position:
                matches.append({
                    "start": start,
                    "end": match.end(),
                    "heading": canonical_heading(match.group()),
                })

    # Resolve overlapping matches, preferring longer headings.
    matches.sort(
        key=lambda item: (
            item["start"],
            -(item["end"] - item["start"]),
        )
    )

    selected = []
    last_end = -1

    for item in matches:
        if item["start"] < last_end:
            continue

        selected.append(item)
        last_end = item["end"]

    return selected


def _review_reasons(text: str) -> list[str]:
    reasons = []

    if not text.strip():
        return ["empty_text"]

    if re.search(
        r"\b(?:our|the|a|an|to|of|for|by|with)\s*\.$",
        text,
        re.IGNORECASE,
    ):
        reasons.append("possible_missing_hyperlink_text")

    if re.search(
        r"\b(?:can|may|must|should)\s+(?:your|our|the)?\s*\.",
        text,
        re.IGNORECASE,
    ):
        reasons.append("possible_missing_verb_or_link_text")

    if re.search(r"\(\s*\)", text):
        reasons.append("empty_parentheses")

    if re.search(r"https?://", text, re.IGNORECASE):
        reasons.append("url_leaked_into_clause")

    if re.search(r"\b\d{1,2}\s*/\s*13\b", text):
        reasons.append("page_counter_leaked_into_clause")

    if re.search(
        r"\b(?:Research Index|Research Overview|"
        r"Customer Stories|Contact Sales|Developer Forum)\b",
        text,
        re.IGNORECASE,
    ):
        reasons.append("navigation_text_leaked_into_clause")

    if re.search(
        r"\b(?:in accordance with|subject to|by following|"
        r"instructions in)\s*\.$",
        text,
        re.IGNORECASE,
    ):
        reasons.append("dangling_reference")

    return reasons


def _normalise_body(text: str) -> str:
    # Preserve paragraph separation while normalizing whitespace.
    paragraphs = []

    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        if paragraph:
            paragraphs.append(paragraph)

    return " ".join(paragraphs)


def segment_clauses(pages: list[dict]) -> list[dict]:
    """
    Segment the OpenAI Terms of Use into legal provisions.

    Preserves page continuations, recognizes uppercase headings,
    excludes the known website footer, and flags incomplete text.
    """

    clauses = []
    current = None

    def flush():
        nonlocal current

        if current is None:
            return

        body = _normalise_body(
            " ".join(current["parts"])
        )

        if len(body) >= 20:
            reasons = _review_reasons(body)

            clauses.append({
                "heading": current["heading"],
                "section": current["section"],
                "text": body,
                "page_number": current["page_number"],
                "end_page": current["end_page"],
                "links": current["links"],
                "needs_review": bool(reasons),
                "review_reasons": reasons,
            })

        current = None

    def start_clause(heading, page_number, links):
        nonlocal current

        if heading in SUBHEADINGS:
            section = SUBHEADINGS[heading]
        elif heading in STANDALONE_HEADINGS:
            section = heading
        else:
            section = "Introduction"

        current = {
            "heading": heading,
            "section": section,
            "parts": [],
            "page_number": page_number,
            "end_page": page_number,
            "links": list(links),
        }

    for page in pages:
        page_number = page["page_number"]

        if page_number == 13:
            continue

        raw_text = page.get("text", "")

        # Keep original line boundaries through heading detection.
        text = remove_pdf_artifacts(raw_text, page_number)
        text = clean_page_text(text)

        if not text.strip():
            continue

        page_links = page.get("links", []) or []

        events = find_heading_events(text)
        cursor = 0

        for event in events:
            body = text[cursor:event["start"]].strip()
            heading = event["heading"]

            if body:
                if current is None:
                    start_clause(
                        "Introduction",
                        page_number,
                        page_links,
                    )

                current["parts"].append(body)
                current["end_page"] = page_number

            if heading in PARENT_HEADINGS:
                flush()

            elif heading in SUBHEADINGS or heading in STANDALONE_HEADINGS:
                flush()
                start_clause(
                    heading,
                    page_number,
                    page_links,
                )

            cursor = event["end"]

        remainder = text[cursor:].strip()

        if remainder:
            if current is None:
                start_clause(
                    "Introduction",
                    page_number,
                    page_links,
                )

            current["parts"].append(remainder)
            current["end_page"] = page_number

            for link in page_links:
                if link not in current["links"]:
                    current["links"].append(link)

    flush()

    for index, clause in enumerate(clauses, start=1):
        clause["clause_id"] = f"CL-{index:04d}"

        # Do not imply page-wide links are clause-specific.
        clause["links"] = [
            {
                "text": link.get("text", ""),
                "url": link.get("url", ""),
                "association": "page_level_unverified",
            }
            for link in clause["links"]
        ]

    return clauses
