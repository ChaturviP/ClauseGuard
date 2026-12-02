
import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving paragraph
    boundaries and meaningful punctuation.
    """

    if not text:
        return ""

    # Normalize Unicode characters.
    text = unicodedata.normalize("NFKC", text)

    # Remove null bytes and control characters.
    text = text.replace("\x00", "")

    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char)[0] != "C"
    )

    # Join words broken by PDF line wrapping.
    text = re.sub(
        r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])",
        "",
        text
    )

    # Normalize line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove excessive spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces around line breaks.
    text = re.sub(r" *\n *", "\n", text)

    # Keep paragraph boundaries but remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def clean_page_text(text: str) -> str:
    """
    Page-level cleaning entry point.
    """

    return clean_text(text)
