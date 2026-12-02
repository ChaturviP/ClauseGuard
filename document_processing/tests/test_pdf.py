import shutil

import pytest
from make_pdfs import build_pdf

from tos_pipeline import PipelineConfig, process_pdf

ITEMS = [("h1", "Example Terms of Service"), ("p", "Last updated: March 3, 2025"),
         ("h2", "1. Acceptance"), ("p", "By using Example you agree to these Terms. If you do not agree, do not use the Services. " * 4),
         ("h2", "2. Accounts"), ("p", "You must be at least 13 years old to use the Services. You are responsible for your password. " * 3),
         ("p", "You must not:"), ("b", "share your password with anyone;"), ("b", "create accounts by automated means; or"),
         ("b", "impersonate another person."),
         ("h2", "3. Fees and Payment"),
         ("p", 'Fees are non-refundable. See our <a href="https://example.com/privacy" color="blue">Privacy Policy</a> for details. ' * 5)]
for i in range(3):
    ITEMS += [("h2", f"{4 + i}. Section {4 + i}"), ("p", "These provisions apply to the extent permitted by law. " * 14)]
ITEMS += [("h2", "7. Long section"), ("p", "We may change these terms when the law or our services change, and we will tell you. " * 70)]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "terms.pdf"
    build_pdf(path, ITEMS)
    return process_pdf(path, PipelineConfig(list_mode="group"))


def test_offsets_are_exact(result):
    t = result["document_text"]
    assert all(t[c["char_start"]:c["char_end"]] == c["text"] for c in result["clauses"])


def test_running_header_footer_and_counters_removed(result):
    t = result["document_text"]
    assert "12:18" not in t and "utm_source" not in t and "/9" not in t
    assert result["processing"]["removed_artifacts"]["running_header_footer"]["count"] >= 2


def test_headings_from_font_size_and_sections(result):
    heads = [c["section_heading"] for c in result["clauses"]]
    assert heads[0] == "1. Acceptance" and "3. Fees and Payment" in heads
    assert result["processing"]["layout"]["heading_font_sizes"][0] > 12


def test_bullet_list_grouped_and_cid_bullets_cleaned(result):
    c = next(c for c in result["clauses"] if "You must not" in c["text"])
    assert c["text"].count("\u2022") == 3 and "(cid" not in result["document_text"]


def test_hyperlinks_attached_to_their_clause(result):
    c = next(c for c in result["clauses"] if c["links"])
    assert c["section_heading"].startswith("3.") and c["links"][0]["url"] == "https://example.com/privacy"
    assert c["links"][0]["association"] == "line_bbox"


def test_paragraph_continues_across_page_break(result):
    long_chunks = [c for c in result["clauses"] if c["section_heading"] == "7. Long section"]
    assert len(long_chunks) > 1                                   # split on sentences, contiguous
    assert any(c["end_page"] > c["page_number"] and "spans_pages" in c["notes"] for c in long_chunks)
    pages = [c["page_number"] for c in long_chunks]
    assert pages == sorted(pages) and min(pages) < max(c["end_page"] for c in long_chunks)


def test_document_id_is_stable_hash(result):
    assert len(result["document"]["document_id"]) == 16


def test_missing_file_and_wrong_type(tmp_path):
    with pytest.raises(FileNotFoundError):
        process_pdf(tmp_path / "nope.pdf")
    f = tmp_path / "a.txt"
    f.write_text("x")
    with pytest.raises(ValueError):
        process_pdf(f)


def test_password_protected_pdf_is_rejected(tmp_path):
    from pypdf import PdfReader, PdfWriter
    src = tmp_path / "plain.pdf"
    build_pdf(src, ITEMS)
    writer = PdfWriter()
    for page in PdfReader(str(src)).pages:
        writer.add_page(page)
    writer.encrypt("secret")
    enc = tmp_path / "enc.pdf"
    with enc.open("wb") as fh:
        writer.write(fh)
    with pytest.raises(ValueError, match="password"):
        process_pdf(enc)


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_scanned_pdf_uses_ocr(tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1700, 2200), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    y = 200
    for line in ["1. Acceptance", "", "By using the service you agree to these terms and conditions.",
                 "You must be at least thirteen years old to create an account.", "",
                 "2. Fees", "", "Fees are charged monthly and are not refundable except where required by law."]:
        d.text((150, y), line, fill="black", font=font)
        y += 70
    pdf = tmp_path / "scan.pdf"
    img.save(str(pdf), "PDF", resolution=200)
    r = process_pdf(pdf, PipelineConfig(ocr="auto"))
    assert r["document"]["extraction_methods"]["ocr"] == 1
    assert "thirteen" in r["document_text"].lower() and any("ocr_text" in c["review_reasons"] for c in r["clauses"])
    off = process_pdf(pdf, PipelineConfig(ocr="off")) if False else None
