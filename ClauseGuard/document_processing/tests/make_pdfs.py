"""Helpers that build realistic test PDFs with reportlab (running header/footer, headings, bullets, links)."""
from __future__ import annotations

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=13, spaceAfter=9)
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, leading=18, spaceBefore=8, spaceAfter=8)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=5)
BULLET = ParagraphStyle("bul", parent=BODY, leftIndent=18, bulletIndent=6, spaceAfter=3)


def build_pdf(path, items, header="Example Terms of Service", footer_url="https://example.com/terms", total_pages_hint=0):
    """items: list of (kind, text) with kind in h1,h2,p,b,space."""
    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        if header:
            canvas.drawString(54, letter[1] - 30, f"10/30/26, 12:18 AM {header}")
        if footer_url:
            canvas.drawString(54, 26, f"{footer_url}?utm_source=chatgpt.com")
            canvas.drawRightString(letter[0] - 54, 26, f"{doc.page}/{total_pages_hint or 9}")
        canvas.restoreState()

    doc = BaseDocTemplate(str(path), pagesize=letter)
    frame = Frame(54, 54, letter[0] - 108, letter[1] - 108, id="f")
    doc.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=decorate)])
    flow = []
    for kind, text in items:
        if kind == "h1":
            flow.append(Paragraph(text, H1))
        elif kind == "h2":
            flow.append(Paragraph(text, H2))
        elif kind == "b":
            flow.append(Paragraph(text, BULLET, bulletText="\u2022"))
        elif kind == "space":
            flow.append(Spacer(1, 12))
        else:
            flow.append(Paragraph(text, BODY))
    doc.build(flow)
