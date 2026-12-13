"""Resume document parsing and downloadable resume formats."""

import base64
from html import escape
import io
import re
from string import Template

import docx
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib import pagesizes
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from rank.config import get_settings


def parse_resume(uploaded_file):
    """Extract normalized text from an uploaded PDF or DOCX resume."""
    settings = get_settings().documents
    if getattr(uploaded_file, "size", 0) > settings.max_resume_size_bytes:
        max_size_mb = settings.max_resume_size_bytes / (1024 * 1024)
        raise ValueError(
            "Resume exceeds the {:.0f} MB upload limit.".format(max_size_mb)
        )

    if uploaded_file.type == settings.pdf_mime_type:
        text = _extract_pdf_text(uploaded_file, settings.max_pdf_pages)
    elif uploaded_file.type == settings.docx_mime_type:
        document = docx.Document(uploaded_file)
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    else:
        raise ValueError("Unsupported file type. Upload a PDF or DOCX resume.")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        raise ValueError(
            "No text could be extracted. Scanned-image PDFs are not supported yet."
        )
    return text


def _extract_pdf_text(uploaded_file, max_pages=None):
    """Extract text from no more than the configured number of PDF pages."""
    reader = PdfReader(uploaded_file)
    total_pages = len(reader.pages)
    if max_pages is None:
        max_pages = get_settings().documents.max_pdf_pages
    page_limit = min(total_pages, max_pages)
    text = "\n".join(
        reader.pages[index].extract_text() or "" for index in range(page_limit)
    )
    if total_pages > page_limit:
        text += "\n[Note: {} additional pages not processed]".format(
            total_pages - page_limit
        )
    return text


def generate_resume_pdf(resume_text):
    """Render a resume PDF with section headings, bullets, and readable spacing."""
    settings = get_settings().documents
    buffer = io.BytesIO()
    page_size = getattr(pagesizes, settings.pdf_page_size.upper())
    margin = settings.pdf_margin_inches * inch
    document = SimpleDocTemplate(
        buffer,
        pagesize=page_size,
        rightMargin=margin,
        leftMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
    )
    styles = getSampleStyleSheet()
    name_style = ParagraphStyle(
        "ResumeName",
        parent=styles["Heading1"],
        fontSize=18,
        alignment=1,
        spaceAfter=6,
        textColor=colors.Color(0.1, 0.3, 0.5),
        fontName="Helvetica-Bold",
    )
    contact_style = ParagraphStyle(
        "ResumeContact",
        parent=styles["Normal"],
        fontSize=10,
        alignment=1,
        spaceAfter=2,
        leading=14,
    )
    section_style = ParagraphStyle(
        "ResumeSection",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.Color(0.1, 0.3, 0.5),
        spaceAfter=6,
        spaceBefore=12,
        leading=14,
        fontName="Helvetica-Bold",
    )
    subsection_style = ParagraphStyle(
        "ResumeSubsection",
        parent=styles["Heading3"],
        fontSize=11,
        textColor=colors.Color(0.2, 0.4, 0.6),
        spaceAfter=3,
        spaceBefore=6,
        leading=14,
        leftIndent=0.1 * inch,
        fontName="Helvetica-Bold",
    )
    normal_style = ParagraphStyle(
        "ResumeBody",
        parent=styles["Normal"],
        fontSize=10,
        spaceAfter=3,
        leading=14,
        leftIndent=0.2 * inch,
    )
    bullet_style = ParagraphStyle(
        "ResumeBullet",
        parent=styles["Normal"],
        fontSize=10,
        spaceAfter=3,
        bulletIndent=0.2 * inch,
        leftIndent=0.4 * inch,
        leading=14,
    )

    # Normalize common generated-resume markup before building PDF paragraphs.
    lines = [
        line.strip().replace("**", "").replace("* ", "• ")
        for line in (resume_text or "").replace("* ", "• ").splitlines()
        if line.strip()
    ]
    section_names = {
        section.casefold() for section in settings.resume_sections
    }
    elements = []
    current_section = ""
    first_section = True

    for index, line in enumerate(lines):
        if index == 0:
            elements.append(Paragraph(escape(line), name_style))
            continue

        if first_section and line.casefold() not in section_names:
            elements.append(Paragraph(escape(line), contact_style))
            continue

        first_section = False
        if line.casefold() in section_names:
            current_section = line
            elements.extend(
                [
                    Paragraph(escape(line), section_style),
                    Spacer(1, 2),
                    HRFlowable(
                        width="100%",
                        thickness=1,
                        color=colors.Color(0.1, 0.3, 0.5),
                        spaceAfter=6,
                    ),
                ]
            )
        elif current_section.casefold() == "interests" and line.casefold() == "ui/ux":
            elements.append(Paragraph(escape(line), subsection_style))
        elif line.startswith("•"):
            bullet_text = "• " + line.lstrip("• ")
            elements.append(Paragraph(escape(bullet_text), bullet_style))
        elif index + 1 < len(lines) and lines[index + 1].startswith("•"):
            elements.append(Paragraph(escape(line), subsection_style))
        else:
            elements.append(Paragraph(escape(line), normal_style))

    document.build(elements)
    pdf_data = buffer.getvalue()
    buffer.close()
    return pdf_data


def create_html_download_link(resume_text):
    """Return a base64 HTML download link containing the formatted resume text."""
    lines = []
    in_paragraph = False
    for line in (resume_text or "").splitlines():
        if not line.strip():
            if in_paragraph:
                lines.append("</p>")
                in_paragraph = False
            continue
        if line.strip().isupper() or line.strip().endswith(":"):
            if in_paragraph:
                lines.append("</p>")
                in_paragraph = False
            lines.append("<h2>{}</h2>".format(escape(line)))
        else:
            if not in_paragraph:
                lines.append("<p>")
                in_paragraph = True
            lines.append("{}<br>".format(escape(line)))
    if in_paragraph:
        lines.append("</p>")

    html_content = Template("""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>$title</title>
<style>
body { font-family: Arial, sans-serif; line-height: 1.6; max-width: 800px;
margin: 0 auto; padding: 20px; }
h1, h2 { color: #2a5298; }
h1 { text-align: center; }
h2 { border-bottom: 1px solid #ddd; padding-bottom: 5px; }
</style>
</head>
<body><h1>$title</h1>$body</body>
</html>""").substitute(
        body="\n".join(lines),
        title=escape(get_settings().documents.resume_title),
    )
    encoded_html = base64.b64encode(html_content.encode("utf-8")).decode("ascii")
    return (
        '<a href="data:text/html;base64,{}" download="{}.html">'
        "Download as HTML</a>"
    ).format(encoded_html, get_settings().documents.output_basename)
