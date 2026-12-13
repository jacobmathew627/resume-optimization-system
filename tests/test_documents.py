import base64
from io import BytesIO
import unittest

import docx
from reportlab.pdfgen import canvas

from rank.documents import (
    create_html_download_link,
    generate_resume_pdf,
    parse_resume,
)


class UploadedDocument(BytesIO):
    def __init__(self, content, media_type):
        super().__init__(content)
        self.type = media_type
        self.size = len(content)


class DocumentTests(unittest.TestCase):
    def test_docx_text_is_extracted(self):
        content = BytesIO()
        document = docx.Document()
        document.add_paragraph("Python engineer")
        document.save(content)
        uploaded_file = UploadedDocument(
            content.getvalue(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

        self.assertEqual(parse_resume(uploaded_file), "Python engineer")

    def test_pdf_export_has_pdf_signature(self):
        pdf = generate_resume_pdf("Jane Example\nSkills\nPython")

        self.assertTrue(pdf.startswith(b"%PDF-"))

    def test_pdf_text_is_extracted(self):
        content = BytesIO()
        document = canvas.Canvas(content)
        document.drawString(50, 750, "Python engineer")
        document.save()
        uploaded_file = UploadedDocument(content.getvalue(), "application/pdf")

        self.assertIn("Python engineer", parse_resume(uploaded_file))

    def test_html_export_escapes_resume_markup(self):
        link = create_html_download_link("Candidate\n<script>alert(1)</script>")
        encoded_html = link.split("base64,", 1)[1].split('"', 1)[0]
        rendered_html = base64.b64decode(encoded_html).decode("utf-8")

        self.assertIn("&lt;script&gt;", rendered_html)
        self.assertNotIn("<script>", rendered_html)


if __name__ == "__main__":
    unittest.main()
