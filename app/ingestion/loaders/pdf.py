import os

import logfire
from pypdf import PdfReader


def parse_pdf(file_path: str) -> str:
    """Extracts text locally with pypdf, re-extracting blank pages with pdfplumber."""
    filename = os.path.basename(file_path)
    with logfire.span("PDF Parsing (local)", filename=filename):
        try:
            reader = PdfReader(file_path)
            pages: list[str] = []
            blank_pages: list[int] = []

            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                pages.append(text)
                if not text.strip():
                    blank_pages.append(i)

            if blank_pages:
                try:
                    import pdfplumber

                    with pdfplumber.open(file_path) as pdf:
                        for i in blank_pages:
                            pages[i] = pdf.pages[i].extract_text() or ""
                except Exception as e:
                    logfire.warn(f"⚠️ pdfplumber fallback failed for {filename}: {e}")

            full_text = "\n".join(pages)
            logfire.info(f"📄 Parsed {filename}: {len(pages)} pages, {len(full_text)} chars")
            if not full_text.strip():
                logfire.warn(f"⚠️ No text extracted from {filename} (possibly scanned/image-only).")
            return full_text
        except Exception as e:
            logfire.error(f"❌ PDF parsing failed for {filename}: {e}")
            raise
