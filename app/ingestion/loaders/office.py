import os

import logfire


def _parse_docx(path: str) -> str:
    from docx import Document

    doc = Document(path)
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _parse_pptx(path: str) -> str:
    from pptx import Presentation

    prs = Presentation(path)
    slides: list[str] = []
    for idx, slide in enumerate(prs.slides, start=1):
        lines: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    lines.append(text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        lines.append(" | ".join(cells))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"Notes: {notes}")
        if lines:
            slides.append(f"Slide {idx}\n" + "\n".join(lines))
    return "\n\n".join(slides)


def parse_office(file_path: str) -> str:
    """
    Parses .docx and .pptx files with python-docx / python-pptx.

    `unstructured` is deliberately NOT used: it loads libmagic for file-type
    detection, which hangs or segfaults on Windows.
    """
    filename = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    with logfire.span("📄 Office Parsing", filename=filename):
        if ext == ".docx":
            text = _parse_docx(file_path)
        elif ext == ".pptx":
            text = _parse_pptx(file_path)
        else:
            raise ValueError(f"Unsupported office file type: {ext}")

        if not text.strip():
            logfire.warn(f"⚠️ No text extracted from {filename}.")
        return text
