import os

import logfire
from bs4 import BeautifulSoup


def parse_html(file_path: str):
    """Extracts readable text from an HTML file, dropping scripts, styles and metadata."""
    with logfire.span("📄 HTML Parsing", filename=os.path.basename(file_path)):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        soup = BeautifulSoup(content, "html.parser")
        for tag in soup(["script", "style", "meta", "noscript"]):
            tag.decompose()

        text = soup.get_text(separator="\n")
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        return "\n".join(chunk for chunk in chunks if chunk)
