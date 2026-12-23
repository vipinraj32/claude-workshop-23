import os

import logfire


def parse_text(file_path: str):
    """Reads a plain-text file."""
    with logfire.span("📄 Text Parsing", filename=os.path.basename(file_path)):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
