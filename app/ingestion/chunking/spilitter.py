from typing import List

import logfire


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """Paragraph-aware chunker: packs paragraphs greedily into chunks under chunk_size."""
    with logfire.span("✂️ Text Chunking"):
        if not text or not text.strip():
            return []

        # 1. Break into paragraphs; oversized ones are split by line, then by slice.
        pieces: List[str] = []
        for para in text.split("\n\n"):
            if len(para) >= chunk_size:
                for line in para.split("\n"):
                    for i in range(0, len(line), chunk_size - 1):
                        pieces.append(line[i:i + chunk_size - 1])
            else:
                pieces.append(para)

        # 2. Greedily pack pieces into chunks.
        chunks: List[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) < chunk_size:
                current = candidate
            else:
                if current.strip():
                    chunks.append(current.strip())
                current = piece
        if current.strip():
            chunks.append(current.strip())

        chunks = [c for c in chunks if c]
        logfire.info(f"Created {len(chunks)} chunks.")
        return chunks
