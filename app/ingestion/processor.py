"""
Universal ingestion pipeline: parse → chunk → save locally → embed → upsert to Qdrant.

Usage:
    python -m app.ingestion.processor <dir> [source_type] [--wipe]
"""
import json
import os
import sys
from uuid import uuid4

import logfire

logfire.configure(service_name="enterprise-ingestion-service", send_to_logfire="if-token-present")

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.models import Distance, PointStruct, VectorParams  # noqa: E402

from app.config import settings  # noqa: E402
from app.ingestion.chunking.spilitter import chunk_text  # noqa: E402
from app.ingestion.loaders.html import parse_html  # noqa: E402
from app.ingestion.loaders.pdf import parse_pdf  # noqa: E402
from app.ingestion.loaders.text import parse_text  # noqa: E402
from app.services.retrieval.embedding import embed_texts, get_embedding_dim  # noqa: E402

PROCESSED_DATA_DIR = "processed_data"

qdrant_client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    out_dir = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{filename}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out_path


def process_file(file_path, filename, source_type):
    with logfire.span("📥 Process File", filename=filename, source_type=source_type):
        try:
            ext = os.path.splitext(filename)[1].lower().lstrip(".")
            if ext == "pdf":
                text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                text = parse_html(file_path)
            elif ext == "txt":
                text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office

                text = parse_office(file_path)
            else:
                logfire.warn(f"⚠️ Unsupported file type, skipping: {filename}")
                return

            if not text or not text.strip():
                logfire.warn(f"⚠️ Empty text, skipping: {filename}")
                return

            chunks = chunk_text(text)
            if not chunks:
                logfire.warn(f"⚠️ No chunks produced, skipping: {filename}")
                return

            saved = save_processed_locally(
                {"filename": filename, "source_type": source_type, "chunks": chunks},
                source_type,
                filename,
            )
            logfire.info(f"💾 Saved {len(chunks)} chunks to {saved}")

            vectors = embed_texts(chunks)
            points = [
                PointStruct(
                    id=str(uuid4()),
                    vector=vector,
                    payload={"text": chunk, "source": filename, "source_type": source_type},
                )
                for chunk, vector in zip(chunks, vectors)
            ]
            qdrant_client.upsert(collection_name=settings.QDRANT_COLLECTION, points=points)
            logfire.info(f"✅ Indexed {len(points)} points from {filename}")
        except Exception as e:
            logfire.error(f"❌ Failed to process {filename}: {e}")


def process_directory(dir_path, source_type):
    with logfire.span("📂 Process Directory", dir_path=dir_path, source_type=source_type):
        for name in sorted(os.listdir(dir_path)):
            path = os.path.join(dir_path, name)
            if os.path.isfile(path):
                process_file(path, name, source_type)


def _infer_source_type(name: str) -> str:
    lowered = name.lower()
    if "true" in lowered:
        return "true"
    if "noisy" in lowered:
        return "noisy"
    return name


def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    collection = settings.QDRANT_COLLECTION
    with logfire.span("🚀 Universal Ingestion", base_dir=base_dir, wipe=wipe):
        # 1. Optional wipe
        if wipe and qdrant_client.collection_exists(collection):
            logfire.warn(f"🧹 Wiping collection '{collection}'...")
            qdrant_client.delete_collection(collection)

        # 2. Embedding dimension
        dim = get_embedding_dim()

        # 3. Dimension mismatch handling
        if qdrant_client.collection_exists(collection):
            info = qdrant_client.get_collection(collection)
            vectors_cfg = info.config.params.vectors
            existing_dim = vectors_cfg.size if hasattr(vectors_cfg, "size") else None
            if existing_dim is not None and existing_dim != dim:
                count = qdrant_client.count(collection).count
                if count > 0:
                    raise RuntimeError(
                        f"Collection '{collection}' has vector size {existing_dim} but the active "
                        f"embedding model produces {dim}. Re-run with --wipe to rebuild it."
                    )
                logfire.warn(f"⚠️ Empty collection '{collection}' has wrong vector size {existing_dim}; recreating.")
                qdrant_client.delete_collection(collection)

        # 4. Create if missing
        if not qdrant_client.collection_exists(collection):
            qdrant_client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            logfire.info(f"🆕 Created collection '{collection}' (dim={dim}, cosine).")

        # 5. Walk directories
        subdirs = [d for d in sorted(os.listdir(base_dir)) if os.path.isdir(os.path.join(base_dir, d))]
        if subdirs:
            for d in subdirs:
                process_directory(os.path.join(base_dir, d), _infer_source_type(d))
        else:
            base_name = os.path.basename(os.path.normpath(base_dir)).lower()
            if explicit_source_type:
                source_type = explicit_source_type
            elif "true" in base_name:
                source_type = "true"
            elif "noisy" in base_name:
                source_type = "noisy"
            else:
                source_type = "general"
            process_directory(base_dir, source_type)

        total = qdrant_client.count(collection).count
        logfire.info(f"🏁 Ingestion complete. {total} points indexed in '{collection}'.")
        print(f"Ingestion complete. {total} points indexed in Qdrant collection '{collection}'.")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--wipe"]
    wipe_flag = "--wipe" in sys.argv[1:]
    target_dir = args[0] if args else "DATA"
    source_type_arg = args[1] if len(args) > 1 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, source_type_arg, wipe=wipe_flag)
