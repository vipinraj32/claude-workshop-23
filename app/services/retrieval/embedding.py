"""
Embedding service with lazy, once-per-process model selection.

Primary:  Google Gemini (models/gemini-embedding-2-preview, 3072-dim)
Fallback: sentence-transformers all-mpnet-base-v2 (768-dim)
"""
import time

import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768

_active_model = None
_model_type: str | None = None  # "gemini" or "fallback"


def _probe_gemini():
    """Builds the Gemini embedder and checks that it works. Returns None on failure."""
    try:
        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )
        model.embed_query("probe")
        logfire.info("✅ Gemini embeddings available (models/gemini-embedding-2-preview, 3072-dim).")
        return model
    except Exception as e:
        logfire.warn(f"⚠️ Gemini embeddings unavailable, using fallback: {e}")
        return None


def _load_fallback():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-mpnet-base-v2")


def _init():
    global _active_model, _model_type
    if _active_model is not None:
        return

    model = _probe_gemini()
    if model is not None:
        _active_model, _model_type = model, "gemini"
    else:
        logfire.info("🔁 Loading fallback embedder: sentence-transformers all-mpnet-base-v2 (768-dim).")
        _active_model, _model_type = _load_fallback(), "fallback"


def get_embedding_dim() -> int:
    _init()
    return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM


def _embed_batch(batch: list[str]) -> list[list[float]]:
    if _model_type == "gemini":
        delays = [1, 2, 4]
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                msg = str(e).lower()
                retryable = any(k in msg for k in ("429", "rate", "quota", "resource_exhausted"))
                if not retryable:
                    logfire.error(f"❌ Gemini embedding failed: {e}")
                    raise
                if attempt < len(delays):
                    logfire.warn(f"⏳ Gemini rate limited (attempt {attempt + 1}/4). Retrying in {delays[attempt]}s...")
                    time.sleep(delays[attempt])
        raise RuntimeError("Gemini rate limit persisted after 4 attempts.")

    return _active_model.encode(batch, show_progress_bar=False).tolist()


def embed_query(query: str) -> list[float]:
    _init()
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    return _active_model.encode(query, show_progress_bar=False).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    _init()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            vectors.extend(_embed_batch(batch))
    return vectors
