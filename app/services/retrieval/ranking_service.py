import time

import logfire
from flashrank import Ranker, RerankRequest

_ranker = None


def _get_ranker():
    global _ranker
    if _ranker is None:
        logfire.info("🧠 Initializing FlashRank Model (TinyBERT) locally...")
        try:
            _ranker = Ranker(cache_dir="/tmp/flashrank")
        except Exception:
            _ranker = Ranker()
    return _ranker


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Re-orders retrieved chunks by true relevance to the query.

    Why FlashRank:
    - Cosine vector search is fast but fuzzy: it compares two independently
      computed embeddings, so near-misses often score highly.
    - A cross-encoder reads the query and passage *together*, which makes it
      far more precise at judging relevance.
    - FlashRank keeps that precision fast by running small, quantized ONNX
      cross-encoder models locally (no API calls, no GPU needed).
    """
    if not documents:
        return []

    try:
        start = time.perf_counter()
        ranker = _get_ranker()
        passages = [{"id": i, "text": doc} for i, doc in enumerate(documents)]
        results = ranker.rerank(RerankRequest(query=query, passages=passages))
        duration = time.perf_counter() - start

        top_score = results[0]["score"] if results else None
        logfire.info(f"⚖️ Reranked {len(documents)} docs in {duration:.3f}s (top score: {top_score})")
        return [r["text"] for r in results[:top_n]]
    except Exception as e:
        logfire.error(f"❌ Reranking failed, falling back to vector order: {e}")
        return documents[:top_n]
