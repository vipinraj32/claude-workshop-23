import logfire
from qdrant_client import QdrantClient

from app.config import settings
from app.services.retrieval.embedding import embed_query

client = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)


def search_enterprise_knowledge(query: str, limit: int = 8):
    """Semantic (cosine) search over the enterprise knowledge collection."""
    try:
        query_vector = embed_query(query)
        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "content": res.payload["text"],
                "source": res.payload.get("source", "Unknown"),
                "score": res.score,
            }
            for res in response.points
        ]
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed: {e}")
        return []
