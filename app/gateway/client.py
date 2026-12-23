import anthropic
from langchain_anthropic import ChatAnthropic

from app.config import settings

# Native Anthropic SDK client (built-in retries are sufficient).
anthropic_client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)


def get_langchain_llm(feature: str = "rag") -> ChatAnthropic:
    """
    Returns a LangChain ChatAnthropic model.

    `feature` is attached as metadata so LangSmith traces can be filtered
    by the part of the system that made the call (e.g. "planner").
    """
    return ChatAnthropic(
        api_key=settings.ANTHROPIC_API_KEY,
        model=settings.ANTHROPIC_MODEL,
        max_tokens=1024,
        metadata={"feature": feature},
    )


def generate_text(prompt: str, max_tokens: int = 16000) -> str:
    """Single-turn text generation through the native Anthropic SDK."""
    response = anthropic_client.messages.create(
        model=settings.ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to answer this request.")
    return "".join(block.text for block in response.content if block.type == "text")
