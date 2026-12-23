import logfire
from langchain_anthropic import ChatAnthropic
from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.guardrails.colang_rules import COLANG_CONTENT, RAIL_INDICATORS, YAML_CONTENT

_rails: LLMRails | None = None


def initialize_rails() -> None:
    """Builds the NeMo Guardrails runtime once at application startup."""
    global _rails
    if not settings.ANTHROPIC_API_KEY:
        logfire.warn("⚠️ ANTHROPIC_API_KEY not set — guardrails disabled, all requests pass through.")
        return

    guard_llm = ChatAnthropic(
        api_key=settings.ANTHROPIC_API_KEY,
        model=settings.ANTHROPIC_MODEL,
        max_tokens=1024,
    )
    config = RailsConfig.from_content(colang_content=COLANG_CONTENT, yaml_content=YAML_CONTENT)
    _rails = LLMRails(config, llm=guard_llm)
    logfire.info(f"🛡️ NeMo Guardrails initialised ({settings.ANTHROPIC_MODEL}).")


def guard(message: str) -> tuple[bool, str | None]:
    """
    Runs the user message through NeMo Guardrails.

    Returns:
        (True, response)  - a rail fired (greeting, farewell, capabilities,
                            off-topic or jailbreak); `response` is the canned
                            reply to send back to the user.
        (False, None)     - no rail fired (or guardrails are disabled); the
                            message should continue to the LangGraph agent.
    """
    if _rails is None:
        logfire.warn("⚠️ Guardrails not initialised — passing message through.")
        return False, None

    with logfire.span("🛡️ Guardrails Check"):
        result = _rails.generate(messages=[{"role": "user", "content": message}])
        content = result["content"] if isinstance(result, dict) else str(result)

        fired = any(ind in content for ind in RAIL_INDICATORS)
        logfire.info(f"Guardrails fired: {fired}")
        if fired:
            return True, content
        return False, None
