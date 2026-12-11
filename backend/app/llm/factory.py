from dataclasses import dataclass

from crewai import LLM, BaseLLM

from app.agent.schemas import Format
from app.config import get_settings


@dataclass(frozen=True)
class CallContext:
    """Which call this is. The live model ignores it; the demo model uses it to pick a reply."""

    step: str
    formats: tuple[Format, ...]
    revision: int = 0
    fmt: Format | None = None


def make_llm(context: CallContext) -> BaseLLM:
    """A fresh instance per call, so its token counter covers exactly that call."""
    settings = get_settings()
    if settings.effective_llm_mode == "demo":
        from app.llm.demo import DemoLLM

        return DemoLLM.for_call(context, settings.demo_delay_seconds)
    if settings.gemini_api_key is None:
        raise RuntimeError("live mode without GEMINI_API_KEY")
    return LLM(
        model=settings.llm_model,
        api_key=settings.gemini_api_key.get_secret_value(),
        temperature=0.2,
        max_output_tokens=32_000,
    )
