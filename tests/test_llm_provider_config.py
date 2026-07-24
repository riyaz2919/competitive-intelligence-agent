import pytest

from market_gap_agent.config import Settings
from market_gap_agent.llm import IntelligenceLLM


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("google_genai", "gemini-3.1-flash-lite"),
        ("openai", "gpt-5-mini"),
        ("anthropic", "claude-sonnet-4-6"),
    ],
)
def test_llm_service_uses_configured_provider(monkeypatch, provider: str, model: str) -> None:
    captured: dict[str, object] = {}
    sentinel_model = object()

    def fake_init_chat_model(**kwargs: object) -> object:
        captured.update(kwargs)
        return sentinel_model

    monkeypatch.setattr("market_gap_agent.llm.init_chat_model", fake_init_chat_model)
    settings = Settings(
        _env_file=None,
        llm_provider=provider,
        llm_model=model,
    )

    service = IntelligenceLLM(settings)

    assert service.model is sentinel_model
    assert captured["model_provider"] == provider
    assert captured["model"] == model
