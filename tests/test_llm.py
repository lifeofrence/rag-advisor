from __future__ import annotations

import httpx
import pytest

from src.llm import (
    GeminiAdapter,
    LLMConfigurationError,
    LLMError,
    OpenAICompatibleAdapter,
    get_llm,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


def test_gemini_adapter_sends_key_in_header_and_temperature_zero(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResponse(
            payload={
                "candidates": [
                    {"content": {"parts": [{"text": "Grounded "}, {"text": "answer."}]}}
                ]
            }
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    adapter = GeminiAdapter(api_key="super-secret", model="models/gemini-test")

    text = adapter.generate("Question", "System rules")

    assert text == "Grounded answer."
    assert captured["url"].endswith("/models/gemini-test:generateContent")
    assert "super-secret" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "super-secret"
    assert captured["json"]["generationConfig"]["temperature"] == 0
    assert captured["json"]["systemInstruction"]["parts"][0]["text"] == "System rules"


def test_openai_compatible_adapter_uses_chat_completions(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update({"url": url, "headers": headers, "json": json})
        return FakeResponse(payload={"choices": [{"message": {"content": "Answer."}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    adapter = OpenAICompatibleAdapter(
        api_key="secret", model="test-model", base_url="http://localhost:9999/v1"
    )

    assert adapter.generate("Question", "System") == "Answer."
    assert captured["url"] == "http://localhost:9999/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret"
    assert captured["json"]["temperature"] == 0


def test_provider_errors_do_not_include_the_key(monkeypatch):
    def fake_post(url, headers, json, timeout):
        return FakeResponse(status_code=401, payload={"error": "bad key"})

    monkeypatch.setattr(httpx, "post", fake_post)
    adapter = GeminiAdapter(api_key="super-secret", model="gemini-test")

    with pytest.raises(LLMError) as excinfo:
        adapter.generate("Question", "System")

    assert "super-secret" not in str(excinfo.value)
    assert "401" in str(excinfo.value)


def test_missing_credentials_are_configuration_errors():
    with pytest.raises(LLMConfigurationError):
        GeminiAdapter(api_key="", model="gemini-test")
    with pytest.raises(LLMConfigurationError):
        OpenAICompatibleAdapter(api_key="", model="test", require_api_key=True)


def test_factory_builds_configured_provider():
    adapter = get_llm(provider="gemini", model="gemini-test", api_key="secret")
    assert isinstance(adapter, GeminiAdapter)

    with pytest.raises(LLMConfigurationError):
        get_llm(provider="gemini", model="", api_key="secret")
