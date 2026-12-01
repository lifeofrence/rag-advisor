"""Swappable LLM provider adapters.

Only environment variables are used for credentials.  The adapters use plain
HTTP calls so the project does not depend on a provider-specific SDK.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from . import config


class LLMError(RuntimeError):
    """Raised when an LLM request fails."""


class LLMConfigurationError(LLMError):
    """Raised when provider settings are missing or invalid."""


class LLMAdapter(ABC):
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Return the model's text response."""


class GeminiAdapter(LLMAdapter):
    API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float = config.LLM_TIMEOUT_SECONDS,
        max_output_tokens: int = config.LLM_MAX_OUTPUT_TOKENS,
    ) -> None:
        if not api_key:
            raise LLMConfigurationError("LLM_API_KEY is required for the Gemini provider")
        if not model:
            raise LLMConfigurationError("LLM_MODEL is required for the Gemini provider")
        self.api_key = api_key
        self.model = model[7:] if model.startswith("models/") else model
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        import httpx

        url = "{}/{}:generateContent".format(self.API_ROOT, self.model)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": config.LLM_TEMPERATURE,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        try:
            response = httpx.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise LLMError("Gemini request failed: {}".format(type(exc).__name__)) from exc

        if response.status_code >= 400:
            raise LLMError("Gemini API returned HTTP {}".format(response.status_code))

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("Gemini returned a non-JSON response") from exc

        feedback = data.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            raise LLMError("Gemini blocked the prompt: {}".format(feedback.get("blockReason")))

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini returned no candidates")

        candidate = candidates[0] or {}
        parts = ((candidate.get("content") or {}).get("parts")) or []
        text = "".join(str(part.get("text", "")) for part in parts).strip()
        if not text:
            reason = candidate.get("finishReason") or "empty response"
            raise LLMError("Gemini returned no text ({})".format(reason))
        return text


class OpenAICompatibleAdapter(LLMAdapter):
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "",
        timeout_seconds: float = config.LLM_TIMEOUT_SECONDS,
        max_output_tokens: int = config.LLM_MAX_OUTPUT_TOKENS,
        require_api_key: bool = True,
    ) -> None:
        if require_api_key and not api_key:
            raise LLMConfigurationError("LLM_API_KEY is required for the OpenAI-compatible provider")
        if not model:
            raise LLMConfigurationError("LLM_MODEL is required for the OpenAI-compatible provider")
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        import httpx

        if self.base_url.endswith("/chat/completions"):
            url = self.base_url
        else:
            url = "{}/chat/completions".format(self.base_url)

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer {}".format(self.api_key)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": self.max_output_tokens,
        }

        try:
            response = httpx.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise LLMError("LLM request failed: {}".format(type(exc).__name__)) from exc

        if response.status_code >= 400:
            raise LLMError("LLM API returned HTTP {}".format(response.status_code))

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("LLM returned a non-JSON response") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("LLM returned no choices")

        message = (choices[0] or {}).get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            raise LLMError("LLM returned an empty response")
        return text


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> LLMAdapter:
    """Build the configured adapter.

    ``LLM_PROVIDER`` supports ``gemini`` and OpenAI-compatible endpoints such
    as ``openai``, ``openrouter``, ``groq``, ``ollama``, or ``compatible``.
    """
    resolved_provider = (provider if provider is not None else config.LLM_PROVIDER).strip().lower()
    resolved_model = (model if model is not None else config.LLM_MODEL).strip()
    resolved_key = api_key if api_key is not None else config.LLM_API_KEY
    resolved_base = base_url if base_url is not None else config.LLM_BASE_URL

    if not resolved_provider:
        raise LLMConfigurationError("LLM_PROVIDER is required")
    if not resolved_model:
        raise LLMConfigurationError("LLM_MODEL is required")

    if resolved_provider in {"gemini", "google", "google-gemini"}:
        return GeminiAdapter(api_key=resolved_key, model=resolved_model)

    if resolved_provider in {
        "openai",
        "openai-compatible",
        "compatible",
        "openrouter",
        "groq",
        "together",
        "ollama",
        "local",
    }:
        require_key = resolved_provider not in {"ollama", "local", "openai-compatible", "compatible"}
        if resolved_provider not in {"openai", "openai-compatible", "compatible"} and not resolved_base:
            raise LLMConfigurationError(
                "LLM_BASE_URL is required for provider '{}'".format(resolved_provider)
            )
        return OpenAICompatibleAdapter(
            api_key=resolved_key,
            model=resolved_model,
            base_url=resolved_base,
            require_api_key=require_key,
        )

    raise LLMConfigurationError(
        "Unsupported LLM_PROVIDER '{}'. Use 'gemini' or an OpenAI-compatible provider.".format(
            resolved_provider
        )
    )
