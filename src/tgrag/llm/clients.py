"""LLM abstraction. The query layer depends only on `LLMClient`; providers are interchangeable."""
from __future__ import annotations

from typing import Optional, Protocol

import requests


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str: ...


class AnthropicClient:
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, model: str, timeout: int = 90):
        self._key, self._model, self._timeout = api_key, model, timeout

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        r = requests.post(self.URL, timeout=self._timeout, headers={
            "x-api-key": self._key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": self._model, "max_tokens": max_tokens, "system": system,
                  "messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


class OfflineClient:
    """No-model fallback: returns the retrieved evidence verbatim, so the system works without any API key."""

    def complete(self, system: str, user: str, max_tokens: int = 1200) -> str:
        marker = "### EVIDENCE"
        body = user.split(marker, 1)[1] if marker in user else user
        return ("(offline mode: no LLM configured — showing retrieved evidence)\n" + body.strip())


def make_llm(provider: str, api_key: Optional[str], model: str) -> LLMClient:
    if provider == "offline" or (provider == "auto" and not api_key):
        return OfflineClient()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required for provider 'anthropic'")
    return AnthropicClient(api_key, model)
