"""llm_client.py -- one reliable entry point for every chat-completion call in the Copilot.

By default every call goes to the offline mock (mock_llm.post): no key, no network, no cost.
Set the environment variable LLM_MODE=live to send the same request with requests.post to the real
OpenRouter endpoint instead; the key is then read from OPENROUTER_API_KEY (keep it in a .env file, which is
listed in .gitignore). No key is ever written in this code. No live call is made by any script in this repository.
"""
from __future__ import annotations

import os
import time
import warnings

import mock_llm

MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
BASE_DELAY = 0.05            # seconds; wait BASE_DELAY * 2**n before retry number n (n = 0, 1, 2)
MAX_RETRIES = 3              # retries on HTTP 429 only

# Counters for the current run (reset with reset_stats()).
STATS = {"posts": 0, "rate_limited": 0, "recovered": 0, "length_cutoffs": 0}
LAST = {"status_code": None, "finish_reason": None}


class LLMError(RuntimeError):
    """Raised when the API answers with a status that should not be retried (400, 401, 404, ...)
    or when 429 persists after every retry. `status_code` holds the HTTP status."""

    def __init__(self, status_code: int, message: str):
        """Keep the HTTP status code next to a readable message."""
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def reset_stats() -> None:
    """Zero the per-run counters (call together with mock_llm.reset())."""
    for k in STATS:
        STATS[k] = 0


def _is_live() -> bool:
    """True when LLM_MODE=live is set in the environment."""
    return os.environ.get("LLM_MODE", "mock").strip().lower() == "live"


def _transport():
    """Return (post_function, url, api_key) for the current mode: the mock by default, requests.post when live."""
    if _is_live():
        import requests                                 # only needed for the optional real endpoint
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise LLMError(401, "LLM_MODE=live but OPENROUTER_API_KEY is not set")
        return requests.post, LIVE_URL, key
    return mock_llm.post, mock_llm.URL, os.environ.get("MOCK_LLM_KEY", "mock-key")


def build_headers(api_key: str | None) -> dict:
    """Authorization: Bearer <key> and Content-Type headers. An empty key leaves Authorization out."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def build_payload(messages: list[dict], temperature: float, max_tokens: int) -> dict:
    """The request body: model, messages, temperature and max_tokens."""
    return {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def _error_message(resp) -> str:
    """Pull a readable error message out of a response body."""
    try:
        return resp.json().get("error", {}).get("message", resp.text)
    except Exception:                                   # noqa: BLE001 -- any non-JSON body
        return getattr(resp, "text", "")


def call_llm(messages: list[dict], temperature: float = 0.0, max_tokens: int = 300, *,
             url: str | None = None, api_key: str | None = None) -> str:
    """Send one chat-completion request and return the generated text.

    messages   list of {"role": "system" | "user" | "assistant", "content": str}
    url        override the endpoint (used only to demonstrate a 404); defaults to the mode's URL
    api_key    override the key (an empty string sends no Authorization header, used to demonstrate a 401)

    Retries only on 429, at most MAX_RETRIES times, waiting BASE_DELAY * 2**n before retry n.
    Raises LLMError at once for 400, 401, 404 and any other non-200 status. Warns when finish_reason is "length".
    """
    post, default_url, default_key = _transport()
    target = url or default_url
    headers = build_headers(default_key if api_key is None else api_key)
    payload = build_payload(messages, temperature, max_tokens)

    for attempt in range(MAX_RETRIES + 1):
        resp = post(target, headers=headers, json=payload, timeout=60)
        STATS["posts"] += 1
        LAST["status_code"] = resp.status_code
        if resp.status_code == 200:
            if attempt:
                STATS["recovered"] += 1
            choice = resp.json()["choices"][0]
            LAST["finish_reason"] = choice.get("finish_reason")
            if LAST["finish_reason"] == "length":
                STATS["length_cutoffs"] += 1
                warnings.warn(f"reply was cut off at max_tokens={max_tokens} (finish_reason='length')", stacklevel=2)
            return choice["message"]["content"]
        if resp.status_code == 429:
            STATS["rate_limited"] += 1
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** attempt)
                continue
            raise LLMError(429, f"still rate limited after {MAX_RETRIES} retries")
        raise LLMError(resp.status_code, _error_message(resp))      # 400 / 401 / 404 / other: never retried
    raise LLMError(-1, "unreachable")


def from_langchain(messages) -> list[dict]:
    """Convert LangChain messages (.type system / human / ai, .content) to API dictionaries."""
    role = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role[m.type], "content": m.content} for m in messages]


def llm_runnable(prompt_value) -> str:
    """Plain function for LCEL chains: prompt | llm_runnable | parser. Receives a prompt value, returns the text."""
    return call_llm(from_langchain(prompt_value.to_messages()))
