"""Select one provider locally. Never discover a provider by transmitting a key."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import typer

GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_MODELS = {
    "gemini": GEMINI_MODEL,
    "openai": "gpt-5-mini",
    "anthropic": "claude-sonnet-5-6",
}
CREDENTIALS = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai-compatible": ("BAYESMITH_API_KEY",),
}
KEY_NAMES = frozenset(name for names in CREDENTIALS.values() for name in names)


@dataclass(frozen=True)
class Connection:
    provider: str
    model: str
    endpoint: str
    key: str = field(repr=False)


def _key_hint(key: str) -> str | None:
    # Prefixes are hints for the review screen, never proof of ownership.
    if key.startswith(("AIza", "AQ.")):
        return "gemini"
    if key.startswith("sk-ant-api"):
        return "anthropic"
    if key.startswith(("sk-proj-", "sk-svcacct-")):
        return "openai"
    return None


def _configured(provider: str) -> str:
    for name in CREDENTIALS[provider]:
        if key := os.getenv(name, "").strip():
            return key
    return ""


def _read_key() -> str:
    if not sys.stdin.isatty():
        raise ValueError("--ask-key requires a terminal. Use a provider environment variable.")
    return str(typer.prompt("API key (hidden)", hide_input=True)).strip()


def connect(provider: str, model: str | None, endpoint: str | None, ask_key: bool) -> Connection:
    provider = {"claude": "anthropic", "chatgpt": "openai"}.get(provider, provider)
    if provider != "auto" and provider not in CREDENTIALS:
        raise ValueError("Unsupported model provider")
    if endpoint is not None and provider != "openai-compatible":
        if provider == "gemini":
            raise ValueError("Gemini uses a fixed Google endpoint")
        raise ValueError("Only --provider openai-compatible accepts a custom --endpoint.")
    if provider == "openai-compatible" and (not model or not endpoint):
        raise ValueError("Provide both --model and --endpoint or choose --provider auto")

    if ask_key:
        key = _read_key()
        if provider == "auto":
            provider = (
                _key_hint(key)
                or typer.prompt("Key format is ambiguous. Choose gemini, openai or anthropic")
                .strip()
                .lower()
            )
            if provider not in DEFAULT_MODELS:
                raise ValueError("Choose gemini, openai or anthropic")
    else:
        if provider == "auto":
            configured = [name for name in DEFAULT_MODELS if _configured(name)]
            if not configured:
                raise ValueError(
                    "No cloud API key configured. Use --ask-key or set a provider key."
                )
            if len(configured) != 1:
                raise ValueError("Multiple provider keys found. Select one with --provider.")
            provider = configured[0]
        key = _configured(provider)

    if not key and (ask_key or provider != "openai-compatible"):
        raise ValueError(f"Set {' or '.join(CREDENTIALS[provider])} or use --ask-key")
    if key and (not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError("Invalid API key format")
    if provider != "openai-compatible" and _key_hint(key) not in (None, provider):
        raise ValueError("The API key prefix conflicts with the selected provider. Check the key.")

    model = model or DEFAULT_MODELS[provider]
    if not model.isprintable() or (endpoint and not endpoint.isprintable()):
        raise ValueError("Model and endpoint must not contain control characters")
    if provider == "gemini":
        if not re.fullmatch(r"gemini-[a-zA-Z0-9._-]+", model):
            raise ValueError("Gemini requires a Gemini model ID")
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        )
    elif provider == "openai":
        endpoint = "https://api.openai.com/v1/chat/completions"
    elif provider == "anthropic":
        endpoint = "https://api.anthropic.com/v1/messages"
    assert endpoint
    url = urlsplit(endpoint)
    if (
        not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1", "localhost"))
        )
    ):
        raise ValueError("use an HTTPS endpoint or loopback HTTP without credentials or query")
    return Connection(provider, model, endpoint, key)
