"""Provider registry.

Every supported LLM provider speaks the OpenAI-compatible Chat Completions API, so
switching providers is just a change of ``base_url`` + model + key -- a single line in
``.env``. This module is the whole "swap provider = change config" story in one place.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    """Static description of an OpenAI-compatible provider."""

    name: str
    base_url: str
    default_model: str
    # Environment variable that holds the API key. None means no key is required
    # (Ollama runs locally), in which case a harmless placeholder is sent.
    key_var: str | None
    signup_url: str


PROVIDERS: dict[str, Provider] = {
    "groq": Provider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        key_var="GROQ_API_KEY",
        signup_url="https://console.groq.com",
    ),
    "gemini": Provider(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-flash-latest",
        key_var="GEMINI_API_KEY",
        signup_url="https://aistudio.google.com",
    ),
    "openrouter": Provider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        key_var="OPENROUTER_API_KEY",
        signup_url="https://openrouter.ai",
    ),
    "ollama": Provider(
        name="ollama",
        base_url="http://localhost:11434/v1",
        default_model="llama3.1",
        key_var=None,  # local, no key
        signup_url="https://ollama.com",
    ),
}


def get_provider(name: str) -> Provider:
    """Look up a provider by name, with a helpful error listing the valid options."""
    try:
        return PROVIDERS[name.lower().strip()]
    except KeyError:
        valid = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"Unknown provider {name!r}. Choose one of: {valid}") from None
