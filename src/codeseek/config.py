"""Runtime configuration, loaded from environment / .env.

Secrets live in ``.env`` (gitignored) and are read via python-dotenv. Nothing here
touches the network, so importing this module is always safe; the API key is only
required when you actually build a client.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .providers import Provider, get_provider

# Load .env once, from the current working directory or any parent. Values already
# present in the real environment win (so `PROVIDER=x uv run ...` still overrides).
load_dotenv()


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    """Everything the agent needs to run, resolved from the environment."""

    provider: Provider
    model: str
    api_key: str
    workspace: Path
    index_dir: Path
    max_steps: int
    max_consecutive_failures: int
    temperature: float
    request_timeout: float
    enable_rag: bool
    # Fixed command the `run_tests` tool runs. Operator-controlled (env), never model-chosen.
    test_command: str

    @property
    def provider_name(self) -> str:
        return self.provider.name


class ConfigError(RuntimeError):
    """Raised when configuration is missing or invalid (e.g. no API key)."""


def load_settings(
    *,
    workspace: str | os.PathLike[str] | None = None,
    provider: str | None = None,
    model: str | None = None,
    enable_rag: bool = True,
    require_key: bool = True,
) -> Settings:
    """Resolve :class:`Settings` from ``.env`` + explicit overrides.

    Args:
        workspace: Directory the agent may read. Defaults to ``$WORKSPACE`` or ``sample_repo``.
        provider: Override ``$PROVIDER``.
        model: Override ``$MODEL`` / the provider default.
        enable_rag: Whether the semantic index is available this run.
        require_key: If True, raise :class:`ConfigError` when the provider's key is missing.
    """
    provider_name = provider or os.environ.get("PROVIDER", "groq")
    prov = get_provider(provider_name)

    # Resolve the API key. Ollama needs none, so a placeholder keeps the SDK happy.
    if prov.key_var is None:
        api_key = "ollama"
    else:
        api_key = os.environ.get(prov.key_var, "").strip()
        if not api_key and require_key:
            raise ConfigError(
                f"Missing API key for provider '{prov.name}'. "
                f"Set {prov.key_var} in your .env (get a free key at {prov.signup_url}), "
                f"or switch PROVIDER=ollama to run locally without a key."
            )

    resolved_model = model or os.environ.get("MODEL", "").strip() or prov.default_model

    ws = Path(workspace or os.environ.get("WORKSPACE", "sample_repo")).expanduser().resolve()

    return Settings(
        provider=prov,
        model=resolved_model,
        api_key=api_key or "missing",
        workspace=ws,
        index_dir=Path(os.environ.get("INDEX_DIR", ".codeseek_index")).resolve(),
        max_steps=_get_int("MAX_STEPS", 10),
        max_consecutive_failures=_get_int("MAX_CONSECUTIVE_FAILURES", 3),
        temperature=_get_float("TEMPERATURE", 0.0),
        request_timeout=_get_float("REQUEST_TIMEOUT", 60.0),
        enable_rag=enable_rag,
        test_command=os.environ.get("TEST_COMMAND", "").strip() or "python -m pytest -q",
    )
