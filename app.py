"""Streamlit live demo for CodeSeek -- a clickable UI over the same agent.

Run locally:   uv run streamlit run app.py
Deploy free:   push to GitHub, then Streamlit Community Cloud; set the provider API key
               as a secret (e.g. GROQ_API_KEY) in the app settings -- never in code.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a script (robust to non-ASCII project paths).
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st  # noqa: E402

from codeseek.agent import Agent  # noqa: E402
from codeseek.config import ConfigError, load_settings  # noqa: E402

st.set_page_config(page_title="CodeSeek", page_icon="🔎", layout="wide")
st.title("🔎 CodeSeek")
st.caption("Ask questions about a codebase. The agent reads, searches, and reasons in a loop.")


@st.cache_resource(show_spinner="Building the code index...")
def get_agent(provider: str | None, model: str | None, workspace: str):
    """Build the agent once per (provider, model, workspace); the index is cached with it."""
    settings = load_settings(provider=provider or None, model=model or None, workspace=workspace)
    return Agent(settings)


with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Provider", ["(from .env)", "groq", "gemini", "openrouter", "ollama"])
    model = st.text_input("Model override", value="", placeholder="(provider default)")
    workspace = st.text_input("Workspace", value="sample_repo")
    allow_run = st.checkbox("Allow the agent to run tests (run_command)", value=False)
    st.divider()
    st.caption("Secrets come from `.env` / platform secrets, never the UI.")

prov = None if provider == "(from .env)" else provider

try:
    agent = get_agent(prov, model, workspace)
except (ConfigError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

# Human-in-the-loop: the checkbox is the approval gate for run_command in the UI.
agent.ctx.confirm = lambda name, args: allow_run

with st.sidebar:
    st.success(f"{agent.settings.provider_name} / {agent.settings.model}")
    if agent.sync_stats:
        st.caption(agent.sync_stats.summary())

question = st.text_input(
    "Your question", placeholder="e.g. Where is the order total calculated, and is there a bug?"
)

if st.button("Ask", type="primary") and question:
    steps_box = st.container()
    rendered: list[str] = []

    def on_step(record):
        rendered.append(f"**{record.tool_name}**(`{record.tool_args}`) → {record.output_preview}")

    with st.spinner("Thinking..."):
        result = agent.ask(question, on_step=on_step)

    st.subheader("Answer")
    st.markdown(result.answer or "_(no answer)_")
    if result.sources:
        st.caption("Sources consulted: " + ", ".join(result.sources))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LLM steps", result.trace.num_steps)
    c2.metric("Tool calls", result.trace.tool_calls)
    c3.metric("Total tokens", f"{result.trace.usage.total_tokens:,}")
    c4.metric("Latency", f"{result.trace.latency_s:.1f}s")

    with st.expander("Agent trace (every step it took)", expanded=True):
        for i, line in enumerate(rendered, 1):
            st.markdown(f"{i}. {line}")
        if not rendered:
            st.caption("The agent answered directly, with no tool calls.")
