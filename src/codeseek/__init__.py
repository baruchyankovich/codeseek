"""CodeSeek -- a fast codebase Q&A agent with an incremental, self-maintaining index.

The public surface is intentionally small: build a client, sync the index, and run
the agent loop. See ``codeseek.loop.run_agent`` for the core ReAct loop.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
