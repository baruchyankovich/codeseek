"""MCP server exposing CodeSeek's read-only tools over the Model Context Protocol.

Function calling is the idea; MCP is the standard that makes it portable: build the tools
once here, and any MCP client (Claude Code, Codex, ...) can use them. Same tool functions
as the agent's own loop -- just published through MCP instead of an OpenAI schema.

The dangerous run_command tool is intentionally NOT exposed: an unattended MCP server has
no human to approve it. Only the four read-only tools are published.

Run it:  uv run python mcp_server.py         (stdio transport)
Point a client at it via .mcp.json (see README).

Note on SDK: in the `mcp` 2.0 SDK the high-level server class is `MCPServer`
(mcp.server.mcpserver); earlier versions called it `FastMCP`. The decorator API
(@server.tool()) and server.run() are the same.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the package importable when run as a script (robust to non-ASCII project paths).
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from codeseek.config import load_settings  # noqa: E402
from codeseek.indexer import CodeIndex  # noqa: E402
from codeseek.tools import ToolContext  # noqa: E402
from codeseek.tools.filesystem import list_files as _list_files  # noqa: E402
from codeseek.tools.filesystem import read_file as _read_file  # noqa: E402
from codeseek.tools.search import grep_search as _grep_search  # noqa: E402
from codeseek.tools.search import semantic_search as _semantic_search  # noqa: E402

# Build a tool context bound to the workspace; the index is best-effort.
_settings = load_settings(require_key=False)
_index = None
try:
    _index = CodeIndex(_settings.workspace, _settings.index_dir)
    _index.sync()
except Exception:  # noqa: BLE001 -- semantic search is optional; grep still works
    _index = None
_ctx = ToolContext(workspace=_settings.workspace, index=_index)

server = MCPServer(
    name="codeseek",
    instructions=f"Read-only tools to explore the repository at {_settings.workspace}.",
)


@server.tool()
def list_files(path: str = ".", glob: str = "*", max_depth: int = 2) -> str:
    """List files and folders in the repository (noise dirs excluded)."""
    return _list_files(_ctx, path=path, glob=glob, max_depth=max_depth)


@server.tool()
def read_file(file_path: str, start_line: int | None = None, end_line: int | None = None) -> str:
    """Read a file's contents (optionally a line range), with line numbers."""
    return _read_file(_ctx, file_path=file_path, start_line=start_line, end_line=end_line)


@server.tool()
def grep_search(regex_pattern: str, path: str = ".") -> str:
    """Search the repository for an exact string / regex. Returns file:line + text."""
    return _grep_search(_ctx, regex_pattern=regex_pattern, path=path)


@server.tool()
def semantic_search(query: str, k: int = 5) -> str:
    """Search the repository by meaning (vector index). Returns ranked pointers."""
    return _semantic_search(_ctx, query=query, k=k)


if __name__ == "__main__":
    server.run()  # stdio transport by default
