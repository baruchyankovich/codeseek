"""Convenience entry point so `uv run python main.py ...` works.

The packaged console script `codeseek` (defined in pyproject.toml) is the primary entry;
this thin wrapper mirrors it for people who prefer running a file. It also makes the
package importable directly from ``src/`` so it works even when the editable install is
unavailable (e.g. a project path with non-ASCII characters breaks CPython's .pth files).
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from codeseek.cli import main

if __name__ == "__main__":
    main()
