Review the staged changes for CodeSeek and report issues, grouped by severity.

Focus on:
- Correctness: does the agent loop still terminate (both brakes intact)?
- Tools: do all tools return error strings instead of raising? Are descriptions specific
  about *when* to use each tool (no overlap)?
- Secrets: no API keys, tokens, or `.env` contents committed.
- Tests: is there offline coverage for any new loop/index/tool behavior?
- Style: English comments/names; clear, minimal system-prompt changes.

Output a short bulleted list. If everything looks good, say so in one line.
