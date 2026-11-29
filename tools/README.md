# Smart Retrieval MCP Server

Standalone MCP server for semantic enhancement of Engram memory search.

## How to run manually
Run the server in your terminal:
`python3 tools/smart_retrieval_mcp.py`

Then pipe JSON-RPC requests via stdin:
`echo '{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}' | python3 tools/smart_retrieval_mcp.py`

## Registration in Pi
Add the following to your `~/.pi/agent/mcp.json`:

```json
{
  "mcpServers": {
    "smart_retrieval": {
      "command": "python3",
      "args": ["/absolute/path/to/tools/smart_retrieval_mcp.py"],
      "env": {
        "NAN_API_KEY": "${NAN_API_KEY}"
      },
      "exposure": "direct",
      "timeout": 120,
      "description": "Semantic search and related-memory discovery over Engram memory."
    }
  }
}
```

The top-level key is `mcpServers`, not `mcp.servers`; Pi reads user-level servers from `~/.pi/agent/mcp.json`
and project servers from `.pi/mcp.json` (project trust required). `${NAN_API_KEY}` is substituted from the
environment by Pi — never paste a real key into the file.

Alternatively, from a shell: `pi mcp add smart_retrieval -- python3 /absolute/path/to/tools/smart_retrieval_mcp.py`.
Tools then appear to the model as `mcp__smart_retrieval__smart_search` and `mcp__smart_retrieval__find_related`.

## Verification
Once registered, check it inside a Pi session using the `/mcp` command.

## Fallback Story
- If `NAN_API_KEY` is missing, it falls back to `KeywordProvider` automatically.
- If `src/sources.py` or the Engram DB is missing, `smart_search` returns an actionable error message instead of failing silently.
