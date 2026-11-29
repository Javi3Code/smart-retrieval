# smart-retrieval — Pi plugin

Exposes `smart_search` and `find_related` to Pi / Gentle Shell. It does **not** reimplement retrieval: the
pieces live in `src/`, and this plugin decides how the capability is reached and how it is configured.

## Settings

Copy `settings.example.json` to `~/.pi/agent/smart-retrieval.json` and edit. Never put an API key in it — the
key belongs in the environment (`NAN_API_KEY`), and a key field is rejected outright.

| Setting | Default | Effect |
| :--- | :--- | :--- |
| `enabled` | `true` | master switch; `false` registers nothing at all |
| `transport` | `"native"` | `native` = two Pi tools; `mcp` = one MCP server. **Never both** |
| `provider` | `"auto"` | `auto` / `nan` / `keyword` / `openai` |
| `fusion` | `"weighted"` | `weighted` / `rrf` / `gated` — the three measured in the ablation |
| `rerankDepth` | `20` | how many first-stage candidates reach the reranker |
| `topK` | `10` | results returned |
| `cachePath` | `null` | `null` keeps vectors in memory; a path persists them |
| `engramDb` | `"~/.engram/engram.db"` | read-only candidate source |
| `useEngramCandidates` | `true` | `false` means only caller-supplied candidates are ranked |
| `timeoutSeconds` | `30` | per-request timeout |
| `maxRetries` | `2` | bounded retries on 429 / 5xx |
| `reviewMode` | `null` | **ignored by design** — see below |

## Why `transport` exists

Registering both routes exposes the same capability twice (`smart_search` and
`mcp__smart_retrieval__smart_search`), and the model then calls whichever it notices first. Pick one:

- `native` — the tools appear like built-ins. Good default.
- `mcp` — one stdio server, visible as `mcp__smart_retrieval__*`. Good when you also want `/mcp` inspection.

`enabled: false` is the clean way to turn the plugin off without uninstalling: nothing is registered and one line
says so.

## Why `reviewMode` is a no-op

The native review switch (receipt-driven development) is owned by `gentle-ai` and toggled from the desktop app —
the **Review on/off chip beside the permissions chip**, with default / this-repository / machine-wide scope. Its
state lives in provider-owned `review-mode/` directories, not in a user-editable config. A plugin that wrote
there would be inventing state, so this setting is accepted, ignored, and said out loud at load.

## Install

```bash
cp -r pi/smart-retrieval ~/.pi/agent/extensions/smart-retrieval
cp pi/smart-retrieval/settings.example.json ~/.pi/agent/smart-retrieval.json
```

Requires `python3` on PATH and this repository at a stable path (the extension resolves paths relative to its
own location, so a different working directory is fine).

## Verify

```bash
python3 tools/settings_bridge.py ~/.pi/agent/smart-retrieval.json        # prints the env mapping, or an error
python3 tools/settings_bridge.py ~/.pi/agent/smart-retrieval.json \
  --call smart_search --args '{"query":"git worktree"}'                  # one real call, no Pi needed
```

In Pi, the tools appear after the session reloads; `enabled: false` or an invalid settings file logs a clear
message instead of failing silently.
