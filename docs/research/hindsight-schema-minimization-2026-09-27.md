# Minimizing the Hindsight tool schemas in llama-server's prompt

Date: 2026-09-27. Scope: the Ornith-1.5-35B production llama-server on the A770 (port 8089), MCP servers from
`/home/svnbjrn/projects/local-models/mcp.json`, Hindsight `hindsight-api` 0.8.2 at `/opt/hindsight` (port 6699).

## Problem, measured

Every chat's first request re-prefills the full tool list. On a cold prompt cache (after each restart) that is
14,207 prompt tokens at ~90 t/s = 157 s before the first token (two samples: 157.4 s, 159.3 s). Warm chats reuse
the prefix via `--cache-prompt`, so this is a per-restart and per-cache-miss cost, not a per-message cost.

Token cost of the advertised tools (`GET /tools` dump, compact JSON, counted with `POST /tokenize`; the chat
template renders them with ~1.24x overhead: 11,442 compact vs ~14.2k rendered):

| server     | tools | tokens (compact) |
|------------|------:|-----------------:|
| hindsight  |    32 |            6,081 |
| playwright |    25 |            3,910 |
| builtin    |     7 |            1,176 |
| fetch      |     1 |              245 |
| total      |    65 |           11,442 |

Hindsight breakdown: descriptions 1,238; parameter blocks 4,227 (parameter descriptions 1,510 of those). Heaviest:
reflect 547, update_bank 470, sync_retain 408, create_mental_model 373, update_mental_model 315, retain 274,
recall 248. Twenty-nine of the 32 tools are admin/CRUD (banks, directives, mental models, documents, operations)
that a chat model never needs and that it has been observed calling unprompted (`get_bank`, `list_mental_models`).

## What Hindsight already provides (read from /opt/hindsight/venv/.../hindsight_api)

1. Per-bank tool allowlist. Bank config field `mcp_enabled_tools` (list or null = all), settable through the bank
   config API, which is on by default (`HINDSIGHT_API_ENABLE_BANK_CONFIG_API`, default true):
   `GET|PATCH|DELETE /v1/default/banks/{bank_id}/config`. Enforced at `tools/list` and at invocation
   (`mcp_tools.py: _apply_bank_tool_filtering`). No hindsight restart. Bank `default` currently has it null.
2. Single-bank MCP endpoint `/mcp/{bank_id}/`. Drops the `bank_id` parameter from every tool and hides the three
   bank-management tools (`create_bank`, `list_banks`, `get_bank_stats`). Measured `tools/list` on
   `/mcp/default/`: 29 tools, 4,717 tokens; retain+recall+reflect = 990 tokens (255/229/507) versus 1,068 on the
   multi-bank root.
3. Global env allowlist `HINDSIGHT_API_MCP_ENABLED_TOOLS=retain,recall,reflect` (`/etc/hindsight/env`). Applied at
   tool registration for both endpoints. Needs a hindsight-api restart and hits every client.
4. MCP extension hook: `HINDSIGHT_API_MCP_EXTENSION=module:Class`, subclass `MCPExtension.register_tools(mcp,
   memory)` (`extensions/mcp.py`). Supported way to add a facade tool with a tight description. The list-time
   filter is by name, so the facade's name must be in the bank allowlist.
5. Tool descriptions are docstrings in `mcp_tools.py`; trimming them means patching the venv (not upgrade-safe)
   or the facade route.

Coupling to watch: the root `/mcp` resolves the bank from the `X-Bank-Id` header, else `HINDSIGHT_MCP_BANK_ID`,
default `default` (`api/mcp.py:450`). Claude Code on this machine (`~/.claude.json`) uses that root URL, so a bank
allowlist on `default` also narrows Claude Code's Hindsight tool list. Claude Code's MCP usage here is
retain/recall/reflect; the hooks (`~/.claude/scripts/hindsight/*.sh`) call REST directly and are unaffected.

## What the fork's MCP client provides

`tools/server/server-mcp.cpp` parses only `command`, `args`, `env`, `cwd`, `timeout_ms` per server. No tool
filter. `tools/list` runs once at warmup ("MCP warmup: '<name>' discovered N tools") and the registry is never
refreshed, so any server-side change needs a llama-server restart to show up.

## Proposal

### Tier 1: config only, do today

Allowlist retain/recall/reflect on bank `default` and move llama-server to the single-bank endpoint.

```
# 1. allowlist (no hindsight restart; verify with the GET)
curl -s -X PATCH http://127.0.0.1:6699/v1/default/banks/default/config \
  -H 'Content-Type: application/json' \
  -d '{"mcp_enabled_tools":["retain","recall","reflect"]}'
curl -s http://127.0.0.1:6699/v1/default/banks/default/config | jq .config.mcp_enabled_tools

# 2. mcp.json, hindsight entry: single-bank endpoint (drops bank_id from every schema)
"args": ["--transport", "streamablehttp", "http://127.0.0.1:6699/mcp/default/"]

# 3. restart llama-server; journal must show:  MCP warmup: 'hindsight' discovered 3 tools
# 4. confirm what the model sees
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:8089/tools \
  | jq '[.[] | .tool | select(startswith("hindsight"))]'

# rollback: PATCH {"mcp_enabled_tools": null} (verify with GET), or DELETE .../config to reset the whole bank config
```

Effect: hindsight 6,081 -> 990 compact tokens (-5,091; about -6,300 rendered). Cold first message drops from
~14.2k to ~7.9k tokens, roughly 157 s -> ~88 s. Side benefit: the lazy tool grammar only admits advertised
functions, so the unprompted `get_bank`/`list_mental_models` calls become impossible rather than merely
discouraged.

Optional decoupling for Claude Code: add `"headers": {"X-Bank-Id": "claude-history"}` to the hindsight entry in
`~/.claude.json`. Its tool list is then filtered by the `claude-history` bank config (null = all tools) and its
calls without `bank_id` land in `claude-history`, which is what the hooks ask for anyway.

### Tier 2: bounded fork change, covers playwright too

Add a per-server `"tools": [...]` allowlist to `server_mcp_server_config` (parse in `parse_cursor_format`, filter
in the warmup loop before the registry insert, log "discovered N tools, N' after allowlist"). About 30 lines in
`server-mcp.{h,cpp}` plus a parse test. Then playwright 25 -> ~6 tools (navigate, snapshot, click, type,
take_screenshot, wait_for): 3,910 -> ~900 tokens. Combined with tier 1 the cold prefix is ~4.1k rendered tokens,
about 46 s.

### Tier 3: facade tool via the MCP extension hook (only if reflect's 507 tokens still hurts)

One tool `memory(op: retain|recall|reflect, text, tags?, budget?)` with a 3-line description, registered through
`HINDSIGHT_API_MCP_EXTENSION`, allowlisted alone on the bank. ~250-300 tokens, saving ~700 compact tokens more
(~9 s cold). Costs a small Python package in the venv and a restart of hindsight-api. Not worth it before tiers
1 and 2 are measured.

### Tier 4: deferred loading (catalog + tool_search + call_tool)

Cache-safe pattern from the earlier note: a fixed 3-tool prefix and on-demand schemas. Only needed if the chat
must reach the admin tools sometimes. Skip unless that need appears.

Recommendation: tier 1 now (reversible, zero code), tier 2 as a small PR on the fork, re-measure the cold first
message after each, stop when it is under ~60 s.

## Not claimed

- Token counts are `/tokenize` on compact JSON of the function definitions; the 1.24x rendering ratio comes from
  one cold sample (14,207 rendered vs 11,442 compact) and was not re-measured after filtering.
- The PATCH body shape (flat `mcp_enabled_tools`) is read from the pydantic model, not executed; the GET verifies
  it. Whether PATCH with null clears the field versus leaving it unset is untested; DELETE resets all bank config
  fields, not just this one.
- `/mcp/default/` was exercised with curl (initialize + tools/list = HTTP 200), not through mcp-proxy 0.12.0.
- Claude Code with a narrowed root `/mcp` list is untested; the hooks were verified to use REST scripts only.
- The ~90 t/s prefill rate is from two cold samples of the 14.2k prefix; shorter prefixes hit the small-batch
  floor and may run relatively slower, so the second estimates are upper bounds on the saving.
- Filtering of extension-registered tools by the bank allowlist is read from code (name match at list time), not
  tested.

## Addendum: Playwright cannot be pruned natively (checked 2026-09-27)

`playwright-mcp` 0.0.82 (`@playwright/mcp`, bundled in `playwright-core/lib/coreBundle.js`) selects tools with

```
browserTools.filter(tool => tool.capability.startsWith("core") || config.capabilities?.includes(tool.capability))
```

so every `core*` tool is always exposed and `--caps` / `PLAYWRIGHT_MCP_CAPS` / the `capabilities` config key can only
add groups (vision, pdf, devtools, network, storage, testing). All 25 tools llama-server sees are core, core-input,
core-navigation or core-tabs. No env var or config key filters by tool name (full `PLAYWRIGHT_MCP_*` list checked).
`--no-webmcp` only concerns page-registered tools. No ready-made filtering shim found on npm or PyPI; mcp-proxy 0.12.0
has no filter either.

Per-tool cost (compact tokens): take_screenshot 316, emulate_media 259, fill_form 233, drop 219, network_request 210,
find 202, run_code_unsafe 188, click 186, type 177, network_requests 176, console_messages 174, evaluate 174,
snapshot 172, drag 164, select_option 143, tabs 135, wait_for 112, hover 105, file_upload 96, handle_dialog 95,
press_key 93, resize 89, navigate 74, navigate_back 63, close 55. Total 3,910.

Keep-sets for a text-only model (screenshots are useless to it):

- A (6): navigate, snapshot, click, type, press_key, wait_for = 814 tokens.
- B (9): A + fill_form, select_option, navigate_back = 1,253 tokens.

Both also remove `run_code_unsafe`, `evaluate`, `network_request` and `file_upload` from what a chat model can reach.

Ways to get there:

1. Fork tier 2 (recommended): per-server `"tools": [...]` in mcp.json. `server_mcp_server_config` gains
   `std::vector<std::string> tools`; `parse_cursor_format` reads the array; the warmup loop drops discovered tools not
   in the set, warns for allowlist names that were not discovered, and logs "discovered N tools, M after allowlist".
   Dispatch (`find_tool`) goes through the registry, so filtered tools are also uncallable via `POST /tools`. Test in
   `tools/server/tests/unit/test_mcp_servers.py` next to `test_mcp_tools_listed_in_tools_endpoint`.
2. Web UI only: the tools panel has per-server and per-tool toggles persisted in that browser's localStorage
   (`ToolsStore`, `isEntryEnabled`); the request builder omits disabled tools, so the prompt shrinks. Browser-local,
   so every client must repeat it and API callers are unaffected.
3. A ~60-line stdio shim between llama-server and playwright-mcp that rewrites `tools/list` and rejects `tools/call`
   for hidden names. Generic, but new code with nothing upstream to lean on; only if the fork change is unwanted.

With hindsight tier 1 and keep-set A the whole tool prefix is ~3.2k compact tokens (~4.0k rendered), about 45 s cold
against 157 s today.
