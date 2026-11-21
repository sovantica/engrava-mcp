<!-- mcp-name: ai.sovantica/engrava -->

# Engrava MCP

[![CI](https://github.com/sovantica/engrava-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/sovantica/engrava-mcp/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/engrava-mcp.svg)](https://pypi.org/project/engrava-mcp/)
[![Python](https://img.shields.io/pypi/pyversions/engrava-mcp.svg)](https://pypi.org/project/engrava-mcp/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**The [Model Context Protocol](https://modelcontextprotocol.io) server for
[Engrava](https://github.com/sovantica/engrava)** — expose an agent memory
database to any MCP client (Claude Desktop, Claude Code, Cursor, Windsurf,
VS Code, …) over stdio.

`engrava-mcp` is a standalone, runnable package that consumes Engrava's public
API. It is the one way to run Engrava as a memory server; the `engrava` library
itself ships no MCP code.

```bash
uv tool install --compile-bytecode engrava-mcp   # recommended for daily use: a persistent install
engrava-mcp                                      # spawned by your MCP client over stdio
```

`uvx engrava-mcp` runs it without an install step, and `pip install engrava-mcp`
works too. `uvx` keeps its environment in a cache. When that cache is cold, the
first start waits for the download; see [Optional providers](#optional-providers)
for the `[local]` extra, where the download is largest.

For the recommended install, `--compile-bytecode` compiles the Python files at
install time: the install takes a little longer and the first start has less to
compile.

Installing `engrava-mcp` pulls in `engrava` transitively, so you also get the
`import engrava` library in the same environment.

Full documentation: [docs.engrava.ai/guides/mcp](https://docs.engrava.ai/guides/mcp/).

## Compatibility

`engrava-mcp` follows Engrava's version: **`engrava-mcp X.Y.z` targets `engrava X.Y`**
and requires `engrava >=X.Y,<X.(Y+1)`. This is a one-way version mirror for legibility —
**not** a lockstep: Engrava releases on its own cadence, and `engrava-mcp` patch releases
are independent.

| engrava-mcp | Works with engrava |
|---|---|
| `0.5.x` | `>=0.5,<0.6` |
| `0.6.x` | `>=0.6,<0.7` |
| `0.7.x` | `>=0.7,<0.8` |
| `0.8.x` | `>=0.8,<0.9` |

The dependency range is the source of truth. Normal installs resolve a compatible
`engrava` automatically; if you pin `engrava` yourself, keep it within that range. If no
matching `engrava-mcp` exists yet for an `engrava` newer than the table's last row, that
pairing is **not yet verified/supported** — not broken; stay on a supported pair until a
matching `engrava-mcp` ships.

## Taking a new engrava release

`engrava-mcp` pins a *range* on `engrava` (the table above), not an exact version, so a new
`engrava` patch release inside that range does not reach an existing install by itself. Each
install route needs its own command:

| Install route | Command |
|---|---|
| `pip` | `pip install -U --upgrade-strategy eager engrava-mcp` |
| `uv tool install` | `uv tool upgrade engrava-mcp` |
| `uvx` | `uvx --refresh engrava-mcp` |

**Not `pip install -U engrava`:** pip does not weigh the requirements of packages already
installed, so that command can take an `engrava` *outside* the range `engrava-mcp` declares,
and `pip check` then reports the conflict. Plain `pip install -U engrava-mcp`, without
`--upgrade-strategy eager`, keeps the old `engrava` too — pip's default strategy upgrades only
what is otherwise unsatisfied, and the already-installed `engrava` still satisfies the range.
`--upgrade-strategy eager` takes the newest `engrava` inside the range instead, and also
refreshes `engrava-mcp` itself and its other dependencies within their own ranges.

After the recommended install above, a bare `uvx engrava-mcp` — refreshed or not — keeps running
that tool install's own environment rather than resolving again; `uv tool upgrade engrava-mcp`
is the command for that route. For plain `uvx` with no prior `uv tool install`, `uvx --refresh
engrava-mcp` is only needed once, while its cached environment is stale; a later plain run
reuses what the refresh resolved. Run with no store configured (neither `ENGRAVA_DB_PATH` nor
`ENGRAVA_MCP_CONFIG` set), a bare `uvx --refresh engrava-mcp` exits 1 with a store-resolution
error — the refresh itself has already happened by then, so that exit code is not a sign the
upgrade failed.

## Which package do I want?

| Goal | Install |
|---|---|
| Build on the Engrava Python API (memory DB in your own code) | `pip install engrava` |
| Run Engrava as a memory server for an MCP client | `uvx engrava-mcp` (or `pip install engrava-mcp`) |

There is no third option.

## Migrating from `engrava[mcp]`

The server used to ship inside Engrava as the `engrava[mcp]` extra and an
in-`engrava` `engrava-mcp` command. As of Engrava 0.5.0 it lives here instead.

| Before | After |
|---|---|
| `pip install "engrava[mcp]"` | `pip install engrava-mcp` (or `uvx engrava-mcp`) |
| `engrava-mcp` (installed by engrava) | `engrava-mcp` (installed by this package) |
| client `mcp.json`: `"command": "engrava-mcp"` | client `mcp.json`: `"command": "uvx", "args": ["engrava-mcp"]` |

- **Watch out:** `pip install "engrava[mcp]"` against Engrava 0.5 **does not
  fail** — pip ignores the now-unknown extra and quietly installs bare
  `engrava`, so it can look like the server installed when it did not. Install
  `engrava-mcp` instead.
- Update any pinned requirement strings (`engrava[mcp]>=...`) to depend on
  `engrava-mcp`, not just reinstall.
- **Your store configuration is unchanged** — the same `engrava.yaml` / env vars
  work exactly as before (see [Configuration](#configuration)).

## Configuration

The server resolves its store from environment variables, in priority order:

| Variable | Meaning |
|---|---|
| `ENGRAVA_MCP_CONFIG` | Path to an `engrava.yaml`. Built with the full configuration — embedding provider, vector backend, journal, TTL. The thought/edge journal is configured here: set `journal: {enabled: true}` to turn it on. **Recommended.** |
| `ENGRAVA_DB_PATH` | Path to a bare SQLite database file. Use an absolute path: a relative one resolves against the server's working directory, which the client chooses. Zero-config quick-start; no embedding provider is configured, so semantic (vector) search is inert — full-text search, the graph, and MindQL still work. This route builds the store with no journal; use `ENGRAVA_MCP_CONFIG` for that. "Zero-config" means Engrava's default search policy, so `search_memory`'s `recency_now` is honoured on this route too — recency is scored against the timestamp you supply, under Engrava's default search weights. |
| `ENGRAVA_MCP_READ_ONLY` | When set to `1` / `true` / `yes`, the write tools are not registered and the database is opened read-only at the SQLite level (`mode=ro`): the file is never created, its journal mode is not changed, its schema is not migrated, and no read makes a write of its own, including a deferred access-count update a store with access tracking on would otherwise buffer and flush on close. Every tool's `readOnlyHint` annotation is therefore accurate under this mode, on every configuration route. Outside this mode, with access tracking on, a read such as `get_thought` or `search_memory` still buffers that update, so there `readOnlyHint` is approximate: a read never changes what a thought says, but it does change its `access_count` and `last_accessed_at`. A read-only server refuses to start, with a one-line message, when the file does not exist, when the database is behind the schema this Engrava version uses (open it once read-write, then start it read-only: a database that needs a migration is refused, never migrated) or was written by a newer Engrava, when the database is in WAL mode in a directory the server cannot write and no writer holds it open, and for `:memory:`. A database in rollback-journal mode is served from a read-only directory. With the sqlite-vec backend configured, a database whose vector index is not current is searched with NumPy instead, with the same results. |
| `ENGRAVA_MCP_DEBUG` | When set to `1` / `true` / `yes`, a startup failure (a bad `ENGRAVA_DB_PATH`, an invalid `ENGRAVA_MCP_CONFIG`) also prints the path, the full reason and the traceback. By default the one-line failure names the variable and, for a database that cannot be opened, SQLite's reason; it never prints a path or a configuration value, since either can carry a secret. |

**Recommended:** give the MCP server the same `engrava.yaml` your application
uses. The `yaml` is the only place to declare an embedding provider (and its
model / key), which the server needs to embed a *new query* at search time for
semantic search. With only `ENGRAVA_DB_PATH` set, the server emits a startup
warning that semantic search is inert and points you at `ENGRAVA_MCP_CONFIG`.

At search time, the server embeds the query with the provider this `yaml`
declares. Whether this server's writes embed anything is decided by the same
`yaml`'s `embeddings.auto_embed`, which Engrava leaves off by default. With it
off, a thought created through `store_thought` gets no embedding, so
`search_memory`'s vector ranking cannot match it — its keyword ranking still
can — and an `update_thought` leaves whatever embedding the thought already had
as it was, not refreshed. With it on, creating a thought, or changing its
`essence` or `content`, also calls the provider.

### Store-hook extensions need the config path

Engrava extensions that hook the store — anything wired through an
`engrava.yaml`'s `hooks:` section — are attached only on the
`ENGRAVA_MCP_CONFIG` launch. `ENGRAVA_DB_PATH` opens a bare database and carries
no configuration, so it runs with Engrava's default hooks and cannot attach a
store-hook extension. That is deliberate: it is an intentionally minimal
read/write facade.

Installing such an extension and starting with `ENGRAVA_DB_PATH` therefore
leaves its store hooks unattached in this server. When an installed package
advertises any extension, the server emits a startup warning naming it — it
reports what is advertised, not what each one does, since it never loads them
itself — so you can tell the difference between "nothing advertised" and
"advertised but nothing wired it here". If reading the installed-package
metadata raises an ordinary error, the server attempts to log that instead and
carries on starting. Both go through Python's `logging`, so whether and where
they surface is up to your logging configuration. To wire a store hook, launch
with `ENGRAVA_MCP_CONFIG` pointing at an `engrava.yaml` with a `hooks:`
section:

```yaml
hooks:
  class: "my_package.hooks.MyHooks"
```

### Example `engrava.yaml`

```yaml
database:
  path: /absolute/path/to/memory.db
embeddings:
  provider: openai-compatible # or: ollama, sentence-transformer, huggingface
  model: text-embedding-3-small
  api_key: ${OPENAI_API_KEY}
```

A relative `database.path` resolves against the server process's working directory,
which the MCP client chooses, not against the yaml's folder.

## Client setup

Point your MCP client at the server over stdio. The portable `mcpServers` shape below is read
by Claude Desktop, Cursor, and a workspace `.mcp.json`:

```json
{
  "mcpServers": {
    "engrava": {
      "command": "engrava-mcp",
      "env": {
        "ENGRAVA_MCP_CONFIG": "/absolute/path/to/engrava.yaml"
      }
    }
  }
}
```

VS Code is different: `.vscode/mcp.json` (or the profile-level `mcp.json`) holds a top-level
`servers` object instead of `mcpServers`, and each entry needs a `"type": "stdio"` field, which
VS Code's MCP configuration reference marks as required:

```json
{
  "servers": {
    "engrava": {
      "type": "stdio",
      "command": "engrava-mcp",
      "env": {
        "ENGRAVA_MCP_CONFIG": "/absolute/path/to/engrava.yaml"
      }
    }
  }
}
```

A `${VAR}` value in the `engrava.yaml`, such as `${OPENAI_API_KEY}`, is read from the
server's own environment, so add that variable to the same `env` block, unless the
client is known to pass its own environment through.

This assumes the recommended install above. If your client cannot find the
command, give its absolute path; `uv tool dir --bin` prints the directory.
Without an install, use `"command": "uvx", "args": ["engrava-mcp"]`.

Use `ENGRAVA_DB_PATH` instead of `ENGRAVA_MCP_CONFIG` for the zero-config
quick-start, and add `"ENGRAVA_MCP_READ_ONLY": "1"` for an app-writes /
agent-reads deployment.

### Running without uvx

```bash
engrava-mcp                  # console script
python -m engrava_mcp        # module run
python -m engrava_mcp.server # module run (server module directly)
```

## Optional providers

For an MCP deployment, prefer an embedding provider that runs outside the
server process: Ollama (`provider: ollama`) or an OpenAI-compatible endpoint
(`provider: openai-compatible`). The default install already covers both, and
the server then loads no embedding model itself.

The default install supports the vector backend and HTTP-based embedding
providers (OpenAI / Ollama) once configured in the `yaml`. Heavier providers are
opt-in extras that mirror Engrava's own extras:

```bash
uvx --from "engrava-mcp[local]"  engrava-mcp   # sentence-transformers (local model)
uvx --from "engrava-mcp[hf]"     engrava-mcp   # HuggingFace Inference API
uvx --from "engrava-mcp[openai]" engrava-mcp   # OpenAI-compatible embeddings deps
uvx --from "engrava-mcp[ollama]" engrava-mcp   # Ollama embeddings deps
```

`[local]` runs the model inside the server process and installs PyTorch, which
can add several gigabytes. A first start on a cold `uvx` cache waits for that
download; later starts reuse the cache. `uv tool install "engrava-mcp[local]"`
pays the download once, at install time. A model that is not already in the
local model cache is downloaded when it is first loaded.

### CPU-only `[local]` install

Without an NVIDIA GPU, most of that download is wasted: the default PyPI `torch` build on Linux
brings in the NVIDIA CUDA libraries behind it. See
[engrava's configuration guide](https://docs.engrava.ai/guides/configuration/#no-nvidia-gpu-install-the-cpu-only-build)
for the measured sizes. Each route above has its own command for the CPU-only build instead, run
in a fresh environment before `torch` is pulled in any other way:

```bash
# pip, in a fresh virtual environment
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install 'engrava-mcp[local]'

# uv tool install (uv 0.9.19 or newer)
uv tool install "engrava-mcp[local]" --torch-backend cpu

# uvx --from (uv 0.9.19 or newer)
uvx --torch-backend cpu --from "engrava-mcp[local]" engrava-mcp
```

uv marks `--torch-backend` as experimental and may change it without warning, so if that
happens the pip route above still works on any uv version.

With an NVIDIA GPU, skip this and use the plain commands above, or pick the index matching your
GPU and driver from [pytorch.org's install selector](https://pytorch.org/get-started/locally/).

## The surface

- **Tools (19):** `get_thought`, `search_memory`, `search_keywords`,
  `list_memory`, `query_memory`, `memory_stats`, `get_edges`, `list_edges`,
  `get_actions` (read); `store_thought`, `update_thought`, `link_thoughts`,
  `delete_thought`, `delete_edge`, `store_action`, `update_action`,
  `invalidate_thought`, `invalidate_edge` (write, gated by
  `ENGRAVA_MCP_READ_ONLY`); `verify_journal`
  (reads only, but registered with the write tools: not offered in read-only mode).
- **Resources (4):** `engrava://thought/{thought_id}`, `engrava://stats`,
  `engrava://recent`, `engrava://recent/{+scopes}`.
- **Prompts (3):** `summarize_recent_memory`, `find_related`, `reflect_on_topic`.

`query_memory` accepts only MindQL `FIND` queries; raw SQL and every other
command are rejected. It returns at most 5000 rows. A `limit` argument replaces
the query's own `LIMIT`; without one, a `LIMIT` outside 1–5000 is refused. An `offset`
argument likewise replaces the query's own `OFFSET`; the two are never combined, and
with neither the offset is 0. The response carries the `limit` and `offset` actually
executed. Every `FIND` has a total order, with or without an `ORDER BY`, so consecutive
pages of the same query return each matching row once while the matching rows and their
sort values do not change between calls. `valid_now` is resolved on each call, so a query
paged with it can shift when a validity window closes between pages; paging with a fixed
`valid_at '<instant>'` avoids that.
`FIND thoughts` and `FIND edges` also take the temporal predicates
`valid_at '<ISO-8601 timestamp>'` and `valid_now`, which keep the rows whose validity
window covers that moment; `FIND actions` refuses them. For example `FIND thoughts WHERE valid_at '2026-02-01T00:00:00Z'`.

`list_memory` orders thoughts by highest cognitive cycle first and, among thoughts that
share a cycle, by descending `thought_id`. Every thought written through this server
has cycle 0, so they come back in descending `thought_id` order, which says nothing
about when they were written. Consecutive `limit`/`offset` pages return each matching
thought once while no thought is written, changed, deleted or expires between calls; a
thought that expires between two pages shifts the later ones (`include_expired` removes
that case).

`engrava://recent` and the `summarize_recent_memory` prompt order thoughts by when each was
last written or changed, most recent first, and by descending `thought_id` among thoughts
with the same stored time. `update_thought` and `invalidate_thought` bring a thought to
the front; a `store_thought` that `deduplicate` matches to an existing thought leaves
its place unchanged, and so do reads, new edges and new action records.

`store_thought` takes an optional `metadata`: field names, written with letters, digits
and underscores, to JSON scalars or to objects of the same shape, with no lists, and it
cannot hold the key `scope`. It takes an optional `visibility` (`private`, `selective` or
`public`; `selective` when omitted) and an optional `scope`, a name of 1 to 64 characters
of lowercase letters, digits and `_ . : -`, starting with a letter or a digit; without one
the thought is in the default scope. A scope is a label for organising memory, not access
control: nothing stops a call from reading another scope. The response carries `scope`
(`null` for the default scope) and `visibility`. With `deduplicate`, only a thought in the
same scope can be matched. The same content in two scopes is two thoughts. With
`deduplicate`, its metadata and visibility are returned as they are, and the metadata and
visibility you send are ignored too.

`update_thought` also takes `metadata` and `visibility`, and `clear` can name `metadata`.
`metadata` replaces the stored metadata whole. This tool takes no scope argument and keeps
the scope the thought has, so a change or a clear of the metadata leaves the scope in place.

`search_memory` and `list_memory` accept `scopes` (a list of scope names with at least one
item, where `null` names the default scope; leave it out to read every scope),
`metadata_equals` and `metadata_in` (a field path such as `source.kind`, mapped to a value
or to a list of values) and `visibility`. `list_memory` also accepts `provenance_filter`
(`session_id`, `actor_id` or both). Every filter is applied before ranking, so `top_k`
returns up to that many matching thoughts, and without collapse a short list means
fewer matching thoughts ranked; a `search_memory` response with filters
carries a `filtered` block that repeats the filters you sent. One limit: keyword (BM25)
scores are computed over the whole store, so a thought a filter excludes can still change
an included thought's keyword score, and with it which included thoughts are returned and
in what order; it never appears in the results. Every filter is applied before the order,
the limit and the offset, so pages stay full and partition the matching thoughts.
Provenance is an unverified hint recorded by whoever wrote the thought, not an identity
this server checks, and no tool of this server writes it, so on a store written only
through this server provenance_filter matches nothing.

`search_memory` also accepts `collapse_key`, one to 8 metadata paths such as
`source.session`, and `collapse_max_per_unit`, a whole number from 1 to 1000. Set
`collapse_key` to keep only the best-ranked rows of each unit, a unit being the thoughts
that hold the same value at every path of the key, and `collapse_max_per_unit` to keep more
than one row per unit (it needs `collapse_key`). A depth sent without a key is refused. A
path may not start with `scope`; use `scopes` to choose scopes. Collapse runs after every filter, so a
unit's representative is chosen among matching thoughts only, and a response with
`collapse_key` carries a `collapse` block with the key you sent and the depth that ran. A
thought missing any path of the key is its own unit and is never collapsed with another.
Values are compared as SQLite reads them: `true` and `1` are one unit, `"1"` is another, and an
object is compared by the compact JSON text SQLite returns when it extracts it
(insignificant whitespace removed, member order kept), so the same keys in another order
are two units, and an object is one unit with a string equal to that compact text but not
with a string holding the text with spaces. Collapse is not a filter: it never changes
which thoughts are eligible, but setting it widens the candidate pool, which can rescale
the keyword scores and change the order among units, so a collapsed result is not always a
subset of the uncollapsed one in the same order. Collapse fills freed slots only from that
bounded pool, so a collapsed search can return fewer than `top_k` results while more
matching thoughts or distinct units exist.

`list_edges` also accepts `scopes`, which keeps only edges whose two endpoints both exist
and are in one of the listed scopes, and `offset`; the response carries the `limit` and
`offset` that were applied. Every filter is applied before the limit and the offset, so
pages stay full and partition the matching edges.
`engrava://recent/{+scopes}` and the `scopes` argument of `summarize_recent_memory` read
the most recently written or changed thoughts of the scopes you name: scope names, or
`_default` for the default scope, separated by commas, as in `role-a,_default`.
`query_memory` reads every scope: FIND has no scope or metadata predicate, so it reads
every scope; for a scoped read use list_memory (thoughts) or list_edges (edges).
`search_keywords` searches every scope and takes no filter; use search_memory with scopes
for a scoped search.

`get_edges` traverses a thought's edges by direction (`IN` / `OUT` / `BOTH`);
with `limit`, at most that many edges, the highest-weight ones first, and
without it, every edge. `list_edges` browses edges filtered by type, source,
or metadata, ordered by descending `created_cycle` and, among edges that tie, by
descending `edge_id`; every edge written through this server has `created_cycle`
0, so they come back in descending `edge_id` order, which says nothing about
when they were created.

`store_thought` accepts an optional `expires_after_seconds`, a whole number from 1
to 3155760000 (100 years). The response carries `expires_at`, the stored expiry,
or `null` when the thought has none. Leaving `expires_after_seconds` out, or
sending `null`, gives the store's configured default expiry, or no expiry when the
store has none. With `deduplicate`, an existing thought with
the same content may be returned unchanged, its expiry included: the new
`expires_after_seconds` is then ignored, and `expires_at` shows the expiry the
thought has. An expired thought is hidden from `search_memory`, which judges expiry at
its `recency_now` when one is given and otherwise on the server's clock, and, by
default, from `list_memory`, which judges it on the server's clock
(`include_expired` shows it). It is still returned by
`get_thought` and by `query_memory` `FIND`. It stays stored until `delete_thought`
removes it, or until Engrava's cleanup pass acts on it. That pass runs when the
host that operates the server calls it, or automatically on writes when the store's
configuration sets `ttl.check_every_n_operations`. It follows the store's
`ttl.strategy`: `delete` removes the thought; `archive`, the default, keeps it with
`lifecycle_status` `ARCHIVED` and its expiry cleared, so it no longer counts as
expired. No tool of this server runs the cleanup pass.

`verify_journal` takes no arguments and checks the integrity of the journal, the
tamper-evident, hash-chained record of the changes made to the store. It recomputes
each entry's hash over all its stored fields, including its identifier and
timestamp, compares that with the stored hash, and checks each entry's link to the
one before it. An entry changed in any field, text moved from one field into the
next, an entry deleted from the middle or a reordering is found. Entries written
before engrava 0.8.0 verify in the earlier format, which does not cover their
identifiers, timestamps, field boundaries or the exact stored text of their change
(an equal JSON value written differently, or an empty value in place of a missing
one, still verifies); `legacy_entries` counts them. An entry that cannot be read is
reported as `broken` at its sequence. It reads the whole journal, one hash
per entry, so a long journal takes proportionally longer, and it changes nothing. It
reads the entries already recorded, whether or not journaling is switched on now.
The response has `status`: `verified` when every entry checked out, `broken` when
one did not or cannot be read (`first_invalid_sequence` and `error` say where and
why), and `empty` when the journal holds no entries, so nothing was verified;
journaling may be off, as it is when the store comes from `ENGRAVA_DB_PATH`.
`entries_checked` counts the entries read. `not_checked` always lists the limits of
the check: entries removed from the end of the journal, a journal rewritten with
every hash recomputed, what the earlier format does not cover, and entries added
while the check runs. The check covers the entries recorded when it starts; an entry
added while it runs is checked by the next call. The tool is not
offered in read-only mode, because the read-only view has no journal check.

`update_thought` changes only the fields it is given; leaving a field out and
sending `null` both keep what is stored. To remove a thought's `confidence`,
name it in `clear` (`"clear": ["confidence"]`); a value for `confidence` together
with `clear` naming it is refused. The response carries the `confidence` the store
holds after the write.

`invalidate_thought` and `invalidate_edge` close a validity window: they set the
`valid_until` of a thought or an edge to the `valid_until` you give, an ISO-8601
timestamp that is required (a value without an offset is read as UTC). This is not a
delete: the record stays stored and readable, and no other record's validity is
changed (no cascade). A store configured to run its expiry cleanup on writes may run
it during an `invalidate_thought` call, which can remove other expired thoughts and
their edges. An earlier `valid_until` is overwritten, and calling again with the
earlier value sets it back, but a window that was open (no `valid_until`) cannot be
reopened through this server. Calling `invalidate_thought` again with the same value is not a no-op: the
thought's `updated_at` and revision change, and a journal-enabled store appends an
entry. Calling `invalidate_edge` again with the same value changes nothing and appends no
journal entry, so it carries the destructive and idempotent hints;
`invalidate_thought` carries the destructive hint and not the idempotent one. The response carries the record's identifier, `valid_from` and
`valid_until`, in UTC. A `valid_until` earlier than the record's `valid_from` is
refused. Neither tool is offered in read-only mode.

`store_action`, `get_actions` and `update_action` keep action records on a thought: a
record of an action the thought led to, such as a command, a tool call, a message or a
state change. `store_action` takes `source_thought_id`, `action_type` (`CLI_OUTPUT`,
`TOOL_CALL`, `MESSAGE` or `STATE_UPDATE`) and `intent`, and optionally `status` (default
`PLANNED`), `verification_status` (default `PENDING`), `raw_metrics_json` (kept as given,
not parsed or checked) and `action_id` (a UUID4 is generated when it is omitted). It
returns every field of the stored record. A `source_thought_id` that names no thought and
an `action_id` that is already in use are refused, and nothing is created either way.
`get_actions` lists a thought's actions, `limit` and `offset` at a time (`limit` defaults
to 50), ordered by `action_id`, which says nothing about when an action was created and
only keeps pages stable while the thought's actions do not change. A thought with no
actions, and an identifier that names no thought, both give an empty page. `get_actions`
is also offered in read-only mode. `update_action` changes `status`, `verification_status`
or both: give at least one, and omit the other, or send `null`, to leave it unchanged.
`status` follows a state machine: `PLANNED` goes to `EXECUTING` or `BLOCKED`, `EXECUTING`
goes to `CONFIRMED` or `FAILED`, `BLOCKED` goes back to `PLANNED`, and `CONFIRMED` and
`FAILED` are final. Any other change is refused. `verification_status` can be set to any
of its values in any status. Giving an action the values it already holds changes nothing,
so `update_action` carries the idempotent hint. `delete_thought` deletes a thought's
actions with it. `store_action` and `update_action` are not offered in read-only mode.

`link_thoughts` accepts optional edge `metadata`: JSON scalar values under keys of
letters, digits and underscores (`A-Z`, `a-z`, `0-9`, `_`), the keys `list_edges` can
filter on. A key outside that set is refused, and so is the `SUPERSEDES` edge type,
which the store writes itself when one thought replaces another. `memory_stats` and `engrava://stats`
report embedding coverage: how many thoughts that should have an embedding have
one, how many have none, and the recorded model and dimension. `search_memory`
accepts an optional `recency_now` (ISO-8601 timestamp) giving the moment to
measure age against (transaction time); recency takes part in the ranking only
when you pass it. With `recency_now`, search also judges expiry at that instant: a
thought whose expiry falls after it is not excluded by expiry (the other filters,
such as archived exclusion and the window, still apply), and one whose expiry falls
before it is hidden. Without `recency_now`, expiry is judged on the server's clock.

## Development

```bash
pip install -e ".[dev]"
ruff check src/ tests/
ruff format --check src/ tests/
mypy --strict src/
pytest --cov --cov-fail-under=90
```

## License

MIT
