# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows a one-way version mirror of [Engrava](https://github.com/sovantica/engrava)
(`engrava-mcp X.Y.z` targets `engrava X.Y`).

Sections from 0.8.0 on are generated from the commit messages by `scripts/release_notes.py`
at release prep; earlier sections were written by hand.

## [0.8.2](https://github.com/sovantica/engrava-mcp/compare/v0.8.1...v0.8.2) (2026-12-24)

### ⚠ BREAKING CHANGES

* **server:** on Linux and macOS, a server started from the command line that gets SIGTERM now
closes its open store before it ends, and normally exits with status 143. It used to end at once,
reported as killed by signal 15; a shell shows 143 for both. A first SIGINT while the server is
already closing the store no longer interrupts that close. A second signal of the same kind ends
the process at once, and a shutdown still running about 10 seconds after the first signal is cut
off.
* **server:** after the update your assistant is asked to search this memory at the start of a
conversation, to store preferences, decisions and facts without being told, and to prefer this
memory to the client's own memory files. Set ENGRAVA_MCP_PROACTIVE=false to go back to the
instructions of 0.8.1. The server does not check what is stored, so a password can end up in the
unencrypted file.

### Added

* **config:** turn the unprompted use of the memory off with ENGRAVA_MCP_PROACTIVE=false ([4343914](https://github.com/sovantica/engrava-mcp/commit/4343914d79a4567f2f10309e627e91c0926024df))
* **server:** ask the assistant to search the memory and to store notes without being told ([4de186e](https://github.com/sovantica/engrava-mcp/commit/4de186e461e9ace0ec3411d8f0968219f37d35ff))

### Fixed

* **server:** close the store on SIGTERM, so the database file holds every note after a session ([c598bc1](https://github.com/sovantica/engrava-mcp/commit/c598bc10aaa339a4b687213ce588b933e63517c7))

## [0.8.1](https://github.com/sovantica/engrava-mcp/compare/v0.8.0...v0.8.1) (2026-12-19)

### Fixed

* **server:** accept the meta argument that mcp 2.4.0 added to prompt registration ([a874049](https://github.com/sovantica/engrava-mcp/commit/a8740492aa589c5eb8be0c22f9abfa4aed7b09a0))
* **server:** start with python -m engrava_mcp.server without Python's runpy warning ([8f5e7d6](https://github.com/sovantica/engrava-mcp/commit/8f5e7d6923c7d7564b436ca9dfe2ded9b20159be))
* **tools:** treat stored metadata too deep to check or encode as a failure, not a crash ([439baa3](https://github.com/sovantica/engrava-mcp/commit/439baa3e008ad80456bf3b2d6042232f38227002))

## [0.8.0](https://github.com/sovantica/engrava-mcp/compare/v0.7.0...v0.8.0) (2026-12-04)

### ⚠ BREAKING CHANGES

* **config:** ENGRAVA_MCP_READ_ONLY, with surrounding whitespace and case ignored, accepts
1, true or yes (read-only) and 0, false, no, an empty value or no variable (read-write). Any
other value now stops the start with exit status 1, where it used to start a read-write server.
In Python, build_server() and resolve_store() without read_only raise StoreResolutionError for
such a value.
* **tools:** a tool call that sends an argument the tool does not declare is now refused
with an error naming the tool's arguments, where the argument used to be dropped and the call
run without it. Every tool's input schema publishes additionalProperties: false.
* **server:** engrava-mcp now reads its command line. -h, --help, -V and --version print and
exit without serving, and any other argument ends the start with exit status 2, where arguments
used to be ignored. Pass no arguments to start the server; a program that calls main() must
leave sys.argv without arguments.
* **tools:** search_memory given recency_now judges expiry at that instant: a future value can
hide a thought that is live now, and a past value can return one that has since expired. Without
recency_now, expiry is judged on the server's clock as before.
* **tools:** search_memory applies its filters before ranking, so top_k counts matching
thoughts and the same search can return different hits. The filtered block of the response holds
the criteria only; scanned, matched and dropped are removed.
* **tools:** engrava://recent and summarize_recent_memory now pick the thoughts written most
recently (updated_at, ties by descending thought_id) instead of those with the highest cognitive
cycle, so they can return different thoughts.
* **tools:** With access tracking on, a filtered search_memory call no longer records an
extra access for each ranked candidate. An unfiltered search now runs configured retrieval hooks
when it reads the essences of its hits.
* **tools:** Nullable free-text arguments now keep "null" as literal text. It can overwrite
content or an essence, become an identifier, or make search_memory refuse recency_now. For these
arguments, omit the field or send JSON null for the previous behaviour. Enum arguments keep their
existing parsing.
* **tools:** Numeric tool arguments refuse booleans and numeric strings, and boolean tool
arguments accept only true and false. A whole number such as 3.0 still works for an integer, and
a nullable numeric argument still reads "null" as null. New link_thoughts metadata keys must be
nonempty and use only ASCII letters, digits and underscores; edges already stored keep their keys.
* **config:** Read-only mode needs an existing database file at the current schema and refuses
:memory:. It no longer creates or migrates a database or changes its journal mode, so open the
file once in read-write mode for that. A database path that begins with file: now names a literal
file, even where SQLite used to read it as a URI, so give a filesystem path.
* **server:** Started from the command line, the server now handles SIGINT even when its
launcher set that signal to be ignored. A SIGINT ends the server with status 130.
* **deps:** engrava 0.8 is required, and it upgrades the database to a schema that engrava
0.7 cannot open. link_thoughts refuses a link from a thought to itself. Embedding writes refuse a
vector of the wrong width. With extension discovery enabled, an extension that fails to load stops
the store from opening. For a read-write sqlite-vec store, the provider's declared width must
match extensions.vector.dimension. Coming from engrava 0.7.0, remove stray ANDs from flat FIND
conditions and keep WHERE nesting within 256 levels. list_memory, list_edges and get_edges with a
limit now break ties by highest id first. FIND returns the highest id first without ORDER BY and
uses the table's id to break ties with ORDER BY. A limit or offset can therefore select different
rows. See engrava's upgrade guide for its changes to search, deduplication and deletion.

### Added

* **config:** open the database read-only in read-only mode ([77482b4](https://github.com/sovantica/engrava-mcp/commit/77482b4a9ccd30b08d4f8d62b6ebbe2178dfd38b))
* **deps:** support engrava 0.8 ([ad66b58](https://github.com/sovantica/engrava-mcp/commit/ad66b58bd8cf5dc4453bd5d8403af5b268fd701e))
* **server:** answer --help and --version without opening the store ([aaefa29](https://github.com/sovantica/engrava-mcp/commit/aaefa2973fbeb76094caf85ae25828fe263902b7))
* **tools:** add invalidate_thought and invalidate_edge to close a validity window ([eddd3e9](https://github.com/sovantica/engrava-mcp/commit/eddd3e9adaab03464e36ab3a5453254712b33f17))
* **tools:** add store_action, get_actions and update_action for action records ([8cd5942](https://github.com/sovantica/engrava-mcp/commit/8cd5942214afc642b023ede5b5807130f77ef215))
* **tools:** add the essence to each search_memory hit and an include_archived parameter ([7567f04](https://github.com/sovantica/engrava-mcp/commit/7567f042dd24d8b3514a471adff1413c33826680))
* **tools:** add verify_journal to check the journal's integrity ([01b094d](https://github.com/sovantica/engrava-mcp/commit/01b094d8ae7ea5c67ad441f67d8baf320d1e0996))
* **tools:** collapse a ranked search to one row per unit ([f6ffc64](https://github.com/sovantica/engrava-mcp/commit/f6ffc641edc6b0ae2ffcc5c3f7a1b03ccb060b99))
* **tools:** let store_thought give a thought an expiry ([cce9dba](https://github.com/sovantica/engrava-mcp/commit/cce9dba2db1cae496357c61986c4ef50e669cb2d))
* **tools:** make tool arguments strict and publish the limits engrava enforces ([fb94a50](https://github.com/sovantica/engrava-mcp/commit/fb94a50fa356a68fd3398523d1eab32a3500ffa2))
* **tools:** order the recent resource by last write and page query_memory with an offset ([0f8023d](https://github.com/sovantica/engrava-mcp/commit/0f8023dbb5398b761ed6d57ca7e7085f21802ef4))
* **tools:** write and filter thought metadata, visibility and scope ([90bbee6](https://github.com/sovantica/engrava-mcp/commit/90bbee6539ba51d155a2408fc467dea14b992cd0))

### Fixed

* **ci:** check the engrava range at release, and update package metadata and README ([35ea15f](https://github.com/sovantica/engrava-mcp/commit/35ea15f6f2ce8e64ad3910385a4a28e4372947d2))
* **config:** describe the read-only start in the registry manifest and declare ENGRAVA_MCP_DEBUG ([025cec8](https://github.com/sovantica/engrava-mcp/commit/025cec8a7634bd83b20b9e2d2815f2944233929d))
* **config:** keep paths and configured values out of default startup failure messages ([8afd175](https://github.com/sovantica/engrava-mcp/commit/8afd1751e783b42d6d982d4dcee78851b20f645f))
* **config:** make the no-embedding-provider warning best effort ([97b8c15](https://github.com/sovantica/engrava-mcp/commit/97b8c1516f2ec8725d79db2620e42cc0eb114368))
* **config:** say what failed at startup, and name the transitions a status allows ([7c1bbcb](https://github.com/sovantica/engrava-mcp/commit/7c1bbcbc76ccb2365648c8630ba9e8b72ba8da70))
* **config:** stop the start when ENGRAVA_MCP_READ_ONLY holds an unknown value ([687d216](https://github.com/sovantica/engrava-mcp/commit/687d216b45daa7c40909186af9c3b00f27c53de4))
* **server:** answer a schema refusal in this server's own words ([49032ec](https://github.com/sovantica/engrava-mcp/commit/49032ec9f4a2fbdaf158297b1f6699d7a7b5ec4d))
* **server:** exit promptly on Ctrl-C instead of hanging until stdin closes ([a5b7c7a](https://github.com/sovantica/engrava-mcp/commit/a5b7c7a1c6535a395c22c704b75fe78956fd5c0c))
* **server:** stop logging every embedding request, and say what readOnlyHint covers ([d32b89e](https://github.com/sovantica/engrava-mcp/commit/d32b89e6baf532e0e9289cb5c155ca5d738e9280))
* **tools:** describe paging, the read-only open and four more statements as the code behaves ([3289f5a](https://github.com/sovantica/engrava-mcp/commit/3289f5a0fd6d790ed490f46b96013fecc6fff93b))
* **tools:** follow engrava's expiry instant, edge invalidation repeat and fallback line ([e9c881d](https://github.com/sovantica/engrava-mcp/commit/e9c881d7504308db063a9139d46ae540f589c587))
* **tools:** make verify_journal follow the journal's second hash format ([7ee866b](https://github.com/sovantica/engrava-mcp/commit/7ee866b859fdb817e48fe07f5bd01ce5cd13f7ed))
* **tools:** refuse an argument a tool does not declare ([8137953](https://github.com/sovantica/engrava-mcp/commit/813795333ca2a3d377cfa6b2b11660f632437e05))
* **tools:** say only what a read shows after a failed write, and name the missing package ([0240c7d](https://github.com/sovantica/engrava-mcp/commit/0240c7d10a40eaca1216918962e9c2342badbb59))

## [0.7.0]

### Added

- Add an optional `limit` to `get_edges`, returning at most that many edges, the highest-weight ones first.
- Add a `measured` flag to `memory_stats` and `engrava://stats`, which tells zero-filled placeholder metrics (metrics collection off) from a real measurement.
- Log to stderr which configuration route the server is opening the store from, and when the store is ready.

### Changed

- **Breaking:** require the MCP SDK 2.x line (`mcp>=2.2,<3`); the 1.x line is no longer supported.
- Target Engrava 0.7 — now requires `engrava >=0.7,<0.8`.
- Cap `query_memory` at 5000 rows, and refuse a query whose own `LIMIT` is outside 1–5000 when no `limit` argument is passed.
- Make `update_thought` fail with a conflict error, applying nothing, when another write changes or deletes the thought during the update; it is no longer annotated idempotent.
- Declare `anyio`, `aiosqlite` and `pydantic` as direct dependencies instead of relying on other packages to install them.
- Recommend `uv tool install engrava-mcp` for daily use, and an embedding provider outside the server process for MCP deployments.

### Fixed

- Find archived thoughts when searching with `lifecycle_status=ARCHIVED`, which previously returned nothing.
- Keep reads in read-only mode from writing anything of their own, including deferred access-count updates.
- Report this server's own version in the `initialize` handshake instead of the MCP SDK's.
- Return clear tool errors for more library failures; when SQLite reports database contention, `link_thoughts`, `delete_thought` and `delete_edge` say that nothing changed and that a retry is safe.
- Exit at shutdown instead of hanging when closing the database is stuck.
- Stop describing results as newest-first (`list_memory`, `engrava://recent`, `summarize_recent_memory` and others): thoughts and edges written through this server all carry cycle 0, so the order among them is unspecified.
- State in `delete_thought`'s description that the thought's edges, embeddings and action records are deleted with it.
- Correct the README: the journal is available only through `ENGRAVA_MCP_CONFIG`; the `ENGRAVA_DB_PATH` route builds the store with no journal.
- Stop advertising audit verification and action records in the MCP Registry description; this server exposes neither.
- Fix the README's example `engrava.yaml`: `database.path` and `provider: openai-compatible` replace keys that were never loaded.
- Document in the README that a thought this server stores gets an embedding only when `embeddings.auto_embed` is on (off by default), and that without it `update_thought` keeps a thought's existing embedding.
- Document in the README that read-only mode still opens the database read-write, creates it, and upgrades its schema at startup.
- Fix the README's example config to use an absolute database path, and say where `OPENAI_API_KEY` must be set.
- Declare `ENGRAVA_DB_PATH` (required), `ENGRAVA_MCP_CONFIG` and `ENGRAVA_MCP_READ_ONLY` in the registry manifest, so a host that configures this server from the MCP Registry asks for a database path instead of starting a server that exits for lack of one.
- Bug fixes and stability improvements.
- `query_memory` refuses an `OFFSET` beyond SQLite's integer range with a clear message instead of an unexplained error.

## [0.6.0]

### Added

- `get_edges` and `list_edges` tools — read and browse the memory graph's edges: traverse a thought's edges by direction, or filter edges by type, source, or metadata.
- Optional `metadata` on `link_thoughts` — attach JSON fields to an edge that `list_edges` can filter on.
- Optional `recency_now` on `search_memory` — score recency against a caller-supplied timestamp (transaction time).
- Report the Engrava extensions advertised by installed packages at startup on the `ENGRAVA_DB_PATH` launch, which attaches no extension hooks and so leaves a store-hook extension inactive.

### Fixed

- Honour `recency_now` on the `ENGRAVA_DB_PATH` quick-start — recency is now scored against the supplied timestamp there, where the argument was previously accepted and silently ignored.

### Changed

- Target Engrava 0.6 — now requires `engrava >=0.6,<0.7`.
- Point the `Documentation` project URL at the MCP server guide instead of the repository.
- Validate the numeric bounds accepted by the search, list, and query tools — a negative, zero, or excessively large `limit`, `top_k`, or `offset` is now rejected instead of silently returning an unbounded result. Callers that previously passed a value outside the accepted range now get an error.

## [0.5.1]

### Added

- `mcp-name: ai.sovantica/engrava` marker in the README so the MCP Registry can validate PyPI-package ownership and list the server. No functional changes.

## [0.5.0]

First standalone release of the Engrava MCP server.

### Added

- Standalone, runnable MCP server for Engrava — `uvx engrava-mcp` (or `pip install engrava-mcp`).
- 11 tools, 3 resources, and 3 prompts exposed over Engrava's public API via stdio.
- Read-only mode via `ENGRAVA_MCP_READ_ONLY` — write tools are not registered when enabled.
- Store resolution from environment: `ENGRAVA_MCP_CONFIG` (full `engrava.yaml`) or `ENGRAVA_DB_PATH` (bare SQLite quick-start).
- Optional embedding-provider extras (`local`, `hf`, `openai`, `ollama`) mirroring Engrava's own extras.
- Requires `engrava >=0.5,<0.6`, pulled in transitively so `import engrava` is available in the same environment.

### Changed

- Extracted from the former `engrava[mcp]` extra into this standalone package. Install `engrava-mcp` (or `uvx engrava-mcp`) instead of `pip install "engrava[mcp]"`, and update any pinned `engrava[mcp]` requirements to depend on `engrava-mcp`.

[0.7.0]: https://github.com/sovantica/engrava-mcp/releases/tag/v0.7.0
[0.6.0]: https://github.com/sovantica/engrava-mcp/releases/tag/v0.6.0
[0.5.1]: https://github.com/sovantica/engrava-mcp/releases/tag/v0.5.1
[0.5.0]: https://github.com/sovantica/engrava-mcp/releases/tag/v0.5.0
