<!-- mcp-name: ai.sovantica/engrava -->

# Engrava MCP

[![CI](https://github.com/sovantica/engrava-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/sovantica/engrava-mcp/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/engrava-mcp.svg)](https://pypi.org/project/engrava-mcp/)
[![Python](https://img.shields.io/pypi/pyversions/engrava-mcp.svg)](https://pypi.org/project/engrava-mcp/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Memory your agent can query, in one SQLite file, for any MCP client over stdio.**

For people who use Claude Code, Cursor, VS Code or another MCP client and are tired of re-explaining their project every session.

Your assistant can store what it learns (preferences, decisions, facts that changed) in one SQLite file on your machine, and search it in later sessions. `engrava-mcp` is the [Model Context Protocol](https://modelcontextprotocol.io) server for [Engrava](https://github.com/sovantica/engrava), the memory library behind it: your client starts it as a local process and talks to it over standard input and output (stdio). More on [engrava.ai](https://engrava.ai/).

## Connect your client

The commands below use `uvx` from [uv](https://docs.astral.sh/uv/), which downloads `engrava-mcp` on first use and runs it, with no separate install step. To use pip instead, see the install step further down.

Connect it to Claude Code, for every project, with one command:

```bash
claude mcp add --scope user engrava -e ENGRAVA_DB_PATH="/absolute/path/to/memory.db" -- uvx engrava-mcp
```

Cursor and Claude Desktop take the same server as an `mcpServers` entry:

```json
{
  "mcpServers": {
    "engrava": {
      "command": "uvx",
      "args": ["engrava-mcp"],
      "env": {
        "ENGRAVA_DB_PATH": "/absolute/path/to/memory.db"
      }
    }
  }
}
```

Replace `/absolute/path/to/memory.db` with a path in a directory that exists and that the server can write; the server creates the file when it first starts.

| Client | File | Put the entry under |
|---|---|---|
| Cursor | `.cursor/mcp.json` in a project, or `~/.cursor/mcp.json` for every project | `"mcpServers"` |
| Claude Desktop | `claude_desktop_config.json` | `"mcpServers"` |
| Windsurf | `~/.codeium/windsurf/mcp_config.json` | `"mcpServers"` |
| VS Code | `.vscode/mcp.json` | `"servers"`, and the entry also needs `"type": "stdio"` |

The documentation marks the Cursor and VS Code setups as untested so far. Other stdio clients, such as Cline and Codex, take the same command, args and env in their own file format.

**Check it works.** Once your client shows the `engrava` server as connected, ask: "Using engrava, store a note that I prefer concise answers, then search your memory for 'concise answers'." The assistant should call a store tool, then a search tool, and find the note.

To install the server instead of running it through `uvx`:

```bash
uv tool install --compile-bytecode engrava-mcp   # recommended for daily use: a persistent install
engrava-mcp                                      # spawned by your MCP client over stdio
```

`pip install engrava-mcp` works too. Then set `command` to `engrava-mcp` and remove `args`; for Claude Code, end the command with `-- engrava-mcp`. If the client cannot find the command, give its absolute path; after `uv tool install`, `uv tool dir --bin` prints the directory. Installing `engrava-mcp` also installs the `engrava` library.

Per-client details: [Client configuration](https://docs.engrava.ai/guides/mcp/#client-configuration).

## What your assistant does on its own

From 0.8.2 the server asks your assistant to search this memory before its first answer in a conversation, and to store the preferences and decisions you state, and facts worth keeping, without waiting to be asked. When a fact changes, it is asked to store a new note and mark the old one as no longer valid; the old note stays readable and can still turn up in a search. It is also asked to prefer this memory to your client's own memory files, such as Claude Code's, so new notes may go here instead. These are instructions to a model, so it can miss one.

- **It can store something you did not want kept.** The instructions say never to store passwords, API keys or other credentials, but the server does not check. Ask "What do you have in the engrava memory about ...?", and ask it to delete what should go. Deleting takes a note out of search, but its text can stay in the file, so change a password that was stored.
- **To use the memory only when you ask,** set `ENGRAVA_MCP_PROACTIVE` to `false` where you set `ENGRAVA_DB_PATH`. For Claude Code, add `-e ENGRAVA_MCP_PROACTIVE=false` before the `--` of the command in [Connect your client](#connect-your-client). If Claude Code already has the server, first remove it, with the scope it was added with (`claude mcp remove --scope user engrava`), then add it again. The server then does not ask your assistant to use the memory by itself, and no longer tells it not to store credentials. Your client, a `CLAUDE.md` or a plugin can still ask for it, and a model can still use the memory on its own.
- **To do that for one project only,** write it in that project's instructions, for example in its `CLAUDE.md`: "Use the engrava memory only when I ask for it." This is an instruction to a model, not a switch. An application can say the same in its own prompt.
- **Read-only mode** (`ENGRAVA_MCP_READ_ONLY`, in the table below) stops storing, not searching.
- **With a remote embedding provider,** `search_memory` sends its search text to that provider, unless vector search is switched off. With `embeddings.auto_embed` on, each stored note is sent there too.

## Search by meaning, read-only mode and other settings

The server finds its store through environment variables:

| Variable | What it does |
|---|---|
| `ENGRAVA_DB_PATH` | Path to a SQLite file. The quickest start. Full-text search, the graph and MindQL `FIND` queries work; search matches words, not meaning. Other forms of a word are not matched: "deploy" does not find a note that says "deploys" or "deployments". The prefix `deploy*` does, and so can search by meaning, which needs an embedding provider. |
| `ENGRAVA_MCP_CONFIG` | Path to an `engrava.yaml`. Needed for search by meaning (an embedding provider), the journal of thought and edge changes (`journal: {enabled: true}`), expiry settings and store-hook extensions. Takes precedence over `ENGRAVA_DB_PATH`. Recommended: give the server the same `engrava.yaml` your application uses. |
| `ENGRAVA_MCP_READ_ONLY` | `1`, `true` or `yes`: the write tools are not offered and the database is opened read-only. For a setup where your application writes and the agent only reads. |
| `ENGRAVA_MCP_PROACTIVE` | `0`, `false` or `no`: the server does not ask your assistant to use the memory by itself. On when not set; a value the server does not know stops the start. |
| `ENGRAVA_MCP_DEBUG` | `1`, `true` or `yes`: when the server cannot open its store, it also prints the path, the full reason and the traceback. |

```yaml
database:
  path: /absolute/path/to/memory.db
embeddings:
  provider: openai-compatible # or: ollama, sentence-transformer, huggingface
  model: text-embedding-3-small
  api_key: ${OPENAI_API_KEY}
```

Three things to know:

- Use absolute paths. A relative path resolves against the server's working directory, which the client chooses, not against the `yaml`'s folder.
- A `${VAR}` value in the `yaml`, such as `${OPENAI_API_KEY}`, is read from the server's own environment, so add that variable to the client's `env` block.
- `embeddings.auto_embed` is off by default. With it off, a thought stored through the server gets no embedding, so search by meaning cannot find it; keyword search still can.

For search by meaning, prefer a provider that runs outside the server process: Ollama (`provider: ollama`) or an OpenAI-compatible endpoint (`provider: openai-compatible`). The default install covers both. A sentence-transformers model inside the server needs the `[local]` extra, which installs PyTorch (the download can exceed 2 GB): `uvx --from "engrava-mcp[local]" engrava-mcp`.

Details: [Pointing the server at a store](https://docs.engrava.ai/guides/mcp/#pointing-the-server-at-a-store), [Read-only mode](https://docs.engrava.ai/guides/mcp/#read-only-mode), [Optional vector search](https://docs.engrava.ai/guides/mcp/#optional-vector-search).

## Your memory file: backup and privacy

The database is an ordinary SQLite file and is not encrypted. With the default settings, SQLite keeps recent changes beside it while a server runs, in side files with the same name plus `-wal` and `-shm`. In both steps below, `memory.db` stands for the name of your own database file. If your configured path is a symbolic link, use the file it points to: the side files stand beside that one.

- **To back up,** close every session that uses the database. Copy `memory.db`, and any of `memory.db-wal`, `memory.db-shm` and `memory.db-journal` that exist, together into a new, empty folder. Restore the same way, into a folder without old side files: one left from an older copy can bring back old data. The newest notes can be in the `-wal` file alone: up to 0.8.1 after an ordinary session, from 0.8.2 still after a read-only session, a killed process or a crash.
- **On Linux and macOS,** with the sessions closed, `chmod 600 /absolute/path/to/memory.db` makes the file readable for your user only. Do the same for any side file that is there; SQLite gives the ones it creates later the same permissions.

## What your agent can do

19 tools, by job:

- Search and read: `search_memory`, `search_keywords`, `get_thought`, `list_memory`, `query_memory` (MindQL `FIND` queries only), `memory_stats`.
- Store and change: `store_thought`, `update_thought`, `delete_thought`.
- Link memories: `link_thoughts`, `get_edges`, `list_edges`, `delete_edge`.
- Mark when a fact stopped being true, without deleting it: `invalidate_thought`, `invalidate_edge`.
- Record the actions a memory led to: `store_action`, `get_actions`, `update_action`.
- Check the journal of thought and edge changes, when the store keeps one: `verify_journal`.

Read-only mode leaves out the nine write tools and `verify_journal`. The server also offers 4 resources (`engrava://thought/{thought_id}`, `engrava://stats`, `engrava://recent`, `engrava://recent/{+scopes}`) and 3 prompts (`summarize_recent_memory`, `find_related`, `reflect_on_topic`).

Arguments and limits: [Tool reference](https://docs.engrava.ai/guides/mcp/#tool-reference), [Resources](https://docs.engrava.ai/guides/mcp/#resources), [Prompts](https://docs.engrava.ai/guides/mcp/#prompts).

## Which package do I want?

| Goal | Install |
|---|---|
| Build on the Engrava Python API (memory DB in your own code) | `pip install engrava` |
| Run Engrava as a memory server for an MCP client | `uvx engrava-mcp` (or `pip install engrava-mcp`) |

There is no third option.

## Upgrading

Each `engrava-mcp X.Y.z` release targets `engrava X.Y`:

| engrava-mcp | Works with engrava |
|---|---|
| `0.5.x` | `>=0.5,<0.6` |
| `0.6.x` | `>=0.6,<0.7` |
| `0.7.x` | `>=0.7,<0.8` |
| `0.8.x` | `>=0.8,<0.9` |

The dependency range is the source of truth, and a normal install picks a compatible `engrava`. If you pin `engrava` yourself, keep it within that range. A new `engrava` minor series with no matching `engrava-mcp` yet is not verified; stay on a supported pair until one ships.

Take a new release with the command for your install route:

| Install route | Command |
|---|---|
| `pip` | `pip install -U --upgrade-strategy eager engrava-mcp` |
| `uv tool install` | `uv tool upgrade engrava-mcp` |
| `uvx` | `uvx --refresh engrava-mcp` |

Not `pip install -U engrava`: it can install an `engrava` outside the range `engrava-mcp` declares. Details: [Upgrading the server](https://docs.engrava.ai/guides/mcp/#upgrading-the-server).

Coming from 0.8.1 or earlier, also when `uvx` took the new version by itself: from 0.8.2 the server asks your assistant to search this memory and store in it without waiting to be asked. Set `ENGRAVA_MCP_PROACTIVE` to `false` if you do not want that (see [What your assistant does on its own](#what-your-assistant-does-on-its-own)).

Coming from 0.7: engrava 0.8 migrates the database to a schema engrava 0.7 cannot open, so back it up first. See [Upgrading from 0.7](https://docs.engrava.ai/guides/mcp/#upgrading-from-07).

Coming from `engrava[mcp]`: since Engrava 0.5 the server lives in this package. `pip install "engrava[mcp]"` does not fail: pip only warns that the extra is unknown and installs bare `engrava` without the server. Install `engrava-mcp` instead. The full checklist: [Upgrade to 0.5](https://docs.engrava.ai/getting-started/upgrade-to-0-5/).

## Questions

Ask in [GitHub Discussions](https://github.com/sovantica/engrava-mcp/discussions). Report bugs as [issues](https://github.com/sovantica/engrava-mcp/issues). We answer within two working days. Full guide: [docs.engrava.ai/guides/mcp](https://docs.engrava.ai/guides/mcp/).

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
