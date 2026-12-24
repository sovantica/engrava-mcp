"""Bindings for the client configurations, the launch commands and the launch variables.

Every example is read from the document through its registry reference, compared with the
approved form, and only then run: a client entry is validated as a client would, adapted by
replacing its one documented placeholder with a case file, and launched with the documented
``env`` applied over the case's own variables. The assertions read the database the launched
server wrote, not the server's own report.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlsplit

import aiosqlite
import pytest
from engrava import open_store

from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR, resolve_store
from engrava_mcp.provider import (
    DEBUG_ENV_VAR,
    PROACTIVE_ENV_VAR,
    READ_ONLY_ENV_VAR,
    READ_ONLY_TRUTHY_VALUES,
)
from tests.conftest import make_thought
from tests.docs.harness import (
    McpProcess,
    hermetic_env,
    resolve_in_environment,
    run_to_exit,
)
from tests.docs.registry import REPO_ROOT, example
from tests.docs.support import (
    READ_TOOLS,
    WRITE_TOOLS,
    adapt_placeholder,
    assert_column,
    assert_same_cell,
    assert_same_row,
    client_environment,
    console_script,
    create_database,
    json_fence,
    json_members,
    thought_count,
    validate_client_entry,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.integration

#: The spelling each occurrence of the on-values in the configuration table must have, by
#: reference: each of the three spellings the server accepts is used once per variable.
SPELLINGS = {
    "I15.ro.1": "1",
    "I15.ro.true": "true",
    "I15.ro.yes": "yes",
    "I15.dbg.1": "1",
    "I15.dbg.true": "true",
    "I15.dbg.yes": "yes",
}

#: For each client block: its root key and whether it is a VS Code ``servers`` object.
CLIENT_BLOCKS = {"R11": ("mcpServers", False)}

#: The root key each client table row gives, by reference, and whether it is VS Code's.
ROOT_KEYS = {
    "R5.root.cursor": ("mcpServers", False),
    "R5.root.desktop": ("mcpServers", False),
    "R5.root.windsurf": ("mcpServers", False),
    "R5.root.servers": ("servers", True),
}


def _entry_of(ref: str) -> tuple[dict[str, object], bool]:
    """Parse a client block in full and return its one entry and whether it is VS Code's."""
    root, vscode = CLIENT_BLOCKS[ref]
    parsed = json_fence(example(ref))
    assert set(parsed) == {root}, f"{ref}: the sole root key must be {root!r}, got {sorted(parsed)}"
    assert set(parsed[root]) == {"engrava"}, f"{ref}: the sole entry must be 'engrava'"
    return parsed[root]["engrava"], vscode


def _config_yaml(home: Path) -> Path:
    """Write a configuration that names a database of the case's own."""
    path = home / "engrava.yaml"
    path.write_text(f"database:\n  path: {home / 'memory.db'}\n", encoding="utf-8")
    return path


def _write_one_thought(process: McpProcess) -> None:
    """Initialise the server and write one thought through its tool."""
    assert process.initialize()["serverInfo"]["name"]
    result = process.call_tool("store_thought", {"essence": "documented", "content": "documented"})
    assert result.get("isError") is not True, result


@pytest.mark.parametrize("ref", list(ROOT_KEYS))
def test_the_entry_under_each_documented_root_key_launches_the_server_and_a_write_lands(
    ref: str, tmp_path: Path
) -> None:
    """The opening entry placed under the key a client reads starts a server that stores.

    The key is read from its span in the client table. The entry is the one the opening block
    gives, launched through this package's console script with its one placeholder replaced by a
    case file; for VS Code's ``servers`` key it also carries the documented ``type`` member.
    """
    span = example(ref)
    root, vscode = ROOT_KEYS[ref]
    assert span.text == f'"{root}"' == f'"{span.entry.approved}"', f"{ref}: {span.text!r}"
    opening, _ = _entry_of("R11")
    entry_json = {**opening, **json_members(example("I18"))} if vscode else dict(opening)
    parsed = {root: {"engrava": entry_json}}
    entry = validate_client_entry(parsed[root]["engrava"], vscode=vscode)
    assert dict(entry.env) == {DB_PATH_ENV_VAR: example("R11.path").text}

    database = tmp_path / "memory.db"
    adapted = adapt_placeholder(entry, example("R11.path").text, str(database))
    env = client_environment(adapted, tmp_path / "home")
    command = resolve_in_environment(console_script(), env)

    with McpProcess([command, *adapted.args[1:]], env, tmp_path / "cwd") as process:
        _write_one_thought(process)
        assert process.close() == 0

    assert thought_count(database) == 1


def test_the_opening_client_entry_is_the_uvx_launch_on_the_database_variable() -> None:
    """The entry for Cursor and Claude Desktop runs ``uvx engrava-mcp`` with one variable.

    The block is read in full: its one root key is ``mcpServers``, its one entry is ``engrava``,
    and the entry holds ``command``, ``args`` and ``env`` and nothing else. ``env`` holds the
    server's own database variable with the placeholder path that the paragraph below the block
    names.
    """
    entry_json, vscode = _entry_of("R11")
    assert not vscode
    assert set(entry_json) == {"command", "args", "env"}
    entry = validate_client_entry(entry_json, vscode=vscode)
    assert (entry.command, entry.args) == ("uvx", (console_script(),))
    placeholder = example("R11.path")
    assert placeholder.text == placeholder.entry.approved
    assert PurePosixPath(placeholder.text).is_absolute()
    assert dict(entry.env) == {DB_PATH_ENV_VAR: placeholder.text}


def test_the_opening_client_entry_starts_the_server_and_creates_the_database_file(
    tmp_path: Path,
) -> None:
    """The documented env, its placeholder replaced by a case path, starts a server that stores.

    ``uvx engrava-mcp`` runs the console script of this package, so the case runs that console
    script from the test environment with the entry's ``env``, as a client would give it. The
    database file does not exist before the server starts, and the write lands in the file the
    server created.
    """
    entry_json, vscode = _entry_of("R11")
    entry = validate_client_entry(entry_json, vscode=vscode)
    assert (entry.command, entry.args) == ("uvx", (console_script(),))
    placeholder = example("R11.path")
    assert dict(entry.env) == {DB_PATH_ENV_VAR: placeholder.text}

    database = tmp_path / "memory.db"
    assert not database.exists()
    adapted = adapt_placeholder(entry, placeholder.text, str(database))
    env = client_environment(adapted, tmp_path / "home")
    assert sorted(key for key in env if key.startswith("ENGRAVA_")) == [DB_PATH_ENV_VAR]
    command = resolve_in_environment(console_script(), env)

    with McpProcess([command, *entry.args[1:]], env, tmp_path / "cwd") as process:
        _write_one_thought(process)
        assert process.close() == 0

    assert database.is_file()
    assert thought_count(database) == 1


def test_the_type_member_is_the_one_a_vscode_entry_needs() -> None:
    """The inline ``"type": "stdio"`` is the member without which a VS Code entry is refused."""
    members = json_members(example("I18"))
    assert members == {"type": "stdio"}
    opening, _ = _entry_of("R11")
    assert validate_client_entry({**opening, **members}, vscode=True).command == "uvx"
    with pytest.raises(AssertionError, match="needs type"):
        validate_client_entry(opening, vscode=True)


def test_the_installed_command_form_starts_the_server(tmp_path: Path) -> None:
    """``command`` set to the span and no ``args`` starts the console script; so does ``-- <span>``.

    The JSON form is the opening entry with its launch replaced by the documented command. The
    Claude Code form is the one-liner with everything after ``--`` replaced by the documented
    tail; its launch is the same console script.
    """
    command = example("I11.after.cmd")
    assert command.argv == [console_script()]
    instruction = example("I38.after").text
    assert "set `command` to `engrava-mcp` and remove `args`" in instruction
    assert "for Claude Code, end the command with `-- engrava-mcp`" in instruction
    opening, _ = _entry_of("R11")
    assert opening["args"], "the uvx entry has no args to remove"
    form = {"command": command.text, "env": opening["env"]}
    entry = validate_client_entry(form, vscode=False)
    assert entry.args == ()
    database = tmp_path / "json" / "memory.db"
    database.parent.mkdir()
    adapted = adapt_placeholder(entry, example("R11.path").text, str(database))
    env = client_environment(adapted, tmp_path / "home-json")
    with McpProcess(
        [resolve_in_environment(adapted.command, env)], env, tmp_path / "cwd-json"
    ) as process:
        _write_one_thought(process)
        assert process.close() == 0
    assert thought_count(database) == 1

    tail = example("I29.args").text.split()
    assert tail[0] == "--"
    argv = example("R10.c1").argv
    built = [*argv[: argv.index("--")], *tail]
    assert built[built.index("--") + 1 :] == command.argv
    assignment = built[built.index("-e") + 1]
    variable, _, _placeholder = assignment.partition("=")
    claude_database = tmp_path / "claude" / "memory.db"
    claude_database.parent.mkdir()
    env = hermetic_env(tmp_path / "home-claude", {variable: str(claude_database)})
    with McpProcess(
        [resolve_in_environment(built[built.index("--") + 1], env)], env, tmp_path / "cwd-claude"
    ) as process:
        _write_one_thought(process)
        assert process.close() == 0
    assert thought_count(claude_database) == 1


def _answers_initialize_over_a_created_database(argv: list[str], case: Path, label: str) -> None:
    """Start a documented command against a database file made ahead, as a deployment has one."""
    database = case / "memory.db"
    case.mkdir(parents=True, exist_ok=True)
    asyncio_run_create(database)
    env = hermetic_env(case / "home", {example("I15a.db").text: str(database)})
    command = resolve_in_environment(argv[0], env)
    with McpProcess([command, *argv[1:]], env, case / "cwd") as process:
        assert process.initialize()["serverInfo"]["name"], label
        assert process.close() == 0, label


def asyncio_run_create(database: Path) -> None:
    """Create a database file ahead of a launch, as a deployment that already has one does."""
    asyncio.run(create_database(database))


def test_the_opening_entry_serves_writes_and_the_read_only_switch_gates_them(
    tmp_path: Path,
) -> None:
    """The database variable alone serves writes; adding the documented switch drops them."""
    new_name = example("I15b.new").text
    assert new_name == DB_PATH_ENV_VAR
    entry_json, vscode = _entry_of("R11")
    assert example("R5.root.mcp").text == CLIENT_BLOCKS["R11"][0]
    entry = validate_client_entry(entry_json, vscode=vscode)
    database = tmp_path / "zero-config.db"
    env_members = {new_name: str(database)}
    adapted = type(entry)(console_script(), (), env_members)

    env = client_environment(adapted, tmp_path / "home")
    command = resolve_in_environment(adapted.command, env)
    with McpProcess([command], env, tmp_path / "cwd") as process:
        _write_one_thought(process)
        assert set(process.list_tool_names()) >= WRITE_TOOLS
        assert process.close() == 0
    assert thought_count(database) == 1

    read_only = {example("I15a.readonly").text: example("I15.ro.1").text}
    gated = type(entry)(console_script(), (), {**env_members, **read_only})
    env = client_environment(gated, tmp_path / "home-ro")
    with McpProcess([command], env, tmp_path / "cwd-ro") as process:
        assert process.initialize()["serverInfo"]["name"]
        names = set(process.list_tool_names())
        assert process.close() == 0
    assert names == READ_TOOLS
    assert names.isdisjoint(WRITE_TOOLS)


def test_the_read_only_member_gates_writes_on_the_config_file_route(tmp_path: Path) -> None:
    """A config-file entry gains the documented switch and serves reads only."""
    read_only_variable = example("I15a.readonly").text
    member = {read_only_variable: example("I15.ro.1").text}
    config_variable = example("I15a.config").text
    placeholder = "/absolute/path/to/engrava.yaml"
    entry = validate_client_entry(
        {"command": console_script(), "env": {config_variable: placeholder}}, vscode=False
    )

    config = _config_yaml(tmp_path)
    database = tmp_path / "memory.db"
    asyncio_run_seed(database)
    before = database.read_bytes()
    adapted = adapt_placeholder(entry, placeholder, str(config))
    gated = type(entry)(adapted.command, adapted.args, {**adapted.env, **member})
    assert set(gated.env) == {config_variable, read_only_variable}

    env = client_environment(gated, tmp_path / "home")
    command = resolve_in_environment(gated.command, env)
    with McpProcess([command, *gated.args], env, tmp_path / "cwd") as process:
        assert process.initialize()["serverInfo"]["name"]
        names = set(process.list_tool_names())
        assert process.close() == 0
    assert database.read_bytes() == before
    assert names == READ_TOOLS
    assert names.isdisjoint(WRITE_TOOLS)

    # The store is opened read-only too, not only the tools withheld: a configuration that names
    # a file that does not exist is refused at startup and the file is not created.
    absent = tmp_path / "absent.db"
    missing_config = tmp_path / "missing.yaml"
    missing_config.write_text(f"database:\n  path: {absent}\n", encoding="utf-8")
    refused_entry = adapt_placeholder(entry, placeholder, str(missing_config))
    refused = type(entry)(
        refused_entry.command, refused_entry.args, {**refused_entry.env, **member}
    )
    refused_env = client_environment(refused, tmp_path / "home-refused")
    result = run_to_exit(
        [resolve_in_environment(refused.command, refused_env), *refused.args],
        refused_env,
        tmp_path / "cwd-refused",
    )
    assert not absent.exists(), "a read-only server created the database file"
    assert result.returncode == 1, result.stderr
    assert "read-only open never creates one" in result.stderr


def _query_fields(query: str) -> list[tuple[str, str]]:
    """Parse a query string strictly: a bare or blank field is an error, not dropped."""
    return parse_qsl(query, keep_blank_values=True, strict_parsing=True)


@pytest.mark.parametrize("ref", ["I15.ro.1", "I15.ro.true", "I15.ro.yes"])
def test_each_read_only_value_removes_the_write_tools_and_leaves_the_file_alone(
    ref: str, tmp_path: Path
) -> None:
    """Each documented read-only value gates the writes; unset, the control keeps them."""
    variable = example("I15a.readonly").text
    value = example(ref).text
    assert value == example(ref).entry.approved == SPELLINGS[ref], f"{ref}: {value!r}"
    database = tmp_path / "memory.db"
    asyncio_run_seed(database)
    before = database.read_bytes()

    env = hermetic_env(tmp_path / "home", {example("I15a.db").text: str(database), variable: value})
    with McpProcess([resolve_in_environment("engrava-mcp", env)], env, tmp_path / "cwd") as process:
        assert process.initialize()["serverInfo"]["name"]
        names = set(process.list_tool_names())
        assert process.close() == 0
    assert database.read_bytes() == before
    assert names == READ_TOOLS

    control_env = hermetic_env(tmp_path / "home-rw", {example("I15a.db").text: str(database)})
    command = resolve_in_environment("engrava-mcp", control_env)
    with McpProcess([command], control_env, tmp_path / "cwd-rw") as process:
        assert process.initialize()["serverInfo"]["name"]
        control = set(process.list_tool_names())
        assert process.close() == 0
    assert control == READ_TOOLS | WRITE_TOOLS


def asyncio_run_seed(database: Path) -> None:
    """Create a database holding one thought."""

    async def _seed() -> None:
        async with open_store(database) as store:
            await store.create_thought(make_thought("seed", essence="seed", content="seed"))

    asyncio.run(_seed())


def _corrupt_the_header(database: Path) -> None:
    """Overwrite the first bytes of a database file, so that SQLite refuses to open it."""
    content = bytearray(database.read_bytes())
    content[:64] = b"X" * 64
    database.write_bytes(bytes(content))


@pytest.mark.parametrize("ref", ["I15.dbg.1", "I15.dbg.true", "I15.dbg.yes"])
def test_each_debug_value_adds_the_path_and_the_traceback_to_a_startup_failure(
    ref: str, tmp_path: Path
) -> None:
    """With a documented debug value a startup failure names the path and carries a traceback.

    The database exists before the server starts, as a deployment's does, and its header is
    overwritten, so the failure is the same deterministic one for every spelling and for the
    control that does not set the variable, all run against that one file.
    """
    variable = example("I15a.debug").text
    database_variable = example("I15a.db").text
    value = example(ref).text
    assert value == example(ref).entry.approved == SPELLINGS[ref], f"{ref}: {value!r}"
    database = tmp_path / "memory.db"
    asyncio_run_create(database)
    _corrupt_the_header(database)
    bad_path = str(database)

    def run(extra: dict[str, str]) -> str:
        assert database.is_file(), "the case runs against a database made before the server starts"
        env = hermetic_env(tmp_path / "home", {database_variable: bad_path, **extra})
        result = run_to_exit([resolve_in_environment("engrava-mcp", env)], env, tmp_path / "cwd")
        assert result.returncode == 1, result.stderr
        return result.stderr

    debug = run({variable: example(ref).text})
    assert bad_path in debug
    assert "Traceback" in debug
    assert "file is not a database" in debug
    control = run({})
    assert bad_path not in control
    assert "Traceback" not in control
    assert database_variable in control


async def test_the_read_only_cell_says_the_database_is_opened_read_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the documented value a server opens its database through a ``mode=ro`` URI."""
    cell = example("I15.ro.1.cell")
    assert "the database is opened read-only" in cell.text
    database = tmp_path / "memory.db"
    await create_database(database)
    opened: list[str] = []
    real_connect = aiosqlite.connect

    def recording_connect(target: str | Path, *args: object, **kwargs: object) -> object:
        opened.append(str(target))
        return real_connect(target, *args, **kwargs)  # type: ignore[arg-type]  # forwarded as given

    monkeypatch.setattr(aiosqlite, "connect", recording_connect)
    monkeypatch.setenv(example("I15a.db").text, str(database))
    monkeypatch.delenv(example("I15a.config").text, raising=False)
    monkeypatch.setenv(example("I15a.readonly").text, example("I15.ro.1").text)
    resolved = await resolve_store()
    await resolved.aclose()

    uris = [target for target in opened if target.startswith("file:")]
    assert len(uris) == 1, opened
    assert _query_fields(urlsplit(uris[0]).query) == [("mode", "ro")]


#: The variable of each row of the configuration table.
VARIABLE_REFS = ("I15a.config", "I15a.db", "I15a.readonly", "I15a.proactive", "I15a.debug")

#: The documented values that turn the unprompted use of the memory off.
PROACTIVE_OFF_REFS = ("I15.pro.0", "I15.pro.false", "I15.pro.no")


def test_the_configuration_table_labels_its_columns_and_pairs_each_variable_with_its_values() -> (
    None
):
    """Variable and What it does head their columns; every value stands in its variable's row.

    The five names are the constants the server reads and the environment variables ``server.json``
    declares; the spellings of each switch, as a set, are the ones the server accepts.
    """
    headers = [example("I15a.h1"), example("I15a.h2")]
    assert [found.text for found in headers] == ["Variable", "What it does"]
    assert [found.entry.approved for found in headers] == ["Variable", "What it does"]
    names = {example(ref).text for ref in VARIABLE_REFS}
    assert names == {
        CONFIG_ENV_VAR,
        DB_PATH_ENV_VAR,
        READ_ONLY_ENV_VAR,
        PROACTIVE_ENV_VAR,
        DEBUG_ENV_VAR,
    }
    declared = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    server_json = {
        variable["name"]
        for package in declared["packages"]
        for variable in package.get("environmentVariables", [])
    }
    assert names == server_json
    for refs in (
        ("I15.ro.1", "I15.ro.true", "I15.ro.yes"),
        ("I15.dbg.1", "I15.dbg.true", "I15.dbg.yes"),
    ):
        spellings = [example(ref).text for ref in refs]
        assert spellings == ["1", "true", "yes"], refs
        assert set(spellings) == READ_ONLY_TRUTHY_VALUES, refs
    off = [example(ref).text for ref in PROACTIVE_OFF_REFS]
    assert off == ["0", "false", "no"]
    assert_column(1, "I15a.h1", *VARIABLE_REFS)
    assert_column(2, "I15a.h2", "I15.ro.1", "I15.ro.true", "I15.ro.yes", "I15.dbg.1", "I14")
    assert_column(2, "I15a.h2", *PROACTIVE_OFF_REFS)
    assert_column(2, "I15.dbg.true", "I15.dbg.yes", "I15a.config.file", "I15b.new")
    assert_same_row("I15a.readonly", "I15.ro.1", "I15.ro.true", "I15.ro.yes")
    assert_same_row("I15a.proactive", *PROACTIVE_OFF_REFS)
    assert_same_row("I15a.debug", "I15.dbg.1", "I15.dbg.true", "I15.dbg.yes")
    assert_same_row("I15a.config", "I14", "I15a.config.file", "I15b.new")
    config_file = example("I15a.config.file")
    assert config_file.text == config_file.entry.approved == "engrava.yaml"
    assert_same_cell("I15a.config.file", "I14", "I15b.new")
    assert example("I15b.new").text == DB_PATH_ENV_VAR


#: A configuration that turns access tracking on, so a read buffers a count to write at close.
TRACKED_CONFIG = (
    "database:\n  path: {database}\n"
    "extensions:\n  dreaming:\n    enabled: true\n    access_tracking_enabled: true\n"
)

#: The tool each documented read is.
READ_TOOLS_BY_REF = {"I23.get": "get_thought", "I24.tool.search": "search_memory"}


def _persisted_access_counts(database: Path) -> dict[str, int]:
    """Read every thought's persisted ``access_count`` from the file, without writing."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT thought_id, access_count FROM thought").fetchall()
    finally:
        connection.close()
    return {str(thought_id): int(count) for thought_id, count in rows}


@contextlib.contextmanager
def _session(tmp_path: Path, name: str, config: Path, *, read_only: bool) -> Iterator[McpProcess]:
    """Run the server on a configuration file; leaving the block ends it as a client would."""
    variables = {example("I15a.config").text: str(config)}
    if read_only:
        variables[example("I15a.readonly").text] = example("I15.ro.1").text
    env = hermetic_env(tmp_path / f"home-{name}", variables)
    command = resolve_in_environment("engrava-mcp", env)
    with McpProcess([command], env, tmp_path / f"cwd-{name}") as server:
        assert server.initialize()["serverInfo"]["name"]
        yield server
        assert server.close() == 0, server.stderr_text


@pytest.mark.parametrize("ref", ["I23.get", "I24.tool.search"])
def test_each_documented_read_raises_the_persisted_access_count_when_the_server_closes(
    ref: str, tmp_path: Path
) -> None:
    """A tracked read-write server writes the count when it closes; a read-only one writes none."""
    tool = example(ref)
    assert tool.text == tool.entry.approved == READ_TOOLS_BY_REF[ref]
    database = tmp_path / "memory.db"
    config = tmp_path / "engrava.yaml"
    config.write_text(TRACKED_CONFIG.format(database=database), encoding="utf-8")

    with _session(tmp_path, "seed", config, read_only=False) as server:
        stored = [
            server.call_tool("store_thought", {"essence": word, "content": word})
            for word in ("tracked", "untouched")
        ]
    target, other = (result["structuredContent"]["thought"]["thought_id"] for result in stored)
    assert _persisted_access_counts(database) == {target: 0, other: 0}

    arguments = {"thought_id": target} if tool.text == "get_thought" else {"query_text": "tracked"}
    with _session(tmp_path, "tracked", config, read_only=False) as server:
        assert server.call_tool(tool.text, arguments).get("isError") is not True
    assert _persisted_access_counts(database) == {target: 1, other: 0}

    with _session(tmp_path, "read-only", config, read_only=True) as server:
        assert server.call_tool(tool.text, arguments).get("isError") is not True
    assert _persisted_access_counts(database) == {target: 1, other: 0}
