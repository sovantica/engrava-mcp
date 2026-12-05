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
import sqlite3
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlsplit

import aiosqlite
import pytest
from engrava import open_store

from engrava_mcp.config import DB_PATH_ENV_VAR, resolve_store
from tests.conftest import make_thought
from tests.docs.harness import (
    McpProcess,
    hermetic_env,
    resolve_in_environment,
    run_to_exit,
)
from tests.docs.registry import commands_of, example
from tests.docs.support import (
    READ_TOOLS,
    WRITE_TOOLS,
    adapt_placeholder,
    assert_column,
    assert_introduces,
    assert_same_cell,
    assert_same_row,
    client_environment,
    console_script,
    create_database,
    is_just_before,
    json_fence,
    json_members,
    migration_example,
    thought_count,
    use_documents,
    validate_client_entry,
    with_words,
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
CLIENT_BLOCKS = {
    "R4": ("mcpServers", False),
    "R5": ("servers", True),
    "R11": ("mcpServers", False),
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


@pytest.mark.parametrize("ref", ["R4", "R5"])
def test_client_block_launches_the_server_and_a_write_lands(ref: str, tmp_path: Path) -> None:
    """The documented entry, adapted by one placeholder only, starts a server that stores."""
    entry_json, vscode = _entry_of(ref)
    assert entry_json["command"] == console_script()
    config_variable = example("I15a.config").text
    entry = validate_client_entry(entry_json, vscode=vscode)
    assert set(entry.env) == {config_variable}, f"{ref}: env must hold only {config_variable}"
    placeholder = entry.env[config_variable]
    approved = example(ref).entry.approved[CLIENT_BLOCKS[ref][0]]["engrava"]["env"][config_variable]
    assert placeholder == approved
    assert PurePosixPath(placeholder).is_absolute()

    config = _config_yaml(tmp_path)
    adapted = adapt_placeholder(entry, placeholder, str(config))
    env = client_environment(adapted, tmp_path / "home")
    assert sorted(key for key in env if key.startswith("ENGRAVA_")) == [config_variable]
    command = resolve_in_environment(adapted.command, env)

    with McpProcess([command, *adapted.args], env, tmp_path / "cwd") as process:
        _write_one_thought(process)
        assert process.close() == 0

    assert thought_count(tmp_path / "memory.db") == 1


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


def test_file_name_spans_label_the_block_they_stand_before() -> None:
    """Each file name and root key names the right block, by occurrence and by position.

    The paragraph that introduces each block says which client reads it and how its root object
    relates to the other block's; its complete text is approved, so a sentence that reverses that
    relation, or names another client, fails.
    """
    assert_introduces("R4.intro", "R4")
    assert_introduces("R5.intro", "R5")
    r4_root = next(iter(json_fence(example("R4"))))
    r5_root = next(iter(json_fence(example("R5"))))
    # ref: (the text it must have, the block it stands right before). The contrasted root key
    # stands before the VS Code block but names the other block's key.
    expected = {
        "R5.root.mcp": (r4_root, "R4"),
        "R5.file.mcp": (".mcp.json", "R4"),
        "R5.file.vscode": (".vscode/mcp.json", "R5"),
        "R5.file.profile": ("mcp.json", "R5"),
        "R5.root.servers": (r5_root, "R5"),
        "R5.root.contrast": (r4_root, "R5"),
    }
    for ref, (text, precedes) in expected.items():
        span = example(ref)
        assert span.text == span.entry.approved == text, f"{ref}: {span.text!r} is not {text!r}"
        assert is_just_before(span.item.key, example(precedes).item.key), (
            f"{ref} must stand before {precedes}"
        )
    assert r4_root == "mcpServers"
    assert r5_root == "servers"


def test_a_sentence_that_reverses_the_nesting_or_names_another_client_fails_the_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The introductions are approved whole: reversing a relation or a client is a failure."""
    mutations = [
        ("R5.intro", "instead of `mcpServers`", "inside `mcpServers`"),
        ("R5.intro", "VS Code is different", "VS Code is the same"),
        ("R4.intro", "Claude Desktop", "VS Code"),
        ("R4.intro", "workspace `.mcp.json`", "workspace `.vscode/mcp.json`"),
    ]
    for ref, old, new in mutations:
        changed = with_words("README.md", example(ref).item.key, old, new)
        use_documents(monkeypatch, {"README.md": changed})
        with pytest.raises(AssertionError, match="is not the approved text"):
            test_file_name_spans_label_the_block_they_stand_before()
        monkeypatch.undo()
    test_file_name_spans_label_the_block_they_stand_before()


def test_the_type_member_is_the_one_in_the_vscode_entry() -> None:
    """The inline ``"type": "stdio"`` equals the member of the VS Code entry."""
    members = json_members(example("I18"))
    entry, _vscode = _entry_of("R5")
    assert members == {"type": entry["type"]}


def test_the_migration_table_pairs_each_cell_with_its_header() -> None:
    """Before and After are the headers of their columns, and each example sits in its column."""
    assert example("I11.h1").text == example("I11.h1").entry.approved == "Before"
    assert example("I11.h2").text == example("I11.h2").entry.approved == "After"
    columns = {
        "I11.h1": ("r1c1", "I11.h1"),
        "I11.before.cmd": ("r3c1", "I11.h1"),
        "I11.before.file": ("r4c1", "I11.h1"),
        "I11.before.json": ("r4c1", "I11.h1"),
        "I11.h2": ("r1c2", "I11.h2"),
        "I11.after.cmd": ("r3c2", "I11.h2"),
        "I11.after.file": ("r4c2", "I11.h2"),
        "I11.after.json": ("r4c2", "I11.h2"),
    }
    for ref, (cell, _header) in columns.items():
        assert f"/{cell}" in example(ref).item.key, f"{ref} must stand in cell {cell}"
    for file_ref, json_ref in (
        ("I11.before.file", "I11.before.json"),
        ("I11.after.file", "I11.after.json"),
    ):
        name = example(file_ref)
        assert name.text == name.entry.approved == "mcp.json", f"the file name {file_ref}"
        assert_same_cell(file_ref, json_ref)


def test_the_after_command_is_the_console_script_and_starts_a_server(tmp_path: Path) -> None:
    """``engrava-mcp`` in the After cell is the console script and R6's first command."""
    argv = migration_example("I11.after.cmd").argv
    assert argv == example("R6.c1").argv == [console_script()]
    _answers_initialize_over_a_created_database(argv, tmp_path, "I11.after.cmd")


def test_the_after_json_is_a_valid_client_entry() -> None:
    """The documented uvx entry validates as a client entry (it runs in the install layer)."""
    after = migration_example("I11.after.json")
    members = json_members(after)
    entry = validate_client_entry(members, vscode=False)
    assert [entry.command, *entry.args] == list(after.entry.argv or ())
    assert members == json_members(example("I20"))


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


def test_the_documented_commands_each_answer_initialize(tmp_path: Path) -> None:
    """The three commands of the module-run block resolve in the environment and start a server.

    The commands are the ones the block holds now, taken from the block, so a command changed or
    added there is launched, or fails against its approved argv.
    """
    refs = commands_of("R6")
    assert refs == ["R6.c1", "R6.c2", "R6.c3"], refs
    for ref in refs:
        _answers_initialize_over_a_created_database(example(ref).argv, tmp_path / ref, ref)


def asyncio_run_create(database: Path) -> None:
    """Create a database file ahead of a launch, as a deployment that already has one does."""
    asyncio.run(create_database(database))


def test_the_zero_config_adaptation_swaps_the_variable_and_gates_writes(tmp_path: Path) -> None:
    """Replacing the config variable by the database variable works, and read-only drops writes."""
    new_name = example("I15b.new").text
    old_name = example("I15b.old").text
    entry_json, vscode = _entry_of("R4")
    entry = validate_client_entry(entry_json, vscode=vscode)
    assert old_name in entry.env, f"{old_name} is not in the R4 env {dict(entry.env)}"
    database = tmp_path / "zero-config.db"
    env_members = {key: value for key, value in entry.env.items() if key != old_name}
    env_members[new_name] = str(database)
    adapted = type(entry)(entry.command, entry.args, env_members)

    env = client_environment(adapted, tmp_path / "home")
    command = resolve_in_environment(adapted.command, env)
    with McpProcess([command, *adapted.args], env, tmp_path / "cwd") as process:
        _write_one_thought(process)
        assert set(process.list_tool_names()) >= WRITE_TOOLS
        assert process.close() == 0
    assert thought_count(database) == 1

    read_only = json_members(example("I15.member"))
    assert read_only == {example("I15a.readonly").text: "1"}
    gated = type(entry)(entry.command, entry.args, {**env_members, **read_only})
    env = client_environment(gated, tmp_path / "home-ro")
    with McpProcess([command, *gated.args], env, tmp_path / "cwd-ro") as process:
        assert process.initialize()["serverInfo"]["name"]
        names = set(process.list_tool_names())
        assert process.close() == 0
    assert names == READ_TOOLS
    assert names.isdisjoint(WRITE_TOOLS)


def test_the_read_only_member_gates_writes_on_the_config_file_route(tmp_path: Path) -> None:
    """R4's entry keeps its config variable, gains the documented member, and serves reads only."""
    member = json_members(example("I15.member"))
    read_only_variable = example("I15a.readonly").text
    assert member == {read_only_variable: "1"}
    entry_json, vscode = _entry_of("R4")
    entry = validate_client_entry(entry_json, vscode=vscode)
    config_variable = example("I15a.config").text
    placeholder = entry.env[config_variable]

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


async def test_the_mode_value_is_the_uri_query_the_server_opens_read_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The extracted ``mode=ro`` is exactly the query of the URI a read-only server opens."""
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
    documented = example("I15.mode")
    assert documented.text == documented.entry.approved == "mode=ro"
    assert (
        _query_fields(urlsplit(uris[0]).query) == _query_fields(documented.text) == [("mode", "ro")]
    )


def test_memory_with_read_only_fails_with_the_private_empty_database_message(
    tmp_path: Path,
) -> None:
    """``:memory:`` read-only is refused with the server's message for a private, empty database."""
    env = hermetic_env(
        tmp_path / "home",
        {
            example("I15a.db").text: example("I15.mem").text,
            example("I15a.readonly").text: example("I15.ro.1").text,
        },
    )
    result = run_to_exit([resolve_in_environment("engrava-mcp", env)], env, tmp_path / "cwd")
    assert result.returncode == 1
    assert ":memory: is a private, empty database" in result.stderr


def test_the_configuration_table_labels_its_columns_and_pairs_each_variable_with_its_values() -> (
    None
):
    """Variable and Meaning head their columns, and every value stands in its variable's row."""
    headers = [example("I15a.h1"), example("I15a.h2")]
    assert [found.text for found in headers] == ["Variable", "Meaning"]
    assert [found.entry.approved for found in headers] == ["Variable", "Meaning"]
    for refs in (
        ("I15.ro.1", "I15.ro.true", "I15.ro.yes"),
        ("I15.dbg.1", "I15.dbg.true", "I15.dbg.yes"),
    ):
        assert [example(ref).text for ref in refs] == ["1", "true", "yes"], refs
    assert_column(1, "I15a.h1", "I15a.config", "I15a.db", "I15a.readonly", "I15a.debug")
    assert_column(2, "I15a.h2", "I15.ro.1", "I15.ro.true", "I15.ro.yes", "I15.mode", "I15.mem")
    assert_column(2, "I15.dbg.1", "I15.dbg.true", "I15.dbg.yes", "I14", "I23.get", "I23.search")
    assert_same_row("I15a.readonly", "I15.ro.1", "I15.ro.true", "I15.ro.yes", "I15.mode", "I15.mem")
    assert_same_row("I15a.readonly", "I23.get", "I23.search")
    assert_same_row("I15a.debug", "I15.dbg.1", "I15.dbg.true", "I15.dbg.yes")
    assert_same_row("I15a.config", "I14")
    assert_same_row("I15a.config", "I15a.config.file")
    config_file = example("I15a.config.file")
    assert config_file.text == config_file.entry.approved == "engrava.yaml"
    assert_same_cell("I15a.config.file", "I14")


#: A configuration that turns access tracking on, so a read buffers a count to write at close.
TRACKED_CONFIG = (
    "database:\n  path: {database}\n"
    "extensions:\n  dreaming:\n    enabled: true\n    access_tracking_enabled: true\n"
)

#: The tool each documented read is.
READ_TOOLS_BY_REF = {"I23.get": "get_thought", "I23.search": "search_memory"}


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


@pytest.mark.parametrize("ref", ["I23.get", "I23.search"])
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


def test_a_command_changed_in_the_block_fails_the_launch_that_takes_its_commands_from_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second command of the module-run block replaced by another module must be refused."""
    changed = with_words(
        "README.md", example("R6").item.key, "python -m engrava_mcp", "python -m wrong_module"
    )
    use_documents(monkeypatch, {"README.md": changed})
    with pytest.raises(AssertionError, match=r"R6\.c2: the documented command"):
        test_the_documented_commands_each_answer_initialize(tmp_path)
