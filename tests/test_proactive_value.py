"""One variable selects whether the server asks an assistant to use the memory by itself.

With ``ENGRAVA_MCP_PROACTIVE`` unset, empty, ``1``, ``true`` or ``yes`` the instructions and the
tool descriptions ask for it; with ``0``, ``false`` or ``no`` the server sends the texts of release
0.8.1, which do not.  Surrounding whitespace and case are ignored, and any other value stops the
start: a typing mistake must not leave the server asking for what the user turned off.

* the **texts** cases launch the server and compare what it sends with files recorded from two
  built wheels, on and off, read-write and read-only;
* the **values** cases build a server under each value, or read the error ``build_server`` raises;
* the **command** cases run ``main`` and the three launch commands with a refused value: one line,
  status 1, nothing on standard output, nothing created and no configured file opened;
* the **behaviour** cases show that the setting changes texts only.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import aiosqlite
import pytest
from engrava import open_store
from mcp.server.mcpserver import MCPServer

from engrava_mcp import server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR, StoreResolutionError
from engrava_mcp.provider import (
    DEBUG_ENV_VAR,
    PROACTIVE_ENV_VAR,
    READ_ONLY_ENV_VAR,
    StoreProvider,
)
from tests.docs.harness import McpProcess, hermetic_env, run_to_exit
from tests.inprocess_client import connect_client
from tests.test_command_line import (
    LAUNCH_ENTRIES,
    launch_command,
    prepare_route,
    run_watched,
    run_with_open_stdin,
)

if TYPE_CHECKING:
    from collections.abc import Callable

#: What the server sent over stdio, by setting and mode: ``instructions.txt`` as received and
#: ``tools.json``, the whole ``tools/list`` answer with sorted keys and no spaces.
#:
#: ``proactive_off`` was recorded from the wheel of release 0.8.1 on PyPI, sha256
#: 9f6fef32e7b0a6162e1b7b7dbd976416d2e99834f921ed47dea6d59814104c2e.  ``proactive_on`` was
#: recorded from a wheel built before this setting existed, sha256
#: cefab1f8b1b1357fc51ff2dd2113bf0d271d55c67a4d2a0e6136d7225cbee3ee.  Neither is recorded from
#: the code under test, so do not regenerate them from it.
SERVED_TEXTS = Path(__file__).parent / "data" / "served_texts"

#: What a refused value is told, as ``build_server`` raises it.
REFUSAL = (
    "ENGRAVA_MCP_PROACTIVE is set to a value it does not accept. Set it to 0, false or no so that "
    "the server does not ask the assistant to use the memory by itself, or to 1, true or yes, or "
    "leave it empty, so that it asks."
)

#: The line the command writes to standard error: the program name, then the same words.
COMMAND_LINE = f"engrava-mcp: {REFUSAL}"

#: How the line, and the error, start when the read-only value is refused.
READ_ONLY_REFUSAL_START = "ENGRAVA_MCP_READ_ONLY is set to a value it does not accept. "

#: Values that turn the setting on: empty, whitespace only and the three words.
ON_VALUES = ["", "  ", "1", "true", "yes", "TRUE", " Yes "]

#: Values that turn it off.
OFF_VALUES = ["0", "false", "no", "FALSE", " No "]

#: Values that are not understood.
REFUSED_VALUES = ["on", "off", "maybe", "2", "disabled", "n", "f"]

#: The variable, or none, for each recorded setting.
SETTINGS = [
    pytest.param({}, "proactive_on", id="unset"),
    pytest.param({PROACTIVE_ENV_VAR: "true"}, "proactive_on", id="on"),
    pytest.param({PROACTIVE_ENV_VAR: "false"}, "proactive_off", id="off"),
]

#: The read-only variable for each recorded mode.
MODES = [
    pytest.param({}, "read_write", id="read-write"),
    pytest.param({READ_ONLY_ENV_VAR: "1"}, "read_only", id="read-only"),
]


@pytest.fixture(autouse=True)
def database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Start every case with no switch set and a database path in an empty directory."""
    for name in (PROACTIVE_ENV_VAR, READ_ONLY_ENV_VAR, DEBUG_ENV_VAR, CONFIG_ENV_VAR):
        monkeypatch.delenv(name, raising=False)
    directory = tmp_path / "store"
    directory.mkdir()
    path = directory / "memory.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(path))
    return path


def _recorded(setting: str, mode: str) -> tuple[str, str]:
    """The recorded instructions and tool list of one setting in one mode."""
    directory = SERVED_TEXTS / setting / mode
    return (
        (directory / "instructions.txt").read_text(encoding="utf-8"),
        (directory / "tools.json").read_text(encoding="utf-8"),
    )


def _recorded_descriptions(setting: str) -> dict[str, str]:
    """The recorded read-write tool descriptions of one setting, by tool name."""
    tools = json.loads(_recorded(setting, "read_write")[1])
    return {tool["name"]: tool["description"] for tool in tools}


async def _described(built: MCPServer) -> dict[str, str | None]:
    """The description of every tool a server registers, by tool name."""
    return {tool.name: tool.description for tool in await built.list_tools()}


async def _assert_texts(built: MCPServer, setting: str) -> None:
    """Check that a read-write server has the instructions and descriptions of ``setting``."""
    assert built.instructions == _recorded(setting, "read_write")[0]
    assert await _described(built) == _recorded_descriptions(setting)


async def _sdk_output_titles(names: list[str]) -> dict[str, dict[str, object]]:
    """The ``title`` the installed MCP SDK gives the output schema of each tool, if any.

    Read from a plain server of the SDK whose functions have the names and the return type of
    this server's tools and do nothing else.
    """
    plain = MCPServer("plain")
    for name in names:

        async def tool() -> dict[str, Any]:
            return {}

        tool.__name__ = name
        plain.tool(name=name)(tool)
    titles: dict[str, dict[str, object]] = {}
    for listed in await plain.list_tools():
        schema = listed.output_schema
        assert schema is not None
        titles[listed.name] = {"title": schema["title"]} if "title" in schema else {}
    for name, title in titles.items():
        assert title in ({}, {"title": f"{name}DictOutput"}), name
    return titles


def _digest(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def _create(path: Path) -> None:
    """Create an empty database."""
    async with open_store(path):
        pass


@pytest.mark.integration
class TestTheTextsOverTheWire:
    """A launched server sends exactly the recorded texts."""

    @pytest.mark.parametrize(("extra", "mode"), MODES)
    @pytest.mark.parametrize(("chosen", "setting"), SETTINGS)
    async def test_the_instructions_and_the_tool_list_are_the_recorded_ones(
        self,
        database: Path,
        chosen: dict[str, str],
        setting: str,
        extra: dict[str, str],
        mode: str,
    ) -> None:
        await _create(database)
        tmp_path = database.parent.parent
        env = hermetic_env(tmp_path / "home", {DB_PATH_ENV_VAR: str(database), **extra, **chosen})

        with McpProcess(launch_command("console-script"), env, tmp_path / "cwd") as client:
            instructions = client.initialize()["instructions"]
            tools = client.request("tools/list")["result"]["tools"]

        generated = await _sdk_output_titles([tool["name"] for tool in tools])
        for tool in tools:
            # The oldest supported MCP SDK adds a title of its own here; the recorded texts,
            # taken with a newer one, have none.  Only the title this SDK generates is dropped.
            schema = tool["outputSchema"]
            title = {"title": schema.pop("title")} if "title" in schema else {}
            assert title == generated[tool["name"]]
        listed = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert (instructions, listed) == _recorded(setting, mode)

    @pytest.mark.parametrize(("extra", "mode"), MODES)
    async def test_the_resources_and_the_prompts_are_the_same_on_and_off(
        self, tmp_path: Path, database: Path, extra: dict[str, str], mode: str
    ) -> None:
        await _create(database)
        answers = []
        for value in ("true", "false"):
            env = hermetic_env(
                tmp_path / "home",
                {DB_PATH_ENV_VAR: str(database), **extra, PROACTIVE_ENV_VAR: value},
            )
            with McpProcess(launch_command("console-script"), env, tmp_path / value) as client:
                client.initialize()
                answers.append(
                    [
                        client.request(method)["result"]
                        for method in ("resources/list", "resources/templates/list", "prompts/list")
                    ]
                )

        assert answers[0] == answers[1], mode
        assert [len(next(iter(_lists(answer)))) for answer in answers[0]] == [2, 2, 3]


def _lists(answer: dict[str, Any]) -> list[list[object]]:
    """The lists a ``*/list`` answer holds."""
    return [value for value in answer.values() if isinstance(value, list)]


def test_the_recorded_sets_differ_in_descriptions_only() -> None:
    """The two settings offer the same tools, in the same order, with the same schemas."""
    for mode in ("read_write", "read_only"):
        on, off = (
            [
                {key: value for key, value in tool.items() if key != "description"}
                for tool in json.loads(_recorded(setting, mode)[1])
            ]
            for setting in ("proactive_on", "proactive_off")
        )
        assert on == off


class TestValuesThroughBuildServer:
    """``build_server`` reads the variable and takes the whole set of texts, or refuses it."""

    async def test_an_unset_variable_asks(self) -> None:
        await _assert_texts(server.build_server(), "proactive_on")

    @pytest.mark.parametrize("value", ON_VALUES)
    async def test_an_on_value_asks(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, value)

        await _assert_texts(server.build_server(), "proactive_on")

    @pytest.mark.parametrize("value", OFF_VALUES)
    async def test_an_off_value_does_not_ask(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, value)

        await _assert_texts(server.build_server(), "proactive_off")

    @pytest.mark.parametrize("value", REFUSED_VALUES)
    def test_any_other_value_is_refused_and_nothing_is_opened(
        self, monkeypatch: pytest.MonkeyPatch, database: Path, value: str
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, value)

        with pytest.raises(StoreResolutionError) as refused:
            server.build_server()

        assert list(database.parent.iterdir()) == []
        assert str(refused.value) == REFUSAL

    def test_the_refusal_does_not_repeat_the_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, "secret-value-zq")

        with pytest.raises(StoreResolutionError) as refused:
            server.build_server()

        assert str(refused.value) == REFUSAL

    def test_with_both_variables_wrong_the_read_only_one_is_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, "off")
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "on")

        with pytest.raises(StoreResolutionError) as refused:
            server.build_server()

        assert str(refused.value).startswith(READ_ONLY_REFUSAL_START)
        assert PROACTIVE_ENV_VAR not in str(refused.value)

    @pytest.mark.parametrize(
        ("built_with", "changed_to", "setting"),
        [("false", "true", "proactive_off"), ("true", "false", "proactive_on")],
        ids=["off-then-on", "on-then-off"],
    )
    async def test_a_change_after_the_build_has_no_effect_on_that_server(
        self, monkeypatch: pytest.MonkeyPatch, built_with: str, changed_to: str, setting: str
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, built_with)
        built = server.build_server()
        monkeypatch.setenv(PROACTIVE_ENV_VAR, changed_to)

        async with connect_client(built) as client:
            instructions = client.instructions
            tools = (await client.list_tools()).tools

        assert instructions == _recorded(setting, "read_write")[0]
        assert {tool.name: tool.description for tool in tools} == _recorded_descriptions(setting)

    async def test_register_tools_asks_unless_it_is_told_not_to(self) -> None:
        for arguments, setting in (({}, "proactive_on"), ({"proactive": False}, "proactive_off")):
            bare = server.CuratedMCPServer("bare")
            server.register_tools(bare, StoreProvider(), read_only=False, **arguments)

            assert await _described(bare) == _recorded_descriptions(setting)


def _forbidden(name: str) -> Callable[..., NoReturn]:
    """A stand-in that fails the test when the launch work it replaces is done."""

    def stub(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail(f"{name} was called by a start that the refused value stops")

    return stub


class TestInProcess:
    """``main`` checks the value before the compatibility warning and before the build."""

    @pytest.fixture(autouse=True)
    def _no_launch_work(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("warn_if_engrava_out_of_range", "build_server"):
            monkeypatch.setattr(server, name, _forbidden(name))
        monkeypatch.setattr(signal, "signal", _forbidden("signal.signal"))

    def test_a_refused_value_ends_the_start_with_one_line(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, "off")

        with pytest.raises(SystemExit) as ended:
            server.main()

        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", f"{COMMAND_LINE}\n")
        assert ended.value.code == 1

    def test_the_traceback_follows_the_line_when_debugging(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, "disabled")
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")

        with pytest.raises(SystemExit) as ended:
            server.main()

        captured = capsys.readouterr()
        first, _, rest = captured.err.partition("\n")
        assert captured.out == ""
        assert first == COMMAND_LINE
        assert rest.startswith("Traceback (most recent call last):\n")
        assert rest.rstrip("\n").endswith(f"StoreResolutionError: {REFUSAL}")
        assert ended.value.code == 1

    def test_with_both_variables_wrong_there_is_one_line_for_the_read_only_one(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, "off")
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "on")

        with pytest.raises(SystemExit) as ended:
            server.main()

        captured = capsys.readouterr()
        (line,) = captured.err.splitlines()
        assert line.startswith(f"engrava-mcp: {READ_ONLY_REFUSAL_START}")
        assert captured.out == ""
        assert ended.value.code == 1


@pytest.mark.parametrize("value", ["0", " YES ", ""])
def test_a_value_that_is_understood_reaches_the_warning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    class ReachedTheWarning(Exception):  # noqa: N818 -- a marker for the test, not an error
        """Raised by the stand-in for the compatibility warning."""

    def warning() -> NoReturn:
        raise ReachedTheWarning

    monkeypatch.setenv(PROACTIVE_ENV_VAR, value)
    monkeypatch.setattr(server, "warn_if_engrava_out_of_range", warning)

    with pytest.raises(ReachedTheWarning):
        server.main()

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


@pytest.mark.integration
@pytest.mark.parametrize("debug", [False, True], ids=["default", "debug"])
@pytest.mark.parametrize("entry", LAUNCH_ENTRIES)
def test_every_launch_command_stops_with_the_refusal_and_creates_nothing(
    tmp_path: Path, database: Path, entry: str, debug: bool
) -> None:
    working_directory = tmp_path / "cwd"
    working_directory.mkdir()
    extra = {
        DB_PATH_ENV_VAR: str(database),
        PROACTIVE_ENV_VAR: "off",
        **({DEBUG_ENV_VAR: "1"} if debug else {}),
    }

    finished = run_with_open_stdin(
        launch_command(entry),
        hermetic_env(tmp_path / "home", extra),
        working_directory,
        label=f"{entry} with ENGRAVA_MCP_PROACTIVE=off",
    )

    assert list(database.parent.iterdir()) == [], "the command created a file for the store"
    assert list(working_directory.iterdir()) == []
    first, newline, rest = finished.stderr.partition(os.linesep)
    assert finished.stdout == ""
    assert (first, newline) == (COMMAND_LINE, os.linesep)
    if debug:
        assert rest.startswith("Traceback (most recent call last):")
        assert rest.rstrip().endswith(f"StoreResolutionError: {REFUSAL}")
    else:
        assert rest == ""
    assert finished.status == 1


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["configuration", "database"])
@pytest.mark.parametrize("call", ["main", "build_server"])
def test_a_refused_value_leaves_an_existing_configuration_and_database_unopened(
    tmp_path: Path, call: str, kind: str
) -> None:
    """Neither ``main`` nor ``build_server`` reads the configured file or connects to SQLite."""
    directory = tmp_path / "existing"
    directory.mkdir()
    route = prepare_route(directory, kind)
    before = route.snapshot()

    run = run_watched(directory, route, call=call, extra={PROACTIVE_ENV_VAR: "off"})

    assert run.events == [], "the configured file was opened or SQLite was connected to"
    assert route.snapshot() == before
    lines = run.finished.stderr.splitlines()
    if call == "main":
        assert lines == [COMMAND_LINE]
    else:
        assert lines[-1].endswith(f"StoreResolutionError: {REFUSAL}")
    assert run.finished.stdout == ""
    assert run.finished.status == 1


class TestTheSettingChangesTextsOnly:
    """The tools do the same with the setting on and off."""

    async def test_with_it_off_a_thought_is_stored_and_found_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(PROACTIVE_ENV_VAR, "false")

        async with connect_client(server.build_server()) as client:
            stored = await client.call_tool(
                "store_thought", {"essence": "deploy thursday", "content": "thursday at nine"}
            )
            found = await client.call_tool("search_memory", {"query_text": "thursday"})

        assert stored.structured_content is not None
        assert found.structured_content is not None
        (hit,) = found.structured_content["results"]
        assert hit["thought_id"] == stored.structured_content["thought"]["thought_id"]
        assert hit["essence"] == "deploy thursday"

    @pytest.mark.parametrize("value", ["true", "false"])
    async def test_a_read_only_server_reads_the_database_and_leaves_the_file_alone(
        self, monkeypatch: pytest.MonkeyPatch, database: Path, value: str
    ) -> None:
        async with connect_client(server.build_server()) as client:
            await client.call_tool(
                "store_thought", {"essence": "deploy thursday", "content": "thursday at nine"}
            )
        before = _digest(database)
        opened = []
        real_connect = aiosqlite.connect

        def recording_connect(target: object, *args: object, **kwargs: object) -> object:
            opened.append(str(target))
            return real_connect(target, *args, **kwargs)  # type: ignore[arg-type]  # as given

        monkeypatch.setattr(aiosqlite, "connect", recording_connect)
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        monkeypatch.setenv(PROACTIVE_ENV_VAR, value)

        async with connect_client(server.build_server()) as client:
            found = await client.call_tool("search_memory", {"query_text": "thursday"})
            refused = await client.call_tool("store_thought", {"essence": "a", "content": "b"})

        assert _digest(database) == before
        (target,) = opened
        assert target.startswith("file:")
        assert target.endswith("?mode=ro")
        assert found.structured_content is not None
        assert [hit["essence"] for hit in found.structured_content["results"]] == [
            "deploy thursday"
        ]
        assert refused.is_error is True

    @pytest.mark.integration
    def test_a_read_only_server_refuses_a_missing_database_in_the_same_words(
        self, tmp_path: Path, database: Path
    ) -> None:
        finished = [
            run_to_exit(
                [sys.executable, "-m", "engrava_mcp"],
                hermetic_env(
                    tmp_path / "home",
                    {
                        DB_PATH_ENV_VAR: str(database),
                        READ_ONLY_ENV_VAR: "1",
                        PROACTIVE_ENV_VAR: value,
                    },
                ),
                tmp_path,
            )
            for value in ("true", "false")
        ]

        assert list(database.parent.iterdir()) == []
        on, off = ((run.returncode, run.stdout, run.stderr) for run in finished)
        assert on == off
        assert on[:2] == (1, "")
        assert on[2] != ""
