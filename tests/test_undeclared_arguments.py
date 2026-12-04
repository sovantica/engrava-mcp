"""A tool refuses an argument it does not declare, and says which arguments it takes.

The MCP SDK's argument model ignores extra keys, so a call that names an argument the tool does
not have used to run without it: ``search_memory(query_text="plan", scope="team-a")`` searched
every scope and said nothing.  Every tool now publishes ``additionalProperties: false`` at the top
of its input schema and refuses such a call before the tool runs.

* the **schema** cases compare each published input schema with a copy recorded before the change
  (``tests/data/published_tool_schemas.json``): the one difference is the closed top level;
* the **refusal** cases send every tool of both registrations an argument it does not declare and
  compare the exact text the client receives;
* the **order** case mixes a failing declared argument with an undeclared one;
* the **access** case counts every access to the store and re-reads the database itself;
* the **null** case sends JSON ``null`` for an undeclared and for a declared argument.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from mcp.types import TextContent

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.provider import StoreProvider
from engrava_mcp.server import READ_ONLY_ENV_VAR
from tests.schema_sweep import SECRET, client_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcp.types import CallToolResult

#: The input schemas both registrations published before tools refused undeclared arguments, as
#: ``{"read_write": {tool: schema}, "read_only": {tool: schema}}``, keys in the order they were
#: published.  A tool added later has its own schema appended to the file.
RECORDED_SCHEMAS: dict[str, dict[str, dict[str, Any]]] = json.loads(
    (Path(__file__).parent / "data" / "published_tool_schemas.json").read_text(encoding="utf-8")
)

#: An argument name no tool declares.
UNDECLARED_NAME = "zz_not_an_argument"

#: The sentence every refusal of an undeclared argument carries.
ONLY_LISTED = "Only the arguments this tool lists are accepted."

#: The registrations, by the name of their recorded schemas.
MODES = [
    pytest.param(False, "read_write", id="read-write"),
    pytest.param(True, "read_only", id="read-only"),
]


@pytest.fixture
def serving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the server at an empty database in a read-write deployment."""
    database = tmp_path / "undeclared.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    return database


def _text(result: CallToolResult) -> str:
    """Return the one text block of a result."""
    assert len(result.content) == 1
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def _tail(properties: dict[str, Any]) -> str:
    """Say what a tool that declares these arguments says after the fixed sentence.

    Written here from a schema's own ``properties``, so a server that lists other names, or the
    same names in another order, is not what this expects.
    """
    if not properties:
        return "This tool takes no arguments."
    return f"This tool's arguments: {', '.join(properties)}."


def _refusal(tool: str, *sentences: str) -> str:
    """The text of a refusal: the prefix, the sentences, each joined by one space."""
    return " ".join([f"Error executing tool {tool}:", *sentences])


@pytest.mark.parametrize(("read_only", "mode"), MODES)
async def test_every_tool_publishes_a_closed_top_level_and_nothing_else_changes(
    serving: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool, mode: str
) -> None:
    if read_only:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    recorded = RECORDED_SCHEMAS[mode]

    published = {tool.name: tool.input_schema for tool in await build_server().list_tools()}

    assert list(published) == list(recorded)
    for name, schema in published.items():
        assert schema.get("additionalProperties") is False, name
        without_the_key = {
            key: value for key, value in schema.items() if key != "additionalProperties"
        }
        assert json.dumps(without_the_key) == json.dumps(recorded[name]), name
    async with client_for(read_only=read_only) as client:
        on_the_wire = (await client.list_tools()).tools
    assert [tool.name for tool in on_the_wire] == list(recorded)
    assert [tool.input_schema["additionalProperties"] for tool in on_the_wire] == [False] * len(
        recorded
    )


def test_the_recorded_schemas_hold_every_tool_and_close_none_of_them() -> None:
    assert [len(RECORDED_SCHEMAS[mode]) for mode in ("read_write", "read_only")] == [19, 9]
    for tools in RECORDED_SCHEMAS.values():
        for name, schema in tools.items():
            assert "additionalProperties" not in schema, name
    no_arguments = {
        name
        for tools in RECORDED_SCHEMAS.values()
        for name, s in tools.items()
        if "properties" not in s or not s["properties"]
    }
    assert no_arguments == {"memory_stats", "verify_journal"}


@pytest.mark.parametrize(("read_only", "mode"), MODES)
async def test_every_tool_refuses_an_undeclared_argument_in_the_servers_words(
    serving: Path, read_only: bool, mode: str
) -> None:
    async with client_for(read_only=read_only) as client:
        listed = (await client.list_tools()).tools
        assert [tool.name for tool in listed] == list(RECORDED_SCHEMAS[mode])
        for tool in listed:
            properties = RECORDED_SCHEMAS[mode][tool.name].get("properties", {})
            required = RECORDED_SCHEMAS[mode][tool.name].get("required", [])
            expected = _refusal(
                tool.name,
                *(f"{name} is required." for name in required),
                ONLY_LISTED,
                _tail(properties),
            )

            result = await client.call_tool(tool.name, {UNDECLARED_NAME: 1})

            assert result.is_error is True, tool.name
            assert _text(result) == expected


async def test_the_tools_that_take_no_argument_say_so(serving: Path) -> None:
    async with client_for(read_only=False) as client:
        for tool in ("memory_stats", "verify_journal"):
            result = await client.call_tool(tool, {UNDECLARED_NAME: 1})

            assert (
                _text(result)
                == f"Error executing tool {tool}: {ONLY_LISTED} This tool takes no arguments."
            )


async def test_the_callers_undeclared_names_are_never_echoed(serving: Path) -> None:
    async with client_for(read_only=False) as client:
        result = await client.call_tool(
            "list_memory", {f"name_{SECRET}": f"value_{SECRET}", f"other_{SECRET}": 2}
        )

    text = _text(result)
    assert SECRET not in text
    assert text == _refusal(
        "list_memory",
        ONLY_LISTED,
        _tail(RECORDED_SCHEMAS["read_write"]["list_memory"]["properties"]),
    )


async def test_a_failing_declared_argument_is_told_first_then_the_two_sentences(
    serving: Path,
) -> None:
    tail = _tail(RECORDED_SCHEMAS["read_write"]["list_memory"]["properties"])
    async with client_for(read_only=False) as client:
        failing = await client.call_tool("list_memory", {"limit": "x", UNDECLARED_NAME: 1})
        passing = await client.call_tool("list_memory", {"limit": 5, UNDECLARED_NAME: 1})

    assert _text(failing) == _refusal(
        "list_memory", "limit must be a whole number, not true, false or text.", ONLY_LISTED, tail
    )
    assert _text(passing) == _refusal("list_memory", ONLY_LISTED, tail)


def _stored_thoughts(database: Path) -> int:
    """Count the thoughts the database file holds, read by a connection of its own."""
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM thought").fetchone()[0])


def _counting(
    accessor: str, real: Callable[[StoreProvider], object], accesses: list[str]
) -> Callable[[StoreProvider], object]:
    """Wrap a provider accessor so that every call is recorded under its name."""

    def counted(provider: StoreProvider) -> object:
        accesses.append(accessor)
        return real(provider)

    return counted


@pytest.fixture
def store_accesses(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every ask a tool makes of the store provider, by accessor name."""
    accesses: list[str] = []
    for accessor in ("require", "require_read"):
        real = getattr(StoreProvider, accessor)
        monkeypatch.setattr(StoreProvider, accessor, _counting(accessor, real, accesses))
    return accesses


async def test_a_refused_call_never_reaches_the_store(
    serving: Path, store_accesses: list[str]
) -> None:
    async with client_for(read_only=False) as client:
        stored = {"essence": "an essence", "content": "some content", "thought_id": "kept-out"}
        refused_write = await client.call_tool("store_thought", {**stored, UNDECLARED_NAME: 1})
        refused_read = await client.call_tool(
            "search_memory", {"query_text": "plan", "scope": "team-a"}
        )

        assert store_accesses == []
        assert _stored_thoughts(serving) == 0
        assert refused_write.is_error is True
        assert refused_read.is_error is True
        assert _text(refused_write).startswith("Error executing tool store_thought: ")
        assert _text(refused_read).startswith("Error executing tool search_memory: ")

        accepted_write = await client.call_tool("store_thought", stored)
        accepted_read = await client.call_tool("search_memory", {"query_text": "plan"})

        assert "require" in store_accesses
        assert "require_read" in store_accesses
        assert _stored_thoughts(serving) == 1
        assert accepted_write.is_error is False
        assert accepted_read.is_error is False


async def test_null_is_refused_for_an_undeclared_name_and_accepted_for_a_declared_one(
    serving: Path,
) -> None:
    tail = _tail(RECORDED_SCHEMAS["read_write"]["list_memory"]["properties"])
    async with client_for(read_only=False) as client:
        declared = await client.call_tool("list_memory", {"scopes": None})
        undeclared = await client.call_tool("list_memory", {UNDECLARED_NAME: None})
        both = await client.call_tool("list_memory", {"scopes": None, UNDECLARED_NAME: None})

    assert declared.is_error is False
    assert undeclared.is_error is True
    assert both.is_error is True
    assert _text(undeclared) == _refusal("list_memory", ONLY_LISTED, tail)
    assert _text(both) == _text(undeclared)
