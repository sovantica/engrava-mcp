"""Integer, number and boolean tool arguments are strict.

Every integer argument refuses a JSON boolean and a string, every number
argument refuses a JSON boolean and a string, and every boolean argument
accepts only ``true`` and ``false``.  A number with no fractional part stays a
valid integer, and an integer stays a valid number, as JSON Schema defines
them.  The arguments under test are not listed by hand: they are read from the
``tools/list`` schema of each mode, so an argument added later is covered, and
a pinned floor of the known ones guards the derivation itself.

A call is driven through a real in-process client against a server whose store
is not started.  A value the schema refuses never reaches the tool, so its
error is a validation error; a value the schema accepts reaches the tool and
fails on the missing store instead.  The two are told apart by that text.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError

from engrava_mcp.prompts import register_prompts
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import register_tools
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore
    from mcp import Client

#: Marker in the text of an error the schema layer raises before the tool runs.
SCHEMA_REFUSAL = "validation error"

#: Marker in the text of an error the tool raises when its store is missing:
#: the arguments passed validation and the tool body ran.
REACHED_TOOL = "memory store is not available"

#: The values sent to every integer argument.
INTEGER_VALUES: list[Any] = [True, False, "3", "true", "false", "null", 3.0, 2.5]

#: The values sent to every number argument.
NUMBER_VALUES: list[Any] = [True, False, "0.5", "1", "null", 1, 0.5]

#: The values sent to every boolean argument.
BOOLEAN_VALUES: list[Any] = [True, False, 1, 0, "yes", "true", "null"]

#: Arguments the derivation must find, as ``(tool, argument, kind)``.  A floor,
#: not the inventory: the inventory is what the schemas advertise.
KNOWN_ARGUMENTS = {
    ("search_memory", "top_k", "integer"),
    ("search_memory", "collapse_max_per_unit", "integer"),
    ("search_keywords", "top_k", "integer"),
    ("list_memory", "limit", "integer"),
    ("list_memory", "offset", "integer"),
    ("list_memory", "min_cycle", "integer"),
    ("list_memory", "max_cycle", "integer"),
    ("query_memory", "limit", "integer"),
    ("query_memory", "offset", "integer"),
    ("get_edges", "limit", "integer"),
    ("list_edges", "limit", "integer"),
    ("list_edges", "offset", "integer"),
    ("get_actions", "limit", "integer"),
    ("get_actions", "offset", "integer"),
    ("store_thought", "confidence", "number"),
    ("update_thought", "confidence", "number"),
    ("link_thoughts", "weight", "number"),
    ("store_thought", "deduplicate", "boolean"),
    ("store_thought", "expires_after_seconds", "integer"),
    ("search_memory", "include_reflections", "boolean"),
    ("list_memory", "include_expired", "boolean"),
}


def _server(*, read_only: bool) -> MCPServer:
    """Build a server with the tools registered and no store behind them."""
    server = MCPServer("strict-arguments")
    register_tools(server, StoreProvider(), read_only=read_only)
    return server


def _branches(schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the schema itself, or each branch of its ``anyOf``."""
    return list(schema["anyOf"]) if "anyOf" in schema else [schema]


def _kind(schema: dict[str, Any]) -> str | None:
    """Classify a top-level argument schema as integer, number, boolean or other."""
    types = {branch.get("type") for branch in _branches(schema)}
    for kind in ("integer", "number", "boolean"):
        if kind in types:
            return kind
    return None


def _derive(*, read_only: bool) -> list[tuple[str, str, str, bool, bool, dict[str, Any]]]:
    """Read every integer, number and boolean argument off ``tools/list``.

    Returns:
        One ``(tool, argument, kind, nullable, required, fillers)`` row per argument,
        where ``fillers`` holds a valid value for each other required argument.

    """
    server = _server(read_only=read_only)
    tools = asyncio.run(server.list_tools())
    rows = []
    for tool in tools:
        schema = tool.input_schema
        defs = schema.get("$defs", {})
        required = set(schema.get("required", []))
        fillers: dict[str, Any] = {}
        for name in required:
            prop = schema["properties"][name]
            prop = defs[prop["$ref"].split("/")[-1]] if "$ref" in prop else prop
            fillers[name] = prop["enum"][0] if "enum" in prop else "x"
        for name, prop in schema["properties"].items():
            kind = _kind(prop)
            if kind is None:
                continue
            nullable = any(b.get("type") == "null" for b in _branches(prop))
            others = {k: v for k, v in fillers.items() if k != name}
            rows.append((tool.name, name, kind, nullable, name in required, others))
    return rows


def _cases() -> list[Any]:
    """Build one parameter set per (mode, argument, value)."""
    cases = []
    for mode, read_only in (("read-write", False), ("read-only", True)):
        values = {"integer": INTEGER_VALUES, "number": NUMBER_VALUES, "boolean": BOOLEAN_VALUES}
        for tool, name, kind, nullable, _required, fillers in _derive(read_only=read_only):
            cases.extend(
                pytest.param(
                    read_only,
                    tool,
                    name,
                    kind,
                    nullable,
                    fillers,
                    value,
                    id=f"{mode}-{tool}.{name}-{json.dumps(value)}",
                )
                for value in values[kind]
            )
    return cases


def _expected_accepted(kind: str, *, nullable: bool, value: object) -> bool:
    """State whether the strict rule lets ``value`` through for an argument of ``kind``."""
    if isinstance(value, bool):
        return kind == "boolean"
    if value == "null":
        return nullable
    if isinstance(value, str):
        return False
    if kind == "boolean":
        return False
    return not (kind == "integer" and isinstance(value, float) and value != int(value))


async def _outcome(client: Client, tool: str, arguments: dict[str, Any]) -> str:
    """Call a tool and return the text of the error it answers with."""
    result = await client.call_tool(tool, arguments)
    assert result.is_error
    return str(result.content[0].text)  # type: ignore[union-attr]  # an error result carries text


#: The tools registered only in read-write mode.
WRITE_TOOLS = {"store_thought", "update_thought", "link_thoughts"}


@pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
def test_the_derivation_finds_every_known_argument(*, read_only: bool) -> None:
    """The derived inventory covers the known arguments, so it cannot silently shrink."""
    found = {(tool, name, kind) for tool, name, kind, *_ in _derive(read_only=read_only)}
    expected = {row for row in KNOWN_ARGUMENTS if not (read_only and row[0] in WRITE_TOOLS)}
    assert expected <= found


@pytest.mark.parametrize(
    ("read_only", "tool", "name", "kind", "nullable", "fillers", "value"), _cases()
)
async def test_argument_acceptance_is_strict(
    *,
    read_only: bool,
    tool: str,
    name: str,
    kind: str,
    nullable: bool,
    fillers: dict[str, Any],
    value: object,
) -> None:
    """Each value is accepted or refused exactly as the strict rule says."""
    async with connect_client(_server(read_only=read_only)) as client:
        text = await _outcome(client, tool, {**fillers, name: value})
    accepted = _expected_accepted(kind, nullable=nullable, value=value)
    assert (REACHED_TOOL in text, SCHEMA_REFUSAL in text) == (accepted, not accepted), text


@pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
async def test_the_advertised_schema_of_these_arguments_is_plain_json_schema(
    *, read_only: bool
) -> None:
    """The strict rule adds nothing to what ``tools/list`` advertises for an argument."""
    async with connect_client(_server(read_only=read_only)) as client:
        tools = (await client.list_tools()).tools
    keywords = {"ge", "gt", "le", "lt", "strict"}
    for tool in tools:
        for name, prop in tool.input_schema["properties"].items():
            if _kind(prop) is None:
                continue
            for branch in _branches(prop):
                assert not keywords & branch.keys(), (tool.name, name, branch)


async def test_the_prompt_limit_keeps_its_own_parsing(store: SqliteEngravaCore) -> None:
    """A prompt argument arrives as a string by protocol, so its ``limit`` is still parsed."""
    server = _server(read_only=False)
    provider = StoreProvider()
    provider.set(store)
    register_prompts(server, provider)
    async with connect_client(server) as client:
        result = await client.get_prompt("summarize_recent_memory", {"limit": "3"})
        assert result.messages
        for refused in ("abc", "true"):
            with pytest.raises(MCPError):
                await client.get_prompt("summarize_recent_memory", {"limit": refused})
