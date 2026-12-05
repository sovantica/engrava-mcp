"""A string sent for a text argument reaches its tool exactly as sent.

The MCP SDK reads a string argument as possibly JSON unless it is declared exactly ``str``.
For the arguments declared ``str | None`` (such as ``raw_metrics_json`` and the optional
``content`` and ``essence`` of ``update_thought``) that meant a JSON object or array text
was parsed and then refused as not being text, and the text ``null`` became a missing
value.  These tests pin, over the wire where it can be seen:

* a text argument stores ``{"exit_code": 0}``, ``[1, 2]`` and the text ``null`` as given;
* a JSON ``null`` still means unchanged, or the default;
* an argument that is not text, sent as JSON text, is still parsed;
* across every registered tool, exactly the text arguments are exempt.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import TYPE_CHECKING, Annotated, Any

import pytest
from pydantic import Field

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.server import READ_ONLY_ENV_VAR
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from pathlib import Path

    from mcp import Client

#: Texts the SDK would read as JSON that is not a string, number or boolean literal, plus
#: the literals it also parses.
JSON_LOOKING = ['{"exit_code": 0}', "[1, 2]", "null", "true", "false", "123", '"quoted"', " [1]"]


@pytest.fixture(autouse=True)
def database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    database = tmp_path / "text.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    return database


async def _ok(client: Client, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def _thought(client: Client) -> None:
    await _ok(client, "store_thought", {"essence": "e", "content": "c", "thought_id": "t1"})


class TestTextIsStoredAsGiven:
    """What the caller sent is what is stored."""

    @pytest.mark.parametrize("raw", JSON_LOOKING)
    async def test_raw_metrics_json(self, database: Path, raw: str) -> None:
        async with connect_client(build_server()) as client:
            await _thought(client)
            made = await _ok(
                client,
                "store_action",
                {
                    "source_thought_id": "t1",
                    "action_type": "TOOL_CALL",
                    "intent": "i",
                    "raw_metrics_json": raw,
                },
            )
            listed = await _ok(client, "get_actions", {"thought_id": "t1"})
        assert made["action"]["raw_metrics_json"] == raw
        assert listed["actions"][0]["raw_metrics_json"] == raw
        with contextlib.closing(sqlite3.connect(database)) as connection:
            stored = connection.execute("SELECT raw_metrics_json FROM action").fetchone()
        assert stored == (raw,)

    @pytest.mark.parametrize("field", ["content", "essence"])
    @pytest.mark.parametrize("raw", JSON_LOOKING)
    async def test_update_thought_content_and_essence(self, field: str, raw: str) -> None:
        async with connect_client(build_server()) as client:
            await _thought(client)
            await _ok(client, "update_thought", {"thought_id": "t1", field: raw})
            found = await _ok(client, "get_thought", {"thought_id": "t1"})
        assert found["thought"][field] == raw

    @pytest.mark.parametrize("raw", JSON_LOOKING)
    async def test_a_supplied_identifier(self, raw: str) -> None:
        async with connect_client(build_server()) as client:
            made = await _ok(
                client,
                "store_thought",
                {"essence": "e", "content": "c", "thought_id": raw.strip() or "x"},
            )
        assert made["thought"]["thought_id"] == raw.strip()


class TestJsonNullKeepsItsMeaning:
    """A real null, or an absent argument, is unchanged or the default, never the text."""

    async def test_raw_metrics_json_null_and_absent_are_null(self) -> None:
        base = {"source_thought_id": "t1", "action_type": "TOOL_CALL", "intent": "i"}
        async with connect_client(build_server()) as client:
            await _thought(client)
            sent_null = await _ok(client, "store_action", {**base, "raw_metrics_json": None})
            absent = await _ok(client, "store_action", base)
        assert sent_null["action"]["raw_metrics_json"] is None
        assert absent["action"]["raw_metrics_json"] is None

    @pytest.mark.parametrize("field", ["content", "essence"])
    async def test_update_thought_null_and_absent_leave_the_field_unchanged(
        self, field: str
    ) -> None:
        async with connect_client(build_server()) as client:
            await _thought(client)
            await _ok(client, "update_thought", {"thought_id": "t1", field: None, "priority": "P1"})
            found = await _ok(client, "get_thought", {"thought_id": "t1"})
        assert found["thought"][field] == {"content": "c", "essence": "e"}[field]
        assert found["thought"]["priority"] == "P1"

    async def test_the_text_null_is_not_a_null(self) -> None:
        async with connect_client(build_server()) as client:
            await _thought(client)
            await _ok(client, "update_thought", {"thought_id": "t1", "content": "null"})
            found = await _ok(client, "get_thought", {"thought_id": "t1"})
        assert found["thought"]["content"] == "null"


class TestOtherArgumentsAreStillParsed:
    """An argument that is not text, sent as JSON text, is read as the SDK reads it."""

    async def test_a_list_argument_sent_as_text(self) -> None:
        async with connect_client(build_server()) as client:
            await _thought(client)
            await _ok(client, "update_thought", {"thought_id": "t1", "confidence": 0.5})
            await _ok(client, "update_thought", {"thought_id": "t1", "clear": '["confidence"]'})
            found = await _ok(client, "get_thought", {"thought_id": "t1"})
        assert found["thought"]["confidence"] is None

    async def test_an_object_argument_sent_as_text(self) -> None:
        async with connect_client(build_server()) as client:
            await _thought(client)
            await _ok(client, "store_thought", {"essence": "b", "content": "c", "thought_id": "t2"})
            await _ok(
                client,
                "link_thoughts",
                {
                    "from_thought_id": "t1",
                    "to_thought_id": "t2",
                    "edge_type": "ASSOCIATED",
                    "metadata": '{"topic": "tea"}',
                },
            )
            edges = await _ok(client, "get_edges", {"thought_id": "t1"})
        assert edges["edges"][0]["metadata"] == {"topic": "tea"}


class TestTheExemptionRule:
    """Which declared types are text, and, across every tool, that exactly those are exempt."""

    @pytest.mark.parametrize(
        ("annotation", "text"),
        [
            (str, True),
            (str | None, True),
            (Annotated[str, Field(min_length=1)], True),
            (Annotated[str, Field(min_length=1)] | None, True),
            (Annotated[str | None, Field(description="x")], True),
            (int, False),
            (int | None, False),
            (bool, False),
            (list[str], False),
            (list[str] | None, False),
            (dict[str, int], False),
            (str | int, False),
            (str | list[str], False),
            (Annotated[int, Field(ge=1)], False),
            (Any, False),
        ],
    )
    def test_the_rule(self, annotation: object, *, text: bool) -> None:
        from engrava_mcp.text_arguments import is_text_annotation

        assert is_text_annotation(annotation) is text

    @staticmethod
    def _schema_says_text(prop: dict[str, Any]) -> bool:
        branches = [b for b in prop.get("anyOf", [prop]) if b.get("type") != "null"]
        return len(branches) == 1 and branches[0].get("type") == "string" and "enum" not in prop

    async def test_every_registered_tool_exempts_its_text_arguments_and_no_other(self) -> None:
        from engrava_mcp.text_arguments import TextPassingMetadata

        server = build_server()
        text_seen = other_seen = 0
        async with connect_client(server) as client:
            schemas = {t.name: t.input_schema for t in (await client.list_tools()).tools}
        for tool in server._tool_manager.list_tools():
            assert isinstance(tool.fn_metadata, TextPassingMetadata), tool.name
            properties = schemas[tool.name]["properties"]
            for name, prop in properties.items():
                parsed = tool.fn_metadata.pre_parse_json({name: "[1]"})[name]
                exempt = parsed == "[1]"
                assert exempt == self._schema_says_text(prop), (tool.name, name)
                if exempt:
                    text_seen += 1
                else:
                    other_seen += 1
        # A floor, so a sweep that finds nothing cannot pass.
        assert text_seen >= 10
        assert other_seen >= 10


class TestTheSeam:
    """The replacement is installed on every tool, and a failure to install it is loud."""

    async def test_a_tool_the_sdk_did_not_register_is_an_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from engrava_mcp.refusals import CuratedMCPServer

        server = CuratedMCPServer("seam")
        monkeypatch.setattr(server._tool_manager, "get_tool", lambda _name: None)

        async def probe(text: str | None = None) -> str:
            return text or ""

        with pytest.raises(RuntimeError, match="did not register tool 'probe'"):
            server.add_tool(probe)

    async def test_an_aliased_text_argument_is_exempt_under_its_alias(self) -> None:
        from mcp.server.mcpserver.utilities.func_metadata import func_metadata

        from engrava_mcp.text_arguments import TextPassingMetadata

        async def probe(
            text: Annotated[str | None, Field(alias="rawText")] = None,
            items: Annotated[list[int] | None, Field(alias="theItems")] = None,
        ) -> str:
            return str(text) + str(items)

        metadata = TextPassingMetadata.of(func_metadata(probe))
        parsed = metadata.pre_parse_json({"rawText": "[1, 2]", "theItems": "[1, 2]"})
        assert parsed == {"rawText": "[1, 2]", "theItems": [1, 2]}
