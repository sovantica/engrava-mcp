"""The write tools publish the constraints engrava enforces, and publish no others.

A client should learn a limit from ``tools/list`` instead of from a failed
call.  Each constraint therefore has two checks here:

* the input schema of the tool carries it, and
* the server accepts or refuses a value exactly as engrava's own model does,
  for values of the field's JSON type (the parity test).

A boolean or a string sent for a number field is not a parity case: engrava's
model coerces it, and the server refuses it by the strict rule, which has its
own test.  An identifier that only a lookup reads is not constrained, because
engrava does not refuse it.

A call is driven through a real in-process client against a server whose store
is not started: a value the schema refuses never reaches the tool and answers
with a validation error, and a value the schema accepts reaches the tool and
fails on the missing store instead.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
    VerificationStatus,
)
from engrava.domain.scope import SCOPE_GRAMMAR
from jsonschema import Draft202012Validator
from mcp.server.mcpserver import MCPServer
from pydantic import TypeAdapter, ValidationError

from engrava_mcp.constants import SCOPE_NAME_PATTERN, SuppliedId
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import register_tools
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from mcp import Client

#: Marker in the text of an error the schema layer raises before the tool runs.
SCHEMA_REFUSAL = "validation error"

#: Marker in the text of an error the tool raises when its store is missing.
REACHED_TOOL = "memory store is not available"

#: Every code point that is not a surrogate: a surrogate cannot appear in a JSON
#: string that is encoded as UTF-8.
CODE_POINTS = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]

#: The identifier fields engrava validates, as ``(tool, argument)``.
SUPPLIED_ID_ARGUMENTS = [
    ("store_thought", "thought_id"),
    ("link_thoughts", "edge_id"),
    ("link_thoughts", "from_thought_id"),
    ("link_thoughts", "to_thought_id"),
    ("store_action", "action_id"),
    ("store_action", "source_thought_id"),
]

#: Identifier arguments that only look a record up.  engrava does not refuse one,
#: so the schema publishes nothing for them.
LOOKUP_ID_ARGUMENTS = [
    ("update_thought", "thought_id"),
    ("delete_thought", "thought_id"),
    ("delete_edge", "edge_id"),
    ("get_thought", "thought_id"),
    ("get_edges", "thought_id"),
    ("invalidate_thought", "thought_id"),
    ("invalidate_edge", "edge_id"),
    ("get_actions", "thought_id"),
    ("update_action", "action_id"),
]

#: The other arguments a lookup tool needs before a call can reach it.
LOOKUP_EXTRA_ARGUMENTS = {
    "invalidate_thought": {"valid_until": "2026-01-01T00:00:00Z"},
    "invalidate_edge": {"valid_until": "2026-01-01T00:00:00Z"},
    "update_action": {"status": "EXECUTING"},
}


def _server() -> MCPServer:
    """Build a read-write server with no store behind its tools."""
    server = MCPServer("published-constraints")
    register_tools(server, StoreProvider(), read_only=False)
    return server


def _thought_accepts(**fields: Any) -> bool:  # noqa: ANN401 -- the model takes any JSON value
    """State whether engrava's thought model accepts these field values."""
    base: dict[str, Any] = {
        "thought_id": "t",
        "thought_type": ThoughtType.NOTE,
        "essence": "e",
        "content": "c",
        "priority": Priority.P3,
        "lifecycle_status": LifecycleStatus.CREATED,
        "source": "agent",
    }
    try:
        ThoughtRecord(**{**base, **fields})
    except ValidationError:
        return False
    return True


def _edge_accepts(**fields: Any) -> bool:  # noqa: ANN401 -- the model takes any JSON value
    """State whether engrava's edge model accepts these field values."""
    base: dict[str, Any] = {
        "edge_id": "e",
        "from_thought_id": "a",
        "to_thought_id": "b",
        "edge_type": EdgeType.ASSOCIATED,
        "weight": 0.5,
        "created_cycle": 0,
    }
    try:
        EdgeRecord(**{**base, **fields})
    except ValidationError:
        return False
    return True


def _action_accepts(**fields: Any) -> bool:  # noqa: ANN401 -- the model takes any JSON value
    """State whether engrava's action model accepts these field values."""
    base: dict[str, Any] = {
        "action_id": "a",
        "source_thought_id": "t",
        "action_type": ActionType.TOOL_CALL,
        "intent": "i",
        "status": ActionStatus.PLANNED,
        "verification_status": VerificationStatus.PENDING,
    }
    try:
        ActionRecord(**{**base, **fields})
    except ValidationError:
        return False
    return True


async def _server_accepts(client: Client, tool: str, arguments: dict[str, Any]) -> bool:
    """State whether the server's argument validation lets a call through."""
    result = await client.call_tool(tool, arguments)
    assert result.is_error
    text = str(result.content[0].text)  # type: ignore[union-attr]  # an error result carries text
    assert (REACHED_TOOL in text) != (SCHEMA_REFUSAL in text), text
    return REACHED_TOOL in text


#: The valid arguments of each write tool, to which one field is added or changed.
STORE_BASE: dict[str, Any] = {"essence": "e", "content": "c"}
UPDATE_BASE: dict[str, Any] = {"thought_id": "t"}
LINK_BASE: dict[str, Any] = {
    "from_thought_id": "a",
    "to_thought_id": "b",
    "edge_type": "ASSOCIATED",
}
ACTION_BASE: dict[str, Any] = {
    "source_thought_id": "t",
    "action_type": "TOOL_CALL",
    "intent": "i",
}

#: The valid arguments of each tool that takes a supplied identifier.
SUPPLIED_ID_BASES: dict[str, dict[str, Any]] = {
    "store_thought": STORE_BASE,
    "link_thoughts": LINK_BASE,
    "store_action": ACTION_BASE,
}


def _texts() -> list[str]:
    """Generate strings that probe length and content limits."""
    rng = random.Random(71)  # noqa: S311 -- a fixed seed, not a secret
    fixed = [
        "",
        " ",
        "x",
        "\n",
        "\x00",
        "\u00e9",
        "\u65e5\u672c",
        "x" * 199,
        "x" * 200,
        "x" * 201,
        "x" * 500,
    ]
    fixed += ["\u65e5" * 200, "\u65e5" * 201, "\U0001f600" * 200, "\U0001f600" * 201]
    pool = "abcXYZ 09_\t\n\u00e9\u65e5\U0001f600"
    fixed += ["".join(rng.choice(pool) for _ in range(rng.randint(1, 260))) for _ in range(40)]
    return fixed


_TEXTS = _texts()


def _numbers() -> list[float]:
    """Generate JSON numbers that probe the 0.0 to 1.0 range."""
    return [-1, -0.5, -1e-9, 0, 0.0, 1e-9, 0.5, 0.999999, 1, 1.0, 1.000001, 2, 1e308, -1e308]


class TestTheSchemaPublishesTheConstraints:
    """``tools/list`` carries each constraint where the field is a parameter."""

    async def test_text_rows(self) -> None:
        async with connect_client(_server()) as client:
            tools = {
                tool.name: tool.input_schema["properties"]
                for tool in (await client.list_tools()).tools
            }
        assert tools["store_thought"]["essence"]["minLength"] == 1
        assert tools["store_thought"]["essence"]["maxLength"] == 200
        assert tools["store_thought"]["content"]["minLength"] == 1
        assert tools["store_thought"]["source"]["minLength"] == 1
        assert tools["store_action"]["intent"]["minLength"] == 1
        update = tools["update_thought"]
        assert update["essence"]["anyOf"][0]["minLength"] == 1
        assert update["essence"]["anyOf"][0]["maxLength"] == 200
        assert update["content"]["anyOf"][0]["minLength"] == 1

    async def test_number_rows(self) -> None:
        async with connect_client(_server()) as client:
            tools = {
                tool.name: tool.input_schema["properties"]
                for tool in (await client.list_tools()).tools
            }
        for branch in (
            tools["store_thought"]["confidence"]["anyOf"][0],
            tools["update_thought"]["confidence"]["anyOf"][0],
            tools["link_thoughts"]["weight"],
        ):
            assert (branch["type"], branch["minimum"], branch["maximum"]) == ("number", 0.0, 1.0)

    async def test_supplied_identifiers_carry_the_pattern_and_lookups_carry_nothing(self) -> None:
        pattern = TypeAdapter(SuppliedId).json_schema()["pattern"]
        async with connect_client(_server()) as client:
            tools = {
                tool.name: tool.input_schema["properties"]
                for tool in (await client.list_tools()).tools
            }
        for tool, name in SUPPLIED_ID_ARGUMENTS:
            prop = tools[tool][name]
            branch = next(b for b in prop.get("anyOf", [prop]) if b.get("type") == "string")
            assert branch["pattern"] == pattern, (tool, name)
        for tool, name in LOOKUP_ID_ARGUMENTS:
            prop = tools[tool][name]
            # A plain string schema; the title is the SDK's to publish or not, so it may be present.
            assert prop["type"] == "string", (tool, name)
            assert "pattern" not in prop, (tool, name)
            assert set(prop) <= {"type", "title"}, (tool, name)

    def test_the_whitespace_class_is_explicit_and_exactly_what_python_strips(self) -> None:
        pattern = TypeAdapter(SuppliedId).json_schema()["pattern"]
        assert "\\S" not in pattern
        accepts = Draft202012Validator(
            TypeAdapter(SuppliedId).json_schema(), format_checker=None
        ).is_valid
        for code_point in CODE_POINTS:
            char = chr(code_point)
            for value in (char, f"a{char}b", f"{char}{char}"):
                assert accepts(value) == bool(value.strip()), hex(code_point)


class TestTheServerAgreesWithEngrava:
    """For values of each field's JSON type, the server and the model accept the same."""

    @pytest.mark.parametrize("text", _TEXTS, ids=lambda t: f"{_TEXTS.index(t)}-len{len(t)}")
    async def test_essence(self, text: str) -> None:
        async with connect_client(_server()) as client:
            stored = await _server_accepts(client, "store_thought", {**STORE_BASE, "essence": text})
            updated = await _server_accepts(
                client, "update_thought", {**UPDATE_BASE, "essence": text}
            )
        assert stored == updated == _thought_accepts(essence=text)

    @pytest.mark.parametrize("text", _TEXTS, ids=lambda t: f"{_TEXTS.index(t)}-len{len(t)}")
    async def test_content_and_source(self, text: str) -> None:
        async with connect_client(_server()) as client:
            content = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "content": text}
            )
            updated = await _server_accepts(
                client, "update_thought", {**UPDATE_BASE, "content": text}
            )
            source = await _server_accepts(client, "store_thought", {**STORE_BASE, "source": text})
        assert content == updated == _thought_accepts(content=text)
        assert source == _thought_accepts(source=text)

    @pytest.mark.parametrize("number", _numbers())
    async def test_confidence_and_weight(self, number: float) -> None:
        async with connect_client(_server()) as client:
            stored = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "confidence": number}
            )
            updated = await _server_accepts(
                client, "update_thought", {**UPDATE_BASE, "confidence": number}
            )
            linked = await _server_accepts(client, "link_thoughts", {**LINK_BASE, "weight": number})
        assert stored == updated == _thought_accepts(confidence=number)
        assert linked == _edge_accepts(weight=number)

    @pytest.mark.parametrize("text", _TEXTS, ids=lambda t: f"{_TEXTS.index(t)}-len{len(t)}")
    async def test_intent(self, text: str) -> None:
        async with connect_client(_server()) as client:
            stored = await _server_accepts(client, "store_action", {**ACTION_BASE, "intent": text})
        assert stored == _action_accepts(intent=text)

    async def test_a_null_confidence_is_accepted_by_both(self) -> None:
        async with connect_client(_server()) as client:
            stored = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "confidence": None}
            )
        assert stored is True
        assert _thought_accepts(confidence=None) is True

    async def test_every_code_point_alone_and_inside_a_supplied_identifier(self) -> None:
        """Run each whitespace code point, and samples of the rest, through every id field."""
        rng = random.Random(1071)  # noqa: S311 -- a fixed seed, not a secret
        whitespace = [c for c in CODE_POINTS if chr(c).isspace()]
        others = rng.sample([c for c in CODE_POINTS if not chr(c).isspace()], 60)
        others += [0xFEFF, 0x200B, 0x180E, 0x2060, 0x0000, 0x001B, 0x00AD]
        async with connect_client(_server()) as client:
            for code_point in whitespace + others:
                char = chr(code_point)
                for value in (char, f"a{char}", f"{char}a{char}", char * 3):
                    expected = _thought_accepts(thought_id=value)
                    assert expected == _edge_accepts(edge_id=value) == bool(value.strip())
                    assert expected == _action_accepts(action_id=value)
                    assert expected == _action_accepts(source_thought_id=value)
                    for tool, name in SUPPLIED_ID_ARGUMENTS:
                        base = SUPPLIED_ID_BASES[tool]
                        got = await _server_accepts(client, tool, {**base, name: value})
                        assert got == expected, (tool, name, hex(code_point), value)

    def test_the_declared_type_agrees_with_engrava_for_every_code_point(self) -> None:
        adapter = TypeAdapter(SuppliedId)
        for code_point in CODE_POINTS:
            value = chr(code_point)
            try:
                adapter.validate_python(value)
                declared = True
            except ValidationError:
                declared = False
            assert declared == _thought_accepts(thought_id=value), hex(code_point)


class TestALookupIdentifierIsNotConstrained:
    """Engrava does not refuse a whitespace lookup id, so the server must not either."""

    @pytest.mark.parametrize(("tool", "name"), LOOKUP_ID_ARGUMENTS)
    async def test_a_whitespace_id_reaches_the_tool(self, tool: str, name: str) -> None:
        async with connect_client(_server()) as client:
            arguments = {name: "  ", **LOOKUP_EXTRA_ARGUMENTS.get(tool, {})}
            assert await _server_accepts(client, tool, arguments) is True


class TestARefusedWriteChangesNothing:
    """A value the schema refuses never reaches the store: the stored rows are as they were."""

    async def test_refused_store_update_and_link_leave_the_store_untouched(
        self, store: SqliteEngravaCore
    ) -> None:
        server = MCPServer("published-constraints-store")
        provider = StoreProvider()
        provider.set(store)
        register_tools(server, provider, read_only=False)
        before = await store.get_thought("thought-alpha")
        assert before is not None
        async with connect_client(server) as client:
            refused = [
                await client.call_tool("store_thought", {**STORE_BASE, "essence": "x" * 201}),
                await client.call_tool("store_thought", {**STORE_BASE, "thought_id": "\u001c"}),
                await client.call_tool("store_thought", {**STORE_BASE, "confidence": 1.5}),
                await client.call_tool(
                    "update_thought", {**UPDATE_BASE, "thought_id": "thought-alpha", "essence": ""}
                ),
                await client.call_tool(
                    "link_thoughts",
                    {
                        **LINK_BASE,
                        "from_thought_id": "thought-alpha",
                        "to_thought_id": "thought-beta",
                        "weight": 2,
                    },
                ),
            ]
            # Control: a valid call through the same server does write, so the
            # emptiness asserted below is the refusal and not a store that
            # cannot be written through this client.
            stored = await client.call_tool(
                "store_thought", {**STORE_BASE, "thought_id": "control"}
            )
        assert all(result.is_error for result in refused)
        assert stored.is_error is False
        assert await store.count_thoughts() == 3
        assert await store.get_thought("control") is not None
        assert await store.get_thought("\u001c") is None
        assert await store.get_edges("thought-alpha") == []
        after = await store.get_thought("thought-alpha")
        assert after is not None
        assert after.essence == before.essence


class TestThoughtMetadataVisibilityAndScope:
    """The rows of the scope cohort: what the schema publishes and where it differs from engrava."""

    async def test_the_schema_publishes_each_row(self) -> None:
        async with connect_client(_server()) as client:
            tools = {
                tool.name: tool.input_schema["properties"]
                for tool in (await client.list_tools()).tools
            }
        for tool in ("store_thought", "update_thought"):
            metadata = next(b for b in tools[tool]["metadata"]["anyOf"] if b["type"] == "object")
            assert metadata["propertyNames"]["pattern"] == "^[A-Za-z0-9_]+$"
            value_types = {branch["type"] for branch in metadata["additionalProperties"]["anyOf"]}
            assert value_types == {"string", "integer", "number", "boolean", "object", "null"}
        scope = next(b for b in tools["store_thought"]["scope"]["anyOf"] if b["type"] == "string")
        assert scope["pattern"] == SCOPE_NAME_PATTERN == SCOPE_GRAMMAR
        for tool in ("store_thought", "update_thought", "search_memory", "list_memory"):
            visibility = tools[tool]["visibility"]
            enum = next(b for b in visibility["anyOf"] if "$ref" in b)
            assert enum["$ref"].endswith("ThoughtVisibility")

    def test_the_scope_grammar_equals_engravas(self) -> None:
        assert SCOPE_NAME_PATTERN == SCOPE_GRAMMAR

    @pytest.mark.parametrize(
        "value",
        [
            "x",
            "",
            0,
            1,
            2**40,
            1.5,
            True,
            False,
            {},
            {"a": 1},
            {"a": {"b": {"c": "d"}}},
            [],
            [1],
            [{"a": 1}],
        ],
        ids=lambda v: repr(v)[:30],
    )
    async def test_a_top_level_metadata_value_is_accepted_by_both_alike(self, value: Any) -> None:  # noqa: ANN401
        async with connect_client(_server()) as client:
            stored = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "metadata": {"key": value}}
            )
            updated = await _server_accepts(
                client, "update_thought", {**UPDATE_BASE, "metadata": {"key": value}}
            )
        assert stored == updated == _thought_accepts(metadata={"key": value})

    async def test_a_null_metadata_value_is_accepted_by_both(self) -> None:
        async with connect_client(_server()) as client:
            stored = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "metadata": {"key": None}}
            )
        assert stored is True
        assert _thought_accepts(metadata={"key": None}) is True

    @pytest.mark.parametrize("key", ["a-b", "a.b", "", "a b", "\u00e9", "a\n"])
    async def test_the_key_pattern_is_the_stated_exception_engrava_takes_any_key(
        self, key: str
    ) -> None:
        async with connect_client(_server()) as client:
            wire = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "metadata": {key: 1}}
            )
        assert _thought_accepts(metadata={key: 1}) is True
        assert wire is False

    async def test_a_nested_array_is_checked_by_the_body_not_the_schema(self) -> None:
        # The schema does not recurse, so a nested array reaches the tool; engrava's model
        # refuses it, and the tool body refuses it first with the dotted path.
        async with connect_client(_server()) as client:
            wire = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "metadata": {"a": {"b": [1]}}}
            )
        assert wire is True
        assert _thought_accepts(metadata={"a": {"b": [1]}}) is False

    @pytest.mark.parametrize(
        "value", ["private", "selective", "public", "PRIVATE", "Public", "", "x", 5, True]
    )
    async def test_visibility(self, value: Any) -> None:  # noqa: ANN401 -- any JSON value
        async with connect_client(_server()) as client:
            stored = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "visibility": value}
            )
            updated = await _server_accepts(
                client, "update_thought", {**UPDATE_BASE, "visibility": value}
            )
        assert stored == updated == _thought_accepts(visibility=value)

    async def test_a_null_visibility_is_the_stated_exception_it_means_the_default(self) -> None:
        async with connect_client(_server()) as client:
            wire = await _server_accepts(
                client, "store_thought", {**STORE_BASE, "visibility": None}
            )
        assert wire is True
        assert _thought_accepts(visibility=None) is False

    def test_the_schema_values_are_engravas_enum(self) -> None:
        schema = TypeAdapter(ThoughtVisibility).json_schema()
        assert set(schema["enum"]) == {member.value for member in ThoughtVisibility}


#: The scope values of the write-API parity test: each the wire refuses and each it accepts.
SCOPE_VALUES: list[Any] = ["Role A", "", "-a", "a" * 65, 1, "role-a", "a" * 64, "a.b:c_d-e", None]


class TestTheScopeAgreesWithEngravasWriteApi:
    """``scope`` is exempt from model parity, so it is checked against ``create_thought``."""

    @pytest.mark.parametrize("value", SCOPE_VALUES, ids=lambda v: repr(v)[:20])
    async def test_engrava_refuses_exactly_the_values_the_wire_refuses_and_stores_nothing(
        self,
        value: Any,  # noqa: ANN401 -- any JSON value
    ) -> None:
        async with connect_client(_server()) as client:
            wire = await _server_accepts(client, "store_thought", {**STORE_BASE, "scope": value})
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        try:
            store = SqliteEngravaCore(connection)
            await store.ensure_schema()
            record = ThoughtRecord(
                thought_id="t",
                thought_type=ThoughtType.NOTE,
                essence="e",
                content="c",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.CREATED,
                source="agent",
                metadata={} if value is None else {"scope": value},
            )
            try:
                await store.create_thought(record)
                engrava_accepts = True
            except ValueError:
                engrava_accepts = False
            rows = await connection.execute_fetchall("SELECT COUNT(*) FROM thought")
            stored = int(rows[0][0])
        finally:
            await connection.close()
        assert wire == engrava_accepts
        assert stored == (1 if engrava_accepts else 0)
