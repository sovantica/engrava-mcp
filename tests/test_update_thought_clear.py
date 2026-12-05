"""``update_thought`` clears a nullable field by name, and omitting or nulling one leaves it.

An omitted argument and an explicit ``null`` both mean "leave unchanged", since
many clients send ``null`` for an argument they did not mean to set.  A
nullable stored field is removed by naming it in ``clear``.  A value for a
field together with that field named in ``clear`` asks for opposite things and
is refused before the store is called.

Every test reads the result back from the store, never from the tool's own
answer alone, and each seeds a second thought that the call must leave alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from engrava import Priority
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from engrava_mcp.errors import _tool_errors
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import register_tools
from engrava_mcp.tools.thoughts import store_thought_impl, update_thought_impl
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore
    from mcp.types import CallToolResult

TARGET = "target"
BYSTANDER = "bystander"


@pytest.fixture
async def seeded(store: SqliteEngravaCore) -> SqliteEngravaCore:
    """Seed a target and a bystander thought, each with a stored confidence."""
    await store_thought_impl(store, "target essence", "body", confidence=0.7, thought_id=TARGET)
    await store_thought_impl(store, "bystander", "other body", confidence=0.4, thought_id=BYSTANDER)
    return store


async def _stored_confidence(store: SqliteEngravaCore, thought_id: str) -> float | None:
    """Read a thought's stored confidence back through the store."""
    thought = await store.get_thought(thought_id)
    assert thought is not None
    return thought.confidence


async def _update(store: SqliteEngravaCore, **arguments: object) -> CallToolResult:
    """Call ``update_thought`` on the target through a client connected to ``store``."""
    server = MCPServer("update-thought-clear")
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    async with connect_client(server) as client:
        return await client.call_tool("update_thought", {"thought_id": TARGET, **arguments})


async def _confidence_through_get_thought(
    store: SqliteEngravaCore, thought_id: str = TARGET
) -> object:
    """Read a thought's confidence from the ``get_thought`` tool through a client."""
    server = MCPServer("update-thought-clear-get")
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    async with connect_client(server) as client:
        result = await client.call_tool("get_thought", {"thought_id": thought_id})
    assert result.is_error is False
    assert result.structured_content is not None
    return result.structured_content["thought"]["confidence"]


class TestClear:
    """Naming ``confidence`` in ``clear`` removes it."""

    async def test_clear_stores_null_and_touches_nothing_else(
        self, seeded: SqliteEngravaCore
    ) -> None:
        result = await _update(seeded, clear=["confidence"])

        assert await _stored_confidence(seeded, TARGET) is None
        assert await _stored_confidence(seeded, BYSTANDER) == 0.4
        assert await _confidence_through_get_thought(seeded) is None
        assert await _confidence_through_get_thought(seeded, BYSTANDER) == 0.4
        target = await seeded.get_thought(TARGET)
        assert target is not None
        assert (target.essence, target.content, target.priority) == (
            "target essence",
            "body",
            Priority.P3,
        )
        assert result.is_error is False
        assert result.structured_content["thought"]["confidence"] is None

    async def test_clear_beside_other_fields_changes_those_too(
        self, seeded: SqliteEngravaCore
    ) -> None:
        await _update(seeded, essence="renamed", priority="P1", clear=["confidence"])

        target = await seeded.get_thought(TARGET)
        assert target is not None
        assert (target.essence, target.priority, target.confidence) == (
            "renamed",
            Priority.P1,
            None,
        )

    async def test_an_empty_list_clears_nothing(self, seeded: SqliteEngravaCore) -> None:
        result = await _update(seeded, essence="renamed", clear=[])

        assert await _stored_confidence(seeded, TARGET) == 0.7
        assert await _confidence_through_get_thought(seeded) == 0.7
        assert result.structured_content["thought"]["confidence"] == 0.7

    async def test_a_repeated_name_clears_what_the_set_names(
        self, seeded: SqliteEngravaCore
    ) -> None:
        await _update(seeded, clear=["confidence", "confidence"])

        assert await _stored_confidence(seeded, TARGET) is None
        assert await _stored_confidence(seeded, BYSTANDER) == 0.4

    async def test_a_field_that_cannot_be_cleared_is_refused_and_nothing_changes(
        self, seeded: SqliteEngravaCore
    ) -> None:
        result = await _update(seeded, essence="renamed", clear=["essence"])

        assert result.is_error is True
        target = await seeded.get_thought(TARGET)
        assert target is not None
        assert (target.essence, target.confidence) == ("target essence", 0.7)


class TestOmittedAndNullLeaveTheValue:
    """Leaving ``confidence`` out and sending ``null`` both keep what is stored."""

    async def test_omitted_leaves_it_and_the_response_reads_it_back(
        self, seeded: SqliteEngravaCore
    ) -> None:
        result = await _update(seeded, priority="P1")

        assert await _stored_confidence(seeded, TARGET) == 0.7
        assert await _confidence_through_get_thought(seeded) == 0.7
        assert result.structured_content["thought"] == {
            "thought_id": TARGET,
            "essence": "target essence",
            "priority": "P1",
            "lifecycle_status": "CREATED",
            "confidence": 0.7,
            "scope": None,
            "visibility": "selective",
        }

    async def test_null_leaves_it(self, seeded: SqliteEngravaCore) -> None:
        result = await _update(seeded, confidence=None, priority="P1")

        assert await _stored_confidence(seeded, TARGET) == 0.7
        assert await _confidence_through_get_thought(seeded) == 0.7
        assert result.structured_content["thought"]["confidence"] == 0.7

    async def test_clear_null_clears_nothing(self, seeded: SqliteEngravaCore) -> None:
        await _update(seeded, clear=None, priority="P1")

        assert await _stored_confidence(seeded, TARGET) == 0.7
        assert await _confidence_through_get_thought(seeded) == 0.7

    async def test_a_value_changes_it_and_only_for_the_target(
        self, seeded: SqliteEngravaCore
    ) -> None:
        result = await _update(seeded, confidence=0.2)
        assert result.is_error is False

        assert await _stored_confidence(seeded, TARGET) == 0.2
        assert await _confidence_through_get_thought(seeded) == 0.2
        assert await _stored_confidence(seeded, BYSTANDER) == 0.4
        assert result.structured_content["thought"]["confidence"] == 0.2


class TestAValueAndAClearTogetherAreRefused:
    """Giving ``confidence`` a value and naming it in ``clear`` changes nothing."""

    async def test_refused_over_the_wire_before_the_store_is_called(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[object] = []
        real_update = seeded.update_thought

        async def _recording_update(*args: object, **kwargs: object) -> object:
            calls.append((args, kwargs))
            return await real_update(*args, **kwargs)  # type: ignore[arg-type]  # delegating

        monkeypatch.setattr(seeded, "update_thought", _recording_update)

        result = await _update(seeded, essence="renamed", confidence=0.9, clear=["confidence"])

        assert calls == []
        target = await seeded.get_thought(TARGET)
        assert target is not None
        assert (target.essence, target.confidence) == ("target essence", 0.7)
        assert await _stored_confidence(seeded, BYSTANDER) == 0.4
        assert result.is_error is True
        text = str(result.content[0].text)  # type: ignore[union-attr]  # an error result carries text
        assert "confidence" in text
        assert "clear" in text
        assert "pydantic" not in text.lower()

        # Control: the same recorder sees a call that is allowed, so the empty
        # list above is the refusal and not a recorder that observes nothing.
        await _update(seeded, essence="renamed")
        assert len(calls) == 1

    async def test_refused_by_the_implementation_with_a_curated_message(
        self, seeded: SqliteEngravaCore
    ) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await update_thought_impl(seeded, TARGET, confidence=0.9, clear=["confidence"])

        assert "confidence" in str(excinfo.value)
        assert "clear" in str(excinfo.value)
        assert await _stored_confidence(seeded, TARGET) == 0.7


class TestACallWithNeitherLeavesConfidence:
    """A call with no value for confidence and no ``clear`` leaves the confidence as stored."""

    async def test_other_fields_change_and_confidence_stays(
        self, seeded: SqliteEngravaCore
    ) -> None:
        result = await _update(seeded, essence="renamed", content="new body")

        target = await seeded.get_thought(TARGET)
        assert target is not None
        assert (target.essence, target.content, target.confidence) == ("renamed", "new body", 0.7)
        assert result.is_error is False


class TestACallNamingOnlyTheThoughtSucceeds:
    """A call that names no field to change succeeds and reports the stored confidence."""

    async def test_the_thought_id_alone_succeeds_and_reads_back_the_confidence(
        self, seeded: SqliteEngravaCore
    ) -> None:
        result = await _update(seeded)

        assert await _stored_confidence(seeded, TARGET) == 0.7
        assert await _confidence_through_get_thought(seeded) == 0.7
        assert await _stored_confidence(seeded, BYSTANDER) == 0.4
        assert result.is_error is False
        assert result.structured_content["thought"]["confidence"] == 0.7

    async def test_a_null_confidence_alone_succeeds_and_reads_back_the_confidence(
        self, seeded: SqliteEngravaCore
    ) -> None:
        result = await _update(seeded, confidence=None)

        assert await _stored_confidence(seeded, TARGET) == 0.7
        assert await _confidence_through_get_thought(seeded) == 0.7
        assert await _stored_confidence(seeded, BYSTANDER) == 0.4
        assert result.is_error is False
        assert result.structured_content["thought"]["confidence"] == 0.7


class TestASequenceOverOneSession:
    """A value, then a null, then an omission keep the value, read through get_thought."""

    async def test_a_value_then_a_null_then_an_omission_keep_the_value(
        self, seeded: SqliteEngravaCore
    ) -> None:
        server = MCPServer("update-thought-clear-sequence")
        provider = StoreProvider()
        provider.set(seeded)
        register_tools(server, provider, read_only=False)
        async with connect_client(server) as client:
            seed = await client.call_tool(
                "update_thought", {"thought_id": TARGET, "confidence": 0.5}
            )
            assert seed.is_error is False
            nulled = await client.call_tool(
                "update_thought", {"thought_id": TARGET, "confidence": None}
            )
            assert nulled.is_error is False
            after_null = await client.call_tool("get_thought", {"thought_id": TARGET})
            omitted = await client.call_tool("update_thought", {"thought_id": TARGET})
            assert omitted.is_error is False
            after_omitted = await client.call_tool("get_thought", {"thought_id": TARGET})

        assert after_null.structured_content is not None
        assert after_omitted.structured_content is not None
        assert after_null.structured_content["thought"]["confidence"] == 0.5
        assert after_omitted.structured_content["thought"]["confidence"] == 0.5
        assert nulled.structured_content["thought"]["confidence"] == 0.5
        assert omitted.structured_content["thought"]["confidence"] == 0.5


class TestTheSchemaDescribesIt:
    """``tools/list`` shows ``clear`` and says that omitting and ``null`` are the same."""

    async def test_clear_lists_exactly_the_clearable_fields_and_the_optionals_say_unchanged(
        self, seeded: SqliteEngravaCore
    ) -> None:
        server = MCPServer("update-thought-clear-schema")
        provider = StoreProvider()
        provider.set(seeded)
        register_tools(server, provider, read_only=False)
        async with connect_client(server) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        properties = tools["update_thought"].input_schema["properties"]

        array = properties["clear"]["anyOf"][0]
        assert (array["type"], array["items"]) == (
            "array",
            {"enum": ["confidence", "metadata"], "type": "string"},
        )
        assert "clear" not in tools["update_thought"].input_schema.get("required", [])
        for name in (
            "essence",
            "content",
            "priority",
            "lifecycle_status",
            "confidence",
            "metadata",
            "visibility",
        ):
            assert "null" in properties[name]["description"], name
            assert "unchanged" in properties[name]["description"], name
        assert "description" not in properties["thought_id"]
