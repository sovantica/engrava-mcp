"""``link_thoughts`` stores an edge metadata key exactly when ``list_edges`` can filter on it.

``list_edges`` filters on keys that match ``METADATA_FIELD_NAME_PATTERN`` with
``fullmatch``, and on JSON scalar values.  ``link_thoughts`` applies the same
key rule, so a client cannot write a key (``outer.inner``) it could never
filter on, and the rule is published in the ``link_thoughts`` input schema in a
form a JSON Schema validator applies to every key.

Edges stored earlier with other keys are untouched.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Annotated, Any

from engrava import EdgeRecord, EdgeType
from jsonschema import Draft202012Validator
from mcp.server.mcpserver import MCPServer
from pydantic import Field, TypeAdapter

from engrava_mcp.constants import METADATA_FIELD_NAME_PATTERN, EdgeMetadata
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import register_tools
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore
    from mcp import Client

#: Keys that probe the rule: a trailing newline, a dot, brackets, the empty
#: string, non-ASCII letters and digits, spaces, a hyphen, and accepted forms.
PROBE_KEYS = [
    "ok",
    "ok\n",
    "\nok",
    "o\nk",
    "outer.inner",
    ".",
    "a.",
    ".a",
    "tags[0]",
    "[",
    "]",
    "",
    " ",
    "a b",
    "a-b",
    "a_b",
    "_",
    "__",
    "A9",
    "0",
    "09az_AZ",
    "\u00e9",
    "caf\u00e9",
    "\u65e5\u672c",
    "\u0663",
    "\uff21",
    "a\u200b",
    "a\x00",
    "$.a",
    "a$",
    "^a",
    "x" * 300,
]


def _generated_keys() -> list[str]:
    """Generate keys from an alphabet that mixes accepted and refused characters."""
    rng = random.Random(7071)  # noqa: S311 -- a fixed seed, not a secret
    alphabet = "abcXYZ019_.-[] \n\t$^\u00e9\u65e5\u0663\uff21"
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8))) for _ in range(150)]


#: Every key the tests send: the probes and the generated ones, once each.
KEYS = list(dict.fromkeys(PROBE_KEYS + _generated_keys()))


async def _link(client: Client, key: str, *, edge_id: str) -> Any:  # noqa: ANN401 -- the tool result
    """Call ``link_thoughts`` between the two seeded thoughts with one metadata key."""
    return await client.call_tool(
        "link_thoughts",
        {
            "from_thought_id": "thought-alpha",
            "to_thought_id": "thought-beta",
            "edge_type": "ASSOCIATED",
            "edge_id": edge_id,
            "metadata": {key: 1},
        },
    )


def _server(store: SqliteEngravaCore) -> MCPServer:
    """Build a read-write server over ``store``."""
    server = MCPServer("link-thoughts-metadata-keys")
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    return server


async def _metadata_schema(server: MCPServer) -> dict[str, Any]:
    """Return the schema ``tools/list`` advertises for ``link_thoughts``' metadata."""
    async with connect_client(server) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    properties = tools["link_thoughts"].input_schema["properties"]
    return {"type": "object", "properties": {"metadata": properties["metadata"]}}


class TestWriteAndFilterAgree:
    """A key is stored by ``link_thoughts`` exactly when ``list_edges`` accepts it."""

    async def test_every_key_is_stored_exactly_when_it_can_be_filtered_on(
        self, store: SqliteEngravaCore
    ) -> None:
        stored_keys: list[str] = []
        refused_keys: list[str] = []
        async with connect_client(_server(store)) as client:
            for index, key in enumerate(KEYS):
                edge_id = f"edge-{index}"
                linked = await _link(client, key, edge_id=edge_id)
                filtered = await client.call_tool("list_edges", {"metadata_equals": {key: 1}})

                stored = linked.is_error is False
                accepted = filtered.is_error is False
                assert stored == accepted, (key, stored, accepted)
                assert stored == bool(METADATA_FIELD_NAME_PATTERN.fullmatch(key)), key

                if stored:
                    stored_keys.append(key)
                    # What was stored is what the filter finds, and the key is read back whole.
                    assert [e["edge_id"] for e in filtered.structured_content["edges"]] == [edge_id]
                    assert linked.structured_content["edge"]["metadata"] == {key: 1}
                    await client.call_tool("delete_edge", {"edge_id": edge_id})
                else:
                    refused_keys.append(key)
                    # A refused call wrote nothing.
                    assert await store.get_edges("thought-alpha") == []

        # Control: both outcomes occur, so the loop above did not pass by never
        # meeting a refusal or never meeting an acceptance.
        assert {"ok", "a_b", "A9"} <= set(stored_keys)
        assert {"ok\n", "outer.inner", "", "tags[0]", "caf\u00e9"} <= set(refused_keys)

    async def test_a_key_ending_in_a_newline_is_refused_on_both_sides(
        self, store: SqliteEngravaCore
    ) -> None:
        async with connect_client(_server(store)) as client:
            linked = await _link(client, "ok\n", edge_id="newline")
            filtered = await client.call_tool("list_edges", {"metadata_equals": {"ok\n": 1}})
        assert linked.is_error is True
        assert filtered.is_error is True
        assert await store.get_edges("thought-alpha") == []

    async def test_the_key_pattern_is_applied_by_the_server_as_fullmatch(self) -> None:
        # pydantic's default engine reads ``$`` as the end of the input, so the
        # pattern string agrees with ``fullmatch``; a compiled pattern would
        # select ``re``, which lets "ok\n" through.  Pin both halves.
        adapter = TypeAdapter(EdgeMetadata)
        for key in KEYS:
            try:
                adapter.validate_python({key: 1})
                accepted = True
            except ValueError:
                accepted = False
            assert accepted == bool(METADATA_FIELD_NAME_PATTERN.fullmatch(key)), key

    def test_a_compiled_pattern_would_let_a_trailing_newline_through(self) -> None:
        # Control for the test above: handing pydantic the compiled pattern
        # selects Python's ``re``, where ``$`` also matches before a final
        # newline, so the same check built that way accepts "ok\n".
        compiled = TypeAdapter(
            dict[Annotated[str, Field(pattern=METADATA_FIELD_NAME_PATTERN)], int]
        )
        assert compiled.validate_python({"ok\n": 1}) == {"ok\n": 1}


class TestTheAdvertisedSchema:
    """A JSON Schema validator reading ``tools/list`` refuses what the server refuses."""

    async def test_property_names_are_stated_and_values_stay_scalars(
        self, store: SqliteEngravaCore
    ) -> None:
        schema = await _metadata_schema(_server(store))
        branch = schema["properties"]["metadata"]["anyOf"][0]

        assert "patternProperties" not in branch
        assert branch["propertyNames"] == {
            "pattern": "^[A-Za-z0-9_]+$",
            "not": {"pattern": "[^A-Za-z0-9_]"},
        }
        assert [b["type"] for b in branch["additionalProperties"]["anyOf"]] == [
            "string",
            "integer",
            "number",
            "boolean",
            "null",
        ]

    async def test_a_validator_and_the_server_refuse_the_same_keys(
        self, store: SqliteEngravaCore
    ) -> None:
        schema = await _metadata_schema(_server(store))
        validator = Draft202012Validator(schema)
        async with connect_client(_server(store)) as client:
            for index, key in enumerate(KEYS):
                by_validator = validator.is_valid({"metadata": {key: 1}})
                by_server = (await _link(client, key, edge_id=f"edge-{index}")).is_error is False
                assert by_validator == by_server == bool(METADATA_FIELD_NAME_PATTERN.fullmatch(key))
                if by_server:
                    await client.call_tool("delete_edge", {"edge_id": f"edge-{index}"})

    async def test_a_nested_value_is_refused_by_both(self, store: SqliteEngravaCore) -> None:
        schema = await _metadata_schema(_server(store))
        validator = Draft202012Validator(schema)
        async with connect_client(_server(store)) as client:
            for value in ({"a": 1}, [1]):
                linked = await client.call_tool(
                    "link_thoughts",
                    {
                        "from_thought_id": "thought-alpha",
                        "to_thought_id": "thought-beta",
                        "edge_type": "ASSOCIATED",
                        "metadata": {"ok": value},
                    },
                )
                assert linked.is_error is True
                assert validator.is_valid({"metadata": {"ok": value}}) is False
        assert await store.get_edges("thought-alpha") == []

    def test_a_pattern_on_the_key_type_alone_would_let_other_keys_through(self) -> None:
        # The trap the published form avoids: a pattern on the key type becomes
        # ``patternProperties``, which a JSON Schema validator applies only to
        # keys that match, so a dotted key passes unconstrained.
        keyed = TypeAdapter(
            dict[Annotated[str, Field(pattern="^[A-Za-z0-9_]+$")], int]
        ).json_schema()
        assert "patternProperties" in keyed
        assert "propertyNames" not in keyed
        assert Draft202012Validator(keyed).is_valid({"a.b": 1}) is True


class TestADottedKeyIsRefusedOnBothSides:
    """A key such as ``outer.inner`` is refused by ``link_thoughts`` and by ``list_edges``."""

    async def test_link_and_filter_both_refuse_it_and_nothing_is_stored(
        self, store: SqliteEngravaCore
    ) -> None:
        async with connect_client(_server(store)) as client:
            created = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "ASSOCIATED",
                    "metadata": {"outer.inner": 1},
                },
            )
            filtered = await client.call_tool("list_edges", {"metadata_equals": {"outer.inner": 1}})
            listed = await client.call_tool("list_edges", {})

        assert await store.get_edges("thought-alpha") == []
        assert listed.structured_content["edges"] == []
        assert created.is_error is True
        assert created.structured_content is None
        assert filtered.is_error is True
        assert "metadata filter is invalid" in str(filtered.content[0].text).lower()


class TestEdgesStoredEarlierAreUntouched:
    """An edge stored with a key outside the rule stays readable and listable."""

    async def test_an_old_edge_keeps_its_key(self, store: SqliteEngravaCore) -> None:
        await store.create_edge(
            EdgeRecord(
                edge_id="old",
                from_thought_id="thought-alpha",
                to_thought_id="thought-beta",
                edge_type=EdgeType.ASSOCIATED,
                weight=0.5,
                created_cycle=0,
                metadata={"outer.inner": 1},
            )
        )
        async with connect_client(_server(store)) as client:
            listed = await client.call_tool("list_edges", {})
            fetched = await client.call_tool("get_edges", {"thought_id": "thought-alpha"})
            linked = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "DEPENDS_ON",
                    "metadata": {"fine": True},
                },
            )

        assert [e["metadata"] for e in listed.structured_content["edges"]] == [{"outer.inner": 1}]
        assert fetched.structured_content["edges"][0]["metadata"] == {"outer.inner": 1}
        assert linked.is_error is False
        old = [e for e in await store.get_edges("thought-alpha") if e.edge_id == "old"]
        assert [e.metadata for e in old] == [{"outer.inner": 1}]
