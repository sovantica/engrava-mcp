"""``invalidate_thought`` and ``invalidate_edge`` close a validity window.

What these tests pin, over the wire unless a test says otherwise:

* ``query_memory`` runs ``FIND`` with the temporal predicates, and says so;
* both tools carry the destructive annotation (``invalidate_edge`` idempotent,
  ``invalidate_thought`` not), require ``valid_until``,
  and exist only in read-write mode;
* the timestamp check accepts and refuses exactly what engrava's own records do, on
  both sides of the range limits, before any store call, and engrava receives the
  caller's own string;
* each response, the record read back, and a repeat that sets an earlier bound back;
* a failure of ``invalidate_thought`` is answered from one read of the stored row, with a
  value compared as an instant (a damaged record is answered with no read);
* ``invalidate_edge`` words an unknown edge and every other refusal of the store itself;
* a lost concurrency guard and a lock timeout name the kind of record and its reader;
* the wording stays clear of the vocabulary of erasure.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import aiosqlite
import pytest
from engrava import (
    CorruptRecordError,
    DefaultEngravaHooks,
    EdgeNotFoundError,
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtNotFoundError,
    ThoughtRecord,
    ThoughtType,
    WriteContentionError,
    WriteLockTimeoutError,
    parse,
)
from engrava.mindql.executor import mindql_now
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import TextContent
from pydantic import ValidationError

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.errors import EntityKind, _holds, _stale_data_message, _tool_errors
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import (
    _WRITE_DESTRUCTIVE,
    _WRITE_DESTRUCTIVE_REPEATED,
    register_tools,
)
from engrava_mcp.server import READ_ONLY_ENV_VAR, SERVER_NAME
from engrava_mcp.tools.timestamps import (
    MALFORMED_VALID_UNTIL_MESSAGE,
    NO_UTC_FORM_VALID_UNTIL_MESSAGE,
    parse_valid_until,
)
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mcp import Client

README = Path(__file__).parent.parent / "README.md"

#: Words a closed validity window is never described with (compared case-insensitively).
RESERVED_WORDS = ("erase", "erasure", "retention", "policy", "audit", "attest", "compliance")

#: The sentence for a ``ValueError`` from ``invalidate_thought`` after the caller's timestamp
#: has been checked: it names every cause that remains.
THOUGHT_CAUSES = (
    "The store reported an error that can mean valid_until is earlier than the "
    "thought's valid_from, that a stored bound is not a readable timestamp, or that "
    "the stored thought fails validation when rewritten (for example, metadata over "
    "the size limit)."
)


def _text(result: Any) -> str:  # noqa: ANN401 -- a call result, only its text block is read
    """Return the text of a result's first block."""
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def _thought(thought_id: str, **fields: Any) -> ThoughtRecord:  # noqa: ANN401 -- model fields
    """Build a thought record, with its window fields as given."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence=f"essence of {thought_id}",
        content=f"content of {thought_id}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.CREATED,
        source="test",
        **fields,
    )


def _edge(edge_id: str, source: str, target: str, **fields: Any) -> EdgeRecord:  # noqa: ANN401
    """Build an edge record, with its window fields as given."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=source,
        to_thought_id=target,
        edge_type=EdgeType.ASSOCIATED,
        weight=0.5,
        created_cycle=0,
        **fields,
    )


@contextlib.asynccontextmanager
async def _open_store(
    hooks: DefaultEngravaHooks | None = None,
    **options: Any,  # noqa: ANN401 -- store options
) -> AsyncIterator[tuple[SqliteEngravaCore, aiosqlite.Connection]]:
    """Open an in-memory store, seeded, with its connection.

    The seed holds three thoughts (``plain``, ``windowed`` with a ``valid_from`` of
    2026-05-01 and ``other``) and two edges from them to ``other`` (``edge-plain`` and
    ``edge-windowed``, the second with the same ``valid_from``).
    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    backend = SqliteEngravaCore(connection, hooks=hooks, **options)
    await backend.ensure_schema()
    try:
        await backend.create_thought(_thought("plain"))
        await backend.create_thought(_thought("windowed", valid_from="2026-05-01T00:00:00Z"))
        await backend.create_thought(_thought("other"))
        await backend.create_edge(_edge("edge-plain", "plain", "other"))
        await backend.create_edge(
            _edge("edge-windowed", "windowed", "other", valid_from="2026-05-01T00:00:00Z")
        )
        yield backend, connection
    finally:
        await connection.close()


def _recording(
    original: Callable[..., Awaitable[object]], name: str, seen: dict[str, tuple[object, ...]]
) -> Callable[..., Awaitable[object]]:
    """Wrap a store method so the positional arguments of its call are kept in ``seen``."""

    async def _record(*args: object, **kwargs: object) -> object:
        seen[name] = args
        assert kwargs == {}
        return await original(*args)

    return _record


@contextlib.asynccontextmanager
async def _client_for(store: SqliteEngravaCore) -> AsyncIterator[Client]:
    """Connect a client whose tools write through ``store``."""
    server: MCPServer = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    async with connect_client(server) as client:
        yield client


@pytest.fixture
async def seeded() -> AsyncIterator[SqliteEngravaCore]:
    """Yield the seeded in-memory store."""
    async with _open_store() as (store, _connection):
        yield store


async def _thought_bounds(store: SqliteEngravaCore, thought_id: str) -> tuple[str | None, ...]:
    """Return a thought's stored ``valid_from`` and ``valid_until``."""
    record = await store.get_thought(thought_id)
    assert record is not None
    return (record.valid_from, record.valid_until)


async def _stored_row(store: SqliteEngravaCore, thought_id: str) -> dict[str, Any]:
    """Return the stored columns of a thought, as a ``FIND`` reads them."""
    found = await store.execute_mindql(parse(f"FIND thoughts WHERE thought_id = '{thought_id}'"))
    return dict(found.rows[0])


async def _edge_bounds(store: SqliteEngravaCore, thought_id: str) -> dict[str, str | None]:
    """Return each edge of a thought, by id, with its stored ``valid_until``."""
    return {e.edge_id: e.valid_until for e in await store.get_edges(thought_id)}


def _use_file_database(
    monkeypatch: pytest.MonkeyPatch, database: Path, *, journal: bool = False
) -> None:
    """Point the server at ``database``, optionally through a journal-enabled configuration."""
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    if journal:
        config_path = database.with_suffix(".yaml")
        config_path.write_text(
            f"database:\n  path: {database}\njournal:\n  enabled: true\n", encoding="utf-8"
        )
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))
    else:
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)


class TestFindTemporalPredicates:
    """``query_memory`` runs a ``FIND`` with ``valid_at`` and ``valid_now``, and says so."""

    async def _seed_windows(self, store: SqliteEngravaCore) -> None:
        for thought_id, valid_from, valid_until in (
            ("closed-early", "2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z"),
            ("opens-later", "2026-04-01T00:00:00Z", None),
            ("long-closed", "2019-01-01T00:00:00Z", "2020-01-01T00:00:00Z"),
            ("always", None, None),
        ):
            await store.create_thought(
                _thought(thought_id, valid_from=valid_from, valid_until=valid_until)
            )

    async def _ids(self, client: Client, query: str) -> set[str]:
        result = await client.call_tool("query_memory", {"query": query})
        assert not result.is_error, _text(result)
        assert result.structured_content is not None
        return {row["thought_id"] for row in result.structured_content["rows"]}

    @pytest.mark.parametrize(
        ("moment", "expected"),
        [
            ("2026-02-01T00:00:00Z", {"closed-early", "always"}),
            ("2026-05-01T00:00:00Z", {"opens-later", "always"}),
        ],
    )
    async def test_a_valid_at_find_keeps_the_thoughts_whose_window_covers_the_moment(
        self, moment: str, expected: set[str]
    ) -> None:
        async with _open_store() as (store, _connection):
            await self._seed_windows(store)
            async with _client_for(store) as client:
                found = await self._ids(client, f"FIND thoughts WHERE valid_at '{moment}'")
        assert found - {"plain", "windowed", "other"} == expected

    @pytest.mark.parametrize("predicate", ["valid_now", "valid_at '2026-06-01T00:00:00Z'"])
    async def test_the_predicates_are_refused_for_actions(self, predicate: str) -> None:
        async with _open_store() as (store, _connection), _client_for(store) as client:
            result = await client.call_tool(
                "query_memory", {"query": f"FIND actions WHERE {predicate}"}
            )
        assert result.is_error
        assert "not supported" in _text(result)

    async def test_a_valid_now_find_keeps_the_thoughts_open_now(self) -> None:
        # The query clock is pinned to an instant that suits the windows seeded above.
        token = mindql_now.set("2026-05-01T00:00:00+00:00")
        try:
            async with _open_store() as (store, _connection):
                await self._seed_windows(store)
                async with _client_for(store) as client:
                    found = await self._ids(client, "FIND thoughts WHERE valid_now")
        finally:
            mindql_now.reset(token)
        assert {"opens-later", "always"} <= found
        assert found.isdisjoint({"closed-early", "long-closed"})

    async def test_a_valid_at_find_reaches_a_window_the_tool_just_closed(self) -> None:
        async with _open_store() as (store, _connection), _client_for(store) as client:
            before = await self._ids(client, "FIND thoughts WHERE valid_at '2026-07-01T00:00:00Z'")
            closed = await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01T00:00:00Z"}
            )
            assert not closed.is_error, _text(closed)
            after = await self._ids(client, "FIND thoughts WHERE valid_at '2026-07-01T00:00:00Z'")
            earlier = await self._ids(client, "FIND thoughts WHERE valid_at '2026-05-15T00:00:00Z'")
        assert "plain" in before
        assert "plain" not in after
        assert "plain" in earlier

    async def test_the_description_and_the_readme_say_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_file_database(monkeypatch, tmp_path / "find.db")
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "query_memory")
        description = tool.description or ""
        assert "valid_at" in description
        assert "valid_now" in description
        readme = README.read_text(encoding="utf-8")
        assert "`FIND thoughts` and `FIND edges` also take the temporal predicates" in readme
        assert "FIND thoughts and FIND edges also take" in description
        assert "FIND actions refuses them" in description


class TestTheTools:
    """``tools/list``: the annotation, the required argument, and the mode."""

    @pytest.fixture(autouse=True)
    def _database(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _use_file_database(monkeypatch, tmp_path / "tools.db")

    async def _tools(self) -> dict[str, Any]:
        async with connect_client(build_server()) as client:
            return {tool.name: tool for tool in (await client.list_tools()).tools}

    @pytest.mark.parametrize(
        ("name", "idempotent"), [("invalidate_thought", False), ("invalidate_edge", True)]
    )
    async def test_the_annotation_is_destructive_and_idempotent_only_for_the_edge(
        self, name: str, idempotent: bool
    ) -> None:
        tool = (await self._tools())[name]
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is False
        assert tool.annotations.destructive_hint is True
        assert tool.annotations.idempotent_hint is idempotent

    def test_the_annotation_constants_are_those(self) -> None:
        assert _WRITE_DESTRUCTIVE_REPEATED.read_only_hint is False
        assert _WRITE_DESTRUCTIVE_REPEATED.destructive_hint is True
        assert _WRITE_DESTRUCTIVE_REPEATED.idempotent_hint is False
        assert _WRITE_DESTRUCTIVE.read_only_hint is False
        assert _WRITE_DESTRUCTIVE.destructive_hint is True
        assert _WRITE_DESTRUCTIVE.idempotent_hint is True

    @pytest.mark.parametrize(
        ("name", "identifier"),
        [("invalidate_thought", "thought_id"), ("invalidate_edge", "edge_id")],
    )
    async def test_both_arguments_are_required_and_valid_until_has_no_default(
        self, name: str, identifier: str
    ) -> None:
        schema = (await self._tools())[name].input_schema
        assert sorted(schema["required"]) == sorted([identifier, "valid_until"])
        assert set(schema["properties"]) == {identifier, "valid_until"}
        assert "default" not in schema["properties"]["valid_until"]
        # engrava enforces no constraint on the text beyond its being a timestamp, and the
        # schema publishes none: the timestamp check is the tool's own.
        assert schema["properties"]["valid_until"]["type"] == "string"
        assert set(schema["properties"]["valid_until"]) <= {"type", "title"}

    @pytest.mark.parametrize("name", ["invalidate_thought", "invalidate_edge"])
    async def test_a_call_without_valid_until_is_refused_and_changes_nothing(
        self, name: str
    ) -> None:
        identifier = "thought_id" if name == "invalidate_thought" else "edge_id"
        async with connect_client(build_server()) as client:
            stored = await client.call_tool("store_thought", {"essence": "e", "content": "c"})
            assert stored.structured_content is not None
            thought_id = stored.structured_content["thought"]["thought_id"]
            result = await client.call_tool(name, {identifier: thought_id})
            read = await client.call_tool("get_thought", {"thought_id": thought_id})
        assert result.is_error
        assert _text(result) == f"Error executing tool {name}: valid_until is required."
        assert read.structured_content is not None
        assert read.structured_content["thought"]["valid_until"] is None

    async def test_both_are_absent_in_read_only_mode(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        async with connect_client(build_server()) as client:
            read_write_names = {tool.name for tool in (await client.list_tools()).tools}
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "true")
        async with connect_client(build_server()) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            refused = [
                await client.call_tool(
                    "invalidate_thought", {"thought_id": "x", "valid_until": "2026-06-01"}
                ),
                await client.call_tool(
                    "invalidate_edge", {"edge_id": "x", "valid_until": "2026-06-01"}
                ),
            ]
        assert {"invalidate_thought", "invalidate_edge"} <= read_write_names
        assert names.isdisjoint({"invalidate_thought", "invalidate_edge"})
        assert all(result.is_error for result in refused)

    async def test_the_descriptions_state_the_contract(self) -> None:
        tools = await self._tools()
        thought = tools["invalidate_thought"].description or ""
        edge = tools["invalidate_edge"].description or ""
        for description in (thought, edge):
            assert "Not a delete" in description
            assert "(no cascade)" in description
            assert "An earlier valid_until is overwritten." in description
            assert "sets it back" in description
            assert "cannot be reopened through this server" in description
            assert "ISO-8601" in description
            assert "read as UTC" in description
        assert "No other record's validity is changed (no cascade)" in thought
        assert "No other record's validity is changed (no cascade)" in edge
        assert "expiry cleanup on writes" in thought

    async def test_neither_the_descriptions_nor_the_readme_use_the_words_of_erasure(self) -> None:
        tools = await self._tools()
        readme = README.read_text(encoding="utf-8")
        start = readme.index("`invalidate_thought` and `invalidate_edge` close")
        paragraph = readme[start : readme.index("\n\n", start)].lower()
        texts = [
            (tools[name].description or "").lower()
            for name in ("invalidate_thought", "invalidate_edge")
        ] + [paragraph]
        for text in texts:
            for word in RESERVED_WORDS:
                assert word not in text, word

    async def test_the_readme_lists_both_tools(self) -> None:
        readme = README.read_text(encoding="utf-8")
        assert "- **Tools (19):**" in readme
        assert "`invalidate_thought`, `invalidate_edge` (write" in readme


#: A value, and what the timestamp check must make of it: accepted, refused as malformed,
#: or refused as a valid timestamp with no UTC form.
OK, MALFORMED, NO_UTC_FORM = "ok", "malformed", "no UTC form"
TIMESTAMPS = [
    ("2026-06-01T00:00:00Z", OK),
    ("2026-06-01T00:00:00", OK),
    ("2026-06-01 12:30:00+05:30", OK),
    ("20260601T000000", OK),
    ("2026-06-01", OK),
    ("2026-W23-1", OK),
    ("2026-06-01T10:00:00.123456+00:00", OK),
    # The two ends of the datetime range, and offsets that move away from them.
    ("0001-01-01T00:00:00", OK),
    ("0001-01-01T00:00:00+00:00", OK),
    ("0001-01-01T00:00:00-01:00", OK),
    ("0001-01-01T00:00:00Z", OK),
    ("9999-12-31T23:59:59", OK),
    ("9999-12-31T23:59:59+00:00", OK),
    ("9999-12-31T23:59:59+01:00", OK),
    ("9999-12-31T23:59:59.999999+00:00", OK),
    # An offset that pushes the instant past either end has no UTC form.
    ("0001-01-01T00:00:00+01:00", NO_UTC_FORM),
    ("0001-01-01T00:59:59+01:00", NO_UTC_FORM),
    ("9999-12-31T23:59:59-01:00", NO_UTC_FORM),
    ("9999-12-31T23:00:00-23:59", NO_UTC_FORM),
    # Not a timestamp.
    ("", MALFORMED),
    ("  ", MALFORMED),
    ("tomorrow", MALFORMED),
    ("2026-13-01", MALFORMED),
    ("2026-06-31", MALFORMED),
    ("2026-06-01T25:00:00", MALFORMED),
    ("2026-06-01T00:00:00+99:00", MALFORMED),
    ("0000-01-01T00:00:00", MALFORMED),
    ("10000-01-01T00:00:00", MALFORMED),
]


def _outcome_of_the_check(value: str) -> str:
    """Run the wrapper's timestamp check and say what it made of ``value``."""
    try:
        parse_valid_until(value)
    except Exception as exc:
        text = str(exc)
        if text == MALFORMED_VALID_UNTIL_MESSAGE:
            return MALFORMED
        if text == NO_UTC_FORM_VALID_UNTIL_MESSAGE:
            return NO_UTC_FORM
        msg = f"unexpected refusal: {text!r}"
        raise AssertionError(msg) from exc
    return OK


class TestTheTimestampCheck:
    """One check, with two messages, that agrees with engrava's records everywhere."""

    @pytest.mark.parametrize(("value", "expected"), TIMESTAMPS)
    def test_the_check_gives_the_outcome_listed(self, value: str, expected: str) -> None:
        assert _outcome_of_the_check(value) == expected

    @pytest.mark.parametrize(("value", "expected"), TIMESTAMPS)
    def test_engrava_s_thought_and_edge_models_accept_exactly_what_the_check_accepts(
        self, value: str, expected: str
    ) -> None:
        accepted_by_check = _outcome_of_the_check(value) == OK
        for build in (
            lambda v: _thought("t", valid_until=v),
            lambda v: _edge("e", "a", "b", valid_until=v),
        ):
            try:
                build(value)
            except ValidationError:
                accepted_by_engrava = False
            else:
                accepted_by_engrava = True
            assert accepted_by_engrava is accepted_by_check, value
        assert (expected == OK) is accepted_by_check

    def test_the_instant_is_the_one_engrava_stores(self) -> None:
        for value in ("2026-06-01T12:30:00+05:30", "2026-06-01T07:00:00", "20260601T070000Z"):
            record = _thought("t", valid_until=value)
            assert record.valid_until is not None
            assert parse_valid_until(value) == datetime.datetime.fromisoformat(record.valid_until)
            assert parse_valid_until(value).tzinfo == datetime.UTC

    def test_the_two_messages_name_the_argument_and_never_repeat_the_value(self) -> None:
        for message in (MALFORMED_VALID_UNTIL_MESSAGE, NO_UTC_FORM_VALID_UNTIL_MESSAGE):
            assert message.startswith("valid_until ")
        assert MALFORMED_VALID_UNTIL_MESSAGE != NO_UTC_FORM_VALID_UNTIL_MESSAGE

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ("zq-not-a-time", MALFORMED_VALID_UNTIL_MESSAGE),
            ("0001-01-01T00:00:00+01:00", NO_UTC_FORM_VALID_UNTIL_MESSAGE),
        ],
    )
    @pytest.mark.parametrize(
        ("tool", "identifier", "target"),
        [
            ("invalidate_thought", "thought_id", "plain"),
            ("invalidate_edge", "edge_id", "edge-plain"),
        ],
    )
    async def test_a_refused_value_never_reaches_the_store_and_changes_nothing(  # noqa: PLR0917 -- test parameters
        self,
        monkeypatch: pytest.MonkeyPatch,
        tool: str,
        identifier: str,
        target: str,
        value: str,
        message: str,
    ) -> None:
        async with _open_store() as (store, _connection):
            calls: list[object] = []

            async def _spy(*args: object, **kwargs: object) -> NoReturn:
                calls.append(args)
                raise AssertionError

            for method in ("invalidate_thought", "invalidate_edge", "execute_mindql"):
                monkeypatch.setattr(store, method, _spy)
            async with _client_for(store) as client:
                result = await client.call_tool(tool, {identifier: target, "valid_until": value})
            assert result.is_error
            assert _text(result) == f"Error executing tool {tool}: {message}"
            assert value not in _text(result)
            assert calls == []

    @pytest.mark.parametrize(
        "value", ["2026-06-01 12:00:00+02:00", "2026-06-01T10:00:00Z", "20260601"]
    )
    async def test_engrava_receives_the_callers_own_string(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        async with _open_store() as (store, _connection):
            seen: dict[str, tuple[object, ...]] = {}
            for name in ("invalidate_thought", "invalidate_edge"):
                monkeypatch.setattr(store, name, _recording(getattr(store, name), name, seen))
            async with _client_for(store) as client:
                await client.call_tool(
                    "invalidate_thought", {"thought_id": "plain", "valid_until": value}
                )
                await client.call_tool(
                    "invalidate_edge", {"edge_id": "edge-plain", "valid_until": value}
                )
        assert seen["invalidate_thought"] == ("plain", value)
        assert seen["invalidate_edge"] == ("edge-plain", value)


class TestInvalidateThought:
    """The window of a thought is closed, read back, and set again."""

    async def test_a_thought_is_invalidated_and_read_back_in_utc(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought",
                {"thought_id": "plain", "valid_until": "2026-06-01T12:00:00+02:00"},
            )
            assert not result.is_error, _text(result)
            assert result.structured_content == {
                "thought": {
                    "thought_id": "plain",
                    "valid_from": None,
                    "valid_until": "2026-06-01T10:00:00+00:00",
                }
            }
            read = await client.call_tool("get_thought", {"thought_id": "plain"})
        assert read.structured_content is not None
        assert read.structured_content["thought"]["valid_until"] == "2026-06-01T10:00:00+00:00"

    async def test_the_thought_stays_stored_and_its_edges_are_not_changed(
        self, seeded: SqliteEngravaCore
    ) -> None:
        before = await _stored_row(seeded, "plain")
        edges_before = await _edge_bounds(seeded, "plain")
        async with _client_for(seeded) as client:
            await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
        after = await _stored_row(seeded, "plain")
        changed = {key for key in before if before[key] != after[key]}
        assert changed == {"valid_until", "updated_at", "revision"}
        assert await _edge_bounds(seeded, "plain") == edges_before == {"edge-plain": None}

    async def test_the_response_carries_a_valid_from_set_before(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought", {"thought_id": "windowed", "valid_until": "2026-06-01"}
            )
        assert result.structured_content == {
            "thought": {
                "thought_id": "windowed",
                "valid_from": "2026-05-01T00:00:00+00:00",
                "valid_until": "2026-06-01T00:00:00+00:00",
            }
        }

    async def test_a_repeat_with_an_earlier_value_sets_it_back(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            for value, expected in (
                ("2026-07-01", "2026-07-01T00:00:00+00:00"),
                ("2026-06-01", "2026-06-01T00:00:00+00:00"),
                ("2026-06-01", "2026-06-01T00:00:00+00:00"),
            ):
                result = await client.call_tool(
                    "invalidate_thought", {"thought_id": "plain", "valid_until": value}
                )
                assert not result.is_error, _text(result)
                assert (await _thought_bounds(seeded, "plain"))[1] == expected

    async def test_a_repeat_is_observable_so_the_tool_is_not_idempotent(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
            first = await _stored_row(seeded, "plain")
            await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
            second = await _stored_row(seeded, "plain")
        assert second["valid_until"] == first["valid_until"]
        assert second["revision"] == first["revision"] + 1
        assert second["updated_at"] != first["updated_at"]

    async def test_an_unknown_thought_gets_the_not_found_message(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought", {"thought_id": "no-such", "valid_until": "2026-06-01"}
            )
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_thought: No thought exists with id "
            "'no-such'. Check the identifier, or use search_memory or list_memory to find it."
        )

    async def test_an_inverted_interval_says_what_the_store_reported_and_changes_nothing(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought", {"thought_id": "windowed", "valid_until": "2026-04-01"}
            )
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_thought: A read just now does not show the "
            "requested values for 'windowed', and whether this call applied them could not "
            f"be confirmed. {THOUGHT_CAUSES} Read the thought with get_thought before retrying."
        )
        # The store's own text, with the values the caller sent, is not passed on.
        assert "inverted" not in _text(result)
        assert "2026-05-01" not in _text(result)
        assert await _thought_bounds(seeded, "windowed") == ("2026-05-01T00:00:00+00:00", None)


class TestExpiryCleanupDuringTheCall:
    """No other record's validity is changed, but a store's own expiry cleanup may run."""

    async def test_a_configured_cleanup_can_remove_an_expired_connected_thought(self) -> None:
        async with _open_store(ttl_strategy="delete", ttl_check_every_n=1) as (store, _c):
            past = "2020-01-01T00:00:00+00:00"
            await store.create_thought(_thought("doomed", expires_at=past))
            await store.create_edge(_edge("edge-doomed", "plain", "doomed"))
            async with _client_for(store) as client:
                result = await client.call_tool(
                    "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
                )
            assert not result.is_error, _text(result)
            assert await store.get_thought("doomed") is None
            assert "edge-doomed" not in await _edge_bounds(store, "plain")
            # The thought's own other edge keeps its window: nothing cascades.
            assert (await _edge_bounds(store, "plain")).get("edge-plain") is None

    async def test_without_that_configuration_the_edges_stay(
        self, seeded: SqliteEngravaCore
    ) -> None:
        await seeded.create_thought(_thought("doomed", expires_at="2020-01-01T00:00:00+00:00"))
        await seeded.create_edge(_edge("edge-doomed", "plain", "doomed"))
        async with _client_for(seeded) as client:
            await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
        assert "edge-doomed" in await _edge_bounds(seeded, "plain")


class TestInvalidateThoughtAfterTheCommit:
    """A failure after the change is stored is answered from one read of the stored row."""

    @staticmethod
    def _fail_cleanup(store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make the step the store runs after a write fail, with the write already stored."""

        async def _failing(*, exclude_id: str | None = None) -> None:
            msg = "cleanup of another record failed"
            raise ValueError(msg)

        monkeypatch.setattr(store, "_maybe_auto_cleanup", _failing)

    async def test_a_failure_after_the_commit_says_the_values_are_in_place(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fail_cleanup(seeded, monkeypatch)
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought",
                {"thought_id": "plain", "valid_until": "2026-06-01T12:00:00+02:00"},
            )
        # The stored instant is spelled in UTC and the request in another offset: the
        # read compares instants, so it finds the value in place.
        assert (await _thought_bounds(seeded, "plain"))[1] == "2026-06-01T10:00:00+00:00"
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_thought: A read just now found the requested "
            "values in place for 'plain', so the call need not be repeated. The call "
            "itself still reported an error."
        )
        assert "later step" not in _text(result)
        assert "failed afterwards" not in _text(result)

    async def test_a_lock_timeout_with_the_value_already_stored_says_so_without_a_later_step(
        self,
    ) -> None:
        async with _open_store(write_lock_acquire_timeout_seconds=0.05) as (store, _connection):
            await store.invalidate_thought("plain", "2026-06-01T10:00:00+00:00")
            window_open = asyncio.Event()
            close_window = asyncio.Event()

            async def _hold_the_window() -> None:
                async with store.suspend_auto_commit():
                    window_open.set()
                    await close_window.wait()

            holder = asyncio.create_task(_hold_the_window())
            try:
                await window_open.wait()
                async with _client_for(store) as client:
                    result = await client.call_tool(
                        "invalidate_thought",
                        {"thought_id": "plain", "valid_until": "2026-06-01T12:00:00+02:00"},
                    )
            finally:
                close_window.set()
                await holder
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_thought: A read just now found the requested "
            "values in place for 'plain', so the call need not be repeated. The call "
            "itself still reported an error."
        )
        assert "later step" not in _text(result)

    async def test_a_competing_write_and_a_validation_error_about_another_record(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The step after the commit raises pydantic's ValidationError about another record,
        # while a competing write has already replaced the requested valid_until. The read
        # does not show the requested value, and the sentence is the field report, never
        # the three causes of a ValueError (a ValidationError is one, and takes precedence).
        async with _open_store() as (store, connection):

            async def _compete_then_fail(*, exclude_id: str | None = None) -> None:
                await connection.execute(
                    "UPDATE thought SET valid_until = ? WHERE thought_id = ?",
                    ("2030-01-01T00:00:00+00:00", "plain"),
                )
                await connection.commit()
                ThoughtRecord(  # raises ValidationError, about the field essence
                    thought_id="other-record",
                    thought_type=ThoughtType.NOTE,
                    essence="",
                    content="c",
                    priority=Priority.P3,
                    lifecycle_status=LifecycleStatus.CREATED,
                    source="test",
                )

            monkeypatch.setattr(store, "_maybe_auto_cleanup", _compete_then_fail)
            async with _client_for(store) as client:
                result = await client.call_tool(
                    "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
                )
            assert (await _thought_bounds(store, "plain"))[1] == "2030-01-01T00:00:00+00:00"
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_thought: A read just now does not show the "
            "requested values for 'plain', and whether this call applied them could not be "
            "confirmed. The store reported invalid fields (check: essence). Read the thought "
            "with get_thought before retrying."
        )
        assert "can mean valid_until is earlier" not in _text(result)

    @pytest.mark.parametrize(
        ("failure", "detail"),
        [
            (
                WriteContentionError(operation="invalidate_thought", attempts=1),
                "The store was busy.",
            ),
            (WriteLockTimeoutError(timeout_seconds=1.0), "The store was busy."),
            (
                StaleDataError(entity_type="ThoughtRecord", entity_id="plain", expected_version=1),
                "Another write changed the thought.",
            ),
            (ThoughtNotFoundError("plain"), None),
            (RuntimeError("an extension failed"), None),
        ],
        ids=["contention", "lock-timeout", "stale", "not-found-by-a-provider", "unnamed"],
    )
    async def test_a_failure_before_any_write_says_the_values_are_not_shown(
        self,
        seeded: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        failure: Exception,
        detail: str | None,
    ) -> None:
        async def _failing(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise failure

        monkeypatch.setattr(type(seeded), "invalidate_thought", _failing)
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
        tail = f" {detail}" if detail else ""
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_thought: A read just now does not show the "
            "requested values for 'plain', and whether this call applied them could not be "
            f"confirmed.{tail} Read the thought with get_thought before retrying."
        )
        assert "an extension failed" not in _text(result)

    async def test_a_failed_read_back_says_the_change_could_not_be_confirmed(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _failing(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise WriteContentionError(operation="invalidate_thought", attempts=1)

        async def _unreadable(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            msg = "the confirming read failed"
            raise RuntimeError(msg)

        monkeypatch.setattr(type(seeded), "invalidate_thought", _failing)
        monkeypatch.setattr(type(seeded), "execute_mindql", _unreadable)
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_thought: Whether the change to 'plain' is in "
            "place could not be confirmed, because the confirming read failed too. Read the "
            "thought back with get_thought before retrying."
        )

    async def test_a_damaged_thought_gets_the_damaged_record_message_and_no_read(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reads: list[object] = []

        async def _damaged(self: SqliteEngravaCore, thought_id: str, *args: object) -> NoReturn:
            damaged = CorruptRecordError("thought", thought_id, ("metadata_json",), ("ValueError",))
            raise damaged

        async def _counting(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            reads.append(args)
            raise AssertionError

        monkeypatch.setattr(type(seeded), "invalidate_thought", _damaged)
        monkeypatch.setattr(type(seeded), "execute_mindql", _counting)
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
        assert result.is_error
        assert "A stored thought could not be read" in _text(result)
        assert reads == []

    async def test_a_failure_is_answered_from_exactly_one_read_of_the_stored_row(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        finds: list[object] = []
        real_find = type(seeded).execute_mindql

        async def _failing(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise WriteContentionError(operation="invalidate_thought", attempts=1)

        async def _counting(self: SqliteEngravaCore, query: object, **kwargs: object) -> object:
            finds.append(query)
            return await real_find(self, query, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(type(seeded), "invalidate_thought", _failing)
        monkeypatch.setattr(type(seeded), "execute_mindql", _counting)
        async with _client_for(seeded) as client:
            await client.call_tool(
                "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
            )
        assert len(finds) == 1

    @pytest.mark.parametrize("applied", [True, False], ids=["applied", "not-applied"])
    async def test_the_read_compares_the_stored_row_not_a_hooks_view(
        self, monkeypatch: pytest.MonkeyPatch, applied: bool
    ) -> None:
        class _ShowsAnotherBound(DefaultEngravaHooks):
            def __init__(self) -> None:
                self.shown: str | None = None

            async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
                if self.shown is None:
                    return thought
                return thought.model_copy(update={"valid_until": self.shown})

        hooks = _ShowsAnotherBound()
        async with _open_store(hooks=hooks) as (store, _connection):
            if applied:
                # The bound is stored; the hook shows another.
                self._fail_cleanup(store, monkeypatch)
                hooks.shown = "2031-01-01T00:00:00+00:00"
            else:
                # Nothing is stored; the hook shows exactly what was requested.
                async def _contended(
                    self: SqliteEngravaCore, *args: object, **kwargs: object
                ) -> NoReturn:
                    raise WriteContentionError(operation="invalidate_thought", attempts=1)

                monkeypatch.setattr(type(store), "invalidate_thought", _contended)
                hooks.shown = "2026-06-01T00:00:00+00:00"
            async with _client_for(store) as client:
                result = await client.call_tool(
                    "invalidate_thought", {"thought_id": "plain", "valid_until": "2026-06-01"}
                )
        text = _text(result)
        if applied:
            assert "found the requested values in place" in text
        else:
            assert "does not show the requested values" in text


class TestHoldsComparesInstants:
    """The read-back's comparison of a requested instant with a stored value."""

    REQUESTED = datetime.datetime(2026, 6, 1, 10, 0, tzinfo=datetime.UTC)

    @pytest.mark.parametrize(
        "stored",
        [
            "2026-06-01T10:00:00+00:00",
            "2026-06-01T12:00:00+02:00",
            "2026-06-01T10:00:00",
            "2026-06-01T10:00:00.000000+00:00",
        ],
    )
    def test_the_same_instant_in_any_spelling_holds(self, stored: str) -> None:
        assert _holds(stored, self.REQUESTED) is True

    @pytest.mark.parametrize(
        "stored",
        [
            None,
            5,
            b"2026-06-01T10:00:00+00:00",
            "",
            "not a timestamp",
            "2026-06-01T10:00:01+00:00",
            "2026-06-01T10:00:00+01:00",
            "0001-01-01T00:00:00+01:00",
        ],
    )
    def test_anything_else_does_not(self, stored: object) -> None:
        assert _holds(stored, self.REQUESTED) is False

    def test_a_value_that_is_not_an_instant_is_compared_as_it_is(self) -> None:
        assert _holds("a", "a") is True
        assert _holds("a", "b") is False
        assert _holds(0.5, 0.5) is True


class TestInvalidateEdge:
    """The window of an edge is closed, read back, and set again."""

    async def test_an_edge_is_invalidated_and_read_back_in_utc(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge",
                {"edge_id": "edge-plain", "valid_until": "2026-06-01T12:00:00+02:00"},
            )
            assert not result.is_error, _text(result)
            assert result.structured_content == {
                "edge": {
                    "edge_id": "edge-plain",
                    "valid_from": None,
                    "valid_until": "2026-06-01T10:00:00+00:00",
                }
            }
            read = await client.call_tool("get_edges", {"thought_id": "plain"})
        assert read.structured_content is not None
        assert read.structured_content["edges"][0]["valid_until"] == "2026-06-01T10:00:00+00:00"

    async def test_the_edge_stays_and_its_thoughts_are_not_changed(
        self, seeded: SqliteEngravaCore
    ) -> None:
        thoughts_before = [await _thought_bounds(seeded, name) for name in ("plain", "other")]
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge", {"edge_id": "edge-plain", "valid_until": "2026-06-01"}
            )
        assert not result.is_error, _text(result)
        assert (await _edge_bounds(seeded, "plain"))["edge-plain"] == "2026-06-01T00:00:00+00:00"
        assert len(await seeded.get_edges("plain")) == 1
        assert [await _thought_bounds(seeded, name) for name in ("plain", "other")] == (
            thoughts_before
        )

    async def test_the_response_carries_a_valid_from_set_before(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge", {"edge_id": "edge-windowed", "valid_until": "2026-06-01"}
            )
        assert result.structured_content == {
            "edge": {
                "edge_id": "edge-windowed",
                "valid_from": "2026-05-01T00:00:00+00:00",
                "valid_until": "2026-06-01T00:00:00+00:00",
            }
        }

    async def test_a_repeat_with_an_earlier_value_sets_it_back(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            for value, expected in (
                ("2026-07-01", "2026-07-01T00:00:00+00:00"),
                ("2026-06-01", "2026-06-01T00:00:00+00:00"),
            ):
                result = await client.call_tool(
                    "invalidate_edge", {"edge_id": "edge-plain", "valid_until": value}
                )
                assert not result.is_error, _text(result)
                assert (await _edge_bounds(seeded, "plain"))["edge-plain"] == expected

    async def test_an_unknown_edge_gets_the_not_found_message(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge", {"edge_id": "no-such-edge", "valid_until": "2026-06-01"}
            )
        assert result.is_error
        assert _text(result) == (
            "Error executing tool invalidate_edge: No edge has id 'no-such-edge'. Check the "
            "identifier, or find it with get_edges or list_edges."
        )
        assert "Edge not found" not in _text(result)
        assert "EdgeNotFoundError" not in _text(result)

    async def test_an_unknown_edge_with_a_bad_timestamp_gets_the_timestamp_message(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge", {"edge_id": "no-such-edge", "valid_until": "tomorrow"}
            )
        assert _text(result) == (
            f"Error executing tool invalidate_edge: {MALFORMED_VALID_UNTIL_MESSAGE}"
        )

    REFUSED = (
        "Error executing tool invalidate_edge: Could not invalidate edge 'edge-windowed': "
        "the store refused the change. valid_until may be earlier than the edge's "
        "valid_from, a stored bound may not be a readable timestamp, or the stored edge may "
        "fail validation when rewritten (for example, metadata over the size limit). Find "
        "it with get_edges or list_edges to check."
    )

    async def test_an_inverted_interval_gets_the_curated_message_and_changes_nothing(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge", {"edge_id": "edge-windowed", "valid_until": "2026-04-01"}
            )
        assert result.is_error
        assert _text(result) == self.REFUSED
        assert "inverted" not in _text(result)
        assert "2026-05-01" not in _text(result)
        assert (await _edge_bounds(seeded, "windowed"))["edge-windowed"] is None

    @pytest.mark.parametrize(
        "failure",
        [
            ValueError(
                "metadata serialized size 70000 bytes exceeds the 65536 cap; "
                "move the payload to content"
            ),
            ValidationError.from_exception_data("EdgeRecord", []),
        ],
        ids=["bare-value-error", "validation-error"],
    )
    async def test_any_other_value_error_gets_the_curated_message_with_no_raw_text(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, failure: Exception
    ) -> None:
        async def _failing(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise failure

        monkeypatch.setattr(type(seeded), "invalidate_edge", _failing)
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge", {"edge_id": "edge-windowed", "valid_until": "2026-06-01"}
            )
        assert result.is_error
        assert _text(result) == self.REFUSED
        assert "65536" not in _text(result)
        assert "content" not in _text(result).replace("rewritten", "")

    async def test_the_catch_covers_the_store_call_only(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Nothing but a ValueError from the store call becomes the curated refusal: another
        # type from it reaches the SDK as it is, and the wrapper's own check has its own words.
        failure = RuntimeError("something else went wrong")

        async def _failing(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise failure

        monkeypatch.setattr(type(seeded), "invalidate_edge", _failing)
        server: MCPServer = MCPServer(SERVER_NAME)
        provider = StoreProvider()
        provider.set(seeded)
        register_tools(server, provider, read_only=False)
        with pytest.raises(UnexpectedToolError) as raised:
            await server.call_tool(
                "invalidate_edge", {"edge_id": "edge-windowed", "valid_until": "2026-06-01"}
            )
        assert raised.value.__cause__ is failure
        with pytest.raises(ToolError) as checked:
            await server.call_tool(
                "invalidate_edge", {"edge_id": "edge-windowed", "valid_until": "tomorrow"}
            )
        assert str(checked.value) == (
            f"Error executing tool invalidate_edge: {MALFORMED_VALID_UNTIL_MESSAGE}"
        )

    async def test_the_edge_not_found_branch_is_the_one_the_census_counts(self) -> None:
        # EdgeNotFoundError is a ValueError, so it would reach the bare ValueError branch
        # and be re-raised unworded if _tool_errors did not name it first.
        missing = EdgeNotFoundError("x")
        with pytest.raises(Exception, match="No edge has id 'x'") as raised:
            async with _tool_errors():
                raise missing
        assert type(raised.value).__name__ == "ToolError"


class TestAnEdgeRepeatOnAJournalDisabledStore:
    """A repeat of invalidate_edge with the stored value changes nothing in the database."""

    async def test_the_repeat_changes_no_row(self) -> None:
        async with _open_store() as (store, connection):
            async with _client_for(store) as client:
                args = {"edge_id": "edge-plain", "valid_until": "2026-06-01"}
                first = await client.call_tool("invalidate_edge", args)
                assert not first.is_error, _text(first)
                changes = connection.total_changes
                second = await client.call_tool("invalidate_edge", args)
            assert second.structured_content == first.structured_content
            assert connection.total_changes == changes


class TestARepeatOnAJournalEnabledStore:
    """A repeated ``invalidate_thought`` appends an entry; a same-value ``invalidate_edge`` not."""

    async def _linked(self, client: Client, tmp_path: Path) -> tuple[Path, str, str]:
        made = await client.call_tool("store_thought", {"essence": "a", "content": "a"})
        other = await client.call_tool("store_thought", {"essence": "b", "content": "b"})
        assert made.structured_content is not None
        assert other.structured_content is not None
        thought_id = made.structured_content["thought"]["thought_id"]
        linked = await client.call_tool(
            "link_thoughts",
            {
                "from_thought_id": thought_id,
                "to_thought_id": other.structured_content["thought"]["thought_id"],
                "edge_type": "ASSOCIATED",
            },
        )
        assert linked.structured_content is not None
        return tmp_path / "journal.db", thought_id, linked.structured_content["edge"]["edge_id"]

    @staticmethod
    def _entries(database: Path) -> int:
        with contextlib.closing(sqlite3.connect(database)) as connection:
            row = connection.execute("SELECT COUNT(*) FROM journal_entry").fetchone()
        return int(row[0])

    @staticmethod
    def _edge_row(database: Path, edge_id: str) -> tuple[Any, ...]:
        with contextlib.closing(sqlite3.connect(database)) as connection:
            row = connection.execute("SELECT * FROM edge WHERE edge_id = ?", (edge_id,)).fetchone()
        assert row is not None
        return tuple(row)

    async def test_a_repeated_thought_invalidation_appends_an_entry_each_time(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_file_database(monkeypatch, tmp_path / "journal.db", journal=True)
        async with connect_client(build_server()) as client:
            database, thought_id, _ = await self._linked(client, tmp_path)
            counts = [self._entries(database)]
            for _ in range(2):
                result = await client.call_tool(
                    "invalidate_thought", {"thought_id": thought_id, "valid_until": "2026-06-01"}
                )
                assert not result.is_error, _text(result)
                counts.append(self._entries(database))
        assert counts == [counts[0] + step for step in range(3)]

    async def test_a_repeated_edge_invalidation_with_the_same_value_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_file_database(monkeypatch, tmp_path / "journal.db", journal=True)
        async with connect_client(build_server()) as client:
            database, _, edge_id = await self._linked(client, tmp_path)
            before = self._entries(database)
            args = {"edge_id": edge_id, "valid_until": "2026-06-01"}
            first = await client.call_tool("invalidate_edge", args)
            assert not first.is_error, _text(first)
            after_first = self._entries(database)
            row = self._edge_row(database, edge_id)
            second = await client.call_tool("invalidate_edge", args)
            assert not second.is_error, _text(second)
            after_second = self._entries(database)
            assert self._edge_row(database, edge_id) == row
        assert after_first == before + 1
        assert after_second == after_first

    async def test_a_repeated_edge_invalidation_with_another_value_appends_an_entry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_file_database(monkeypatch, tmp_path / "journal.db", journal=True)
        async with connect_client(build_server()) as client:
            database, _, edge_id = await self._linked(client, tmp_path)
            await client.call_tool(
                "invalidate_edge", {"edge_id": edge_id, "valid_until": "2026-06-01"}
            )
            after_first = self._entries(database)
            changed = await client.call_tool(
                "invalidate_edge", {"edge_id": edge_id, "valid_until": "2026-07-01"}
            )
            assert not changed.is_error, _text(changed)
        assert self._entries(database) == after_first + 1


class TestStaleDataNamesTheRecord:
    """A lost concurrency guard names the kind of record and the reader that fits it."""

    @pytest.mark.parametrize(
        ("entity_type", "label", "reader"),
        [
            ("ThoughtRecord", "thought", "get_thought"),
            ("EdgeRecord", "edge", "get_edges or list_edges"),
            ("ActionRecord", "action", "get_actions"),
        ],
    )
    async def test_each_entity_gets_its_own_message(
        self, entity_type: str, label: str, reader: str
    ) -> None:
        failure = StaleDataError(entity_type=entity_type, entity_id="r-1", expected_version=1)
        with pytest.raises(Exception, match="Could not update") as raised:
            async with _tool_errors():
                raise failure
        assert str(raised.value) == (
            f"Could not update {label} 'r-1': it was changed (or deleted) by another write "
            f"since it was last read, so nothing was applied. Fetch it again with {reader} "
            "and retry the update with the current values."
        )
        assert entity_type not in str(raised.value)

    async def test_an_unknown_entity_gets_a_neutral_message(self) -> None:
        failure = StaleDataError(entity_type="WidgetRecord", entity_id="w-1", expected_version=1)
        message = _stale_data_message(failure)
        assert message == (
            "Could not update the record 'w-1': it was changed (or deleted) by another write "
            "since it was last read, so nothing was applied. Read it again and retry the "
            "update with the current values."
        )
        assert "WidgetRecord" not in message
        for reader in ("get_thought", "get_edges", "get_actions"):
            assert reader not in message

    async def test_invalidate_edge_over_the_wire_points_to_the_edge_readers(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _stale(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise StaleDataError(
                entity_type="EdgeRecord", entity_id="edge-plain", expected_version=1
            )

        monkeypatch.setattr(type(seeded), "invalidate_edge", _stale)
        async with _client_for(seeded) as client:
            result = await client.call_tool(
                "invalidate_edge", {"edge_id": "edge-plain", "valid_until": "2026-06-01"}
            )
        assert _text(result) == (
            "Error executing tool invalidate_edge: Could not update edge 'edge-plain': it was "
            "changed (or deleted) by another write since it was last read, so nothing was "
            "applied. Fetch it again with get_edges or list_edges and retry the update with "
            "the current values."
        )

    async def test_a_thought_through_a_provider_keeps_the_thought_wording(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _stale(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise StaleDataError(entity_type="ThoughtRecord", entity_id="plain", expected_version=1)

        monkeypatch.setattr(type(seeded), "create_thought", _stale)
        async with _client_for(seeded) as client:
            result = await client.call_tool("store_thought", {"essence": "e", "content": "c"})
        assert "Could not update thought 'plain'" in _text(result)
        assert "Fetch it again with get_thought and retry" in _text(result)


class TestAnAssembledLockTimeoutNamesTheReader:
    """A write that timed out waiting for the store names the reader of the record it changes."""

    @staticmethod
    def _expected(subject: str, reader: str) -> str:
        return (
            "The memory store was held by a long-running write, and this request timed out "
            "waiting for it. Wait a while, then retry. If you are not sure whether the "
            f"request was applied, read the affected {subject} back first ({reader}) before "
            "repeating it."
        )

    async def test_without_a_named_entity_the_wording_is_the_general_one(self) -> None:
        with pytest.raises(Exception, match="long-running write") as raised:
            async with _tool_errors():
                raise WriteLockTimeoutError(timeout_seconds=1.0)
        assert str(raised.value) == self._expected("thought", "get_thought or search_memory")

    @pytest.mark.parametrize(
        ("entity", "subject", "reader"),
        [
            ("thought", "thought", "get_thought"),
            ("edge", "edge", "get_edges or list_edges"),
            ("action", "action", "get_actions"),
        ],
    )
    async def test_a_named_entity_names_its_reader(
        self, entity: EntityKind, subject: str, reader: str
    ) -> None:
        with pytest.raises(Exception, match="long-running write") as raised:
            async with _tool_errors(entity=entity):
                raise WriteLockTimeoutError(timeout_seconds=1.0)
        assert str(raised.value) == self._expected(subject, reader)

    @pytest.mark.parametrize(
        ("tool", "method", "arguments", "subject", "reader"),
        [
            (
                "store_thought",
                "create_thought",
                {"essence": "e", "content": "c"},
                "thought",
                "get_thought",
            ),
            ("delete_thought", "delete_thought", {"thought_id": "plain"}, "thought", "get_thought"),
            (
                "link_thoughts",
                "create_edge",
                {"from_thought_id": "plain", "to_thought_id": "other", "edge_type": "BRIDGE"},
                "edge",
                "get_edges or list_edges",
            ),
            (
                "delete_edge",
                "delete_edge",
                {"edge_id": "edge-plain"},
                "edge",
                "get_edges or list_edges",
            ),
            (
                "invalidate_edge",
                "invalidate_edge",
                {"edge_id": "edge-plain", "valid_until": "2026-06-01"},
                "edge",
                "get_edges or list_edges",
            ),
        ],
        ids=lambda value: value if isinstance(value, str) and "_" in value else "",
    )
    async def test_every_write_tool_names_the_reader_of_its_own_record(  # noqa: PLR0917 -- test parameters
        self,
        seeded: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        tool: str,
        method: str,
        arguments: dict[str, Any],
        subject: str,
        reader: str,
    ) -> None:
        async def _timed_out(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise WriteLockTimeoutError(timeout_seconds=1.0)

        monkeypatch.setattr(type(seeded), method, _timed_out)
        async with _client_for(seeded) as client:
            result = await client.call_tool(tool, arguments)
        assert result.is_error
        assert _text(result) == f"Error executing tool {tool}: {self._expected(subject, reader)}"
