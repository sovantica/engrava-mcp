"""``query_memory`` against engrava 0.8's MindQL.

* The four mutation forms MindQL now parses (CREATE, UPDATE, DELETE, INVALIDATE)
  are refused with the same message as any other non-FIND command, in both the
  read-write and the read-only deployment, and no query reaches the store.
* A page of ``FIND ... ORDER BY updated_cycle ASC`` follows the ``thought_id ASC``
  tiebreak, so a page of tied rows is the same page every time.
"""

from __future__ import annotations

import dataclasses
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from engrava import (
    CoreThoughtRecord,
    LifecycleStatus,
    MindQLCommand,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
    parse,
)
from mcp.server.mcpserver import MCPServer

from engrava_mcp.errors import UnsupportedQueryError
from engrava_mcp.read_only import ReadOnlyStore
from engrava_mcp.server import SERVER_NAME, StoreProvider, register_tools
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp import Client


@asynccontextmanager
async def _client(store: SqliteEngravaCore, *, read_only: bool) -> AsyncIterator[Client]:
    """Connect a client to a server over ``store``, in the requested deployment mode.

    Args:
        store: The store the tools query.
        read_only: Whether to build the read-only deployment: the write tools are
            not registered and reads go through :class:`ReadOnlyStore`.

    Yields:
        A connected in-process client.

    """
    server: MCPServer = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set(store, read_store=ReadOnlyStore(store) if read_only else store)
    register_tools(server, provider, read_only=read_only)
    async with connect_client(server) as client:
        yield client


#: One query per mutation command, each aimed at a thought the ``store`` fixture seeds
#: (or, for CREATE, at an id it does not hold), so that a query that reached the store
#: would visibly change it.
_MUTATIONS = {
    "CREATE": "CREATE THOUGHT 'made-by-query' SET essence = 'created through query_memory'",
    "UPDATE": "UPDATE THOUGHT 'thought-alpha' SET essence = 'changed through query_memory'",
    "DELETE": "DELETE THOUGHT 'thought-alpha'",
    "INVALIDATE": "INVALIDATE THOUGHT 'thought-alpha' AT '2026-03-01T00:00:00+00:00'",
}

_VARIANTS = [
    (verb, query, read_only) for verb, query in _MUTATIONS.items() for read_only in (False, True)
]


class TestMutationFormsAreRefused:
    """``query_memory`` stays FIND-only: a MindQL mutation never reaches the store."""

    @pytest.mark.parametrize(("verb", "query", "read_only"), _VARIANTS)
    async def test_each_mutation_form_gets_the_curated_refusal(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        verb: str,
        query: str,
        read_only: bool,
    ) -> None:
        forwarded: list[object] = []
        real_execute = store.execute_mindql

        async def _recording(plan: object, **kwargs: object) -> object:
            forwarded.append(plan)
            return await real_execute(plan, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(store, "execute_mindql", _recording)

        async with _client(store, read_only=read_only) as client:
            result = await client.call_tool("query_memory", {"query": query})

        assert result.is_error is True
        text = result.content[0].text  # type: ignore[union-attr]
        assert f"query_memory accepts only FIND queries; received {verb!r}." in text
        assert "FIND" in text
        # The refusal must not describe the rest of MindQL's command set.
        assert "COUNT" not in text
        assert "INVALIDATE" not in text.replace(f"received {verb!r}", "")
        assert forwarded == []

    @pytest.mark.parametrize("read_only", [False, True])
    async def test_a_refused_mutation_changes_nothing(
        self, store: SqliteEngravaCore, read_only: bool
    ) -> None:
        async with _client(store, read_only=read_only) as client:
            for query in _MUTATIONS.values():
                result = await client.call_tool("query_memory", {"query": query})
                assert result.is_error is True

        alpha = await store.get_thought("thought-alpha")
        assert alpha is not None
        assert alpha.essence == "Coffee brewing notes"
        assert alpha.valid_until is None
        assert await store.get_thought("made-by-query") is None
        assert await store.count_thoughts() == 2


class TestReadOnlyViewHandsOnNoMutation:
    """The read-only view refuses a mutation plan itself, not only through the tool.

    ``query_memory`` classifies the command before it calls the store, so no tool
    reaches the view with a mutation. The view's own promise is that it only reads,
    and engrava 0.8's ``execute_mindql`` runs mutation plans, so the view says no.
    """

    @pytest.mark.parametrize("verb", list(_MUTATIONS))
    async def test_a_mutation_plan_is_refused_and_not_forwarded(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, verb: str
    ) -> None:
        plan = parse(_MUTATIONS[verb])
        assert plan.command is MindQLCommand(verb)
        forwarded: list[object] = []

        async def _recording(*args: object, **kwargs: object) -> None:
            forwarded.append((args, kwargs))

        monkeypatch.setattr(store, "execute_mindql", _recording)

        with pytest.raises(UnsupportedQueryError):
            await ReadOnlyStore(store).execute_mindql(plan)

        assert forwarded == []

    async def test_an_extension_map_is_refused_and_its_handler_never_runs(
        self, store: SqliteEngravaCore
    ) -> None:
        ran: list[object] = []

        async def _writing_handler(*args: object, **kwargs: object) -> None:
            ran.append((args, kwargs))

        before = await store.count_thoughts()
        with pytest.raises(UnsupportedQueryError):
            await ReadOnlyStore(store).execute_mindql(
                parse("FIND thoughts LIMIT 5"),
                extensions={"WRITE_SOMETHING": _writing_handler},  # type: ignore[dict-item]
            )

        assert ran == []
        assert await store.count_thoughts() == before

    async def test_an_extension_command_is_refused_and_not_forwarded(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = parse("FIND thoughts LIMIT 5")
        plan = dataclasses.replace(plan, command=MindQLCommand.EXTENSION)
        forwarded: list[object] = []

        async def _recording(*args: object, **kwargs: object) -> None:
            forwarded.append((args, kwargs))

        monkeypatch.setattr(store, "execute_mindql", _recording)

        with pytest.raises(UnsupportedQueryError):
            await ReadOnlyStore(store).execute_mindql(plan)

        assert forwarded == []

    async def test_a_find_plan_is_still_forwarded(self, store: SqliteEngravaCore) -> None:
        result = await ReadOnlyStore(store).execute_mindql(parse("FIND thoughts LIMIT 5"))

        assert len(result.rows) == 2


@asynccontextmanager
async def _tied_store() -> AsyncIterator[SqliteEngravaCore]:
    """Yield a store holding six thoughts that all share ``updated_cycle`` 0.

    The thoughts are inserted in an order that is neither ascending nor
    descending by id, so the rowid order differs from the ``thought_id`` order.

    Yields:
        The store.

    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    backend = SqliteEngravaCore(connection)
    await backend.ensure_schema()
    for thought_id in ("t-04", "t-01", "t-06", "t-03", "t-05", "t-02"):
        await backend.create_thought(
            CoreThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.BELIEF,
                essence=f"Tied thought {thought_id}",
                content="Same cycle as every other thought.",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                source="test",
            )
        )
    try:
        yield backend
    finally:
        await connection.close()


class TestTieOrderOfAnAscendingCycleQuery:
    """Rows tied on ``updated_cycle`` come back by ascending ``thought_id``.

    Every thought this server writes has ``updated_cycle`` 0, so such ties are the
    ordinary case, not an edge one.
    """

    @pytest.mark.parametrize(
        ("clauses", "expected"),
        [
            ("LIMIT 6", ["t-01", "t-02", "t-03", "t-04", "t-05", "t-06"]),
            ("LIMIT 2", ["t-01", "t-02"]),
            ("LIMIT 2 OFFSET 2", ["t-03", "t-04"]),
            ("LIMIT 2 OFFSET 4", ["t-05", "t-06"]),
        ],
    )
    async def test_a_page_of_tied_rows_follows_thought_id(
        self, clauses: str, expected: list[str]
    ) -> None:
        async with _tied_store() as backend, _client(backend, read_only=False) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": f"FIND thoughts ORDER BY updated_cycle ASC {clauses}"},
            )

        assert result.is_error is False
        assert result.structured_content is not None
        assert [row["thought_id"] for row in result.structured_content["rows"]] == expected

    async def test_the_fixture_is_not_already_in_id_order(self) -> None:
        # Guards the test above: rows come back in id order only because of the
        # tiebreak, not because they were inserted that way.
        async with _tied_store() as backend:
            cursor = await backend._db.execute("SELECT thought_id FROM thought ORDER BY rowid")
            inserted = [row[0] for row in await cursor.fetchall()]

        assert inserted != sorted(inserted)
        assert inserted != sorted(inserted, reverse=True)
