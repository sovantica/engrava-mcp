"""Unit tests for :mod:`engrava_mcp.read_only`: the read surface of the read-only server.

In read-only mode the server's store is engrava's :class:`~engrava.ReadOnlyEngrava` over
a SQLite ``mode=ro`` connection, and the read ``_impl`` functions call it through the
:class:`~engrava_mcp.read_only.ReadOnlyMcpStore` protocol.  Three questions are kept
deliberately separate:

* **The view fits the protocol.**  ``TestTheViewSatisfiesTheReadSurface`` pins that
  :class:`~engrava.ReadOnlyEngrava` satisfies the protocol and accepts every parameter
  the protocol names for each of its nine methods, derived from the protocol rather than
  listed by hand, so a method or keyword added to the protocol and missing from the view
  fails here.
* **Correctness.**  ``TestReadsThroughAReadOnlyOpen`` runs all eight tool-level entry
  points (nine store calls, since ``memory_stats`` makes two) against a database opened
  by :func:`engrava.open_read_only`, the way the server opens it.
* **No read stages a write.**  ``TestAccessTrackingIsSuppressed`` answers this against a
  store built with ``access_tracking_enabled=True`` behind the view, reading the counter
  back with raw SQL so no store method's own read can confound the measurement.

  Only two of the nine methods actually buffer an access, ``get_thought`` and
  ``search_hybrid``, verified by reading
  :meth:`~engrava.SqliteEngravaCore._buffer_accesses`'s call sites in the installed
  library rather than assumed; the other seven never call it.  Each of those two gets
  its own view/raw-store pair here, with the raw-store case as the positive control that
  proves the counter *would* have moved.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from engrava import (
    CoreThoughtRecord,
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtType,
    open_read_only,
    open_store,
    parse,
)

from engrava_mcp.read_only import ReadOnlyMcpStore
from engrava_mcp.server import (
    get_edges_impl,
    get_thought_impl,
    list_edges_impl,
    list_memory_impl,
    memory_stats_impl,
    query_memory_impl,
    search_keywords_impl,
    search_memory_impl,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


def _thought(
    thought_id: str,
    *,
    essence: str,
    content: str,
    priority: Priority = Priority.P2,
) -> CoreThoughtRecord:
    """Build a core thought record for seeding.

    Args:
        thought_id: Stable identifier for the thought.
        essence: Compact canonical text.
        content: Full stored content.
        priority: Priority level.

    Returns:
        A constructed ``CoreThoughtRecord``, active by default.

    """
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.BELIEF,
        essence=essence,
        content=content,
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
    )


async def _seed(store: SqliteEngravaCore) -> None:
    """Seed two thoughts (distinct keywords and priorities) and one edge between them.

    Args:
        store: The read-write store to seed.

    """
    await store.create_thought(
        _thought(
            "ro-alpha",
            essence="Coffee brewing notes",
            content="Pour-over coffee extracts best between 90 and 96 degrees.",
        )
    )
    await store.create_thought(
        _thought(
            "ro-beta",
            essence="Tea steeping notes",
            content="Green tea steeps best below boiling to avoid bitterness.",
            priority=Priority.P1,
        )
    )
    await store.create_edge(
        EdgeRecord(
            edge_id="ro-e1",
            from_thought_id="ro-alpha",
            to_thought_id="ro-beta",
            edge_type=EdgeType.ASSOCIATED,
            weight=1.0,
            created_cycle=0,
            source=KnowledgeSource.EXPERIENCE,
            metadata={"topic": "drinks"},
        )
    )


@pytest.fixture
async def view(tmp_path: Path) -> AsyncIterator[ReadOnlyEngrava]:
    """Yield the read-only view over a seeded database file, opened the way the server opens it.

    Args:
        tmp_path: Directory the database file is created in.

    Yields:
        The :class:`~engrava.ReadOnlyEngrava` :func:`engrava.open_read_only` returns.

    """
    path = tmp_path / "ro.db"
    async with open_store(path) as writer:
        await _seed(writer)
    async with open_read_only(path) as reader:
        yield reader


#: The nine store calls the read tools make, which is every method
#: :class:`~engrava_mcp.read_only.ReadOnlyMcpStore` declares.
_PROTOCOL_METHODS = sorted(
    name for name, member in vars(ReadOnlyMcpStore).items() if inspect.iscoroutinefunction(member)
)


class TestTheViewSatisfiesTheReadSurface:
    """engrava's read-only view fits the protocol this server's read tools are typed against."""

    def test_the_protocol_still_names_nine_methods(self) -> None:
        # Pins the derivation below: if the protocol grew or shrank, the parametrised
        # tests iterate the changed set, and this count says it happened on purpose.
        assert len(_PROTOCOL_METHODS) == 9

    async def test_the_view_is_an_instance_of_the_protocol(self, view: ReadOnlyEngrava) -> None:
        assert isinstance(view, ReadOnlyMcpStore)

    @pytest.mark.parametrize("method", _PROTOCOL_METHODS)
    async def test_the_view_accepts_every_parameter_the_protocol_names(
        self, view: ReadOnlyEngrava, method: str
    ) -> None:
        wanted = inspect.signature(getattr(ReadOnlyMcpStore, method)).parameters
        offered = inspect.signature(getattr(view, method)).parameters
        missing = {name for name in wanted if name != "self"} - set(offered)
        assert missing == set(), f"{method} on the view does not accept {sorted(missing)}"

    async def test_each_method_answers_with_every_keyword_this_server_passes(
        self, view: ReadOnlyEngrava
    ) -> None:
        assert (await view.get_thought("ro-alpha")) is not None
        listed = await view.list_thoughts(
            priority=None,
            lifecycle_status="ACTIVE",
            thought_type=None,
            min_cycle=0,
            max_cycle=5,
            include_expired=False,
            limit=10,
            offset=0,
        )
        assert {t.thought_id for t in listed} == {"ro-alpha", "ro-beta"}
        fts = await view.search_fts("coffee", 5, include_archived=False)
        assert [thought_id for thought_id, _score in fts] == ["ro-alpha"]
        hybrid = await view.search_hybrid(
            "tea",
            top_k=5,
            include_reflections=True,
            recency_now=None,
            include_archived=False,
        )
        assert "ro-beta" in {hit[0] for hit in hybrid.results}
        assert (await view.metrics()).thoughts.total == 2
        edges = await view.get_edges("ro-alpha", direction="OUT", limit=1)
        assert [edge.edge_id for edge in edges] == ["ro-e1"]
        listed_edges = await view.list_edges(
            edge_type=EdgeType.ASSOCIATED, source=None, filters=None, limit=10
        )
        assert [edge.edge_id for edge in listed_edges] == ["ro-e1"]
        assert (
            await view.count_thoughts(
                lifecycle_status=None, thought_type=None, priority="P1", include_expired=False
            )
            == 1
        )
        found = await view.execute_mindql(parse("FIND thoughts LIMIT 5"), extensions=None)
        assert len(found.rows) == 2


class TestReadsThroughAReadOnlyOpen:
    """Every read tool returns the seeded data through the view a read-only open yields.

    Covers all eight tool-level entry points, nine store calls since ``memory_stats``
    makes two (``count_thoughts`` and ``metrics``), against a database opened by
    :func:`engrava.open_read_only`.
    """

    async def test_get_thought(self, view: ReadOnlyEngrava) -> None:
        result = await get_thought_impl(view, "ro-alpha")
        assert result["found"] is True
        assert result["thought"]["essence"] == "Coffee brewing notes"

    async def test_list_memory(self, view: ReadOnlyEngrava) -> None:
        result = await list_memory_impl(view)
        assert result["count"] == 2
        assert {t["thought_id"] for t in result["thoughts"]} == {"ro-alpha", "ro-beta"}

    async def test_search_keywords(self, view: ReadOnlyEngrava) -> None:
        result = await search_keywords_impl(view, "coffee")
        assert [r["thought_id"] for r in result["results"]] == ["ro-alpha"]

    async def test_search_memory(self, view: ReadOnlyEngrava) -> None:
        result = await search_memory_impl(view, "tea")
        assert "ro-beta" in {r["thought_id"] for r in result["results"]}

    async def test_get_edges(self, view: ReadOnlyEngrava) -> None:
        result = await get_edges_impl(view, "ro-alpha", direction="OUT")
        assert result["count"] == 1
        assert result["edges"][0]["edge_id"] == "ro-e1"

    async def test_list_edges(self, view: ReadOnlyEngrava) -> None:
        result = await list_edges_impl(view)
        assert result["count"] == 1
        assert result["edges"][0]["edge_id"] == "ro-e1"

    async def test_memory_stats(self, view: ReadOnlyEngrava) -> None:
        result = await memory_stats_impl(view)
        assert result["thought_count"] == 2
        assert result["metrics"]["thoughts"]["total"] == 2
        assert result["metrics"]["edges"]["total"] == 1

    async def test_query_memory(self, view: ReadOnlyEngrava) -> None:
        result = await query_memory_impl(view, "FIND thoughts WHERE priority = 'P1'")
        ids = {row["thought_id"] for row in result["rows"]}
        assert ids == {"ro-beta"}


@pytest.fixture
async def tracked() -> AsyncIterator[tuple[aiosqlite.Connection, SqliteEngravaCore]]:
    """Yield a store with access tracking on, seeded with one thought.

    The seeded content matches the query text ``TestAccessTrackingIsSuppressed`` uses
    for its ``search_hybrid`` cases, so the same fixture serves both the ``get_thought``
    and the ``search_hybrid`` pairs.

    Yields:
        The raw connection — used to read ``access_count`` back with plain SQL so no
        store method's own read can confound the measurement — and the store built
        over it.

    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    await connection.execute("PRAGMA foreign_keys=ON")
    backend = SqliteEngravaCore(connection, access_tracking_enabled=True)
    await backend.ensure_schema()
    await backend.create_thought(
        _thought(
            "tracked-1",
            essence="Coffee brewing notes",
            content="Pour-over coffee extracts best between 90 and 96 degrees.",
        )
    )
    try:
        yield connection, backend
    finally:
        await connection.close()


async def _access_count(connection: aiosqlite.Connection, thought_id: str) -> int:
    """Read ``access_count`` straight out of SQLite.

    Args:
        connection: The live connection to query.
        thought_id: Identifier of the thought to inspect.

    Returns:
        The persisted ``access_count`` value.

    """
    cursor = await connection.execute(
        "SELECT access_count FROM thought WHERE thought_id = ?",
        (thought_id,),
    )
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


class TestAccessTrackingIsSuppressed:
    """``access_count`` stays untouched through the view; not through a plain read.

    One view/raw-store pair per method that actually buffers an access —
    ``get_thought`` and ``search_hybrid`` (via ``search_memory_impl``), see the module
    docstring for how that set was established. Each "through the view" test is the one
    the acceptance criteria call for: it asserts on the persisted counter, not on which
    tools are registered, so a fix that merely stops registering the write tools (the
    original defect) fails it even though every read still "succeeds" and returns
    correct data. Each "raw store" test is the positive control proving the counter
    *would* have moved for that exact call shape.
    """

    async def test_get_thought_through_the_view_leaves_the_counter_unchanged(
        self, tracked: tuple[aiosqlite.Connection, SqliteEngravaCore]
    ) -> None:
        connection, backend = tracked
        view = ReadOnlyEngrava(backend)
        for _ in range(3):
            await get_thought_impl(view, "tracked-1")
        # An explicit flush forces any buffered update to materialise; if suppression
        # had failed silently (a wrap that does not actually suppress), this is what
        # would expose it.
        await backend.flush_access_buffer()
        assert await _access_count(connection, "tracked-1") == 0

    async def test_get_thought_on_the_raw_store_raises_the_counter(
        self, tracked: tuple[aiosqlite.Connection, SqliteEngravaCore]
    ) -> None:
        connection, backend = tracked
        for _ in range(3):
            await get_thought_impl(backend, "tracked-1")
        await backend.flush_access_buffer()
        assert await _access_count(connection, "tracked-1") == 3

    async def test_search_hybrid_through_the_view_leaves_the_counter_unchanged(
        self, tracked: tuple[aiosqlite.Connection, SqliteEngravaCore]
    ) -> None:
        connection, backend = tracked
        view = ReadOnlyEngrava(backend)
        for _ in range(3):
            result = await search_memory_impl(view, "coffee")
            assert result["results"], "the search must actually hit the seeded thought"
        await backend.flush_access_buffer()
        assert await _access_count(connection, "tracked-1") == 0

    async def test_search_hybrid_on_the_raw_store_raises_the_counter(
        self, tracked: tuple[aiosqlite.Connection, SqliteEngravaCore]
    ) -> None:
        connection, backend = tracked
        for _ in range(3):
            result = await search_memory_impl(backend, "coffee")
            assert result["results"], "the search must actually hit the seeded thought"
        await backend.flush_access_buffer()
        assert await _access_count(connection, "tracked-1") == 3
