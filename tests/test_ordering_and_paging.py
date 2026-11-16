"""Ordering and paging that mean what they say.

What these tests pin, all through the registered tool, resource or prompt over the MCP
wire against a real on-disk database:

* ``list_memory`` partitions thoughts that tie on cycle: consecutive pages return every
  matching thought once, in descending ``thought_id`` order;
* the paging caveat the descriptions state is true: a thought that expires, or whose
  validity window closes, between two pages shifts the later ones;
* ``query_memory`` takes an ``offset`` argument that replaces the query's own ``OFFSET``,
  echoes the ``limit`` and ``offset`` it executed, and pages by a total order;
* ``engrava://recent`` and ``summarize_recent_memory`` list thoughts by the stored
  ``updated_at``, most recent first, in read-write and read-only mode alike.

No test sleeps and none depends on two writes receiving different clock readings: where a
test needs distinct times it sets ``updated_at`` directly, or it asserts the tie order.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.errors import OutOfRangeBoundError
from engrava_mcp.server import READ_ONLY_ENV_VAR, query_memory_impl
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mcp import Client

#: A stamp far older than any write the server makes during a test, so a restamp shows.
OLD = "2020-01-0{day}T00:00:00+00:00"

#: The thoughts of the recent-order store, in write order (oldest first), with the cycle
#: each is given directly.  Descending id is ``m-d, m-c, m-b, m-a``; descending cycle is
#: ``m-a, m-c, m-b, m-d``; write order newest first is ``m-b, m-d, m-a, m-c``: all three
#: differ.
RECENT_WRITE_ORDER = ["m-c", "m-a", "m-d", "m-b"]
RECENT_CYCLES = {"m-a": 3, "m-b": 1, "m-c": 2, "m-d": 0}
RECENT_BASE_ORDER = ["m-b", "m-d", "m-a", "m-c"]


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the server at an empty database file in a read-write deployment."""
    path = tmp_path / "ordering.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(path))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    return path


@asynccontextmanager
async def _serving() -> AsyncIterator[Client]:
    """Connect a client to a server built from the current environment."""
    async with connect_client(build_server()) as client:
        yield client


def _sql(database: Path, statement: str, *parameters: object) -> None:
    """Run one statement against the database file, directly."""
    connection = sqlite3.connect(database, timeout=30)
    try:
        connection.execute(statement, parameters)
        connection.commit()
    finally:
        connection.close()


async def _call(client: Client, name: str, **arguments: Any) -> dict[str, Any]:  # noqa: ANN401 -- JSON arguments
    """Call a tool and return its structured content, failing on an error result."""
    result = await client.call_tool(name, arguments)
    assert result.is_error is False, result.content
    assert result.structured_content is not None
    return result.structured_content


async def _store(
    client: Client,
    thought_id: str,
    **arguments: Any,  # noqa: ANN401 -- JSON arguments
) -> dict[str, Any]:
    """Store a thought with a chosen identifier through ``store_thought``."""
    arguments.setdefault("essence", f"essence {thought_id}")
    arguments.setdefault("content", f"content {thought_id}")
    return await _call(client, "store_thought", thought_id=thought_id, **arguments)


async def _listed_ids(client: Client, **arguments: Any) -> list[str]:  # noqa: ANN401 -- JSON arguments
    """Return the identifiers ``list_memory`` returns."""
    payload = await _call(client, "list_memory", **arguments)
    return [thought["thought_id"] for thought in payload["thoughts"]]


async def _walk_list_memory(client: Client, size: int, **filters: Any) -> list[str]:  # noqa: ANN401 -- JSON arguments
    """Walk ``list_memory`` in pages of ``size`` until a short page returns."""
    seen: list[str] = []
    offset = 0
    while True:
        page = await _listed_ids(client, limit=size, offset=offset, **filters)
        seen.extend(page)
        if len(page) < size:
            return seen
        offset += size


async def _recent_ids(client: Client) -> list[str]:
    """Return the identifiers ``engrava://recent`` returns, in order."""
    contents = (await client.read_resource("engrava://recent")).contents
    assert len(contents) == 1
    text = getattr(contents[0], "text", None)
    assert isinstance(text, str)
    return [thought["thought_id"] for thought in json.loads(text)["thoughts"]]


async def _summary_ids(client: Client, **arguments: str) -> list[str]:
    """Return the identifiers ``summarize_recent_memory`` embeds, in order."""
    result = await client.get_prompt("summarize_recent_memory", arguments)
    content = result.messages[0].content
    text = getattr(content, "text", None)
    assert isinstance(text, str)
    start = text.index("[")
    end = text.rindex("]") + 1
    return [thought["thought_id"] for thought in json.loads(text[start:end])]


async def _seed_recent(client: Client, database: Path) -> None:
    """Store four thoughts, then give each a known ``updated_at`` and cycle directly."""
    for thought_id in RECENT_WRITE_ORDER:
        await _store(client, thought_id, content=f"content-{thought_id}")
    for day, thought_id in enumerate(RECENT_WRITE_ORDER, start=1):
        _sql(
            database,
            "UPDATE thought SET updated_at = ?, created_at = ?, updated_cycle = ? "
            "WHERE thought_id = ?",
            OLD.format(day=day),
            OLD.format(day=day),
            RECENT_CYCLES[thought_id],
            thought_id,
        )


class TestListMemoryPartitionsTiedRows:
    """Regression check: pages of ``list_memory`` partition thoughts that all tie at cycle 0.

    engrava's own ordering change makes this green at the base; the check pins it on
    this pair so a later engrava cannot lose it unnoticed.
    """

    @pytest.mark.parametrize("count", [0, 1, 7, 23])
    async def test_every_page_size_returns_each_thought_once_by_descending_id(
        self, database: Path, count: int
    ) -> None:
        # Identifiers written in a scrambled order, so neither write order nor
        # ascending id can pass for the expected sequence.
        identifiers = [
            f"t-{(number * 7) % max(count, 1):02d}-{number:02d}" for number in range(count)
        ]
        expected = sorted(identifiers, reverse=True)
        async with _serving() as client:
            for identifier in identifiers:
                await _store(client, identifier)
            for size in range(1, count + 2):
                assert await _walk_list_memory(client, size) == expected, size

    @pytest.mark.parametrize("count", [0, 1, 7, 23])
    async def test_a_filtered_walk_partitions_the_matching_subset(
        self, database: Path, count: int
    ) -> None:
        # ``count`` BELIEF thoughts are the matching ones; NOTE thoughts with
        # interleaved ids are mixed in and must never appear in the walk.
        matching = [f"t-{(number * 7) % max(count, 1):02d}-{number:02d}" for number in range(count)]
        others = [f"t-{number:02d}-x{number:02d}" for number in range(5)]
        expected = sorted(matching, reverse=True)
        async with _serving() as client:
            for identifier in others[:3] + matching + others[3:]:
                kind = "BELIEF" if identifier in matching else "NOTE"
                await _store(client, identifier, thought_type=kind)
            for size in range(1, count + 2):
                walked = await _walk_list_memory(client, size, thought_type="BELIEF")
                assert walked == expected, size
                assert len(set(walked)) == len(walked) == count


class TestThePagingCaveatIsTrue:
    """A thought that leaves the matching set between two pages shifts the later pages."""

    async def _three(self, client: Client) -> None:
        for identifier in ("n-a", "n-b", "n-c"):
            await _store(client, identifier)

    async def test_an_expiry_between_pages_skips_a_thought(self, database: Path) -> None:
        async with _serving() as client:
            await self._three(client)
            first = await _listed_ids(client, limit=1, offset=0)
            assert first == ["n-c"]
            _sql(
                database,
                "UPDATE thought SET expires_at = ? WHERE thought_id = ?",
                "2020-01-01T00:00:00+00:00",
                first[0],
            )
            second = await _listed_ids(client, limit=1, offset=1)
            third = await _listed_ids(client, limit=1, offset=2)
        assert (first, second, third) == (["n-c"], ["n-a"], [])

    async def test_include_expired_removes_the_case(self, database: Path) -> None:
        async with _serving() as client:
            await self._three(client)
            walked = await _listed_ids(client, limit=1, offset=0, include_expired=True)
            _sql(
                database,
                "UPDATE thought SET expires_at = ? WHERE thought_id = ?",
                "2020-01-01T00:00:00+00:00",
                walked[0],
            )
            for offset in (1, 2, 3):
                walked += await _listed_ids(client, limit=1, offset=offset, include_expired=True)
        assert walked == ["n-c", "n-b", "n-a"]

    async def test_a_validity_window_closing_between_pages_skips_a_thought(
        self, database: Path
    ) -> None:
        # The offset is written in the query text, so this pins engrava's behaviour
        # on its own, without the argument.
        async with _serving() as client:
            await self._three(client)
            first = await _call(
                client, "query_memory", query="FIND thoughts WHERE valid_now LIMIT 1"
            )
            assert [row["thought_id"] for row in first["rows"]] == ["n-c"]
            _sql(
                database,
                "UPDATE thought SET valid_until = ? WHERE thought_id = ?",
                "2022-01-01T00:00:00+00:00",
                "n-c",
            )
            second = await _call(
                client, "query_memory", query="FIND thoughts WHERE valid_now LIMIT 1 OFFSET 1"
            )
            third = await _call(
                client, "query_memory", query="FIND thoughts WHERE valid_now LIMIT 1 OFFSET 2"
            )
        assert [row["thought_id"] for row in second["rows"]] == ["n-a"]
        assert third["rows"] == []

    async def test_a_fixed_valid_at_before_the_close_returns_all_three(
        self, database: Path
    ) -> None:
        predicate = "FIND thoughts WHERE valid_at '2021-06-01T00:00:00+00:00' LIMIT 1"
        async with _serving() as client:
            await self._three(client)
            walked: list[str] = []
            for offset in (0, 1, 2, 3):
                page = await _call(client, "query_memory", query=f"{predicate} OFFSET {offset}")
                walked += [row["thought_id"] for row in page["rows"]]
                if offset == 0:
                    _sql(
                        database,
                        "UPDATE thought SET valid_until = ? WHERE thought_id = ?",
                        "2022-01-01T00:00:00+00:00",
                        walked[0],
                    )
        assert walked == ["n-c", "n-b", "n-a"]


class TestQueryMemoryOffset:
    """``query_memory`` takes an ``offset`` and pages by a total order."""

    async def _twelve(self, client: Client) -> list[str]:
        identifiers = [f"q-{(number * 5) % 12:02d}" for number in range(12)]
        for identifier in identifiers:
            await _store(client, identifier)
        return sorted(identifiers)

    @staticmethod
    async def _walk(client: Client, query: str) -> list[dict[str, Any]]:
        return [
            await _call(client, "query_memory", query=query, limit=5, offset=offset)
            for offset in (0, 5, 10)
        ]

    async def test_pages_of_an_ordered_query_are_the_three_slices(self, database: Path) -> None:
        async with _serving() as client:
            ascending = await self._twelve(client)
            pages = await self._walk(client, "FIND thoughts ORDER BY thought_id ASC")
        ids = [[row["thought_id"] for row in page["rows"]] for page in pages]
        assert ids == [ascending[0:5], ascending[5:10], ascending[10:12]]
        assert [(page["limit"], page["offset"]) for page in pages] == [(5, 0), (5, 5), (5, 10)]

    async def test_a_query_without_order_by_walks_by_descending_id(self, database: Path) -> None:
        async with _serving() as client:
            ascending = await self._twelve(client)
            pages = await self._walk(client, "FIND thoughts")
        walked = [row["thought_id"] for page in pages for row in page["rows"]]
        assert walked == sorted(ascending, reverse=True)

    async def test_a_callers_id_key_stands(self, database: Path) -> None:
        async with _serving() as client:
            ascending = await self._twelve(client)
            pages = await self._walk(
                client, "FIND thoughts ORDER BY thought_id ASC, updated_cycle DESC"
            )
        walked = [row["thought_id"] for page in pages for row in page["rows"]]
        assert walked == ascending


class TestQueryMemoryPrecedenceAndEcho:
    """The ``offset`` argument replaces the query's ``OFFSET``; the echo is what ran."""

    async def _nine(self, client: Client) -> None:
        for number in range(1, 10):
            await _store(client, f"p-{number}")

    @pytest.mark.parametrize(
        ("arguments", "query_offset", "first_row", "echoed_offset"),
        [
            ({"offset": 3}, 7, "p-6", 3),
            ({}, 7, "p-2", 7),
            ({}, None, "p-9", 0),
            ({"offset": 0}, 7, "p-9", 0),
        ],
    )
    async def test_offset_precedence(
        self,
        database: Path,
        arguments: dict[str, Any],
        query_offset: int | None,
        first_row: str,
        echoed_offset: int,
    ) -> None:
        text = "FIND thoughts" + (f" OFFSET {query_offset}" if query_offset is not None else "")
        async with _serving() as client:
            await self._nine(client)
            payload = await _call(client, "query_memory", query=text, limit=1, **arguments)
        assert [row["thought_id"] for row in payload["rows"]] == [first_row]
        assert payload["offset"] == echoed_offset

    @pytest.mark.parametrize(
        ("arguments", "query", "echoed_limit"),
        [
            ({"limit": 2}, "FIND thoughts LIMIT 4", 2),
            ({}, "FIND thoughts LIMIT 4", 4),
            ({}, "FIND thoughts", 5000),
        ],
    )
    async def test_limit_echo_on_each_path(
        self, database: Path, arguments: dict[str, Any], query: str, echoed_limit: int
    ) -> None:
        async with _serving() as client:
            await self._nine(client)
            payload = await _call(client, "query_memory", query=query, **arguments)
        assert payload["limit"] == echoed_limit
        assert len(payload["rows"]) == min(echoed_limit, 9)
        assert payload["offset"] == 0

    async def test_null_offset_means_omitted(self, database: Path) -> None:
        async with _serving() as client:
            await self._nine(client)
            payload = await _call(
                client, "query_memory", query="FIND thoughts OFFSET 7", limit=1, offset=None
            )
        assert payload["offset"] == 7
        assert [row["thought_id"] for row in payload["rows"]] == ["p-2"]


class TestQueryMemoryOffsetBounds:
    """A bad ``offset`` is refused before the store is reached."""

    @pytest.mark.parametrize("offset", [-1, 2**63, True, "3"])
    async def test_refused_over_the_wire_with_the_schema_wording(
        self, database: Path, offset: object
    ) -> None:
        async with _serving() as client:
            await _store(client, "b-1")
            result = await client.call_tool(
                "query_memory", {"query": "FIND thoughts", "offset": offset}
            )
        assert result.is_error is True
        text = result.content[0].text  # type: ignore[union-attr]  # a text block
        assert text.startswith("Error executing tool query_memory: offset ")
        assert "pydantic" not in text
        assert "Arguments" not in text

    async def test_an_impl_level_negative_offset_names_the_argument(self) -> None:
        # No store is needed: the bound is checked before the store is reached.
        with pytest.raises(OutOfRangeBoundError) as raised:
            await query_memory_impl(None, "FIND thoughts", offset=-1)  # type: ignore[arg-type]  # never reached
        assert "offset" in str(raised.value)


class TestRecentIsOrderedByLastWrite:
    """``engrava://recent`` returns the thoughts by the stored ``updated_at``."""

    async def test_the_resource_returns_the_most_recently_written_first(
        self, database: Path
    ) -> None:
        async with _serving() as client:
            await _seed_recent(client, database)
            assert await _recent_ids(client) == RECENT_BASE_ORDER

    async def test_update_thought_brings_the_oldest_to_the_front(self, database: Path) -> None:
        async with _serving() as client:
            await _seed_recent(client, database)
            await _call(client, "update_thought", thought_id="m-c", essence="changed")
            assert await _recent_ids(client) == ["m-c", "m-b", "m-d", "m-a"]

    async def test_invalidate_thought_brings_the_last_to_the_front(self, database: Path) -> None:
        async with _serving() as client:
            await _seed_recent(client, database)
            await _call(
                client, "invalidate_thought", thought_id="m-a", valid_until="2099-01-01T00:00:00Z"
            )
            assert await _recent_ids(client) == ["m-a", "m-b", "m-d", "m-c"]

    @pytest.mark.parametrize(
        "operation", ["get_thought", "search_memory", "link_thoughts", "store_action", "dedupe"]
    )
    async def test_reads_edges_actions_and_a_deduplicated_store_leave_the_order(
        self, database: Path, operation: str
    ) -> None:
        async with _serving() as client:
            await _seed_recent(client, database)
            if operation == "get_thought":
                await _call(client, "get_thought", thought_id="m-d")
            elif operation == "search_memory":
                await _call(client, "search_memory", query_text="content")
            elif operation == "link_thoughts":
                await _call(
                    client,
                    "link_thoughts",
                    from_thought_id="m-d",
                    to_thought_id="m-a",
                    edge_type="ASSOCIATED",
                )
            elif operation == "store_action":
                await _call(
                    client,
                    "store_action",
                    source_thought_id="m-d",
                    action_type="TOOL_CALL",
                    intent="touch nothing",
                )
            else:
                stored = await _store(
                    client, "m-d", content="content-m-d", essence="essence m-d", deduplicate=True
                )
                # The control: this really was a deduplication hit on the middle thought.
                assert stored["thought"]["thought_id"] == "m-d"
            assert await _recent_ids(client) == RECENT_BASE_ORDER

    async def test_equal_stamps_come_back_by_descending_id(self, database: Path) -> None:
        async with _serving() as client:
            for identifier in ("e-b", "e-c", "e-a"):
                await _store(client, identifier)
            _sql(database, "UPDATE thought SET updated_at = ?", OLD.format(day=1))
            assert await _recent_ids(client) == ["e-c", "e-b", "e-a"]

    async def test_a_thought_without_updated_at_comes_last(self, database: Path) -> None:
        async with _serving() as client:
            for identifier in ("n-a", "n-b", "n-c"):
                await _store(client, identifier)
            _sql(database, "UPDATE thought SET updated_at = ?", OLD.format(day=1))
            _sql(database, "UPDATE thought SET updated_at = NULL WHERE thought_id = ?", "n-c")
            assert await _recent_ids(client) == ["n-b", "n-a", "n-c"]

    async def test_an_expired_thought_is_absent(self, database: Path) -> None:
        async with _serving() as client:
            for identifier in ("x-a", "x-b"):
                await _store(client, identifier)
            _sql(
                database,
                "UPDATE thought SET expires_at = ? WHERE thought_id = ?",
                "2020-01-01T00:00:00+00:00",
                "x-b",
            )
            assert await _recent_ids(client) == ["x-a"]


class TestTheSummaryPromptFollowsTheResource:
    """``summarize_recent_memory`` embeds the thoughts the resource returns, in its order."""

    @pytest.mark.parametrize("limit", [None, 1, 3, 4])
    async def test_same_thoughts_in_the_same_order(self, database: Path, limit: int | None) -> None:
        async with _serving() as client:
            await _seed_recent(client, database)
            arguments = {} if limit is None else {"limit": str(limit)}
            embedded = await _summary_ids(client, **arguments)
            if limit is None:
                assert embedded == RECENT_BASE_ORDER
            else:
                assert embedded == RECENT_BASE_ORDER[:limit]
            result = await client.get_prompt("summarize_recent_memory", arguments)
        text = getattr(result.messages[0].content, "text", "")
        assert "most recently written or changed" in text


class TestReadOnlyModeOrdersTheSame:
    """The read-only route (``ReadOnlyEngrava``) orders the recent resource like read-write."""

    async def test_the_resource_and_prompt_match_the_read_write_server(
        self, database: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with _serving() as client:
            await _seed_recent(client, database)
            read_write = await _recent_ids(client)
        assert read_write == RECENT_BASE_ORDER

        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        async with _serving() as client:
            assert await _recent_ids(client) == read_write
            assert await _summary_ids(client) == read_write
