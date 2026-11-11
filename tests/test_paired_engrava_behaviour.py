"""What engrava 0.8 changed that a client of this server can see.

Each class drives the tool a client would call and asserts the outcome engrava 0.8
produces, in the case where 0.7 produced a different one:

* ``list_edges`` breaks ties on ``created_cycle`` by descending ``edge_id``.
* ``search_memory`` returns up to ``top_k`` hits when more than 50 match, with and
  without the sqlite-vec backend.
* ``search_memory`` keeps the best matching reflection at a small ``top_k``, and a
  self-edge stops boosting a thought's rank.
* ``query_memory`` parses the FIND forms 0.7 rejected, rejects the dangling forms
  0.7 ran silently, and reports nesting that is too deep as a clean error.
* ``link_thoughts`` refuses a self-edge with a curated message.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from engrava import (
    CoreThoughtRecord,
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    SearchConfig,
    SqliteEngravaCore,
    ThoughtType,
)
from mcp.server.mcpserver import MCPServer

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.constants import _EDGE_ORDERING_NOTE
from engrava_mcp.server import READ_ONLY_ENV_VAR, SERVER_NAME, StoreProvider, register_tools
from tests.conftest import make_thought
from tests.inprocess_client import connect_client

#: Repository root, located from this test file's path (never hardcoded).
REPO_ROOT = Path(__file__).resolve().parent.parent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp import Client


@asynccontextmanager
async def _client(store: SqliteEngravaCore) -> AsyncIterator[Client]:
    """Connect a client to a read-write server over ``store``.

    Args:
        store: The store the tools use.

    Yields:
        A connected in-process client.

    """
    server: MCPServer = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set(store, read_store=store)
    register_tools(server, provider, read_only=False)
    async with connect_client(server) as client:
        yield client


@asynccontextmanager
async def _memory_store(
    *, search_config: SearchConfig | None = None
) -> AsyncIterator[SqliteEngravaCore]:
    """Yield an empty in-memory store without a vector backend.

    Args:
        search_config: Forwarded to the store, to give graph ranking a weight.

    Yields:
        The store.

    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    await connection.execute("PRAGMA foreign_keys=ON")
    backend = SqliteEngravaCore(connection, search_config=search_config)
    await backend.ensure_schema()
    try:
        yield backend
    finally:
        await connection.close()


def _thought(
    thought_id: str,
    essence: str,
    *,
    thought_type: ThoughtType = ThoughtType.BELIEF,
    source: str = "test",
    priority: Priority = Priority.P2,
) -> CoreThoughtRecord:
    """Build a core thought record for seeding.

    Args:
        thought_id: Stable identifier.
        essence: Compact canonical text.
        thought_type: The thought's type.
        source: The ``source`` column.
        priority: Priority level.

    Returns:
        The record.

    """
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=thought_type,
        essence=essence,
        content="Seeded for a paired-behaviour test.",
        priority=priority,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source=source,
    )


class TestListEdgesOrder:
    """``list_edges`` orders by descending ``created_cycle``, then descending ``edge_id``."""

    @staticmethod
    async def _seed(store: SqliteEngravaCore) -> None:
        for thought_id in ("t1", "t2"):
            await store.create_thought(make_thought(thought_id, essence="Edge host", content="x"))
        for edge_id, cycle, edge_type in (
            ("e1", 0, EdgeType.ASSOCIATED),
            ("e3", 0, EdgeType.DEPENDS_ON),
            ("e2", 0, EdgeType.DERIVED_FROM),
            ("e4", 0, EdgeType.MESSAGE_OF),
            ("e0", 7, EdgeType.BRIDGE),
        ):
            await store.create_edge(
                EdgeRecord(
                    edge_id=edge_id,
                    from_thought_id="t1",
                    to_thought_id="t2",
                    edge_type=edge_type,
                    weight=1.0,
                    created_cycle=cycle,
                )
            )

    async def test_ties_on_cycle_come_back_by_descending_edge_id(self) -> None:
        async with _memory_store() as store:
            await self._seed(store)
            async with _client(store) as client:
                result = await client.call_tool("list_edges", {})

        assert result.structured_content is not None
        assert [edge["edge_id"] for edge in result.structured_content["edges"]] == [
            "e0",
            "e4",
            "e3",
            "e2",
            "e1",
        ]

    async def test_a_limited_page_is_the_head_of_that_order(self) -> None:
        async with _memory_store() as store:
            await self._seed(store)
            async with _client(store) as client:
                result = await client.call_tool("list_edges", {"limit": 3})

        assert result.structured_content is not None
        assert [edge["edge_id"] for edge in result.structured_content["edges"]] == [
            "e0",
            "e4",
            "e3",
        ]

    async def test_edges_written_through_link_thoughts_are_listed_by_descending_id(
        self, store: SqliteEngravaCore
    ) -> None:
        async with _client(store) as client:
            for edge_type in ("ASSOCIATED", "DEPENDS_ON", "DERIVED_FROM", "MESSAGE_OF"):
                created = await client.call_tool(
                    "link_thoughts",
                    {
                        "from_thought_id": "thought-alpha",
                        "to_thought_id": "thought-beta",
                        "edge_type": edge_type,
                    },
                )
                assert created.is_error is False
            result = await client.call_tool("list_edges", {})

        assert result.structured_content is not None
        edge_ids = [edge["edge_id"] for edge in result.structured_content["edges"]]
        assert len(edge_ids) == 4
        assert edge_ids == sorted(edge_ids, reverse=True)

    def test_the_readme_states_the_order(self) -> None:
        readme = " ".join((REPO_ROOT / "README.md").read_text(encoding="utf-8").split())

        assert (
            "ordered by descending `created_cycle` and, among edges that tie, by "
            "descending `edge_id`"
        ) in readme

    async def test_the_tool_description_states_the_order(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "order.db"))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)

        async with connect_client(build_server()) as client:
            tools = await client.list_tools()

        description = next(tool for tool in tools.tools if tool.name == "list_edges").description
        assert description is not None
        assert f"{_EDGE_ORDERING_NOTE}." in description
        assert "descending edge_id" in description
        assert "no tiebreaker" not in description
        assert "unspecified" not in description


class TestSearchFillsTopK:
    """``search_memory`` returns up to ``top_k`` hits when more than 50 thoughts match."""

    @pytest.mark.parametrize(("top_k", "expected"), [(10, 10), (51, 51), (100, 100), (1000, 120)])
    async def test_lexical_matches_beyond_fifty(self, top_k: int, expected: int) -> None:
        async with _memory_store() as store:
            for number in range(120):
                await store.create_thought(_thought(f"m-{number:03d}", f"Quokka sighting {number}"))
            async with _client(store) as client:
                result = await client.call_tool(
                    "search_memory", {"query_text": "quokka", "top_k": top_k}
                )

        assert result.structured_content is not None
        assert len(result.structured_content["results"]) == expected

    @pytest.mark.parametrize(("top_k", "expected"), [(500, 500), (501, 501), (1000, 700)])
    async def test_vector_only_matches_beyond_five_hundred_on_sqlite_vec(
        self, tmp_path: Path, top_k: int, expected: int
    ) -> None:
        # No word of the query appears in any thought, so every hit comes from the
        # vector arm of a sqlite-vec store.
        config_path = tmp_path / "engrava.yaml"
        config_path.write_text(
            f"database:\n  path: {tmp_path / 'vec.db'}\n"
            "extensions:\n  vector:\n    backend: sqlite-vec\n    dimension: 4\n",
            encoding="utf-8",
        )
        store = await SqliteEngravaCore.from_config(str(config_path))
        try:
            for number in range(700):
                await store.create_thought(_thought(f"v-{number:04d}", f"Note number {number}"))
                skew = (number % 7) / 10
                await store.store_embedding(
                    f"v-{number:04d}", [1.0, 0.5 + skew, 0.25, 0.125 + skew]
                )
            store._embedding_provider = _FixedVectorProvider()  # type: ignore[assignment]
            async with _client(store) as client:
                result = await client.call_tool(
                    "search_memory", {"query_text": "zzqqxx", "top_k": top_k}
                )
        finally:
            await store.close()

        assert result.structured_content is not None
        assert len(result.structured_content["results"]) == expected


class _FixedVectorProvider:
    """An embedding provider that maps every query text to one 4-dimensional vector."""

    dimension = 4
    model_name = "fixed-vector"

    async def embed(self, text: str) -> list[float]:
        del text
        return [1.0, 0.5, 0.25, 0.125]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


class TestReflectionSlotAtSmallTopK:
    """The best matching reflection survives a ``top_k`` of 1, 2 or 3."""

    @pytest.mark.parametrize("top_k", [1, 2, 3, 4])
    async def test_a_matching_reflection_is_returned(self, top_k: int) -> None:
        async with _memory_store() as store:
            await store.create_thought(
                _thought("refl", "Zebra quokka", thought_type=ThoughtType.REFLECTION)
            )
            async with _client(store) as client:
                result = await client.call_tool(
                    "search_memory", {"query_text": "zebra quokka", "top_k": top_k}
                )

        assert result.structured_content is not None
        assert [hit["thought_id"] for hit in result.structured_content["results"]] == ["refl"]


class TestSelfEdges:
    """A self-edge is refused on write and earns no graph boost when one is already stored."""

    async def test_link_thoughts_refuses_a_thought_linked_to_itself(
        self, store: SqliteEngravaCore
    ) -> None:
        async with _client(store) as client:
            result = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-alpha",
                    "edge_type": "ASSOCIATED",
                },
            )
            listed = await client.call_tool("list_edges", {})

        assert result.is_error is True
        text = result.content[0].text  # type: ignore[union-attr]
        assert "cannot be linked to itself" in text
        assert "Nothing was written" in text
        assert "thought-alpha" not in text
        assert listed.structured_content is not None
        assert listed.structured_content["count"] == 0

    async def test_a_stored_self_edge_does_not_boost_search_rank(self) -> None:
        async with _memory_store(search_config=SearchConfig(default_graph_weight=0.3)) as store:
            for thought_id in ("a", "b", "c"):
                await store.create_thought(_thought(thought_id, "Graph probe topic"))
            await store.create_edge(
                EdgeRecord(
                    edge_id="loop",
                    from_thought_id="a",
                    to_thought_id="b",
                    edge_type=EdgeType.ASSOCIATED,
                    weight=1.0,
                    created_cycle=0,
                )
            )
            # An edge stored before self-edges were refused: written underneath the check.
            await store._db.execute("UPDATE edge SET to_thought_id = 'a' WHERE edge_id = 'loop'")
            await store._db.commit()
            await store.create_edge(
                EdgeRecord(
                    edge_id="real",
                    from_thought_id="b",
                    to_thought_id="c",
                    edge_type=EdgeType.ASSOCIATED,
                    weight=1.0,
                    created_cycle=0,
                )
            )
            async with _client(store) as client:
                result = await client.call_tool(
                    "search_memory", {"query_text": "graph probe topic", "top_k": 10}
                )

        assert result.structured_content is not None
        scores = {hit["thought_id"]: hit["score"] for hit in result.structured_content["results"]}
        # Linked thoughts b and c each get one neighbour's boost; a's only edge is to itself.
        assert scores["b"] == pytest.approx(scores["c"])
        assert scores["a"] < scores["b"]


#: A thought per row for the FIND forms below. ``vendor`` is a ``source`` value that
#: ends in ``or``, which 0.7's parser mistook for the operator.
_FIND_ROWS = (
    ("by-source", "Plain essence one", "vendor", Priority.P2),
    ("by-priority", "Plain essence two", "other", Priority.P1),
    ("neither", "Plain essence three", "other", Priority.P2),
    ("and-value", "salt AND pepper", "other", Priority.P2),
    ("or-value", "tea OR coffee", "other", Priority.P2),
    ("order-value", "sort ORDER BY name", "other", Priority.P2),
    ("limit-value", "take LIMIT 3", "other", Priority.P2),
    ("offset-value", "skip OFFSET 2", "other", Priority.P2),
    ("quote-value", "it's quoted", "other", Priority.P2),
)


class TestFindParsing:
    """``query_memory`` over the FIND forms whose outcome changed in engrava 0.8."""

    @staticmethod
    async def _run(query: str) -> tuple[bool, str, list[str]]:
        async with _memory_store() as store:
            for thought_id, essence, source, priority in _FIND_ROWS:
                await store.create_thought(
                    _thought(thought_id, essence, source=source, priority=priority)
                )
            async with _client(store) as client:
                result = await client.call_tool("query_memory", {"query": query})
        if result.is_error:
            return True, result.content[0].text, []  # type: ignore[union-attr]
        assert result.structured_content is not None
        return False, "", sorted(row["thought_id"] for row in result.structured_content["rows"])

    async def test_an_unquoted_value_ending_in_or_next_to_a_real_or(self) -> None:
        failed, text, ids = await self._run(
            "FIND thoughts WHERE source = vendor OR priority = 'P1'"
        )

        assert not failed, text
        assert ids == ["by-priority", "by-source"]

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("salt AND pepper", "and-value"),
            ("tea OR coffee", "or-value"),
            ("sort ORDER BY name", "order-value"),
            ("take LIMIT 3", "limit-value"),
            ("skip OFFSET 2", "offset-value"),
        ],
    )
    async def test_a_quoted_keyword_is_a_value(self, value: str, expected: str) -> None:
        failed, text, ids = await self._run(f"FIND thoughts WHERE essence = '{value}'")

        assert not failed, text
        assert ids == [expected]

    async def test_a_doubled_quote_is_one_literal_quote_in_a_condition(self) -> None:
        failed, text, ids = await self._run("FIND thoughts WHERE essence = 'it''s quoted'")

        assert not failed, text
        assert ids == ["quote-value"]

    async def test_a_doubled_quote_is_one_literal_quote_in_an_in_list(self) -> None:
        failed, text, ids = await self._run(
            "FIND thoughts WHERE essence IN ('it''s quoted', 'no such essence')"
        )

        assert not failed, text
        assert ids == ["quote-value"]

    @pytest.mark.parametrize(
        "query",
        [
            "FIND thoughts WHERE essence = 'Plain essence one' AND",
            "FIND thoughts WHERE essence = 'Plain essence one' AND AND source = 'vendor'",
        ],
    )
    async def test_a_dangling_or_doubled_and_is_an_error_not_an_empty_result(
        self, query: str
    ) -> None:
        failed, text, ids = await self._run(query)

        assert failed
        assert ids == []
        assert "Dangling 'AND'" in text
        # The parser's own text for a FIND must not widen into the command set.
        assert "COUNT" not in text
        assert "SELECT" not in text

    async def test_nesting_beyond_the_limit_is_a_clean_find_error(self) -> None:
        depth = 330
        query = f"FIND thoughts WHERE {'(' * depth}essence = 'x'{')' * depth}"

        failed, text, ids = await self._run(query)

        assert failed
        assert ids == []
        assert "nested too deeply" in text
        assert "RecursionError" not in text
        assert "COUNT" not in text
        assert "SELECT" not in text
