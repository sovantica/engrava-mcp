"""Domain validation of every wire-supplied numeric bound.

The MCP protocol layer validates an argument's *type*, not its *domain*: ``-1``
is a valid ``int``, and SQLite reads ``LIMIT -1`` as "no limit", so an
unvalidated negative bound silently defeats the scan cap it was meant to
impose.  A huge value is unbounded in effect for the same reason, so both ends
are constrained.

These tests cover every bound the server accepts over the wire
(``search_memory.top_k``, ``search_keywords.top_k``, ``list_memory.limit`` /
``.offset``, ``list_edges.limit``, ``query_memory.limit``, and the
``summarize_recent_memory`` prompt's ``limit``) at the implementation level and
at the real MCP client boundary.

The tests that matter most are in
:class:`TestOutOfRangeBoundsAreRejectedAndPagingStaysExact`: each pairs a
deletion-sensitive rejection (remove the domain guard and the negative bound is
accepted, so the test fails) with an **exact** row count taken against a store
holding strictly more rows, so neither half can pass vacuously.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from engrava import EdgeRecord, EdgeType
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError

import engrava_mcp.prompts as prompts_module
import engrava_mcp.server as server_module
import engrava_mcp.tools.query as query_module
from engrava_mcp.server import (
    MAX_PAGE_LIMIT,
    MAX_TOP_K,
    SERVER_NAME,
    SQLITE_MAX_BOUND_INT,
    SQLITE_MIN_BOUND_INT,
    OutOfRangeBoundError,
    StoreProvider,
    _tool_errors,
    get_edges_impl,
    link_thoughts_impl,
    list_edges_impl,
    list_memory_impl,
    query_memory_impl,
    recent_thoughts_impl,
    register_prompts,
    register_tools,
    search_keywords_impl,
    search_memory_impl,
    store_thought_impl,
)
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from engrava import SqliteEngravaCore
    from mcp import Client

#: A FIND query matching every thought the ``bulk_store`` fixture seeds.
FIND_ALL = "FIND thoughts WHERE lifecycle_status = 'CREATED'"

#: How many thoughts ``bulk_store`` seeds.  Larger than any page size these
#: tests request, so a bounded call is observably shorter than the full set.
SEEDED_COUNT = 30

#: Every thought ``bulk_store`` holds: the two the shared ``store`` fixture
#: seeds plus :data:`SEEDED_COUNT`.  Asserted exactly so a paging test cannot
#: pass against an unexpectedly empty or truncated store.
TOTAL_THOUGHTS = SEEDED_COUNT + 2

#: How many thoughts match the term the bulk rows share.  The two fixture
#: thoughts are about coffee and tea, so only the bulk rows match.
WIDGET_MATCHES = SEEDED_COUNT

#: How many rows :data:`FIND_ALL` returns: newly stored thoughts start in the
#: ``CREATED`` lifecycle state, while the two fixture thoughts are ``ACTIVE``.
CREATED_ROWS = SEEDED_COUNT

#: Values that must be rejected for a page ``limit`` / ``top_k``: zero and
#: negatives defeat the cap outright, and an excessive value is unbounded in
#: effect.
OUT_OF_RANGE_LIMITS = [-1, 0, MAX_PAGE_LIMIT + 1, 10**18]

#: The same, for the ranked-window bound.
OUT_OF_RANGE_TOP_K = [-1, 0, MAX_TOP_K + 1, 10**18]

#: Values that must be rejected for ``offset``: negatives (unchanged), and now
#: also anything above SQLite's own signed-64-bit bind ceiling -- 2**63 is the
#: exact value the deep scan probed, which used to reach sqlite3's bind call
#: and raise a raw, unmapped ``OverflowError``.
OUT_OF_RANGE_OFFSETS = [-1, SQLITE_MAX_BOUND_INT + 1, 2**63, 2**64]

#: Values that must be rejected for ``min_cycle`` / ``max_cycle``: unlike
#: ``offset`` these accept a negative value (see ``CycleFilterBound``'s
#: docstring), so only values outside SQLite's own bind range are rejected,
#: in either direction.
OUT_OF_RANGE_CYCLE_BOUNDS = [
    SQLITE_MAX_BOUND_INT + 1,
    SQLITE_MIN_BOUND_INT - 1,
    2**63,
    -(2**63) - 1,
]

#: A MindQL query matching both thoughts the shared ``store`` fixture seeds
#: (they are ``ACTIVE``, not ``CREATED``, so :data:`FIND_ALL` would not match
#: them -- that one is written for ``bulk_store``).
FIND_ACTIVE = "FIND thoughts WHERE lifecycle_status = 'ACTIVE'"

#: One past SQLite's integer range: an OFFSET that reaches sqlite3 unguarded
#: (OFFSET is interpolated into the SQL text, not bound as a parameter)
#: raises a raw, unmapped ``IntegrityError`` instead of a curated
#: ``OutOfRangeBoundError``.
OUT_OF_RANGE_QUERY_OFFSET = SQLITE_MAX_BOUND_INT + 1

#: Far past that range still. Nothing in the MindQL grammar itself rejects an
#: OFFSET this size -- it parses as a plain (very large) Python int -- so only
#: the domain guard stands between it and the SQL text sqlite3 executes.
HUGE_QUERY_OFFSET = 99999999999999999999999


@asynccontextmanager
async def _client_for(store: SqliteEngravaCore) -> AsyncIterator[Client]:
    """Open a connected client whose tools and prompts query the given store.

    Args:
        store: The seeded store the surface should query.

    Yields:
        A connected client session wired to ``store`` through the real
        boundary, so pydantic's schema validation and ``_tool_errors`` both run.

    """
    server: MCPServer = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    register_prompts(server, provider)
    async with connect_client(server) as client:
        yield client


@pytest.fixture
async def bulk_store(store: SqliteEngravaCore) -> SqliteEngravaCore:
    """Seed the shared store with enough thoughts to observe a page cap.

    Args:
        store: The shared in-memory store fixture.

    Returns:
        The same store, carrying :data:`SEEDED_COUNT` extra thoughts that all
        share a common search term.

    """
    for index in range(SEEDED_COUNT):
        await store_thought_impl(
            store,
            essence=f"bulk thought {index} widget",
            content=f"bulk body {index} widget content",
        )
    return store


class TestOutOfRangeBoundsAreRejectedAndPagingStaysExact:
    """Out-of-range bounds are rejected, and in-range paging is exactly capped.

    Each test pairs two assertions:

    * the ``pytest.raises`` half is *deletion-sensitive* — remove the domain
      guard and the negative bound is accepted, so the test fails;
    * the paging half asserts an **exact** row count against a store holding
      strictly more rows, so it cannot pass vacuously (a broken search that
      returned nothing, or a cap that silently returned everything, both fail).

    The rejected calls raise, so they return no rows to count; the guard's
    effect is therefore asserted through the rejection, and the cap's reality
    through the exact in-range counts. The names say exactly that.
    """

    async def test_negative_list_limit_rejected_and_page_is_exact(
        self, bulk_store: SqliteEngravaCore
    ) -> None:
        # Without the guard SQLite reads LIMIT -1 as "no limit" and this
        # returns every row in the store.
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(bulk_store, limit=-1)

        # The store really does hold more rows than the page ...
        full = await list_memory_impl(bulk_store, limit=MAX_PAGE_LIMIT)
        assert full["count"] == TOTAL_THOUGHTS
        # ... and a paged call returns exactly the page, not the store.
        page = await list_memory_impl(bulk_store, limit=5)
        assert page["count"] == 5

    async def test_negative_top_k_rejected_and_window_is_exact(
        self, bulk_store: SqliteEngravaCore
    ) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await search_keywords_impl(bulk_store, "widget", top_k=-1)

        # Positive control: the term really matches many thoughts ...
        unbounded = await search_keywords_impl(bulk_store, "widget", top_k=MAX_TOP_K)
        assert len(unbounded["results"]) == WIDGET_MATCHES
        # ... so an exact-3 window proves the cap bites, not that search is dead.
        bounded = await search_keywords_impl(bulk_store, "widget", top_k=3)
        assert len(bounded["results"]) == 3

    async def test_negative_query_limit_rejected_and_row_cap_is_exact(
        self, bulk_store: SqliteEngravaCore
    ) -> None:
        # query_memory's limit is interpolated into engrava's SQL string, so it
        # must be rejected before a query object is ever constructed.
        with pytest.raises(OutOfRangeBoundError):
            await query_memory_impl(bulk_store, FIND_ALL, limit=-1)

        unbounded = await query_memory_impl(bulk_store, FIND_ALL, limit=MAX_PAGE_LIMIT)
        assert len(unbounded["rows"]) == CREATED_ROWS
        bounded = await query_memory_impl(bulk_store, FIND_ALL, limit=4)
        assert len(bounded["rows"]) == 4

    async def test_negative_recent_limit_rejected_and_listing_is_exact(
        self, bulk_store: SqliteEngravaCore
    ) -> None:
        # This is the implementation the summarize_recent_memory prompt reaches
        # with its wire-supplied limit.
        with pytest.raises(OutOfRangeBoundError):
            await recent_thoughts_impl(bulk_store, limit=-1)

        unbounded = await recent_thoughts_impl(bulk_store, limit=MAX_PAGE_LIMIT)
        assert len(unbounded["thoughts"]) == TOTAL_THOUGHTS
        bounded = await recent_thoughts_impl(bulk_store, limit=2)
        assert len(bounded["thoughts"]) == 2

    async def test_over_max_limit_is_rejected(self, bulk_store: SqliteEngravaCore) -> None:
        # A lower bound alone would not close the hole: a huge value is equally
        # unbounded in effect, so the ceiling is enforced independently. (This
        # store is far smaller than the cap, so the assertion is the rejection
        # itself — the ceiling is a contract, not an observable row count here.)
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(bulk_store, limit=MAX_PAGE_LIMIT + 1)
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(bulk_store, limit=10**18)


class TestQueryMemoryOwnLimitIsBounded:
    """``query_memory`` bounds the query text's own ``LIMIT``, not just the argument.

    Before this guard, the ``limit`` *argument* was checked against
    :data:`MAX_PAGE_LIMIT`, but a ``LIMIT`` written into the query text itself
    was executed as-is -- including no ``LIMIT`` at all, which ran unbounded.
    Each test here pairs a deletion-sensitive rejection or injection with an
    exact row count against ``bulk_store`` (more rows than any capped page
    size used below), so the cap's reality is observable rather than assumed.
    """

    async def test_no_limit_in_query_is_capped_not_unbounded(
        self, bulk_store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # bulk_store holds more CREATED rows than this lowered cap, so an
        # injected LIMIT is observable without building a 5000+ row store.
        # query_memory_impl now reads MAX_PAGE_LIMIT from its own module
        # (engrava_mcp.tools.query), not from engrava_mcp.server.
        monkeypatch.setattr(query_module, "MAX_PAGE_LIMIT", 5)

        # FIND_ALL carries no LIMIT clause and no `limit` argument is passed:
        # without injection this returns every CREATED row (CREATED_ROWS),
        # not the cap.
        result = await query_memory_impl(bulk_store, FIND_ALL)
        assert len(result["rows"]) == 5

    async def test_over_cap_in_query_limit_is_refused(self, bulk_store: SqliteEngravaCore) -> None:
        # The real MAX_PAGE_LIMIT is used here (no monkeypatch needed): the
        # rejection happens before the store is ever touched, so the store's
        # actual size is irrelevant to this assertion.
        with pytest.raises(OutOfRangeBoundError) as exc_info:
            await query_memory_impl(bulk_store, f"{FIND_ALL} LIMIT {MAX_PAGE_LIMIT + 1}")
        # Same bound message shape every other tool uses, naming the cap.
        assert str(MAX_PAGE_LIMIT) in str(exc_info.value)

        with pytest.raises(OutOfRangeBoundError):
            await query_memory_impl(bulk_store, f"{FIND_ALL} LIMIT 100000")

    async def test_in_range_in_query_limit_is_honoured_when_no_argument(
        self, bulk_store: SqliteEngravaCore
    ) -> None:
        # An in-query LIMIT within range, with no `limit` argument, still
        # works -- the new cap-checking path is not itself a regression.
        result = await query_memory_impl(bulk_store, f"{FIND_ALL} LIMIT 5")
        assert len(result["rows"]) == 5

    async def test_limit_argument_overrides_in_query_limit(
        self, bulk_store: SqliteEngravaCore
    ) -> None:
        # Precedence: the `limit` argument always wins over a LIMIT already
        # in the query text -- it replaces it rather than being compared
        # against it. The in-query LIMIT (5) would produce a different count
        # than the argument (3), so this is deletion-sensitive to a precedence
        # flip in either direction.
        overridden = await query_memory_impl(bulk_store, f"{FIND_ALL} LIMIT 5", limit=3)
        assert len(overridden["rows"]) == 3


class TestQueryMemoryOwnOffsetIsBounded:
    """``query_memory`` bounds the query text's own ``OFFSET``, on every limit path.

    ``_with_limit`` only ever replaces ``limit`` (see :func:`_with_limit`), so the
    parsed ``OFFSET`` reaches ``effective`` unchanged no matter which of the three
    limit paths ran: the ``limit`` argument, the injected cap, or the query's own
    ``LIMIT``. The out-of-range case is parameterized across all three -- a guard
    placed in only one branch would still fail the other two.
    """

    @pytest.mark.parametrize(
        ("query", "limit"),
        [
            pytest.param(
                f"{FIND_ACTIVE} OFFSET {OUT_OF_RANGE_QUERY_OFFSET}",
                1,
                id="limit-argument",
            ),
            pytest.param(
                f"{FIND_ACTIVE} OFFSET {OUT_OF_RANGE_QUERY_OFFSET}",
                None,
                id="injected-cap",
            ),
            pytest.param(
                f"{FIND_ACTIVE} LIMIT 1 OFFSET {OUT_OF_RANGE_QUERY_OFFSET}",
                None,
                id="query-own-limit",
            ),
            pytest.param(
                f"{FIND_ACTIVE} OFFSET {HUGE_QUERY_OFFSET}",
                None,
                id="far-past-the-ceiling",
            ),
        ],
    )
    async def test_out_of_range_offset_is_rejected_on_every_limit_path(
        self, store: SqliteEngravaCore, query: str, limit: int | None
    ) -> None:
        # Without the guard, this OFFSET is interpolated into the SQL text
        # unguarded and reaches sqlite3, raising a raw, unmapped
        # IntegrityError instead of the curated bound error.
        with pytest.raises(OutOfRangeBoundError) as exc_info:
            await query_memory_impl(store, query, limit=limit)
        assert "the query's OFFSET clause" in str(exc_info.value)

    async def test_out_of_range_query_offset_is_rejected_over_the_wire_with_the_full_message(
        self, store: SqliteEngravaCore
    ) -> None:
        # The parametrized test above calls query_memory_impl directly and
        # checks only that the offending argument's name appears. This one
        # drives the real MCP client end to end and checks the *complete*
        # curated message -- the received value and the accepted range too.
        # The expectations are independent literals, not derived from
        # OutOfRangeBoundError's own formatting: deriving them that way would
        # make the assertion tautological -- if the formatter dropped the
        # argument, value, or range, both sides would change together and the
        # test would still pass.
        async with _client_for(store) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": f"FIND thoughts LIMIT 1 OFFSET {OUT_OF_RANGE_QUERY_OFFSET}"},
            )
        assert result.is_error is True
        text = result.content[0].text  # type: ignore[union-attr]
        assert "the query's OFFSET clause" in text
        assert "received 9223372036854775808" in text
        assert "between 0 and 9223372036854775807" in text
        # The raw sqlite3 failure this guard prevents must never reach the
        # client over the real MCP boundary either.
        assert "IntegrityError" not in text
        assert "datatype mismatch" not in text

    async def test_offset_at_the_sqlite_ceiling_returns_zero_rows(
        self, store: SqliteEngravaCore
    ) -> None:
        # The ceiling itself is in-domain (an inclusive bound), and a store
        # this small holds nothing that far in -- an empty result proves the
        # offset reached the query rather than being silently dropped.
        result = await query_memory_impl(store, f"{FIND_ACTIVE} OFFSET {SQLITE_MAX_BOUND_INT}")
        assert result["rows"] == []

    async def test_offset_one_skips_the_first_of_two_thoughts(
        self, store: SqliteEngravaCore
    ) -> None:
        result = await query_memory_impl(store, f"{FIND_ACTIVE} OFFSET 1")
        assert len(result["rows"]) == 1


class TestImplLevelBounds:
    """Every wire-supplied bound is domain-validated in its implementation."""

    @pytest.mark.parametrize("top_k", OUT_OF_RANGE_TOP_K)
    async def test_search_memory_top_k(self, store: SqliteEngravaCore, top_k: int) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await search_memory_impl(store, "coffee", top_k=top_k)

    @pytest.mark.parametrize("top_k", OUT_OF_RANGE_TOP_K)
    async def test_search_keywords_top_k(self, store: SqliteEngravaCore, top_k: int) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await search_keywords_impl(store, "coffee", top_k=top_k)

    @pytest.mark.parametrize("limit", OUT_OF_RANGE_LIMITS)
    async def test_list_memory_limit(self, store: SqliteEngravaCore, limit: int) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(store, limit=limit)

    async def test_list_memory_negative_offset(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(store, offset=-1)

    async def test_list_edges_negative_offset(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await list_edges_impl(store, offset=-1)

    @pytest.mark.parametrize("offset", OUT_OF_RANGE_OFFSETS)
    async def test_list_edges_offset_above_sqlite_bind_ceiling(
        self, store: SqliteEngravaCore, offset: int
    ) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await list_edges_impl(store, offset=offset)

    async def test_list_edges_offset_at_the_sqlite_ceiling_is_valid(
        self, store: SqliteEngravaCore
    ) -> None:
        result = await list_edges_impl(store, offset=SQLITE_MAX_BOUND_INT)
        assert result["offset"] == SQLITE_MAX_BOUND_INT

    async def test_list_memory_zero_offset_is_valid(self, store: SqliteEngravaCore) -> None:
        # Zero is a legitimate page start and must not be rejected.
        result = await list_memory_impl(store, offset=0)
        assert result["offset"] == 0

    @pytest.mark.parametrize("offset", OUT_OF_RANGE_OFFSETS)
    async def test_list_memory_offset_above_sqlite_bind_ceiling(
        self, store: SqliteEngravaCore, offset: int
    ) -> None:
        # offset used to have no upper bound at all: 2**63 reached sqlite3's
        # own bind call and raised a raw OverflowError there instead of a
        # domain error here.
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(store, offset=offset)

    @pytest.mark.parametrize("offset", OUT_OF_RANGE_OFFSETS)
    @pytest.mark.parametrize("limit", [None, 1])
    async def test_query_memory_offset_argument(
        self, store: SqliteEngravaCore, offset: int, limit: int | None
    ) -> None:
        # The argument is checked on its own, before the query is built, on both
        # limit paths, and the error names the argument rather than the query text.
        with pytest.raises(OutOfRangeBoundError) as exc_info:
            await query_memory_impl(store, FIND_ACTIVE, limit=limit, offset=offset)
        assert "offset" in str(exc_info.value)
        assert "the query's OFFSET clause" not in str(exc_info.value)

    async def test_query_memory_offset_argument_replaces_an_out_of_range_query_offset(
        self, store: SqliteEngravaCore
    ) -> None:
        # The query's own OFFSET is not read once the argument replaces it, so an
        # in-range argument makes a query that would be refused run.
        result = await query_memory_impl(
            store, f"{FIND_ACTIVE} OFFSET {OUT_OF_RANGE_QUERY_OFFSET}", offset=1
        )
        assert len(result["rows"]) == 1
        assert result["offset"] == 1

    async def test_query_memory_offset_at_the_sqlite_ceiling_is_valid(
        self, store: SqliteEngravaCore
    ) -> None:
        result = await query_memory_impl(store, FIND_ACTIVE, offset=SQLITE_MAX_BOUND_INT)
        assert result["rows"] == []
        assert result["offset"] == SQLITE_MAX_BOUND_INT

    async def test_list_memory_offset_at_the_sqlite_ceiling_is_valid(
        self, store: SqliteEngravaCore
    ) -> None:
        # The ceiling itself is inside the domain (an inclusive bound).
        result = await list_memory_impl(store, offset=SQLITE_MAX_BOUND_INT)
        assert result["offset"] == SQLITE_MAX_BOUND_INT

    @pytest.mark.parametrize("cycle_bound", OUT_OF_RANGE_CYCLE_BOUNDS)
    async def test_list_memory_min_cycle_outside_sqlite_bind_range(
        self, store: SqliteEngravaCore, cycle_bound: int
    ) -> None:
        # min_cycle / max_cycle had no bound at all before this fix -- neither
        # a floor nor a ceiling -- so either extreme reached sqlite3's bind
        # call unguarded.
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(store, min_cycle=cycle_bound)

    @pytest.mark.parametrize("cycle_bound", OUT_OF_RANGE_CYCLE_BOUNDS)
    async def test_list_memory_max_cycle_outside_sqlite_bind_range(
        self, store: SqliteEngravaCore, cycle_bound: int
    ) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await list_memory_impl(store, max_cycle=cycle_bound)

    async def test_list_memory_negative_min_cycle_is_valid_and_excludes_nothing(
        self, store: SqliteEngravaCore
    ) -> None:
        # Unlike offset, a negative min_cycle is in-domain rather than
        # rejected: as a lower bound it is trivially satisfied by any
        # updated_cycle (always >= 0), so it behaves the same as omitting the
        # filter entirely -- both seeded thoughts still come back.
        with_bound = await list_memory_impl(store, min_cycle=-5)
        without_bound = await list_memory_impl(store)
        assert with_bound["count"] == without_bound["count"] == 2

    async def test_list_memory_negative_max_cycle_is_valid_and_excludes_everything(
        self, store: SqliteEngravaCore
    ) -> None:
        # A negative max_cycle is also in-domain, but as an upper bound it is
        # never satisfied (updated_cycle is always >= 0) -- a legitimate,
        # non-error way to get an empty page, not a bound violation.
        result = await list_memory_impl(store, max_cycle=-1)
        assert result["count"] == 0

    @pytest.mark.parametrize("limit", OUT_OF_RANGE_LIMITS)
    async def test_list_edges_limit(self, store: SqliteEngravaCore, limit: int) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await list_edges_impl(store, limit=limit)

    @pytest.mark.parametrize("limit", OUT_OF_RANGE_LIMITS)
    async def test_get_edges_limit(self, store: SqliteEngravaCore, limit: int) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await get_edges_impl(store, "thought-alpha", limit=limit)

    @pytest.mark.parametrize("limit", OUT_OF_RANGE_LIMITS)
    async def test_query_memory_limit(self, store: SqliteEngravaCore, limit: int) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await query_memory_impl(store, FIND_ALL, limit=limit)

    @pytest.mark.parametrize("limit", OUT_OF_RANGE_LIMITS)
    async def test_recent_thoughts_limit(self, store: SqliteEngravaCore, limit: int) -> None:
        with pytest.raises(OutOfRangeBoundError):
            await recent_thoughts_impl(store, limit=limit)

    async def test_max_boundary_values_are_accepted(self, store: SqliteEngravaCore) -> None:
        # The maxima themselves are inside the domain (inclusive bounds).
        assert (await list_memory_impl(store, limit=MAX_PAGE_LIMIT))["limit"] == MAX_PAGE_LIMIT
        assert isinstance(
            (await search_keywords_impl(store, "coffee", top_k=MAX_TOP_K))["results"], list
        )

    async def test_query_memory_without_limit_still_works(self, store: SqliteEngravaCore) -> None:
        # An omitted limit is not itself a bound to validate; MAX_PAGE_LIMIT is
        # injected instead of reaching the store unbounded (see
        # TestQueryMemoryOwnLimitIsBounded), and the call must not be rejected.
        result = await query_memory_impl(store, FIND_ALL)
        assert isinstance(result["rows"], list)


class TestBoundErrorsAreCleanAtTheBoundary:
    """An out-of-range bound surfaces a clean, actionable ToolError."""

    async def test_impl_error_maps_to_clean_tool_error(self, store: SqliteEngravaCore) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await list_memory_impl(store, limit=-1)
        text = str(excinfo.value)
        # Names the caller's own argument, its value, and the accepted range ...
        assert "limit" in text
        assert str(MAX_PAGE_LIMIT) in text
        # ... and leaks no internal symbol or stack frame.
        assert "OutOfRangeBoundError" not in text
        assert "Traceback" not in text
        assert "sqlite" not in text.lower()

    @pytest.mark.parametrize(
        ("tool", "arguments"),
        [
            ("list_memory", {"limit": -1}),
            ("list_memory", {"offset": -1}),
            ("search_keywords", {"query": "coffee", "top_k": -1}),
            ("search_memory", {"query_text": "coffee", "top_k": -1}),
            (
                "search_memory",
                {"query_text": "coffee", "collapse_key": ["a"], "collapse_max_per_unit": 0},
            ),
            (
                "search_memory",
                {
                    "query_text": "coffee",
                    "collapse_key": ["a"],
                    "collapse_max_per_unit": MAX_TOP_K + 1,
                },
            ),
            ("list_edges", {"limit": -1}),
            ("list_edges", {"offset": -1}),
            ("list_edges", {"offset": SQLITE_MAX_BOUND_INT + 1}),
            ("list_edges", {"offset": 2**63}),
            ("query_memory", {"query": FIND_ALL, "limit": -1}),
            ("list_memory", {"limit": 10**18}),
            ("search_keywords", {"query": "coffee", "top_k": MAX_TOP_K + 1}),
            ("list_memory", {"offset": SQLITE_MAX_BOUND_INT + 1}),
            ("list_memory", {"offset": 2**63}),
            ("list_memory", {"min_cycle": SQLITE_MAX_BOUND_INT + 1}),
            ("list_memory", {"max_cycle": SQLITE_MIN_BOUND_INT - 1}),
        ],
    )
    async def test_out_of_range_bound_is_rejected_over_the_wire(
        self,
        store: SqliteEngravaCore,
        tool: str,
        arguments: dict[str, object],
    ) -> None:
        # Rejected at the real MCP boundary — whether by the advertised schema
        # or by the implementation's own guard, the client gets an error rather
        # than an unbounded result.
        async with _client_for(store) as client:
            result = await client.call_tool(tool, arguments)
        assert result.is_error is True

    async def test_valid_bounds_still_succeed_over_the_wire(self, store: SqliteEngravaCore) -> None:
        # The guard is presentation-only for in-domain values.
        async with _client_for(store) as client:
            result = await client.call_tool("list_memory", {"limit": 2, "offset": 0})
        assert result.is_error is False
        assert result.structured_content is not None
        assert result.structured_content["limit"] == 2

    async def test_negative_prompt_limit_is_refused_without_reading_the_store(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The prompt's limit crosses the wire as text.  A value that is not a whole
        # number is refused by the argument parsing; a whole number outside the
        # range is refused by the guard at the top of the body.  Both reach the
        # client as an MCPError that mentions "limit", so the claim here is made
        # on the exact text the client receives, which differs between the two
        # (the parsing answer is pinned in test_schema_refusals), and on the
        # store not having been read.
        store_reads: list[int] = []
        real_recent_thoughts = server_module.recent_thoughts_impl

        async def _recording_recent_thoughts(
            store: SqliteEngravaCore, *, limit: int, scopes: object = None
        ) -> dict[str, object]:
            store_reads.append(limit)
            return await real_recent_thoughts(store, limit=limit, scopes=scopes)

        # summarize_recent_memory calls recent_thoughts_impl through
        # engrava_mcp.prompts, which holds its own imported reference.
        monkeypatch.setattr(prompts_module, "recent_thoughts_impl", _recording_recent_thoughts)

        async with _client_for(store) as client:
            with pytest.raises(MCPError) as excinfo:
                await client.get_prompt("summarize_recent_memory", {"limit": "-1"})
            # Control: an in-range limit does reach the store read through the same
            # recorder, so the absence of the refused limit asserted below is the rejection and not
            # a recorder that never observes anything.
            await client.get_prompt("summarize_recent_memory", {"limit": "2"})

        assert store_reads == [2]
        # The guard in the body answered, in the argument's own words, and the
        # client never sees the internal exception name.
        assert str(excinfo.value) == "limit must be between 1 and 5000; received -1."

    async def test_prompt_body_maps_a_bad_limit_to_a_curated_message(
        self, store: SqliteEngravaCore
    ) -> None:
        # The whole point of the second guard: exercise the prompt body on the
        # path where the protocol layer does NOT apply. Calling the registered
        # handler's unwrapped function bypasses pydantic's argument validation,
        # exactly as a caller reaching the body without that layer would.
        # Unguarded, this surfaces a raw OutOfRangeBoundError to the client.
        server: MCPServer = MCPServer(SERVER_NAME)
        provider = StoreProvider()
        provider.set(store)
        register_prompts(server, provider)

        registered = {prompt.name: prompt for prompt in server._prompt_manager.list_prompts()}
        body = registered["summarize_recent_memory"].fn.__wrapped__

        with pytest.raises(ToolError) as excinfo:
            await body(limit=-1)

        text = str(excinfo.value)
        assert "limit" in text
        assert str(MAX_PAGE_LIMIT) in text
        # The client never sees the internal exception name or a stack frame.
        assert "OutOfRangeBoundError" not in text
        assert "Traceback" not in text

    async def test_prompt_body_still_renders_for_a_valid_limit(
        self, store: SqliteEngravaCore
    ) -> None:
        # The guard is presentation-only on the happy path.
        server: MCPServer = MCPServer(SERVER_NAME)
        provider = StoreProvider()
        provider.set(store)
        register_prompts(server, provider)

        registered = {prompt.name: prompt for prompt in server._prompt_manager.list_prompts()}
        body = registered["summarize_recent_memory"].fn.__wrapped__

        rendered = await body(limit=2)
        assert isinstance(rendered, str)
        assert rendered


class TestBoundsAdvertisedInToolSchema:
    """The bounds are published in the advertised MCP tool schema."""

    async def test_schema_publishes_limit_and_top_k_bounds(self, store: SqliteEngravaCore) -> None:
        async with _client_for(store) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

        list_memory_schema = tools["list_memory"].input_schema["properties"]
        assert list_memory_schema["limit"]["minimum"] == 1
        assert list_memory_schema["limit"]["maximum"] == MAX_PAGE_LIMIT
        assert list_memory_schema["offset"]["minimum"] == 0
        assert list_memory_schema["offset"]["maximum"] == SQLITE_MAX_BOUND_INT

        keywords_schema = tools["search_keywords"].input_schema["properties"]
        assert keywords_schema["top_k"]["minimum"] == 1
        assert keywords_schema["top_k"]["maximum"] == MAX_TOP_K

        # search_memory carries the same ranked-window bound as search_keywords.
        memory_schema = tools["search_memory"].input_schema["properties"]
        assert memory_schema["top_k"]["minimum"] == 1
        assert memory_schema["top_k"]["maximum"] == MAX_TOP_K

        from engrava_mcp.constants import MAX_COLLAPSE_PATHS

        # The collapse depth is bounded by the same window, inside its nullable union.
        depth_branches = memory_schema["collapse_max_per_unit"]["anyOf"]
        depth = next(branch for branch in depth_branches if branch.get("type") == "integer")
        assert depth["minimum"] == 1
        assert depth["maximum"] == MAX_TOP_K
        # The collapse key lists one to eight paths.
        key = next(
            branch
            for branch in memory_schema["collapse_key"]["anyOf"]
            if branch.get("type") == "array"
        )
        assert key["minItems"] == 1
        assert key["maxItems"] == MAX_COLLAPSE_PATHS

        # Both ends of the edge-listing page size, not just the ceiling, and its offset.
        edges_schema = tools["list_edges"].input_schema["properties"]
        assert edges_schema["offset"]["minimum"] == 0
        assert edges_schema["offset"]["maximum"] == SQLITE_MAX_BOUND_INT
        assert edges_schema["limit"]["minimum"] == 1
        assert edges_schema["limit"]["maximum"] == MAX_PAGE_LIMIT

    async def test_schema_publishes_bounds_on_the_nullable_query_limit(
        self, store: SqliteEngravaCore
    ) -> None:
        # query_memory's limit is optional, so its bounds may sit inside a
        # nullable union rather than on the property itself. Assert they are
        # advertised either way — and that omitting the limit stays legal.
        async with _client_for(store) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

        limit_schema = tools["query_memory"].input_schema["properties"]["limit"]
        branches = limit_schema.get("anyOf", [limit_schema])
        bounded = [branch for branch in branches if "maximum" in branch]
        assert bounded, f"no bounded branch in the advertised schema: {limit_schema!r}"
        assert bounded[0]["minimum"] == 1
        assert bounded[0]["maximum"] == MAX_PAGE_LIMIT

    async def test_schema_publishes_bounds_on_the_nullable_get_edges_limit(
        self, store: SqliteEngravaCore
    ) -> None:
        # get_edges' limit is optional, like query_memory's, so its bounds may
        # sit inside a nullable union rather than on the property itself.
        async with _client_for(store) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

        schema = tools["get_edges"].input_schema
        limit_schema = schema["properties"]["limit"]
        branches = limit_schema.get("anyOf", [limit_schema])
        bounded = [branch for branch in branches if "maximum" in branch]
        assert bounded, f"no bounded branch in the advertised schema: {limit_schema!r}"
        assert bounded[0]["minimum"] == 1
        assert bounded[0]["maximum"] == MAX_PAGE_LIMIT
        # The bounded branch is really the integer one, not merely a branch
        # that happens to carry numeric-looking "minimum"/"maximum" keys.
        assert bounded[0]["type"] == "integer"
        # And the argument stays optional: omitting it must not be rejected as
        # a missing required field.
        assert "limit" not in schema.get("required", [])

    async def test_schema_publishes_bounds_on_the_nullable_cycle_filters(
        self, store: SqliteEngravaCore
    ) -> None:
        # min_cycle / max_cycle are optional, like query_memory's limit, so
        # their bounds may sit inside a nullable union rather than on the
        # property itself. Assert both ends of SQLite's own bind range are
        # advertised for each.
        async with _client_for(store) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}

        properties = tools["list_memory"].input_schema["properties"]
        for name in ("min_cycle", "max_cycle"):
            field_schema = properties[name]
            branches = field_schema.get("anyOf", [field_schema])
            bounded = [branch for branch in branches if "maximum" in branch]
            assert bounded, f"no bounded branch advertised for {name}: {field_schema!r}"
            assert bounded[0]["minimum"] == SQLITE_MIN_BOUND_INT
            assert bounded[0]["maximum"] == SQLITE_MAX_BOUND_INT

    async def test_prompt_argument_is_advertised(self, store: SqliteEngravaCore) -> None:
        # The prompt's limit crosses the wire, so a client can supply it and it
        # must appear in the advertised argument list.
        async with _client_for(store) as client:
            prompts = {prompt.name: prompt for prompt in (await client.list_prompts()).prompts}

        arguments = prompts["summarize_recent_memory"].arguments
        assert arguments is not None
        assert "limit" in {argument.name for argument in arguments}


class TestQueryObjectBoundary:
    """A value crossing the wire never becomes a query-object identifier."""

    async def test_limit_is_validated_before_a_query_object_is_built(
        self, store: SqliteEngravaCore
    ) -> None:
        # query_memory's limit is interpolated into engrava's SQL string rather
        # than bound, so validation must happen before the MindQLQuery is
        # constructed. A rejected bound must surface as the domain error, never
        # as a database error from a constructed query.
        with pytest.raises(OutOfRangeBoundError):
            await query_memory_impl(store, FIND_ALL, limit=-1)

    async def test_edge_metadata_write_then_bounded_edge_listing(
        self, store: SqliteEngravaCore
    ) -> None:
        # A bounded list_edges call still returns real data — the guard does not
        # break the happy path it protects.
        first = await store_thought_impl(store, essence="bound source", content="source body")
        second = await store_thought_impl(store, essence="bound target", content="target body")
        await link_thoughts_impl(
            store,
            first["thought"]["thought_id"],
            second["thought"]["thought_id"],
            EdgeType.ASSOCIATED,
        )
        listed = await list_edges_impl(store, limit=1)
        assert listed["count"] == 1


class TestGetEdgesLimitReachesTheStoreOnlyWhenValid:
    """``get_edges``'s ``limit`` is engrava's own SQL cap, not a fetch-all sliced here.

    Each test spies on the store's own ``get_edges`` by recording the ``limit`` it was
    called with (while still delegating to the real method, so the surrounding
    assertions have real data to check). A guard that only *looks* like it bounds the
    query — e.g. one that fetches everything and slices the response — would still pass
    a plain "the result has k rows" check; recording what reaches the store instead is
    deletion- and regression-sensitive to that.
    """

    def _spy(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        calls: list[int | None],
    ) -> None:
        """Wrap ``store.get_edges`` to record every ``limit`` it is called with.

        Args:
            store: The store whose ``get_edges`` to wrap.
            monkeypatch: Fixture used to install the wrapped method.
            calls: List that receives the ``limit`` from every call.

        """
        real_get_edges = store.get_edges

        async def _recording_get_edges(
            thought_id: str,
            *,
            direction: str = "BOTH",
            limit: int | None = None,
        ) -> list[EdgeRecord]:
            calls.append(limit)
            return await real_get_edges(thought_id, direction=direction, limit=limit)

        monkeypatch.setattr(store, "get_edges", _recording_get_edges)

    async def test_out_of_range_limit_raises_and_never_reaches_the_store(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int | None] = []
        self._spy(store, monkeypatch, calls)

        with pytest.raises(OutOfRangeBoundError):
            await get_edges_impl(store, "thought-alpha", limit=0)
        with pytest.raises(OutOfRangeBoundError):
            await get_edges_impl(store, "thought-alpha", limit=MAX_PAGE_LIMIT + 1)

        assert calls == []

    async def test_valid_limit_is_forwarded_to_the_store(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int | None] = []
        self._spy(store, monkeypatch, calls)

        await get_edges_impl(store, "thought-alpha", limit=3)

        assert calls == [3]

    async def test_omitted_limit_still_calls_the_store_exactly_once_with_none(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int | None] = []
        self._spy(store, monkeypatch, calls)

        await get_edges_impl(store, "thought-alpha")

        # Deletion-sensitive to a guard that stops calling the store at all
        # when limit is omitted, not only to what value it is called with.
        assert calls == [None]

    async def test_control_limit_succeeds_and_rejected_limits_never_reach_the_store_over_the_wire(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int | None] = []
        self._spy(store, monkeypatch, calls)

        async with _client_for(store) as client:
            control = await client.call_tool(
                "get_edges", {"thought_id": "thought-alpha", "limit": 1}
            )
            rejected_zero = await client.call_tool(
                "get_edges", {"thought_id": "thought-alpha", "limit": 0}
            )
            rejected_over = await client.call_tool(
                "get_edges",
                {"thought_id": "thought-alpha", "limit": MAX_PAGE_LIMIT + 1},
            )

        assert control.is_error is False
        assert rejected_zero.is_error is True
        assert rejected_over.is_error is True
        # Only the accepted control call ever reached the store.
        assert calls == [1]
