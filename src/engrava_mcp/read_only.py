"""The read surface this server's read tools call.

:class:`ReadOnlyMcpStore` names the eleven store calls the read ``_impl`` functions in
:mod:`engrava_mcp.server` actually make, narrower than engrava's own
``EngravaReadProtocol``, so a read tool that reached for anything else is a type
error, not a silent gap.  Both :class:`~engrava.SqliteEngravaCore` (a read-write
server) and :class:`~engrava.ReadOnlyEngrava` (a read-only server, where the
database is opened ``mode=ro`` through :func:`engrava.open_read_only`) satisfy it.

**Guarantee, stated exactly:** in read-only mode no read stages a write.  The
connection is a SQLite ``mode=ro`` connection, so SQLite itself refuses any write,
and engrava's view runs every read with access tracking suppressed, so not even a
deferred access-count update is staged.  The view also refuses mutation MindQL plans
and extension command maps; ``query_memory`` sends only ``FIND`` in any case.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import (
        ActionRecord,
        EdgeRecord,
        EdgeType,
        EngravaMetrics,
        HybridSearchResult,
        KnowledgeSource,
        MetadataFilter,
        MindQLExtension,
        MindQLQuery,
        MindQLResult,
        ThoughtRecord,
    )


@runtime_checkable
class ReadOnlyMcpStore(Protocol):
    """The read surface this server's read tools and resources call through a store.

    Names exactly the eleven store calls the read ``_impl`` functions in
    :mod:`engrava_mcp.server` make — not engrava's full
    :class:`~engrava.EngravaReadProtocol`, which also covers capabilities (``recall``,
    ``search_similar``, ``get_embedding``, ``max_cycle``) this server
    never calls. Both :class:`~engrava.SqliteEngravaCore` and
    :class:`~engrava.ReadOnlyEngrava` satisfy this protocol structurally, so either can
    be handed to a read ``_impl`` function typed against it.
    """

    async def get_thought(self, thought_id: str) -> ThoughtRecord | None:
        """Retrieve a thought by its identifier.

        Args:
            thought_id: Identifier of the thought to retrieve.

        Returns:
            The thought record, or ``None`` if not found.

        """
        ...

    async def get_thoughts(self, thought_ids: Sequence[str]) -> list[ThoughtRecord | None]:
        """Retrieve many thoughts by identifier in one call, keeping the input's order.

        Args:
            thought_ids: Identifiers of the thoughts to retrieve.

        Returns:
            One entry per identifier, in input order: the record, or ``None`` where
            the thought is not found.

        """
        ...

    async def list_thoughts(
        self,
        *,
        priority: str | None = None,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        min_cycle: int | None = None,
        max_cycle: int | None = None,
        visibility: str | None = None,
        include_expired: bool = False,
        provenance_filter: MetadataFilter | None = None,
        filters: MetadataFilter | None = None,
        order_by: Literal["updated_cycle", "updated_at", "created_at"] = "updated_cycle",
        limit: int = 50,
        offset: int = 0,
    ) -> list[ThoughtRecord]:
        """List thoughts matching the given filters.

        Every filter is applied in the query, before the order, the limit and the
        offset.

        Args:
            priority: Filter by priority level.
            lifecycle_status: Filter by lifecycle status.
            thought_type: Filter by thought type.
            min_cycle: Minimum ``updated_cycle`` (inclusive).
            max_cycle: Maximum ``updated_cycle`` (inclusive).
            visibility: Include only thoughts with this visibility.
            include_expired: If ``True``, include expired thoughts.
            provenance_filter: Optional typed filter over the provenance column.
            filters: Optional typed filter over the thought's metadata.
            order_by: What the listing is ordered by, newest first; ties
                always break by descending ``thought_id``.
            limit: Maximum number of results to return.
            offset: Number of results to skip.

        Returns:
            The matching thought records.

        """
        ...

    async def search_fts(
        self,
        query: str,
        top_k: int = 10,
        *,
        include_archived: bool = False,
    ) -> list[tuple[str, float]]:
        """Run a full-text BM25 keyword search.

        Args:
            query: Search query string (FTS5 syntax supported).
            top_k: Maximum number of results.
            include_archived: When ``True``, re-admit archived thoughts.

        Returns:
            ``(thought_id, bm25_score)`` pairs, most relevant first.

        """
        ...

    async def search_hybrid(
        self,
        query_text: str,
        *,
        top_k: int = 10,
        include_reflections: bool = True,
        recency_now: str | None = None,
        include_archived: bool = False,
        thought_type: str | None = None,
        lifecycle_status: str | None = None,
        priority: str | None = None,
        filters: MetadataFilter | None = None,
        thought_visibility: str | None = None,
        collapse_key: Sequence[str] | None = None,
        collapse_max_per_unit: int | None = None,
    ) -> HybridSearchResult:
        """Run a hybrid (lexical + vector + recency) ranked search.

        Every filter is applied inside the search, before ranking.  Collapse runs
        after the filters and the ranking, before the window is cut.

        Args:
            query_text: Natural-language query text.
            top_k: Maximum number of ranked results.
            include_reflections: Whether consolidated reflection thoughts may
                appear in the results.
            recency_now: Optional ISO-8601 instant driving transaction-time
                recency; it also sets the instant at which expiry is judged.
            include_archived: When ``True``, re-admit archived thoughts.
            thought_type: Rank only thoughts of this type.
            lifecycle_status: Rank only thoughts in this state.
            priority: Rank only thoughts at this priority level.
            filters: Optional typed filter over the thought's metadata.
            thought_visibility: Rank only thoughts with this visibility.
            collapse_key: Metadata paths in engrava's ``$.a.b`` form that together
                name a thought's unit; the best-ranked rows of each unit are kept.
            collapse_max_per_unit: How many rows of one unit are kept; one when
                ``None``.  Ignored without ``collapse_key``.

        Returns:
            The ranked search result.

        """
        ...

    async def metrics(self) -> EngravaMetrics:
        """Return a point-in-time store-health metrics snapshot."""
        ...

    async def get_edges(
        self,
        thought_id: str,
        *,
        direction: str = "BOTH",
        limit: int | None = None,
    ) -> list[EdgeRecord]:
        """Retrieve the edges connected to a thought.

        Args:
            thought_id: Identifier of the thought whose edges to fetch.
            direction: ``"IN"``, ``"OUT"``, or ``"BOTH"``.
            limit: Optional cap on the number of edges returned, the
                highest-weight ones first.  ``None`` returns every edge.

        Returns:
            The matching edge records.

        """
        ...

    async def list_edges(
        self,
        *,
        edge_type: EdgeType | None = None,
        source: KnowledgeSource | None = None,
        filters: MetadataFilter | None = None,
        endpoint_filters: MetadataFilter | None = None,
        limit: int = 5000,
        offset: int = 0,
    ) -> list[EdgeRecord]:
        """List edges matching optional filters.

        Args:
            edge_type: If given, restrict to this edge type.
            source: If given, restrict to this knowledge source.
            filters: Optional typed metadata filter over the edge's own metadata.
            endpoint_filters: Optional typed filter over the edge's endpoints: an
                edge is kept only when both endpoints exist and match.
            limit: Maximum number of edges to return.
            offset: Number of edges to skip.

        Returns:
            The matching edge records.

        """
        ...

    async def get_actions(self, thought_id: str) -> list[ActionRecord]:
        """Retrieve the actions recorded on a thought.

        It buffers no access, so the type contract alone guards it: no read
        through this method stages a write.

        Args:
            thought_id: Identifier of the thought whose actions to fetch.

        Returns:
            The thought's action records, in no defined order; an unknown
            thought has none.

        """
        ...

    async def count_thoughts(
        self,
        *,
        lifecycle_status: str | None = None,
        thought_type: str | None = None,
        priority: str | None = None,
        include_expired: bool = False,
    ) -> int:
        """Count thoughts matching the given filters.

        Args:
            lifecycle_status: Filter by lifecycle status.
            thought_type: Filter by thought type.
            priority: Filter by priority level.
            include_expired: If ``True``, include expired thoughts.

        Returns:
            The number of matching thoughts.

        """
        ...

    async def execute_mindql(
        self,
        query: MindQLQuery,
        *,
        extensions: dict[str, MindQLExtension] | None = None,
    ) -> MindQLResult:
        """Execute an already-parsed MindQL query.

        Args:
            query: A parsed MindQL query.
            extensions: Optional registered MindQL extension commands.

        Returns:
            The query result.

        """
        ...
