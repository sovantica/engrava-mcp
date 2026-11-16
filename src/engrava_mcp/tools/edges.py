"""Edge read and write tool implementations: fetch, list, link, invalidate, and delete."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from engrava import (
    EdgeRecord,
    EdgeType,
    FieldOp,
    FieldPredicate,
    InvalidFilterError,
    InvalidFilterPathError,
    MetadataFilter,
)
from mcp.server.mcpserver.exceptions import ToolError

from engrava_mcp.constants import (
    DEFAULT_EDGE_LIST_LIMIT,
    DEFAULT_EDGE_WEIGHT,
    INITIAL_CYCLE,
    MAX_PAGE_LIMIT,
    METADATA_FIELD_NAME_PATTERN,
    SQLITE_MAX_BOUND_INT,
)
from engrava_mcp.errors import (
    _DELETE_BUSY_MESSAGE,
    _LINK_THOUGHTS_BUSY_MESSAGE,
    _SUPERSEDES_LINK_MESSAGE,
    _busy_guard,
    _check_bound,
    _invalidate_edge_guard,
)
from engrava_mcp.tools.filters import scope_predicate, value_refusal
from engrava_mcp.tools.timestamps import parse_valid_until

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import KnowledgeSource, SqliteEngravaCore

    from engrava_mcp.constants import EdgeDirection, JsonScalar
    from engrava_mcp.read_only import ReadOnlyMcpStore


async def get_edges_impl(
    store: ReadOnlyMcpStore,
    thought_id: str,
    *,
    direction: EdgeDirection = "BOTH",
    limit: int | None = None,
) -> dict[str, Any]:
    """Return the edges connected to a thought.

    A direct pass-through to the public
    :meth:`~engrava.SqliteEngravaCore.get_edges`.  This is the read
    counterpart to :func:`link_thoughts_impl` / :func:`delete_edge_impl`:
    the write surface can create and remove edges but, without this, a
    client could never read them back.

    Args:
        store: The store to query.
        thought_id: Identifier of the thought whose edges to fetch.
        direction: Which edges to return — ``OUT`` for edges leaving the
            thought, ``IN`` for edges arriving at it, or ``BOTH`` for
            either.  An unknown ``thought_id`` simply has no edges.
        limit: Optional cap on the number of edges returned.  When given,
            at most this many edges are returned, the highest-weight ones
            first — engrava's own ``ORDER BY weight DESC LIMIT`` does the
            capping, not a fetch-all sorted and sliced here.  When
            omitted, every matching edge is returned.

    Returns:
        A dict with an ``edges`` list of JSON-serialisable edge records
        (each including its ``metadata``) and their ``count``.

    Raises:
        OutOfRangeBoundError: If ``limit`` is given and outside its
            accepted range.

    """
    if limit is not None:
        _check_bound("limit", limit, minimum=1, maximum=MAX_PAGE_LIMIT)
    edges = await store.get_edges(thought_id, direction=direction, limit=limit)
    serialised = [edge.model_dump(mode="json") for edge in edges]
    return {"edges": serialised, "count": len(serialised)}


def _metadata_filter(
    metadata_equals: dict[str, JsonScalar] | None,
    metadata_in: dict[str, list[JsonScalar]] | None,
) -> MetadataFilter | None:
    """Translate JSON-friendly metadata filters into engrava's typed filter.

    Each ``metadata_equals`` entry becomes an equality predicate and each
    ``metadata_in`` entry a membership predicate; the predicates are
    AND-conjoined into a single :class:`~engrava.MetadataFilter`.  The
    typed predicate machinery and its JSONPath grammar are constructed
    entirely here and never exposed over the wire — a caller supplies only
    plain field names and JSON scalars.

    Every key is first validated against
    :data:`METADATA_FIELD_NAME_PATTERN`: only simple, top-level field names
    are accepted.  A dotted or bracketed key would otherwise build a nested
    engrava JSONPath and reach nested metadata the thin surface does not
    expose, so such a key is rejected here — before any path is constructed —
    with the same :class:`~engrava.domain.exceptions.InvalidFilterPathError`
    that a malformed value uses, keeping the grammar entirely off the wire.

    Args:
        metadata_equals: Field-name to required-value mapping; each pair
            must match exactly.
        metadata_in: Field-name to allowed-values mapping; each field must
            equal one of the listed values.

    Returns:
        A ``MetadataFilter`` combining every supplied predicate, or
        ``None`` when neither argument carries any entry (match-all).

    Raises:
        InvalidFilterPathError: If a key is not a simple field name.
        ToolError: Naming the argument and the path, if a value is not an accepted scalar.

    """
    predicates: list[FieldPredicate] = []
    for argument, op, entries in (
        ("metadata_equals", FieldOp.EQ, metadata_equals or {}),
        ("metadata_in", FieldOp.IN, {k: tuple(v) for k, v in (metadata_in or {}).items()}),
    ):
        for key, value in entries.items():
            path = _metadata_path(key)
            try:
                predicates.append(FieldPredicate(path, op, value))
            except InvalidFilterError as exc:
                raise value_refusal(argument, key) from exc
    if not predicates:
        return None
    return MetadataFilter(predicates)


def _metadata_path(key: str) -> str:
    """Build the JSONPath for a validated simple metadata field name.

    Args:
        key: A metadata field name supplied over the wire.

    Returns:
        The ``$.<key>`` JSONPath for a key that is a simple field name.

    Raises:
        InvalidFilterPathError: If ``key`` is not a simple field name
            (matching :data:`METADATA_FIELD_NAME_PATTERN`); a dotted or
            bracketed key that would reach nested metadata is rejected here.

    """
    if not METADATA_FIELD_NAME_PATTERN.fullmatch(key):
        raise InvalidFilterPathError(key)
    return f"$.{key}"


async def list_edges_impl(
    store: ReadOnlyMcpStore,
    *,
    edge_type: EdgeType | None = None,
    source: KnowledgeSource | None = None,
    metadata_equals: dict[str, JsonScalar] | None = None,
    metadata_in: dict[str, list[JsonScalar]] | None = None,
    limit: int = DEFAULT_EDGE_LIST_LIMIT,
    offset: int = 0,
    scopes: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """List edges with optional filters.

    A pass-through to the public
    :meth:`~engrava.SqliteEngravaCore.list_edges` that translates the
    JSON-friendly ``metadata_equals`` / ``metadata_in`` arguments into
    engrava's typed :class:`~engrava.MetadataFilter` internally (see
    :func:`_metadata_filter`), so the typed predicate machinery and its
    JSONPath grammar never appear on the wire.  ``edge_type`` and
    ``source`` are applied server-side by engrava.  The underlying query
    orders by descending ``created_cycle`` and breaks ties by descending
    ``edge_id`` (:data:`_EDGE_ORDERING_NOTE`): every edge created through
    :func:`link_thoughts_impl` stamps ``created_cycle = 0``, so this server's
    own edges come back in descending ``edge_id`` order.

    The scope and the edge metadata are applied in the store's query before the
    limit and the offset, so a page is full whenever enough matching edges remain
    and the pages partition the matches while the matching set does not change.

    Args:
        store: The store to query.
        edge_type: When set, keep only edges of this relationship type.
        source: When set, keep only edges from this knowledge source.
        metadata_equals: Field-name to required-value mapping applied to
            each edge's metadata (exact match on every pair).
        metadata_in: Field-name to allowed-values mapping applied to each
            edge's metadata (the field must equal one of the values).
        limit: Maximum number of edges to return.
        offset: Number of leading edges to skip (page start).
        scopes: When set, keep only edges whose two endpoints both exist and are in
            these scopes, ``None`` naming the default scope.  The scope is the
            endpoints' own metadata, not the edge's, so it is a separate filter
            from ``metadata_equals`` and ``metadata_in``, and the two combine with
            ``AND``.

    Returns:
        A dict with an ``edges`` list of JSON-serialisable edge records
        (each including its ``metadata``, ordered by descending
        ``created_cycle`` and then descending ``edge_id``), their ``count``, and
        the ``limit`` and ``offset`` that were applied.

    Raises:
        OutOfRangeBoundError: If ``limit`` or ``offset`` is outside its accepted
            range.
        InvalidFilterPathError: If a metadata key is not a simple field name.
        ToolError: Naming the argument and the path, if a metadata value is refused.

    """
    _check_bound("limit", limit, minimum=1, maximum=MAX_PAGE_LIMIT)
    _check_bound("offset", offset, minimum=0, maximum=SQLITE_MAX_BOUND_INT)
    filters = _metadata_filter(metadata_equals, metadata_in)
    edges = await store.list_edges(
        edge_type=edge_type,
        source=source,
        filters=filters,
        endpoint_filters=(
            MetadataFilter([scope_predicate(scopes)]) if scopes is not None else None
        ),
        limit=limit,
        offset=offset,
    )
    serialised = [edge.model_dump(mode="json") for edge in edges]
    return {"edges": serialised, "count": len(serialised), "limit": limit, "offset": offset}


async def link_thoughts_impl(
    store: SqliteEngravaCore,
    from_thought_id: str,
    to_thought_id: str,
    edge_type: EdgeType,
    *,
    weight: float = DEFAULT_EDGE_WEIGHT,
    edge_id: str | None = None,
    metadata: dict[str, JsonScalar] | None = None,
) -> dict[str, Any]:
    """Create a typed edge between two existing thoughts.

    An :class:`~engrava.EdgeRecord` is constructed from the supplied
    endpoints and persisted.  Both endpoints must already exist.

    Args:
        store: The store to write to.
        from_thought_id: Identifier of the source thought.
        to_thought_id: Identifier of the target thought.
        edge_type: Classification of the relationship.
        weight: Relation strength in ``[0.0, 1.0]``.
        edge_id: Optional caller-supplied identifier.  When omitted a
            fresh UUID4 is generated.
        metadata: Optional JSON object of extra fields to store on the edge,
            keyed by simple field names with JSON-scalar values.  This is the
            same metadata that ``list_edges`` filters on; when omitted the
            edge is stored with empty metadata.

    Returns:
        A dict with an ``edge`` entry carrying the persisted edge's
        ``edge_id``, ``from_thought_id``, ``to_thought_id``, ``edge_type``,
        ``weight`` and ``metadata``.

    Raises:
        ReferentialIntegrityError: If either endpoint does not exist.
        DuplicateEdgeError: If an edge with the same source, target and type
            already exists.  Edges are unique per ``(from, to, type)``, so
            this write is not idempotent — repeating an identical link is
            rejected rather than ignored.
        IntegrityError: If a caller-supplied ``edge_id`` collides with an
            existing edge's primary key.
        ValueError: If ``metadata`` serializes above the store's size limit.
        ToolError: If ``edge_type`` is ``SUPERSEDES``, carrying
            :data:`_SUPERSEDES_LINK_MESSAGE`; nothing is written. Or if
            ``store.create_edge`` raises a busy
            ``sqlite3.OperationalError`` (:func:`_is_busy_error`), carrying
            :data:`_LINK_THOUGHTS_BUSY_MESSAGE`. Raised by :func:`_busy_guard`,
            wrapped around this one call only -- never around this function's
            own argument handling.

    """
    if edge_type is EdgeType.SUPERSEDES:
        raise ToolError(_SUPERSEDES_LINK_MESSAGE)
    record = EdgeRecord(
        edge_id=edge_id if edge_id is not None else str(uuid.uuid4()),
        from_thought_id=from_thought_id,
        to_thought_id=to_thought_id,
        edge_type=edge_type,
        weight=weight,
        created_cycle=INITIAL_CYCLE,
        metadata=dict(metadata) if metadata else {},
    )
    # create_edge is one write unit begun BEGIN IMMEDIATE, with its journal
    # append inside it, then one commit through the store's own recovery
    # path, and nothing written after it -- so a busy error here, whether
    # from acquiring the lock or from the commit itself (a reader blocking
    # the upgrade, in rollback-journal mode), always means nothing was
    # written. Anything else propagates unchanged to the caller's own
    # _tool_errors. See _busy_guard, shared
    # with delete_edge.
    async with _busy_guard(_LINK_THOUGHTS_BUSY_MESSAGE):
        created = await store.create_edge(record)
    return {
        "edge": {
            "edge_id": created.edge_id,
            "from_thought_id": created.from_thought_id,
            "to_thought_id": created.to_thought_id,
            "edge_type": created.edge_type.value,
            "weight": created.weight,
            "metadata": created.metadata,
        }
    }


async def invalidate_edge_impl(
    store: SqliteEngravaCore, edge_id: str, valid_until: str
) -> dict[str, Any]:
    """Close an edge's validity window at ``valid_until``.

    Not a delete: the edge stays stored and readable.  No other record's validity
    is changed.  An earlier ``valid_until`` is
    overwritten.  The timestamp is checked before the store is called
    (:func:`~engrava_mcp.tools.timestamps.parse_valid_until`), and engrava receives
    the caller's own string.

    engrava's ``invalidate_edge`` runs nothing that writes after its commit, so a
    refusal means no change was made and the failure is answered from the exception
    itself: ``EdgeNotFoundError`` is worded by :func:`_tool_errors`, and any other
    ``ValueError`` by :func:`_invalidate_edge_guard`, wrapped around that one call.

    Args:
        store: The store to write to.
        edge_id: Identifier of the edge to invalidate.
        valid_until: ISO-8601 timestamp at which the edge stops being valid.  A
            value without an offset is read as UTC.

    Returns:
        A dict with an ``edge`` entry carrying the returned record's ``edge_id``,
        ``valid_from`` and ``valid_until``, both in engrava's canonical UTC form
        (``valid_from`` is ``None`` for an edge written through this server).

    Raises:
        ToolError: With the timestamp check's message when ``valid_until`` is
            malformed or has no UTC form; the store is not called.  Also with
            :func:`_invalidate_edge_guard`'s message for a ``ValueError`` from the
            store call.
        EdgeNotFoundError: If no edge has the identifier; the caller's own
            ``_tool_errors`` words it.

    """
    parse_valid_until(valid_until)
    async with _invalidate_edge_guard(edge_id):
        updated = await store.invalidate_edge(edge_id, valid_until)
    return {
        "edge": {
            "edge_id": updated.edge_id,
            "valid_from": updated.valid_from,
            "valid_until": updated.valid_until,
        }
    }


async def delete_edge_impl(store: SqliteEngravaCore, edge_id: str) -> dict[str, Any]:
    """Delete an edge by identifier.

    Deleting an identifier that is not present is a no-op rather than an
    error: the call simply reports that no edge was removed.

    Args:
        store: The store to write to.
        edge_id: Identifier of the edge to delete.

    Returns:
        A dict with a ``deleted`` flag: ``True`` when an edge was removed,
        ``False`` when none was. That is the case when no edge has the given
        identifier, and also when an installed trigger skipped the delete
        (``RAISE(IGNORE)``), so ``False`` does not prove the edge is absent.

    Raises:
        ToolError: If ``store.delete_edge`` raises a busy
            ``sqlite3.OperationalError`` (:func:`_is_busy_error`), carrying
            :data:`_DELETE_BUSY_MESSAGE`. Raised by :func:`_busy_guard`,
            wrapped around this one call only -- never around this
            function's own argument handling.

    """
    # delete_edge, when it opens its own transaction, takes the write lock
    # (BEGIN IMMEDIATE) before its reads and writes. A failure in its write
    # unit (the delete, the journal append) or in its commit is rolled back,
    # or the connection quarantined, and nothing is written after the commit.
    # And a plain ROLLBACK cannot report SQLITE_BUSY. So a busy error here
    # means nothing was deleted; anything else propagates unchanged to the
    # caller's own _tool_errors.
    async with _busy_guard(_DELETE_BUSY_MESSAGE):
        deleted = await store.delete_edge(edge_id)
    return {"deleted": deleted}
