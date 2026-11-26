"""Thought read and write tool implementations: fetch, list, store, update, invalidate, delete."""

from __future__ import annotations

import dataclasses
import re
import uuid
from typing import TYPE_CHECKING, Any

from engrava import (
    LifecycleStatus,
    Priority,
    ThoughtNotFoundError,
    ThoughtRecord,
    ThoughtType,
    ThoughtVisibility,
)
from mcp.server.mcpserver.exceptions import ToolError

from engrava_mcp.constants import (
    DEFAULT_LIST_LIMIT,
    DEFAULT_RECENT_LIMIT,
    INITIAL_CYCLE,
    MAX_EXPIRES_AFTER_SECONDS,
    MAX_PAGE_LIMIT,
    MIN_EXPIRES_AFTER_SECONDS,
    SCOPE_METADATA_KEY,
    SCOPE_NAME_PATTERN,
    SQLITE_MAX_BOUND_INT,
    SQLITE_MIN_BOUND_INT,
)
from engrava_mcp.errors import (
    _CLEAR_AND_VALUE_MESSAGE,
    _check_bound,
    _clear_and_value_message,
    _damaged_record_message,
    _decode_metadata_column,
    _delete_thought_guard,
    _read_stored_row,
    _residual_write_guard,
)
from engrava_mcp.tools.filters import (
    provenance_filter_of,
    thought_filter,
    validated_thought_metadata,
)
from engrava_mcp.tools.timestamps import parse_valid_until

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from engrava import RevisionToken, SqliteEngravaCore

    from engrava_mcp.constants import ClearableThoughtField, JsonScalar, ProvenanceFilter
    from engrava_mcp.read_only import ReadOnlyMcpStore


#: The scope grammar as a compiled pattern, for judging a scope read from a stored row.
_SCOPE_NAME = re.compile(SCOPE_NAME_PATTERN)


#: The visibility a thought gets when ``store_thought`` is not given one: engrava's own
#: default, which a test pins equal to the record's.
_DEFAULT_VISIBILITY = ThoughtVisibility.SELECTIVE


async def get_thought_impl(store: ReadOnlyMcpStore, thought_id: str) -> dict[str, Any]:
    """Fetch a single thought by identifier.

    Args:
        store: The store to query.
        thought_id: Identifier of the thought to retrieve.

    Returns:
        A dict with a ``found`` flag and a ``thought`` entry.  ``thought``
        is the JSON-serialisable thought when it exists, otherwise
        ``None``.

    """
    thought = await store.get_thought(thought_id)
    if thought is None:
        return {"found": False, "thought": None}
    return {"found": True, "thought": thought.model_dump(mode="json")}


async def memory_stats_impl(store: ReadOnlyMcpStore) -> dict[str, Any]:
    """Return aggregate counts and store-health metrics.

    Args:
        store: The store to inspect.

    Returns:
        A dict with the live ``thought_count`` plus a ``metrics`` block
        carrying thought/edge counts, a storage-byte total, a ``measured``
        flag, and ``embeddings``: the store's embedding coverage
        (``eligible``, ``embedded``, ``missing``, ``model_name``,
        ``dimension``), or ``None`` when the store has no embedding provider
        and holds no embeddings, or the snapshot is unmeasured. When
        ``measured`` is ``False`` the store's metrics collection is disabled
        and the counts are zero-filled placeholders, not a real measurement.

    """
    thought_count = await store.count_thoughts()
    metrics = await store.metrics()
    coverage = metrics.embeddings
    return {
        "thought_count": thought_count,
        "metrics": {
            "thoughts": {
                "total": metrics.thoughts.total,
                "by_type": metrics.thoughts.by_type,
                "by_status": metrics.thoughts.by_status,
            },
            "edges": {
                "total": metrics.edges.total,
                "by_type": metrics.edges.by_type,
            },
            "storage_total_bytes": metrics.storage.total_bytes,
            "measured": metrics.measured,
            "embeddings": None
            if coverage is None
            else {
                "eligible": coverage.eligible,
                "embedded": coverage.embedded,
                "missing": coverage.missing,
                "model_name": coverage.model_name,
                "dimension": coverage.dimension,
            },
        },
    }


async def recent_thoughts_impl(
    store: ReadOnlyMcpStore,
    *,
    limit: int = DEFAULT_RECENT_LIMIT,
    scopes: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Return the most recently written or changed thoughts.

    Wraps the public :meth:`~engrava.SqliteEngravaCore.list_thoughts` with
    ``order_by="updated_at"``: by the stored ``updated_at``, most recent
    first, then by descending ``thought_id``; a row with no ``updated_at``
    sorts last.  The order follows the stored value.  This server's write tools
    expose no timestamp, so for writes through this server it is engrava's
    stamp of the last write or change; another engrava client may store any
    value.  A thought stored again with ``deduplicate`` is returned unchanged
    and keeps its place (:data:`_RECENT_ORDERING_NOTE`).  Expired thoughts
    stay hidden.

    With ``scopes`` the thoughts are those of the named scopes, selected inside
    the store's query before the limit applies, so a page is full whenever enough
    thoughts in those scopes exist.

    Args:
        store: The store to query.
        limit: Maximum number of thoughts to return, most recently written
            or changed first.
        scopes: The scopes to read, ``None`` for the default scope; ``None`` as the
            whole argument reads every scope.

    Returns:
        A dict with a ``thoughts`` list of JSON-serialisable thoughts
        (most recently written or changed first) and the ``limit`` that was
        applied.

    Raises:
        OutOfRangeBoundError: If ``limit`` is outside its accepted range.

    """
    _check_bound("limit", limit, minimum=1, maximum=MAX_PAGE_LIMIT)
    thoughts = await store.list_thoughts(
        limit=limit, order_by="updated_at", filters=thought_filter(scopes, None, None)
    )
    return {
        "thoughts": [thought.model_dump(mode="json") for thought in thoughts],
        "limit": limit,
    }


async def list_memory_impl(
    store: ReadOnlyMcpStore,
    *,
    thought_type: ThoughtType | None = None,
    lifecycle_status: LifecycleStatus | None = None,
    priority: Priority | None = None,
    min_cycle: int | None = None,
    max_cycle: int | None = None,
    include_expired: bool = False,
    limit: int = DEFAULT_LIST_LIMIT,
    offset: int = 0,
    scopes: Sequence[str | None] | None = None,
    metadata_equals: Mapping[str, JsonScalar] | None = None,
    metadata_in: Mapping[str, Sequence[JsonScalar]] | None = None,
    visibility: ThoughtVisibility | None = None,
    provenance_filter: ProvenanceFilter | None = None,
) -> dict[str, Any]:
    """List thoughts with filters and pagination.

    A direct pass-through to the public
    :meth:`~engrava.SqliteEngravaCore.list_thoughts`, which orders by
    descending ``updated_cycle`` (highest cognitive cycle first), then by
    descending ``thought_id``, and applies every filter server-side.  Thoughts
    written through this server all carry cycle 0, so they come back in
    descending ``thought_id`` order, which says nothing about when they were
    written; consecutive pages return each matching thought once while no
    thought is written, changed, deleted or expires between calls, and a
    thought that expires between two pages shifts the later ones
    (:data:`_CYCLE_ORDERING_NOTE`).
    Every filter, the scope included, is applied in the store's query before the
    order, the limit and the offset, so a page is full whenever enough matching
    thoughts remain, and consecutive pages select each matching stored row once
    while the matching rows and their order do not change between them.
    Unlike :func:`search_memory_impl` this is a plain
    browse: there is no relevance ranking and therefore no score.  It is
    the right tool when a caller wants an exhaustive, paginated slice of
    memory narrowed by structured fields rather than the best matches for
    a query.

    Args:
        store: The store to query.
        thought_type: When set, keep only thoughts of this type.
        lifecycle_status: When set, keep only thoughts in this state.
        priority: When set, keep only thoughts at this priority level.
        min_cycle: Inclusive lower bound on ``updated_cycle``.
        max_cycle: Inclusive upper bound on ``updated_cycle``.
        include_expired: When ``True``, expired thoughts are included.
            Defaults to ``False`` so expired thoughts stay hidden.
        limit: Maximum number of thoughts to return (page size).
        offset: Number of leading thoughts to skip (page start).
        scopes: When set, keep only thoughts in these scopes, ``None`` naming the
            default scope.
        metadata_equals: Field path to the value its metadata must equal.
        metadata_in: Field path to the values its metadata may equal.
        visibility: When set, keep only thoughts with this visibility.
        provenance_filter: When set, keep only thoughts whose recorded provenance
            holds these identities.  Provenance is an unverified hint the writer
            recorded; no tool of this server writes it.

    Returns:
        A dict with a ``thoughts`` list holding one JSON-serialisable thought
        for each stored row the page selected, in that order (highest stored
        cognitive cycle first), the ``count`` of thoughts on this page, and the
        ``limit`` / ``offset`` that were applied so the caller can drive
        pagination.

    Raises:
        OutOfRangeBoundError: If ``limit``, ``offset``, ``min_cycle``, or
            ``max_cycle`` is outside its accepted range.
        ToolError: Naming the argument and the path, if a metadata path or value
            is refused.

    """
    _check_bound("limit", limit, minimum=1, maximum=MAX_PAGE_LIMIT)
    _check_bound("offset", offset, minimum=0, maximum=SQLITE_MAX_BOUND_INT)
    if min_cycle is not None:
        _check_bound(
            "min_cycle", min_cycle, minimum=SQLITE_MIN_BOUND_INT, maximum=SQLITE_MAX_BOUND_INT
        )
    if max_cycle is not None:
        _check_bound(
            "max_cycle", max_cycle, minimum=SQLITE_MIN_BOUND_INT, maximum=SQLITE_MAX_BOUND_INT
        )
    thoughts = await store.list_thoughts(
        thought_type=thought_type.value if thought_type is not None else None,
        lifecycle_status=lifecycle_status.value if lifecycle_status is not None else None,
        priority=priority.value if priority is not None else None,
        min_cycle=min_cycle,
        max_cycle=max_cycle,
        include_expired=include_expired,
        visibility=visibility.value if visibility is not None else None,
        provenance_filter=(
            provenance_filter_of(provenance_filter) if provenance_filter is not None else None
        ),
        filters=thought_filter(scopes, metadata_equals, metadata_in),
        limit=limit,
        offset=offset,
    )
    serialised = [thought.model_dump(mode="json") for thought in thoughts]
    return {
        "thoughts": serialised,
        "count": len(serialised),
        "limit": limit,
        "offset": offset,
    }


async def store_thought_impl(
    store: SqliteEngravaCore,
    essence: str,
    content: str,
    *,
    thought_type: ThoughtType = ThoughtType.NOTE,
    priority: Priority = Priority.P3,
    source: str = "agent",
    confidence: float | None = None,
    thought_id: str | None = None,
    deduplicate: bool = False,
    expires_after_seconds: int | None = None,
    metadata: Mapping[str, object] | None = None,
    visibility: ThoughtVisibility | None = None,
    scope: str | None = None,
) -> dict[str, Any]:
    """Create a new thought node in the store.

    A :class:`~engrava.ThoughtRecord` is constructed from the supplied
    fields and persisted.  The remaining record fields take their model
    defaults.  New thoughts start in the ``CREATED`` lifecycle state at
    the origin cycle.

    Args:
        store: The store to write to.
        essence: Compact canonical text used in prompts (1-200 chars).
        content: Full stored content (non-empty).
        thought_type: Classification of the thought content.
        priority: Urgency level (``P1`` highest).
        source: Origin label for the thought (e.g. ``"agent"``, ``"human"``).
        confidence: Optional reliability estimate in ``[0.0, 1.0]``.
        thought_id: Optional caller-supplied identifier.  When omitted a
            fresh UUID4 is generated.
        deduplicate: When ``True``, an existing thought whose content hash
            matches has its confirmation count incremented and is returned
            instead of inserting a duplicate.
        expires_after_seconds: Optional relative expiry in seconds.  When
            omitted or ``None`` the store's configured default expiry applies,
            or no expiry when the store has none.  Otherwise a value from
            :data:`~engrava_mcp.constants.MIN_EXPIRES_AFTER_SECONDS` to
            :data:`~engrava_mcp.constants.MAX_EXPIRES_AFTER_SECONDS`.  It
            applies only to a row this call inserts: a deduplication hit
            returns the existing thought with its own expiry unchanged.
        metadata: Optional mapping stored as the thought's metadata: field names
            to JSON scalars or objects of the same shape, not lists.  It cannot
            hold the key ``scope``.  A deduplication hit leaves the existing
            thought's metadata as it was.
        visibility: Optional visibility, engrava's default when omitted.  A
            deduplication hit leaves the existing thought's visibility as it was.
        scope: Optional memory scope, the default scope when omitted.  Stored as
            ``metadata["scope"]``; with ``deduplicate`` only a thought of the same
            scope can be matched.  A label for organising memory, not access
            control.

    Returns:
        A dict with a ``thought`` entry carrying the persisted thought's
        ``thought_id``, ``essence``, ``thought_type``, ``priority``,
        ``lifecycle_status``, ``expires_at`` (the stored expiry as an
        ISO-8601 string, ``None`` when the thought has none), ``scope`` (the
        stored scope, ``None`` for the default scope) and ``visibility``.  When
        deduplication collapses onto an existing record, that record's
        values are returned.

    Raises:
        OutOfRangeBoundError: If ``expires_after_seconds`` is outside its
            accepted range; raised before the store is called.
        ToolError: Naming the dotted path of the key or value, if ``metadata`` holds
            a list, a key that is not a field name, or the key ``scope``; raised
            before the store is called.
        ValidationError: If a supplied field fails domain validation while
            :class:`~engrava.ThoughtRecord` is constructed -- before the
            guarded store call, so this propagates unchanged, never reshaped
            by :func:`_residual_write_guard`.
        ToolError: If ``store.create_thought`` raises an exception
            :func:`_tool_errors`'s own chain curates -- a caller-supplied
            ``thought_id`` colliding with an existing thought, an
            embedding-model mismatch, a required embedding's provider
            failing, or a rejected derived record, among others -- reached
            through :func:`_residual_write_guard`'s classification, carrying
            that branch's own curated message. Also raised directly by
            :func:`_residual_write_guard`, without reaching that chain, when
            ``store.create_thought`` raises a busy ``sqlite3.OperationalError``
            or a typed ``WriteContentionError`` -- see
            :func:`_store_thought_busy_message`.
        _ResidualWriteError: If ``store.create_thought`` fails and
            classifying that failure through the :func:`_tool_errors` chain
            does not yield a curated message -- the chain re-raised it, or
            raised something else while classifying it. Whether the thought
            was stored could not be confirmed (see
            :func:`_residual_write_guard`).

    """
    if expires_after_seconds is not None:
        _check_bound(
            "expires_after_seconds",
            expires_after_seconds,
            minimum=MIN_EXPIRES_AFTER_SECONDS,
            maximum=MAX_EXPIRES_AFTER_SECONDS,
        )
    stored_metadata = validated_thought_metadata(metadata) if metadata is not None else {}
    if scope is not None:
        stored_metadata[SCOPE_METADATA_KEY] = scope
    record = ThoughtRecord(
        thought_id=thought_id if thought_id is not None else str(uuid.uuid4()),
        thought_type=thought_type,
        essence=essence,
        content=content,
        priority=priority,
        lifecycle_status=LifecycleStatus.CREATED,
        created_cycle=INITIAL_CYCLE,
        updated_cycle=INITIAL_CYCLE,
        source=source,
        confidence=confidence,
        metadata=stored_metadata,
        visibility=visibility if visibility is not None else _DEFAULT_VISIBILITY,
    )
    async with _residual_write_guard(
        store=store, tool="store_thought", thought_id=record.thought_id, deduplicate=deduplicate
    ):
        created = await store.create_thought(
            record, deduplicate=deduplicate, expires_after_seconds=expires_after_seconds
        )
    return {
        "thought": {
            "thought_id": created.thought_id,
            "essence": created.essence,
            "thought_type": created.thought_type.value,
            "priority": created.priority.value,
            "lifecycle_status": created.lifecycle_status.value,
            "expires_at": created.model_dump(mode="json")["expires_at"],
            "scope": created.metadata.get(SCOPE_METADATA_KEY),
            "visibility": created.visibility.value,
        }
    }


@dataclasses.dataclass(frozen=True)
class _StoredScope:
    """What an update needs from a thought's stored metadata to keep its scope."""

    revision: RevisionToken
    """The revision token the write is guarded with."""

    carried: dict[str, object]
    """The part of the stored metadata the write keeps: the ``scope`` key, when present."""

    valid: bool
    """Whether the stored scope is the default scope or a name within the grammar."""


async def _read_stored_scope(store: SqliteEngravaCore, thought_id: str) -> _StoredScope:
    """Read the revision token and the stored scope an update of the metadata keeps.

    The token comes from ``get_thought_versioned``, with access tracking suppressed.
    The scope comes from the stored row, through a ``FIND`` that runs no hook: the
    versioned record is what a configured ``on_retrieve`` hook produced, and a hook
    that changes or removes the scope would otherwise rewrite the stored one.  The
    write is then guarded by the token: when another caller's write in between
    advanced the thought's revision, engrava refuses it and writes nothing.

    Args:
        store: The store to read from.
        thought_id: The id of the thought to update.

    Returns:
        The token, the scope key to carry and whether the stored scope is valid.

    Raises:
        ThoughtNotFoundError: If no thought has the id.
        ToolError: With the damaged-record message, when the stored ``metadata_json``
            is not a JSON object.

    """
    async with store.suppress_access_tracking():
        versioned = await store.get_thought_versioned(thought_id)
    if versioned is None:
        raise ThoughtNotFoundError(thought_id)
    row = await _read_stored_row(store, thought_id)
    if row is None:
        raise ThoughtNotFoundError(thought_id)
    stored = _decode_metadata_column(row["metadata_json"])
    if stored is None:
        raise ToolError(_damaged_record_message("thought"))
    carried = {key: stored[key] for key in (SCOPE_METADATA_KEY,) if key in stored}
    scope = carried.get(SCOPE_METADATA_KEY)
    valid = scope is None or (isinstance(scope, str) and _SCOPE_NAME.fullmatch(scope) is not None)
    return _StoredScope(revision=versioned.token, carried=carried, valid=valid)


async def update_thought_impl(
    store: SqliteEngravaCore,
    thought_id: str,
    *,
    essence: str | None = None,
    content: str | None = None,
    priority: Priority | None = None,
    lifecycle_status: LifecycleStatus | None = None,
    confidence: float | None = None,
    metadata: Mapping[str, object] | None = None,
    visibility: ThoughtVisibility | None = None,
    clear: Collection[ClearableThoughtField] | None = None,
) -> dict[str, Any]:
    """Update selected fields of an existing thought.

    Only the fields the caller supplies are changed; every omitted
    argument, and every argument given as ``None``, leaves its stored value
    untouched.  A nullable field is removed by naming it in ``clear``.  Field
    changes are applied with the store's optimistic-concurrency guard.

    ``metadata`` replaces the stored mapping whole, as engrava does, except that
    the stored ``scope`` key is kept: this tool takes no scope argument, and a
    thought stays in the scope it has.  Keeping it is a read-modify-write, so the
    write carries the revision token read first (see :func:`_read_stored_scope`).

    Args:
        store: The store to write to.
        thought_id: Identifier of the thought to update.
        essence: New compact canonical text, if changing.
        content: New full content, if changing.
        priority: New urgency level, if changing.
        lifecycle_status: New lifecycle state, if changing. Supplied as the
            string name of a :class:`~engrava.LifecycleStatus` member; the
            store validates that the transition is allowed.
        confidence: New reliability estimate in ``[0.0, 1.0]``, if changing.
        metadata: New metadata, replacing the stored mapping apart from its scope.
            It cannot hold the key ``scope``.
        visibility: New visibility, if changing.
        clear: Names of the fields to remove.  ``"confidence"`` is removed, and
            ``"metadata"`` empties the mapping apart from its scope.  An empty
            collection and a repeated name clear nothing more than the set of names
            it holds.

    Returns:
        A dict with a ``thought`` entry carrying the updated thought's
        ``thought_id``, ``essence``, ``priority``, ``lifecycle_status``,
        ``confidence`` -- the value the store holds after the write, so a
        removal is visible as ``None`` -- and the stored ``scope`` and
        ``visibility``.

    Raises:
        ToolError: When a field is given a value and also named in ``clear``,
            carrying :func:`_clear_and_value_message`; the store is not called.
            Also, naming the dotted path, when ``metadata`` holds a list, a key that
            is not a field name or the key ``scope``; the store is not called.
        ToolError: When ``store.update_thought`` raises an ``Exception``:
            engrava's own commit is followed by steps that can themselves
            write and fail (re-embedding, re-binding a reflection, a cleanup
            pass), and even the exception types engrava raises only before
            writing can arrive the same way through a configured embedding
            provider's own exception, so no type is exempt from the one
            read-back this raises from, with two exceptions: a
            ``CorruptRecordError`` from the update is answered with the
            damaged-record message and no read, and cancellation is not
            converted (a ``CancelledError`` propagates, with no read). See
            :func:`_residual_write_guard` and
            :func:`_update_thought_post_write_message` for the messages: a
            damaged stored record (no read; also when the read meets one);
            the read failed; no thought has the id; the thought holds every
            field this call asked for; it does not, with a one-sentence
            report on what engrava raised appended when that type has one.
            A refused embedding width adds its own sentence to the read
            failed, values-in-place and does-not-show messages.

    """
    clearing_metadata = "metadata" in (clear or ())
    if "confidence" in (clear or ()) and confidence is not None:
        raise ToolError(_CLEAR_AND_VALUE_MESSAGE)
    if clearing_metadata and metadata is not None:
        raise ToolError(_clear_and_value_message("metadata"))
    checked = validated_thought_metadata(metadata) if metadata is not None else None
    changes: dict[str, Any] = {
        name: value
        for name, value in (
            ("essence", essence),
            ("content", content),
            ("priority", priority),
            ("lifecycle_status", lifecycle_status),
            ("confidence", confidence),
            ("visibility", visibility),
        )
        if value is not None
    }
    if confidence is None and "confidence" in (clear or ()):
        changes["confidence"] = None

    guarded: dict[str, Any] = {}
    legacy_scope = False
    if checked is not None or clearing_metadata:
        stored = await _read_stored_scope(store, thought_id)
        changes["metadata"] = {**(checked or {}), **stored.carried}
        guarded["expected_revision"] = stored.revision
        legacy_scope = not stored.valid

    async with _residual_write_guard(
        store=store,
        tool="update_thought",
        thought_id=thought_id,
        expected=changes,
        legacy_scope=legacy_scope,
    ):
        updated = await store.update_thought(thought_id, **changes, **guarded)
    return {
        "thought": {
            "thought_id": updated.thought_id,
            "essence": updated.essence,
            "priority": updated.priority.value,
            "lifecycle_status": updated.lifecycle_status.value,
            "confidence": updated.confidence,
            "scope": updated.metadata.get(SCOPE_METADATA_KEY),
            "visibility": updated.visibility.value,
        }
    }


async def invalidate_thought_impl(
    store: SqliteEngravaCore, thought_id: str, valid_until: str
) -> dict[str, Any]:
    """Close a thought's validity window at ``valid_until``.

    Not a delete: the thought stays stored and readable, and no other record's
    validity is changed.  A store configured to run its expiry cleanup on writes
    may run it during this call, which can remove other expired thoughts and
    their edges.  An earlier ``valid_until`` is overwritten.  The timestamp is checked
    before the store is called (:func:`~engrava_mcp.tools.timestamps.parse_valid_until`),
    and engrava receives the caller's own string, so the stored value is engrava's
    canonical form.

    engrava writes this through ``update_thought``, which commits and then runs
    steps that can write and fail, so a failure of the store call is answered
    from one read of the thought, as for ``update_thought``
    (:func:`_update_thought_post_write_message`); a ``CorruptRecordError`` from
    the call itself is answered with the damaged-record message and no read.
    The read compares the stored ``valid_until`` with the requested instant as
    instants, not as strings.

    Args:
        store: The store to write to.
        thought_id: Identifier of the thought to invalidate.
        valid_until: ISO-8601 timestamp at which the thought stops being valid.  A
            value without an offset is read as UTC.

    Returns:
        A dict with a ``thought`` entry carrying the returned record's
        ``thought_id``, ``valid_from`` and ``valid_until``, both in engrava's
        canonical UTC form (``valid_from`` is ``None`` for a thought written
        through this server).

    Raises:
        ToolError: With the timestamp check's message when ``valid_until`` is
            malformed or has no UTC form; the store is not called.  Also, when
            ``store.invalidate_thought`` raises an ``Exception``, with the one
            read-back's message (a ``CorruptRecordError`` from the call gets the
            damaged-record message and no read).  Cancellation is not converted.

    """
    requested = parse_valid_until(valid_until)
    async with _residual_write_guard(
        store=store,
        tool="invalidate_thought",
        thought_id=thought_id,
        expected={"valid_until": requested},
    ):
        updated = await store.invalidate_thought(thought_id, valid_until)
    return {
        "thought": {
            "thought_id": updated.thought_id,
            "valid_from": updated.valid_from,
            "valid_until": updated.valid_until,
        }
    }


async def delete_thought_impl(store: SqliteEngravaCore, thought_id: str) -> dict[str, Any]:
    """Delete a thought by identifier.

    This cascades: engrava deletes the thought's edges, embeddings, and
    action records in the same operation.  Deleting an identifier that is
    not present is a no-op rather than an error: the call simply reports
    that no thought was removed.

    Args:
        store: The store to write to.
        thought_id: Identifier of the thought to delete.

    Returns:
        A dict with a ``deleted`` flag: ``True`` when a thought was
        removed, ``False`` when none was. That is the case when no thought
        has the given identifier, and also when an installed trigger skipped
        the delete (``RAISE(IGNORE)``), so ``False`` does not prove the
        thought is absent.

    Raises:
        ToolError: If ``store.delete_thought`` raises a busy
            ``sqlite3.OperationalError``, a non-busy ``sqlite3.IntegrityError``
            (a database constraint or an installed trigger vetoing the
            delete), or any other exception this server does not otherwise
            recognise. Raised by :func:`_delete_thought_guard`, wrapped
            around this one call only -- never around this function's own
            argument handling.

    """
    # delete_thought, when it opens its own transaction, takes the write lock
    # (BEGIN IMMEDIATE) before its reads and writes. A failure in its write
    # unit (the delete, the vector purge, the journal append) or in its commit
    # is rolled back, or the connection quarantined, and nothing is written
    # after the commit. And a plain ROLLBACK cannot report SQLITE_BUSY. So
    # every failure this guard recognises -- busy, a vetoing constraint or
    # trigger, or anything else -- means nothing was deleted (or leaves that
    # unconfirmed, for the last case); see _delete_thought_guard.
    async with _delete_thought_guard(store, thought_id):
        deleted = await store.delete_thought(thought_id)
    return {"deleted": deleted}
