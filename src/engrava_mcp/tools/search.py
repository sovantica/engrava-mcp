"""Search tool implementations: hybrid ranked search and full-text keyword search."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from engrava import ConnectionQuarantinedError, LifecycleStatus

from engrava_mcp.constants import DEFAULT_TOP_K, MAX_TOP_K, SCOPE_METADATA_KEY
from engrava_mcp.errors import _check_bound
from engrava_mcp.refusals import collapse_depth_refusal, collapse_scope_refusal
from engrava_mcp.tools.filters import thought_filter

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence

    from engrava import Priority, ThoughtType, ThoughtVisibility

    from engrava_mcp.constants import JsonScalar
    from engrava_mcp.read_only import ReadOnlyMcpStore


@runtime_checkable
class _AccessSuppressingStore(Protocol):
    """A store that can keep the reads inside a block out of its access counts.

    The read-write store has this; the read-only view does not, because it already
    reads inside the wrapped store's suppression.
    """

    def suppress_access_tracking(self) -> contextlib.AbstractAsyncContextManager[None]:
        """Return a context manager that suppresses access buffering for its block."""
        ...


@contextlib.asynccontextmanager
async def _reads_without_access(store: ReadOnlyMcpStore) -> AsyncIterator[None]:
    """Keep the record reads in the block from staging an access.

    Suppresses access tracking where the store offers it (a read-write store); a
    store without it (the read-only view) already stages nothing, so the block
    runs as it is.

    Args:
        store: The store the block reads from.

    Yields:
        None, for the duration of the block.

    """
    if isinstance(store, _AccessSuppressingStore):
        async with store.suppress_access_tracking():
            yield
    else:
        yield


async def _essences_tolerating_failures(
    store: ReadOnlyMcpStore, thought_ids: Sequence[str]
) -> list[str | None]:
    """Read the essence of each ranked hit, giving ``None`` where it cannot be read.

    One batch read covers the window.  If it raises an ``Exception``, the window is
    read again one id at a time and each id whose own read raises gets ``None``.
    The re-reads run the hooks again, and they see whatever earlier hooks wrote:
    a hit that an earlier hook deleted gets ``None``.  A quarantined connection,
    and any exit that is not an ``Exception`` such as cancellation, propagates from
    both the batch and the single reads.

    Args:
        store: The store to read from.
        thought_ids: The ranked hit ids, in ranking order.

    Returns:
        One essence per id, in the same order; ``None`` where the thought is gone or
        its record could not be read.

    Raises:
        ConnectionQuarantinedError: If the connection is quarantined.

    """
    async with _reads_without_access(store):
        try:
            records = await store.get_thoughts(thought_ids)
        except ConnectionQuarantinedError:
            raise
        except Exception:  # noqa: BLE001 -- any other failure is retried one id at a time
            records = []
            for thought_id in thought_ids:
                try:
                    records.append(await store.get_thought(thought_id))
                except ConnectionQuarantinedError:
                    raise
                except Exception:  # noqa: BLE001 -- this hit alone loses its essence
                    records.append(None)
    return [None if record is None else record.essence for record in records]


def _filter_criteria(
    *,
    thought_type: ThoughtType | None,
    lifecycle_status: LifecycleStatus | None,
    priority: Priority | None,
    visibility: ThoughtVisibility | None = None,
    scopes: Sequence[str | None] | None = None,
    metadata_equals: Mapping[str, JsonScalar] | None = None,
    metadata_in: Mapping[str, Sequence[JsonScalar]] | None = None,
) -> dict[str, object]:
    """Collect the active filters as a JSON-friendly mapping, as the caller sent them.

    Only the filters the caller actually supplied appear in the result; each enum
    is reduced to its string value so the mapping serialises cleanly into a tool
    response.  An empty ``metadata_equals`` or ``metadata_in`` mapping is echoed as
    sent, though it narrows nothing.

    Args:
        thought_type: Thought-type filter, or ``None`` if not filtering.
        lifecycle_status: Lifecycle-status filter, or ``None``.
        priority: Priority filter, or ``None``.
        visibility: Visibility filter, or ``None``.
        scopes: Scope filter, or ``None``.
        metadata_equals: Metadata equality filter, or ``None``.
        metadata_in: Metadata membership filter, or ``None``.

    Returns:
        A dict mapping each supplied filter's argument name to its value.  Empty
        when no filter was supplied.

    """
    criteria: dict[str, object] = {}
    if thought_type is not None:
        criteria["thought_type"] = thought_type.value
    if lifecycle_status is not None:
        criteria["lifecycle_status"] = lifecycle_status.value
    if priority is not None:
        criteria["priority"] = priority.value
    if visibility is not None:
        criteria["visibility"] = visibility.value
    if scopes is not None:
        criteria["scopes"] = list(scopes)
    if metadata_equals is not None:
        criteria["metadata_equals"] = dict(metadata_equals)
    if metadata_in is not None:
        criteria["metadata_in"] = {path: list(values) for path, values in metadata_in.items()}
    return criteria


def _collapse_paths(collapse_key: Sequence[str]) -> list[str]:
    """Compile the paths of a ``collapse_key`` into engrava's JSON path form.

    Args:
        collapse_key: The metadata paths the caller sent, in the order sent.

    Returns:
        One ``$.a.b`` path per item, in the same order.

    Raises:
        ToolError: Naming the argument and the path, if one starts with ``scope``.

    """
    for path in collapse_key:
        if path.split(".", 1)[0] == SCOPE_METADATA_KEY:
            raise collapse_scope_refusal(path)
    return [f"$.{path}" for path in collapse_key]


async def search_memory_impl(
    store: ReadOnlyMcpStore,
    query_text: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    include_reflections: bool = True,
    thought_type: ThoughtType | None = None,
    lifecycle_status: LifecycleStatus | None = None,
    priority: Priority | None = None,
    recency_now: str | None = None,
    include_archived: bool = False,
    scopes: Sequence[str | None] | None = None,
    metadata_equals: Mapping[str, JsonScalar] | None = None,
    metadata_in: Mapping[str, Sequence[JsonScalar]] | None = None,
    visibility: ThoughtVisibility | None = None,
    collapse_key: Sequence[str] | None = None,
    collapse_max_per_unit: int | None = None,
) -> dict[str, Any]:
    """Run a hybrid ranked search over stored memory.

    Every filter runs inside engrava's search, before ranking: the thought type,
    lifecycle status and priority are the search's own parameters, the scope and the
    metadata predicates one metadata filter, and the visibility its own parameter.  A
    row a filter excludes takes no slot in any candidate window and adds no score
    term, so ``top_k`` returns up to that many *matching* thoughts and never a
    ranking cut down afterwards.  Ranking order is preserved and scores are never
    altered or fabricated.

    One limit is declared: the lexical (BM25) scores are computed over the whole
    store, so a thought a filter excludes can still change an included thought's
    keyword score, and with it which included thoughts are returned and in what
    order.  It can never appear in the result or take a slot.

    By default the ranker never ranks archived thoughts at all.  Archived thoughts
    are admitted into the ranked window when ``include_archived`` is true or
    ``lifecycle_status`` is ``ARCHIVED``, which engrava refuses without
    ``include_archived``.

    With ``collapse_key`` the search keeps only the best-ranked rows of each unit, a
    unit being the thoughts that hold the same value at every path of the key, and
    engrava fills the slots that frees with deeper distinct units.  Collapse runs
    inside engrava after every filter and after ranking, before the window is cut,
    so a unit's representative is chosen among matching thoughts only; nothing is
    grouped or trimmed here.  Note that a thought missing or null at any path of the
    key is its own unit.  Values are compared as SQLite reads them: ``true`` and ``1`` are one
    unit, ``"1"`` is another, and an object is compared by the compact JSON text
    SQLite extracts, member order kept, so the same keys in another order are two
    units, and an object groups with a string holding exactly that compact text, not a
    spaced one.  Collapse is not a filter, but it widens the candidate pool
    and can change the order among units, because the keyword scores can rescale; and
    it fills freed slots only from that bounded pool, so a bounded pool can return
    fewer than ``top_k`` results while more matching units exist.

    Each hit carries its ``essence``, read for the whole window in one batch
    after ranking and without counting as an access.  When the batch
    completes, every row has been read before any hook runs, so a hook run
    for one hit cannot change what an earlier or later position was read as.
    A hit whose record cannot be read gets a ``None`` essence, with or without
    filters: when the batch fails, the window is read again one id at a
    time, which runs the hooks again and lets those reads see what earlier
    hooks wrote (a hit deleted by an earlier hook then gets a ``None``
    essence, and a hit an earlier hook repaired gets its repaired essence).

    Args:
        store: The store to query.
        query_text: Natural-language query text.
        top_k: Maximum number of ranked results to return.
        include_reflections: Whether consolidated reflection thoughts may
            appear in the results.
        thought_type: When set, rank only thoughts of this type.
        lifecycle_status: When set, rank only thoughts in this lifecycle state.
            Setting this to ``ARCHIVED`` also admits archived thoughts into the
            ranked window; any other value leaves the window to
            ``include_archived``.
        priority: When set, rank only thoughts at this priority level.
        recency_now: Optional ISO-8601 timestamp used as "now" for the
            recency signal, letting a stateless consumer score recency by
            transaction time instead of a cognitive-cycle clock.  This
            server runs no such clock, so this argument is the only
            recency reference it can supply: when it is omitted the
            recency signal takes no part in ranking and ``recency`` does
            not appear in ``backends_used``.  Supplying it is necessary
            rather than sufficient — a store whose configuration gives
            the recency signal no weight still ranks without it.  It also
            sets the instant at which search judges expiry: a thought
            expiring after it is not excluded by expiry, one expiring
            before it is hidden.  Without it, expiry is judged on the
            host clock.
        include_archived: When true, archived thoughts are admitted into the
            ranked window alongside the others.  Not a filter: it never
            appears in the ``filtered`` block.
        scopes: When set, rank only thoughts in these scopes, ``None`` naming the
            default scope.
        metadata_equals: Field path to the value the thought's metadata must equal.
        metadata_in: Field path to the values the thought's metadata may equal.
        visibility: When set, rank only thoughts with this visibility.
        collapse_key: When set, one to eight metadata paths that together name a
            thought's unit; only the best-ranked rows of each unit are kept.  A
            path may not start with ``scope``.
        collapse_max_per_unit: How many rows of one unit are kept; one when
            ``None``.  Refused without ``collapse_key``.

    Returns:
        A dict with a ``results`` list of ``{"thought_id", "score",
        "essence"}`` entries (ranking order preserved) and a
        ``backends_used`` list naming the search backends that were
        available for the query.  ``essence`` is ``None`` when the
        thought was deleted after ranking or its record could not be read.
        When at least one filter is supplied, a ``filtered`` block carries the
        active ``criteria``, as the caller sent them.  Without collapse, a short
        list means fewer matching thoughts ranked.  When ``collapse_key`` is set, a
        ``collapse`` block carries the ``key`` as sent and ``max_per_unit``, the
        depth that ran (1 when none was sent); it is not part of ``filtered``.

    Raises:
        OutOfRangeBoundError: If ``top_k`` is outside its accepted range.
        InvalidRecencyArgumentError: If ``recency_now`` is not a valid
            ISO-8601 timestamp.
        ToolError: Naming the argument and the path, if a metadata path or value
            is refused, if a ``collapse_key`` path starts with ``scope``, or if
            ``collapse_max_per_unit`` is sent without ``collapse_key``.
        OutOfRangeBoundError: If ``collapse_max_per_unit`` is outside 1 to the
            largest ``top_k``; checked before the missing-key refusal.
        ConnectionQuarantinedError: If the connection is quarantined.

    """
    _check_bound("top_k", top_k, minimum=1, maximum=MAX_TOP_K)
    if collapse_max_per_unit is not None:
        _check_bound("collapse_max_per_unit", collapse_max_per_unit, minimum=1, maximum=MAX_TOP_K)
        if collapse_key is None:
            raise collapse_depth_refusal()
    collapse_paths = None if collapse_key is None else _collapse_paths(collapse_key)
    result = await store.search_hybrid(
        query_text,
        top_k=top_k,
        include_reflections=include_reflections,
        recency_now=recency_now,
        include_archived=include_archived or lifecycle_status is LifecycleStatus.ARCHIVED,
        thought_type=thought_type.value if thought_type is not None else None,
        lifecycle_status=lifecycle_status.value if lifecycle_status is not None else None,
        priority=priority.value if priority is not None else None,
        filters=thought_filter(scopes, metadata_equals, metadata_in),
        thought_visibility=visibility.value if visibility is not None else None,
        collapse_key=collapse_paths,
        collapse_max_per_unit=collapse_max_per_unit,
    )
    essences = await _essences_tolerating_failures(
        store, [thought_id for thought_id, _score in result.results]
    )
    response: dict[str, Any] = {
        "results": [
            {"thought_id": thought_id, "score": score, "essence": essence}
            for (thought_id, score), essence in zip(result.results, essences, strict=True)
        ],
        "backends_used": sorted(result.backends_used),
    }
    criteria = _filter_criteria(
        thought_type=thought_type,
        lifecycle_status=lifecycle_status,
        priority=priority,
        visibility=visibility,
        scopes=scopes,
        metadata_equals=metadata_equals,
        metadata_in=metadata_in,
    )
    if criteria:
        response["filtered"] = {"criteria": criteria}
    if collapse_key is not None:
        response["collapse"] = {
            "key": list(collapse_key),
            "max_per_unit": 1 if collapse_max_per_unit is None else collapse_max_per_unit,
        }
    return response


async def search_keywords_impl(
    store: ReadOnlyMcpStore,
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Run a full-text BM25 keyword search over stored memory.

    Args:
        store: The store to query.
        query: Full-text query string (supports ``AND``, ``OR``, ``NOT``
            and prefix ``*`` operators).
        top_k: Maximum number of ranked results to return.

    Returns:
        A dict with a ``results`` list of ``{"thought_id", "score"}``
        entries ordered by descending relevance.

    Raises:
        OutOfRangeBoundError: If ``top_k`` is outside its accepted range.

    """
    _check_bound("top_k", top_k, minimum=1, maximum=MAX_TOP_K)
    matches = await store.search_fts(query, top_k=top_k)
    return {
        "results": [{"thought_id": thought_id, "score": score} for thought_id, score in matches],
    }
