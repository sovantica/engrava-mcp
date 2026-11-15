"""Search tool implementations: hybrid ranked search and full-text keyword search."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from engrava import ConnectionQuarantinedError, LifecycleStatus

from engrava_mcp.constants import DEFAULT_TOP_K, MAX_TOP_K
from engrava_mcp.errors import _check_bound

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from engrava import Priority, ThoughtRecord, ThoughtType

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
) -> dict[str, str]:
    """Collect the active thought filters as a JSON-friendly mapping.

    Only the filters the caller actually supplied appear in the result;
    each enum is reduced to its string value so the mapping serialises
    cleanly into a tool response.

    Args:
        thought_type: Thought-type filter, or ``None`` if not filtering.
        lifecycle_status: Lifecycle-status filter, or ``None``.
        priority: Priority filter, or ``None``.

    Returns:
        A dict mapping each supplied filter's field name to its string
        value.  Empty when no filter was supplied.

    """
    criteria: dict[str, str] = {}
    if thought_type is not None:
        criteria["thought_type"] = thought_type.value
    if lifecycle_status is not None:
        criteria["lifecycle_status"] = lifecycle_status.value
    if priority is not None:
        criteria["priority"] = priority.value
    return criteria


def _thought_matches(
    thought: ThoughtRecord,
    *,
    thought_type: ThoughtType | None,
    lifecycle_status: LifecycleStatus | None,
    priority: Priority | None,
) -> bool:
    """Report whether a thought satisfies every supplied filter.

    A ``None`` filter is not applied, so a thought matches when it equals
    each filter that *was* supplied (logical AND).  With no filters
    supplied this trivially returns ``True``.

    Args:
        thought: The thought record to test.
        thought_type: Required thought type, or ``None`` to ignore.
        lifecycle_status: Required lifecycle state, or ``None`` to ignore.
        priority: Required priority level, or ``None`` to ignore.

    Returns:
        ``True`` when the thought matches every supplied filter.

    """
    if thought_type is not None and thought.thought_type is not thought_type:
        return False
    if lifecycle_status is not None and thought.lifecycle_status is not lifecycle_status:
        return False
    return not (priority is not None and thought.priority is not priority)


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
) -> dict[str, Any]:
    """Run a hybrid ranked search over stored memory.

    This server applies the type, status and priority filters *after*
    ranking, by its own choice, so that the ``filtered`` block can report
    how many ranked hits were dropped: the ranked hits are fetched and the
    ones that do not match every supplied filter are dropped.  Ranking
    order is preserved and scores are never altered or fabricated — a
    filtered response simply carries fewer entries than ``top_k`` and
    reports how many were dropped (see the ``filtered`` block below) so the
    caller is never misled into reading an empty or short list as "nothing
    was found".

    By default the ranker never ranks archived thoughts at all, so a
    post-rank ``lifecycle_status=ARCHIVED`` filter could never keep
    anything — it would always report a confident, misleading empty
    result.  To keep that value reachable, archived thoughts are
    admitted into the ranked window when ``include_archived`` is true or
    ``lifecycle_status`` is ``ARCHIVED``.  Archived thoughts are excluded
    from ranking only when ``include_archived`` is false *and*
    ``lifecycle_status`` is not ``ARCHIVED``; with ``include_archived``
    true and ``lifecycle_status=ACTIVE`` they are ranked, then filtered out.

    Each hit carries its ``essence``, read for the whole window in one batch
    after ranking and without counting as an access.  When the batch
    completes, every row has been read before any hook runs, so a hook run
    for one hit cannot change what an earlier or later position was read as.
    An unfiltered search gives a hit whose record cannot be read a ``None``
    essence: when its batch fails, the window is read again one id at a
    time, which runs the hooks again and lets those reads see what earlier
    hooks wrote (a hit deleted by an earlier hook then gets a ``None``
    essence).  A filtered search fails the call on a failed record read,
    since it needs the record to decide.

    Args:
        store: The store to query.
        query_text: Natural-language query text.
        top_k: Maximum number of ranked results to consider.  Filters are
            applied to this ranked window, so the returned list may be
            shorter when filters drop hits.
        include_reflections: Whether consolidated reflection thoughts may
            appear in the results.
        thought_type: When set, keep only hits of this type.
        lifecycle_status: When set, keep only hits in this lifecycle state.
            Setting this to ``ARCHIVED`` also admits archived thoughts
            into the ranked window (see above); any other value leaves the
            window to ``include_archived``.
        priority: When set, keep only hits at this priority level.
        recency_now: Optional ISO-8601 timestamp used as "now" for the
            recency signal, letting a stateless consumer score recency by
            transaction time instead of a cognitive-cycle clock.  This
            server runs no such clock, so this argument is the only
            recency reference it can supply: when it is omitted the
            recency signal takes no part in ranking and ``recency`` does
            not appear in ``backends_used``.  Supplying it is necessary
            rather than sufficient — a store whose configuration gives
            the recency signal no weight still ranks without it.
        include_archived: When true, archived thoughts are admitted into the
            ranked window alongside the others.  Not a filter: it never
            appears in the ``filtered`` block.

    Returns:
        A dict with a ``results`` list of ``{"thought_id", "score",
        "essence"}`` entries (ranking order preserved) and a
        ``backends_used`` list naming the search backends that were
        available for the query.  ``essence`` is ``None`` when the
        thought was deleted after ranking or its record could not be
        read (an unfiltered search tolerates that per hit).
        When at least one filter is supplied, a ``filtered`` block is
        added carrying the active ``criteria`` and the ``scanned`` /
        ``matched`` / ``dropped`` counts over the ranked window, so a
        short or empty list is never mistaken for "no hits ranked".

    Raises:
        OutOfRangeBoundError: If ``top_k`` is outside its accepted range.
        InvalidRecencyArgumentError: If ``recency_now`` is not a valid
            ISO-8601 timestamp.
        ConnectionQuarantinedError: If the connection is quarantined.

    """
    _check_bound("top_k", top_k, minimum=1, maximum=MAX_TOP_K)
    result = await store.search_hybrid(
        query_text,
        top_k=top_k,
        include_reflections=include_reflections,
        recency_now=recency_now,
        include_archived=include_archived or lifecycle_status is LifecycleStatus.ARCHIVED,
    )
    backends_used = sorted(result.backends_used)

    criteria = _filter_criteria(
        thought_type=thought_type,
        lifecycle_status=lifecycle_status,
        priority=priority,
    )
    hit_ids = [thought_id for thought_id, _score in result.results]
    if not criteria:
        essences = await _essences_tolerating_failures(store, hit_ids)
        return {
            "results": [
                {"thought_id": thought_id, "score": score, "essence": essence}
                for (thought_id, score), essence in zip(result.results, essences, strict=True)
            ],
            "backends_used": backends_used,
        }

    async with _reads_without_access(store):
        records = await store.get_thoughts(hit_ids)
    kept: list[dict[str, Any]] = []
    for (thought_id, score), thought in zip(result.results, records, strict=True):
        if thought is not None and _thought_matches(
            thought,
            thought_type=thought_type,
            lifecycle_status=lifecycle_status,
            priority=priority,
        ):
            kept.append({"thought_id": thought_id, "score": score, "essence": thought.essence})

    scanned = len(result.results)
    return {
        "results": kept,
        "backends_used": backends_used,
        "filtered": {
            "criteria": criteria,
            "scanned": scanned,
            "matched": len(kept),
            "dropped": scanned - len(kept),
        },
    }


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
