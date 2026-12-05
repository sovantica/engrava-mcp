"""The query_memory tool implementation: structured MindQL FIND queries."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from engrava import MindQLCommand, MindQLParseError, parse

from engrava_mcp.constants import MAX_PAGE_LIMIT, SQLITE_MAX_BOUND_INT
from engrava_mcp.errors import (
    EmbeddingQueryNotSupportedError,
    MalformedFindError,
    UnexecutableQueryError,
    UnsupportedQueryError,
    _check_bound,
)

if TYPE_CHECKING:
    from engrava import MindQLQuery

    from engrava_mcp.read_only import ReadOnlyMcpStore

#: Matches an optional leading ``EXPLAIN`` keyword the same way ``parse()``
#: does (case-insensitively, followed by whitespace or end-of-string), so
#: :func:`_query_declares_find` classifies the verb using exactly the same
#: rule ``parse()`` itself will apply, rather than a rule that could drift
#: from it.
_EXPLAIN_PREFIX_RE = re.compile(r"EXPLAIN(\s+|$)", re.IGNORECASE)


def _query_declares_find(query: str) -> bool:
    """Classify whether ``query``'s own command verb is ``FIND``.

    Used only to decide which of two messages a ``MindQLParseError`` gets —
    never to interpret the query, which remains ``parse()``'s job entirely.
    Mirrors ``parse()``'s own ``EXPLAIN``-stripping and whitespace-splitting
    tokenization far enough to read the first token, so this can never
    disagree with what ``parse()`` itself would call the verb.

    Fails toward ``False`` on anything not confidently recognised — an empty
    query, a bare ``EXPLAIN`` with nothing after it, leading/trailing
    whitespace that leaves no token at all. A false positive here would
    disclose ``parse()``'s command set for a query that is not actually a
    FIND; a false negative only costs a caller the specific diagnosis and
    falls back to the pre-existing generic message, which is the safe
    direction to fail in.

    Args:
        query: The raw MindQL query string, exactly as the caller wrote it.

    Returns:
        ``True`` when the first command token, after stripping an optional
        ``EXPLAIN`` prefix, is ``FIND`` case-insensitively; ``False`` for
        every other input, including ones this function does not recognise.

    """
    stripped = query.strip()
    if not stripped:
        return False

    explain_match = _EXPLAIN_PREFIX_RE.match(stripped)
    if explain_match:
        stripped = stripped[explain_match.end() :].strip()
        if not stripped:
            return False

    verb = stripped.split(maxsplit=1)[0]
    return verb.upper() == "FIND"


async def query_memory_impl(
    store: ReadOnlyMcpStore,
    query: str,
    *,
    limit: int | None = None,
    offset: int | None = None,
) -> dict[str, Any]:
    """Run a MindQL ``FIND`` query over stored memory.

    Only the ``FIND`` command is accepted.  The grammar is
    ``FIND <table> WHERE <field> <op> '<value>' [LIMIT n] [OFFSET n]``.

    Every call is capped at :data:`MAX_PAGE_LIMIT` rows regardless of what
    ``query`` asks for: a query with no ``LIMIT`` clause of its own gets the
    cap injected, and one whose own ``LIMIT`` already exceeds the cap is
    refused rather than silently truncated to it. **Precedence:** the
    ``limit`` argument, when supplied, always replaces any ``LIMIT`` already
    present in ``query`` outright — the two are never combined or compared,
    so a caller that wants the query's own ``LIMIT`` honoured must omit the
    argument.

    The same precedence holds for ``offset``: the argument, when supplied,
    replaces any ``OFFSET`` in ``query`` outright, and the two are never
    combined.  When it is omitted the query's own ``OFFSET`` applies, and
    when there is neither no ``OFFSET`` is sent and the offset is 0.  An
    ``OFFSET`` taken from the query text is refused before execution when it
    falls outside ``[0, SQLITE_MAX_BOUND_INT]``, the non-negative half of
    SQLite's signed 64-bit integer range.

    The response echoes the ``limit`` and ``offset`` actually executed.  At
    engrava 0.8 every ``FIND`` has a total order: the table's id column is
    appended as a tiebreak unless the query's ``ORDER BY`` already names it,
    and a ``FIND`` with no ``ORDER BY`` returns rows by descending id.
    Consecutive pages of the same query therefore return each matching row
    once while the matching rows and their sort values do not change between
    calls.  ``valid_now`` is resolved on each call, so a query paged with it
    can shift when a validity window closes between pages; paging with a fixed
    ``valid_at '<instant>'`` avoids that.  No ordering is injected.

    Args:
        store: The store to query.
        query: A MindQL ``FIND`` query string.
        limit: Optional row cap.  When provided, it overrides any ``LIMIT``
            clause present in ``query`` and is validated against the same
            ``[1, MAX_PAGE_LIMIT]`` range. When omitted, the query's own
            ``LIMIT`` is used if present and in range, or ``MAX_PAGE_LIMIT``
            is injected if the query carries none.
        offset: Optional number of leading rows to skip.  When provided, it
            overrides any ``OFFSET`` clause present in ``query`` and is
            validated against ``[0, SQLITE_MAX_BOUND_INT]``.  When omitted, the
            query's own ``OFFSET`` is used if present, else 0.

    Returns:
        A dict with the result ``columns`` and matching ``rows``, and the
        ``limit`` and ``offset`` that were executed.

    Raises:
        UnsupportedQueryError: If the query is not a ``FIND`` command.
        EmbeddingQueryNotSupportedError: If the query targets the
            ``embeddings`` table — refused outright, since its stored vector
            cannot be returned in a JSON tool result (see that error's
            docstring).
        OutOfRangeBoundError: If ``limit``, or an in-query ``LIMIT`` used in
            its place, is outside its accepted range; or if ``offset``, or
            the query's own ``OFFSET`` used in its place, falls outside
            ``[0, SQLITE_MAX_BOUND_INT]``.
        MindQLParseError: If the query is malformed and its own verb is not
            classified as ``FIND`` (see :func:`_query_declares_find`).
        MalformedFindError: If the query's own verb classifies as ``FIND``
            but it fails to parse (e.g. an unknown table or condition).
        UnexecutableQueryError: If the query parses as ``FIND`` but fails
            during execution (e.g. an unknown column).

    """
    # The verb is classified from the input itself, before parse() ever
    # runs, so that a MindQLParseError it then raises can be routed by where
    # the query committed to FIND rather than by the message's text (see
    # _query_declares_find and MalformedFindError).
    declares_find = _query_declares_find(query)
    try:
        parsed = parse(query)
    except MindQLParseError as exc:
        if declares_find:
            raise MalformedFindError(str(exc)) from exc
        raise
    if parsed.command is not MindQLCommand.FIND:
        raise UnsupportedQueryError(parsed.command.value)
    if parsed.table == "embedding":
        raise EmbeddingQueryNotSupportedError(parsed.table)

    # A value crossing the wire never becomes a query-object identifier: the
    # bound is validated *before* it is built into a MindQLQuery, because the
    # executor interpolates the limit into the SQL string rather than binding
    # it. Never rely on the protocol layer's coercion to have done this.
    #
    # Precedence (see the docstring): the `limit` argument always wins over a
    # LIMIT already present in the query text, replacing it outright. Only
    # when the argument is absent does the query's own LIMIT get a say — and
    # even then it is capped exactly like the argument would be, and a query
    # with no LIMIT at all gets MAX_PAGE_LIMIT injected rather than reaching
    # the store unbounded.
    if limit is not None:
        _check_bound("limit", limit, minimum=1, maximum=MAX_PAGE_LIMIT)
        effective = _with_limit(parsed, limit)
    elif parsed.limit is None:
        effective = _with_limit(parsed, MAX_PAGE_LIMIT)
    else:
        _check_bound("the query's LIMIT clause", parsed.limit, minimum=1, maximum=MAX_PAGE_LIMIT)
        effective = parsed

    # Offset follows the same precedence as limit: the `offset` argument, when
    # supplied, replaces the query's own OFFSET outright and is never combined
    # with it.  engrava's executor interpolates OFFSET into the SQL text after
    # checking only that it is not negative, so a value outside SQLite's
    # integer range would otherwise reach sqlite3 unguarded and raise a raw,
    # unmapped error instead of this curated one.  Either source is checked
    # before the query is built.
    if offset is not None:
        _check_bound("offset", offset, minimum=0, maximum=SQLITE_MAX_BOUND_INT)
        effective = replace(effective, offset=offset)
    elif effective.offset is not None:
        _check_bound(
            "the query's OFFSET clause", effective.offset, minimum=0, maximum=SQLITE_MAX_BOUND_INT
        )

    # Execute via the public store-level entry point. The store owns the
    # connection; this consumer must not reach into it. The FIND-only guard
    # above is intentionally kept here (a consumer exposure policy), and no
    # ``extensions`` map is passed — both keep the over-the-wire surface
    # restricted to FIND.
    #
    # A MindQLParseError raised here is discriminated from one raised by
    # parse() above by WHERE it was raised, never by what it says: the query
    # has already parsed as FIND at this point, so whatever the executor
    # rejects it for cannot name another MindQL command. Wrap it in a
    # distinct type so `_tool_errors` can map the two differently.
    try:
        result = await store.execute_mindql(effective)
    except MindQLParseError as exc:
        raise UnexecutableQueryError(str(exc)) from exc
    # The echo reports the values the executor was given, not the arguments:
    # `effective.limit` is always set by the branches above, and an absent
    # OFFSET is executed as 0.
    return {
        "columns": result.columns,
        "rows": result.rows,
        "limit": effective.limit,
        "offset": effective.offset or 0,
    }


def _with_limit(parsed: MindQLQuery, limit: int) -> MindQLQuery:
    """Return a copy of a parsed query with its ``limit`` replaced.

    Args:
        parsed: The parsed ``MindQLQuery``.
        limit: The row cap to apply.

    Returns:
        A new ``MindQLQuery`` identical to ``parsed`` but with ``limit``
        set to the supplied value.

    """
    return replace(parsed, limit=limit)
