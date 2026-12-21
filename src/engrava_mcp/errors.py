"""Curated exceptions and the translation of typed engrava/MindQL failures into MCP errors."""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
from contextlib import asynccontextmanager
from enum import Enum, auto
from typing import TYPE_CHECKING, Literal, NoReturn

from engrava import (
    ActionNotFoundError,
    ActionStatus,
    ConnectionQuarantinedError,
    CorruptRecordError,
    DerivedRecordError,
    DuplicateEdgeError,
    EdgeNotFoundError,
    EmbeddingGenerationError,
    EmbeddingModelMismatchError,
    EmbeddingQueryPrefixMismatchError,
    InvalidFilterError,
    InvalidFilterPathError,
    InvalidRecencyArgumentError,
    InvalidTransitionError,
    LifecycleStatus,
    MindQLParseError,
    ReferentialIntegrityError,
    StaleDataError,
    ThoughtNotFoundError,
    VectorDimensionMismatchError,
    WriteContentionError,
    WriteLockTimeoutError,
    parse,
)
from engrava.domain.scope import first_pair_wins
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS
from pydantic import ValidationError

from engrava_mcp.constants import FIND_QUERY_EXAMPLE, SQLITE_MAX_BOUND_INT, SQLITE_MIN_BOUND_INT

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

    from engrava import SqliteEngravaCore

#: Client-facing message for a duplicate ``link_thoughts`` edge.  The store may
#: report the duplicate either as a typed ``DuplicateEdgeError`` or as a raw
#: database ``UNIQUE`` violation depending on the code path taken; both are
#: mapped to this one wording so the two are indistinguishable to a client and
#: neither exposes the store's internal phrasing or schema names.
DUPLICATE_EDGE_MESSAGE = (
    "An edge of that type already links those two thoughts. Edges "
    "are unique per (source, target, type), so this link already "
    "exists — no change was made."
)


#: Client-facing message for a caller-supplied ``edge_id`` that collides with
#: an existing edge's primary key. Distinct from :data:`DUPLICATE_EDGE_MESSAGE`
#: (the (source, target, type) uniqueness constraint): the two are different
#: constraints on the same table, and the repair that fixes one — changing the
#: edge type — does nothing for the other, since the collision here is on the
#: id itself.
EDGE_ID_COLLISION_MESSAGE = (
    "An edge with that edge_id already exists — edge_id values must be "
    "unique across the whole store. Omit edge_id to have one generated "
    "automatically, or supply a different one. Changing the edge type will "
    "not resolve this: the collision is on the id itself, not on the "
    "(source, target, type) relationship."
)


#: Extracts the two byte counts from engrava's raw oversized-metadata message
#: (``"metadata serialized size 70009 bytes exceeds maximum 65536 bytes"``),
#: so the curated edge-metadata message in :func:`_tool_errors` can state the
#: actual numbers without forwarding the store's own phrasing (which also
#: suggests moving the payload into ``content``, advice that does not apply to
#: edges).
_METADATA_SIZE_PATTERN = re.compile(
    r"metadata serialized size (\d+) bytes exceeds maximum (\d+) bytes"
)


class StoreNotReadyError(RuntimeError):
    """Raised when a tool is invoked before a store has been provided.

    This indicates a lifecycle bug — tools should only run while the
    server lifespan is active.
    """


class UnsupportedQueryError(ValueError):
    """Raised when ``query_memory`` receives a non-``FIND`` command.

    The MCP read surface deliberately accepts only the MindQL ``FIND``
    command.  Raw-SQL passthrough (``SELECT``), aggregate ``COUNT``, and
    extension commands are rejected so the tool cannot be used to run
    arbitrary statements against the database.

    Args:
        command: The rejected command verb.

    """

    def __init__(self, command: str) -> None:
        self.command = command
        super().__init__(
            f"query_memory accepts only FIND queries; received {command!r}. "
            f"Use the FIND command, for example: {FIND_QUERY_EXAMPLE}"
        )


class EmbeddingQueryNotSupportedError(ValueError):
    """Raised when a ``FIND`` targets the ``embeddings`` table.

    The embedding table's ``vector_blob`` column holds the raw stored
    embedding as bytes.  ``SELECT *`` (what the executor runs for every
    ``FIND``) returns it verbatim, and a tool result crosses the wire as
    JSON — bytes have no JSON representation, so a query against this table
    whose result contains vector blobs cannot be returned (an empty result
    serialises); without this guard that query fails only after
    ``query_memory_impl`` has already returned, deep inside MCPServer's own
    response serialisation, as a raw, unmapped ``TypeError``
    that :func:`_tool_errors` never sees (its ``try``/``except`` has already
    exited by the time serialisation runs). Refusing the table outright, at
    the query boundary, converts that unreachable-message crash into an
    ordinary, actionable refusal — narrower than the alternative of quietly
    dropping or encoding ``vector_blob``, and the tool description says so.

    Args:
        table: The rejected table's canonical name (``"embedding"``).

    """

    def __init__(self, table: str) -> None:
        self.table = table
        super().__init__(
            f"query_memory does not support FIND {table}s: a stored "
            "embedding's vector data cannot be represented in a JSON tool "
            "result. Query thoughts, edges, or actions instead."
        )


class UnexecutableQueryError(ValueError):
    """Raised when a query that parsed as ``FIND`` fails during execution.

    By the time ``store.execute_mindql`` runs, the query has already passed
    the ``FIND``-only guard — so whatever it rejects the query for (an
    unknown column, a disallowed comparison) is necessarily about the
    query's own content, never about the command set. That makes the raw
    diagnosis safe to surface verbatim, unlike a failure raised by ``parse()``
    itself: the discriminator is *where* the failure was raised, not what it
    says, because the MindQL executor's exceptions carry no structure to
    pattern-match on beyond that.

    Args:
        message: The executor's own diagnosis, forwarded unchanged.

    """

    def __init__(self, message: str) -> None:
        super().__init__(message)


class MalformedFindError(ValueError):
    """Raised when a query classified as ``FIND`` fails to parse.

    ``query_memory_impl`` determines the command verb itself, before ever
    calling ``parse()`` (see :func:`_query_declares_find`): when the first
    token, after stripping an optional ``EXPLAIN`` prefix, is ``FIND``
    case-insensitively, any ``MindQLParseError`` that ``parse()`` then raises
    is necessarily about that FIND's own content (an unknown table, a bad
    condition) — the unrecognised-verb message that names the full command
    set only fires for a verb ``parse()`` itself does not recognise as
    ``FIND``, ``COUNT``, ``SELECT``, or a registered extension, which by
    construction cannot be this case. The discriminator is the *input*,
    classified before parsing, not the exception's *text* — this module
    controls the former and never the latter.

    Args:
        message: The parser's own diagnosis, forwarded unchanged.

    """

    def __init__(self, message: str) -> None:
        super().__init__(message)


class OutOfRangeBoundError(ValueError):
    """Raised when a wire-supplied numeric bound falls outside its domain.

    The MCP protocol layer validates an argument's *type*, not its *domain*:
    ``-1`` is a valid ``int``, and SQLite reads ``LIMIT -1`` as "no limit", so
    an unvalidated negative bound silently defeats the scan cap it was meant to
    impose.  An excessive upper value is equally unbounded in effect.  Each
    implementation therefore re-checks its own bounds rather than trusting the
    protocol layer's coercion, which also covers direct callers.

    Args:
        name: The offending argument's name, as the caller supplied it.
        value: The rejected value.
        minimum: Smallest accepted value.
        maximum: Largest accepted value, or ``None`` when unbounded above.

    """

    def __init__(self, name: str, value: int, minimum: int, maximum: int | None) -> None:
        self.name = name
        self.value = value
        self.minimum = minimum
        self.maximum = maximum
        allowed = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        super().__init__(f"{name} must be {allowed}; received {value}.")


def _check_bound(name: str, value: int, *, minimum: int, maximum: int | None = None) -> None:
    """Validate a wire-supplied numeric bound against its domain.

    Args:
        name: The argument's name, used verbatim in the error message.
        value: The supplied value.
        minimum: Smallest accepted value.
        maximum: Largest accepted value, or ``None`` when unbounded above.

    Raises:
        OutOfRangeBoundError: If ``value`` is outside ``[minimum, maximum]``.

    """
    if value < minimum or (maximum is not None and value > maximum):
        raise OutOfRangeBoundError(name, value, minimum, maximum)


class _PromptBoundError(MCPError, ToolError):
    """A wire-supplied prompt argument bound violation, reported cleanly either way.

    Tools reach an out-of-range bound through :func:`_check_bound` and
    :func:`_tool_errors`, which turns it into a curated :class:`ToolError` — the
    channel ``MCPServer.call_tool`` reports to the client without mangling.
    Prompts have no equivalent: ``Prompt.render`` (the ``mcp`` 2.x prompt-rendering
    step) re-raises only :class:`~mcp.shared.exceptions.MCPError` unchanged, and
    wraps *any* other exception it sees — including a plain
    :class:`OutOfRangeBoundError`, and including :class:`ToolError` itself — into
    a generic ``ValueError`` that reaches the client only as an opaque "Internal
    server error". A prompt handler therefore has to raise :class:`MCPError`
    directly to keep its message.

    Subclassing both lets a single exception serve two call sites without
    duplicating the bound-violation message: raised through the real MCP
    connection, it is the :class:`MCPError` ``Prompt.render`` passes through
    untouched; raised (or caught) by a test driving a prompt's unwrapped
    function body directly — the path a caller reaching it without the
    protocol layer would take — it is still the :class:`ToolError` that path
    expects, exactly as :func:`_tool_errors` would raise for the same
    violation inside a tool.

    Args:
        cause: The bound violation this wraps; its message is used verbatim.

    """

    def __init__(self, cause: OutOfRangeBoundError) -> None:
        MCPError.__init__(self, code=INVALID_PARAMS, message=str(cause))


def _check_prompt_bound(name: str, value: int, *, minimum: int, maximum: int | None = None) -> None:
    """Validate a wire-supplied prompt argument bound, raising a clean protocol error.

    The prompt-side counterpart to :func:`_check_bound`: same domain check, but
    raising :class:`_PromptBoundError` instead of a bare :class:`OutOfRangeBoundError`
    so the message survives crossing a prompt's ``Prompt.render`` boundary (see
    :class:`_PromptBoundError` for why tools and prompts need different exception
    types here).

    Args:
        name: The argument's name, used verbatim in the error message.
        value: The supplied value.
        minimum: Smallest accepted value.
        maximum: Largest accepted value, or ``None`` when unbounded above.

    Raises:
        _PromptBoundError: If ``value`` is outside ``[minimum, maximum]``.

    """
    try:
        _check_bound(name, value, minimum=minimum, maximum=maximum)
    except OutOfRangeBoundError as exc:
        raise _PromptBoundError(exc) from exc


class _ScopesArgumentError(MCPError, ToolError):
    """A ``scopes`` written in a resource URI or a prompt argument that names no scope.

    The same reason :class:`_PromptBoundError` has two bases: a prompt's rendering
    step and a resource read pass an :class:`MCPError` through unchanged and wrap
    anything else, so the message reaches the client only as this protocol error.
    The :class:`ToolError` base lets a caller that reaches the parser without the
    protocol layer treat it as a curated refusal.

    Args:
        message: The curated message, which names the argument and the rule.

    """

    def __init__(self, message: str) -> None:
        MCPError.__init__(self, code=INVALID_PARAMS, message=message)


#: ``sqlite3.IntegrityError.sqlite_errorcode`` value for a PRIMARY KEY
#: violation (``SQLITE_CONSTRAINT_PRIMARYKEY``).  Used in :func:`_tool_errors`
#: to distinguish an ``edge_id`` collision from the edge table's other UNIQUE
#: constraint without depending on message text; see that branch for why the
#: text is also checked as a fallback.
_SQLITE_CONSTRAINT_PRIMARYKEY = 1555


#: ``sqlite3.IntegrityError.sqlite_errorcode`` value for a FOREIGN KEY
#: violation (``SQLITE_CONSTRAINT_FOREIGNKEY``).  :func:`_store_action_guard`
#: reads it to tell an action whose ``source_thought_id`` names no thought from
#: any other constraint failure, without depending on message text.
_SQLITE_CONSTRAINT_FOREIGNKEY = 787


#: SQLite result codes that report database contention: ``SQLITE_BUSY`` (5)
#: and its extended forms ``SQLITE_BUSY_RECOVERY`` (261),
#: ``SQLITE_BUSY_SNAPSHOT`` (517) and ``SQLITE_BUSY_TIMEOUT`` (773). The same
#: set engrava's own (private) classifier uses; defined here rather than
#: imported, since this server does not depend on engrava's private symbols.
#: ``SQLITE_LOCKED`` (6) is a different family of locking conflict and is not
#: included.
_BUSY_ERRORCODES: frozenset[int] = frozenset(
    {
        getattr(sqlite3, "SQLITE_BUSY", 5),
        getattr(sqlite3, "SQLITE_BUSY_RECOVERY", 261),
        getattr(sqlite3, "SQLITE_BUSY_SNAPSHOT", 517),
        getattr(sqlite3, "SQLITE_BUSY_TIMEOUT", 773),
    }
)


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    """Return whether *exc* means SQLite reported database contention.

    Classifies structurally, via :attr:`sqlite3.Error.sqlite_errorcode`,
    never by matching ``str(exc)`` -- driver and locale text for "database is
    locked" is not a stable contract. The other side of a busy error can be
    a writer, or -- in rollback-journal mode, which ``engrava.yaml`` can
    still select -- a reader blocking this connection's own commit; nothing
    here or in any caller may claim which, or that a lock is held at the
    moment the message is composed.

    Args:
        exc: The raised SQLite operational error.

    Returns:
        ``True`` when ``exc.sqlite_errorcode`` is one of :data:`_BUSY_ERRORCODES`.
        ``False`` for ``SQLITE_LOCKED`` (6), any other code, and for an
        exception with no (or a non-``int``) ``sqlite_errorcode`` -- e.g. one
        built by hand rather than raised by the driver.

    """
    errorcode = getattr(exc, "sqlite_errorcode", None)
    if not isinstance(errorcode, int):
        return False
    return errorcode in _BUSY_ERRORCODES


#: Client-facing message for a busy ``sqlite3.OperationalError`` from
#: ``store.create_edge`` (``link_thoughts``).  ``create_edge`` is one write
#: unit begun ``BEGIN IMMEDIATE``, with its journal append inside it, then one
#: commit through the store's own recovery path, and nothing written after it
#: -- so a busy error here, whether it comes from acquiring the lock or from
#: the commit itself, always means nothing was written, and retrying the
#: whole call is safe.  Unlike ``store_thought`` (see
#: :func:`_residual_write_guard`), nothing in this call can still write after
#: that commit, so the message never varies.
_LINK_THOUGHTS_BUSY_MESSAGE = (
    "SQLite reported database contention. Nothing was written, and retrying is safe."
)


#: Client-facing message for ``link_thoughts`` with ``edge_type`` ``SUPERSEDES``.
#: engrava writes that edge itself when one thought replaces another, together with
#: the older thought's change of state, and refuses to replace a thought that already
#: has one. A hand-made edge would carry no change of state and would block that
#: replacement later, so this server does not write one.
_SUPERSEDES_LINK_MESSAGE = (
    "link_thoughts cannot create a SUPERSEDES edge: that edge is written by the "
    "store itself when one thought replaces another, which this server does not "
    "offer yet. Nothing was written. Use another edge type, such as ASSOCIATED."
)


def _clear_and_value_message(field: str) -> str:
    """Build the message for ``update_thought`` given a value for a field and ``clear`` naming it.

    The two ask for opposite things.

    Args:
        field: The field both a value and ``clear`` name.

    Returns:
        The client-facing message.

    """
    return (
        f"update_thought was given a value for {field} and also named {field} "
        "in clear. Give a value to change it, or name it in clear to remove it, "
        "not both. Nothing was changed."
    )


#: Client-facing message for ``update_thought`` given a value for ``confidence``
#: and also ``confidence`` in ``clear``.
_CLEAR_AND_VALUE_MESSAGE = _clear_and_value_message("confidence")


#: Client-facing message for a busy ``sqlite3.OperationalError`` from
#: ``store.delete_thought`` (``delete_thought``) or ``store.delete_edge``
#: (``delete_edge``).  Each delete, when it opens its own transaction,
#: takes the write lock (``BEGIN IMMEDIATE``) before its database reads and
#: writes. A failure in its write unit (the delete, ``delete_thought``'s
#: vector purge, the journal append) or in its commit is rolled back, or
#: the connection quarantined, and nothing is written after the commit.
#: And a plain ``ROLLBACK`` cannot report ``SQLITE_BUSY``. So a busy error
#: from either call means nothing was deleted, and retrying is safe.
_DELETE_BUSY_MESSAGE = (
    "SQLite reported database contention. Nothing was deleted, and retrying is safe."
)


#: Client-facing message for ``delete_thought`` when the database itself
#: refuses the delete outright -- a constraint, or an installed trigger
#: (for example a ``BEFORE DELETE`` trigger issuing ``RAISE(ROLLBACK)``)
#: raising a non-busy ``sqlite3.IntegrityError``. A ``RAISE(ROLLBACK)``
#: trigger ends the whole transaction itself, before engrava's own savepoint
#: unwind ever runs -- ``self._db.in_transaction`` is already ``False`` by
#: the time it would, so the unwind is skipped entirely (there is nothing
#: left to roll back or release) and never fails. The store therefore stays
#: usable afterwards -- pinned by ``TestDeleteThoughtTriggerVeto`` (a read
#: succeeds, and a second guarded write reaches the trigger and receives its
#: refusal). That test shows it for ``RAISE(ROLLBACK)``. For another
#: refusal (``RAISE(ABORT)``, ``RAISE(FAIL)``, a constraint) the store is
#: usable only if engrava's savepoint unwind succeeded; if it failed, the
#: connection is quarantined and the original ``IntegrityError`` is still
#: raised. The guard therefore reads once before using this message: a read
#: that raises ``ConnectionQuarantinedError`` gets
#: :data:`_DELETE_VETO_QUARANTINED_MESSAGE`, and any other failed read gets
#: :data:`_DELETE_VETO_UNCONFIRMED_MESSAGE`; neither promises a retry outcome.
#: The raw message, which can be arbitrary text the trigger's author chose, is
#: never echoed.
_DELETE_VETO_MESSAGE = (
    "delete_thought was refused: a database constraint or an installed trigger "
    "vetoed the delete. Nothing was deleted. Retrying will raise the same "
    "refusal unless whatever that guard enforces changes -- report this to "
    "whoever operates the server if the delete is expected to succeed."
)


#: Client-facing message for a ``delete_thought`` veto when the read afterwards
#: raised ``ConnectionQuarantinedError``. A failed savepoint unwind quarantines
#: the connection and leaves the original ``IntegrityError`` in place, so a
#: retry meets the unusable-store message instead of the same refusal. It
#: promises no retry outcome and does not say whether anything was deleted.
_DELETE_VETO_QUARANTINED_MESSAGE = (
    "delete_thought was refused: a database constraint or an installed trigger "
    "vetoed the delete, and the store is now unusable, so whether the thought "
    "was deleted could not be confirmed. The server needs to be restarted -- "
    "report this to whoever operates the server."
)

#: Client-facing message for a ``delete_thought`` veto when the read afterwards
#: failed for a reason other than quarantine (a damaged stored record, say).
#: Whether a restart would help is not known, so it gives no restart advice,
#: and it promises no retry outcome.
_DELETE_VETO_UNCONFIRMED_MESSAGE = (
    "delete_thought was refused: a database constraint or an installed trigger "
    "vetoed the delete, and a read afterwards failed, so whether the thought "
    "was deleted could not be confirmed. Read it back with get_thought before "
    "retrying."
)


async def _read_after_veto(
    store: SqliteEngravaCore, thought_id: str
) -> Literal["readable", "quarantined", "failed"]:
    """Read once through ``store`` after a ``delete_thought`` veto and classify the result.

    engrava quarantines a connection when a failed write's own recovery fails,
    and an operation that then reaches the database through that connection
    raises ``ConnectionQuarantinedError``. This function returns
    ``"quarantined"`` when its one read raised that error, which does not show
    which connection was quarantined. Any other failure of the read (an
    undecodable record, say) says nothing about the connection. The read runs
    with access tracking suppressed, like this module's other diagnostic reads.
    Cancellation propagates.

    Args:
        store: The store to read through.
        thought_id: The id to read; its presence is not examined.

    Returns:
        ``"readable"`` when the read returned, ``"quarantined"`` when it raised
        ``ConnectionQuarantinedError``, ``"failed"`` for any other ``Exception``.

    """
    try:
        async with store.suppress_access_tracking():
            await store.get_thought(thought_id)
    except ConnectionQuarantinedError:
        return "quarantined"
    except Exception:  # noqa: BLE001 -- any other failure leaves the connection state unknown
        return "failed"
    return "readable"


async def _delete_thought_residual_message(store: SqliteEngravaCore, thought_id: str) -> str:
    """Build the client-facing message for an unrecognised ``delete_thought`` failure.

    Covers what this module does not otherwise classify -- a failed journal
    append, or a failure while unwinding one. ``delete_thought``'s own delete
    and its journal append are one
    failure-atomic unit (``SqliteEngravaCore._write_readback_savepoint``), so
    a failure in either unwinds both and leaves the thought exactly as it
    was. But when the unwind's own ``ROLLBACK TO`` / ``RELEASE`` also fails,
    engrava can no longer prove that, and quarantines the connection instead
    of guessing -- every later operation that reaches the database through it
    then fails fast with ``ConnectionQuarantinedError``. This function cannot
    always tell the two cases apart from here, so -- mirroring
    :func:`_store_thought_busy_message`'s shape -- it reads the attempted id
    back once and reports only what that one read found, never a durability
    claim the read cannot support. The read runs with access tracking
    suppressed, for the same reason that function's own read does.

    Args:
        store: The store to read ``thought_id`` back from.
        thought_id: The id ``store.delete_thought`` attempted.

    Returns:
        The message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    try:
        async with store.suppress_access_tracking():
            found = await store.get_thought(thought_id)
    except Exception:  # noqa: BLE001 -- the read-back itself can fail for any reason
        return (
            "delete_thought ended with an error this server does not recognise, "
            "so whether the thought was deleted could not be confirmed. Read it "
            "back with get_thought before retrying."
        )
    if found is None:
        return (
            "delete_thought ended with an error this server does not recognise, "
            "so whether the thought was deleted could not be confirmed. A read "
            "just now found no thought with this id."
        )
    return (
        "delete_thought ended with an error this server does not recognise. A "
        "read just now found the thought is still present, so nothing was "
        "deleted, and retrying is safe."
    )


@asynccontextmanager
async def _delete_thought_guard(store: SqliteEngravaCore, thought_id: str) -> AsyncIterator[None]:
    """Map every ``store.delete_thought`` failure this server recognises to a curated message.

    Wraps only the ``store.delete_thought`` call itself, never
    :func:`delete_thought_impl`'s own argument handling. Three classes are
    curated here, each reached before :func:`_tool_errors`'s own chain ever
    sees the exception:

    * a busy ``sqlite3.OperationalError`` (:func:`_is_busy_error`) --
      :data:`_DELETE_BUSY_MESSAGE`, the same text :func:`_busy_guard` raises
      for ``delete_edge``'s busy case;
    * a non-busy ``sqlite3.IntegrityError`` -- a database constraint or an
      installed trigger (a ``BEFORE DELETE`` trigger issuing
      ``RAISE(ROLLBACK)``, for one) vetoing the delete outright --
      :data:`_DELETE_VETO_MESSAGE` when one read through the store then
      succeeds, :data:`_DELETE_VETO_QUARANTINED_MESSAGE` when it raises
      ``ConnectionQuarantinedError`` (a failed unwind), and
      :data:`_DELETE_VETO_UNCONFIRMED_MESSAGE` for any other read failure;
    * anything else -- a failed journal append, a failure unwinding one, or a
      non-busy ``sqlite3.OperationalError`` from the driver itself -- is
      classified exactly once through :func:`_tool_errors`'s own ordered
      chain (the same ``async with _tool_errors(): raise`` dispatch
      :func:`_residual_write_guard` uses): a typed engrava error that chain
      already curates (``WriteContentionError``, ``WriteLockTimeoutError``,
      a derived-record failure, and so on) keeps its own, accurate message
      unchanged, never the read-back's "does not recognise" wording. Only
      what that chain does *not* curate falls through to
      :func:`_delete_thought_residual_message`'s read-back. A non-busy
      ``OperationalError`` is one example that reaches the read-back this
      way (unless some future ``_tool_errors`` branch comes to curate it
      too): a non-busy ``OperationalError`` raised by the driver itself
      during the delete (the driver's own "statement failed" report).
      :func:`_tool_errors` has no branch for a raw
      ``OperationalError``, so classifying it changes nothing -- it is
      deliberately *not* re-raised unchanged the way :func:`_busy_guard`
      leaves it for ``create_edge`` / ``delete_edge``, because leaving it raw
      here would reproduce, for that type, the same generic-SDK-error gap
      this guard exists to close.

    A ``ConnectionQuarantinedError`` that ``store.delete_thought`` itself
    raises passes through unchanged: :func:`_tool_errors`'s own,
    already-curated branch for that type handles it, and re-classifying it
    here would only risk masking it behind the generic residual message.
    When a failure's own recovery quarantines the connection (the savepoint
    unwind also fails), ``store.delete_thought`` preserves and raises the
    original failure (a failed journal append stays a ``RuntimeError``, chained
    from the unwind's ``OperationalError``), not the quarantine. That failure is
    then classified like any other: an ``IntegrityError`` takes the first
    branch, whose read meets the quarantine and gets
    :data:`_DELETE_VETO_QUARANTINED_MESSAGE`; anything else this module does not
    recognise takes the residual branch, whose read-back meets the quarantine,
    fails, and reports the conservative "could not be confirmed" text.

    Args:
        store: The store ``store.delete_thought`` writes through. Used only
            by the residual read-back.
        thought_id: The id ``store.delete_thought`` attempted -- forwarded to
            the residual read-back.

    Yields:
        ``None``; the caller runs the guarded ``store.delete_thought`` call
        inside the ``with``.

    Raises:
        ToolError: When the guarded call raises a busy ``sqlite3.OperationalError``,
            a non-busy ``sqlite3.IntegrityError``, a typed engrava error
            :func:`_tool_errors` curates, or any other exception this module
            does not otherwise recognise.

    """
    try:
        yield
    except sqlite3.IntegrityError as exc:
        outcome = await _read_after_veto(store, thought_id)
        if outcome == "quarantined":
            raise ToolError(_DELETE_VETO_QUARANTINED_MESSAGE) from exc
        if outcome == "failed":
            raise ToolError(_DELETE_VETO_UNCONFIRMED_MESSAGE) from exc
        raise ToolError(_DELETE_VETO_MESSAGE) from exc
    except ConnectionQuarantinedError:
        raise
    except sqlite3.OperationalError as exc:
        if _is_busy_error(exc):
            raise ToolError(_DELETE_BUSY_MESSAGE) from exc
        await _raise_delete_thought_residual(store, thought_id, exc)
    except Exception as exc:  # noqa: BLE001 -- the residual classifier handles any type
        await _raise_delete_thought_residual(store, thought_id, exc)


async def _raise_delete_thought_residual(
    store: SqliteEngravaCore, thought_id: str, exc: Exception
) -> NoReturn:
    """Classify an unrecognised ``delete_thought`` failure once, then raise.

    Shared tail of :func:`_delete_thought_guard`'s last two ``except``
    clauses: runs :func:`_tool_errors`'s own ordered chain exactly once, by
    re-raising ``exc`` inside a nested ``async with _tool_errors():`` --
    mirroring :func:`_residual_write_guard`'s identical dispatch. Every
    current mapping branch there raises ``ToolError(msg) from exc``, so a
    caught :class:`ToolError` whose ``__cause__ is exc`` is a curated result:
    re-raised unchanged. Anything else -- the same exception re-raised
    because no branch names its type, or a new exception raised while a
    branch was composing its message -- is residual, and gets
    :func:`_delete_thought_residual_message`'s read-back instead.

    Args:
        store: The store ``store.delete_thought`` writes through, forwarded
            to the residual read-back.
        thought_id: The id ``store.delete_thought`` attempted, forwarded to
            the residual read-back.
        exc: The exception :func:`_delete_thought_guard` caught.

    Raises:
        ToolError: ``exc`` re-raised with its own curated message when
            :func:`_tool_errors` recognises it, otherwise with
            :func:`_delete_thought_residual_message`'s read-back text.

    """
    try:
        async with _tool_errors(entity="thought"):
            raise exc  # noqa: TRY301 -- deliberate: dispatches exc through _tool_errors' own chain
    except ToolError as out:
        if out.__cause__ is exc:
            raise
        message = await _delete_thought_residual_message(store, thought_id)
        raise ToolError(message) from exc
    except Exception:  # noqa: BLE001 -- anything _tool_errors itself raised is also residual
        message = await _delete_thought_residual_message(store, thought_id)
        raise ToolError(message) from exc


@asynccontextmanager
async def _busy_guard(message: str) -> AsyncIterator[None]:
    """Map a busy ``sqlite3.OperationalError`` from one store call to a curated ``ToolError``.

    Shared by :func:`link_thoughts_impl` (around ``store.create_edge``) and
    :func:`delete_edge_impl` (around ``store.delete_edge``) -- one guard,
    parameterised by *message*, rather than two copies. ``delete_thought``
    has its own guard, :func:`_delete_thought_guard`, which curates two
    further failure classes a plain busy check does not cover. The ``with``
    wraps that single store call only, never the surrounding tool body, so a
    failure in this module's own argument handling is never mistaken for a
    store failure.

    Each of the two guarded calls, when it opens its own transaction,
    takes the write lock (``BEGIN IMMEDIATE``) before its database reads
    and writes. A failure in its write unit (the write and its journal
    append) or in its commit is rolled back, or the connection quarantined
    if that rollback itself fails, and nothing is written after the commit.
    And a plain ``ROLLBACK`` cannot report ``SQLITE_BUSY``. So a busy error
    from either call means that call's own write did not happen, and
    retrying is safe.

    Args:
        message: The client-facing text to raise when the guarded call fails
            with a busy error -- :data:`_LINK_THOUGHTS_BUSY_MESSAGE` for
            ``create_edge``, :data:`_DELETE_BUSY_MESSAGE` for
            ``delete_edge`` (``delete_thought``'s busy case raises the same
            text through :func:`_delete_thought_guard` instead).

    Yields:
        ``None``; the caller runs the guarded store call inside the ``with``.

    Raises:
        ToolError: When the guarded call raises a busy
            ``sqlite3.OperationalError`` (:func:`_is_busy_error`), carrying
            *message*, chained ``from`` the original exception. Any other
            exception raised inside the ``with`` -- including a non-busy
            ``sqlite3.OperationalError`` -- propagates unchanged.

    """
    try:
        yield
    except sqlite3.OperationalError as exc:
        if not _is_busy_error(exc):
            raise
        raise ToolError(message) from exc


def _invalidate_edge_refused_message(edge_id: str) -> str:
    """Build the message for an ``invalidate_edge`` the store refused with a ``ValueError``.

    The caller's own timestamp was checked before the store call, so what remains is
    an interval that would run backwards, a stored bound with no readable form, or a
    stored edge that fails validation when it is rewritten. The server cannot tell
    these apart without matching engrava's text, so the message names all three and
    appends none of that text: engrava's own advice for oversized metadata points to a
    field edges do not have.

    Args:
        edge_id: The identifier the call named.

    Returns:
        The message text.

    """
    return (
        f"Could not invalidate edge {edge_id!r}: the store refused the change. "
        "valid_until may be earlier than the edge's valid_from, a stored bound may "
        "not be a readable timestamp, or the stored edge may fail validation when "
        "rewritten (for example, metadata over the size limit). Find it with "
        "get_edges or list_edges to check."
    )


@asynccontextmanager
async def _invalidate_edge_guard(edge_id: str) -> AsyncIterator[None]:
    """Answer a ``ValueError`` from ``store.invalidate_edge`` with one curated message.

    Wraps the one store call and nothing else, so a failure in the tool's own checks is
    never taken for a refusal by the store. engrava runs nothing that writes after the
    edge's own commit, so the refusal means no change was made. The unknown-edge case,
    ``EdgeNotFoundError`` (a ``ValueError`` too), is let through to
    :func:`_tool_errors`, which words it. Every other ``ValueError``, a pydantic
    ``ValidationError`` included, becomes :func:`_invalidate_edge_refused_message`.
    Any other exception propagates unchanged to the tool's own ``_tool_errors``.

    Args:
        edge_id: The identifier the call named.

    Yields:
        ``None``; the caller runs the guarded store call inside the ``with``.

    Raises:
        ToolError: With :func:`_invalidate_edge_refused_message`'s text, chained from
            the original exception.

    """
    try:
        yield
    except EdgeNotFoundError:
        raise
    except ValueError as exc:
        raise ToolError(_invalidate_edge_refused_message(edge_id)) from exc


#: Client-facing message for a busy ``sqlite3.OperationalError`` from
#: ``store.create_action`` (``store_action``).  ``create_action`` is one write unit
#: begun ``BEGIN IMMEDIATE``, with the action's insert and, for a terminal status,
#: the recompute of its thought's outcome score inside it, then one commit, and
#: nothing written after it.  A busy error therefore always means nothing was
#: written, and retrying the whole call is safe.
_STORE_ACTION_BUSY_MESSAGE = (
    "SQLite reported database contention. Nothing was written, and retrying is safe."
)


def _action_id_collision_message(action_id: str) -> str:
    """Build the message for a supplied ``action_id`` that an action already holds.

    Args:
        action_id: The identifier the call supplied.

    Returns:
        The message text.

    """
    return (
        f"An action with id {action_id!r} already exists. Use a different action_id, "
        "or omit it to have one generated automatically. Nothing was created."
    )


def _source_thought_missing_message(source_thought_id: str) -> str:
    """Build the message for a ``source_thought_id`` that names no thought.

    Args:
        source_thought_id: The identifier the call named.

    Returns:
        The message text.

    """
    return (
        f"No thought exists with id {source_thought_id!r} (source_thought_id), so no "
        "action was created. Check the identifier, or use search_memory or "
        "list_memory to find the thought."
    )


@asynccontextmanager
async def _store_action_guard(action_id: str, source_thought_id: str) -> AsyncIterator[None]:
    """Answer the two store-level refusals of ``store.create_action`` with curated messages.

    engrava does not check either condition itself: the ``action`` table's PRIMARY KEY
    refuses a supplied ``action_id`` that exists, and its FOREIGN KEY refuses a
    ``source_thought_id`` that names no thought, each as a ``sqlite3.IntegrityError``.
    They are told apart by ``sqlite_errorcode``, never by text, and not by
    :func:`_tool_errors`' generic ``sqlite3.IntegrityError`` branch, which would word
    a primary-key collision as an edge's. The guard wraps the one store call and
    nothing else. The insert is one write unit, so either refusal means nothing was
    created. Any other exception, an ``IntegrityError`` with another code included,
    propagates unchanged.

    Args:
        action_id: The identifier the call is storing the action under.
        source_thought_id: The identifier of the thought the call names.

    Yields:
        ``None``; the caller runs the guarded store call inside the ``with``.

    Raises:
        ToolError: With :func:`_action_id_collision_message`'s text for a PRIMARY KEY
            violation, or :func:`_source_thought_missing_message`'s for a FOREIGN KEY
            violation, chained from the original exception.

    """
    try:
        yield
    except sqlite3.IntegrityError as exc:
        errorcode = getattr(exc, "sqlite_errorcode", None)
        if errorcode == _SQLITE_CONSTRAINT_PRIMARYKEY:
            raise ToolError(_action_id_collision_message(action_id)) from exc
        if errorcode == _SQLITE_CONSTRAINT_FOREIGNKEY:
            raise ToolError(_source_thought_missing_message(source_thought_id)) from exc
        raise


class _ResidualWriteError(Exception):
    """Wraps a ``store_thought`` write-path exception :func:`_tool_errors` does not curate.

    :func:`_residual_write_guard` wraps ``store.create_thought`` (in
    :func:`store_thought_impl`). ``store.update_thought`` is answered by
    :func:`_update_thought_post_write_message` and never reaches this type.
    "Residual" is defined by what :func:`_tool_errors`'s own chain
    does with the exception, not by a hand-maintained list of types: the
    chain re-raised it unchanged (its type is unnamed, or it is a named type
    no branch curates -- a bare ``ValueError`` matching neither recognised
    prefix, an unrecognised ``sqlite3.IntegrityError``, an unbranched
    :class:`~engrava.EngravaError` subclass), or classifying it raised
    something new (an extension's ``__str__`` that itself raises, say), or the
    guarded call raised a :class:`ToolError` itself, which the chain has no
    branch for and so passes through unchanged. See
    :func:`_residual_write_guard` for how that is decided. A busy
    ``sqlite3.OperationalError``, or a typed ``WriteContentionError``, from
    ``store.create_thought`` is a known category, not a residual one:
    :func:`_residual_write_guard` recognises and answers both before this
    classification ever runs, so neither ever becomes a
    :class:`_ResidualWriteError`.

    Because a residual exception may have fired either before or after the
    write's own commit, and this guard cannot tell which, the message this
    maps to (see :func:`_tool_errors`) never states whether the write took
    effect, and never names a step -- neither is something this server can
    know from here.

    The original exception is kept only in exception chaining and is never
    copied into the client-facing message this maps to: neither its type
    name nor its text reaches the client. An unnamed exception may belong to
    an operator-supplied extension and carry detail that extension composed,
    not a diagnostic string engrava wrote.

    Args:
        tool: Always ``"store_thought"``. It is a field because it names the
            tool in this exception's own message (see ``__init__`` below), and because
            :func:`_residual_write_guard` builds this exception the same
            way for its one remaining call site, which only ever reaches
            here when ``tool`` is ``"store_thought"``.
        thought_id: The caller-supplied or server-generated identifier the
            write attempted. Not an internal value, so it is safe to hand
            back as the id to check.
        deduplicate: The ``store_thought`` call's own ``deduplicate`` value.

    """

    def __init__(
        self,
        *,
        tool: Literal["store_thought"],
        thought_id: str,
        deduplicate: bool = False,
    ) -> None:
        self.tool = tool
        self.thought_id = thought_id
        self.deduplicate = deduplicate
        super().__init__(f"{tool} raised an exception type engrava-mcp does not classify")


async def _store_thought_busy_message(
    store: SqliteEngravaCore, thought_id: str, *, deduplicate: bool
) -> str:
    """Build the client-facing message for a contended ``create_thought``.

    Shared by two callers in :func:`_residual_write_guard`: a busy
    ``sqlite3.OperationalError`` from ``store.create_thought`` itself, and a
    typed ``WriteContentionError`` raised by a later step of the same call
    (an ``on_store`` hook's own guarded write, say) -- see that function for
    why both reach this helper rather than :func:`_tool_errors`'s generic
    ``WriteContentionError`` branch. Unlike ``create_edge``
    (:data:`_LINK_THOUGHTS_BUSY_MESSAGE`), ``create_thought``'s commit is
    followed by several steps that can each still raise (auto-embed, hygiene
    cleanup, the configured hooks class, derived-record dispatch), so
    contention here establishes nothing about whether the thought was
    stored: it can come from before that commit or from any of those later
    steps. This reads the attempted id back once, with
    :meth:`~engrava.SqliteEngravaCore.get_thought`, and reports only what
    that one read found -- never what this call did, and never a durability
    or retry-safety claim the read cannot support: a present thought could
    equally be a pre-existing one this call never touched, and a
    read-then-report is a snapshot, not proof of what a retry would do. The
    read runs with access tracking suppressed (the same mechanism
    ``read_only.py`` uses): it is this module's own diagnostic machinery, not
    a caller retrieval, and must not feed the store's access-frequency
    signal.

    Args:
        store: The store to read the attempted id back from.
        thought_id: The id ``store.create_thought`` attempted -- the
            caller-supplied or server-generated id, not an internal value.
        deduplicate: The ``store_thought`` call's own ``deduplicate``
            value, used only when the read-back itself raises: it selects
            between :func:`_ResidualWriteError`'s two ``store_thought``
            pieces of advice, since a duplicate-content match changes what
            reading ``thought_id`` back could have proven.

    Returns:
        The message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    try:
        async with store.suppress_access_tracking():
            found = await store.get_thought(thought_id)
    except Exception:  # noqa: BLE001 -- the read-back itself can fail for any reason
        if deduplicate:
            return (
                f"store_thought for {thought_id!r} (deduplicate=True): SQLite "
                "reported database contention; whether the thought was stored "
                "could not be confirmed. With deduplicate=True the call may have "
                "matched an existing thought with identical content instead of "
                f"storing a new one, so reading {thought_id!r} back with "
                "get_thought cannot settle what happened: finding it shows a "
                "thought with that id exists, not that this call stored it."
            )
        return (
            f"store_thought for {thought_id!r}: SQLite reported database "
            "contention; whether the thought was stored could not be "
            "confirmed. Read it back with get_thought before retrying -- a "
            "blind retry can store a second copy."
        )
    if found is None:
        return (
            f"store_thought for {thought_id!r}: SQLite reported database "
            "contention; whether the thought was stored could not be "
            "confirmed. A read just now found no thought with this id."
        )
    return (
        f"store_thought for {thought_id!r}: SQLite reported database "
        "contention; whether the thought was stored could not be confirmed. "
        "A read just now found a thought with this id."
    )


class _PostWriteOutcome(Enum):
    """Which outcome a failed write's single confirming read landed in."""

    #: The confirming read itself raised.
    READ_FAILED = auto()
    #: The confirming read met a stored thought engrava cannot decode.
    DAMAGED = auto()
    #: The read succeeded and found no thought with the id at all.
    NOT_FOUND = auto()
    #: The read succeeded and the thought holds every value ``expected`` named.
    MATCHES = auto()
    #: The read succeeded but at least one field in ``expected`` does not match.
    MISMATCH = auto()


async def _post_write_read_back(
    store: SqliteEngravaCore, thought_id: str, expected: Mapping[str, object]
) -> _PostWriteOutcome:
    """Read ``thought_id`` back once and classify which outcome applies.

    ``update_thought`` commits, then re-embeds when essence or
    content changed (``_auto_embed_thought``), re-binds a consolidated
    reflection that summarised the member whose vector just moved
    (``_rebind_after_write``, after that re-embed only), and runs the TTL
    cleanup of other records (``_maybe_auto_cleanup``, on its cadence) -- each
    when the store's own configuration enables it, all of them *after* the
    guarded ``UPDATE`` has already committed and the write lock has been
    released.
    Each of those can itself write and fail (a ``ValueError`` or a pydantic
    ``ValidationError`` about a different record, a typed
    ``WriteContentionError`` taking a write lock of its own, an embedding
    error) -- and post-commit auto-embedding can pass a provider's own
    exception through unchanged, whatever its type, so even
    ``ThoughtNotFoundError``,
    ``InvalidTransitionError`` and ``StaleDataError`` are reachable this way,
    not only before the guarded write. With ``require_embedding`` on, engrava
    converts an ordinary failure of the guarded embedding call to
    ``EmbeddingGenerationError``; a
    ``CorruptRecordError`` propagates unchanged, and a failure reading the
    provider's ``model_name`` is not converted. No exception
    type, and no class of types, can say which case applies. This reads the
    row back once, with access tracking suppressed
    (the same mechanism ``read_only.py`` uses, since this read is this
    module's own diagnostic machinery, never a caller retrieval), and
    compares it against what the call asked to set -- the only way left to
    tell them apart. The read is a MindQL ``FIND`` through
    ``store.execute_mindql``, which returns the stored columns and runs no
    ``on_retrieve`` hook; ``get_thought`` returns the record a configured
    hook produced, which can differ from what is stored. A ``FIND`` returns
    raw column values, so it does not detect a payload that is valid text but
    malformed JSON; a column that is not valid UTF-8 makes it raise
    ``CorruptRecordError``, which this read reports as a damaged record. A
    ``CorruptRecordError`` raised by the write itself is answered before this
    read is made. A read is a snapshot: another writer can change the
    thought between the call and this read, and a value found in place may
    have been there before the call, not because of it -- callers using
    :data:`_PostWriteOutcome.MATCHES` must not claim this call made the
    change.

    Shared by ``update_thought`` and ``invalidate_thought``, which writes
    through ``update_thought``: nothing here is specific to either tool's own
    field names, and building the final message from the returned outcome --
    including any per-exception-type detail for
    :data:`_PostWriteOutcome.MISMATCH` -- is the caller's job, not this
    function's, for the same reason.

    Args:
        store: The store to read ``thought_id`` back from.
        thought_id: The id the guarded write targeted.
        expected: The field name -> value mapping the call asked to set.
            Compared field by field against the thought read back (a
            requested instant as an instant, see :func:`_holds`); decides
            only between :data:`_PostWriteOutcome.MATCHES` and
            :data:`_PostWriteOutcome.MISMATCH`.

    Returns:
        The outcome that applies. A read that raises is an outcome, not an
        exception, except cancellation, which propagates. So is a stored
        ``metadata_json`` that decodes but is nested too deeply to encode again for
        the comparison: :data:`_PostWriteOutcome.READ_FAILED`, as for one that
        cannot be decoded.

    """
    try:
        stored = await _read_stored_row(store, thought_id)
    except CorruptRecordError:
        return _PostWriteOutcome.DAMAGED
    except Exception:  # noqa: BLE001 -- the read-back itself can fail for any reason
        return _PostWriteOutcome.READ_FAILED
    if stored is None:
        return _PostWriteOutcome.NOT_FOUND
    holds = []
    for field, value in expected.items():
        if field == "metadata":
            decoded = _decode_metadata_column(stored["metadata_json"])
            if decoded is None:
                return _PostWriteOutcome.READ_FAILED
            try:
                holds.append(_same_json(decoded, value))
            except RecursionError:
                # Decoded, but nested too deeply to encode again (CPython 3.14 decodes
                # deeper than it encodes): the stored value cannot be compared, which is
                # a read that failed, the same as one that cannot be decoded.
                return _PostWriteOutcome.READ_FAILED
        else:
            holds.append(_holds(stored[field], value))
    return _PostWriteOutcome.MATCHES if all(holds) else _PostWriteOutcome.MISMATCH


async def _read_stored_row(
    store: SqliteEngravaCore, thought_id: str
) -> Mapping[str, object] | None:
    """Read a thought's stored columns with a MindQL ``FIND``, running no hook.

    ``get_thought`` returns the record a configured ``on_retrieve`` hook produced,
    which can differ from what is stored.  A ``FIND`` returns the stored columns and
    runs no hook.  Access tracking is suppressed: this is the server's own
    diagnostic and carry read, never a caller retrieval.

    Args:
        store: The store to read from.
        thought_id: The id of the thought, quoted here with doubled single quotes.

    Returns:
        The row's columns by name, or ``None`` when no thought has the id.

    Raises:
        CorruptRecordError: If a TEXT column is not valid UTF-8.

    """
    quoted = thought_id.replace("'", "''")
    query = parse(f"FIND thoughts WHERE thought_id = '{quoted}'")
    async with store.suppress_access_tracking():
        result = await store.execute_mindql(query)
    return result.rows[0] if result.rows else None


def _decode_metadata_column(text: object) -> dict[str, object] | None:
    """Decode a stored ``metadata_json`` column into the mapping it holds.

    Args:
        text: The column value the ``FIND`` returned.

    Returns:
        The decoded mapping, or ``None`` when the column does not hold a JSON object:
        it is not text, is not valid JSON, is nested too deeply to decode, or holds
        another JSON type.

    """
    try:
        decoded = json.loads(
            text,  # type: ignore[arg-type]  # a non-text column raises TypeError
            object_pairs_hook=first_pair_wins,
        )
    except (TypeError, ValueError, RecursionError):
        return None
    return decoded if isinstance(decoded, dict) else None


def _same_json(stored: object, requested: object) -> bool:
    """Say whether two JSON values are the same, ``true`` and ``1`` being different.

    Python treats ``True == 1`` and ``1 == 1.0``; the stored text tells them apart,
    so the comparison is of the canonical text.

    Args:
        stored: The decoded stored value.
        requested: The value the call asked for.

    Returns:
        ``True`` when both serialise to the same canonical JSON text.

    Raises:
        RecursionError: If a value is nested too deeply to serialise.  A stored value
            can be: CPython 3.14 decodes a document nested deeper than it encodes.

    """
    return json.dumps(stored, sort_keys=True) == json.dumps(requested, sort_keys=True)


def _holds(stored: object, requested: object) -> bool:
    """Say whether a stored column value is the value the call asked for.

    A requested instant (a ``datetime``) is compared with the stored text as an
    instant, in UTC, not as a string: a stored value and a requested one can name
    the same moment in different spellings. Any other value is compared as it is.

    Args:
        stored: The column value the read-back found.
        requested: The value the call asked to set.

    Returns:
        ``True`` when the stored value is the requested one. A stored value that is
        not an instant, when an instant was requested, is not.

    """
    if not isinstance(requested, dt.datetime):
        return stored == requested
    if not isinstance(stored, str):
        return False
    try:
        parsed = dt.datetime.fromisoformat(stored)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.UTC)
        return parsed.astimezone(dt.UTC) == requested
    except (ValueError, OverflowError):
        return False


#: Per-exception-type detail sentence for :data:`_PostWriteOutcome.MISMATCH`,
#: appended to the base "does not show the requested values" text. Covers a
#: named set of types for ``update_thought``; any other type gets
#: no detail sentence at all, never a guess. Phrased as a plain report, true
#: whatever this call actually wrote -- never "this call failed because" or
#: a retry-safety claim, since a type here can also mean the write landed
#: and a later step is what actually raised. ``InvalidTransitionError`` is
#: deliberately not a row here: its own report comes from
#: :func:`_invalid_transition_message` instead (see :func:`_mismatch_detail`),
#: so the transition rule has exactly one owner rather than a second,
#: hand-written copy that ``allowed_transitions()`` could contradict again.
_MISMATCH_DETAIL_BY_TYPE: tuple[tuple[type[Exception], str], ...] = (
    (WriteContentionError, "The store was busy."),
    (WriteLockTimeoutError, "The store was busy."),
    (StaleDataError, "Another write changed the thought."),
)


#: What a ``ValueError`` from ``invalidate_thought`` can mean once the caller's own
#: timestamp has been checked: it names every cause that remains, because the server
#: cannot tell them apart without matching engrava's text. No raw text is appended,
#: since engrava's own message carries recovery advice written for another surface.
_INVALIDATE_THOUGHT_VALUE_ERROR_DETAIL = (
    "The store reported an error that can mean valid_until is earlier than the "
    "thought's valid_from, that a stored bound is not a readable timestamp, or that "
    "the stored thought fails validation when rewritten (for example, metadata over "
    "the size limit)."
)


#: What is added to a read-back that does not show the requested values when the thought
#: held a scope outside the grammar before the call: engrava refuses any change to the
#: metadata of such a row, and nothing in this server can rewrite the scope.
_LEGACY_SCOPE_SENTENCE = (
    "The thought's stored scope is not valid in this version, and it can be repaired "
    "only outside this server."
)


def _thought_metadata_too_large_message(text: str) -> str:
    """Build the message for a thought ``metadata`` over engrava's serialized-size limit.

    Args:
        text: The text of engrava's ``ValueError``.

    Returns:
        The client-facing message, which names the thought's ``metadata``.  It states
        the two byte counts when engrava's text carries them.

    """
    match = _METADATA_SIZE_PATTERN.search(text)
    counts = (
        f": {match.group(1)} bytes were supplied, but the maximum is {match.group(2)} bytes"
        if match
        else " for the store's size limit"
    )
    return (
        f"Thought metadata is too large{counts}. Store less data in metadata, or keep "
        "the bulk of it in content or in your own system and store only a reference here."
    )


def _mismatch_detail(
    exc: Exception, *, tool: str = "update_thought", legacy_scope: bool = False
) -> str | None:
    """Return the one-sentence report :data:`_PostWriteOutcome.MISMATCH` adds for ``exc``.

    Args:
        exc: The exception the guarded write raised.
        tool: The tool whose write failed. Only ``invalidate_thought`` adds a
            sentence for a ``ValueError`` that is not one of the types above.
        legacy_scope: Whether the thought held a scope outside the grammar before the
            call, which makes engrava refuse a change to its metadata with a
            ``ValueError``.

    Returns:
        For ``InvalidTransitionError``, :func:`_invalid_transition_message`'s
        own text (the one place that rule is built, from
        ``allowed_transitions()``, never a second, hand-written copy). For a
        type :data:`_MISMATCH_DETAIL_BY_TYPE` or :class:`~pydantic.ValidationError`
        names, their own detail sentence. For ``invalidate_thought``, any other
        ``ValueError`` gets :data:`_INVALIDATE_THOUGHT_VALUE_ERROR_DETAIL`. For
        ``update_thought``, a ``ValueError`` about the size of the thought's metadata
        gets :func:`_thought_metadata_too_large_message`, and any other one gets
        :data:`_LEGACY_SCOPE_SENTENCE` when the thought held a scope outside the
        grammar. Otherwise ``None`` (no detail at all -- never a guess at what an
        unrecognised type means).

    """
    if isinstance(exc, InvalidTransitionError):
        return _invalid_transition_message(exc)
    if isinstance(exc, ValidationError):
        fields = ", ".join(
            ".".join(str(part) for part in err.get("loc", ())) for err in exc.errors()
        )
        return f"The store reported invalid fields (check: {fields})." if fields else None
    for exc_type, detail in _MISMATCH_DETAIL_BY_TYPE:
        if isinstance(exc, exc_type):
            return detail
    if isinstance(exc, ValueError):
        return _value_error_detail(exc, tool=tool, legacy_scope=legacy_scope)
    return None


def _value_error_detail(exc: ValueError, *, tool: str, legacy_scope: bool) -> str | None:
    """Return the sentence a bare ``ValueError`` adds to a read-back that shows a mismatch.

    Args:
        exc: The ``ValueError`` the guarded write raised, which is not a pydantic
            ``ValidationError``.
        tool: ``"invalidate_thought"`` or ``"update_thought"``.
        legacy_scope: Whether the thought held a scope outside the grammar before the
            call.

    Returns:
        For ``invalidate_thought``, its three-cause sentence.  For ``update_thought``,
        the size sentence when engrava reports thought metadata over its limit, else
        the stored-scope sentence when the thought held a scope outside the grammar,
        else ``None``.

    """
    if tool == "invalidate_thought":
        return _INVALIDATE_THOUGHT_VALUE_ERROR_DETAIL
    if str(exc).startswith("metadata serialized size "):
        return _thought_metadata_too_large_message(str(exc))
    return _LEGACY_SCOPE_SENTENCE if legacy_scope else None


def _damaged_record_message(record_kind: str | None) -> str:
    """Return the message for a stored record engrava cannot decode.

    The text is chosen by ``record_kind`` alone and echoes no stored data. It
    makes no claim about what else the call did.

    Args:
        record_kind: ``CorruptRecordError.record_kind``: ``"thought"``,
            ``"edge"``, ``"journal_entry"`` or ``None``; ``None`` reads as a stored
            value.

    Returns:
        The client-facing message.

    """
    if record_kind == "thought":
        subject = "A stored thought"
    elif record_kind == "edge":
        subject = "A stored edge"
    elif record_kind == "journal_entry":
        subject = "A journal entry"
    else:
        subject = "A stored value"
    return (
        f"{subject} could not be read, because part of its saved data could "
        "not be decoded. This can happen when the database file was edited or "
        "damaged outside engrava. Report this to whoever operates this server."
    )


#: What is known when engrava refuses an embedding for its size: the refused
#: vector is not the size this memory's embeddings use. It does not say which
#: thought's embedding it was (a reflection re-binding after an update can be
#: the one refused), and a provider can fail once, so it predicts nothing.
_WIDTH_REFUSED_SENTENCE = (
    "An embedding was refused because its size differs from the size this "
    "memory's embeddings use. The embedding configuration may need to be "
    "corrected by whoever operates this server."
)


async def _update_thought_post_write_message(
    store: SqliteEngravaCore,
    thought_id: str,
    expected: Mapping[str, object],
    exc: Exception,
    *,
    tool: str = "update_thought",
    legacy_scope: bool = False,
) -> str:
    """Build the client-facing message for an ``update_thought`` or ``invalidate_thought`` failure.

    A ``CorruptRecordError`` is answered with the damaged-record message and
    no read. Any other ``Exception`` is answered from one read of the thought
    (cancellation is not an ``Exception`` and is never answered here). No
    outcome states what the call itself did, which step failed, that
    nothing changed, or that retrying is safe -- a read-back is a snapshot,
    and this module cannot know, from here, which of those happened.

    Args:
        store: The store ``store.update_thought`` writes through, forwarded
            to :func:`_post_write_read_back`.
        thought_id: The id the guarded write targeted.
        expected: The field name -> value mapping the call asked to set,
            forwarded to :func:`_post_write_read_back`.
        exc: The exception ``store.update_thought`` raised. A
            ``CorruptRecordError`` is answered with the damaged-record message
            and no read. Otherwise it is consulted for
            :data:`_PostWriteOutcome.MISMATCH`'s detail sentence
            (:func:`_mismatch_detail`), and a ``VectorDimensionMismatchError``
            with a ``thought_id`` adds the width sentence to the read-failed,
            values-in-place and mismatch messages. The not-found and
            damaged-read messages do not depend on it.
        tool: ``"update_thought"`` or ``"invalidate_thought"``. It selects the
            sentence :func:`_mismatch_detail` adds for a ``ValueError``.
        legacy_scope: Whether the thought held a scope outside the grammar before the
            call, forwarded to :func:`_mismatch_detail`.

    Returns:
        The message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    if isinstance(exc, CorruptRecordError):
        # engrava raises it before any write when the target is damaged, and a
        # provider or a later step can raise it after the commit. The curated
        # message makes no claim about what the call did, so it is true for both.
        return _damaged_record_message(exc.record_kind)
    outcome = await _post_write_read_back(store, thought_id, expected)
    if outcome is _PostWriteOutcome.DAMAGED:
        return _damaged_record_message("thought")
    width = (
        f" {_WIDTH_REFUSED_SENTENCE}"
        if isinstance(exc, VectorDimensionMismatchError) and exc.thought_id is not None
        else ""
    )
    if outcome is _PostWriteOutcome.READ_FAILED:
        return (
            f"Whether the change to {thought_id!r} is in place could not be confirmed, "
            "because the confirming read failed too. Read the thought back with "
            f"get_thought before retrying.{width}"
        )
    if outcome is _PostWriteOutcome.NOT_FOUND:
        return (
            f"No thought exists with id {thought_id!r}. Check the identifier, or use "
            "search_memory or list_memory to find it."
        )
    if outcome is _PostWriteOutcome.MATCHES:
        return (
            f"A read just now found the requested values in place for {thought_id!r}, "
            "so the call need not be repeated. The call itself still reported an "
            f"error.{width}"
        )
    detail = _mismatch_detail(exc, tool=tool, legacy_scope=legacy_scope)
    tail = f" {detail}" if detail else ""
    return (
        f"A read just now does not show the requested values for {thought_id!r}, and "
        f"whether this call applied them could not be confirmed.{tail} Read the thought "
        f"with get_thought before retrying.{width}"
    )


@asynccontextmanager
async def _residual_write_guard(
    *,
    store: SqliteEngravaCore,
    tool: Literal["store_thought", "update_thought", "invalidate_thought"],
    thought_id: str,
    deduplicate: bool = False,
    expected: Mapping[str, object] | None = None,
    legacy_scope: bool = False,
) -> AsyncIterator[None]:
    """Classify a ``create_thought`` failure once; answer an ``update_thought`` failure from a read.

    ``invalidate_thought`` is answered exactly as ``update_thought`` is: it writes
    through the same commit, so the same later steps can fail after its change is stored.

    Wraps only the ``store.create_thought`` / ``store.update_thought`` call
    itself -- not :func:`_tool_errors`'s own ``try`` block, which also covers
    this module's own argument handling and would turn a genuine bug in this
    server's own code into a misleading write-failure message.

    **``store_thought``.** A busy ``sqlite3.OperationalError``
    (:func:`_is_busy_error`), or a typed ``WriteContentionError``, from
    ``store.create_thought`` is handled first, **before** anything reaches
    :func:`_tool_errors`'s own ordered chain: both are a known category, not
    an unrecognised one, so there is nothing to classify -- see
    :func:`_store_thought_busy_message` for why the answer still cannot say
    whether the thought was stored either way. A found id does not prove
    this call stored it: with ``deduplicate=True``, engrava can raise
    ``WriteContentionError`` while taking the write lock, before it checks
    or writes anything, so a caller-supplied id may already exist from an
    earlier write -- and even without dedup, ``create_thought``'s commit is
    followed by steps (auto-embed, hygiene cleanup, the configured hooks
    class, derived-record dispatch) that can themselves raise
    ``WriteContentionError`` *after* the thought is already durable, which is
    exactly why a busy error and a typed one get the same conservative
    read-back rather than this type's own "nothing was changed, retrying is
    safe" claim. Anything else from ``store.create_thought`` falls through to
    the classify-once dispatch below, unchanged.

    **``update_thought``.** engrava's ``update_thought`` *also*
    commits, then re-embeds when essence or content changed, re-binds a
    consolidated reflection, and runs the TTL cleanup of other records --
    each of which can itself write and fail, with this call's own change
    already durable by the time it does. Post-commit auto-embedding can pass
    a provider's own exception through unchanged, whatever its type, so even
    ``ThoughtNotFoundError``,
    ``InvalidTransitionError`` and ``StaleDataError`` are reachable this way,
    not only from before the guarded write. With ``require_embedding`` on, engrava
    converts an ordinary failure of the guarded embedding call to
    ``EmbeddingGenerationError``; a
    ``CorruptRecordError`` propagates unchanged, and a failure reading the
    provider's ``model_name`` is not converted. So no ``Exception`` type other
    than ``CorruptRecordError`` (below), and no class of types, can say which
    case applies. Every ``Exception`` from ``store.update_thought`` is
    therefore answered by :func:`_update_thought_post_write_message`, and
    never reaches the classify-once dispatch below -- that dispatch, and
    :class:`_ResidualWriteError`, exist for ``store_thought`` only. A
    ``CorruptRecordError`` is answered there with the damaged-record message
    and no read, whether it was raised before the write or after the commit
    (the message makes no claim about what the call did). Cancellation is not
    an ``Exception``: it propagates, with no read.

    For ``store_thought``, anything the busy/contention check above did not
    already answer is classified with no list of its own. It runs
    :func:`_tool_errors`'s own ordered chain exactly once, by re-raising the
    caught exception (``exc``) inside a nested ``async with
    _tool_errors():``. Every current mapping branch there raises
    ``ToolError(msg) from exc``, so a caught :class:`ToolError` whose
    ``__cause__ is exc`` is a curated result -- re-raised here unchanged, and
    passed through untouched by the real, outer :func:`_tool_errors` this
    function's own caller runs inside, since no branch there matches a
    :class:`ToolError` either (it derives from ``MCPServerError`` ->
    ``Exception``, and the chain has no broad catch). Anything else is
    residual: the same exception re-raised unchanged because no branch names
    its type, a new exception raised while a branch was composing its
    message (a throwing ``__str__``, say), or a :class:`ToolError` the
    guarded call raised itself -- indistinguishable from a curated one by
    type alone, but its ``__cause__`` cannot be ``exc``, since no branch
    catches ``ToolError``.

    Args:
        store: The store the guarded call writes through. Used only to read
            a ``store_thought`` contention error's attempted id back, or to
            read an ``update_thought`` failure's thought back (not made for a
            ``CorruptRecordError``).
        tool: ``"store_thought"`` forwards to :class:`_ResidualWriteError`
            when unclassified; ``"update_thought"`` and ``"invalidate_thought"``
            never reach it.
        thought_id: Forwarded to :class:`_ResidualWriteError`
            (``store_thought`` only), and -- for both tools -- the id a
            read-back checks.
        deduplicate: Forwarded to :class:`_ResidualWriteError`, and -- for
            ``store_thought`` -- forwarded again to
            :func:`_store_thought_busy_message`.
        expected: For ``update_thought`` and ``invalidate_thought``: the field
            name -> value mapping the call asked to set, forwarded to
            :func:`_update_thought_post_write_message`. Unused for
            ``store_thought``.
        legacy_scope: For ``update_thought``: whether the thought held a scope outside
            the grammar before the call, forwarded to
            :func:`_update_thought_post_write_message`.

    Yields:
        ``None``; the caller runs the guarded store call inside the ``with``.

    Raises:
        ToolError: When ``store.create_thought`` raises a busy
            ``sqlite3.OperationalError`` or a typed ``WriteContentionError``
            (``tool="store_thought"`` only), carrying
            :func:`_store_thought_busy_message`'s text; or, for
            ``tool="update_thought"`` or ``"invalidate_thought"``, when the call
            raises an ``Exception``, carrying :func:`_update_thought_post_write_message`'s text.
            Cancellation propagates unchanged.
        _ResidualWriteError: When ``store.create_thought`` raises anything
            else :func:`_tool_errors`'s own chain does not curate
            (``tool="store_thought"`` only).

    """
    try:
        yield
    except Exception as exc:
        # Anything not answered below goes through _tool_errors' chain once,
        # which re-raises a type it has never seen; _ResidualWriteError exists
        # for that case.
        if tool == "store_thought" and (
            isinstance(exc, WriteContentionError)
            or (isinstance(exc, sqlite3.OperationalError) and _is_busy_error(exc))
        ):
            message = await _store_thought_busy_message(store, thought_id, deduplicate=deduplicate)
            raise ToolError(message) from exc
        if tool != "store_thought":
            message = await _update_thought_post_write_message(
                store, thought_id, expected or {}, exc, tool=tool, legacy_scope=legacy_scope
            )
            raise ToolError(message) from exc
        try:
            async with _tool_errors(entity="thought"):
                raise  # re-raises exc, which is still the exception being handled here
        except ToolError as out:
            if out.__cause__ is exc:
                raise
            raise _ResidualWriteError(
                tool=tool, thought_id=thought_id, deduplicate=deduplicate
            ) from exc
        except Exception:  # noqa: BLE001 -- same reason as the outer clause above
            raise _ResidualWriteError(
                tool=tool, thought_id=thought_id, deduplicate=deduplicate
            ) from exc


#: Human-readable label for each state-machine entity name
#: :class:`InvalidTransitionError` carries as ``entity_type``. engrava raises
#: it with exactly ``"LifecycleStatus"`` or ``"ActionStatus"``: its only three
#: raise sites in engrava 0.8 are ``engrava.domain.models.thought.evolve``,
#: ``engrava.domain.models.action.evolve``, and the lifecycle component behind
#: ``SqliteEngravaCore.restore_thought``, and each uses one of these two
#: strings. A future release raising it for
#: some other ``entity_type`` is described generically by
#: :func:`_invalid_transition_message` rather than guessed at here.
_TRANSITION_ENTITY_LABELS: dict[str, str] = {
    "LifecycleStatus": "lifecycle status",
    "ActionStatus": "action status",
}


def _allowed_transition_values(exc: InvalidTransitionError) -> frozenset[str] | None:
    """Return the state values reachable from ``exc``'s current state.

    Looks up ``exc.entity_type`` against the two state-machine enums engrava
    defines and asks the matching member's own ``allowed_transitions()`` --
    never a hand-written chain, so the answer cannot go stale. A fixed chain
    such as "CREATED -> ACTIVE -> DONE -> ARCHIVED, never backwards or skip
    ahead" would be wrong: ``LifecycleStatus.allowed_transitions()`` allows
    both ``ACTIVE -> ARCHIVED`` (skips ``DONE``) and ``ARCHIVED -> ACTIVE``
    (moves backwards).

    Args:
        exc: The caught transition failure.

    Returns:
        The allowed target values (each member's own ``.value``) -- an empty
        ``frozenset`` when the current state is terminal -- or ``None`` when
        ``exc.entity_type`` names neither enum, which this function cannot
        describe without guessing.

    """
    if exc.entity_type == "LifecycleStatus":
        current_lifecycle = LifecycleStatus(exc.current_state)
        return frozenset(target.value for target in current_lifecycle.allowed_transitions())
    if exc.entity_type == "ActionStatus":
        current_action = ActionStatus(exc.current_state)
        return frozenset(target.value for target in current_action.allowed_transitions())
    return None


def _invalid_transition_message(exc: InvalidTransitionError) -> str:
    """Build the client-facing message for an illegal state-machine transition.

    Names the move in plain terms and, instead of restating a fixed chain,
    states the targets actually allowed from the caller's current state --
    so the message can never assert a rule ``allowed_transitions()``
    contradicts, for any state, and does not go stale if that rule changes.
    See :func:`_allowed_transition_values` for why a fixed chain would be
    wrong.

    Args:
        exc: The caught transition failure.

    Returns:
        The message to pass to :class:`ToolError`.

    """
    label = _TRANSITION_ENTITY_LABELS.get(exc.entity_type, "status")
    msg = (
        f"Cannot change {label} from {exc.current_state} to {exc.target_state}: "
        "that transition is not allowed."
    )
    allowed = _allowed_transition_values(exc)
    if allowed:
        targets = ", ".join(sorted(allowed))
        msg += f" From {exc.current_state}, the allowed transitions are: {targets}."
    elif allowed is not None:
        msg += f" {exc.current_state} is a terminal state: no transition out of it is allowed."
    return msg


# C901 (mccabe complexity), PLR0912 (branch count), and PLR0915 (statement
# count) are all waived here, and for the same reason: this function is a flat
# translation table, not branching logic. Its "branches" are one ``except``
# clause per recognised typed failure, each mapping that failure to a curated,
# client-facing message — typically a message literal and a ``raise``, so the
# statement count grows in step with the branch count. Both therefore grow by
# one (branches) or a handful (statements) every time a new failure mode is
# given a curated message — which is the function working as intended, not
# accruing complexity. A test in ``test_errors.py`` walks engrava's own public
# exception types against this table and fails when one is neither mapped here
# nor explicitly excused, so all three counts are expected to keep growing as
# that surface does; widen this suppression's rationale again rather than
# deleting it when they do.
#
# Several branches carry a *second* level of branching: some because the
# failure they translate is not a distinct engrava type, so there is nothing
# else to ``except`` on, others because one type has more than one message
# (``VectorDimensionMismatchError``, ``CorruptRecordError``). Two examples:
#   * ``sqlite3.IntegrityError`` covers two different constraints on the same
#     table (the caller-visible duplicate-edge UNIQUE and the ``edge_id``
#     PRIMARY KEY) that share one exception class; telling them apart is the
#     branch's job, not a sign it should be two branches.
#   * The plain ``ValueError`` branch covers three of engrava's own untyped
#     failures (a duplicate ``thought_id``, a self-edge, oversized edge
#     metadata) that the store raises as bare ``ValueError`` rather than a
#     dedicated type; dispatching on the message prefix is the only
#     discriminator available, and anything that matches none of the
#     prefixes is re-raised unchanged so a
#     future, unrelated ``ValueError`` is never silently swallowed here.
#
# The table stays one function rather than helpers or a dict-based lookup: that
# would scatter the error contract that the tests pin, and it does not fit the
# shape of the code. Several branches read attributes off
# the specific exception they caught (``thought_id``, ``referenced_id``,
# ``current_state`` / ``target_state``) rather than formatting a fixed string,
# and the ``sqlite3.IntegrityError`` branch deliberately re-raises anything that
# is not a recognised constraint violation so it is never silently masked. A
# lookup table would express neither, fragmenting one mechanism into two.
#: The kind of record a write tool changes. A tool names it to ``_tool_errors`` so a
#: message that tells the caller to read the record back names the right reader.
EntityKind = Literal["thought", "edge", "action"]


#: For each kind of record, what the caller reads it back with.
_READERS: dict[EntityKind, str] = {
    "thought": "get_thought",
    "edge": "get_edges or list_edges",
    "action": "get_actions",
}


#: The kind of record a ``StaleDataError`` is about, by the ``entity_type`` engrava
#: raises it with.
_STALE_ENTITIES: dict[str, EntityKind] = {
    "ThoughtRecord": "thought",
    "EdgeRecord": "edge",
    "ActionRecord": "action",
}


def _stale_data_message(exc: StaleDataError) -> str:
    """Build the client-facing message for a write that lost the concurrency guard.

    The wording names the kind of record from ``exc.entity_type`` and points to the
    reader that fits it. A type this module does not know gets a neutral message,
    never a guess. The internal ``entity_type`` string itself is not echoed.

    Args:
        exc: The caught failure.

    Returns:
        The message text.

    """
    kind = _STALE_ENTITIES.get(exc.entity_type)
    if kind is None:
        return (
            f"Could not update the record {exc.entity_id!r}: it was changed (or deleted) "
            "by another write since it was last read, so nothing was applied. Read it "
            "again and retry the update with the current values."
        )
    return (
        f"Could not update {kind} {exc.entity_id!r}: it was changed (or deleted) by "
        "another write since it was last read, so nothing was applied. Fetch it again "
        f"with {_READERS[kind]} and retry the update with the current values."
    )


def _lock_timeout_message(entity: EntityKind | None) -> str:
    """Build the client-facing message for a write that timed out waiting for the store.

    Args:
        entity: The kind of record the tool changes, which names the reader the
            message points to; ``None`` keeps the general wording.

    Returns:
        The message text.

    """
    reader = "get_thought or search_memory" if entity is None else _READERS[entity]
    subject = "thought" if entity is None else entity
    return (
        "The memory store was held by a long-running write, and this "
        "request timed out waiting for it. Wait a while, then retry. If "
        "you are not sure whether the request was applied, read the "
        f"affected {subject} back first ({reader}) "
        "before repeating it."
    )


@asynccontextmanager
async def _tool_errors(  # noqa: C901, PLR0912, PLR0915
    *, entity: EntityKind | None = None
) -> AsyncIterator[None]:
    """Translate known typed failures into clean, actionable MCP errors.

    Wraps the body of a tool handler so that the typed exceptions raised by
    the store, the MindQL parser, and this module's own consumer-policy
    guard surface to the client as a :class:`ToolError` carrying a curated,
    agent-facing message instead of an internal exception.  MCPServer reports
    a :class:`ToolError` to the client with ``isError`` set and the message
    as text, so the client receives an actionable hint rather than a raw
    traceback or an internal class name.

    This is *presentation only*: it adds no new capability and relaxes no
    guard.  Each branch re-raises an existing failure with a better message;
    the ``UnsupportedQueryError`` branch in particular preserves the
    ``FIND``-only contract verbatim and never suggests that raw SQL is
    runnable over the wire.  Conditions this module does not recognise are
    left to propagate unchanged.

    The messages name only the documented configuration *environment
    variables* (never a filesystem path), carry no stack frames, and expose
    no internal symbol names, so a misuse reply leaks nothing about the
    deployment. In particular, a database constraint violation (a duplicate
    ``link_thoughts`` edge or a colliding caller-supplied ``edge_id``), a
    domain-model validation error, and an illegal lifecycle transition are
    mapped to curated messages here so the raw SQLite table/column names,
    Pydantic's internal model details, and the internal status-type name never
    reach the client; an unrecognised integrity error is re-raised unchanged
    rather than described. A concurrent write that lost the optimistic-
    concurrency guard (``StaleDataError``), a duplicate ``thought_id``, and
    oversized edge metadata are likewise mapped rather than left as an
    internal store message, as are a busy store (another writer, or a
    long-running write ahead of this one) and a store that has become
    unusable and needs a restart. A numeric argument that overflows SQLite's own
    bound-integer range gets a generic but honest message, since the raw
    ``OverflowError`` carries no argument name to attribute it to. A write-path
    embedding failure of ``store_thought`` under ``embeddings.auto_embed`` (a
    model, vector-size or document-prefix mismatch against what this store's
    embeddings were built with, or a provider failure under
    ``embeddings.require_embedding``) is likewise mapped, stating that the
    thought text was nonetheless stored;
    for a refused vector size the message says an embedding was refused,
    without saying it was the thought's own, since it can belong to a
    dependent reflection. A ``search_memory``
    whose configured embedding provider no longer matches what the store
    declares or holds -- a changed vector size, or a changed query prefix on
    an asymmetric model -- is likewise mapped rather than left as an internal
    store message; both are read-path, configuration-only conditions, so the
    messages report no result and no change rather than suggesting a retry.
    A ``store_thought`` whose configured derived-records producer rejects its
    own output (``DerivedRecordError``, over-cap or an identity collision) is
    likewise mapped, stating that the thought itself was nonetheless stored
    and only its derived record is missing. A ``store_thought`` write that
    ends with an exception this function's own chain does not otherwise
    curate -- reachable only wrapped as :class:`_ResidualWriteError`; see
    :func:`_residual_write_guard` -- gets a message that states neither
    which step raised nor whether the write took effect, because a residual
    exception may have fired either before or after the write's own commit,
    and this function cannot tell which. ``update_thought`` never reaches
    this chain for an ``Exception``: each is answered by
    :func:`_update_thought_post_write_message` (a read of the thought, or the
    damaged-record message with no read for a ``CorruptRecordError``),
    reached from :func:`_residual_write_guard` before classification through
    this chain would even begin. Cancellation is not an ``Exception`` and
    propagates. A busy ``sqlite3.OperationalError`` from
    ``store.create_thought``, ``store.create_edge``, ``store.create_action``,
    ``store.delete_thought`` or ``store.delete_edge`` never reaches this chain
    either: each is answered by a narrow guard around that one call
    (:func:`_residual_write_guard` for ``create_thought``, which also
    answers a typed ``WriteContentionError`` the same way; :func:`_busy_guard`,
    shared, for ``create_edge``, ``create_action`` and ``delete_edge``;
    :func:`_delete_thought_guard` for ``delete_thought``, which also answers a non-busy
    ``sqlite3.IntegrityError`` -- a database constraint or an installed
    trigger vetoing the delete -- and any other unrecognised failure)
    before classification would begin, because ``create_thought``'s commit
    is followed by steps that can still write, while the other four's
    commits are not, and a chain-level branch here could only give all of
    them the same answer. ``delete_thought`` is the one exception: a typed
    error this chain curates from ``store.delete_thought`` (for example
    ``WriteContentionError``, which has its own branch just below, or
    ``WriteLockTimeoutError``, which has another) reaches that branch through
    :func:`_delete_thought_guard`'s own classify-once dispatch
    (:func:`_raise_delete_thought_residual`), which keeps the branch's own
    accurate message instead of the generic read-back text -- see
    ``TestDeleteThoughtKeepsCuratedTypedErrors`` for the test exercising that
    route. ``update_thought``'s native failures never reach this chain: they
    are answered by its own guard. A typed error that arrives through
    ``store.create_thought`` does reach its branch, because
    :func:`_residual_write_guard` classifies it through this chain -- a
    provider's own ``ThoughtNotFoundError``, ``InvalidTransitionError``,
    ``StaleDataError`` or ``WriteLockTimeoutError`` after the thought was
    stored, for example. A test can also raise through this function directly.

    Args:
        entity: The kind of record a write tool changes. It names the reader in the
            message for a write that timed out waiting for the store. ``None``, the
            default, keeps the general wording.

    Yields:
        ``None``; the caller runs the guarded tool body inside the ``with``.

    Raises:
        ToolError: With an actionable message when a recognised typed
            failure occurs while the body runs.

    """
    try:
        yield
    except StoreNotReadyError as exc:
        msg = (
            "The engrava memory store is not available yet. Start the server "
            "with a store configured: set ENGRAVA_DB_PATH to a database file, "
            "or point ENGRAVA_MCP_CONFIG at an engrava.yaml that names one."
        )
        raise ToolError(msg) from exc
    except UnsupportedQueryError as exc:
        # The exception text already states the FIND-only contract and shows
        # a valid FIND example; echoing it keeps the guard's wording intact
        # and never invites raw SQL.
        raise ToolError(str(exc)) from exc
    except EmbeddingQueryNotSupportedError as exc:
        # A FIND targeting the embeddings table. The exception text already
        # states why (raw vector bytes have no JSON representation) and what
        # to query instead; echoing it keeps that wording in one place.
        raise ToolError(str(exc)) from exc
    except EmbeddingModelMismatchError as exc:
        # store_thought with embeddings.auto_embed on: engrava verifies the
        # embedding identity on every embedding write (never on startup --
        # nothing on this server's own startup path checks the model).
        # update_thought failures are answered by its read-back and do not
        # reach this branch. The thought row itself is already committed by
        # the time this can fire (create_thought commits before auto-embed
        # ever runs -- see _on_auto_embed_failure's own docstring), so only
        # the embedding write is what failed. The check
        # compares the embedding metadata this store already has on record
        # (model name, vector size, and document-prefix fingerprint) against
        # what the configured provider produces now, and raises on any
        # difference -- the raw values are the store's own internal
        # bookkeeping, not something the caller supplied, and the check does
        # not distinguish what produced the difference, so neither is echoed
        # or guessed at here.
        msg = (
            "The thought was stored, but its embedding could not be written: "
            "this store's existing embeddings were built with a different "
            "model, vector size, or document prefix than the embedding "
            "provider now configured for this server produces. Semantic "
            "search (search_memory) will not find this thought, and every "
            "future write's auto-embed will fail the same way until the "
            "mismatch is fixed. Retrying will not help -- the embedding "
            "configuration needs to be corrected (or restored), or a "
            "matching database used, by whoever operates this server."
        )
        raise ToolError(msg) from exc
    except EmbeddingGenerationError as exc:
        # store_thought with embeddings.auto_embed on: engrava converts a
        # provider failure to this type when embeddings.require_embedding is
        # on, and a provider can also raise it itself with that setting off
        # (update_thought failures are answered by its read-back and do not
        # reach this branch). This
        # type's own message embeds str() of the provider's original
        # exception verbatim (see its __init__), which may carry
        # provider-internal detail, so it is never echoed here. The thought
        # row is already committed by the time this can fire (create_thought
        # commits before auto-embed ever runs), so require_embedding's
        # fail-fast does not undo the write -- only the new thought's
        # embedding is missing. (An update that fails this way keeps its
        # earlier vector; that case is answered by the read-back.)
        msg = (
            "The thought was stored, but its embedding could not be "
            "generated (this server requires embeddings -- "
            "embeddings.require_embedding is enabled). Semantic search "
            "(search_memory) will not find this thought until it is "
            "re-embedded -- update its essence or content again once the "
            "provider issue is resolved, to trigger a fresh embed attempt, "
            "or report the failure to whoever operates this server."
        )
        raise ToolError(msg) from exc
    except VectorDimensionMismatchError as exc:
        # Two different failures share this type, told apart by thought_id:
        # a vector refused while being stored for a thought (thought_id set),
        # and a query vector refused while searching (thought_id None).
        if exc.thought_id is not None:
            # store_thought with embeddings.auto_embed on: the provider produced a
            # vector whose length differs from the size this store declares. The
            # thought row is already committed by the time auto-embed runs. The
            # message says only that an embedding was refused for its size: the
            # refused vector can be another thought's (a reflection re-binding
            # after a write), and a provider can fail once, so nothing is said
            # about which embedding or about later writes.
            # The raw sizes and the thought's id are not echoed: the sizes are
            # the store's and the provider's own numbers.
            msg = f"The thought was stored. {_WIDTH_REFUSED_SENTENCE}"
            raise ToolError(msg) from exc
        # search_hybrid gathers its lexical (FTS5) arm before its vector arm,
        # so whenever FTS5 is available and query_text is non-empty (the
        # common case) a real keyword pass over the corpus has already run
        # by the time this fires from the vector arm -- its results are just
        # discarded, never fused or returned, because the call raises before
        # fusion. The message must not claim nothing was searched; only that
        # no result reached the caller and the store itself was not written
        # to. The raw dimension integers are the store's and the provider's
        # own numbers, not anything a caller can act on, so they are not
        # echoed; retrying cannot help, since the mismatch depends only on
        # server configuration, never on tool arguments.
        msg = (
            "search_memory could not run: the configured embedding provider "
            "produces vectors of a different size than the ones already "
            "stored in this memory. No result was returned, and nothing was "
            "changed. Retrying will not help -- the embedding configuration "
            "needs to be corrected (or restored) by whoever operates this "
            "server."
        )
        raise ToolError(msg) from exc
    except EmbeddingQueryPrefixMismatchError as exc:
        # search_memory embeds the query text with the configured provider's
        # active query prefix before searching; this fires only for an
        # asymmetric embedding model whose active query prefix no longer
        # pairs with the one this store's vectors were embedded to pair
        # with -- typically because the engrava.yaml was pointed at a
        # different prefix configuration after the store already had
        # vectors. This is a read path: nothing was written. Neither prefix
        # is a tool argument, so retrying the same search cannot help; only
        # correcting the server's embedding configuration can.
        msg = (
            "search_memory could not run: the configured embedding "
            "provider's active query prefix no longer matches the one this "
            "memory's stored vectors were embedded to pair with. Nothing "
            "was searched or changed. Retrying will not help -- the "
            "embedding configuration needs to be corrected (or restored) by "
            "whoever operates this server."
        )
        raise ToolError(msg) from exc
    except OutOfRangeBoundError as exc:
        # A numeric bound outside its accepted domain. The message names only
        # the caller's own argument, its value, and the accepted range — no
        # internal symbols — so echoing it is safe and directly actionable.
        raise ToolError(str(exc)) from exc
    except OverflowError as exc:
        # A wire-supplied integer that reached a SQLite bind call outside
        # SQLite's own signed-64-bit range. This should be unreachable in
        # practice, because every SQLite-bound integer parameter is
        # constrained at the wire (see PageOffset / CycleFilterBound) — this
        # branch is defense in depth for any such parameter not yet
        # constrained. The raw OverflowError carries no argument name
        # or value, only "Python int too large to convert to SQLite INTEGER",
        # so the message here is necessarily generic rather than naming a
        # specific cause it cannot know.
        msg = (
            "A numeric argument is too large for the store to accept. The "
            f"accepted range is {SQLITE_MIN_BOUND_INT} to "
            f"{SQLITE_MAX_BOUND_INT}. Use a smaller value."
        )
        raise ToolError(msg) from exc
    except MindQLParseError as exc:
        # Do NOT echo the parser's raw message: for an unrecognised verb the
        # parser names the full MindQL command set ("Expected FIND, COUNT,
        # SELECT, or extension command"), which would leak commands the MCP
        # surface deliberately does not expose. query_memory accepts only
        # FIND, so the client-facing message states that and shows a valid
        # FIND example — never the parser's command list.
        msg = (
            "query_memory accepts only FIND queries and the query could not "
            f"be parsed as one. Use the FIND command, for example: {FIND_QUERY_EXAMPLE}"
        )
        raise ToolError(msg) from exc
    except MalformedFindError as exc:
        # See MalformedFindError's docstring: query_memory_impl classifies
        # the command verb itself, before calling parse(), so a
        # MindQLParseError wrapped in this type is guaranteed to be about a
        # FIND's own content and never the unrecognised-verb message.
        raise ToolError(str(exc)) from exc
    except UnexecutableQueryError as exc:
        # Raised by query_memory_impl only after the query already parsed as
        # FIND, so by construction it cannot name another MindQL command.
        # Its message names only the query's own content (a column, a table,
        # a value) and is safe to echo verbatim — unlike the MindQLParseError
        # branch above, which stays generic because it also covers the
        # unrecognised-verb case.
        raise ToolError(str(exc)) from exc
    except ThoughtNotFoundError as exc:
        msg = (
            f"No thought exists with id {exc.thought_id!r}. Check the "
            "identifier, or use search_memory or list_memory to find it."
        )
        raise ToolError(msg) from exc
    except ActionNotFoundError as exc:
        # update_action of an id that names no action. Not a ValueError, unlike
        # EdgeNotFoundError, so its place in this chain does not matter. Only the
        # action tools word it: a configured thought hook can raise it too, and for
        # every other tool it propagates as it did before this branch existed.
        if entity != "action":
            raise
        msg = (
            f"No action has the action_id {exc.action_id!r}. Find a thought's actions "
            "with get_actions."
        )
        raise ToolError(msg) from exc
    except StaleDataError as exc:
        # update_thought guards its write with the thought's revision at
        # the moment it was read; a zero-row match means another writer
        # changed (or deleted) the row in between, and nothing of this update
        # was applied. entity_type ("ThoughtRecord", "EdgeRecord" or
        # "ActionRecord") is an internal class name and is deliberately not
        # echoed: _stale_data_message turns it into the kind of record and the
        # reader that fits it (invalidate_edge's own write raises it for an edge).
        # update_thought's own guard answers its Exception failures (other than
        # CorruptRecordError, which gets the damaged-record message) from a
        # read-back before this chain ever runs. This branch is reached by a
        # StaleDataError that arrives through store.create_thought (a provider
        # can raise any type after the thought is stored), and by a direct raise
        # through this function (a test exercising the branch in isolation).
        raise ToolError(_stale_data_message(exc)) from exc
    except InvalidTransitionError as exc:
        # An illegal lifecycle change on update_thought (the wire status is
        # coerced to the enum, so the state-machine guard fires) -- and an
        # illegal action-status change on update_action:
        # entity_type tells _invalid_transition_message which enum's own
        # allowed_transitions() to consult. The raw message names the
        # internal status type; the curated one names the move in plain
        # user terms and the targets actually allowed, never a fixed chain.
        # The state values are the public status names (e.g.
        # CREATED/ACTIVE/DONE/ARCHIVED), not internal symbols. update_thought's
        # own call path answers earlier, from a read-back whose detail
        # sentence for this type is this same rule (_mismatch_detail). This
        # branch is reached by an InvalidTransitionError that arrives through
        # store.create_thought (a provider can raise any type after the thought
        # is stored), by update_action (engrava refuses the move before any write
        # and runs nothing after its commit, so no read-back is needed), and by a
        # direct raise through this function.
        raise ToolError(_invalid_transition_message(exc)) from exc
    except WriteContentionError as exc:
        # Another connection or process holds the database's write lock past
        # SQLite's own busy wait. store_thought and update_thought never reach
        # this branch from their own call paths: store.create_thought's
        # contention (busy or this typed error) is intercepted earlier by
        # _residual_write_guard's conservative read-back (store_thought has
        # later steps that can still write, so this branch's unconditional
        # "nothing was written" claim would not hold for it), and every
        # store.update_thought Exception is answered by
        # _update_thought_post_write_message (a CorruptRecordError by the
        # damaged-record message) before classification through this chain
        # begins -- update_thought has such steps too: post-commit
        # auto-embedding can pass a provider's own WriteContentionError through
        # unchanged (require_embedding converts only an ordinary failure of the
        # guarded embedding call; a CorruptRecordError and a model_name failure
        # are not converted). The other write tools (link_thoughts, store_action,
        # update_action, delete_edge, delete_thought) can reach it. The
        # branch is also required by the sweep in test_errors.py, which wants
        # every public engrava exception type mapped, independent of what
        # currently reaches it.
        # It does not echo the operation name or attempt count, and it does
        # not retry here: the busy wait has already been spent, and a
        # further server-side retry could push a blocked call past the
        # client's own timeout.
        msg = (
            "The memory store is busy: another writer is holding the same "
            "database, so this write could not start in time. Nothing was "
            "changed, and retrying the call is safe. Pause briefly, then retry."
        )
        raise ToolError(msg) from exc
    except WriteLockTimeoutError as exc:
        # A write ahead of this one held the store past the bound. Unlike
        # WriteContentionError, the library does not promise the timed-out call
        # left nothing behind, so the message must not say "nothing was changed"
        # and instead points the caller at reading the thought back. The bound
        # itself is internal and is not echoed. The tool names the kind of record
        # it changes (entity), which decides the reader the message points to.
        raise ToolError(_lock_timeout_message(entity)) from exc
    except ConnectionQuarantinedError as exc:
        # Terminal for this server's store: every later operation fails fast
        # with the same error, so retrying can never help. The library's reason
        # text is diagnostic for the operator and is not echoed to the client.
        msg = (
            "This server's memory store is in an unusable state, and every "
            "request that needs it will fail until the server is restarted. "
            "Retrying will not help. Report this to whoever operates the server."
        )
        raise ToolError(msg) from exc
    except DerivedRecordError as exc:
        # store_thought only, reachable only when the engrava.yaml this
        # server is pointed at turns on derived records with a hooks class
        # and sets the failure policy to raise (the default -- log --
        # never raises through this path at all). One message covers all
        # three reasons this type carries (an over-cap producer return, a
        # derived record's identity colliding with its own source thought,
        # or colliding with an unrelated pre-existing thought) rather than
        # three different ones: none is actionable differently by the
        # caller, and what all three share -- the thought itself is
        # durably stored (derivation dispatches only after the source
        # thought's own commit), only its derived record is not -- is what
        # the client needs to know. The library's own message differs per
        # reason and names only its internal mechanism (e.g.
        # "[source=...] derived record identity collides with..."), so it
        # is not echoed.
        msg = (
            "The thought itself was stored successfully, but a derived "
            "record could not be produced for it: the derived-records "
            "producer this server is configured with either returned more "
            "records than the configured limit, or produced one whose "
            "identity collided with an existing thought. This is a "
            "property of the server's derived-records configuration, not "
            "of the fields you supplied -- report it to whoever operates "
            "the server."
        )
        raise ToolError(msg) from exc
    except CorruptRecordError as exc:
        # A stored record or value engrava could not decode. The message is
        # chosen by record_kind alone. Neither the record's id, nor the
        # undecodable columns, nor the decoding failures' type names are
        # echoed: engrava's own message leaves out the undecodable payload,
        # and this server also keeps the record's id, the columns and the type
        # names out of the wire. The message makes no claim about what else the
        # call did: a search may already have staged access counts before
        # hydration met the undecodable row.
        raise ToolError(_damaged_record_message(exc.record_kind)) from exc
    except _ResidualWriteError as exc:
        # store_thought only -- see the class docstring for why
        # update_thought never reaches this branch.
        # The write ended with an exception _residual_write_guard's
        # classification (running it once through this function's own
        # chain) did not curate -- an unnamed type, a named type no branch
        # above recognises, a failure raised while classifying it, or a
        # ToolError the guarded call raised itself. It may have fired
        # before the write's own commit (an error on the thought row's own
        # INSERT or its journal append) or after it (the steps that follow the
        # commit) -- this
        # function cannot tell which, so the message never states whether
        # the write took effect, and never names which step raised.
        # exc.thought_id is the id the write attempted -- the caller's own,
        # or the one this server generated -- not an internal value, so it
        # is safe to hand back as the id to check. exc.deduplicate only
        # changes what checking that id back can prove.
        if exc.deduplicate:
            msg = (
                f"store_thought for {exc.thought_id!r} (deduplicate=True) "
                "ended with an error this server does not recognise, so "
                "whether the thought was stored could not be confirmed. "
                "With deduplicate=True the call may have matched an "
                f"existing thought with identical content instead of "
                f"storing a new one, so reading {exc.thought_id!r} back "
                "with get_thought cannot settle what happened: finding it "
                "shows a thought with that id exists, not that this call "
                "stored it. The error may originate in engrava itself, or "
                "in an extension this server's engrava.yaml configures -- "
                "this server cannot tell which from here."
            )
        else:
            msg = (
                f"store_thought for {exc.thought_id!r} ended with an error "
                "this server does not recognise, so whether the thought was "
                "stored could not be confirmed. Read it back with "
                "get_thought before retrying -- a blind retry can store a "
                "second copy. The error may originate in engrava itself, or "
                "in an extension this server's engrava.yaml configures -- "
                "this server cannot tell which from here."
            )
        raise ToolError(msg) from exc
    except ReferentialIntegrityError as exc:
        msg = (
            f"Cannot link thoughts: no thought exists with id "
            f"{exc.referenced_id!r}. Create that thought first, or correct "
            "the identifier."
        )
        raise ToolError(msg) from exc
    except (InvalidFilterError, InvalidFilterPathError) as exc:
        # A malformed ``metadata_equals`` / ``metadata_in`` filter on list_edges.
        # The raw messages spell out the internal JSONPath grammar (the accepted
        # regex and ``$.key`` examples) or name a rejected engrava internal
        # value shape; neither may reach the client. State the filter contract
        # in plain terms — simple field names as keys, JSON scalars as values —
        # without echoing the grammar.
        msg = (
            "The metadata filter is invalid. Use simple field names as keys "
            "(for example 'session_id' or 'topic') and JSON scalars — a string, "
            "number, or boolean — as values. Nested paths and structured values "
            "are not accepted here."
        )
        raise ToolError(msg) from exc
    except InvalidRecencyArgumentError as exc:
        # An unparseable ``recency_now`` on search_memory. The raw message echoes
        # the rejected value with engrava's own phrasing; surface a clean, format
        # -only hint instead.
        msg = "recency_now must be an ISO-8601 timestamp, for example '2026-07-20T14:30:00Z'."
        raise ToolError(msg) from exc
    except ValidationError as exc:
        # A field value rejected by the domain model (e.g. an essence below the
        # minimum length, or a value outside an enum). Pydantic's own message
        # names the internal model class and links errors.pydantic.dev, so it
        # must NOT be echoed; surface the offending field names only.
        fields = ", ".join(
            ".".join(str(part) for part in err.get("loc", ())) for err in exc.errors()
        )
        detail = f" (check: {fields})" if fields else ""
        msg = (
            f"One or more fields are invalid{detail}. Correct the value(s) and "
            "retry — see the tool's argument descriptions for the accepted "
            "types and ranges."
        )
        raise ToolError(msg) from exc
    except EdgeNotFoundError as exc:
        # invalidate_edge of an id that names no edge. A ValueError subclass, so this
        # sits above the bare ValueError branch below.
        msg = (
            f"No edge has id {exc.edge_id!r}. Check the identifier, or find it with "
            "get_edges or list_edges."
        )
        raise ToolError(msg) from exc
    except ValueError as exc:
        # Three of engrava's own failure modes reach this surface as a bare
        # ValueError rather than a dedicated type, so a message prefix is the
        # only discriminator available. This branch MUST stay below every
        # ValueError *subclass* branch above (UnsupportedQueryError,
        # EmbeddingQueryNotSupportedError, OutOfRangeBoundError,
        # MalformedFindError, UnexecutableQueryError, EdgeNotFoundError,
        # ValidationError) —
        # except clauses are tried in order, so if this one moved above them
        # it would catch their instances too and silently re-raise them
        # unmapped below, masking every one of those curated messages.
        text = str(exc)
        if text.startswith("Thought already exists: "):
            # store_thought with an explicit, colliding thought_id.
            duplicate_id = text.removeprefix("Thought already exists: ")
            msg = (
                f"A thought with id {duplicate_id!r} already exists. Use a "
                "different thought_id, omit it to have one generated "
                "automatically, or pass deduplicate=True to reuse a matching "
                "thought instead of failing."
            )
            raise ToolError(msg) from exc
        if text.startswith("An edge cannot connect a thought to itself: "):
            # link_thoughts with the same thought as both endpoints. engrava's
            # own message repeats the id the caller supplied; the curated one
            # states the rule and that nothing was written.
            msg = (
                "A thought cannot be linked to itself: from_thought_id and "
                "to_thought_id must name two different thoughts. Nothing was "
                "written."
            )
            raise ToolError(msg) from exc
        if text.startswith("metadata serialized size ") and entity == "thought":
            # store_thought metadata over the same limit: the message names the
            # thought's metadata, and the advice to keep a bulk payload in content
            # is true for a thought.
            raise ToolError(_thought_metadata_too_large_message(text)) from exc
        if text.startswith("metadata serialized size "):
            # link_thoughts metadata over engrava's serialized-size limit. The
            # store's own message also suggests moving the payload into
            # `content` — that advice is for thought metadata; this path is
            # edge-only, so the curated message stays edge-specific instead.
            match = _METADATA_SIZE_PATTERN.search(text)
            if match:
                size, maximum = match.group(1), match.group(2)
                msg = (
                    f"Edge metadata is too large: {size} bytes were supplied, "
                    f"but the maximum is {maximum} bytes. Store less data in "
                    "metadata, or keep the bulk of it in your own system and "
                    "store only a reference (e.g. an id) here."
                )
            else:
                msg = (
                    "Edge metadata is too large for the store's size limit. "
                    "Store less data in metadata, or keep the bulk of it in "
                    "your own system and store only a reference (e.g. an id) "
                    "here."
                )
            raise ToolError(msg) from exc
        raise
    except DuplicateEdgeError as exc:
        # The store's typed duplicate-edge signal from link_thoughts. Its own
        # message spells out the endpoints in engrava's phrasing, which is the
        # store's to change at will — so it is mapped to our curated wording
        # rather than forwarded, keeping this path indistinguishable from the
        # raw-constraint one below.
        raise ToolError(DUPLICATE_EDGE_MESSAGE) from exc
    except sqlite3.IntegrityError as exc:
        # A constraint violation from the database. The raw message names the
        # internal table and columns, which must not reach the client. Two
        # reachable cases share this exception class and must not share a
        # message: the (from, to, type) UNIQUE constraint from link_thoughts
        # (DUPLICATE_EDGE_MESSAGE), and a caller-supplied edge_id colliding
        # with the edge table's PRIMARY KEY (EDGE_ID_COLLISION_MESSAGE) — a
        # PRIMARY KEY is implemented as a UNIQUE index internally, so both
        # raise the same exception class with "UNIQUE" in the text, and
        # attributing the second to the first would name a cause the message
        # cannot know and suggest a repair (change the edge type) that does
        # not apply. Prefer sqlite_errorcode, the extended result code the
        # sqlite3 driver attaches when it raises this itself (Python 3.11+):
        # it distinguishes SQLITE_CONSTRAINT_PRIMARYKEY (1555) from
        # SQLITE_CONSTRAINT_UNIQUE (2067) without depending on message text at
        # all. That attribute is unset on an exception built by hand rather
        # than raised by the driver (e.g. a test double), so the column name
        # in the text is the fallback — "edge.edge_id" names only the single-
        # column PRIMARY KEY, never the three-column UNIQUE constraint.
        text = str(exc)
        if entity == "action":
            # The wording below is about edges. store_action's own guard has already
            # worded the two refusals an action can meet; any other integrity error
            # reaches the caller unchanged.
            raise
        if "UNIQUE" not in text:
            raise
        errorcode = getattr(exc, "sqlite_errorcode", None)
        if errorcode == _SQLITE_CONSTRAINT_PRIMARYKEY or "edge.edge_id" in text:
            raise ToolError(EDGE_ID_COLLISION_MESSAGE) from exc
        raise ToolError(DUPLICATE_EDGE_MESSAGE) from exc
