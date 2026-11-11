"""Curated exceptions and the translation of typed engrava/MindQL failures into MCP errors."""

from __future__ import annotations

import re
import sqlite3
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Literal

from engrava import (
    ActionStatus,
    ConnectionQuarantinedError,
    CorruptRecordError,
    DerivedRecordError,
    DuplicateEdgeError,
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
)
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS
from pydantic import ValidationError

from engrava_mcp.constants import FIND_QUERY_EXAMPLE, SQLITE_MAX_BOUND_INT, SQLITE_MIN_BOUND_INT

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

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
    JSON — bytes have no JSON representation, so a successful, in-range query
    against this table cannot be returned at all; without this guard it fails
    only after ``query_memory_impl`` has already returned, deep inside
    MCPServer's own response serialisation, as a raw, unmapped ``TypeError``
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


#: ``sqlite3.IntegrityError.sqlite_errorcode`` value for a PRIMARY KEY
#: violation (``SQLITE_CONSTRAINT_PRIMARYKEY``).  Used in :func:`_tool_errors`
#: to distinguish an ``edge_id`` collision from the edge table's other UNIQUE
#: constraint without depending on message text; see that branch for why the
#: text is also checked as a fallback.
_SQLITE_CONSTRAINT_PRIMARYKEY = 1555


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


@asynccontextmanager
async def _busy_guard(message: str) -> AsyncIterator[None]:
    """Map a busy ``sqlite3.OperationalError`` from one store call to a curated ``ToolError``.

    Shared by :func:`link_thoughts_impl` (around ``store.create_edge``),
    :func:`delete_thought_impl` (around ``store.delete_thought``) and
    :func:`delete_edge_impl` (around ``store.delete_edge``) -- one guard,
    parameterised by *message*, rather than three copies. The ``with`` wraps
    that single store call only, never the surrounding tool body, so a
    failure in this module's own argument handling is never mistaken for a
    store failure.

    Each of the three guarded calls, when it opens its own transaction,
    takes the write lock (``BEGIN IMMEDIATE``) before its database reads
    and writes. A failure in its write unit (the write and its journal
    append -- and, for ``delete_thought``, the vector purge) or in its
    commit is rolled back, or the connection quarantined if that rollback
    itself fails, and nothing is written after the commit. And a plain
    ``ROLLBACK`` cannot report ``SQLITE_BUSY``. So a busy error from any
    of the three calls means that call's own write did not happen, and
    retrying is safe.

    Args:
        message: The client-facing text to raise when the guarded call fails
            with a busy error -- :data:`_LINK_THOUGHTS_BUSY_MESSAGE` for
            ``create_edge``, :data:`_DELETE_BUSY_MESSAGE` for the two delete
            calls.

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


class _ResidualWriteError(Exception):
    """Wraps a write-path exception :func:`_tool_errors`'s own chain does not curate.

    :func:`_residual_write_guard` wraps both ``store.create_thought`` (in
    :func:`store_thought_impl`) and ``store.update_thought`` (in
    :func:`update_thought_impl`) -- one guard, phase-agnostic: nothing here
    distinguishes which of a call's several post-commit steps raised, or
    whether the exception fired before the write's own commit or after it.
    "Residual" is defined by what :func:`_tool_errors`'s own chain does with
    the exception, not by a hand-maintained list of types: the chain re-raised
    it unchanged (its type is unnamed, or it is a named type no branch
    curates -- a bare ``ValueError`` matching neither recognised prefix, an
    unrecognised ``sqlite3.IntegrityError``, an unbranched
    :class:`~engrava.EngravaError` subclass), or classifying it raised
    something new (an extension's ``__str__`` that itself raises, say), or the
    guarded call raised a :class:`ToolError` itself, which the chain has no
    branch for and so passes through unchanged. See
    :func:`_residual_write_guard` for how that is decided. A busy
    ``sqlite3.OperationalError`` from ``store.create_thought`` is a known
    category, not a residual one: :func:`_residual_write_guard` recognises
    and answers it before this classification ever runs, so it never becomes
    a :class:`_ResidualWriteError`.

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
        tool: Which tool's write raised -- ``"store_thought"`` or
            ``"update_thought"`` -- so :func:`_tool_errors` states the right
            fact (stored, or applied) as unconfirmed.
        thought_id: The identifier the write attempted: the caller-supplied
            or server-generated id for ``store_thought``, or the caller's own
            id for ``update_thought``. Not an internal value, so it is safe
            to hand back as the id to check.
        deduplicate: The ``store_thought`` call's own ``deduplicate`` value.
            Unused for ``update_thought``, which has no such argument: the
            asymmetry in what reading ``thought_id`` back can prove applies
            only to ``store_thought``.

    """

    def __init__(
        self,
        *,
        tool: Literal["store_thought", "update_thought"],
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
    """Build the client-facing message for a busy ``create_thought``.

    Unlike ``create_edge`` (:data:`_LINK_THOUGHTS_BUSY_MESSAGE`),
    ``create_thought``'s commit is followed by several steps that can each
    still raise (auto-embed, hygiene cleanup, the configured hooks class,
    derived-record dispatch), so a busy error here establishes nothing about
    whether the thought was stored: it can come from before that commit or
    from any of those later steps. This reads the attempted id back once,
    with :meth:`~engrava.SqliteEngravaCore.get_thought`, and reports only
    what that one read found -- never what this call did, and never a
    durability or retry-safety claim the read cannot support: a present
    thought could equally be a pre-existing one this call never touched, and
    a read-then-report is a snapshot, not proof of what a retry would do.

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


@asynccontextmanager
async def _residual_write_guard(
    *,
    store: SqliteEngravaCore,
    tool: Literal["store_thought", "update_thought"],
    thought_id: str,
    deduplicate: bool = False,
) -> AsyncIterator[None]:
    """Classify a write failure once, and wrap it only if nothing curates it.

    Wraps only the ``store.create_thought`` / ``store.update_thought`` call
    itself -- not :func:`_tool_errors`'s own ``try`` block, which also covers
    this module's own argument handling and would turn a genuine bug in this
    server's own code into a misleading write-failure message.

    A busy ``sqlite3.OperationalError`` (:func:`_is_busy_error`) from
    ``store.create_thought`` is handled first, **before** anything reaches
    :func:`_tool_errors`'s own ordered chain: it is a known category, not an
    unrecognised one, so there is nothing to classify -- see
    :func:`_store_thought_busy_message` for why the answer still cannot say
    whether the thought was stored. A busy error from ``store.update_thought``
    is not special-cased here: engrava raises its own typed
    ``WriteContentionError`` for that path's contention (kept by
    :func:`_tool_errors`'s existing branch), and a raw busy
    ``sqlite3.OperationalError`` there falls through to the same
    classify-once handling as any other residual exception, unchanged from
    before.

    Anything else is classified with no list of its own. It runs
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
            a ``store_thought`` busy error's attempted id back -- unused for
            ``update_thought`` and for every non-busy exception.
        tool: Forwarded to :class:`_ResidualWriteError`.
        thought_id: Forwarded to :class:`_ResidualWriteError`, and -- for
            ``store_thought`` -- the id a busy error's own read-back checks.
        deduplicate: Forwarded to :class:`_ResidualWriteError`, and -- for
            ``store_thought`` -- forwarded again to
            :func:`_store_thought_busy_message`.

    Yields:
        ``None``; the caller runs the guarded store call inside the ``with``.

    Raises:
        ToolError: When ``store.create_thought`` raises a busy
            ``sqlite3.OperationalError`` (``tool="store_thought"`` only),
            carrying :func:`_store_thought_busy_message`'s text.
        _ResidualWriteError: When the guarded call raises anything else
            :func:`_tool_errors`'s own chain does not curate.

    """
    try:
        yield
    except Exception as exc:
        # raises, including a type this module has never seen; that is what
        # _ResidualWriteError exists for.
        if (
            tool == "store_thought"
            and isinstance(exc, sqlite3.OperationalError)
            and _is_busy_error(exc)
        ):
            message = await _store_thought_busy_message(store, thought_id, deduplicate=deduplicate)
            raise ToolError(message) from exc
        try:
            async with _tool_errors():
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
#: it with exactly ``"LifecycleStatus"`` or ``"ActionStatus"`` -- verified at
#: the library's own source: ``engrava.domain.models.thought.evolve``,
#: ``engrava.domain.models.action.evolve``, and
#: ``SqliteEngravaCore.restore_thought`` are its only three raise sites, and
#: all three use one of these two strings. A future release raising it for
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
    never a hand-written chain, so the answer cannot go stale the way the
    message this replaces did: it named a chain ("CREATED -> ACTIVE -> DONE
    -> ARCHIVED, never backwards or skip ahead") that
    ``LifecycleStatus.allowed_transitions()`` itself contradicts for both
    ``ACTIVE -> ARCHIVED`` (skips ``DONE``) and ``ARCHIVED -> ACTIVE`` (moves
    backwards).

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
    See :func:`_allowed_transition_values` for why the chain this replaces
    was wrong.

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
# Two branches carry a *second* level of branching, for the same underlying
# reason: the failure they translate is not a distinct engrava type, so there
# is nothing else to ``except`` on.
#   * ``sqlite3.IntegrityError`` covers two different constraints on the same
#     table (the caller-visible duplicate-edge UNIQUE and the ``edge_id``
#     PRIMARY KEY) that share one exception class; telling them apart is the
#     branch's job, not a sign it should be two branches.
#   * The plain ``ValueError`` branch covers two of engrava's own untyped
#     failures (a duplicate ``thought_id``, oversized edge metadata) that the
#     store raises as bare ``ValueError`` rather than a dedicated type;
#     dispatching on the message prefix is the only discriminator available,
#     and anything that matches neither prefix is re-raised unchanged so a
#     future, unrelated ``ValueError`` is never silently swallowed here.
#
# Splitting the table into helpers or a dict-based lookup was considered and
# rejected: it would scatter the error contract that the tests pin, and it does
# not actually fit the shape of the code. Several branches read attributes off
# the specific exception they caught (``thought_id``, ``referenced_id``,
# ``current_state`` / ``target_state``) rather than formatting a fixed string,
# and the ``sqlite3.IntegrityError`` branch deliberately re-raises anything that
# is not a recognised constraint violation so it is never silently masked. A
# lookup table would express neither, fragmenting one mechanism into two.
@asynccontextmanager
async def _tool_errors() -> AsyncIterator[None]:  # noqa: C901, PLR0912, PLR0915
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
    embedding failure under ``embeddings.auto_embed`` (a model, vector-size or
    document-prefix mismatch against what this store's embeddings were built
    with, or a provider failure under ``embeddings.require_embedding``) is
    likewise mapped, in both cases stating that the thought text was
    nonetheless stored and only its embedding is missing. A ``search_memory``
    whose configured embedding provider no longer matches what the store
    declares or holds -- a changed vector size, or a changed query prefix on
    an asymmetric model -- is likewise mapped rather than left as an internal
    store message; both are read-path, configuration-only conditions, so the
    messages report no result and no change rather than suggesting a retry.
    A ``store_thought`` whose configured derived-records producer rejects its
    own output (``DerivedRecordError``, over-cap or an identity collision) is
    likewise mapped, stating that the thought itself was nonetheless stored
    and only its derived record is missing. A ``store_thought`` or
    ``update_thought`` write that ends with an exception this function's own
    chain does not otherwise curate -- reachable only wrapped as
    :class:`_ResidualWriteError`; see :func:`_residual_write_guard` -- gets a
    message that states neither which step raised nor whether the write took
    effect, because a residual exception may have fired either before or
    after the write's own commit, and this function cannot tell which. A
    busy ``sqlite3.OperationalError`` from ``store.create_thought``,
    ``store.create_edge``, ``store.delete_thought`` or ``store.delete_edge``
    never reaches this chain at all: each is answered by a narrow guard
    around that one call (:func:`_residual_write_guard` for
    ``create_thought``; :func:`_busy_guard`, shared, for the other three)
    before classification would begin, because ``create_thought``'s commit
    is followed by steps that can still write, while the other three's
    commits are not, and a chain-level branch here could only give all of
    them the same answer.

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
        # store_thought / update_thought with embeddings.auto_embed on: fires
        # from the first embedding this store instance ever writes (never on
        # startup -- nothing on this server's own startup path checks the
        # model). The thought row itself is already committed by the time
        # this can fire (create_thought / update_thought both commit before
        # auto-embed ever runs -- see _on_auto_embed_failure's own
        # docstring), so only the embedding write is what failed. The check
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
        # store_thought / update_thought, and only when embeddings.auto_embed
        # AND embeddings.require_embedding are both on. This type's own
        # message embeds str() of the provider's original exception verbatim
        # (see its __init__), which may carry provider-internal detail, so it
        # is never echoed here. The thought row is already committed by the
        # time this can fire (see this type's own docstring: create_thought /
        # update_thought commit before auto-embed ever runs), so
        # require_embedding's fail-fast does not undo the write -- only the
        # embedding is missing.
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
            # store_thought / update_thought with embeddings.auto_embed on: the
            # provider produced a vector whose length differs from the size
            # this store declares. The thought row is already committed by the
            # time auto-embed runs, and the new vector was not written. After an
            # update the thought's earlier vector stays, so semantic search can
            # still match the thought by its earlier text.
            # The raw sizes and the thought's id are not echoed: the sizes are
            # the store's and the provider's own numbers, and the mismatch
            # depends only on server configuration, never on tool arguments.
            msg = (
                "The thought was stored, but its new embedding could not be "
                "written: the configured embedding provider produced a vector of "
                "a different size than this memory's embeddings use. Until the "
                "mismatch is fixed, semantic search (search_memory) can miss this "
                "thought, or match it by an earlier embedding that no longer "
                "reflects its text, and every later write's auto-embed will fail "
                "the same way. Retrying will not help -- the embedding "
                "configuration needs to be corrected (or restored) by whoever "
                "operates this server."
            )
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
        # practice now that every SQLite-bound integer parameter is
        # constrained at the wire (see PageOffset / CycleFilterBound) — this
        # branch is defense in depth for any such parameter this table has not
        # caught up with yet. The raw OverflowError carries no argument name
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
    except StaleDataError as exc:
        # update_thought guards its write with the thought's revision at
        # the moment it was read; a zero-row match means another writer
        # changed (or deleted) the row in between, and nothing of this update
        # was applied. entity_type ("ThoughtRecord") is an internal class
        # name and is deliberately not echoed — on this surface StaleDataError
        # is reachable only through update_thought, so "thought" is unambiguous
        # without it.
        msg = (
            f"Could not update thought {exc.entity_id!r}: it was changed (or "
            "deleted) by another write since it was last read, so nothing was "
            "applied. Fetch it again with get_thought and retry the update "
            "with the current values."
        )
        raise ToolError(msg) from exc
    except InvalidTransitionError as exc:
        # An illegal lifecycle change on update_thought (the wire status is
        # coerced to the enum, so the state-machine guard fires) -- and,
        # once a tool exposes one, an illegal action-status change too:
        # entity_type tells _invalid_transition_message which enum's own
        # allowed_transitions() to consult. The raw message names the
        # internal status type; the curated one names the move in plain
        # user terms and the targets actually allowed, never a fixed chain.
        # The state values are the public status names (e.g.
        # CREATED/ACTIVE/DONE/ARCHIVED), not internal symbols.
        raise ToolError(_invalid_transition_message(exc)) from exc
    except WriteContentionError as exc:
        # Another connection or process holds the database's write lock past
        # SQLite's own busy wait. The library guarantees nothing was written and
        # that retrying the whole call is safe, so the message says both. It does
        # not echo the operation name or attempt count, and it does not retry
        # here: the busy wait has already been spent, and a further server-side
        # retry could push a blocked call past the client's own timeout.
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
        # itself is internal and is not echoed.
        msg = (
            "The memory store was held by a long-running write, and this "
            "request timed out waiting for it. Wait a while, then retry. If "
            "you are not sure whether the request was applied, read the "
            "affected thought back first (get_thought or search_memory) "
            "before repeating it."
        )
        raise ToolError(msg) from exc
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
        # A stored thought or edge whose payload engrava cannot decode: it
        # never comes from engrava itself, only from a hand-edited or damaged
        # database file. The message is chosen by record_kind alone. Neither
        # the record's id, nor the damaged columns, nor the decoding failures'
        # type names are echoed: engrava keeps stored text out of its own
        # message, and this server keeps the rest out of the wire as well.
        # The message makes no claim about what else the call did: a search
        # may already have staged access counts before hydration met the
        # damaged row. Retrying cannot help, since the stored bytes do not
        # change.
        if exc.record_kind == "thought":
            subject = "A stored thought"
        elif exc.record_kind == "edge":
            subject = "A stored edge"
        else:
            subject = "A stored value"
        msg = (
            f"{subject} could not be read: part of its saved data is damaged, "
            "which can happen when the database file was edited or damaged "
            "outside engrava. Retrying will not help -- "
            "the stored record needs to be repaired or restored by whoever "
            "operates this server."
        )
        raise ToolError(msg) from exc
    except _ResidualWriteError as exc:
        # store_thought / update_thought: the write ended with an exception
        # _residual_write_guard's classification (running it once through
        # this function's own chain) did not curate -- an unnamed type, a
        # named type no branch above recognises, a failure raised while
        # classifying it, or a ToolError the guarded call raised itself. It
        # may have fired before the write's own commit (an error on the
        # thought row's own INSERT) or after it (every other step either
        # call can reach) -- this function cannot tell which, so the message
        # never states whether the write took effect, and never names which
        # step raised. exc.thought_id is the id the write attempted -- the
        # caller's own, or the one this server generated for store_thought --
        # not an internal value, so it is safe to hand back as the id to
        # check. exc.deduplicate only changes what checking that id back can
        # prove, and only for store_thought.
        if exc.tool == "update_thought":
            msg = (
                f"update_thought for {exc.thought_id!r} ended with an error "
                "this server does not recognise, so whether the update was "
                "applied could not be confirmed. Read the thought back with "
                "get_thought before retrying. The error may originate in "
                "engrava itself, or in an extension this server's "
                "engrava.yaml configures -- this server cannot tell which "
                "from here."
            )
        elif exc.deduplicate:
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
    except ValueError as exc:
        # Three of engrava's own failure modes reach this surface as a bare
        # ValueError rather than a dedicated type, so a message prefix is the
        # only discriminator available. This branch MUST stay below every
        # ValueError *subclass* branch above (UnsupportedQueryError,
        # EmbeddingQueryNotSupportedError, OutOfRangeBoundError,
        # MalformedFindError, UnexecutableQueryError, ValidationError) —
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
        if "UNIQUE" not in text:
            raise
        errorcode = getattr(exc, "sqlite_errorcode", None)
        if errorcode == _SQLITE_CONSTRAINT_PRIMARYKEY or "edge.edge_id" in text:
            raise ToolError(EDGE_ID_COLLISION_MESSAGE) from exc
        raise ToolError(DUPLICATE_EDGE_MESSAGE) from exc
