"""MCPServer server exposing engrava's read API as agent tools.

This module builds a Model Context Protocol server that wraps the public
async read API of :class:`~engrava.SqliteEngravaCore`.  It is an *API
consumer*, not an engrava extension: it registers no hooks, manifests, or
MindQL extension commands.  Think of it as a sibling of the command-line
interface that speaks MCP over stdio.

Nine read-only tools are exposed:

``get_thought``
    Fetch a single thought by identifier.
``search_memory``
    Hybrid (lexical + vector + recency) ranked search; each hit carries
    its essence, and ``include_archived`` admits archived thoughts.
    Optional ``thought_type`` / ``lifecycle_status`` / ``priority`` /
    ``visibility`` / ``scopes`` / ``metadata_equals`` / ``metadata_in``
    filters run inside engrava's search, before ranking, so ``top_k``
    returns up to that many matching thoughts; the ``filtered`` block
    repeats the filters the caller sent.
``search_keywords``
    Pure full-text BM25 keyword search.
``list_memory``
    Unranked browse over stored thoughts with the full
    filter matrix (``thought_type``, ``lifecycle_status``, ``priority``,
    updated-cycle range, ``visibility``, ``scopes``, ``metadata_equals`` /
    ``metadata_in`` and ``provenance_filter``, all applied before the order,
    the limit and the offset) and ``limit`` / ``offset`` pagination.  Returns
    thoughts ordered by highest cognitive cycle first, ties by descending
    ``thought_id``, with no score — the clean home for "list memory by
    structured field", complementing the ranked ``search_memory``.  Thoughts
    written through this server all carry cycle 0, so they come back in
    descending ``thought_id`` order, which says nothing about when they were
    written.  Consecutive pages return each matching thought once while no
    thought is written, changed, deleted or expires between calls; one that
    expires between pages shifts the later ones
    (:data:`_CYCLE_ORDERING_NOTE`).
``query_memory``
    Structured ``FIND`` queries in the MindQL query language.  Only the
    ``FIND`` command is accepted; raw-SQL passthrough and every other
    command are rejected.  An optional ``limit`` always overrides any
    ``LIMIT`` the query text carries, and an optional ``offset`` always
    overrides any ``OFFSET`` it carries (the two are never combined); a query
    with no ``LIMIT`` at all is capped rather than run unbounded.  The
    response echoes the ``limit`` and ``offset`` actually executed.  Every
    ``FIND`` has a total order (the table's id column is appended as a
    tiebreak unless the query's ``ORDER BY`` already names it), so consecutive
    pages return each matching row once while the matching rows and their
    sort values do not change between calls; ``valid_now`` is resolved on each
    call, so paging with a fixed ``valid_at`` avoids a window closing between
    pages.
``memory_stats``
    Aggregate counts and store-health metrics.
``get_edges``
    Fetch the edges connected to a thought (``IN`` / ``OUT`` / ``BOTH``),
    returning full edge records including their metadata.
``list_edges``
    Browse stored edges filtered by edge type, knowledge source, edge
    metadata (``metadata_equals`` / ``metadata_in``) and the ``scopes`` of
    their endpoints, one page at a time with ``limit`` / ``offset``, returning
    full edge records including their metadata.
``get_actions``
    List the action records of a thought, one page at a time with ``limit`` and
    ``offset``, in ``action_id`` order, which carries no meaning beyond stable
    paging.

Nine write tools complete the surface:

``store_thought``
    Create a new thought node, optionally with ``metadata``, a ``visibility``
    and a ``scope``.
``update_thought``
    Mutate selected fields of an existing thought, ``metadata`` and
    ``visibility`` included; the thought keeps its scope.
``link_thoughts``
    Create a typed edge between two existing thoughts.
``delete_thought``
    Remove a thought by identifier.
``delete_edge``
    Remove an edge by identifier.
``invalidate_thought``
    Close a thought's validity window at a given time (not a delete).
``invalidate_edge``
    Close an edge's validity window at a given time (not a delete).
``store_action``
    Create an action record on an existing thought.
``update_action``
    Advance an action's status, its verification status, or both, along the
    action's state machine.

One more tool only reads but is registered with the write tools:

``verify_journal``
    Verify the integrity of the tamper-evident journal.  It needs the full
    store, because the read-only view has no journal check, so it is absent in
    read-only mode.

The write tools are gated by the :data:`READ_ONLY_ENV_VAR` environment
variable.  When it is set to a truthy value the write tools are not
registered at all, so a read-only deployment never advertises them to
clients.  The read tools are always available.  In read-only mode the database is
opened read-only at the SQLite level (``mode=ro``, through
:func:`engrava.open_read_only`): the file is not created, its journal mode is not
changed and its schema is not migrated, and the read tools run against engrava's
read-only view of it, so a read never stages a write of its own either, including
a deferred access-count update a store with access tracking on would otherwise
buffer and flush on close.

The instructions ask the assistant to use the memory by itself.  With
:data:`PROACTIVE_ENV_VAR` set to ``0``, ``false`` or ``no`` the server sends the
instructions of release 0.8.1 instead, which do not ask, and the descriptions of four
tools change with them to those of that release; the tools and everything they do stay
the same.

Four read-only *resources* round out the surface.  Where tools are
*invoked*, resources are addressable ``engrava://`` URIs that clients
surface as attachable context:

``engrava://thought/{thought_id}``
    A single thought as a JSON document.  Reading an unknown identifier
    yields a graceful not-found payload rather than an error.
``engrava://stats``
    Store-health counts and size, identical to the ``memory_stats`` tool
    (both share :func:`memory_stats_impl`).
``engrava://recent``
    The stored thoughts, ordered by when each was last written or changed,
    most recent first (:data:`_RECENT_ORDERING_NOTE`), as a JSON document.
``engrava://recent/{+scopes}``
    The same, for the scopes the URI names (scope names, or ``_default``,
    separated by commas).

Resources are reads by definition, so — unlike the write tools — they are
*not* gated by :data:`READ_ONLY_ENV_VAR`; they are advertised in both the
default and read-only deployments.

Three *prompts* complete the surface.  Prompts are parameterised templates
that a client surfaces as slash-commands or buttons; each one renders a
ready-to-send instruction that guides the assistant to gather context with
the read tools and resources above.  They are templates only — they open no
write path and call no store method:

``summarize_recent_memory``
    Summarise the most recently written or changed thoughts
    (:data:`_RECENT_ORDERING_NOTE`).  Takes an optional ``limit`` (how many
    to consider) and an optional ``scopes``.
``find_related``
    Find and synthesise thoughts related to a required ``topic``.
``reflect_on_topic``
    Reflect over what memory holds about a required ``topic``.

Prompts are read-oriented, so — like the resources — they are *not* gated by
:data:`READ_ONLY_ENV_VAR` and are advertised in both deployments.

The active store is supplied to tool and resource calls through a
:class:`StoreProvider` that the server's lifespan populates on startup and
clears on shutdown.  Each tool delegates to a module-level implementation
function that takes an explicit store argument, which keeps the query and
mutation logic unit-testable without a running server.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import itertools
import logging
import os
import queue
import signal
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import anyio
from engrava import ReadOnlyEngrava

from engrava_mcp._compat import warn_if_engrava_out_of_range
from engrava_mcp.config import (
    _PROACTIVE_VALUE_NOT_ACCEPTED,
    _READ_ONLY_VALUE_NOT_ACCEPTED,
    CONFIG_ENV_VAR,
    DB_PATH_ENV_VAR,
    ResolvedStore,
    StoreResolutionError,
    _active_route,
    _describe_resolution_failure,
    _known_database_path,
    _proactive_enabled,
    _read_only_enabled,
    _resolve_route,
    _startup_failure_marker,
    _StartupResolutionError,
    _warn_softly,
)
from engrava_mcp.constants import (
    _CYCLE_ORDERING_NOTE,
    _RECENT_ORDERING_NOTE,
    DEFAULT_EDGE_LIST_LIMIT,
    DEFAULT_EDGE_WEIGHT,
    DEFAULT_LIST_LIMIT,
    DEFAULT_RECENT_LIMIT,
    DEFAULT_SUMMARY_LIMIT,
    DEFAULT_TOP_K,
    FIND_QUERY_EXAMPLE,
    INITIAL_CYCLE,
    MAX_PAGE_LIMIT,
    MAX_TOP_K,
    METADATA_FIELD_NAME_PATTERN,
    RESOURCE_MIME_TYPE,
    SQLITE_MAX_BOUND_INT,
    SQLITE_MIN_BOUND_INT,
    CycleFilterBound,
    EdgeDirection,
    JsonScalar,
    PageLimit,
    PageOffset,
    TopK,
)
from engrava_mcp.errors import (
    _BUSY_ERRORCODES,
    _DELETE_BUSY_MESSAGE,
    _LINK_THOUGHTS_BUSY_MESSAGE,
    _METADATA_SIZE_PATTERN,
    _SQLITE_CONSTRAINT_PRIMARYKEY,
    DUPLICATE_EDGE_MESSAGE,
    EDGE_ID_COLLISION_MESSAGE,
    EmbeddingQueryNotSupportedError,
    MalformedFindError,
    OutOfRangeBoundError,
    StoreNotReadyError,
    UnexecutableQueryError,
    UnsupportedQueryError,
    _busy_guard,
    _check_bound,
    _check_prompt_bound,
    _is_busy_error,
    _PromptBoundError,
    _residual_write_guard,
    _ResidualWriteError,
    _store_thought_busy_message,
    _tool_errors,
)
from engrava_mcp.prompts import (
    _find_related_prompt,
    _reflect_on_topic_prompt,
    _summarize_recent_prompt,
    register_prompts,
)
from engrava_mcp.provider import (
    DEBUG_ENV_VAR,
    PROACTIVE_ENV_VAR,
    READ_ONLY_ENV_VAR,
    READ_ONLY_TRUTHY_VALUES,
    StoreProvider,
    _debug_enabled,
)
from engrava_mcp.redaction import PathRedactor, redacting_log_records
from engrava_mcp.refusals import CuratedMCPServer
from engrava_mcp.registration import (
    _READ_ONLY,
    _WRITE,
    _WRITE_DESTRUCTIVE,
    _WRITE_DESTRUCTIVE_REPEATED,
    _WRITE_IDEMPOTENT,
    register_tools,
)
from engrava_mcp.resources import register_resources
from engrava_mcp.tools.actions import get_actions_impl, store_action_impl, update_action_impl
from engrava_mcp.tools.edges import (
    _metadata_filter,
    _metadata_path,
    delete_edge_impl,
    get_edges_impl,
    invalidate_edge_impl,
    link_thoughts_impl,
    list_edges_impl,
)
from engrava_mcp.tools.journal import verify_journal_impl
from engrava_mcp.tools.query import (
    _EXPLAIN_PREFIX_RE,
    _query_declares_find,
    _with_limit,
    query_memory_impl,
)
from engrava_mcp.tools.search import (
    _filter_criteria,
    search_keywords_impl,
    search_memory_impl,
)
from engrava_mcp.tools.thoughts import (
    delete_thought_impl,
    get_thought_impl,
    invalidate_thought_impl,
    list_memory_impl,
    memory_stats_impl,
    recent_thoughts_impl,
    store_thought_impl,
    update_thought_impl,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Sequence
    from types import FrameType

    from mcp.server.mcpserver import MCPServer

__all__ = [
    "DEBUG_ENV_VAR",
    "DEFAULT_EDGE_LIST_LIMIT",
    "DEFAULT_EDGE_WEIGHT",
    "DEFAULT_LIST_LIMIT",
    "DEFAULT_RECENT_LIMIT",
    "DEFAULT_SUMMARY_LIMIT",
    "DEFAULT_TOP_K",
    "DUPLICATE_EDGE_MESSAGE",
    "EDGE_ID_COLLISION_MESSAGE",
    "FIND_QUERY_EXAMPLE",
    "INITIAL_CYCLE",
    "MAX_PAGE_LIMIT",
    "MAX_TOP_K",
    "METADATA_FIELD_NAME_PATTERN",
    "PROACTIVE_ENV_VAR",
    "READ_ONLY_ENV_VAR",
    "READ_ONLY_TRUTHY_VALUES",
    "RESOURCE_MIME_TYPE",
    "SERVER_NAME",
    "SQLITE_MAX_BOUND_INT",
    "SQLITE_MIN_BOUND_INT",
    "_BUSY_ERRORCODES",
    "_CYCLE_ORDERING_NOTE",
    "_DELETE_BUSY_MESSAGE",
    "_DISTRIBUTION_NAME",
    "_EXPLAIN_PREFIX_RE",
    "_FORCED_EXIT_CODE",
    "_FORCED_EXIT_WARNING",
    "_HTTP_CLIENT_LOGGER_NAMES",
    "_LINK_THOUGHTS_BUSY_MESSAGE",
    "_METADATA_SIZE_PATTERN",
    "_READ_ONLY",
    "_RECENT_ORDERING_NOTE",
    "_SIGNAL_CLOSE_FAILED_WARNING",
    "_SIGNAL_DEADLINE_SECONDS",
    "_SIGNAL_EXIT_BASE",
    "_SQLITE_CONSTRAINT_PRIMARYKEY",
    "_UNKNOWN_VERSION",
    "_WRITE",
    "_WRITE_DESTRUCTIVE",
    "_WRITE_DESTRUCTIVE_REPEATED",
    "_WRITE_IDEMPOTENT",
    "CycleFilterBound",
    "EdgeDirection",
    "EmbeddingQueryNotSupportedError",
    "JsonScalar",
    "MalformedFindError",
    "OutOfRangeBoundError",
    "PageLimit",
    "PageOffset",
    "StoreNotReadyError",
    "StoreProvider",
    "TopK",
    "UnexecutableQueryError",
    "UnsupportedQueryError",
    "_PromptBoundError",
    "_ResidualWriteError",
    "_SignalState",
    "_busy_guard",
    "_check_bound",
    "_check_prompt_bound",
    "_debug_enabled",
    "_enforce_deadline",
    "_filter_criteria",
    "_find_related_prompt",
    "_forced_exit_is_warranted",
    "_is_busy_error",
    "_metadata_filter",
    "_metadata_path",
    "_on_signal",
    "_proactive_enabled",
    "_query_declares_find",
    "_quiet_http_client_logging",
    "_read_only_enabled",
    "_reflect_on_topic_prompt",
    "_residual_write_guard",
    "_server_version",
    "_shutdown_on_signal",
    "_signal_state",
    "_store_thought_busy_message",
    "_summarize_recent_prompt",
    "_tool_errors",
    "_with_limit",
    "build_server",
    "delete_edge_impl",
    "delete_thought_impl",
    "get_actions_impl",
    "get_edges_impl",
    "get_thought_impl",
    "invalidate_edge_impl",
    "invalidate_thought_impl",
    "link_thoughts_impl",
    "list_edges_impl",
    "list_memory_impl",
    "logger",
    "main",
    "memory_stats_impl",
    "query_memory_impl",
    "recent_thoughts_impl",
    "register_prompts",
    "register_resources",
    "register_tools",
    "search_keywords_impl",
    "search_memory_impl",
    "store_action_impl",
    "store_thought_impl",
    "update_action_impl",
    "update_thought_impl",
    "verify_journal_impl",
]


#: Module logger.  Shares its name with :data:`engrava_mcp.config.logger`
#: (``logging.getLogger`` returns the same object for the same name), so a
#: shutdown-time warning logged from either module reaches the same handlers
#: and the same ``tests/test_shutdown.py`` capture.
logger = logging.getLogger("engrava_mcp")


#: Server name advertised to MCP clients.
SERVER_NAME = "engrava"


#: Distribution whose installed version is advertised to MCP clients as this
#: server's own ``serverInfo.version`` — never the ``mcp`` SDK's.  Keep in
#: sync with ``project.name`` in ``pyproject.toml``.
_DISTRIBUTION_NAME = "engrava-mcp"


#: Advertised when the installed distribution carries no version metadata to
#: read (a normal PEP 660 editable install does; a vendored or otherwise
#: unusual checkout might not).  Chosen over crashing at startup, and over
#: silently falling back to the ``mcp`` SDK's own version — the defect
#: :func:`_server_version` exists to fix.
_UNKNOWN_VERSION = "unknown"


def _server_version() -> str:
    """Resolve the version to advertise to MCP clients as this server's own.

    Reads the installed :data:`_DISTRIBUTION_NAME` distribution's version via
    :func:`importlib.metadata.version` — the same number already set by hand
    in ``pyproject.toml`` and in both ``server.json`` fields at release time —
    rather than a fourth hand-maintained literal that could drift from those.

    Returns:
        The installed ``engrava-mcp`` version, or :data:`_UNKNOWN_VERSION` if
        no distribution metadata can be found.

    """
    try:
        return importlib.metadata.version(_DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        return _UNKNOWN_VERSION


#: Exit code passed to ``os._exit`` when the connection close hit its bound
#: and abandoned a worker thread that never answered (see
#: :func:`_forced_exit_is_warranted`).  ``1`` (generic failure), absent a more
#: specific convention: nothing in this server's MCP client compatibility
#: matrix attaches meaning to a particular non-zero code, so there is no
#: sharper choice to make here.
_FORCED_EXIT_CODE = 1


#: Logged immediately before :func:`build_server`'s ``lifespan`` forces the
#: process to exit.
_FORCED_EXIT_WARNING = (
    "The database connection close abandoned a worker thread that never "
    "answered within its bound. That thread is not a daemon, so this "
    "process cannot exit on its own while it is still running. Forcing exit "
    "with code %s so a process supervisor, or the client that launched this "
    "server, notices immediately -- rather than being left with an orphaned "
    "process still holding a stale handle to the database file."
)


#: Added to a signal's number to get the exit code of a process that signal ended:
#: the POSIX convention, 130 for SIGINT and 143 for SIGTERM.  Distinct from
#: :data:`_FORCED_EXIT_CODE`, which marks an abandoned, wedged worker thread.
_SIGNAL_EXIT_BASE = 128


#: How long, in seconds, after the first entry in the deadline queue
#: :func:`_enforce_deadline` waits before it ends a process that is not yet leaving
#: :func:`main`.
_SIGNAL_DEADLINE_SECONDS = 10.0


#: Logged, with the signal's name, when the store's own close raises while a signal
#: shutdown is closing it.  The process exits either way -- see :func:`_shutdown_on_signal`.
_SIGNAL_CLOSE_FAILED_WARNING = "Closing the store during a %s shutdown raised; exiting anyway."


def _forced_exit_is_warranted(*, connection_close_hit_its_bound: bool) -> bool:
    """Decide, and log, whether the server process must force its own exit.

    Called from ``lifespan``'s ``finally`` block (see :func:`build_server`)
    with what :meth:`~engrava_mcp.config.ResolvedStore.aclose` returned. Kept
    separate from the ``os._exit`` call it gates -- the actual exit is a
    single line at ``lifespan``'s own outermost point, untested by
    construction -- so this decision, including the warning it logs, is
    exercised by a test directly, without the process actually exiting.
    The signal exits (:func:`_on_signal`, :func:`_shutdown_on_signal` and
    :func:`_enforce_deadline`) are separate ``os._exit`` calls that run only
    after a SIGINT or a SIGTERM.  A test that calls this function, or that calls
    :meth:`~engrava_mcp.config.ResolvedStore.aclose` directly the way every
    existing shutdown test in ``tests/test_shutdown.py`` does, can never
    trigger any of them.

    Args:
        connection_close_hit_its_bound: What
            :meth:`~engrava_mcp.config.ResolvedStore.aclose` returned: whether
            the connection close abandoned a worker that never answered
            within its bound, rather than closing cleanly. ``False`` only on
            a clean close. A close that raised
            :class:`~engrava.ConnectionQuarantinedError` is the wedged-worker
            outcome: ``aclose`` logs its reason and returns ``True``, so it
            forces the exit.

    Returns:
        ``connection_close_hit_its_bound``, unchanged -- the caller's cue to
        call ``os._exit``.

    """
    if connection_close_hit_its_bound:
        logger.warning(_FORCED_EXIT_WARNING, _FORCED_EXIT_CODE)
    return connection_close_hit_its_bound


#: Loggers of the HTTP client an embedding provider talks through.  Named
#: directly: ``httpx`` logs its own request line under the logger named
#: ``"httpx"``, and ``httpcore`` logs under ``"httpcore"`` and its children
#: (``"httpcore.connection"``, ``"httpcore.http11"``, ...), which inherit a
#: level set on the parent name unless they set their own.
_HTTP_CLIENT_LOGGER_NAMES = ("httpx", "httpcore")


def _quiet_http_client_logging() -> None:
    """Raise the ``httpx`` and ``httpcore`` loggers to ``WARNING``.

    ``httpx`` logs an ``INFO`` line for every request it makes (``HTTP
    Request: POST <url> ...``), and the MCP SDK's own startup logging sets
    the root logger to ``INFO``. Left alone, every call to an embedding
    provider -- one per stored thought with auto-embed on, one per search --
    would write that line to stderr, and the URL it names can carry a
    credential in its query string. Setting the level directly on each named
    logger holds regardless of whether this runs before or after the SDK's
    own logging setup: a named logger's own level, once set, does not depend
    on the root logger's.
    """
    for name in _HTTP_CLIENT_LOGGER_NAMES:
        logging.getLogger(name).setLevel(logging.WARNING)


class _SignalState:
    """What the signal handler, the deadline thread and ``lifespan`` share.

    One instance (:data:`_signal_state`) is shared by the plain signal handler
    :func:`main` installs, the deadline thread it starts and the lifespan of a
    server built with ``handle_sigint=True``.

    ``signals`` counts the handler's runs for each signal and ``closes`` counts
    claims on the store's one close; each count is an :class:`itertools.count`
    advanced with ``next``, which is a single C call, so Python cannot run a
    handler in the middle of it.  ``store`` is the lifespan's record of the
    open store, assigned in one statement.

    ``deadline`` carries what :func:`_enforce_deadline` waits for: a signal's
    number and the :func:`time.monotonic` at which its handler ran, or ``None``
    to stop.  The handler needs the C implementation of
    :class:`queue.SimpleQueue`, whose ``put`` another handler's ``put`` may
    interrupt; the pure Python fallback can deadlock there.

    ``endings`` counts claims on ending the launch, in the same way: :func:`main`
    makes one when it begins to leave, and the deadline thread makes one just
    before it ends the process.  Only the first one counts.
    """

    signals: dict[int, Iterator[int]]
    closes: Iterator[int]
    store: tuple[asyncio.AbstractEventLoop, StoreProvider, ResolvedStore] | None
    deadline: queue.SimpleQueue[tuple[int, float] | None]
    endings: Iterator[int]
    #: Strong reference to the signal's close task, which the loop holds only weakly.
    close_task: asyncio.Task[None] | None

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Return to the state of a launch that has received no signal and has no store."""
        self.signals = {signal.SIGINT: itertools.count(), signal.SIGTERM: itertools.count()}
        self.closes = itertools.count()
        self.store = None
        self.deadline = queue.SimpleQueue()
        self.endings = itertools.count()
        self.close_task = None

    def start_close(
        self,
        loop: asyncio.AbstractEventLoop,
        provider: StoreProvider,
        resolved: ResolvedStore,
        signum: int,
    ) -> None:
        """Start the bounded close as a task on ``loop``; runs on ``loop``."""
        self.close_task = loop.create_task(_shutdown_on_signal(provider, resolved, signum))


_signal_state = _SignalState()


def _on_signal(signum: int, _frame: FrameType | None) -> None:
    """Let the store's one close run on the first SIGINT and SIGTERM; exit on a repeat.

    Installed by :func:`main` for both signals as a plain ``signal.signal``
    handler, the way :class:`asyncio.Runner` installs its own.  Python runs such
    a handler in the main thread between bytecodes, so it runs even while the
    event loop is blocked inside a synchronous step of store resolution, and one
    signal's run can interrupt the other's at any point.

    The process ends at once with 128 plus the signal's number through
    ``os._exit``, which needs no lock, no I/O and no cooperation from whatever
    was interrupted, when either of these holds:

    * the handler has already run for this signal;
    * the lifespan has not yet recorded a store (``resolve_store`` is still
      running, or has returned and the record is not yet assigned).

    No close is attempted then; an abandoned connection leaves SQLite's database
    consistent.

    Otherwise the signal is put in the deadline queue, whose first entry limits
    how long the process may still take (:func:`_enforce_deadline`).  If the
    store's close is not yet claimed, this run claims it and hands the close
    (:func:`_shutdown_on_signal`) to the event loop with
    ``call_soon_threadsafe``.  If it is, by the other signal or by ordinary
    shutdown, that close goes on and this run returns.

    Args:
        signum: The signal being handled, SIGINT or SIGTERM.
        _frame: Unused; required by :func:`signal.signal`'s handler shape.

    """
    state = _signal_state
    store = state.store
    if next(state.signals[signum]) > 0 or store is None:
        os._exit(_SIGNAL_EXIT_BASE + signum)
        return  # pragma: no cover - os._exit never returns
    state.deadline.put((signum, time.monotonic()))
    if next(state.closes) > 0:
        return
    loop, provider, resolved = store
    loop.call_soon_threadsafe(state.start_close, loop, provider, resolved, signum)


def _enforce_deadline(
    entries: queue.SimpleQueue[tuple[int, float] | None], endings: Iterator[int]
) -> None:
    """End the process when a signal's shutdown takes too long; run by :func:`main`'s thread.

    The first entry sets the deadline, :data:`_SIGNAL_DEADLINE_SECONDS` after its
    own time stamp, and the exit status, 128 plus its signal's number.  Later
    entries change neither.  At the deadline the thread claims the ending of the
    launch and, if :func:`main` has not claimed it first, ends the process.
    ``None`` wakes the thread so that it returns, before or after a signal; it is
    the claim, and not this entry, that keeps the deadline from firing.

    The thread runs when the system schedules it and needs the interpreter lock,
    so native code that keeps the lock delays the deadline, and a close that
    finishes at the same moment may end the process first.

    Args:
        entries: The launch's deadline queue (see :class:`_SignalState`).
        endings: The launch's claims on its ending (see :class:`_SignalState`).

    """
    first = entries.get()
    if first is None:
        return
    signum, received = first
    ends = received + _SIGNAL_DEADLINE_SECONDS
    while True:
        try:
            # Never negative, which the queue refuses.
            entry = entries.get(timeout=max(0.0, ends - time.monotonic()))
        except queue.Empty:
            # The wait can time out while main() is already leaving, even with a None
            # in the queue by the time this runs, so the claim decides.
            if next(endings) == 0:
                os._exit(_SIGNAL_EXIT_BASE + signum)
            return
        if entry is None:
            return


async def _shutdown_on_signal(
    provider: StoreProvider, resolved: ResolvedStore, signum: int
) -> None:
    """Close the store and end the process; run as a task by :func:`_on_signal`.

    The stdio transport's stdin reader blocks on a worker thread that
    :mod:`anyio` does not interrupt while it is in flight, so a signal
    answered only by cancelling tasks would leave the process alive until the
    client's stdin produced a line or closed.  This runs the bounded store
    close (:meth:`~engrava_mcp.config.ResolvedStore.aclose`) on the running
    event loop and then ends the process with 128 plus the signal's number,
    bypassing the reader.

    Nothing awaits this task, so it reports a failing close best-effort
    (:func:`~engrava_mcp.config._warn_softly`) instead of raising, and the
    ``finally`` below calls ``os._exit`` whatever the close or the reporting
    does: a broken log handler cannot keep the process alive.

    Args:
        provider: Cleared before the close, matching the ordinary shutdown's
            own ordering (see ``lifespan``'s ``finally`` block).
        resolved: The store this launch resolved.
        signum: The signal that claimed the close.

    """
    provider.clear()
    try:
        await resolved.aclose()
    except Exception:  # noqa: BLE001 - best-effort warning below; the exit is guaranteed either way
        _warn_softly(_SIGNAL_CLOSE_FAILED_WARNING, signal.Signals(signum).name, exc_info=True)
    finally:
        os._exit(_SIGNAL_EXIT_BASE + signum)


#: How the instructions open in both modes: what the store is and when to search it.  A
#: client may cut long instructions, so when to use the memory comes before the reference.
_WHEN_TO_SEARCH = (
    "This server is a memory store that later sessions on the same database can "
    "search. Unless the user or the project says this store is for something else, "
    "use it as the user's memory. Before your first answer in a conversation, also "
    "to a coding question, call search_memory for the user's preferences and the "
    "topic, and again before answering what the user prefers, decided or said. If "
    "nothing relevant turns up, try a keyword prefix like invoice* for Invoices. "
)


#: What follows :data:`_WHEN_TO_SEARCH` when the write tools are registered: when to store,
#: and what to do when a fact changes.
_WHEN_TO_STORE = (
    "When the user states a preference, a decision or a fact worth keeping, store it "
    "with store_thought as one short note, without waiting to be asked, and prefer "
    "this store to the client's own memory files. Never store passwords, API keys or "
    "other credentials. When a fact changes, store a new "
    "thought that says what it replaces, then close the old one with "
    "invalidate_thought; giving update_thought a new text replaces the old one. "
)


#: The reference on the read tools.  Collapse is in the description of ``search_memory``.
_READ_REFERENCE = (
    "Access to an engrava agent-memory store: fetch thoughts, run "
    "hybrid and keyword search, list thoughts with structured filters "
    "and pagination, run structured MindQL FIND queries, and read "
    "store statistics. Hybrid search (search_memory) can also be "
    "narrowed by thought type, lifecycle status, priority, visibility, "
    "scope or metadata, and every filter is applied before ranking; "
    "for an exhaustive unranked listing by "
    "those fields use list_memory. A scope is a label for organising "
    "memory, not access control. Read the edges of the memory graph "
    "with get_edges (the edges connected to a thought) and list_edges "
    "(browse edges filtered by type, source, metadata or scope). "
)


#: The reference on what else the write tools do, for a server that registers them.
_WRITE_REFERENCE = "You can also link thoughts with typed edges, and delete thoughts or edges. "


#: The reference on the resources and the prompts, which both modes offer.
_CONTEXT_REFERENCE = (
    "Read-only resources are also available as attachable "
    "context: a single thought (engrava://thought/{thought_id}), store "
    "statistics (engrava://stats), and the most recently written or "
    "changed thoughts (engrava://recent); read engrava://recent/{+scopes} "
    "for the thoughts of the scopes you name. Guided prompts scaffold common retrieval "
    "workflows: summarize_recent_memory, find_related, and "
    "reflect_on_topic."
)


#: The instructions of a server that does not ask the assistant to use the memory by itself:
#: the text of release 0.8.1, the same in both modes.  It goes with the tool descriptions in
#: ``engrava_mcp.registration._ON_REQUEST_TEXTS``; the comment there says why both are kept.
_ON_REQUEST_INSTRUCTIONS = (
    "Access to an engrava agent-memory store: fetch thoughts, run "
    "hybrid and keyword search, list thoughts with structured filters "
    "and pagination, run structured MindQL FIND queries, and read "
    "store statistics. Hybrid search (search_memory) can also be "
    "narrowed by thought type, lifecycle status, priority, visibility, "
    "scope or metadata, and every filter is applied before ranking; "
    "collapse_key keeps only the best-ranked rows of each unit, after "
    "every filter, where a thought missing or null at any path of the "
    'key is its own unit, true and 1 are one unit, "1" is another, '
    "an object is compared by the compact JSON text SQLite extracts, "
    "member order kept, so it groups with a string holding exactly "
    "that compact text, not a spaced one; collapse widens the "
    "candidate pool and can change the order among units, and a "
    "bounded pool can return fewer than top_k results while more "
    "matching units exist; "
    "for an exhaustive unranked listing by "
    "those fields use list_memory. A scope is a label for organising "
    "memory, not access control. Read the edges of the memory graph "
    "with get_edges (the edges connected to a thought) and list_edges "
    "(browse edges filtered by type, source, metadata or scope). Unless the "
    "server is started in "
    "read-only mode, you can also store new thoughts, update existing "
    "thoughts, link thoughts with typed edges, and delete thoughts or "
    "edges. Read-only resources are also available as attachable "
    "context: a single thought (engrava://thought/{thought_id}), store "
    "statistics (engrava://stats), and the most recently written or "
    "changed thoughts (engrava://recent); read engrava://recent/{+scopes} "
    "for the thoughts of the scopes you name. Guided prompts scaffold common retrieval "
    "workflows: summarize_recent_memory, find_related, and "
    "reflect_on_topic."
)


def _instructions(*, read_only: bool, proactive: bool) -> str:
    """Return the instructions every client receives when it connects.

    Args:
        read_only: Whether the server registers no write tools.  The proactive text then
            says nothing about storing or changing a thought.
        proactive: Whether the text asks the assistant to use the memory by itself.

    Returns:
        When to use the memory, followed by the reference on what the server offers; or
        :data:`_ON_REQUEST_INSTRUCTIONS`, the reference alone, when ``proactive`` is false.

    """
    if not proactive:
        return _ON_REQUEST_INSTRUCTIONS
    if read_only:
        return _WHEN_TO_SEARCH + _READ_REFERENCE + _CONTEXT_REFERENCE
    return (
        _WHEN_TO_SEARCH + _WHEN_TO_STORE + _READ_REFERENCE + _WRITE_REFERENCE + _CONTEXT_REFERENCE
    )


def build_server(
    *,
    handle_sigint: bool = False,
    redact_log_paths: bool = False,
    log_redactor: PathRedactor | None = None,
) -> MCPServer:
    """Build the engrava MCP server with its tools registered.

    The returned server resolves its store from the environment when its
    lifespan starts and attempts to close the connection when the lifespan
    ends -- unless that attempt hits its bound on a genuinely wedged worker
    thread, in which case the process forces its own exit
    (:func:`_forced_exit_is_warranted`) instead of returning normally; see
    :meth:`~engrava_mcp.config.ResolvedStore.aclose` for what that bound is
    on every launch route. The read tools, the resources, and the prompts
    are always registered; the write tools are registered unless
    :func:`_read_only_enabled` reports a read-only deployment. The instructions
    ask the assistant to use the memory by itself unless
    :func:`_proactive_enabled` reports that this is turned off, and the
    descriptions of four tools change with them; the value is read here, so a
    later change of the variable does not affect the server that was built. Also
    quiets the ``httpx`` and ``httpcore`` loggers (see
    :func:`_quiet_http_client_logging`), so an embedding provider's own
    request logging does not reach stderr.

    Args:
        handle_sigint: Off by default.  Covers both SIGINT and SIGTERM.  When
            true, the lifespan records the open store in the module's signal
            state (:data:`_signal_state`) once ``resolve_store`` hands it back,
            and claims the store's close before ordinary shutdown closes it;
            the handler :func:`main` installs for the two signals
            (:func:`_on_signal`) reads both.  The lifespan never installs or
            restores a signal handler itself, and with the default it leaves
            the state alone, so an embedding application that builds a server
            keeps its own signal handling.
        redact_log_paths: Off by default.  When true, the lifespan installs a
            process-wide log record factory that keeps the database and
            configuration paths out of every log record
            (:func:`~engrava_mcp.redaction.redacting_log_records`) and restores
            the previous factory when it ends.  :func:`main` does not use it; it
            installs the factory itself and passes ``log_redactor``.  An
            embedding application owns its logging, so with the default no
            factory is installed and its records, their messages, arguments and
            exception info, are left exactly as created.
        log_redactor: ``None`` by default.  The redactor a caller that has already
            installed the log record factory (:func:`main`, which installs it before
            anything is built) hands in, so the lifespan adds the database path it
            reads from a configuration file to it and installs no second factory.
            ``redact_log_paths`` is ignored when it is given.

    Returns:
        A configured :class:`MCPServer` server ready to ``run()``.

    Raises:
        StoreResolutionError: If :data:`READ_ONLY_ENV_VAR` or
            :data:`PROACTIVE_ENV_VAR` holds a value that is not understood (see
            :func:`engrava_mcp.config._read_only_enabled` and
            :func:`engrava_mcp.config._proactive_enabled`).  Nothing has been set up
            and no store is resolved.

    """
    # Read once and reuse: this decides both how the store is opened (in
    # _resolve_route) and which tools register (in register_tools). Calling
    # _read_only_enabled() twice and independently would let the two disagree if
    # the environment changed between build_server() and serving: read-only
    # registration paired with a read-write store, or the reverse.  It is read
    # first, so a value that is not understood stops the build before anything is
    # set up.
    read_only = _read_only_enabled()
    # Read once, like read_only, so that the instructions and the descriptions always come
    # from the same set of texts.
    proactive = _proactive_enabled()
    _quiet_http_client_logging()
    provider = StoreProvider()
    redactor = log_redactor if log_redactor is not None else PathRedactor()
    install_factory = redact_log_paths and log_redactor is None

    @asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        resolved: ResolvedStore | None = None
        # Read here, once, and never again: this value selects the store that is opened and
        # it is the route a failure is marked with, so the two cannot differ.  The code a
        # configuration names runs inside the resolution and can change the environment,
        # and the startup summary must describe the route that selected the store, not
        # whatever the variables hold after the failure.
        route = _active_route()
        # Command-line launch only (redact_log_paths): a log record factory installed
        # before the store is resolved, so a record engrava logs while opening (it
        # can name the database path) is redacted, whichever handler writes it.
        with redacting_log_records(redactor) if install_factory else contextlib.nullcontext():
            try:
                try:
                    resolved = await _resolve_route(
                        route=route, read_only=read_only, redactor=redactor
                    )
                except Exception as exc:
                    # Marked here, at the point of failure, by provenance rather
                    # than by exception class. main()'s own summary
                    # (_describe_resolution_failure) recognises only
                    # _StartupResolutionError, never any of resolve_store's own
                    # exception types directly, so the same type raised anywhere
                    # else in this lifespan (a tool call, the shutdown close
                    # below) is never mistaken for a misconfigured deployment.
                    # Exception, never BaseException, so cancellation and
                    # KeyboardInterrupt pass through unmarked. See
                    # _StartupResolutionError's own docstring.
                    raise _StartupResolutionError(
                        route, _known_database_path(exc), read_only=read_only
                    ) from exc
                if handle_sigint:
                    # The record the signal handler reads.  A signal that lands
                    # before this assignment ends the process at once with no
                    # close; one that lands after it, with no close claimed,
                    # takes the bounded close (see _on_signal).
                    _signal_state.store = (loop, provider, resolved)
                # Logged once the store is actually ready, alongside
                # resolve_store's own two records (see engrava_mcp.config) --
                # which name the route but never a path or a config value, since
                # either can carry a secret. Read-only mode carries no such risk
                # to log unconditionally: it is a fixed deployment choice, not
                # anything read from the filesystem.
                logger.info("read-only mode: %s", "on" if read_only else "off")
                # In read-only mode the store is engrava's read-only view over a
                # connection SQLite itself opened read-only: a read cannot stage
                # a write there -- not even the deferred access-count update a
                # plain read would buffer on a store with access tracking on --
                # so read_only_hint=True is true on every configuration.
                store = resolved.store
                if isinstance(store, ReadOnlyEngrava):
                    provider.set_read_only(store)
                else:
                    provider.set(store)
                yield
            finally:
                provider.clear()
                if resolved is not None:
                    # Shield the connection teardown so it runs to completion
                    # even when the surrounding server task is being cancelled
                    # (as it is on stdio EOF).  Without the shield the database
                    # worker thread can outlive the event loop and raise on a
                    # late callback.
                    with anyio.CancelScope(shield=True):
                        if handle_sigint and next(_signal_state.closes) > 0:
                            # A signal claimed the close first; its task closes
                            # the store and ends the process, so this one waits
                            # for that.
                            await anyio.sleep_forever()
                        connection_close_hit_its_bound = await resolved.aclose()
                    forced_exit = _forced_exit_is_warranted(
                        connection_close_hit_its_bound=connection_close_hit_its_bound
                    )
                    if forced_exit:
                        # A genuine call terminates the process outright, so
                        # this line is untestable by construction; everything
                        # that decides to reach it -- the fact and the warning --
                        # is proven through _forced_exit_is_warranted instead
                        # (see its docstring and build_server's for why a wedged
                        # worker thread leaves no other way to end the process).
                        #
                        # tests/test_shutdown.py's TestForcedExitOnAWedgedShutdown
                        # does drive the real lifespan to this exact line, with
                        # os._exit monkeypatched so no real exit happens -- but
                        # coverage.py does not attribute the line even so (it
                        # follows a genuine anyio timeout-cancellation being
                        # caught, a combination coverage.py is known to
                        # under-report). The pragma reflects that measurement
                        # gap, not an actual absence of exercise.
                        os._exit(_FORCED_EXIT_CODE)  # pragma: no cover

    server: MCPServer = CuratedMCPServer(
        SERVER_NAME,
        version=_server_version(),
        instructions=_instructions(read_only=read_only, proactive=proactive),
        lifespan=lifespan,
    )
    register_resources(server, provider)
    register_prompts(server, provider)
    register_tools(server, provider, read_only=read_only, proactive=proactive)
    return server


#: The width, in characters, the ``--help`` text is laid out at.  Fixed, so the text is the
#: same whatever the width of the terminal or the value of ``COLUMNS``.
_HELP_WIDTH = 80


#: The ``--help`` description.  Written out line by line: the formatter keeps it as it is.
_HELP_DESCRIPTION = (
    "Serve an engrava memory store to an MCP client over stdio. The client starts\n"
    f"this command and sets its environment: {DB_PATH_ENV_VAR} or {CONFIG_ENV_VAR}\n"
    "is required."
)


#: The variables ``--help`` lists, each with what it does, in the order ``server.json``
#: declares them.
_HELP_ENVIRONMENT = (
    (DB_PATH_ENV_VAR, "the SQLite database file; use an absolute path"),
    (CONFIG_ENV_VAR, f"an engrava.yaml; takes precedence over {DB_PATH_ENV_VAR}"),
    (READ_ONLY_ENV_VAR, "1, true or yes: no write tools; opens the database read-only"),
    (
        PROACTIVE_ENV_VAR,
        "0, false or no: does not ask the assistant to use the memory by itself",
    ),
    (DEBUG_ENV_VAR, "1, true or yes: detailed startup diagnostics; logs show paths"),
)


#: The width of the variable names column of the ``--help`` text: the longest name.
_HELP_NAME_WIDTH = max(len(name) for name, _ in _HELP_ENVIRONMENT)


#: The ``--help`` text below the options: the variables, then where the documentation is.
_HELP_EPILOG = "\n".join(
    [
        "environment variables:",
        *(f"  {name:<{_HELP_NAME_WIDTH}}  {meaning}" for name, meaning in _HELP_ENVIRONMENT),
        "",
        "Documentation: https://docs.engrava.ai/guides/mcp/",
    ]
)


#: The message of a command line that argparse accepts but that is not exactly one of the four
#: arguments the program answers.
_ONE_ARGUMENT_MESSAGE = "give only one of -h, --help, -V or --version"


class _FixedWidthHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Lay the help out at :data:`_HELP_WIDTH` and keep the description and epilog as written."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, width=_HELP_WIDTH)


def _answer_command_line(arguments: Sequence[str]) -> None:
    """Answer the command line, or return when it holds no argument.

    The help and the version are chosen on the argument list as given, never on
    the flags argparse parses from it, so a cluster such as ``-hh`` or ``-VV`` is
    refused like any other list that is not exactly one of ``-h``, ``--help``,
    ``-V`` and ``--version``.  The parser does not use argparse's own ``help`` and
    ``version`` actions: they exit as soon as they are met, before argparse has
    rejected the rest of the line, so ``--bogus --help`` would exit 0.

    Args:
        arguments: The command line without the program name.

    Raises:
        SystemExit: Always, for a non-empty list.  With status 0 after the help
            text or the version line was written to standard output; with
            status 2 after a usage line and an error message were written to
            standard error.

    """
    if not arguments:
        return
    parser = argparse.ArgumentParser(
        prog="engrava-mcp",
        description=_HELP_DESCRIPTION,
        epilog=_HELP_EPILOG,
        formatter_class=_FixedWidthHelpFormatter,
        add_help=False,
        allow_abbrev=False,
    )
    parser.add_argument("-h", "--help", action="store_true", help="show this help message and exit")
    parser.add_argument(
        "-V", "--version", action="store_true", help="show program's version number and exit"
    )
    given = list(arguments)
    parser.parse_args(given)
    if given in (["-h"], ["--help"]):
        parser.print_help()
        raise SystemExit(0)
    if given in (["-V"], ["--version"]):
        try:
            engrava_version = importlib.metadata.version("engrava")
        except importlib.metadata.PackageNotFoundError:
            engrava_version = _UNKNOWN_VERSION
        sys.stdout.write(f"engrava-mcp {_server_version()} (engrava {engrava_version})\n")
        raise SystemExit(0)
    parser.error(_ONE_ARGUMENT_MESSAGE)


def main() -> None:
    """Run the engrava MCP server over stdio.

    This is the entry point of a program; an application that embeds the server uses
    :func:`build_server`, which installs no signal handler and starts no deadline thread.

    Reads ``sys.argv[1:]`` first, before any launch work.  ``-h`` or ``--help`` alone
    prints the usage and the environment variables to standard output and exits 0;
    ``-V`` or ``--version`` alone prints the engrava-mcp and engrava versions and exits 0;
    any other argument ends the process with status 2, nothing on standard output and
    a usage line and an error message on standard error.  In those cases no signal
    handler is installed, no store is resolved, no configuration file or database is
    opened and standard input is not read.  With no argument it checks
    :data:`READ_ONLY_ENV_VAR` and then :data:`PROACTIVE_ENV_VAR` next: a value that is not
    understood (anything but 1, true or yes, or 0, false, no or empty, surrounding whitespace
    and case ignored) ends the process with status 1 and, by default, one line on standard
    error, which does not repeat the value; with :data:`DEBUG_ENV_VAR` on, the traceback
    follows that line.  This is done
    before anything else, the engrava compatibility warning included.  With a value that is
    understood it serves, as described next.

    Starts the deadline thread (:func:`_enforce_deadline`), then installs
    :func:`_on_signal` as the SIGINT and SIGTERM handler before the server runs.
    On Windows only SIGINT gets it, because ending a process there runs no
    handler.  When the server ends, normally or by an exception, this function
    first claims the ending of the launch, then stops and joins the thread, and
    puts the dispositions found before back after that.  In this order this
    module's own handlers, which never raise, are still in place while the thread
    stops, where a default SIGINT handler could raise :class:`KeyboardInterrupt`.
    If the deadline thread claims the ending first, it ends the process before
    this function returns.  A disposition that was not installed
    from Python cannot be put back from Python: that signal is left with the
    system's default action, SIG_DFL.  A soft
    warning is emitted after the installs if the installed engrava
    version is outside the tested range, then the server is built with
    ``handle_sigint=True`` (see :func:`build_server`) and served on the stdio
    transport (the MCPServer default).  This is the console-script, the
    ``python -m engrava_mcp``, and the ``python -m engrava_mcp.server`` entry
    point.

    A misconfigured deployment -- neither configuration variable set, an
    invalid ``engrava.yaml``, a database file that cannot be opened, or any
    other failure the store resolution raises -- fails inside ``lifespan``'s own
    call to it, which marks that failure (whatever its type)
    as :class:`~engrava_mcp.config._StartupResolutionError` (see that
    class's docstring for why by provenance, not type), and reaches here
    wrapped in a ``BaseExceptionGroup``.
    :func:`~engrava_mcp.config._describe_resolution_failure` recognises
    exactly that marker and this function prints its one-line summary to
    stderr instead of the raw nested traceback, then exits with status 1.
    A SIGINT is ignored while the summary of a recognised failure is built and written
    (see :func:`_run_server`), so an interrupt cannot cut it short.
    Only what is known to be safe is printed by default -- never a path, and
    never a value a traceback could carry; see that function's own docstring
    for what each recognised cause contributes. Set :data:`DEBUG_ENV_VAR` to
    also print the full reason, the path(s), and the traceback. An unmarked
    failure (the resolution's own type raised anywhere other than that one
    call), a bug elsewhere, or more than one concurrent failure, is re-raised
    unchanged, so an unanticipated failure still shows its full detail
    rather than being silently flattened into a misleading one-liner.
    """
    _answer_command_line(sys.argv[1:])
    _refuse_unaccepted_values()
    _signal_state.reset()
    entries, endings = _signal_state.deadline, _signal_state.endings
    deadline = threading.Thread(
        target=_enforce_deadline, args=(entries, endings), name="engrava-mcp-deadline", daemon=True
    )
    previous = {}
    try:
        try:
            deadline.start()
            # Each disposition is recorded before it is replaced: the one it had, or
            # another signal's, can raise inside signal.signal after the replacement.
            previous[signal.SIGINT] = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_signal)
            if sys.platform != "win32":
                previous[signal.SIGTERM] = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _on_signal)
            # The factory is installed before anything is built and kept until main
            # returns, so the SDK's own construction, the event loop's startup and the
            # lifespan are all covered.  The paths named by the environment are known
            # now; the lifespan adds the database path a configuration file names once
            # it has read it.
            redactor = PathRedactor()
            for variable in (CONFIG_ENV_VAR, DB_PATH_ENV_VAR):
                redactor.add(os.environ.get(variable, ""))
            with redacting_log_records(redactor):
                _run_server(redactor)
        finally:
            # Claimed before anything else, so the deadline thread ends nothing from here
            # on, or has already claimed it and ends the process before main() returns.
            next(endings)
            entries.put(None)
            # False for a thread whose start was interrupted before it ran.  If that
            # thread does run, it finds the None and returns.
            if deadline.is_alive():
                deadline.join()
    finally:
        try:
            # SIGINT last, so that its default handler, which raises, cannot run before
            # SIGTERM is put back.
            if signal.SIGTERM in previous:
                _put_back(signal.SIGTERM, previous[signal.SIGTERM])
        finally:
            if signal.SIGINT in previous:
                _put_back(signal.SIGINT, previous[signal.SIGINT])


def _put_back(
    signum: signal.Signals, previous: Callable[[int, FrameType | None], object] | int | None
) -> None:
    """Restore the disposition :func:`main` found for a signal.

    Args:
        signum: The signal.
        previous: What :func:`signal.getsignal` reported before the install.  ``None``
            means a handler that was not installed from Python and cannot be put back
            from it; the signal then gets the system's default action, so that this
            module's handler does not stay behind.

    """
    signal.signal(signum, signal.SIG_DFL if previous is None else previous)


def _write_start_failure(summary: str, exc: BaseException) -> None:
    """Write the one line a start that stops says, and the traceback when debugging.

    A logger's reach depends on the embedding application's own logging configuration
    (see ``resolve_store``'s own INFO records); a fatal startup diagnostic the user must
    see cannot depend on that, so it is printed directly rather than logged.

    Args:
        summary: The line to write to standard error.
        exc: The failure; its traceback follows the line when :data:`DEBUG_ENV_VAR` is on.

    """
    print(summary, file=sys.stderr)  # noqa: T201 -- see the docstring above
    if _debug_enabled():
        traceback.print_exception(exc, file=sys.stderr)


def _refuse_unaccepted_values() -> None:
    """Stop the start, by default with one line and status 1, if a variable's value is refused.

    Checks :data:`READ_ONLY_ENV_VAR` and then :data:`PROACTIVE_ENV_VAR`, and stops at the
    first value that is not understood, so there is one line also when both are wrong.

    It runs before anything else is done for a launch: no signal handler is installed,
    nothing is resolved, no configuration file or database is opened or created and
    standard input is not read.  The value is not repeated in the line.  With
    :data:`DEBUG_ENV_VAR` on, the traceback follows the line.

    Raises:
        SystemExit: With status 1, after the line was written to standard error, when
            either variable holds a value that is not understood.

    """
    for check, refusal in (
        (_read_only_enabled, _READ_ONLY_VALUE_NOT_ACCEPTED),
        (_proactive_enabled, _PROACTIVE_VALUE_NOT_ACCEPTED),
    ):
        try:
            check()
        except StoreResolutionError as exc:
            _write_start_failure(f"engrava-mcp: {refusal}", exc)
            raise SystemExit(1) from exc


def _run_server(redactor: PathRedactor) -> None:
    """Run the server for :func:`main`, printing a recognised startup failure as one line.

    A SIGINT is ignored while the summary of a recognised startup failure is built and
    written, and the disposition it had is put back afterwards.  A SIGTERM is not
    ignored there: it ends the process, with the summary cut short.  Any other failure
    is re-raised at once, with the disposition untouched.

    Args:
        redactor: The redactor whose factory :func:`main` installed.

    """
    warn_if_engrava_out_of_range()
    try:
        build_server(handle_sigint=True, log_redactor=redactor).run()
    except BaseException as exc:
        if _startup_failure_marker(exc) is None:
            raise
        # From here until the summary is written, a SIGINT is ignored.  The process is
        # already ending, and an interrupt in the middle of building the summary would cut
        # it short: the handler main() installs ends the process at once with no summary,
        # and Python's own default raises KeyboardInterrupt, whose traceback carries the
        # text of the failure that the summary leaves out by default.  What the disposition
        # was is put back whatever happens below, and main() then puts back what it found.
        previous_disposition = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            summary = _describe_resolution_failure(exc)
            if summary is None:
                raise
            _write_start_failure(summary, exc)
        finally:
            signal.signal(signal.SIGINT, previous_disposition)
        raise SystemExit(1) from exc


if __name__ == "__main__":  # pragma: no cover - module-run guard; covered via `python -m`
    main()
