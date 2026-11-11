"""Store resolution for the engrava MCP server.

The MCP server is a standalone process that wraps engrava's public async
API.  It resolves a :class:`~engrava.SqliteEngravaCore` from environment
variables so the same server entry point can target either a fully
configured deployment (``engrava.yaml``) or a bare database file.

Two environment variables are recognised, in priority order:

``ENGRAVA_MCP_CONFIG``
    Path to an ``engrava.yaml`` file.  When set, the store is built with
    :meth:`SqliteEngravaCore.from_config`, which applies the configured
    embedding provider, vector backend, journal, and TTL settings.

``ENGRAVA_DB_PATH``
    Path to a SQLite database file.  When set (and ``ENGRAVA_MCP_CONFIG``
    is not), a connection is opened directly and the core schema is
    ensured.  No embedding provider or vector backend is configured, so
    hybrid search runs without its vector arm.  Search itself runs under
    engrava's default search policy, and no ``hooks_class`` is configured,
    so on-store extension hooks are not attached on this launch (see
    :func:`_resolve_from_db_path`).

:func:`resolve_store` returns a :class:`ResolvedStore` that bundles the
store with an :meth:`~ResolvedStore.aclose` coroutine.  Closing the
``ResolvedStore`` closes the store and, on the ``ENGRAVA_DB_PATH`` route, then
the connection this server opened for it (on the other route the store owns its
connection), so callers need not depend on store connection-ownership
internals.  What happens when that close does not go cleanly is described on
:meth:`ResolvedStore.aclose`.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import logging
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

import aiosqlite
import anyio
from engrava import (
    ConfigError,
    ConnectionQuarantinedError,
    SearchConfig,
    SqliteEngravaCore,
    WriteContentionError,
    load_config,
)

from engrava_mcp.provider import DEBUG_ENV_VAR, _debug_enabled

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

#: Module logger.  Startup diagnostics (e.g. the degraded-configuration
#: warning) are emitted through this so an operator sees why semantic search
#: is inert without it being fatal.
logger = logging.getLogger("engrava_mcp")

#: Environment variable naming an ``engrava.yaml`` config file.
CONFIG_ENV_VAR = "ENGRAVA_MCP_CONFIG"

#: Environment variable naming a bare SQLite database file.
DB_PATH_ENV_VAR = "ENGRAVA_DB_PATH"

#: SQLite ``busy_timeout`` (milliseconds) applied to the bare-``ENGRAVA_DB_PATH``
#: connection so a contended write waits for the lock instead of failing
#: immediately with "database is locked".  Mirrors the value
#: :meth:`SqliteEngravaCore.from_config` applies.
BUSY_TIMEOUT_MS = 5000

#: Message logged at startup when no embedding provider is resolved, so the
#: operator understands that semantic (vector) search is inert and how to
#: enable it.  Lexical FTS, the graph, and MindQL are unaffected.  The
#: journal is a separate knob (``journal: enabled: true`` in an
#: ``engrava.yaml``) this message deliberately does not claim either way:
#: it fires on the bare :data:`DB_PATH_ENV_VAR` route too, and that route
#: never has a journal at all.
_NO_PROVIDER_WARNING = (
    "No embedding provider configured: semantic (vector) search is inert; "
    "queries fall back to lexical full-text search. Full-text search, the "
    "graph, and MindQL are unaffected. To enable semantic search, declare "
    "an embedding provider in an engrava.yaml and point "
    f"{CONFIG_ENV_VAR} at it."
)

#: How long the connection close is waited on, in seconds.  Equal to the
#: library's default close bound.
_CONNECTION_CLOSE_TIMEOUT_SECONDS = 30.0

#: Logged when the store's close raised
#: :class:`~engrava.ConnectionQuarantinedError`.  The reason is the library's own
#: description of why the connection was quarantined, and is logged as given.
_STORE_QUARANTINED_AT_SHUTDOWN = "Closing the store reported a quarantined connection: %s"

#: Logged when the connection close did not finish within the bound.
_CONNECTION_CLOSE_TIMED_OUT = (
    "The database connection did not close within %s seconds; abandoning it."
)

#: Logged when closing the connection raised while the store's own close was failing.
_CONNECTION_CLOSE_FAILED = "Database connection cleanup also raised after the store close failed."

#: Entry-point group through which engrava extensions advertise themselves.
#: An extension that hooks the store is wired through the engrava config's
#: ``hooks_class``, so it can only be attached on the :data:`CONFIG_ENV_VAR`
#: launch.  Detection is generic over this group: engrava-mcp never imports,
#: names, or depends on any particular extension.
EXTENSIONS_ENTRY_POINT_GROUP = "engrava.extensions"

#: Logged when extension discovery itself fails.  Discovery is a diagnostic, so
#: it degrades to "nothing detected" rather than failing an otherwise working
#: launch; this line keeps that degradation from being silent in its turn.
_EXTENSION_DISCOVERY_FAILED = (
    "Could not read installed-package metadata, so this launch cannot report "
    "which engrava extensions are advertised: %s"
)


def _warn_softly(message: str, *args: object, exc_info: bool = False) -> None:
    """Emit a warning without letting the diagnostic change the outcome.

    Used by the two extension diagnostics, :data:`_NO_PROVIDER_WARNING`, and
    the shutdown warnings, deliberately.  All of them are non-fatal: each
    reports something about a store resolution that has otherwise succeeded,
    and none is worth failing that resolution over.  An operator who cannot be
    told about an unwired extension or a missing embedding provider is better
    off than one whose server refuses to start over the telling.  The shutdown
    warnings are used for the same reason: a diagnostic is not worth changing
    an outcome.  Handlers and filters are supplied by the embedding
    application and can raise, so emission is attempted rather than assumed.

    :data:`_NO_PROVIDER_WARNING` predates the other two: before it was routed
    through here, an embedding application could rely on a raising handler or
    filter failing a launch over it.  That reliance no longer holds.

    Delivery is therefore **best effort**.  What this guarantees is narrow and
    worth stating exactly: an :class:`Exception` raised while emitting cannot
    change the outcome of the operation that emitted the warning.  It does not
    guarantee that a line reaches anyone — that depends on a logging
    configuration this process does not own.

    Args:
        message: Warning message, possibly carrying ``%``-style placeholders.
        args: Values for those placeholders, formatted lazily by ``logging``.
        exc_info: Attach the exception being handled to the record, as
            ``logger.warning(..., exc_info=True)`` does.

    """
    # Suppressed rather than logged, because the logging channel is what
    # failed: there is nowhere left to report it to.
    with contextlib.suppress(Exception):
        logger.warning(message, *args, exc_info=exc_info)


class StoreResolutionError(RuntimeError):
    """Raised when no store can be resolved from the environment.

    Args:
        message: Human-readable description of the resolution failure.

    """


@dataclass(frozen=True)
class ResolvedStore:
    """A resolved store paired with its connection-cleanup coroutine.

    Attributes:
        store: The schema-ready ``SqliteEngravaCore`` to serve queries.
        _closer: Async callback that closes the store and, on the
            :data:`DB_PATH_ENV_VAR` launch, then the connection this server
            opened for it.  Reports whether that connection close abandoned a
            wedged worker rather than closing cleanly (see :meth:`aclose`).

    """

    store: SqliteEngravaCore
    _closer: Callable[[], Awaitable[bool]]

    async def aclose(self) -> bool:
        """Close the store, then the underlying database connection.

        On the :data:`DB_PATH_ENV_VAR` launch the store is built around a
        connection this server opened and the store does not own, so the
        connection is closed here, after the store.  Its close is attempted
        whichever way the store's close ends, and that attempt is bounded: when
        the bound expires the connection is abandoned, a warning is logged, and
        this method stops waiting for it.  On the :data:`CONFIG_ENV_VAR` launch
        the store owns its connection and closing the store is all this method
        does.

        If closing the store raises
        :class:`~engrava.ConnectionQuarantinedError`, a best-effort warning
        carrying the library's reason is emitted and this method returns
        ``False`` instead of raising it -- but only when that close does not
        leave a wedged worker thread behind.  On the :data:`CONFIG_ENV_VAR`
        launch it can: the store owns its connection there, so its own close
        applies its own internal bound on the very same worker, and the
        library's own :class:`~engrava.ConnectionQuarantinedError` raised
        *from that close* is verified (at the library's own source) to mean
        exactly that bound expiring with the physical close still not done --
        never a benign quarantine for some unrelated reason.  That case is
        caught and reported ``True`` before it ever reaches this method (see
        :func:`resolve_store`'s own closer for the :data:`CONFIG_ENV_VAR`
        launch); what reaches this ``except`` clause is therefore only ever
        the :data:`DB_PATH_ENV_VAR` launch's own residual case, where the
        store never owned the connection this server is asking about at all,
        so a quarantine reported here carries no relationship to it.

        Warnings are best effort: an :class:`Exception` raised while emitting
        one is dropped and changes nothing else about the outcome.

        Returns:
            Whether the connection close abandoned a worker thread that never
            answered within its bound, rather than closing cleanly -- either
            :data:`_CONNECTION_CLOSE_TIMEOUT_SECONDS` on the
            :data:`DB_PATH_ENV_VAR` launch, or the store's own
            ``close_timeout_seconds`` on the :data:`CONFIG_ENV_VAR` launch.
            ``False`` on a clean close, and on the
            :class:`~engrava.ConnectionQuarantinedError` path above (the
            :data:`DB_PATH_ENV_VAR` launch's residual case only -- see it for
            why).  This is the fact ``server.py``'s ``lifespan`` uses to
            decide whether the worker is genuinely wedged and the process
            must force its own exit — callers that do not need that decision
            (every test in ``tests/test_shutdown.py`` that calls this method
            directly) are free to ignore it.

        Raises:
            Exception: Anything the store's close raises other than
                :class:`~engrava.ConnectionQuarantinedError`; and, when the
                store closed cleanly, anything the connection's own close
                raises.  If the connection's close also raises an
                :class:`Exception` while the store's close is failing, that
                exception does not replace the store's; anything else it
                raises does.

        """
        try:
            return await self._closer()
        except ConnectionQuarantinedError as exc:
            _warn_softly(_STORE_QUARANTINED_AT_SHUTDOWN, exc.reason)
            return False


class _ActiveRoute(NamedTuple):
    """Which environment variable supplies :func:`resolve_store`'s store, and its value.

    Attributes:
        variable: :data:`CONFIG_ENV_VAR` or :data:`DB_PATH_ENV_VAR` --
            whichever :func:`resolve_store` would honour right now.
        value: The value read from that variable.

    """

    variable: str
    value: str


def _active_route() -> _ActiveRoute | None:
    """Report which environment variable :func:`resolve_store` would honour, and its value.

    The single source of truth for the :data:`CONFIG_ENV_VAR`-before-
    :data:`DB_PATH_ENV_VAR` priority: :func:`resolve_store` itself calls this
    rather than re-reading the two variables independently, so the priority
    can never drift between the two.

    Returns:
        The active variable and its value, or ``None`` when neither is set.

    """
    config_path = os.environ.get(CONFIG_ENV_VAR)
    if config_path:
        return _ActiveRoute(CONFIG_ENV_VAR, config_path)
    db_path = os.environ.get(DB_PATH_ENV_VAR)
    if db_path:
        return _ActiveRoute(DB_PATH_ENV_VAR, db_path)
    return None


async def resolve_store() -> ResolvedStore:
    """Resolve a store from the environment.

    Resolution honours :data:`CONFIG_ENV_VAR` first, then
    :data:`DB_PATH_ENV_VAR` (:func:`_active_route`).

    Logs two ``INFO`` records on the ``engrava_mcp`` logger for whichever route
    is taken: one immediately after the route is chosen, naming only the
    environment variable's own name (``ENGRAVA_MCP_CONFIG`` or
    ``ENGRAVA_DB_PATH``), and one once the store is constructed, giving the
    time the store took to open. Neither record includes a path or anything
    read from an ``engrava.yaml`` -- a path or a config value can carry a
    secret, and the variable name alone tells an operator which route opened.

    Returns:
        A :class:`ResolvedStore` whose :meth:`~ResolvedStore.aclose` closes the
        store and, on the :data:`DB_PATH_ENV_VAR` launch, then the connection
        this server opened for it.

    Raises:
        StoreResolutionError: If neither environment variable is set.
        ConfigError: If the configured ``engrava.yaml`` is invalid.

    """
    route = _active_route()
    if route is not None and route.variable == CONFIG_ENV_VAR:
        config_path = route.value
        start = monotonic()
        logger.info("opening the store from %s", CONFIG_ENV_VAR)
        config = load_config(config_path)
        if config.embeddings is None or config.embeddings.provider is None:
            _warn_softly(_NO_PROVIDER_WARNING)
        try:
            store = await SqliteEngravaCore.from_config(config_path)
        except Exception as exc:
            # Recorded here, on the exception instance itself, because this
            # function must keep raising its caller's own exception type
            # unchanged (see _describe_resolution_failure's isinstance
            # dispatch) -- an attribute is the only place left to carry the
            # extra context. See _attach_known_database_path.
            _attach_known_database_path(exc, str(config.database_path))
            raise
        logger.info("store ready in %.2f s", monotonic() - start)

        async def _closer() -> bool:
            """Close the store, reporting whether its own bound abandoned a wedged worker.

            The store owns its connection here, so ``store.close()`` performs
            the whole close, including its own internal bound on that same
            non-daemon aiosqlite worker thread.  Verified at the library's own
            source (``SqliteEngravaCore.close`` / ``_finish_close_wait``): the
            *only* place ``close()`` raises
            :class:`~engrava.ConnectionQuarantinedError` from within itself is
            when its own wait for the physical close exceeds
            ``close_timeout_seconds`` with that task still not done -- the
            task is never cancelled, only abandoned, so it keeps running (or
            not) in the background exactly like :func:`_close_connection`
            leaves the :data:`DB_PATH_ENV_VAR` route's own connection.  There
            is therefore no other, benign reason for ``close()`` itself to
            raise this here, and it is caught and reported as a wedge rather
            than left to :meth:`ResolvedStore.aclose`'s own catch, which is
            the correct default only for a caller that cannot make this same
            guarantee (see the :data:`DB_PATH_ENV_VAR` route, where
            ``store.close()`` never owns the connection at all).

            Returns:
                ``True`` when ``store.close()`` raised
                :class:`~engrava.ConnectionQuarantinedError` -- always a report
                of its own bound expiring with the worker not answering.
                ``False`` on a clean close.

            """
            try:
                await store.close()
            except ConnectionQuarantinedError as exc:
                _warn_softly(_STORE_QUARANTINED_AT_SHUTDOWN, exc.reason)
                return True
            return False

        return ResolvedStore(store=store, _closer=_closer)

    if route is not None and route.variable == DB_PATH_ENV_VAR:
        db_path = route.value
        start = monotonic()
        logger.info("opening the store from %s", DB_PATH_ENV_VAR)
        resolved = await _resolve_from_db_path(db_path)
        logger.info("store ready in %.2f s", monotonic() - start)
        return resolved

    msg = (
        "No engrava store configured. Set "
        f"{CONFIG_ENV_VAR} to an engrava.yaml path or "
        f"{DB_PATH_ENV_VAR} to a SQLite database path."
    )
    raise StoreResolutionError(msg)


#: Attribute name used by :func:`_attach_known_database_path` /
#: :func:`_known_database_path` to carry the ``database.path`` a
#: :data:`CONFIG_ENV_VAR` resolution had already read from the yaml, across
#: whatever exception :meth:`SqliteEngravaCore.from_config` then raises.
_KNOWN_DATABASE_PATH_ATTR = "_engrava_mcp_known_database_path"


def _attach_known_database_path(exc: Exception, database_path: str) -> None:
    """Record a database path already read from the yaml, on the exception itself.

    :func:`resolve_store` must keep raising whatever type its own callees
    raise, unchanged -- that is the only thing :func:`_describe_resolution_failure`
    can still ``isinstance``-check once ``lifespan`` has marked the failure
    (see :class:`_StartupResolutionError`) -- so the exception instance is
    the one place left to carry this extra context forward.

    Args:
        exc: The exception :meth:`SqliteEngravaCore.from_config` raised.
        database_path: The ``database.path`` :func:`resolve_store` had
            already read from the yaml before that call failed.

    """
    setattr(exc, _KNOWN_DATABASE_PATH_ATTR, database_path)


def _known_database_path(exc: BaseException) -> str | None:
    """Read back what :func:`_attach_known_database_path` recorded, if anything.

    Args:
        exc: The exception to inspect.

    Returns:
        The database path, or ``None`` if none was attached.

    """
    value = getattr(exc, _KNOWN_DATABASE_PATH_ATTR, None)
    return value if isinstance(value, str) else None


class _StartupResolutionError(Exception):
    """Marks a failure of :func:`resolve_store`'s own call, by provenance, not type.

    Raised only by ``lifespan``'s wrapper around its one call to
    :func:`resolve_store` (see ``build_server`` in ``server.py``), chained
    ``from`` whatever :func:`resolve_store` actually raised -- any
    :class:`Exception`, not only the three best-understood cases
    (:class:`StoreResolutionError`, :class:`~engrava.ConfigError`,
    :class:`sqlite3.OperationalError`); a bare :class:`Exception` catch,
    never :class:`BaseException`, so cancellation and
    :class:`KeyboardInterrupt` pass through unmarked. ``main`` recognises
    only this type when deciding whether to summarise a startup failure into
    one line (:func:`_describe_resolution_failure`) -- never the underlying
    type directly -- so the same underlying type raised anywhere else (a
    tool call, a shutdown close) keeps its own full traceback instead of
    being mistaken for a misconfigured deployment.

    Attributes:
        route: Which variable was active, and its value, when
            :func:`resolve_store` failed -- captured here, at the point of
            failure, rather than re-derived later from the environment, which
            could have changed by the time a caller gets around to asking.
            ``None`` when neither variable was set (the
            :class:`StoreResolutionError` case).
        database_path: The ``database.path`` :func:`resolve_store` had
            already read from a :data:`CONFIG_ENV_VAR` yaml before failing
            later, on :meth:`SqliteEngravaCore.from_config` -- see
            :func:`_known_database_path`. ``None`` whenever that has not
            happened: the :data:`DB_PATH_ENV_VAR` route (there is no yaml to
            read), or a :data:`CONFIG_ENV_VAR` failure before the yaml itself
            was read.

    """

    def __init__(self, route: _ActiveRoute | None, database_path: str | None) -> None:
        self.route = route
        self.database_path = database_path
        super().__init__("engrava-mcp: store resolution failed")


#: The client-facing stand-in for engrava's own :class:`~engrava.ConfigError`
#: text by default: that text is free-form and many of its raise sites echo
#: a value straight from the yaml -- not only a path: a YAML syntax error
#: quotes the offending line, a bad scalar document echoes the whole file,
#: and a bad enum value (e.g. ``extensions.vector.backend``) names itself.
#: Each is exactly the secret risk :func:`resolve_store`'s own startup
#: logging already guards. :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` opts
#: into the real text instead of this stand-in.
_CONFIG_INVALID_MESSAGE = "the file is not a valid engrava configuration"

#: Debug-opt-in hint for a failure whose reason is already shown by default
#: (:class:`sqlite3.OperationalError`'s own text never carries a path).
_DEBUG_HINT_PATH_ONLY = f" Set {DEBUG_ENV_VAR}=1 to print the path and the traceback."

#: Debug-opt-in hint for a failure whose reason is itself withheld by default
#: (:class:`~engrava.ConfigError`'s own text can carry a value).
_DEBUG_HINT_REASON_AND_PATH = (
    f" Set {DEBUG_ENV_VAR}=1 to print the reason, the path and the traceback."
)


def _single_leaf_exception(exc: BaseException) -> BaseException | None:
    """Return the sole leaf exception nested in ``exc``, or ``None`` if there is not exactly one.

    A lifespan failure always arrives wrapped in at least one
    :class:`BaseExceptionGroup` -- the MCP SDK's stdio transport runs the
    lifespan inside an ``anyio`` task group, and a task group that sees one
    failure still reports it as a group of one. Recurses through every
    level of nesting and returns the single exception at the bottom, so a
    caller can describe the real cause rather than the wrapper. Returns
    ``None``, rather than guessing, when any level holds more than one
    exception -- a concurrent failure is not this function's to collapse
    into one line.

    Args:
        exc: The exception to unwrap.

    Returns:
        The one leaf exception, or ``None``.

    """
    if not isinstance(exc, BaseExceptionGroup):
        return exc
    leaves: list[BaseException] = []
    for sub in exc.exceptions:
        leaf = _single_leaf_exception(sub)
        if leaf is None:
            return None
        leaves.append(leaf)
    return leaves[0] if len(leaves) == 1 else None


def _path_labels(route: _ActiveRoute, database_path: str | None) -> str:
    """Build the labelled, debug-only path text for a failure summary.

    For :data:`DB_PATH_ENV_VAR` there is only ever the one path. For
    :data:`CONFIG_ENV_VAR`, :func:`resolve_store` may have read as far as
    ``database.path`` inside the yaml before failing later, on
    :meth:`SqliteEngravaCore.from_config`; when it has, both paths are shown,
    labelled, since they can differ (see :func:`_known_database_path`).

    Args:
        route: The variable and value :func:`resolve_store` was using.
        database_path: The database path read from the yaml, if known (see
            :class:`_StartupResolutionError`).

    Returns:
        The labelled path text, always starting with a leading space.

    """
    if route.variable == DB_PATH_ENV_VAR:
        return f" Path: {route.value}."
    text = f" Config path: {route.value}."
    if database_path is not None:
        text += f" Database path: {database_path}."
    return text


def _describe_config_error(
    cause: ConfigError, route: _ActiveRoute, database_path: str | None, *, reveal: bool
) -> str:
    """Build the one-line summary for a ``ConfigError`` raised by ``resolve_store``.

    engrava's own message is withheld by default (:data:`_CONFIG_INVALID_MESSAGE`'s
    own docstring explains why) and echoed verbatim, with the path(s)
    appended, once :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Args:
        cause: The caught configuration failure.
        route: The variable and value :func:`resolve_store` was using.
        database_path: Forwarded to :func:`_path_labels`. Known (not
            ``None``) whenever :func:`resolve_store`'s own initial
            ``load_config`` call succeeded -- ``SqliteEngravaCore.from_config``
            also raises ``ConfigError`` later, while importing a dotted
            ``hooks_class`` or resolving an embedding provider, and by then
            the path has already been read.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message.

    """
    opener = f"engrava-mcp: cannot load the configuration named by {route.variable}: "
    if not reveal:
        return f"{opener}{_CONFIG_INVALID_MESSAGE}.{_DEBUG_HINT_REASON_AND_PATH}"
    return f"{opener}{_CONFIG_INVALID_MESSAGE}. {cause}{_path_labels(route, database_path)}"


def _describe_operational_error(
    cause: sqlite3.OperationalError, route: _ActiveRoute, database_path: str | None, *, reveal: bool
) -> str:
    """Build the one-line summary for a ``sqlite3.OperationalError`` raised by ``resolve_store``.

    Args:
        cause: The caught database-open failure. Its own text is always safe
            to echo: verified empirically, none of SQLite's own messages for
            a database file that cannot be opened embed the path.
        route: The variable and value :func:`resolve_store` was using.
        database_path: Forwarded to :func:`_path_labels`.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message.

    """
    reason = str(cause)
    opener = (
        f"cannot open the database named by {DB_PATH_ENV_VAR}"
        if route.variable == DB_PATH_ENV_VAR
        else f"cannot open the database configured by {CONFIG_ENV_VAR}"
    )
    advice = (
        " The parent directory must exist and be writable."
        if reason == "unable to open database file"
        else ""
    )
    path_note = _path_labels(route, database_path) if reveal else ""
    hint = "" if reveal else _DEBUG_HINT_PATH_ONLY
    return f"engrava-mcp: {opener}: {reason}.{advice}{path_note}{hint}"


#: Prefixes of the step names engrava's own open writes itself: its core migration
#: steps and the sqlite-vec index steps. They name no path or configured value, so
#: they are shown by default.
_ENGRAVA_OWN_STEP_PREFIXES = ("core ", "sqlite-vec ")


def _shown_open_step(operation: str, *, reveal: bool) -> str:
    """Return the open step a write-contention summary names.

    An extension migration step carries the extension's manifest name and a
    migration file name, which come from configuration, so by default it is
    named only as an extension migration step. Any other step this server does
    not know is not echoed either.

    Args:
        operation: ``WriteContentionError.operation``.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The words to show for the step.

    """
    if reveal or operation.startswith(_ENGRAVA_OWN_STEP_PREFIXES):
        return operation
    if operation.startswith("extension migration"):
        return "an extension migration step"
    return "a step of opening the store"


def _describe_write_contention(
    cause: WriteContentionError, route: _ActiveRoute, database_path: str | None, *, reveal: bool
) -> str:
    """Build the one-line summary for a ``WriteContentionError`` raised while the store opens.

    Opening a store can wait for another connection to the database, in a schema or
    extension migration step, in the sqlite-vec index setup, or in an index
    rebuild. The other connection may be writing or, without WAL, only reading:
    a reader's shared lock also blocks a migration's commit, so the message names
    no lock type. When that wait is spent the open stops, and engrava names the step
    it was in. engrava's own core and index step names carry no path or
    configured value and are shown by default; an extension migration step
    names configured values, so it is shown in full only with
    :data:`~engrava_mcp.provider.DEBUG_ENV_VAR`, as is the path.

    Args:
        cause: The caught open failure.
        route: The variable and value :func:`resolve_store` was using.
        database_path: Forwarded to :func:`_path_labels`.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message.

    """
    step = _shown_open_step(cause.operation, reveal=reveal)
    text = (
        f"engrava-mcp: cannot open the store named by {route.variable}: another "
        "connection is keeping the database busy, and the wait ran out during "
        f"{step}. Nothing was lost, and the next start carries on from "
        "the last step that finished. Wait for the other process to finish, or "
        "stop it, then start the server again."
    )
    if reveal:
        return f"{text}{_path_labels(route, database_path)}"
    return f"{text}{_DEBUG_HINT_PATH_ONLY}"


def _describe_os_error(
    cause: OSError, route: _ActiveRoute, database_path: str | None, *, reveal: bool
) -> str:
    """Build the one-line summary for an ``OSError`` raised by ``resolve_store``.

    Covers ``IsADirectoryError``, ``PermissionError`` and the rest of the
    ``OSError`` family, from reading the configuration file or opening the
    database. By default only ``strerror`` is shown (for example "Is a
    directory", "Permission denied") -- never ``filename``, which is exactly
    the path this function must not leak unasked.

    Args:
        cause: The caught OS-level failure.
        route: The variable and value :func:`resolve_store` was using.
        database_path: Forwarded to :func:`_path_labels`.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message.

    """
    opener = f"engrava-mcp: cannot open the store named by {route.variable}: "
    if not reveal:
        reason = cause.strerror or type(cause).__name__
        return f"{opener}{reason}.{_DEBUG_HINT_REASON_AND_PATH}"
    return f"{opener}{cause}{_path_labels(route, database_path)}"


def _describe_unexpected_error(
    cause: Exception, route: _ActiveRoute, database_path: str | None, *, reveal: bool
) -> str:
    """Build the one-line summary for a ``resolve_store`` failure of an unrecognised type.

    Names only the failing type by default -- never the exception's own
    text, which could say anything, including a path or a configured value.

    Args:
        cause: The caught failure, of a type this module has no specific
            handling for.
        route: The variable and value :func:`resolve_store` was using.
        database_path: Forwarded to :func:`_path_labels`.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message.

    """
    opener = (
        f"engrava-mcp: could not open the store named by {route.variable} ({type(cause).__name__})"
    )
    if not reveal:
        return f"{opener}.{_DEBUG_HINT_REASON_AND_PATH}"
    return f"{opener}: {cause}{_path_labels(route, database_path)}"


# PLR0911 (too many returns) and C901 (branch count) are waived here, and for the same reason
# errors.py's _tool_errors waives mccabe complexity: this is a flat
# translation table from cause type to message, not branching logic -- each
# early return is a distinct, independently testable case, and collapsing
# them into one assignment-then-return would not reduce what the function
# actually does, only how it is laid out.
def _describe_resolution_failure(exc: BaseException) -> str | None:  # noqa: C901, PLR0911
    """Build a one-line, actionable summary for ``resolve_store``'s own failure.

    Recognises only :class:`_StartupResolutionError` -- never any of
    :func:`resolve_store`'s own exception types directly -- so a failure of
    one of those types arising from anywhere other than ``lifespan``'s own
    call to :func:`resolve_store` (a tool call, a shutdown close) is never
    mistaken for a misconfigured deployment; see
    :class:`_StartupResolutionError`'s own docstring for why that
    distinction is the point. More than one concurrent failure is reported
    as ``None`` so the caller lets it propagate with its full traceback
    rather than risk an incomplete or misleading summary -- whether the
    concurrency is at the top level (:func:`_single_leaf_exception` applied
    to ``exc`` itself) or inside :func:`resolve_store`'s own call (the same
    function applied again to the marker's ``__cause__``, since a callee
    such as :meth:`SqliteEngravaCore.from_config` can run its own task group
    and raise its own multi-leaf group).

    Every cause gets *some* one-line summary by default -- what differs is
    how much of the cause itself is safe to say without
    :data:`~engrava_mcp.provider.DEBUG_ENV_VAR`, since a traceback, a path,
    or a configured value can all carry a secret:

    - :class:`StoreResolutionError`: its own text, already path-free and
      already naming both variables.
    - :class:`~engrava.ConfigError`: a fixed, generic line
      (:data:`_CONFIG_INVALID_MESSAGE`'s own docstring explains why its own
      text is withheld).
    - :class:`sqlite3.OperationalError`: its own text, verified never to
      carry a path.
    - :class:`~engrava.WriteContentionError`: the step the open was in, which
      names a migration or index step and no path or configured value.
    - :class:`OSError`: ``strerror`` only (for example "Is a directory"),
      never ``filename``.
    - Anything else: only the exception's class name.

    With debug on, the full reason, the path(s) :func:`_path_labels` can
    name, and (separately, by the caller) the traceback, all follow.

    Args:
        exc: The exception caught at the top of the process -- typically a
            ``BaseExceptionGroup`` nesting the real cause (see
            :func:`_single_leaf_exception`).

    Returns:
        The one-line message, or ``None``.

    """
    leaf = _single_leaf_exception(exc)
    if not isinstance(leaf, _StartupResolutionError):
        return None

    cause = leaf.__cause__
    if cause is not None:
        # resolve_store's own callees can raise a concurrent failure of their
        # own (an anyio task group inside SqliteEngravaCore.from_config, for
        # example) -- unwrap it exactly as the top-level BaseExceptionGroup
        # already is, so a single real cause is described and a genuinely
        # concurrent one is not collapsed into one misleading line (it would
        # otherwise reach the "anything else" branch below, naming only
        # "ExceptionGroup" and nothing about either real failure).
        cause = _single_leaf_exception(cause)
    if cause is None:
        return None

    if isinstance(cause, StoreResolutionError):
        # Already path-free and already names both variables.
        return f"engrava-mcp: {cause}"

    route = leaf.route
    if route is None:
        # Neither variable was set when resolve_store failed, so none of the
        # branches below could have been the cause.
        return None

    reveal = _debug_enabled()
    database_path = leaf.database_path
    if isinstance(cause, ConfigError):
        return _describe_config_error(cause, route, database_path, reveal=reveal)
    if isinstance(cause, sqlite3.OperationalError):
        return _describe_operational_error(cause, route, database_path, reveal=reveal)
    if isinstance(cause, WriteContentionError):
        return _describe_write_contention(cause, route, database_path, reveal=reveal)
    if isinstance(cause, OSError):
        return _describe_os_error(cause, route, database_path, reveal=reveal)
    if isinstance(cause, Exception):
        return _describe_unexpected_error(cause, route, database_path, reveal=reveal)
    return None


class _ExtensionScan(NamedTuple):
    """The outcome of reading the extensions entry-point group.

    Attributes:
        names: Advertised extension names, sorted.  Empty when none is
            advertised or the read failed.
        read_failure: The error that stopped the read, or ``None``.

    """

    names: list[str]
    read_failure: Exception | None


def _scan_advertised_extensions() -> _ExtensionScan:
    """Name the engrava extensions installed packages advertise.

    Only the entry point's *presence* is read: taking ``name`` off the metadata
    is the whole detection, so engrava-mcp itself never calls ``load()``, reads
    the entry point's target, or imports it.  That keeps this server uncoupled
    from any extension's shape.

    The promise is bounded to what this code does, not to what happens while it
    reads: enumerating metadata runs whatever distribution finders are
    installed, and a finder-supplied ``name`` is free to execute anything it
    likes.  What is guaranteed is that engrava-mcp never reaches for the entry
    point's target.

    It also bounds what can be *concluded*: this reports what distributions
    advertise, which is not the same as an extension that is importable, or
    that hooks the store at all.

    Every :class:`Exception` from the read is captured and returned rather than
    propagated.  Reading distribution metadata can fail on a broken install or
    an unusual distribution finder, and a diagnostic must not take down a launch
    that is otherwise working.  The guard covers the whole read — the lookup,
    iterating what it returns, taking each name, and coercing it to text —
    because a custom finder can raise at any of those points, not only at the
    call.  The coercion is what lets callers treat the result as plain strings:
    a finder is free to hand back a name that is not one, and a diagnostic must
    not be the thing that fails on it.

    Nothing is logged here.  The caller decides when to report, which is what
    keeps a failed launch as quiet as it was before this diagnostic existed.

    Returns:
        The scan outcome.  Names are sorted, so a report does not depend on
        metadata iteration order.

    """
    try:
        names = sorted(
            str(entry_point.name)
            for entry_point in importlib.metadata.entry_points(group=EXTENSIONS_ENTRY_POINT_GROUP)
        )
    except Exception as exc:  # noqa: BLE001 - see above; BaseException is deliberately not caught
        return _ExtensionScan(names=[], read_failure=exc)
    return _ExtensionScan(names=names, read_failure=None)


def _report_extensions(scan: _ExtensionScan) -> None:
    """Report a scan, if there is anything to say about it.

    Args:
        scan: The outcome of :func:`_scan_advertised_extensions`.

    """
    if scan.read_failure is not None:
        _warn_softly(_EXTENSION_DISCOVERY_FAILED, scan.read_failure)
    elif scan.names:
        _warn_softly(_unwired_extensions_warning(scan.names))


def _unwired_extensions_warning(names: Sequence[str]) -> str:
    """Build the warning for extensions this launch cannot wire.

    Deliberately about the *launch*, not about the extensions: entry-point
    metadata says a distribution advertises an extension, not what it does.  So
    the message says "advertise", says this mode is intentional rather than
    broken, and tells an operator who wanted nothing from extensions that there
    is nothing to do.

    Args:
        names: Advertised names of the installed extensions.

    Returns:
        A message naming them, the launch that will not wire them, and the
        launch that can.

    """
    return (
        f"Installed packages advertise Engrava extension(s): {', '.join(names)}. "
        f"{DB_PATH_ENV_VAR} intentionally does not configure store hooks; to "
        "enable an extension's store hooks, launch with "
        f"{CONFIG_ENV_VAR} and an engrava.yaml setting hooks.class. "
        "Otherwise no action is needed."
    )


async def _configure_connection(connection: aiosqlite.Connection) -> None:
    """Bring a freshly opened connection to the state store resolution needs.

    Applies the concurrency pragmas that put the connection at parity with
    :meth:`SqliteEngravaCore.from_config` — WAL journal, enforced foreign keys,
    ``busy_timeout`` so a contended write waits for the lock instead of failing
    immediately, and ``synchronous=NORMAL`` (the safe, faster WAL setting) — and
    installs the row factory the store expects.

    Factored out of :func:`_resolve_from_db_path` so a caller that needs a
    connection prepared *identically* to the resolved one gets it from here
    rather than re-listing the pragmas, which would drift.

    Args:
        connection: The connection to configure, in place.

    """
    await connection.execute("PRAGMA journal_mode=WAL")
    await connection.execute("PRAGMA foreign_keys=ON")
    await connection.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    await connection.execute("PRAGMA synchronous=NORMAL")
    connection.row_factory = aiosqlite.Row


async def _close_connection(connection: aiosqlite.Connection) -> bool:
    """Close a connection, giving up the wait after the bound.

    The bound is :data:`_CONNECTION_CLOSE_TIMEOUT_SECONDS`.  When it expires a
    warning is logged and the connection is abandoned.  Anything the close
    itself raises propagates.

    Args:
        connection: The connection to close.

    Returns:
        Whether the bound expired before the close finished -- an abandoned
        wait on a worker that never answered, not a clean close.  The caller
        decides what abandoning it means; this function only reports whether
        it happened.

    """
    with anyio.move_on_after(_CONNECTION_CLOSE_TIMEOUT_SECONDS) as scope:
        await connection.close()
    if scope.cancelled_caught:
        _warn_softly(_CONNECTION_CLOSE_TIMED_OUT, _CONNECTION_CLOSE_TIMEOUT_SECONDS)
    return scope.cancelled_caught


async def _resolve_from_db_path(db_path: str) -> ResolvedStore:
    """Open a database file and build a store over it.

    The connection is configured by :func:`_configure_connection`.  The
    bare-database path configures no embedding provider, so semantic search is
    inert and a warning is logged.

    It also carries no ``hooks_class``, so an installed engrava extension that
    hooks the store cannot be attached here and would otherwise sit inert with
    no signal at all.  When extension metadata can be read and advertises any
    extension, a second warning names it and points at the launch where a store
    hook can be configured; when reading it fails, the failure is reported
    instead — :func:`_scan_advertised_extensions` states exactly which failures
    that covers and :func:`_warn_softly` what "reported" is worth.  The scan runs
    before the connection is opened and is reported only once the store is
    built, so a launch that fails on the way to a store says nothing about
    extensions — exactly as it said nothing before this diagnostic existed.

    This path deliberately does **not** wire hooks itself: it has no
    configuration channel, and giving it one is a different change.

    **"Zero-config" here means engrava's default search policy**, not "a store
    handed no search configuration".  The two are not the same: a store built
    without a :class:`~engrava.SearchConfig` resolves its recency fusion weight
    to ``0.0``, which silently disables the transaction-time recency signal that
    ``search_memory``'s ``recency_now`` argument selects — the argument would be
    accepted and have no effect.  Passing a default ``SearchConfig`` gives this
    launch the search policy an ``engrava.yaml`` declaring no ``search`` section
    resolves to.  It equalises the *policy* only: a yaml that also configures an
    embedding provider or a vector backend can rank differently, because this
    launch configures neither.

    Args:
        db_path: Filesystem path to a SQLite database file.

    Returns:
        A :class:`ResolvedStore` whose cleanup closes the opened
        connection.

    """
    # Scanned before the connection is opened, not after. The scan needs nothing
    # from the store, and doing it here keeps it outside the window where a
    # connection exists that no caller can yet close — so the cleanup below is
    # exactly the one this path always had.
    scan = _scan_advertised_extensions()
    connection = await aiosqlite.connect(str(Path(db_path)))
    try:
        await _configure_connection(connection)
        store = SqliteEngravaCore(connection, search_config=SearchConfig())
        await store.ensure_schema()
    except Exception:
        await connection.close()
        raise
    # Guarded, and guarded here rather than by widening the block above. Between
    # a successful build and the return, the connection exists and no caller can
    # close it; anything unwinding through either line below would strand it.
    # An ordinary failure cannot: both lines go through _warn_softly, so an
    # Exception raised while emitting is absorbed there. A cancellation is not
    # absorbed, and is caught here instead, so the connection is closed before
    # it is re-raised.
    try:
        _warn_softly(_NO_PROVIDER_WARNING)
        _report_extensions(scan)
    except BaseException:
        # An ordinary failure to close is suppressed so it cannot replace the
        # exception the caller is actually being told about — a cancellation is
        # more useful to them than "the close failed too".
        with contextlib.suppress(Exception):
            await connection.close()
        raise

    async def _closer() -> bool:
        """Close the store, then the connection this server opened for it.

        The connection goes second so a pending flush still has an open
        connection to write through. An attempt to close it is made whichever
        way the store's close ends, because the store's close will not: the
        constructor above never marks the store as owning it. With engrava 0.7
        the store's close does nothing on this route (it neither owns the
        connection nor tracks accesses), so the cleanup is written not to depend
        on that. The attempt is bounded; when the bound expires the connection
        is abandoned with a warning. If the store's close raised and the
        connection close then raises an :class:`Exception`, that is reported in
        a warning and the store's exception is what ``_closer`` raises; anything
        else the connection close raises propagates instead.

        Returns:
            Whether the connection close abandoned the connection at its bound
            (see :func:`_close_connection`).  Not reported when the store's own
            close raises -- this function re-raises that instead, and
            :meth:`ResolvedStore.aclose` decides what to report for that case.

        """
        try:
            await store.close()
        except BaseException:
            # The store's exception must not be replaced by an ordinary cleanup failure.
            try:
                await _close_connection(connection)
            except Exception:  # noqa: BLE001 - reported below; the store's error is re-raised
                _warn_softly(_CONNECTION_CLOSE_FAILED, exc_info=True)
            raise
        return await _close_connection(connection)

    return ResolvedStore(store=store, _closer=_closer)
