"""Store resolution for the engrava MCP server.

The MCP server is a standalone process that wraps engrava's public async
API.  It resolves a store from environment variables so the same server entry
point can target either a fully configured deployment (``engrava.yaml``) or a
bare database file.

Two environment variables are recognised, in priority order:

``ENGRAVA_MCP_CONFIG``
    Path to an ``engrava.yaml`` file.  When set, a read-write server builds the
    store with :meth:`SqliteEngravaCore.from_config`, which applies the
    configured embedding provider, vector backend, journal, and TTL settings.
    A read-only server opens the configured database through
    :func:`engrava.open_read_only` with that same configuration.

``ENGRAVA_DB_PATH``
    Path to a SQLite database file.  When set (and ``ENGRAVA_MCP_CONFIG``
    is not), the file is opened through engrava's public openers:
    :func:`engrava.open_store` for a read-write server, which creates the file
    and brings its schema to head, and :func:`engrava.open_read_only` for a
    read-only server, which neither creates, migrates nor changes the journal
    mode.  No embedding provider or vector backend is configured, so hybrid
    search runs without its vector arm, and no ``hooks_class`` is configured,
    so on-store extension hooks are not attached on this launch (see
    :func:`_report_extensions`).

:func:`resolve_store` returns a :class:`ResolvedStore` that bundles the
store with an :meth:`~ResolvedStore.aclose` coroutine.  Closing the
``ResolvedStore`` closes the store, which owns its connection on every route, so
callers need not depend on store connection-ownership internals.  What happens
when that close does not go cleanly is described on
:meth:`ResolvedStore.aclose`.
"""

from __future__ import annotations

import ast
import contextlib
import errno
import importlib.metadata
import logging
import os
import re
import sqlite3
import warnings
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from engrava import (
    ConfigError,
    ConnectionQuarantinedError,
    ReadOnlyEngrava,
    ReadOnlyOpenError,
    SchemaVersionError,
    SqliteEngravaCore,
    WriteContentionError,
    load_config,
    open_read_only,
    open_store,
)

from engrava_mcp.provider import (
    DEBUG_ENV_VAR,
    PROACTIVE_ENV_VAR,
    READ_ONLY_ENV_VAR,
    _debug_enabled,
    _proactive_setting,
    _read_only_setting,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from engrava_mcp.redaction import PathRedactor

#: Module logger.  Startup diagnostics (e.g. the degraded-configuration
#: warning) are emitted through this so an operator sees why semantic search
#: is inert without it being fatal.
logger = logging.getLogger("engrava_mcp")

#: Environment variable naming an ``engrava.yaml`` config file.
CONFIG_ENV_VAR = "ENGRAVA_MCP_CONFIG"

#: Environment variable naming a bare SQLite database file.
DB_PATH_ENV_VAR = "ENGRAVA_DB_PATH"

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

#: Logged when the store's close raised
#: :class:`~engrava.ConnectionQuarantinedError`.  The reason is the library's own
#: description of why the connection was quarantined, and is logged as given.
_STORE_QUARANTINED_AT_SHUTDOWN = "Closing the store reported a quarantined connection: %s"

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


#: What :func:`resolve_store` raises, and what a startup failure prints, when neither
#: variable names a store.  It is the one text a startup summary may give about the
#: absence of a configuration, so a summary says it only when no route was selected
#: (see :func:`_describe_resolution_failure`).
_NO_STORE_CONFIGURED_MESSAGE = (
    "No engrava store configured. Set "
    f"{CONFIG_ENV_VAR} to an engrava.yaml path or "
    f"{DB_PATH_ENV_VAR} to a SQLite database path."
)


class StoreResolutionError(RuntimeError):
    """Raised when no store can be resolved from the environment.

    Also raised when :data:`~engrava_mcp.provider.READ_ONLY_ENV_VAR` holds a value that
    is not understood, because the store cannot be opened in a mode nobody chose, or when
    :data:`~engrava_mcp.provider.PROACTIVE_ENV_VAR` does, because a mistyped value must not
    leave the server asking for what the user meant to turn off.

    Args:
        message: Human-readable description of the resolution failure.

    """


#: What :func:`_read_only_enabled` raises, and what a start that stops for it writes
#: after the program name.  The value is not repeated: it is the caller's own text.
_READ_ONLY_VALUE_NOT_ACCEPTED = (
    f"{READ_ONLY_ENV_VAR} is set to a value it does not accept. Set it to 1, true or yes to "
    "open the store read-only, or to 0, false or no, or leave it empty, to open it read-write."
)


#: What :func:`_proactive_enabled` raises, and what a start that stops for it writes after
#: the program name.  The value is not repeated here either.
_PROACTIVE_VALUE_NOT_ACCEPTED = (
    f"{PROACTIVE_ENV_VAR} is set to a value it does not accept. Set it to 0, false or no so that "
    "the server does not ask the assistant to use the memory by itself, or to 1, true or yes, or "
    "leave it empty, so that it asks."
)


@dataclass(frozen=True)
class ResolvedStore:
    """A resolved store paired with its cleanup coroutine.

    Attributes:
        store: The store to serve queries: a schema-ready
            ``SqliteEngravaCore`` for a read-write server, or engrava's
            ``ReadOnlyEngrava`` view over a read-only connection for a
            read-only one.
        _closer: Async callback that closes the store, which owns its
            connection on every route.

    """

    store: SqliteEngravaCore | ReadOnlyEngrava
    _closer: Callable[[], Awaitable[bool]]

    async def aclose(self) -> bool:
        """Close the store, which closes the database connection it owns.

        The store owns its connection on every launch route, so its own close
        is the whole cleanup, and that close is bounded by the store's own
        ``close_timeout_seconds``.

        If closing the store raises
        :class:`~engrava.ConnectionQuarantinedError`, a best-effort warning
        carrying the library's reason is emitted and this method returns
        ``True`` instead of raising it.  The library raises that error from a
        store's own close for one reason only (verified at the library's own
        source: ``SqliteEngravaCore.close`` and its close-wait helper): the
        wait for the physical close exceeded the bound with the close task
        still not done.  The task is never cancelled, only abandoned, so its
        worker thread is wedged, and ``True`` is the fact the lifespan's forced
        exit reads.

        Warnings are best effort: an :class:`Exception` raised while emitting
        one is dropped and changes nothing else about the outcome.

        Returns:
            Whether the close abandoned a worker thread that never answered
            within the store's bound, rather than closing cleanly.  ``False``
            on a clean close.  This is the fact ``server.py``'s ``lifespan``
            uses to decide whether the worker is genuinely wedged and the
            process must force its own exit -- callers that do not need that
            decision (every test in ``tests/test_shutdown.py`` that calls this
            method directly) are free to ignore it.

        Raises:
            Exception: Anything the store's close raises other than
                :class:`~engrava.ConnectionQuarantinedError`.

        """
        try:
            return await self._closer()
        except ConnectionQuarantinedError as exc:
            _warn_softly(_STORE_QUARANTINED_AT_SHUTDOWN, exc.reason)
            return True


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


def _read_only_enabled() -> bool:
    """Report whether the environment asks for a read-only server.

    The one function that decides it.  Surrounding whitespace and case are ignored:
    ``1``, ``true`` or ``yes`` is read-only; an unset variable, an empty value (or only
    whitespace), ``0``, ``false`` or ``no`` is read-write.  Any other value is refused,
    because a safety switch that is set and not understood must not open a read-write
    store.

    Returns:
        ``True`` for a read-only deployment, ``False`` for a read-write one.

    Raises:
        StoreResolutionError: If the variable is set to a value that is not understood.
            The message does not repeat the value.

    """
    setting = _read_only_setting()
    if setting is None:
        raise StoreResolutionError(_READ_ONLY_VALUE_NOT_ACCEPTED)
    return setting


def _proactive_enabled() -> bool:
    """Report whether the server asks the assistant to use the memory by itself.

    Surrounding whitespace and case are ignored: ``0``, ``false`` or ``no`` turns it off;
    an unset variable, an empty value (or only whitespace), ``1``, ``true`` or ``yes`` is
    on.  Any other value is refused, because a user who set it and mistyped it would
    otherwise get notes stored that they did not want.

    Returns:
        ``True`` when the server asks, ``False`` when it does not.

    Raises:
        StoreResolutionError: If the variable is set to a value that is not understood.
            The message does not repeat the value.

    """
    setting = _proactive_setting()
    if setting is None:
        raise StoreResolutionError(_PROACTIVE_VALUE_NOT_ACCEPTED)
    return setting


async def resolve_store(
    *, read_only: bool | None = None, redactor: PathRedactor | None = None
) -> ResolvedStore:
    """Resolve a store from the environment.

    Resolution honours :data:`CONFIG_ENV_VAR` first, then
    :data:`DB_PATH_ENV_VAR` (:func:`_active_route`).  The environment is read once, here,
    and the store is resolved from what was read (:func:`_resolve_route`).

    A read-write server opens the store with :func:`engrava.open_store`
    (:data:`DB_PATH_ENV_VAR`) or :meth:`SqliteEngravaCore.from_config`
    (:data:`CONFIG_ENV_VAR`).  A read-only server opens the database with
    :func:`engrava.open_read_only` on both routes: the database file is not created,
    the journal mode is not changed and the schema is not migrated, and the store is
    engrava's read-only view. SQLite's ``-shm`` and ``-wal`` files may still appear
    beside a WAL database in a writable directory.

    Logs two ``INFO`` records on the ``engrava_mcp`` logger for whichever route
    is taken: one immediately after the route is chosen, naming only the
    environment variable's own name (``ENGRAVA_MCP_CONFIG`` or
    ``ENGRAVA_DB_PATH``), and one once the store is constructed, giving the
    time the store took to open. Neither record includes a path or anything
    read from an ``engrava.yaml`` -- a path or a config value can carry a
    secret, and the variable name alone tells an operator which route opened.

    Args:
        read_only: Whether to open the database read-only.  ``None`` reads the
            environment through :func:`_read_only_enabled`, the one function that
            decides it, before the route is read; ``build_server`` reads it once and
            passes it, so the tool set it registers and the store it opens
            cannot disagree.  A given ``True`` or ``False`` is used as it is and the
            variable is not read.
        redactor: When given, told the database path and the configuration path
            as soon as they are known, so log records carrying either are
            redacted (see :class:`~engrava_mcp.redaction.PathRedactor`).

    Returns:
        A :class:`ResolvedStore` whose :meth:`~ResolvedStore.aclose` closes the
        store and, with it, the connection it owns.

    Raises:
        StoreResolutionError: If neither environment variable is set, or if
            ``read_only`` is ``None`` and :data:`~engrava_mcp.provider.READ_ONLY_ENV_VAR`
            holds a value that is not understood.  The second is raised before the
            route is read and before anything is opened.
        ConfigError: If the configured ``engrava.yaml`` is invalid.
        ReadOnlyOpenError: A read-only open of a file that does not exist, or of
            a WAL database in a directory this process cannot write.
        SchemaVersionError: A read-only open of a database behind the head
            schema, or any open of one written by a newer engrava.

    """
    if read_only is None:
        read_only = _read_only_enabled()
    route = _active_route()
    return await _resolve_route(route=route, read_only=read_only, redactor=redactor)


async def _resolve_route(
    *, route: _ActiveRoute | None, read_only: bool, redactor: PathRedactor | None
) -> ResolvedStore:
    """Resolve the store of a route that has already been read from the environment.

    The route is a value, never read again here, so a caller that records it for its
    own use (the server's ``lifespan`` marks a failure with it) and the store opened
    from it cannot disagree, whatever the code a configuration names does to the
    environment while the store opens.

    Args:
        route: What :func:`_active_route` reported, ``None`` included.
        read_only: Whether to open the database read-only.
        redactor: Told the database path and the configuration path as soon as they
            are known.

    Returns:
        A :class:`ResolvedStore` over the opened store.

    Raises:
        StoreResolutionError: If ``route`` is ``None``.

    """
    if route is None:
        raise StoreResolutionError(_NO_STORE_CONFIGURED_MESSAGE)
    if redactor is not None:
        redactor.add(route.value)
    start = monotonic()
    logger.info("opening the store from %s", route.variable)
    if route.variable == CONFIG_ENV_VAR:
        resolved = await _resolve_from_config(route.value, read_only=read_only, redactor=redactor)
    else:
        resolved = await _resolve_from_db_path(route.value, read_only=read_only)
    logger.info("store ready in %.2f s", monotonic() - start)
    return resolved


async def _resolve_from_config(
    config_path: str, *, read_only: bool, redactor: PathRedactor | None
) -> ResolvedStore:
    """Open the store an ``engrava.yaml`` describes.

    Args:
        config_path: Path to the ``engrava.yaml``.
        read_only: Whether to open the configured database read-only.
        redactor: Told the configured database path once the file is read.

    Returns:
        A :class:`ResolvedStore` over the opened store.

    """
    config = load_config(config_path)
    database_path = config.database_path
    # A loaded configuration always names its database, so this only guards the
    # type: the field is optional for callers that build a configuration by hand.
    if database_path is None:
        msg = "'database.path' is required"
        raise ConfigError(msg)
    if redactor is not None:
        redactor.add(str(database_path))
    if config.embeddings is None or config.embeddings.provider is None:
        _warn_softly(_NO_PROVIDER_WARNING)
    stack = contextlib.AsyncExitStack()
    try:
        store: SqliteEngravaCore | ReadOnlyEngrava
        if read_only:
            store = await stack.enter_async_context(open_read_only(database_path, config=config))
        else:
            store = await SqliteEngravaCore.from_config(config_path)
            stack.push_async_callback(store.close)
    except Exception as exc:
        # Recorded here, on the exception instance itself, because this
        # function must keep raising its caller's own exception type
        # unchanged (see _describe_resolution_failure's isinstance
        # dispatch) -- an attribute is the only place left to carry the
        # extra context. See _attach_known_database_path.
        _attach_known_database_path(exc, str(database_path))
        raise
    return ResolvedStore(store=store, _closer=_closer_of(stack))


def _closer_of(stack: contextlib.AsyncExitStack) -> Callable[[], Awaitable[bool]]:
    """Build the cleanup callback of a store entered on ``stack``.

    The store owns its connection, so closing the stack is the whole cleanup,
    under the store's own close bound.  The callback reports ``False`` when that
    close returned; the one case that is not a clean close,
    :class:`~engrava.ConnectionQuarantinedError`, is raised out of the stack and
    mapped by :meth:`ResolvedStore.aclose`.

    Args:
        stack: The exit stack the store was entered on.

    Returns:
        The cleanup coroutine function.

    """

    async def _close() -> bool:
        await stack.aclose()
        return False

    return _close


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
            :func:`resolve_store` was called -- captured by ``lifespan``
            before it ran, rather than re-derived after the failure, because
            code the configuration names runs inside that call and can change
            the environment.  It is the same value the store was resolved from
            (:func:`_resolve_route`).  ``None`` when neither variable was set
            (the :class:`StoreResolutionError` case).
        database_path: The ``database.path`` :func:`resolve_store` had
            already read from a :data:`CONFIG_ENV_VAR` yaml before failing
            later, on :meth:`SqliteEngravaCore.from_config` -- see
            :func:`_known_database_path`. ``None`` whenever that has not
            happened: the :data:`DB_PATH_ENV_VAR` route (there is no yaml to
            read), or a :data:`CONFIG_ENV_VAR` failure before the yaml itself
            was read.
        read_only: Whether the server was read-only, as it was read once when
            the server was built and handed to :func:`resolve_store`.  The
            summary reads this and never the environment.
        fixed_words: The summary that is made of nothing the failure supplied,
            taken from the words written for the route at module level
            (:data:`_FIXED_WORDS_BY_VARIABLE`) when the marker is made, so that
            the summary's last resort is an attribute read and not a call.

    """

    def __init__(
        self, route: _ActiveRoute | None, database_path: str | None, *, read_only: bool
    ) -> None:
        self.route = route
        self.database_path = database_path
        self.read_only = read_only
        self.fixed_words = (
            _FIXED_WORDS_WITHOUT_A_ROUTE
            if route is None
            else _FIXED_WORDS_BY_VARIABLE[route.variable]
        )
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
#: (a reason taken from one of the closed sets below, which carry no path).
_DEBUG_HINT_PATH_ONLY = f" Set {DEBUG_ENV_VAR}=1 to print the path and the traceback."

#: Debug-opt-in hint for a failure whose reason is itself withheld by default
#: (:class:`~engrava.ConfigError`'s own text can carry a value).
_DEBUG_HINT_REASON_AND_PATH = (
    f" Set {DEBUG_ENV_VAR}=1 to print the reason, the path and the traceback."
)

# How a startup summary is built.
#
# A summary says only what this module wrote.  It is made of fixed text, the variable
# names and members of the closed sets below, and never of the text, the attributes or
# the class of the failure itself, which can carry a path, a configured value or anything
# else a hook or a library chose to write.  Without ``DEBUG_ENV_VAR`` nothing else reaches
# stderr.  The failure is treated as data, never as code that may answer for itself:
#
# - a closed-set member is accepted only from an exact built-in ``str`` (an ``int`` for an
#   errno or a schema version), and the summary prints this module's own literal for it,
#   never the failure's object, so a subclass cannot bring its own formatting or equality;
# - exception types are found in the fixed table by identity (``is``), which hashes and
#   compares nothing the failure supplies;
# - with ``DEBUG_ENV_VAR`` set, the failure is rendered once with ``str`` and that plain
#   text is appended after the words, never interpolated through its own ``__format__``;
# - building a summary performs no input or output and never fails: whatever the failure
#   raises while it is read, even :class:`SystemExit`, the fixed unexpected-error summary
#   of the route is printed instead, made of nothing that was just tried (see
#   :func:`_describe_resolution_failure`).
#
# A refusal or a remedy is told about the selected database only when the failure is
# known to concern it.  On the ``DB_PATH_ENV_VAR`` route only engrava's own open of that
# path runs, so every refusal is about that file.  On the ``CONFIG_ENV_VAR`` route the
# code the configuration names runs inside the same engrava call and no exception says
# which database it concerns, so a refusal is described as one of "a database the store
# opens", and its advice is given on the condition that it is the selected one.  Advice
# is given only where it can apply: a remedy that needs a read-only server is not given
# to a read-write one.

#: SQLite's own messages for a failed open that carry no path or other private text,
#: the only SQLite text a summary echoes by default.  A member is added only together
#: with a test that produces it from a real file.
_SQLITE_MESSAGES_WITHOUT_A_PATH = frozenset(
    {
        "unable to open database file",
        "attempt to write a readonly database",
        "database is locked",
    }
)

#: The member of :data:`_SQLITE_MESSAGES_WITHOUT_A_PATH` that the file advice goes with.
_SQLITE_OPEN_FAILURE = "unable to open database file"

#: Advice that goes with :data:`_SQLITE_OPEN_FAILURE`.  Conditional on purpose: the
#: failing open may be of some other file than the selected database, a rollback-journal
#: database can be opened read-only from an unwritable directory, and a WAL reader can
#: need to write beside the file.
_SQLITE_OPEN_ADVICE = (
    "If this concerns a database file, check the file name and access permissions. "
    "Creating the database or its journal files requires write access to the parent directory."
)

#: The reasons an :class:`OSError` may give by default, by ``errno``: the operating
#: system's wording written out here, never ``strerror`` or ``filename``, which carry
#: whatever the raising code put in them.
_OS_ERROR_REASONS: Mapping[int, str] = MappingProxyType(
    {
        errno.ENOENT: "No such file or directory",
        errno.ENOTDIR: "Not a directory",
        errno.EISDIR: "Is a directory",
        errno.EACCES: "Permission denied",
        errno.EPERM: "Operation not permitted",
        errno.EROFS: "Read-only file system",
        errno.ENAMETOOLONG: "File name too long",
    }
)

#: The reason given for an :class:`OSError` whose ``errno`` is not in
#: :data:`_OS_ERROR_REASONS`.
_OS_ERROR_FALLBACK_REASON = "an operating system error"

#: The step names engrava's own open reports in a :class:`~engrava.WriteContentionError`.
#: Each is a fixed name with no path or configured value in it, so a summary shows it
#: by default; any other name is not shown (see :func:`_open_step`).
_ENGRAVA_OPEN_STEPS = frozenset(
    {
        "connection setup",
        "schema setup",
        "core schema bootstrap",
        "sqlite-vec index setup",
        "sqlite-vec index rebuild",
    }
)

#: The schema versions a core migration step can reach: from the first step after the
#: bootstrap to the head version.  engrava names such a step
#: ``core migration to schema version <target>``, the target written as a plain decimal.
_CORE_MIGRATION_TARGETS = range(3, 23)

#: The complete set of step names a summary shows by default (see :func:`_open_step`):
#: engrava's fixed names and the canonical name of each supported core migration.
#: Matching is exact, never by prefix, so a name that merely begins like one (or spells
#: a target another way) is not in it.
_SHOWN_OPEN_STEPS = _ENGRAVA_OPEN_STEPS | frozenset(
    f"core migration to schema version {target}" for target in _CORE_MIGRATION_TARGETS
)

#: What may be a string engrava puts in a step name: a quoted text with no raw newline and
#: a backslash escaping the next character.  A candidate only; :func:`_is_engravas_spelling`
#: decides whether engrava could have written it.
_STEP_TEXT = r"""(?:'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")"""

#: The two complete forms of an extension migration step name, as engrava builds them:
#: ``extension migration setup for <name>`` and ``extension migration <file> of <name>``,
#: each name a quoted text (the groups).  Both are matched whole, never by prefix.  What they
#: carry comes from configuration, so a summary names the step only by the fixed label
#: :data:`_EXTENSION_MIGRATION_STEP`.
_EXTENSION_MIGRATION_STEP_FORMS = re.compile(
    rf"extension migration (?:setup for ({_STEP_TEXT})|({_STEP_TEXT}) of ({_STEP_TEXT}))"
)

#: The words that name an extension migration step.
_EXTENSION_MIGRATION_STEP = "an extension migration step"

#: The words for any step that is not one of the names above.
_UNNAMED_OPEN_STEP = "a step of opening the store"

#: How the refused read-only open of ``:memory:`` is recognised: the message of the
#: guard in engrava's ``open_read_only``.  That guard is the only place engrava raises
#: a plain :class:`ValueError` for it, so any other :class:`ValueError` -- one from a
#: hook, from reading the configuration, from anywhere else in the open -- is not this
#: refusal.
_ENGRAVA_IN_MEMORY_REFUSAL = (
    "open_read_only cannot open ':memory:': an empty private database cannot be read-only"
)

#: The database name SQLite reads as a private, empty database.
_IN_MEMORY_DATABASE = ":memory:"

#: The two :attr:`~engrava.SchemaVersionError.reason` values this server gives advice for.
_NEWER_THAN_HEAD = "newer_than_head"
_BEHIND_HEAD_READ_ONLY = "behind_head_read_only"

#: The values a stamped ``user_version`` can have: SQLite keeps it in 32 signed bits.  A
#: version outside this range, or one that is not a plain ``int``, is not shown.
_SCHEMA_VERSIONS = range(-(2**31), 2**31)

#: Exception types a summary may name by default, each with the label it prints.  The
#: label is a literal written here: a class that is not in this table, whatever it is
#: called, is reported as :data:`_UNNAMED_ERROR_TYPE`.  Matching is on the exact type
#: and by identity (see :func:`_error_label`), so a subclass defined elsewhere is not
#: named after its parent either.
_NAMED_ERROR_TYPES: tuple[tuple[type[BaseException], str], ...] = (
    (ValueError, "ValueError"),
    (UnicodeDecodeError, "UnicodeDecodeError"),
    (sqlite3.DatabaseError, "DatabaseError"),
    (SchemaVersionError, "SchemaVersionError"),
    (ReadOnlyOpenError, "ReadOnlyOpenError"),
    (StoreResolutionError, "StoreResolutionError"),
)

#: What a summary says of an exception whose type is not in :data:`_NAMED_ERROR_TYPES`.
_UNNAMED_ERROR_TYPE = "error of an unrecognised type"

#: The summary that is made of nothing the failure supplied, for each variable that can
#: select a store: fixed text and the variable's name, written once here so that nothing
#: has to be called to get it when everything else has failed.
_FIXED_WORDS_BY_VARIABLE: Mapping[str, str] = MappingProxyType(
    {
        variable: (
            f"engrava-mcp: could not open the store named by {variable} ({_UNNAMED_ERROR_TYPE})."
        )
        for variable in (CONFIG_ENV_VAR, DB_PATH_ENV_VAR)
    }
)

#: The same for a start that selected no store.
_FIXED_WORDS_WITHOUT_A_ROUTE = f"engrava-mcp: {_NO_STORE_CONFIGURED_MESSAGE}"


def _single_leaf_exception(exc: BaseException) -> BaseException | None:
    """Return the sole leaf exception nested in ``exc``, or ``None`` if there is not exactly one.

    A lifespan failure always arrives wrapped in at least one
    :class:`BaseExceptionGroup` -- the MCP SDK's stdio transport runs the
    lifespan inside an ``anyio`` task group, and a task group that sees one
    failure still reports it as a group of one. Descends through every
    level of nesting and returns the single exception at the bottom, so a
    caller can describe the real cause rather than the wrapper. Returns
    ``None``, rather than guessing, when any level holds more than one
    exception -- a concurrent failure is not this function's to collapse
    into one line.

    The descent is a loop, not a recursion: a group is never empty, so the failure has
    one leaf exactly when every group on the way down has one member, and an
    arbitrary depth of nesting cannot exhaust the stack.

    Args:
        exc: The exception to unwrap.

    Returns:
        The one leaf exception, or ``None``.

    """
    leaf = exc
    while isinstance(leaf, BaseExceptionGroup):
        members = leaf.exceptions
        if len(members) != 1:
            return None
        leaf = members[0]
    return leaf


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


class _Failure:
    """One failure of :func:`resolve_store`, with what the summary builders may read of it.

    The cause is data to this class: it is rendered at most once, and only the text
    with which a summary is completed is ever taken from that rendering (see
    :meth:`finish`).

    Args:
        cause: The failure :func:`resolve_store` raised.
        route: The variable and value :func:`resolve_store` was using.
        database_path: The ``database.path`` read from the yaml, if known.
        labels: The labelled paths a debug summary adds, built once by the caller.
        read_only: Whether the server was read-only.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    """

    def __init__(
        self,
        cause: Exception,
        route: _ActiveRoute,
        database_path: str | None,
        labels: str,
        *,
        read_only: bool,
        reveal: bool,
    ) -> None:
        self.cause = cause
        self.route = route
        self.database_path = database_path
        self.labels = labels
        self.read_only = read_only
        self.reveal = reveal
        self._rendered: str | None = None

    @property
    def variable(self) -> str:
        """The variable that selected the store."""
        return self.route.variable

    @property
    def is_known_to_concern_the_selected_database(self) -> bool:
        """Whether every refusal of this failure's route is about the selected database.

        True on the :data:`DB_PATH_ENV_VAR` route, where only engrava's own open of that
        path runs.  False on the :data:`CONFIG_ENV_VAR` route, where code the
        configuration names runs inside the same call.
        """
        return self.route.variable == DB_PATH_ENV_VAR

    def rendered(self) -> str:
        """Render the cause with ``str``, once.

        Returns:
            What ``str(cause)`` gave.  It is not necessarily a plain ``str``: a cause
            may return a subclass, so a caller that treats it as a closed-set member
            checks its exact type first.

        """
        if self._rendered is None:
            self._rendered = str(self.cause)
        return self._rendered

    def finish(self, words: str, hint: str) -> str:
        """Complete a summary: the hint by default, the original text and the paths under debug.

        Args:
            words: The summary's own words, built from fixed text and closed sets only.
            hint: What to append by default, normally how to enable
                :data:`~engrava_mcp.provider.DEBUG_ENV_VAR`.

        Returns:
            The one-line message.

        """
        if not self.reveal:
            return f"{words}{hint}"
        original = _plain_text(self.rendered())
        return f"{words} {original}{self.labels}"


def _plain_text(text: str) -> str:
    """Return ``text`` as an exact built-in ``str``, whatever subclass it was.

    ``str.__str__`` copies a subclass instance into a plain ``str`` without calling any
    method the subclass defines, so what is appended to a summary can no longer format
    or concatenate itself.

    Args:
        text: A rendering of a failure.

    Returns:
        The same characters, as a plain ``str``.

    """
    return str.__str__(text)


def _closed_member(members: Iterable[str], value: object) -> str | None:
    """Find ``value`` among the members of a closed set, accepting only an exact ``str``.

    Args:
        members: The set, written in this module.
        value: What a failure supplied.

    Returns:
        This module's own literal for the member, or ``None`` when ``value`` is not an
        exact built-in ``str`` or is not in the set.  Never ``value`` itself.

    """
    if type(value) is not str:
        return None
    for member in members:
        if member == value:
            return member
    return None


def _error_label(cause: BaseException) -> str:
    """Name the type of ``cause`` as :data:`_NAMED_ERROR_TYPES` has it.

    The table is walked and each entry compared by identity, so nothing the cause's
    class defines (``__hash__``, ``__eq__``, a metaclass) is ever called.

    Args:
        cause: The failure.

    Returns:
        The label from the table, or :data:`_UNNAMED_ERROR_TYPE`.

    """
    kind = type(cause)
    for known, label in _NAMED_ERROR_TYPES:
        if kind is known:
            return label
    return _UNNAMED_ERROR_TYPE


def _is_engravas_spelling(token: str) -> bool:
    """Tell whether ``token`` is how engrava writes a string it puts in a step name.

    engrava writes the name with ``repr``, so ``token`` must be a quoted string literal
    whose value ``repr`` gives back as exactly ``token``.  A token that does not parse, one
    that parses to anything but a ``str``, and one that is a different spelling of its
    value (an escape ``repr`` would not write, a raw tab, the other quote) were not
    written by engrava.  The literal is parsed with warnings suppressed, so a spelling
    Python merely warns about is not reported and is rejected all the same.

    Args:
        token: The text between a step name's fixed words.

    Returns:
        Whether engrava could have written ``token``.

    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = ast.literal_eval(token)
    except Exception:  # noqa: BLE001 - any failure to parse means it is not engrava's
        return False
    return type(value) is str and repr(value) == token


def _open_step(operation: object) -> str:
    """Return the words for the step of the open a write-contention failure names.

    A step is named only when ``operation`` is exactly one of engrava's own step names
    (:data:`_SHOWN_OPEN_STEPS`).  An extension migration step carries the extension's
    name and a migration file name, which come from configuration, so it is named only
    by a fixed label, and only when it has one of the two complete forms engrava builds
    (:data:`_EXTENSION_MIGRATION_STEP_FORMS`) and each name in it is spelled as engrava
    spells it (:func:`_is_engravas_spelling`).  Any other operation, however much it
    resembles a step name, is :data:`_UNNAMED_OPEN_STEP`.

    Args:
        operation: ``WriteContentionError.operation``.

    Returns:
        The words to show for the step.

    """
    known = _closed_member(_SHOWN_OPEN_STEPS, operation)
    if known is not None:
        return known
    if type(operation) is str:
        match = _EXTENSION_MIGRATION_STEP_FORMS.fullmatch(operation)
        if match is not None and all(
            _is_engravas_spelling(token) for token in match.groups() if token is not None
        ):
            return _EXTENSION_MIGRATION_STEP
    return _UNNAMED_OPEN_STEP


def _describe_config_error(failure: _Failure) -> str:
    """Build the one-line summary for a ``ConfigError`` raised by ``resolve_store``.

    engrava's own message is withheld by default (:data:`_CONFIG_INVALID_MESSAGE`'s
    own docstring explains why) and appended, with the path(s), once
    :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Args:
        failure: The failure, which is a ``ConfigError`` (early or late).

    Returns:
        The one-line message.

    """
    words = (
        f"engrava-mcp: cannot load the configuration named by {failure.variable}: "
        f"{_CONFIG_INVALID_MESSAGE}."
    )
    return failure.finish(words, _DEBUG_HINT_REASON_AND_PATH)


def _describe_operational_error(failure: _Failure) -> str:
    """Build the one-line summary for a ``sqlite3.OperationalError`` raised by ``resolve_store``.

    Store startup can run SQLite statements the selected database has nothing to do
    with: a hook that opens an auxiliary file or queries a table of its own raises the
    same type.  So the summary says only that a SQLite operation failed while the store
    was opening, and accuses no database.  The reason is SQLite's own text when it is
    one of :data:`_SQLITE_MESSAGES_WITHOUT_A_PATH` and nothing otherwise, since SQLite's
    other messages can name a path or a table.  With
    :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` set, SQLite's original text follows the
    fixed words in place of that reason, and the path labels follow it.

    Args:
        failure: The failure, which is a ``sqlite3.OperationalError``.

    Returns:
        The one-line message.

    """
    reason = _closed_member(_SQLITE_MESSAGES_WITHOUT_A_PATH, failure.rendered())
    words = (
        "engrava-mcp: A SQLite operation failed while opening the store selected by "
        f"{failure.variable}"
    )
    # With debug the original text follows the words, so the reason is not said twice.
    if reason is not None and not failure.reveal:
        words += f": {reason}"
    words += "."
    if reason == _SQLITE_OPEN_FAILURE:
        words += f" {_SQLITE_OPEN_ADVICE}"
    return failure.finish(
        words, _DEBUG_HINT_REASON_AND_PATH if reason is None else _DEBUG_HINT_PATH_ONLY
    )


def _describe_write_contention(failure: _Failure, cause: WriteContentionError) -> str:
    """Build the one-line summary for a ``WriteContentionError`` raised while the store opens.

    Opening a store can wait for another connection to the database, in a schema or
    extension migration, in the sqlite-vec index setup, or in an index
    rebuild. The other connection may be writing or, without WAL, only reading:
    a reader's shared lock also blocks a migration's commit, so the message names
    no lock type. When that wait is spent the open stops, and engrava names the step
    it was in. A step is named by default only as :func:`_open_step` allows.  On the
    :data:`DB_PATH_ENV_VAR` route the wait is on the selected database; on the
    :data:`CONFIG_ENV_VAR` route the code the configuration names can raise the same
    type, so everything it says about the wait, the remedy included, is said inside the
    condition that it is the selected one, and the remedy there names no process, since the
    connection that holds the database busy can belong to this one.

    Args:
        failure: The failure.
        cause: The failure, as a ``WriteContentionError``.

    Returns:
        The one-line message.

    """
    step = _open_step(cause.operation)
    if failure.is_known_to_concern_the_selected_database:
        words = (
            f"engrava-mcp: cannot open the store named by {failure.variable}: another "
            "connection is keeping the database busy, and the wait ran out during "
            f"{step}. Nothing was lost, and the next start carries on from "
            "the last step that finished. Wait for the other process to finish, or stop "
            "it, then start the server again."
        )
    else:
        # The advice names no process: the connection that holds the database busy can be
        # one of this process's own, which there is nothing to stop.
        words = (
            "engrava-mcp: a database the store opens stayed busy until the wait ran out, "
            f"during {step}. If it is the database selected by {failure.variable}, "
            "another connection is keeping the database busy, nothing was lost, and the "
            "next start carries on from the last step that finished, so wait for the "
            "connection holding it busy to finish, then start the server again."
        )
    return failure.finish(words, _DEBUG_HINT_PATH_ONLY)


def _describe_os_error(failure: _Failure, cause: OSError) -> str:
    """Build the one-line summary for an ``OSError`` raised by ``resolve_store``.

    Covers ``IsADirectoryError``, ``PermissionError`` and the rest of the
    ``OSError`` family, from reading the configuration file, opening the database or
    running a hook.  The reason is the wording :data:`_OS_ERROR_REASONS` holds for the
    error's ``errno`` (for example "Is a directory", "Permission denied") and
    :data:`_OS_ERROR_FALLBACK_REASON` for any other -- never ``strerror`` or
    ``filename``, which carry whatever the raising code put there.  With
    :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` set, the original text is the reason and
    follows the fixed prefix, then the path labels.

    Args:
        failure: The failure.
        cause: The failure, as an ``OSError``.

    Returns:
        The one-line message.

    """
    prefix = f"engrava-mcp: cannot open the store named by {failure.variable}:"
    if failure.reveal:
        # The original text is the reason, said once, after the fixed prefix.
        return failure.finish(prefix, "")
    code = cause.errno
    reason = (
        _OS_ERROR_REASONS.get(code, _OS_ERROR_FALLBACK_REASON)
        if type(code) is int
        else _OS_ERROR_FALLBACK_REASON
    )
    return f"{prefix} {reason}.{_DEBUG_HINT_REASON_AND_PATH}"


#: The two causes of a refused read-only open, and what fixes each.
_READ_ONLY_OPEN_CAUSES = (
    "either the file does not exist (a read-only open never creates one: create it, or "
    "open it once read-write), or it is in WAL mode in a directory this process cannot "
    "write, with no writer holding it open (make the directory writable, or switch the "
    "database out of WAL mode)."
)


def _describe_read_only_open_error(failure: _Failure) -> str:
    """Build the one-line summary for a refused read-only open.

    engrava refuses two cases on purpose and its own message names the file's
    path, so by default this server says both causes that can apply, and what
    fixes each, without echoing that message.  Only a read-only server opens a
    database read-only, so a refusal on any other server is not this one.  On the
    :data:`CONFIG_ENV_VAR` route the code the configuration names can open files of its
    own read-only, so the refusal is described as one of a database the store opens and
    the causes are given on the condition that it is the selected one.

    Args:
        failure: The failure, a ``ReadOnlyOpenError`` of a read-only server.

    Returns:
        The one-line message.

    """
    if failure.is_known_to_concern_the_selected_database:
        words = (
            f"engrava-mcp: cannot open the database named by {failure.variable} "
            f"read-only: {_READ_ONLY_OPEN_CAUSES}"
        )
    else:
        words = (
            "engrava-mcp: a database the store opens was refused a read-only open. "
            f"If it is the database selected by {failure.variable}, {_READ_ONLY_OPEN_CAUSES}"
        )
    return failure.finish(words, _DEBUG_HINT_PATH_ONLY)


def _describe_schema_version_error(failure: _Failure, cause: SchemaVersionError) -> str | None:
    """Build the one-line summary for a database whose schema version is refused.

    Only the two refusals that say what to do about the version are summarised here:
    a database written by a newer engrava, and a database behind the head schema on a
    read-only open (a read-write server never refuses one for being behind, so its
    advice cannot apply there).  The version number must be a plain ``int`` in the
    range of a stamped ``user_version``; it is not a path or a configured value.  Any
    other refusal gets the unexpected-error summary.  On the :data:`CONFIG_ENV_VAR`
    route the refusal is described as one of a database the store opens and the advice
    is given on the condition that it is the selected one.

    Args:
        failure: The failure.
        cause: The failure, as a ``SchemaVersionError``.

    Returns:
        The one-line message, or ``None`` for any other reason, a version that is not
        shown, or advice that does not apply to this server.

    """
    version = cause.current_version
    reason = cause.reason
    if type(version) is not int or version not in _SCHEMA_VERSIONS or type(reason) is not str:
        return None
    selected = failure.is_known_to_concern_the_selected_database
    if reason == _NEWER_THAN_HEAD:
        fact = f"it was written by a newer engrava (schema version {version})."
        remedy = "upgrade the installed engrava."
    elif reason == _BEHIND_HEAD_READ_ONLY and failure.read_only:
        fact = (
            f"its schema (version {version}) is behind this engrava version, and a "
            "read-only open never migrates it."
        )
        remedy = (
            f"open it once read-write (start the server without {READ_ONLY_ENV_VAR}), "
            "then start it read-only again."
        )
    else:
        return None
    if selected:
        words = (
            f"engrava-mcp: cannot open the database named by {failure.variable}: {fact} "
            f"{remedy[0].upper()}{remedy[1:]}"
        )
    else:
        words = (
            f"engrava-mcp: a database the store opens was refused: {fact} "
            f"If it is the database selected by {failure.variable}, {remedy}"
        )
    return failure.finish(words, "")


def _selected_database(route: _ActiveRoute, database_path: str | None) -> str | None:
    """Name the database the selected route opens, as engrava was given it.

    Args:
        route: The variable and value :func:`resolve_store` was using.
        database_path: The ``database.path`` read from the yaml, if known.

    Returns:
        The route's own value for :data:`DB_PATH_ENV_VAR`, the yaml's ``database.path``
        for :data:`CONFIG_ENV_VAR` (``None`` when it was not read).

    """
    return route.value if route.variable == DB_PATH_ENV_VAR else database_path


def _is_in_memory_refusal(failure: _Failure) -> bool:
    """Tell whether the failure is engrava's refusal to open ``:memory:`` read-only.

    Three things must hold.  The failure is the one the guard in engrava's
    ``open_read_only`` raises: a plain :class:`ValueError` whose only argument is that
    guard's message (:data:`_ENGRAVA_IN_MEMORY_REFUSAL`), compared as an exact ``str``
    and without rendering any other exception.  The server is read-only.  And the
    selected database is ``:memory:`` as engrava reads a path, so ``./:memory:`` counts
    and a configuration file that happens to be named ``:memory:`` does not.

    Together they identify the open of the selected database: on a read-only server
    with that database, the guard runs at the start of the selected ``open_read_only``,
    before the code a configuration names exists, so nothing but that guard can have
    raised it.  On a read-write server, or for another database, the same message comes
    from some other open of ``:memory:`` and is not about the selected database.

    Args:
        failure: The failure.

    Returns:
        Whether the failure is that refusal.

    """
    cause = failure.cause
    if type(cause) is not ValueError or not failure.read_only:
        return False
    arguments = cause.args
    if (
        len(arguments) != 1
        or type(arguments[0]) is not str
        or arguments[0] != _ENGRAVA_IN_MEMORY_REFUSAL
    ):
        return False
    selected = _selected_database(failure.route, failure.database_path)
    return selected is not None and str(Path(selected)) == _IN_MEMORY_DATABASE


def _describe_in_memory_read_only(failure: _Failure) -> str:
    """Build the one-line summary for ``:memory:`` on the read-only route.

    The explanation names ``:memory:`` in both modes: that is engrava's own refusal
    and the fixed name of the database, not a path.  What a configuration file adds is
    the path of that file, which is shown only with
    :data:`~engrava_mcp.provider.DEBUG_ENV_VAR`, together with the original text.

    Args:
        failure: The failure, engrava's refusal of ``:memory:`` on a read-only server.

    Returns:
        The one-line message.

    """
    words = (
        f"engrava-mcp: cannot open the database named by {failure.variable} read-only: "
        ":memory: is a private, empty database, which cannot be read-only and useful. "
        f"Point it at a database file, or unset {READ_ONLY_ENV_VAR}."
    )
    hint = _DEBUG_HINT_PATH_ONLY if failure.variable == CONFIG_ENV_VAR else ""
    return failure.finish(words, hint)


def _describe_unexpected_error(failure: _Failure) -> str:
    """Build the one-line summary for a ``resolve_store`` failure with no specific handling.

    By default it says that the store could not be opened and names the failing type
    only when :data:`_NAMED_ERROR_TYPES` has it; any other class is reported as
    :data:`_UNNAMED_ERROR_TYPE`.  It never gives the exception's own text, which could
    say anything, including a path or a configured value, and it assigns the failure to
    no database.  With :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` set, the real class
    name, the original text and the path labels follow.

    Args:
        failure: The failure, of a type this module has no specific handling for.

    Returns:
        The one-line message.

    """
    opener = f"engrava-mcp: could not open the store named by {failure.variable}"
    if not failure.reveal:
        return f"{opener} ({_error_label(failure.cause)}).{_DEBUG_HINT_REASON_AND_PATH}"
    original = _plain_text(failure.rendered())
    return f"{opener} ({type(failure.cause).__name__}): {original}{failure.labels}"


def _debug_labels(route: _ActiveRoute, database_path: str | None) -> str | None:
    """Build the path labels of a debug summary, once, without letting them stop it.

    Args:
        route: The variable and value :func:`resolve_store` was using.
        database_path: The ``database.path`` read from the yaml, if known.

    Returns:
        :func:`_path_labels`, or ``None`` when building them failed, whatever the failure
        was: a summary is the last thing the process says and cannot be stopped by what it
        is made of.

    """
    try:
        return _path_labels(route, database_path)
    except BaseException:  # noqa: BLE001 - see above
        return None


def _describe_failure_without_its_cause(
    leaf: _StartupResolutionError, labels: str | None, *, reveal: bool
) -> str:
    """Build the summary that is made of nothing the failure supplied.

    Used when the failure could not be described, so nothing about it can be trusted to be
    readable: the words are the marker's own (:attr:`_StartupResolutionError.fixed_words`),
    and with :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` set the path labels follow.  The
    labels are the ones already built, never built again: if building them is what failed,
    they are left out and the fixed words stand alone.  The traceback, printed after it
    under debug, carries what the cause was.

    Args:
        leaf: The marker.
        labels: The path labels :func:`_debug_labels` built, or ``None`` when they could
            not be built.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message.

    """
    words = leaf.fixed_words
    if leaf.route is None:
        return words
    if not reveal:
        return f"{words}{_DEBUG_HINT_REASON_AND_PATH}"
    return words if labels is None else f"{words}{labels}"


# PLR0911 (too many returns) is waived here, and for the same reason errors.py's
# _tool_errors waives mccabe complexity: this is a flat translation table from cause
# type to message, not branching logic -- each early return is a distinct,
# independently testable case, and collapsing them into one assignment-then-return
# would not reduce what the function actually does, only how it is laid out.
def _summarise(failure: _Failure) -> str:  # noqa: PLR0911
    """Pick the builder for a failure and build its summary.

    The builder is picked with ``isinstance``, so a failure whose ``__class__`` reports
    another type is taken for that type.  That is a known limit, not a leak: whichever
    builder answers, it is made only of what this module wrote and of the closed sets, and
    it gives the failure's text only under debug.

    Args:
        failure: The failure.

    Returns:
        The one-line message.

    """
    cause = failure.cause
    if isinstance(cause, ConfigError):
        return _describe_config_error(failure)
    if isinstance(cause, sqlite3.OperationalError):
        return _describe_operational_error(failure)
    if isinstance(cause, WriteContentionError):
        return _describe_write_contention(failure, cause)
    if isinstance(cause, ReadOnlyOpenError) and failure.read_only:
        return _describe_read_only_open_error(failure)
    if isinstance(cause, SchemaVersionError):
        described = _describe_schema_version_error(failure, cause)
        if described is not None:
            return described
    if _is_in_memory_refusal(failure):
        return _describe_in_memory_read_only(failure)
    if isinstance(cause, OSError):
        return _describe_os_error(failure, cause)
    return _describe_unexpected_error(failure)


def _startup_failure_marker(exc: BaseException) -> _StartupResolutionError | None:
    """Return the marker of a startup failure, or ``None`` when ``exc`` is not one.

    The one place that decides what a startup failure is: ``exc`` is one when the only
    exception nested in it is a :class:`_StartupResolutionError` (see
    :func:`_single_leaf_exception`).  It reads nothing of the marker's cause.

    Args:
        exc: The exception caught at the top of the process.

    Returns:
        The marker, or ``None``.

    """
    leaf = _single_leaf_exception(exc)
    return leaf if isinstance(leaf, _StartupResolutionError) else None


def _describe_resolution_failure(exc: BaseException) -> str | None:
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
    or a configured value can all carry a secret.  A default summary is built only
    from fixed text, the variable names and the closed sets above (see the comment
    before :data:`_SQLITE_MESSAGES_WITHOUT_A_PATH`).  The route, the database path and
    the read-only flag are the ones the marker carries, never read from the environment
    here, since code the configuration names can change the environment:

    - :class:`StoreResolutionError`: when neither variable selected a route, the fixed
      text naming both variables.  With a route selected the error did not come from
      :func:`resolve_store`'s own check, so it is described as an unexpected failure.
    - :class:`~engrava.ConfigError`: a fixed, generic line
      (:data:`_CONFIG_INVALID_MESSAGE`'s own docstring explains why its own
      text is withheld).
    - :class:`sqlite3.OperationalError`: that a SQLite operation failed while the store
      opened, with SQLite's text only when it is in
      :data:`_SQLITE_MESSAGES_WITHOUT_A_PATH`.
    - :class:`~engrava.WriteContentionError`: the step the open was in when it is one of
      engrava's own (:data:`_SHOWN_OPEN_STEPS`), and no path or configured value.
    - :class:`~engrava.ReadOnlyOpenError` on a read-only server: the two causes that can
      apply and what fixes each, in this server's own words; engrava's text names the
      path.
    - :class:`~engrava.SchemaVersionError` for a database newer than the installed
      engrava, or behind the head schema on a read-only server: what to do about it, and
      the version as a plain integer.
    - :class:`ValueError` that is engrava's refusal of ``:memory:`` on a read-only
      server whose selected database is ``:memory:``: that a read-only server cannot
      serve a private empty database.
    - :class:`OSError`: the reason for its ``errno`` from :data:`_OS_ERROR_REASONS`,
      never ``strerror`` or ``filename``.
    - Anything else: that the store could not be opened, and the type's label when
      :data:`_NAMED_ERROR_TYPES` has one.

    On the :data:`CONFIG_ENV_VAR` route the first of the curated refusals above are
    described as one of a database the store opens and their advice is conditional (see
    the comment before :data:`_SQLITE_MESSAGES_WITHOUT_A_PATH`).

    With debug on, the original text of the cause, rendered once, and the path(s)
    :func:`_path_labels` can name follow the words, and (separately, by the caller) the
    traceback.  Building a summary never fails: whatever happens while it is built, from
    the debug lookup to the last word, including a cause that raises
    :class:`SystemExit` or an interrupt that arrives at any step, the summary is the
    fixed words of the route with the hint or the labels
    (:func:`_describe_failure_without_its_cause`), which never calls again what failed.
    The labels are those of the marker's own route and database path, so they are kept
    when only inspecting the cause failed.  If building them fails too, or the debug
    lookup itself fails, it is the fixed words alone
    (:attr:`_StartupResolutionError.fixed_words`), written at module level and read off
    the marker.

    Args:
        exc: The exception caught at the top of the process -- typically a
            ``BaseExceptionGroup`` nesting the real cause (see
            :func:`_single_leaf_exception`).

    Returns:
        The one-line message, or ``None``.

    """
    leaf = _startup_failure_marker(exc)
    if leaf is None:
        return None
    # Everything that reads the failure is inside this guard, from the debug lookup to the
    # last word of the fallback, and nothing that fails in it is called again afterwards:
    # the cause can raise anything, from rendering itself to unwrapping or classifying, and
    # an interrupt can arrive at any step, and the summary must still be written.  What the
    # guard falls back to is an attribute of the marker, so it is not a call that can fail.
    # Local to this function on purpose -- no other code in the server catches what a cause
    # raises.
    try:
        return _describe_marked_failure(leaf)
    except BaseException:  # noqa: BLE001 - see above; the fixed words are the summary
        return leaf.fixed_words


def _describe_marked_failure(leaf: _StartupResolutionError) -> str | None:
    """Build the summary for a recognised marker, or ``None`` to let the failure propagate.

    Not guarded: :func:`_describe_resolution_failure` calls it inside the guard that
    turns anything it raises into the fixed words.  The failure is let propagate when its
    cause has more than one leaf, and that is decided first, before the debug lookup or
    any label.  When inspecting the cause fails, or describing it does, nothing is known
    of the cause, and the fallback is built from the route and the labels, which are built
    once and never from the cause.

    Args:
        leaf: The marker.

    Returns:
        The one-line message, or ``None``.

    """
    inspection_failed = False
    try:
        cause = leaf.__cause__
        if cause is not None:
            # resolve_store's own callees can raise a concurrent failure of their
            # own (an anyio task group inside SqliteEngravaCore.from_config, for
            # example) -- unwrap it exactly as the top-level BaseExceptionGroup
            # already is, so a single real cause is described and a genuinely
            # concurrent one is not collapsed into one misleading line (it would
            # otherwise reach the "anything else" branch below, naming only
            # "ExceptionGroup" and nothing about either real failure).  Done before
            # anything else is read or built, so a failure that is let propagate is
            # let propagate whatever the debug lookup or the labels would do.
            cause = _single_leaf_exception(cause)
    except BaseException:  # noqa: BLE001 - nothing is known of the cause; see the fallback
        cause = None
        inspection_failed = True
    if cause is None and not inspection_failed:
        return None
    route = leaf.route
    reveal = _debug_enabled()
    labels = _debug_labels(route, leaf.database_path) if reveal and route is not None else ""
    if cause is not None and labels is not None:
        try:
            return _describe_startup_cause(leaf, cause, labels, reveal=reveal)
        except BaseException:  # noqa: BLE001, S110 - falls through to the fallback below
            pass
    return _describe_failure_without_its_cause(leaf, labels, reveal=reveal)


def _describe_startup_cause(
    leaf: _StartupResolutionError, cause: BaseException, labels: str, *, reveal: bool
) -> str | None:
    """Build the summary for the one leaf cause of a marked failure.

    Args:
        leaf: The marker.
        cause: The single leaf exception the marker was chained from.
        labels: The path labels of a debug summary, already built (empty when not revealing).
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message, or ``None`` when the cause is not one this server describes.

    """
    route = leaf.route
    if route is None:
        return _describe_missing_route(cause, reveal=reveal)
    if not isinstance(cause, Exception):
        return None
    failure = _Failure(
        cause, route, leaf.database_path, labels, read_only=leaf.read_only, reveal=reveal
    )
    return _summarise(failure)


def _describe_missing_route(cause: BaseException, *, reveal: bool) -> str | None:
    """Build the summary for a failure of a start that selected no store.

    Neither variable was set when resolve_store was called, so the only failure it can have
    raised is its own check for exactly that.  The advice to set a variable is given here
    and nowhere else.  With :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` set the original
    text follows, unless it is the fixed text itself, which is then not said twice.

    Args:
        cause: The failure.
        reveal: Whether :data:`~engrava_mcp.provider.DEBUG_ENV_VAR` is set.

    Returns:
        The one-line message, or ``None`` when the failure is not that check's.

    """
    if not isinstance(cause, StoreResolutionError):
        return None
    words = f"engrava-mcp: {_NO_STORE_CONFIGURED_MESSAGE}"
    if not reveal:
        return words
    original = _plain_text(str(cause))
    return words if original == _NO_STORE_CONFIGURED_MESSAGE else f"{words} {original}"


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


async def _resolve_from_db_path(db_path: str, *, read_only: bool) -> ResolvedStore:
    """Open a database file through engrava's public opener and build a store over it.

    A read-write server enters :func:`engrava.open_store`, which creates the
    file, applies WAL, foreign keys, ``busy_timeout`` and ``synchronous=NORMAL``,
    brings the schema to head and gives the store engrava's default search
    policy -- the same settings an ``engrava.yaml`` holding only
    ``database.path`` gives.  A read-only server enters
    :func:`engrava.open_read_only` instead.  Either is entered on an
    :class:`contextlib.AsyncExitStack` the returned cleanup closes, so the
    store's own close bound and worker wait apply.

    The bare-database path configures no embedding provider, so semantic search
    is inert and a warning is logged.

    It also carries no ``hooks_class``, so an installed engrava extension that
    hooks the store cannot be attached here and would otherwise sit inert with
    no signal at all.  When extension metadata can be read and advertises any
    extension, a second warning names it and points at the launch where a store
    hook can be configured; when reading it fails, the failure is reported
    instead -- :func:`_scan_advertised_extensions` states exactly which failures
    that covers and :func:`_warn_softly` what "reported" is worth.  The scan runs
    before the store is opened and is reported only once the store is built, so
    a launch that fails on the way to a store says nothing about extensions --
    exactly as it said nothing before this diagnostic existed.

    This path deliberately does **not** wire hooks itself: it has no
    configuration channel, and giving it one is a different change.

    Args:
        db_path: Filesystem path to a SQLite database file.
        read_only: Whether to open the file read-only.

    Returns:
        A :class:`ResolvedStore` whose cleanup closes the opened store.

    """
    # Scanned before the store is opened, not after. The scan needs nothing
    # from the store, and doing it here keeps it outside the window where a
    # store exists that no caller can yet close.
    scan = _scan_advertised_extensions()
    stack = contextlib.AsyncExitStack()
    try:
        store: SqliteEngravaCore | ReadOnlyEngrava
        if read_only:
            store = await stack.enter_async_context(open_read_only(db_path))
        else:
            store = await stack.enter_async_context(open_store(db_path))
        # Guarded, and guarded here rather than by widening the block above.
        # Between a successful open and the return, the store exists and no
        # caller can close it; anything unwinding through either line below
        # would strand it.  An ordinary failure cannot: both lines go through
        # _warn_softly, so an Exception raised while emitting is absorbed
        # there.  A cancellation is not absorbed, and is caught here instead,
        # so the store is closed before it is re-raised.
        _warn_softly(_NO_PROVIDER_WARNING)
        _report_extensions(scan)
    except BaseException:
        # An ordinary failure to close is suppressed so it cannot replace the
        # exception the caller is actually being told about -- a cancellation is
        # more useful to them than "the close failed too".
        with contextlib.suppress(Exception):
            await stack.aclose()
        raise
    return ResolvedStore(store=store, _closer=_closer_of(stack))
