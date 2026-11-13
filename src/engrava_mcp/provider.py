"""Holds the active store for a running server, and its environment switches.

Two independent environment switches live here, both booleans parsed the same
way (:func:`_env_var_enabled`): :data:`READ_ONLY_ENV_VAR`, which governs which
tools register, and :data:`DEBUG_ENV_VAR`, which governs how much detail a
startup failure prints (see :mod:`engrava_mcp.config`).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from engrava_mcp.errors import StoreNotReadyError

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore

    from engrava_mcp.read_only import ReadOnlyMcpStore

#: Environment variable that, when truthy, suppresses registration of the
#: write tools so the server exposes a read-only surface.
READ_ONLY_ENV_VAR = "ENGRAVA_MCP_READ_ONLY"


#: Environment variable that, when truthy, adds the resolved path and the
#: full traceback to a configuration-resolution failure's startup message
#: (see :mod:`engrava_mcp.config`).  Unset or falsy by default, so a path that
#: may carry a secret is never shown unless the operator opts in.
DEBUG_ENV_VAR = "ENGRAVA_MCP_DEBUG"


#: Values that enable read-only mode or debug mode (compared
#: case-insensitively after stripping surrounding whitespace).  Any other
#: value — including unset or empty — leaves the corresponding switch off.
READ_ONLY_TRUTHY_VALUES = frozenset({"1", "true", "yes"})


class StoreProvider:
    """Holds the active store for the lifetime of a running server.

    The server lifespan calls :meth:`set` (read-write) or :meth:`set_read_only`
    on startup and :meth:`clear` on shutdown.  Write tools call :meth:`require`
    to obtain the full, mutable store; read tools and resources call
    :meth:`require_read` instead.  In read-only mode the only store is engrava's
    read-only view, which is what :meth:`require_read` returns, and there is no
    mutable store to hand to anything: the write tools are not registered, and
    :meth:`require` there is a programming error.
    """

    def __init__(self) -> None:
        self._store: SqliteEngravaCore | None = None
        self._read_store: ReadOnlyMcpStore | None = None
        self._read_only = False

    def set(self, store: SqliteEngravaCore) -> None:
        """Record the active read-write store, which serves reads and writes.

        Args:
            store: The full, mutable store.

        """
        self._store = store
        self._read_store = store
        self._read_only = False

    def set_read_only(self, read_store: ReadOnlyMcpStore) -> None:
        """Record the active read-only view, with no store behind it that can write.

        Args:
            read_store: The read-only view read tools and resources use.

        """
        self._store = None
        self._read_store = read_store
        self._read_only = True

    def clear(self) -> None:
        """Forget the active store after shutdown."""
        self._store = None
        self._read_store = None
        self._read_only = False

    def require(self) -> SqliteEngravaCore:
        """Return the active store, for a write tool.

        Returns:
            The store recorded by the lifespan.

        Raises:
            StoreNotReadyError: If no store is currently active.
            RuntimeError: If the server is read-only, which registers no write
                tool, so a write tool asking for the store is a programming error.

        """
        if self._read_only:
            msg = "A write tool asked for the store in read-only mode, which has none."
            raise RuntimeError(msg)
        if self._store is None:
            msg = "No active engrava store; the server lifespan is not running."
            raise StoreNotReadyError(msg)
        return self._store

    def require_read(self) -> ReadOnlyMcpStore:
        """Return the active read surface, for a read tool or resource.

        Returns:
            The read surface recorded by the lifespan: the read-only view in
            read-only mode, the full store otherwise.

        Raises:
            StoreNotReadyError: If no store is currently active.

        """
        if self._read_store is None:
            msg = "No active engrava store; the server lifespan is not running."
            raise StoreNotReadyError(msg)
        return self._read_store


def _env_var_enabled(name: str) -> bool:
    """Report whether the environment variable ``name`` is set to a truthy value.

    Reads ``name`` and compares it against :data:`READ_ONLY_TRUTHY_VALUES`
    after stripping surrounding whitespace and lower-casing.  An unset or
    empty value compares ``False``.  Shared by :func:`_read_only_enabled` and
    :func:`_debug_enabled` so the two switches can never parse their value
    differently.

    Args:
        name: The environment variable to read.

    Returns:
        ``True`` when ``name`` is set to one of :data:`READ_ONLY_TRUTHY_VALUES`,
        otherwise ``False``.

    """
    raw = os.environ.get(name, "")
    return raw.strip().lower() in READ_ONLY_TRUTHY_VALUES


def _read_only_enabled() -> bool:
    """Report whether the server should expose a read-only surface.

    Returns:
        ``True`` when the environment requests a read-only surface,
        otherwise ``False``.

    """
    return _env_var_enabled(READ_ONLY_ENV_VAR)


def _debug_enabled() -> bool:
    """Report whether a startup failure should show its path and traceback.

    Returns:
        ``True`` when the environment requests debug-level startup
        diagnostics, otherwise ``False``.

    """
    return _env_var_enabled(DEBUG_ENV_VAR)
