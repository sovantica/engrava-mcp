"""Holds the active store for a running server, and its environment switches.

Three independent environment switches live here, all read the same way (surrounding
whitespace removed, case ignored; :func:`_normalised_value`): :data:`READ_ONLY_ENV_VAR`,
which governs which tools register and how the store opens, :data:`PROACTIVE_ENV_VAR`,
which governs whether the server asks the assistant to use the memory by itself, and
:data:`DEBUG_ENV_VAR`, which governs how much detail a startup failure prints (see
:mod:`engrava_mcp.config`).
The read-only switch is a safety switch, so a value it does not understand is not
read as "off": :func:`_read_only_setting` reports it, and the start stops for it (see
:func:`engrava_mcp.config._read_only_enabled`).  The proactive switch is on by default, and
a value it does not understand stops the start in the same way.  The debug switch fails
closed, so a value it does not understand means off.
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


#: Environment variable that, when set to ``0``, ``false`` or ``no``, makes the server send
#: instructions and tool descriptions that do not ask the assistant to use the memory by
#: itself.  Unset or empty means on.  It changes texts only.
PROACTIVE_ENV_VAR = "ENGRAVA_MCP_PROACTIVE"


#: Environment variable that, when truthy, adds the resolved path and the
#: full traceback to a configuration-resolution failure's startup message
#: (see :mod:`engrava_mcp.config`).  Unset or falsy by default, so a path that
#: may carry a secret is never shown unless the operator opts in.
DEBUG_ENV_VAR = "ENGRAVA_MCP_DEBUG"


#: Values that turn a switch on: read-only mode, debug mode or the proactive texts (compared
#: case-insensitively after stripping surrounding whitespace).  For debug mode any
#: other value, including unset or empty, leaves the switch off.  For read-only mode
#: only :data:`_READ_ONLY_FALSY_VALUES` leave it off, and any value outside both sets is
#: not understood.  The proactive switch takes the same values, except that empty means on.
READ_ONLY_TRUTHY_VALUES = frozenset({"1", "true", "yes"})

#: Values that leave read-only mode off, compared like the truthy values.  The empty
#: string stands for a variable that is unset, empty or only whitespace.
_READ_ONLY_FALSY_VALUES = frozenset({"", "0", "false", "no"})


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


def _normalised_value(name: str) -> str:
    """Read the environment variable ``name`` the way every switch reads its own.

    Args:
        name: The environment variable to read.

    Returns:
        The value with surrounding whitespace removed and lower-cased; the empty
        string when the variable is unset.

    """
    return os.environ.get(name, "").strip().lower()


def _env_var_enabled(name: str) -> bool:
    """Report whether the environment variable ``name`` is set to a truthy value.

    Compares the variable against :data:`READ_ONLY_TRUTHY_VALUES` after
    :func:`_normalised_value`.  An unset or empty value compares ``False``, and so
    does every value that is not truthy.  Used by :func:`_debug_enabled`, whose
    switch fails closed.

    Args:
        name: The environment variable to read.

    Returns:
        ``True`` when ``name`` is set to one of :data:`READ_ONLY_TRUTHY_VALUES`,
        otherwise ``False``.

    """
    return _normalised_value(name) in READ_ONLY_TRUTHY_VALUES


def _read_only_setting() -> bool | None:
    """Report what :data:`READ_ONLY_ENV_VAR` asks for, or that it is not understood.

    Returns:
        ``True`` for a value in :data:`READ_ONLY_TRUTHY_VALUES` (read-only),
        ``False`` for a value in :data:`_READ_ONLY_FALSY_VALUES` or an unset
        variable (read-write), and ``None`` for any other value.  The caller decides
        what a value that is not understood means; a safety switch must not read it
        as "off".

    """
    value = _normalised_value(READ_ONLY_ENV_VAR)
    if value in READ_ONLY_TRUTHY_VALUES:
        return True
    if value in _READ_ONLY_FALSY_VALUES:
        return False
    return None


def _proactive_setting() -> bool | None:
    """Report what :data:`PROACTIVE_ENV_VAR` asks for, or that it is not understood.

    Returns:
        ``True`` for an unset variable, an empty value or a value in
        :data:`READ_ONLY_TRUTHY_VALUES`, ``False`` for ``0``, ``false`` or ``no``, and
        ``None`` for any other value.

    """
    value = _normalised_value(PROACTIVE_ENV_VAR)
    if not value or value in READ_ONLY_TRUTHY_VALUES:
        return True
    if value in _READ_ONLY_FALSY_VALUES:
        return False
    return None


def _debug_enabled() -> bool:
    """Report whether a startup failure should show its path and traceback.

    Returns:
        ``True`` when the environment requests debug-level startup
        diagnostics, otherwise ``False``.

    """
    return _env_var_enabled(DEBUG_ENV_VAR)
