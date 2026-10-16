"""Holds the active store for a running server, and the read-only-mode environment switch."""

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


#: Values that enable read-only mode (compared case-insensitively after
#: stripping surrounding whitespace).  Any other value — including unset
#: or empty — leaves the full read and write surface enabled.
READ_ONLY_TRUTHY_VALUES = frozenset({"1", "true", "yes"})


class StoreProvider:
    """Holds the active store for the lifetime of a running server.

    The server lifespan calls :meth:`set` on startup and :meth:`clear`
    on shutdown.  Write tools call :meth:`require` to obtain the full,
    mutable store; read tools and resources call :meth:`require_read`
    instead, which returns the read-only view the lifespan installed when
    the server is running in read-only mode (see
    :data:`~engrava_mcp.read_only.ReadOnlyMcpStore`) — so a read can never
    stage a write regardless of which surface it came through.
    """

    def __init__(self) -> None:
        self._store: SqliteEngravaCore | None = None
        self._read_store: ReadOnlyMcpStore | None = None

    def set(self, store: SqliteEngravaCore, *, read_store: ReadOnlyMcpStore) -> None:
        """Record the active store.

        Args:
            store: The full, mutable store that write tools should use.
            read_store: The store read tools and resources should use —
                either ``store`` itself or a read-only view over it,
                decided by the caller.

        """
        self._store = store
        self._read_store = read_store

    def clear(self) -> None:
        """Forget the active store after shutdown."""
        self._store = None
        self._read_store = None

    def require(self) -> SqliteEngravaCore:
        """Return the active store, for a write tool.

        Returns:
            The store recorded by the lifespan.

        Raises:
            StoreNotReadyError: If no store is currently active.

        """
        if self._store is None:
            msg = "No active engrava store; the server lifespan is not running."
            raise StoreNotReadyError(msg)
        return self._store

    def require_read(self) -> ReadOnlyMcpStore:
        """Return the active read surface, for a read tool or resource.

        Returns:
            The read surface recorded by the lifespan — a read-only view in
            read-only mode, the full store otherwise.

        Raises:
            StoreNotReadyError: If no store is currently active.

        """
        if self._read_store is None:
            msg = "No active engrava store; the server lifespan is not running."
            raise StoreNotReadyError(msg)
        return self._read_store


def _read_only_enabled() -> bool:
    """Report whether the server should expose a read-only surface.

    Reads :data:`READ_ONLY_ENV_VAR` and compares it against
    :data:`READ_ONLY_TRUTHY_VALUES` after stripping surrounding whitespace
    and lower-casing.  An unset or empty value is treated as not
    read-only.

    Returns:
        ``True`` when the environment requests a read-only surface,
        otherwise ``False``.

    """
    raw = os.environ.get(READ_ONLY_ENV_VAR, "")
    return raw.strip().lower() in READ_ONLY_TRUTHY_VALUES
