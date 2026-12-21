"""Model Context Protocol server for engrava.

Exposes engrava's public read API as MCP tools over stdio, so MCP-aware
agents can fetch thoughts, search memory, and run structured queries.
The server is a standalone API consumer — it registers no engrava hooks,
manifests, or extensions.

Run it with ``python -m engrava_mcp`` or the ``engrava-mcp`` console
script.
"""

from __future__ import annotations

from engrava_mcp._compat import incompatible_engrava_message

try:
    from engrava_mcp import _preflight  # noqa: F401 - imported for the failure it reports
except ImportError as exc:  # pragma: no cover - needs a failing import at package load
    # ``_preflight`` repeats the import block of ``engrava_mcp.server``, which
    # transitively pulls in every package this server depends on (engrava, the
    # mcp SDK, aiosqlite, pydantic, ...), so an ImportError here is not always
    # about engrava -- incompatible_engrava_message reads the actual missing
    # package off the exception (exc.name) and names that one, rather than
    # blaming engrava unconditionally. For engrava itself we check API
    # *presence*, not a version number, on purpose: an editable or
    # source-checkout install can report a version number older than the API it
    # provides, so a numeric version assert could reject a working install.
    # Re-raise with an actionable message and preserve the original error. The
    # message logic itself is covered by tests in ``tests/test_compat.py``.
    #
    # ``engrava_mcp.server`` is not imported here: a package that has already
    # imported it makes ``python -m engrava_mcp.server`` print a RuntimeWarning
    # from runpy on every start. ``build_server``, ``main`` and ``server`` are
    # resolved on first access instead.
    raise ImportError(incompatible_engrava_message(exc)) from exc

# These two imports follow the guard, so that they cannot preempt a failure that
# the guarded import of the server module used to translate: it loaded both, and
# a failure to import either is still reported with the actionable message.
import importlib
from typing import TYPE_CHECKING

#: The names that are loaded from ``engrava_mcp.server`` when they are first read.
_LAZY_NAMES = ("build_server", "main", "server")

if TYPE_CHECKING:
    from engrava_mcp.server import build_server, main
else:

    def __getattr__(name: str) -> object:
        """Load ``engrava_mcp.server`` and return it, or one of its names, on first access."""
        if name in _LAZY_NAMES:
            module = importlib.import_module("engrava_mcp.server")
            return module if name == "server" else getattr(module, name)
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)

    def __dir__() -> list[str]:
        """List the names of the package, the lazily loaded ones included."""
        return sorted({*globals(), *_LAZY_NAMES})


__all__ = ["build_server", "main"]
