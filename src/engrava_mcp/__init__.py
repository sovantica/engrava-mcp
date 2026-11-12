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
    from engrava_mcp.server import build_server, main
except ImportError as exc:  # pragma: no cover - needs a failing import at package load
    # This single import transitively pulls in every package this server
    # depends on (engrava, the mcp SDK, aiosqlite, pydantic, ...), so an
    # ImportError here is not always about engrava -- incompatible_engrava_message
    # reads the actual missing package off the exception (exc.name) and names
    # that one, rather than blaming engrava unconditionally. For engrava
    # itself we check API *presence*, not a version number, on purpose:
    # an editable or source-checkout install can report a version number
    # older than the API it provides, so a numeric version assert could
    # reject a working install. Re-raise with an actionable message and
    # preserve the original error. The message logic itself is covered by
    # tests in ``tests/test_compat.py``.
    raise ImportError(incompatible_engrava_message(exc)) from exc

__all__ = ["build_server", "main"]
