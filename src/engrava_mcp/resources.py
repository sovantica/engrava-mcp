"""Registers the read-only MCP resources on a server."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from engrava_mcp.constants import _RECENT_ORDERING_NOTE, DEFAULT_SCOPE_LITERAL, RESOURCE_MIME_TYPE
from engrava_mcp.provider import StoreProvider
from engrava_mcp.tools.filters import parse_scope_list
from engrava_mcp.tools.thoughts import get_thought_impl, memory_stats_impl, recent_thoughts_impl

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer


def register_resources(server: MCPServer, provider: StoreProvider) -> None:
    """Register the read-only MCP resources on a server.

    Four resources are registered.  They are reads by definition, so —
    unlike the write tools — they are *not* gated by the read-only
    environment flag and are advertised in every deployment:

    ``engrava://thought/{thought_id}``
        A single thought as a JSON document.  An unknown identifier
        yields a graceful not-found payload rather than an error.
    ``engrava://stats``
        Store-health counts and size.  Shares :func:`memory_stats_impl`
        with the ``memory_stats`` tool, so the two agree by construction.
    ``engrava://recent``
        The stored thoughts, ordered by when each was last written or
        changed, most recent first (:data:`_RECENT_ORDERING_NOTE`), as a
        JSON document.
    ``engrava://recent/{+scopes}``
        The same, for the scopes the URI names: one or more scope names, or
        ``_default`` for the default scope, separated by commas.  The scope
        selection is made in the store's query before the limit applies.  It is
        written with the ``+`` operator (RFC 6570 reserved expansion) because the
        plain form does not match a literal comma in a URI.

    Each handler returns a JSON string with the ``application/json`` MIME
    type, so clients receive a stable, machine-parseable payload.

    Args:
        server: The server to register resources on.
        provider: Supplies the active store to each resource at read time.

    """

    @server.resource(
        "engrava://thought/{thought_id}",
        name="thought",
        title="Thought",
        description="A single thought by its identifier, as a JSON document.",
        mime_type=RESOURCE_MIME_TYPE,
    )
    async def thought_resource(thought_id: str) -> str:
        payload = await get_thought_impl(provider.require_read(), thought_id)
        return json.dumps(payload)

    @server.resource(
        "engrava://stats",
        name="stats",
        title="Store statistics",
        description=(
            "Aggregate thought and edge counts, total storage size and embedding "
            "coverage. Counts "
            "are zero-filled placeholders (see 'measured') if metrics "
            "collection is disabled."
        ),
        mime_type=RESOURCE_MIME_TYPE,
    )
    async def stats_resource() -> str:
        payload = await memory_stats_impl(provider.require_read())
        return json.dumps(payload)

    @server.resource(
        "engrava://recent",
        name="recent",
        title="Recent thoughts",
        description=(
            f"Returns the stored thoughts as a JSON document. The thoughts "
            f"are {_RECENT_ORDERING_NOTE}."
        ),
        mime_type=RESOURCE_MIME_TYPE,
    )
    async def recent_resource() -> str:
        payload = await recent_thoughts_impl(provider.require_read())
        return json.dumps(payload)

    @server.resource(
        "engrava://recent/{+scopes}",
        name="recent_in_scopes",
        title="Recent thoughts in scopes",
        description=(
            f"Returns the stored thoughts of the named scopes as a JSON document, the "
            f"thoughts {_RECENT_ORDERING_NOTE}. The scopes are one or more scope names "
            f"separated by commas, and {DEFAULT_SCOPE_LITERAL} for the default scope, "
            "for example role-a,_default. A scope is a label for organising memory, not "
            "access control."
        ),
        mime_type=RESOURCE_MIME_TYPE,
    )
    async def recent_scoped_resource(scopes: str) -> str:
        payload = await recent_thoughts_impl(
            provider.require_read(), scopes=parse_scope_list(scopes)
        )
        return json.dumps(payload)
