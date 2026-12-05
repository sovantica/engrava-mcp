"""Helpers shared by the tests of metadata, visibility and scope on the thought tools.

The tests drive the registered tools, resources and prompts through an in-process
MCP client over a real in-memory store, and read stored state back with raw SQL so
that what they check is what is stored, never what a tool or a configured hook
reports.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import aiosqlite
from engrava import (
    DefaultEngravaHooks,
    Priority,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)
from mcp.types import TextContent

from engrava_mcp.prompts import register_prompts
from engrava_mcp.provider import StoreProvider
from engrava_mcp.refusals import CuratedMCPServer
from engrava_mcp.registration import register_tools
from engrava_mcp.resources import register_resources
from engrava_mcp.server import SERVER_NAME
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mcp import Client
    from mcp.types import CallToolResult


class Hooks(DefaultEngravaHooks):
    """Hooks whose ``on_retrieve`` runs a test-supplied rewrite of the returned record."""

    def __init__(self) -> None:
        self.rewrite: Callable[[ThoughtRecord], ThoughtRecord] | None = None
        self.calls: list[str] = []

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Record the call and return the rewritten thought, or the thought unchanged."""
        self.calls.append(thought.thought_id)
        return self.rewrite(thought) if self.rewrite is not None else thought


@asynccontextmanager
async def open_store(
    *, hooks: DefaultEngravaHooks | None = None, tracking: bool = False
) -> AsyncIterator[SqliteEngravaCore]:
    """Yield an empty in-memory store with no vector backend, closed on exit.

    Args:
        hooks: Hooks the store runs, the defaults when omitted.
        tracking: Whether the store counts accesses.

    Yields:
        The store.

    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    await connection.execute("PRAGMA foreign_keys=ON")
    store = SqliteEngravaCore(
        connection,
        **({"hooks": hooks} if hooks is not None else {}),
        access_tracking_enabled=tracking,
    )
    await store.ensure_schema()
    try:
        yield store
    finally:
        await connection.close()


def build_server(store: SqliteEngravaCore, *, read_only: bool = False) -> CuratedMCPServer:
    """Build a server with the tools registered over ``store``.

    Args:
        store: The store the tools read and write.
        read_only: Serve through engrava's read-only view of the store, with the write
            tools not registered.

    Returns:
        The server, with its tools, resources and prompts.

    """
    server = CuratedMCPServer(SERVER_NAME)
    provider = StoreProvider()
    if read_only:
        provider.set_read_only(ReadOnlyEngrava(store))
    else:
        provider.set(store)
    register_tools(server, provider, read_only=read_only)
    register_resources(server, provider)
    register_prompts(server, provider)
    return server


@asynccontextmanager
async def client_for(store: SqliteEngravaCore, *, read_only: bool = False) -> AsyncIterator[Client]:
    """Connect an in-process client to the tools over ``store``."""
    async with connect_client(build_server(store, read_only=read_only)) as client:
        yield client


async def call(
    store: SqliteEngravaCore,
    tool: str,
    arguments: dict[str, Any] | None = None,
    *,
    read_only: bool = False,
) -> CallToolResult:
    """Call one tool over the MCP wire and return the raw result."""
    async with client_for(store, read_only=read_only) as client:
        return await client.call_tool(tool, arguments or {})


def payload(result: CallToolResult) -> dict[str, Any]:
    """Return the structured content of a successful result."""
    assert result.is_error is False, error_text(result)
    assert result.structured_content is not None
    return dict(result.structured_content)


def error_text(result: CallToolResult) -> str:
    """Return the text of an error result, after asserting that it is one."""
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def ids(result: CallToolResult, key: str = "thoughts") -> list[str]:
    """Return the ids of the thoughts (or ranked hits) of a successful result, in order."""
    return [entry["thought_id"] for entry in payload(result)[key]]


async def put(
    store: SqliteEngravaCore,
    thought_id: str,
    *,
    content: str | None = None,
    scope: str | None = None,
    metadata: dict[str, Any] | None = None,
    visibility: str | None = None,
    priority: Priority | str = Priority.P3,
    thought_type: ThoughtType | str = ThoughtType.NOTE,
) -> None:
    """Store a thought through engrava's own API, for seeding.

    The wrapper under test is not involved, so a test that seeds with this fails at its
    own assertion, never in its set-up, whatever the wrapper does or does not accept.
    """
    from engrava import LifecycleStatus, ThoughtVisibility

    fields: dict[str, Any] = dict(metadata or {})
    if scope is not None:
        fields["scope"] = scope
    await store.create_thought(
        ThoughtRecord(
            thought_id=thought_id,
            thought_type=ThoughtType(thought_type),
            essence=f"{thought_id} essence",
            content=content if content is not None else f"{thought_id} content",
            priority=Priority(priority),
            lifecycle_status=LifecycleStatus.CREATED,
            created_cycle=0,
            updated_cycle=0,
            source="agent",
            metadata=fields,
            visibility=ThoughtVisibility(visibility if visibility is not None else "selective"),
        )
    )


async def stored(store: SqliteEngravaCore, thought_id: str) -> dict[str, Any]:
    """Read a thought's stored metadata and visibility with raw SQL.

    Returns:
        ``{"metadata": <decoded metadata_json>, "visibility": <column>, "priority": <column>}``.

    """
    rows = await store._db.execute_fetchall(
        "SELECT metadata_json, visibility, priority FROM thought WHERE thought_id = ?",
        (thought_id,),
    )
    assert len(rows) == 1, f"no stored thought {thought_id!r}"
    return {
        "metadata": json.loads(rows[0][0]),
        "visibility": rows[0][1],
        "priority": rows[0][2],
    }


async def count_thoughts(store: SqliteEngravaCore) -> int:
    """Count every stored thought with raw SQL."""
    rows = await store._db.execute_fetchall("SELECT COUNT(*) FROM thought")
    return int(rows[0][0])


async def set_metadata_json(store: SqliteEngravaCore, thought_id: str, text: str) -> None:
    """Overwrite a stored ``metadata_json`` underneath the store's own checks."""
    await store._db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?", (text, thought_id)
    )
    await store._db.commit()


async def put_with_provenance(
    store: SqliteEngravaCore,
    thought_id: str,
    *,
    session_id: str | None,
    actor_id: str | None,
    scope: str | None = None,
    metadata: dict[str, Any] | None = None,
    visibility: str = "selective",
) -> None:
    """Store a thought that carries write-time provenance, which no tool writes."""
    from engrava import LifecycleStatus, ProvenanceContext, ThoughtVisibility

    fields: dict[str, Any] = dict(metadata or {})
    if scope is not None:
        fields["scope"] = scope
    await store.create_thought(
        ThoughtRecord(
            thought_id=thought_id,
            thought_type=ThoughtType.NOTE,
            essence=f"{thought_id} essence",
            content=f"{thought_id} content",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.CREATED,
            source="test",
            metadata=fields,
            visibility=ThoughtVisibility(visibility),
            provenance=ProvenanceContext(session_id=session_id, actor_id=actor_id),
        )
    )


def fail_after_commit(
    store: SqliteEngravaCore,
    monkeypatch: Any,  # noqa: ANN401 -- pytest's MonkeyPatch, imported only for typing elsewhere
    *,
    before: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Make the step the store runs after a write fail, with the write already stored.

    Args:
        store: The store whose post-commit cleanup step is replaced.
        monkeypatch: The pytest monkeypatch fixture.
        before: A coroutine run first, which a test uses to act as a second writer
            or to damage the row before the failure.

    """

    async def _failing(*, exclude_id: str | None = None) -> None:
        if before is not None:
            await before()
        msg = "cleanup of another record failed"
        raise ValueError(msg)

    monkeypatch.setattr(store, "_maybe_auto_cleanup", _failing)
