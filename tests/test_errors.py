"""Tests for the MCP tool error contract.

When a tool hits a known failure condition, the client must receive a
clean, typed, actionable error — a message with a helpful hint and
``isError`` set — rather than a raw Python traceback or an internal class
name.  These tests drive the real tool boundary through the in-process MCP
client transport (so MCPServer's error wrapping runs for real) and assert on
the message the client actually sees.

The conditions covered are:

* the store is not yet available (a misconfigured deployment),
* ``query_memory`` receives a non-``FIND`` command (``SELECT`` / ``COUNT``),
* ``query_memory`` receives a query whose own verb is not classified as
  ``FIND`` and fails to parse — the message stays generic, since the parser's
  raw text for an unrecognised verb would name the full command set,
* ``query_memory`` receives a query whose own verb *is* classified as
  ``FIND`` but fails to parse (an unknown table, a bad condition) — this
  gets the parser's specific diagnosis, because that verb classification
  guarantees the failure is about the FIND's own content,
* ``query_memory`` receives a syntactically valid ``FIND`` that fails during
  execution (e.g. an unknown column) — the same specific-diagnosis treatment,
  for the same reason, at a different stage,
* ``update_thought`` names a thought that does not exist,
* ``link_thoughts`` names an endpoint that does not exist.

Two cross-cutting properties are asserted in addition to per-condition
hints: the ``FIND``-only guard on ``query_memory`` is preserved (a
``SELECT`` is still rejected and the message never invites raw SQL), and no
error message leaks a filesystem path, a stack frame, or an internal symbol
name.

The server and client are built inside each test (rather than via a
yielding fixture) so the in-process transport's task-bound cancel scopes
enter and exit within the same task — the pattern the end-to-end server
tests already use.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import re
import sqlite3
import textwrap
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Literal, NoReturn

import aiosqlite
import pytest
from engrava import (
    ActionStatus,
    ConnectionQuarantinedError,
    CorruptRecordError,
    DefaultEngravaHooks,
    DerivedRecord,
    DerivedRecordError,
    DeriveGates,
    EdgeType,
    EmbeddingGenerationError,
    EmbeddingModelMismatchError,
    EmbeddingQueryPrefixMismatchError,
    InvalidTransitionError,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    StaleDataError,
    ThoughtNotFoundError,
    ThoughtRecord,
    ThoughtType,
    VectorDimensionMismatchError,
    WriteContentionError,
    WriteLockTimeoutError,
)
from engrava.domain import exceptions as engrava_exceptions
from engrava.domain.exceptions import DuplicateEdgeError, EngravaError
from engrava.infrastructure.sqlite.engrava_core import _derived_thought_id
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

import engrava_mcp.server as server_module
from engrava_mcp.server import (
    DUPLICATE_EDGE_MESSAGE,
    EDGE_ID_COLLISION_MESSAGE,
    SERVER_NAME,
    SQLITE_MAX_BOUND_INT,
    EmbeddingQueryNotSupportedError,
    StoreProvider,
    _query_declares_find,
    _tool_errors,
    link_thoughts_impl,
    query_memory_impl,
    register_tools,
    store_thought_impl,
    update_thought_impl,
)
from tests.conftest import make_thought
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from engrava import DeriveContext
    from mcp import Client

#: Substrings that would indicate a leaked traceback or internal symbol.
#: Error messages shown to a client must contain none of them.
_LEAK_MARKERS = (
    "Traceback",
    'File "',
    "StoreNotReadyError",
    "UnsupportedQueryError",
    "UnexecutableQueryError",
    "MalformedFindError",
    "MindQLParseError",
    "ThoughtNotFoundError",
    "ReferentialIntegrityError",
    "SqliteEngravaCore",
    "lifespan",
    # Database-constraint internals: a UNIQUE violation's raw message names the
    # edge table and its columns — none of these may reach the client.
    "IntegrityError",
    "UNIQUE constraint",
    "edge.from_thought_id",
    "edge.to_thought_id",
    "edge.edge_type",
    "edge.edge_id",
    # Domain-model-validation internals: Pydantic's raw message names the model
    # class and links its docs site.
    "ValidationError",
    "ThoughtRecord",
    "pydantic",
    "errors.pydantic.dev",
    # Lifecycle- and action-transition internals: the raw InvalidTransitionError
    # message names the internal status type.
    "InvalidTransitionError",
    "Invalid LifecycleStatus transition",
    "Invalid ActionStatus transition",
    # StaleDataError's raw message names the internal entity-type symbol.
    "StaleDataError",
    "Stale data:",
    # The busy-store, long-write-timeout and unusable-store errors must not name
    # their own types.
    "WriteContentionError",
    "WriteLockTimeoutError",
    "ConnectionQuarantinedError",
    # A bare ValueError's raw phrasing (duplicate thought_id, oversized edge
    # metadata) must be replaced, not forwarded.
    "Thought already exists:",
    "metadata serialized size",
    # The embeddings-refusal and overflow guards must not name their own type.
    "EmbeddingQueryNotSupportedError",
    "OverflowError",
    "convert to SQLite INTEGER",
    # Write-path auto-embed errors must not name their own types or echo
    # EmbeddingModelMismatchError's / EmbeddingGenerationError's raw phrasing
    # (which embeds the store's internal model bookkeeping, or -- for
    # EmbeddingGenerationError -- the embedding provider's own diagnostic
    # text verbatim).
    "EmbeddingModelMismatchError",
    "EmbeddingGenerationError",
    "Embedding model mismatch:",
    "Failed to auto-embed thought",
    "was not produced",
    # The search-time embedding-mismatch errors must not name their own type
    # or echo the store's raw dimension integers / prefix values.
    "VectorDimensionMismatchError",
    "query vector dimension mismatch",
    "store expects",
    "EmbeddingQueryPrefixMismatchError",
    "Embedding query prefix mismatch",
    "corpus was built to pair with",
    # DerivedRecordError's raw message names its own type's wrapping and the
    # library's internal per-reason phrasing; none of it may reach the client.
    "DerivedRecordError",
    "max_derived_per_source",
    "identity collides with",
    "[source=",
    # A damaged stored record's error must not name its own type or the decoding
    # failure types engrava records for it.
    "CorruptRecordError",
    "UnicodeDecodeError",
    "metadata_json",
    # The residual write guard must not name its own private type, or the
    # exception type/text of whatever it wrapped.
    "_ResidualWriteError",
    "does not classify",
)

#: Phrases that would wrongly suggest raw SQL is runnable over the wire.
#: The ``FIND``-only rejection message must contain none of them.
_SQL_INVITATIONS = (
    "use select",
    "run select",
    "raw sql",
    "arbitrary sql",
    "try select",
    "select is",
    "select instead",
)


@asynccontextmanager
async def _client_for(store: SqliteEngravaCore) -> AsyncIterator[Client]:
    """Open a connected client whose tools query the given store.

    Builds a server, points a :class:`StoreProvider` at ``store``, registers
    the tools, and connects the in-process client so the real tool boundary
    (and MCPServer's error wrapping) runs end to end.

    Args:
        store: The seeded store the tools should query.

    Yields:
        A connected client session wired to ``store``.

    """
    server: MCPServer = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    async with connect_client(server) as client:
        yield client


@asynccontextmanager
async def _store_less_client() -> AsyncIterator[Client]:
    """Open a connected client whose provider never received a store.

    Registering the tools against an unpopulated :class:`StoreProvider`
    reproduces a deployment whose store has not been configured: the first
    tool call hits the store-not-ready condition at the real boundary.

    Yields:
        A connected client session backed by a store-less provider.

    """
    server: MCPServer = MCPServer(SERVER_NAME)
    register_tools(server, StoreProvider(), read_only=False)
    async with connect_client(server) as client:
        yield client


def _error_text(content: object) -> str:
    """Extract the text of a tool error result's first content block.

    Args:
        content: The ``content`` sequence of a ``CallToolResult``.

    Returns:
        The ``text`` attribute of the first content block.

    """
    assert isinstance(content, list)
    assert content, "an error result must carry a content block"
    text = content[0].text  # type: ignore[union-attr]
    assert isinstance(text, str)
    return text


def _assert_no_raw_duplicate_phrasing(text: str) -> None:
    """Assert the store's own duplicate-edge wording never reaches the client.

    The typed ``DuplicateEdgeError`` reads "edge relationship already exists:
    '<id>' -[TYPE]-> '<id>'". That phrasing belongs to the store and may change
    at any time, so forwarding it would put an upstream string on our wire
    contract.

    Args:
        text: The client-facing error message to inspect.

    """
    lowered = text.lower()
    assert "edge relationship" not in lowered, f"leaked the store's phrasing: {text!r}"
    assert "already exists:" not in lowered, f"leaked the store's phrasing: {text!r}"
    assert "-[" not in text, f"leaked the store's edge notation: {text!r}"


def _assert_no_leak(text: str) -> None:
    """Assert an error message leaks no path, stack frame, or symbol name.

    Args:
        text: The client-facing error message to inspect.

    """
    for marker in _LEAK_MARKERS:
        assert marker not in text, f"error message leaked {marker!r}: {text!r}"
    # No forward-slash path segment ...
    assert not re.search(r"/\w", text), f"error message leaked a '/' path: {text!r}"
    # ... and no backslash path segment.
    assert "\\" not in text, f"error message leaked a '\\' path: {text!r}"


class TestStoreNotReady:
    """The store-not-ready condition surfaces an actionable config hint."""

    async def test_reports_missing_store_with_env_var_hint(self) -> None:
        async with _store_less_client() as client:
            result = await client.call_tool("memory_stats", {})

        assert result.is_error is True
        text = _error_text(result.content)
        # Actionable: it names the two documented configuration env vars ...
        assert "ENGRAVA_DB_PATH" in text
        assert "ENGRAVA_MCP_CONFIG" in text
        # ... and leaks no path, stack frame, or internal symbol.
        _assert_no_leak(text)


class TestUnsupportedQuery:
    """A non-``FIND`` ``query_memory`` is rejected with the FIND contract."""

    async def test_select_is_rejected_and_message_states_find_only(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": "SELECT thought_id FROM thought"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        # The guard still rejects the query and states the FIND-only contract.
        assert "FIND" in text
        assert "only FIND" in text
        _assert_no_leak(text)

    async def test_count_is_rejected_with_find_example(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "COUNT thoughts"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "FIND" in text
        # A valid FIND example is offered to get the caller back on track.
        assert "FIND thoughts WHERE" in text
        _assert_no_leak(text)


class TestGuardPreservation:
    """The FIND-only guard must reject SELECT without ever inviting SQL."""

    async def test_select_rejection_does_not_invite_sql(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": "SELECT * FROM thought WHERE 1=1"},
            )

        # The rejection itself is intact: a SELECT still fails.
        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()

        # The message asserts the FIND-only contract ...
        assert "find" in lowered
        assert "only find" in lowered
        # ... and must NOT suggest that raw SQL / SELECT is runnable.
        for invite in _SQL_INVITATIONS:
            assert invite not in lowered, f"message invited SQL via {invite!r}: {text!r}"
        # The only mention of SELECT permitted is echoing the rejected verb.
        # Stripping that quoted echo, no bare "SELECT" remains — so the
        # message never presents SELECT as a usable command.
        assert "SELECT" not in text.replace("'SELECT'", "")

    async def test_extension_command_is_also_rejected(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # A made-up verb parses as an unknown command and is rejected too —
        # the surface stays restricted to FIND, not just "not SELECT".
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "DROP thoughts"})

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "only find" in lowered
        _assert_no_leak(text)
        # The message must NOT leak the parser's full command set. For an
        # unrecognised verb the raw parser error reads "Expected FIND, COUNT,
        # SELECT, or extension command" — naming COUNT / SELECT / extension
        # would advertise commands the MCP surface deliberately hides. The
        # input verb ("DROP") is not echoed, so none of these may appear.
        assert "COUNT" not in text
        assert "SELECT" not in text
        assert "extension" not in lowered

    async def test_lowercase_whitespace_padded_unknown_verb_is_also_rejected(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # The verb classifier that routes a MindQLParseError to the specific
        # or the generic message must not itself be fooled by case or
        # padding: a lowercase, whitespace-padded unknown verb is still "not
        # FIND", so it keeps the generic message and the command set stays
        # hidden. This is the guard the classifier exists to protect, not a
        # by-product of it.
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "  drop   thoughts  "})

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "only find" in lowered
        _assert_no_leak(text)
        assert "COUNT" not in text
        assert "SELECT" not in text
        assert "extension" not in lowered


class TestQueryDeclaresFind:
    """``_query_declares_find`` classifies the verb, and fails safe.

    This is the discriminator ``query_memory_impl`` uses to decide which
    message a ``MindQLParseError`` gets. It never interprets the query — it
    only reads the first token, after stripping an optional ``EXPLAIN``
    prefix the same way ``parse()`` does — and it returns ``False`` on
    anything ambiguous rather than risk a false positive that would route an
    unrecognised-verb failure to the specific-message branch.
    """

    @pytest.mark.parametrize(
        "query",
        [
            "FIND thoughts",
            "FIND",
            "FIND nosuchtable",
            "  find thoughts LIMIT 5",
            "FiNd nosuchtable",
            "EXPLAIN FIND thoughts",
            "EXPLAIN   FIND nosuchtable",
            "explain find thoughts",
        ],
    )
    def test_recognises_find_case_and_whitespace_insensitively(self, query: str) -> None:
        assert _query_declares_find(query) is True

    @pytest.mark.parametrize(
        "query",
        [
            "COUNT thoughts",
            "SELECT * FROM thought",
            "DROP thoughts",
            "  drop   thoughts  ",
            "FINDER thoughts",
            "",
            "   ",
            "EXPLAIN",
            "EXPLAIN   ",
            "explain",
        ],
    )
    def test_fails_safe_to_false_on_anything_not_confidently_find(self, query: str) -> None:
        # Every one of these either is not FIND (COUNT, SELECT, DROP,
        # "FINDER" is not "FIND") or is too ambiguous to call at all (empty,
        # a bare EXPLAIN with nothing after it) -- both fail the same way, to
        # the side that keeps the generic message.
        assert _query_declares_find(query) is False


class TestMalformedFind:
    """A query whose own verb is FIND reports the parser's specific diagnosis.

    ``query_memory_impl`` classifies the verb itself, before ``parse()`` ever
    runs (see ``_query_declares_find`` in ``tools/query.py``): when the query's
    first token, after an optional ``EXPLAIN`` prefix, is ``FIND``
    case-insensitively, whatever ``parse()`` then rejects the query for
    cannot be the unrecognised-verb message — it is necessarily about that
    FIND's own content (a bad table, a bad condition, a missing table name)
    — so the raw diagnosis is surfaced verbatim instead of the generic
    FIND-only message. A query whose verb is *not* FIND (an unrecognised verb,
    or anything the classifier does not confidently recognise) keeps the
    generic message; that side is covered by
    :class:`TestGuardPreservation`.
    """

    async def test_find_alone_reports_its_own_diagnosis(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "FIND"})

        assert result.is_error is True
        text = _error_text(result.content)
        # The parser's own diagnosis reaches the client verbatim ...
        assert "FIND requires a table name" in text
        # ... rather than the generic FIND-only message.
        assert "could not be parsed" not in text
        _assert_no_leak(text)

    async def test_unknown_table_names_the_table(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "FIND nosuchtable"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "nosuchtable" in text
        assert "could not be parsed" not in text
        _assert_no_leak(text)

    async def test_invalid_condition_names_the_condition(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": "FIND thoughts WHERE priority ~~ 'P1'"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        # The rejected condition text reaches the client ...
        assert "priority ~~ 'P1'" in text
        # ... rather than the generic FIND-only message.
        assert "could not be parsed" not in text
        _assert_no_leak(text)

    async def test_explain_prefix_gets_the_same_specific_diagnosis(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # EXPLAIN is stripped before the verb is read, both by parse() and by
        # the classifier that decides which message to give — so a malformed
        # FIND behind EXPLAIN is diagnosed the same as one without it.
        async with _client_for(store) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": "EXPLAIN FIND nosuchtable"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        assert "nosuchtable" in text
        assert "could not be parsed" not in text
        _assert_no_leak(text)

    async def test_mixed_case_find_still_gets_the_specific_diagnosis(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # The verb classifier folds case exactly like parse() does, so a
        # mixed-case verb is still recognised as FIND.
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "FiNd nosuchtable"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "nosuchtable" in text
        assert "could not be parsed" not in text
        _assert_no_leak(text)

    async def test_lowercase_whitespace_padded_find_still_executes(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # A lowercase, whitespace-padded FIND that is otherwise valid is not
        # touched by the classifier at all: it parses and executes normally.
        # This guards against a classifier bug that would reject or mishandle
        # a perfectly good query just because of case or padding.
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "  find thoughts LIMIT 5"})

        assert result.is_error is not True


class TestUnexecutableFind:
    """A FIND that parses fine but fails at execution reports the diagnosis.

    ``FIND thoughts WHERE nosuchfield = 'x'`` is a syntactically valid FIND —
    it parses — and only fails once the executor checks the column against
    the table's allowlist. Like the parse()-stage failures in
    :class:`TestMalformedFind`, this diagnosis is safe to surface verbatim:
    the query has committed to FIND (whether by parsing all the way through,
    here, or merely by its own leading verb, there) before failing, so the
    message cannot name another MindQL command the way the parser's
    unrecognised-verb message would.
    """

    async def test_unknown_column_names_the_column(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": "FIND thoughts WHERE nosuchfield = 'x'"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        # The specific diagnosis reaches the client, naming the bad column ...
        assert "nosuchfield" in text
        # ... rather than being swallowed by the generic FIND-only message.
        assert "could not be parsed" not in text
        _assert_no_leak(text)


class TestUpdateMissingThought:
    """Updating an absent thought names the missing identifier.

    Over the real wire, an ``update_thought`` of a missing thought reaches the
    text below through its own post-write read-back (its ``NOT_FOUND``
    outcome), not through this module's ``ThoughtNotFoundError`` branch --
    the two happen to use the identical curated wording. The second test here
    pins that branch directly. A ``ThoughtNotFoundError`` that arrives through
    ``store.create_thought`` (a provider can raise any type after the thought
    is stored) also reaches that branch.
    """

    async def test_missing_thought_reports_id_with_hint(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "ghost-thought", "essence": "x"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        # The offending id is echoed so the caller knows which one is wrong.
        assert "ghost-thought" in text
        # An actionable next step is offered.
        assert "search_memory" in text or "list_memory" in text
        _assert_no_leak(text)

    async def test_direct_error_maps_to_the_same_message_shape(self) -> None:
        missing_id = "ghost-thought-direct"
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise ThoughtNotFoundError(missing_id)

        text = str(excinfo.value)
        assert "ghost-thought-direct" in text
        assert "search_memory" in text or "list_memory" in text
        _assert_no_leak(text)


class TestLinkMissingEndpoint:
    """Linking to an absent endpoint names the missing identifier."""

    async def test_missing_endpoint_reports_id_with_hint(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "ghost-endpoint",
                    "edge_type": "ASSOCIATED",
                },
            )

        assert result.is_error is True
        text = _error_text(result.content)
        # The dangling endpoint id is echoed ...
        assert "ghost-endpoint" in text
        # ... and the message leaks no path, stack frame, or class name.
        _assert_no_leak(text)


class TestDuplicateEdge:
    """A duplicate ``link_thoughts`` edge is mapped to a schema-free message."""

    async def test_duplicate_link_reports_clean_message_no_schema(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # The two seeded thoughts can be linked once; a second identical link
        # violates the (source, target, type) UNIQUE constraint. The raw
        # sqlite3 message names the edge table and its columns — the client
        # must instead get a curated, schema-free message.
        async with _client_for(store) as client:
            first = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "ASSOCIATED",
                },
            )
            assert first.is_error is False  # the first link succeeds

            duplicate = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "ASSOCIATED",
                },
            )

        assert duplicate.is_error is True
        text = _error_text(duplicate.content)
        # Actionable: it explains the uniqueness rule in user terms ...
        assert "already" in text.lower()
        # ... it is OUR curated wording, not the store's own phrasing ...
        assert DUPLICATE_EDGE_MESSAGE in text
        _assert_no_raw_duplicate_phrasing(text)
        # ... and leaks no table/column names, raw constraint text, or symbol.
        _assert_no_leak(text)

    async def test_typed_duplicate_error_maps_to_the_curated_message(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # The store signals a duplicate edge with a typed DuplicateEdgeError
        # whose own message spells out the endpoints in the store's phrasing.
        # That wording is the store's to change at will, so it must never reach
        # the client: the guard maps it to our curated message instead. This test
        # pins that mapping.
        await link_thoughts_impl(store, "thought-alpha", "thought-beta", EdgeType.ASSOCIATED)

        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await link_thoughts_impl(
                    store, "thought-alpha", "thought-beta", EdgeType.ASSOCIATED
                )

        text = str(excinfo.value)
        assert text == DUPLICATE_EDGE_MESSAGE
        _assert_no_raw_duplicate_phrasing(text)
        _assert_no_leak(text)

    async def test_both_duplicate_paths_are_indistinguishable(self) -> None:
        # A duplicate may surface as the typed error or as a raw UNIQUE
        # violation depending on the path taken; a client must not be able to
        # tell which happened.
        typed = DuplicateEdgeError("a", "b", "ASSOCIATED")
        raw = sqlite3.IntegrityError("UNIQUE constraint failed: edge.from_thought_id")

        messages: list[str] = []
        for failure in (typed, raw):
            with pytest.raises(ToolError) as excinfo:
                async with _tool_errors():
                    raise failure
            messages.append(str(excinfo.value))

        assert messages[0] == messages[1] == DUPLICATE_EDGE_MESSAGE


class TestInvalidFieldValue:
    """An invalid field value is mapped without leaking Pydantic internals."""

    async def test_empty_essence_reports_clean_validation_message(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # ``essence`` has a minimum length; an empty string fails domain-model
        # validation. The raw Pydantic error names the model class and links
        # its docs site — the client must get a curated message instead. The
        # tool's input schema refuses an empty essence before the tool
        # runs, so this drives the implementation directly: it is the
        # translation of the domain error that is under test.
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await store_thought_impl(store, essence="", content="some content")

        text = str(excinfo.value)
        # Actionable: it points at the offending field and says it is invalid ...
        assert "invalid" in text.lower()
        assert "essence" in text.lower()
        # ... and leaks no Pydantic URL, model class name, or symbol.
        _assert_no_leak(text)

    async def test_out_of_range_confidence_reports_clean_message(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # ``confidence`` is constrained to [0.0, 1.0] by the domain model, and
        # the tool's input schema publishes the same range, so over the wire an
        # out-of-range value never reaches the tool body. This drives the
        # implementation directly, which still reaches the ValidationError
        # mapping. The curated message names the field, never the model.
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await store_thought_impl(store, essence="ok", content="c", confidence=5.0)

        text = str(excinfo.value)
        assert "invalid" in text.lower()
        assert "confidence" in text.lower()
        _assert_no_leak(text)


class TestIllegalTransition:
    """An illegal lifecycle change is mapped without the internal type name.

    Over the real wire, an illegal ``update_thought`` transition reaches the
    text below through its own post-write read-back (its ``MISMATCH``
    outcome's detail sentence), not through this module's
    ``InvalidTransitionError`` branch -- the detail sentence is that branch's
    own rule text. The last test here pins that branch directly. An
    ``InvalidTransitionError`` that arrives through ``store.create_thought``
    (a provider can raise any type after the thought is stored) also reaches
    that branch.
    """

    async def test_backwards_transition_reports_clean_message(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # The seeded thoughts are ACTIVE; ACTIVE -> CREATED is backwards and
        # illegal. MCPServer coerces the wire status to the LifecycleStatus enum,
        # so the store's transition guard fires. The raw message names the
        # internal status type — the client must get a curated message instead.
        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "lifecycle_status": "CREATED"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        # Actionable: it states the move in plain terms (the public state names
        # are fine; the internal type name is not) ...
        assert "ACTIVE" in text
        assert "CREATED" in text
        assert "not allowed" in text.lower() or "cannot" in text.lower()
        # ... and names what IS allowed from ACTIVE (ARCHIVED, DONE) instead of
        # restating a fixed chain: a chain such as "cannot move backwards or
        # skip ahead" would be false, because ARCHIVED -> ACTIVE moves
        # backwards and ACTIVE -> ARCHIVED skips DONE, and both are allowed by
        # LifecycleStatus.allowed_transitions().
        assert "ARCHIVED" in text
        assert "DONE" in text
        assert "skip" not in text.lower()
        assert "backwards" not in text.lower()
        # ... and leaks neither the raw "Invalid LifecycleStatus transition"
        # phrasing nor the exception class name.
        _assert_no_leak(text)

    async def test_illegal_transition_does_not_change_state(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # The rejection is real: the thought stays ACTIVE after an illegal
        # update attempt, confirming the guard blocks the write (not just the
        # message wrapper).
        async with _client_for(store) as client:
            await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "lifecycle_status": "CREATED"},
            )
            after = await client.call_tool("get_thought", {"thought_id": "thought-alpha"})

        assert after.is_error is False
        assert after.structured_content is not None
        assert after.structured_content["thought"]["lifecycle_status"] == "ACTIVE"

    async def test_direct_error_maps_to_the_same_message_shape(self) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise InvalidTransitionError(
                    entity_type="LifecycleStatus", current_state="ACTIVE", target_state="CREATED"
                )

        text = str(excinfo.value)
        assert "ACTIVE" in text
        assert "CREATED" in text
        assert "cannot" in text.lower()
        _assert_no_leak(text)


class TestTransitionMessageMatchesAllowedTransitions:
    """The curated message never asserts a rule ``allowed_transitions()`` contradicts.

    Swept for every state of both state-machine enums ``InvalidTransitionError``
    can carry — including ``ActionStatus``, not reachable through any tool this
    server exposes today, because ``entity_type`` alone decides the branch and a
    future tool must not inherit a stale message. ``LifecycleStatus`` and
    ``ActionStatus`` share no state-value strings, so a swept assertion that a
    non-allowed value is absent cannot pass by accident on the other enum's
    value of the same name.
    """

    @staticmethod
    async def _raise_invalid_transition(exc: InvalidTransitionError) -> ToolError:
        """Run ``exc`` through ``_tool_errors`` and return the curated ``ToolError``."""
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise exc
        return excinfo.value

    @pytest.mark.parametrize("current", list(LifecycleStatus))
    async def test_lifecycle_status_names_only_actually_allowed_targets(
        self, current: LifecycleStatus
    ) -> None:
        exc = InvalidTransitionError(
            entity_type="LifecycleStatus", current_state=current.value, target_state="X"
        )
        tool_error = await self._raise_invalid_transition(exc)
        text = str(tool_error)

        assert current.value in text
        allowed = current.allowed_transitions()
        if allowed:
            for target in allowed:
                assert target.value in text
            for other in LifecycleStatus:
                if other not in allowed and other is not current:
                    assert other.value not in text
        else:
            assert "terminal" in text.lower()
            for other in LifecycleStatus:
                if other is not current:
                    assert other.value not in text
        assert "skip" not in text.lower()
        assert "backwards" not in text.lower()
        _assert_no_leak(text)

    @pytest.mark.parametrize("current", list(ActionStatus))
    async def test_action_status_names_only_actually_allowed_targets(
        self, current: ActionStatus
    ) -> None:
        exc = InvalidTransitionError(
            entity_type="ActionStatus", current_state=current.value, target_state="X"
        )
        tool_error = await self._raise_invalid_transition(exc)
        text = str(tool_error)

        assert current.value in text
        allowed = current.allowed_transitions()
        if allowed:
            for target in allowed:
                assert target.value in text
            for other in ActionStatus:
                if other not in allowed and other is not current:
                    assert other.value not in text
        else:
            assert "terminal" in text.lower()
            for other in ActionStatus:
                if other is not current:
                    assert other.value not in text
        _assert_no_leak(text)

    async def test_unrecognised_entity_type_states_no_specific_rule(self) -> None:
        # A future engrava release could raise InvalidTransitionError for some
        # other entity_type; the message must not guess at a chain for it, and
        # must not crash trying.
        exc = InvalidTransitionError(
            entity_type="SomeFutureEntity", current_state="A", target_state="B"
        )
        tool_error = await self._raise_invalid_transition(exc)
        text = str(tool_error)

        assert "A" in text
        assert "B" in text
        assert "allowed transitions" not in text.lower()
        assert "terminal" not in text.lower()
        _assert_no_leak(text)


class TestSuccessPathUnchanged:
    """Mapping errors must not alter what a successful tool call returns."""

    async def test_valid_find_still_succeeds(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # The seeded store has two ACTIVE thoughts; a valid FIND returns rows
        # with no error, confirming the wrapper is presentation-only.
        async with _client_for(store) as client:
            result = await client.call_tool(
                "query_memory",
                {"query": "FIND thoughts WHERE lifecycle_status = 'ACTIVE'"},
            )

        assert result.is_error is False
        assert result.structured_content is not None
        assert "thought_id" in result.structured_content["columns"]
        assert len(result.structured_content["rows"]) == 2

    async def test_valid_keyword_search_still_succeeds(
        self,
        store: SqliteEngravaCore,
    ) -> None:
        # A well-formed call through a wrapped read tool returns its normal
        # payload unchanged — the error wrapper adds nothing on the happy path.
        async with _client_for(store) as client:
            result = await client.call_tool("search_keywords", {"query": "coffee"})

        assert result.is_error is False
        assert result.structured_content is not None
        assert "results" in result.structured_content


class TestUnrecognisedIntegrityError:
    """A non-UNIQUE integrity error is re-raised unchanged, never masked."""

    async def test_non_unique_integrity_error_propagates_unchanged(self) -> None:
        # The wrapper maps only the UNIQUE (duplicate-edge) case to a curated
        # message; any other constraint violation must propagate as the raw
        # sqlite3.IntegrityError so it is never silently described or masked.
        original = sqlite3.IntegrityError("FOREIGN KEY constraint failed")
        with pytest.raises(sqlite3.IntegrityError) as excinfo:
            async with _tool_errors():
                raise original
        assert excinfo.value is original

    async def test_unique_integrity_error_is_mapped_to_tool_error(self) -> None:
        # Sanity foil to the re-raise case: a UNIQUE violation is mapped to a
        # curated ToolError rather than re-raised.
        unique_violation = sqlite3.IntegrityError("UNIQUE constraint failed: edges.x")
        with pytest.raises(ToolError):
            async with _tool_errors():
                raise unique_violation


class TestDuplicateThoughtId:
    """A caller-supplied thought_id that collides with an existing thought.

    engrava reports this as a bare ``ValueError`` ("Thought already exists:
    <id>"), not a dedicated type -- the store's contract is the message text,
    not a catchable class -- so the client must not see it raw.
    """

    async def test_duplicate_id_reports_clean_message_with_alternatives(
        self, store: SqliteEngravaCore
    ) -> None:
        async with _client_for(store) as client:
            first = await client.call_tool(
                "store_thought",
                {"essence": "first", "content": "first body", "thought_id": "dup-thought"},
            )
            assert first.is_error is False

            duplicate = await client.call_tool(
                "store_thought",
                {"essence": "second", "content": "second body", "thought_id": "dup-thought"},
            )

        assert duplicate.is_error is True
        text = _error_text(duplicate.content)
        # Names the offending id ...
        assert "dup-thought" in text
        assert "already exists" in text.lower()
        # ... and offers both actionable alternatives.
        assert "thought_id" in text
        assert "deduplicate" in text
        _assert_no_leak(text)

    async def test_duplicate_id_does_not_overwrite_the_existing_thought(
        self, store: SqliteEngravaCore
    ) -> None:
        await store_thought_impl(
            store, essence="original", content="original body", thought_id="dup-thought-2"
        )

        with pytest.raises(ToolError):
            async with _tool_errors():
                await store_thought_impl(
                    store,
                    essence="replacement",
                    content="replacement body",
                    thought_id="dup-thought-2",
                )

        read_back = await store.get_thought("dup-thought-2")
        assert read_back is not None
        assert read_back.essence == "original"

    async def test_deduplicate_true_is_unaffected(self, store: SqliteEngravaCore) -> None:
        # A deduplicating store of identical content is a content-hash hit: it
        # returns the existing thought and raises no id-collision ValueError.
        # (A content-hash miss with an existing id does raise it.)
        content = "shared body for dedup-true regression"
        first = await store_thought_impl(store, essence="a", content=content, deduplicate=True)
        second = await store_thought_impl(store, essence="b", content=content, deduplicate=True)
        assert first["thought"]["thought_id"] == second["thought"]["thought_id"]


class TestConcurrentThoughtUpdate:
    """A concurrent write that loses the optimistic-concurrency guard.

    ``update_thought`` reads the thought's ``revision`` and guards its
    write on that value unconditionally -- not opt-in, and not exposed as a
    wire argument. Simulated here by advancing the stored row underneath the
    read ``update_thought`` already took, the same window a second real
    writer on a second store instance would race into (see
    ``StaleDataError``'s own docstring: a second store on the same database
    file is outside what the in-process write lock can reach).
    """

    @staticmethod
    def _install_racing_read(monkeypatch: pytest.MonkeyPatch, store: SqliteEngravaCore) -> None:
        """Make the next ``_get_thought_row`` also advance the real row.

        The snapshot ``update_thought`` reads is returned unchanged, so the
        ``revision`` it captured is stale relative to the row its write is
        guarded against -- reproducing what a second writer landing in that
        exact window would do.
        """
        real_get_thought_row = type(store)._get_thought_row

        async def _racing_get_thought_row(self: SqliteEngravaCore, thought_id: str) -> object:
            row = await real_get_thought_row(self, thought_id)
            await self._db.execute(
                "UPDATE thought SET revision = revision + 1 WHERE thought_id = ?",
                (thought_id,),
            )
            return row

        monkeypatch.setattr(type(store), "_get_thought_row", _racing_get_thought_row)

    async def test_reports_actionable_retry_message_over_the_wire(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_racing_read(monkeypatch, store)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "essence": "raced update"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        assert "thought-alpha" in text
        assert "changed" in text.lower() or "modified" in text.lower()
        # Actionable: names the retry path.
        assert "get_thought" in text
        _assert_no_leak(text)

    async def test_raced_update_writes_nothing(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_racing_read(monkeypatch, store)

        with pytest.raises(ToolError):
            async with _tool_errors():
                await update_thought_impl(store, "thought-alpha", essence="raced update")

        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.essence != "raced update"

    async def test_direct_stale_data_error_maps_to_the_same_message_shape(self) -> None:
        # Regression guard for the message contract itself, independent of
        # how the race is reproduced.
        err = StaleDataError(
            entity_type="ThoughtRecord", entity_id="thought-alpha", expected_version=3
        )
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise err
        text = str(excinfo.value)
        assert "thought-alpha" in text
        assert "get_thought" in text
        _assert_no_leak(text)


class TestOversizedEdgeMetadata:
    """Edge metadata above engrava's serialized-size limit.

    Reported as a bare ``ValueError`` shared with the thought-metadata path
    inside engrava, but ``store_thought`` / ``update_thought`` do not expose
    ``metadata`` on this wire surface at all -- ``link_thoughts`` is the only
    reachable caller, so the curated message stays edge-specific rather than
    echoing the store's thought-oriented "store it in content instead" advice.
    """

    async def test_oversized_metadata_reports_clean_edge_specific_message(
        self, store: SqliteEngravaCore
    ) -> None:
        oversized = {"blob": "x" * 70_000}
        async with _client_for(store) as client:
            result = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "ASSOCIATED",
                    "metadata": oversized,
                },
            )

        assert result.is_error is True
        text = _error_text(result.content)
        assert "metadata" in text.lower()
        assert "too large" in text.lower()
        # The two byte counts the store computed are surfaced ...
        assert "65536" in text
        # ... but the store's own "content" field advice is thought-specific
        # and must not appear on this edge-only path.
        assert "`content`" not in text
        _assert_no_leak(text)

    async def test_oversized_metadata_creates_no_edge(self, store: SqliteEngravaCore) -> None:
        oversized = {"blob": "x" * 70_000}
        with pytest.raises(ToolError):
            async with _tool_errors():
                await link_thoughts_impl(
                    store,
                    "thought-alpha",
                    "thought-beta",
                    EdgeType.ASSOCIATED,
                    metadata=oversized,
                )

        edges = await store.get_edges("thought-alpha", direction="OUT")
        assert edges == []

    async def test_in_range_metadata_is_unaffected(self, store: SqliteEngravaCore) -> None:
        result = await link_thoughts_impl(
            store,
            "thought-alpha",
            "thought-beta",
            EdgeType.ASSOCIATED,
            metadata={"topic": "regression check"},
        )
        assert result["edge"]["metadata"] == {"topic": "regression check"}

    async def test_message_shape_change_falls_back_to_a_generic_message(self) -> None:
        # Defense in depth for the regex extracting the two byte counts: if
        # engrava's message ever carries the "metadata serialized size" prefix
        # without the exact "N bytes exceeds maximum M bytes" shape the regex
        # expects, the branch still raises a clean, if less specific, message
        # rather than crashing on a failed match or falling through unmapped.
        reshaped = ValueError("metadata serialized size is too large now")
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise reshaped
        text = str(excinfo.value)
        assert "too large" in text.lower()
        _assert_no_leak(text)


class TestUnrelatedValueErrorIsNeverSwallowed:
    """A ``ValueError`` matching none of the curated prefixes propagates unchanged.

    The plain ``ValueError`` branch curates three specific shapes (a duplicate
    ``thought_id``, a self-edge and oversized edge metadata) and must re-raise
    anything else, so a future, unrelated ``ValueError`` is never silently
    misdescribed or swallowed.
    """

    async def test_unrelated_value_error_propagates_unchanged(self) -> None:
        original = ValueError("some other failure entirely")
        with pytest.raises(ValueError, match="some other failure entirely") as excinfo:
            async with _tool_errors():
                raise original
        assert excinfo.value is original


class TestEdgeIdCollision:
    """A caller-supplied ``edge_id`` colliding with an existing edge's PK.

    Distinct from the (from, to, type) UNIQUE violation :class:`TestDuplicateEdge`
    covers: SQLite raises the same ``sqlite3.IntegrityError`` with "UNIQUE" in
    the text either way (a PRIMARY KEY is a UNIQUE index internally), but the
    two are different constraints with different causes -- attributing this
    one to the other tells the caller to change the edge type, which does
    nothing for an id collision.
    """

    async def test_colliding_edge_id_reports_the_real_cause(self, store: SqliteEngravaCore) -> None:
        await link_thoughts_impl(
            store,
            "thought-alpha",
            "thought-beta",
            EdgeType.ASSOCIATED,
            edge_id="edge-fixed-id",
        )

        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                # A different (from, to, type) -- would succeed on its own --
                # but the same edge_id, so only the PRIMARY KEY collides.
                await link_thoughts_impl(
                    store,
                    "thought-beta",
                    "thought-alpha",
                    EdgeType.DEPENDS_ON,
                    edge_id="edge-fixed-id",
                )

        text = str(excinfo.value)
        assert text == EDGE_ID_COLLISION_MESSAGE
        # It must NOT be attributed to the (from, to, type) duplicate cause,
        # nor suggest changing the edge type as the repair.
        assert text != DUPLICATE_EDGE_MESSAGE
        assert "already links those two thoughts" not in text
        assert "changing the edge type will not resolve" in text.lower()
        _assert_no_leak(text)

    async def test_colliding_edge_id_over_the_wire(self, store: SqliteEngravaCore) -> None:
        async with _client_for(store) as client:
            first = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "ASSOCIATED",
                    "edge_id": "edge-wire-fixed",
                },
            )
            assert first.is_error is False

            collision = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-beta",
                    "to_thought_id": "thought-alpha",
                    "edge_type": "DEPENDS_ON",
                    "edge_id": "edge-wire-fixed",
                },
            )

        assert collision.is_error is True
        text = _error_text(collision.content)
        assert EDGE_ID_COLLISION_MESSAGE in text
        _assert_no_leak(text)

    async def test_the_from_to_type_duplicate_is_still_correctly_attributed(
        self, store: SqliteEngravaCore
    ) -> None:
        # Regression guard: distinguishing the PK collision must not break
        # the (from, to, type) mapping it sits beside.
        await link_thoughts_impl(store, "thought-alpha", "thought-beta", EdgeType.ASSOCIATED)
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await link_thoughts_impl(
                    store, "thought-alpha", "thought-beta", EdgeType.ASSOCIATED
                )
        assert str(excinfo.value) == DUPLICATE_EDGE_MESSAGE


class TestOverflowingNumericBound:
    """A wire-supplied integer that would overflow SQLite's own bind range.

    ``offset`` / ``min_cycle`` / ``max_cycle`` are bound to
    ``[..., SQLITE_MAX_BOUND_INT]`` by their types (see ``test_wire_bounds.py``
    for the wire-level rejection), so such values do not reach a bind call.
    This class covers the ``_tool_errors`` translation directly, as defense in
    depth for any such parameter the type does not bound, or a future one that
    forgets it.
    """

    async def test_direct_overflow_error_maps_to_a_clean_message(self) -> None:
        raw = OverflowError("Python int too large to convert to SQLite INTEGER")
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise raw
        text = str(excinfo.value)
        assert str(SQLITE_MAX_BOUND_INT) in text
        _assert_no_leak(text)

    async def test_offset_at_the_overflow_value_is_rejected_at_the_impl_layer(
        self, store: SqliteEngravaCore
    ) -> None:
        # 2**63 is the first value outside SQLite's signed 64-bit range. Without
        # a bound it would reach sqlite3's bind call inside list_memory_impl and
        # raise a raw OverflowError. _check_bound rejects it before the store is
        # touched, with the same clean message this class's first test pins.
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await server_module.list_memory_impl(store, offset=2**63)
        text = str(excinfo.value)
        assert "offset" in text
        assert str(SQLITE_MAX_BOUND_INT) in text
        _assert_no_leak(text)

    async def test_offset_at_the_old_overflow_value_is_rejected_over_the_wire(
        self, store: SqliteEngravaCore
    ) -> None:
        # Over the real MCP boundary this value is rejected by the advertised
        # schema before list_memory_impl ever runs -- a different layer from
        # the previous test, so only the rejection itself is asserted here.
        # NOTE: MCPServer's own argument-schema rejection message names
        # "pydantic" and carries a docs URL, as it does for other annotated
        # bound arguments (e.g. limit=10**18). That text is the SDK's
        # protocol-layer formatting, not the _tool_errors translation table
        # this file tests, so it is not asserted on here.
        async with _client_for(store) as client:
            result = await client.call_tool("list_memory", {"offset": 2**63})
        assert result.is_error is True


class TestEmbeddingQueryRefusal:
    """``FIND embeddings`` is refused outright rather than crashing on the blob.

    Without the refusal, the crash would happen *after* ``query_memory_impl`` returns --
    inside MCPServer's own response serialisation, once the returned dict's
    ``rows`` carry the embedding's raw ``bytes`` -- which is outside
    ``_tool_errors``'s ``try``/``except`` by the time it happens. Refusing the
    table at the query boundary, before any row is ever fetched, is the only
    place in this call this failure can be reached.
    """

    async def test_find_embeddings_is_refused_over_the_wire(self, store: SqliteEngravaCore) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "FIND embeddings"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "embed" in text.lower()
        assert "thoughts" in text.lower()
        _assert_no_leak(text)

    async def test_find_embeddings_is_refused_even_with_a_stored_vector(
        self, store: SqliteEngravaCore
    ) -> None:
        # A real stored vector is present, so an unguarded query would fetch
        # its raw bytes and crash unmapped during serialisation instead of
        # returning cleanly.
        await store.store_embedding("thought-alpha", [0.1, 0.2, 0.3])

        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "FIND embeddings"})

        assert result.is_error is True
        _assert_no_leak(_error_text(result.content))

    async def test_impl_raises_typed_error_for_the_embeddings_target(
        self, store: SqliteEngravaCore
    ) -> None:
        await store.store_embedding("thought-alpha", [0.1, 0.2, 0.3])
        with pytest.raises(EmbeddingQueryNotSupportedError):
            await query_memory_impl(store, "FIND embeddings")

    async def test_other_tables_are_unaffected(self, store: SqliteEngravaCore) -> None:
        result = await query_memory_impl(store, "FIND thoughts")
        assert isinstance(result["rows"], list)


class TestBusyStore:
    """A guarded write that could not start because another writer held the database.

    ``WriteContentionError`` is raised when a second process (or connection) holds
    the database's write lock past SQLite's own busy wait. Its docstring promises
    that nothing was written and that retrying the whole call is safe, so the
    message may say both. The server does not retry on its own.
    """

    @pytest.mark.parametrize(
        ("operation", "attempts"), [("some_guarded_write", 3), ("another_guarded_write", 1)]
    )
    async def test_direct_error_maps_to_a_retry_safe_message(
        self, operation: str, attempts: int
    ) -> None:
        # Pure translation-table coverage, independent of which real call
        # site reaches it: neither store_thought's nor update_thought's own
        # real path ends up here (both are intercepted earlier, with a
        # read-back), so the two cases below are arbitrary operation
        # names, not the tools of the same name.
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise WriteContentionError(operation=operation, attempts=attempts)

        text = str(excinfo.value)
        lowered = text.lower()
        assert "busy" in lowered
        assert "another writer" in lowered
        assert "nothing was changed" in lowered
        assert "retry" in lowered
        # The library's own bookkeeping and SQLite's vocabulary stay out.
        assert operation not in text
        assert "attempt" not in lowered
        assert "lock" not in lowered
        assert "sqlite" not in lowered
        assert "BEGIN" not in text
        _assert_no_leak(text)

    async def test_update_thought_reports_the_busy_store_over_the_wire(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # update_thought's own contention never reaches this
        # class's own direct-raise branch above -- it is answered
        # earlier, from a read-back (see TestUpdateThoughtPostWriteFailure's
        # own, same-scenario test for the full detail); this still drives it
        # over the real wire, to confirm the busy detail survives that path.
        async def _contended_update(
            self: SqliteEngravaCore, thought_id: str, **changes: object
        ) -> NoReturn:
            raise WriteContentionError(operation="update_thought", attempts=1)

        monkeypatch.setattr(type(store), "update_thought", _contended_update)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "essence": "contended update"},
            )

        # State first: the refused update wrote nothing.
        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.essence != "contended update"

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "busy" in lowered
        assert "does not show the requested values" in lowered
        assert "nothing was changed" not in lowered
        assert "retrying the call is safe" not in lowered
        _assert_no_leak(text)


class TestWriteTimeout:
    """A write that timed out waiting for a long-running write ahead of it.

    ``WriteLockTimeoutError`` is raised when a task cannot get the store's
    in-process write lock within its bound. The library does not promise that
    the timed-out call left nothing behind, so -- unlike the busy-store message
    -- the wording must not claim that, and must tell the caller to check first.
    """

    async def test_direct_error_maps_to_a_check_before_repeating_message(self) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise WriteLockTimeoutError(timeout_seconds=600.0)

        text = str(excinfo.value)
        lowered = text.lower()
        assert "long-running write" in lowered
        assert "timed out" in lowered
        assert "retry" in lowered
        assert "read the affected thought back" in lowered
        # No promise the library does not make ...
        assert "nothing" not in lowered
        assert "safe" not in lowered
        # ... and none of its internals.
        assert "600" not in text
        assert "second" not in lowered
        assert "lock" not in lowered
        assert "suspend_auto_commit" not in text
        _assert_no_leak(text)

    async def test_a_write_waiting_past_the_bound_reports_it_over_the_wire(self) -> None:
        # A real reproduction, not a stand-in: a store whose write-lock bound is
        # tiny, and a second task that holds a suspend_auto_commit() window open.
        # The tool call runs in a different task from the holder, so it can
        # neither share the hold nor outwait it.
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, write_lock_acquire_timeout_seconds=0.05)
        await backend.ensure_schema()
        window_open = asyncio.Event()
        close_window = asyncio.Event()

        async def _hold_the_window() -> None:
            async with backend.suspend_auto_commit():
                window_open.set()
                await close_window.wait()

        holder = asyncio.create_task(_hold_the_window())
        try:
            await window_open.wait()
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "waited too long",
                        "content": "This write queues behind the open window.",
                        "thought_id": "thought-timed-out",
                    },
                )
            close_window.set()
            await holder

            assert await backend.get_thought("thought-timed-out") is None
        finally:
            close_window.set()
            await holder
            await connection.close()

        assert result.is_error is True
        text = _error_text(result.content)
        assert "long-running write" in text.lower()
        assert "read the affected thought back" in text.lower()
        assert "nothing" not in text.lower()
        _assert_no_leak(text)


class TestUnusableStore:
    """The store's connection was quarantined after an unrecoverable rollback failure.

    ``ConnectionQuarantinedError`` is terminal for the server's store instance:
    every later operation fails fast with it, and only a restart recovers. The
    message says so, and does not echo the quarantine's ``reason``.
    """

    async def test_direct_error_maps_to_a_restart_message(self) -> None:
        reason = "open transaction left behind by a failed rollback"
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise ConnectionQuarantinedError(reason)

        text = str(excinfo.value)
        lowered = text.lower()
        assert "unusable" in lowered
        assert "restarted" in lowered
        assert "retrying will not help" in lowered
        assert "whoever operates the server" in lowered
        # The reason is the library's own diagnostic text.
        assert reason not in text
        assert "quarantine" not in lowered
        _assert_no_leak(text)

    async def test_a_read_tool_reports_the_unusable_store_over_the_wire(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reason = "open transaction left behind by a failed rollback"

        async def _quarantined_read(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            raise ConnectionQuarantinedError(reason)

        monkeypatch.setattr(type(store), "get_thought", _quarantined_read)

        async with _client_for(store) as client:
            result = await client.call_tool("get_thought", {"thought_id": "thought-alpha"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "unusable" in text.lower()
        assert "restarted" in text.lower()
        assert reason not in text
        _assert_no_leak(text)

    async def test_verify_journal_reports_the_unusable_store_over_the_wire(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The journal check refuses a revoked connection with this type before it
        # reads anything, so the tool is one more caller that can raise it.
        reason = "open transaction left behind by a failed rollback"

        async def _quarantined_check(self: SqliteEngravaCore) -> NoReturn:
            raise ConnectionQuarantinedError(reason)

        monkeypatch.setattr(type(store), "verify_journal", _quarantined_check)

        async with _client_for(store) as client:
            result = await client.call_tool("verify_journal", {})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "unusable" in text.lower()
        assert "restarted" in text.lower()
        assert reason not in text
        _assert_no_leak(text)


class _FakeEmbeddingProvider:
    """Minimal embedding provider for real write-path auto-embed reproductions.

    Implements only the mandatory ``embed`` / ``embed_batch`` plus
    ``dimension`` / ``model_name`` -- no role-aware prefixing -- so engrava's
    own dispatch (``_embed_document``) falls back to plain ``embed``, the
    common, unprefixed case. With ``failure`` set, every call raises it
    instead of returning a vector.
    """

    def __init__(
        self,
        *,
        dimension: int = 3,
        model_name: str = "fake-embedder",
        failure: BaseException | None = None,
    ) -> None:
        self.dimension = dimension
        self.model_name = model_name
        self._failure = failure

    async def embed(self, text: str) -> list[float]:
        if self._failure is not None:
            raise self._failure
        return [0.1] * self.dimension

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._failure is not None:
            raise self._failure
        return [[0.1] * self.dimension for _ in texts]


@asynccontextmanager
async def _auto_embed_store(
    *, provider: _FakeEmbeddingProvider, require_embedding: bool = False
) -> AsyncIterator[SqliteEngravaCore]:
    """Yield a fresh store with a real, write-path auto-embed configured.

    Unlike the shared ``store`` fixture (no embedding provider, so
    auto-embed never triggers), this wires ``provider`` in with
    ``embeddings.auto_embed`` on, so ``create_thought`` / ``update_thought``
    really call it through the genuine call path these tests reproduce,
    rather than a stand-in for it.

    Args:
        provider: The embedding provider to configure.
        require_embedding: Forwarded to ``SqliteEngravaCore`` as
            ``require_embedding``.

    Yields:
        A store with no seeded thoughts, ready for ``create_thought`` /
        ``update_thought`` calls.

    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    await connection.execute("PRAGMA foreign_keys=ON")
    backend = SqliteEngravaCore(
        connection,
        embedding_provider=provider,  # type: ignore[arg-type]
        auto_embed=True,
        require_embedding=require_embedding,
    )
    await backend.ensure_schema()
    try:
        yield backend
    finally:
        await connection.close()


class TestEmbeddingModelMismatch:
    """A write-path embedding whose model does not match this store's own.

    ``EmbeddingModelMismatchError`` is raised by ``store_embedding`` (via
    ``_ensure_embedding_model_lock``), reached through ``create_thought`` /
    ``update_thought`` only when ``embeddings.auto_embed`` is on. By the time
    it can fire, the thought row itself is already committed -- both commit
    before auto-embed ever runs. ``store_thought`` therefore says the thought
    was stored; ``update_thought`` reports what a read of the thought shows,
    and never that the write failed.
    """

    async def test_direct_error_maps_to_a_config_correction_message(self) -> None:
        err = EmbeddingModelMismatchError(
            stored_model="internal-locked-model-v7",
            configured_model="internal-configured-model-v9",
            stored_dimension=384,
            configured_dimension=768,
        )
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise err

        text = str(excinfo.value)
        lowered = text.lower()
        assert "stored" in lowered
        assert "embedding" in lowered
        assert "model" in lowered
        assert "search_memory" in text
        assert "retry" in lowered
        assert "whoever operates this server" in lowered
        # The store's own model names and raw dimensions are internal
        # bookkeeping, not caller-actionable -- neither is echoed.
        assert "internal-locked-model-v7" not in text
        assert "internal-configured-model-v9" not in text
        assert "384" not in text
        assert "768" not in text
        _assert_no_leak(text)

    async def test_update_thought_reports_values_in_place_over_the_wire_and_still_wrote_the_update(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider_a = _FakeEmbeddingProvider(dimension=3, model_name="provider-a-model")
        async with _auto_embed_store(provider=provider_a) as backend:
            await backend.create_thought(
                make_thought(
                    "thought-gamma",
                    essence="Original essence",
                    content="Original content.",
                )
            )
            # provider_a's embed above locked this store's corpus identity at
            # dimension 3. Swapping to a provider with a different dimension
            # reproduces a store whose configured provider no longer matches
            # what it already holds -- the only condition this check exists
            # to catch, per its own docstring.
            monkeypatch.setattr(
                backend,
                "_embedding_provider",
                _FakeEmbeddingProvider(dimension=5, model_name="provider-b-model"),
            )

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought",
                    {"thought_id": "thought-gamma", "essence": "Updated essence"},
                )

            # State first: the update was applied despite the embedding failure --
            # update_thought commits before auto-embed ever runs.
            read_back = await backend.get_thought("thought-gamma")
            assert read_back is not None
            assert read_back.essence == "Updated essence"

            assert result.is_error is True
            text = _error_text(result.content)
            # The read-back finds the requested essence in place, so this gets the
            # generic "values in place" message. It never names the embedding: only
            # a refused vector width adds an embedding sentence to an update's
            # message, and a model mismatch has none.
            expected = _expected_post_write_matches_message("thought-gamma")
            assert text == f"Error executing tool update_thought: {expected}"
            assert "provider-a-model" not in text
            assert "provider-b-model" not in text
            _assert_no_leak(text)


class TestEmbeddingGenerationRequired:
    """A write-path embedding failure under ``embeddings.require_embedding``.

    ``EmbeddingGenerationError`` is raised by ``_on_auto_embed_failure`` only
    when ``embeddings.require_embedding`` is also on; its own message embeds
    the provider's raw exception text verbatim, so ``_tool_errors`` must
    never echo it. The thought row is already committed by the time this can
    fire -- require_embedding's fail-fast does not undo the write.
    """

    async def test_direct_error_maps_to_a_required_embedding_message(self) -> None:
        err = EmbeddingGenerationError(
            "thought-with-a-secret-id", "provider raw diagnostic sk-live-FAKESECRET0000"
        )
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise err

        text = str(excinfo.value)
        lowered = text.lower()
        assert "stored" in lowered
        assert "embedding" in lowered
        assert "require" in lowered
        assert "search_memory" in text
        assert "re-embedded" in lowered
        # The provider's raw diagnostic text, embedded verbatim in this
        # type's own message, must never reach the client.
        assert "provider raw diagnostic" not in text
        assert "sk-live-FAKESECRET0000" not in text
        assert "thought-with-a-secret-id" not in text
        _assert_no_leak(text)

    async def test_store_thought_reports_the_failure_over_the_wire_and_still_stored_it(
        self,
    ) -> None:
        secret = "sk-live-FAKESECRET1111111111"  # noqa: S105 -- fabricated, not real
        provider = _FakeEmbeddingProvider(failure=RuntimeError(f"upstream rejected key {secret}"))
        async with _auto_embed_store(provider=provider, require_embedding=True) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "Requires embedding",
                        "content": "This write's auto-embed fails under require_embedding.",
                        "thought_id": "thought-requires-embedding",
                    },
                )

            # State first: the thought was stored despite require_embedding's
            # fail-fast -- create_thought commits before auto-embed ever runs.
            read_back = await backend.get_thought("thought-requires-embedding")
            assert read_back is not None
            assert read_back.essence == "Requires embedding"

            assert result.is_error is True
            text = _error_text(result.content)
            lowered = text.lower()
            assert "stored" in lowered
            assert "embedding" in lowered
            assert secret not in text
            assert "upstream rejected key" not in text
            _assert_no_leak(text)


class _FixedDimensionProvider:
    """A minimal embedding-provider double that produces a fixed-size vector.

    Satisfies only the mandatory ``EmbeddingProviderProtocol`` (``dimension``,
    ``model_name``, ``embed``, ``embed_batch``) -- no ``query_prefix`` /
    ``document_prefix`` / role methods -- so ``_role_prefixes`` reports it
    unprefixed and every embed call goes through the plain ``embed`` path.
    """

    def __init__(self, dimension: int, *, model_name: str = "test-provider") -> None:
        self._dimension = dimension
        self._model_name = model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    async def embed(self, text: str) -> list[float]:
        del text  # unused: this double ignores query content
        return [0.1] * self._dimension

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


class _RoleAwareProvider(_FixedDimensionProvider):
    """A ``RoleAwareEmbeddingProvider`` double with a configurable query prefix.

    Implements the full role-aware capability (both prefixes and every role
    method), so ``engrava``'s ``isinstance`` capability check picks it up and
    ``search_hybrid`` embeds queries through ``embed_query`` -- the path
    ``_ensure_query_prefix_pairs`` guards.
    """

    def __init__(
        self,
        dimension: int,
        *,
        query_prefix: str,
        document_prefix: str = "passage: ",
        model_name: str = "test-role-aware-provider",
    ) -> None:
        super().__init__(dimension, model_name=model_name)
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix

    @property
    def query_prefix(self) -> str:
        return self._query_prefix

    @property
    def document_prefix(self) -> str:
        return self._document_prefix

    async def embed_query(self, text: str) -> list[float]:
        return await self.embed(text)

    async def embed_document(self, text: str) -> list[float]:
        return await self.embed(text)

    async def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_batch(texts)

    async def embed_document_batch(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_batch(texts)


class TestVectorDimensionMismatch:
    """The configured provider's vectors no longer match what the store holds.

    ``VectorDimensionMismatchError`` is reachable through search_memory
    whenever an embedding provider is configured: the tool embeds the query
    text itself with whatever provider is currently configured, so a size
    mismatch surfaces the moment the engrava.yaml is repointed at a different
    embedding model after the store already has vectors of the old size. No
    tool argument names a vector, so nothing a caller supplies can trigger or
    avoid this -- only the server's own embedding configuration can.
    """

    async def test_direct_error_maps_to_a_configuration_message(self) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise VectorDimensionMismatchError(expected=384, actual=768)

        text = str(excinfo.value)
        lowered = text.lower()
        assert "search_memory" in text
        assert "different size" in lowered
        assert "no result was returned" in lowered
        assert "nothing was changed" in lowered
        assert "retrying will not help" in lowered
        assert "whoever operates this server" in lowered
        # The raw dimension integers are the store's and the provider's own
        # numbers, not anything a caller can act on.
        assert "384" not in text
        assert "768" not in text
        _assert_no_leak(text)

    async def test_search_memory_reports_the_mismatch_over_the_wire(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A real reproduction, not a stand-in: store_embedding locks the
        # store's corpus at a 3-dimensional vector with no provider involved,
        # then the store's provider is reconfigured to one that produces
        # 5-dimensional vectors -- exactly what an engrava.yaml repointed at a
        # different embedding model after the store already has vectors
        # looks like.
        await store.store_embedding("thought-alpha", [0.1, 0.2, 0.3])
        monkeypatch.setattr(store, "_embedding_provider", _FixedDimensionProvider(5))

        async with _client_for(store) as client:
            result = await client.call_tool("search_memory", {"query_text": "coffee"})

        # State first: the failed search changed nothing -- the locked
        # embedding is exactly the one stored above, untouched. (The query
        # text is non-empty and FTS5 is available, so a real lexical pass
        # over the corpus already ran internally before the vector arm
        # raised; that pass is read-only and never reaches this assertion.)
        embedding = await store.get_embedding("thought-alpha")
        assert embedding is not None
        assert embedding.dimension == 3

        assert result.is_error is True
        text = _error_text(result.content)
        assert "search_memory" in text
        assert "different size" in text.lower()
        assert "no result was returned" in text.lower()
        assert "nothing was changed" in text.lower()
        _assert_no_leak(text)


class TestEmbeddingQueryPrefixMismatch:
    """The active query prefix no longer pairs with the stored corpus.

    ``EmbeddingQueryPrefixMismatchError`` is reachable through search_memory
    only for an asymmetric embedding model: it fires when the provider's
    active query prefix no longer matches the one the corpus's vectors were
    embedded to pair with, e.g. the engrava.yaml was repointed at a different
    prefix configuration after the store already has vectors. Neither prefix
    is a tool argument, so nothing a caller supplies can trigger or avoid
    this -- only the server's own embedding configuration can.
    """

    async def test_direct_error_maps_to_a_configuration_message(self) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise EmbeddingQueryPrefixMismatchError(
                    stored_query_prefix="query: ",
                    configured_query_prefix="search_query: ",
                )

        text = str(excinfo.value)
        lowered = text.lower()
        assert "search_memory" in text
        assert "query prefix" in lowered
        assert "nothing was searched" in lowered
        assert "retrying will not help" in lowered
        assert "whoever operates this server" in lowered
        # The raw stored/configured prefix values are the library's own.
        assert "query: " not in text
        assert "search_query: " not in text
        _assert_no_leak(text)

    async def test_search_memory_reports_the_mismatch_over_the_wire(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A real reproduction, not a stand-in: configure a role-aware
        # provider, lock the store's corpus with it (which records its query
        # prefix in _metadata), then reconfigure the store's provider to one
        # with a different query prefix but the same dimension -- exactly
        # what an engrava.yaml repointed at a different prefix configuration
        # after the store already has vectors looks like. Keeping the
        # dimension equal isolates the prefix mismatch from a dimension one.
        monkeypatch.setattr(
            store, "_embedding_provider", _RoleAwareProvider(4, query_prefix="query: ")
        )
        await store.store_embedding(
            "thought-alpha", [0.1, 0.2, 0.3, 0.4], model_name="role-aware-model"
        )
        monkeypatch.setattr(
            store,
            "_embedding_provider",
            _RoleAwareProvider(4, query_prefix="search_query: "),
        )

        async with _client_for(store) as client:
            result = await client.call_tool("search_memory", {"query_text": "coffee"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "search_memory" in text
        assert "query prefix" in text.lower()
        assert "nothing was searched" in text.lower()
        _assert_no_leak(text)


# ---------------------------------------------------------------------------
# store_thought's derive-records failures.
# ---------------------------------------------------------------------------


class _DeriveHooks(DefaultEngravaHooks):
    """Operator-supplied hooks double that also produces derived records.

    A real implementation of :class:`~engrava.DerivedRecordProducerProtocol`
    (detected structurally by ``isinstance`` -- it is a
    ``@runtime_checkable`` ``Protocol`` -- so no mock is needed), configured
    per test to reproduce exactly one of the four derived-record failure
    shapes the tests below cover.

    ``derive_records`` only produces (or raises) anything for the one
    source content each test configures as its trigger; every other create
    on the same store -- in particular a test's own setup call that
    pre-seeds an unrelated, foreign thought at a chosen id -- derives
    nothing, so that setup call is a plain, inert insert.
    """

    def __init__(
        self,
        *,
        trigger_content: str,
        records: Sequence[DerivedRecord] = (),
        raises: BaseException | None = None,
    ) -> None:
        self._trigger_content = trigger_content
        self._records = records
        self._raises = raises

    async def derive_records(
        self,
        thought: ThoughtRecord,
        ctx: DeriveContext,
    ) -> Sequence[DerivedRecord]:
        """Return the configured records, raise, or no-op for a non-trigger source."""
        if thought.content != self._trigger_content:
            return ()
        if self._raises is not None:
            raise self._raises
        return self._records


@asynccontextmanager
async def _derive_store(
    hooks: _DeriveHooks, *, max_derived_per_source: int = 32
) -> AsyncIterator[SqliteEngravaCore]:
    """Build a fresh in-memory store with derived records enabled and raising.

    ``on_error`` is always ``"raise"`` here -- the only policy under which
    any of the four derived-record cases reach a client at all; the default,
    ``"log"``, swallows every one of them internally (logged, source left
    durable, remaining children/derivation simply skipped) and never raises
    through this path.

    Args:
        hooks: The producer double to install.
        max_derived_per_source: The over-cap threshold to configure.

    Yields:
        A schema-initialised store, closed on exit.

    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    backend = SqliteEngravaCore(
        connection,
        hooks=hooks,
        derive_gates=DeriveGates(
            enabled=True,
            on_error="raise",
            max_derived_per_source=max_derived_per_source,
        ),
    )
    await backend.ensure_schema()
    try:
        yield backend
    finally:
        await connection.close()


class TestDerivedRecordOverCap:
    """A derive-records producer returns more records than the configured cap.

    ``_collect_derived`` rejects the over-cap return -- as a typed
    ``DerivedRecordError`` -- before any child is written, but strictly
    after the source thought's own insert has already committed (derivation
    dispatches only once ``_finish_create_thought`` runs, itself only
    reached after ``_insert_new_thought_row``'s own ``_maybe_commit``).
    """

    async def test_reports_a_clean_message_over_the_wire(self) -> None:
        hooks = _DeriveHooks(
            trigger_content="over-cap source content",
            records=[
                DerivedRecord(
                    content="over-cap derived child one",
                    thought_type=ThoughtType.OBSERVATION,
                    priority=Priority.P3,
                ),
                DerivedRecord(
                    content="over-cap derived child two",
                    thought_type=ThoughtType.OBSERVATION,
                    priority=Priority.P3,
                ),
            ],
        )
        async with _derive_store(hooks, max_derived_per_source=1) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "over-cap source",
                        "content": "over-cap source content",
                        "thought_id": "over-cap-source",
                    },
                )

            # State first: the source thought is durable even though its
            # derived records were rejected.
            source = await backend.get_thought("over-cap-source")
            assert source is not None
            assert source.content == "over-cap source content"

            assert result.is_error is True
            text = _error_text(result.content)
            assert "stored" in text.lower()
            assert "derived record" in text.lower()
            _assert_no_leak(text)

    async def test_direct_error_maps_to_the_same_message_shape(self) -> None:
        # Regression guard for the message contract itself, independent of
        # how the over-cap condition is reproduced.
        err = DerivedRecordError(
            "over-cap-source",
            "producer returned more than max_derived_per_source=1 records",
        )
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise err
        text = str(excinfo.value)
        lowered = text.lower()
        assert "stored" in lowered
        assert "derived record" in lowered
        assert "over-cap-source" not in text
        _assert_no_leak(text)


class TestDerivedRecordSelfCollision:
    """A derived record's identity collides with its own source thought.

    ``_persist_derived_child`` raises before any database work for this
    child -- a pure pre-check on the deterministic, content-addressed id --
    but the source thought itself is already durably committed by the time
    derivation (and this check) ever runs.
    """

    async def test_reports_a_clean_message_over_the_wire(self) -> None:
        child_content = "self-collision derived content"
        # engrava's own private derived-id function, imported to construct a
        # real, deterministic id collision -- not reimplemented, so a future
        # change to the hashing scheme cannot silently produce a false pass.
        colliding_id = _derived_thought_id(child_content)
        hooks = _DeriveHooks(
            trigger_content="self-collision source content",
            records=[
                DerivedRecord(
                    content=child_content,
                    thought_type=ThoughtType.OBSERVATION,
                    priority=Priority.P3,
                )
            ],
        )
        async with _derive_store(hooks) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "self-collision source",
                        "content": "self-collision source content",
                        "thought_id": colliding_id,
                    },
                )

            source = await backend.get_thought(colliding_id)
            assert source is not None
            assert source.content == "self-collision source content"

            assert result.is_error is True
            text = _error_text(result.content)
            assert "stored" in text.lower()
            assert "derived record" in text.lower()
            _assert_no_leak(text)


class TestDerivedRecordForeignCollision:
    """A derived record's identity collides with an unrelated stored thought.

    The pre-existing thought's stored content differs from what the
    producer derived, so the conflict-as-reuse hit is treated as a
    collision (no provenance edge attached) rather than silently asserting
    a false "derived from" relationship against someone else's row.
    """

    async def test_reports_a_clean_message_and_leaves_the_foreign_thought_untouched(
        self,
    ) -> None:
        child_content = "foreign-collision derived content"
        foreign_id = _derived_thought_id(child_content)
        hooks = _DeriveHooks(
            trigger_content="foreign-collision source content",
            records=[
                DerivedRecord(
                    content=child_content,
                    thought_type=ThoughtType.OBSERVATION,
                    priority=Priority.P3,
                )
            ],
        )
        async with _derive_store(hooks) as backend:
            # The pre-existing, unrelated thought at the derived child's own
            # deterministic id. derive_records returns nothing for it (its
            # content is not the configured trigger), so this setup insert
            # does not itself dispatch a colliding derivation.
            await backend.create_thought(
                make_thought(
                    foreign_id,
                    essence="unrelated foreign thought",
                    content="unrelated pre-existing content",
                )
            )

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "foreign-collision source",
                        "content": "foreign-collision source content",
                        "thought_id": "foreign-collision-source",
                    },
                )

            # State first: the source thought is durable, and the unrelated
            # foreign thought was reused, not overwritten with the derived
            # content or given a false provenance edge.
            source = await backend.get_thought("foreign-collision-source")
            assert source is not None
            assert source.content == "foreign-collision source content"
            foreign = await backend.get_thought(foreign_id)
            assert foreign is not None
            assert foreign.content == "unrelated pre-existing content"

            assert result.is_error is True
            text = _error_text(result.content)
            assert "stored" in text.lower()
            assert "derived record" in text.lower()
            _assert_no_leak(text)


# ---------------------------------------------------------------------------
# store_thought: the phase-agnostic residual write guard.
# ---------------------------------------------------------------------------


class _UnclassifiedError(Exception):
    """Stand-in for an exception type this server does not classify.

    Deliberately not an :class:`~engrava.EngravaError` subclass, not a
    ``ValueError``, and not anything else a :func:`_tool_errors` branch
    names -- the point is that its type is unknown to this server, exactly
    like an operator-supplied extension's own exception would be.
    """


class _ThrowingStrError(ValueError):
    """A ``ValueError`` whose own ``__str__`` raises.

    Reproduces a classification failure rather than a recognised or excused
    exception: the generic ``ValueError`` branch in ``_tool_errors`` calls
    ``str(exc)`` to check the message prefix, and this makes that call
    itself raise.
    """

    def __str__(self) -> str:
        msg = "this extension's __str__ itself fails"
        raise RuntimeError(msg)


class _RaisingHooks(DefaultEngravaHooks):
    """Hooks double whose ``on_store`` raises for a chosen trigger content.

    ``on_store`` runs only after the source thought's own commit (see
    ``SqliteEngravaCore._finish_create_thought``), so every test that
    triggers this fires strictly after the write it wraps has already taken
    effect.
    """

    def __init__(self, *, trigger_content: str, raises: BaseException) -> None:
        self._trigger_content = trigger_content
        self._raises = raises

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Raise the configured exception for the trigger content; pass through otherwise."""
        if thought.content == self._trigger_content:
            raise self._raises
        return thought


@asynccontextmanager
async def _hooks_store(hooks: DefaultEngravaHooks) -> AsyncIterator[SqliteEngravaCore]:
    """Yield a fresh store configured only with the given hooks.

    No embedding provider and no derived records -- the minimal
    configuration under which ``hooks.on_store`` is the only thing that can
    raise on a write.

    Args:
        hooks: The hooks double to install.

    Yields:
        A schema-initialised store with no seeded thoughts, closed on exit.

    """
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    backend = SqliteEngravaCore(connection, hooks=hooks)
    await backend.ensure_schema()
    try:
        yield backend
    finally:
        await connection.close()


def _expected_store_residual_message(thought_id: str) -> str:
    """The exact ``store_thought`` (``deduplicate=False``) residual message.

    Not imported from :mod:`engrava_mcp.server` -- comparing against an
    imported constant would make the exact-equality check tautological. This
    is this test module's own, independent copy of the wording, and the
    ``_expected_*`` functions below follow the same rule.

    Args:
        thought_id: The identifier the store attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    return (
        f"store_thought for {thought_id!r} ended with an error this "
        "server does not recognise, so whether the thought was stored "
        "could not be confirmed. Read it back with get_thought before "
        "retrying -- a blind retry can store a second copy. The error may "
        "originate in engrava itself, or in an extension this server's "
        "engrava.yaml configures -- this server cannot tell which from "
        "here."
    )


def _expected_store_deduplicate_residual_message(thought_id: str) -> str:
    """The exact ``store_thought`` (``deduplicate=True``) residual message.

    Written out literally, like :func:`_expected_store_residual_message`.

    Args:
        thought_id: The identifier the store attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    return (
        f"store_thought for {thought_id!r} (deduplicate=True) ended with "
        "an error this server does not recognise, so whether the thought "
        "was stored could not be confirmed. With deduplicate=True the "
        f"call may have matched an existing thought with identical "
        f"content instead of storing a new one, so reading {thought_id!r} "
        "back with get_thought cannot settle what happened: finding it "
        "shows a thought with that id exists, not that this call stored "
        "it. The error may originate in engrava itself, or in an "
        "extension this server's engrava.yaml configures -- this server "
        "cannot tell which from here."
    )


def _expected_post_write_read_failed_message(thought_id: str) -> str:
    """The exact post-write "read failed" message, written out literally.

    Written out literally, like :func:`_expected_store_residual_message`.

    Args:
        thought_id: The identifier the update attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    return (
        f"Whether the change to {thought_id!r} is in place could not be "
        "confirmed, because the confirming read failed too. Read the "
        "thought back with get_thought before retrying."
    )


def _expected_post_write_matches_message(thought_id: str) -> str:
    """The exact post-write "values in place" message, written out literally.

    Covers the read-back finding every field the call asked for already in
    place. Written out literally, like :func:`_expected_store_residual_message`.

    Args:
        thought_id: The identifier the update attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    return (
        f"A read just now found the requested values in place for "
        f"{thought_id!r}, so the call need not be repeated. The call "
        "itself still reported an error."
    )


def _expected_post_write_mismatch_message(thought_id: str, detail: str | None = None) -> str:
    """The exact post-write "does not show" message, written out literally.

    Covers the read-back finding the thought present but not holding every
    field the call asked for. Written out literally, like
    :func:`_expected_store_residual_message`.

    Args:
        thought_id: The identifier the update attempted.
        detail: The one-sentence report on what engrava raised, if the
            exception type has one, exactly as it should appear between the
            base text and the final retry instruction.

    Returns:
        The exact message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    tail = f" {detail}" if detail else ""
    return (
        f"A read just now does not show the requested values for "
        f"{thought_id!r}, and whether this call applied them could not be "
        f"confirmed.{tail} Read the thought with get_thought before "
        "retrying."
    )


def _assert_residual_message(
    text: str, *, tool: str, thought_id: str, deduplicate: bool = False
) -> None:
    """Assert ``text`` is exactly the residual write-failure message for ``tool``.

    Compares by exact equality against one of the two ``_expected_*``
    functions above, each an independent literal copy of the wording (never
    imported from :mod:`engrava_mcp.server` -- that would make the comparison
    tautological, always passing regardless of what the real message says).
    A regex or forbidden-phrase check cannot be complete: it would miss
    active-voice claims ("the call stored the thought") and step names
    ("journal", "commit", "insert") that the wording does not say. Exact
    equality pins the contract directly.

    Args:
        text: The client-facing error message to inspect, including
            MCPServer's own ``"Error executing tool <name>: "`` prefix.
        tool: The tool name; only ``"store_thought"`` has a residual message.
        thought_id: The identifier the write attempted, exactly as the
            message should echo it.
        deduplicate: The ``store_thought`` call's own ``deduplicate`` value.

    """
    if deduplicate:
        expected = _expected_store_deduplicate_residual_message(thought_id)
    else:
        expected = _expected_store_residual_message(thought_id)
    assert text == f"Error executing tool {tool}: {expected}"


class TestResidualWriteFailure:
    """A write that ends with an exception this server does not classify.

    Every case here leaves the underlying write in whatever state it was
    already in by the time the injected exception fires -- durable for
    every injection except the one that fails the thought row's own
    ``INSERT`` -- and the client-facing message never states which, and
    never names a step.
    """

    async def test_on_store_hook_raising_reports_the_residual_message(self) -> None:
        hooks = _RaisingHooks(
            trigger_content="on_store fails for this content",
            raises=_UnclassifiedError("hook blew up"),
        )
        async with _hooks_store(hooks) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "on_store failure",
                        "content": "on_store fails for this content",
                        "thought_id": "thought-on-store-fail",
                    },
                )

            # State first: the thought is durable -- on_store runs after the
            # source's own commit.
            stored = await backend.get_thought("thought-on-store-fail")
            assert stored is not None
            assert stored.content == "on_store fails for this content"

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(text, tool="store_thought", thought_id="thought-on-store-fail")
            _assert_no_leak(text)

    async def test_derive_records_producer_raising_reports_the_residual_message(self) -> None:
        hooks = _DeriveHooks(
            trigger_content="producer fails for this content",
            raises=_UnclassifiedError("producer blew up"),
        )
        async with _derive_store(hooks) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "producer failure",
                        "content": "producer fails for this content",
                        "thought_id": "thought-derive-fail",
                    },
                )

            stored = await backend.get_thought("thought-derive-fail")
            assert stored is not None
            assert stored.content == "producer fails for this content"

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(text, tool="store_thought", thought_id="thought-derive-fail")
            _assert_no_leak(text)

    async def test_embedding_provider_raising_with_derivation_off_reports_the_residual_message(
        self,
    ) -> None:
        provider = _FakeEmbeddingProvider(failure=_UnclassifiedError("provider blew up"))
        async with _auto_embed_store(provider=provider) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "provider failure, derivation off",
                        "content": "content one",
                        "thought_id": "thought-write-fail-no-derive",
                    },
                )

            stored = await backend.get_thought("thought-write-fail-no-derive")
            assert stored is not None

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(
                text, tool="store_thought", thought_id="thought-write-fail-no-derive"
            )
            _assert_no_leak(text)

    async def test_embedding_provider_raising_with_derivation_on_reports_the_same_residual_message(
        self,
    ) -> None:
        # Phase-agnostic proof: configuring derivation too (with a producer
        # that never triggers for this content) does not change the message
        # -- the guard classifies by exception type, never by which phases
        # are configured.
        provider = _FakeEmbeddingProvider(failure=_UnclassifiedError("provider blew up"))
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(
            connection,
            hooks=_DeriveHooks(trigger_content="never triggers", records=()),
            embedding_provider=provider,
            auto_embed=True,
            derive_gates=DeriveGates(enabled=True, on_error="raise"),
        )
        await backend.ensure_schema()
        try:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "provider failure, derivation on",
                        "content": "content two",
                        "thought_id": "thought-write-fail-derive-on",
                    },
                )

            stored = await backend.get_thought("thought-write-fail-derive-on")
            assert stored is not None

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(
                text, tool="store_thought", thought_id="thought-write-fail-derive-on"
            )
            _assert_no_leak(text)
        finally:
            await connection.close()

    async def test_operational_error_on_the_insert_reports_the_residual_message_and_nothing_stored(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_execute = store._db.execute
        insert_failure = sqlite3.OperationalError("disk I/O error")

        async def _failing_execute(sql: str, parameters: object = None) -> object:
            if sql.startswith("INSERT INTO thought "):
                raise insert_failure
            return await real_execute(sql, parameters)

        monkeypatch.setattr(store._db, "execute", _failing_execute)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "pre-commit failure",
                    "content": "never reaches durability",
                    "thought_id": "thought-operational-error",
                },
            )

        # State first: unlike every other case in this class, the insert
        # itself failed, so the thought was never stored.
        stored = await store.get_thought("thought-operational-error")
        assert stored is None

        assert result.is_error is True
        text = _error_text(result.content)
        _assert_residual_message(text, tool="store_thought", thought_id="thought-operational-error")
        _assert_no_leak(text)

    async def test_embedding_provider_raising_on_update_thought_reports_the_stored_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # update_thought commits, then re-embeds when essence
        # or content changed -- a later step, not the write itself. The
        # post-write read-back answers an unclassified failure there by
        # finding the change already applied and saying so, rather than
        # the generic residual message.
        async with _auto_embed_store(provider=_FakeEmbeddingProvider()) as backend:
            await backend.create_thought(
                make_thought(
                    "thought-update-target",
                    essence="Original essence",
                    content="Original content.",
                )
            )
            failing_provider = _FakeEmbeddingProvider(
                failure=_UnclassifiedError("provider blew up")
            )
            monkeypatch.setattr(backend, "_embedding_provider", failing_provider)

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought",
                    {"thought_id": "thought-update-target", "content": "Updated content."},
                )

            # State first: the update was applied -- update_thought commits
            # before auto-embed ever runs.
            updated = await backend.get_thought("thought-update-target")
            assert updated is not None
            assert updated.content == "Updated content."

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_post_write_matches_message("thought-update-target")
            assert text == f"Error executing tool update_thought: {expected}"
            assert "does not recognise" not in text.lower()
            assert "could not be confirmed" not in text.lower()
            _assert_no_leak(text)

    async def test_embedding_provider_raising_plain_value_error_reports_the_residual_message(
        self,
    ) -> None:
        # A bare ValueError from an extension matches no curated ValueError
        # prefix, so _tool_errors' ValueError branch re-raises it. The guard
        # then wraps it as a residual failure instead of letting it escape raw.
        provider = _FakeEmbeddingProvider(failure=ValueError("provider says something unrelated"))
        async with _auto_embed_store(provider=provider) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "provider raises a plain ValueError",
                        "content": "content three",
                        "thought_id": "thought-write-value-error",
                    },
                )

            stored = await backend.get_thought("thought-write-value-error")
            assert stored is not None

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(
                text, tool="store_thought", thought_id="thought-write-value-error"
            )
            assert "provider says something unrelated" not in text
            _assert_no_leak(text)

    async def test_store_thought_with_deduplicate_true_reports_the_conditional_advice(self) -> None:
        hooks = _RaisingHooks(
            trigger_content="dedup content",
            raises=_UnclassifiedError("hook blew up"),
        )
        async with _hooks_store(hooks) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "dedup source",
                        "content": "dedup content",
                        "thought_id": "thought-dedup-attempt",
                        "deduplicate": True,
                    },
                )

            # State first: a content-hash miss inserts the attempted id
            # before on_store ever runs, so it is durable despite the
            # failure that follows.
            stored = await backend.get_thought("thought-dedup-attempt")
            assert stored is not None
            assert stored.content == "dedup content"

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(
                text,
                tool="store_thought",
                thought_id="thought-dedup-attempt",
                deduplicate=True,
            )
            _assert_no_leak(text)

    async def test_deduplicate_true_on_a_content_hash_hit_reports_the_conditional_advice(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The other dedup test above covers a content-hash miss (the
        # attempted id really is inserted, then on_store fails). This one
        # covers the opposite lane the corrected advice exists for: a hash
        # *hit*, where the attempted id is never inserted at all -- the
        # confirmation-count bump on the existing thought is what fails.
        existing = await store_thought_impl(
            store, essence="dedup hit source", content="dedup hit content"
        )
        existing_id = existing["thought"]["thought_id"]

        confirmation_failure = _UnclassifiedError("confirmation step blew up")

        async def _broken_increment(self: SqliteEngravaCore, existing: object) -> NoReturn:
            raise confirmation_failure

        monkeypatch.setattr(type(store), "_increment_confirmation", _broken_increment)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "dedup hit source",
                    "content": "dedup hit content",
                    "thought_id": "thought-dedup-hit-attempt",
                    "deduplicate": True,
                },
            )

        # State first: a content-hash hit never inserts the attempted id --
        # only the pre-existing thought (still there, untouched by the
        # failed confirmation bump) is ever touched.
        attempted = await store.get_thought("thought-dedup-hit-attempt")
        assert attempted is None
        existing_after = await store.get_thought(existing_id)
        assert existing_after is not None
        assert existing_after.content == "dedup hit content"

        assert result.is_error is True
        text = _error_text(result.content)
        _assert_residual_message(
            text,
            tool="store_thought",
            thought_id="thought-dedup-hit-attempt",
            deduplicate=True,
        )
        _assert_no_leak(text)

    async def test_throwing_str_extension_exception_reports_the_residual_message(self) -> None:
        hooks = _RaisingHooks(
            trigger_content="throwing str content",
            raises=_ThrowingStrError("never read"),
        )
        async with _hooks_store(hooks) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "throwing str",
                        "content": "throwing str content",
                        "thought_id": "thought-throwing-str",
                    },
                )

            stored = await backend.get_thought("thought-throwing-str")
            assert stored is not None

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(text, tool="store_thought", thought_id="thought-throwing-str")
            _assert_no_leak(text)

    async def test_extension_raising_tool_error_reports_the_residual_message_not_its_own_text(
        self,
    ) -> None:
        extension_text = "extension's own curated-looking message, must not reach the client"
        hooks = _RaisingHooks(
            trigger_content="extension tool error content",
            raises=ToolError(extension_text),
        )
        async with _hooks_store(hooks) as backend:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "extension raises ToolError",
                        "content": "extension tool error content",
                        "thought_id": "thought-extension-tool-error",
                    },
                )

            stored = await backend.get_thought("thought-extension-tool-error")
            assert stored is not None

            assert result.is_error is True
            text = _error_text(result.content)
            _assert_residual_message(
                text, tool="store_thought", thought_id="thought-extension-tool-error"
            )
            assert extension_text not in text
            _assert_no_leak(text)


class TestUpdateThoughtPostWriteFailure:
    """An ``update_thought`` ``Exception`` is answered from one post-write read-back.

    Two cases make no read: a ``CorruptRecordError`` from the update gets the
    damaged-record message (whether it was raised before the write or after
    the commit), and cancellation, which is not an ``Exception``, propagates.

    engrava's ``update_thought`` commits, then re-embeds when essence or
    content changed, re-binds a consolidated reflection, and runs the TTL
    cleanup of other records -- each of which can itself write and fail,
    with the change already durable by the time it does. Post-commit
    auto-embedding passes a provider's own exception through unchanged,
    whatever its type, so even ``ThoughtNotFoundError``,
    ``InvalidTransitionError`` and ``StaleDataError`` are reachable this
    way -- apart from ``CorruptRecordError``, no ``Exception`` type is
    answered by its type alone. (With ``require_embedding`` on, engrava
    converts an ordinary failure of the guarded embedding call to
    ``EmbeddingGenerationError``; a ``CorruptRecordError`` propagates
    unchanged and a failure reading the provider's ``model_name`` is not
    converted.) No
    outcome states what the call did, which step failed, that nothing changed, or
    that retrying is safe: a read-back is a snapshot, and a value found in
    place may have been there before the call, not because of it.
    """

    async def test_cleanup_step_failure_reports_values_in_place_and_essence_is_changed(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A step the store runs after a write (here, the TTL cleanup
        # pass) fails with the change already committed: the message must
        # not say the update's own outcome is unconfirmed when a read
        # already shows the requested essence in place.
        async def _failing_cleanup(*, exclude_id: str | None = None) -> None:
            msg = "cleanup of another record failed"
            raise ValueError(msg)

        monkeypatch.setattr(store, "_maybe_auto_cleanup", _failing_cleanup)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "essence": "changed essence"},
            )

        # State first: the write landed before the cleanup step ran.
        updated = await store.get_thought("thought-alpha")
        assert updated is not None
        assert updated.essence == "changed essence"

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_matches_message("thought-alpha")
        assert text == f"Error executing tool update_thought: {expected}"
        assert "does not recognise" not in text.lower()
        # No claim that a later step failed -- the values may have been
        # there before this call, not because of it.
        assert "later step" not in text.lower()
        assert "failed afterwards" not in text.lower()
        _assert_no_leak(text)

    @pytest.mark.parametrize(
        "failure",
        [
            ThoughtNotFoundError("provider-record"),
            StaleDataError(
                entity_type="ThoughtRecord", entity_id="provider-record", expected_version=1
            ),
            InvalidTransitionError(
                entity_type="LifecycleStatus", current_state="ACTIVE", target_state="CREATED"
            ),
        ],
        ids=["thought-not-found", "stale-data", "invalid-transition"],
    )
    async def test_provider_exception_after_the_commit_reports_values_in_place(
        self, failure: Exception
    ) -> None:
        # A configured embedding provider's own exception passes through engrava's
        # post-commit re-embed unchanged (with require_embedding off; when it is
        # on, only an ordinary failure of the embedding call is converted),
        # whatever its type. The update is durable, so the message comes from the
        # read, never from the type's own mapping.
        provider = _FakeEmbeddingProvider()
        async with _auto_embed_store(provider=provider) as backend:
            await backend.create_thought(
                make_thought("provider-record", essence="Original essence", content="Original.")
            )
            provider._failure = failure

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought",
                    {"thought_id": "provider-record", "essence": "Changed essence"},
                )

            updated = await backend.get_thought("provider-record")
            assert updated is not None
            assert updated.essence == "Changed essence"

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_matches_message("provider-record")
        assert text == f"Error executing tool update_thought: {expected}"
        assert "No thought exists" not in text
        assert "Another write changed" not in text
        _assert_no_leak(text)

    @pytest.mark.parametrize("applied", [True, False], ids=["applied", "not-applied"])
    async def test_read_back_compares_the_stored_row_not_a_hooks_view(
        self, monkeypatch: pytest.MonkeyPatch, applied: bool
    ) -> None:
        # get_thought returns what a configured on_retrieve hook produced, which can
        # differ from what is stored. The comparison reads the stored columns.
        class _ShowsOtherEssence(DefaultEngravaHooks):
            def __init__(self) -> None:
                self.shown: str | None = None

            async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
                if self.shown is None:
                    return thought
                return thought.model_copy(update={"essence": self.shown})

        hooks = _ShowsOtherEssence()
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, hooks=hooks)
        await backend.ensure_schema()
        try:
            await backend.create_thought(
                make_thought("thought-hooked", essence="Stored essence", content="c")
            )
            if applied:
                # The change is stored; the hook shows something else.
                async def _failing_cleanup(*, exclude_id: str | None = None) -> None:
                    msg = "cleanup of another record failed"
                    raise ValueError(msg)

                monkeypatch.setattr(backend, "_maybe_auto_cleanup", _failing_cleanup)
                hooks.shown = "What the hook shows"
            else:
                # Nothing is stored; the hook shows exactly what was requested.
                async def _contended(
                    self: SqliteEngravaCore, thought_id: str, **changes: object
                ) -> NoReturn:
                    raise WriteContentionError(operation="update_thought", attempts=1)

                monkeypatch.setattr(type(backend), "update_thought", _contended)
                hooks.shown = "Requested essence"

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought",
                    {
                        "thought_id": "thought-hooked",
                        "essence": "Requested essence" if not applied else "Stored essence",
                    },
                )
        finally:
            await connection.close()

        assert result.is_error is True
        text = _error_text(result.content)
        if applied:
            expected = _expected_post_write_matches_message("thought-hooked")
        else:
            expected = _expected_post_write_mismatch_message(
                "thought-hooked", detail="The store was busy."
            )
        assert text == f"Error executing tool update_thought: {expected}"

    @pytest.mark.parametrize(
        "scenario", ["matches", "mismatch", "not-found", "read-failed", "damaged-read"]
    )
    async def test_every_failure_outcome_performs_exactly_one_confirming_read(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, scenario: str
    ) -> None:
        current = await store.get_thought("thought-alpha")
        assert current is not None
        thought_id = "missing-thought" if scenario == "not-found" else "thought-alpha"
        requested = "never applied" if scenario == "mismatch" else current.essence
        failure: Exception = (
            ThoughtNotFoundError(thought_id)
            if scenario == "not-found"
            else WriteContentionError(operation="update_thought", attempts=1)
        )

        async def _failing_update(
            self: SqliteEngravaCore, thought_id: str, **changes: object
        ) -> NoReturn:
            raise failure

        monkeypatch.setattr(type(store), "update_thought", _failing_update)

        finds: list[object] = []
        suppressed_during_find: list[bool] = []
        gets: list[str] = []
        real_find = type(store).execute_mindql
        real_get = type(store).get_thought
        real_suppress = type(store).suppress_access_tracking
        inside_suppression = [False]

        @asynccontextmanager
        async def _spy_suppress(self: SqliteEngravaCore) -> AsyncIterator[None]:
            inside_suppression[0] = True
            try:
                async with real_suppress(self):
                    yield
            finally:
                inside_suppression[0] = False

        async def _counting_find(
            self: SqliteEngravaCore, query: object, **kwargs: object
        ) -> object:
            finds.append(query)
            suppressed_during_find.append(inside_suppression[0])
            if scenario == "read-failed":
                msg = "the confirming read failed"
                raise RuntimeError(msg)
            if scenario == "damaged-read":
                damaged = CorruptRecordError("thought", "x", ("metadata_json",), ("ValueError",))
                raise damaged
            return await real_find(self, query, **kwargs)  # type: ignore[arg-type]

        async def _counting_get(self: SqliteEngravaCore, thought_id: str) -> object:
            gets.append(thought_id)
            return await real_get(self, thought_id)

        monkeypatch.setattr(type(store), "suppress_access_tracking", _spy_suppress)
        monkeypatch.setattr(type(store), "execute_mindql", _counting_find)
        monkeypatch.setattr(type(store), "get_thought", _counting_get)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": thought_id, "essence": requested}
            )

        assert result.is_error is True
        assert len(finds) == 1
        assert suppressed_during_find == [True]
        assert gets == []
        if scenario == "damaged-read":
            assert "A stored thought could not be read" in _error_text(result.content)

    async def test_a_damaged_record_error_performs_no_read(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _damaged_update(
            self: SqliteEngravaCore, thought_id: str, **changes: object
        ) -> NoReturn:
            damaged = CorruptRecordError("thought", thought_id, ("metadata_json",), ("ValueError",))
            raise damaged

        reads: list[object] = []

        async def _counting_find(
            self: SqliteEngravaCore, query: object, **kwargs: object
        ) -> NoReturn:
            reads.append(query)
            raise AssertionError

        monkeypatch.setattr(type(store), "update_thought", _damaged_update)
        monkeypatch.setattr(type(store), "execute_mindql", _counting_find)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": "thought-alpha", "essence": "x"}
            )

        assert result.is_error is True
        assert reads == []
        assert "A stored thought could not be read" in _error_text(result.content)

    @pytest.mark.parametrize("thought_id", ["it's-a-thought", "back\\slash", "o''quote"])
    async def test_read_back_finds_an_id_with_quotes_in_it(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, thought_id: str
    ) -> None:
        await store.create_thought(make_thought(thought_id, essence="Quoted id", content="c"))

        async def _failing_cleanup(*, exclude_id: str | None = None) -> None:
            msg = "cleanup of another record failed"
            raise ValueError(msg)

        monkeypatch.setattr(store, "_maybe_auto_cleanup", _failing_cleanup)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": thought_id, "essence": "Changed"}
            )

        text = _error_text(result.content)
        assert text == (
            "Error executing tool update_thought: "
            f"{_expected_post_write_matches_message(thought_id)}"
        )

    async def test_pre_write_contention_reports_mismatch_and_busy_detail(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Contention while taking update_thought's *own* write lock -- the
        # guarded UPDATE never runs, so the post-write read-back finds the
        # essence unchanged (a mismatch) and reports the busy detail.
        async def _contended_update(
            self: SqliteEngravaCore, thought_id: str, **changes: object
        ) -> NoReturn:
            raise WriteContentionError(operation="update_thought", attempts=1)

        monkeypatch.setattr(type(store), "update_thought", _contended_update)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "essence": "never applied"},
            )

        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.essence != "never applied"

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_mismatch_message(
            "thought-alpha", detail="The store was busy."
        )
        assert text == f"Error executing tool update_thought: {expected}"
        # No unconditional "nothing was changed, retrying is safe" claim --
        # this read-back cannot make that promise.
        assert "nothing was changed" not in text.lower()
        assert "retrying the call is safe" not in text.lower()
        _assert_no_leak(text)

    async def test_pre_write_lock_timeout_with_value_already_stored_reports_values_in_place(
        self,
    ) -> None:
        # The requested essence already matches what is stored -- a no-op
        # from the caller's own perspective. A pre-write WriteLockTimeoutError
        # (contention on *this* call's own write lock, via a held
        # suspend_auto_commit window, mirroring TestWriteTimeout's own real
        # reproduction) still reports values-in-place: the read-back cannot
        # tell whether this call wrote it or it was already there, and must
        # not claim a later step failed, since none ran.
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, write_lock_acquire_timeout_seconds=0.05)
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-already-set", essence="same essence", content="c")
        )
        window_open = asyncio.Event()
        close_window = asyncio.Event()

        async def _hold_the_window() -> None:
            async with backend.suspend_auto_commit():
                window_open.set()
                await close_window.wait()

        holder = asyncio.create_task(_hold_the_window())
        try:
            await window_open.wait()
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought",
                    {"thought_id": "thought-already-set", "essence": "same essence"},
                )
            close_window.set()
            await holder
        finally:
            close_window.set()
            await holder
            await connection.close()

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_matches_message("thought-already-set")
        assert text == f"Error executing tool update_thought: {expected}"
        assert "later step" not in text.lower()
        assert "failed afterwards" not in text.lower()
        _assert_no_leak(text)

    async def test_illegal_transition_reports_mismatch_and_the_transition_rule(
        self, store: SqliteEngravaCore
    ) -> None:
        # The seeded thought is ACTIVE; ACTIVE -> CREATED is backwards and
        # illegal, raised before the guarded write ever runs. The read-back
        # finds lifecycle_status unchanged (a mismatch) and reports the
        # allowed-transitions detail sentence (built from
        # LifecycleStatus.allowed_transitions(), never a fixed chain --
        # ARCHIVED -> ACTIVE moves backwards and ACTIVE -> ARCHIVED skips
        # DONE, and both are allowed).
        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "lifecycle_status": "CREATED"},
            )

        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.lifecycle_status.value == "ACTIVE"

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_mismatch_message(
            "thought-alpha",
            detail=(
                "Cannot change lifecycle status from ACTIVE to CREATED: that "
                "transition is not allowed. From ACTIVE, the allowed "
                "transitions are: ARCHIVED, DONE."
            ),
        )
        assert text == f"Error executing tool update_thought: {expected}"
        assert "skip" not in text.lower()
        assert "backwards" not in text.lower()
        _assert_no_leak(text)

    async def test_illegal_transition_from_archived_reports_its_own_allowed_targets(
        self, store: SqliteEngravaCore
    ) -> None:
        # A second current state, to show the detail sentence is genuinely
        # derived per-state rather than a fixed chain: ARCHIVED's only
        # allowed target is ACTIVE (LifecycleStatus.allowed_transitions()),
        # so ARCHIVED -> DONE is illegal and the message must name ACTIVE,
        # not restate anything about moving backwards or skipping ahead.
        await store.update_thought("thought-alpha", lifecycle_status="DONE")
        await store.update_thought("thought-alpha", lifecycle_status="ARCHIVED")

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "lifecycle_status": "DONE"},
            )

        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.lifecycle_status.value == "ARCHIVED"

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_mismatch_message(
            "thought-alpha",
            detail=(
                "Cannot change lifecycle status from ARCHIVED to DONE: that "
                "transition is not allowed. From ARCHIVED, the allowed "
                "transitions are: ACTIVE."
            ),
        )
        assert text == f"Error executing tool update_thought: {expected}"
        assert "does not show the requested values" in text.lower()
        assert "skip" not in text.lower()
        assert "backwards" not in text.lower()
        _assert_no_leak(text)

    async def test_oversized_essence_reports_mismatch_and_the_invalid_fields(
        self, store: SqliteEngravaCore
    ) -> None:
        # A pydantic ValidationError from current.evolve(**changes), raised
        # before the guarded write ever runs. The read-back finds the
        # stored essence unchanged (a mismatch) and reports the invalid
        # field as its detail sentence.
        # The tool's input schema refuses an essence over 200 characters before
        # the tool runs, so this drives the implementation directly: the
        # read-back translation of the domain error is what is under test.
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await update_thought_impl(store, "thought-alpha", essence="x" * 201)

        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.essence != "x" * 201

        text = str(excinfo.value)
        expected = _expected_post_write_mismatch_message(
            "thought-alpha", detail="The store reported invalid fields (check: essence)."
        )
        assert text == expected
        assert "does not recognise" not in text.lower()
        _assert_no_leak(text)

    async def test_post_commit_validation_error_about_another_record_does_not_blame_this_call(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # This call's own essence is valid and commits fine. A step the
        # store runs after the write then does two things: a second,
        # unrelated write changes this same thought's essence again (so the
        # read-back finds a mismatch on the field this call asked for), and
        # a pydantic ValidationError fires about a *different* thought's own
        # essence field. The field name happens to be the same ("essence")
        # as the one this call supplied, but this call's own value was
        # never the problem -- the detail sentence must report what the
        # store said, not claim this call's own supplied essence was
        # invalid.
        async def _concurrent_write_then_unrelated_validation_error(
            *, exclude_id: str | None = None
        ) -> None:
            await store._db.execute(
                "UPDATE thought SET essence = ? WHERE thought_id = ?",
                ("concurrently changed essence", "thought-alpha"),
            )
            ThoughtRecord(
                thought_id="unrelated-thought",
                thought_type=ThoughtType.NOTE,
                essence="",
                content="unrelated content",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.CREATED,
                created_cycle=0,
                updated_cycle=0,
                source="agent",
            )

        monkeypatch.setattr(
            store, "_maybe_auto_cleanup", _concurrent_write_then_unrelated_validation_error
        )

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought",
                {"thought_id": "thought-alpha", "essence": "this call's own valid essence"},
            )

        # State: this call's own commit landed, but the concurrent write
        # overwrote it before the read-back ran -- a real mismatch, not one
        # caused by this call's own essence being invalid.
        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.essence == "concurrently changed essence"

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_mismatch_message(
            "thought-alpha", detail="The store reported invalid fields (check: essence)."
        )
        assert text == f"Error executing tool update_thought: {expected}"
        # Never a caller-blaming claim: this call's own supplied essence is
        # not named or quoted anywhere in the message.
        assert "this call's own valid essence" not in text
        assert "supplied" not in text.lower()
        _assert_no_leak(text)

    async def test_unknown_id_reports_the_not_found_message(self, store: SqliteEngravaCore) -> None:
        # The read-back's own NOT_FOUND outcome gives the same curated
        # not-found message ThoughtNotFoundError already gets directly --
        # whatever store.update_thought actually raised.
        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": "ghost-thought", "essence": "x"}
            )

        assert result.is_error is True
        text = _error_text(result.content)
        assert text == (
            "Error executing tool update_thought: No thought exists with id "
            "'ghost-thought'. Check the identifier, or use search_memory or "
            "list_memory to find it."
        )
        assert "does not recognise" not in text.lower()
        _assert_no_leak(text)

    async def test_failed_read_back_reports_the_outcome_as_unconfirmed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with _auto_embed_store(provider=_FakeEmbeddingProvider()) as backend:
            await backend.create_thought(
                make_thought(
                    "thought-update-readback-fails",
                    essence="Original essence",
                    content="Original content.",
                )
            )
            failing_provider = _FakeEmbeddingProvider(
                failure=_UnclassifiedError("provider blew up")
            )
            monkeypatch.setattr(backend, "_embedding_provider", failing_provider)

            async def _broken_find(query: object, **kwargs: object) -> NoReturn:
                msg = "the read-back itself failed"
                raise RuntimeError(msg)

            monkeypatch.setattr(backend, "execute_mindql", _broken_find)

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought",
                    {
                        "thought_id": "thought-update-readback-fails",
                        "content": "Updated content.",
                    },
                )

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_post_write_read_failed_message("thought-update-readback-fails")
            assert text == f"Error executing tool update_thought: {expected}"
            _assert_no_leak(text)


class TestReadBackSuppressesAccessTracking:
    """Every read-back this module performs runs with access tracking suppressed.

    ``_store_thought_busy_message`` and ``_delete_thought_residual_message``
    wrap their own ``get_thought``, and ``_post_write_read_back`` its MindQL
    ``FIND``, in ``store.suppress_access_tracking()``: the read is this module's own
    diagnostic machinery, never a caller retrieval, and must not feed the
    store's access-frequency signal. Two kinds of test pin this, and they
    complement each other. The tests in this class build a store with
    ``access_tracking_enabled=True``, trigger the failure path that runs the
    read-back, flush the access buffer, and read the raw row back (never
    through ``get_thought``, which would itself buffer a new access and mask
    what is being checked); a ``FIND`` does not buffer an access, so for
    ``update_thought`` this check alone cannot see suppression removed. The
    spy assertions in ``TestUpdateThoughtPostWriteFailure`` and in
    ``TestStoreThoughtDiagnosticReadCount`` (``tests/test_busy_store.py``)
    check that each diagnostic read runs inside
    ``suppress_access_tracking()``, which catches that case. The other tests
    for these paths leave access tracking off.
    """

    async def test_store_thought_busy_readback_does_not_track_access(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, access_tracking_enabled=True)
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-access-store", essence="original essence", content="c")
        )

        async def _contended_create(
            self: SqliteEngravaCore, thought: object, **kwargs: object
        ) -> NoReturn:
            raise WriteContentionError(operation="create_thought", attempts=1)

        monkeypatch.setattr(type(backend), "create_thought", _contended_create)

        try:
            async with _client_for(backend) as client:
                # The attempted id already exists, so the busy read-back's
                # own get_thought finds it -- the "present" branch, the one
                # that actually performs the suppressed read.
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "contended, access tracking on",
                        "content": "irrelevant -- the id collision is what matters",
                        "thought_id": "thought-access-store",
                    },
                )
            assert result.is_error is True

            await backend.flush_access_buffer()
            cursor = await connection.execute(
                "SELECT access_count, last_accessed_at FROM thought WHERE thought_id = ?",
                ("thought-access-store",),
            )
            row = await cursor.fetchone()
            assert row["access_count"] == 0
            assert row["last_accessed_at"] is None
        finally:
            await connection.close()

    async def test_delete_thought_residual_readback_does_not_track_access(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, access_tracking_enabled=True)
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-access-delete", essence="original essence", content="c")
        )

        async def _failing_delete(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            msg = "an error this guard has never seen"
            raise RuntimeError(msg)

        monkeypatch.setattr(type(backend), "delete_thought", _failing_delete)

        try:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "delete_thought", {"thought_id": "thought-access-delete"}
                )
            assert result.is_error is True

            await backend.flush_access_buffer()
            cursor = await connection.execute(
                "SELECT access_count, last_accessed_at FROM thought WHERE thought_id = ?",
                ("thought-access-delete",),
            )
            row = await cursor.fetchone()
            assert row["access_count"] == 0
            assert row["last_accessed_at"] is None
        finally:
            await connection.close()

    async def test_update_thought_post_write_readback_does_not_track_access(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, access_tracking_enabled=True)
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-access-update", essence="original essence", content="c")
        )

        async def _failing_cleanup(*, exclude_id: str | None = None) -> None:
            msg = "cleanup of another record failed"
            raise ValueError(msg)

        monkeypatch.setattr(backend, "_maybe_auto_cleanup", _failing_cleanup)

        try:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought",
                    {"thought_id": "thought-access-update", "essence": "changed essence"},
                )
            assert result.is_error is True

            await backend.flush_access_buffer()
            cursor = await connection.execute(
                "SELECT access_count, last_accessed_at FROM thought WHERE thought_id = ?",
                ("thought-access-update",),
            )
            row = await cursor.fetchone()
            assert row["access_count"] == 0
            assert row["last_accessed_at"] is None
        finally:
            await connection.close()


class TestResidualGuardPassesThroughCuratedExceptions:
    """A curated exception from ``store.create_thought`` keeps its own message.

    :func:`_residual_write_guard` classifies a ``store.create_thought`` failure
    through :func:`_tool_errors`'s own chain, and a curated exception keeps the
    message that chain gives it. ``update_thought`` is not classified: an
    ``Exception`` from it is answered by a read-back (a ``CorruptRecordError``
    by the damaged-record message with no read), and a missing thought gets the
    same wording from that read-back's no-such-thought outcome. The
    typed-error test classes elsewhere in this module (derived records, the
    write-time embedding errors) exercise the rest of the reachable branches.

    A busy ``sqlite3.OperationalError`` and a typed ``WriteContentionError``
    from ``store.create_thought`` are not examples of this:
    :class:`tests.test_busy_store.TestStoreThoughtTypedContention` and
    ``TestStoreThoughtBusyGuard`` cover those, which
    :func:`_residual_write_guard` answers before classification (see that
    function's own docstring).
    """

    async def test_duplicate_id_through_store_thought_keeps_its_own_message(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Untyped (a bare ValueError, see TestDuplicateThoughtId), but still a
        # curated classification _tool_errors's own chain recognises --
        # demonstrates create_thought's classify-once pass-through for a case the
        # contention special-casing does not touch.
        async def _colliding_create(
            self: SqliteEngravaCore, thought: ThoughtRecord, **kwargs: object
        ) -> NoReturn:
            msg = f"Thought already exists: {thought.thought_id}"
            raise ValueError(msg)

        monkeypatch.setattr(type(store), "create_thought", _colliding_create)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "colliding",
                    "content": "the store reports a duplicate id",
                    "thought_id": "thought-residual-duplicate",
                },
            )

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "thought-residual-duplicate" in text
        assert "already exists" in lowered
        assert "does not recognise" not in lowered
        _assert_no_leak(text)

    async def test_thought_not_found_through_update_thought_keeps_its_own_message(
        self, store: SqliteEngravaCore
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": "does-not-exist", "essence": "x"}
            )

        assert result.is_error is True
        text = _error_text(result.content)
        assert "No thought exists with id" in text
        assert "does not recognise" not in text.lower()
        _assert_no_leak(text)


def _tool_error_raises_not_chained_from_handler(func: object) -> list[str]:
    """``raise ToolError(...)`` statements inside ``func`` not chained ``from`` their own handler.

    Args:
        func: The function to inspect (its own except handlers).

    Returns:
        A description per violation; empty when every ``ToolError`` raised
        from inside an except handler is chained ``from`` that handler's own
        bound name -- the mark :func:`_residual_write_guard` relies on to
        recognise a curated classification result.

    """
    source = textwrap.dedent(inspect.getsource(func))  # type: ignore[arg-type]
    tree = ast.parse(source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        handler_name = node.name
        for sub in ast.walk(node):
            if sub is node:
                continue
            if (
                isinstance(sub, ast.Raise)
                and isinstance(sub.exc, ast.Call)
                and isinstance(sub.exc.func, ast.Name)
                and sub.exc.func.id == "ToolError"
            ):
                chained = (
                    handler_name is not None
                    and isinstance(sub.cause, ast.Name)
                    and sub.cause.id == handler_name
                )
                if not chained:
                    violations.append(
                        f"line {sub.lineno}: raise ToolError(...) not chained "
                        f"from except handler {handler_name!r}"
                    )
    return violations


class TestToolErrorsChainsEveryMappingBranch:
    """Every ``_tool_errors`` mapping branch chains ``ToolError(...) from`` its own exception.

    :func:`_residual_write_guard` recognises a curated classification result
    by ``out.__cause__ is exc`` -- this pins the precondition that mark
    depends on, so a future branch that raises ``ToolError`` without
    chaining it from its own handler's exception is caught here before it
    silently breaks that mark.
    """

    def test_every_mapping_branch_chains_from_its_own_handler(self) -> None:
        violations = _tool_error_raises_not_chained_from_handler(server_module._tool_errors)
        assert violations == [], violations

    def test_detects_a_deliberately_unchained_raise(self) -> None:
        # Never called -- only its source is read -- so the try body does not
        # need to actually raise ValueError for this to be a valid fixture.
        def _broken() -> None:
            msg = "oops"
            try:
                pass
            except ValueError:
                raise ToolError(msg)  # noqa: B904 -- deliberately unchained, for the test

        violations = _tool_error_raises_not_chained_from_handler(_broken)
        assert violations != []

    def test_passes_when_the_raise_is_chained(self) -> None:
        def _fixed() -> None:
            msg = "oops"
            try:
                pass
            except ValueError as exc:
                raise ToolError(msg) from exc

        violations = _tool_error_raises_not_chained_from_handler(_fixed)
        assert violations == []


# ---------------------------------------------------------------------------
# The exception-surface sweep.
# ---------------------------------------------------------------------------

#: Every public exception type ``engrava.domain.exceptions`` defines that
#: ``_tool_errors`` deliberately does not map, with the reason. An entry
#: disappears from here only when a ``_tool_errors`` branch maps it -- never
#: by silent deletion. Scoped to ``engrava.domain.exceptions`` specifically
#: (not the MindQL parser's own exceptions, a materially smaller and already
#: separately-tested surface) because that module is where engrava defines
#: its domain exceptions, so it is where a newly added one appears.
_OUT_OF_SCOPE: dict[str, str] = {
    "EngravaError": ("abstract base; engrava raises a concrete subclass, never this type itself"),
    "ReadOnlyViolationError": (
        "read-only mode is enforced by not registering write tools and by "
        "serving reads from engrava's ReadOnlyEngrava over a mode=ro connection; "
        "no tool calls a write method on it, so this type cannot be raised "
        "through this server"
    ),
    "EmbeddingProviderContractError": (
        "raised when the store needs an embedding provider's dimension (for a "
        "search) and the provider has no public one; the only providers this "
        "server can be given, through an engrava.yaml, are the four built-in "
        "ones, and all four have it"
    ),
    "JournalIntegrityError": (
        "raised only by from_config's on-open journal verification, before the "
        "lifespan starts serving any tool call; verify_journal reports a broken "
        "chain in its result and does not raise this type"
    ),
    "ExtensionMigrationError": "requires an installed extension; this server registers none",
    "CoreMigrationError": (
        "raised when a schema-migration step leaves its target structure missing; "
        "migrations run when the store opens, before any tool call, and the one "
        "step re-run later (at the first embedding a store writes) creates a "
        "small bookkeeping table and checks it exists, so it can only raise this "
        "if that create silently did nothing"
    ),
    "SchemaVersionError": (
        "raised only when the store is opened, which the server does once at "
        "startup: a database this build refuses to open (an old layout that "
        "already holds data, an old layout whose empty tables have an outdated "
        "shape, or a file written by a newer engrava) stops the server from "
        "starting rather than failing a tool call"
    ),
    "SourceThoughtNotFoundError": (
        "requires the derived-records backfill entry point; no tool calls it"
    ),
    "CycleProviderError": "requires a configured cycle provider; this server configures none",
    "RecencyModeConflictError": (
        "requires an explicit current_cycle together with recency_now; "
        "current_cycle is never wire-exposed, so no call can construct the conflict"
    ),
    "DedupLockReentryError": (
        "requires a store subclass that overrides a method the deduplicating "
        "create runs and re-enters that create from it; the server builds the "
        "library's own store class directly, so no override can be installed, and "
        "the window itself runs none of the configured hooks (on_store runs after "
        "both of its locks are released)"
    ),
    "EmbeddingDimensionUnknownError": (
        "raised by a provider's dimension before it has embedded anything. Writes "
        "treat it as no dimension declared, and search embeds the query first, "
        "which gives each of the four built-in providers (the only ones a "
        "configuration can build) a dimension before the vector search reads "
        "it; only a provider that never learns one, which this server cannot be "
        "given, can reach it"
    ),
    "EngineOwnedFieldError": (
        "raised when an update names a field the engine owns; update_thought "
        "forwards only essence, content, priority, lifecycle_status and "
        "confidence, none of which is engine-owned, and invalidate_thought and "
        "invalidate_edge forward only valid_until, which is not engine-owned either; "
        "no other tool updates an edge, and update_action forwards only status and "
        "verification_status to an update that makes no such check"
    ),
    "InvalidRevisionTokenError": (
        "raised for an expected_revision token that cannot belong to the call; "
        "no tool accepts or forwards a revision token, invalidate_thought, "
        "invalidate_edge and update_action included"
    ),
    "ReadOnlyOpenError": (
        "startup only, reported by the startup summary: raised by engrava's "
        "read-only opener when the server opens its store, before any tool call "
        "is possible, so no tool can raise it"
    ),
    "SupersessionError": (
        "raised only by the supersession call, which no tool makes; link_thoughts "
        "refuses the SUPERSEDES edge type before it calls create_edge, which "
        "applies no supersession rule anyway"
    ),
}


def _except_clause_type_names(func: object) -> set[str]:
    """Every exception-type identifier a function's own ``except`` clauses name.

    Reads the identifier text an ``except`` clause spells, not what it
    resolves to -- resolution against the real class objects happens
    separately, in :func:`_handled_public_exception_names`, so a same-named
    but unrelated symbol cannot masquerade as "handled".

    Args:
        func: The function to inspect (its live source is read via
            :func:`inspect.getsource`, so edits to it are picked up without
            this test file changing).

    Returns:
        The set of identifiers named in ``except X`` / ``except (X, Y)`` /
        ``except X as e`` clauses anywhere in the function body.

    """
    source = textwrap.dedent(inspect.getsource(func))  # type: ignore[arg-type]
    tree = ast.parse(source)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is not None:
            candidates = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            for candidate in candidates:
                if isinstance(candidate, ast.Name):
                    names.add(candidate.id)
                elif isinstance(candidate, ast.Attribute):
                    names.add(candidate.attr)
    return names


def _engrava_public_exception_types() -> dict[str, type[EngravaError]]:
    """Every public exception type ``engrava.domain.exceptions`` defines.

    Returns:
        A mapping of class name to class object, for every class the module
        itself defines (``__module__`` matches -- an imported re-export from
        elsewhere would not count).

    """
    return {
        name: obj
        for name, obj in inspect.getmembers(engrava_exceptions, inspect.isclass)
        if obj.__module__ == engrava_exceptions.__name__
    }


def _handled_public_exception_names(public_types: dict[str, type[EngravaError]]) -> set[str]:
    """Names from ``public_types`` that ``_tool_errors`` actually maps.

    A name is "handled" only when it is both named in one of
    ``_tool_errors``'s own ``except`` clauses AND bound, in the namespace
    ``_tool_errors`` is defined in, to the exact class object ``public_types``
    gives it -- not merely text-matched -- so an unrelated same-named symbol
    cannot pass as coverage. ``_tool_errors`` lives in
    :mod:`engrava_mcp.errors`, so the lookup resolves names through that
    module's globals, not :mod:`engrava_mcp.server`'s. ``inspect.unwrap`` is
    needed because ``_tool_errors`` is wrapped by ``@asynccontextmanager``,
    whose own ``__globals__`` are ``contextlib``'s.

    Args:
        public_types: The mapping from :func:`_engrava_public_exception_types`.

    Returns:
        The subset of ``public_types`` keys ``_tool_errors`` maps.

    """
    named = _except_clause_type_names(server_module._tool_errors)
    tool_errors_globals = inspect.unwrap(server_module._tool_errors).__globals__
    return {
        name
        for name in named
        if name in public_types and tool_errors_globals.get(name) is public_types[name]
    }


def _unaccounted_exception_types(
    public_types: dict[str, object],
    handled: set[str],
    out_of_scope: dict[str, str],
) -> list[str]:
    """Public type names that are neither mapped nor excused.

    The pure check both the real sweep and its own failability demonstration
    call, so the demonstration exercises the actual logic rather than a copy
    of it.

    Args:
        public_types: Name -> class for every type under sweep.
        handled: Names a ``_tool_errors`` branch maps.
        out_of_scope: Names excused, with a reason.

    Returns:
        Sorted names present in ``public_types`` but absent from both
        ``handled`` and ``out_of_scope``.

    """
    return sorted(name for name in public_types if name not in handled and name not in out_of_scope)


class TestExceptionSurfaceSweep:
    """``_tool_errors`` must map or explicitly excuse every public engrava
    exception type.

    engrava's exception surface grows behind this server's back: a type added
    upstream that this table does not recognise crosses the wire as
    ``Error executing tool <name>: <internal message>`` unless and until
    someone happens to probe it by hand. This test makes that discovery
    automatic instead of
    incidental: every class ``engrava.domain.exceptions`` defines must either
    be named in a ``_tool_errors`` except clause, or be listed in
    ``_OUT_OF_SCOPE`` with a reason. Silence is not a valid third state.
    """

    def test_every_public_exception_is_mapped_or_excused(self) -> None:
        public_types = _engrava_public_exception_types()
        handled = _handled_public_exception_names(public_types)
        unaccounted = _unaccounted_exception_types(public_types, handled, _OUT_OF_SCOPE)
        assert not unaccounted, (
            "engrava added exception type(s) this server neither maps nor "
            f"excuses: {unaccounted}. Add a _tool_errors branch mapping it, or "
            "add a reasoned entry to _OUT_OF_SCOPE."
        )

    def test_out_of_scope_entries_are_not_stale(self) -> None:
        # An _OUT_OF_SCOPE entry must name a type engrava still defines, and
        # one _tool_errors still does not map -- otherwise it is either a
        # leftover for a type that no longer exists, or dead weight hiding a
        # mapping that already exists.
        public_types = _engrava_public_exception_types()
        handled = _handled_public_exception_names(public_types)
        stale = sorted(
            name for name in _OUT_OF_SCOPE if name not in public_types or name in handled
        )
        assert not stale, f"stale _OUT_OF_SCOPE entries, no longer accurate: {stale}"

    def test_out_of_scope_entries_carry_a_real_reason(self) -> None:
        empty = [name for name, reason in _OUT_OF_SCOPE.items() if not reason.strip()]
        assert not empty, f"_OUT_OF_SCOPE entries with no reason: {empty}"

    def test_sweep_fails_on_a_deliberately_unmapped_type(self) -> None:
        # Proves the sweep guards something, on synthetic input that exercises
        # the same pure check the real sweep above calls: a type present in
        # neither `handled` nor `out_of_scope` is flagged.
        public_types = {"ThoughtNotFoundError": object(), "StaleDataError": object()}
        handled = {"ThoughtNotFoundError"}
        out_of_scope: dict[str, str] = {}

        unaccounted = _unaccounted_exception_types(public_types, handled, out_of_scope)

        assert unaccounted == ["StaleDataError"]

    def test_sweep_passes_when_the_gap_is_closed_either_way(self) -> None:
        # Foil to the previous test: mapping OR excusing the same gap clears
        # it, confirming the check treats both routes as equally valid.
        public_types = {"ThoughtNotFoundError": object(), "StaleDataError": object()}
        handled = {"ThoughtNotFoundError", "StaleDataError"}
        assert _unaccounted_exception_types(public_types, handled, {}) == []

        handled_narrow = {"ThoughtNotFoundError"}
        excused = {"StaleDataError": "covered by a reason, not a branch"}
        assert _unaccounted_exception_types(public_types, handled_narrow, excused) == []

    def test_every_currently_mapped_type_is_reachable_through_the_import(self) -> None:
        # The identity check in _handled_public_exception_names depends on each
        # mapped type being imported by its real name into the namespace
        # _tool_errors is defined in (engrava_mcp.errors's own module
        # globals -- see inspect.unwrap(server_module._tool_errors).__globals__);
        # this pins that precondition so a future refactor (e.g. importing under
        # an alias) fails here with a clear reason rather than silently
        # reopening every type it renamed as "unmapped".
        public_types = _engrava_public_exception_types()
        handled = _handled_public_exception_names(public_types)
        assert "ThoughtNotFoundError" in handled
        assert "DuplicateEdgeError" in handled
        assert "StaleDataError" in handled
        assert "WriteContentionError" in handled
        assert "WriteLockTimeoutError" in handled
        assert "ConnectionQuarantinedError" in handled


# ---------------------------------------------------------------------------
# Damaged stored records, write-side vector width refusals, and the types
# this server excuses because no tool can reach them.
# ---------------------------------------------------------------------------

#: Text planted inside a damaged payload. A curated message must never carry it.
_DAMAGED_BYTES_MARKER = "stored-bytes-marker-7f3a"


#: One fixed UPDATE per table, so no statement is built from a name.
_DAMAGE_STATEMENTS = {
    "thought": "UPDATE thought SET metadata_json = X'FF' || CAST(? AS BLOB) WHERE thought_id = ?",
    "edge": "UPDATE edge SET metadata_json = X'FF' || CAST(? AS BLOB) WHERE edge_id = ?",
}

_THOUGHT_ALPHA_ROW = (
    "SELECT CAST(metadata_json AS BLOB), essence FROM thought WHERE thought_id = 'thought-alpha'"
)


async def _damage_payload(
    store: SqliteEngravaCore, table: Literal["thought", "edge"], row_id: str
) -> None:
    """Overwrite one row's ``metadata_json`` with bytes engrava cannot decode.

    Args:
        store: The store whose connection is written through.
        table: ``"thought"`` or ``"edge"``.
        row_id: The id of the row to damage.

    """
    await store._db.execute(_DAMAGE_STATEMENTS[table], (_DAMAGED_BYTES_MARKER, row_id))
    await store._db.commit()


def _assert_damaged_record_message(text: str, *, subject: str) -> None:
    """Assert the curated damaged-record message, naming no stored text.

    Args:
        text: The client-facing error message.
        subject: The leading words the record kind selects.

    """
    assert subject in text
    assert "could not be read" in text
    assert "Nothing was changed" not in text
    assert _DAMAGED_BYTES_MARKER not in text
    assert "thought-alpha" not in text
    assert "thought-beta" not in text
    _assert_no_leak(text)


class TestCorruptRecord:
    """A stored record engrava cannot decode reaches the client as a curated message.

    The damage never comes from engrava: it is a hand-edited or damaged database
    file. The message depends on the kind of record alone, and none of the stored
    bytes, the record's id, the damaged column or the decoding failure's type name
    reaches the wire.
    """

    @pytest.mark.parametrize(
        ("kind", "subject"),
        [
            ("thought", "A stored thought"),
            ("edge", "A stored edge"),
            ("journal_entry", "A journal entry"),
            (None, "A stored value"),
        ],
    )
    async def test_the_message_is_chosen_by_record_kind(
        self, kind: Literal["thought", "edge", "journal_entry"] | None, subject: str
    ) -> None:
        err = CorruptRecordError(
            kind,
            f"id-{_DAMAGED_BYTES_MARKER}",
            ("metadata_json",),
            ("UnicodeDecodeError",),
            repair_blocked=True,
        )
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise err

        text = str(excinfo.value)
        assert text.startswith(subject)
        assert _DAMAGED_BYTES_MARKER not in text
        assert "repair" in text
        _assert_no_leak(text)

    async def test_get_thought_on_a_damaged_thought(self, store: SqliteEngravaCore) -> None:
        await _damage_payload(store, "thought", "thought-alpha")

        async with _client_for(store) as client:
            result = await client.call_tool("get_thought", {"thought_id": "thought-alpha"})

        assert result.is_error is True
        _assert_damaged_record_message(_error_text(result.content), subject="A stored thought")

    async def test_list_memory_over_a_damaged_thought(self, store: SqliteEngravaCore) -> None:
        await _damage_payload(store, "thought", "thought-alpha")

        async with _client_for(store) as client:
            result = await client.call_tool("list_memory", {})

        assert result.is_error is True
        _assert_damaged_record_message(_error_text(result.content), subject="A stored thought")

    async def test_update_thought_on_a_damaged_thought_writes_nothing(
        self, store: SqliteEngravaCore
    ) -> None:
        await _damage_payload(store, "thought", "thought-alpha")
        cursor = await store._db.execute(_THOUGHT_ALPHA_ROW)
        before = tuple(await cursor.fetchone())  # type: ignore[arg-type]

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": "thought-alpha", "essence": "A new essence"}
            )

        cursor = await store._db.execute(_THOUGHT_ALPHA_ROW)
        assert tuple(await cursor.fetchone()) == before  # type: ignore[arg-type]
        assert result.is_error is True
        text = _error_text(result.content)
        _assert_damaged_record_message(text, subject="A stored thought")
        assert "does not recognise" not in text

    async def test_update_thought_damaged_record_after_the_commit_is_the_damaged_record_message(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # engrava re-raises a CorruptRecordError that an embedding provider meets after
        # the update committed. A post-commit step stands in for the provider here.
        # The damaged-record message makes no claim about what the call did, so it is
        # true here as it is for a refused update of a damaged thought.
        async def _cleanup_meets_a_damaged_record(*, exclude_id: str | None = None) -> None:
            damaged = CorruptRecordError(
                "thought", "thought-beta", ("metadata_json",), ("ValueError",)
            )
            raise damaged

        monkeypatch.setattr(store, "_maybe_auto_cleanup", _cleanup_meets_a_damaged_record)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": "thought-alpha", "essence": "A new essence"}
            )

        updated = await store.get_thought("thought-alpha")
        assert updated is not None
        assert updated.essence == "A new essence"
        assert result.is_error is True
        text = _error_text(result.content)
        assert text.startswith("Error executing tool update_thought: A stored thought could not")
        assert "A read just now" not in text
        assert "Nothing was changed" not in text
        assert _DAMAGED_BYTES_MARKER not in text
        _assert_no_leak(text)

    @pytest.mark.parametrize("tool", ["get_edges", "list_edges"])
    async def test_edge_reads_over_a_damaged_edge(
        self, store: SqliteEngravaCore, tool: str
    ) -> None:
        async with _client_for(store) as client:
            linked = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "ASSOCIATED",
                },
            )
            assert linked.structured_content is not None
            edge_id = linked.structured_content["edge"]["edge_id"]
            await _damage_payload(store, "edge", edge_id)

            arguments = {"thought_id": "thought-alpha"} if tool == "get_edges" else {}
            result = await client.call_tool(tool, arguments)

        assert result.is_error is True
        text = _error_text(result.content)
        _assert_damaged_record_message(text, subject="A stored edge")
        assert edge_id not in text

    async def test_query_memory_over_an_undecodable_text_value(
        self, store: SqliteEngravaCore
    ) -> None:
        # A TEXT value the SQLite driver cannot decode: a raw reader cannot tell
        # which table it came from, so the record kind is unknown.
        await store._db.execute(
            "UPDATE thought SET essence = CAST(X'FF' || CAST(? AS BLOB) AS TEXT) "
            "WHERE thought_id = 'thought-alpha'",
            (_DAMAGED_BYTES_MARKER,),
        )
        await store._db.commit()

        async with _client_for(store) as client:
            result = await client.call_tool("query_memory", {"query": "FIND thoughts"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "A stored value could not be read" in text
        assert _DAMAGED_BYTES_MARKER not in text
        _assert_no_leak(text)


class _WidthDriftProvider(_FakeEmbeddingProvider):
    """A provider whose vectors can be made to differ in length from its declared dimension."""

    def __init__(self) -> None:
        super().__init__(dimension=3, model_name="width-drift-model")
        self.vector_length = 3

    async def embed(self, text: str) -> list[float]:
        del text
        return [0.1] * self.vector_length

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


#: What a refused embedding width says, and nothing more: it names no embedding, so
#: it cannot blame the wrong one, and it predicts no later failure.
_WIDTH_SENTENCE = (
    "An embedding was refused because its size differs from the size this memory's "
    "embeddings use. The embedding configuration may need to be corrected by whoever "
    "operates this server."
)


class TestWriteSideVectorWidthRefusal:
    """A vector the store refuses to write is not reported as a search that could not run.

    ``VectorDimensionMismatchError`` carries the thought's id for a write and
    ``None`` for a query. The query case keeps its own message (see
    ``TestVectorDimensionMismatch``); for ``store_thought`` the write case says
    the thought was stored and that an embedding was refused, without saying
    whose, and ``update_thought`` adds the same refusal sentence to its
    read-back message.
    """

    async def test_direct_write_refusal_does_not_read_as_a_failed_search(self) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise VectorDimensionMismatchError(expected=5, actual=3, thought_id="t-secret-id")

        text = str(excinfo.value)
        assert "search_memory could not run" not in text
        assert text == f"The thought was stored. {_WIDTH_SENTENCE}"
        assert "t-secret-id" not in text
        assert "5" not in text
        assert "3" not in text
        _assert_no_leak(text)

    async def test_direct_query_refusal_keeps_the_search_message(self) -> None:
        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                raise VectorDimensionMismatchError(expected=5, actual=3)

        assert str(excinfo.value).startswith("search_memory could not run")

    async def test_store_thought_over_the_wire_says_the_thought_was_stored(self) -> None:
        provider = _WidthDriftProvider()
        async with _auto_embed_store(provider=provider) as backend:
            provider.vector_length = 2  # every vector is now shorter than the declared width

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "Tea steeping notes",
                        "content": "Steep gently.",
                        "thought_id": "drift-1",
                    },
                )

            # State first: the thought is committed before auto-embed runs.
            assert await backend.get_thought("drift-1") is not None
            assert result.is_error is True
            text = _error_text(result.content)
            assert "search_memory could not run" not in text
            assert "thought was stored" in text.lower()
            assert "drift-1" not in text
            _assert_no_leak(text)

    async def test_update_thought_over_the_wire_reports_the_update_and_the_refused_embedding(
        self,
    ) -> None:
        provider = _WidthDriftProvider()
        async with _auto_embed_store(provider=provider) as backend:
            async with _client_for(backend) as client:
                stored = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "Tea steeping notes",
                        "content": "Steep gently.",
                        "thought_id": "drift-2",
                    },
                )
                assert stored.is_error is False
                provider.vector_length = 2  # the re-embed is now shorter than the declared width

                result = await client.call_tool(
                    "update_thought",
                    {"thought_id": "drift-2", "content": "Steep for three minutes."},
                )

            # State first: the update is committed, and the earlier vector stays.
            updated = await backend.get_thought("drift-2")
            assert updated is not None
            assert updated.content == "Steep for three minutes."
            assert await backend.get_embedding("drift-2") is not None
            assert result.is_error is True
            text = _error_text(result.content)
            # The read finds the requested content in place, so the read-back message
            # leads; the width refusal adds one sentence that says only what is known.
            # The id in the text is the caller's own argument, not the provider's or
            # the store's.
            expected = _expected_post_write_matches_message("drift-2")
            assert text == f"Error executing tool update_thought: {expected} {_WIDTH_SENTENCE}"
            assert "search_memory could not run" not in text
            _assert_no_leak(text)

    async def test_refused_reflection_rebind_does_not_blame_the_updated_thoughts_embedding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # After the update's own embedding is written, engrava re-binds a dependent
        # reflection, and that reflection's centroid can be the vector the store
        # refuses. The error then carries the reflection's id, not the updated
        # thought's, and the updated thought's embedding is in place.
        provider = _WidthDriftProvider()
        async with _auto_embed_store(provider=provider) as backend:
            await backend.create_thought(
                make_thought("member-1", essence="Original essence", content="Original.")
            )

            async def _refused_rebind(source_id: str) -> None:
                raise VectorDimensionMismatchError(
                    expected=3, actual=2, thought_id="the-reflection-id"
                )

            monkeypatch.setattr(backend, "_rebind_after_write", _refused_rebind)

            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "update_thought", {"thought_id": "member-1", "content": "Changed content."}
                )

            updated = await backend.get_thought("member-1")
            assert updated is not None
            assert updated.content == "Changed content."
            assert await backend.get_embedding("member-1") is not None

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_post_write_matches_message("member-1")
        assert text == f"Error executing tool update_thought: {expected} {_WIDTH_SENTENCE}"
        assert "new embedding could not be written" not in text
        assert "the-reflection-id" not in text

    async def test_a_transient_width_refusal_does_not_predict_later_failures(self) -> None:
        provider = _WidthDriftProvider()
        async with (
            _auto_embed_store(provider=provider) as backend,
            _client_for(backend) as client,
        ):
            stored = await client.call_tool(
                "store_thought",
                {"essence": "Tea", "content": "Steep gently.", "thought_id": "flaky-1"},
            )
            assert stored.is_error is False
            provider.vector_length = 2  # one short vector ...
            failed = await client.call_tool(
                "update_thought", {"thought_id": "flaky-1", "content": "Steep two minutes."}
            )
            provider.vector_length = 3  # ... then the provider recovers
            retried = await client.call_tool(
                "update_thought", {"thought_id": "flaky-1", "content": "Steep three minutes."}
            )
            stored_again = await client.call_tool(
                "store_thought",
                {"essence": "Tea 2", "content": "More tea.", "thought_id": "flaky-2"},
            )

        assert failed.is_error is True
        assert retried.is_error is False
        assert stored_again.is_error is False
        text = _error_text(failed.content)
        assert "later" not in text.lower()
        assert "Retrying will not help" not in text
        assert "every" not in text.lower()


class TestMemoryStatsEmbeddingCoverage:
    """``memory_stats`` and ``engrava://stats`` carry the store's embedding coverage."""

    async def test_embedded_thoughts_are_counted_with_their_model(self) -> None:
        provider = _WidthDriftProvider()
        async with _auto_embed_store(provider=provider) as backend:
            async with _client_for(backend) as client:
                for thought_id in ("cov-1", "cov-2"):
                    stored = await client.call_tool(
                        "store_thought",
                        {"essence": "Tea notes", "content": "Steep.", "thought_id": thought_id},
                    )
                    assert stored.is_error is False
                result = await client.call_tool("memory_stats", {})

            assert result.is_error is False
            coverage = result.structured_content["metrics"]["embeddings"]  # type: ignore[index]
            assert coverage == {
                "eligible": 2,
                "embedded": 2,
                "missing": 0,
                "model_name": "width-drift-model",
                "dimension": 3,
            }

    async def test_a_thought_whose_embedding_failed_counts_as_missing(self) -> None:
        provider = _WidthDriftProvider()
        async with _auto_embed_store(provider=provider) as backend:
            async with _client_for(backend) as client:
                await client.call_tool(
                    "store_thought",
                    {"essence": "Tea notes", "content": "Steep.", "thought_id": "cov-ok"},
                )
                provider.vector_length = 2
                await client.call_tool(
                    "store_thought",
                    {"essence": "Coffee notes", "content": "Grind.", "thought_id": "cov-gap"},
                )
                result = await client.call_tool("memory_stats", {})

            coverage = result.structured_content["metrics"]["embeddings"]  # type: ignore[index]
            assert coverage["eligible"] == 2
            assert coverage["embedded"] == 1
            assert coverage["missing"] == 1

    async def test_a_store_without_embeddings_reports_none(self, store: SqliteEngravaCore) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool("memory_stats", {})

        assert result.structured_content["metrics"]["embeddings"] is None  # type: ignore[index]


class TestExcusedTypesAreUnreachable:
    """What the excuses in ``_OUT_OF_SCOPE`` rest on, pinned where a tool could change it."""

    async def test_the_tool_surface_the_excuses_were_probed_on(
        self, store: SqliteEngravaCore
    ) -> None:
        # Several excuses say "no tool calls X". A tool added later can make one
        # reachable, so a change to this set is the moment to re-run the census
        # and re-read every entry that names what no tool does.
        async with _client_for(store) as client:
            names = sorted(tool.name for tool in (await client.list_tools()).tools)

        assert names == sorted(
            [
                "delete_edge",
                "delete_thought",
                "get_actions",
                "get_edges",
                "get_thought",
                "invalidate_edge",
                "invalidate_thought",
                "link_thoughts",
                "list_edges",
                "list_memory",
                "memory_stats",
                "query_memory",
                "search_keywords",
                "search_memory",
                "store_action",
                "store_thought",
                "update_action",
                "update_thought",
                "verify_journal",
            ]
        )

    async def test_deleting_an_absent_edge_returns_false_instead_of_raising(
        self, store: SqliteEngravaCore
    ) -> None:
        async with _client_for(store) as client:
            result = await client.call_tool("delete_edge", {"edge_id": "no-such-edge"})

        assert result.is_error is False
        assert result.structured_content == {"deleted": False}

    async def test_no_tool_forwards_an_engine_owned_field_or_a_revision_token(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: dict[str, list[dict[str, object]]] = {}

        def _spy(name: str) -> None:
            original = getattr(store, name)

            async def _recorded(*args: object, **kwargs: object) -> object:
                seen.setdefault(name, []).append(dict(kwargs))
                return await original(*args, **kwargs)

            monkeypatch.setattr(store, name, _recorded)

        for name in (
            "update_thought",
            "create_thought",
            "delete_thought",
            "create_edge",
            "invalidate_thought",
            "invalidate_edge",
            "create_action",
            "update_action",
        ):
            _spy(name)

        async with _client_for(store) as client:
            await client.call_tool(
                "update_thought",
                {
                    "thought_id": "thought-alpha",
                    "essence": "Coffee grinding notes",
                    "content": "Grind just before brewing.",
                    "priority": "P1",
                    "lifecycle_status": "ACTIVE",
                    "confidence": 0.5,
                    "confirmation_count": 9,
                    "expected_revision": "r1",
                },
            )
            await client.call_tool("store_thought", {"essence": "Another note", "content": "x"})
            linked = await client.call_tool(
                "link_thoughts",
                {
                    "from_thought_id": "thought-alpha",
                    "to_thought_id": "thought-beta",
                    "edge_type": "ASSOCIATED",
                },
            )
            assert linked.structured_content is not None
            await client.call_tool(
                "invalidate_edge",
                {
                    "edge_id": linked.structured_content["edge"]["edge_id"],
                    "valid_until": "2026-06-01T00:00:00Z",
                },
            )
            await client.call_tool(
                "invalidate_thought",
                {"thought_id": "thought-alpha", "valid_until": "2026-06-01T00:00:00Z"},
            )
            await client.call_tool(
                "store_action",
                {
                    "source_thought_id": "thought-alpha",
                    "action_type": "TOOL_CALL",
                    "intent": "Grind the beans",
                    "action_id": "census-action",
                },
            )
            await client.call_tool(
                "update_action",
                {
                    "action_id": "census-action",
                    "status": "EXECUTING",
                    "verification_status": "PARTIAL",
                    "expected_revision": "r1",
                    "action_outcome_score": 1.0,
                },
            )
            await client.call_tool("delete_thought", {"thought_id": "thought-beta"})

        engine_owned = {
            "confirmation_count",
            "access_count",
            "last_accessed_at",
            "action_outcome_score",
        }
        # invalidate_thought writes through update_thought, so that spy sees a second call:
        # the update_thought tool's own call, then the one that closes the window.
        assert [set(call) for call in seen["update_thought"]] == [
            {"essence", "content", "priority", "lifecycle_status", "confidence"},
            {"valid_until"},
        ]
        assert not engine_owned & {key for call in seen["update_thought"] for key in call}
        assert set(seen) == {
            "update_thought",
            "create_thought",
            "create_edge",
            "delete_thought",
            "invalidate_thought",
            "invalidate_edge",
            "create_action",
            "update_action",
        }
        # The invalidate calls pass only the identifier and the caller's timestamp.
        assert seen["invalidate_thought"] == [{}]
        assert seen["invalidate_edge"] == [{}]
        # create_action takes the record alone; update_action takes the two fields it
        # advances, as keywords, and nothing the engine owns.
        assert seen["create_action"] == [{}]
        assert seen["update_action"] == [{"status": "EXECUTING", "verification_status": "PARTIAL"}]
        for calls in seen.values():
            for kwargs in calls:
                assert "expected_revision" not in kwargs

    async def test_search_succeeds_on_a_provider_that_learns_its_dimension_while_embedding(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The four built-in providers a configuration can build establish their
        # dimension before the vector search needs it: the three remote providers
        # from their configuration, the local one while loading model metadata.
        # Search embeds the query before the vector search reads the dimension.
        # This stand-in learns its dimension only on its first embedding, which
        # shows that embedding the query first is enough.
        class _LearnsOnFirstEmbed:
            model_name = "learns-on-first-embed"

            def __init__(self) -> None:
                self._dimension: int | None = None

            @property
            def dimension(self) -> int:
                if self._dimension is None:
                    msg = "Dimension not yet known."
                    raise engrava_exceptions.EmbeddingDimensionUnknownError(msg)
                return self._dimension

            async def embed(self, text: str) -> list[float]:
                del text
                self._dimension = 4
                return [0.1] * 4

            async def embed_batch(self, texts: list[str]) -> list[list[float]]:
                return [await self.embed(text) for text in texts]

        monkeypatch.setattr(store, "_embedding_provider", _LearnsOnFirstEmbed())

        async with _client_for(store) as client:
            result = await client.call_tool("search_memory", {"query_text": "coffee"})

        assert result.is_error is False
