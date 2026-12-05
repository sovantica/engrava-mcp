"""Tests for how a busy SQLite store is answered by the write tools this module covers.

A busy ``sqlite3.OperationalError`` -- SQLite reported database contention -- means
different things for the write tools this module covers, because of *where* it can
come from (see ``engrava_mcp.errors``'s docstrings for ``_is_busy_error``,
``_store_thought_busy_message``, ``_residual_write_guard``, ``_busy_guard`` and
``_delete_thought_guard``):

* ``link_thoughts``'s ``store.create_edge``, ``delete_thought``'s ``store.delete_thought``
  and ``delete_edge``'s ``store.delete_edge`` each take the write lock before their writes,
  and nothing is written after their commit. A failure while writing or committing is
  rolled back (or the connection quarantined), and a plain ``ROLLBACK`` cannot report a
  busy error. So a busy error there -- whether from acquiring the lock or from the commit
  itself -- means nothing was written or deleted, and the message says so. ``link_thoughts``
  and ``delete_edge`` share one guard (``_busy_guard``), parameterised by message;
  ``delete_thought`` has its own (``_delete_thought_guard``), which also curates a
  non-busy constraint or trigger veto and any other unrecognised failure.
* ``store_thought``'s ``store.create_thought`` commits before several steps that can still
  raise afterwards (auto-embed, hygiene cleanup, a hooks class, derived-record dispatch), so
  a busy error establishes nothing about the outcome. The message instead reports what one
  fresh read of the attempted id found, and never what this call did.

Most cases here stage a real failure with a **second, independent connection** to the same
on-disk database file -- a raw, synchronous ``sqlite3`` connection, deliberately not a second
``aiosqlite``/asyncio connection, so it genuinely contends as a separate connection rather
than sharing this module's own event loop or aiosqlite's per-connection worker thread. The
store under test always runs with a short ``PRAGMA busy_timeout`` so a real contention
failure surfaces in milliseconds rather than seconds.

Held-write-lock cases (WAL journal mode, the store's own default) hold the second
connection's own ``BEGIN IMMEDIATE`` so the store's write can never even acquire the lock.
``link_thoughts``'s commit-time case instead runs the store in rollback-journal mode
(``PRAGMA journal_mode=DELETE``) with the second connection holding an open *read*
transaction: the store's own ``BEGIN IMMEDIATE`` succeeds (a SHARED and a RESERVED lock are
compatible), but its ``COMMIT`` -- which must upgrade to EXCLUSIVE -- is busy for as long as
the reader's SHARED lock stands.

One case (the ``deduplicate=True`` read-back-raises combination in ``TestStoreThoughtBusyGuard``)
injects the busy ``OperationalError`` directly instead: ``deduplicate=True``'s own
probe-and-insert lock window retries a busy ``BEGIN IMMEDIATE`` internally and, on exhausting
its own retries, raises the typed ``WriteContentionError`` rather than a raw ``OperationalError``.
The guard answers a typed and a raw contention error through the same helper
(``_store_thought_busy_message``), so a real held lock reaches it as the typed error; see that
test's own comment.

Two further classes live here too, past the busy/contention cases above:

* ``TestStoreThoughtPostCommitContention`` reproduces a typed ``WriteContentionError`` from
  *after* ``create_thought``'s own commit (an ``on_store`` hook whose own guarded write hits a
  lock held by a second connection) -- a read-back at that point finds the attempted id
  present, so the message must report that finding rather than claim nothing changed.
* ``TestDeleteThoughtJournalFailure``, ``...SavepointUnwindFailure`` and ``...TriggerVeto``
  cover the three non-busy ``delete_thought`` failure classes ``_delete_thought_guard`` curates:
  a failed journal append, a failure unwinding one, and a database constraint or trigger
  vetoing the delete outright.
"""

from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, NoReturn

import aiosqlite
import pytest
from engrava import (
    ConnectionQuarantinedError,
    DefaultEngravaHooks,
    EdgeRecord,
    EdgeType,
    ExtensionManifest,
    SqliteEngravaCore,
    WriteContentionError,
    WriteLockTimeoutError,
)
from mcp.server.mcpserver.exceptions import ToolError

from engrava_mcp.errors import _tool_errors
from engrava_mcp.server import delete_edge_impl, delete_thought_impl, link_thoughts_impl
from tests.conftest import make_thought
from tests.test_errors import _assert_no_leak, _client_for, _error_text

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from engrava import ThoughtRecord


@asynccontextmanager
async def _file_store(
    db_path: Path,
    *,
    journal_mode: str = "WAL",
    busy_timeout_ms: int = 100,
    embedding_provider: object | None = None,
    auto_embed: bool = False,
) -> AsyncIterator[SqliteEngravaCore]:
    """Build a real, file-backed store with a short busy timeout, for contention tests.

    Unlike the shared ``store`` fixture (``:memory:``, so no second connection could ever
    contend with it), this opens a real on-disk database file, so a second, independent
    connection to the same path is a genuine second lock holder.

    Args:
        db_path: Path to the (not yet existing) database file.
        journal_mode: The store connection's own ``PRAGMA journal_mode`` -- ``"WAL"`` for the
            held-write-lock cases, ``"DELETE"`` (rollback journal) for a commit-time case.
        busy_timeout_ms: The store connection's own ``PRAGMA busy_timeout``. Short, so a real
            contention failure surfaces quickly and the suite stays fast.
        embedding_provider: Forwarded to :class:`~engrava.SqliteEngravaCore`, for the
            auto-embed contention case.
        auto_embed: Forwarded to :class:`~engrava.SqliteEngravaCore`.

    Yields:
        A schema-initialised store with no seeded thoughts, closed on exit.

    """
    connection = await aiosqlite.connect(str(db_path))
    connection.row_factory = aiosqlite.Row
    await connection.execute("PRAGMA foreign_keys=ON")
    await connection.execute(f"PRAGMA journal_mode={journal_mode}")
    await connection.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
    store = SqliteEngravaCore(
        connection, embedding_provider=embedding_provider, auto_embed=auto_embed
    )
    await store.ensure_schema()
    try:
        yield store
    finally:
        await connection.close()


def _grab_write_lock(db_path: Path) -> sqlite3.Connection:
    """Open a second, independent connection and take the write lock.

    A raw, synchronous ``sqlite3`` connection -- not the store's own ``aiosqlite`` one -- so
    it genuinely contends as a second connection to the same file, the same shape
    ``PRAGMA busy_timeout`` itself waits out. ``BEGIN IMMEDIATE`` takes the write lock before
    returning, so the lock is actually held by the time the caller's own guarded call runs.

    Args:
        db_path: Path to the shared, on-disk database file.

    Returns:
        The holding connection, still inside its open write transaction. Release it with
        :func:`_release`.

    """
    holder = sqlite3.connect(str(db_path))
    holder.execute("BEGIN IMMEDIATE")
    return holder


def _grab_read_lock(db_path: Path) -> sqlite3.Connection:
    """Open a second connection and hold an open read transaction.

    In rollback-journal mode a writer's own ``COMMIT`` must upgrade from a RESERVED to an
    EXCLUSIVE lock, and SQLite refuses that upgrade while another connection holds even a
    SHARED lock -- which an open read transaction keeps taken until it ends. Unlike
    :func:`_grab_write_lock`, this never blocks a writer's own ``BEGIN IMMEDIATE`` (a SHARED
    and a RESERVED lock are compatible), only its later commit.

    Args:
        db_path: Path to the shared, on-disk database file.

    Returns:
        The holding connection, still inside its open read transaction. Release it with
        :func:`_release`.

    """
    holder = sqlite3.connect(str(db_path))
    holder.execute("BEGIN")
    holder.execute("SELECT COUNT(*) FROM thought").fetchall()
    return holder


def _release(holder: sqlite3.Connection) -> None:
    """Roll back and close a connection from :func:`_grab_write_lock` / :func:`_grab_read_lock`.

    Args:
        holder: The connection to release. Nothing was ever written through it, so a rollback
            is always correct.

    """
    try:
        holder.execute("ROLLBACK")
    finally:
        holder.close()


class _LockGrabbingEmbeddingProvider:
    """An embedding provider whose ``embed`` takes the write lock on a second connection.

    Reproduces ``store_embedding``'s own ``BEGIN IMMEDIATE`` hitting contention *after*
    ``create_thought``'s own commit: ``embed`` runs first -- outside ``store_embedding``'s own
    write unit -- and, as a side effect, takes the write lock through a second, independent
    connection to the same database file, so by the time ``store_embedding`` tries its own
    ``BEGIN IMMEDIATE`` the lock is already held and it times out.
    """

    def __init__(
        self, *, db_path: Path, dimension: int = 3, model_name: str = "fake-embedder"
    ) -> None:
        self.dimension = dimension
        self.model_name = model_name
        self._db_path = db_path
        self.holder: sqlite3.Connection | None = None

    async def embed(self, text: str) -> list[float]:
        """Take the write lock on a second connection, then return a fake vector."""
        self.holder = _grab_write_lock(self._db_path)
        return [0.1] * self.dimension

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Delegate to :meth:`embed` per text."""
        return [await self.embed(text) for text in texts]

    def release(self) -> None:
        """Release the write lock this provider's ``embed`` took, if any."""
        if self.holder is not None:
            _release(self.holder)
            self.holder = None


def _expected_link_thoughts_busy_message() -> str:
    """The exact ``link_thoughts`` busy-store message, written out literally.

    Not imported from :mod:`engrava_mcp.server` -- comparing against the constant under test
    would make the exact-equality check below tautological.

    Returns:
        The exact message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    return "SQLite reported database contention. Nothing was written, and retrying is safe."


def _expected_delete_busy_message() -> str:
    """The exact ``delete_thought`` / ``delete_edge`` busy-store message, written out literally.

    Not imported from :mod:`engrava_mcp.server` -- see
    :func:`_expected_link_thoughts_busy_message` for why.

    Returns:
        The exact message text, unprefixed by MCPServer's own
        ``"Error executing tool <name>: "`` wrapper.

    """
    return "SQLite reported database contention. Nothing was deleted, and retrying is safe."


def _expected_store_thought_not_found_message(thought_id: str) -> str:
    """The exact ``store_thought`` busy message when the read-back found nothing.

    See :func:`_expected_link_thoughts_busy_message` for why this is written out literally.

    Args:
        thought_id: The identifier the store attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own error-result wrapper.

    """
    return (
        f"store_thought for {thought_id!r}: SQLite reported database "
        "contention; whether the thought was stored could not be "
        "confirmed. A read just now found no thought with this id."
    )


def _expected_store_thought_found_message(thought_id: str) -> str:
    """The exact ``store_thought`` busy message when the read-back found a thought.

    See :func:`_expected_link_thoughts_busy_message` for why this is written out literally.

    Args:
        thought_id: The identifier the store attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own error-result wrapper.

    """
    return (
        f"store_thought for {thought_id!r}: SQLite reported database "
        "contention; whether the thought was stored could not be confirmed. "
        "A read just now found a thought with this id."
    )


def _expected_store_thought_readback_failed_message(thought_id: str) -> str:
    """The exact ``store_thought`` busy message when the read-back itself raised.

    See :func:`_expected_link_thoughts_busy_message` for why this is written out literally.

    Args:
        thought_id: The identifier the store attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own error-result wrapper.

    """
    return (
        f"store_thought for {thought_id!r}: SQLite reported database "
        "contention; whether the thought was stored could not be "
        "confirmed. Read it back with get_thought before retrying -- a "
        "blind retry can store a second copy."
    )


def _expected_store_thought_readback_failed_deduplicate_message(thought_id: str) -> str:
    """The exact ``store_thought`` (``deduplicate=True``) busy message when the read-back raised.

    See :func:`_expected_link_thoughts_busy_message` for why this is written out literally.

    Args:
        thought_id: The identifier the store attempted.

    Returns:
        The exact message text, unprefixed by MCPServer's own error-result wrapper.

    """
    return (
        f"store_thought for {thought_id!r} (deduplicate=True): SQLite "
        "reported database contention; whether the thought was stored "
        "could not be confirmed. With deduplicate=True the call may have "
        "matched an existing thought with identical content instead of "
        f"storing a new one, so reading {thought_id!r} back with "
        "get_thought cannot settle what happened: finding it shows a "
        "thought with that id exists, not that this call stored it."
    )


class TestBusyErrorClassifier:
    """``_is_busy_error`` recognises SQLite's busy result codes, structurally, and only those."""

    @pytest.mark.parametrize("code", [5, 261, 517, 773])
    def test_each_busy_code_is_busy(self, code: int) -> None:
        from engrava_mcp.server import _is_busy_error

        exc = sqlite3.OperationalError("database is locked")
        exc.sqlite_errorcode = code  # type: ignore[attr-defined]
        assert _is_busy_error(exc) is True

    def test_sqlite_locked_is_not_busy(self) -> None:
        # SQLITE_LOCKED (6): a different family of locking conflict, not busy.
        from engrava_mcp.server import _is_busy_error

        exc = sqlite3.OperationalError("database table is locked")
        exc.sqlite_errorcode = 6  # type: ignore[attr-defined]
        assert _is_busy_error(exc) is False

    def test_a_non_busy_code_is_not_busy(self) -> None:
        from engrava_mcp.server import _is_busy_error

        exc = sqlite3.OperationalError("disk I/O error")
        exc.sqlite_errorcode = 10  # SQLITE_IOERR  # type: ignore[attr-defined]
        assert _is_busy_error(exc) is False

    def test_a_missing_errorcode_is_not_busy(self) -> None:
        from engrava_mcp.server import _is_busy_error

        exc = sqlite3.OperationalError("some failure with no attached code")
        assert not hasattr(exc, "sqlite_errorcode")
        assert _is_busy_error(exc) is False


class TestLinkThoughtsBusyGuard:
    """A busy ``create_edge`` maps to a curated, retry-safe message; nothing else does."""

    async def test_non_busy_operational_error_propagates_unchanged(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = sqlite3.OperationalError("disk I/O error")
        original.sqlite_errorcode = 10  # type: ignore[attr-defined]

        async def _failing_create_edge(self: SqliteEngravaCore, record: object) -> NoReturn:
            raise original

        monkeypatch.setattr(type(store), "create_edge", _failing_create_edge)

        with pytest.raises(sqlite3.OperationalError) as excinfo:
            await link_thoughts_impl(store, "thought-alpha", "thought-beta", EdgeType.ASSOCIATED)
        assert excinfo.value is original

    async def test_held_write_lock_reports_the_busy_message_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "link-busy-write-lock.db"
        async with _file_store(db_path) as backend:
            await backend.create_thought(
                make_thought("thought-a", essence="edge source", content="a body")
            )
            await backend.create_thought(
                make_thought("thought-b", essence="edge target", content="b body")
            )

            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool(
                        "link_thoughts",
                        {
                            "from_thought_id": "thought-a",
                            "to_thought_id": "thought-b",
                            "edge_type": "ASSOCIATED",
                        },
                    )
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_link_thoughts_busy_message()
            assert text == f"Error executing tool link_thoughts: {expected}"
            _assert_no_leak(text)

            edges = await backend.list_edges(source="thought-a")
            assert len(edges) == 0

    async def test_commit_time_busy_reports_the_busy_message_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "link-busy-commit.db"
        async with _file_store(db_path, journal_mode="DELETE") as backend:
            await backend.create_thought(
                make_thought("thought-a", essence="edge source", content="a body")
            )
            await backend.create_thought(
                make_thought("thought-b", essence="edge target", content="b body")
            )

            holder = _grab_read_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool(
                        "link_thoughts",
                        {
                            "from_thought_id": "thought-a",
                            "to_thought_id": "thought-b",
                            "edge_type": "ASSOCIATED",
                        },
                    )
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_link_thoughts_busy_message()
            assert text == f"Error executing tool link_thoughts: {expected}"
            _assert_no_leak(text)

            edges = await backend.list_edges(source="thought-a")
            assert len(edges) == 0


class TestDeleteThoughtBusyGuard:
    """A busy ``delete_thought`` maps to a curated, retry-safe message.

    See :class:`TestDeleteThoughtJournalFailure`, ``...SavepointUnwindFailure``
    and ``...TriggerVeto`` below for the other failure classes
    :func:`engrava_mcp.errors._delete_thought_guard` curates -- a non-busy
    error is curated here, unlike ``create_edge`` / ``delete_edge``
    (:func:`engrava_mcp.errors._busy_guard`), which leave it raw.
    """

    async def test_non_busy_operational_error_gets_the_residual_message(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Unlike _busy_guard (create_edge / delete_edge), _delete_thought_guard
        # curates a non-busy OperationalError from delete_thought, rather than
        # letting it propagate raw into the SDK's generic "Error executing
        # tool" wrapper.
        original = sqlite3.OperationalError("disk I/O error")
        original.sqlite_errorcode = 10  # type: ignore[attr-defined]

        async def _failing_delete_thought(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            raise original

        monkeypatch.setattr(type(store), "delete_thought", _failing_delete_thought)

        with pytest.raises(ToolError) as excinfo:
            async with _tool_errors():
                await delete_thought_impl(store, "thought-alpha")

        text = str(excinfo.value)
        assert excinfo.value.__cause__ is original
        assert "does not recognise" in text.lower()
        _assert_no_leak(text)

        # State first: the real delete_thought was never reached by this
        # monkeypatch, so the seeded thought is untouched either way -- this
        # confirms the guard itself raised, not a side effect of the patch.
        survivor = await store.get_thought("thought-alpha")
        assert survivor is not None

    async def test_held_write_lock_reports_the_busy_message_and_thought_survives(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "delete-thought-busy-write-lock.db"
        async with _file_store(db_path) as backend:
            await backend.create_thought(
                make_thought("thought-a", essence="doomed thought", content="a body")
            )

            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool("delete_thought", {"thought_id": "thought-a"})
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_delete_busy_message()
            assert text == f"Error executing tool delete_thought: {expected}"
            _assert_no_leak(text)

            survivor = await backend.get_thought("thought-a")
            assert survivor is not None

    async def test_commit_time_busy_reports_the_busy_message_and_thought_survives(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "delete-thought-busy-commit.db"
        async with _file_store(db_path, journal_mode="DELETE") as backend:
            await backend.create_thought(
                make_thought("thought-a", essence="doomed thought", content="a body")
            )

            holder = _grab_read_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool("delete_thought", {"thought_id": "thought-a"})
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_delete_busy_message()
            assert text == f"Error executing tool delete_thought: {expected}"
            _assert_no_leak(text)

            survivor = await backend.get_thought("thought-a")
            assert survivor is not None


class TestDeleteThoughtJournalFailure:
    """A failed journal append during ``delete_thought`` is curated, not left generic.

    ``delete_thought``'s own delete and its journal append are one
    failure-atomic unit (``SqliteEngravaCore._write_readback_savepoint``): a
    failure appending the journal entry unwinds the delete too, so nothing is
    actually removed. Left unguarded, this error type would reach the MCP
    SDK's own generic ``UnexpectedToolError`` wrapper ("Error executing tool
    delete_thought"), which loses every fact a caller would need (what
    happened, whether anything changed, whether a retry is safe) -- this
    guard answers all three instead.
    """

    async def test_failed_append_reports_nothing_deleted_and_safe_retry(self) -> None:
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, journal_enabled=True)
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-a", essence="protected by the journal", content="a body")
        )

        journal = backend.journal
        assert journal is not None

        async def _broken_append(*args: object, **kwargs: object) -> NoReturn:
            msg = "disk full while appending journal entry"
            raise OSError(msg)

        journal.append = _broken_append  # type: ignore[method-assign]

        try:
            async with _client_for(backend) as client:
                result = await client.call_tool("delete_thought", {"thought_id": "thought-a"})

            assert result.is_error is True
            text = _error_text(result.content)
            assert "does not recognise" in text.lower()
            assert "nothing was deleted" in text.lower()
            assert "retrying is safe" in text.lower()
            _assert_no_leak(text)

            # State: the delete + journal append are one failure-atomic unit,
            # so the failed append unwound the delete too -- a fresh read-back
            # (through the same, never-quarantined connection) shows survival.
            survivor = await backend.get_thought("thought-a")
            assert survivor is not None
        finally:
            await connection.close()


class TestDeleteThoughtSavepointUnwindFailure:
    """A failed savepoint unwind after a ``delete_thought`` failure is curated.

    When the body of ``_write_readback_savepoint`` fails *and* the unwind
    itself (``ROLLBACK TO`` / ``RELEASE``) also fails, engrava cannot prove
    recovery and quarantines the connection -- every later guarded call on it
    raises ``ConnectionQuarantinedError``. Left unguarded, the *triggering*
    call itself would still surface the SDK's generic error, with no hint
    that the store is now unusable. The read-back this guard's residual path
    performs meets the fresh quarantine and reports the same conservative
    "could not be confirmed" text it gives for any other read-back failure.
    """

    async def test_unwind_failure_reports_could_not_confirm(self, tmp_path: Path) -> None:
        db_path = tmp_path / "delete-savepoint-unwind-failure.db"
        connection = await aiosqlite.connect(str(db_path))
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, journal_enabled=True)
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-a", essence="protected thought", content="a body")
        )

        journal = backend.journal
        assert journal is not None

        async def _broken_append(*args: object, **kwargs: object) -> NoReturn:
            msg = "journal append exploded"
            raise RuntimeError(msg)

        journal.append = _broken_append  # type: ignore[method-assign]

        real_execute = connection.execute

        async def _flaky_execute(sql: str, *args: object, **kwargs: object) -> object:
            # Breaks every savepoint unwind statement unconditionally -- the
            # exact statements _write_readback_savepoint's own unwind issues
            # on a body failure, so the unwind itself fails too.
            if sql.startswith(("ROLLBACK TO", "RELEASE")):
                msg = f"unwind statement failed: {sql}"
                raise aiosqlite.OperationalError(msg)
            return await real_execute(sql, *args, **kwargs)

        connection.execute = _flaky_execute  # type: ignore[method-assign]

        async with _client_for(backend) as client:
            result = await client.call_tool("delete_thought", {"thought_id": "thought-a"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "does not recognise" in text.lower()
        assert "could not be confirmed" in text.lower()
        assert "get_thought" in text
        _assert_no_leak(text)

        # The connection this call used is now quarantined: SqliteEngravaCore
        # detaches it and schedules its own detached, best-effort close.
        # Calling connection.close() again here races that detached close on
        # the same aiosqlite.Connection and hangs -- so this does not touch
        # it further and instead confirms survival on
        # a fresh, independent connection to the same file, reading the raw
        # row rather than through any guarded store method.
        fresh = await aiosqlite.connect(str(db_path))
        try:
            cursor = await fresh.execute(
                "SELECT thought_id FROM thought WHERE thought_id = ?", ("thought-a",)
            )
            row = await cursor.fetchone()
            assert row is not None
        finally:
            await fresh.close()


class TestDeleteThoughtResidualMessageVariants:
    """The residual read-back outcome the real-lock classes above don't drive, and a pass-through.

    :class:`TestDeleteThoughtJournalFailure` covers a present read-back (the
    thought survived, the common case) and
    :class:`TestDeleteThoughtSavepointUnwindFailure` covers a read-back that
    itself raises (the quarantine case). The first test here drives the
    absent-read outcome of :func:`engrava_mcp.errors._delete_thought_guard`
    directly, with a monkeypatched ``delete_thought`` rather than a real lock,
    mirroring the pattern :class:`TestStoreThoughtBusyGuard` uses for the
    store side. The second shows that a ``ConnectionQuarantinedError`` raised
    by ``delete_thought`` itself passes through with no read.
    """

    async def test_absent_after_unrecognised_failure_stays_unconfirmed(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _failing_delete_thought(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            msg = "an error this guard has never seen"
            raise RuntimeError(msg)

        async def _absent_get_thought(thought_id: str) -> None:
            return None

        monkeypatch.setattr(type(store), "delete_thought", _failing_delete_thought)
        monkeypatch.setattr(store, "get_thought", _absent_get_thought)

        async with _client_for(store) as client:
            result = await client.call_tool("delete_thought", {"thought_id": "thought-alpha"})

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "does not recognise" in lowered
        assert "could not be confirmed" in lowered
        assert "no thought with this id" in lowered
        # Neither a confident "nothing was deleted" nor a confident absence
        # claim appears -- the read is surprising (an existing id should not
        # vanish on an unwound failure) and is reported as inconclusive.
        assert "nothing was deleted" not in lowered
        _assert_no_leak(text)

    async def test_already_quarantined_connection_keeps_its_own_message(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # store.delete_thought itself raises ConnectionQuarantinedError --
        # the connection was already unusable before this call started
        # (_ensure_connection_usable's own entry check). _delete_thought_guard
        # must pass this through unchanged rather than re-classify it: the
        # outer _tool_errors already has a curated, well-tested message for
        # this exact type, and running the residual read-back on an already-
        # quarantined store would only hit the same error a second time.
        async def _quarantined_delete(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            reason = "already broken before this call"
            raise ConnectionQuarantinedError(reason)

        monkeypatch.setattr(type(store), "delete_thought", _quarantined_delete)

        async with _client_for(store) as client:
            result = await client.call_tool("delete_thought", {"thought_id": "thought-alpha"})

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "unusable" in lowered
        assert "restarted" in lowered
        assert "does not recognise" not in lowered
        assert "already broken before this call" not in text
        _assert_no_leak(text)


class TestDeleteThoughtKeepsCuratedTypedErrors:
    """A typed engrava error ``_tool_errors`` already curates keeps its own message.

    ``_delete_thought_guard``'s residual path classifies an unrecognised
    failure exactly once through ``_tool_errors``'s own ordered chain before
    falling back to the read-back message -- mirroring
    ``_residual_write_guard``'s identical dispatch. Without that step, every
    typed engrava error ``store.delete_thought`` can raise (``WriteContentionError``,
    ``WriteLockTimeoutError``, and so on) would wrongly get the "does not
    recognise" read-back text instead of its own, accurate one.
    """

    async def test_write_contention_keeps_the_busy_message(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _contended_delete(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            raise WriteContentionError(operation="delete_thought", attempts=1)

        monkeypatch.setattr(type(store), "delete_thought", _contended_delete)

        async with _client_for(store) as client:
            result = await client.call_tool("delete_thought", {"thought_id": "thought-alpha"})

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "busy" in lowered
        assert "nothing was changed" in lowered
        assert "retrying the call is safe" in lowered
        assert "does not recognise" not in lowered
        _assert_no_leak(text)

        survivor = await store.get_thought("thought-alpha")
        assert survivor is not None

    async def test_write_lock_timeout_keeps_its_own_message(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _timed_out_delete(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            raise WriteLockTimeoutError(timeout_seconds=600.0)

        monkeypatch.setattr(type(store), "delete_thought", _timed_out_delete)

        async with _client_for(store) as client:
            result = await client.call_tool("delete_thought", {"thought_id": "thought-alpha"})

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "long-running write" in lowered
        assert "timed out" in lowered
        assert "read the affected thought back" in lowered
        assert "does not recognise" not in lowered
        # WriteLockTimeoutError's message makes no "nothing changed" promise.
        assert "nothing" not in lowered
        _assert_no_leak(text)

        survivor = await store.get_thought("thought-alpha")
        assert survivor is not None

    async def test_extension_raising_tool_error_gets_the_residual_message_not_its_own_text(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A ToolError store.delete_thought itself raises (an extension's own
        # hook, say) is not chained from _tool_errors' own classification
        # (no branch there catches ToolError), so the "out.__cause__ is exc"
        # check in _raise_delete_thought_residual is False and this falls
        # through to the read-back -- the extension's own wording must not
        # reach the client, mirroring the store_thought equivalent in
        # test_errors.py.
        extension_text = "extension's own curated-looking message, must not reach the client"

        async def _raising_delete(self: SqliteEngravaCore, thought_id: str) -> NoReturn:
            raise ToolError(extension_text)

        monkeypatch.setattr(type(store), "delete_thought", _raising_delete)

        async with _client_for(store) as client:
            result = await client.call_tool("delete_thought", {"thought_id": "thought-alpha"})

        assert result.is_error is True
        text = _error_text(result.content)
        assert "does not recognise" in text.lower()
        assert extension_text not in text
        _assert_no_leak(text)

        survivor = await store.get_thought("thought-alpha")
        assert survivor is not None


class TestDeleteThoughtTriggerVeto:
    """A database constraint or trigger vetoing ``delete_thought`` is curated.

    A ``BEFORE DELETE`` trigger issuing ``RAISE(ROLLBACK)`` -- installed
    through an extension's own schema migration, the public manifest path,
    never by writing SQL into the store behind its back -- ends the whole
    transaction before engrava's own savepoint unwind has anything left to
    undo, and the raw ``sqlite3.IntegrityError`` carries the trigger's own
    message text verbatim. Left unguarded, that text (arbitrary, chosen by
    whoever installed the trigger) would risk leaking to the client if it
    ever reached one, and otherwise disappear entirely behind the SDK's
    generic wrapper -- this guard maps it to a fixed, trigger-text-free
    message instead.
    """

    async def test_veto_reports_nothing_deleted_no_trigger_text_leaked(
        self, tmp_path: Path
    ) -> None:
        migration = tmp_path / "001_block_delete.sql"
        migration.write_text(
            "CREATE TRIGGER block_thought_delete\n"
            "BEFORE DELETE ON thought\n"
            "BEGIN\n"
            "    SELECT RAISE(ROLLBACK, 'delete blocked by an internal policy');\n"
            "END;\n"
        )
        manifest = ExtensionManifest(
            name="test-delete-veto",
            version="0.1.0",
            hooks_class=DefaultEngravaHooks,
            schema_migrations=[migration],
        )

        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, manifests=[manifest])
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-a", essence="protected by a trigger", content="a body")
        )
        # A second, unrelated thought: not targeted by the veto attempt, used
        # below to show the store stays usable afterwards (also triggers the
        # same BEFORE DELETE guard, since the trigger is unconditional).
        await backend.create_thought(
            make_thought("thought-b", essence="also protected", content="another body")
        )

        try:
            async with _client_for(backend) as client:
                result = await client.call_tool("delete_thought", {"thought_id": "thought-a"})

            assert result.is_error is True
            text = _error_text(result.content)
            assert "nothing was deleted" in text.lower()
            assert "retry" in text.lower() or "retrying" in text.lower()
            # Neither the trigger's own arbitrary wording nor the exception
            # type's name may leak to the client.
            assert "delete blocked by an internal policy" not in text
            assert "IntegrityError" not in text
            assert "RAISE" not in text
            _assert_no_leak(text)

            # A RAISE(ROLLBACK) trigger ends the whole transaction itself, so
            # by the time SqliteEngravaCore's own savepoint unwind runs,
            # self._db.in_transaction is already False and the unwind is
            # skipped entirely (nothing left to roll back or release) --
            # there is no unwind failure for it to fail, so no quarantine.
            # Pinned here rather than assumed: a plain read succeeds ...
            survivor = await backend.get_thought("thought-a")
            assert survivor is not None
            # ... and a genuinely different guarded write, driven directly on
            # the bare store (bypassing the wrapper) so the *raw* exception
            # type is observable, reaches the trigger and receives its refusal:
            # a delete of the *other* thought raises the same
            # sqlite3.IntegrityError again -- not ConnectionQuarantinedError,
            # which is what a quarantined connection would raise instead.
            with pytest.raises(sqlite3.IntegrityError) as excinfo:
                await backend.delete_thought("thought-b")
            assert not isinstance(excinfo.value, ConnectionQuarantinedError)
            still_there = await backend.get_thought("thought-b")
            assert still_there is not None
        finally:
            await connection.close()

    async def test_veto_through_the_wire_keeps_curated_message_after_itself(
        self, tmp_path: Path
    ) -> None:
        # Same store as above, but drives a second delete_thought call through
        # the real MCP wire after the first veto, confirming the server (not
        # just the bare store) is still usable: a quarantined connection would
        # answer this second call with the unusable-store message instead.
        migration = tmp_path / "001_block_delete.sql"
        migration.write_text(
            "CREATE TRIGGER block_thought_delete\n"
            "BEFORE DELETE ON thought\n"
            "BEGIN\n"
            "    SELECT RAISE(ROLLBACK, 'delete blocked by an internal policy');\n"
            "END;\n"
        )
        manifest = ExtensionManifest(
            name="test-delete-veto-wire",
            version="0.1.0",
            hooks_class=DefaultEngravaHooks,
            schema_migrations=[migration],
        )

        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, manifests=[manifest])
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-a", essence="protected by a trigger", content="a body")
        )

        try:
            async with _client_for(backend) as client:
                first = await client.call_tool("delete_thought", {"thought_id": "thought-a"})
                second = await client.call_tool("delete_thought", {"thought_id": "thought-a"})

            for result in (first, second):
                assert result.is_error is True
                text = _error_text(result.content)
                # Both calls get the same veto message, never the unusable-
                # store one -- if the connection had been quarantined by the
                # first call, the second would answer with that instead.
                assert "nothing was deleted" in text.lower()
                assert "unusable" not in text.lower()
                assert "restarted" not in text.lower()
                _assert_no_leak(text)
        finally:
            await connection.close()


class TestDeleteThoughtVetoWithFailedUnwind:
    """A veto whose savepoint unwind also fails does not promise a same-refusal retry.

    A ``BEFORE DELETE`` trigger issuing ``RAISE(ABORT)`` or ``RAISE(FAIL)``
    leaves the transaction open, so engrava's savepoint unwind runs. When
    that unwind fails, engrava quarantines the connection and the original
    ``sqlite3.IntegrityError`` is still raised, so the first answer must not
    say a retry raises the same refusal: the retry meets the unusable-store
    message.
    """

    @pytest.mark.parametrize("action", ["ABORT", "FAIL"])
    async def test_failed_unwind_gets_the_quarantined_message(
        self, tmp_path: Path, action: str
    ) -> None:
        migration = tmp_path / "001_block_delete.sql"
        migration.write_text(
            "CREATE TRIGGER block_thought_delete\n"
            "BEFORE DELETE ON thought\n"
            "BEGIN\n"
            f"    SELECT RAISE({action}, 'delete blocked by an internal policy');\n"
            "END;\n"
        )
        manifest = ExtensionManifest(
            name=f"test-delete-veto-{action.lower()}",
            version="0.1.0",
            hooks_class=DefaultEngravaHooks,
            schema_migrations=[migration],
        )
        db_path = tmp_path / "veto-unwind-failure.db"
        connection = await aiosqlite.connect(str(db_path))
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, manifests=[manifest])
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-a", essence="protected by a trigger", content="a body")
        )

        real_execute = connection.execute

        async def _flaky_execute(sql: str, *args: object, **kwargs: object) -> object:
            # Fails the savepoint unwind statements, so engrava cannot prove
            # recovery and quarantines the connection.
            if sql.startswith(("ROLLBACK TO", "RELEASE")):
                msg = f"unwind statement failed: {sql}"
                raise aiosqlite.OperationalError(msg)
            return await real_execute(sql, *args, **kwargs)

        connection.execute = _flaky_execute  # type: ignore[method-assign]

        async with _client_for(backend) as client:
            first = await client.call_tool("delete_thought", {"thought_id": "thought-a"})
            retry = await client.call_tool("delete_thought", {"thought_id": "thought-a"})

        assert first.is_error is True
        text = _error_text(first.content)
        assert "refused" in text
        assert "could not be confirmed" in text
        assert "restarted" in text
        assert "Retrying will raise the same refusal" not in text
        assert "delete blocked by an internal policy" not in text
        _assert_no_leak(text)

        # The retry meets the quarantine, which is what the first answer
        # must not contradict. The connection is not closed here: engrava
        # detaches a quarantined connection and closes it itself.
        assert retry.is_error is True
        assert "unusable" in _error_text(retry.content).lower()

        fresh = await aiosqlite.connect(str(db_path))
        try:
            cursor = await fresh.execute(
                "SELECT thought_id FROM thought WHERE thought_id = ?", ("thought-a",)
            )
            assert await cursor.fetchone() is not None
        finally:
            await fresh.close()

    async def test_recovered_veto_with_a_damaged_target_gives_no_restart_advice(
        self, tmp_path: Path
    ) -> None:
        # The unwind succeeds, so the connection is usable, but the diagnostic
        # read meets the damaged target row. That failure says nothing about the
        # connection, and a restart would not repair the record.
        migration_sql = (
            "CREATE TRIGGER block_thought_delete\n"
            "BEFORE DELETE ON thought\n"
            "BEGIN\n"
            "    SELECT RAISE(ABORT, 'delete blocked by an internal policy');\n"
            "END;\n"
        )
        migration = tmp_path / "001_block_delete.sql"
        migration.write_text(migration_sql)
        manifest = ExtensionManifest(
            name="test-delete-veto-damaged",
            version="0.1.0",
            hooks_class=DefaultEngravaHooks,
            schema_migrations=[migration],
        )
        connection = await aiosqlite.connect(":memory:")
        connection.row_factory = aiosqlite.Row
        backend = SqliteEngravaCore(connection, manifests=[manifest])
        await backend.ensure_schema()
        await backend.create_thought(
            make_thought("thought-a", essence="protected by a trigger", content="a body")
        )
        await connection.execute(
            "UPDATE thought SET metadata_json = X'FF' WHERE thought_id = 'thought-a'"
        )
        await connection.commit()

        try:
            async with _client_for(backend) as client:
                result = await client.call_tool("delete_thought", {"thought_id": "thought-a"})
        finally:
            await connection.close()

        assert result.is_error is True
        text = _error_text(result.content)
        assert "refused" in text
        assert "could not be confirmed" in text
        assert "restart" not in text.lower()
        assert "unusable" not in text.lower()
        assert "Retrying will raise the same refusal" not in text
        assert "delete blocked by an internal policy" not in text
        _assert_no_leak(text)


class TestDeleteEdgeBusyGuard:
    """A busy ``delete_edge`` maps to a curated, retry-safe message; nothing else does."""

    async def test_non_busy_operational_error_propagates_unchanged(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = sqlite3.OperationalError("disk I/O error")
        original.sqlite_errorcode = 10  # type: ignore[attr-defined]

        async def _failing_delete_edge(self: SqliteEngravaCore, edge_id: str) -> NoReturn:
            raise original

        monkeypatch.setattr(type(store), "delete_edge", _failing_delete_edge)

        with pytest.raises(sqlite3.OperationalError) as excinfo:
            await delete_edge_impl(store, "edge-alpha")
        assert excinfo.value is original

    async def test_held_write_lock_reports_the_busy_message_and_edge_survives(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "delete-edge-busy-write-lock.db"
        async with _file_store(db_path) as backend:
            await backend.create_thought(
                make_thought("thought-a", essence="edge source", content="a body")
            )
            await backend.create_thought(
                make_thought("thought-b", essence="edge target", content="b body")
            )
            await backend.create_edge(
                EdgeRecord(
                    edge_id="edge-to-survive",
                    from_thought_id="thought-a",
                    to_thought_id="thought-b",
                    edge_type=EdgeType.ASSOCIATED,
                    weight=1.0,
                    created_cycle=0,
                )
            )

            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool("delete_edge", {"edge_id": "edge-to-survive"})
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_delete_busy_message()
            assert text == f"Error executing tool delete_edge: {expected}"
            _assert_no_leak(text)

            edges = await backend.get_edges("thought-a", direction="OUT")
            assert [edge.edge_id for edge in edges] == ["edge-to-survive"]


class TestStoreThoughtBusyGuard:
    """A busy ``create_thought`` reports only what a fresh read-back found."""

    async def test_held_write_lock_reports_no_thought_found(self, tmp_path: Path) -> None:
        db_path = tmp_path / "store-busy-write-lock.db"
        async with _file_store(db_path) as backend:
            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool(
                        "store_thought",
                        {
                            "essence": "contended store",
                            "content": "never gets a chance to write",
                            "thought_id": "thought-busy-write-lock",
                        },
                    )
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_store_thought_not_found_message("thought-busy-write-lock")
            assert text == f"Error executing tool store_thought: {expected}"
            _assert_no_leak(text)

            assert await backend.get_thought("thought-busy-write-lock") is None

    async def test_auto_embed_contention_after_commit_reports_thought_found(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "store-busy-auto-embed.db"
        provider = _LockGrabbingEmbeddingProvider(db_path=db_path)
        async with _file_store(db_path, embedding_provider=provider, auto_embed=True) as backend:
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool(
                        "store_thought",
                        {
                            "essence": "auto-embed contention",
                            "content": "commits, then the embed step hits contention",
                            "thought_id": "thought-busy-auto-embed",
                        },
                    )
            finally:
                provider.release()

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_store_thought_found_message("thought-busy-auto-embed")
            assert text == f"Error executing tool store_thought: {expected}"
            _assert_no_leak(text)

            stored = await backend.get_thought("thought-busy-auto-embed")
            assert stored is not None

    async def test_read_back_raising_reports_the_generic_advice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        db_path = tmp_path / "store-busy-readback-fails.db"
        async with _file_store(db_path) as backend:

            async def _broken_get_thought(thought_id: str) -> NoReturn:
                msg = "the read-back itself failed"
                raise RuntimeError(msg)

            monkeypatch.setattr(backend, "get_thought", _broken_get_thought)

            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool(
                        "store_thought",
                        {
                            "essence": "read-back also fails",
                            "content": "the confirming read itself raises",
                            "thought_id": "thought-busy-readback-fails",
                        },
                    )
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            expected = _expected_store_thought_readback_failed_message(
                "thought-busy-readback-fails"
            )
            assert text == f"Error executing tool store_thought: {expected}"
            _assert_no_leak(text)

    async def test_read_back_raising_with_deduplicate_reports_the_dedup_caveat(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # deduplicate=True's own probe-and-insert lock window retries a busy
        # BEGIN IMMEDIATE internally and, on exhausting its own retries,
        # raises the typed WriteContentionError rather than a raw
        # OperationalError. The guard answers the typed error and a raw busy
        # one through the same _store_thought_busy_message, so a real held lock
        # here gives the same conservative message. The busy OperationalError
        # is injected directly in this test, which exercises exactly the
        # branch a busy failure elsewhere in create_thought would reach.
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = 5  # type: ignore[attr-defined]

        async def _failing_create_thought(
            self: SqliteEngravaCore, thought: object, **kwargs: object
        ) -> NoReturn:
            raise busy

        async def _broken_get_thought(thought_id: str) -> NoReturn:
            msg = "the read-back itself failed"
            raise RuntimeError(msg)

        monkeypatch.setattr(type(store), "create_thought", _failing_create_thought)
        monkeypatch.setattr(store, "get_thought", _broken_get_thought)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "dedup + read-back fails",
                    "content": "both the write and the confirming read hit trouble",
                    "thought_id": "thought-busy-readback-fails-dedup",
                    "deduplicate": True,
                },
            )

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_store_thought_readback_failed_deduplicate_message(
            "thought-busy-readback-fails-dedup"
        )
        assert text == f"Error executing tool store_thought: {expected}"
        _assert_no_leak(text)

    async def test_non_busy_operational_error_on_create_thought_is_unaffected(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The classifier's False branch: a non-busy OperationalError from
        # create_thought must go through the generic residual classification,
        # never the busy-specific message.
        original = sqlite3.OperationalError("disk I/O error")
        original.sqlite_errorcode = 10  # type: ignore[attr-defined]

        async def _failing_create_thought(
            self: SqliteEngravaCore, thought: object, **kwargs: object
        ) -> NoReturn:
            raise original

        monkeypatch.setattr(type(store), "create_thought", _failing_create_thought)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {"essence": "unaffected", "content": "a non-busy operational error"},
            )

        assert result.is_error is True
        text = _error_text(result.content)
        assert "SQLite reported database contention" not in text
        assert "does not recognise" in text.lower()
        _assert_no_leak(text)

    async def test_busy_operational_error_on_update_thought_reports_mismatch_with_no_detail(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # update_thought gets no busy-OperationalError handling of its own:
        # an Exception from it is answered by the read-back instead
        # (_update_thought_post_write_message), except CorruptRecordError,
        # which gets the damaged-record message with no read.
        # A raw sqlite3.OperationalError has no per-type detail sentence in
        # that read-back's table, so the mismatch message carries none.
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = 5  # type: ignore[attr-defined]

        async def _failing_update(
            self: SqliteEngravaCore, thought_id: str, **changes: object
        ) -> NoReturn:
            raise busy

        monkeypatch.setattr(type(store), "update_thought", _failing_update)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "update_thought", {"thought_id": "thought-alpha", "essence": "busy update"}
            )

        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.essence != "busy update"

        assert result.is_error is True
        text = _error_text(result.content)
        assert "SQLite reported database contention" not in text
        assert "does not recognise" not in text.lower()
        assert "does not show the requested values" in text.lower()
        _assert_no_leak(text)


def _expected_store_thought_found_wire_text(thought_id: str) -> str:
    """The exact over-the-wire ``store_thought`` text for a present-id read-back.

    See :func:`_expected_link_thoughts_busy_message` for why this is written
    out literally rather than imported.

    Args:
        thought_id: The identifier the store attempted.

    Returns:
        The full text including MCPServer's own error-result wrapper.

    """
    expected = _expected_store_thought_found_message(thought_id)
    return f"Error executing tool store_thought: {expected}"


class TestStoreThoughtTypedContention:
    """A typed ``WriteContentionError`` from ``store.create_thought`` gets the read-back message.

    Unlike a busy ``sqlite3.OperationalError`` (:class:`TestStoreThoughtBusyGuard`),
    ``WriteContentionError`` is engrava's own typed contention signal, and its
    *general* contract (nothing was written, retrying is safe) does not hold
    for ``create_thought``: with ``deduplicate=True`` it can fire while taking
    the write lock, before anything is written or checked; and even without
    dedup, a later step of the same call (auto-embed, hygiene cleanup, a hooks
    class, derived-record dispatch) can raise it *after* the thought is
    already durable. :class:`TestStoreThoughtPostCommitContention` is the real
    reproduction of that last case; this class drives the same three
    read-back outcomes directly, by injecting the typed error.
    """

    async def test_present_id_reports_found_not_nothing_changed(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The id already exists (as if an earlier step, or an earlier call,
        # had already written it) when the typed contention fires.
        async def _contended_create(
            self: SqliteEngravaCore, thought: ThoughtRecord, **kwargs: object
        ) -> NoReturn:
            raise WriteContentionError(operation="create_thought", attempts=1)

        monkeypatch.setattr(type(store), "create_thought", _contended_create)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "typed contention, id present",
                    "content": "the attempted id already exists",
                    "thought_id": "thought-alpha",
                },
            )

        assert result.is_error is True
        text = _error_text(result.content)
        assert text == _expected_store_thought_found_wire_text("thought-alpha")
        # No claim that nothing changed or that a retry is safe.
        assert "nothing was changed" not in text.lower()
        assert "retrying the call is safe" not in text.lower()
        _assert_no_leak(text)

    async def test_absent_id_leaves_the_outcome_unconfirmed(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _contended_create(
            self: SqliteEngravaCore, thought: ThoughtRecord, **kwargs: object
        ) -> NoReturn:
            raise WriteContentionError(operation="create_thought", attempts=1)

        monkeypatch.setattr(type(store), "create_thought", _contended_create)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "typed contention, id absent",
                    "content": "the attempted id was never written",
                    "thought_id": "thought-typed-contention-absent",
                },
            )

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_store_thought_not_found_message("thought-typed-contention-absent")
        assert text == f"Error executing tool store_thought: {expected}"
        assert "nothing was changed" not in text.lower()
        _assert_no_leak(text)

        assert await store.get_thought("thought-typed-contention-absent") is None

    async def test_read_back_raising_reports_the_generic_advice(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _contended_create(
            self: SqliteEngravaCore, thought: ThoughtRecord, **kwargs: object
        ) -> NoReturn:
            raise WriteContentionError(operation="create_thought", attempts=1)

        async def _broken_get_thought(thought_id: str) -> NoReturn:
            msg = "the read-back itself failed"
            raise RuntimeError(msg)

        monkeypatch.setattr(type(store), "create_thought", _contended_create)
        monkeypatch.setattr(store, "get_thought", _broken_get_thought)

        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "typed contention, read-back fails",
                    "content": "the confirming read itself raises",
                    "thought_id": "thought-typed-contention-readback-fails",
                },
            )

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_store_thought_readback_failed_message(
            "thought-typed-contention-readback-fails"
        )
        assert text == f"Error executing tool store_thought: {expected}"
        _assert_no_leak(text)

    async def test_dedup_contention_before_the_probe_reports_found_not_stored(
        self, tmp_path: Path
    ) -> None:
        # deduplicate=True's own probe-and-insert window takes a write lock
        # of its own, before it checks or writes anything -- a real held
        # lock there surfaces as the typed WriteContentionError, not a raw
        # busy OperationalError (see this module's docstring for the same
        # mechanism). The attempted id already
        # exists from an earlier write, so the read-back's "found" branch
        # fires; the message must not claim this call stored the thought
        # or that retrying is safe.
        db_path = tmp_path / "store-dedup-contention-write-lock.db"
        async with _file_store(db_path) as backend:
            await backend.create_thought(
                make_thought(
                    "thought-dedup-contention", essence="existing essence", content="existing body"
                )
            )

            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(backend) as client:
                    result = await client.call_tool(
                        "store_thought",
                        {
                            "essence": "dedup contention attempt",
                            "content": "a different body entirely",
                            "thought_id": "thought-dedup-contention",
                            "deduplicate": True,
                        },
                    )
            finally:
                _release(holder)

            assert result.is_error is True
            text = _error_text(result.content)
            assert text == _expected_store_thought_found_wire_text("thought-dedup-contention")
            assert "this call stored the thought" not in text.lower()
            assert "retrying is safe" not in text.lower()
            _assert_no_leak(text)

            survivor = await backend.get_thought("thought-dedup-contention")
            assert survivor is not None
            assert survivor.essence == "existing essence"

    async def test_hook_removes_attempted_thought_then_contends_reports_absent(
        self, tmp_path: Path
    ) -> None:
        # on_store commits a second, unrelated thought, deletes the
        # attempted one, then hits contention attempting its own guarded
        # write on that second thought. The attempted thought's own commit
        # is therefore gone by the time the read-back runs -- the "absent"
        # branch -- while the second thought survives untouched by the
        # hook's own failed write. Neither "nothing changed" nor an
        # unconditional retry-safety claim may appear: engrava commits
        # before on_store runs, and on_store can remove exactly what it
        # just committed before contention ever surfaces.
        db_path = tmp_path / "store-hook-removes-attempted.db"

        class _HookCommitsAnotherRemovesAttemptedThenContends(DefaultEngravaHooks):
            def __init__(self, other_thought_id: str, busy_timeout_ms: int = 100) -> None:
                self._other_thought_id = other_thought_id
                self._busy_timeout_ms = busy_timeout_ms
                self.lock_holder: sqlite3.Connection | None = None

            async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
                own_connection = await aiosqlite.connect(str(db_path))
                own_connection.row_factory = aiosqlite.Row
                own_store = SqliteEngravaCore(own_connection)
                await own_store.create_thought(
                    make_thought(
                        self._other_thought_id,
                        essence="other thought essence",
                        content="other thought content",
                    )
                )
                await own_store.delete_thought(thought.thought_id)
                await own_connection.close()

                self.lock_holder = _grab_write_lock(db_path)
                connection = await aiosqlite.connect(str(db_path))
                connection.row_factory = aiosqlite.Row
                await connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
                try:
                    contending_store = SqliteEngravaCore(connection)
                    await contending_store.update_thought(
                        self._other_thought_id, essence="changed by hook"
                    )
                finally:
                    await connection.close()
                return thought

        hook = _HookCommitsAnotherRemovesAttemptedThenContends("thought-other-survives")
        connection = await aiosqlite.connect(str(db_path))
        connection.row_factory = aiosqlite.Row
        await connection.execute("PRAGMA journal_mode=WAL")
        await connection.execute("PRAGMA busy_timeout=100")
        backend = SqliteEngravaCore(connection, hooks=hook)
        await backend.ensure_schema()

        try:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "attempted essence",
                        "content": "attempted content",
                        "thought_id": "thought-attempted-removed",
                    },
                )
        finally:
            if hook.lock_holder is not None:
                _release(hook.lock_holder)

        assert result.is_error is True
        text = _error_text(result.content)
        expected = _expected_store_thought_not_found_message("thought-attempted-removed")
        assert text == f"Error executing tool store_thought: {expected}"
        assert "nothing was changed" not in text.lower()
        assert "retrying the call is safe" not in text.lower()
        _assert_no_leak(text)

        assert await backend.get_thought("thought-attempted-removed") is None
        other = await backend.get_thought("thought-other-survives")
        assert other is not None
        assert other.essence == "other thought essence"

        await connection.close()

    async def test_update_thought_typed_contention_uses_a_different_read_back(
        self, store: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Contrast case: update_thought's typed WriteContentionError is answered
        # by a read-back of its own, not by an unconditional "nothing was
        # changed, retrying is safe" message, because engrava's update_thought
        # has later steps that can write and fail. The two tools' read-backs
        # are different mechanisms with different wording (found/absent id for
        # store_thought; a compared-field mismatch plus a per-type detail for
        # update_thought) -- see TestUpdateThoughtPostWriteFailure for the
        # full detail on this one.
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

        assert result.is_error is True
        text = _error_text(result.content)
        lowered = text.lower()
        assert "does not show the requested values" in lowered
        assert "the store was busy" in lowered
        assert "nothing was changed" not in lowered
        assert "retrying the call is safe" not in lowered
        _assert_no_leak(text)

        read_back = await store.get_thought("thought-alpha")
        assert read_back is not None
        assert read_back.essence != "contended update"


class _PostCommitContentionHook(DefaultEngravaHooks):
    """An ``on_store`` hook that hits write contention against a real held lock.

    ``create_thought`` releases the write lock as soon as its own row insert
    commits, before ``on_store`` ever runs -- so by the time this hook fires,
    the thought this reproduction targets is already durable. The hook then
    grabs the write lock itself, through a second, independent synchronous
    connection (:func:`_grab_write_lock`, the same mechanism every other real
    contention case in this module uses), and attempts its own guarded write
    through a *third*, independent ``SqliteEngravaCore`` on a fresh
    ``aiosqlite`` connection to the same file. That write's own revision-
    guarded ``UPDATE`` waits out a short ``PRAGMA busy_timeout`` and surfaces
    as the typed ``WriteContentionError`` (``update_thought`` routes lock
    contention through ``_execute_revision_guarded_write``, which converts
    it), not a raw ``OperationalError`` -- exactly why ``store_thought``'s
    message cannot say "nothing was changed" here.
    """

    def __init__(self, db_path: Path, *, busy_timeout_ms: int = 100) -> None:
        self._db_path = db_path
        self._busy_timeout_ms = busy_timeout_ms
        self.lock_holder: sqlite3.Connection | None = None

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        self.lock_holder = _grab_write_lock(self._db_path)
        connection = await aiosqlite.connect(str(self._db_path))
        connection.row_factory = aiosqlite.Row
        await connection.execute(f"PRAGMA busy_timeout={self._busy_timeout_ms}")
        try:
            contending_store = SqliteEngravaCore(connection)
            await contending_store.update_thought(thought.thought_id, essence="changed by hook")
        finally:
            await connection.close()
        return thought


class TestStoreThoughtPostCommitContention:
    """An ``on_store`` hook's own write hits contention after the commit landed.

    A hooks class whose ``on_store`` takes the write lock through a second
    connection, then attempts its own guarded write and hits contention.
    The thought this call attempted has already committed by the time
    ``on_store`` runs, so the ``WriteContentionError`` that fires there
    must not reach the generic "The memory store is busy ... Nothing was
    changed, and retrying the call is safe" message: the test asserts that
    wording is absent and that the thought is actually present.
    """

    async def test_post_commit_hook_contention_reports_found_not_nothing_changed(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "store-thought-post-commit-contention.db"
        connection = await aiosqlite.connect(str(db_path))
        connection.row_factory = aiosqlite.Row
        await connection.execute("PRAGMA journal_mode=WAL")
        await connection.execute("PRAGMA busy_timeout=100")
        hook = _PostCommitContentionHook(db_path)
        backend = SqliteEngravaCore(connection, hooks=hook)
        await backend.ensure_schema()

        try:
            async with _client_for(backend) as client:
                result = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "post-commit contention",
                        "content": "the hook's own write hits a lock after this commits",
                        "thought_id": "thought-post-commit-contention",
                    },
                )
        finally:
            if hook.lock_holder is not None:
                _release(hook.lock_holder)

        assert result.is_error is True
        text = _error_text(result.content)
        # This call's own thought row was already committed before the
        # hook's contention fired, so the message must report the id as
        # found -- never the unconditional "nothing was changed" claim.
        assert text == _expected_store_thought_found_wire_text("thought-post-commit-contention")
        assert "nothing was changed" not in text.lower()
        assert "retrying the call is safe" not in text.lower()
        _assert_no_leak(text)

        # State: the thought this call attempted is genuinely present --
        # create_thought's own commit went through before on_store ran.
        stored = await backend.get_thought("thought-post-commit-contention")
        assert stored is not None
        assert stored.essence == "post-commit contention"

        await connection.close()


class TestContentionIsSafeToRetryWhenNoRevisionIsPassed:
    """With the write lock held by another connection, nothing is written, and a retry applies.

    ``update_thought`` takes no expected revision, and a deduplicating ``store_thought``
    opens its probe-and-insert window with the write lock. Under a held lock both raise
    the typed contention error before their write starts, so the data is unchanged and a
    retry after the other writer is gone applies the call once. The messages do not promise
    that: the same typed error can also arrive after a commit, from a later step, so each
    message reports what one read of the thought shows and says the outcome could not be
    confirmed.
    """

    async def test_update_thought_held_write_lock_changes_nothing_and_a_retry_applies_once(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "store.db"
        async with _file_store(db_path) as store:
            await store.create_thought(
                make_thought("thought-alpha", essence="Original essence", content="Original.")
            )
            before = await store.get_thought("thought-alpha")
            assert before is not None

            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(store) as client:
                    result = await client.call_tool(
                        "update_thought",
                        {"thought_id": "thought-alpha", "essence": "Updated essence"},
                    )
            finally:
                _release(holder)

            # State first: nothing of the refused call was written.
            unchanged = await store.get_thought("thought-alpha")
            assert unchanged is not None
            assert unchanged.essence == "Original essence"
            assert unchanged.updated_at == before.updated_at

            assert result.is_error is True
            text = _error_text(result.content)
            assert text == (
                "Error executing tool update_thought: A read just now does not show the "
                "requested values for 'thought-alpha', and whether this call applied them "
                "could not be confirmed. The store was busy. Read the thought with "
                "get_thought before retrying."
            )
            assert "Nothing was changed" not in text
            assert "retrying the call is safe" not in text
            _assert_no_leak(text)

            async with _client_for(store) as client:
                retried = await client.call_tool(
                    "update_thought",
                    {"thought_id": "thought-alpha", "essence": "Updated essence"},
                )
            assert retried.is_error is False
            applied = await store.get_thought("thought-alpha")
            assert applied is not None
            assert applied.essence == "Updated essence"

    async def test_deduplicating_store_thought_under_a_held_lock_stores_nothing_then_one_on_retry(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "store.db"
        async with _file_store(db_path) as store:
            holder = _grab_write_lock(db_path)
            try:
                async with _client_for(store) as client:
                    result = await client.call_tool(
                        "store_thought",
                        {
                            "essence": "A deduplicated note",
                            "content": "Written under contention.",
                            "deduplicate": True,
                        },
                    )
            finally:
                _release(holder)

            assert await store.count_thoughts() == 0
            assert result.is_error is True
            text = _error_text(result.content)
            assert "whether the thought was stored could not be confirmed" in text
            assert "A read just now found no thought with this id." in text
            assert "Nothing was changed" not in text
            assert "retrying the call is safe" not in text
            _assert_no_leak(text)

            async with _client_for(store) as client:
                retried = await client.call_tool(
                    "store_thought",
                    {
                        "essence": "A deduplicated note",
                        "content": "Written under contention.",
                        "deduplicate": True,
                    },
                )
            assert retried.is_error is False
            assert await store.count_thoughts() == 1


class TestStoreThoughtDiagnosticReadCount:
    """A contended ``store_thought`` makes exactly one suppressed diagnostic read.

    Both a busy ``sqlite3.OperationalError`` and a typed ``WriteContentionError``
    from ``store.create_thought`` are answered by one ``get_thought`` of the
    attempted id, run inside ``store.suppress_access_tracking()``, whether the
    read finds the id, finds nothing, or fails.
    """

    @staticmethod
    def _busy_error() -> sqlite3.OperationalError:
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = 5  # type: ignore[attr-defined]
        return busy

    @pytest.mark.parametrize("contention", ["busy", "typed"])
    @pytest.mark.parametrize("outcome", ["present", "absent", "read-failed"])
    async def test_exactly_one_suppressed_read(
        self,
        store: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        contention: str,
        outcome: str,
    ) -> None:
        failure: Exception = (
            self._busy_error()
            if contention == "busy"
            else WriteContentionError(operation="create_thought", attempts=1)
        )

        async def _contended_create(
            self: SqliteEngravaCore, thought: ThoughtRecord, **kwargs: object
        ) -> NoReturn:
            raise failure

        gets: list[str] = []
        suppressed_during_get: list[bool] = []
        inside_suppression = [False]
        real_get = type(store).get_thought
        real_suppress = type(store).suppress_access_tracking

        @asynccontextmanager
        async def _spy_suppress(self: SqliteEngravaCore) -> AsyncIterator[None]:
            inside_suppression[0] = True
            try:
                async with real_suppress(self):
                    yield
            finally:
                inside_suppression[0] = False

        async def _counting_get(self: SqliteEngravaCore, thought_id: str) -> object:
            gets.append(thought_id)
            suppressed_during_get.append(inside_suppression[0])
            if outcome == "read-failed":
                msg = "the confirming read failed"
                raise RuntimeError(msg)
            return await real_get(self, thought_id)

        monkeypatch.setattr(type(store), "create_thought", _contended_create)
        monkeypatch.setattr(type(store), "suppress_access_tracking", _spy_suppress)
        monkeypatch.setattr(type(store), "get_thought", _counting_get)

        thought_id = "thought-alpha" if outcome == "present" else "thought-never-written"
        async with _client_for(store) as client:
            result = await client.call_tool(
                "store_thought",
                {
                    "essence": "contended store",
                    "content": "answered from one read",
                    "thought_id": thought_id,
                },
            )

        assert result.is_error is True
        assert gets == [thought_id]
        assert suppressed_during_get == [True]
        text = _error_text(result.content)
        assert "SQLite reported database contention" in text
        _assert_no_leak(text)
