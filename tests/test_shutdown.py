"""Shutdown when the store's own close does not end cleanly.

The tests make ``SqliteEngravaCore.close()`` raise
:class:`~engrava.ConnectionQuarantinedError` (the error the library raises when
the database worker does not answer), and block a real database worker so the
store's own close bound expires.  The store owns its connection on every launch
route (the ``engrava-yaml`` route, and the bare-database route that opens through
engrava's ``open_store``, each read-write and read-only), so its close is the whole
cleanup.  The server's shutdown path has to handle each: a quarantined store is
logged, not raised, and reported as a wedged worker so the process forces its own
exit; any other error from the close is raised; and a close that ends cleanly
releases the connection.

Observation is done on the real objects rather than on private state.  A spy
wraps ``aiosqlite.Connection.close`` and ``SqliteEngravaCore.close`` -- recording
when each runs and delegating to the genuine implementation unless a test
substitutes a behaviour -- so where a test leaves the close alone, "the
connection was closed" means the real close ran to completion.

**Guarding the guards.**  A test that exercises a bound must fail, not hang, when
the bound is gone.  Those tests run under an outer :func:`anyio.fail_after`, and
it is anyio's rather than ``asyncio.wait_for`` on purpose: in aiosqlite 0.22
``close`` awaits a second future in a ``finally`` block, which a single asyncio
cancellation does not interrupt, whereas anyio re-delivers its cancellation until
the scope exits.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import threading
from typing import TYPE_CHECKING

import aiosqlite
import anyio
import pytest
from engrava import ConnectionQuarantinedError, SqliteEngravaCore, open_read_only, open_store

from engrava_mcp import build_server, config
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR, resolve_store
from engrava_mcp.provider import READ_ONLY_ENV_VAR
from engrava_mcp.server import _FORCED_EXIT_CODE
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from pathlib import Path

#: Outer bound on the tests that exercise the close bound, so a regression that
#: removes it fails the test instead of hanging the suite.
GUARD_SECONDS = 3.0

#: The bound the tests substitute for the production one, short to keep the
#: suite quick.
SHORT_BOUND_SECONDS = 0.05

#: The reason the tests give a quarantined store, and look for in the log.
QUARANTINE_REASON = "the database worker did not answer the close"

CONNECTION_CLOSE = "connection.close"
STORE_CLOSE = "store.close"

#: The four ways the server opens its store.
ROUTES = ("bare-database", "bare-database-read-only", "engrava-yaml", "engrava-yaml-read-only")


class ShutdownRecorder:
    """Records the closes a shutdown performs, and lets a test change how they end.

    Attributes:
        events: ``"store.close"`` when the store's close finished (however it
            ended) and ``"connection.close"`` when a connection's close began,
            in the order they happened.
        completed_connection_closes: How many connection closes ran to completion.
        connections: Every connection opened through ``aiosqlite.connect`` while
            the recorder was installed.

    """

    def __init__(
        self,
        real_store_close: Callable[[SqliteEngravaCore], Awaitable[None]],
        real_connection_close: Callable[[aiosqlite.Connection], Awaitable[None]],
    ) -> None:
        self.events: list[str] = []
        self.completed_connection_closes = 0
        self.connections: list[aiosqlite.Connection] = []
        self._store_close = real_store_close
        self._connection_close = real_connection_close

    def store_close_raises(self, error: BaseException) -> None:
        """Make every store close raise ``error`` instead of closing.

        Args:
            error: The exception the store's close raises.

        """

        async def _raise(_store: SqliteEngravaCore) -> None:
            raise error

        self._store_close = _raise

    async def run_store_close(self, store: SqliteEngravaCore) -> None:
        """Run the store's close as currently configured, recording its end.

        Args:
            store: The store being closed.

        """
        try:
            await self._store_close(store)
        finally:
            self.events.append(STORE_CLOSE)

    async def run_connection_close(self, connection: aiosqlite.Connection) -> None:
        """Run a connection's close as currently configured, recording it.

        Args:
            connection: The connection being closed.

        """
        self.events.append(CONNECTION_CLOSE)
        await self._connection_close(connection)
        self.completed_connection_closes += 1


@pytest.fixture
async def recorder(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[ShutdownRecorder]:
    """Install the close spies, then close whatever a test leaves open.

    A test that makes the store's close raise leaves the real connection open, and
    an open aiosqlite connection keeps a non-daemon worker thread alive, so the
    teardown closes every connection this fixture saw, for real.

    Args:
        monkeypatch: Fixture used to install the spies.

    Yields:
        The recorder observing this test's closes.

    """
    real_connect = aiosqlite.connect
    real_connection_close = aiosqlite.Connection.close
    real_store_close = SqliteEngravaCore.close
    spy = ShutdownRecorder(real_store_close, real_connection_close)

    def _tracking_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
        connection = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        spy.connections.append(connection)
        return connection

    # Class attributes, so each is a plain function that receives the instance;
    # a bound method of the recorder would not.
    async def _spied_connection_close(connection: aiosqlite.Connection) -> None:
        await spy.run_connection_close(connection)

    async def _spied_store_close(store: SqliteEngravaCore) -> None:
        await spy.run_store_close(store)

    monkeypatch.setattr(aiosqlite, "connect", _tracking_connect)
    monkeypatch.setattr(aiosqlite.Connection, "close", _spied_connection_close)
    monkeypatch.setattr(SqliteEngravaCore, "close", _spied_store_close)
    try:
        yield spy
    finally:
        for connection in spy.connections:
            await real_connection_close(connection)


async def select_db_path_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, read_only: bool = False
) -> None:
    """Point store resolution at a bare database file (``ENGRAVA_DB_PATH``).

    A read-only launch needs the file to exist, so it is created first, before any
    spy is installed (a test lists this fixture's launch ahead of ``recorder``).

    Args:
        monkeypatch: Fixture used to set the environment.
        tmp_path: Directory the database file is created in.
        read_only: Whether the launch is read-only.

    """
    path = tmp_path / "shutdown.sqlite"
    if read_only:
        async with open_store(path):
            pass
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    else:
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(path))


async def select_yaml_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, read_only: bool = False
) -> None:
    """Point store resolution at an ``engrava.yaml`` (``ENGRAVA_MCP_CONFIG``).

    Args:
        monkeypatch: Fixture used to set the environment.
        tmp_path: Directory the config and database files are created in.
        read_only: Whether the launch is read-only (the database is created first).

    """
    path = tmp_path / "shutdown.sqlite"
    config_file = tmp_path / "engrava.yaml"
    config_file.write_text(f"database:\n  path: {path}\n", encoding="utf-8")
    if read_only:
        async with open_store(path):
            pass
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    else:
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))


@pytest.fixture(params=ROUTES)
async def launch_route(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> str:
    """Point store resolution at one of the four ways the server opens its store.

    A test that also uses ``recorder`` lists this fixture first, so a database a
    read-only route needs is created before the spies are installed.

    Args:
        request: Supplies the route name being exercised.
        monkeypatch: Fixture used to set the environment.
        tmp_path: Temporary directory for the database and config files.

    Returns:
        The name of the route the environment now selects.

    """
    route = str(request.param)
    read_only = route.endswith("read-only")
    if route.startswith("bare-database"):
        await select_db_path_launch(monkeypatch, tmp_path, read_only=read_only)
    else:
        await select_yaml_launch(monkeypatch, tmp_path, read_only=read_only)
    return route


def shorten_close_bound(monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """Shorten, at its source, the close bound the route's opener gives the store.

    The store instance does not exist before the real lifespan constructs it, so
    the bound is shortened where the opener takes it: the keyword-only default of
    the function the route calls, restored by ``monkeypatch`` when the test ends.

    Args:
        monkeypatch: Fixture used to patch the default.
        route: One of :data:`ROUTES`.

    """
    opener: Callable[..., object]
    if route == "engrava-yaml":
        opener = SqliteEngravaCore.from_config.__func__  # type: ignore[attr-defined]
    elif route.endswith("read-only"):
        opener = open_read_only.__wrapped__  # type: ignore[attr-defined]
    else:
        opener = open_store.__wrapped__  # type: ignore[attr-defined]
    monkeypatch.setitem(opener.__kwdefaults__, "close_timeout_seconds", SHORT_BOUND_SECONDS)  # type: ignore[arg-type]


async def serve_then_leave() -> None:
    """Build the server, connect a client, and leave the client's context.

    Leaving the context ends the server's lifespan, so an exception raised by the
    lifespan's teardown is seen from here.
    """
    server = build_server()
    async with connect_client(server) as client:
        await client.list_tools()


def shutdown_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Pick out what this package logged at WARNING or above since the last clear.

    Args:
        caplog: The log capture fixture.

    Returns:
        The matching records, oldest first.

    """
    return [
        record
        for record in caplog.records
        if record.name == config.logger.name and record.levelno >= logging.WARNING
    ]


@contextlib.contextmanager
def warnings_that_raise() -> Iterator[None]:
    """Make logging a warning through this package's logger raise, inside the block.

    Handlers and filters belong to the embedding application and can raise, so a
    warning the shutdown path logs is an operation that can itself fail.  The
    failure is injected as a logger filter, which runs inside the ``logger.warning``
    call.  Every warning raises, so none of the shutdown warnings gets through.

    Yields:
        Nothing; the filter is removed when the block ends.

    """

    def _raise(record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            msg = "the logging channel is broken"
            raise RuntimeError(msg)
        return True

    config.logger.addFilter(_raise)
    try:
        yield
    finally:
        config.logger.removeFilter(_raise)


class TestQuarantinedStoreAtShutdown:
    """A :class:`~engrava.ConnectionQuarantinedError` reported by the store's close is logged
    on a best-effort basis, not raised, and is reported as a wedged worker.

    The store owns its connection on every route, so the library raises that error
    from its own close only when its own bound on the physical close expired with
    the worker still not answering.  "Not raised" is true on every route; what the
    real ``server.py`` lifespan does with the reported wedge is force the exit, and
    ``test_the_real_lifespan_forces_exit`` patches ``os._exit`` for exactly that
    reason -- without it, this class would kill the test process.
    """

    async def test_the_real_lifespan_forces_exit(
        self,
        launch_route: str,
        recorder: ShutdownRecorder,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        recorder.store_close_raises(ConnectionQuarantinedError(QUARANTINE_REASON))
        exit_calls: list[int] = []
        monkeypatch.setattr(os, "_exit", exit_calls.append)

        await serve_then_leave()

        assert exit_calls == [_FORCED_EXIT_CODE], launch_route

    async def test_the_quarantine_reason_is_logged_once(
        self, launch_route: str, recorder: ShutdownRecorder, caplog: pytest.LogCaptureFixture
    ) -> None:
        recorder.store_close_raises(ConnectionQuarantinedError(QUARANTINE_REASON))
        with caplog.at_level(logging.WARNING, logger=config.logger.name):
            resolved = await resolve_store()
            caplog.clear()  # the launch's own startup warnings are not under test

            await resolved.aclose()

        records = shutdown_warnings(caplog)
        assert len(records) == 1, launch_route
        assert records[0].levelno == logging.WARNING
        assert QUARANTINE_REASON in records[0].getMessage()
        assert "quarantined" in records[0].getMessage()

    async def test_aclose_reports_a_wedge(
        self, launch_route: str, recorder: ShutdownRecorder
    ) -> None:
        # The store owns its connection, so store.close() applies its own internal
        # bound to the very same worker -- verified at the library's own source,
        # the only way close() raises ConnectionQuarantinedError from within
        # itself is that bound expiring with the physical close still not done.
        # A quarantine reported here is therefore always a wedge, never a benign
        # one, and must be reported True so server.py's lifespan can act on it.
        recorder.store_close_raises(ConnectionQuarantinedError(QUARANTINE_REASON))
        resolved = await resolve_store()

        assert await resolved.aclose() is True, launch_route


class TestOtherFailuresAreNotSwallowed:
    """An error from the store's close other than a quarantine is raised, not logged away."""

    async def test_another_error_from_the_store_propagates(
        self, launch_route: str, recorder: ShutdownRecorder, caplog: pytest.LogCaptureFixture
    ) -> None:
        recorder.store_close_raises(RuntimeError("the disk went away"))
        with caplog.at_level(logging.WARNING, logger=config.logger.name):
            resolved = await resolve_store()
            caplog.clear()

            with pytest.raises(RuntimeError, match="the disk went away"):
                await resolved.aclose()

        # It is not reported as a quarantine either.
        assert shutdown_warnings(caplog) == [], launch_route


class TestOrdinaryShutdown:
    """A store that closes normally releases its connection, reports no wedge, logs no warning."""

    async def test_the_store_closes_its_connection_and_no_warning_is_logged(
        self,
        launch_route: str,
        recorder: ShutdownRecorder,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=config.logger.name):
            resolved = await resolve_store()
            caplog.clear()

            wedged = await resolved.aclose()

        assert wedged is False, launch_route
        assert shutdown_warnings(caplog) == []
        # The store's close is the one that closes its connection, so the
        # connection close begins inside it and the store's close finishes after.
        assert recorder.events == [CONNECTION_CLOSE, STORE_CLOSE]
        assert recorder.completed_connection_closes == 1


class TestAWedgedWorkerIsReportedByTheStoresOwnBound:
    """A real database worker that never answers makes ``aclose`` return once the bound expires."""

    async def test_aclose_reports_a_wedge_on_every_route(
        self,
        launch_route: str,
        recorder: ShutdownRecorder,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # `wedged` below is `True` only because a worker is genuinely, not
        # simulated, blocked when the store's bound expires.  The bound is the
        # store's own close_timeout_seconds, patched short directly on the resolved
        # instance (close() reads it fresh on every call).  The worker is blocked
        # with a SQL function that waits until the test releases it.
        threads_before = set(threading.enumerate())
        with caplog.at_level(logging.WARNING, logger=config.logger.name):
            resolved = await resolve_store()
            caplog.clear()
            inner = getattr(resolved.store, "_inner", resolved.store)
            monkeypatch.setattr(inner, "_close_timeout_seconds", SHORT_BOUND_SECONDS)
            (connection,) = recorder.connections
            (worker,) = set(threading.enumerate()) - threads_before
            wedged_signal = threading.Event()
            release = threading.Event()

            def _block() -> int:
                wedged_signal.set()
                release.wait()
                return 1

            await connection.create_function("block_worker", 0, _block)
            blocker = asyncio.ensure_future(connection.execute("SELECT block_worker()"))
            try:
                assert await asyncio.to_thread(wedged_signal.wait, GUARD_SECONDS)

                with anyio.fail_after(GUARD_SECONDS):
                    wedged = await resolved.aclose()
            finally:
                # Let the worker finish and drain its queue, and wait for it to
                # exit, while the loop is still alive to receive its callbacks;
                # a worker that outlives the loop can raise on its last one.
                release.set()
                await blocker
                await asyncio.to_thread(worker.join, GUARD_SECONDS)

        assert wedged is True, launch_route
        records = shutdown_warnings(caplog)
        assert len(records) == 1
        assert "quarantined" in records[0].getMessage()
        assert "did not complete within" in records[0].getMessage()


class TestWarningsAreBestEffort:
    """A shutdown warning that raises while being emitted does not change how shutdown ends."""

    async def test_a_quarantined_store_still_leaves_cleanly_when_the_log_call_fails(
        self, launch_route: str, recorder: ShutdownRecorder
    ) -> None:
        recorder.store_close_raises(ConnectionQuarantinedError(QUARANTINE_REASON))
        resolved = await resolve_store()

        with warnings_that_raise():
            wedged = await resolved.aclose()

        assert wedged is True, launch_route
        assert recorder.events[0] == STORE_CLOSE, launch_route


class TestForcedExitOnAWedgedShutdown:
    """A close that genuinely hits its bound forces the real server process to exit."""

    async def test_the_real_lifespan_forces_exit_on_a_genuinely_wedged_worker(
        self,
        launch_route: str,
        recorder: ShutdownRecorder,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # Same genuine wedge as TestAWedgedWorkerIsReportedByTheStoresOwnBound (a
        # real aiosqlite worker thread blocked in a SQL function, released and
        # joined in the ``finally``), but driven through the real ``server.py``
        # lifespan via ``build_server`` + ``connect_client`` rather than a direct
        # ``ResolvedStore.aclose()`` call, so what is proven is the actual server
        # process's own teardown deciding to force an exit -- not just that
        # ``aclose`` reports the fact correctly in isolation.
        #
        # ``os._exit`` is patched to a recorder rather than actually run: it is
        # the one line this design leaves untested by construction (see
        # ``_forced_exit_is_warranted``'s docstring in server.py), and a real call
        # would kill this test process along with the rest of the suite.
        # Everything upstream of that call -- the genuinely wedged worker, the
        # real lifespan teardown, and the decision to force an exit -- is
        # exercised for real, on each of the four routes.
        shorten_close_bound(monkeypatch, launch_route)
        exit_calls: list[int] = []
        monkeypatch.setattr(os, "_exit", exit_calls.append)
        threads_before = set(threading.enumerate())

        wedged = threading.Event()
        release = threading.Event()

        def _block() -> int:
            wedged.set()
            release.wait()
            return 1

        # Set once the connection and worker are known, below; `None` here only
        # covers a `finally` reached before either is (an early failure to even
        # connect, which the assertions below would fail on anyway).
        blocker = None
        worker = None
        with caplog.at_level(logging.WARNING, logger=config.logger.name):
            server = build_server()
            try:
                with anyio.fail_after(GUARD_SECONDS):
                    async with connect_client(server) as client:
                        await client.list_tools()
                        caplog.clear()  # the launch's own startup warnings are not under test
                        (connection,) = recorder.connections
                        (worker,) = set(threading.enumerate()) - threads_before
                        await connection.create_function("block_worker", 0, _block)
                        blocker = asyncio.ensure_future(connection.execute("SELECT block_worker()"))
                        assert await asyncio.to_thread(wedged.wait, GUARD_SECONDS)
                        # Leaving this block runs the real lifespan's `finally`:
                        # store.close() hits the (patched, short) bound with the
                        # worker still blocked, and the exit decision fires.
            finally:
                release.set()
                if blocker is not None:
                    await blocker
                if worker is not None:
                    await asyncio.to_thread(worker.join, GUARD_SECONDS)

        assert exit_calls == [_FORCED_EXIT_CODE], launch_route
        records = shutdown_warnings(caplog)
        assert any("quarantined" in record.getMessage() for record in records)
        assert any("Forcing exit" in record.getMessage() for record in records)
