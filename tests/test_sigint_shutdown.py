"""A first SIGINT closes the store once and ends the process; a second ends it at once.

The stdio transport's stdin reader runs its blocking read on a worker thread
that anyio does not interrupt while it is in flight, so a SIGINT left to
Python's default disposition leaves the process alive, answering nothing,
until stdin closes.  ``main()`` installs one plain ``signal.signal`` handler
(:func:`~engrava_mcp.server._on_sigint`).  It counts the SIGINTs it receives
and reads the store the lifespan has recorded
(:data:`~engrava_mcp.server._sigint_state`):

* second or later SIGINT: exit 130 at once;
* no store recorded yet (``resolve_store`` is running, or has returned and
  the record is not yet assigned): exit 130 at once, no close attempted;
* the store's close already claimed (by an earlier SIGINT, or by ordinary
  shutdown, which is closing it): exit 130 at once;
* otherwise, the first SIGINT: the bounded close runs once on the event
  loop and the process exits 130 when it finishes or its bound expires.

Python runs a plain handler in the main thread between bytecodes, so it runs
even while the event loop is blocked inside a synchronous step of store
resolution.  Embedding applications that call ``build_server()`` without
``main()`` get no handler.

The in-process classes pin each decision and the lifespan's bookkeeping.  The
subprocess classes deliver real signals and observe the exit status, the
order of close and exit, and the state of the database file.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import queue
import signal
import sqlite3
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, NamedTuple

import anyio
import pytest

import engrava_mcp.server as server_module
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR, ResolvedStore, resolve_store
from engrava_mcp.errors import StoreNotReadyError
from engrava_mcp.provider import StoreProvider
from engrava_mcp.redaction import PathRedactor, redacting_log_records
from tests.test_shutdown import (
    CONNECTION_CLOSE,
    STORE_CLOSE,
    ShutdownRecorder,
    recorder,  # noqa: F401 - fixture, requested by name in a test below
    warnings_that_raise,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence
    from pathlib import Path
    from typing import IO


#: Outer bound on every test here, so a regression that reintroduces a hang
#: fails the test instead of hanging the suite.
GUARD_SECONDS = 15.0

#: The bound a prompt exit must land inside, measured from the signal to the
#: process ending.  Well under how long the stdin reader can block, loose
#: enough not to flake on a loaded host.
EXIT_BOUND_SECONDS = 5.0

#: Exit status of a process a SIGINT ended: 128 plus the signal number.
SIGINT_EXIT_STATUS = 130

#: One client identity, reused for every handshake below.
_CLIENT_INFO = {"name": "sigint-shutdown-test", "version": "1.0"}

#: A protocol revision the handshake accepts.  Written as a literal rather
#: than imported from the ``mcp`` SDK's own registry: that pulls in
#: ``mcp_types`` as a direct import, a distribution this package depends on
#: only transitively through ``mcp``, which the dependency-declaration guard
#: (test_declared_dependencies.py) rejects.
_PROTOCOL_VERSION = "2025-06-18"

#: Printed to stderr by the blocking configuration load below, just before it
#: blocks.
_BLOCKING_MARKER = "blocking-config-load"

#: Printed to stderr by the scripts that watch for the lifespan's
#: ``read-only mode`` record, the moment that record is logged.
_READ_ONLY_MARKER = "read-only-record-logged"

#: Launches the real ``main()`` on the ``ENGRAVA_MCP_CONFIG`` route with a
#: configuration load that blocks the whole process synchronously, the way a
#: slow provider or vector-extension load does: no ``await`` is reached while
#: it sleeps, so the event loop cannot run anything.  A close attempt is
#: recorded in the evidence file named by ``WS_EVIDENCE``.
_BLOCKED_RESOLUTION_SCRIPT = f"""
import os
import sys
import time
import engrava_mcp.config as config_module
import engrava_mcp.server as server_module

def _record(text):
    with open(os.environ["WS_EVIDENCE"], "a") as handle:
        handle.write(text + "\\n")

def _blocking_load_config(path):
    print({_BLOCKING_MARKER!r}, file=sys.stderr, flush=True)
    time.sleep(60)

_real_aclose = config_module.ResolvedStore.aclose

async def _recording_aclose(self):
    _record("close-called")
    return await _real_aclose(self)

config_module.load_config = _blocking_load_config
config_module.ResolvedStore.aclose = _recording_aclose
server_module.main()
"""

#: Launches the real ``main()`` with a store whose close is recorded in the
#: evidence file named by ``WS_EVIDENCE``, and with every ``os._exit`` call
#: recorded just before it happens.  ``WS_CLOSE_MODE`` is ``completes`` (the
#: close finishes), ``wedges`` (the close never returns) or ``slow`` (the
#: close finishes after 0.8 s).  The lifespan's ``read-only mode: %s`` record,
#: matched exactly, prints the marker the test waits for before it signals.
#: Optional hooks place a SIGINT, sent by the process to itself:
#:
#: * ``WS_SIGNAL_AT_STORE=before``: just before the lifespan assigns the
#:   store record, that is after ``resolve_store`` returned;
#: * ``WS_SIGNAL_AT_STORE=after``: right after that assignment;
#: * ``WS_SIGNAL_IN_HANDLER``: the handler's first count of a SIGINT sends a
#:   second SIGINT, which Python runs inside the running handler.
#:
#: ``WS_ACK_SIGINT`` records ``sigint-handled`` after each SIGINT the handler
#: returns from.
_RECORDED_CLOSE_SCRIPT = f"""
import itertools
import logging
import os
import signal
import sys
import anyio
import engrava_mcp.server as server_module
from engrava_mcp.config import ResolvedStore
from engrava_mcp.config import _resolve_route as _real_resolve_route

def _record(text):
    with open(os.environ["WS_EVIDENCE"], "a") as handle:
        handle.write(text + "\\n")

async def _resolve_store_with_recorded_close(**kwargs):
    real = await _real_resolve_route(**kwargs)

    async def _closer():
        mode = os.environ["WS_CLOSE_MODE"]
        _record("close-start")
        if mode == "wedges":
            await anyio.sleep(60)
        if mode == "slow":
            await anyio.sleep(0.8)
        result = await real.aclose()
        _record("close-done")
        return result

    return ResolvedStore(store=real.store, _closer=_closer)

class _ReadOnlyRecordWatcher(logging.Handler):
    def emit(self, record):
        if record.getMessage().startswith("read-only mode: "):
            print({_READ_ONLY_MARKER!r}, file=sys.stderr, flush=True)

_real_exit = os._exit

def _recording_exit(code):
    _record("exit " + str(code))
    _real_exit(code)

_signal_at_store = os.environ.get("WS_SIGNAL_AT_STORE")
if _signal_at_store:
    def _get_store(self):
        return self.__dict__.get("_store")

    def _set_store(self, value):
        if value is None:
            self.__dict__["_store"] = None
            return
        if _signal_at_store == "before":
            os.kill(os.getpid(), signal.SIGINT)
            _record("handler-returned")
        self.__dict__["_store"] = value
        if _signal_at_store == "after":
            os.kill(os.getpid(), signal.SIGINT)

    server_module._SigintState.store = property(_get_store, _set_store)

if os.environ.get("WS_SIGNAL_IN_HANDLER"):
    class _NestingCounter:
        def __init__(self):
            self.n = 0

        def __iter__(self):
            return self

        def __next__(self):
            n = self.n
            self.n += 1
            if n == 0:
                os.kill(os.getpid(), signal.SIGINT)
            return n

    _real_reset = server_module._SigintState.reset

    def _reset_with_nesting_counter(self):
        _real_reset(self)
        self.signals = _NestingCounter()

    server_module._SigintState.reset = _reset_with_nesting_counter

if os.environ.get("WS_ACK_SIGINT"):
    _real_on_sigint = server_module._on_sigint

    def _acknowledging_on_sigint(signum, frame):
        _real_on_sigint(signum, frame)
        _record("sigint-handled")

    server_module._on_sigint = _acknowledging_on_sigint

server_module.logger.setLevel(logging.INFO)
server_module.logger.addHandler(_ReadOnlyRecordWatcher())
server_module._resolve_route = _resolve_store_with_recorded_close
os._exit = _recording_exit
server_module.main()
"""

#: Launches the real ``main()`` against a real store whose aiosqlite worker
#: thread is blocked inside a SQL function that waits on a ``threading.Event``
#: nothing sets, with the store's close bound shortened to 0.3 s (the default of
#: the ``open_store`` opener the route calls).  The real ``Connection.close``
#: queues behind that query and never runs, so a close hits its bound on a
#: worker that never answers.  The query starts when the
#: lifespan logs its ``read-only mode: %s`` record, which also prints the
#: marker the test waits for, and the function records ``worker-blocked`` when
#: it is entered.  Entry into the real ``ResolvedStore.aclose`` is recorded as
#: ``close-start`` and its returned bound-hit flag as ``close-result``.  Every
#: ``os._exit`` is recorded in the file named by ``WS_EVIDENCE`` just before it
#: happens.
_BLOCKED_WORKER_SCRIPT = f"""
import asyncio
import logging
import os
import sys
import threading
import aiosqlite
import engrava
import engrava_mcp.config as config_module
import engrava_mcp.server as server_module

def _record(text):
    with open(os.environ["WS_EVIDENCE"], "a") as handle:
        handle.write(text + "\\n")

_blocked_background = []
_connections = []
engrava.open_store.__wrapped__.__kwdefaults__["close_timeout_seconds"] = 0.3
_real_connect = aiosqlite.connect

def _tracking_connect(*args, **kwargs):
    connection = _real_connect(*args, **kwargs)
    _connections.append(connection)
    return connection

aiosqlite.connect = _tracking_connect

async def _run_blocking_query():
    def _block_forever():
        _record("worker-blocked")
        threading.Event().wait()
        return 0

    await _connections[0].create_function("ws_block", 0, _block_forever)
    await _connections[0].execute("SELECT ws_block()")

def _block_the_worker():
    # The query runs on the connection's own worker thread and never returns,
    # so the real Connection.close queued behind it cannot run.
    _blocked_background.append(asyncio.get_running_loop().create_task(_run_blocking_query()))

_real_aclose = config_module.ResolvedStore.aclose

async def _recording_aclose(self):
    _record("close-start")
    result = await _real_aclose(self)
    _record("close-result " + str(result))
    return result

config_module.ResolvedStore.aclose = _recording_aclose

class _ReadOnlyRecordWatcher(logging.Handler):
    def emit(self, record):
        if record.getMessage().startswith("read-only mode: "):
            print({_READ_ONLY_MARKER!r}, file=sys.stderr, flush=True)
            _block_the_worker()

_real_exit = os._exit

def _recording_exit(code):
    _record("exit " + str(code))
    _real_exit(code)

os._exit = _recording_exit
server_module.logger.setLevel(logging.INFO)
server_module.logger.addHandler(_ReadOnlyRecordWatcher())
server_module.main()
"""

#: Runs ``main()`` against an empty stdin, so the server ends normally, with
#: its own SIGINT disposition installed beforehand, and reports whether it was
#: put back.
_RESTORE_SCRIPT = """
import signal
import engrava_mcp.server as server_module

def previous_disposition(signum, frame):
    pass

signal.signal(signal.SIGINT, previous_disposition)
server_module.main()
restored = signal.getsignal(signal.SIGINT) is previous_disposition
print("restored" if restored else "not-restored")
"""


def select_db_path_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point store resolution at a bare database file (``ENGRAVA_DB_PATH``).

    Args:
        monkeypatch: Fixture used to set the environment.
        tmp_path: Directory the database file is created in.

    """
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "sigint.sqlite"))


@pytest.fixture
def fresh_sigint_state(monkeypatch: pytest.MonkeyPatch) -> server_module._SigintState:
    """Replace the module's SIGINT state with a new one for the duration of a test."""
    state = server_module._SigintState()
    monkeypatch.setattr(server_module, "_sigint_state", state)
    return state


@pytest.fixture
def recorded_exits(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record ``os._exit`` calls instead of ending the test process."""
    calls: list[int] = []
    monkeypatch.setattr(os, "_exit", calls.append)
    return calls


class _RecordingLoop:
    """Stand in for the event loop: records what the handler hands it."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def call_soon_threadsafe(self, callback: object, *args: object) -> None:
        self.calls.append((callback, *args))


class TestOnSigintHandler:
    """``_on_sigint``: the second SIGINT, no store, or a claimed close exit at once."""

    def test_with_no_store_recorded_it_exits_at_once(
        self, fresh_sigint_state: server_module._SigintState, recorded_exits: list[int]
    ) -> None:
        server_module._on_sigint(signal.SIGINT, None)

        assert recorded_exits == [SIGINT_EXIT_STATUS]

    def test_the_first_sigint_with_a_store_hands_the_close_to_the_loop(
        self, fresh_sigint_state: server_module._SigintState, recorded_exits: list[int]
    ) -> None:
        loop = _RecordingLoop()
        provider, resolved = StoreProvider(), object()
        fresh_sigint_state.store = (loop, provider, resolved)  # type: ignore[assignment]

        server_module._on_sigint(signal.SIGINT, None)

        assert recorded_exits == []
        assert loop.calls == [(fresh_sigint_state.start_close, loop, provider, resolved)]

    def test_the_second_sigint_exits_at_once_and_starts_no_second_close(
        self, fresh_sigint_state: server_module._SigintState, recorded_exits: list[int]
    ) -> None:
        loop = _RecordingLoop()
        fresh_sigint_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]

        server_module._on_sigint(signal.SIGINT, None)
        server_module._on_sigint(signal.SIGINT, None)

        assert recorded_exits == [SIGINT_EXIT_STATUS]
        assert len(loop.calls) == 1

    def test_a_sigint_after_an_earlier_one_exits_even_with_the_close_unclaimed(
        self, fresh_sigint_state: server_module._SigintState, recorded_exits: list[int]
    ) -> None:
        loop = _RecordingLoop()
        fresh_sigint_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]
        next(fresh_sigint_state.signals)  # an earlier SIGINT already counted

        server_module._on_sigint(signal.SIGINT, None)

        assert recorded_exits == [SIGINT_EXIT_STATUS]
        assert loop.calls == []

    def test_a_third_sigint_exits_too(
        self, fresh_sigint_state: server_module._SigintState, recorded_exits: list[int]
    ) -> None:
        fresh_sigint_state.store = (_RecordingLoop(), StoreProvider(), object())  # type: ignore[assignment]

        for _ in range(3):
            server_module._on_sigint(signal.SIGINT, None)

        assert recorded_exits == [SIGINT_EXIT_STATUS, SIGINT_EXIT_STATUS]

    def test_a_close_claimed_by_ordinary_shutdown_makes_the_first_sigint_exit_at_once(
        self, fresh_sigint_state: server_module._SigintState, recorded_exits: list[int]
    ) -> None:
        loop = _RecordingLoop()
        fresh_sigint_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]
        assert next(fresh_sigint_state.closes) == 0  # what ordinary shutdown does

        server_module._on_sigint(signal.SIGINT, None)

        assert recorded_exits == [SIGINT_EXIT_STATUS]
        assert loop.calls == []

    def test_reset_clears_the_counters_and_the_store(
        self, fresh_sigint_state: server_module._SigintState
    ) -> None:
        fresh_sigint_state.store = (_RecordingLoop(), StoreProvider(), object())  # type: ignore[assignment]
        next(fresh_sigint_state.signals)
        next(fresh_sigint_state.closes)

        fresh_sigint_state.reset()

        assert fresh_sigint_state.store is None
        assert next(fresh_sigint_state.signals) == 0
        assert next(fresh_sigint_state.closes) == 0
        assert fresh_sigint_state.close_task is None

    async def test_the_handed_over_close_clears_the_provider_closes_the_store_and_exits(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        resolved = await resolve_store()
        events: list[str] = []

        async def _closer() -> bool:
            events.append("close")
            return await resolved.aclose()

        recorded = ResolvedStore(store=resolved.store, _closer=_closer)
        provider = StoreProvider()
        provider.set(resolved.store)
        exited = anyio.Event()

        def _record_exit(code: int) -> None:
            events.append(f"exit {code}")
            exited.set()

        monkeypatch.setattr(os, "_exit", _record_exit)
        state = server_module._SigintState()
        monkeypatch.setattr(server_module, "_sigint_state", state)
        state.store = (asyncio.get_running_loop(), provider, recorded)

        server_module._on_sigint(signal.SIGINT, None)
        with anyio.fail_after(GUARD_SECONDS):
            await exited.wait()

        assert events == ["close", f"exit {SIGINT_EXIT_STATUS}"]
        assert state.close_task is not None
        with pytest.raises(StoreNotReadyError):
            provider.require_read()


class TestShutdownOnSigintUnit:
    """``_shutdown_on_sigint`` in isolation: no real signal, no subprocess."""

    async def test_it_clears_the_provider_closes_the_store_and_exits(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        recorder: ShutdownRecorder,  # noqa: F811 - the imported fixture
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        resolved = await resolve_store()
        provider = StoreProvider()
        provider.set(resolved.store)
        monkeypatch.setattr(os, "_exit", lambda code: recorder.events.append(f"exit {code}"))

        await server_module._shutdown_on_sigint(provider, resolved)

        # The store was closed, and with it the connection it owns, and the close
        # was complete before the exit callback ran.
        assert recorder.events == [CONNECTION_CLOSE, STORE_CLOSE, f"exit {SIGINT_EXIT_STATUS}"]
        assert recorder.completed_connection_closes == 1
        with pytest.raises(StoreNotReadyError):
            provider.require_read()

    async def test_it_still_exits_when_the_close_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        real_resolved = await resolve_store()
        try:

            async def _raising_closer() -> bool:
                msg = "the disk went away"
                raise RuntimeError(msg)

            raising_resolved = ResolvedStore(store=real_resolved.store, _closer=_raising_closer)
            provider = StoreProvider()
            provider.set(real_resolved.store)
            exit_calls: list[int] = []
            monkeypatch.setattr(os, "_exit", exit_calls.append)

            with caplog.at_level(logging.WARNING, logger=server_module.logger.name):
                await server_module._shutdown_on_sigint(provider, raising_resolved)

            assert exit_calls == [server_module._SIGINT_EXIT_CODE]
            warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
            assert any("SIGINT" in r.getMessage() for r in warnings)
            # The provider was still cleared before the close was attempted.
            with pytest.raises(StoreNotReadyError):
                provider.require_read()
        finally:
            # The fake closer never touched the real connection; close it for
            # real so no worker thread outlives this test.
            await real_resolved.aclose()

    @pytest.mark.parametrize("debug", [False, True])
    async def test_the_close_failure_traceback_names_the_path_only_with_debug_on(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, debug: bool
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        if debug:
            monkeypatch.setenv("ENGRAVA_MCP_DEBUG", "1")
        else:
            monkeypatch.delenv("ENGRAVA_MCP_DEBUG", raising=False)
        secret = os.environ[DB_PATH_ENV_VAR]
        redactor = PathRedactor()
        real_resolved = await resolve_store(redactor=redactor)
        written = io.StringIO()
        handler = logging.StreamHandler(written)
        handler.setLevel(logging.WARNING)
        logging.getLogger().addHandler(handler)
        try:

            async def _raising_closer() -> bool:
                raise PermissionError(13, "Permission denied", secret)

            raising_resolved = ResolvedStore(store=real_resolved.store, _closer=_raising_closer)
            provider = StoreProvider()
            provider.set(real_resolved.store)
            monkeypatch.setattr(os, "_exit", lambda _code: None)

            with redacting_log_records(redactor):
                await server_module._shutdown_on_sigint(provider, raising_resolved)
        finally:
            logging.getLogger().removeHandler(handler)
            await real_resolved.aclose()

        text = written.getvalue()
        assert "PermissionError" in text
        assert (secret in text) is debug

    async def test_it_still_exits_when_the_close_raises_and_so_does_the_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        real_resolved = await resolve_store()
        try:

            async def _raising_closer() -> bool:
                msg = "the disk went away"
                raise RuntimeError(msg)

            raising_resolved = ResolvedStore(store=real_resolved.store, _closer=_raising_closer)
            provider = StoreProvider()
            provider.set(real_resolved.store)
            exit_calls: list[int] = []
            monkeypatch.setattr(os, "_exit", exit_calls.append)

            # Combines the failing close above with a logging handler that
            # itself raises -- the embedding application's own logging
            # configuration is not this function's to trust, so the exit
            # below must still run even when reporting the close failure
            # itself raises.
            with warnings_that_raise():
                await server_module._shutdown_on_sigint(provider, raising_resolved)

            assert exit_calls == [server_module._SIGINT_EXIT_CODE]
        finally:
            await real_resolved.aclose()


class TestLifespanRecordsTheStore:
    """A server built with ``handle_sigint=True`` records its store and claims the close."""

    async def test_the_store_is_recorded_once_resolved_and_teardown_claims_the_close(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fresh_sigint_state: server_module._SigintState,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        server = server_module.build_server(handle_sigint=True)
        lifespan = server.settings.lifespan
        assert lifespan is not None, "the built server must carry a lifespan"
        assert fresh_sigint_state.store is None

        async with lifespan(server):
            recorded = fresh_sigint_state.store
            assert recorded is not None
            assert recorded[0] is asyncio.get_running_loop()

        # Ordinary teardown claimed the close (the first claim, 0).
        assert next(fresh_sigint_state.closes) == 1

    async def test_ordinary_teardown_closes_the_store_when_no_sigint_claimed_it(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fresh_sigint_state: server_module._SigintState,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        real = await resolve_store()
        closes: list[str] = []

        async def _closer() -> bool:
            closes.append("close")
            return await real.aclose()

        async def _resolve(**_kwargs: object) -> ResolvedStore:
            return ResolvedStore(store=real.store, _closer=_closer)

        monkeypatch.setattr(server_module, "_resolve_route", _resolve)
        server = server_module.build_server(handle_sigint=True)
        lifespan = server.settings.lifespan
        assert lifespan is not None, "the built server must carry a lifespan"

        async with lifespan(server):
            pass

        assert closes == ["close"]

    async def test_a_close_claimed_by_a_sigint_is_left_to_the_sigint_close(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fresh_sigint_state: server_module._SigintState,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        real = await resolve_store()
        closes: list[str] = []
        waits: list[str] = []

        async def _closer() -> bool:
            closes.append("close")
            return await real.aclose()

        async def _resolve(**_kwargs: object) -> ResolvedStore:
            return ResolvedStore(store=real.store, _closer=_closer)

        async def _recorded_sleep_forever() -> None:
            # Stands in for the wait that the SIGINT close ends by exiting.
            waits.append("waiting")

        monkeypatch.setattr(server_module, "_resolve_route", _resolve)
        monkeypatch.setattr(anyio, "sleep_forever", _recorded_sleep_forever)
        server = server_module.build_server(handle_sigint=True)
        lifespan = server.settings.lifespan
        assert lifespan is not None, "the built server must carry a lifespan"

        async with lifespan(server):
            assert next(fresh_sigint_state.closes) == 0  # what the handler claims

        assert waits == ["waiting"]
        # The stand-in wait returned, so the store is closed here only so that
        # no worker thread outlives the test.
        assert closes == ["close"]

    async def test_the_default_touches_neither_the_state_nor_the_handler(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fresh_sigint_state: server_module._SigintState,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        baseline = signal.getsignal(signal.SIGINT)
        server = server_module.build_server()
        lifespan = server.settings.lifespan
        assert lifespan is not None, "the built server must carry a lifespan"

        async with lifespan(server):
            assert fresh_sigint_state.store is None
            assert signal.getsignal(signal.SIGINT) is baseline

        assert fresh_sigint_state.store is None
        assert next(fresh_sigint_state.closes) == 0
        assert signal.getsignal(signal.SIGINT) is baseline

    def test_the_default_runs_in_a_worker_thread(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Builds and enters a server from a worker thread, not the main one.

        The default installs no handler, and ``signal.signal`` raises outside
        the main thread, so this pins that an embedding application can build
        a server there.  A plain ``def``: the work under test happens on a
        background thread's own event loop, not this test's.
        """
        select_db_path_launch(monkeypatch, tmp_path)
        errors: list[BaseException] = []

        def _build_and_enter_in_a_fresh_loop() -> None:
            async def _run() -> None:
                server = server_module.build_server()
                lifespan = server.settings.lifespan
                assert lifespan is not None, "the built server must carry a lifespan"
                async with lifespan(server):
                    pass

            try:
                anyio.run(_run)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the main thread below
                errors.append(exc)

        thread = threading.Thread(target=_build_and_enter_in_a_fresh_loop)
        thread.start()
        thread.join(GUARD_SECONDS)
        assert not thread.is_alive(), "the worker thread did not finish in time"
        if errors:
            raise errors[0]


class TestMainInstallsAndRestoresTheHandler:
    """``main`` installs :func:`_on_sigint` before the server runs, once its arguments are read.

    It restores what it replaced, once.
    """

    def _record_signal_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, object]]:
        installed: list[tuple[int, object]] = []

        def _fake_signal(signalnum: int, handler: object) -> object:
            installed.append((signalnum, handler))
            return previous_disposition

        monkeypatch.setattr(signal, "signal", _fake_signal)
        monkeypatch.setattr(server_module, "warn_if_engrava_out_of_range", lambda: None)
        return installed

    def test_the_handler_is_installed_before_the_server_runs_and_the_previous_one_restored(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fresh_sigint_state: server_module._SigintState,
    ) -> None:
        installed = self._record_signal_calls(monkeypatch)
        next(fresh_sigint_state.signals)  # a count left by an earlier launch
        at_run: list[tuple[list[tuple[int, object]], int]] = []
        build_calls: list[bool] = []

        class _FakeServer:
            def __init__(self, *, handle_sigint: bool = False, log_redactor: object = None) -> None:
                del log_redactor
                build_calls.append(handle_sigint)

            def run(self) -> None:
                at_run.append((list(installed), next(fresh_sigint_state.signals)))

        monkeypatch.setattr(server_module, "build_server", _FakeServer)

        server_module.main()

        assert installed == [
            (signal.SIGINT, server_module._on_sigint),
            (signal.SIGINT, previous_disposition),
        ]
        # Before the server runs: the handler is in, the previous disposition
        # is not yet restored, and the counter starts again from zero.
        assert at_run == [([(signal.SIGINT, server_module._on_sigint)], 0)]
        assert build_calls == [True]

    def test_the_previous_disposition_is_restored_once_when_the_server_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        installed = self._record_signal_calls(monkeypatch)

        class _RaisingServer:
            def __init__(self, *, handle_sigint: bool = False, log_redactor: object = None) -> None:
                del handle_sigint, log_redactor

            def run(self) -> None:
                msg = "the server failed"
                raise RuntimeError(msg)

        monkeypatch.setattr(server_module, "build_server", _RaisingServer)

        with pytest.raises(RuntimeError, match="the server failed"):
            server_module.main()

        assert installed == [
            (signal.SIGINT, server_module._on_sigint),
            (signal.SIGINT, previous_disposition),
        ]


def previous_disposition(_signum: int, _frame: object) -> None:
    """Stand in for the SIGINT disposition found before ``main`` installs its own."""


def _server_env(db_path: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build the environment for a fresh, read-write server subprocess.

    Args:
        db_path: SQLite path the subprocess resolves its store from.
        extra: Variables set last, overriding everything else.

    Returns:
        The current environment, overridden to launch against ``db_path`` in
        read-write mode with no ``engrava.yaml`` config route selected, then
        updated with ``extra``.

    """
    env = dict(os.environ)
    env["ENGRAVA_DB_PATH"] = str(db_path)
    env.pop("ENGRAVA_MCP_READ_ONLY", None)
    env.pop("ENGRAVA_MCP_CONFIG", None)
    env.update(extra or {})
    return env


#: How often the polling loops below re-check a `queue.Queue`, a process's
#: exit status, or an evidence file.  They poll from this event loop instead of
#: wrapping a blocking call in `anyio.to_thread.run_sync`, so none of them
#: depends on anyio's worker-thread pool.
_POLL_INTERVAL_SECONDS = 0.02


class _LineReader:
    """Continuously drains a subprocess's blocking byte stream into lines.

    A background thread reads for as long as the stream stays open, so the
    underlying pipe is never left unread between calls -- the usual way an
    unread pipe can make the writer on the other end block once its kernel
    buffer fills. A subprocess test that only reads part of what its process
    writes, then waits on the process itself, risks timing exactly that
    blocked write instead of the signal handling it means to measure; reading
    continuously, from the moment the process exists, removes the risk
    regardless of which stream a given test happens to care about.
    """

    def __init__(self, stream: IO[bytes]) -> None:
        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        self._thread.start()

    def _drain(self, stream: IO[bytes]) -> None:
        try:
            for line in stream:
                self._queue.put(line)
        finally:
            self._queue.put(None)

    async def read_line(self, *, bound_seconds: float) -> bytes:
        """Return the next line, without its trailing newline.

        Args:
            bound_seconds: Seconds to wait for a line before giving up.

        Raises:
            EOFError: The stream ended before a line arrived.
            TimeoutError: No line arrived within ``bound_seconds``.

        """
        deadline = anyio.current_time() + bound_seconds
        while True:
            try:
                line = self._queue.get_nowait()
            except queue.Empty:
                if anyio.current_time() >= deadline:
                    msg = f"no line arrived within {bound_seconds} seconds"
                    raise TimeoutError(msg) from None
                await anyio.sleep(_POLL_INTERVAL_SECONDS)
                continue
            if line is None:
                msg = "the stream ended before a line arrived"
                raise EOFError(msg)
            return line.rstrip(b"\n")

    async def wait_for(self, marker: bytes, *, bound_seconds: float) -> None:
        """Consume lines until one contains ``marker``.

        Args:
            marker: The byte string to look for in each line.
            bound_seconds: Seconds to wait for it before giving up.

        Raises:
            EOFError: The stream ended before ``marker`` appeared.
            TimeoutError: ``marker`` did not appear within ``bound_seconds``.

        """
        deadline = anyio.current_time() + bound_seconds
        while True:
            remaining = deadline - anyio.current_time()
            if remaining <= 0:
                msg = f"{marker!r} did not appear within {bound_seconds} seconds"
                raise TimeoutError(msg)
            if marker in await self.read_line(bound_seconds=remaining):
                return

    def join(self, timeout: float) -> None:
        """Wait for the drain thread to finish, once the stream it reads has ended.

        Args:
            timeout: Seconds to wait before giving up (the thread is a daemon,
                so giving up here never blocks the process from exiting).

        """
        self._thread.join(timeout)


async def _wait_for_exit(process: subprocess.Popen[bytes], bound_seconds: float) -> int | None:
    """Poll ``process`` for its exit status, without blocking on it directly.

    Args:
        process: The subprocess to wait on.
        bound_seconds: Seconds to wait before giving up.

    Returns:
        The process's return code, or ``None`` if it had not exited by the
        deadline.

    """
    deadline = anyio.current_time() + bound_seconds
    while True:
        returncode = process.poll()
        if returncode is not None:
            return returncode
        if anyio.current_time() >= deadline:
            return None
        await anyio.sleep(_POLL_INTERVAL_SECONDS)


class _RunningServer(NamedTuple):
    """A spawned server subprocess, with both output streams already draining."""

    process: subprocess.Popen[bytes]
    stdout: _LineReader
    stderr: _LineReader


@asynccontextmanager
async def _running_server(
    db_path: Path,
    *,
    args: Sequence[str] = ("-m", "engrava_mcp"),
    extra_env: Mapping[str, str] | None = None,
) -> AsyncIterator[_RunningServer]:
    """Spawn a server subprocess against ``db_path`` over stdio, and reap it after.

    Driven through the plain :mod:`subprocess` module and polled from this
    coroutine's own loop, so it depends on neither anyio's subprocess support
    nor its worker threads.

    Args:
        db_path: SQLite path the subprocess resolves its store from.
        args: Arguments to ``sys.executable``.  Defaults to the ordinary
            ``python -m engrava_mcp`` launch; a caller exercising a launch
            that cannot be driven that way (a ``-c`` script) passes its own.
        extra_env: Variables added to the subprocess's environment.

    Yields:
        The running subprocess, with its stdin piped and its stdout and
        stderr already being drained by :class:`_LineReader`.

    """
    process = subprocess.Popen(  # noqa: ASYNC220, S603 - argv is fixed by this file; spawning is not a wait
        [sys.executable, *args],
        env=_server_env(db_path, extra_env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    assert process.stderr is not None
    stdout = _LineReader(process.stdout)
    stderr = _LineReader(process.stderr)
    try:
        yield _RunningServer(process=process, stdout=stdout, stderr=stderr)
    finally:
        if process.poll() is None:
            process.kill()
        await _wait_for_exit(process, GUARD_SECONDS)
        stdout.join(timeout=2.0)
        stderr.join(timeout=2.0)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()


async def _send_json_line(stream: IO[bytes], payload: Mapping[str, object]) -> None:
    """Write one JSON-RPC message, newline-terminated, to ``stream``.

    A direct, synchronous write: the payloads here are a few dozen bytes
    each, far under a pipe's own buffer, so this never blocks.
    """
    data = (json.dumps(payload) + "\n").encode("utf-8")
    stream.write(data)
    stream.flush()


def _initialize_request() -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": _CLIENT_INFO,
        },
    }


def _initialized_notification() -> dict[str, object]:
    return {"jsonrpc": "2.0", "method": "notifications/initialized"}


def _memory_stats_call() -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "memory_stats", "arguments": {}},
    }


async def _complete_handshake(server: _RunningServer) -> None:
    """Send ``initialize`` and ``notifications/initialized`` and await the response.

    Args:
        server: The subprocess being driven; its stdin must be open.

    """
    assert server.process.stdin is not None
    await _send_json_line(server.process.stdin, _initialize_request())
    response = await server.stdout.read_line(bound_seconds=GUARD_SECONDS)
    assert b'"result"' in response, response
    await _send_json_line(server.process.stdin, _initialized_notification())


async def _assert_prompt_exit(
    server: _RunningServer,
    db_path: Path,
    *,
    expected_returncode: int | tuple[int, ...] | None = None,
    check_database: bool = True,
) -> None:
    """Assert the process ends quickly with a sound database and an accepted exit status.

    Args:
        server: The already-signalled subprocess to wait on.
        db_path: The database file the subprocess wrote to.
        expected_returncode: The exit status the signal must produce, every
            status that counts as one where more than one outcome is
            genuinely valid (for example a scheduling race between two
            correct handlers), or ``None`` to require only a prompt exit
            without constraining which status it ends with.
        check_database: Whether to run ``PRAGMA integrity_check`` on
            ``db_path`` afterwards.

    """
    start = anyio.current_time()
    returncode = await _wait_for_exit(server.process, EXIT_BOUND_SECONDS)
    elapsed = anyio.current_time() - start
    if returncode is None:
        pytest.fail(f"the process did not exit within {EXIT_BOUND_SECONDS} seconds")

    assert elapsed < EXIT_BOUND_SECONDS, elapsed
    if expected_returncode is not None:
        accepted = (
            expected_returncode
            if isinstance(expected_returncode, tuple)
            else (expected_returncode,)
        )
        assert returncode in accepted, returncode

    if not check_database:
        return
    connection = sqlite3.connect(db_path)
    try:
        (result,) = connection.execute("PRAGMA integrity_check").fetchone()
    finally:
        connection.close()
    assert result == "ok", result


def _read_evidence(evidence_path: Path) -> list[str]:
    """Return the lines a subprocess script appended to its evidence file."""
    if not evidence_path.exists():
        return []
    return evidence_path.read_text(encoding="utf-8").splitlines()


async def _wait_for_evidence(evidence_path: Path, line: str, bound_seconds: float) -> None:
    """Wait until the evidence file contains ``line``.

    Args:
        evidence_path: The file the subprocess script appends to.
        line: The exact line to wait for.
        bound_seconds: Seconds to wait before failing the test.

    """
    deadline = anyio.current_time() + bound_seconds
    while line not in _read_evidence(evidence_path):
        if anyio.current_time() >= deadline:
            pytest.fail(f"{line!r} did not appear within {bound_seconds} seconds")
        await anyio.sleep(_POLL_INTERVAL_SECONDS)


class TestSubprocessSigintExitsPromptly:
    """SIGINT, sent at startup, after initialize, or when idle, ends the process promptly."""

    async def test_at_startup(self, tmp_path: Path) -> None:
        db_path = tmp_path / "startup.sqlite"
        async with _running_server(db_path) as server:
            # "Startup": before any MCP message has been exchanged.  The
            # store's own ready record is the earliest line a test can wait
            # for; the signal lands at or just after the point the store is
            # handed back, and with or without the store recorded the process
            # ends with status 130.
            await server.stderr.wait_for(b"store ready", bound_seconds=GUARD_SECONDS)

            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(server, db_path, expected_returncode=SIGINT_EXIT_STATUS)

    async def test_after_initialize(self, tmp_path: Path) -> None:
        db_path = tmp_path / "after-initialize.sqlite"
        async with _running_server(db_path) as server:
            await _complete_handshake(server)

            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(server, db_path, expected_returncode=SIGINT_EXIT_STATUS)

    async def test_when_idle(self, tmp_path: Path) -> None:
        db_path = tmp_path / "idle.sqlite"
        async with _running_server(db_path) as server:
            assert server.process.stdin is not None
            await _complete_handshake(server)
            # One ordinary round trip, completed and answered, so the server
            # is idle -- waiting for the next message -- rather than just
            # past the handshake.
            await _send_json_line(server.process.stdin, _memory_stats_call())
            response = await server.stdout.read_line(bound_seconds=GUARD_SECONDS)
            assert b'"result"' in response, response

            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(server, db_path, expected_returncode=SIGINT_EXIT_STATUS)

    async def test_immediately_after_spawn_with_no_wait(self, tmp_path: Path) -> None:
        """A signal sent with no wait ends the process promptly, whatever stage it reached.

        The signal can land before the interpreter has finished starting, in
        which case Python's own handling ends the process, or after ``main()``
        installed its handler, which exits with status 130.  Which of them
        wins is up to process scheduling, so this asserts only a prompt exit
        and a sound database.
        """
        db_path = tmp_path / "immediate.sqlite"
        async with _running_server(db_path) as server:
            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(server, db_path)


class TestSubprocessSigintBeforeTheStoreIsRecorded:
    """A SIGINT with no store recorded exits 130 at once and attempts no close."""

    async def test_a_blocking_configuration_load_is_interrupted(self, tmp_path: Path) -> None:
        db_path = tmp_path / "never-opened.sqlite"
        config_path = tmp_path / "engrava.yaml"
        config_path.write_text("database:\n  path: never-opened.sqlite\n", encoding="utf-8")
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _BLOCKED_RESOLUTION_SCRIPT),
            extra_env={CONFIG_ENV_VAR: str(config_path), "WS_EVIDENCE": str(evidence_path)},
        ) as server:
            await server.stderr.wait_for(_BLOCKING_MARKER.encode(), bound_seconds=GUARD_SECONDS)

            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(
                server, db_path, expected_returncode=SIGINT_EXIT_STATUS, check_database=False
            )

        assert _read_evidence(evidence_path) == []

    async def test_after_resolve_store_returned_and_before_the_store_is_recorded(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "before-record.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _RECORDED_CLOSE_SCRIPT),
            extra_env={
                "WS_EVIDENCE": str(evidence_path),
                "WS_CLOSE_MODE": "completes",
                "WS_SIGNAL_AT_STORE": "before",
            },
        ) as server:
            # The script signals itself just before the record is assigned.
            await _assert_prompt_exit(server, db_path, expected_returncode=SIGINT_EXIT_STATUS)

        # No close ran, and the handler's exit came before the hook returned.
        assert _read_evidence(evidence_path) == [f"exit {SIGINT_EXIT_STATUS}"]


class TestSubprocessFirstSigintClosesOnce:
    """The first SIGINT with a store recorded runs the bounded close, then exits 130."""

    async def test_the_close_completes_before_the_exit_call(self, tmp_path: Path) -> None:
        db_path = tmp_path / "close-then-exit.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _RECORDED_CLOSE_SCRIPT),
            extra_env={"WS_EVIDENCE": str(evidence_path), "WS_CLOSE_MODE": "completes"},
        ) as server:
            await server.stderr.wait_for(_READ_ONLY_MARKER.encode(), bound_seconds=GUARD_SECONDS)

            # stdin stays open, so ordinary teardown cannot be what closes
            # the store: only the SIGINT path can.
            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(server, db_path, expected_returncode=SIGINT_EXIT_STATUS)

        assert _read_evidence(evidence_path) == [
            "close-start",
            "close-done",
            f"exit {SIGINT_EXIT_STATUS}",
        ]

    async def test_right_after_the_store_is_recorded(self, tmp_path: Path) -> None:
        db_path = tmp_path / "just-recorded.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _RECORDED_CLOSE_SCRIPT),
            extra_env={
                "WS_EVIDENCE": str(evidence_path),
                "WS_CLOSE_MODE": "completes",
                "WS_SIGNAL_AT_STORE": "after",
            },
        ) as server:
            await _assert_prompt_exit(server, db_path, expected_returncode=SIGINT_EXIT_STATUS)

        assert _read_evidence(evidence_path) == [
            "close-start",
            "close-done",
            f"exit {SIGINT_EXIT_STATUS}",
        ]

    async def test_a_blocked_sqlite_worker_hits_the_close_bound_and_the_status_is_130(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "blocked-worker-sigint.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _BLOCKED_WORKER_SCRIPT),
            extra_env={"WS_EVIDENCE": str(evidence_path)},
        ) as server:
            await server.stderr.wait_for(_READ_ONLY_MARKER.encode(), bound_seconds=GUARD_SECONDS)
            # Confirm the real worker thread is blocked before signalling.
            await _wait_for_evidence(evidence_path, "worker-blocked", GUARD_SECONDS)

            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(
                server, db_path, expected_returncode=SIGINT_EXIT_STATUS, check_database=False
            )

        # The real close was attempted, hit its bound on the blocked worker
        # (result True), and only then did the process exit.
        assert _read_evidence(evidence_path) == [
            "worker-blocked",
            "close-start",
            "close-result True",
            f"exit {SIGINT_EXIT_STATUS}",
        ]


class TestSubprocessSecondSigintExitsAtOnce:
    """A second SIGINT ends the process at once, wherever it lands."""

    async def test_during_a_wedged_close(self, tmp_path: Path) -> None:
        db_path = tmp_path / "second-during-close.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _RECORDED_CLOSE_SCRIPT),
            extra_env={
                "WS_EVIDENCE": str(evidence_path),
                "WS_CLOSE_MODE": "wedges",
                "WS_ACK_SIGINT": "1",
            },
        ) as server:
            await server.stderr.wait_for(_READ_ONLY_MARKER.encode(), bound_seconds=GUARD_SECONDS)
            server.process.send_signal(signal.SIGINT)
            await _wait_for_evidence(evidence_path, "close-start", GUARD_SECONDS)
            # The close is running and never returns.
            assert server.process.poll() is None

            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(server, db_path, expected_returncode=SIGINT_EXIT_STATUS)

        assert _read_evidence(evidence_path) == [
            "sigint-handled",
            "close-start",
            f"exit {SIGINT_EXIT_STATUS}",
        ]

    async def test_back_to_back_while_the_handler_is_still_running(self, tmp_path: Path) -> None:
        db_path = tmp_path / "second-in-handler.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _RECORDED_CLOSE_SCRIPT),
            extra_env={
                "WS_EVIDENCE": str(evidence_path),
                "WS_CLOSE_MODE": "wedges",
                "WS_SIGNAL_IN_HANDLER": "1",
            },
        ) as server:
            await server.stderr.wait_for(_READ_ONLY_MARKER.encode(), bound_seconds=GUARD_SECONDS)

            # The hook sends a second SIGINT from inside the handler that
            # answers this one, so Python runs the two back to back.
            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(
                server, db_path, expected_returncode=SIGINT_EXIT_STATUS, check_database=False
            )

        evidence = _read_evidence(evidence_path)
        assert evidence[-1] == f"exit {SIGINT_EXIT_STATUS}"
        assert evidence.count("close-start") == 0


class TestSubprocessSigintAfterTheCloseStarted:
    """A SIGINT after ordinary shutdown started closing the store exits 130 at once."""

    async def test_during_the_ordinary_close(self, tmp_path: Path) -> None:
        db_path = tmp_path / "during-ordinary-close.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _RECORDED_CLOSE_SCRIPT),
            extra_env={"WS_EVIDENCE": str(evidence_path), "WS_CLOSE_MODE": "wedges"},
        ) as server:
            await server.stderr.wait_for(_READ_ONLY_MARKER.encode(), bound_seconds=GUARD_SECONDS)
            assert server.process.stdin is not None
            server.process.stdin.close()
            await _wait_for_evidence(evidence_path, "close-start", GUARD_SECONDS)

            server.process.send_signal(signal.SIGINT)
            await _assert_prompt_exit(
                server, db_path, expected_returncode=SIGINT_EXIT_STATUS, check_database=False
            )

        # Exactly one close was started, and it did not finish.
        assert _read_evidence(evidence_path) == ["close-start", f"exit {SIGINT_EXIT_STATUS}"]


class TestSubprocessNoSigintKeepsTheOrdinaryStatuses:
    """Without a SIGINT the shutdown statuses are the ordinary ones."""

    async def test_a_clean_shutdown_exits_0(self, tmp_path: Path) -> None:
        db_path = tmp_path / "clean.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _RECORDED_CLOSE_SCRIPT),
            extra_env={"WS_EVIDENCE": str(evidence_path), "WS_CLOSE_MODE": "completes"},
        ) as server:
            await server.stderr.wait_for(_READ_ONLY_MARKER.encode(), bound_seconds=GUARD_SECONDS)
            assert server.process.stdin is not None
            server.process.stdin.close()

            await _assert_prompt_exit(server, db_path, expected_returncode=0)

        assert _read_evidence(evidence_path) == ["close-start", "close-done"]

    async def test_a_blocked_sqlite_worker_forces_exit_1(self, tmp_path: Path) -> None:
        db_path = tmp_path / "blocked-worker-plain.sqlite"
        evidence_path = tmp_path / "evidence.txt"
        async with _running_server(
            db_path,
            args=("-c", _BLOCKED_WORKER_SCRIPT),
            extra_env={"WS_EVIDENCE": str(evidence_path)},
        ) as server:
            await server.stderr.wait_for(_READ_ONLY_MARKER.encode(), bound_seconds=GUARD_SECONDS)
            await _wait_for_evidence(evidence_path, "worker-blocked", GUARD_SECONDS)
            assert server.process.stdin is not None
            server.process.stdin.close()

            await _assert_prompt_exit(server, db_path, expected_returncode=1, check_database=False)

        assert _read_evidence(evidence_path) == [
            "worker-blocked",
            "close-start",
            "close-result True",
            "exit 1",
        ]


class TestSubprocessMainRestoresTheDisposition:
    """After ``main()`` returns, the SIGINT disposition found before it is back."""

    def test_the_previous_disposition_is_restored(self, tmp_path: Path) -> None:
        completed = subprocess.run(  # noqa: S603 - argv is fixed by this file
            [sys.executable, "-c", _RESTORE_SCRIPT],
            env=_server_env(tmp_path / "restore.sqlite"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=GUARD_SECONDS,
            check=False,
        )

        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.decode().splitlines()[-1] == "restored"


class TestSubprocessSigtermIsUnchanged:
    """SIGTERM still exits at once, through its own default, uncaught disposition."""

    async def test_sigterm_still_ends_the_process_by_signal(self, tmp_path: Path) -> None:
        db_path = tmp_path / "sigterm.sqlite"
        async with _running_server(db_path) as server:
            # Waited for so the signal arrives once the lifespan is running,
            # rather than racing process start-up.
            await server.stderr.wait_for(b"store ready", bound_seconds=GUARD_SECONDS)

            server.process.send_signal(signal.SIGTERM)
            await _assert_prompt_exit(server, db_path, expected_returncode=-signal.SIGTERM)
