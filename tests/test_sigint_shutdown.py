"""The first SIGINT and SIGTERM let the store close once; a repeat ends the process at once.

The stdio transport's stdin reader runs its blocking read on a worker thread
that anyio does not interrupt while it is in flight, so a SIGINT left to
Python's default disposition leaves the process alive, answering nothing,
until stdin closes, and a SIGTERM left to its own default ends the process
without closing the store.  ``main()`` installs one plain ``signal.signal``
handler for both (:func:`~engrava_mcp.server._on_signal`).  It counts its runs
for each signal and reads the store the lifespan has recorded
(:data:`~engrava_mcp.server._signal_state`):

* a second or later run for the same signal: exit 128 plus its number at once;
* no store recorded yet (``resolve_store`` is running, or has returned and
  the record is not yet assigned): the same, no close attempted;
* the store's close already claimed (by the other signal, or by ordinary
  shutdown, which is closing it): that close goes on;
* otherwise: the bounded close runs once on the event loop and the process
  exits with this signal's status when it finishes or its bound expires.

A thread :func:`~engrava_mcp.server.main` starts ends the process at a deadline
counted from the first entry in its queue
(:func:`~engrava_mcp.server._enforce_deadline`), unless ``main()`` has begun to
leave before that: one claim decides which of them was first.

Python runs a plain handler in the main thread between bytecodes, so it runs
even while the event loop is blocked inside a synchronous step of store
resolution, and the run for one signal can interrupt the run for the other.
Embedding applications that call ``build_server()`` without ``main()`` get no
handler.

The in-process classes pin each decision and the lifespan's bookkeeping.  The
subprocess classes deliver real signals and observe the exit status, who
claimed the close, the order of close and exit, and the state of the database
file.
"""

from __future__ import annotations

import _queue
import asyncio
import io
import itertools
import json
import logging
import os
import queue
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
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
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
    from pathlib import Path
    from types import CodeType, FrameType
    from typing import IO


#: Outer bound on every test here, so a regression that reintroduces a hang
#: fails the test instead of hanging the suite.
GUARD_SECONDS = 15.0

#: Outer bound on the test that launches ``main()`` once for each step of it.
SWEEP_GUARD_SECONDS = 120.0

#: The bound a prompt exit must land inside, measured from the signal to the
#: process ending.  Well under how long the stdin reader can block, loose
#: enough not to flake on a loaded host.
EXIT_BOUND_SECONDS = 5.0

#: Exit status of a process a SIGINT ended: 128 plus the signal number.
SIGINT_EXIT_STATUS = 130

#: Exit status of a process a SIGTERM ended: 128 plus the signal number.
SIGTERM_EXIT_STATUS = 143

#: The exit status of each signal the server handles.
EXIT_STATUS = {signal.SIGINT: SIGINT_EXIT_STATUS, signal.SIGTERM: SIGTERM_EXIT_STATUS}

#: Runs a test once for each signal the server handles.
each_signal = pytest.mark.parametrize("signum", list(EXIT_STATUS), ids=lambda s: s.name)

#: Both orders of the two signals.
BOTH_ORDERS = ((signal.SIGINT, signal.SIGTERM), (signal.SIGTERM, signal.SIGINT))

#: Runs a test for both orders of the two signals.
both_orders = pytest.mark.parametrize(
    ("first", "second"), BOTH_ORDERS, ids=["SIGINT-then-SIGTERM", "SIGTERM-then-SIGINT"]
)

#: For tests that send a process a signal, or need the server's SIGTERM handler: on
#: Windows ``main`` installs none, and ending a process there runs no handler.
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")

#: The deadline, in seconds, the tests that wait for it use instead of the real one.
SHORT_DEADLINE_SECONDS = 0.5

#: What a subprocess script adds to its record of an exit the deadline thread made.
BY_THE_DEADLINE = " by the deadline thread"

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

#: How a script run as ``python -c`` starts.  It records, in the evidence file named
#: by ``WS_EVIDENCE``, one line each:
#:
#: * ``claim SIGINT``, ``claim SIGTERM`` or ``claim shutdown``: who got the store's
#:   close;
#: * ``sigint-handled`` or ``sigterm-handled``: a run of the handler that returned;
#: * ``exit N``: an ``os._exit``, just before it happens, marked when another thread
#:   than the main one made it, which only the deadline thread does;
#: * ``main-returned`` or ``main-raised``, from ``_run_main``.  ``WS_LINGER`` then
#:   keeps the process that many seconds longer and records ``alive``.
#:
#: ``WS_DEADLINE`` replaces the deadline's length.  ``_when_ready`` prints the marker
#: a test waits for, and calls a function, at the lifespan's ``read-only mode: %s``
#: record: the store is open and recorded by then.
_RECORDING = f"""
import asyncio
import logging
import os
import queue
import signal
import sys
import threading
import time
import engrava_mcp.server as server_module

def _record(text):
    with open(os.environ["WS_EVIDENCE"], "a") as handle:
        handle.write(text + "\\n")

_real_exit = os._exit

def _recording_exit(code):
    in_main = threading.current_thread() is threading.main_thread()
    _record("exit " + str(code) + ("" if in_main else {BY_THE_DEADLINE!r}))
    _real_exit(code)

os._exit = _recording_exit

if os.environ.get("WS_DEADLINE"):
    server_module._SIGNAL_DEADLINE_SECONDS = float(os.environ["WS_DEADLINE"])

def _when_reset(instrument):
    # Has every reset of the shared state followed by this change to it.
    real_reset = server_module._SignalState.reset

    def _reset(self):
        real_reset(self)
        instrument(self)

    server_module._SignalState.reset = _reset

_real_on_signal = server_module._on_signal

class _RecordedClaims:
    def __init__(self, claims):
        self.claims = claims

    def __iter__(self):
        return self

    def __next__(self):
        n = next(self.claims)
        if n == 0:
            caller = sys._getframe(1)
            if caller.f_code is _real_on_signal.__code__:
                _record("claim " + signal.Signals(caller.f_locals["signum"]).name)
            else:
                _record("claim shutdown")
        return n

def _record_claims(state):
    state.closes = _RecordedClaims(state.closes)

_when_reset(_record_claims)

def _acknowledging_on_signal(signum, frame):
    _real_on_signal(signum, frame)
    _record(signal.Signals(signum).name.lower() + "-handled")

server_module._on_signal = _acknowledging_on_signal

async def _wait_for_the_release():
    while not os.path.exists(os.environ["WS_RELEASE"]):
        await asyncio.sleep(0.02)

def _when_ready(callback):
    class _Watcher(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("read-only mode: "):
                print({_READ_ONLY_MARKER!r}, file=sys.stderr, flush=True)
                callback()

    server_module.logger.setLevel(logging.INFO)
    server_module.logger.addHandler(_Watcher())

def _run_main():
    ended = "main-returned"
    try:
        server_module.main()
    except BaseException:
        ended = "main-raised"
        raise
    finally:
        _record(ended)
        if os.environ.get("WS_LINGER"):
            time.sleep(float(os.environ["WS_LINGER"]))
            _record("alive")
"""

#: Launches the real ``main()`` on the ``ENGRAVA_MCP_CONFIG`` route with a
#: configuration load that blocks the whole process synchronously, the way a
#: slow provider or vector-extension load does: no ``await`` is reached while
#: it sleeps, so the event loop cannot run anything.  A close attempt is
#: recorded as ``close-start``.
_BLOCKED_RESOLUTION_SCRIPT = (
    _RECORDING
    + f"""
import engrava_mcp.config as config_module

def _blocking_load_config(path):
    print({_BLOCKING_MARKER!r}, file=sys.stderr, flush=True)
    time.sleep(60)

_real_aclose = config_module.ResolvedStore.aclose

async def _recording_aclose(self):
    _record("close-start")
    return await _real_aclose(self)

config_module.load_config = _blocking_load_config
config_module.ResolvedStore.aclose = _recording_aclose
_run_main()
"""
)

#: Launches the real ``main()`` with a store whose close is recorded as
#: ``close-start`` and ``close-done``.  ``WS_CLOSE_MODE`` is ``completes`` (the close
#: finishes), ``wedges`` (the close never returns), ``held`` (the close finishes once
#: the file named by ``WS_RELEASE`` exists) or ``raises`` (the close is done and then
#: raises).  Optional hooks place signals, sent by the process to itself:
#:
#: * ``WS_SIGNAL_AT_STORE=before``: a SIGINT just before the lifespan assigns the
#:   store record, that is after ``resolve_store`` returned;
#: * ``WS_SIGNAL_AT_STORE=after``: a SIGINT right after that assignment;
#: * ``WS_SIGNAL_IN_HANDLER``: the handler's first count of a SIGINT sends a
#:   second SIGINT, which Python runs inside the running handler;
#: * ``WS_SIGNALS_IN_CLOSE=SIGTERM SIGINT``: these signals, one after the other, once
#:   the close has started;
#: * ``WS_BOTH_PENDING=ready`` or ``close``: once the store is ready, or once its
#:   close has started, both signals are made pending on the main thread before
#:   either can be handled, and then let through together;
#: * ``WS_NEST=before SIGINT SIGTERM``, or ``after``, or the signals the other way
#:   round: the run for the first signal is interrupted by the second just before,
#:   or just after, it puts its own entry in the deadline queue.
#:
#: ``WS_BLOCK_LOOP`` blocks the event loop for good once the store is ready, and
#: records ``loop-blocked`` first.
_RECORDED_CLOSE_SCRIPT = (
    _RECORDING
    + """
import anyio
from engrava_mcp.config import ResolvedStore
from engrava_mcp.config import _resolve_route as _real_resolve_route

def _make_both_pending():
    both = {signal.SIGINT, signal.SIGTERM}
    signal.pthread_sigmask(signal.SIG_BLOCK, both)
    for signum in both:
        signal.pthread_kill(threading.get_ident(), signum)
    if signal.sigpending() == both:
        _record("both-pending")
    signal.pthread_sigmask(signal.SIG_UNBLOCK, both)

_both_pending = os.environ.get("WS_BOTH_PENDING")

async def _resolve_store_with_recorded_close(**kwargs):
    real = await _real_resolve_route(**kwargs)

    async def _closer():
        mode = os.environ["WS_CLOSE_MODE"]
        _record("close-start")
        for name in os.environ.get("WS_SIGNALS_IN_CLOSE", "").split():
            signal.raise_signal(signal.Signals[name])
        if _both_pending == "close":
            _make_both_pending()
        if mode == "wedges":
            await anyio.sleep(60)
        if mode == "held":
            await _wait_for_the_release()
        result = await real.aclose()
        _record("close-done")
        if mode == "raises":
            raise RuntimeError("the close failed")
        return result

    return ResolvedStore(store=real.store, _closer=_closer)

def _block_the_loop():
    _record("loop-blocked")
    time.sleep(60)

def _at_ready():
    if _both_pending == "ready":
        _make_both_pending()
    if os.environ.get("WS_BLOCK_LOOP"):
        asyncio.get_running_loop().call_soon(_block_the_loop)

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

    server_module._SignalState.store = property(_get_store, _set_store)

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

    def _nest_in_the_counter(state):
        state.signals[signal.SIGINT] = _NestingCounter()

    _when_reset(_nest_in_the_counter)

if os.environ.get("WS_NEST"):
    _when, _outer, _inner = os.environ["WS_NEST"].split()

    class _NestingQueue(queue.SimpleQueue):
        def put(self, entry):
            nests = entry is not None and entry[0] == signal.Signals[_outer]
            if nests and _when == "before":
                signal.raise_signal(signal.Signals[_inner])
            super().put(entry)
            if nests and _when == "after":
                signal.raise_signal(signal.Signals[_inner])

    def _nest_in_the_queue(state):
        state.deadline = _NestingQueue()

    _when_reset(_nest_in_the_queue)

_when_ready(_at_ready)
server_module._resolve_route = _resolve_store_with_recorded_close
_run_main()
"""
)

#: Launches the real ``main()`` against a real store whose aiosqlite worker
#: thread is blocked inside a SQL function that waits on a ``threading.Event``
#: nothing sets, with the store's close bound shortened to 0.3 s (the default of
#: the ``open_store`` opener the route calls).  The real ``Connection.close``
#: queues behind that query and never runs, so a close hits its bound on a
#: worker that never answers.  The query starts once the store is ready, and the
#: function records ``worker-blocked`` when it is entered.  Entry into the real
#: ``ResolvedStore.aclose`` is recorded as ``close-start`` and its returned
#: bound-hit flag as ``close-result``.  ``WS_CLOSE_TIMEOUT`` replaces the close
#: bound, and ``WS_HOLD`` has the close wait, once started, for the file named by
#: ``WS_RELEASE``.
_BLOCKED_WORKER_SCRIPT = (
    _RECORDING
    + """
import aiosqlite
import engrava
import engrava_mcp.config as config_module

_blocked_background = []
_connections = []
engrava.open_store.__wrapped__.__kwdefaults__["close_timeout_seconds"] = float(
    os.environ.get("WS_CLOSE_TIMEOUT", "0.3")
)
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
    if os.environ.get("WS_HOLD"):
        await _wait_for_the_release()
    result = await _real_aclose(self)
    _record("close-result " + str(result))
    return result

config_module.ResolvedStore.aclose = _recording_aclose
_when_ready(_block_the_worker)
_run_main()
"""
)

#: Runs ``main()`` against an empty stdin, so the server ends normally, with its
#: own SIGINT and SIGTERM dispositions installed beforehand, and reports whether
#: they were put back.
_RESTORE_SCRIPT = """
import signal
import engrava_mcp.server as server_module

def before_sigint(signum, frame):
    pass

def before_sigterm(signum, frame):
    pass

signal.signal(signal.SIGINT, before_sigint)
signal.signal(signal.SIGTERM, before_sigterm)
server_module.main()
restored = (
    signal.getsignal(signal.SIGINT) is before_sigint
    and signal.getsignal(signal.SIGTERM) is before_sigterm
)
print("restored" if restored else "not-restored")
"""

#: Runs ``main()`` again and again with a server that ends at once, and sends itself
#: a signal before one bytecode of the main thread per launch, a later one each time.
#: The arguments are when, how the server ends and the signal:
#:
#: * ``starting``: from the call of ``main()`` until the server runs, in the server
#:   module and inside ``signal.signal``.  Not inside ``threading``: an exception
#:   between two of its bytecodes, where Python itself runs no handler, can leave its
#:   lock taken.  In 20 more launches the new deadline thread sends the signal
#:   instead, while the main thread is in ``Thread.start`` or just after it;
#: * ``leaving``: from the end of the server until ``main()`` is left.  An ordinary
#:   shutdown has claimed the close and a SIGTERM has set the deadline by then.
#:
#: The dispositions ``main()`` finds raise ``KeyboardInterrupt`` for both signals.
#: Prints ``swept``, the number of launches interrupted and the number of those that
#: ended in a ``KeyboardInterrupt``.  Each launch that left the deadline thread
#: running or a disposition not restored, or that ended the process while leaving,
#: prints a line before that.
_EACH_STEP_SCRIPT = """
import os
import signal
import sys
import threading
import time
import engrava_mcp.server as server_module

phase, ends, signal_name = sys.argv[1:]
sys.argv[1:] = []
signum = signal.Signals[signal_name]
swept_files = (server_module.__file__, signal.__file__)
exits = []
started = []
ended_threads = []
now = None

class EndingServer:
    def __init__(self, **kwargs):
        pass

    def run(self):
        global now
        now = "running"
        if phase == "leaving":
            state = server_module._signal_state
            state.store = (None, None, None)
            next(state.closes)
            signal.raise_signal(signal.SIGTERM)
            now = "leaving"
        if ends == "raises":
            raise RuntimeError("the server failed")

real_enforce_deadline = server_module._enforce_deadline

def counted_enforce_deadline(*args):
    started.append(1)
    if from_the_thread:
        signal.pthread_kill(threading.main_thread().ident, signum)
    try:
        real_enforce_deadline(*args)
    finally:
        ended_threads.append(1)

def raising_sigterm(signum, frame):
    raise KeyboardInterrupt

def launch(at):
    global now
    now = "starting"
    seen = 0
    sent = False

    def trace(frame, event, arg):
        nonlocal seen, sent
        if phase == "starting" and frame.f_code.co_filename not in swept_files:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode" and now == phase:
            seen += 1
            if seen == at:
                sent = True
                signal.raise_signal(signum)
        return trace

    ended = "returned"
    # CPython 3.12 delivers bytecode events only if a frame asked for them by now.
    sys._getframe().f_trace_opcodes = True
    sys.settrace(trace)
    try:
        server_module.main()
    except (RuntimeError, KeyboardInterrupt) as exc:
        ended = type(exc).__name__
    finally:
        sys.settrace(None)
    return sent, ended

def threads_have_ended():
    # A thread whose start was interrupted before it ran cannot be joined, and ends
    # by itself.  Any other has been joined.
    until = time.monotonic() + (2 if phase == "starting" else 0)
    while len(started) != len(ended_threads):
        if time.monotonic() >= until:
            return False
        time.sleep(0.001)
    return True

os._exit = exits.append
server_module.build_server = EndingServer
server_module._enforce_deadline = counted_enforce_deadline
server_module.warn_if_engrava_out_of_range = lambda: None
found = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: raising_sigterm}
for each, disposition in found.items():
    signal.signal(each, disposition)
interrupted = 0
from_the_thread = False
steps = None
at = 1
while True:
    sent, ended = launch(at)
    if not sent and steps is None:
        steps = at - 1
        from_the_thread = phase == "starting"
    if steps is not None and at > steps + (20 if from_the_thread else 0):
        break
    interrupted += ended == "KeyboardInterrupt"
    for each, disposition in found.items():
        if signal.getsignal(each) is not disposition:
            print("step", at, "left", each.name, "handled")
            signal.signal(each, disposition)
    if not threads_have_ended():
        print("step", at, "left the deadline thread running")
        break
    at += 1
time.sleep(0.05)
if len(started) != len(ended_threads):
    print("a deadline thread is still running")
if exits and phase == "leaving":
    print("exits", exits)
print("swept", at - 1, interrupted)
"""

#: Runs ``main()`` with a server that ends as its deadline passes, and prints ``left``
#: and the case after each launch.  Events, not times, decide who is first:
#:
#: * ``main``: the deadline thread's timed wait reports that it timed out once
#:   ``main()`` is asking the thread to stop, and that request reaches the queue only
#:   after the thread has tried to claim the ending.  This is the case that decides
#:   whether a claim is missing or comes too late;
#: * ``main-real-wait``: supplementary, with a real timed wait, a short one.  The main
#:   thread keeps the interpreter lock past its end, so the wait can time out with the
#:   ``None`` already in the queue, or return the ``None``: either is allowed, and which
#:   one it is depends on the Python version.  ``main()`` has begun to leave before the
#:   wait starts, so it returns whatever the scheduling;
#: * ``thread``: the timed wait times out at once, the server ends when the thread has
#:   claimed the ending, and the thread ends the process when ``main()`` is joining it.
_BEGINNING_TO_LEAVE_SCRIPT = """
import os
import queue
import signal
import sys
import threading
import time
import engrava_mcp.server as server_module

REAL_WAIT = 0.05
real_exit = os._exit
real_join = threading.Thread.join

class WatchedQueue(queue.SimpleQueue):
    def get(self, block=True, timeout=None):
        if timeout is None:
            return super().get(block)
        in_timed_wait.set()
        if case == "thread":
            raise queue.Empty
        stopping.wait()
        if case == "main":
            raise queue.Empty
        in_real_wait.set()
        return super().get(block, REAL_WAIT)

    def put(self, entry):
        if entry is None and case != "thread":
            stopping.set()
            if case == "main":
                claimed_by_the_thread.wait()
            else:
                in_real_wait.wait()
                time.sleep(REAL_WAIT / 5)
                sys.setswitchinterval(1000)
                until = time.monotonic() + 2 * REAL_WAIT
                while time.monotonic() < until:
                    pass
        super().put(entry)

class WatchedClaims:
    def __init__(self, claims):
        self.claims = claims

    def __iter__(self):
        return self

    def __next__(self):
        n = next(self.claims)
        if threading.current_thread() is not threading.main_thread():
            claimed_by_the_thread.set()
        return n

def watched_join(thread, timeout=None):
    joining.set()
    real_join(thread, timeout)

def exit_when_main_is_joining(code):
    if case == "thread":
        joining.wait()
    real_exit(code)

class EndingServer:
    def __init__(self, **kwargs):
        pass

    def run(self):
        state = server_module._signal_state
        state.store = (None, None, None)
        next(state.closes)
        signal.raise_signal(signal.SIGINT)
        (claimed_by_the_thread if case == "thread" else in_timed_wait).wait()

real_reset = server_module._SignalState.reset

def reset(self):
    real_reset(self)
    self.deadline = WatchedQueue()
    self.endings = WatchedClaims(self.endings)

os._exit = exit_when_main_is_joining
threading.Thread.join = watched_join
server_module._SignalState.reset = reset
server_module.build_server = EndingServer
server_module.warn_if_engrava_out_of_range = lambda: None
switch_interval = sys.getswitchinterval()
for case in ("main", "main-real-wait", "thread"):
    in_timed_wait = threading.Event()
    in_real_wait = threading.Event()
    stopping = threading.Event()
    claimed_by_the_thread = threading.Event()
    joining = threading.Event()
    server_module.main()
    sys.setswitchinterval(switch_interval)
    print("left", case, flush=True)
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
def fresh_signal_state(monkeypatch: pytest.MonkeyPatch) -> server_module._SignalState:
    """Replace the module's signal state with a new one for the duration of a test."""
    state = server_module._SignalState()
    monkeypatch.setattr(server_module, "_signal_state", state)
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


def _queued(entries: queue.SimpleQueue[tuple[int, float] | None]) -> list[int]:
    """Take every entry out of a deadline queue and return the signals, in order."""
    signals = []
    while not entries.empty():
        entry = entries.get()
        assert entry is not None
        signals.append(entry[0])
    return signals


@each_signal
class TestOnSignalHandler:
    """``_on_signal``: a repeat, or no store, exits at once; otherwise the close runs once."""

    def test_with_no_store_recorded_it_exits_at_once(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        signum: signal.Signals,
    ) -> None:
        server_module._on_signal(signum, None)

        assert recorded_exits == [EXIT_STATUS[signum]]
        assert _queued(fresh_signal_state.deadline) == []
        assert next(fresh_signal_state.closes) == 0  # nobody claimed the close

    def test_the_first_signal_with_a_store_hands_the_close_to_the_loop(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        signum: signal.Signals,
    ) -> None:
        loop = _RecordingLoop()
        provider, resolved = StoreProvider(), object()
        fresh_signal_state.store = (loop, provider, resolved)  # type: ignore[assignment]

        before = time.monotonic()
        server_module._on_signal(signum, None)
        after = time.monotonic()

        assert recorded_exits == []
        assert loop.calls == [(fresh_signal_state.start_close, loop, provider, resolved, signum)]
        entry = fresh_signal_state.deadline.get_nowait()
        assert entry is not None
        assert entry[0] == signum
        assert before <= entry[1] <= after
        assert fresh_signal_state.deadline.empty()

    def test_the_second_signal_exits_at_once_and_starts_no_second_close(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        signum: signal.Signals,
    ) -> None:
        loop = _RecordingLoop()
        fresh_signal_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]

        server_module._on_signal(signum, None)
        server_module._on_signal(signum, None)

        assert recorded_exits == [EXIT_STATUS[signum]]
        assert len(loop.calls) == 1

    def test_a_signal_after_an_earlier_one_exits_even_with_the_close_unclaimed(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        signum: signal.Signals,
    ) -> None:
        loop = _RecordingLoop()
        fresh_signal_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]
        next(fresh_signal_state.signals[signum])  # an earlier run already counted

        server_module._on_signal(signum, None)

        assert recorded_exits == [EXIT_STATUS[signum]]
        assert loop.calls == []

    def test_a_third_signal_exits_too(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        signum: signal.Signals,
    ) -> None:
        fresh_signal_state.store = (_RecordingLoop(), StoreProvider(), object())  # type: ignore[assignment]

        for _ in range(3):
            server_module._on_signal(signum, None)

        assert recorded_exits == [EXIT_STATUS[signum], EXIT_STATUS[signum]]

    def test_a_close_claimed_by_ordinary_shutdown_goes_on_under_the_deadline(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        signum: signal.Signals,
    ) -> None:
        loop = _RecordingLoop()
        fresh_signal_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]
        assert next(fresh_signal_state.closes) == 0  # what ordinary shutdown does

        server_module._on_signal(signum, None)

        assert recorded_exits == []
        assert loop.calls == []
        assert _queued(fresh_signal_state.deadline) == [signum]


def _run_interrupted(
    function: Callable[..., object],
    arguments: Sequence[object],
    *,
    at: int,
    interrupt: Callable[[], object],
) -> bool:
    """Call ``function`` and run ``interrupt`` just before one of its bytecodes.

    That is where Python can run a signal handler, so interrupting before each
    bytecode in turn covers every place a second handler can start.

    Args:
        function: The Python function to call.
        arguments: Its positional arguments.
        at: Which bytecode to interrupt, counted from 0 in the order they run.
        interrupt: Called once, untraced.

    Returns:
        Whether the function ran that many bytecodes, and so was interrupted.

    """
    code: CodeType = function.__code__  # type: ignore[attr-defined]
    seen = 0
    interrupted = False

    def _trace(frame: FrameType, event: str, _arg: object) -> object:
        nonlocal seen, interrupted
        if frame.f_code is not code or interrupted:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            if seen == at:
                interrupted = True
                interrupt()
            seen += 1
        return _trace

    previous = sys.gettrace()
    # CPython 3.12 delivers bytecode events only if a frame asked for them by now.
    sys._getframe().f_trace_opcodes = True
    sys.settrace(_trace)
    try:
        function(*arguments)
    finally:
        sys.settrace(previous)
    return interrupted


class TestOneHandlerRunInterruptsAnother:
    """Whatever bytecode a handler run is interrupted at, one party gets the close."""

    @both_orders
    def test_the_other_signal_at_each_step(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        first: signal.Signals,
        second: signal.Signals,
    ) -> None:
        """``second`` interrupts ``first`` before every bytecode of the handler."""
        outcomes: list[tuple[signal.Signals, signal.Signals]] = []
        at = 0
        while True:
            fresh_signal_state.reset()
            loop = _RecordingLoop()
            fresh_signal_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]

            interrupted = _run_interrupted(
                server_module._on_signal,
                (first, None),
                at=at,
                interrupt=lambda: server_module._on_signal(second, None),
            )
            if not interrupted:
                break

            assert recorded_exits == [], at
            assert len(loop.calls) == 1, at
            queued = _queued(fresh_signal_state.deadline)
            assert sorted(queued) == [signal.SIGINT, signal.SIGTERM], at
            outcomes.append((signal.Signals(queued[0]), loop.calls[0][-1]))  # type: ignore[arg-type]
            at += 1

        # (first queue entry, claimant of the close), as the point of interruption
        # moves through the handler: before the first run's put, between its put and
        # its claim, and after its claim.
        assert list(dict.fromkeys(outcomes)) == [
            (second, second),
            (first, second),
            (first, first),
        ]

    @each_signal
    def test_the_same_signal_at_each_step(
        self,
        fresh_signal_state: server_module._SignalState,
        recorded_exits: list[int],
        signum: signal.Signals,
    ) -> None:
        """The same signal again, before every bytecode: one of the two runs exits."""
        at = 0
        while True:
            fresh_signal_state.reset()
            recorded_exits.clear()
            loop = _RecordingLoop()
            fresh_signal_state.store = (loop, StoreProvider(), object())  # type: ignore[assignment]

            interrupted = _run_interrupted(
                server_module._on_signal,
                (signum, None),
                at=at,
                interrupt=lambda: server_module._on_signal(signum, None),
            )
            if not interrupted:
                break

            assert recorded_exits == [EXIT_STATUS[signum]], at
            assert len(loop.calls) == 1, at
            at += 1

        assert at > 0

    def test_the_deadline_queue_is_the_c_one(self) -> None:
        """The pure Python fallback's ``put`` can deadlock when another ``put`` interrupts it."""
        assert type(server_module._signal_state.deadline) is _queue.SimpleQueue


class _ScriptedQueue:
    """Stand in for the deadline queue, on a clock that only its ``get`` moves.

    Each step is the time at which a ``get`` returns and what it returns, or
    ``queue.Empty`` for one that times out.
    """

    def __init__(self, *steps: tuple[float, object]) -> None:
        self.now = 0.0
        self.timeouts: list[float | None] = []
        self._steps = list(steps)

    def get(self, *, timeout: float | None = None) -> object:
        self.timeouts.append(timeout)
        self.now, returned = self._steps.pop(0)
        if returned is queue.Empty:
            raise queue.Empty
        return returned


class TestEnforceDeadline:
    """``_enforce_deadline``: the first entry sets the deadline and the status."""

    @staticmethod
    def _run(monkeypatch: pytest.MonkeyPatch, entries: _ScriptedQueue, claimed: int = 0) -> int:
        """Run the deadline on the queue's clock; returns how often the ending was claimed.

        Args:
            monkeypatch: Fixture used to replace the server module's clock.
            entries: The scripted queue.
            claimed: How often the ending is claimed beforehand.

        """
        monkeypatch.setattr(server_module, "time", SimpleNamespace(monotonic=lambda: entries.now))
        endings = itertools.count()
        for _ in range(claimed):
            next(endings)
        server_module._enforce_deadline(entries, endings)  # type: ignore[arg-type]
        return next(endings)

    def test_a_stop_before_any_signal_ends_the_thread(
        self, monkeypatch: pytest.MonkeyPatch, recorded_exits: list[int]
    ) -> None:
        assert self._run(monkeypatch, _ScriptedQueue((100, None))) == 0
        assert recorded_exits == []

    def test_a_stop_after_a_signal_ends_the_thread(
        self, monkeypatch: pytest.MonkeyPatch, recorded_exits: list[int]
    ) -> None:
        entries = _ScriptedQueue((100, (signal.SIGTERM, 100)), (105, None))

        assert self._run(monkeypatch, entries) == 0
        assert recorded_exits == []

    @both_orders
    def test_a_later_entry_changes_neither_the_deadline_nor_the_status(
        self,
        monkeypatch: pytest.MonkeyPatch,
        recorded_exits: list[int],
        first: signal.Signals,
        second: signal.Signals,
    ) -> None:
        entries = _ScriptedQueue(
            (103, (first, 100)),  # taken three seconds after its own time stamp
            (106, (second, 105)),
            (110, queue.Empty),
        )

        assert self._run(monkeypatch, entries) == 1
        # What is left of ten seconds from the first entry's time stamp, each time.
        assert entries.timeouts == [None, 7, 4]
        assert recorded_exits == [EXIT_STATUS[first]]

    def test_an_entry_taken_after_its_deadline_leaves_no_time(
        self, monkeypatch: pytest.MonkeyPatch, recorded_exits: list[int]
    ) -> None:
        entries = _ScriptedQueue((120, (signal.SIGTERM, 100)), (120, queue.Empty))

        self._run(monkeypatch, entries)

        assert entries.timeouts == [None, 0]
        assert recorded_exits == [SIGTERM_EXIT_STATUS]

    def test_an_ending_main_claimed_first_is_left_to_it(
        self, monkeypatch: pytest.MonkeyPatch, recorded_exits: list[int]
    ) -> None:
        """Past the deadline, and with no stop in the queue yet."""
        entries = _ScriptedQueue((120, (signal.SIGTERM, 100)), (120, queue.Empty))

        self._run(monkeypatch, entries, claimed=1)

        assert recorded_exits == []


class TestSharedState:
    """The state's reset, and the close it starts on the loop."""

    def test_reset_clears_the_counters_and_the_store(
        self, fresh_signal_state: server_module._SignalState
    ) -> None:
        fresh_signal_state.store = (_RecordingLoop(), StoreProvider(), object())  # type: ignore[assignment]
        next(fresh_signal_state.signals[signal.SIGINT])
        next(fresh_signal_state.signals[signal.SIGTERM])
        next(fresh_signal_state.closes)
        next(fresh_signal_state.endings)
        fresh_signal_state.deadline.put((signal.SIGTERM, 0.0))

        fresh_signal_state.reset()

        assert fresh_signal_state.store is None
        assert next(fresh_signal_state.signals[signal.SIGINT]) == 0
        assert next(fresh_signal_state.signals[signal.SIGTERM]) == 0
        assert fresh_signal_state.deadline.empty()
        assert next(fresh_signal_state.closes) == 0
        assert next(fresh_signal_state.endings) == 0
        assert fresh_signal_state.close_task is None

    @each_signal
    async def test_the_handed_over_close_clears_the_provider_closes_the_store_and_exits(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, signum: signal.Signals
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
        state = server_module._SignalState()
        monkeypatch.setattr(server_module, "_signal_state", state)
        state.store = (asyncio.get_running_loop(), provider, recorded)

        server_module._on_signal(signum, None)
        with anyio.fail_after(GUARD_SECONDS):
            await exited.wait()

        assert events == ["close", f"exit {EXIT_STATUS[signum]}"]
        assert state.close_task is not None
        with pytest.raises(StoreNotReadyError):
            provider.require_read()


class TestShutdownOnSignalUnit:
    """``_shutdown_on_signal`` in isolation: no real signal, no subprocess."""

    @each_signal
    async def test_it_clears_the_provider_closes_the_store_and_exits(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        recorder: ShutdownRecorder,  # noqa: F811 - the imported fixture
        signum: signal.Signals,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        resolved = await resolve_store()
        provider = StoreProvider()
        provider.set(resolved.store)
        monkeypatch.setattr(os, "_exit", lambda code: recorder.events.append(f"exit {code}"))

        await server_module._shutdown_on_signal(provider, resolved, signum)

        # The store was closed, and with it the connection it owns, and the close
        # was complete before the exit callback ran.
        assert recorder.events == [CONNECTION_CLOSE, STORE_CLOSE, f"exit {EXIT_STATUS[signum]}"]
        assert recorder.completed_connection_closes == 1
        with pytest.raises(StoreNotReadyError):
            provider.require_read()

    @each_signal
    async def test_it_still_exits_when_the_close_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        signum: signal.Signals,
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
                await server_module._shutdown_on_signal(provider, raising_resolved, signum)

            assert exit_calls == [EXIT_STATUS[signum]]
            warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
            assert any(signum.name in r.getMessage() for r in warnings)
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
                await server_module._shutdown_on_signal(provider, raising_resolved, signal.SIGINT)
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
                await server_module._shutdown_on_signal(provider, raising_resolved, signal.SIGINT)

            assert exit_calls == [SIGINT_EXIT_STATUS]
        finally:
            await real_resolved.aclose()


class TestLifespanRecordsTheStore:
    """A server built with ``handle_sigint=True`` records its store and claims the close."""

    async def test_the_store_is_recorded_once_resolved_and_teardown_claims_the_close(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fresh_signal_state: server_module._SignalState,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        server = server_module.build_server(handle_sigint=True)
        lifespan = server.settings.lifespan
        assert lifespan is not None, "the built server must carry a lifespan"
        assert fresh_signal_state.store is None

        async with lifespan(server):
            recorded = fresh_signal_state.store
            assert recorded is not None
            assert recorded[0] is asyncio.get_running_loop()

        # Ordinary teardown claimed the close (the first claim, 0).
        assert next(fresh_signal_state.closes) == 1

    async def test_ordinary_teardown_closes_the_store_when_no_sigint_claimed_it(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fresh_signal_state: server_module._SignalState,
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
        fresh_signal_state: server_module._SignalState,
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
            assert next(fresh_signal_state.closes) == 0  # what the handler claims

        assert waits == ["waiting"]
        # The stand-in wait returned, so the store is closed here only so that
        # no worker thread outlives the test.
        assert closes == ["close"]

    async def test_the_default_touches_neither_the_state_nor_the_handler(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        fresh_signal_state: server_module._SignalState,
    ) -> None:
        select_db_path_launch(monkeypatch, tmp_path)
        baseline = [signal.getsignal(signum) for signum in EXIT_STATUS]
        server = server_module.build_server()
        lifespan = server.settings.lifespan
        assert lifespan is not None, "the built server must carry a lifespan"

        async with lifespan(server):
            assert fresh_signal_state.store is None
            assert [signal.getsignal(signum) for signum in EXIT_STATUS] == baseline

        assert fresh_signal_state.store is None
        assert next(fresh_signal_state.closes) == 0
        assert [signal.getsignal(signum) for signum in EXIT_STATUS] == baseline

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


class _FakeServer:
    """Stand in for the built server: ``run`` does what the test gives it."""

    def __init__(self, run: Callable[[], None]) -> None:
        self.run = run


def _deadline_thread_is_running() -> bool:
    """Whether a deadline thread that ``main`` started is alive."""
    return any(t.name == "engrava-mcp-deadline" for t in threading.enumerate())


class TestMainInstallsAndRestoresTheHandler:
    """``main`` installs :func:`_on_signal` before the server runs, once its arguments are read.

    It restores what it replaced, once, after the deadline thread has ended.
    """

    #: What ``main`` installs and then restores, in order.
    INSTALLED = (
        (signal.SIGINT, server_module._on_signal),
        (signal.SIGTERM, server_module._on_signal),
    )
    RESTORED = (
        (signal.SIGTERM, "the disposition of SIGTERM before main"),
        (signal.SIGINT, "the disposition of SIGINT before main"),
    )

    @pytest.fixture
    def signal_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, object]]:
        """Record ``signal.signal`` calls, and whether the deadline thread was running at each."""
        calls: list[tuple[int, object]] = []
        self.running_at: list[bool] = []

        def _fake_signal(signalnum: int, handler: object) -> object:
            calls.append((signalnum, handler))
            self.running_at.append(_deadline_thread_is_running())
            return "not used: an install can raise and not return it"

        def _fake_getsignal(signalnum: int) -> object:
            return f"the disposition of {signal.Signals(signalnum).name} before main"

        monkeypatch.setattr(signal, "signal", _fake_signal)
        monkeypatch.setattr(signal, "getsignal", _fake_getsignal)
        monkeypatch.setattr(server_module, "warn_if_engrava_out_of_range", lambda: None)
        return calls

    @staticmethod
    def _serve(monkeypatch: pytest.MonkeyPatch, run: Callable[[], None]) -> list[bool]:
        """Have ``main`` run ``run`` as the server; returns the ``handle_sigint`` it passed."""
        build_calls: list[bool] = []

        def _build(*, handle_sigint: bool = False, log_redactor: object = None) -> _FakeServer:
            del log_redactor
            build_calls.append(handle_sigint)
            return _FakeServer(run)

        monkeypatch.setattr(server_module, "build_server", _build)
        return build_calls

    @posix_only
    def test_the_handler_is_installed_before_the_server_runs_and_the_previous_one_restored(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fresh_signal_state: server_module._SignalState,
        signal_calls: list[tuple[int, object]],
    ) -> None:
        for count in fresh_signal_state.signals.values():
            next(count)  # left by an earlier launch
        at_run: list[tuple[list[tuple[int, object]], list[int], bool]] = []

        def _run() -> None:
            counts = [next(count) for count in fresh_signal_state.signals.values()]
            at_run.append((list(signal_calls), counts, _deadline_thread_is_running()))

        build_calls = self._serve(monkeypatch, _run)

        server_module.main()

        assert signal_calls == [*self.INSTALLED, *self.RESTORED]
        # Before the server runs: the handler is in, the previous dispositions
        # are not yet restored, the counters start again from zero and the
        # deadline thread is there.
        assert at_run == [(list(self.INSTALLED), [0, 0], True)]
        assert build_calls == [True]
        # The thread runs before the first install and has ended by the first restore.
        assert self.running_at == [True, True, False, False]

    @posix_only
    def test_the_previous_dispositions_are_restored_once_when_the_server_raises(
        self, monkeypatch: pytest.MonkeyPatch, signal_calls: list[tuple[int, object]]
    ) -> None:
        def _run() -> None:
            msg = "the server failed"
            raise RuntimeError(msg)

        self._serve(monkeypatch, _run)

        with pytest.raises(RuntimeError, match="the server failed"):
            server_module.main()

        assert signal_calls == [*self.INSTALLED, *self.RESTORED]
        assert self.running_at == [True, True, False, False]

    @pytest.mark.parametrize(
        "installs", [1, pytest.param(2, marks=posix_only)], ids=["first", "second"]
    )
    def test_an_install_that_raises_after_it_was_made_is_undone_and_the_thread_stopped(
        self,
        monkeypatch: pytest.MonkeyPatch,
        signal_calls: list[tuple[int, object]],
        installs: int,
    ) -> None:
        """Another signal's handler can raise inside ``signal.signal``, before it returns."""
        recording = signal.signal
        ran: list[bool] = []

        def _interrupted_install(signalnum: int, handler: object) -> object:
            previous = recording(signalnum, handler)  # type: ignore[arg-type]
            if len(signal_calls) == installs:
                raise KeyboardInterrupt
            return previous

        monkeypatch.setattr(signal, "signal", _interrupted_install)
        self._serve(monkeypatch, lambda: ran.append(True))

        with pytest.raises(KeyboardInterrupt):
            server_module.main()

        assert ran == []
        assert signal_calls == [*self.INSTALLED[:installs], *self.RESTORED[-installs:]]
        assert self.running_at == [True] * installs + [False] * installs

    def test_a_disposition_not_installed_from_python_becomes_the_default_action(
        self, monkeypatch: pytest.MonkeyPatch, signal_calls: list[tuple[int, object]]
    ) -> None:
        """``signal.getsignal`` reports it as ``None``, which cannot be installed."""
        monkeypatch.setattr(signal, "getsignal", lambda _signalnum: None)
        self._serve(monkeypatch, lambda: None)

        server_module.main()

        installed = [signum for signum, handler in signal_calls if handler != signal.SIG_DFL]
        assert signal_calls[len(installed) :] == [
            (signum, signal.SIG_DFL) for signum in reversed(installed)
        ]

    def test_a_thread_that_cannot_be_started_changes_no_disposition(
        self, monkeypatch: pytest.MonkeyPatch, signal_calls: list[tuple[int, object]]
    ) -> None:
        def _refuse(_thread: threading.Thread) -> None:
            msg = "can't start new thread"
            raise RuntimeError(msg)

        monkeypatch.setattr(threading.Thread, "start", _refuse)

        with pytest.raises(RuntimeError, match="can't start new thread"):
            server_module.main()

        assert signal_calls == []

    @posix_only
    def test_sigint_is_restored_even_when_restoring_sigterm_raises(
        self, monkeypatch: pytest.MonkeyPatch, signal_calls: list[tuple[int, object]]
    ) -> None:
        recording = signal.signal

        def _refusing_the_restore(signalnum: int, handler: object) -> object:
            previous = recording(signalnum, handler)  # type: ignore[arg-type]
            if (signalnum, handler) == self.RESTORED[0]:
                msg = "SIGTERM cannot be restored"
                raise TypeError(msg)
            return previous

        monkeypatch.setattr(signal, "signal", _refusing_the_restore)
        self._serve(monkeypatch, lambda: None)

        with pytest.raises(TypeError, match="cannot be restored"):
            server_module.main()

        assert signal_calls == [*self.INSTALLED, *self.RESTORED]

    def test_on_windows_only_sigint_is_handled(
        self, monkeypatch: pytest.MonkeyPatch, signal_calls: list[tuple[int, object]]
    ) -> None:
        self._serve(monkeypatch, lambda: None)
        monkeypatch.setattr(sys, "platform", "win32")

        server_module.main()

        assert signal_calls == [self.INSTALLED[0], self.RESTORED[1]]
        # SIGINT has the deadline there too.
        assert self.running_at == [True, False]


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
    launcher: Sequence[str] = (),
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
        launcher: A command that runs the server as its own child, with its
            arguments.  The subprocess is then the launcher, in a session of
            its own, and a signal sent to it goes to nothing else.

    Yields:
        The running subprocess, with its stdin piped and its stdout and
        stderr already being drained by :class:`_LineReader`.

    """
    process = subprocess.Popen(  # noqa: ASYNC220, S603 - argv is fixed by this file; spawning is not a wait
        [*launcher, sys.executable, *args],
        env=_server_env(db_path, extra_env),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=bool(launcher),
    )
    assert process.stdout is not None
    assert process.stderr is not None
    stdout = _LineReader(process.stdout)
    stderr = _LineReader(process.stderr)
    try:
        yield _RunningServer(process=process, stdout=stdout, stderr=stderr)
    finally:
        if process.poll() is None:
            if launcher:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        # Also when the case is cancelled because one that runs with it failed.
        with anyio.CancelScope(shield=True):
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


async def _together(*cases: Callable[[], Awaitable[None]]) -> None:
    """Run cases that each wait for a process of their own at the same time."""
    async with anyio.create_task_group() as group:
        for case in cases:
            group.start_soon(case)


class _TracedServer(NamedTuple):
    """A server started by :func:`_traced_server`, and the files it is watched through."""

    server: _RunningServer
    db_path: Path
    evidence: Path
    release: Path

    async def wait_for(self, line: str) -> None:
        """Wait until the script has recorded ``line``."""
        await _wait_for_evidence(self.evidence, line, GUARD_SECONDS)

    async def send(self, signum: signal.Signals) -> None:
        """Send a signal and wait until its handler has returned."""
        self.server.process.send_signal(signum)
        await self.wait_for(_handled(signum))

    async def end_the_input(self) -> None:
        """Close the server's stdin and wait until ordinary shutdown is closing the store."""
        assert self.server.process.stdin is not None
        self.server.process.stdin.close()
        await self.wait_for("close-start")

    async def ends_with(
        self, returncode: int, evidence: Sequence[str], *, check_database: bool = True
    ) -> None:
        """Assert a prompt end with this status and exactly these records."""
        await _assert_prompt_exit(
            self.server,
            self.db_path,
            expected_returncode=returncode,
            check_database=check_database,
        )
        assert _read_evidence(self.evidence) == list(evidence)


def _handled(signum: signal.Signals) -> str:
    """Name the record of a handler run that returned."""
    return f"{signum.name.lower()}-handled"


@asynccontextmanager
async def _traced_server(
    directory: Path,
    close_mode: str = "completes",
    *,
    script: str = _RECORDED_CLOSE_SCRIPT,
    marker: str = _READ_ONLY_MARKER,
    launcher: Sequence[str] = (),
    **extra_env: str,
) -> AsyncIterator[_TracedServer]:
    """Start one of the recording scripts and wait until it prints its marker.

    Args:
        directory: For the database, the evidence and the release file; made if needed.
        close_mode: The recorded-close script's ``WS_CLOSE_MODE``.
        script: The script to run.
        marker: What the script prints to standard error when it is ready.
        launcher: See :func:`_running_server`.
        extra_env: More of the script's variables.

    Yields:
        The running server.

    """
    directory.mkdir(exist_ok=True)  # noqa: ASYNC240 - one short local call
    db_path, evidence = directory / "traced.sqlite", directory / "evidence.txt"
    release = directory / "release"
    async with _running_server(
        db_path,
        args=("-c", script),
        extra_env={
            "WS_EVIDENCE": str(evidence),
            "WS_CLOSE_MODE": close_mode,
            "WS_RELEASE": str(release),
            **extra_env,
        },
        launcher=launcher,
    ) as server:
        await server.stderr.wait_for(marker.encode(), bound_seconds=GUARD_SECONDS)
        yield _TracedServer(server, db_path, evidence, release)


@posix_only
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


@posix_only
class TestSubprocessSignalBeforeTheStoreIsRecorded:
    """A signal with no store recorded exits with its status at once and attempts no close."""

    async def test_during_the_opening_and_just_before_the_record(self, tmp_path: Path) -> None:
        config_path = tmp_path / "engrava.yaml"
        config_path.write_text("database:\n  path: never-opened.sqlite\n", encoding="utf-8")

        async def _during_a_blocking_configuration_load(signum: signal.Signals) -> None:
            async with _traced_server(
                tmp_path / signum.name,
                script=_BLOCKED_RESOLUTION_SCRIPT,
                marker=_BLOCKING_MARKER,
                **{CONFIG_ENV_VAR: str(config_path)},
            ) as traced:
                traced.server.process.send_signal(signum)
                await traced.ends_with(
                    EXIT_STATUS[signum], [f"exit {EXIT_STATUS[signum]}"], check_database=False
                )

        async def _after_resolve_store_returned() -> None:
            # The script signals itself just before the record is assigned, so its own
            # marker does not come: engrava's ready record does, before that.
            async with _traced_server(
                tmp_path / "returned", marker="store ready", WS_SIGNAL_AT_STORE="before"
            ) as traced:
                # No close ran, and the handler's exit came before the hook returned.
                await traced.ends_with(SIGINT_EXIT_STATUS, [f"exit {SIGINT_EXIT_STATUS}"])

        await _together(
            partial(_during_a_blocking_configuration_load, signal.SIGINT),
            partial(_during_a_blocking_configuration_load, signal.SIGTERM),
            _after_resolve_store_returned,
        )


@posix_only
class TestSubprocessFirstSignalClosesOnce:
    """The first signal with a store recorded runs the bounded close, then exits."""

    async def test_the_close_completes_before_the_exit_call(self, tmp_path: Path) -> None:
        async def _case(signum: signal.Signals, *, right_after_the_record: bool) -> None:
            itself = {"WS_SIGNAL_AT_STORE": "after"} if right_after_the_record else {}
            async with _traced_server(
                tmp_path / f"{signum.name}-{right_after_the_record}", **itself
            ) as traced:
                # stdin stays open, so ordinary teardown cannot be what closes
                # the store: only the signal path can.
                if not right_after_the_record:
                    traced.server.process.send_signal(signum)
                await traced.ends_with(
                    EXIT_STATUS[signum],
                    [
                        f"claim {signum.name}",
                        _handled(signum),
                        "close-start",
                        "close-done",
                        f"exit {EXIT_STATUS[signum]}",
                    ],
                )

        await _together(
            partial(_case, signal.SIGINT, right_after_the_record=False),
            partial(_case, signal.SIGTERM, right_after_the_record=False),
            partial(_case, signal.SIGINT, right_after_the_record=True),
        )


@posix_only
class TestSubprocessACloseThatHitsItsBound:
    """A blocked SQLite worker: the real close is attempted and gives up at its own bound."""

    async def test_the_status_is_the_claimants(self, tmp_path: Path) -> None:
        async def _claimed_by_a_signal(signum: signal.Signals) -> None:
            async with _traced_server(
                tmp_path / signum.name, script=_BLOCKED_WORKER_SCRIPT
            ) as traced:
                # Confirm the real worker thread is blocked before signalling.
                await traced.wait_for("worker-blocked")
                traced.server.process.send_signal(signum)
                await traced.ends_with(
                    EXIT_STATUS[signum],
                    [
                        "worker-blocked",
                        f"claim {signum.name}",
                        _handled(signum),
                        "close-start",
                        "close-result True",
                        f"exit {EXIT_STATUS[signum]}",
                    ],
                    check_database=False,
                )

        async def _claimed_by_ordinary_shutdown(*signals: signal.Signals) -> None:
            async with _traced_server(
                tmp_path / f"shutdown-{len(signals)}", script=_BLOCKED_WORKER_SCRIPT, WS_HOLD="1"
            ) as traced:
                await traced.wait_for("worker-blocked")
                await traced.end_the_input()
                for signum in signals:
                    await traced.send(signum)
                traced.release.touch()
                await traced.ends_with(
                    1,
                    [
                        "worker-blocked",
                        "claim shutdown",
                        "close-start",
                        *map(_handled, signals),
                        "close-result True",
                        "exit 1",
                    ],
                    check_database=False,
                )

        await _together(
            partial(_claimed_by_a_signal, signal.SIGINT),
            partial(_claimed_by_a_signal, signal.SIGTERM),
            _claimed_by_ordinary_shutdown,
            partial(_claimed_by_ordinary_shutdown, signal.SIGTERM, signal.SIGINT),
        )


@posix_only
class TestSubprocessSecondSignalExitsAtOnce:
    """A second run for the same signal ends the process at once, wherever it lands."""

    async def test_during_a_close_and_before_the_loop_could_start_one(self, tmp_path: Path) -> None:
        async def _during_a_wedged_close(signum: signal.Signals) -> None:
            async with _traced_server(tmp_path / signum.name, "wedges") as traced:
                await traced.send(signum)
                await traced.wait_for("close-start")
                # The close is running and never returns.
                assert traced.server.process.poll() is None

                traced.server.process.send_signal(signum)
                await traced.ends_with(
                    EXIT_STATUS[signum],
                    [
                        f"claim {signum.name}",
                        _handled(signum),
                        "close-start",
                        f"exit {EXIT_STATUS[signum]}",
                    ],
                )

        async def _during_the_ordinary_close() -> None:
            async with _traced_server(tmp_path / "ordinary", "wedges") as traced:
                await traced.end_the_input()
                await traced.send(signal.SIGINT)

                traced.server.process.send_signal(signal.SIGINT)
                await traced.ends_with(
                    SIGINT_EXIT_STATUS,
                    [
                        "claim shutdown",
                        "close-start",
                        "sigint-handled",
                        f"exit {SIGINT_EXIT_STATUS}",
                    ],
                    check_database=False,
                )

        async def _while_the_loop_is_blocked() -> None:
            async with _traced_server(tmp_path / "loop", WS_BLOCK_LOOP="1") as traced:
                await traced.wait_for("loop-blocked")
                await traced.send(signal.SIGTERM)

                traced.server.process.send_signal(signal.SIGTERM)
                await traced.ends_with(
                    SIGTERM_EXIT_STATUS,
                    [
                        "loop-blocked",
                        "claim SIGTERM",
                        "sigterm-handled",
                        f"exit {SIGTERM_EXIT_STATUS}",
                    ],
                    check_database=False,
                )

        await _together(
            partial(_during_a_wedged_close, signal.SIGINT),
            partial(_during_a_wedged_close, signal.SIGTERM),
            _during_the_ordinary_close,
            _while_the_loop_is_blocked,
        )

    async def test_back_to_back_while_the_handler_is_still_running(self, tmp_path: Path) -> None:
        async with _traced_server(tmp_path, "wedges", WS_SIGNAL_IN_HANDLER="1") as traced:
            # The hook sends a second SIGINT from inside the handler that
            # answers this one, so Python runs the two back to back.
            traced.server.process.send_signal(signal.SIGINT)
            await traced.ends_with(
                SIGINT_EXIT_STATUS, [f"exit {SIGINT_EXIT_STATUS}"], check_database=False
            )


@posix_only
class TestSubprocessSignalsDuringTheOrdinaryClose:
    """Ordinary shutdown claimed the close: a first signal of each kind lets it finish."""

    async def test_the_close_finishes_and_the_status_is_ordinary(self, tmp_path: Path) -> None:
        async def _case(first: signal.Signals, second: signal.Signals) -> None:
            async with _traced_server(tmp_path / first.name, "held") as traced:
                await traced.end_the_input()
                await traced.send(first)
                await traced.send(second)
                assert traced.server.process.poll() is None
                traced.release.touch()

                await traced.ends_with(
                    0,
                    [
                        "claim shutdown",
                        "close-start",
                        _handled(first),
                        _handled(second),
                        "close-done",
                        "main-returned",
                    ],
                )

        await _together(*(partial(_case, *order) for order in BOTH_ORDERS))

    async def test_main_ends_as_usual_and_its_caller_outlives_the_deadline(
        self, tmp_path: Path
    ) -> None:
        """Both signals are pending together in the close, so there is a deadline."""

        async def _case(close_mode: str, ended: str, status: int) -> None:
            async with _traced_server(
                tmp_path / close_mode,
                close_mode,
                WS_BOTH_PENDING="close",
                WS_DEADLINE="1.5",
                WS_LINGER="1.6",
            ) as traced:
                await traced.end_the_input()

                await traced.ends_with(
                    status,
                    [
                        "claim shutdown",
                        "close-start",
                        "both-pending",
                        "sigint-handled",
                        "sigterm-handled",
                        "close-done",
                        ended,
                        "alive",
                    ],
                )

        await _together(
            partial(_case, "completes", "main-returned", 0),
            partial(_case, "raises", "main-raised", 1),
        )


@posix_only
class TestSubprocessBothSignalsWithNoCloseRunning:
    """SIGINT and SIGTERM close together: one of them claims the close, and it finishes."""

    async def test_the_second_arrives_while_the_first_ones_close_runs(self, tmp_path: Path) -> None:
        async def _case(first: signal.Signals, second: signal.Signals) -> None:
            async with _traced_server(tmp_path / first.name, "held") as traced:
                await traced.send(first)
                await traced.wait_for("close-start")
                await traced.send(second)
                assert traced.server.process.poll() is None
                traced.release.touch()

                await traced.ends_with(
                    EXIT_STATUS[first],
                    [
                        f"claim {first.name}",
                        _handled(first),
                        "close-start",
                        _handled(second),
                        "close-done",
                        f"exit {EXIT_STATUS[first]}",
                    ],
                )

        await _together(*(partial(_case, *order) for order in BOTH_ORDERS))

    async def test_both_are_pending_before_either_handler_runs(self, tmp_path: Path) -> None:
        async with _traced_server(tmp_path, WS_BOTH_PENDING="ready") as traced:
            # Python runs the handlers of signals that are pending together in the
            # order of their numbers, so SIGINT is first.
            await traced.ends_with(
                SIGINT_EXIT_STATUS,
                [
                    "both-pending",
                    "claim SIGINT",
                    "sigint-handled",
                    "sigterm-handled",
                    "close-start",
                    "close-done",
                    f"exit {SIGINT_EXIT_STATUS}",
                ],
            )

    async def test_the_status_is_the_claimants_after_the_close_and_the_first_entrys_at_the_deadline(
        self, tmp_path: Path
    ) -> None:
        """``second`` interrupts ``first``'s handler run just before or after its queue entry.

        ``second`` claims the close either way, so the two parties differ only in the
        ``after`` cases.
        """

        async def _case(
            close_mode: str, when: str, first: signal.Signals, second: signal.Signals
        ) -> None:
            entered_first = second if when == "before" else first
            endings = {
                "completes": (
                    EXIT_STATUS[second],
                    ["close-done", f"exit {EXIT_STATUS[second]}"],
                ),
                "wedges": (
                    EXIT_STATUS[entered_first],
                    [f"exit {EXIT_STATUS[entered_first]}{BY_THE_DEADLINE}"],
                ),
            }
            status, last_records = endings[close_mode]
            deadline = {"wedges": {"WS_DEADLINE": str(SHORT_DEADLINE_SECONDS)}}
            async with _traced_server(
                tmp_path / f"{close_mode}-{when}",
                close_mode,
                WS_NEST=f"{when} {first.name} {second.name}",
                **deadline.get(close_mode, {}),
            ) as traced:
                traced.server.process.send_signal(first)
                await traced.ends_with(
                    status,
                    [
                        f"claim {second.name}",
                        _handled(second),
                        _handled(first),
                        "close-start",
                        *last_records,
                    ],
                    check_database=False,
                )

        await _together(
            partial(_case, "completes", "after", signal.SIGINT, signal.SIGTERM),
            partial(_case, "wedges", "after", signal.SIGINT, signal.SIGTERM),
            partial(_case, "wedges", "before", signal.SIGTERM, signal.SIGINT),
        )


@posix_only
class TestSubprocessDeadline:
    """The deadline ends a process that cannot end itself."""

    async def test_a_blocked_worker_a_blocked_loop_and_an_endless_ordinary_close(
        self, tmp_path: Path
    ) -> None:
        ended = f"exit {SIGTERM_EXIT_STATUS}{BY_THE_DEADLINE}"

        async def _blocked_worker() -> None:
            # The store's own close bound is far longer here, so only the deadline can
            # end the process.  The close had not returned: there is no close-result.
            async with _traced_server(
                tmp_path / "worker",
                script=_BLOCKED_WORKER_SCRIPT,
                WS_CLOSE_TIMEOUT="60",
                WS_DEADLINE=str(SHORT_DEADLINE_SECONDS),
            ) as traced:
                await traced.wait_for("worker-blocked")
                start = time.monotonic()
                traced.server.process.send_signal(signal.SIGTERM)
                await traced.ends_with(
                    SIGTERM_EXIT_STATUS,
                    ["worker-blocked", "claim SIGTERM", "sigterm-handled", "close-start", ended],
                    check_database=False,
                )
                assert time.monotonic() - start >= SHORT_DEADLINE_SECONDS

        async def _blocked_loop() -> None:
            # The close is claimed, and the loop never gets to start it.
            async with _traced_server(
                tmp_path / "loop", WS_BLOCK_LOOP="1", WS_DEADLINE=str(SHORT_DEADLINE_SECONDS)
            ) as traced:
                await traced.wait_for("loop-blocked")
                traced.server.process.send_signal(signal.SIGTERM)
                await traced.ends_with(
                    SIGTERM_EXIT_STATUS,
                    ["loop-blocked", "claim SIGTERM", "sigterm-handled", ended],
                    check_database=False,
                )

        async def _endless_ordinary_close() -> None:
            async with _traced_server(
                tmp_path / "ordinary",
                "wedges",
                WS_SIGNALS_IN_CLOSE="SIGTERM SIGINT",
                WS_DEADLINE=str(SHORT_DEADLINE_SECONDS),
            ) as traced:
                await traced.end_the_input()
                # The status is the first signal's.
                await traced.ends_with(
                    SIGTERM_EXIT_STATUS,
                    ["claim shutdown", "close-start", "sigterm-handled", "sigint-handled", ended],
                    check_database=False,
                )

        await _together(_blocked_worker, _blocked_loop, _endless_ordinary_close)


class TestSubprocessMainAlone:
    """``main()`` with a server of the test's own: what it leaves behind, and when."""

    @posix_only
    async def test_a_signal_at_each_step_of_starting_and_leaving_leaves_nothing_behind(
        self, tmp_path: Path
    ) -> None:
        async def _case(*arguments: str) -> None:
            async with _running_server(
                tmp_path / "unused.sqlite", args=("-c", _EACH_STEP_SCRIPT, *arguments)
            ) as server:
                line = await server.stdout.read_line(bound_seconds=SWEEP_GUARD_SECONDS)
                word, launches, interrupted = line.decode().split()
                assert word == "swept", arguments
                # Python's own handlers were in place at some of the steps, and the
                # server's at the others.
                assert 0 < int(interrupted) < int(launches), arguments
                assert await _wait_for_exit(server.process, GUARD_SECONDS) == 0

        await _together(
            partial(_case, "starting", "returns", "SIGINT"),
            partial(_case, "starting", "returns", "SIGTERM"),
            partial(_case, "leaving", "returns", "SIGINT"),
            partial(_case, "leaving", "raises", "SIGINT"),
        )

    def test_whoever_claims_the_ending_first_decides_it(self, tmp_path: Path) -> None:
        completed = _run_script(_BEGINNING_TO_LEAVE_SCRIPT, tmp_path)

        # main() was first in the first two launches, and returned.  The deadline
        # thread was first in the third, and main() did not.
        assert completed.stdout.decode().splitlines() == [
            "left main",
            "left main-real-wait",
        ], completed.stderr
        assert completed.returncode == SIGINT_EXIT_STATUS

    def test_the_previous_dispositions_are_restored(self, tmp_path: Path) -> None:
        completed = _run_script(_RESTORE_SCRIPT, tmp_path)

        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.decode().splitlines()[-1] == "restored"


def _run_script(script: str, tmp_path: Path) -> subprocess.CompletedProcess[bytes]:
    """Run a script to its end with an empty standard input."""
    return subprocess.run(  # noqa: S603 - argv is fixed by this file
        [sys.executable, "-c", script],
        env=_server_env(tmp_path / "script.sqlite"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=GUARD_SECONDS,
        check=False,
    )


class TestSubprocessNoSignalKeepsTheOrdinaryStatuses:
    """Without a signal the shutdown statuses are the ordinary ones (1: see the bound tests)."""

    async def test_a_clean_shutdown_exits_0(self, tmp_path: Path) -> None:
        async with _traced_server(tmp_path) as traced:
            await traced.end_the_input()

            await traced.ends_with(
                0, ["claim shutdown", "close-start", "close-done", "main-returned"]
            )


#: The thought the tests below store and read.
_READ_THOUGHT = "read-before-the-signal"


def _tracking_config(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Write an ``engrava.yaml`` that turns access tracking on.

    Returns:
        The database path it names, and the variable that selects it.

    """
    db_path = tmp_path / "traced.sqlite"
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f"database:\n  path: {db_path}\nextensions:\n  dreaming:\n    enabled: true\n",
        encoding="utf-8",
    )
    return db_path, {CONFIG_ENV_VAR: str(config_path)}


def _access_count(db_path: Path) -> int:
    """Read the stored access count of the thought over a connection of its own."""
    connection = sqlite3.connect(db_path)
    try:
        ((count,),) = connection.execute(
            "SELECT access_count FROM thought WHERE thought_id = ?", (_READ_THOUGHT,)
        )
    finally:
        connection.close()
    return int(count)


def _wal_size(db_path: Path) -> int:
    """Return the size of the database's ``-wal`` file, 0 when there is none."""
    wal = db_path.with_name(f"{db_path.name}-wal")
    return wal.stat().st_size if wal.exists() else 0


async def _leave_a_read_in_the_buffer(server: _RunningServer, db_path: Path) -> None:
    """Store a thought and read it, and check that the file does not hold the read yet."""
    assert server.process.stdin is not None
    await _complete_handshake(server)
    calls = [
        ("store_thought", {"thought_id": _READ_THOUGHT, "essence": "Tea", "content": "Green."}),
        ("get_thought", {"thought_id": _READ_THOUGHT}),
    ]
    for number, (tool, arguments) in enumerate(calls, start=2):
        await _send_json_line(
            server.process.stdin,
            {
                "jsonrpc": "2.0",
                "id": number,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            },
        )
        response = json.loads(await server.stdout.read_line(bound_seconds=GUARD_SECONDS))
        assert response["result"]["isError"] is False, response
    # Another connection closing does not checkpoint while the server has the file open.
    assert _access_count(db_path) == 0
    assert _wal_size(db_path) > 0


@posix_only
class TestSubprocessTheDataIsSaved:
    """A signal does not lose the access counts still in memory, nor the last checkpoint.

    The records are exact: one party claims the close, and it starts and finishes once.
    """

    @staticmethod
    def _assert_saved(db_path: Path) -> None:
        # The file is looked at before the database is opened here, which could
        # checkpoint it.
        assert _wal_size(db_path) == 0
        assert _access_count(db_path) == 1

    async def test_the_buffered_read_is_written_and_the_wal_is_emptied(
        self, tmp_path: Path
    ) -> None:
        async def _sigterm_alone() -> None:
            directory = tmp_path / "alone"
            directory.mkdir()
            db_path, selects_it = _tracking_config(directory)
            async with _traced_server(directory, **selects_it) as traced:
                await _leave_a_read_in_the_buffer(traced.server, db_path)

                traced.server.process.send_signal(signal.SIGTERM)
                await traced.ends_with(
                    SIGTERM_EXIT_STATUS,
                    [
                        "claim SIGTERM",
                        "sigterm-handled",
                        "close-start",
                        "close-done",
                        f"exit {SIGTERM_EXIT_STATUS}",
                    ],
                    check_database=False,
                )
            self._assert_saved(db_path)

        async def _both(first: signal.Signals, second: signal.Signals) -> None:
            directory = tmp_path / first.name
            directory.mkdir()
            db_path, selects_it = _tracking_config(directory)
            async with _traced_server(directory, "held", **selects_it) as traced:
                await _leave_a_read_in_the_buffer(traced.server, db_path)

                await traced.send(first)
                await traced.wait_for("close-start")
                await traced.send(second)
                traced.release.touch()
                await traced.ends_with(
                    EXIT_STATUS[first],
                    [
                        f"claim {first.name}",
                        _handled(first),
                        "close-start",
                        _handled(second),
                        "close-done",
                        f"exit {EXIT_STATUS[first]}",
                    ],
                    check_database=False,
                )
            self._assert_saved(db_path)

        await _together(_sigterm_alone, *(partial(_both, *order) for order in BOTH_ORDERS))

    @pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
    async def test_through_uv_run_with_the_signals_100_ms_apart(self, tmp_path: Path) -> None:
        """The launcher holds SIGINT back, so the two reach the server almost together."""
        uv = shutil.which("uv")
        assert uv is not None
        db_path, selects_it = _tracking_config(tmp_path)
        async with _traced_server(
            tmp_path,
            "held",
            launcher=(uv, "run", "--quiet", "--no-project", "--offline", "--"),
            UV_CACHE_DIR=str(tmp_path / "uv-cache"),
            **selects_it,
        ) as traced:
            await _leave_a_read_in_the_buffer(traced.server, db_path)

            traced.server.process.send_signal(signal.SIGINT)
            await anyio.sleep(0.1)
            traced.server.process.send_signal(signal.SIGTERM)
            # The close is held until both have been handled, in whichever order the
            # launcher passed them on.
            for signum in EXIT_STATUS:
                await traced.wait_for(_handled(signum))
            traced.release.touch()
            await _assert_prompt_exit(
                traced.server,
                db_path,
                expected_returncode=tuple(EXIT_STATUS.values()),
                check_database=False,
            )
            status = traced.server.process.returncode

        claimant = next(s for s in EXIT_STATUS if EXIT_STATUS[s] == status)
        evidence = _read_evidence(traced.evidence)
        assert [line for line in evidence if not line.endswith("-handled")] == [
            f"claim {claimant.name}",
            "close-start",
            "close-done",
            f"exit {status}",
        ]
        self._assert_saved(db_path)
