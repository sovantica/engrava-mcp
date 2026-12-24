"""Tests for the ``python -m engrava_mcp`` entry point and ``main``."""

from __future__ import annotations

import runpy
import signal
import sqlite3
import sys
import traceback
from typing import TYPE_CHECKING

import pytest

from engrava_mcp import server
from engrava_mcp.config import (
    CONFIG_ENV_VAR,
    DB_PATH_ENV_VAR,
    _ActiveRoute,
    _StartupResolutionError,
)
from engrava_mcp.provider import DEBUG_ENV_VAR
from engrava_mcp.redaction import PathRedactor

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import TextIO


class TestModuleEntryPoint:
    """The ``__main__`` module wires the package run target to ``main``."""

    def test_importing_main_module_exposes_server_main(self) -> None:
        import engrava_mcp.__main__ as entry

        assert entry.main is server.main

    def test_running_as_module_invokes_main(self, monkeypatch: pytest.MonkeyPatch) -> None:
        called: list[bool] = []

        def _record() -> None:
            called.append(True)

        monkeypatch.setattr(server, "main", _record)

        # Drop any cached submodule so runpy executes ``__main__`` cleanly
        # (a stale entry triggers a RuntimeWarning about unpredictable order).
        monkeypatch.delitem(sys.modules, "engrava_mcp.__main__", raising=False)
        runpy.run_module("engrava_mcp", run_name="__main__")

        assert called == [True]


class TestMainStartupGuard:
    """``main`` runs the engrava-version check before serving."""

    def test_main_warns_then_runs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        order: list[str] = []

        class _FakeServer:
            def run(self) -> None:
                order.append("run")

        def _record_check() -> None:
            order.append("check")

        def _fake_build(*, handle_sigint: bool = False, log_redactor: object = None) -> _FakeServer:
            del handle_sigint, log_redactor  # asserted elsewhere, not here
            return _FakeServer()

        # main() installs its signal handler before the server runs, after it has read
        # its arguments; stubbed here so this real main() call does not touch this
        # test process's own signal disposition (test_sigint_shutdown.py pins the install).
        monkeypatch.setattr(signal, "signal", lambda *_args: None)
        monkeypatch.setattr(server, "warn_if_engrava_out_of_range", _record_check)
        monkeypatch.setattr(server, "build_server", _fake_build)

        server.main()

        assert order == ["check", "run"]


def _marked(
    route: _ActiveRoute | None,
    cause: BaseException,
    database_path: str | None = None,
    *,
    read_only: bool = False,
) -> _StartupResolutionError:
    """Build a ``_StartupResolutionError`` chained from ``cause``, as ``lifespan`` raises it."""
    marker = _StartupResolutionError(route, database_path, read_only=read_only)
    marker.__cause__ = cause
    return marker


class TestMainStartupFailureSummary:
    """A recognised store-resolution failure prints a short summary, then exits.

    ``build_server().run()`` is faked to raise directly, carrying the same
    ``BaseExceptionGroup`` wrapping a real lifespan failure always arrives in
    (anyio wraps once per task-group boundary crossed -- see
    ``engrava_mcp.config._single_leaf_exception``), so these tests drive
    ``main`` exactly the shape it receives in production. The exception
    inside the group is ``_marked(...)`` where the real ``lifespan`` would
    have marked one -- never the raw cause directly -- matching how
    ``lifespan`` raises it (see ``TestOperationalErrorAfterStartup`` for
    what happens to the same raw type, unmarked).
    """

    def _fail_run_with(
        self, monkeypatch: pytest.MonkeyPatch, exc: BaseException
    ) -> BaseExceptionGroup[BaseException]:
        wrapped = BaseExceptionGroup("unhandled errors in a TaskGroup (1 sub-exception)", [exc])

        class _FailingServer:
            def __init__(self, *, handle_sigint: bool = False, log_redactor: object = None) -> None:
                del handle_sigint, log_redactor  # main() passes both; irrelevant here

            def run(self) -> None:
                raise wrapped

        monkeypatch.setattr(server, "warn_if_engrava_out_of_range", lambda: None)
        monkeypatch.setattr(server, "build_server", _FailingServer)
        return wrapped

    def test_recognised_failure_prints_one_line_and_exits_1(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")
        cause = sqlite3.OperationalError("unable to open database file")
        self._fail_run_with(monkeypatch, _marked(route, cause))

        with pytest.raises(SystemExit) as excinfo:
            server.main()

        assert excinfo.value.code == 1
        captured = capsys.readouterr()
        # Nothing but MCP protocol traffic belongs on stdout.
        assert captured.out == ""
        assert (
            "engrava-mcp: A SQLite operation failed while opening the store selected by "
            f"{DB_PATH_ENV_VAR}: unable to open database file" in captured.err
        )
        assert "/nonexistent/dir/x.db" not in captured.err
        assert "Traceback" not in captured.err

    def test_debug_mode_adds_the_path_and_the_traceback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")
        cause = sqlite3.OperationalError("unable to open database file")
        self._fail_run_with(monkeypatch, _marked(route, cause))

        with pytest.raises(SystemExit) as excinfo:
            server.main()

        assert excinfo.value.code == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "/nonexistent/dir/x.db" in captured.err
        assert "Traceback" in captured.err
        assert "sqlite3.OperationalError" in captured.err

    def test_unrecognised_failure_propagates_with_its_full_traceback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # A failure this module's summary does not recognise must not be
        # flattened into a misleading one-liner -- it keeps its original
        # type and its full detail.
        class _UnrelatedBugError(RuntimeError):
            """Stands in for a bug this feature has no business describing."""

        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        boom = _UnrelatedBugError("not a resolution failure at all")
        wrapped = self._fail_run_with(monkeypatch, boom)

        with pytest.raises(BaseExceptionGroup) as excinfo:
            server.main()

        assert excinfo.value is wrapped

    def test_more_than_one_concurrent_failure_propagates_with_its_full_traceback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Two recognised-looking failures at once are not this module's to
        # collapse into one line either -- a concurrent failure keeps its
        # full group, not a summary of just one of them.
        monkeypatch.setattr(server, "warn_if_engrava_out_of_range", lambda: None)
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")
        group = BaseExceptionGroup(
            "g",
            [
                _marked(route, sqlite3.OperationalError("unable to open database file")),
                _marked(route, sqlite3.OperationalError("unable to open database file")),
            ],
        )

        class _FailingServer:
            def __init__(self, *, handle_sigint: bool = False, log_redactor: object = None) -> None:
                del handle_sigint, log_redactor  # main() passes both; irrelevant here

            def run(self) -> None:
                raise group

        monkeypatch.setattr(server, "build_server", _FailingServer)

        with pytest.raises(BaseExceptionGroup) as excinfo:
            server.main()

        assert excinfo.value is group

    def test_a_concurrent_failure_inside_resolve_store_propagates_with_its_full_traceback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # One marker, chained from a cause that is itself a multi-leaf group
        # (resolve_store's own callee ran a task group and raised two
        # failures) -- this must not print a one-line summary naming only
        # "ExceptionGroup" and nothing else; the full group, both leaves
        # included, must be what main() re-raises.
        monkeypatch.setattr(server, "warn_if_engrava_out_of_range", lambda: None)
        route = _ActiveRoute(CONFIG_ENV_VAR, "/nonexistent/engrava.yaml")
        concurrent_failure = BaseExceptionGroup(
            "concurrent failures",
            [RuntimeError("first failure"), RuntimeError("second failure")],
        )
        wrapped = self._fail_run_with(monkeypatch, _marked(route, concurrent_failure))

        with pytest.raises(BaseExceptionGroup) as excinfo:
            server.main()

        assert excinfo.value is wrapped
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""

    def test_the_summary_and_exit_status_leave_the_disposition_restored(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A recognised failure's summary and exit status still end in the restoring ``finally``.

        The summary and the exit status are what the tests above pin; this
        shows that this ending, the recognised-failure summary rather than an
        unrecognised re-raise, also puts back the SIGINT disposition found
        before ``main`` installed its handler.
        """
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")
        cause = sqlite3.OperationalError("unable to open database file")
        self._fail_run_with(monkeypatch, _marked(route, cause))

        def _disposition_before_main(_signum: int, _frame: object) -> None:
            pass

        signal.signal(signal.SIGINT, _disposition_before_main)
        try:
            with pytest.raises(SystemExit) as excinfo:
                server.main()

            assert excinfo.value.code == 1
            captured = capsys.readouterr()
            assert captured.out == ""
            assert (
                "engrava-mcp: A SQLite operation failed while opening the store selected by "
                f"{DB_PATH_ENV_VAR}: unable to open database file" in captured.err
            )
            # main()'s finally restores what it found.
            assert signal.getsignal(signal.SIGINT) is _disposition_before_main
        finally:
            signal.signal(signal.SIGINT, signal.default_int_handler)


def _handler_before_the_server(_signum: int, _frame: object) -> None:
    """Stand in for the SIGINT disposition found before a startup failure is reported."""


@pytest.fixture
def sigint_before_the_server() -> Iterator[None]:
    """Install a known SIGINT handler for a test, and put back whatever was there.

    Yields:
        Nothing; the handler is :func:`_handler_before_the_server`.

    """
    original = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handler_before_the_server)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, original)


@pytest.mark.usefixtures("sigint_before_the_server")
class TestSigintWhileAStartupFailureIsReported:
    """A SIGINT is ignored while a startup failure's summary is written, and then only.

    These call ``_run_server`` itself, not ``main``, whose own ``finally`` would put the
    original disposition back whatever ``_run_server`` did, so that what ``_run_server``
    leaves behind is what is read.
    """

    @staticmethod
    def _fail_with(monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> None:
        wrapped = BaseExceptionGroup("unhandled errors in a TaskGroup (1 sub-exception)", [exc])

        class _FailingServer:
            def __init__(self, *, handle_sigint: bool = False, log_redactor: object = None) -> None:
                del handle_sigint, log_redactor

            def run(self) -> None:
                raise wrapped

        monkeypatch.setattr(server, "warn_if_engrava_out_of_range", lambda: None)
        monkeypatch.setattr(server, "build_server", _FailingServer)

    @staticmethod
    def _recognised() -> _StartupResolutionError:
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")
        return _marked(route, sqlite3.OperationalError("unable to open database file"))

    @pytest.mark.parametrize("debug", [False, True], ids=["default", "debug"])
    def test_it_is_ignored_from_the_failure_to_the_end_of_its_summary_and_put_back(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        debug: bool,
    ) -> None:
        if debug:
            monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        else:
            monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        self._fail_with(monkeypatch, self._recognised())
        seen: dict[str, object] = {}
        real_describe = server._describe_resolution_failure
        real_print_exception = traceback.print_exception

        def describing(exc: BaseException) -> str | None:
            seen["build"] = signal.getsignal(signal.SIGINT)
            return real_describe(exc)

        def writing(text: str, *, file: TextIO) -> None:
            seen["write"] = signal.getsignal(signal.SIGINT)
            print(text, file=file)

        def printing_the_traceback(exc: BaseException, *, file: TextIO) -> None:
            seen["traceback"] = signal.getsignal(signal.SIGINT)
            real_print_exception(exc, file=file)

        monkeypatch.setattr(server, "_describe_resolution_failure", describing)
        monkeypatch.setattr(server, "print", writing, raising=False)
        monkeypatch.setattr(traceback, "print_exception", printing_the_traceback)

        with pytest.raises(SystemExit) as stopped:
            server._run_server(PathRedactor())

        assert stopped.value.code == 1
        assert signal.getsignal(signal.SIGINT) is _handler_before_the_server
        assert seen == {
            "build": signal.SIG_IGN,
            "write": signal.SIG_IGN,
            **({"traceback": signal.SIG_IGN} if debug else {}),
        }
        assert "engrava-mcp:" in capsys.readouterr().err

    def test_it_is_put_back_when_the_summary_cannot_be_written(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fail_with(monkeypatch, self._recognised())

        def failing(_exc: BaseException) -> str:
            msg = "the summary could not be built"
            raise RuntimeError(msg)

        monkeypatch.setattr(server, "_describe_resolution_failure", failing)

        with pytest.raises(RuntimeError, match="could not be built"):
            server._run_server(PathRedactor())

        assert signal.getsignal(signal.SIGINT) is _handler_before_the_server

    def test_a_failure_that_is_not_a_startup_failure_leaves_it_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fail_with(monkeypatch, RuntimeError("not a resolution failure"))
        changes: list[object] = []
        real_signal: Callable[..., object] = signal.signal

        def recording(signalnum: int, handler: object) -> object:
            changes.append(handler)
            return real_signal(signalnum, handler)

        monkeypatch.setattr(signal, "signal", recording)

        with pytest.raises(BaseExceptionGroup):
            server._run_server(PathRedactor())

        assert changes == []
        assert signal.getsignal(signal.SIGINT) is _handler_before_the_server


class TestOperationalErrorAfterStartup:
    """Provenance, not type: the same raw exception type is summarised only when marked.

    ``main`` (via ``_describe_resolution_failure``) recognises only
    ``_StartupResolutionError``, which only ``lifespan``'s own wrapper around
    its one call to ``resolve_store`` ever raises. A ``sqlite3.OperationalError``
    or ``ConfigError`` from anywhere else -- a tool call, the shutdown close --
    reaches here unmarked and must keep its full detail, not be mistaken for a
    misconfigured deployment.
    """

    def test_operational_error_raised_after_startup_is_not_summarised(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")
        monkeypatch.setattr(server, "warn_if_engrava_out_of_range", lambda: None)
        # Same exception type and text the DB_PATH route's own startup
        # failure would raise -- but unmarked, as it would be coming from
        # the shutdown close or a tool call rather than resolve_store itself.
        late_failure = sqlite3.OperationalError("unable to open database file")
        wrapped = BaseExceptionGroup("g", [late_failure])

        class _FailingServer:
            def __init__(self, *, handle_sigint: bool = False, log_redactor: object = None) -> None:
                del handle_sigint, log_redactor  # main() passes both; irrelevant here

            def run(self) -> None:
                raise wrapped

        monkeypatch.setattr(server, "build_server", _FailingServer)

        with pytest.raises(BaseExceptionGroup) as excinfo:
            server.main()

        assert excinfo.value is wrapped
