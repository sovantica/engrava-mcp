"""A read-only switch value the server does not understand stops the start.

``ENGRAVA_MCP_READ_ONLY`` is a safety switch.  Set to ``on``, ``enabled`` or ``2`` it used to start
a read-write server, which registered the write tools and opened the database for writing.  Now
``1``, ``true`` and ``yes`` mean read-only; an unset variable, an empty value, ``0``, ``false``
and ``no`` mean read-write; surrounding whitespace and case are ignored; any other value is
refused.

* the **values** cases build a server under each value and read the tools it registers, or the
  error ``build_server`` raises;
* the **resolve_store** cases call it directly: a refused value raises before the route is read
  and before anything is opened, and a given ``read_only`` never reads the variable;
* the **command** cases run the three launch commands and ``main`` itself: by default the server
  writes one line to standard error, and with ``ENGRAVA_MCP_DEBUG`` on the traceback after that
  line (``python -m engrava_mcp.server`` is preceded by Python's own runpy ``RuntimeWarning``,
  which those cases remove before they compare); status 1, nothing on standard output, nothing
  created, and the line comes before the engrava compatibility warning.
"""

from __future__ import annotations

import os
import signal
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NoReturn

import pytest
from engrava import ReadOnlyEngrava

from engrava_mcp import config, provider, server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR, StoreResolutionError, resolve_store
from engrava_mcp.provider import DEBUG_ENV_VAR, READ_ONLY_ENV_VAR
from tests.docs.harness import hermetic_env
from tests.test_command_line import (
    LAUNCH_ENTRIES,
    launch_command,
    run_with_open_stdin,
    without_module_run_warning,
)
from tests.test_gating import JOURNAL_TOOL_NAMES, READ_TOOL_NAMES, WRITE_TOOL_NAMES

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: What a refused value is told, as ``build_server`` and ``resolve_store`` raise it.
REFUSAL = (
    "ENGRAVA_MCP_READ_ONLY is set to a value it does not accept. Set it to 1, true or yes to "
    "open the store read-only, or to 0, false or no, or leave it empty, to open it read-write."
)

#: The line the command writes to standard error: the program name, then the same words.
COMMAND_LINE = f"engrava-mcp: {REFUSAL}"

#: Values that mean read-only, surrounding whitespace and case included.
READ_ONLY_VALUES = ["1", "true", "yes", "TRUE", " yes "]

#: Values that mean read-write: an empty value, whitespace only and the three words.
READ_WRITE_VALUES = ["", "  ", "0", "false", "no", "FALSE"]

#: Values that are not understood.
REFUSED_VALUES = ["on", "off", "maybe", "2", "enabled", "y", "t"]


@pytest.fixture(autouse=True)
def _no_inherited_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every case with no read-only value, no debug value and no store configured."""
    for name in (READ_ONLY_ENV_VAR, DEBUG_ENV_VAR, CONFIG_ENV_VAR, DB_PATH_ENV_VAR):
        monkeypatch.delenv(name, raising=False)


async def _registered_tools() -> set[str]:
    """The names of the tools a freshly built server registers."""
    return {tool.name for tool in await server.build_server().list_tools()}


class TestValuesThroughBuildServer:
    """``build_server`` reads the variable once and registers tools, or refuses it."""

    @pytest.mark.parametrize("value", READ_ONLY_VALUES)
    async def test_a_read_only_value_registers_only_the_read_tools(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, value)

        assert await _registered_tools() == READ_TOOL_NAMES

    @pytest.mark.parametrize("value", READ_WRITE_VALUES)
    async def test_a_read_write_value_registers_every_tool(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, value)

        assert await _registered_tools() == READ_TOOL_NAMES | WRITE_TOOL_NAMES | JOURNAL_TOOL_NAMES

    async def test_an_unset_variable_registers_every_tool(self) -> None:
        assert await _registered_tools() == READ_TOOL_NAMES | WRITE_TOOL_NAMES | JOURNAL_TOOL_NAMES

    @pytest.mark.parametrize("value", REFUSED_VALUES)
    def test_any_other_value_is_refused_and_nothing_is_opened(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
    ) -> None:
        directory = tmp_path / "store"
        directory.mkdir()
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(directory / "memory.db"))
        monkeypatch.setenv(READ_ONLY_ENV_VAR, value)

        with pytest.raises(StoreResolutionError) as refused:
            server.build_server()

        assert list(directory.iterdir()) == []
        assert str(refused.value) == REFUSAL

    def test_the_refusal_does_not_repeat_the_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "secret-value-zq")

        with pytest.raises(StoreResolutionError) as refused:
            server.build_server()

        assert str(refused.value) == REFUSAL

    def test_the_debug_switch_still_reads_a_value_it_does_not_understand_as_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for value in ("on", "enabled", "2", "maybe"):
            monkeypatch.setenv(DEBUG_ENV_VAR, value)

            assert server._debug_enabled() is False
        monkeypatch.setenv(DEBUG_ENV_VAR, " YES ")
        assert server._debug_enabled() is True


@dataclass
class SwitchReads:
    """What asked for the read-only switch, as :func:`switch_reads` recorded it."""

    #: One entry per call of ``config._read_only_enabled``, the function that decides it.
    decisions: list[str] = field(default_factory=list)
    #: Every variable name given to ``provider._normalised_value``, the one function that
    #: reads a switch from the environment.
    names: list[str] = field(default_factory=list)


class TestResolveStoreDirectly:
    """``resolve_store`` without ``read_only`` refuses a value before it reads the route."""

    @pytest.fixture
    def route_reads(self, monkeypatch: pytest.MonkeyPatch) -> list[object]:
        """Record every call of the function that reads the route from the environment.

        The call is recorded on entry, before the real function runs, so a read that goes
        on to raise is recorded as well.
        """
        calls: list[object] = []
        real = config._active_route

        def recorded() -> object:
            calls.append(object())
            return real()

        monkeypatch.setattr(config, "_active_route", recorded)
        return calls

    @pytest.fixture
    def switch_reads(self, monkeypatch: pytest.MonkeyPatch) -> SwitchReads:
        """Record every read of the read-only switch, wherever it is made.

        ``resolve_store`` looks ``_read_only_enabled`` up in ``config``, and both
        ``provider._read_only_setting`` and ``provider._env_var_enabled`` look
        ``_normalised_value`` up in ``provider``: those two bindings are replaced.  No other
        code in the package reads a switch from the environment by a name it is given.
        """
        reads = SwitchReads()
        real_enabled = config._read_only_enabled
        real_value = provider._normalised_value

        def decided() -> bool:
            reads.decisions.append("_read_only_enabled")
            return real_enabled()

        def read(name: str) -> str:
            reads.names.append(name)
            return real_value(name)

        monkeypatch.setattr(config, "_read_only_enabled", decided)
        monkeypatch.setattr(provider, "_normalised_value", read)
        return reads

    async def test_a_refused_value_raises_before_the_route_is_read(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route_reads: list[object]
    ) -> None:
        directory = tmp_path / "store"
        directory.mkdir()
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(directory / "memory.db"))
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "on")

        with pytest.raises(StoreResolutionError) as refused:
            await resolve_store()

        assert route_reads == []
        assert list(directory.iterdir()) == []
        assert str(refused.value) == REFUSAL

    async def test_a_given_mode_is_used_and_the_variable_is_not_read(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        route_reads: list[object],
        switch_reads: SwitchReads,
    ) -> None:
        directory = tmp_path / "store"
        directory.mkdir()
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(directory / "memory.db"))
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "on")

        read_write = await resolve_store(read_only=False)
        await read_write.aclose()
        assert (directory / "memory.db").is_file()
        read_only = await resolve_store(read_only=True)
        try:
            assert isinstance(read_only.store, ReadOnlyEngrava)
        finally:
            await read_only.aclose()

        assert not isinstance(read_write.store, ReadOnlyEngrava)
        assert len(route_reads) == 2
        assert switch_reads.decisions == []
        assert READ_ONLY_ENV_VAR not in switch_reads.names

    async def test_the_variable_is_read_once_when_no_mode_is_given(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, switch_reads: SwitchReads
    ) -> None:
        directory = tmp_path / "store"
        directory.mkdir()
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(directory / "memory.db"))
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "no")

        resolved = await resolve_store()
        await resolved.aclose()

        assert switch_reads.decisions == ["_read_only_enabled"]
        assert switch_reads.names.count(READ_ONLY_ENV_VAR) == 1

    async def test_a_value_that_is_understood_resolves_in_its_mode(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        directory = tmp_path / "store"
        directory.mkdir()
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(directory / "memory.db"))
        monkeypatch.setenv(READ_ONLY_ENV_VAR, " No ")

        created = await resolve_store()
        await created.aclose()
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "YES")
        opened = await resolve_store()
        try:
            assert isinstance(opened.store, ReadOnlyEngrava)
        finally:
            await opened.aclose()

        assert not isinstance(created.store, ReadOnlyEngrava)


def _forbidden(name: str) -> Callable[..., NoReturn]:
    """A stand-in that fails the test when the launch work it replaces is done."""

    def stub(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail(f"{name} was called by a start that the read-only value stops")

    return stub


class TestInProcess:
    """``main`` checks the value first, before the compatibility warning and before the build."""

    def test_a_refused_value_ends_the_start_before_the_warning_and_the_build(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["engrava-mcp"])
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "on")
        monkeypatch.setattr(
            server, "warn_if_engrava_out_of_range", _forbidden("warn_if_engrava_out_of_range")
        )
        monkeypatch.setattr(server, "build_server", _forbidden("build_server"))
        monkeypatch.setattr(signal, "signal", _forbidden("signal.signal"))

        with pytest.raises(SystemExit) as ended:
            server.main()

        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", f"{COMMAND_LINE}\n")
        assert ended.value.code == 1

    def test_the_traceback_follows_the_line_when_debugging(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["engrava-mcp"])
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "enabled")
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        monkeypatch.setattr(server, "build_server", _forbidden("build_server"))

        with pytest.raises(SystemExit) as ended:
            server.main()

        captured = capsys.readouterr()
        first, _, rest = captured.err.partition("\n")
        assert captured.out == ""
        assert first == COMMAND_LINE
        assert rest.startswith("Traceback (most recent call last):\n")
        assert rest.rstrip("\n").endswith(f"StoreResolutionError: {REFUSAL}")
        assert ended.value.code == 1

    @pytest.mark.parametrize("value", ["1", "no", ""])
    def test_a_value_that_is_understood_reaches_the_warning_first(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], value: str
    ) -> None:
        class ReachedTheWarning(Exception):  # noqa: N818 -- a marker for the test, not an error
            """Raised by the stand-in for the compatibility warning."""

        def warning() -> NoReturn:
            raise ReachedTheWarning

        monkeypatch.setattr(sys, "argv", ["engrava-mcp"])
        monkeypatch.setenv(READ_ONLY_ENV_VAR, value)
        monkeypatch.setattr(server, "warn_if_engrava_out_of_range", warning)
        monkeypatch.setattr(server, "build_server", _forbidden("build_server"))

        with pytest.raises(ReachedTheWarning):
            server.main()

        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", "")


@pytest.mark.integration
@pytest.mark.parametrize("debug", [False, True], ids=["default", "debug"])
@pytest.mark.parametrize("entry", LAUNCH_ENTRIES)
def test_every_launch_command_stops_with_the_refusal_and_creates_nothing(
    tmp_path: Path, entry: str, debug: bool
) -> None:
    store_directory = tmp_path / "store"
    store_directory.mkdir()
    working_directory = tmp_path / "cwd"
    working_directory.mkdir()
    extra = {
        DB_PATH_ENV_VAR: str(store_directory / "memory.db"),
        READ_ONLY_ENV_VAR: "on",
        **({DEBUG_ENV_VAR: "1"} if debug else {}),
    }

    finished = run_with_open_stdin(
        launch_command(entry),
        hermetic_env(tmp_path / "home", extra),
        working_directory,
        label=f"{entry} with ENGRAVA_MCP_READ_ONLY=on",
    )

    assert list(store_directory.iterdir()) == [], "the command created a file for the store"
    assert list(working_directory.iterdir()) == []
    stderr = finished.stderr
    if entry == "python-m-engrava_mcp.server":
        stderr = without_module_run_warning(stderr)
    first, newline, rest = stderr.partition(os.linesep)
    assert finished.stdout == ""
    assert (first, newline) == (COMMAND_LINE, os.linesep)
    if debug:
        assert rest.startswith("Traceback (most recent call last):")
        assert rest.rstrip().endswith(f"StoreResolutionError: {REFUSAL}")
    else:
        assert rest == ""
    assert finished.status == 1
