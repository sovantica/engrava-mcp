"""``engrava-mcp`` reads its command line before it does anything else.

``-h``, ``--help``, ``-V`` and ``--version`` alone print and exit 0; any other argument ends the
start with status 2. None of it resolves a store, installs a signal handler or reads standard
input, so the cases here show both the output and that nothing the launch would have done was done.

The ``TestInProcess`` cases run ``main`` with ``sys.argv`` set and the signal handler, the store and
the redactor replaced by stubs that fail the test when they are called; the empty-list case calls
``_answer_command_line`` directly, and the manifest case runs ``main`` without the stubs. The
subprocess cases run the three launch commands, and the watch cases run ``main`` in a child
interpreter that records the files a configured store would open.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import linecache
import os
import re
import signal
import sqlite3
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest

from engrava_mcp import server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from tests.docs.harness import hermetic_env
from tests.test_server_manifest import _manifest_environment_variables

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

#: What ``--help`` prints, exactly.
HELP_TEXT = """\
usage: engrava-mcp [-h] [-V]

Serve an engrava memory store to an MCP client over stdio. The client starts
this command and sets its environment: ENGRAVA_DB_PATH or ENGRAVA_MCP_CONFIG
is required.

options:
  -h, --help     show this help message and exit
  -V, --version  show program's version number and exit

environment variables:
  ENGRAVA_DB_PATH        the SQLite database file; use an absolute path
  ENGRAVA_MCP_CONFIG     an engrava.yaml; takes precedence over ENGRAVA_DB_PATH
  ENGRAVA_MCP_READ_ONLY  1, true or yes: no write tools; opens the database read-only
  ENGRAVA_MCP_DEBUG      1, true or yes: detailed startup diagnostics; logs show paths

Documentation: https://docs.engrava.ai/guides/mcp/
"""

#: The first line of what a refused command line writes to standard error.
USAGE_LINE = "usage: engrava-mcp [-h] [-V]\n"

#: The message for a command line that argparse accepts but that is not exactly one of the four
#: arguments.
ONE_ARGUMENT = "give only one of -h, --help, -V or --version"

#: Command lines that are refused, each with the message ``engrava-mcp: error:`` carries.
REFUSED = [
    pytest.param(["--bogus"], "unrecognized arguments: --bogus", id="unknown-option"),
    pytest.param(["--vers"], "unrecognized arguments: --vers", id="abbreviation"),
    pytest.param(["serve"], "unrecognized arguments: serve", id="positional"),
    pytest.param(
        ["--bogus", "--help"], "unrecognized arguments: --bogus", id="unknown-option-before-help"
    ),
    pytest.param(
        ["--version", "serve"], "unrecognized arguments: serve", id="positional-after-version"
    ),
    pytest.param(
        ["--help=x"], "argument -h/--help: ignored explicit argument 'x'", id="value-for-a-flag"
    ),
    pytest.param(["-hV"], ONE_ARGUMENT, id="help-and-version-cluster"),
    pytest.param(["-hh"], ONE_ARGUMENT, id="help-cluster"),
    pytest.param(["-VV"], ONE_ARGUMENT, id="version-cluster"),
    pytest.param(["-h", "-h"], ONE_ARGUMENT, id="help-repeated"),
    pytest.param(["--help", "--version"], ONE_ARGUMENT, id="help-and-version"),
]


def refusal(message: str) -> str:
    """The standard error of a refused command line, as ``engrava-mcp`` writes it."""
    return f"{USAGE_LINE}engrava-mcp: error: {message}\n"


def version_line(engrava_version: str | None = None) -> str:
    """The line ``--version`` prints, built from the installed versions and not from a literal."""
    installed = engrava_version or importlib.metadata.version("engrava")
    return f"engrava-mcp {server._server_version()} (engrava {installed})\n"


@pytest.fixture(autouse=True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove what could change argparse's text: color, language and the terminal's width."""
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("LC_ALL", "C")
    for name in ("FORCE_COLOR", "PYTHON_COLORS", "LANGUAGE", "COLUMNS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def launch_work_is_forbidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every piece of the launch with a stub that fails the test when it is called."""

    def forbidden(name: str) -> Callable[..., NoReturn]:
        def stub(*_args: object, **_kwargs: object) -> NoReturn:
            pytest.fail(f"{name} was called by a command line that ends the process")

        return stub

    monkeypatch.setattr(signal, "signal", forbidden("signal.signal"))
    monkeypatch.setattr(server._sigint_state, "reset", forbidden("_sigint_state.reset"))
    monkeypatch.setattr(
        server, "warn_if_engrava_out_of_range", forbidden("warn_if_engrava_out_of_range")
    )
    monkeypatch.setattr(server, "build_server", forbidden("build_server"))
    monkeypatch.setattr(server, "PathRedactor", forbidden("PathRedactor"))


def run_main(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> object:
    """Run ``main`` with this command line, which must end the process, and return its status."""
    monkeypatch.setattr(sys, "argv", ["engrava-mcp", *arguments])
    with pytest.raises(SystemExit) as ended:
        server.main()
    return ended.value.code


@pytest.mark.usefixtures("launch_work_is_forbidden")
class TestInProcess:
    """``main`` answers the command line itself, with the launch work replaced by stubs."""

    @pytest.mark.parametrize("flag", ["-h", "--help"])
    def test_help_prints_the_help_text_and_exits_zero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
    ) -> None:
        status = run_main(monkeypatch, flag)

        captured = capsys.readouterr()
        assert captured.out == HELP_TEXT
        assert captured.err == ""
        assert status == 0

    def test_the_help_text_does_not_depend_on_the_terminal_width(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("COLUMNS", "20")

        status = run_main(monkeypatch, "--help")

        captured = capsys.readouterr()
        assert captured.out == HELP_TEXT
        assert captured.err == ""
        assert status == 0

    @pytest.mark.parametrize("flag", ["-V", "--version"])
    def test_version_prints_both_versions_and_exits_zero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str
    ) -> None:
        status = run_main(monkeypatch, flag)

        captured = capsys.readouterr()
        assert captured.out == version_line()
        assert captured.err == ""
        assert status == 0

    def test_version_names_the_version_the_server_advertises(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(server, "_server_version", lambda: "4.5.6")

        run_main(monkeypatch, "--version")

        assert capsys.readouterr().out.startswith("engrava-mcp 4.5.6 (engrava ")

    def test_version_says_unknown_when_engrava_has_no_distribution_metadata(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        real_version = importlib.metadata.version

        def version(name: str) -> str:
            if name == "engrava":
                raise importlib.metadata.PackageNotFoundError(name)
            return real_version(name)

        monkeypatch.setattr(importlib.metadata, "version", version)

        status = run_main(monkeypatch, "--version")

        captured = capsys.readouterr()
        assert captured.out == version_line("unknown")
        assert captured.out.endswith(" (engrava unknown)\n")
        assert captured.err == ""
        assert status == 0

    @pytest.mark.parametrize(("arguments", "message"), REFUSED)
    def test_any_other_command_line_exits_two_with_a_usage_line_and_a_message(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        arguments: list[str],
        message: str,
    ) -> None:
        status = run_main(monkeypatch, *arguments)

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == refusal(message)
        assert status == 2

    def test_a_command_line_without_arguments_is_not_answered(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert server._answer_command_line([]) is None

        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", "")


def test_the_help_lists_the_variables_the_manifest_declares_in_the_same_order(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    status = run_main(monkeypatch, "--help")

    printed = capsys.readouterr().out
    _, _, after_heading = printed.partition("environment variables:\n")
    section = after_heading.split("\n\n", 1)[0]
    in_help = [line.split()[0] for line in section.splitlines()]
    declared = [entry["name"] for entry in _manifest_environment_variables()]
    assert in_help == declared
    assert status == 0


#: How long a launched command may run before the test fails: a server that started is waiting
#: on standard input, and only this ends it.
TIMEOUT_SECONDS = 60

#: What Python writes before ``main`` runs when ``python -m engrava_mcp.server`` is the command:
#: the package imports the module the run then executes.
RUNPY_WARNING = (
    "RuntimeWarning: 'engrava_mcp.server' found in sys.modules after import of package "
    "'engrava_mcp'"
)


#: How the warning's first line starts: the file and the line it is reported at.
RUNPY_WARNING_LOCATION = re.compile(r"(?P<filename>.+):(?P<lineno>\d+): RuntimeWarning: ")


@dataclass(frozen=True)
class Finished:
    """What a launched command left: its status and the text it wrote."""

    status: int
    stdout: str
    stderr: str


def console_script() -> Path:
    """The ``engrava-mcp`` script of the environment the tests run in.

    pip puts a console script in the scripts directory of the interpreter that runs it, in a
    virtual environment and in a base Windows installation alike. The test fails when it is
    missing: a skipped launch test reads as a pass.
    """
    name = "engrava-mcp.exe" if sys.platform == "win32" else "engrava-mcp"
    script = Path(sysconfig.get_path("scripts")) / name
    assert script.is_file(), f"the console script {script} is not installed in this environment"
    return script


#: The three commands that start the server, by the name a case is parametrized with.
LAUNCH_ENTRIES = ("console-script", "python-m-engrava_mcp", "python-m-engrava_mcp.server")


def launch_command(entry: str) -> list[str]:
    """The command named by one of :data:`LAUNCH_ENTRIES`."""
    if entry == "console-script":
        return [str(console_script())]
    if entry == "python-m-engrava_mcp":
        return [sys.executable, "-m", "engrava_mcp"]
    return [sys.executable, "-m", "engrava_mcp.server"]


def run_with_open_stdin(
    command: list[str], env: Mapping[str, str], cwd: Path, *, label: str
) -> Finished:
    """Run a command whose standard input is a pipe that the test keeps open.

    A server that starts blocks reading it; one that answers the command line never does. The
    run fails when it lasts longer than :data:`TIMEOUT_SECONDS`. The output is captured as bytes
    and decoded without any newline translation, so a stray carriage return stays in the text.
    ``PYTHONIOENCODING`` is set so that the child writes UTF-8 on every platform, as the decode
    below expects, whatever code page a redirected stream would use by default.
    """
    read_end, write_end = os.pipe()
    try:
        try:
            done = subprocess.run(  # noqa: S603 - this interpreter and its own console script
                command,
                env={**env, "PYTHONIOENCODING": "utf-8"},
                cwd=cwd,
                stdin=read_end,
                capture_output=True,
                check=False,
                timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            pytest.fail(f"{label} was still running after {TIMEOUT_SECONDS} seconds")
    finally:
        os.close(read_end)
        os.close(write_end)
    return Finished(done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8"))


def expected_for(argument: str) -> Finished:
    """What every launch command writes for one of the three arguments the cases use.

    A child's text-mode standard streams end each line with :data:`os.linesep`, which is what the
    captured bytes hold: ``\\n`` on Linux and macOS, ``\\r\\n`` on Windows.
    """
    if argument == "--help":
        return Finished(0, HELP_TEXT.replace("\n", os.linesep), "")
    if argument == "--version":
        return Finished(0, version_line().replace("\n", os.linesep), "")
    message = refusal("unrecognized arguments: --bogus")
    return Finished(2, "", message.replace("\n", os.linesep))


def without_module_run_warning(stderr: str) -> str:
    """Remove Python's own warning from the start of what ``python -m engrava_mcp.server`` wrote.

    ``warnings`` writes ``<file>:<line>: RuntimeWarning: <message>`` and, only when ``linecache``
    has that source line, one more line: two spaces and the line stripped. That line goes with the
    warning; any other line that follows stays, so the comparison that comes next sees it. The
    text is as the child wrote it, each line ending in :data:`os.linesep`.
    """
    first, _, rest = stderr.partition(os.linesep)
    located = RUNPY_WARNING_LOCATION.match(first)
    assert located is not None, f"standard error does not begin with a warning: {stderr!r}"
    assert RUNPY_WARNING in first, f"standard error does not begin with the warning: {stderr!r}"
    source = linecache.getline(located["filename"], int(located["lineno"])).strip()
    source_line = f"  {source}{os.linesep}"
    if source and rest.startswith(source_line):
        rest = rest[len(source_line) :]
    return rest


def runpy_warning_line(location: str) -> str:
    """The first line of Python's module-run warning, reported at ``location`` (``file:line``)."""
    return (
        f"{location}: {RUNPY_WARNING}, but prior to execution of 'engrava_mcp.server'; "
        f"this may result in unpredictable behaviour{os.linesep}"
    )


class TestWithoutModuleRunWarning:
    """The helper drops the warning and the one source line that belongs to it, nothing else."""

    DIAGNOSTIC = f"  unexpected application diagnostic{os.linesep}"
    REFUSAL = refusal("unrecognized arguments: --bogus").replace("\n", os.linesep)

    @pytest.fixture
    def source_location(self, tmp_path: Path) -> str:
        """A location with a real source line, ``x = 1``, which ``linecache`` can read."""
        source_file = tmp_path / "warns.py"
        source_file.write_text("x = 1\n", encoding="utf-8")
        assert linecache.getline(str(source_file), 1) == "x = 1\n"
        return f"{source_file}:1"

    def test_the_source_line_that_belongs_to_the_warning_is_dropped(
        self, source_location: str
    ) -> None:
        source_line = f"  x = 1{os.linesep}"
        stderr = runpy_warning_line(source_location) + source_line + self.REFUSAL

        assert without_module_run_warning(stderr) == self.REFUSAL

    def test_an_indented_line_that_is_not_the_source_line_stays(self, source_location: str) -> None:
        stderr = runpy_warning_line(source_location) + self.DIAGNOSTIC + self.REFUSAL

        stripped = without_module_run_warning(stderr)

        assert stripped == self.DIAGNOSTIC + self.REFUSAL

    def test_nothing_but_the_warning_goes_when_it_has_no_source_line(self) -> None:
        stderr = runpy_warning_line("<frozen runpy>:128") + self.DIAGNOSTIC + self.REFUSAL

        assert without_module_run_warning(stderr) == self.DIAGNOSTIC + self.REFUSAL


@pytest.mark.integration
@pytest.mark.parametrize("argument", ["--help", "--version", "--bogus"])
@pytest.mark.parametrize("entry", LAUNCH_ENTRIES)
def test_every_launch_command_answers_without_starting_the_server(
    tmp_path: Path, entry: str, argument: str
) -> None:
    store_directory = tmp_path / "store"
    store_directory.mkdir()
    working_directory = tmp_path / "cwd"
    working_directory.mkdir()
    env = hermetic_env(
        tmp_path / "home",
        {"NO_COLOR": "1", DB_PATH_ENV_VAR: str(store_directory / "memory.db")},
    )

    finished = run_with_open_stdin(
        [*launch_command(entry), argument], env, working_directory, label=f"{entry} {argument}"
    )

    assert list(store_directory.iterdir()) == [], "the command created a file for the store"
    expected = expected_for(argument)
    stderr = finished.stderr
    if entry == "python-m-engrava_mcp.server":
        stderr = without_module_run_warning(stderr)
    assert finished.stdout == expected.stdout
    assert stderr == expected.stderr
    assert finished.status == expected.status


#: Run in a child interpreter: records every ``sqlite3.connect`` and every ``open`` of the watched
#: file or its ``-wal``, ``-shm`` and ``-journal`` sidecars, then calls ``main`` with one argument.
#: The record is written whatever way ``main`` ends, ``SystemExit`` included, to a file that is not
#: watched. ``preliminary`` makes the script touch the watched file itself first, which shows the
#: hook sees what it is meant to see.
WATCH_SCRIPT = """
import json
import os
import sqlite3
import sys

record_path, watched, argument, preliminary = sys.argv[1:5]
watched_paths = {
    os.path.realpath(watched + suffix) for suffix in ("", "-wal", "-shm", "-journal")
}
events = []


def record_event(event, arguments):
    if event == "sqlite3.connect":
        events.append([event, str(arguments[0])])
    elif event == "open":
        target = arguments[0]
        if isinstance(target, int):
            return
        try:
            path = os.fsdecode(target)
            resolved = os.path.realpath(path)
        except (TypeError, ValueError):
            return
        if resolved in watched_paths:
            events.append([event, path])


sys.addaudithook(record_event)

if preliminary == "read-configuration":
    with open(watched, encoding="utf-8") as handle:
        handle.read()
elif preliminary == "read-database":
    with open(watched, "rb") as handle:
        handle.read(16)
    sqlite3.connect(watched).close()

sys.argv = ["engrava-mcp", argument]
try:
    from engrava_mcp import server

    server.main()
finally:
    with open(record_path, "w", encoding="utf-8") as handle:
        json.dump(events, handle)
"""


@dataclass(frozen=True)
class Route:
    """The store a case configures: the variable that names it, and the file it points at."""

    variable: str
    watched: Path
    store_directory: Path

    def snapshot(self) -> tuple[bytes, list[str], list[str]]:
        """The watched file's bytes and the listing of its directory and of the store directory."""
        return (
            self.watched.read_bytes(),
            sorted(entry.name for entry in self.watched.parent.iterdir()),
            sorted(entry.name for entry in self.store_directory.iterdir()),
        )


def prepare_route(tmp_path: Path, kind: str) -> Route:
    """Build the store a route reads, in directories of the case's own.

    Args:
        tmp_path: The case's directory.
        kind: ``configuration`` (``ENGRAVA_MCP_CONFIG`` names a valid ``engrava.yaml`` whose
            database does not exist, in an empty directory) or ``database`` (``ENGRAVA_DB_PATH``
            names an existing SQLite database made with the standard library).

    Returns:
        The route.

    """
    store_directory = tmp_path / "store"
    store_directory.mkdir()
    if kind == "configuration":
        configuration = tmp_path / "config" / "engrava.yaml"
        configuration.parent.mkdir()
        configuration.write_text(
            f"database:\n  path: {json.dumps(str(store_directory / 'memory.db'))}\n",
            encoding="utf-8",
        )
        return Route(CONFIG_ENV_VAR, configuration, store_directory)
    database = store_directory / "memory.db"
    with contextlib.closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE note (body TEXT)")
        connection.execute("INSERT INTO note VALUES ('kept')")
    return Route(DB_PATH_ENV_VAR, database, store_directory)


@dataclass(frozen=True)
class WatchedRun:
    """One watched launch: what the child recorded, and what it wrote."""

    events: list[list[str]]
    finished: Finished


def run_watched(
    tmp_path: Path, route: Route, argument: str, *, preliminary: str = "none"
) -> WatchedRun:
    """Run ``main`` with one argument in a child that watches the route's watched file.

    Args:
        tmp_path: The case's directory.
        route: The store the child is configured with.
        argument: The one command-line argument ``main`` is given.
        preliminary: What the script does to the watched file before it calls ``main``.

    Returns:
        What the child recorded and wrote.

    """
    record = tmp_path / "record" / "events.json"
    record.parent.mkdir()
    working_directory = tmp_path / "cwd"
    working_directory.mkdir()
    env = hermetic_env(tmp_path / "home", {"NO_COLOR": "1", route.variable: str(route.watched)})
    finished = run_with_open_stdin(
        [
            sys.executable,
            "-c",
            WATCH_SCRIPT,
            str(record),
            str(route.watched),
            argument,
            preliminary,
        ],
        env,
        working_directory,
        label=f"{route.variable} route, {argument}",
    )
    assert record.is_file(), f"the child wrote no record: {finished.stderr}"
    return WatchedRun(json.loads(record.read_text(encoding="utf-8")), finished)


@pytest.mark.integration
@pytest.mark.parametrize("argument", ["--help", "--version", "--bogus"])
@pytest.mark.parametrize("kind", ["configuration", "database"])
def test_the_configured_store_is_neither_read_nor_opened_to_answer_the_command_line(
    tmp_path: Path, kind: str, argument: str
) -> None:
    route = prepare_route(tmp_path, kind)
    before = route.snapshot()

    run = run_watched(tmp_path, route, argument)

    assert run.events == [], "the command line touched the configured file or connected to SQLite"
    assert route.snapshot() == before
    expected = expected_for(argument)
    assert run.finished.stdout == expected.stdout
    assert run.finished.stderr == expected.stderr
    assert run.finished.status == expected.status


@pytest.mark.integration
def test_the_hook_sees_the_configuration_file_being_read(tmp_path: Path) -> None:
    route = prepare_route(tmp_path, "configuration")

    run = run_watched(tmp_path, route, "--help", preliminary="read-configuration")

    assert [event for event, _ in run.events if event == "open"]


@pytest.mark.integration
def test_the_hook_sees_the_database_being_read_and_connected_to(tmp_path: Path) -> None:
    route = prepare_route(tmp_path, "database")

    run = run_watched(tmp_path, route, "--help", preliminary="read-database")

    names = [event for event, _ in run.events]
    assert "open" in names
    assert "sqlite3.connect" in names
