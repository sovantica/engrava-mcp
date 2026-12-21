"""What an operator reads on stderr when the server cannot start, in both modes.

The README promises two things about a startup failure.  With ``ENGRAVA_MCP_DEBUG`` enabled
the failure also prints the path, the full reason and the traceback.  By default the
one-line failure names the variable and, for a database that cannot be opened, SQLite's
reason, and it never prints a path or a configuration value.

Every test here starts the server the way a launcher does, through :func:`engrava_mcp.server.main`
(which runs the server's real startup and prints the summary), and reads what reached
stderr.  Apart from the few branches a real start cannot reach, which the last test classes
drive through the dispatch, none of them calls a builder.  The failure is made by a real
file (a database stamped with another schema version, a missing directory, a locked file) or,
where only code the configuration names can raise it, by a hook module that raises while it
is imported, which is where the server runs configured code.

Four kinds of text must stay apart from each other, so each has its own marker:

* the path of the configuration file and the path of the database (the directories and file
  names carry :data:`PATH_MARK`, :data:`CONFIG_MARK` and :data:`DATABASE_MARK`);
* the free text of a failure: its message, ``strerror``, ``filename``, operation and reason,
  and the name of its class, each with a marker of its own;
* the version a schema refusal names, which is a number and may be shown;
* the fixed words of the summaries, which the expected text in these tests spells out.

A default summary must contain none of the markers.  The same marker must be visible with the
debug switch on, because an absence is only evidence when the marker can be seen where it is
allowed.  With the debug switch on, a summary is compared whole: the diagnostic words the test
expects, the complete original text of the failure and the labelled paths, and each test obtains
that text from the library that raises it, never from the code under test.  The summary is the
one the server wrote: its write is recorded, not looked for in what reached stderr.

Every test is bounded: a deadline stops the whole process with the traceback of every thread
if a test, a fixture or its cleanup, or a wait on a worker thread does not finish, so a
stalled start can never hang a run.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import errno
import importlib
import io
import itertools
import os
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import textwrap
import time
import warnings
from contextlib import ExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

import pytest
from engrava import (
    ConfigError,
    EngravaConfig,
    ReadOnlyOpenError,
    SchemaVersionError,
    WriteContentionError,
    load_config,
    open_read_only,
    open_store,
)
from mcp.server.mcpserver import server as mcpserver

from engrava_mcp import config, server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.provider import DEBUG_ENV_VAR, READ_ONLY_ENV_VAR
from tests.deadline import WATCHDOG, bounded_by

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Sequence
    from contextlib import AbstractAsyncContextManager
    from typing import TextIO

    import anyio
    from mcp.shared._context_streams import ContextReceiveStream, ContextSendStream
    from mcp.shared.message import SessionMessage

#: Carried by the directory that holds every file a test creates.
PATH_MARK = "PATHMARK"

#: Carried by the name of the configuration file.
CONFIG_MARK = "CONFIGMARK"

#: Carried by the name of the database file.
DATABASE_MARK = "DATABASEMARK"

#: Free text a failure carries, one marker per field.
MESSAGE_MARK = "MESSAGEMARK"
STRERROR_MARK = "STRERRORMARK"
FILENAME_MARK = "FILENAMEMARK"
OPERATION_MARK = "OPERATIONMARK"
REASON_MARK = "REASONMARK"
CLASS_MARK = "CLASSMARK"
VERSION_MARK = "VERSIONMARK"
GROUP_MARK = "GROUPMARK"

#: Every marker that must stay off stderr by default.
ALL_MARKS = (
    PATH_MARK,
    CONFIG_MARK,
    DATABASE_MARK,
    MESSAGE_MARK,
    STRERROR_MARK,
    FILENAME_MARK,
    OPERATION_MARK,
    REASON_MARK,
    CLASS_MARK,
    VERSION_MARK,
    GROUP_MARK,
)

DB = DB_PATH_ENV_VAR
CFG = CONFIG_ENV_VAR
ROUTES = ("db-path", "config")

#: Longest, in seconds, that a test with its fixtures and cleanup may take before the whole
#: process is stopped.  A normal test takes a few seconds; the longest real start takes under
#: a minute with the slowest of the waits it makes.
DEADLINE_SECONDS = 170

#: How long a real ``python -m engrava_mcp`` may run before it is killed.
PROCESS_TIMEOUT_SECONDS = 60

#: The repository root, where ``tests`` is importable from.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

HINT_PATH = f" Set {DEBUG_ENV_VAR}=1 to print the path and the traceback."
HINT_REASON = f" Set {DEBUG_ENV_VAR}=1 to print the reason, the path and the traceback."

UNABLE_TO_OPEN = "unable to open database file"
READONLY_DATABASE = "attempt to write a readonly database"
DATABASE_LOCKED = "database is locked"

#: The advice that goes with ``unable to open database file``.
FILE_ADVICE = (
    "If this concerns a database file, check the file name and access permissions. "
    "Creating the database or its journal files requires write access to the parent directory."
)

#: What an unrecognised exception class is called by default.
UNNAMED = "error of an unrecognised type"

#: How a traceback printed after the summary begins (an exception group, then a plain one).
TRACEBACK_STARTS = ("  + Exception Group Traceback", "Traceback (most recent call last)")

IN_MEMORY_REFUSAL = (
    "open_read_only cannot open ':memory:': an empty private database cannot be read-only"
)

#: How long, in seconds, a process that a signal is going to end is given to end.
SIGNAL_SETTLE_SECONDS = 1.0

#: A hook body that raises a SQLite failure whose text is rendered while the server builds its
#: summary, and holds the process there, until the file ``release`` exists, after saying so by
#: creating the file ``reached``.  It holds only when the rendering is made by the summary
#: (it looks for the function that builds it on the stack), so a rendering made anywhere
#: else, before then, cannot be mistaken for the moment.  Its text is ``text``.
PAUSES_WHILE_THE_SUMMARY_IS_BUILT = """
import os
import sqlite3
import time
import traceback


class Pausing(sqlite3.OperationalError):
    def __str__(self):
        names = [frame.name for frame in traceback.extract_stack()]
        if "_describe_resolution_failure" in names:
            open({reached!r}, "w").close()
            limit = time.monotonic() + 30
            while not os.path.exists({release!r}) and time.monotonic() < limit:
                time.sleep(0.01)
        return {text!r}


raise Pausing("not the text")
"""

#: The first schema version a core migration step reaches: the one after the bootstrap.
FIRST_CORE_MIGRATION = 3

#: The limit on the digits of an integer written as text that a test sets: the default one.
#: A number of 5000 digits is past it.
INT_DIGIT_LIMIT = 4300

#: How many single-member exception groups a failure is nested in: well past the depth
#: Python's own recursion limit allows a function to descend.
NESTING = 1200

#: A directory is not writable by its owner at this mode, and a file is not either.
READ_ONLY_DIRECTORY = 0o555
READ_ONLY_FILE = 0o444
NO_ACCESS = 0o000

#: A hook body that runs the genuine guard of engrava's read-only opener on ``:memory:``.
#: The guard raises before anything awaits, so one step of the entry coroutine is enough and
#: no event loop is needed.
GUARD_FROM_A_HOOK = """
from engrava import open_read_only

open_read_only(":memory:").__aenter__().send(None)
"""

#: The start of a hook body that must run an engrava open of its own.  The loop that is
#: importing the hook is already running, so the open runs on a thread of its own, and the
#: wait for it is bounded.
NESTED_OPEN = """
import asyncio
import threading


def run_async(make_coroutine, timeout=30):
    outcome = []

    def target():
        try:
            asyncio.run(make_coroutine())
        except BaseException as error:
            outcome.append(error)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise TimeoutError("the nested open did not finish")
    if outcome:
        raise outcome[0]
"""


def sqlite_summary(variable: str, reason: str | None = None) -> str:
    """Spell out the default summary of a SQLite failure while the store opens.

    Args:
        variable: The variable that selected the store.
        reason: SQLite's text when it is one of the messages the summary echoes, else ``None``.

    Returns:
        The one-line summary, hint included.

    """
    head = f"engrava-mcp: A SQLite operation failed while opening the store selected by {variable}"
    if reason is None:
        return f"{head}.{HINT_REASON}"
    advice = f" {FILE_ADVICE}" if reason == UNABLE_TO_OPEN else ""
    return f"{head}: {reason}.{advice}{HINT_PATH}"


def sqlite_debug_words(variable: str, reason: str | None = None) -> str:
    """Spell out the words a debug summary of a SQLite failure holds before the original text.

    The original text takes the place of the reason, so the reason is not spelled out here.

    Args:
        variable: The variable that selected the store.
        reason: SQLite's text when it is one of the messages the summary echoes, else ``None``.

    Returns:
        The words, which end where the original text of the failure begins.

    """
    head = f"engrava-mcp: A SQLite operation failed while opening the store selected by {variable}."
    return f"{head} {FILE_ADVICE}" if reason == UNABLE_TO_OPEN else head


def unexpected_summary(variable: str, label: str) -> str:
    """Spell out the default summary of a failure the server has no specific words for.

    Args:
        variable: The variable that selected the store.
        label: The type's label, or :data:`UNNAMED`.

    Returns:
        The one-line summary, hint included.

    """
    return f"engrava-mcp: could not open the store named by {variable} ({label}).{HINT_REASON}"


def unexpected_debug_words(variable: str, class_name: str) -> str:
    """Spell out the words a debug summary of a failure with no specific words holds.

    Args:
        variable: The variable that selected the store.
        class_name: The real name of the failure's class, which debug shows.

    Returns:
        The words, which end where the original text of the failure begins.

    """
    return f"engrava-mcp: could not open the store named by {variable} ({class_name}):"


def config_summary(variable: str) -> str:
    """Spell out the default summary of a configuration that is not valid.

    Args:
        variable: The variable that selected the store.

    Returns:
        The one-line summary, hint included.

    """
    return (
        f"engrava-mcp: cannot load the configuration named by {variable}: the file is not a "
        f"valid engrava configuration.{HINT_REASON}"
    )


def fallback_words(variable: str) -> str:
    """Spell out the words of the summary that is made of nothing the failure supplied.

    Args:
        variable: The variable that selected the store.

    Returns:
        The words, without the hint or the labelled paths that follow them.

    """
    return f"engrava-mcp: could not open the store named by {variable} ({UNNAMED})."


def os_summary(variable: str, reason: str) -> str:
    """Spell out the default summary of an operating system failure.

    Args:
        variable: The variable that selected the store.
        reason: The reason the summary gives.

    Returns:
        The one-line summary, hint included.

    """
    return f"engrava-mcp: cannot open the store named by {variable}: {reason}.{HINT_REASON}"


def os_debug_words(variable: str) -> str:
    """Spell out the words a debug summary of an operating system failure holds.

    The original text is the reason, so no reason is spelled out here.

    Args:
        variable: The variable that selected the store.

    Returns:
        The words, which end where the original text of the failure begins.

    """
    return f"engrava-mcp: cannot open the store named by {variable}:"


def contention_summary(variable: str, step: str) -> str:
    """Spell out the default summary of a wait that ran out during a step of the open.

    Args:
        variable: The variable that selected the store.
        step: The words that name the step.

    Returns:
        The one-line summary, hint included.  On the bare route the wait is known to be on
        the selected database; on the configuration route the remedy is conditional.

    """
    remedy = "Wait for the other process to finish, or stop it, then start the server again."
    if variable == DB:
        return (
            f"engrava-mcp: cannot open the store named by {variable}: another connection is "
            f"keeping the database busy, and the wait ran out during {step}. Nothing was lost, "
            f"and the next start carries on from the last step that finished. {remedy}{HINT_PATH}"
        )
    return (
        "engrava-mcp: a database the store opens stayed busy until the wait ran out, during "
        f"{step}. If it is the database selected by {variable}, another connection is keeping "
        "the database busy, nothing was lost, and the next start carries on from the last "
        "step that finished, so wait for the connection holding it busy to finish, then start "
        f"the server again.{HINT_PATH}"
    )


def newer_summary(variable: str, version: int) -> str:
    """Spell out the default summary of a database written by a newer engrava.

    Args:
        variable: The variable that selected the store.
        version: The version the refusal names.

    Returns:
        The one-line summary.  On the configuration route it says a database the store opens
        was refused and gives its advice on the condition that it is the selected one.

    """
    if variable == DB:
        return (
            f"engrava-mcp: cannot open the database named by {variable}: it was written by a "
            f"newer engrava (schema version {version}). Upgrade the installed engrava."
        )
    return (
        "engrava-mcp: a database the store opens was refused: it was written by a newer "
        f"engrava (schema version {version}). If it is the database selected by {variable}, "
        "upgrade the installed engrava."
    )


def behind_summary(variable: str, version: int) -> str:
    """Spell out the default summary of a read-only open of a database behind the head schema.

    Args:
        variable: The variable that selected the store.
        version: The version the refusal names.

    Returns:
        The one-line summary.  On the configuration route it says a database the store opens
        was refused and gives its advice on the condition that it is the selected one.

    """
    if variable == DB:
        return (
            f"engrava-mcp: cannot open the database named by {variable}: its schema (version "
            f"{version}) is behind this engrava version, and a read-only open never migrates "
            f"it. Open it once read-write (start the server without {READ_ONLY_ENV_VAR}), then "
            "start it read-only again."
        )
    return (
        "engrava-mcp: a database the store opens was refused: its schema (version "
        f"{version}) is behind this engrava version, and a read-only open never migrates it. "
        f"If it is the database selected by {variable}, open it once read-write (start the "
        f"server without {READ_ONLY_ENV_VAR}), then start it read-only again."
    )


def read_only_refusal_summary(variable: str) -> str:
    """Spell out the default summary of a refused read-only open.

    Args:
        variable: The variable that selected the store.

    Returns:
        The one-line summary, hint included.  On the configuration route it says a database
        the store opens was refused and gives its causes on the condition that it is the
        selected one.

    """
    causes = (
        "either the file does not exist (a read-only open never creates one: create it, or "
        "open it once read-write), or it is in WAL mode in a directory this process cannot "
        "write, with no writer holding it open (make the directory writable, or switch the "
        "database out of WAL mode)."
    )
    if variable == DB:
        return (
            f"engrava-mcp: cannot open the database named by {variable} read-only: "
            f"{causes}{HINT_PATH}"
        )
    return (
        "engrava-mcp: a database the store opens was refused a read-only open. "
        f"If it is the database selected by {variable}, {causes}{HINT_PATH}"
    )


def in_memory_summary(variable: str, *, hint: bool) -> str:
    """Spell out the default summary of ``:memory:`` on a read-only server.

    Args:
        variable: The variable that selected the store.
        hint: Whether a path is withheld (a configuration file selected ``:memory:``), so the
            summary says where to set the debug switch.

    Returns:
        The one-line summary.

    """
    text = (
        f"engrava-mcp: cannot open the database named by {variable} read-only: :memory: is a "
        "private, empty database, which cannot be read-only and useful. Point it at a "
        f"database file, or unset {READ_ONLY_ENV_VAR}."
    )
    return f"{text}{HINT_PATH}" if hint else text


def labels_of(file: Path | str, database: Path | str | None = None) -> str:
    """Spell out the labelled paths a debug summary adds for the configuration route.

    Args:
        file: The configuration file.
        database: The database the configuration names, when the server has read that far.

    Returns:
        The labels, with the space that separates them from the text before.

    """
    text = f" Config path: {file}."
    return text if database is None else f"{text} Database path: {database}."


def error_text(action: Callable[[], object]) -> str:
    """Run ``action``, which must fail, and return the text of its failure.

    This is how a test obtains the complete original cause of a failure independently of
    the server: from the library that raises it, run here.

    Args:
        action: Something that raises.

    Returns:
        ``str`` of what it raised.

    """
    try:
        action()
    except Exception as error:  # noqa: BLE001 - the failure is what is being observed
        return str(error)
    pytest.fail("the action that was meant to fail did not")


def sqlite_error_text(
    database: str, statement: str, *, uri: bool = False, timeout: float = 5.0
) -> str:
    """Run one statement on a database with SQLite itself, which must fail, and return why.

    Args:
        database: A file name, or a ``file:`` URI when ``uri`` is set.
        statement: The statement to run.
        uri: Whether ``database`` is a URI.
        timeout: How long SQLite may wait for a lock.

    Returns:
        SQLite's own text of the failure.

    """

    def run() -> None:
        connection = sqlite3.connect(database, uri=uri, timeout=timeout)
        try:
            connection.execute(statement).fetchall()
        finally:
            connection.close()

    return error_text(run)


def refusal_of(opening: Callable[[], AbstractAsyncContextManager[object]]) -> str:
    """Open something with engrava, which must be refused, and return the refusal's text.

    Args:
        opening: Makes the opener to enter, for example ``lambda: open_store(path)``.

    Returns:
        ``str`` of what engrava raised.

    """

    async def attempt() -> None:
        async with opening():
            pass

    return error_text(lambda: asyncio.run(attempt()))


class Startup(NamedTuple):
    """What a start of the server left behind.

    Attributes:
        exit_code: What ``SystemExit`` carried.
        stdout: Everything written to standard output (the protocol channel).
        stderr: Everything written to standard error.
        before: Standard error before the summary: log records.
        summary: The summary, exactly as the server wrote it.
        traceback: What was written after the summary: the traceback, or an empty string.

    """

    exit_code: object
    stdout: str
    stderr: str
    before: str
    summary: str
    traceback: str


def separate(before: str, written: Sequence[str], after: str) -> tuple[str, str, str]:
    """Split standard error at the one summary the server wrote.

    The summary is not looked for in the text: the server's write of it is recorded (see
    :func:`launch`), so a log line that happens to read like a summary cannot stand in for
    a summary that was not written.

    Args:
        before: Standard error up to the moment of that write.
        written: What the server wrote as its summary, once for each time it wrote one.
        after: Standard error from that moment on, which must begin with the summary.

    Returns:
        The text before the summary, the summary, and what follows it (the traceback).

    Raises:
        AssertionError: When the server did not write exactly one summary, or standard error
            does not continue with it.

    """
    assert len(written) == 1, f"the server wrote {len(written)} summaries, not one"
    summary = written[0]
    assert after.startswith(f"{summary}\n"), "standard error does not continue with the summary"
    return before, summary, after[len(summary) + 1 :]


#: The log records a real start writes before its summary, each exactly as it stands on
#: standard error, as a line of its own.
LOG_RECORDS = frozenset(
    {
        f"opening the store from {CFG}",
        f"opening the store from {DB}",
        config._NO_PROVIDER_WARNING,
    }
)


def after_the_summary(stderr: str, summary: str) -> str:
    """Return what a real process wrote after its summary, which must be a line of its own.

    A real process writes to a stream this test cannot hook, so the summary is looked for in
    the text, and strictly: it is a whole line, from its first character to its newline.  What
    comes before it is whole log records and nothing else, each one of :data:`LOG_RECORDS`,
    so no text of any other kind can stand on the summary's line or before it.

    Args:
        stderr: Everything the process wrote to standard error.
        summary: The summary the process must have written.

    Returns:
        The text after the summary and its newline.

    Raises:
        AssertionError: When the summary is not a line of its own, or is preceded by anything
            but whole log records.

    """
    line = f"{summary}\n"
    start = stderr.find(line)
    assert start != -1, "the summary is not on standard error as a line of its own"
    # Split on the newline alone, which is what ends a record on standard error: other
    # characters that ``str.splitlines`` also breaks at (a vertical tab, a form feed) would
    # let two records stand on one line.  What follows the last newline is the summary's own
    # line, so it must be empty.
    records = stderr[:start].split("\n")
    assert records.pop() == "", "something precedes the summary on its line"
    for record in records:
        assert record in LOG_RECORDS, f"standard error holds {record!r}, which is no log record"
    return stderr[start + len(line) :]


def check_real_stderr(stderr: str, summary: str, mode: str) -> None:
    """Assert what a real process wrote to standard error: its summary and what follows.

    Args:
        stderr: Everything the process wrote to standard error.
        summary: The summary the process must have written.
        mode: ``"default"`` (nothing follows the summary) or ``"debug"`` (a traceback does).

    """
    after = after_the_summary(stderr, summary)
    if mode == "debug":
        assert after.startswith(TRACEBACK_STARTS)
    else:
        assert after == ""


@dataclass(frozen=True)
class Row:
    """One way to start the server, and what each mode must print.

    Attributes:
        db: Value for ``ENGRAVA_DB_PATH``, or ``None`` to leave it unset.
        config: Value for ``ENGRAVA_MCP_CONFIG``, or ``None`` to leave it unset.
        read_only: Whether ``ENGRAVA_MCP_READ_ONLY`` is on.
        cwd: Directory to start in, or ``None`` for the current one.
        default: The complete summary printed by default.
        cause: The complete original text of the failure, obtained independently of the code
            under test.  A debug summary is the diagnostic words, a space, this text and
            :attr:`labels`, and nothing else.
        labels: The complete labelled paths a debug summary adds, with their leading space.
        debug_words: The diagnostic words a debug summary holds before the original text, or
            ``None`` when they are the words of :attr:`default` without its debug hint.
        debug_summary: The complete debug summary, for a row whose debug summary carries no
            original text of the failure to compare (no route, or a summary that is made of
            nothing the failure supplied).
        absent: Markers that must not reach stderr by default.

    """

    db: str | None = None
    config: str | None = None
    read_only: bool = False
    cwd: Path | None = None
    default: str = ""
    cause: str | None = None
    labels: str | None = None
    debug_words: str | None = None
    debug_summary: str | None = None
    absent: tuple[str, ...] = ALL_MARKS


def debug_words_of(row: Row) -> str:
    """Return the diagnostic words a debug summary of ``row`` must hold before the cause.

    Args:
        row: The row.

    Returns:
        The row's own words, or its default words without the hint that only a default
        summary carries.

    """
    if row.debug_words is not None:
        return row.debug_words
    for hint in (HINT_PATH, HINT_REASON):
        if row.default.endswith(hint):
            return row.default.removesuffix(hint)
    return row.default


def configure(patch: pytest.MonkeyPatch, row: Row, *, debug: bool) -> None:
    """Set the environment and the working directory a row asks for.

    Args:
        patch: The monkeypatch context that undoes it.
        row: How to start.
        debug: Whether ``ENGRAVA_MCP_DEBUG`` is on.

    """
    for name in (CONFIG_ENV_VAR, DB_PATH_ENV_VAR, READ_ONLY_ENV_VAR, DEBUG_ENV_VAR):
        patch.delenv(name, raising=False)
    if row.db is not None:
        patch.setenv(DB_PATH_ENV_VAR, row.db)
    if row.config is not None:
        patch.setenv(CONFIG_ENV_VAR, row.config)
    if row.read_only:
        patch.setenv(READ_ONLY_ENV_VAR, "1")
    if debug:
        patch.setenv(DEBUG_ENV_VAR, "1")
    if row.cwd is not None:
        patch.chdir(row.cwd)


def run_main() -> object:
    """Run the server's ``main``, which must exit, and return what it exited with.

    Returns:
        What ``SystemExit`` carried.

    """
    try:
        server.main()
    except SystemExit as stop:
        return stop.code
    except BaseException as error:  # noqa: BLE001 - reported as a failure, below
        # Reported without the exception itself: what a failing start raised can carry a
        # chain that a failure report cannot walk.
        message = f"the server raised {type(error).__name__} instead of exiting"
        raise AssertionError(message) from None
    return pytest.fail("the server returned instead of exiting")


def launch(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], row: Row, *, debug: bool
) -> Startup:
    """Start the server in this process and return what it printed.

    Standard input is a file that is at its end, as it is for a client that has gone away, so
    the transport's reader finishes at once.  The deadline every test runs under (see
    :func:`bounded`) is what stops a start that does not finish.

    The summary is the text the server writes with its one ``print``: that write is recorded,
    together with everything written to standard error before it, and then passed on to
    standard error unchanged.

    Args:
        monkeypatch: Fixture used to set the environment.
        capfd: Fixture that captures the descriptors the summary is written to.
        row: How to start.
        debug: Whether ``ENGRAVA_MCP_DEBUG`` is on.

    Returns:
        The captured result.

    """
    # What the hook modules do to the environment and the working directory is undone here,
    # whatever they do: the monkeypatch below restores only what it changed itself.
    environment = dict(os.environ)
    directory = Path.cwd()
    written: list[str] = []
    earlier_errors: list[str] = []
    earlier_output: list[str] = []

    def write_summary(text: str, *, file: TextIO) -> None:
        seen = capfd.readouterr()
        earlier_errors.append(seen.err)
        earlier_output.append(seen.out)
        written.append(text)
        print(text, file=file)

    try:
        with monkeypatch.context() as patch, Path(os.devnull).open("rb") as devnull:
            configure(patch, row, debug=debug)
            patch.setattr(sys, "stdin", io.TextIOWrapper(devnull, encoding="utf-8"))
            patch.setattr(server, "print", write_summary, raising=False)
            exit_code = run_main()
    finally:
        os.chdir(directory)
        os.environ.clear()
        os.environ.update(environment)
    captured = capfd.readouterr()
    before, summary, trace = separate("".join(earlier_errors), written, captured.err)
    stdout = "".join(earlier_output) + captured.out
    return Startup(exit_code, stdout, f"{before}{captured.err}", before, summary, trace)


def check_default(started: Startup, row: Row) -> None:
    """Assert what every default start must hold, then the row's own summary.

    Args:
        started: What the start printed.
        row: The row that was started.

    """
    assert started.exit_code == 1
    assert started.stdout == ""
    assert started.traceback == ""
    assert "Traceback" not in started.stderr
    assert started.summary == row.default
    for mark in row.absent:
        assert mark not in started.stderr, mark


def check_debug(started: Startup, row: Row) -> None:
    """Assert what every debug start must hold: the whole summary, and the traceback.

    The summary is compared whole.  It is the diagnostic words the row expects, then the
    complete original text of the failure and the labelled paths, or, for a row that says
    so, exactly the summary the row spells out.

    Args:
        started: What the start printed.
        row: The row that was started.

    """
    assert started.exit_code == 1
    assert started.stdout == ""
    assert "Traceback" not in started.summary
    assert "Traceback (most recent call last)" in started.traceback
    if row.debug_summary is not None:
        assert started.summary == row.debug_summary
    else:
        assert row.cause is not None, "a debug row names the complete original cause"
        assert row.labels is not None, "a debug row names every applicable label"
        expected = f"{debug_words_of(row)} {row.cause}{row.labels}"
        assert started.summary == expected


def words_of(started: Startup, row: Row, mode: str) -> str:
    """Return the diagnostic wording of a summary: what is left without the cause and paths.

    A check on advice is made on this, so that a path or a cause that contains a word of the
    advice never fails a correct summary.

    Args:
        started: What the start printed.
        row: The row that was started.
        mode: ``"default"`` or ``"debug"``.

    Returns:
        The summary, without the original text and labels a debug summary appends.

    """
    if mode == "default":
        return started.summary
    suffix = (f" {row.cause}" if row.cause is not None else "") + (row.labels or "")
    return started.summary.removesuffix(suffix)


def stamped_version(database: Path) -> int:
    """Read the ``user_version`` stamped on a database file, through a read-only connection.

    The connection never creates the database file, so a database that is not there is an error,
    not an empty database made on the spot whose version reads as 0.

    Args:
        database: The file.

    Returns:
        The version.

    Raises:
        sqlite3.OperationalError: When the file does not exist.

    """
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return int(connection.execute("PRAGMA user_version").fetchone()[0])
    finally:
        connection.close()


class Workspace:
    """The files a test works with, all under a directory whose name carries a marker."""

    def __init__(
        self,
        root: Path,
        template: Path,
        stack: ExitStack,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self.root = root
        self.template = template
        self.stack = stack
        self.monkeypatch = monkeypatch
        self._hooks = itertools.count()
        root.mkdir()

    def database(
        self, name: str = f"{DATABASE_MARK}.db", *, version: int | None = None, mode: str = "wal"
    ) -> Path:
        """Copy the head-version database, optionally stamped and in another journal mode.

        Args:
            name: File name.
            version: ``user_version`` to stamp, or ``None`` to leave the head version.
            mode: ``"wal"`` or ``"delete"``.

        Returns:
            The copy.

        """
        path = self.root / name
        shutil.copy(self.template, path)
        connection = sqlite3.connect(path)
        try:
            if mode != "wal":
                connection.execute(f"PRAGMA journal_mode={mode}").fetchall()
            if version is not None:
                connection.execute(f"PRAGMA user_version={version}")
            connection.commit()
        finally:
            connection.close()
        return path

    def sub_floor_database(self, shape: str, name: str = f"{DATABASE_MARK}.db") -> Path:
        """Create a database stamped below the bootstrap floor, in one of its two shapes.

        Args:
            shape: ``"populated"`` (a core table with a row) or ``"stale"`` (the table, empty).
            name: File name.

        Returns:
            The file.

        """
        path = self.root / name
        connection = sqlite3.connect(path)
        try:
            connection.execute("CREATE TABLE thought (thought_id TEXT PRIMARY KEY)")
            if shape == "populated":
                connection.execute("INSERT INTO thought VALUES ('a')")
            connection.execute("PRAGMA user_version=1")
            connection.commit()
        finally:
            connection.close()
        return path

    def config(
        self,
        database: Path | str,
        *,
        hook: str | None = None,
        name: str = f"{CONFIG_MARK}.yaml",
        folder: str = "",
    ) -> Path:
        """Write a configuration file naming ``database``.

        Args:
            database: The database path, written as given.
            hook: A dotted ``hooks.class`` path, or ``None`` for none.
            name: File name.
            folder: Name of a directory under the workspace to put the file in, or ``""``
                for the workspace itself.

        Returns:
            The file.

        """
        (self.root / folder).mkdir(exist_ok=True)
        path = self.root / folder / name
        lines = ["database:", f"  path: '{database}'"]
        if hook is not None:
            lines += ["hooks:", f"  class: '{hook}'"]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def hook(self, body: str, *, prelude: str = "") -> str:
        """Write a module that runs ``body`` when it is imported, and return its class path.

        The server imports the module while it builds the store, which is where configured
        code runs, so an exception ``body`` raises reaches the summary as it was raised.

        Args:
            body: The module's source.
            prelude: Source that goes first, for a body that needs one of this module's
                constants such as :data:`NESTED_OPEN`.

        Returns:
            The dotted path the configuration names as ``hooks.class``.

        """
        directory = self.root / "hooks"
        directory.mkdir(exist_ok=True)
        owner = re.sub(r"\W", "_", self.root.parent.name)
        module = f"startup_hook_{owner}_{next(self._hooks)}"
        source = textwrap.dedent(prelude) + textwrap.dedent(body)
        (directory / f"{module}.py").write_text(source, encoding="utf-8")
        self.monkeypatch.syspath_prepend(str(directory))
        return f"{module}.Hook"

    def hold_exclusively(self, database: Path) -> None:
        """Hold ``BEGIN EXCLUSIVE`` on a database until the test ends.

        Args:
            database: A database in rollback-journal mode.

        """
        connection = sqlite3.connect(database, isolation_level=None)
        self.stack.callback(connection.close)
        connection.execute("BEGIN EXCLUSIVE")

    def restrict(self, path: Path, mode: int) -> None:
        """Change a file's or directory's mode until the test ends.

        Args:
            path: What to change.
            mode: The mode to set.

        """
        original = stat.S_IMODE(path.stat().st_mode)
        path.chmod(mode)
        self.stack.callback(path.chmod, original)

    def where(self, route: str, database: Path) -> tuple[Row, str]:
        """Point a row at ``database`` through ``route``.

        Args:
            route: ``"db-path"`` or ``"config"``.
            database: The database file.

        Returns:
            A row carrying the route, and the labelled paths a debug summary adds.

        """
        if route == "db-path":
            return Row(db=str(database)), f" Path: {database}."
        file = self.config(database)
        return Row(config=str(file)), labels_of(file, database)


@pytest.fixture(autouse=True)
def bounded(capfd: pytest.CaptureFixture[str]) -> Iterator[None]:
    """Kill the whole process, after every thread's traceback, if a test does not finish.

    The deadline covers the test, the fixtures it requests and their cleanup, whether the
    test passes or fails, and the waits on worker threads that a start of the server and an
    open of a store make.  It is kept by a process of its own (see :mod:`tests.deadline`),
    so nothing this process does, and neither the test runner's own timeout nor its handling
    of a failure, stands between the deadline and the kill.

    Args:
        capfd: Fixture that captures the descriptors; its pause is how the real standard
            error is duplicated.

    Yields:
        Nothing; the deadline is disarmed when the test and its cleanup are done.

    """
    with bounded_by(DEADLINE_SECONDS, capfd):
        yield


@pytest.fixture(autouse=True)
def sdk_streams_are_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close the two streams the SDK's stdio server yields, which it leaves open on a failed start.

    ``mcp.server.stdio.stdio_server`` yields a read and a write stream and closes neither when
    the server's startup fails inside the lifespan, so each real ``main()`` these tests start on
    a failing configuration would leave two anyio memory streams to the garbage collector, and
    anyio warns when it collects them.  The binding the server uses is wrapped here so that both
    streams are closed when the block ends, however it ends; nothing else about the transport
    changes, and no warning is ignored.

    Args:
        monkeypatch: Replaces the binding for the test.

    """
    real = mcpserver.stdio_server

    @asynccontextmanager
    async def closing_stdio_server(
        stdin: anyio.AsyncFile[str] | None = None, stdout: anyio.AsyncFile[str] | None = None
    ) -> AsyncIterator[
        tuple[ContextReceiveStream[SessionMessage | Exception], ContextSendStream[SessionMessage]]
    ]:
        async with real(stdin, stdout) as (read_stream, write_stream):
            try:
                yield read_stream, write_stream
            finally:
                await read_stream.aclose()
                await write_stream.aclose()

    monkeypatch.setattr(mcpserver, "stdio_server", closing_stdio_server)


def wait_for_file(path: Path, process: subprocess.Popen[bytes], output: Path) -> None:
    """Wait for a process to create a file, failing at once if the process ends without it.

    The wait is bounded by the time limit for a process to run, so a process that never
    creates the file fails here, and says what it wrote.

    Args:
        path: The file.
        process: The process that is to create it.
        output: What the process writes, read to say why it ended if it did.

    """
    limit = time.monotonic() + PROCESS_TIMEOUT_SECONDS
    while True:
        # Sampled before the file is looked for: a process that created its file and ended
        # at once has it.
        ended = process.poll() is not None
        if path.exists():
            return
        if ended:
            said = output.read_text(encoding="utf-8")[-400:]
            pytest.fail(f"the process ended ({process.returncode}) without {path.name}: {said}")
        if time.monotonic() > limit:
            pytest.fail(f"{path.name} did not appear within the time limit")
        time.sleep(0.01)


class Probe(NamedTuple):
    """What a probe process of :class:`TestTheDeadline` left behind.

    Attributes:
        returncode: Its exit status.
        stdout: What it wrote to standard output.
        stderr: What it wrote to standard error.
        elapsed: Seconds from the moment its deadline was armed, as the probe itself noted
            it, to the moment it was seen to have ended.

    """

    returncode: int
    stdout: str
    stderr: str
    elapsed: float


@pytest.mark.integration
class TestTheDeadline:
    """The deadline kills a stalled call or cleanup, in time, and leaves a test that ends in time.

    Each case runs a small test file in a pytest process of its own, with a short deadline, so
    the process that is killed is not this one.  The probe says when its deadline was armed,
    by writing its own monotonic clock to a file, and the time it took is counted from that
    stamp, whenever this process gets to read it.
    """

    #: How long a stalled phase stalls: far longer than any case waits.
    STALL_SECONDS = 30

    #: How long, in seconds, beyond the deadline and the grace interval of a case a probe
    #: may live: the time to write the report and to be killed and reaped.
    SLACK_SECONDS = 4

    #: What every probe file starts with: the deadline fixture this module uses, with the
    #: seconds of the case, a stamp of the moment it was armed written whole (a temporary
    #: file, then renamed over the stamp), and a way to stall each phase of a test.  After
    #: the deadline's block it asserts that the watchdog has been killed and reaped.
    PROBE = """
        import os
        import signal
        import time

        import pytest

        from tests.deadline import bounded_by


        @pytest.fixture(autouse=True)
        def bounded(capfd):
            with bounded_by({seconds}, capfd, grace={grace}) as watchdog:
                temporary = {armed!r} + ".tmp"
                with open(temporary, "w") as handle:
                    handle.write(repr(time.monotonic()))
                os.replace(temporary, {armed!r})
                yield
            assert watchdog.returncode == -signal.SIGKILL


        @pytest.fixture
        def stalled_cleanup():
            yield
            time.sleep({stall})

        """

    @staticmethod
    def _environment() -> dict[str, str]:
        """Return the environment of a probe: this one without what steers a pytest run.

        The probe is a pytest run of its own and carries the options it needs itself.  A
        ``PYTEST_ADDOPTS='-k ...'`` of the run that started this test would otherwise
        deselect the probe's only test, and a coverage run's variables would make the probe
        measure itself into the same data.

        Returns:
            The environment, without any variable of ``PYTEST_``, ``COVERAGE_`` or
            ``COV_CORE_``.

        """
        return {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("PYTEST_", "COVERAGE_", "COV_CORE_"))
        }

    @staticmethod
    def _run(tmp_path: Path, seconds: float, tests: str, *, grace: float) -> Probe:
        """Run a probe in a pytest process of its own and wait for it to end.

        Args:
            tmp_path: Where the probe file and its output go.
            seconds: The deadline of the probe's tests.
            tests: The probe's tests.
            grace: The grace interval of the probe's deadline.

        Returns:
            What the process left behind.

        """
        probe = tmp_path / "test_probe.py"
        armed = tmp_path / "armed"
        source = textwrap.dedent(TestTheDeadline.PROBE).format(
            seconds=seconds,
            grace=grace,
            armed=str(armed),
            stall=TestTheDeadline.STALL_SECONDS,
        )
        probe.write_text(source + textwrap.dedent(tests), encoding="utf-8")
        output, report = tmp_path / "stdout.txt", tmp_path / "stderr.txt"
        with output.open("wb") as out, report.open("wb") as err:
            process = subprocess.Popen(  # noqa: S603 - runs this interpreter on a file written above
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-p",
                    "no:cacheprovider",
                    f"--rootdir={tmp_path}",
                    str(probe),
                ],
                cwd=REPOSITORY_ROOT,
                env=TestTheDeadline._environment(),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
            )
            try:
                wait_for_file(armed, process, output)
                try:
                    process.wait(timeout=PROCESS_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    pytest.fail(
                        "the probe was killed neither by its deadline nor by the time limit"
                    )
                ended = time.monotonic()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        return Probe(
            process.returncode,
            output.read_text(encoding="utf-8"),
            report.read_text(encoding="utf-8"),
            ended - float(armed.read_text(encoding="utf-8")),
        )

    @pytest.mark.parametrize(
        ("tests", "where"),
        [
            ("def test_it():\n    time.sleep(30)\n", "in test_it"),
            ("def test_it(stalled_cleanup):\n    assert False\n", "in stalled_cleanup"),
        ],
        ids=["stalled call", "stalled cleanup after a failed call"],
    )
    def test_a_phase_that_does_not_finish_is_killed_with_a_traceback_in_time(
        self, tmp_path: Path, tests: str, where: str
    ) -> None:
        deadline, grace = 0.5, 1

        done = self._run(tmp_path, deadline, tests, grace=grace)

        assert done.returncode == -signal.SIGKILL
        assert done.elapsed < deadline + grace + self.SLACK_SECONDS
        # The tracebacks of all threads were written first, and say where it stood.
        assert "most recent call first" in done.stderr
        assert where in done.stderr

    #: A script that cannot start the watchdog and then arms a deadline.
    CANNOT_START_THE_WATCHDOG = """
        import faulthandler
        import signal
        import subprocess

        from tests.deadline import watchdog


        def cannot_start(*arguments, **options):
            raise OSError(11, "the watchdog cannot be started")


        subprocess.Popen = cannot_start
        try:
            with watchdog(30, report_fd=2):
                print("the block ran")
        except OSError:
            print("the deadline was refused")
        print("a handler was left" if faulthandler.unregister(signal.SIGUSR1) else "no handler")
        """

    def test_a_deadline_that_cannot_be_armed_is_an_error_and_leaves_nothing_behind(self) -> None:
        # Arming is starting the watchdog, so a test whose watchdog cannot start does not run
        # unbounded: the deadline is an error, and the handler it registered is removed.
        done = subprocess.run(  # noqa: S603 - runs this interpreter on a fixed script
            [sys.executable, "-c", textwrap.dedent(self.CANNOT_START_THE_WATCHDOG)],
            cwd=REPOSITORY_ROOT,
            env=self._environment(),
            capture_output=True,
            text=True,
            timeout=PROCESS_TIMEOUT_SECONDS,
            check=False,
        )

        assert done.stdout == "the deadline was refused\nno handler\n", done.stderr

    def test_a_watchdog_whose_process_has_ended_signals_nobody(self) -> None:
        # The id of a process that has ended can belong to another process by the time a
        # watchdog wakes, so a watchdog that is not the child of the process it was
        # started for does nothing.  Without that, signalling the id of a process that is
        # gone would fail.
        gone = subprocess.run(
            [sys.executable, "-c", "import os; print(os.getpid())"],
            capture_output=True,
            text=True,
            timeout=PROCESS_TIMEOUT_SECONDS,
            check=True,
        ).stdout.strip()

        done = subprocess.run(  # noqa: S603 - runs this interpreter on a fixed script
            [sys.executable, "-I", "-S", "-c", WATCHDOG, gone, "0.05", "0.05"],
            capture_output=True,
            text=True,
            timeout=PROCESS_TIMEOUT_SECONDS,
            check=False,
        )

        assert (done.returncode, done.stderr) == (0, "")

    def test_a_test_that_finishes_in_time_is_not_signalled_and_its_watchdog_is_gone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The outer run is started with options in its environment that would deselect the
        # probe's one test if they reached it, and it must still run.
        monkeypatch.setenv("PYTEST_ADDOPTS", "-k TestTheDeadline")

        done = self._run(tmp_path, 30, "def test_it():\n    time.sleep(0.1)\n", grace=1)

        # That the watchdog was killed and reaped when the block ended is asserted by the
        # probe itself, after the block, so a probe that does not pass says so.
        assert done.returncode == 0, done.stdout
        assert "1 passed" in done.stdout
        assert "most recent call first" not in done.stderr


@pytest.fixture(scope="module")
def head_database(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create, once, a database at the head schema for the tests to copy.

    It is made by a process of its own, which is killed if it does not finish, so a stalled
    open cannot hang the run.

    Args:
        tmp_path_factory: Pytest's factory for directories that outlive one test.

    Returns:
        The file.

    """
    path = tmp_path_factory.mktemp("template") / "template.db"
    code = (
        "import asyncio, sys\n"
        "from engrava import open_store\n"
        "async def create():\n"
        "    async with open_store(sys.argv[1]):\n"
        "        pass\n"
        "asyncio.run(create())\n"
    )
    subprocess.run(  # noqa: S603 - runs this interpreter on a script written above
        [sys.executable, "-c", code, str(path)],
        check=True,
        timeout=PROCESS_TIMEOUT_SECONDS,
        capture_output=True,
    )
    return path


@pytest.fixture
def ws(tmp_path: Path, head_database: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Workspace]:
    """Provide a workspace, and undo every mode change it made.

    Args:
        tmp_path: Temporary directory.
        head_database: The database to copy.
        monkeypatch: Fixture used to make hook modules importable.

    Yields:
        The workspace.

    """
    with ExitStack() as stack:
        yield Workspace(tmp_path / PATH_MARK, head_database, stack, monkeypatch)


@pytest.fixture
def digit_limit() -> Iterator[None]:
    """Set the limit on the digits of an integer written as text, and restore it afterwards.

    The limit is a setting of the interpreter, and a test that needs an integer too long to be
    written as text must not depend on what it happens to be: it may have been raised or
    switched off.

    Yields:
        Nothing; the previous limit is restored when the test and its cleanup are done.

    """
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(INT_DIGIT_LIMIT)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(previous)


@pytest.fixture(params=["default", "debug"])
def mode(request: pytest.FixtureRequest) -> str:
    """Run a test once with the debug switch off and once with it on.

    Each mode is its own test, so a failure in one is never hidden behind a failure in the
    other, and a test can say which of the two a given assertion belongs to.

    Args:
        request: The fixture request, carrying the parameter.

    Returns:
        ``"default"`` or ``"debug"``.

    """
    return str(request.param)


def verify(
    row: Row, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], mode: str
) -> Startup:
    """Start the server in one mode and check what it printed against ``row``.

    Args:
        row: How to start, and what each mode must print.
        monkeypatch: Fixture used to set the environment.
        capfd: Fixture that captures the descriptors the summary is written to.
        mode: ``"default"`` or ``"debug"``.

    Returns:
        What the start printed, for assertions that go beyond ``row``.

    """
    started = launch(monkeypatch, capfd, row, debug=mode == "debug")
    if mode == "debug":
        check_debug(started, row)
    else:
        check_default(started, row)
    return started


class TestTheChecksCanFail:
    """The summary is the one the server wrote, and a summary that is wrong is rejected."""

    LOG = f"INFO engrava_mcp: Config path: /x.yaml. {MESSAGE_MARK}"
    TRACE = "Traceback (most recent call last):\n  File 'x', line 1\nValueError: boom\n"

    def _started(self, summary: str) -> Startup:
        before, written, trace = separate(f"{self.LOG}\n", [summary], f"{summary}\n{self.TRACE}")
        return Startup(1, "", f"{before}{summary}\n{trace}", before, written, trace)

    def test_a_log_that_reads_like_a_summary_does_not_stand_in_for_one(self) -> None:
        # The log's continuation line begins like a summary and holds the cause and the
        # labels; the server wrote no summary.
        cause, labels = MESSAGE_MARK, " Config path: /x.yaml."
        log = f"INFO engrava_mcp: opening\nengrava-mcp: something. {cause}{labels}\n"

        with pytest.raises(AssertionError, match="0 summaries"):
            separate("", [], f"{log}{self.TRACE}")

    def test_a_write_that_standard_error_does_not_continue_with_is_rejected(self) -> None:
        with pytest.raises(AssertionError, match="does not continue"):
            separate("", ["engrava-mcp: something."], f"{self.LOG}\n{self.TRACE}")

    def test_a_summary_is_separated_from_the_log_before_it_and_the_traceback_after_it(self) -> None:
        summary = f"engrava-mcp: something. {MESSAGE_MARK} Config path: /x.yaml."

        started = self._started(summary)

        assert started.before == f"{self.LOG}\n"
        assert started.summary == summary
        assert started.traceback == self.TRACE

    @pytest.mark.parametrize(
        ("stderr", "complaint"),
        [
            ("PRIVATE extra {summary}\n", "something precedes the summary on its line"),
            (
                f"opening the store from {CFG}\nPRIVATE extra {{summary}}\n",
                "something precedes the summary on its line",
            ),
            ("PRIVATE extra\n{summary}\n", "is no log record"),
            ("{summary} PRIVATE extra\n", "not on standard error as a line of its own"),
            (
                f"opening the store from {CFG}\x0bopening the store from {DB}\n{{summary}}\n",
                "is no log record",
            ),
        ],
        ids=[
            "prefixed line",
            "prefixed line after a record",
            "line before",
            "suffixed line",
            "two records joined by a vertical tab",
        ],
    )
    def test_text_that_is_not_a_log_record_beside_the_summary_is_rejected(
        self, stderr: str, complaint: str, mode: str
    ) -> None:
        # What a real process wrote, in both modes, with a traceback after the summary under
        # debug: the summary is there, so only what stands beside it tells these apart.
        summary = f"engrava-mcp: {config._NO_STORE_CONFIGURED_MESSAGE}"
        trace = self.TRACE if mode == "debug" else ""

        with pytest.raises(AssertionError, match=complaint):
            check_real_stderr(stderr.format(summary=summary) + trace, summary, mode)

    def test_whole_log_records_before_the_summary_are_accepted(self, mode: str) -> None:
        summary = f"engrava-mcp: {config._NO_STORE_CONFIGURED_MESSAGE}"
        records = f"opening the store from {CFG}\n{config._NO_PROVIDER_WARNING}\n"
        trace = self.TRACE if mode == "debug" else ""

        check_real_stderr(f"{records}{summary}\n{trace}", summary, mode)

    def test_the_stamp_of_a_database_that_is_not_there_is_an_error_and_makes_no_file(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "missing.db"

        with pytest.raises(sqlite3.OperationalError):
            stamped_version(missing)

        assert not missing.exists()

    @pytest.mark.integration
    def test_the_stamp_of_a_database_is_read_whatever_characters_its_path_holds(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "stamped #1 ?x%.db"
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA user_version=7")
        connection.commit()
        connection.close()

        assert stamped_version(path) == 7

    def test_a_debug_check_fails_when_the_summary_lacks_the_cause(self) -> None:
        # The log carries the cause and the label; the summary does not carry the cause.
        row = Row(
            config="/x.yaml",
            debug_words="engrava-mcp: something.",
            cause=MESSAGE_MARK,
            labels=" Config path: /x.yaml.",
        )

        with pytest.raises(AssertionError):
            check_debug(self._started("engrava-mcp: something. Config path: /x.yaml."), row)

    @pytest.mark.parametrize(
        "words",
        ["engrava-mcp: entirely wrong.", sqlite_debug_words(CFG)],
        ids=["wrong words", "advice missing"],
    )
    def test_a_debug_check_fails_when_the_words_before_the_cause_are_not_the_expected_ones(
        self, words: str
    ) -> None:
        # The cause and the labels are the right ones and a traceback follows, so only the
        # diagnostic wording tells this summary from the one the row expects.
        row = Row(
            config="/x.yaml",
            debug_words=sqlite_debug_words(CFG, UNABLE_TO_OPEN),
            cause=UNABLE_TO_OPEN,
            labels=" Config path: /x.yaml.",
        )

        with pytest.raises(AssertionError):
            check_debug(self._started(f"{words} {UNABLE_TO_OPEN} Config path: /x.yaml."), row)

    def test_a_debug_check_accepts_the_summary_the_row_expects(self) -> None:
        row = Row(
            config="/x.yaml",
            debug_words="engrava-mcp: something.",
            cause=MESSAGE_MARK,
            labels=" Config path: /x.yaml.",
        )

        check_debug(
            self._started(f"engrava-mcp: something. {MESSAGE_MARK} Config path: /x.yaml."), row
        )


@pytest.mark.integration
class TestTheDebugPromise:
    """With the debug switch on a startup failure names the paths it concerns."""

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_schema_refusal_names_the_paths_under_debug_and_none_by_default(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.database(version=72)
        cause = refusal_of(lambda: open_store(ws.database("probe.db", version=72)))
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            default=newer_summary(variable, 72),
            cause=cause,
            labels=labels,
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_configuration_that_does_not_parse_carries_its_whole_cause_under_debug(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The cause spans several lines, so the summary does too: the labelled path follows
        # its last line, and nothing about it may be read off the first line alone.
        file = ws.root / f"{CONFIG_MARK}.yaml"
        file.write_text(f"database: [\n  path: {DATABASE_MARK}\n", encoding="utf-8")
        with pytest.raises(ConfigError) as expected:
            load_config(str(file))
        cause = str(expected.value)
        assert "\n" in cause, "the fixture must have a cause of more than one line"
        row = Row(
            config=str(file),
            default=config_summary(CFG),
            cause=cause,
            labels=labels_of(file),
            absent=(PATH_MARK, CONFIG_MARK, DATABASE_MARK),
        )

        started = verify(row, monkeypatch, capfd, mode)

        if mode == "debug":
            # The traceback is asserted on its own and carries the cause line by line, so it
            # cannot be what satisfies the check on the summary.
            assert cause in started.summary
            assert cause.splitlines()[0] in started.traceback
        else:
            assert cause not in started.stderr


@pytest.mark.integration
class TestSchemaVersionRefusals:
    """All four schema reasons, on both routes."""

    @pytest.mark.parametrize("route", ROUTES)
    @pytest.mark.parametrize("read_only", [False, True])
    def test_a_database_from_a_newer_engrava_keeps_its_advice(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        *,
        read_only: bool,
        mode: str,
    ) -> None:
        database = ws.database(version=90)
        probe = ws.database("probe.db", version=90)
        cause = refusal_of(
            (lambda: open_read_only(probe)) if read_only else (lambda: open_store(probe))
        )
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            read_only=read_only,
            default=newer_summary(variable, 90),
            cause=cause,
            labels=labels,
        )

        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_database_behind_the_head_schema_keeps_its_advice(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.database(version=3)
        probe = ws.database("probe.db", version=3)
        cause = refusal_of(lambda: open_read_only(probe))
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            read_only=True,
            default=behind_summary(variable, 3),
            cause=cause,
            labels=labels,
        )

        verify(row, monkeypatch, capfd, mode)

    def test_the_two_sub_floor_refusals_say_different_things(self, ws: Workspace) -> None:
        populated = refusal_of(lambda: open_store(ws.sub_floor_database("populated", "a.db")))
        stale = refusal_of(lambda: open_store(ws.sub_floor_database("stale", "b.db")))

        assert populated != stale
        assert "already carries a core table" in populated
        assert "already carries a core table" not in stale

    @pytest.mark.parametrize("route", ROUTES)
    @pytest.mark.parametrize("shape", ["populated", "stale"])
    def test_the_two_sub_floor_refusals_get_the_generic_summary(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        shape: str,
        *,
        mode: str,
    ) -> None:
        # Each shape is run against the library on a copy of its own, so the cause a row
        # expects is its own and the two rows cannot be told apart by a shared prefix.
        cause = refusal_of(lambda: open_store(ws.sub_floor_database(shape, "probe.db")))
        database = ws.sub_floor_database(shape)
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            default=unexpected_summary(variable, "SchemaVersionError"),
            debug_words=unexpected_debug_words(variable, "SchemaVersionError"),
            cause=cause,
            labels=labels,
        )

        verify(row, monkeypatch, capfd, mode)


@pytest.mark.integration
class TestSqliteReasons:
    """The SQLite text a summary echoes is a fixed message, produced here from a real file."""

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_read_write_open_in_a_missing_directory(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.root / "missing" / f"{DATABASE_MARK}.db"
        cause = sqlite_error_text(str(database), "PRAGMA user_version")
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            default=sqlite_summary(variable, UNABLE_TO_OPEN),
            debug_words=sqlite_debug_words(variable, UNABLE_TO_OPEN),
            cause=cause,
            labels=labels,
        )

        assert cause == UNABLE_TO_OPEN
        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_read_only_open_of_a_file_that_cannot_be_read(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.database()
        ws.restrict(database, NO_ACCESS)
        assert not os.access(database, os.R_OK), (
            "this process can read a mode 000 file (running as root?), so the test would "
            "pass without testing anything"
        )
        uri = f"{database.absolute().as_uri()}?mode=ro"
        cause = sqlite_error_text(uri, "PRAGMA user_version", uri=True)
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            read_only=True,
            default=sqlite_summary(variable, UNABLE_TO_OPEN),
            debug_words=sqlite_debug_words(variable, UNABLE_TO_OPEN),
            cause=cause,
            labels=labels,
        )

        assert cause == UNABLE_TO_OPEN
        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_read_write_open_of_a_database_the_process_cannot_write(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.database(mode="delete")
        ws.restrict(database, READ_ONLY_FILE)
        assert not os.access(database, os.W_OK), (
            "this process can write a mode 444 file (running as root?), so the test would "
            "pass without testing anything"
        )
        cause = sqlite_error_text(str(database), "PRAGMA journal_mode=WAL")
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            default=sqlite_summary(variable, READONLY_DATABASE),
            debug_words=sqlite_debug_words(variable, READONLY_DATABASE),
            cause=cause,
            labels=labels,
        )

        assert cause == READONLY_DATABASE
        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_read_only_start_against_a_database_another_connection_holds(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.database(mode="delete")
        ws.hold_exclusively(database)
        uri = f"{database.absolute().as_uri()}?mode=ro"
        cause = sqlite_error_text(uri, "PRAGMA user_version", uri=True, timeout=0.1)
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            read_only=True,
            default=sqlite_summary(variable, DATABASE_LOCKED),
            debug_words=sqlite_debug_words(variable, DATABASE_LOCKED),
            cause=cause,
            labels=labels,
        )

        assert cause == DATABASE_LOCKED
        verify(row, monkeypatch, capfd, mode)

    def test_a_path_that_is_only_in_the_text_is_not_echoed(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        text = f"unable to open database: file:/{PATH_MARK}/{MESSAGE_MARK}.db?mode=ro"
        hook = ws.hook(
            f"""
            import sqlite3
            raise sqlite3.OperationalError({text!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=sqlite_summary(CFG),
            debug_words=sqlite_debug_words(CFG),
            cause=str(sqlite3.OperationalError(text)),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_str_subclass_with_the_text_of_a_member_is_not_a_member(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The text equals a member of the set, but the object is not an exact ``str``: it
        # formats itself as the marker, so it must neither be accepted nor be printed.
        hook = ws.hook(
            f"""
            import sqlite3

            class Text(str):
                def __format__(self, spec):
                    return {MESSAGE_MARK!r}

                def __add__(self, other):
                    return {MESSAGE_MARK!r}

                def __radd__(self, other):
                    return {MESSAGE_MARK!r}

            class Error(sqlite3.OperationalError):
                def __str__(self):
                    return Text({DATABASE_LOCKED!r})

            raise Error("x")
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=sqlite_summary(CFG),
            debug_words=sqlite_debug_words(CFG),
            cause=DATABASE_LOCKED,
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_query_of_a_hooks_own_names_no_database(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(
            """
            import sqlite3
            connection = sqlite3.connect(":memory:")
            try:
                connection.execute("SELECT * FROM missing_table")
            finally:
                connection.close()
            """
        )
        cause = sqlite_error_text(":memory:", "SELECT * FROM missing_table")
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=sqlite_summary(CFG),
            debug_words=sqlite_debug_words(CFG),
            cause=cause,
            labels=labels_of(file, database),
        )

        started = verify(row, monkeypatch, capfd, mode)

        # It says what failed and accuses nothing: no database, no file, no remedy.
        words = words_of(started, row, mode)
        assert "database named by" not in words
        assert "directory" not in words

    def test_a_hook_that_opens_a_file_of_its_own_gets_conditional_advice(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        auxiliary = f"file:{ws.root}/AUXMARK/missing.db?mode=ro"
        hook = ws.hook(
            f"""
            import sqlite3
            sqlite3.connect({auxiliary!r}, uri=True)
            """
        )
        reason = sqlite_error_text(auxiliary, "PRAGMA user_version", uri=True)
        database = ws.database()
        file = ws.config(database, hook=hook)
        # Whether SQLite's text for this failure is one of the fixed messages depends on its
        # build; either way the summary is complete and says nothing about the selected file.
        shown = UNABLE_TO_OPEN if reason == UNABLE_TO_OPEN else None
        row = Row(
            config=str(file),
            default=sqlite_summary(CFG, shown),
            debug_words=sqlite_debug_words(CFG, shown),
            cause=reason,
            labels=labels_of(file, database),
            absent=(*ALL_MARKS, "AUXMARK"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert "database named by" not in words_of(started, row, mode)


#: The reasons an operating system failure gets by default, by ``errno``.
OS_REASONS = {
    errno.ENOENT: "No such file or directory",
    errno.ENOTDIR: "Not a directory",
    errno.EISDIR: "Is a directory",
    errno.EACCES: "Permission denied",
    errno.EPERM: "Operation not permitted",
    errno.EROFS: "Read-only file system",
    errno.ENAMETOOLONG: "File name too long",
}

#: An ``errno`` that no operating system uses, so no mapping can have it.
UNMAPPED_ERRNO = 77123


@pytest.mark.integration
class TestOperatingSystemFailures:
    """The wording comes from the error number, never from the text the error carries."""

    @staticmethod
    def _os_error_row(ws: Workspace, code: object, reason: str) -> Row:
        hook = ws.hook(
            f"""
            raise OSError({code!r}, {STRERROR_MARK!r}, {FILENAME_MARK!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        return Row(
            config=str(file),
            default=os_summary(CFG, reason),
            debug_words=os_debug_words(CFG),
            cause=str(OSError(code, STRERROR_MARK, FILENAME_MARK)),
            labels=labels_of(file, database),
        )

    @pytest.mark.parametrize(("code", "reason"), sorted(OS_REASONS.items()))
    def test_each_recognised_errno_gets_its_canonical_reason(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        code: int,
        reason: str,
        *,
        mode: str,
    ) -> None:
        verify(self._os_error_row(ws, code, reason), monkeypatch, capfd, mode)

    def test_an_unmapped_errno_gets_the_fixed_fallback(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        row = self._os_error_row(ws, UNMAPPED_ERRNO, "an operating system error")

        verify(row, monkeypatch, capfd, mode)

    def test_an_errno_that_is_not_a_number_gets_the_fixed_fallback(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # ``errno`` is whatever the raising code put there; a text must not be looked up.
        hook = ws.hook(
            f"""
            raise OSError({VERSION_MARK!r}, {STRERROR_MARK!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=os_summary(CFG, "an operating system error"),
            debug_words=os_debug_words(CFG),
            cause=str(OSError(VERSION_MARK, STRERROR_MARK)),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_an_errno_that_is_a_subclass_of_int_gets_the_fixed_fallback(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The value equals EACCES, but it is not an exact ``int``: it hashes and formats
        # as it likes, so it is not looked up and not printed.
        hook = ws.hook(
            f"""
            import errno

            class Code(int):
                def __hash__(self):
                    raise RuntimeError({MESSAGE_MARK!r})

                def __format__(self, spec):
                    return {MESSAGE_MARK!r}

            error = OSError(errno.EACCES, {STRERROR_MARK!r})
            error.errno = Code(errno.EACCES)
            raise error
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=os_summary(CFG, "an operating system error"),
            debug_words=os_debug_words(CFG),
            cause=str(OSError(errno.EACCES, STRERROR_MARK)),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_the_original_text_is_what_the_error_says_not_what_it_formats_as(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(
            f"""
            import errno

            class {CLASS_MARK}(OSError):
                def __str__(self):
                    return "[Errno 13] FULL_ORIGINAL_REASON"

                def __format__(self, spec):
                    return "compact representation"

            raise {CLASS_MARK}(errno.EACCES, {STRERROR_MARK!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=os_summary(CFG, "Permission denied"),
            debug_words=os_debug_words(CFG),
            cause="[Errno 13] FULL_ORIGINAL_REASON",
            labels=labels_of(file, database),
            absent=(*ALL_MARKS, "FULL_ORIGINAL_REASON"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert "compact representation" not in started.summary

    @pytest.mark.parametrize("folder", ["", "O'Brien"])
    def test_a_directory_named_as_the_configuration_is_told_by_its_errno(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        folder: str,
        mode: str,
    ) -> None:
        # The operating system quotes the name in its own sentence, and quotes it with a
        # double quote when it holds an apostrophe: the cause is taken as it says it.
        (ws.root / folder).mkdir(exist_ok=True)
        directory = ws.root / folder / f"{CONFIG_MARK}.yaml"
        directory.mkdir()
        row = Row(
            config=str(directory),
            default=os_summary(CFG, "Is a directory"),
            debug_words=os_debug_words(CFG),
            cause=error_text(lambda: load_config(str(directory))),
            labels=labels_of(directory),
            absent=(PATH_MARK, CONFIG_MARK),
        )

        verify(row, monkeypatch, capfd, mode)


@pytest.mark.integration
class TestStepsOfTheOpen:
    """A wait that ran out names its step by default only when engrava itself names it so."""

    #: Operations that carry text a name must not: none is one of engrava's step names.
    NOT_STEPS = (
        f"core /{OPERATION_MARK}/private.db",
        f"sqlite-vec index setup /{OPERATION_MARK}/private.db",
        f"core migration to schema version 13 /{OPERATION_MARK}/private.db",
        "core migration to schema version 834921",
        f"core migration to schema version 834921 {OPERATION_MARK}",
        "core migration to schema version 00000013",
        "core migration to schema version 2",
        "core migration to schema version 23",
        "core migration to schema version +13",
        "core migration to schema version 13 ",
        "core migration to schema version " + chr(0xFF11) + chr(0xFF13),
        "Core migration to schema version 13",
        f"{OPERATION_MARK}",
        f"extension migration{OPERATION_MARK}",
        f"extension migrationXYZ {OPERATION_MARK}",
        "extension migrationXYZ",
        "extension migration",
        f"extension migration setup for {OPERATION_MARK}",
        f"extension migration setup for '{OPERATION_MARK}' trailing",
        f"Extension migration setup for '{OPERATION_MARK}'",
        f"extension migration '{OPERATION_MARK}' of",
        f"extension migration '{OPERATION_MARK}' of '{OPERATION_MARK}' of '{OPERATION_MARK}'",
        f"extension migration '{OPERATION_MARK}' of {OPERATION_MARK}",
        f"extension migration '{OPERATION_MARK}\" of '{OPERATION_MARK}'",
        f"extension migration setup for '{OPERATION_MARK}\n'",
        # Quoted, but not as engrava writes a name: an invalid escape, an escape of a
        # character ``repr`` keeps as it is, the wrong escaped quote, a raw tab.
        "extension migration setup for '\\xGG'",
        "extension migration setup for '\\d'",
        "extension migration setup for '\\u00e9'",
        "extension migration setup for 'it\\'s'",
        f"extension migration setup for '{OPERATION_MARK}\t'",
        f"extension migration '{OPERATION_MARK}\t' of '{OPERATION_MARK}'",
        f"extension migration '{OPERATION_MARK}' of '{OPERATION_MARK}\t'",
    )

    #: The steps engrava names, which a summary shows.
    STEPS = (
        "connection setup",
        "schema setup",
        "core schema bootstrap",
        "sqlite-vec index setup",
        "sqlite-vec index rebuild",
        "core migration to schema version 3",
        "core migration to schema version 13",
        "core migration to schema version 22",
    )

    #: Extension migration steps in the two complete forms engrava builds, with names that
    #: need every kind of quoting a ``repr`` has.
    EXTENSION_STEPS = (
        f"extension migration setup for {OPERATION_MARK!r}",
        f"extension migration {'0001_init.sql'!r} of {'/private/' + OPERATION_MARK!r}",
        f"extension migration setup for {OPERATION_MARK + chr(39) + 's'!r}",
        f"extension migration {OPERATION_MARK + chr(10) + 'x'!r} of {OPERATION_MARK + chr(34)!r}",
        f"extension migration {OPERATION_MARK + chr(92)!r} of {'a' * 40!r}",
        f"extension migration setup for {OPERATION_MARK + chr(0xE9) + chr(9)!r}",
    )

    @staticmethod
    def _contention_row(ws: Workspace, operation: str, step: str) -> Row:
        hook = ws.hook(
            f"""
            from engrava import WriteContentionError
            raise WriteContentionError(operation={operation!r}, attempts=1)
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        return Row(
            config=str(file),
            default=contention_summary(CFG, step),
            cause=str(WriteContentionError(operation=operation, attempts=1)),
            labels=labels_of(file, database),
        )

    @pytest.mark.parametrize("operation", NOT_STEPS)
    def test_a_name_that_is_not_one_of_engravas_gets_the_fallback_whole(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        operation: str,
        mode: str,
    ) -> None:
        row = self._contention_row(ws, operation, "a step of opening the store")

        started = verify(row, monkeypatch, capfd, mode)

        if mode == "default":
            assert operation not in started.stderr

    @pytest.mark.parametrize("operation", STEPS)
    def test_a_step_engrava_names_is_shown(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        operation: str,
        mode: str,
    ) -> None:
        row = self._contention_row(ws, operation, operation)

        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("operation", EXTENSION_STEPS)
    def test_an_extension_migration_step_is_named_only_as_one(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        operation: str,
        mode: str,
    ) -> None:
        row = self._contention_row(ws, operation, "an extension migration step")

        started = verify(row, monkeypatch, capfd, mode)

        if mode == "default":
            assert OPERATION_MARK not in started.stderr

    def test_a_spelling_python_only_warns_about_is_rejected_without_a_warning(self) -> None:
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")

            step = config._open_step("extension migration setup for '\\d'")

        assert step == "a step of opening the store"
        assert [str(warning.message) for warning in raised] == []

    def test_a_wait_that_ran_out_on_a_read_only_server_is_told_the_same_way(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        row = replace(self._contention_row(ws, "schema setup", "schema setup"), read_only=True)

        verify(row, monkeypatch, capfd, mode)

    def test_the_advice_to_wait_or_stop_is_inside_the_condition_on_the_configuration_route(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        # Nothing says which database was busy, so every instruction about it, this one
        # included, is given on the condition that it is the selected one.
        row = self._contention_row(ws, "schema setup", "schema setup")

        started = verify(row, monkeypatch, capfd, "default")

        sentences = started.summary.split(". ")
        advice = [text for text in sentences if "wait for the connection" in text]
        assert len(advice) == 1
        assert advice[0].startswith(f"If it is the database selected by {CFG}, ")
        assert advice[0].endswith(
            "wait for the connection holding it busy to finish, then start the server again"
        )
        # The connection that holds the database busy can belong to this very process, so
        # the advice names no process and tells nobody to stop one.
        assert "process" not in started.summary
        assert "stop" not in started.summary

    def test_an_operation_that_is_not_text_gets_the_fallback(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(
            """
            from engrava import WriteContentionError
            raise WriteContentionError(operation=None, attempts=1)
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=contention_summary(CFG, "a step of opening the store"),
            cause=str(WriteContentionError(operation=cast("str", None), attempts=1)),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)


@pytest.mark.integration
class TestReadOnlyOpenRefusals:
    """Both refusals engrava makes on purpose, on both routes, from real files."""

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_file_that_does_not_exist(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.root / f"{DATABASE_MARK}.db"
        cause = refusal_of(lambda: open_read_only(database))
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            read_only=True,
            default=read_only_refusal_summary(variable),
            cause=cause,
            labels=labels,
        )

        assert "the file does not exist" in cause
        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_wal_database_in_a_directory_the_process_cannot_write(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        database = ws.database()
        ws.restrict(database, READ_ONLY_FILE)
        where, labels = ws.where(route, database)
        ws.restrict(ws.root, READ_ONLY_DIRECTORY)
        assert not os.access(ws.root, os.W_OK), (
            "this process can write a mode 555 directory (running as root?), so the test "
            "would pass without testing anything"
        )
        cause = refusal_of(lambda: open_read_only(database))
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            read_only=True,
            default=read_only_refusal_summary(variable),
            cause=cause,
            labels=labels,
        )

        assert "the database is in WAL mode" in cause
        verify(row, monkeypatch, capfd, mode)

    def test_a_refusal_of_a_file_the_hook_opened_is_told_as_one_of_a_database_the_store_opens(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The hook opens a file of its own read-only and engrava refuses that open. The
        # exception does not say which database it concerns, so the summary does not claim
        # it is the selected one: it gives the causes on the condition that it is.
        auxiliary = ws.root / "AUXMARK.db"
        hook = ws.hook(
            f"""
            from engrava import open_read_only

            async def attempt():
                async with open_read_only({str(auxiliary)!r}):
                    pass

            run_async(attempt)
            """,
            prelude=NESTED_OPEN,
        )
        cause = refusal_of(lambda: open_read_only(auxiliary))
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            read_only=True,
            default=read_only_refusal_summary(CFG),
            cause=cause,
            labels=labels_of(file, database),
            absent=(*ALL_MARKS, "AUXMARK"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert "named by" not in words_of(started, row, mode)

    def test_the_same_refusal_on_a_read_write_server_is_not_given_the_advice(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # Only a read-only open is refused for these causes, so on a read-write server the
        # advice cannot apply: the refusal is told as an unexpected failure.
        auxiliary = ws.root / "AUXMARK.db"
        hook = ws.hook(
            f"""
            from engrava import open_read_only

            async def attempt():
                async with open_read_only({str(auxiliary)!r}):
                    pass

            run_async(attempt)
            """,
            prelude=NESTED_OPEN,
        )
        cause = refusal_of(lambda: open_read_only(auxiliary))
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "ReadOnlyOpenError"),
            debug_words=unexpected_debug_words(CFG, "ReadOnlyOpenError"),
            cause=cause,
            labels=labels_of(file, database),
            absent=(*ALL_MARKS, "AUXMARK"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert "does not exist" not in words_of(started, row, mode)

    def test_a_filename_that_begins_like_a_refusal_proves_nothing(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The selected database is ``:memory:`` on a read-write server, and the hook opens
        # a missing file whose name begins with the words engrava's message begins with for
        # ``:memory:``.  Engrava's genuine refusal of that file is not about the selected
        # database, and the server's advice to create or switch it cannot apply.
        name = f":memory: read-only: {MESSAGE_MARK}.db"
        hook = ws.hook(
            f"""
            from engrava import open_read_only

            async def attempt():
                async with open_read_only({name!r}):
                    pass

            run_async(attempt)
            """,
            prelude=NESTED_OPEN,
        )
        cause = refusal_of(lambda: open_read_only(name))
        assert cause.startswith("Cannot open :memory: read-only: ")
        file = ws.config(":memory:", hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "ReadOnlyOpenError"),
            debug_words=unexpected_debug_words(CFG, "ReadOnlyOpenError"),
            cause=cause,
            labels=labels_of(file, ":memory:"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert "does not exist" not in words_of(started, row, mode)


class TestMemoryDatabase:
    """``:memory:`` is refused at engrava's guard and nowhere else."""

    @staticmethod
    def _named_memory(ws: Workspace, content: str | bytes, directory: str) -> Path:
        folder = ws.root / directory
        folder.mkdir()
        target = folder / ":memory:"
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
        return folder

    def test_the_bare_route_keeps_the_literal_in_both_modes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        row = Row(
            db=":memory:",
            read_only=True,
            default=in_memory_summary(DB, hint=False),
            cause=refusal_of(lambda: open_read_only(":memory:")),
            labels=" Path: :memory:.",
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_path_that_engrava_reads_as_memory_is_refused_too(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # ``./:memory:`` is ``:memory:`` once engrava has normalised it, so engrava's own
        # guard refuses it and the summary says so.
        row = Row(
            db="./:memory:",
            read_only=True,
            default=in_memory_summary(DB, hint=False),
            cause=refusal_of(lambda: open_read_only("./:memory:")),
            labels=" Path: ./:memory:.",
        )

        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.integration
    def test_a_memory_database_selected_by_the_configuration_names_the_file_only_under_debug(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        file = ws.config(":memory:")
        row = Row(
            config=str(file),
            read_only=True,
            default=in_memory_summary(CFG, hint=True),
            cause=refusal_of(lambda: open_read_only(":memory:")),
            labels=labels_of(file, ":memory:"),
        )

        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.integration
    def test_a_read_write_memory_configuration_that_fails_otherwise_is_told_as_it_is(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # Read-write, so nothing is read-only: the failure is the hook's own ValueError.
        file = ws.config(":memory:", hook=".Hook")
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=error_text(lambda: importlib.import_module("")),
            labels=labels_of(file, ":memory:"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)

    @pytest.mark.integration
    def test_a_configuration_file_named_memory_that_is_not_text_is_told_as_it_is(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        content = b"\xff\xfe\x00 not utf-8"
        folder = self._named_memory(ws, content, "undecodable")
        row = Row(
            config=":memory:",
            read_only=True,
            cwd=folder,
            default=unexpected_summary(CFG, "UnicodeDecodeError"),
            debug_words=unexpected_debug_words(CFG, "UnicodeDecodeError"),
            cause=error_text(lambda: content.decode("utf-8")),
            labels=labels_of(":memory:"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)

    @pytest.mark.integration
    def test_a_configuration_file_named_memory_with_an_impossible_date_is_told_as_it_is(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The date is rejected with a plain ``ValueError``, before the opener is called.
        folder = self._named_memory(ws, "date: 2026-02-31\n", "impossible-date")
        row = Row(
            config=":memory:",
            read_only=True,
            cwd=folder,
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=error_text(lambda: dt.date(2026, 2, 31)),
            labels=labels_of(":memory:"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)

    @pytest.mark.integration
    def test_a_read_only_open_that_fails_after_the_guard_is_not_the_memory_refusal(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The configuration file is named ``:memory:`` and selects a database at the head
        # schema; the schema check passes and the hook's class path then fails, still inside
        # the opener. A catch around the whole opener would take this for the refusal.
        database = ws.database()
        folder = ws.root / "named-memory"
        folder.mkdir()
        (folder / ":memory:").write_text(
            f"database:\n  path: '{database}'\nhooks:\n  class: '.Hook'\n", encoding="utf-8"
        )
        row = Row(
            config=":memory:",
            read_only=True,
            cwd=folder,
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=error_text(lambda: importlib.import_module("")),
            labels=labels_of(":memory:", database),
            absent=(PATH_MARK, DATABASE_MARK),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)

    @pytest.mark.integration
    @pytest.mark.parametrize(
        ("selected", "read_only"), [("memory", False), ("file", False), ("file", True)]
    )
    def test_the_guard_run_by_a_hook_on_a_database_of_its_own_is_not_the_refusal(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        selected: str,
        mode: str,
        *,
        read_only: bool,
    ) -> None:
        # The hook asks engrava to open ``:memory:`` read-only, which is refused with the
        # guard's own message, as the selected database's open would be.  Which open raised
        # it cannot be told from the exception, so it is told as an ordinary ValueError: no
        # advice to unset read-only mode, which a read-write server never had on.
        database: Path | str = ":memory:" if selected == "memory" else ws.database()
        hook = ws.hook(GUARD_FROM_A_HOOK)
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            read_only=read_only,
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=refusal_of(lambda: open_read_only(":memory:")),
            labels=labels_of(file, database),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)

    @pytest.mark.integration
    def test_the_guards_message_raised_by_a_hook_is_not_the_refusal_of_the_selected_database(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # A hook that raises the guard's message itself, for a selected file database.
        hook = ws.hook(
            f"""
            raise ValueError({IN_MEMORY_REFUSAL!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            read_only=True,
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=IN_MEMORY_REFUSAL,
            labels=labels_of(file, database),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)

    @pytest.mark.integration
    @pytest.mark.parametrize(
        ("selected", "read_only"), [("memory", False), ("file", False), ("file", True)]
    )
    @pytest.mark.parametrize("folder", ["", READ_ONLY_ENV_VAR])
    @pytest.mark.usefixtures("digit_limit")
    def test_a_value_error_that_cannot_be_rendered_is_still_summarised(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        selected: str,
        *,
        folder: str,
        mode: str,
        read_only: bool,
    ) -> None:
        # ``str`` of this error raises (the number has too many digits for a text), so the
        # words that need the text cannot be built.  The default summary needs no text; the
        # debug summary falls back to the words that are made of nothing the error supplied.
        # The configuration may live in a directory that carries the name of the variable:
        # that is a path, and a path is not advice.
        database: Path | str = ":memory:" if selected == "memory" else ws.database()
        hook = ws.hook("raise ValueError(10**5000)\n")
        file = ws.config(database, hook=hook, folder=folder)
        labels = labels_of(file, database)
        row = Row(
            config=str(file),
            read_only=read_only,
            default=unexpected_summary(CFG, "ValueError"),
            labels=labels,
            debug_summary=f"{fallback_words(CFG)}{labels}",
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)


@pytest.mark.integration
class TestConfigurationErrors:
    """A configuration error says so and prints no value, early or late."""

    def test_an_early_error_from_reading_the_file(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        file = ws.root / f"{CONFIG_MARK}.yaml"
        file.write_text(f"{MESSAGE_MARK}\n", encoding="utf-8")
        row = Row(
            config=str(file),
            default=config_summary(CFG),
            cause=error_text(lambda: load_config(str(file))),
            labels=labels_of(file),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_late_error_from_the_class_the_configuration_names(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        database = ws.database()
        hook = f"{MESSAGE_MARK}.not.a.module.Hook"
        file = ws.config(database, hook=hook)
        probe = ws.database("probe.db")
        row = Row(
            config=str(file),
            default=config_summary(CFG),
            cause=refusal_of(lambda: open_store(probe, config=EngravaConfig(hooks_class=hook))),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)


@pytest.mark.integration
class TestAttribution:
    """A refusal or a remedy is told about the selected database only as far as it is known.

    The exception a refusal arrives as does not say which database it concerns, and the code
    a configuration names runs inside the same engrava call, so the summary says a database
    the store opens was refused and gives the advice on the condition that it is the selected
    one.  Nothing is read from the files to decide it.
    """

    #: Runs engrava's own schema check on a private database stamped 72.
    SCHEMA_CHECK_ON_ANOTHER_DATABASE = """
        import aiosqlite
        from engrava import SqliteEngravaCore

        async def check():
            connection = await aiosqlite.connect(":memory:")
            try:
                await connection.execute("PRAGMA user_version=72")
                await SqliteEngravaCore(connection).ensure_schema()
            finally:
                await connection.close()

        run_async(check)
        """

    @pytest.mark.parametrize(
        ("selected_stamp", "read_only"), [(None, False), (72, False), (None, True)]
    )
    def test_a_schema_check_a_hook_ran_on_another_database(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        selected_stamp: int | None,
        mode: str,
        *,
        read_only: bool,
    ) -> None:
        # Whether the selected database is at head or also stamped 72, nothing tells the
        # refusal of the other database from a refusal of the selected one, so neither is
        # told as the selected one's.  A read-only server runs the hook too, once the
        # selected database has passed its own check.
        hook = ws.hook(self.SCHEMA_CHECK_ON_ANOTHER_DATABASE, prelude=NESTED_OPEN)
        database = ws.database(version=selected_stamp)
        cause = refusal_of(lambda: open_store(ws.database("probe.db", version=72)))
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            read_only=read_only,
            default=newer_summary(CFG, 72),
            cause=cause,
            labels=labels_of(file, database),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert f"the database named by {CFG}" not in words_of(started, row, mode)

    def test_a_genuine_refusal_of_the_selected_database_after_the_hook_changed_directory(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The configuration names its database by a relative path, which engrava has opened
        # before the hook runs.  The hook moves to another directory and returns normally,
        # and the selected database is then refused at the schema check.  The summary does
        # not look at any file, so where the relative path would now lead does not matter.
        elsewhere = ws.root / "elsewhere"
        elsewhere.mkdir()
        hook = ws.hook(
            f"""
            import os

            os.chdir({str(elsewhere)!r})

            class Hook:
                pass
            """
        )
        ws.database(version=72)
        cause = refusal_of(lambda: open_store(ws.database("probe.db", version=72)))
        file = ws.config(f"{DATABASE_MARK}.db", hook=hook)
        row = Row(
            config=str(file),
            cwd=ws.root,
            default=newer_summary(CFG, 72),
            cause=cause,
            labels=labels_of(file, f"{DATABASE_MARK}.db"),
        )

        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("read_only", [False, True])
    def test_a_refusal_for_a_database_that_is_behind_needs_a_read_only_server(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
        *,
        read_only: bool,
    ) -> None:
        # Only a read-only open refuses a database for being behind, and only on a read-only
        # server does the advice to start without the read-only variable apply.
        hook = ws.hook(
            """
            from engrava import SchemaVersionError
            raise SchemaVersionError.behind_head_read_only(5, 22)
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        cause = str(SchemaVersionError.behind_head_read_only(5, 22))
        default = (
            behind_summary(CFG, 5) if read_only else unexpected_summary(CFG, "SchemaVersionError")
        )
        row = Row(
            config=str(file),
            read_only=read_only,
            default=default,
            debug_words=None if read_only else unexpected_debug_words(CFG, "SchemaVersionError"),
            cause=cause,
            labels=labels_of(file, database),
        )

        started = verify(row, monkeypatch, capfd, mode)

        if not read_only:
            assert READ_ONLY_ENV_VAR not in words_of(started, row, mode)
            assert "never migrates" not in words_of(started, row, mode)

    def test_a_server_that_was_read_only_when_it_started_stays_so_whatever_a_hook_sets(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The hook unsets the read-only variable and raises a refusal that only a read-only
        # server gives; the mode the server was started in is the one that decides.
        hook = ws.hook(
            f"""
            import os
            from engrava import SchemaVersionError

            del os.environ[{READ_ONLY_ENV_VAR!r}]
            raise SchemaVersionError.behind_head_read_only(5, 22)
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            read_only=True,
            default=behind_summary(CFG, 5),
            cause=str(SchemaVersionError.behind_head_read_only(5, 22)),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_server_that_was_read_write_when_it_started_stays_so_whatever_a_hook_sets(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(
            f"""
            import os
            from engrava import SchemaVersionError

            os.environ[{READ_ONLY_ENV_VAR!r}] = "1"
            raise SchemaVersionError.behind_head_read_only(5, 22)
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "SchemaVersionError"),
            debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
            cause=str(SchemaVersionError.behind_head_read_only(5, 22)),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_hook_that_removes_the_route_variable_leaves_the_route_that_selected_the_store(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The route is the one that was active when the store was resolved: the hook's own
        # change to the environment neither loses it nor changes which variable is named.
        hook = ws.hook(
            f"""
            import os

            del os.environ[{CFG!r}]
            raise ValueError({MESSAGE_MARK!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=str(ValueError(MESSAGE_MARK)),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_store_resolution_error_a_hook_raised(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(
            """
            from engrava_mcp.config import StoreResolutionError
            raise StoreResolutionError("AUX_ONLY")
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "StoreResolutionError"),
            debug_words=unexpected_debug_words(CFG, "StoreResolutionError"),
            cause="AUX_ONLY",
            labels=labels_of(file, database),
            absent=(*ALL_MARKS, "AUX_ONLY"),
        )

        started = verify(row, monkeypatch, capfd, mode)

        # The advice to set a variable belongs to a launch that set neither.
        assert "No engrava store configured" not in started.stderr
        assert "Set" not in words_of(started, row, mode).replace(HINT_REASON, "")


@pytest.mark.integration
class TestTheRouteIsReadOnce:
    """The route that selects the store is read once, and a failure is told about that route.

    Anything that runs between the server reading its route and the store being resolved can
    change the environment, and so can the code a configuration names.  The store is opened
    from the route that was read, and the summary describes the same one.
    """

    @staticmethod
    def _change_the_environment_after_the_read(
        monkeypatch: pytest.MonkeyPatch, changes: dict[str, str]
    ) -> None:
        read = server._active_route

        def read_then_change() -> config._ActiveRoute | None:
            route = read()
            os.environ.update(changes)
            return route

        monkeypatch.setattr(server, "_active_route", read_then_change)

    def test_a_route_that_appears_after_the_read_does_not_select_a_store(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # Nothing selected a store when the route was read, so none is opened and the
        # summary says that, whatever the environment holds a moment later.
        missing = ws.root / f"{CONFIG_MARK}.yaml"
        self._change_the_environment_after_the_read(monkeypatch, {CFG: str(missing)})
        row = Row(default=TestNoRoute.EXPECTED, debug_summary=TestNoRoute.EXPECTED)

        verify(row, monkeypatch, capfd, mode)

    def test_a_configuration_that_appears_after_the_read_does_not_replace_the_database(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        database = ws.database(version=72)
        cause = refusal_of(lambda: open_store(ws.database("probe.db", version=72)))
        missing = ws.root / f"{CONFIG_MARK}.yaml"
        self._change_the_environment_after_the_read(monkeypatch, {CFG: str(missing)})
        row = Row(
            db=str(database),
            default=newer_summary(DB, 72),
            cause=cause,
            labels=f" Path: {database}.",
        )

        verify(row, monkeypatch, capfd, mode)


class TestNoRoute:
    """With neither variable selecting a store, both are named, in both modes."""

    EXPECTED = (
        f"engrava-mcp: No engrava store configured. Set {CFG} to an engrava.yaml path or "
        f"{DB} to a SQLite database path."
    )

    def test_neither_variable_is_set(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        row = Row(default=self.EXPECTED, debug_summary=self.EXPECTED, absent=())

        started = verify(row, monkeypatch, capfd, mode)

        assert started.summary == self.EXPECTED
        assert (started.traceback != "") == (mode == "debug")

    @pytest.mark.parametrize("variable", [CFG, DB])
    def test_a_variable_with_an_empty_value_selects_nothing(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        variable: str,
        mode: str,
    ) -> None:
        row = Row(
            config="" if variable == CFG else None,
            db="" if variable == DB else None,
            default=self.EXPECTED,
            debug_summary=self.EXPECTED,
            absent=(),
        )

        started = verify(row, monkeypatch, capfd, mode)

        assert started.summary == self.EXPECTED


@pytest.mark.integration
class TestUnexpectedFailures:
    """A failure that no builder is specific to is told without naming its class."""

    def test_a_class_with_a_marked_name_and_message(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(
            f"""
            class {CLASS_MARK}(Exception):
                pass

            raise {CLASS_MARK}({MESSAGE_MARK!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, UNNAMED),
            debug_words=unexpected_debug_words(CFG, CLASS_MARK),
            cause=MESSAGE_MARK,
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_failure_nested_in_a_thousand_single_member_groups_is_still_described(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # A group of one is how a task group reports one failure, and a callee can nest it
        # as deep as it likes: the failure inside is described, and no part of the groups
        # that wrap it reaches stderr by default.
        hook = ws.hook(
            f"""
            error = ValueError({MESSAGE_MARK!r})
            for _ in range({NESTING}):
                error = ExceptionGroup({GROUP_MARK!r}, [error])
            raise error
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=MESSAGE_MARK,
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_class_is_named_without_being_hashed_or_compared(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        # Looking the class up in the table must call nothing the class defines.  The summary
        # is the same whichever way the class is looked up, so the calls themselves are
        # recorded, in a file because a module whose import failed is not kept.
        calls = ws.root / "calls.txt"
        hook = ws.hook(
            f"""
            def record(call):
                with open({str(calls)!r}, "a", encoding="utf-8") as handle:
                    handle.write(call + "\\n")

            class Meta(type):
                def __hash__(cls):
                    record("hash")
                    return 0

                def __eq__(cls, other):
                    record("eq")
                    return False

            class {CLASS_MARK}(Exception, metaclass=Meta):
                pass

            raise {CLASS_MARK}({MESSAGE_MARK!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(config=str(file), default=unexpected_summary(CFG, UNNAMED))

        verify(row, monkeypatch, capfd, "default")

        assert not calls.exists(), calls.read_text(encoding="utf-8")

    @pytest.mark.parametrize("route", ROUTES)
    def test_a_file_that_is_not_a_database_is_named_by_its_type(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        route: str,
        mode: str,
    ) -> None:
        text = "this is text, not a database file. " * 8
        (ws.root / "probe.db").write_text(text, encoding="utf-8")
        cause = refusal_of(lambda: open_store(ws.root / "probe.db"))
        database = ws.root / f"{DATABASE_MARK}.db"
        database.write_text(text, encoding="utf-8")
        where, labels = ws.where(route, database)
        variable = DB if route == "db-path" else CFG
        row = Row(
            db=where.db,
            config=where.config,
            default=unexpected_summary(variable, "DatabaseError"),
            debug_words=unexpected_debug_words(variable, "DatabaseError"),
            cause=cause,
            labels=labels,
        )

        verify(row, monkeypatch, capfd, mode)

    @pytest.mark.parametrize("exception", ["ValueError", "UnicodeDecodeError"])
    def test_a_type_with_a_label_is_named_by_it(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        exception: str,
        mode: str,
    ) -> None:
        raised = (
            f"{exception}({MESSAGE_MARK!r})"
            if exception == "ValueError"
            else f"UnicodeDecodeError('utf-8', b'\\xff', 0, 1, {MESSAGE_MARK!r})"
        )
        original = (
            ValueError(MESSAGE_MARK)
            if exception == "ValueError"
            else UnicodeDecodeError("utf-8", b"\xff", 0, 1, MESSAGE_MARK)
        )
        hook = ws.hook(f"raise {raised}\n")
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, exception),
            debug_words=unexpected_debug_words(CFG, exception),
            cause=str(original),
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)

    def test_a_subclass_of_a_labelled_type_is_not_named_after_its_parent(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(
            f"""
            class {CLASS_MARK}(ValueError):
                pass

            raise {CLASS_MARK}({MESSAGE_MARK!r})
            """
        )
        database = ws.database()
        file = ws.config(database, hook=hook)
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, UNNAMED),
            debug_words=unexpected_debug_words(CFG, CLASS_MARK),
            cause=MESSAGE_MARK,
            labels=labels_of(file, database),
        )

        verify(row, monkeypatch, capfd, mode)


@pytest.mark.integration
class TestAnInterruptWhileTheSummaryIsBuilt:
    """An interrupt at any step of building the summary still gives the fixed summary.

    Each case makes one step raise a ``KeyboardInterrupt`` once, as an interrupt arriving at
    that moment would, and then checks that the server prints the fixed words of the route
    and exits with status 1, in both modes, without the failure's own text on standard
    error by default.
    """

    @staticmethod
    def _interrupt_once(patch: pytest.MonkeyPatch, name: str) -> list[str]:
        """Make ``config.<name>`` raise an interrupt on its first call and then work as it did.

        Args:
            patch: The monkeypatch that puts it back.
            name: Name of the function in :mod:`engrava_mcp.config`.

        Returns:
            What happened, one entry for the interrupt and one for each later call, so a
            test can tell that the interrupt was delivered.

        """
        real = getattr(config, name)
        happened: list[str] = []

        def interrupting(*arguments: object, **options: object) -> object:
            if not happened:
                happened.append("interrupted")
                raise KeyboardInterrupt
            happened.append("called")
            return real(*arguments, **options)

        patch.setattr(config, name, interrupting)
        return happened

    def test_an_interrupt_at_the_debug_lookup(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        hook = ws.hook(f"raise ValueError({MESSAGE_MARK!r})\n")
        file = ws.config(ws.database(), hook=hook)
        happened = self._interrupt_once(monkeypatch, "_debug_enabled")
        fixed = fallback_words(CFG)
        row = Row(config=str(file), default=fixed, debug_summary=fixed)

        verify(row, monkeypatch, capfd, mode)

        assert happened == ["interrupted"]

    def test_an_interrupt_while_the_fallback_is_built(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        mode: str,
    ) -> None:
        # The cause cannot be rendered, so the fallback is what the summary is made of, and
        # then the fallback is interrupted.
        hook = ws.hook(
            f"""
            import sqlite3

            class Unrenderable(sqlite3.OperationalError):
                def __str__(self):
                    raise RuntimeError({MESSAGE_MARK!r})

            raise Unrenderable("x")
            """
        )
        file = ws.config(ws.database(), hook=hook)
        happened = self._interrupt_once(monkeypatch, "_describe_failure_without_its_cause")
        fixed = fallback_words(CFG)
        row = Row(config=str(file), default=fixed, debug_summary=fixed)

        verify(row, monkeypatch, capfd, mode)

        assert happened == ["interrupted"]


@dataclass(frozen=True)
class Marked:
    """A failure whose every free-text field carries a marker, raised by a hook.

    Attributes:
        body: The hook module's source; it imports what it needs and raises.
        default: The complete summary printed by default.
        visible: Markers that must be visible with the debug switch on, which shows that the
            absence by default is not an absence of the marker everywhere.
        cause: The complete original text of the failure, or ``None`` for a failure whose
            text cannot be rendered, so the debug summary is the one made of fixed words.
        debug_words: The diagnostic words of the debug summary, when they are not the words
            of :attr:`default` without its hint.
        read_only: Whether the server is read-only.

    """

    body: str
    default: str
    visible: tuple[str, ...]
    cause: str | None
    debug_words: str | None = None
    read_only: bool = False


#: One case per builder, each with a marker in every free-text field it has.  A builder that
#: branches on a discriminator is given a case with the discriminator intact and the other
#: fields marked, and another with the discriminator itself marked and unknown.
MARKED_CASES: dict[str, Marked] = {
    "config-error": Marked(
        body=f"""
            from engrava import ConfigError

            class {CLASS_MARK}(ConfigError):
                pass

            raise {CLASS_MARK}({MESSAGE_MARK!r})
            """,
        default=config_summary(CFG),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
    ),
    "sqlite-message-in-the-set": Marked(
        body=f"""
            import sqlite3

            class {CLASS_MARK}(sqlite3.OperationalError):
                pass

            raise {CLASS_MARK}({UNABLE_TO_OPEN!r})
            """,
        default=sqlite_summary(CFG, UNABLE_TO_OPEN),
        visible=(UNABLE_TO_OPEN,),
        cause=UNABLE_TO_OPEN,
        debug_words=sqlite_debug_words(CFG, UNABLE_TO_OPEN),
    ),
    "sqlite-message-not-in-the-set": Marked(
        body=f"""
            import sqlite3

            class {CLASS_MARK}(sqlite3.OperationalError):
                pass

            raise {CLASS_MARK}("no such table: {MESSAGE_MARK} in /{PATH_MARK}/x.db")
            """,
        default=sqlite_summary(CFG),
        visible=(MESSAGE_MARK,),
        cause=f"no such table: {MESSAGE_MARK} in /{PATH_MARK}/x.db",
        debug_words=sqlite_debug_words(CFG),
    ),
    "sqlite-error-whose-text-cannot-be-rendered": Marked(
        body=f"""
            import sqlite3

            class {CLASS_MARK}(sqlite3.OperationalError):
                def __str__(self):
                    raise RuntimeError({MESSAGE_MARK!r})

            raise {CLASS_MARK}({UNABLE_TO_OPEN!r})
            """,
        default=unexpected_summary(CFG, UNNAMED),
        visible=(CLASS_MARK,),
        cause=None,
    ),
    "sqlite-error-whose-text-raises-system-exit": Marked(
        body=f"""
            import sqlite3

            class {CLASS_MARK}(sqlite3.OperationalError):
                def __str__(self):
                    raise SystemExit({MESSAGE_MARK!r})

            raise {CLASS_MARK}({UNABLE_TO_OPEN!r})
            """,
        default=unexpected_summary(CFG, UNNAMED),
        visible=(CLASS_MARK,),
        cause=None,
    ),
    "step-engrava-names": Marked(
        body=f"""
            from engrava import WriteContentionError

            class {CLASS_MARK}(WriteContentionError):
                pass

            raise {CLASS_MARK}(operation="core schema bootstrap", attempts=1)
            """,
        default=contention_summary(CFG, "core schema bootstrap"),
        visible=("core schema bootstrap",),
        cause=str(WriteContentionError(operation="core schema bootstrap", attempts=1)),
    ),
    "step-engrava-does-not-name": Marked(
        body=f"""
            from engrava import WriteContentionError

            class {CLASS_MARK}(WriteContentionError):
                pass

            raise {CLASS_MARK}(operation={OPERATION_MARK!r}, attempts=1)
            """,
        default=contention_summary(CFG, "a step of opening the store"),
        visible=(OPERATION_MARK,),
        cause=str(WriteContentionError(operation=OPERATION_MARK, attempts=1)),
    ),
    "read-only-open-of-a-database-the-store-opens": Marked(
        body=f"""
            from engrava import ReadOnlyOpenError

            class {CLASS_MARK}(ReadOnlyOpenError):
                pass

            raise {CLASS_MARK}("Cannot open /{PATH_MARK}/x.db read-only: {MESSAGE_MARK}")
            """,
        default=read_only_refusal_summary(CFG),
        visible=(MESSAGE_MARK,),
        cause=f"Cannot open /{PATH_MARK}/x.db read-only: {MESSAGE_MARK}",
        read_only=True,
    ),
    "read-only-open-on-a-read-write-server": Marked(
        body=f"""
            from engrava import ReadOnlyOpenError

            raise ReadOnlyOpenError({MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "ReadOnlyOpenError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "ReadOnlyOpenError"),
    ),
    "schema-refusal-newer": Marked(
        body=f"""
            from engrava import SchemaVersionError

            class {CLASS_MARK}(SchemaVersionError):
                pass

            raise {CLASS_MARK}(72, "newer_than_head", {MESSAGE_MARK!r})
            """,
        default=newer_summary(CFG, 72),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
    ),
    "schema-refusal-behind-on-a-read-only-server": Marked(
        body=f"""
            from engrava import SchemaVersionError

            raise SchemaVersionError(5, "behind_head_read_only", {MESSAGE_MARK!r})
            """,
        default=behind_summary(CFG, 5),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        read_only=True,
    ),
    "schema-refusal-behind-on-a-read-write-server": Marked(
        body=f"""
            from engrava import SchemaVersionError

            raise SchemaVersionError(5, "behind_head_read_only", {MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "SchemaVersionError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
    ),
    "schema-refusal-with-a-marked-reason": Marked(
        body=f"""
            from engrava import SchemaVersionError

            raise SchemaVersionError(72, {REASON_MARK!r}, {MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "SchemaVersionError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
    ),
    "schema-refusal-with-a-reason-that-is-not-an-exact-str": Marked(
        body=f"""
            from engrava import SchemaVersionError

            class Reason(str):
                def __eq__(self, other):
                    return True

                def __hash__(self):
                    return 0

                def __format__(self, spec):
                    return {REASON_MARK!r}

            raise SchemaVersionError(72, Reason("newer_than_head"), {MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "SchemaVersionError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
    ),
    "schema-refusal-with-a-marked-version": Marked(
        body=f"""
            from engrava import SchemaVersionError

            raise SchemaVersionError({VERSION_MARK!r}, "newer_than_head", {MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "SchemaVersionError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
    ),
    "schema-refusal-with-a-version-that-is-not-an-exact-int": Marked(
        body=f"""
            from engrava import SchemaVersionError

            class Version(int):
                def __format__(self, spec):
                    return {VERSION_MARK!r}

            raise SchemaVersionError(Version(72), "newer_than_head", {MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "SchemaVersionError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
    ),
    "schema-refusal-with-a-version-no-database-is-stamped-with": Marked(
        body=f"""
            from engrava import SchemaVersionError

            raise SchemaVersionError(2**40, "newer_than_head", {MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "SchemaVersionError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
    ),
    "schema-refusal-with-a-version-too-long-to-be-written-as-a-text": Marked(
        body=f"""
            from engrava import SchemaVersionError

            raise SchemaVersionError(10**5000, "newer_than_head", {MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, "SchemaVersionError"),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, "SchemaVersionError"),
    ),
    "os-error-with-a-recognised-errno": Marked(
        body=f"""
            import errno

            class {CLASS_MARK}(OSError):
                pass

            raise {CLASS_MARK}(errno.EACCES, {STRERROR_MARK!r}, {FILENAME_MARK!r})
            """,
        default=os_summary(CFG, "Permission denied"),
        visible=(STRERROR_MARK, FILENAME_MARK),
        cause=str(OSError(errno.EACCES, STRERROR_MARK, FILENAME_MARK)),
        debug_words=os_debug_words(CFG),
    ),
    "os-error-with-an-errno-that-cannot-be-a-key": Marked(
        body=f"""
            raise OSError([13], {STRERROR_MARK!r}, {FILENAME_MARK!r})
            """,
        default=os_summary(CFG, "an operating system error"),
        visible=(STRERROR_MARK, FILENAME_MARK),
        cause=str(OSError([13], STRERROR_MARK, FILENAME_MARK)),
        debug_words=os_debug_words(CFG),
    ),
    "os-error-with-a-truth-value-for-an-errno": Marked(
        body=f"""
            raise OSError(True, {STRERROR_MARK!r}, {FILENAME_MARK!r})
            """,
        default=os_summary(CFG, "an operating system error"),
        visible=(STRERROR_MARK, FILENAME_MARK),
        cause=str(OSError(True, STRERROR_MARK, FILENAME_MARK)),
        debug_words=os_debug_words(CFG),
    ),
    "os-error-with-an-unmapped-errno": Marked(
        body=f"""
            raise OSError({UNMAPPED_ERRNO}, {STRERROR_MARK!r}, {FILENAME_MARK!r})
            """,
        default=os_summary(CFG, "an operating system error"),
        visible=(STRERROR_MARK, FILENAME_MARK),
        cause=str(OSError(UNMAPPED_ERRNO, STRERROR_MARK, FILENAME_MARK)),
        debug_words=os_debug_words(CFG),
    ),
    "value-error-with-the-guards-first-words": Marked(
        body=f"""
            raise ValueError("open_read_only cannot open ':memory:': {MESSAGE_MARK}")
            """,
        default=unexpected_summary(CFG, "ValueError"),
        visible=(MESSAGE_MARK,),
        cause=f"open_read_only cannot open ':memory:': {MESSAGE_MARK}",
        debug_words=unexpected_debug_words(CFG, "ValueError"),
    ),
    "store-resolution-error": Marked(
        body=f"""
            from engrava_mcp.config import StoreResolutionError

            class {CLASS_MARK}(StoreResolutionError):
                pass

            raise {CLASS_MARK}({MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, UNNAMED),
        visible=(MESSAGE_MARK,),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, CLASS_MARK),
    ),
    "unrecognised-class": Marked(
        body=f"""
            class {CLASS_MARK}(RuntimeError):
                pass

            raise {CLASS_MARK}({MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, UNNAMED),
        visible=(CLASS_MARK, MESSAGE_MARK),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, CLASS_MARK),
    ),
    "class-that-cannot-be-hashed-or-compared": Marked(
        body=f"""
            class Meta(type):
                __hash__ = None

                def __eq__(cls, other):
                    raise RuntimeError({MESSAGE_MARK!r})

            class {CLASS_MARK}(Exception, metaclass=Meta):
                pass

            raise {CLASS_MARK}({MESSAGE_MARK!r})
            """,
        default=unexpected_summary(CFG, UNNAMED),
        visible=(CLASS_MARK, MESSAGE_MARK),
        cause=MESSAGE_MARK,
        debug_words=unexpected_debug_words(CFG, CLASS_MARK),
    ),
}


@pytest.mark.integration
class TestNothingFromACauseReachesTheDefaultSummary:
    """Every builder is held to the same rule: fixed text, variable names and closed sets only."""

    @pytest.mark.parametrize("case", sorted(MARKED_CASES))
    def test_a_marker_in_every_field_stays_off_stderr_by_default(
        self,
        ws: Workspace,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        case: str,
    ) -> None:
        marked = MARKED_CASES[case]
        database = ws.database()
        file = ws.config(database, hook=ws.hook(marked.body))
        labels = labels_of(file, database)
        row = Row(
            config=str(file),
            read_only=marked.read_only,
            default=marked.default,
            debug_words=marked.debug_words,
            cause=marked.cause,
            labels=labels,
            debug_summary=None if marked.cause is not None else f"{fallback_words(CFG)}{labels}",
        )

        default = launch(monkeypatch, capfd, row, debug=False)
        debug = launch(monkeypatch, capfd, row, debug=True)

        check_default(default, row)
        check_debug(debug, row)
        # Where each marker is allowed to be, it is: so its absence above is evidence.
        for mark in marked.visible:
            assert mark in debug.stderr
        if CLASS_MARK in marked.body:
            assert CLASS_MARK in debug.stderr


class TestTheClosedSets:
    """Each set a default summary draws from is pinned to what produces it.

    A set that is written out by hand and consumed without its source can rot without a
    test noticing, so each is compared with the thing it mirrors: engrava's documented step
    names, the head schema a fresh store is left at, the guard's message, and the cases the
    tests above run.  Only engrava's public surface is read: its exceptions, its openers and
    the documentation of ``WriteContentionError``.
    """

    def test_the_fixed_steps_are_the_ones_engravas_documentation_names(self) -> None:
        documented = WriteContentionError.__doc__
        assert documented is not None
        for step in config._ENGRAVA_OPEN_STEPS:
            assert f'"{step}"' in documented, step
        assert '"core migration to schema version 13"' in documented

    @pytest.mark.integration
    def test_every_numbered_core_migration_step_is_named_and_no_neighbour_is(
        self, head_database: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The expectation is written here, not read from the table it checks.  The first
        # step after the bootstrap is 3.  The head schema is the ``user_version`` a fresh
        # ``open_store`` leaves, which the template database is.  Every target from the first
        # to the head is named by default; the targets beside that range and a zero-padded
        # spelling of each target are not.
        head = stamped_version(head_database)
        # A template that is not at a schema with a migration to name (an empty file reads as
        # 0) leaves the range below empty, and then no target is checked at all.
        assert head >= FIRST_CORE_MIGRATION

        def step(target: object) -> str:
            return f"core migration to schema version {target}"

        def described(operation: str) -> str | None:
            cause = WriteContentionError(operation=operation, attempts=1)
            return Marker(cause, CONFIG_ROUTE).describe(monkeypatch, "default")

        for target in range(FIRST_CORE_MIGRATION, head + 1):
            assert described(step(target)) == contention_summary(CFG, step(target)), target
        unnamed = contention_summary(CFG, "a step of opening the store")
        neighbours = [
            step(FIRST_CORE_MIGRATION - 1),
            step(head + 1),
            *(step(f"{target:08d}") for target in range(FIRST_CORE_MIGRATION, head + 1)),
        ]
        for operation in neighbours:
            assert described(operation) == unnamed, operation

    def test_the_sqlite_messages_are_the_ones_with_a_real_file_behind_them(self) -> None:
        assert {
            UNABLE_TO_OPEN,
            READONLY_DATABASE,
            DATABASE_LOCKED,
        } == config._SQLITE_MESSAGES_WITHOUT_A_PATH
        assert config._SQLITE_OPEN_FAILURE == UNABLE_TO_OPEN

    def test_the_os_reasons_are_the_ones_with_a_case_of_their_own(self) -> None:
        assert dict(config._OS_ERROR_REASONS) == OS_REASONS
        assert UNMAPPED_ERRNO not in OS_REASONS
        assert config._OS_ERROR_FALLBACK_REASON == "an operating system error"

    def test_the_named_types_are_the_ones_with_a_case_of_their_own(self) -> None:
        assert dict(config._NAMED_ERROR_TYPES) == {
            ValueError: "ValueError",
            UnicodeDecodeError: "UnicodeDecodeError",
            sqlite3.DatabaseError: "DatabaseError",
            SchemaVersionError: "SchemaVersionError",
            ReadOnlyOpenError: "ReadOnlyOpenError",
            config.StoreResolutionError: "StoreResolutionError",
        }
        assert config._UNNAMED_ERROR_TYPE == UNNAMED

    def test_the_memory_guard_is_the_message_engrava_raises(self) -> None:
        text = refusal_of(lambda: open_read_only(":memory:"))

        assert text == config._ENGRAVA_IN_MEMORY_REFUSAL == IN_MEMORY_REFUSAL

    def test_the_schema_reasons_are_the_ones_engrava_raises(self) -> None:
        assert SchemaVersionError.newer_than_head(72, 22).reason == config._NEWER_THAN_HEAD
        assert (
            SchemaVersionError.behind_head_read_only(5, 22).reason == config._BEHIND_HEAD_READ_ONLY
        )


def nested(error: BaseException, depth: int) -> BaseException:
    """Wrap ``error`` in ``depth`` groups of one member each, as task groups do.

    Args:
        error: The failure.
        depth: How many groups to wrap it in.

    Returns:
        The outermost group.

    """
    for _ in range(depth):
        error = BaseExceptionGroup(GROUP_MARK, [error])
    return error


@dataclass(frozen=True)
class Marker:
    """What ``lifespan`` hands the dispatch, for a branch a real start cannot reach.

    Attributes:
        cause: The failure the marker is chained from.
        route: The variable and value, or ``None`` for neither variable set.
        database_path: The database path read from the configuration, if any.
        read_only: Whether the server was read-only.

    """

    cause: BaseException
    route: config._ActiveRoute | None
    database_path: str | None = None
    read_only: bool = False

    def describe(self, monkeypatch: pytest.MonkeyPatch, mode: str) -> str | None:
        """Describe the failure in one mode.

        Args:
            monkeypatch: Fixture used to set the debug variable.
            mode: ``"default"`` or ``"debug"``.

        Returns:
            What the dispatch returns.

        """
        if mode == "debug":
            monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        else:
            monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        marker = config._StartupResolutionError(
            self.route, self.database_path, read_only=self.read_only
        )
        marker.__cause__ = self.cause
        return config._describe_resolution_failure(marker)


CONFIG_ROUTE = config._ActiveRoute(CFG, "engrava.yaml")
DB_ROUTE = config._ActiveRoute(DB, "memory.db")


class TestWhatTheMarkerDoesNotCarry:
    """Branches of the dispatch that a real start cannot reach, driven through the dispatch."""

    def test_a_schema_refusal_on_the_configuration_route_needs_no_database_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        marker = Marker(SchemaVersionError.newer_than_head(72, 22), CONFIG_ROUTE)

        assert marker.describe(monkeypatch, "default") == newer_summary(CFG, 72)

    def test_the_summaries_of_the_bare_route_say_the_selected_database_is_the_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Only engrava's own open runs on this route, so every refusal is about its file.
        cases = [
            (SchemaVersionError.newer_than_head(72, 22), False, newer_summary(DB, 72)),
            (SchemaVersionError.behind_head_read_only(5, 22), True, behind_summary(DB, 5)),
            (ReadOnlyOpenError("x"), True, read_only_refusal_summary(DB)),
            (
                WriteContentionError(operation="schema setup", attempts=1),
                False,
                contention_summary(DB, "schema setup"),
            ),
        ]

        for cause, read_only, expected in cases:
            marker = Marker(cause, DB_ROUTE, read_only=read_only)
            assert marker.describe(monkeypatch, "default") == expected

    @pytest.mark.parametrize("route", [CONFIG_ROUTE, DB_ROUTE])
    def test_a_refusal_only_a_read_only_open_gives_is_not_given_the_advice_by_a_read_write_server(
        self, monkeypatch: pytest.MonkeyPatch, route: config._ActiveRoute
    ) -> None:
        for cause, label in (
            (SchemaVersionError.behind_head_read_only(5, 22), "SchemaVersionError"),
            (ReadOnlyOpenError("x"), "ReadOnlyOpenError"),
        ):
            marker = Marker(cause, route, read_only=False)
            assert marker.describe(monkeypatch, "default") == unexpected_summary(
                route.variable, label
            )

    def test_a_marker_for_no_route_is_not_given_the_no_configuration_advice_for_other_causes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert Marker(RuntimeError("x"), None).describe(monkeypatch, "default") is None

    def test_a_marker_for_no_route_with_a_marked_store_resolution_error_says_it_only_under_debug(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        # The words are the fixed text in both modes.  Under debug the original text of a
        # failure that is not that text follows, once; the name of its class never does.
        class MarkedError(config.StoreResolutionError):
            pass

        MarkedError.__name__ = CLASS_MARK

        summary = Marker(MarkedError(MESSAGE_MARK), None).describe(monkeypatch, mode)

        expected = TestNoRoute.EXPECTED
        assert summary == (f"{expected} {MESSAGE_MARK}" if mode == "debug" else expected)
        assert CLASS_MARK not in str(summary)

    def test_a_marker_for_no_route_does_not_say_its_genuine_text_twice(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        genuine = config.StoreResolutionError(config._NO_STORE_CONFIGURED_MESSAGE)

        assert Marker(genuine, None).describe(monkeypatch, mode) == TestNoRoute.EXPECTED

    @pytest.mark.parametrize("raised", [RuntimeError, SystemExit])
    def test_a_cause_that_cannot_be_rendered_leaves_the_fixed_text_for_no_route(
        self, monkeypatch: pytest.MonkeyPatch, mode: str, raised: type[BaseException]
    ) -> None:
        class Unrenderable(config.StoreResolutionError):
            def __str__(self) -> str:
                raise raised(MESSAGE_MARK)

        summary = Marker(Unrenderable("x"), None).describe(monkeypatch, mode)

        assert summary == TestNoRoute.EXPECTED

    def test_the_debug_text_of_a_sqlite_and_an_os_failure_on_the_bare_route_is_what_it_was(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Written out in full: the original text follows the fixed prefix once, then the
        # path, with no reason said before or beside it.
        locked = Marker(sqlite3.OperationalError(DATABASE_LOCKED), DB_ROUTE)
        denied = Marker(PermissionError(errno.EACCES, "Permission denied", "/x"), DB_ROUTE)

        assert locked.describe(monkeypatch, "debug") == (
            "engrava-mcp: A SQLite operation failed while opening the store selected by "
            "ENGRAVA_DB_PATH. database is locked Path: memory.db."
        )
        assert denied.describe(monkeypatch, "debug") == (
            "engrava-mcp: cannot open the store named by ENGRAVA_DB_PATH: "
            "[Errno 13] Permission denied: '/x' Path: memory.db."
        )

    def test_the_guard_is_the_refusal_only_for_a_read_only_server_and_a_memory_database(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class SubclassError(ValueError):
            pass

        class Text(str):
            __slots__ = ()

        guard = IN_MEMORY_REFUSAL
        refusal = in_memory_summary(CFG, hint=True)
        genuine = Marker(ValueError(guard), CONFIG_ROUTE, ":memory:", read_only=True)

        assert genuine.describe(monkeypatch, "default") == refusal

        # Each of the three conditions, and each way the message can differ, on its own.
        others = [
            Marker(ValueError(guard), CONFIG_ROUTE, ":memory:", read_only=False),
            Marker(ValueError(guard), CONFIG_ROUTE, "memory.db", read_only=True),
            Marker(ValueError(guard), CONFIG_ROUTE, None, read_only=True),
            Marker(SubclassError(guard), CONFIG_ROUTE, ":memory:", read_only=True),
            Marker(ValueError(guard, "more"), CONFIG_ROUTE, ":memory:", read_only=True),
            Marker(ValueError(), CONFIG_ROUTE, ":memory:", read_only=True),
            Marker(ValueError(Text(guard)), CONFIG_ROUTE, ":memory:", read_only=True),
            Marker(ValueError(f"{guard} "), CONFIG_ROUTE, ":memory:", read_only=True),
        ]
        for other in others:
            assert other.describe(monkeypatch, "default") != refusal

    def test_no_summary_renders_an_exception_that_is_not_the_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rendered: list[str] = []

        class CountingError(ValueError):
            def __str__(self) -> str:
                rendered.append("str")
                return "x"

        Marker(CountingError(), CONFIG_ROUTE, ":memory:", read_only=True).describe(
            monkeypatch, "default"
        )

        assert rendered == []

    def test_the_marker_carries_the_fixed_words_the_summary_falls_back_to(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The words are spelled out here and not taken from the code under test.  The very
        # first step of building a summary is made to fail, so what is returned is what the
        # marker carries, read off it with nothing called.
        def interrupted(_marker: object) -> object:
            raise KeyboardInterrupt

        monkeypatch.setattr(config, "_describe_marked_failure", interrupted)
        expected = [
            (CONFIG_ROUTE, fallback_words(CFG)),
            (DB_ROUTE, fallback_words(DB)),
            (None, TestNoRoute.EXPECTED),
        ]

        for route, words in expected:
            marker = config._StartupResolutionError(route, None, read_only=False)
            marker.__cause__ = ValueError(MESSAGE_MARK)

            assert marker.fixed_words == words
            assert config._describe_resolution_failure(marker) == words

    @pytest.mark.parametrize("route", [CONFIG_ROUTE, DB_ROUTE])
    def test_a_builder_that_fails_gives_the_fixed_summary_of_the_route(
        self, monkeypatch: pytest.MonkeyPatch, route: config._ActiveRoute, mode: str
    ) -> None:
        class Unrenderable(sqlite3.OperationalError):
            def __str__(self) -> str:
                raise RuntimeError(MESSAGE_MARK)

        class UnprintableError(OSError):
            def __str__(self) -> str:
                raise RuntimeError(MESSAGE_MARK)

        class UnreadableError(OSError):
            @property
            def errno(self) -> int:  # type: ignore[override]  # a failing attribute is the point
                raise RuntimeError(MESSAGE_MARK)

        labels = config._path_labels(route, None)
        expected = (
            f"{fallback_words(route.variable)}{labels}"
            if mode == "debug"
            else unexpected_summary(route.variable, UNNAMED)
        )
        # An operating system failure is read for its error number by default, and for its
        # text under debug, and never for the other.
        causes = [Unrenderable("x")]
        causes.append(UnreadableError("y") if mode == "default" else UnprintableError("z"))

        for cause in causes:
            assert Marker(cause, route).describe(monkeypatch, mode) == expected

    @pytest.mark.parametrize("raised", [RuntimeError, SystemExit])
    def test_a_path_that_cannot_be_written_as_a_label_leaves_the_fixed_words_alone(
        self, monkeypatch: pytest.MonkeyPatch, mode: str, raised: type[BaseException]
    ) -> None:
        # The labels are built once.  When that fails the fixed words stand alone, and the
        # fallback does not try again what has just failed.
        attempts: list[str] = []

        class Unprintable(str):
            __slots__ = ()

            def __format__(self, spec: str) -> str:
                attempts.append("format")
                raise raised(MESSAGE_MARK)

        route = config._ActiveRoute(CFG, Unprintable("engrava.yaml"))

        summary = Marker(sqlite3.OperationalError("x"), route).describe(monkeypatch, mode)

        if mode == "debug":
            assert summary == fallback_words(CFG)
            assert attempts == ["format"]
        else:
            assert summary == sqlite_summary(CFG)
            assert attempts == []

        # Several failures are not collapsed into one summary in either mode, and no label
        # is built for them: a failure that is let propagate does not depend on the labels.
        attempts.clear()
        several = ExceptionGroup(GROUP_MARK, [ValueError("a"), ValueError("b")])

        assert Marker(several, route).describe(monkeypatch, mode) is None
        assert attempts == []

    @pytest.mark.parametrize("labels_fail", [False, True], ids=["labels built", "labels fail too"])
    def test_a_cause_that_cannot_be_inspected_keeps_the_labels_of_the_marker(
        self, monkeypatch: pytest.MonkeyPatch, mode: str, labels_fail: bool
    ) -> None:
        # Unwrapping the cause is what fails.  Nothing is known of the cause then, but the
        # route and the database path are the marker's own, so the labels are still built
        # (and when they cannot be, the fixed words stand alone).
        class Unprintable(str):
            __slots__ = ()

            def __format__(self, spec: str) -> str:
                raise RuntimeError(MESSAGE_MARK)

        real_unwrap = config._single_leaf_exception
        unwrapped: list[BaseException] = []

        def unwrapping(exc: BaseException) -> BaseException | None:
            unwrapped.append(exc)
            if len(unwrapped) == 2:  # the first call finds the marker, the second the cause
                raise KeyboardInterrupt
            return real_unwrap(exc)

        monkeypatch.setattr(config, "_single_leaf_exception", unwrapping)
        route = config._ActiveRoute(
            CFG, Unprintable("engrava.yaml") if labels_fail else "engrava.yaml"
        )
        cause = ExceptionGroup(GROUP_MARK, [ValueError(MESSAGE_MARK)])

        summary = Marker(cause, route, "sample.db").describe(monkeypatch, mode)

        assert unwrapped[1] is cause
        if mode == "default":
            assert summary == unexpected_summary(CFG, UNNAMED)
        elif labels_fail:
            assert summary == fallback_words(CFG)
        else:
            assert summary == f"{fallback_words(CFG)}{labels_of('engrava.yaml', 'sample.db')}"

    def test_a_debug_lookup_that_fails_leaves_the_fixed_words_and_still_lets_several_propagate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def failing() -> bool:
            raise RuntimeError(MESSAGE_MARK)

        monkeypatch.setattr(config, "_debug_enabled", failing)
        several = ExceptionGroup(GROUP_MARK, [ValueError("a"), ValueError("b")])

        assert Marker(several, CONFIG_ROUTE).describe(monkeypatch, "default") is None
        assert Marker(ValueError("x"), CONFIG_ROUTE).describe(monkeypatch, "default") == (
            fallback_words(CFG)
        )

    def test_a_deep_nesting_of_single_failures_is_unwrapped_and_several_are_not(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        single = nested(ValueError(MESSAGE_MARK), NESTING)
        several = nested(ExceptionGroup(GROUP_MARK, [ValueError("a"), ValueError("b")]), NESTING)

        assert Marker(single, CONFIG_ROUTE).describe(monkeypatch, "default") == unexpected_summary(
            CFG, "ValueError"
        )
        assert Marker(several, CONFIG_ROUTE).describe(monkeypatch, "default") is None
        assert Marker(RuntimeError("x"), None).describe(monkeypatch, "default") is None
        marker = config._StartupResolutionError(CONFIG_ROUTE, None, read_only=False)
        marker.__cause__ = ValueError(MESSAGE_MARK)
        assert config._describe_resolution_failure(nested(marker, NESTING)) == unexpected_summary(
            CFG, "ValueError"
        )


@pytest.mark.integration
class TestBuildingASummaryDoesNoInputOrOutput:
    """A summary is built from the failure and the marker alone: no file is opened or changed."""

    def test_a_refusal_of_a_database_on_disk_leaves_its_directory_as_it_was(
        self, ws: Workspace, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        database = ws.database(version=72)
        before = sorted(path.name for path in ws.root.iterdir())
        connections: list[object] = []
        real_connect = sqlite3.connect

        def recording_connect(*arguments: str, **options: bool) -> sqlite3.Connection:
            connections.append(arguments)
            return real_connect(*arguments, **options)

        monkeypatch.setattr(sqlite3, "connect", recording_connect)

        summary = Marker(
            SchemaVersionError.newer_than_head(72, 22), CONFIG_ROUTE, str(database)
        ).describe(monkeypatch, mode)

        assert connections == []
        assert sorted(path.name for path in ws.root.iterdir()) == before
        assert summary is not None
        assert newer_summary(CFG, 72) in summary


@pytest.mark.integration
class TestARealProcess:
    """The same promise, read from ``python -m engrava_mcp`` as a launcher sees it."""

    @staticmethod
    def _environment(row: Row, *, debug: bool, importable: Path | None = None) -> dict[str, str]:
        """Return the environment a real start of the server gets.

        Args:
            row: How to start.
            debug: Whether ``ENGRAVA_MCP_DEBUG`` is on.
            importable: A directory to make importable, for a hook module in it.

        Returns:
            This process's environment, with the variables of the row and no others of the
            server's own.

        """
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {CFG, DB, READ_ONLY_ENV_VAR, DEBUG_ENV_VAR}
        }
        if row.db is not None:
            env[DB] = row.db
        if row.config is not None:
            env[CFG] = row.config
        if row.read_only:
            env[READ_ONLY_ENV_VAR] = "1"
        if debug:
            env[DEBUG_ENV_VAR] = "1"
        if importable is not None:
            env["PYTHONPATH"] = os.pathsep.join(
                part for part in (str(importable), env.get("PYTHONPATH")) if part
            )
        return env

    @staticmethod
    def _run(row: Row, *, debug: bool) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "engrava_mcp"],
            env=TestARealProcess._environment(row, debug=debug),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=PROCESS_TIMEOUT_SECONDS,
            check=False,
        )

    def test_a_schema_refusal_names_the_path_only_under_debug(self, ws: Workspace) -> None:
        database = ws.database(version=72)
        cause = refusal_of(lambda: open_store(ws.database("probe.db", version=72)))
        row = Row(
            db=str(database),
            default=newer_summary(DB, 72),
            cause=cause,
            labels=f" Path: {database}.",
        )

        default = self._run(row, debug=False)
        debug = self._run(row, debug=True)

        assert default.returncode == 1
        assert default.stdout == ""
        check_real_stderr(default.stderr, row.default, "default")
        assert str(database) not in default.stderr
        assert "Traceback" not in default.stderr
        assert debug.returncode == 1
        assert debug.stdout == ""
        check_real_stderr(debug.stderr, f"{debug_words_of(row)} {cause}{row.labels}", "debug")

    def test_a_hook_failure_on_a_memory_configuration_is_not_told_as_a_read_only_refusal(
        self, ws: Workspace
    ) -> None:
        file = ws.config(":memory:", hook=".Hook")
        cause = error_text(lambda: importlib.import_module(""))
        row = Row(
            config=str(file),
            default=unexpected_summary(CFG, "ValueError"),
            debug_words=unexpected_debug_words(CFG, "ValueError"),
            cause=cause,
            labels=labels_of(file, ":memory:"),
        )

        default = self._run(row, debug=False)
        debug = self._run(row, debug=True)

        assert default.returncode == 1
        check_real_stderr(default.stderr, row.default, "default")
        assert debug.returncode == 1
        check_real_stderr(debug.stderr, f"{debug_words_of(row)} {cause}{row.labels}", "debug")

    def test_neither_variable_set_names_both(self, ws: Workspace) -> None:
        default = self._run(Row(), debug=False)
        debug = self._run(Row(), debug=True)

        assert default.returncode == 1
        check_real_stderr(default.stderr, TestNoRoute.EXPECTED, "default")
        assert "Traceback" not in default.stderr
        assert debug.returncode == 1
        check_real_stderr(debug.stderr, TestNoRoute.EXPECTED, "debug")

    def test_a_sigint_while_the_summary_is_built_does_not_cut_it_short(
        self, ws: Workspace, tmp_path: Path
    ) -> None:
        # The failure the hook raises is rendered while the summary is built, and the hook
        # holds the process there until it is released.  A real SIGINT arrives at that
        # moment.  The summary is the one it would have been, the process exits 1 and the
        # text of the failure is nowhere on standard error.
        reached, release = tmp_path / "reached", tmp_path / "release"
        hook = ws.hook(
            PAUSES_WHILE_THE_SUMMARY_IS_BUILT.format(
                reached=str(reached), release=str(release), text=MESSAGE_MARK
            )
        )
        file = ws.config(ws.database(), hook=hook)
        row = Row(config=str(file))
        out, err = tmp_path / "stdout.txt", tmp_path / "stderr.txt"
        with out.open("wb") as stdout, err.open("wb") as stderr:
            process = subprocess.Popen(
                [sys.executable, "-m", "engrava_mcp"],
                env=self._environment(row, debug=False, importable=ws.root / "hooks"),
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
            )
            try:
                wait_for_file(reached, process, err)
                process.send_signal(signal.SIGINT)
                # A process the signal ends does so at once, so it is not held until released.
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=SIGNAL_SETTLE_SECONDS)
                release.touch()
                process.wait(timeout=PROCESS_TIMEOUT_SECONDS)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

        stderr_text = err.read_text(encoding="utf-8")
        assert process.returncode == 1, stderr_text
        assert out.read_text(encoding="utf-8") == ""
        check_real_stderr(stderr_text, sqlite_summary(CFG), "default")
        assert MESSAGE_MARK not in stderr_text
        assert "Traceback" not in stderr_text
