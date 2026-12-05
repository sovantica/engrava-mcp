"""Read-only mode opens the database read-only, on both launch routes.

What the operator relies on, each driven through the real server (``build_server`` and
an in-process client) rather than through a store built by hand:

* a read-only session leaves the file's bytes, ``user_version`` and journal mode as it
  found them;
* a database in rollback-journal mode, with the file read-only and its directory not
  writable, is served; the same database in WAL mode is refused at startup with a
  curated message, because SQLite cannot create the shared-memory file a WAL reader
  needs there;
* a database behind the head schema, a database from a newer engrava, a missing file
  and ``:memory:`` are refused at startup with a curated message that carries no path,
  and nothing is created or migrated;
* the read-write bare-database route applies the documented settings (see
  ``tests/test_store_seam.py``).

The refusals are read the way ``main`` reads them: the lifespan marks the failure, and
:func:`~engrava_mcp.config._describe_resolution_failure` turns it into the one line
printed to stderr.

**A permission test needs a process that permissions bind.**  These tests make a
directory read-only and assert that it is, before they rely on it; as root that
assertion fails, which is the right outcome, since the test would otherwise pass
without having tested anything.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import sqlite3
import stat
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest
from engrava import (
    CoreThoughtRecord,
    LifecycleStatus,
    Priority,
    ReadOnlyOpenError,
    SchemaVersionError,
    ThoughtType,
    open_store,
)

from engrava_mcp import build_server
from engrava_mcp.config import (
    CONFIG_ENV_VAR,
    DB_PATH_ENV_VAR,
    _describe_resolution_failure,
    _StartupResolutionError,
)
from engrava_mcp.provider import DEBUG_ENV_VAR, READ_ONLY_ENV_VAR
from engrava_mcp.redaction import PathRedactor
from engrava_mcp.server import main as server_main
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mcp import Client

ROUTES = ("db-path", "config")

#: The thought every database here holds, and what finds it.
THOUGHT_ID = "ro-open-1"
THOUGHT_TEXT = "lighthouse"

#: A read-only directory: owner may read and enter it, nobody may write.
READ_ONLY_DIRECTORY = 0o555
READ_ONLY_FILE = 0o444


class Fingerprint:
    """What a read-only session must leave exactly as it found it.

    Read from the file's own bytes, never through a SQLite connection: even a read-only
    connection can create the sidecar files of a WAL database, and the fingerprint must
    not change what it measures.

    Attributes:
        sha256: Hash of the database file's bytes.
        user_version: The ``user_version`` stamped in the file header.
        journal_mode: ``"wal"`` or ``"delete"``, from the file-format version bytes of the
            header (both are 2 for a database in WAL mode).
        entries: Names in the file's directory.

    """

    def __init__(self, path: Path) -> None:
        content = path.read_bytes()
        self.sha256 = hashlib.sha256(content).hexdigest()
        self.entries = directory_listing(path.parent)
        self.user_version = int.from_bytes(content[60:64], "big")
        self.journal_mode = "wal" if content[18:20] == b"\x02\x02" else "delete"

    def same_file_as(self, other: Fingerprint) -> bool:
        """Say whether ``other`` describes the same bytes, version and journal mode.

        Args:
            other: A fingerprint of the same file at another time.

        Returns:
            ``True`` when all three are equal.

        """
        return (self.sha256, self.user_version, self.journal_mode) == (
            other.sha256,
            other.user_version,
            other.journal_mode,
        )


async def make_database(path: Path, *, journal_mode: str = "wal") -> None:
    """Create a database holding one thought, left in ``journal_mode``.

    Args:
        path: Where to create it.
        journal_mode: ``"wal"`` (what engrava's opener leaves) or ``"delete"``.

    """
    async with open_store(path) as store:
        await store.create_thought(
            CoreThoughtRecord(
                thought_id=THOUGHT_ID,
                thought_type=ThoughtType.BELIEF,
                essence=f"A note about the {THOUGHT_TEXT}",
                content=f"The {THOUGHT_TEXT} warns ships off the rocks.",
                priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE,
                created_cycle=0,
                updated_cycle=0,
                source="test",
            )
        )
    if journal_mode != "wal":
        connection = sqlite3.connect(path)
        try:
            connection.execute(f"PRAGMA journal_mode={journal_mode}")
        finally:
            connection.close()


def directory_listing(directory: Path) -> list[str]:
    """Name what is in ``directory``.

    Args:
        directory: The directory to list.

    Returns:
        The entries' names, sorted.

    """
    return sorted(entry.name for entry in directory.iterdir())


def set_user_version(path: Path, value: int) -> None:
    """Stamp ``PRAGMA user_version`` on a database file.

    Args:
        path: The database file.
        value: The version to stamp.

    """
    connection = sqlite3.connect(path)
    try:
        connection.execute(f"PRAGMA user_version={value}")
        connection.commit()
    finally:
        connection.close()


def point_at(
    monkeypatch: pytest.MonkeyPatch, route: str, database: Path, *, read_only: bool = True
) -> None:
    """Point the server at ``database`` through ``route``.

    Args:
        monkeypatch: Fixture used to set the environment.
        route: ``"db-path"`` (``ENGRAVA_DB_PATH``) or ``"config"`` (``ENGRAVA_MCP_CONFIG``).
        database: The database file.
        read_only: Whether to switch read-only mode on.

    """
    if read_only:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    else:
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
    if route == "db-path":
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
        return
    config_file = database.parent.parent / f"{database.parent.name}-engrava.yaml"
    config_file.write_text(f"database:\n  path: {database}\n", encoding="utf-8")
    monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))


async def read_session(client: Client) -> dict[str, bool]:
    """Call the three read tools the acceptance criteria name and report which answered.

    Args:
        client: A connected client.

    Returns:
        For ``get_thought``, ``search_memory`` and ``query_memory``, whether the call
        succeeded and found the seeded thought.

    """
    got = await client.call_tool("get_thought", {"thought_id": THOUGHT_ID})
    searched = await client.call_tool("search_memory", {"query_text": THOUGHT_TEXT})
    queried = await client.call_tool("query_memory", {"query": "FIND thoughts LIMIT 5"})
    return {
        "get_thought": got.is_error is False
        and (got.structured_content or {}).get("found") is True,
        "search_memory": searched.is_error is False
        and THOUGHT_ID in str(searched.structured_content),
        "query_memory": queried.is_error is False and THOUGHT_ID in str(queried.structured_content),
    }


async def startup_failure(*, expect: type[BaseException]) -> tuple[_StartupResolutionError, str]:
    """Start the server and return the marked startup failure and the line ``main`` prints.

    Args:
        expect: The exception type ``resolve_store`` must have raised.

    Returns:
        The marked failure and its one-line summary.

    """
    server = build_server()
    lifespan = server.settings.lifespan
    assert lifespan is not None
    with pytest.raises(_StartupResolutionError) as caught:
        async with lifespan(server):
            pass
    assert isinstance(caught.value.__cause__, expect)
    summary = _describe_resolution_failure(caught.value)
    assert summary is not None
    return caught.value, summary


@contextmanager
def read_only_directory(directory: Path) -> Iterator[None]:
    """Make ``directory`` unwritable for the block, and restore it after.

    Args:
        directory: The directory to lock.

    Yields:
        Nothing; the directory is writable again when the block ends, so the
        temporary tree can be removed.

    """
    original = stat.S_IMODE(directory.stat().st_mode)
    directory.chmod(READ_ONLY_DIRECTORY)
    try:
        assert not os.access(directory, os.W_OK), (
            "this process can write a 0555 directory (running as root?), so the test "
            "would pass without testing anything"
        )
        yield
    finally:
        directory.chmod(original)


@pytest.fixture
def database_directory(tmp_path: Path) -> Path:
    """Return a fresh directory to hold one database, beside which the tests put a config.

    Args:
        tmp_path: Temporary directory.

    Returns:
        The (empty) directory.

    """
    directory = tmp_path / "db"
    directory.mkdir()
    return directory


@pytest.mark.parametrize("journal_mode", ["wal", "delete"])
@pytest.mark.parametrize("route", ROUTES)
async def test_a_read_only_session_leaves_the_file_as_it_found_it(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, route: str, journal_mode: str
) -> None:
    database = database_directory / "memory.db"
    await make_database(database, journal_mode=journal_mode)
    before = Fingerprint(database)
    assert before.journal_mode == journal_mode, "the starting state is the one under test"
    point_at(monkeypatch, route, database)

    async with connect_client(build_server()) as client:
        answered = await read_session(client)

    after = Fingerprint(database)
    assert after.same_file_as(before), (before.__dict__, after.__dict__)
    assert answered == {"get_thought": True, "search_memory": True, "query_memory": True}


@pytest.mark.parametrize("route", ROUTES)
async def test_a_rollback_journal_database_in_a_read_only_directory_is_served(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, route: str
) -> None:
    database = database_directory / "memory.db"
    await make_database(database, journal_mode="delete")
    database.chmod(READ_ONLY_FILE)
    before = Fingerprint(database)
    point_at(monkeypatch, route, database)

    with read_only_directory(database_directory):
        async with connect_client(build_server()) as client:
            answered = await read_session(client)
        after = Fingerprint(database)

    assert after.same_file_as(before)
    assert after.entries == before.entries, "nothing may be created beside the database"
    assert answered == {"get_thought": True, "search_memory": True, "query_memory": True}


@pytest.mark.parametrize("route", ROUTES)
async def test_a_wal_database_in_a_read_only_directory_is_refused_with_the_curated_message(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, route: str
) -> None:
    database = database_directory / "memory.db"
    await make_database(database, journal_mode="wal")
    database.chmod(READ_ONLY_FILE)
    before = Fingerprint(database)
    point_at(monkeypatch, route, database)

    with read_only_directory(database_directory):
        _failure, summary = await startup_failure(expect=ReadOnlyOpenError)
        after = Fingerprint(database)

    assert after.same_file_as(before)
    assert after.entries == before.entries
    assert "read-only" in summary
    assert "WAL mode" in summary
    assert "does not exist" in summary, "both causes that can apply are named"
    assert str(database_directory) not in summary, "no path unless the debug switch is set"
    assert DEBUG_ENV_VAR in summary


@pytest.mark.parametrize("route", ROUTES)
async def test_the_debug_switch_adds_the_path_and_engravas_own_text(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, route: str
) -> None:
    database = database_directory / "missing.db"
    point_at(monkeypatch, route, database)
    monkeypatch.setenv(DEBUG_ENV_VAR, "1")

    _failure, summary = await startup_failure(expect=ReadOnlyOpenError)

    assert str(database) in summary
    assert "the file does not exist" in summary


@pytest.mark.parametrize("route", ROUTES)
async def test_a_missing_file_is_refused_and_not_created(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, route: str
) -> None:
    database = database_directory / "missing.db"
    point_at(monkeypatch, route, database)

    _failure, summary = await startup_failure(expect=ReadOnlyOpenError)

    assert directory_listing(database_directory) == [], "a read-only open creates nothing"
    assert "does not exist" in summary
    assert "create it, or open it once read-write" in summary
    assert str(database_directory) not in summary


@pytest.mark.parametrize("route", ROUTES)
async def test_a_database_behind_the_head_schema_is_refused_and_not_migrated(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, route: str
) -> None:
    database = database_directory / "memory.db"
    await make_database(database)
    head = Fingerprint(database).user_version
    set_user_version(database, head - 1)
    before = Fingerprint(database)
    assert before.user_version == head - 1
    point_at(monkeypatch, route, database)

    failure, summary = await startup_failure(expect=SchemaVersionError)

    after = Fingerprint(database)
    assert after.same_file_as(before), "the refusal must not migrate"
    assert after.user_version == head - 1
    cause = failure.__cause__
    assert isinstance(cause, SchemaVersionError)
    assert cause.reason == "behind_head_read_only"
    assert "behind" in summary
    assert "never migrates" in summary
    assert READ_ONLY_ENV_VAR in summary, "it says how to open the database read-write once"
    assert str(database_directory) not in summary


@pytest.mark.parametrize("route", ROUTES)
async def test_a_database_from_a_newer_engrava_is_refused(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, route: str
) -> None:
    database = database_directory / "memory.db"
    await make_database(database)
    head = Fingerprint(database).user_version
    set_user_version(database, head + 1)
    before = Fingerprint(database)
    point_at(monkeypatch, route, database)

    failure, summary = await startup_failure(expect=SchemaVersionError)

    assert Fingerprint(database).same_file_as(before)
    cause = failure.__cause__
    assert isinstance(cause, SchemaVersionError)
    assert cause.reason == "newer_than_head"
    assert "newer engrava" in summary
    assert str(database_directory) not in summary


async def test_a_database_in_memory_is_refused_on_the_read_only_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setenv(DB_PATH_ENV_VAR, ":memory:")

    _failure, summary = await startup_failure(expect=ValueError)

    assert ":memory:" in summary
    assert "cannot be read-only" in summary
    assert READ_ONLY_ENV_VAR in summary


async def test_a_read_write_server_still_opens_a_database_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The counter-state to the refusal above: the same path is fine when the server
    # is not read-only, so the refusal is about read-only mode and not about the path.
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setenv(DB_PATH_ENV_VAR, ":memory:")

    async with connect_client(build_server()) as client:
        listed = await client.list_tools()

    assert "store_thought" in {tool.name for tool in listed.tools}


async def test_a_read_write_session_does_change_the_journal_mode_and_schema(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path
) -> None:
    # The control for the unchanged-file test: the same session, read-write, moves the
    # journal mode of a rollback-journal database to WAL, so that test can fail.
    database = database_directory / "memory.db"
    await make_database(database, journal_mode="delete")
    before = Fingerprint(database)
    point_at(monkeypatch, "db-path", database, read_only=False)

    async with connect_client(build_server()) as client:
        await client.list_tools()

    after = Fingerprint(database)
    assert before.journal_mode == "delete"
    assert after.journal_mode == "wal"
    assert not after.same_file_as(before)


#: What engrava logs when a read-only open falls back from a sqlite-vec index to NumPy.
FALLBACK_LINE = "uses the NumPy vector backend"


async def _serve_with_fallback(
    monkeypatch: pytest.MonkeyPatch, directory: Path, caplog: pytest.LogCaptureFixture
) -> tuple[str, bool, list[str]]:
    """Serve a read-only config launch whose sqlite-vec index is absent, capturing its log.

    The records are captured twice: by pytest's handler and by a stream handler of the
    kind an embedding application adds, standing in for the one that writes stderr.

    Args:
        monkeypatch: Fixture used to set the environment.
        directory: Directory for the database and the configuration.
        caplog: The log capture fixture.

    Returns:
        The text the stream handler wrote, whether ``search_memory`` answered, and the
        messages of the records pytest captured.

    """
    database = directory / "memory.db"
    await make_database(database)
    config_file = directory.parent / "vec.yaml"
    config_file.write_text(
        f"database:\n  path: {database}\nextensions:\n  vector:\n    backend: sqlite-vec\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        with caplog.at_level(logging.INFO):
            async with connect_client(build_server(redact_log_paths=True)) as client:
                searched = await client.call_tool("search_memory", {"query_text": THOUGHT_TEXT})
    finally:
        root.removeHandler(handler)
    answered = searched.is_error is False and THOUGHT_ID in str(searched.structured_content)
    return stream.getvalue(), answered, [record.getMessage() for record in caplog.records]


async def test_the_sqlite_vec_fallback_line_names_no_path_unless_debug_is_on(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, caplog: pytest.LogCaptureFixture
) -> None:
    written, answered, messages = await _serve_with_fallback(
        monkeypatch, database_directory, caplog
    )

    everything = written + "\n".join(messages)
    assert FALLBACK_LINE in written, "the fallback line must actually have been logged"
    assert FALLBACK_LINE in "\n".join(messages)
    assert str(database_directory) not in everything
    assert "vec.yaml" not in everything
    assert answered, "the search must still answer, from NumPy"


async def test_with_debug_on_the_fallback_line_is_logged_and_still_names_no_path(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    written, answered, messages = await _serve_with_fallback(
        monkeypatch, database_directory, caplog
    )

    everything = written + "\n".join(messages)
    assert FALLBACK_LINE in written
    assert FALLBACK_LINE in "\n".join(messages)
    assert str(database_directory) not in everything, "engrava no longer writes the path"
    assert answered


@pytest.mark.parametrize("debug", [False, True])
async def test_a_handler_on_an_sdk_logger_gets_no_path_from_a_failing_tool_call(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, debug: bool
) -> None:
    database = database_directory / "memory.db"
    await make_database(database)
    point_at(monkeypatch, "db-path", database, read_only=False)
    if debug:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    sdk_logger = logging.getLogger("mcp.server.mcpserver.server")
    sdk_logger.addHandler(handler)
    try:
        server = build_server(redact_log_paths=True)
        async with connect_client(server) as client:

            async def _failing(*_args: object, **_kwargs: object) -> None:
                raise PermissionError(13, "Permission denied", str(database))

            monkeypatch.setattr("engrava.SqliteEngravaCore.get_thought", _failing)
            result = await client.call_tool("get_thought", {"thought_id": THOUGHT_ID})
    finally:
        sdk_logger.removeHandler(handler)

    written = stream.getvalue()
    assert result.is_error is True
    assert "PermissionError" in written, "the SDK logger must have written the failure"
    assert (str(database) in written) is debug


@pytest.mark.parametrize("debug", [False, True])
async def test_a_record_that_finds_no_handler_gets_no_path_on_stderr(
    monkeypatch: pytest.MonkeyPatch,
    database_directory: Path,
    capsys: pytest.CaptureFixture[str],
    debug: bool,
) -> None:
    database = database_directory / "memory.db"
    await make_database(database)
    point_at(monkeypatch, "db-path", database, read_only=False)
    if debug:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    # No handler anywhere on the record's path: the logger does not propagate to the
    # root, which pytest gives handlers, and has none of its own, so logging writes the
    # record through its fallback handler on stderr.
    sdk_logger = logging.getLogger("mcp.server.mcpserver.server")
    monkeypatch.setattr(sdk_logger, "propagate", False)
    monkeypatch.setattr(sdk_logger, "handlers", [])
    server = build_server(redact_log_paths=True)
    async with connect_client(server) as client:

        async def _failing(*_args: object, **_kwargs: object) -> None:
            raise PermissionError(13, "Permission denied", str(database))

        monkeypatch.setattr("engrava.SqliteEngravaCore.get_thought", _failing)
        result = await client.call_tool("get_thought", {"thought_id": THOUGHT_ID})

    written = capsys.readouterr().err
    assert result.is_error is True
    assert "PermissionError" in written, "the fallback handler must have written the failure"
    assert (str(database) in written) is debug


def _deny(path: str) -> None:
    raise PermissionError(13, "Permission denied", path)


async def test_an_embedding_application_gets_no_factory_and_unchanged_records(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path
) -> None:
    database = database_directory / "memory.db"
    await make_database(database)
    point_at(monkeypatch, "db-path", database, read_only=False)
    before = logging.getLogRecordFactory()
    seen: list[logging.LogRecord] = []

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record)

    keep = _Keep()
    logger = logging.getLogger("embedder.test")
    logger.addHandler(keep)
    logger.setLevel(logging.INFO)
    try:
        async with connect_client(build_server()) as client:
            await client.list_tools()
            assert logging.getLogRecordFactory() is before
            try:
                _deny(str(database))
            except PermissionError:
                logger.warning("opened %s", str(database), exc_info=True)
    finally:
        logger.removeHandler(keep)
    (record,) = seen
    assert record.msg == "opened %s"
    assert record.args == (str(database),)
    assert record.exc_info is not None


async def test_the_command_line_launch_installs_the_factory_for_the_lifespan(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path
) -> None:
    database = database_directory / "memory.db"
    await make_database(database)
    point_at(monkeypatch, "db-path", database, read_only=False)
    before = logging.getLogRecordFactory()
    server = build_server(handle_sigint=True, redact_log_paths=True)
    async with connect_client(server) as client:
        await client.list_tools()
        assert logging.getLogRecordFactory() is not before
    assert logging.getLogRecordFactory() is before


def test_main_hands_its_redactor_to_build_server_and_asks_for_no_second_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[dict[str, object]] = []

    class _Stop(Exception):  # noqa: N818 - a test sentinel
        pass

    def _fake_build(**kwargs: object) -> object:
        asked.append(kwargs)
        raise _Stop

    monkeypatch.setattr("engrava_mcp.server.build_server", _fake_build)
    with pytest.raises(_Stop):
        server_main()
    (kwargs,) = asked
    assert kwargs["handle_sigint"] is True
    assert "redact_log_paths" not in kwargs
    assert isinstance(kwargs["log_redactor"], PathRedactor)


@pytest.mark.parametrize("debug", [False, True])
async def test_a_logger_named_after_the_database_path_is_redacted_in_every_field(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, debug: bool
) -> None:
    database = database_directory / "memory.db"
    await make_database(database)
    point_at(monkeypatch, "db-path", database, read_only=False)
    if debug:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s|%(pathname)s|%(message)s"))
    logger = logging.getLogger(str(database))
    logger.addHandler(handler)
    logger.propagate = False
    try:
        async with connect_client(build_server(redact_log_paths=True)) as client:
            await client.list_tools()
            logger.warning("hello")
    finally:
        logger.removeHandler(handler)
        logger.propagate = True
    written = stream.getvalue()
    assert written.endswith("|hello\n")
    assert (str(database) in written) is debug


class _Stop(Exception):  # noqa: N818 - a test sentinel
    pass


def _main_that_logs_during_construction(
    monkeypatch: pytest.MonkeyPatch, database: Path, *, fail: bool
) -> tuple[io.StringIO, list[logging.LogRecordFactory]]:
    """Run ``main`` with a ``build_server`` that creates one record while it is built.

    The record is made by the factory in effect, with ``pathname`` equal to the database
    path, and handled by a logger with a ``%(pathname)s`` formatter.

    Returns:
        What the handler wrote, and the factories seen (inside the build, then after).

    """
    stream = io.StringIO()
    seen: list[logging.LogRecordFactory] = []

    def _build(**_kwargs: object) -> object:
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(pathname)s|%(message)s"))
        log = logging.getLogger("main.construction.test")
        log.addHandler(handler)
        log.propagate = False
        try:
            record = logging.getLogRecordFactory()(
                log.name, logging.WARNING, str(database), 1, "built", None, None
            )
            seen.append(logging.getLogRecordFactory())
            log.handle(record)
        finally:
            log.removeHandler(handler)
            log.propagate = True
        if fail:
            raise _Stop
        raise SystemExit(0)

    monkeypatch.setattr("engrava_mcp.server.build_server", _build)
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    return stream, seen


@pytest.mark.parametrize("debug", [False, True])
def test_main_redacts_a_record_created_while_the_server_is_built(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, debug: bool
) -> None:
    database = database_directory / "memory.db"
    if debug:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
    else:
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
    stream, _seen = _main_that_logs_during_construction(monkeypatch, database, fail=False)
    with pytest.raises(SystemExit):
        server_main()
    assert stream.getvalue().endswith("|built\n")
    assert (str(database) in stream.getvalue()) is debug


@pytest.mark.parametrize("fail", [False, True])
def test_main_restores_the_factory_when_it_returns_and_when_it_raises(
    monkeypatch: pytest.MonkeyPatch, database_directory: Path, fail: bool
) -> None:
    before = logging.getLogRecordFactory()
    _stream, seen = _main_that_logs_during_construction(
        monkeypatch, database_directory / "memory.db", fail=fail
    )
    with pytest.raises(_Stop if fail else SystemExit):
        server_main()
    assert seen
    assert seen[0] is not before
    assert logging.getLogRecordFactory() is before
