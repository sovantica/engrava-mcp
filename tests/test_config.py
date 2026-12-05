"""Tests for store resolution from the environment."""

from __future__ import annotations

import logging
import os
import sqlite3
from typing import TYPE_CHECKING

import aiosqlite
import pytest
from engrava import (
    ConfigError,
    OllamaProvider,
    ReadOnlyEngrava,
    ReadOnlyOpenError,
    SchemaVersionError,
    SqliteEngravaCore,
    WriteContentionError,
    load_config,
    open_store,
)

from engrava_mcp import config
from engrava_mcp.config import (
    CONFIG_ENV_VAR,
    DB_PATH_ENV_VAR,
    StoreResolutionError,
    _active_route,
    _ActiveRoute,
    _describe_resolution_failure,
    _known_database_path,
    _StartupResolutionError,
    resolve_store,
)
from engrava_mcp.provider import DEBUG_ENV_VAR, READ_ONLY_ENV_VAR
from engrava_mcp.redaction import PATH_PLACEHOLDER, PathRedactor

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

#: Marker string used to prove a secret-bearing path or YAML value never
#: reaches a log record. Chosen to look nothing like real log text.
_SECRET_MARKER = "s3cr3t"  # noqa: S105 -- a marker string, not a real credential


class _SequentialMonotonic:
    """A fake clock returning a fixed sequence, then raising on any further call.

    Used to pin the elapsed-time arithmetic in :func:`resolve_store`'s startup
    logging without depending on real wall-clock timing. A call beyond the
    given sequence means ``resolve_store`` read the clock more times than this
    test expects, so it is treated as a test failure rather than papered over
    by repeating the last value.
    """

    def __init__(self, values: Sequence[float]) -> None:
        self._values = list(values)

    def __call__(self) -> float:
        if not self._values:
            msg = "monotonic() called more times than the test expected"
            raise AssertionError(msg)
        return self._values.pop(0)


class TestResolveStore:
    """Tests for :func:`resolve_store` environment dispatch."""

    async def test_no_env_raises_resolution_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)

        with pytest.raises(StoreResolutionError) as excinfo:
            await resolve_store()

        # Actionable: it names both documented configuration env vars.
        assert CONFIG_ENV_VAR in str(excinfo.value)
        assert DB_PATH_ENV_VAR in str(excinfo.value)

    async def test_db_path_resolves_a_usable_store(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "store.sqlite"))

        resolved = await resolve_store()
        try:
            assert await resolved.store.count_thoughts() == 0
        finally:
            await resolved.aclose()


class TestReadOnlySwitch:
    """``resolve_store`` opens read-only exactly when told to, or when the environment says so."""

    @pytest.fixture
    async def database(self, tmp_path: Path) -> Path:
        path = tmp_path / "switch.sqlite"
        async with open_store(path):
            pass
        return path

    async def test_the_environment_decides_when_nothing_is_passed(
        self, monkeypatch: pytest.MonkeyPatch, database: Path
    ) -> None:
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))

        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        read_only = await resolve_store()
        await read_only.aclose()
        monkeypatch.delenv(READ_ONLY_ENV_VAR)
        read_write = await resolve_store()
        await read_write.aclose()

        assert isinstance(read_only.store, ReadOnlyEngrava)
        assert isinstance(read_write.store, SqliteEngravaCore)

    async def test_an_explicit_value_wins_over_the_environment(
        self, monkeypatch: pytest.MonkeyPatch, database: Path
    ) -> None:
        # The server reads the switch once and passes it, so a later change of the
        # environment cannot make the store disagree with the tools it registered.
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))

        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        forced_read_write = await resolve_store(read_only=False)
        await forced_read_write.aclose()
        monkeypatch.delenv(READ_ONLY_ENV_VAR)
        forced_read_only = await resolve_store(read_only=True)
        await forced_read_only.aclose()

        assert isinstance(forced_read_write.store, SqliteEngravaCore)
        assert isinstance(forced_read_only.store, ReadOnlyEngrava)

    async def test_the_config_route_opens_the_configured_database_read_only(
        self, monkeypatch: pytest.MonkeyPatch, database: Path, tmp_path: Path
    ) -> None:
        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(f"database:\n  path: {database}\n", encoding="utf-8")
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))

        resolved = await resolve_store(read_only=True)
        try:
            assert isinstance(resolved.store, ReadOnlyEngrava)
            assert await resolved.store.count_thoughts() == 0
        finally:
            await resolved.aclose()

    async def test_a_configuration_that_names_no_database_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A loaded configuration always names its database; this covers a loader that
        # did not, so the type guard is a refusal and not an AttributeError later.
        config_file = tmp_path / "engrava.yaml"
        config_file.write_text("database:\n  path: whatever.db\n", encoding="utf-8")
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
        loaded = load_config(str(config_file))
        object.__setattr__(loaded, "database_path", None)
        monkeypatch.setattr(config, "load_config", lambda _path: loaded)

        with pytest.raises(ConfigError, match=r"'database\.path' is required"):
            await resolve_store(read_only=True)


class TestRedactorIsToldThePaths:
    """``resolve_store`` hands the redactor every path it learns, as soon as it learns it."""

    async def test_the_bare_database_path_is_known_before_the_store_opens(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        missing = tmp_path / "never-created.sqlite"
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(missing))
        redactor = PathRedactor()

        with pytest.raises(ReadOnlyOpenError) as caught:
            await resolve_store(read_only=True, redactor=redactor)

        # The failing open names the path in engrava's own message, and by then the
        # redactor already knows it.
        record = logging.LogRecord("x", logging.INFO, __file__, 1, str(caught.value), None, None)
        redactor.redact_record(record)
        assert str(missing) not in record.getMessage()
        assert PATH_PLACEHOLDER in record.getMessage()

    async def test_the_configuration_path_and_the_database_path_it_names_are_both_known(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "from-config.sqlite"
        async with open_store(database):
            pass
        config_file = tmp_path / "secret-engrava.yaml"
        config_file.write_text(f"database:\n  path: {database}\n", encoding="utf-8")
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
        redactor = PathRedactor()

        resolved = await resolve_store(read_only=True, redactor=redactor)
        await resolved.aclose()

        record = logging.LogRecord(
            "x", logging.INFO, __file__, 1, f"{config_file} then {database}", None, None
        )
        redactor.redact_record(record)
        assert record.getMessage() == f"{PATH_PLACEHOLDER} then {PATH_PLACEHOLDER}"


class TestSchemaVersionRefusalsThatAreNotCurated:
    """Only the two refusals that say what to do are summarised in this server's words."""

    def test_a_populated_sub_floor_database_gets_the_generic_line(self) -> None:
        cause = SchemaVersionError.populated_sub_floor(3, 10)
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/data/m.db")

        summary = _describe_resolution_failure(_marked(route, cause))

        assert summary is not None
        assert "SchemaVersionError" in summary
        assert "/data/m.db" not in summary

    def test_a_value_error_that_is_not_about_memory_gets_the_generic_line(self) -> None:
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/data/m.db")

        summary = _describe_resolution_failure(_marked(route, ValueError("something else")))

        assert summary is not None
        assert "ValueError" in summary
        assert ":memory:" not in summary


class TestResolveFromDbPathCleanup:
    """The bare-database path closes its connection on a setup failure."""

    async def test_schema_failure_closes_connection_and_propagates(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        opened: list[object] = []
        real_connect = aiosqlite.connect

        def _tracking_connect(*args: object, **kwargs: object) -> object:
            connection = real_connect(*args, **kwargs)
            opened.append(connection)
            return connection

        class _SchemaError(RuntimeError):
            """Sentinel error raised in place of schema initialisation."""

        async def _failing_ensure_schema(self: SqliteEngravaCore) -> None:
            raise _SchemaError

        monkeypatch.setattr(aiosqlite, "connect", _tracking_connect)
        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _failing_ensure_schema)
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "store.sqlite"))

        with pytest.raises(_SchemaError):
            await resolve_store()

        # The single opened connection must have been closed on the way out.
        assert len(opened) == 1
        connection = opened[0]
        # A closed aiosqlite connection rejects further work; confirm it is
        # no longer usable rather than depending on a private flag.
        with pytest.raises(ValueError, match="no active connection"):
            await connection.execute("SELECT 1")  # type: ignore[attr-defined]


class TestStartupLogging:
    """``resolve_store`` logs which route it took and how long opening took.

    Both records are read back from ``caplog`` rather than asserted to exist
    by side effect, and the elapsed-time arithmetic is pinned by patching
    ``config``'s own ``monotonic`` name (bound via ``from time import
    monotonic``), not an attribute on the shared ``time`` module. That name is
    a separate reference in ``config``'s namespace: reassigning it changes
    only what ``resolve_store`` sees when it calls the bare ``monotonic()``,
    and cannot affect ``time.monotonic`` itself -- the process-wide clock the
    event loop also reads. ``raising=False`` keeps the patch itself from
    failing on a tree that predates this feature, where ``config`` has no
    ``monotonic`` name at all: the point of that RED run is a failure on the
    missing records, not an ``AttributeError`` from the patch call.
    """

    def _info_records(self, caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
        """Records on the ``engrava_mcp`` logger at exactly ``INFO``.

        Filtering to ``INFO`` excludes the unrelated ``WARNING`` diagnostics
        (the no-provider warning, an unwired-extensions report) that can also
        fire on a resolution and would otherwise interleave with the two
        records under test here.

        Args:
            caplog: The active capture fixture.

        Returns:
            Matching records, in the order they were emitted.

        """
        return [
            record
            for record in caplog.records
            if record.name == "engrava_mcp" and record.levelno == logging.INFO
        ]

    async def test_config_route_logs_the_two_records_in_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(
            f"database:\n  path: {tmp_path / 'store.sqlite'}\n", encoding="utf-8"
        )
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
        monkeypatch.setattr(config, "monotonic", _SequentialMonotonic([10.0, 10.25]), raising=False)

        with caplog.at_level(logging.INFO, logger="engrava_mcp"):
            resolved = await resolve_store()
        try:
            records = self._info_records(caplog)
            assert [record.getMessage() for record in records] == [
                f"opening the store from {CONFIG_ENV_VAR}",
                "store ready in 0.25 s",
            ]
        finally:
            await resolved.aclose()

    async def test_db_path_route_logs_the_two_records_in_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "store.sqlite"))
        monkeypatch.setattr(config, "monotonic", _SequentialMonotonic([10.0, 10.25]), raising=False)

        with caplog.at_level(logging.INFO, logger="engrava_mcp"):
            resolved = await resolve_store()
        try:
            records = self._info_records(caplog)
            assert [record.getMessage() for record in records] == [
                f"opening the store from {DB_PATH_ENV_VAR}",
                "store ready in 0.25 s",
            ]
        finally:
            await resolved.aclose()

    async def test_config_route_logs_no_secret_from_path_or_yaml(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # Both the yaml file's own path and a value read from inside it carry
        # the marker, so a leak from either source is caught.
        secret_dir = tmp_path / _SECRET_MARKER
        secret_dir.mkdir()
        config_file = secret_dir / "engrava.yaml"
        db_file = secret_dir / f"{_SECRET_MARKER}-store.sqlite"
        config_file.write_text(f"database:\n  path: {db_file}\n", encoding="utf-8")
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))

        with caplog.at_level(logging.INFO, logger="engrava_mcp"):
            resolved = await resolve_store()
        try:
            # The two records must actually be present, in order -- otherwise
            # the marker assertion below would pass vacuously on a resolution
            # that logged nothing at all.
            records = self._info_records(caplog)
            assert records[0].getMessage() == f"opening the store from {CONFIG_ENV_VAR}"
            assert records[1].getMessage().startswith("store ready in ")

            for record in caplog.records:
                assert _SECRET_MARKER not in record.getMessage()
        finally:
            await resolved.aclose()

    async def test_db_path_route_logs_no_secret_from_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        secret_dir = tmp_path / _SECRET_MARKER
        secret_dir.mkdir()
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(secret_dir / f"{_SECRET_MARKER}-store.sqlite"))

        with caplog.at_level(logging.INFO, logger="engrava_mcp"):
            resolved = await resolve_store()
        try:
            # Present, in order, before checking that neither carries the
            # marker -- otherwise the check below would pass vacuously on a
            # resolution that logged nothing at all.
            records = self._info_records(caplog)
            assert records[0].getMessage() == f"opening the store from {DB_PATH_ENV_VAR}"
            assert records[1].getMessage().startswith("store ready in ")

            for record in caplog.records:
                assert _SECRET_MARKER not in record.getMessage()
        finally:
            await resolved.aclose()

    async def test_resolution_failure_logs_neither_record(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)

        with (
            caplog.at_level(logging.INFO, logger="engrava_mcp"),
            pytest.raises(StoreResolutionError),
        ):
            await resolve_store()

        assert self._info_records(caplog) == []


class TestActiveRoute:
    """``_active_route`` mirrors ``resolve_store``'s own environment priority."""

    def test_neither_set_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)

        assert _active_route() is None

    def test_db_path_only_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, "/nonexistent/db.sqlite")

        assert _active_route() == (DB_PATH_ENV_VAR, "/nonexistent/db.sqlite")

    def test_config_takes_priority_over_db_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(CONFIG_ENV_VAR, "/nonexistent/engrava.yaml")
        monkeypatch.setenv(DB_PATH_ENV_VAR, "/nonexistent/db.sqlite")

        assert _active_route() == (CONFIG_ENV_VAR, "/nonexistent/engrava.yaml")


def _marked(
    route: _ActiveRoute | None,
    cause: BaseException,
    database_path: str | None = None,
    *,
    read_only: bool = False,
) -> _StartupResolutionError:
    """Build a ``_StartupResolutionError`` chained from ``cause``, as ``lifespan`` raises it.

    Args:
        route: What ``_active_route()`` reported when ``resolve_store`` failed.
        cause: The underlying failure ``resolve_store`` actually raised.
        database_path: What ``_known_database_path(cause)`` would have reported.
        read_only: Whether the server was read-only.

    Returns:
        The marker exception, with ``__cause__`` set to ``cause``.

    """
    marker = _StartupResolutionError(route, database_path, read_only=read_only)
    marker.__cause__ = cause
    return marker


class TestStartupResolutionError:
    """``_StartupResolutionError`` is a marker: its value is its route and its cause."""

    def test_carries_the_route_and_the_cause(self) -> None:
        cause = sqlite3.OperationalError("unable to open database file")
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")

        marker = _marked(route, cause)

        assert marker.route == route
        assert marker.__cause__ is cause

    def test_carries_no_route_for_a_store_resolution_error(self) -> None:
        cause = StoreResolutionError("No engrava store configured.")

        marker = _marked(None, cause)

        assert marker.route is None
        assert marker.__cause__ is cause


class TestDescribeResolutionFailure:
    """``_describe_resolution_failure`` builds the one-line startup summary.

    Recognises only ``_StartupResolutionError`` -- never ``StoreResolutionError``,
    ``ConfigError`` or ``sqlite3.OperationalError`` directly -- so these tests
    always wrap the cause in ``_marked(...)`` first, the way ``lifespan`` does,
    rather than passing the raw cause. A raw cause is covered separately
    (``TestProvenanceNotType``) to pin that it is *not* recognised unmarked.
    Every case also wraps in nested ``BaseExceptionGroup`` instances, the way
    a real lifespan failure always arrives (``anyio`` wraps once per
    task-group boundary crossed) -- a test against a bare exception would not
    catch a regression in the unwrapping itself.
    """

    def test_store_resolution_error_is_echoed(self) -> None:
        exc = StoreResolutionError(
            f"No engrava store configured. Set {CONFIG_ENV_VAR} to an engrava.yaml "
            f"path or {DB_PATH_ENV_VAR} to a SQLite database path."
        )
        marker = _marked(None, exc)
        wrapped = BaseExceptionGroup("outer", [BaseExceptionGroup("inner", [marker])])

        summary = _describe_resolution_failure(wrapped)

        assert summary is not None
        assert summary.startswith("engrava-mcp: ")
        assert CONFIG_ENV_VAR in summary
        assert DB_PATH_ENV_VAR in summary

    def test_db_path_sqlite_error_default_hides_the_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        bad_path = f"/{_SECRET_MARKER}/x.db"
        route = _ActiveRoute(DB_PATH_ENV_VAR, bad_path)
        marker = _marked(route, sqlite3.OperationalError("unable to open database file"))

        summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))

        assert summary is not None
        assert DB_PATH_ENV_VAR in summary
        assert "unable to open database file" in summary
        assert "parent directory" in summary.lower()
        assert DEBUG_ENV_VAR in summary
        assert _SECRET_MARKER not in summary
        assert bad_path not in summary

    def test_db_path_sqlite_error_debug_reveals_the_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        bad_path = f"/{_SECRET_MARKER}/x.db"
        route = _ActiveRoute(DB_PATH_ENV_VAR, bad_path)
        marker = _marked(route, sqlite3.OperationalError("unable to open database file"))

        summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))

        assert summary is not None
        assert bad_path in summary
        assert _SECRET_MARKER in summary

    def test_config_error_default_is_fixed_generic_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Not just path-free: engrava's own ConfigError text is withheld
        # entirely by default, since many of its raise sites echo a value
        # straight from the yaml, not only a path (see TestConfigErrorSecrets).
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        route = _ActiveRoute(CONFIG_ENV_VAR, f"/{_SECRET_MARKER}/engrava.yaml")
        marker = _marked(route, ConfigError(f"Config file not found: {route.value}"))

        summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))

        assert summary is not None
        assert summary == (
            f"engrava-mcp: cannot load the configuration named by {CONFIG_ENV_VAR}: "
            "the file is not a valid engrava configuration. "
            f"Set {DEBUG_ENV_VAR}=1 to print the reason, the path and the traceback."
        )
        assert _SECRET_MARKER not in summary

    def test_config_error_debug_reveals_the_reason_and_the_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        route = _ActiveRoute(CONFIG_ENV_VAR, f"/{_SECRET_MARKER}/engrava.yaml")
        marker = _marked(route, ConfigError("'database.path' is required"))

        summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))

        assert summary is not None
        assert "'database.path' is required" in summary
        assert route.value in summary
        assert _SECRET_MARKER in summary

    def test_more_than_one_concurrent_failure_returns_none(self) -> None:
        group = BaseExceptionGroup("g", [ValueError("a"), TypeError("b")])

        assert _describe_resolution_failure(group) is None

    def test_nested_multi_leaf_group_also_returns_none(self) -> None:
        # A sub-group nested one level down that itself holds more than one
        # leaf must stop the whole walk, not just a multi-leaf group at the
        # top level.
        inner = BaseExceptionGroup("inner", [ValueError("a"), TypeError("b")])
        outer = BaseExceptionGroup("outer", [inner, RuntimeError("c")])

        assert _describe_resolution_failure(outer) is None

    def test_unrecognised_exception_type_returns_none(self) -> None:
        group = BaseExceptionGroup("g", [RuntimeError("something else entirely")])

        assert _describe_resolution_failure(group) is None

    def test_an_unwrapped_marker_is_also_recognised(self) -> None:
        # Defensive: a recognised marker is described even if it is not, in
        # fact, wrapped in any BaseExceptionGroup at all.
        marker = _marked(None, StoreResolutionError("No engrava store configured."))

        assert _describe_resolution_failure(marker) is not None

    def test_marker_with_no_route_and_an_unexpected_cause_returns_none(self) -> None:
        # Defensive: _active_route() returning None means neither variable
        # was set, which lifespan can only have reached via StoreResolutionError
        # (see test_carries_no_route_for_a_store_resolution_error) -- a marker
        # combining no route with a different cause should not be reachable in
        # practice, but must not be guessed at if it ever is.
        marker = _marked(None, ConfigError("'database.path' is required"))

        assert _describe_resolution_failure(marker) is None

    def test_marker_with_a_route_and_a_non_exception_basexception_returns_none(self) -> None:
        # Defensive: lifespan's except clause catches Exception, never
        # BaseException, so a marker chained from something that is not an
        # Exception at all (GeneratorExit, here) should not be reachable in
        # practice -- but must not be guessed at if it is.
        route = _ActiveRoute(DB_PATH_ENV_VAR, "/nonexistent/dir/x.db")
        marker = _marked(route, GeneratorExit())

        assert _describe_resolution_failure(marker) is None


class TestProvenanceNotType:
    """``_describe_resolution_failure`` recognises the marker, never the cause's own type.

    The same three exception types ``resolve_store`` can raise are also
    reachable from elsewhere (a tool call, the shutdown close) -- an
    ``sqlite3.OperationalError`` there is not a misconfigured deployment and
    must not be summarised as one. Only ``lifespan``'s own wrapper around its
    one call to ``resolve_store`` marks a failure as ``_StartupResolutionError``
    (see server.py), so a raw, unmarked instance of any of the three types --
    wherever it came from -- must be reported as unrecognised.
    """

    def test_raw_sqlite_operational_error_is_not_recognised(self) -> None:
        group = BaseExceptionGroup("g", [sqlite3.OperationalError("unable to open database file")])

        assert _describe_resolution_failure(group) is None

    def test_raw_config_error_is_not_recognised(self) -> None:
        group = BaseExceptionGroup("g", [ConfigError("'database.path' is required")])

        assert _describe_resolution_failure(group) is None

    def test_raw_store_resolution_error_is_not_recognised(self) -> None:
        group = BaseExceptionGroup("g", [StoreResolutionError("No engrava store configured.")])

        assert _describe_resolution_failure(group) is None


class TestConfigErrorSecrets:
    """A secret in the yaml never reaches stderr by default, in every shape it can take.

    engrava's ``ConfigError`` carries only a free-text message, and several of
    its raise sites echo a value straight from the yaml -- not only a path:
    a YAML syntax error quotes the offending line, a bad scalar document
    echoes the whole file, and a bad enum value (``extensions.vector.backend``)
    names itself. Each is produced here by engrava's own ``load_config``
    against a real file carrying the marker, not a hand-built ``ConfigError``,
    so a change to engrava's own wording cannot make this test pass for the
    wrong reason.
    """

    @staticmethod
    def _config_error_from(tmp_path: Path, content: str) -> ConfigError:
        config_path = tmp_path / "engrava.yaml"
        config_path.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigError) as excinfo:
            load_config(str(config_path))
        return excinfo.value

    def test_scalar_document_marker_absent_by_default_present_with_debug(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cause = self._config_error_from(tmp_path, f"{_SECRET_MARKER}\n")
        assert _SECRET_MARKER in str(cause)  # the raw cause really does carry it
        route = _ActiveRoute(CONFIG_ENV_VAR, str(tmp_path / "engrava.yaml"))
        marker = _marked(route, cause)

        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        default_summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))
        assert default_summary is not None
        assert _SECRET_MARKER not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))
        assert debug_summary is not None
        assert _SECRET_MARKER in debug_summary

    def test_yaml_syntax_error_marker_absent_by_default_present_with_debug(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cause = self._config_error_from(tmp_path, f"database:\n  path: [{_SECRET_MARKER}\n")
        assert _SECRET_MARKER in str(cause)
        route = _ActiveRoute(CONFIG_ENV_VAR, str(tmp_path / "engrava.yaml"))
        marker = _marked(route, cause)

        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        default_summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))
        assert default_summary is not None
        assert _SECRET_MARKER not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))
        assert debug_summary is not None
        assert _SECRET_MARKER in debug_summary

    def test_bad_enum_value_marker_absent_by_default_present_with_debug(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        cause = self._config_error_from(
            tmp_path,
            "database:\n"
            f"  path: {tmp_path / 'store.sqlite'}\n"
            "extensions:\n"
            "  vector:\n"
            f"    backend: {_SECRET_MARKER}\n",
        )
        assert _SECRET_MARKER in str(cause)
        route = _ActiveRoute(CONFIG_ENV_VAR, str(tmp_path / "engrava.yaml"))
        marker = _marked(route, cause)

        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        default_summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))
        assert default_summary is not None
        assert _SECRET_MARKER not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(BaseExceptionGroup("g", [marker]))
        assert debug_summary is not None
        assert _SECRET_MARKER in debug_summary


class TestAnyFailureIsSummarised:
    """Every ``resolve_store`` failure is summarised, not only the three best-understood types.

    Each case drives a real ``resolve_store()`` call to get the real
    exception engrava (or, for the last case, a monkeypatched callee) really
    raises, marks it exactly as ``lifespan`` does -- including reading back
    whatever :func:`_known_database_path` reports -- and checks the summary
    both without and with :data:`DEBUG_ENV_VAR`.
    """

    async def test_directory_as_config_path_is_path_free_by_default_complete_with_debug(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        config_dir = tmp_path / _SECRET_MARKER / "engrava.yaml"
        config_dir.mkdir(parents=True)
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_dir))
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        with pytest.raises(IsADirectoryError) as excinfo:
            await resolve_store()
        cause = excinfo.value
        route = _ActiveRoute(CONFIG_ENV_VAR, str(config_dir))
        marker = _marked(route, cause, _known_database_path(cause))

        default_summary = _describe_resolution_failure(marker)
        assert default_summary is not None
        assert "Is a directory" in default_summary
        assert _SECRET_MARKER not in default_summary
        assert str(config_dir) not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(marker)
        assert debug_summary is not None
        assert str(config_dir) in debug_summary
        assert _SECRET_MARKER in debug_summary

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root bypasses file permissions, so the read would not fail",
    )
    async def test_unreadable_config_file_is_path_free_by_default_complete_with_debug(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        secret_dir = tmp_path / _SECRET_MARKER
        secret_dir.mkdir()
        config_path = secret_dir / "engrava.yaml"
        config_path.write_text("database:\n  path: /nonexistent/x.db\n", encoding="utf-8")
        config_path.chmod(0o000)
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        try:
            with pytest.raises(PermissionError) as excinfo:
                await resolve_store()
        finally:
            config_path.chmod(0o644)
        cause = excinfo.value
        route = _ActiveRoute(CONFIG_ENV_VAR, str(config_path))
        marker = _marked(route, cause, _known_database_path(cause))

        default_summary = _describe_resolution_failure(marker)
        assert default_summary is not None
        assert "Permission denied" in default_summary
        assert _SECRET_MARKER not in default_summary
        assert str(config_path) not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(marker)
        assert debug_summary is not None
        assert str(config_path) in debug_summary
        assert _SECRET_MARKER in debug_summary

    async def test_unexpected_exception_type_is_path_free_by_default_complete_with_debug(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        class _UnexpectedError(RuntimeError):
            """Stands in for a failure type this module has no specific handling for."""

        secret_path = str(tmp_path / _SECRET_MARKER / "engrava.yaml")

        def _raise_unexpected(path: str) -> ConfigError:  # matches load_config's signature
            msg = "something went wrong reading the config, with secret detail"
            raise _UnexpectedError(msg)

        monkeypatch.setattr(config, "load_config", _raise_unexpected)
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, secret_path)
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        with pytest.raises(_UnexpectedError) as excinfo:
            await resolve_store()
        cause = excinfo.value
        route = _ActiveRoute(CONFIG_ENV_VAR, secret_path)
        marker = _marked(route, cause, _known_database_path(cause))

        # A class this module has no label for is never named by default, whatever it is
        # called: the summary says only that its type is not recognised.
        default_summary = _describe_resolution_failure(marker)
        assert default_summary is not None
        assert "_UnexpectedError" not in default_summary
        assert "(error of an unrecognised type)" in default_summary
        assert "something went wrong" not in default_summary
        assert _SECRET_MARKER not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(marker)
        assert debug_summary is not None
        assert "_UnexpectedError" in debug_summary
        assert "something went wrong" in debug_summary
        assert _SECRET_MARKER in debug_summary


class TestProviderClosedOnce:
    """The embedding provider is closed once, by whichever side built it.

    A store built from an ``engrava.yaml`` builds its embedding provider and
    closes it with the store. The ``ENGRAVA_DB_PATH`` launch builds the store
    around its own connection and passes no provider, so there is nothing to
    close beyond the store and that connection. This server hands a provider to
    neither route.
    """

    async def test_config_route_closes_the_provider_it_built_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        config_path = tmp_path / "engrava.yaml"
        config_path.write_text(
            f"database:\n  path: {tmp_path / 'x.db'}\n"
            "embeddings:\n  provider: ollama\n  model: test-model\n",
            encoding="utf-8",
        )
        closes: list[object] = []

        async def _counting_aclose(self: OllamaProvider) -> None:
            closes.append(self)

        monkeypatch.setattr(OllamaProvider, "aclose", _counting_aclose)
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))

        resolved = await resolve_store()
        provider = resolved.store._embedding_provider
        assert isinstance(provider, OllamaProvider)
        assert closes == []

        await resolved.aclose()

        assert closes == [provider]

    async def test_db_path_route_builds_no_provider_so_closes_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        closes: list[object] = []

        async def _counting_aclose(self: OllamaProvider) -> None:
            closes.append(self)

        monkeypatch.setattr(OllamaProvider, "aclose", _counting_aclose)
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "x.db"))

        resolved = await resolve_store()
        assert resolved.store._embedding_provider is None

        assert await resolved.aclose() is False
        assert closes == []


class TestWriteContentionAtOpen:
    """A store open that runs out of wait for another process's write lock names its step.

    engrava raises ``WriteContentionError`` from an open when a schema or
    extension migration, the sqlite-vec index setup or an index rebuild cannot
    get the write lock within its budget. The summary names that step, says
    nothing was lost, and keeps the path for the debug opt-in like the other
    startup errors.
    """

    _STEPS = (
        "core migration to schema version 13",
        "sqlite-vec index setup",
        "sqlite-vec index rebuild",
    )

    @pytest.mark.integration
    @pytest.mark.parametrize("step", _STEPS)
    async def test_config_route_names_the_step(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, step: str
    ) -> None:
        config_path = tmp_path / _SECRET_MARKER / "engrava.yaml"
        config_path.parent.mkdir()
        config_path.write_text(
            f"database:\n  path: {config_path.parent / 'x.db'}\n", encoding="utf-8"
        )

        async def _contended(cls: type[SqliteEngravaCore], path: str) -> SqliteEngravaCore:
            raise WriteContentionError(operation=step, attempts=4)

        monkeypatch.setattr(SqliteEngravaCore, "from_config", classmethod(_contended))
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        with pytest.raises(WriteContentionError) as excinfo:
            await resolve_store()
        cause = excinfo.value
        route = _ActiveRoute(CONFIG_ENV_VAR, str(config_path))
        marker = _marked(route, cause, _known_database_path(cause))

        default_summary = _describe_resolution_failure(marker)
        assert default_summary is not None
        assert step in default_summary
        assert "keeping the database busy" in default_summary
        # A reader's shared lock can block a migration's commit too, so the
        # summary must not say the other process is writing.
        assert "write lock" not in default_summary
        # Code the configuration names can raise this type too, so the remedy is
        # conditional on the wait being on the selected database.
        assert f"If it is the database selected by {CONFIG_ENV_VAR}" in default_summary
        assert "nothing was lost" in default_summary
        assert "WriteContentionError" not in default_summary
        assert _SECRET_MARKER not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(marker)
        assert debug_summary is not None
        assert step in debug_summary
        assert str(config_path) in debug_summary

    @pytest.mark.parametrize("step", _STEPS)
    async def test_db_path_route_names_the_step(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, step: str
    ) -> None:
        db_path = str(tmp_path / _SECRET_MARKER / "x.db")
        (tmp_path / _SECRET_MARKER).mkdir()

        async def _contended(self: SqliteEngravaCore) -> None:
            raise WriteContentionError(operation=step, attempts=4)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _contended)
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, db_path)
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        with pytest.raises(WriteContentionError) as excinfo:
            await resolve_store()
        marker = _marked(_ActiveRoute(DB_PATH_ENV_VAR, db_path), excinfo.value)

        summary = _describe_resolution_failure(marker)
        assert summary is not None
        assert step in summary
        assert DB_PATH_ENV_VAR in summary
        assert _SECRET_MARKER not in summary
        assert DEBUG_ENV_VAR in summary


class TestExtensionStepNamesStayBehindDebug:
    """An extension migration step names configured values, so only debug shows it."""

    @pytest.mark.parametrize(
        "step",
        [
            f"extension migration setup for '{_SECRET_MARKER}'",
            f"extension migration '0001_init.sql' of '/private/{_SECRET_MARKER}'",
        ],
    )
    async def test_default_summary_names_the_kind_of_step_only(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, step: str
    ) -> None:
        db_path = str(tmp_path / "x.db")

        async def _contended(self: SqliteEngravaCore) -> None:
            raise WriteContentionError(operation=step, attempts=4)

        monkeypatch.setattr(SqliteEngravaCore, "ensure_schema", _contended)
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, db_path)
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        with pytest.raises(WriteContentionError) as excinfo:
            await resolve_store()
        marker = _marked(_ActiveRoute(DB_PATH_ENV_VAR, db_path), excinfo.value)

        summary = _describe_resolution_failure(marker)
        assert summary is not None
        assert "an extension migration step" in summary
        assert _SECRET_MARKER not in summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(marker)
        assert debug_summary is not None
        assert step in debug_summary

    async def test_an_unknown_step_is_not_echoed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        cause = WriteContentionError(operation=f"something new {_SECRET_MARKER}", attempts=1)
        marker = _marked(_ActiveRoute(DB_PATH_ENV_VAR, "x.db"), cause)

        summary = _describe_resolution_failure(marker)
        assert summary is not None
        assert "a step of opening the store" in summary
        assert _SECRET_MARKER not in summary


class TestConfigRouteBothPathsRevealed:
    """With debug on, a CONFIG-route failure after the yaml loads names both paths.

    ``resolve_store`` reads ``database.path`` out of the yaml before
    ``SqliteEngravaCore.from_config`` tries (and, here, fails) to open it --
    so once the yaml has loaded, the config file's own path and the database
    path inside it can differ, and both are worth showing.
    """

    async def test_database_path_under_missing_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        config_marker = f"{_SECRET_MARKER}cfg"
        db_marker = f"{_SECRET_MARKER}db"
        config_dir = tmp_path / config_marker
        config_dir.mkdir()
        config_path = config_dir / "engrava.yaml"
        db_path = tmp_path / db_marker / "missing" / "x.db"
        config_path.write_text(f"database:\n  path: {db_path}\n", encoding="utf-8")

        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        with pytest.raises(sqlite3.OperationalError) as excinfo:
            await resolve_store()
        cause = excinfo.value
        known_db_path = _known_database_path(cause)
        assert known_db_path == str(db_path)  # resolve_store really did attach it
        route = _ActiveRoute(CONFIG_ENV_VAR, str(config_path))
        marker = _marked(route, cause, known_db_path)

        default_summary = _describe_resolution_failure(marker)
        assert default_summary is not None
        assert str(config_path) not in default_summary
        assert str(db_path) not in default_summary
        assert config_marker not in default_summary
        assert db_marker not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(marker)
        assert debug_summary is not None
        assert str(config_path) in debug_summary
        assert str(db_path) in debug_summary

    async def test_config_error_from_an_unimportable_hooks_class_also_knows_the_database_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # ConfigError is not only raised while the yaml itself loads:
        # SqliteEngravaCore.from_config raises it again later, while
        # importing a dotted hooks_class -- by then resolve_store's own
        # load_config call has already succeeded, so database_path is known
        # here too, not only for sqlite3.OperationalError.
        config_marker = f"{_SECRET_MARKER}cfg"
        db_marker = f"{_SECRET_MARKER}db"
        config_dir = tmp_path / config_marker
        config_dir.mkdir()
        config_path = config_dir / "engrava.yaml"
        db_dir = tmp_path / db_marker
        db_dir.mkdir()
        db_path = db_dir / "x.db"  # the directory exists, so the open itself succeeds
        config_path.write_text(
            f"database:\n  path: {db_path}\nhooks:\n  class: not.a.real.module.ClassName\n",
            encoding="utf-8",
        )

        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)

        with pytest.raises(ConfigError) as excinfo:
            await resolve_store()
        cause = excinfo.value
        known_db_path = _known_database_path(cause)
        assert known_db_path == str(db_path)  # known, not None, for this ConfigError
        route = _ActiveRoute(CONFIG_ENV_VAR, str(config_path))
        marker = _marked(route, cause, known_db_path)

        default_summary = _describe_resolution_failure(marker)
        assert default_summary is not None
        assert str(db_path) not in default_summary
        assert db_marker not in default_summary

        monkeypatch.setenv(DEBUG_ENV_VAR, "1")
        debug_summary = _describe_resolution_failure(marker)
        assert debug_summary is not None
        assert str(config_path) in debug_summary
        assert str(db_path) in debug_summary
