"""Guards for the store-resolution seam between config and real behaviour.

``config._resolve_from_db_path`` opens the store through engrava's ``open_store``,
which applies four concurrency pragmas to the connection it opens, and
``SqliteEngravaCore.from_config`` applies the same set on the ``engrava.yaml``
path.  The feature tests build their own store by hand, so nothing observed
those pragmas: each could be deleted with the whole suite still green.

These tests close that seam.  They drive :func:`resolve_store` — the function
the server actually runs — and read each pragma **back from the live
connection**, never from the source text.  One test goes further and exercises
real behaviour through the resolved store, so ``foreign_keys`` is proven to be
enforced on the path users run rather than merely set.

The connection is captured by patching ``aiosqlite.connect``, the same module
attribute both resolution paths call.  That keeps the assertions off engrava's
private attributes while still observing the genuine connection.

**What these tests can and cannot detect.**  Two of the four pragmas are set to
a value the connection would already hold, so deleting their line is not an
observable change and no black-box test can fail on it:

* ``busy_timeout`` — Python's ``sqlite3.connect`` defaults to ``timeout=5.0``,
  which is already ``5000`` ms.  The library's explicit pragma pins that value
  rather than changing it, so these tests act as a **drift guard**: they fail if
  the documented value and the connection's effective value
  ever diverge.
* ``foreign_keys`` — ``SqliteEngravaCore.ensure_schema`` asserts
  ``PRAGMA foreign_keys=ON`` itself.  The behavioural test below guards the
  property that matters — enforcement being on at all, including if the
  upstream library ever stops setting it.

``journal_mode`` and ``synchronous`` have no such backstop: a change in either
changes the connection and fails these tests directly.

The seam also carries this module's own description of *cleanup*: closing the
``ResolvedStore`` on a clean close releases the underlying connection,
whichever path produced it.  A close that instead hits the store's close bound
on a genuinely wedged worker is a different case entirely, covered by
``tests/test_shutdown.py`` rather than by anything here, so nothing below
speaks to it.  ``TestConnectionRelease`` observes the release on the
connection itself rather than the call that is supposed to perform it, so an
``aclose`` that returns without releasing the connection fails it.

The same seam carries the **search policy** the bare-database launch runs under.
A store built with no ``SearchConfig`` resolves its recency fusion weight to
``0.0``, which silently disables ``search_memory``'s ``recency_now``; the
resolution path gets engrava's default ``SearchConfig`` from ``open_store``.  The last
class here observes that end to end — that recency reorders on the launch users
quick-start with, and that a search *not* passing ``recency_now`` is unaffected
by it.  A parity test alongside them pins that the bare launch ranks the same
corpus as an ``engrava.yaml`` declaring only a database path — the closest
counterpart the two entry points have, and one where a ranking difference is
attributable to the search policy rather than to a provider or backend the yaml
configured and the bare launch cannot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import aiosqlite
import pytest
from engrava import EdgeType, SearchConfig, SqliteEngravaCore
from engrava.domain.exceptions import ReferentialIntegrityError

from engrava_mcp.config import (
    CONFIG_ENV_VAR,
    DB_PATH_ENV_VAR,
    ResolvedStore,
    resolve_store,
)
from engrava_mcp.server import link_thoughts_impl, search_memory_impl, store_thought_impl
from tests.recency_corpus import (
    RECENCY_EXPECTED_ORDER,
    RECENCY_NOW,
    RECENCY_QUERY,
    RECENCY_THOUGHT_IDS,
    seed_recency_corpus,
)

if TYPE_CHECKING:
    from pathlib import Path

#: The documented ``busy_timeout`` (milliseconds) of this route.
EXPECTED_BUSY_TIMEOUT_MS = 5000

#: ``PRAGMA journal_mode`` reports the mode in lower case.
EXPECTED_JOURNAL_MODE = "wal"

#: ``PRAGMA foreign_keys`` reports 1 when enforcement is on.
FOREIGN_KEYS_ON = 1

#: ``PRAGMA synchronous`` reports 1 for ``NORMAL``.
SYNCHRONOUS_NORMAL = 1


class ResolvedWithConnection(NamedTuple):
    """A resolved store paired with the connection that was opened for it.

    Attributes:
        resolved: The store returned by :func:`resolve_store`.
        connection: The live connection the resolution path opened.

    """

    resolved: ResolvedStore
    connection: aiosqlite.Connection


async def _resolve_capturing_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> ResolvedWithConnection:
    """Run :func:`resolve_store` and capture the connection it opened.

    Both resolution paths call ``aiosqlite.connect`` on the shared module, so
    patching that attribute observes either one without reaching into engrava's
    internals.

    Args:
        monkeypatch: Fixture used to patch the shared ``aiosqlite`` module.

    Returns:
        The resolved store and the connection opened for it.

    """
    opened: list[aiosqlite.Connection] = []
    real_connect = aiosqlite.connect

    def _tracking_connect(*args: object, **kwargs: object) -> aiosqlite.Connection:
        connection = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        opened.append(connection)
        return connection

    monkeypatch.setattr(aiosqlite, "connect", _tracking_connect)
    resolved = await resolve_store()
    assert len(opened) == 1, f"expected exactly one connection, saw {len(opened)}"
    return ResolvedWithConnection(resolved=resolved, connection=opened[0])


async def _read_pragma(connection: aiosqlite.Connection, pragma: str) -> object:
    """Read a pragma back from a live connection.

    Args:
        connection: The connection to interrogate.
        pragma: The pragma name, e.g. ``"busy_timeout"``.

    Returns:
        The pragma's current value as SQLite reports it.

    """
    cursor = await connection.execute(f"PRAGMA {pragma};")
    row = await cursor.fetchone()
    assert row is not None, f"PRAGMA {pragma} returned no row"
    return row[0]


@pytest.fixture
def bare_db_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point resolution at a throwaway database via the bare-DB env var.

    Args:
        monkeypatch: Fixture used to set the environment.
        tmp_path: Temporary directory for the database file.

    """
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "seam.sqlite"))


@pytest.fixture
def yaml_config_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point resolution at a minimal ``engrava.yaml``.

    The yaml declares only a database path, so it is the closest possible
    counterpart to the bare-database path — any difference in the resulting
    connection settings is a genuine drift between the two entry points.

    Args:
        monkeypatch: Fixture used to set the environment.
        tmp_path: Temporary directory for the config and database files.

    """
    config_file = tmp_path / "engrava.yaml"
    config_file.write_text(
        f"database:\n  path: {tmp_path / 'from-yaml.sqlite'}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))


class TestBareDatabasePragmas:
    """Each concurrency pragma is in effect on the resolved connection."""

    async def test_busy_timeout_matches_the_configured_value(
        self, monkeypatch: pytest.MonkeyPatch, bare_db_env: None
    ) -> None:
        # The robustness deliverable: a contended write waits for the lock
        # instead of failing immediately with "database is locked".
        #
        # This is a drift guard, and deliberately so. The configured value
        # happens to equal the stdlib connect default (timeout=5.0 -> 5000 ms),
        # so removing the pragma line alone is unobservable. What this does
        # catch is the two ways the deliverable can actually regress: the
        # constant being changed without the pragma taking effect, and the
        # effective timeout drifting away from the documented value.
        captured = await _resolve_capturing_connection(monkeypatch)
        try:
            assert (
                await _read_pragma(captured.connection, "busy_timeout") == EXPECTED_BUSY_TIMEOUT_MS
            )
        finally:
            await captured.resolved.aclose()

    async def test_journal_mode_is_wal(
        self, monkeypatch: pytest.MonkeyPatch, bare_db_env: None
    ) -> None:
        captured = await _resolve_capturing_connection(monkeypatch)
        try:
            assert await _read_pragma(captured.connection, "journal_mode") == (
                EXPECTED_JOURNAL_MODE
            )
        finally:
            await captured.resolved.aclose()

    async def test_foreign_keys_are_enforced(
        self, monkeypatch: pytest.MonkeyPatch, bare_db_env: None
    ) -> None:
        # Enforcement is asserted twice over — here and by ensure_schema — so
        # this pins the resulting property rather than either line. It fails
        # only if enforcement is lost entirely, which is the condition worth
        # catching (see the behavioural test below).
        captured = await _resolve_capturing_connection(monkeypatch)
        try:
            assert await _read_pragma(captured.connection, "foreign_keys") == FOREIGN_KEYS_ON
        finally:
            await captured.resolved.aclose()

    async def test_synchronous_is_normal(
        self, monkeypatch: pytest.MonkeyPatch, bare_db_env: None
    ) -> None:
        captured = await _resolve_capturing_connection(monkeypatch)
        try:
            assert await _read_pragma(captured.connection, "synchronous") == SYNCHRONOUS_NORMAL
        finally:
            await captured.resolved.aclose()


class TestConnectionRelease:
    """A clean close of the resolved store releases the connection it was built over.

    The close this test drives never hits the connection-close bound, so it says
    nothing about the wedged-worker case -- that one is pinned in
    ``tests/test_shutdown.py`` instead, where the bound is exercised directly.
    """

    async def test_closing_the_resolved_store_releases_the_connection(
        self, monkeypatch: pytest.MonkeyPatch, bare_db_env: None
    ) -> None:
        # The claim under test is *release*, not "a close coroutine ran", so the
        # subject is the connection this route opened rather than the call that
        # was supposed to close it. Usable before and unusable afterwards is the
        # whole assertion: the "before" half is what stops the "after" half from
        # passing for some unrelated reason, and a teardown that closes the
        # store object instead leaves the connection working and fails here.
        #
        # Neither the exception type nor its text is pinned — those belong to
        # the driver — only that the operation stops working.
        captured = await _resolve_capturing_connection(monkeypatch)

        assert await _read_pragma(captured.connection, "foreign_keys") == FOREIGN_KEYS_ON
        assert await captured.resolved.store.count_thoughts() == 0

        await captured.resolved.aclose()

        with pytest.raises(Exception):
            await captured.connection.execute("PRAGMA foreign_keys;")
        with pytest.raises(Exception):
            await captured.resolved.store.count_thoughts()


class TestBareStoreCloseOrder:
    """The bare-path close goes through the store, which releases the connection it owns.

    ``store.close()`` flushes any pending access-buffer writes and then closes the
    connection, which the store owns on this route.  This pins the order directly: a
    regression to closing only the connection drops the ``"store"`` entry entirely, and
    a regression that reorders the two would close the connection while a flush might
    still want to write through it.  The connection is closed once, by the store, and
    by nothing else.
    """

    async def test_store_close_runs_before_the_connection_closes(
        self, monkeypatch: pytest.MonkeyPatch, bare_db_env: None
    ) -> None:
        order: list[str] = []
        real_store_close = SqliteEngravaCore.close
        real_connection_close = aiosqlite.Connection.close

        async def _tracking_store_close(self: SqliteEngravaCore) -> None:
            order.append("store")
            await real_store_close(self)

        async def _tracking_connection_close(self: aiosqlite.Connection) -> None:
            order.append("connection")
            await real_connection_close(self)

        monkeypatch.setattr(SqliteEngravaCore, "close", _tracking_store_close)
        monkeypatch.setattr(aiosqlite.Connection, "close", _tracking_connection_close)

        resolved = await resolve_store()
        await resolved.aclose()

        assert order == ["store", "connection"]


class TestResolvedStoreBehaviour:
    """Real behaviour observed through the store the server actually resolves."""

    async def test_referential_integrity_is_enforced_on_the_resolved_store(
        self, bare_db_env: None
    ) -> None:
        # Settings alone are not the guarantee: this reaches real behaviour
        # through resolve_store rather than a hand-built store, so foreign-key
        # enforcement is proven on the path users run. Verified failable — with
        # enforcement genuinely off, SQLite accepts the dangling edge and no
        # error is raised. That makes this the guard against the realistic
        # regression: the upstream library ceasing to enable enforcement.
        resolved = await resolve_store()
        try:
            created = await store_thought_impl(
                resolved.store,
                essence="seam source thought",
                content="a thought to link from",
            )
            with pytest.raises(ReferentialIntegrityError):
                await link_thoughts_impl(
                    resolved.store,
                    created["thought"]["thought_id"],
                    "no-such-thought",
                    EdgeType.ASSOCIATED,
                )
        finally:
            await resolved.aclose()


class TestEntryPointParity:
    """The yaml and bare-database entry points cannot silently drift apart."""

    async def test_config_path_matches_bare_path_concurrency_settings(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # Resolve once through each entry point and compare the resulting
        # connection settings. A change to either path that is not mirrored in
        # the other fails here.
        pragmas = ("busy_timeout", "journal_mode", "foreign_keys", "synchronous")

        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "bare.sqlite"))
        bare = await _resolve_capturing_connection(monkeypatch)
        try:
            bare_settings = {name: await _read_pragma(bare.connection, name) for name in pragmas}
        finally:
            await bare.resolved.aclose()

        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(
            f"database:\n  path: {tmp_path / 'from-yaml.sqlite'}\n",
            encoding="utf-8",
        )
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
        from_yaml = await _resolve_capturing_connection(monkeypatch)
        try:
            yaml_settings = {
                name: await _read_pragma(from_yaml.connection, name) for name in pragmas
            }
        finally:
            await from_yaml.resolved.aclose()

        assert bare_settings == yaml_settings
        # And the shared values are the intended ones, so the two paths cannot
        # agree on a wrong setting and still pass.
        assert bare_settings == {
            "busy_timeout": EXPECTED_BUSY_TIMEOUT_MS,
            "journal_mode": EXPECTED_JOURNAL_MODE,
            "foreign_keys": FOREIGN_KEYS_ON,
            "synchronous": SYNCHRONOUS_NORMAL,
        }

    async def test_yaml_path_enforces_foreign_keys_behaviourally(
        self, yaml_config_env: None
    ) -> None:
        # The behavioural counterpart on the yaml entry point.
        resolved = await resolve_store()
        try:
            created = await store_thought_impl(
                resolved.store,
                essence="yaml seam source",
                content="a thought to link from",
            )
            with pytest.raises(ReferentialIntegrityError):
                await link_thoughts_impl(
                    resolved.store,
                    created["thought"]["thought_id"],
                    "no-such-thought",
                    EdgeType.ASSOCIATED,
                )
        finally:
            await resolved.aclose()

    async def test_search_policy_matches_across_entry_points(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # The parity the bare path's docstring claims, against the closest
        # counterpart the two entry points have: a yaml declaring nothing but a
        # database path. Both then rank the same corpus identically, scores
        # included, with and without recency_now. A yaml that also declared an
        # embedding provider or a vector backend could rank differently for
        # reasons unrelated to the search policy, so it is not the control here.
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "bare-policy.sqlite"))
        bare = await resolve_store()
        try:
            await seed_recency_corpus(bare.store)
            bare_control = await search_memory_impl(bare.store, RECENCY_QUERY)
            bare_ranked = await search_memory_impl(
                bare.store, RECENCY_QUERY, recency_now=RECENCY_NOW
            )
        finally:
            await bare.aclose()

        config_file = tmp_path / "engrava.yaml"
        config_file.write_text(
            f"database:\n  path: {tmp_path / 'yaml-policy.sqlite'}\n",
            encoding="utf-8",
        )
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_file))
        from_yaml = await resolve_store()
        try:
            await seed_recency_corpus(from_yaml.store)
            yaml_control = await search_memory_impl(from_yaml.store, RECENCY_QUERY)
            yaml_ranked = await search_memory_impl(
                from_yaml.store, RECENCY_QUERY, recency_now=RECENCY_NOW
            )
        finally:
            await from_yaml.aclose()

        assert bare_control == yaml_control
        assert bare_ranked == yaml_ranked
        # And the shared behaviour is the intended one, so the two paths cannot
        # agree on recency being inert and still pass.
        assert "recency" in bare_ranked["backends_used"]


class TestBareDatabaseSearchPolicy:
    """The bare-database launch runs under engrava's default search policy."""

    async def test_recency_now_reorders_on_the_bare_database_launch(
        self, bare_db_env: None
    ) -> None:
        # The defect this guards: with a store built without a SearchConfig the
        # recency fusion weight resolves to 0.0, so recency_now is accepted,
        # reported as success, and changes nothing. Driven through
        # resolve_store, so it observes the launch users quick-start with.
        resolved = await resolve_store()
        try:
            await seed_recency_corpus(resolved.store)

            # Control first, and it is load-bearing: it establishes that the
            # corpus carries no latent ordering that would produce the ranked
            # order below on its own. Stated relationally — the exact order the
            # ranker gives tied scores is engrava's business, not this test's.
            control = await search_memory_impl(resolved.store, RECENCY_QUERY)
            assert "recency" not in control["backends_used"]
            control_order = [entry["thought_id"] for entry in control["results"]]
            assert sorted(control_order) == sorted(RECENCY_THOUGHT_IDS)
            assert len({entry["score"] for entry in control["results"]}) == 1
            assert control_order != RECENCY_EXPECTED_ORDER

            ranked = await search_memory_impl(
                resolved.store, RECENCY_QUERY, recency_now=RECENCY_NOW
            )
            assert "recency" in ranked["backends_used"]
            assert [entry["thought_id"] for entry in ranked["results"]] == RECENCY_EXPECTED_ORDER
        finally:
            await resolved.aclose()

    async def test_a_search_without_recency_now_is_unaffected_by_the_policy(
        self, bare_db_env: None, tmp_path: Path
    ) -> None:
        # Giving the bare launch a default SearchConfig must not move a
        # search that does not ask for recency.
        #
        # For that to mean anything, exactly one thing may differ between the
        # two arms. The control is therefore a store with the same kind of
        # file-backed database, the same pragmas, the same schema and the same
        # corpus, that differs only in having no search config.
        #
        # The comparison is on the full unrounded scores, not rounded ones, so
        # sub-precision drift cannot hide in it.
        resolved = await resolve_store()
        try:
            await seed_recency_corpus(resolved.store)
            with_policy = await search_memory_impl(resolved.store, RECENCY_QUERY)
        finally:
            await resolved.aclose()

        connection, without_policy_store = await _hand_built_store(
            tmp_path / "without-policy.sqlite", search_config=None
        )
        try:
            await seed_recency_corpus(without_policy_store)
            without_policy = await search_memory_impl(without_policy_store, RECENCY_QUERY)
        finally:
            await connection.close()

        assert with_policy["results"] == without_policy["results"]
        assert with_policy["backends_used"] == without_policy["backends_used"]
        assert "recency" not in with_policy["backends_used"]


async def _hand_built_store(
    path: Path, *, search_config: SearchConfig | None
) -> tuple[aiosqlite.Connection, SqliteEngravaCore]:
    """Build a store on an explicitly configured connection, as the reference settings.

    The connection gets WAL, foreign keys, a 5000 ms ``busy_timeout`` and
    ``synchronous=NORMAL``, the ``aiosqlite.Row`` row factory, the given search config
    and the core schema.  These are the settings the bare-database route is asserted
    to apply.

    Args:
        path: The database file to create.
        search_config: The search config to hand the store, or ``None`` for none.

    Returns:
        The open connection and the store built over it.

    """
    connection = await aiosqlite.connect(str(path))
    await connection.execute("PRAGMA journal_mode=WAL")
    await connection.execute("PRAGMA foreign_keys=ON")
    await connection.execute(f"PRAGMA busy_timeout={EXPECTED_BUSY_TIMEOUT_MS}")
    await connection.execute("PRAGMA synchronous=NORMAL")
    connection.row_factory = aiosqlite.Row
    store = SqliteEngravaCore(connection, search_config=search_config)
    await store.ensure_schema()
    return connection, store


class TestOpenerSettingsMatchTheHandBuiltRoute:
    """The read-write bare route applies the reference settings of ``_hand_built_store``."""

    async def test_connection_settings_and_ranking_match(
        self, monkeypatch: pytest.MonkeyPatch, bare_db_env: None, tmp_path: Path
    ) -> None:
        pragmas = ("busy_timeout", "journal_mode", "foreign_keys", "synchronous")
        captured = await _resolve_capturing_connection(monkeypatch)
        try:
            opened_settings = {
                name: await _read_pragma(captured.connection, name) for name in pragmas
            }
            row_factory = captured.connection.row_factory
            await seed_recency_corpus(captured.resolved.store)
            opened_control = await search_memory_impl(captured.resolved.store, RECENCY_QUERY)
            opened_ranked = await search_memory_impl(
                captured.resolved.store, RECENCY_QUERY, recency_now=RECENCY_NOW
            )
        finally:
            await captured.resolved.aclose()

        connection, reference = await _hand_built_store(
            tmp_path / "reference.sqlite", search_config=SearchConfig()
        )
        try:
            reference_settings = {name: await _read_pragma(connection, name) for name in pragmas}
            await seed_recency_corpus(reference)
            reference_control = await search_memory_impl(reference, RECENCY_QUERY)
            reference_ranked = await search_memory_impl(
                reference, RECENCY_QUERY, recency_now=RECENCY_NOW
            )
            reference_row_factory = connection.row_factory
        finally:
            await connection.close()

        assert opened_settings == reference_settings
        assert row_factory is reference_row_factory
        assert opened_control == reference_control
        assert opened_ranked == reference_ranked
        # And the settings are the intended ones, so the two cannot agree on a
        # wrong setting and still pass.
        assert opened_settings["journal_mode"] == EXPECTED_JOURNAL_MODE
        assert "recency" in opened_ranked["backends_used"]
