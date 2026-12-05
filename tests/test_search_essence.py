"""``search_memory`` hits carry the essence, and ``include_archived`` widens the window.

The tests that call ``search_memory`` drive the registered tool over an in-process MCP
connection, with two exceptions.  The cases about exits that are not an ``Exception`` call
the registered tool through ``MCPServer.call_tool``, which runs its handler and its
``_tool_errors`` boundary but skips the client transport, because a client call would not
let such an exit out.  Two quarantine cases call ``search_memory_impl`` directly.  The
structural checks of the store surfaces inspect the classes directly and start no server.

* **Shape.**  Each hit is ``{"thought_id", "score", "essence"}``; ordering, ids and
  scores are those of the ranking call itself.
* **Access counting.**  No record read the tool makes stages an access, in either mode.
* **``include_archived``.**  A strict boolean, default false, never a filter criterion.
* **Failure handling.**  A hit whose record cannot be read gets a null essence, with or
  without filters, because every filter runs inside the search and no record is needed to
  decide a match.
"""

from __future__ import annotations

import asyncio
import datetime
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import aiosqlite
import pytest
from engrava import (
    ConnectionQuarantinedError,
    DefaultEngravaHooks,
    HybridSearchResult,
    LifecycleStatus,
    ReadOnlyEngrava,
    SqliteEngravaCore,
    ThoughtRecord,
)
from mcp.server.mcpserver import MCPServer

from engrava_mcp.provider import StoreProvider
from engrava_mcp.read_only import ReadOnlyMcpStore
from engrava_mcp.registration import register_tools
from engrava_mcp.server import SERVER_NAME, search_memory_impl
from tests.conftest import make_thought
from tests.inprocess_client import connect_client
from tests.test_errors import _client_for, _error_text

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from mcp import Client
    from mcp.types import CallToolResult

#: The three seeded thoughts: id, essence, content, all sharing the query word "notes".
SEEDS = (
    ("t-a", "Alpha essence notes", "Alpha content about notes."),
    ("t-b", "Beta essence notes", "Beta content about notes."),
    ("t-c", "Gamma essence notes", "Gamma content about notes."),
)
FROZEN = datetime.datetime(2031, 1, 2, 3, 4, 5, tzinfo=datetime.UTC)


class _Hooks(DefaultEngravaHooks):
    """Hooks whose ``on_retrieve`` runs a test-supplied coroutine."""

    def __init__(self) -> None:
        self.on_retrieve_behaviour: Callable[[ThoughtRecord], Awaitable[None]] | None = None
        self.calls: list[str] = []

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Record the call, run the behaviour, and return the thought unchanged."""
        self.calls.append(thought.thought_id)
        if self.on_retrieve_behaviour is not None:
            await self.on_retrieve_behaviour(thought)
        return thought


class _Store(SqliteEngravaCore):
    """A store whose ranking order can be fixed and which can act right after ranking."""

    order: list[str] | None = None
    after_rank: Callable[[], Awaitable[None]] | None = None

    async def search_hybrid(
        self,
        *args: Any,  # noqa: ANN401 -- forwards engrava's long signature untouched
        **kwargs: Any,  # noqa: ANN401 -- same
    ) -> HybridSearchResult:
        """Rank as usual, then fix the order and run the after-ranking action."""
        ranked = await super().search_hybrid(*args, **kwargs)
        if self.order is not None:
            scores = dict(ranked.results)
            ranked = HybridSearchResult(
                results=[(thought_id, scores[thought_id]) for thought_id in self.order],
                backends_used=ranked.backends_used,
            )
        if self.after_rank is not None:
            await self.after_rank()
        return ranked


@asynccontextmanager
async def _open(
    *, tracking: bool = False, hooks: _Hooks | None = None
) -> AsyncIterator[tuple[_Store, _Hooks]]:
    """Yield a seeded store and the hooks it runs, closed on exit."""
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    await connection.execute("PRAGMA foreign_keys=ON")
    used = hooks or _Hooks()
    store = _Store(connection, hooks=used, access_tracking_enabled=tracking)
    await store.ensure_schema()
    for thought_id, essence, content in SEEDS:
        await store.create_thought(make_thought(thought_id, essence=essence, content=content))
    try:
        yield store, used
    finally:
        await connection.close()


@asynccontextmanager
async def _read_only_client(store: SqliteEngravaCore) -> AsyncIterator[Client]:
    """Connect a client to a read-only server over a view of ``store``."""
    server = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set_read_only(ReadOnlyEngrava(store))
    register_tools(server, provider, read_only=True)
    async with connect_client(server) as client:
        yield client


def _hits(result: CallToolResult) -> list[dict[str, Any]]:
    """Return the ``results`` list of a successful search call."""
    assert result.is_error is False, result.content
    assert result.structured_content is not None
    hits: list[dict[str, Any]] = result.structured_content["results"]
    return hits


async def _search(store: SqliteEngravaCore, **arguments: object) -> CallToolResult:
    """Call ``search_memory`` for the word the seeds share, over a read-write server."""
    async with _client_for(store) as client:
        return await client.call_tool("search_memory", {"query_text": "notes", **arguments})


async def _call_registered(store: SqliteEngravaCore, **arguments: object) -> object:
    """Call the registered ``search_memory`` tool in-process, below the MCP transport.

    ``MCPServer.call_tool`` runs the tool through its real handler and ``_tool_errors``
    wrapper, but unlike a client call it lets an exit that is not an ``Exception``
    leave, so a test can see whether the tool boundary lets it through.
    """
    server = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    return await server.call_tool("search_memory", {"query_text": "notes", **arguments})


async def _damage(store: SqliteEngravaCore, thought_id: str, column_set: str) -> None:
    """Overwrite columns of one stored row, underneath the store's own checks."""
    await store._db.execute(f"UPDATE thought SET {column_set} WHERE thought_id = ?", (thought_id,))  # noqa: S608
    await store._db.commit()


async def _access_rows(store: SqliteEngravaCore) -> dict[str, tuple[int, str | None]]:
    """Flush the access buffer and read ``(access_count, last_accessed_at)`` per thought."""
    await store.flush_access_buffer()
    rows = await store._db.execute_fetchall(
        "SELECT thought_id, access_count, last_accessed_at FROM thought ORDER BY thought_id"
    )
    return {str(row[0]): (int(row[1]), row[2]) for row in rows}


@pytest.fixture
def frozen_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the clock the store stamps accesses with."""
    import engrava.infrastructure.sqlite.engrava_core as core

    class _Fixed(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> _Fixed:
            return cls.fromtimestamp(FROZEN.timestamp(), tz or datetime.UTC)

    shim = SimpleNamespace(**vars(datetime))
    shim.datetime = _Fixed
    monkeypatch.setattr(core, "datetime", shim)


class TestEachHitCarriesTheEssence:
    """The field, its value, and that nothing else about the hits moved."""

    async def test_every_hit_has_the_essence_get_thought_returns(self) -> None:
        async with _open() as (store, _hooks):
            hits = _hits(await _search(store))
            expected = {}
            for thought_id, _essence, _content in SEEDS:
                record = await store.get_thought(thought_id)
                assert record is not None
                expected[thought_id] = record.essence
        assert {hit["thought_id"] for hit in hits} == {"t-a", "t-b", "t-c"}
        assert {hit["thought_id"]: hit["essence"] for hit in hits} == expected
        assert expected["t-b"] == "Beta essence notes"

    async def test_ids_scores_and_order_are_those_of_the_ranking_call(self) -> None:
        async with _open() as (store, _hooks):
            ranked = await store.search_hybrid("notes", top_k=10, include_reflections=True)
            hits = _hits(await _search(store))
        assert [(hit["thought_id"], hit["score"]) for hit in hits] == ranked.results
        assert all(set(hit) == {"thought_id", "score", "essence"} for hit in hits)

    async def test_a_fixed_ranking_order_is_kept_with_a_filter_too(self) -> None:
        async with _open() as (store, _hooks):
            store.order = ["t-c", "t-a", "t-b"]
            plain = _hits(await _search(store))
            filtered = _hits(await _search(store, lifecycle_status="ACTIVE"))
        assert [hit["thought_id"] for hit in plain] == ["t-c", "t-a", "t-b"]
        assert filtered == plain

    async def test_the_same_hits_come_over_the_read_only_server(self) -> None:
        async with _open() as (store, _hooks), _read_only_client(store) as client:
            result = await client.call_tool("search_memory", {"query_text": "notes"})
        assert {hit["thought_id"]: hit["essence"] for hit in _hits(result)} == {
            thought_id: essence for thought_id, essence, _content in SEEDS
        }

    async def test_no_hit_means_no_record_read(self) -> None:
        async with _open() as (store, hooks):
            hits = _hits(await _search(store, query_text="zzzunmatched"))
        assert hits == []
        assert hooks.calls == []


class TestNoRecordReadStagesAnAccess:
    """Access counts after the tool equal those after the ranking call alone.

    The last test inspects the read-only store surfaces directly instead of calling the tool.
    """

    CASES = (
        pytest.param({}, {}, id="unfiltered"),
        pytest.param({"priority": "P2"}, {"priority": "P2"}, id="filtered"),
        pytest.param(
            {"lifecycle_status": "ARCHIVED"},
            {"include_archived": True, "lifecycle_status": "ARCHIVED"},
            id="lifecycle-archived",
        ),
        pytest.param({"include_archived": True}, {"include_archived": True}, id="include-archived"),
        pytest.param(
            {"include_archived": True, "thought_type": "BELIEF"},
            {"include_archived": True, "thought_type": "BELIEF"},
            id="include-archived-filtered",
        ),
    )

    @pytest.mark.usefixtures("frozen_clock")
    @pytest.mark.parametrize(("arguments", "ranking_arguments"), CASES)
    async def test_read_write_mode(
        self, arguments: dict[str, Any], ranking_arguments: dict[str, Any]
    ) -> None:
        async with _open(tracking=True) as (via_tool, _hooks):
            await via_tool.update_thought("t-b", lifecycle_status=LifecycleStatus.ARCHIVED)
            await _search(via_tool, **arguments)
            after_tool = await _access_rows(via_tool)
        async with _open(tracking=True) as (ranking_only, _hooks):
            await ranking_only.update_thought("t-b", lifecycle_status=LifecycleStatus.ARCHIVED)
            await ranking_only.search_hybrid(
                "notes", top_k=10, include_reflections=True, **ranking_arguments
            )
            after_ranking = await _access_rows(ranking_only)
        assert after_tool == after_ranking
        assert any(count for count, _stamp in after_ranking.values()), "ranking must count"

    @pytest.mark.parametrize(
        "arguments",
        [
            pytest.param({}, id="unfiltered"),
            pytest.param({"priority": "P2"}, id="filtered"),
            pytest.param({"lifecycle_status": "ARCHIVED"}, id="lifecycle-archived"),
            pytest.param({"include_archived": True}, id="include-archived"),
        ],
    )
    async def test_read_only_mode_stages_nothing(self, arguments: dict[str, Any]) -> None:
        async with _open(tracking=True) as (store, _hooks):
            await store.update_thought("t-b", lifecycle_status=LifecycleStatus.ARCHIVED)
            async with _read_only_client(store) as client:
                result = await client.call_tool(
                    "search_memory", {"query_text": "notes", **arguments}
                )
            assert result.is_error is False
            after = await _access_rows(store)
        assert {count for count, _stamp in after.values()} == {0}

    def test_the_read_only_surface_gains_get_thoughts_but_not_suppression(self) -> None:
        assert hasattr(ReadOnlyMcpStore, "get_thoughts")
        assert not hasattr(ReadOnlyMcpStore, "suppress_access_tracking")
        assert not hasattr(ReadOnlyEngrava, "suppress_access_tracking")


class TestIncludeArchived:
    """A strict boolean that admits archived thoughts and is never a filter."""

    async def test_the_schema_publishes_a_boolean_defaulting_to_false(self) -> None:
        async with _open() as (store, _hooks), _client_for(store) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        prop = tools["search_memory"].input_schema["properties"]["include_archived"]
        assert prop["type"] == "boolean"
        assert prop["default"] is False

    @pytest.mark.parametrize("value", ["true", 1, 0, "false", None])
    async def test_a_value_that_is_not_a_boolean_is_refused(self, value: object) -> None:
        async with _open() as (store, _hooks):
            result = await _search(store, include_archived=value)
            assert result.is_error is True
            assert await store.get_thought("t-a") is not None

    @pytest.mark.parametrize("filters", [{}, {"priority": "P2"}, {"thought_type": "BELIEF"}])
    async def test_true_returns_archived_matches_with_and_without_other_filters(
        self, filters: dict[str, Any]
    ) -> None:
        async with _open() as (store, _hooks):
            await store.update_thought("t-b", lifecycle_status=LifecycleStatus.ARCHIVED)
            hits = _hits(await _search(store, include_archived=True, **filters))
        assert {hit["thought_id"] for hit in hits} == {"t-a", "t-b", "t-c"}

    @pytest.mark.parametrize("arguments", [{}, {"include_archived": False}])
    async def test_false_and_the_default_exclude_archived(self, arguments: dict[str, Any]) -> None:
        async with _open() as (store, _hooks):
            await store.update_thought("t-b", lifecycle_status=LifecycleStatus.ARCHIVED)
            hits = _hits(await _search(store, **arguments))
        assert {hit["thought_id"] for hit in hits} == {"t-a", "t-c"}

    @pytest.mark.parametrize("flag", [False, True])
    async def test_the_archived_lifecycle_filter_still_returns_archived_matches(
        self, flag: bool
    ) -> None:
        async with _open() as (store, _hooks):
            await store.update_thought("t-b", lifecycle_status=LifecycleStatus.ARCHIVED)
            result = await _search(store, lifecycle_status="ARCHIVED", include_archived=flag)
        assert [hit["thought_id"] for hit in _hits(result)] == ["t-b"]

    async def test_it_never_appears_in_the_filter_criteria(self) -> None:
        async with _open() as (store, _hooks):
            result = await _search(store, include_archived=True, priority="P2")
        assert result.structured_content is not None
        assert result.structured_content["filtered"]["criteria"] == {"priority": "P2"}
        async with _open() as (store, _hooks):
            plain = await _search(store, include_archived=True)
        assert plain.structured_content is not None
        assert "filtered" not in plain.structured_content


class TestTheDescription:
    """The tool description states the new field and parameter."""

    async def test_it_states_the_essence_the_meaning_of_null_and_the_parameter(self) -> None:
        async with _open() as (store, _hooks), _client_for(store) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        description = tools["search_memory"].description or ""
        assert "essence" in description
        assert "null when the thought was deleted after ranking" in description
        assert "include_archived=true" in description
        assert "set lifecycle_status=ARCHIVED to search them instead" in description


class TestAHookOnOneHitDoesNotChangeWhatAnotherWasReadAs:
    """The batch reads every row before any hook runs."""

    async def test_a_hook_that_deletes_another_hit_leaves_it_in_a_filtered_search(self) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):
            store.order = ["t-a", "t-b"]
            fired: list[str] = []

            async def delete_the_other(thought: ThoughtRecord) -> None:
                if fired:
                    return
                fired.append(thought.thought_id)
                await store.delete_thought("t-b")

            hooks.on_retrieve_behaviour = delete_the_other
            result = await _search(store, priority="P2")
            assert await store.get_thought("t-b") is None
        assert fired == ["t-a"]
        assert [(hit["thought_id"], hit["essence"]) for hit in _hits(result)] == [
            ("t-a", "Alpha essence notes"),
            ("t-b", "Beta essence notes"),
        ]
        assert result.structured_content is not None
        assert result.structured_content["filtered"] == {"criteria": {"priority": "P2"}}


def _quarantine() -> ConnectionQuarantinedError:
    return ConnectionQuarantinedError("a test hook broke the connection")


class TestAnEmptyWindowStillReadsThroughTheBatch:
    """A quarantined connection is reported even when the ranking returned no hit."""

    @pytest.mark.parametrize("arguments", [{}, {"priority": "P2"}], ids=["unfiltered", "filtered"])
    async def test_quarantine_after_an_empty_ranking_fails_the_call(
        self, arguments: dict[str, Any]
    ) -> None:
        async with _open() as (store, _hooks):

            async def quarantine() -> None:
                store._connection_quarantined = True
                store._quarantine_reason = "broken after ranking"

            store.after_rank = quarantine
            result = await _search(store, query_text="zzzunmatched", **arguments)
        assert result.is_error is True
        assert "unusable" in _error_text(result.content)


class TestUnfilteredReadFailures:
    """A hit whose record cannot be read has a null essence; the others keep theirs."""

    @staticmethod
    def _essences(result: CallToolResult) -> dict[str, str | None]:
        return {hit["thought_id"]: hit["essence"] for hit in _hits(result)}

    async def test_a_hit_deleted_between_ranking_and_the_read(self) -> None:
        async with _open() as (store, _hooks):

            async def delete_b() -> None:
                await store.delete_thought("t-b")

            store.after_rank = delete_b
            result = await _search(store)
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }

    async def test_a_damaged_metadata_json(self) -> None:
        async with _open() as (store, _hooks):
            await _damage(store, "t-b", "metadata_json = X'FF' || CAST('zz' AS BLOB)")
            result = await _search(store)
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }

    async def test_an_empty_stored_essence(self) -> None:
        async with _open() as (store, _hooks):
            await _damage(store, "t-b", "essence = ''")
            result = await _search(store)
        assert self._essences(result)["t-a"] == "Alpha essence notes"
        assert self._essences(result)["t-b"] is None
        assert self._essences(result)["t-c"] == "Gamma essence notes"

    async def test_an_unknown_stored_thought_type(self) -> None:
        async with _open() as (store, _hooks):
            await _damage(store, "t-b", "thought_type = 'NOT_A_TYPE'")
            result = await _search(store)
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }

    async def test_a_raising_hook(self) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):

            async def boom(thought: ThoughtRecord) -> None:
                if thought.thought_id == "t-b":
                    msg = "hook failed"
                    raise RuntimeError(msg)

            hooks.on_retrieve_behaviour = boom
            result = await _search(store)
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }

    async def test_the_fallback_reads_stage_no_access(self) -> None:
        hooks = _Hooks()
        async with _open(tracking=True, hooks=hooks) as (store, _hooks):
            await _damage(store, "t-b", "metadata_json = X'FF' || CAST('zz' AS BLOB)")
            ranked = await store.search_hybrid("notes", top_k=10, include_reflections=True)
            expected = await _access_rows(store)
            await store._db.execute("UPDATE thought SET access_count = 0")
            await store._db.commit()
            result = await _search(store)
            assert self._essences(result)["t-a"] == "Alpha essence notes"
            after = await _access_rows(store)
        assert {thought_id for thought_id, _score in ranked.results} == {"t-a", "t-b", "t-c"}
        assert {key: count for key, (count, _stamp) in after.items()} == {
            key: count for key, (count, _stamp) in expected.items()
        }

    async def test_a_quarantined_connection_from_the_batch_fails_the_call(self) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):

            async def quarantine(_thought: ThoughtRecord) -> None:
                raise _quarantine()

            hooks.on_retrieve_behaviour = quarantine
            with pytest.raises(ConnectionQuarantinedError):
                await search_memory_impl(store, "notes")
            result = await _search(store)
        assert result.is_error is True
        assert "unusable" in _error_text(result.content)

    async def test_a_quarantined_connection_from_a_fallback_read_fails_the_call(self) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):

            async def first_ordinary_then_quarantine(_thought: ThoughtRecord) -> None:
                if len(hooks.calls) == 1:
                    msg = "batch failed"
                    raise RuntimeError(msg)
                raise _quarantine()

            hooks.on_retrieve_behaviour = first_ordinary_then_quarantine
            with pytest.raises(ConnectionQuarantinedError):
                await search_memory_impl(store, "notes")

    @pytest.mark.parametrize("exit_", [asyncio.CancelledError, SystemExit, KeyboardInterrupt])
    async def test_an_exit_that_is_not_an_exception_escapes_the_batch(
        self, exit_: type[BaseException]
    ) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):

            async def leave_once(_thought: ThoughtRecord) -> None:
                # Only the batch's first hook call leaves, so a re-read one id at a
                # time would succeed: the exit must not be caught and retried.
                if len(hooks.calls) == 1:
                    raise exit_

            hooks.on_retrieve_behaviour = leave_once
            with pytest.raises(exit_):
                await _call_registered(store)
            assert len(hooks.calls) == 1

    @pytest.mark.parametrize("exit_", [asyncio.CancelledError, SystemExit, KeyboardInterrupt])
    async def test_an_exit_that_is_not_an_exception_escapes_a_fallback_read(
        self, exit_: type[BaseException]
    ) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):

            async def ordinary_then_leave(_thought: ThoughtRecord) -> None:
                if len(hooks.calls) == 1:
                    msg = "batch failed"
                    raise RuntimeError(msg)
                raise exit_

            hooks.on_retrieve_behaviour = ordinary_then_leave
            with pytest.raises(exit_):
                await _call_registered(store)


class TestFilteredReadFailures:
    """A filtered search follows the unfiltered rule for a record that cannot be read.

    No record is needed to decide whether a hit matches, since the filters ran inside the
    search.  When the batch read fails the window is read again one id at a time, and a hit
    gets a null essence only when its own read fails or finds no record.
    """

    @staticmethod
    def _essences(result: CallToolResult) -> dict[str, str | None]:
        return {hit["thought_id"]: hit["essence"] for hit in _hits(result)}

    async def test_a_hit_deleted_between_ranking_and_the_read_stays_with_a_null_essence(
        self,
    ) -> None:
        async with _open() as (store, _hooks):

            async def delete_b() -> None:
                await store.delete_thought("t-b")

            store.after_rank = delete_b
            result = await _search(store, priority="P2")
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }
        assert result.structured_content is not None
        assert result.structured_content["filtered"] == {"criteria": {"priority": "P2"}}

    async def test_a_damaged_record_gives_that_hit_a_null_essence(self) -> None:
        async with _open() as (store, _hooks):
            await _damage(store, "t-b", "metadata_json = X'FF' || CAST('zz' AS BLOB)")
            result = await _search(store, priority="P2")
        assert result.is_error is False
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }

    async def test_a_hit_an_earlier_hook_repaired_gets_its_repaired_essence(self) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):
            store.order = ["t-a", "t-b", "t-c"]
            await _damage(store, "t-b", "metadata_json = X'FF' || CAST('zz' AS BLOB)")

            async def repair_b(thought: ThoughtRecord) -> None:
                if thought.thought_id == "t-a":
                    await _damage(store, "t-b", "metadata_json = '{}'")

            hooks.on_retrieve_behaviour = repair_b
            result = await _search(store, priority="P2")
        # The batch read failed on the damaged row before any hook ran, then each id was
        # read on its own, in ranking order: the first hook repaired the second row.
        assert hooks.calls == ["t-a", "t-b", "t-c"]
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": "Beta essence notes",
            "t-c": "Gamma essence notes",
        }

    async def test_a_raising_hook_gives_that_hit_a_null_essence(self) -> None:
        hooks = _Hooks()
        async with _open(hooks=hooks) as (store, _hooks):

            async def boom(thought: ThoughtRecord) -> None:
                if thought.thought_id == "t-b":
                    msg = "hook failed"
                    raise RuntimeError(msg)

            hooks.on_retrieve_behaviour = boom
            result = await _search(store, priority="P2")
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }

    async def test_an_empty_stored_essence_gives_that_hit_a_null_essence(self) -> None:
        async with _open() as (store, _hooks):
            await _damage(store, "t-b", "essence = ''")
            result = await _search(store, priority="P2")
        assert self._essences(result) == {
            "t-a": "Alpha essence notes",
            "t-b": None,
            "t-c": "Gamma essence notes",
        }

    async def test_the_fallback_reads_of_a_filtered_search_stage_no_access(self) -> None:
        hooks = _Hooks()
        async with _open(tracking=True, hooks=hooks) as (store, _hooks):
            await _damage(store, "t-b", "metadata_json = X'FF' || CAST('zz' AS BLOB)")
            ranked = await store.search_hybrid(
                "notes", top_k=10, include_reflections=True, priority="P2"
            )
            expected = await _access_rows(store)
            await store._db.execute("UPDATE thought SET access_count = 0")
            await store._db.commit()
            result = await _search(store, priority="P2")
            assert self._essences(result)["t-a"] == "Alpha essence notes"
            after = await _access_rows(store)
        assert {thought_id for thought_id, _score in ranked.results} == {"t-a", "t-b", "t-c"}
        assert {key: count for key, (count, _stamp) in after.items()} == {
            key: count for key, (count, _stamp) in expected.items()
        }
