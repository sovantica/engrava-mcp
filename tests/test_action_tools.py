"""``store_action``, ``get_actions`` and ``update_action`` keep action records on a thought.

What these tests pin, over the wire unless a test says otherwise:

* the three tools' annotations, schemas and descriptions, and which of them register in each
  mode (``get_actions`` in both, the two writers only outside read-only mode), with no
  ``delete_action``;
* ``store_action``: every field of the record comes back, the defaults, a generated UUID4 id,
  and the two refusals of the database (a taken ``action_id`` and an unknown
  ``source_thought_id``), each worded by the tool, creating nothing, on both store routes;
* ``get_actions``: every page size and offset against ``sorted(ids)[offset:offset + limit]``,
  pages that partition the set, empty pages, and the read-only mode;
* ``update_action``: every pair of statuses against the state machine written out below, a
  call with neither field refused before the store is called, an identical repeat that
  changes nothing, and the messages for an unknown action, a lost concurrency guard and a
  busy store;
* a lock timeout in each write tool names ``get_actions`` as the reader;
* the surface stays clear of the vocabulary this base does not offer.
"""

from __future__ import annotations

import contextlib
import re
import sqlite3
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

import aiosqlite
import pytest
from engrava import (
    ActionNotFoundError,
    ActionRecord,
    ActionStatus,
    ActionType,
    InvalidTransitionError,
    SqliteEngravaCore,
    StaleDataError,
    VerificationStatus,
    WriteContentionError,
    WriteLockTimeoutError,
)
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.errors import (
    _STORE_ACTION_BUSY_MESSAGE,
    OutOfRangeBoundError,
    _action_id_collision_message,
    _damaged_record_message,
    _invalid_transition_message,
    _lock_timeout_message,
    _source_thought_missing_message,
    _stale_data_message,
    _tool_errors,
)
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import _WRITE_IDEMPOTENT, register_tools
from engrava_mcp.server import READ_ONLY_ENV_VAR, SERVER_NAME
from engrava_mcp.tools.actions import (
    _NOTHING_TO_UPDATE_MESSAGE,
    get_actions_impl,
    store_action_impl,
)
from tests.conftest import make_thought
from tests.inprocess_client import connect_client
from tests.schema_sweep import client_for, derive_cases

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp import Client

README = Path(__file__).parent.parent / "README.md"

#: The tools this module is about.
ACTION_TOOLS = ("store_action", "get_actions", "update_action")

#: The two ways the server is pointed at a database.
ROUTES = ["bare", "config"]

#: The thought the actions below belong to, in the file databases.
THOUGHT = "source-thought"

#: The arguments of a valid ``store_action`` call on ``thought-alpha`` of the seeded store.
ALPHA_ACTION: dict[str, Any] = {
    "source_thought_id": "thought-alpha",
    "action_type": "TOOL_CALL",
    "intent": "Grind the beans",
}

#: The action state machine and the verification values, written out from the contract
#: and not read back from engrava, so the two can disagree.
STATUSES = ["PLANNED", "EXECUTING", "CONFIRMED", "FAILED", "BLOCKED"]
VERIFICATIONS = ["PENDING", "CONFIRMED", "PARTIAL", "FAILED", "UNVERIFIABLE"]
LEGAL_MOVES = {
    ("PLANNED", "EXECUTING"),
    ("PLANNED", "BLOCKED"),
    ("EXECUTING", "CONFIRMED"),
    ("EXECUTING", "FAILED"),
    ("BLOCKED", "PLANNED"),
}
ALLOWED_FROM = {
    "PLANNED": "BLOCKED, EXECUTING",
    "EXECUTING": "CONFIRMED, FAILED",
    "BLOCKED": "PLANNED",
}

#: Words this surface must not use, compared case-insensitively as substrings.
RESERVED_WORDS = (
    "rbac",
    "role",
    "permission",
    "attest",
    "audit",
    "compliance",
    "export",
    "history",
    "retention",
)


def _text(result: Any) -> str:  # noqa: ANN401 -- a call result, only its text block is read
    """Return the text of a result's first block."""
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


async def _ok(client: Client, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call a tool, require success, and return its structured content."""
    result = await client.call_tool(tool, arguments)
    assert not result.is_error, _text(result)
    assert result.structured_content is not None
    return result.structured_content


async def _refused(client: Client, tool: str, arguments: dict[str, Any]) -> str:
    """Call a tool, require an error result, and return the client's whole text."""
    result = await client.call_tool(tool, arguments)
    assert result.is_error, result.structured_content
    return _text(result)


@contextlib.asynccontextmanager
async def _client_for(store: SqliteEngravaCore) -> AsyncIterator[Client]:
    """Connect a client whose tools read and write through ``store``."""
    server: MCPServer = MCPServer(SERVER_NAME)
    provider = StoreProvider()
    provider.set(store)
    register_tools(server, provider, read_only=False)
    async with connect_client(server) as client:
        yield client


def _use_database(
    monkeypatch: pytest.MonkeyPatch, database: Path, route: str, *, journal: bool = False
) -> None:
    """Point the server at ``database`` by the bare path or a configuration file."""
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    if route == "config":
        config_path = database.with_suffix(".yaml")
        text = f"database:\n  path: {database}\n" + (
            "journal:\n  enabled: true\n" if journal else ""
        )
        config_path.write_text(text, encoding="utf-8")
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))
    else:
        assert not journal, "the bare route builds a store with no journal"
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)


def _rows(database: Path) -> list[tuple[Any, ...]]:
    """Return every stored action row, with its revision, read through a second connection."""
    with contextlib.closing(sqlite3.connect(database)) as connection:
        return connection.execute(
            "SELECT action_id, source_thought_id, action_type, intent, status, "
            "verification_status, raw_metrics_json, revision FROM action ORDER BY action_id"
        ).fetchall()


async def _stored_rows(store: SqliteEngravaCore) -> list[tuple[Any, ...]]:
    """Return every stored action row of an in-memory store, with its revision."""
    cursor = await store._db.execute(
        "SELECT action_id, source_thought_id, action_type, intent, status, "
        "verification_status, raw_metrics_json, revision FROM action ORDER BY action_id"
    )
    return [tuple(row) for row in await cursor.fetchall()]


async def _store_thought(client: Client, thought_id: str = THOUGHT) -> None:
    """Store the thought a file database's actions belong to."""
    await _ok(client, "store_thought", {"essence": "e", "content": "c", "thought_id": thought_id})


@pytest.fixture
async def seeded() -> AsyncIterator[SqliteEngravaCore]:
    """Yield an in-memory store with ``thought-alpha`` and ``thought-beta``, foreign keys on."""
    connection = await aiosqlite.connect(":memory:")
    connection.row_factory = aiosqlite.Row
    await connection.execute("PRAGMA foreign_keys=ON")
    backend = SqliteEngravaCore(connection)
    await backend.ensure_schema()
    await backend.create_thought(make_thought("thought-alpha", essence="Coffee", content="c"))
    await backend.create_thought(make_thought("thought-beta", essence="Tea", content="t"))
    try:
        yield backend
    finally:
        await connection.close()


class TestTheTools:
    """``tools/list``: annotations, schemas and descriptions, in each mode."""

    @pytest.fixture(autouse=True)
    def _database(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        _use_database(monkeypatch, tmp_path / "tools.db", "bare")

    async def _tools(self) -> dict[str, Any]:
        async with connect_client(build_server()) as client:
            return {tool.name: tool for tool in (await client.list_tools()).tools}

    @pytest.mark.parametrize(
        ("name", "read_only", "destructive", "idempotent"),
        [
            ("store_action", False, False, False),
            ("update_action", False, False, True),
            ("get_actions", True, None, None),
        ],
    )
    async def test_the_annotations(
        self, name: str, read_only: bool, destructive: bool | None, idempotent: bool | None
    ) -> None:
        tool = (await self._tools())[name]
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is read_only
        assert tool.annotations.destructive_hint is destructive
        assert tool.annotations.idempotent_hint is idempotent

    def test_the_idempotent_write_constant_is_that_one(self) -> None:
        assert _WRITE_IDEMPOTENT.read_only_hint is False
        assert _WRITE_IDEMPOTENT.destructive_hint is False
        assert _WRITE_IDEMPOTENT.idempotent_hint is True

    async def test_all_three_are_registered_in_read_write_mode_and_there_is_no_delete(
        self,
    ) -> None:
        names = set(await self._tools())
        assert set(ACTION_TOOLS) <= names
        assert {name for name in names if "action" in name} == set(ACTION_TOOLS)
        assert "delete_action" not in names

    async def test_read_only_mode_lists_get_actions_and_neither_writer(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        async with connect_client(build_server()):
            pass  # a read-only open needs the file to exist
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        names = set(await self._tools())
        assert "get_actions" in names
        assert names.isdisjoint({"store_action", "update_action", "delete_action"})

    async def test_store_action_schema(self) -> None:
        schema = (await self._tools())["store_action"].input_schema
        properties = schema["properties"]
        assert sorted(schema["required"]) == ["action_type", "intent", "source_thought_id"]
        assert set(properties) == {
            "source_thought_id",
            "action_type",
            "intent",
            "status",
            "verification_status",
            "raw_metrics_json",
            "action_id",
        }
        assert properties["intent"]["minLength"] == 1
        enums = {name: schema["$defs"][name]["enum"] for name in schema["$defs"]}
        assert enums == {
            "ActionType": ["CLI_OUTPUT", "TOOL_CALL", "MESSAGE", "STATE_UPDATE"],
            "ActionStatus": STATUSES,
            "VerificationStatus": VERIFICATIONS,
        }
        assert properties["status"]["default"] == "PLANNED"
        assert properties["verification_status"]["default"] == "PENDING"
        assert properties["raw_metrics_json"]["default"] is None
        assert properties["action_id"]["default"] is None
        # A supplied identifier carries the pattern, and so does the thought it names.
        assert "pattern" in properties["source_thought_id"]
        assert any("pattern" in branch for branch in properties["action_id"]["anyOf"])

    async def test_get_actions_schema(self) -> None:
        properties = (await self._tools())["get_actions"].input_schema["properties"]
        assert set(properties) == {"thought_id", "limit", "offset"}
        assert properties["thought_id"].get("pattern") is None
        assert properties["limit"]["default"] == 50
        assert (properties["limit"]["minimum"], properties["limit"]["maximum"]) == (1, 5000)
        assert properties["offset"]["default"] == 0
        assert properties["offset"]["minimum"] == 0

    async def test_update_action_schema_has_no_revision_guard_and_says_null_leaves_unchanged(
        self,
    ) -> None:
        schema = (await self._tools())["update_action"].input_schema
        properties = schema["properties"]
        assert set(properties) == {"action_id", "status", "verification_status"}
        assert schema["required"] == ["action_id"]
        assert properties["action_id"].get("pattern") is None
        for name in ("status", "verification_status"):
            assert properties[name]["description"] == "Omit, or send null, to leave unchanged."
            assert {"type": "null"} in properties[name]["anyOf"]

    async def test_the_descriptions_state_the_contract(self) -> None:
        tools = await self._tools()
        update = tools["update_action"].description
        assert (
            "PLANNED goes to EXECUTING or BLOCKED, EXECUTING goes to CONFIRMED or FAILED, "
            "BLOCKED goes back to PLANNED, and CONFIRMED and FAILED are final"
        ) in update
        assert "verification_status may be set to any of its values in any status" in update
        assert "Give at least one" in update
        get = tools["get_actions"].description
        assert "ordered by action_id" in get
        assert "carries no meaning beyond keeping the pages stable" in get
        store = tools["store_action"].description
        assert "PLANNED" in store
        assert "PENDING" in store
        assert "already in use is refused" in store


class TestStoreAction:
    """Creating an action: the record that comes back, and the two refusals."""

    async def test_every_field_comes_back_and_is_stored(self, seeded: SqliteEngravaCore) -> None:
        arguments = {
            **ALPHA_ACTION,
            "status": "EXECUTING",
            "verification_status": "PARTIAL",
            "raw_metrics_json": "exit_code=0",
            "action_id": "act-1",
        }
        async with _client_for(seeded) as client:
            made = await _ok(client, "store_action", arguments)
        expected = {
            "action_id": "act-1",
            "source_thought_id": "thought-alpha",
            "action_type": "TOOL_CALL",
            "intent": "Grind the beans",
            "status": "EXECUTING",
            "verification_status": "PARTIAL",
            "raw_metrics_json": "exit_code=0",
        }
        assert made == {"action": expected}
        stored = await seeded.get_actions("thought-alpha")
        assert [action.model_dump(mode="json") for action in stored] == [expected]

    async def test_the_defaults_are_planned_and_pending_and_the_id_is_a_uuid4(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            first = (await _ok(client, "store_action", ALPHA_ACTION))["action"]
            second = (await _ok(client, "store_action", ALPHA_ACTION))["action"]
        for action in (first, second):
            assert action["status"] == "PLANNED"
            assert action["verification_status"] == "PENDING"
            assert action["raw_metrics_json"] is None
            parsed = uuid.UUID(action["action_id"])
            assert parsed.version == 4
            assert str(parsed) == action["action_id"]
        assert first["action_id"] != second["action_id"]
        assert len(await _stored_rows(seeded)) == 2

    @pytest.mark.parametrize(
        "raw",
        ["not json {", "", "exit_code=0", "123", '"quoted"', "true", "\u65e5\u672c", "x" * 5000],
    )
    async def test_raw_metrics_json_is_stored_as_given(
        self, seeded: SqliteEngravaCore, raw: str
    ) -> None:
        async with _client_for(seeded) as client:
            made = await _ok(client, "store_action", {**ALPHA_ACTION, "raw_metrics_json": raw})
        assert made["action"]["raw_metrics_json"] == raw
        (stored,) = await seeded.get_actions("thought-alpha")
        assert stored.raw_metrics_json == raw

    @pytest.mark.parametrize("action_type", ["CLI_OUTPUT", "TOOL_CALL", "MESSAGE", "STATE_UPDATE"])
    @pytest.mark.parametrize("status", STATUSES)
    async def test_every_type_and_starting_status_is_accepted(
        self, seeded: SqliteEngravaCore, action_type: str, status: str
    ) -> None:
        async with _client_for(seeded) as client:
            made = await _ok(
                client,
                "store_action",
                {**ALPHA_ACTION, "action_type": action_type, "status": status},
            )
        assert (made["action"]["action_type"], made["action"]["status"]) == (action_type, status)

    async def test_a_taken_action_id_is_refused_and_nothing_is_created(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            await _ok(client, "store_action", {**ALPHA_ACTION, "action_id": "act-1"})
            before = await _stored_rows(seeded)
            text = await _refused(
                client,
                "store_action",
                {**ALPHA_ACTION, "intent": "Another", "action_id": "act-1"},
            )
            listed = await _ok(client, "get_actions", {"thought_id": "thought-alpha"})
        assert await _stored_rows(seeded) == before
        assert [action["intent"] for action in listed["actions"]] == ["Grind the beans"]
        assert text == (
            "Error executing tool store_action: An action with id 'act-1' already exists. "
            "Use a different action_id, or omit it to have one generated automatically. "
            "Nothing was created."
        )
        for edge_wording in (
            "edge",
            "(source, target, type)",
            "SQLite",
            "UNIQUE",
            "action.action_id",
        ):
            assert edge_wording not in text

    async def test_an_unknown_source_thought_is_refused_and_nothing_is_created(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            text = await _refused(
                client, "store_action", {**ALPHA_ACTION, "source_thought_id": "no-such-thought"}
            )
            listed = await _ok(client, "get_actions", {"thought_id": "no-such-thought"})
        assert await _stored_rows(seeded) == []
        assert listed["actions"] == []
        assert text == (
            "Error executing tool store_action: No thought exists with id 'no-such-thought' "
            "(source_thought_id), so no action was created. Check the identifier, or use "
            "search_memory or list_memory to find the thought."
        )
        for leak in ("FOREIGN", "constraint", "SQLite", "action."):
            assert leak not in text

    @pytest.mark.parametrize("route", ROUTES)
    async def test_both_refusals_on_each_store_route_create_nothing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route: str
    ) -> None:
        database = tmp_path / "refusals.db"
        _use_database(monkeypatch, database, route)
        async with connect_client(build_server()) as client:
            await _store_thought(client)
            await _ok(
                client,
                "store_action",
                {
                    "source_thought_id": THOUGHT,
                    "action_type": "MESSAGE",
                    "intent": "first",
                    "action_id": "act-1",
                },
            )
            before = _rows(database)
            assert len(before) == 1
            taken = await _refused(
                client,
                "store_action",
                {
                    "source_thought_id": THOUGHT,
                    "action_type": "MESSAGE",
                    "intent": "second",
                    "action_id": "act-1",
                },
            )
            unknown = await _refused(
                client,
                "store_action",
                {"source_thought_id": "no-such", "action_type": "MESSAGE", "intent": "third"},
            )
            listed = await _ok(client, "get_actions", {"thought_id": THOUGHT})
            listed_unknown = await _ok(client, "get_actions", {"thought_id": "no-such"})
        assert _rows(database) == before
        assert [a["intent"] for a in listed["actions"]] == ["first"]
        assert listed_unknown["actions"] == []
        assert taken == "Error executing tool store_action: " + _action_id_collision_message(
            "act-1"
        )
        assert unknown == "Error executing tool store_action: " + _source_thought_missing_message(
            "no-such"
        )

    async def test_another_integrity_failure_is_re_raised_unchanged(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failure = sqlite3.IntegrityError("NOT NULL constraint failed: action.intent")
        failure.sqlite_errorcode = sqlite3.SQLITE_CONSTRAINT_NOTNULL

        async def _refuse(self: SqliteEngravaCore, record: ActionRecord) -> NoReturn:
            raise failure

        monkeypatch.setattr(type(seeded), "create_action", _refuse)
        with pytest.raises(sqlite3.IntegrityError) as raised:
            await store_action_impl(
                seeded, "thought-alpha", ActionType.TOOL_CALL, "Grind", action_id="act-1"
            )
        assert raised.value is failure
        async with _client_for(seeded) as client:
            text = await _refused(client, "store_action", ALPHA_ACTION)
        # The SDK answers an exception no branch recognises without its text.
        assert text == "Error executing tool store_action"

    async def test_an_integrity_error_without_a_code_is_not_classified_by_its_text(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The classification is by sqlite_errorcode: text that merely mentions the table's
        # columns does not make a collision or a missing thought.
        failure = sqlite3.IntegrityError("UNIQUE constraint failed: action.action_id")

        async def _refuse(self: SqliteEngravaCore, record: ActionRecord) -> NoReturn:
            raise failure

        monkeypatch.setattr(type(seeded), "create_action", _refuse)
        with pytest.raises(sqlite3.IntegrityError) as raised:
            await store_action_impl(seeded, "thought-alpha", ActionType.TOOL_CALL, "Grind")
        assert raised.value is failure

    async def test_the_record_is_checked_before_the_store_is_called(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[ActionRecord] = []

        async def _record(self: SqliteEngravaCore, record: ActionRecord) -> ActionRecord:
            calls.append(record)
            return record

        monkeypatch.setattr(type(seeded), "create_action", _record)
        # The guards wrap the store call only: a record engrava's model refuses is raised as
        # it is, by the model, before any guard or store call.
        with pytest.raises(ValueError, match="ID field must not be empty"):
            await store_action_impl(
                seeded, "thought-alpha", ActionType.TOOL_CALL, "Grind", action_id="   "
            )
        assert calls == []
        await store_action_impl(seeded, "thought-alpha", ActionType.TOOL_CALL, "Grind")
        assert len(calls) == 1

    async def test_a_busy_store_gets_the_contention_message_and_another_error_is_not_touched(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        busy = sqlite3.OperationalError("database is locked")
        busy.sqlite_errorcode = sqlite3.SQLITE_BUSY
        locked = sqlite3.OperationalError("database table is locked")
        locked.sqlite_errorcode = sqlite3.SQLITE_LOCKED
        failures = iter([busy, locked])

        async def _fail(self: SqliteEngravaCore, record: ActionRecord) -> NoReturn:
            raise next(failures)

        monkeypatch.setattr(type(seeded), "create_action", _fail)
        async with _client_for(seeded) as client:
            first = await _refused(client, "store_action", ALPHA_ACTION)
            second = await _refused(client, "store_action", ALPHA_ACTION)
        assert first == (
            "Error executing tool store_action: SQLite reported database contention. "
            "Nothing was written, and retrying is safe."
        )
        assert second == "Error executing tool store_action"

    @pytest.mark.parametrize("tool", ["store_action", "update_action"])
    async def test_a_competing_writer_gets_the_busy_message(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, tool: str
    ) -> None:
        async def _contended(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise WriteContentionError(operation="action", attempts=1)

        method = {"store_action": "create_action", "update_action": "update_action"}[tool]
        monkeypatch.setattr(type(seeded), method, _contended)
        arguments = (
            ALPHA_ACTION if tool == "store_action" else {"action_id": "a", "status": "FAILED"}
        )
        async with _client_for(seeded) as client:
            text = await _refused(client, tool, arguments)
        assert text == (
            f"Error executing tool {tool}: The memory store is busy: another writer is "
            "holding the same database, so this write could not start in time. Nothing was "
            "changed, and retrying the call is safe. Pause briefly, then retry."
        )

    async def test_a_damaged_source_thought_refuses_a_terminal_create_and_creates_nothing(
        self, seeded: SqliteEngravaCore
    ) -> None:
        await seeded._db.execute(
            "UPDATE thought SET metadata_json = X'FF' || CAST('zz' AS BLOB) "
            "WHERE thought_id = 'thought-alpha'"
        )
        await seeded._db.commit()
        async with _client_for(seeded) as client:
            text = await _refused(client, "store_action", {**ALPHA_ACTION, "status": "CONFIRMED"})
        assert text == f"Error executing tool store_action: {_damaged_record_message('thought')}"
        assert await _stored_rows(seeded) == []


class TestGetActions:
    """Listing a thought's actions: the page shape, the order and the paging."""

    #: Created in this order, which is neither sorted nor reverse sorted.
    CREATED: ClassVar[list[str]] = ["z", "m", "b", "q", "a", "x", "c"]

    async def _create(self, client: Client, ids: list[str], thought: str = "thought-alpha") -> None:
        for action_id in ids:
            await _ok(
                client,
                "store_action",
                {**ALPHA_ACTION, "source_thought_id": thought, "action_id": action_id},
            )

    async def test_the_page_has_the_listed_shape_and_every_field_of_each_record(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            await self._create(client, ["b", "a"])
            page = await _ok(client, "get_actions", {"thought_id": "thought-alpha"})
        assert set(page) == {"thought_id", "actions", "count", "limit", "offset"}
        assert page["thought_id"] == "thought-alpha"
        assert (page["count"], page["limit"], page["offset"]) == (2, 50, 0)
        assert page["actions"] == [
            {
                "action_id": action_id,
                "source_thought_id": "thought-alpha",
                "action_type": "TOOL_CALL",
                "intent": "Grind the beans",
                "status": "PLANNED",
                "verification_status": "PENDING",
                "raw_metrics_json": None,
            }
            for action_id in ("a", "b")
        ]

    async def test_engrava_s_own_order_is_not_the_order_asserted(
        self, seeded: SqliteEngravaCore
    ) -> None:
        # The control for the paging tests: engrava hands the actions back in the order they
        # were created, so a wrapper that forgot to sort would show the creation order.
        async with _client_for(seeded) as client:
            await self._create(client, self.CREATED)
        assert [a.action_id for a in await seeded.get_actions("thought-alpha")] == self.CREATED
        assert sorted(self.CREATED) != self.CREATED

    @pytest.mark.parametrize("limit", range(1, 9))
    async def test_every_page_equals_the_sorted_ids_sliced(
        self, seeded: SqliteEngravaCore, limit: int
    ) -> None:
        expected_ids = sorted(self.CREATED)
        async with _client_for(seeded) as client:
            await self._create(client, self.CREATED)
            for offset in range(len(expected_ids) + 3):
                page = await _ok(
                    client,
                    "get_actions",
                    {"thought_id": "thought-alpha", "limit": limit, "offset": offset},
                )
                wanted = expected_ids[offset : offset + limit]
                assert [a["action_id"] for a in page["actions"]] == wanted, (limit, offset)
                assert page["count"] == len(wanted), (limit, offset)
                assert (page["limit"], page["offset"]) == (limit, offset)

    @pytest.mark.parametrize("limit", range(1, 9))
    async def test_the_pages_partition_the_set_exactly_once(
        self, seeded: SqliteEngravaCore, limit: int
    ) -> None:
        seen: list[str] = []
        async with _client_for(seeded) as client:
            await self._create(client, self.CREATED)
            offset = 0
            while True:
                page = await _ok(
                    client,
                    "get_actions",
                    {"thought_id": "thought-alpha", "limit": limit, "offset": offset},
                )
                if not page["actions"]:
                    break
                seen.extend(a["action_id"] for a in page["actions"])
                offset += limit
        assert seen == sorted(self.CREATED)
        assert len(seen) == len(set(seen)) == len(self.CREATED)

    async def test_the_actions_of_other_thoughts_are_not_listed(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            await self._create(client, ["a1", "a2"])
            await self._create(client, ["b1"], thought="thought-beta")
            alpha = await _ok(client, "get_actions", {"thought_id": "thought-alpha"})
            beta = await _ok(client, "get_actions", {"thought_id": "thought-beta"})
        assert [a["action_id"] for a in alpha["actions"]] == ["a1", "a2"]
        assert [a["action_id"] for a in beta["actions"]] == ["b1"]

    @pytest.mark.parametrize("thought", ["thought-beta", "no-such-thought", "  "])
    async def test_a_thought_without_actions_and_an_unknown_thought_give_an_empty_page(
        self, seeded: SqliteEngravaCore, thought: str
    ) -> None:
        async with _client_for(seeded) as client:
            await self._create(client, ["a1"])
            page = await _ok(client, "get_actions", {"thought_id": thought})
        assert page == {"thought_id": thought, "actions": [], "count": 0, "limit": 50, "offset": 0}

    @pytest.mark.parametrize(
        ("limit", "offset", "name"),
        [(0, 0, "limit"), (5001, 0, "limit"), (-1, 0, "limit"), (1, -1, "offset")],
    )
    async def test_a_direct_call_with_a_bound_outside_its_range_is_refused(
        self, seeded: SqliteEngravaCore, limit: int, offset: int, name: str
    ) -> None:
        with pytest.raises(OutOfRangeBoundError, match=name):
            await get_actions_impl(seeded, "thought-alpha", limit=limit, offset=offset)

    @pytest.mark.parametrize(
        ("arguments", "sentence"),
        [
            ({"limit": 0}, "limit must be at least 1."),
            ({"limit": 5001}, "limit must be at most 5000."),
            ({"offset": -1}, "offset must be at least 0."),
        ],
    )
    async def test_a_bound_the_schema_publishes_is_refused_over_the_wire(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        arguments: dict[str, int],
        sentence: str,
    ) -> None:
        _use_database(monkeypatch, tmp_path / "bounds.db", "bare")
        async with connect_client(build_server()) as client:
            text = await _refused(client, "get_actions", {"thought_id": "t", **arguments})
        assert text == f"Error executing tool get_actions: {sentence}"


class TestUpdateAction:
    """Advancing an action along its state machine."""

    async def _action(
        self,
        client: Client,
        *,
        status: str = "PLANNED",
        verification: str = "PENDING",
        action_id: str = "act-1",
    ) -> None:
        await _ok(
            client,
            "store_action",
            {
                **ALPHA_ACTION,
                "action_id": action_id,
                "status": status,
                "verification_status": verification,
            },
        )

    @pytest.mark.parametrize("target", STATUSES)
    @pytest.mark.parametrize("current", STATUSES)
    async def test_every_pair_of_statuses_follows_the_state_machine(
        self, seeded: SqliteEngravaCore, current: str, target: str
    ) -> None:
        async with _client_for(seeded) as client:
            await self._action(client, status=current)
            before = await _stored_rows(seeded)
            result = await client.call_tool(
                "update_action", {"action_id": "act-1", "status": target}
            )
            after = await _stored_rows(seeded)
        if current == target or (current, target) in LEGAL_MOVES:
            assert not result.is_error, _text(result)
            assert after[0][4] == target
            assert result.structured_content == {
                "action": {
                    "action_id": "act-1",
                    "source_thought_id": "thought-alpha",
                    "action_type": "TOOL_CALL",
                    "intent": "Grind the beans",
                    "status": target,
                    "verification_status": "PENDING",
                    "raw_metrics_json": None,
                }
            }
            if current == target:
                assert after == before
            return
        assert after == before
        assert result.is_error
        expected = (
            f"Cannot change action status from {current} to {target}: "
            "that transition is not allowed. "
        )
        if current in ALLOWED_FROM:
            expected += f"From {current}, the allowed transitions are: {ALLOWED_FROM[current]}."
        else:
            expected += f"{current} is a terminal state: no transition out of it is allowed."
        assert _text(result) == f"Error executing tool update_action: {expected}"

    @pytest.mark.parametrize("verification", VERIFICATIONS)
    @pytest.mark.parametrize("status", STATUSES)
    async def test_verification_status_may_change_in_any_status(
        self, seeded: SqliteEngravaCore, status: str, verification: str
    ) -> None:
        async with _client_for(seeded) as client:
            await self._action(client, status=status)
            result = await _ok(
                client, "update_action", {"action_id": "act-1", "verification_status": verification}
            )
        assert result["action"]["verification_status"] == verification
        assert result["action"]["status"] == status
        assert (await _stored_rows(seeded))[0][4:6] == (status, verification)

    async def test_both_fields_change_in_one_call_and_null_leaves_the_other_alone(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            await self._action(client)
            both = await _ok(
                client,
                "update_action",
                {"action_id": "act-1", "status": "EXECUTING", "verification_status": "PARTIAL"},
            )
            only_status = await _ok(
                client,
                "update_action",
                {"action_id": "act-1", "status": "CONFIRMED", "verification_status": None},
            )
            only_verification = await _ok(
                client,
                "update_action",
                {"action_id": "act-1", "status": None, "verification_status": "UNVERIFIABLE"},
            )
        assert (both["action"]["status"], both["action"]["verification_status"]) == (
            "EXECUTING",
            "PARTIAL",
        )
        assert (only_status["action"]["status"], only_status["action"]["verification_status"]) == (
            "CONFIRMED",
            "PARTIAL",
        )
        assert (
            only_verification["action"]["status"],
            only_verification["action"]["verification_status"],
        ) == ("CONFIRMED", "UNVERIFIABLE")

    @pytest.mark.parametrize(
        "arguments",
        [
            {},
            {"status": None},
            {"verification_status": None},
            {"status": None, "verification_status": None},
        ],
    )
    async def test_a_call_with_neither_field_is_refused_before_any_store_call(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, None]
    ) -> None:
        calls: list[dict[str, object]] = []
        original = type(seeded).update_action

        async def _record(self: SqliteEngravaCore, *args: object, **kwargs: object) -> ActionRecord:
            calls.append(dict(kwargs))
            return await original(self, *args, **kwargs)  # type: ignore[arg-type]  # forwards the call as received

        monkeypatch.setattr(type(seeded), "update_action", _record)
        async with _client_for(seeded) as client:
            await self._action(client)
            before = await _stored_rows(seeded)
            text = await _refused(client, "update_action", {"action_id": "act-1", **arguments})
            assert calls == []
            # The control: a call with a field reaches the same recorder.
            await _ok(client, "update_action", {"action_id": "act-1", "status": "BLOCKED"})
        assert len(calls) == 1
        assert before[0][4] == "PLANNED"
        assert text == f"Error executing tool update_action: {_NOTHING_TO_UPDATE_MESSAGE}"
        assert "status" in text
        assert "verification_status" in text
        assert "Nothing was changed" in text

    async def test_an_unknown_action_gets_the_not_found_message(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            text = await _refused(
                client, "update_action", {"action_id": "nope", "status": "FAILED"}
            )
        assert text == (
            "Error executing tool update_action: No action has the action_id 'nope'. "
            "Find a thought's actions with get_actions."
        )
        assert "Action not found" not in text

    async def test_the_not_found_branch_is_the_one_the_census_counts(self) -> None:
        missing = "x"
        with pytest.raises(Exception, match="No action has the action_id 'x'"):
            async with _tool_errors(entity="action"):
                raise ActionNotFoundError(missing)

    async def test_engrava_receives_the_two_fields_only_and_no_revision_guard(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[tuple[object, ...], dict[str, object]]] = []
        original = type(seeded).update_action

        async def _record(self: SqliteEngravaCore, *args: object, **kwargs: object) -> ActionRecord:
            seen.append((args, dict(kwargs)))
            return await original(self, *args, **kwargs)  # type: ignore[arg-type]  # forwards the call as received

        monkeypatch.setattr(type(seeded), "update_action", _record)
        async with _client_for(seeded) as client:
            await self._action(client)
            await _ok(
                client,
                "update_action",
                {"action_id": "act-1", "status": "EXECUTING", "expected_revision": "r1"},
            )
        assert seen == [(("act-1",), {"status": "EXECUTING", "verification_status": None})]

    async def test_a_lost_concurrency_guard_names_the_action_and_get_actions(
        self, seeded: SqliteEngravaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _stale(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise StaleDataError(entity_type="ActionRecord", entity_id="act-1", expected_version=1)

        monkeypatch.setattr(type(seeded), "update_action", _stale)
        async with _client_for(seeded) as client:
            text = await _refused(
                client, "update_action", {"action_id": "act-1", "status": "FAILED"}
            )
        assert text == (
            "Error executing tool update_action: Could not update action 'act-1': it was "
            "changed (or deleted) by another write since it was last read, so nothing was "
            "applied. Fetch it again with get_actions and retry the update with the current "
            "values."
        )
        assert text.removeprefix("Error executing tool update_action: ") == _stale_data_message(
            StaleDataError(entity_type="ActionRecord", entity_id="act-1", expected_version=1)
        )

    async def test_a_damaged_source_thought_refuses_a_terminal_move_and_changes_nothing(
        self, seeded: SqliteEngravaCore
    ) -> None:
        async with _client_for(seeded) as client:
            await self._action(client, status="EXECUTING")
            await seeded._db.execute(
                "UPDATE thought SET metadata_json = X'FF' || CAST('zz' AS BLOB) "
                "WHERE thought_id = 'thought-alpha'"
            )
            await seeded._db.commit()
            before = await _stored_rows(seeded)
            text = await _refused(
                client, "update_action", {"action_id": "act-1", "status": "CONFIRMED"}
            )
        assert await _stored_rows(seeded) == before
        assert text == f"Error executing tool update_action: {_damaged_record_message('thought')}"

    @pytest.mark.parametrize("route", ROUTES)
    async def test_an_identical_repeat_leaves_the_record_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route: str
    ) -> None:
        database = tmp_path / "repeat.db"
        _use_database(monkeypatch, database, route)
        arguments = {"action_id": "act-1", "status": "EXECUTING", "verification_status": "PARTIAL"}
        async with connect_client(build_server()) as client:
            await _store_thought(client)
            await _ok(
                client,
                "store_action",
                {
                    "source_thought_id": THOUGHT,
                    "action_type": "TOOL_CALL",
                    "intent": "go",
                    "action_id": "act-1",
                },
            )
            first = await _ok(client, "update_action", arguments)
            after_first = _rows(database)
            second = await _ok(client, "update_action", arguments)
            third = await _ok(client, "update_action", arguments)
        assert first == second == third
        assert _rows(database) == after_first
        # The control: the first call did change the row, and bumped its revision once.
        assert after_first[0][4:6] == ("EXECUTING", "PARTIAL")
        assert after_first[0][7] == 1

    async def test_an_identical_repeat_appends_no_journal_entry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "journal.db"
        _use_database(monkeypatch, database, "config", journal=True)

        def _entries() -> int:
            with contextlib.closing(sqlite3.connect(database)) as connection:
                return int(connection.execute("SELECT COUNT(*) FROM journal_entry").fetchone()[0])

        async with connect_client(build_server()) as client:
            await _store_thought(client)
            await _ok(
                client,
                "store_action",
                {
                    "source_thought_id": THOUGHT,
                    "action_type": "TOOL_CALL",
                    "intent": "go",
                    "action_id": "a",
                },
            )
            counts = [_entries()]
            for _ in range(3):
                await _ok(client, "update_action", {"action_id": "a", "status": "EXECUTING"})
                counts.append(_entries())
        # The first call is a real change and is journaled; the repeats are not.
        assert counts == [counts[0], counts[0] + 1, counts[0] + 1, counts[0] + 1]


class TestAWriteThatTimedOutNamesTheReader:
    """A write that timed out waiting for the store points the caller to ``get_actions``."""

    @pytest.mark.parametrize(
        ("tool", "method", "arguments"),
        [
            ("store_action", "create_action", ALPHA_ACTION),
            ("update_action", "update_action", {"action_id": "act-1", "status": "EXECUTING"}),
        ],
    )
    async def test_each_write_tool_names_get_actions(
        self,
        seeded: SqliteEngravaCore,
        monkeypatch: pytest.MonkeyPatch,
        tool: str,
        method: str,
        arguments: dict[str, Any],
    ) -> None:
        async def _timed_out(self: SqliteEngravaCore, *args: object, **kwargs: object) -> NoReturn:
            raise WriteLockTimeoutError(timeout_seconds=1.0)

        monkeypatch.setattr(type(seeded), method, _timed_out)
        async with _client_for(seeded) as client:
            text = await _refused(client, tool, arguments)
        assert text == (
            f"Error executing tool {tool}: The memory store was held by a long-running write, "
            "and this request timed out waiting for it. Wait a while, then retry. If you are "
            "not sure whether the request was applied, read the affected action back first "
            "(get_actions) before repeating it."
        )
        assert text.removeprefix(f"Error executing tool {tool}: ") == _lock_timeout_message(
            "action"
        )
        assert "get_thought" not in text


class TestBothModesOverTheWire:
    """Create, list and advance through a server opened on each route, then read it read-only."""

    @pytest.mark.parametrize("route", ROUTES)
    async def test_create_list_and_advance_then_read_in_read_only_mode(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, route: str
    ) -> None:
        database = tmp_path / "wire.db"
        _use_database(monkeypatch, database, route)
        async with connect_client(build_server()) as client:
            await _store_thought(client)
            made = (
                await _ok(
                    client,
                    "store_action",
                    {
                        "source_thought_id": THOUGHT,
                        "action_type": "CLI_OUTPUT",
                        "intent": "Print the report",
                        "raw_metrics_json": "lines=3",
                    },
                )
            )["action"]
            action_id = made["action_id"]
            listed = await _ok(client, "get_actions", {"thought_id": THOUGHT})
            assert listed["actions"] == [made]
            run = await _ok(
                client, "update_action", {"action_id": action_id, "status": "EXECUTING"}
            )
            done = await _ok(
                client,
                "update_action",
                {"action_id": action_id, "status": "CONFIRMED", "verification_status": "CONFIRMED"},
            )
            refused = await _refused(
                client, "update_action", {"action_id": action_id, "status": "EXECUTING"}
            )
            final = await _ok(client, "get_actions", {"thought_id": THOUGHT})
        assert run["action"]["status"] == "EXECUTING"
        assert done["action"] == {
            **made,
            "status": "CONFIRMED",
            "verification_status": "CONFIRMED",
        }
        assert refused == (
            "Error executing tool update_action: Cannot change action status from CONFIRMED to "
            "EXECUTING: that transition is not allowed. CONFIRMED is a terminal state: no "
            "transition out of it is allowed."
        )
        assert final["actions"] == [done["action"]]
        assert _rows(database)[0][4:6] == ("CONFIRMED", "CONFIRMED")

        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        async with connect_client(build_server()) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            read_only_page = await _ok(client, "get_actions", {"thought_id": THOUGHT})
            missing = await client.call_tool(
                "store_action",
                {"source_thought_id": THOUGHT, "action_type": "MESSAGE", "intent": "x"},
            )
        assert "get_actions" in names
        assert names.isdisjoint({"store_action", "update_action"})
        assert read_only_page == final
        assert missing.is_error
        assert len(_rows(database)) == 1


class TestTheVocabulary:
    """Names, descriptions, schemas, messages and README text stay clear of the reserved words."""

    @staticmethod
    def _hits(text: str) -> list[str]:
        lowered = text.lower()
        return [word for word in RESERVED_WORDS if word in lowered]

    async def _tool_surface(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
        _use_database(monkeypatch, tmp_path / "vocab.db", "bare")
        async with connect_client(build_server()) as client:
            tools = [t for t in (await client.list_tools()).tools if t.name in ACTION_TOOLS]
        assert {tool.name for tool in tools} == set(ACTION_TOOLS)
        return "\n".join(tool.model_dump_json() for tool in tools)

    async def test_names_descriptions_and_schemas(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        surface = await self._tool_surface(monkeypatch, tmp_path)
        assert self._hits(surface) == []

    async def test_every_message_the_tools_can_return(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, seeded: SqliteEngravaCore
    ) -> None:
        # Every refusal the schema derives for the three tools.
        _use_database(monkeypatch, tmp_path / "messages.db", "bare")
        async with client_for(read_only=False) as client:
            tools = [t for t in (await client.list_tools()).tools if t.name in ACTION_TOOLS]
            messages = [
                _text(await client.call_tool(case.tool, case.call)) for case in derive_cases(tools)
            ]
        # The refusals of the tools themselves, as a client receives them.
        async with _client_for(seeded) as client:
            await _ok(client, "store_action", {**ALPHA_ACTION, "action_id": "a"})
            messages.extend(
                [
                    await _refused(client, "store_action", {**ALPHA_ACTION, "action_id": "a"}),
                    await _refused(
                        client, "store_action", {**ALPHA_ACTION, "source_thought_id": "nope"}
                    ),
                    await _refused(client, "update_action", {"action_id": "a"}),
                    await _refused(
                        client, "update_action", {"action_id": "nope", "status": "FAILED"}
                    ),
                ]
            )
        # Every illegal move, the other messages a call can reach, and their constants.
        messages.extend(
            _invalid_transition_message(_transition(current, target))
            for current in STATUSES
            for target in STATUSES
            if current != target and (current, target) not in LEGAL_MOVES
        )
        with pytest.raises(Exception, match="memory store is busy") as contended:
            async with _tool_errors(entity="action"):
                raise WriteContentionError(operation="action", attempts=1)
        messages.extend(
            [
                str(contended.value),
                _STORE_ACTION_BUSY_MESSAGE,
                _lock_timeout_message("action"),
                _stale_data_message(
                    StaleDataError(entity_type="ActionRecord", entity_id="a", expected_version=1)
                ),
                _damaged_record_message("thought"),
                _NOTHING_TO_UPDATE_MESSAGE,
                _action_id_collision_message("a"),
                _source_thought_missing_message("a"),
            ]
        )
        assert len(messages) > 40
        assert [(text, self._hits(text)) for text in messages if self._hits(text)] == []

    def test_the_readme_text_of_the_three_tools(self) -> None:
        text = README.read_text(encoding="utf-8")
        match = re.search(
            r"^`store_action`, `get_actions` and `update_action` keep.*?(?=\n\n)",
            text,
            re.MULTILINE | re.DOTALL,
        )
        assert match is not None
        surface_line = re.search(
            r"- \*\*Tools \(19\):\*\*.*?(?=\n- \*\*Resources)", text, re.DOTALL
        )
        assert surface_line is not None
        for part in (match.group(0), surface_line.group(0)):
            assert self._hits(part) == []
        for name in ACTION_TOOLS:
            assert f"`{name}`" in surface_line.group(0)
            assert f"`{name}`" in match.group(0)
        assert "`delete_action`" not in text

    def test_the_hit_finder_finds_each_reserved_word(self) -> None:
        # The control for the checks above: the finder is not vacuous.
        for word in RESERVED_WORDS:
            assert self._hits(f"an Action {word.upper()} feature") == [word]


def _transition(current: str, target: str) -> Any:  # noqa: ANN401 -- engrava's exception type
    """Build the refusal engrava raises for a move from ``current`` to ``target``."""
    return InvalidTransitionError(
        entity_type="ActionStatus", current_state=current, target_state=target
    )


def test_the_enums_the_schema_lists_are_engrava_s_own() -> None:
    """The values written out above agree with engrava's enums, so a change there shows here."""
    assert [member.value for member in ActionStatus] == STATUSES
    assert [member.value for member in VerificationStatus] == VERIFICATIONS
    assert {
        (current.value, target.value)
        for current in ActionStatus
        for target in current.allowed_transitions()
    } == LEGAL_MOVES
