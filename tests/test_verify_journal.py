"""``verify_journal`` checks the integrity of the journal's hash chain.

What these tests pin, over the wire unless a test says otherwise:

* the tool takes no arguments, carries the read-only hint, and exists only in
  read-write mode;
* ``empty`` on a store with no journal entries, ``broken`` whenever the store says the
  chain is not valid, even with no entry checked;
* ``verified`` on a journal-enabled store after a few writes, also once the store is
  reopened with journaling off;
* ``broken`` after one journal row is changed in the database, with
  ``first_invalid_sequence`` naming it, for a change to any column of an entry in
  the second hash format, an unreadable row and a ``sequence_number`` that is text;
* ``legacy_entries`` counting the entries accepted in the first hash format, and the
  limits of that format;
* the entry check covers the journal as recorded when it starts;
* the call changes nothing;
* the wording stays within the vocabulary the journal check is described in.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from engrava import JournalIntegrityResult, SqliteEngravaCore
from engrava.infrastructure.sqlite.journal_writer import JournalWriter
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import register_tools
from engrava_mcp.server import READ_ONLY_ENV_VAR, verify_journal_impl
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from mcp import Client

#: The limits of the check itself, in every response.
NOT_CHECKED = [
    "entries removed from the end of the journal",
    "a journal rewritten with every hash recomputed",
    (
        "entries in the earlier hash format: their identifiers, timestamps, "
        "field boundaries and exact stored text"
    ),
    "entries added while the check runs",
]

#: The fixed sentence for a broken journal, without a sequence.
BROKEN_ERROR = (
    "The hash chain of the journal is broken: an entry does not match its recorded "
    "hash or its link to the entry before it, or cannot be read."
)

#: Words the journal check is never described with (compared case-insensitively).
RESERVED_WORDS = ("audit", "attest", "compliance", "retention")

README = Path(__file__).parent.parent / "README.md"


def _text(result: Any) -> str:  # noqa: ANN401 -- a call result, only its text block is read
    """Return the text of a result's first block."""
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def _use_bare_route(monkeypatch: pytest.MonkeyPatch, database: Path) -> None:
    """Point the server at ``database`` with no configuration file."""
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)


def _use_journal_config(monkeypatch: pytest.MonkeyPatch, database: Path) -> None:
    """Point the server at ``database`` through a configuration file with journaling on."""
    config_path = database.with_suffix(".yaml")
    config_path.write_text(
        f"database:\n  path: {database}\njournal:\n  enabled: true\n", encoding="utf-8"
    )
    monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
    monkeypatch.setenv(CONFIG_ENV_VAR, str(config_path))
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)


async def _write_thoughts(client: Client, count: int) -> None:
    """Store ``count`` thoughts, each of which appends to an enabled journal."""
    for number in range(count):
        result = await client.call_tool(
            "store_thought", {"essence": f"essence {number}", "content": f"content {number}"}
        )
        assert not result.is_error, _text(result)


async def _verify(client: Client) -> dict[str, Any]:
    """Call ``verify_journal`` and return its structured response."""
    result = await client.call_tool("verify_journal", {})
    assert not result.is_error, _text(result)
    assert result.structured_content is not None
    return dict(result.structured_content)


def _change(database: Path, statement: str, *parameters: object) -> None:
    """Run one write statement against ``database`` on its own connection, and commit it."""
    with contextlib.closing(sqlite3.connect(database)) as connection:
        connection.execute(statement, parameters)
        connection.commit()


def _journal_rows(database: Path) -> list[tuple[int, str]]:
    """Return every journal row's sequence number and delta, in sequence order."""
    with contextlib.closing(sqlite3.connect(database)) as connection:
        rows = connection.execute(
            "SELECT sequence_number, delta FROM journal_entry ORDER BY sequence_number"
        ).fetchall()
    return [(int(sequence), str(delta)) for sequence, delta in rows]


class TestTheTool:
    """``tools/list`` shows a read-only tool with no arguments, in read-write mode only."""

    async def test_it_takes_no_arguments_and_carries_the_read_only_hint(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_bare_route(monkeypatch, tmp_path / "tool.db")
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "verify_journal")
        assert tool.input_schema.get("properties", {}) == {}
        assert tool.input_schema.get("required", []) == []
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True

    async def test_it_is_absent_in_read_only_mode(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "ro.db"
        _use_bare_route(monkeypatch, database)
        async with connect_client(build_server()):
            pass  # a read-only open needs the file to exist
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "true")
        async with connect_client(build_server()) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            assert "verify_journal" not in names
            refused = await client.call_tool("verify_journal", {})
        assert refused.is_error

    async def test_the_description_says_it_is_not_offered_in_read_only_mode(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_bare_route(monkeypatch, tmp_path / "desc.db")
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "verify_journal")
        assert tool.description is not None
        assert "not offered in read-only mode" in tool.description


class TestEmpty:
    """A journal with no entries is reported as ``empty``, never as a pass."""

    async def test_the_bare_route_has_no_journal_entries(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_bare_route(monkeypatch, tmp_path / "bare.db")
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 2)
            response = await _verify(client)
        assert response == {
            "status": "empty",
            "entries_checked": 0,
            "legacy_entries": 0,
            "first_invalid_sequence": None,
            "error": None,
            "not_checked": NOT_CHECKED,
        }

    @pytest.mark.parametrize(("valid", "status"), [(True, "empty"), (False, "broken")])
    async def test_zero_entries_is_empty_only_when_the_store_says_valid(
        self, valid: bool, status: str
    ) -> None:
        async def verify() -> JournalIntegrityResult:
            return JournalIntegrityResult(valid=valid, entries_checked=0)

        store = cast("SqliteEngravaCore", SimpleNamespace(verify_journal=verify))
        response = await verify_journal_impl(store)
        assert response["status"] == status
        assert response["entries_checked"] == 0
        assert response["legacy_entries"] == 0
        assert response["error"] == (None if valid else BROKEN_ERROR)


class TestVerified:
    """An intact journal is ``verified`` with the number of entries read."""

    async def test_after_a_few_writes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "journal.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 3)
            response = await _verify(client)
        recorded = _journal_rows(database)
        assert len(recorded) >= 3
        assert response == {
            "status": "verified",
            "entries_checked": len(recorded),
            "legacy_entries": 0,
            "first_invalid_sequence": None,
            "error": None,
            "not_checked": NOT_CHECKED,
        }

    async def test_entries_recorded_earlier_are_checked_with_journaling_off(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "earlier.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 2)
        recorded = len(_journal_rows(database))
        assert recorded >= 2
        _use_bare_route(monkeypatch, database)
        async with connect_client(build_server()) as client:
            response = await _verify(client)
        assert response["status"] == "verified"
        assert response["entries_checked"] == recorded


class TestBroken:
    """A changed journal row is ``broken``, and the response names it."""

    async def test_the_changed_row_is_named(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "broken.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            rows = _journal_rows(database)
            target, delta = rows[1]
            changed = json.loads(delta)
            changed["tampered"] = True
            _change(
                database,
                "UPDATE journal_entry SET delta = ? WHERE sequence_number = ?",
                json.dumps(changed),
                target,
            )
            response = await _verify(client)
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == target
        assert response["entries_checked"] == 2
        assert isinstance(response["error"], str)
        assert str(target) in response["error"]
        assert response["not_checked"] == NOT_CHECKED


class TestChangesNothing:
    """The call writes nothing, on an empty journal, a verified one and a broken one."""

    async def test_total_changes_is_the_same_before_and_after_each_outcome(
        self, tmp_path: Path
    ) -> None:
        database = tmp_path / "unchanged.db"
        config_path = tmp_path / "unchanged.yaml"
        config_path.write_text(
            f"database:\n  path: {database}\njournal:\n  enabled: true\n", encoding="utf-8"
        )
        store = await SqliteEngravaCore.from_config(str(config_path))
        try:
            server = MCPServer("verify-journal-unchanged")
            provider = StoreProvider()
            provider.set(store)
            register_tools(server, provider, read_only=False)
            async with connect_client(server) as client:
                outcomes = {}
                # The baseline is read immediately before each call, after its setup.
                before = store._db.total_changes
                outcomes["empty"] = await _verify(client)
                assert store._db.total_changes == before

                await _write_thoughts(client, 3)
                before = store._db.total_changes
                outcomes["verified"] = await _verify(client)
                assert store._db.total_changes == before

                _change(
                    database,
                    "UPDATE journal_entry SET mutation_type = 'x' WHERE sequence_number = 2",
                )
                before = store._db.total_changes
                outcomes["broken"] = await _verify(client)
                assert store._db.total_changes == before
        finally:
            await store.close()
        assert {name: out["status"] for name, out in outcomes.items()} == {
            "empty": "empty",
            "verified": "verified",
            "broken": "broken",
        }


def _full_rows(database: Path) -> list[dict[str, Any]]:
    """Return every journal row with all its columns, in sequence order."""
    with contextlib.closing(sqlite3.connect(database)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT * FROM journal_entry ORDER BY sequence_number").fetchall()
    return [dict(row) for row in rows]


def _rewrite_chain(
    database: Path,
    legacy: int,
    edits: dict[int, dict[str, object]] | None = None,
    *,
    also_legacy: tuple[int, ...] = (),
) -> None:
    """Rewrite a recorded chain so its first ``legacy`` rows are in the first hash format.

    Each row is read, given ``edits`` (by sequence number, applied before hashing),
    linked to the row before it and rehashed: in the first format for the first
    ``legacy`` rows and for the positions in ``also_legacy``, in the second for
    the others.
    """
    previous: str | None = None
    for position, row in enumerate(_full_rows(database)):
        row.update((edits or {}).get(row["sequence_number"], {}))
        row["parent_hash"] = previous
        if position < legacy or position in also_legacy:
            row["entry_hash"] = JournalWriter.compute_hash(
                row["sequence_number"],
                row["mutation_type"],
                row["target_id"],
                json.loads(row["delta"]),
                row["parent_hash"],
            )
        else:
            row["entry_hash"] = JournalWriter.compute_entry_hash(
                sequence_number=row["sequence_number"],
                entry_id=row["entry_id"],
                mutation_type=row["mutation_type"],
                target_id=row["target_id"],
                delta_text=row["delta"],
                parent_hash=row["parent_hash"],
                created_at=row["created_at"],
            )
        previous = row["entry_hash"]
        _change(
            database,
            "UPDATE journal_entry SET entry_id = ?, mutation_type = ?, target_id = ?, "
            "delta = ?, parent_hash = ?, entry_hash = ?, created_at = ? "
            "WHERE sequence_number = ?",
            row["entry_id"],
            row["mutation_type"],
            row["target_id"],
            row["delta"],
            row["parent_hash"],
            row["entry_hash"],
            row["created_at"],
            row["sequence_number"],
        )


class TestSecondFormatCoverage:
    """An edit to any column of an entry written by engrava 0.8.0 is found."""

    async def _break(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, statement: str, *parameters: object
    ) -> tuple[dict[str, Any], int]:
        database = tmp_path / "second.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            target = _journal_rows(database)[1][0]
            _change(database, statement, *parameters, target)
            return await _verify(client), target

    @pytest.mark.parametrize(
        ("column", "value"),
        [("entry_id", "replaced"), ("created_at", "2001-01-01T00:00:00+00:00")],
    )
    async def test_changing_only_one_column_is_found(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, column: str, value: str
    ) -> None:
        response, target = await self._break(
            monkeypatch,
            tmp_path,
            f"UPDATE journal_entry SET {column} = ? WHERE sequence_number = ?",  # noqa: S608 -- column is a test parameter
            value,
        )
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == target

    async def test_text_moved_across_a_field_boundary_is_found(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "boundary.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            stored = await client.call_tool(
                "store_thought",
                {"essence": "e", "content": "c", "thought_id": "part1|part2"},
            )
            assert not stored.is_error, _text(stored)
            await _write_thoughts(client, 2)
            with contextlib.closing(sqlite3.connect(database)) as connection:
                row = connection.execute(
                    "SELECT sequence_number, mutation_type FROM journal_entry "
                    "WHERE target_id = 'part1|part2'"
                ).fetchone()
            assert row is not None
            sequence, mutation_type = row
            _change(
                database,
                "UPDATE journal_entry SET mutation_type = ?, target_id = 'part2' "
                "WHERE sequence_number = ?",
                f"{mutation_type}|part1",
                sequence,
            )
            response = await _verify(client)
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == sequence

    async def test_a_delta_rewritten_to_an_equal_value_is_found(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "whitespace.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            target, delta = _journal_rows(database)[1]
            _change(
                database,
                "UPDATE journal_entry SET delta = ? WHERE sequence_number = ?",
                json.dumps(json.loads(delta), indent=2),
                target,
            )
            response = await _verify(client)
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == target


class TestLegacyEntries:
    """Entries in the first hash format verify, are counted, and carry that format's limits."""

    @pytest.mark.parametrize("legacy", [1, 2, 3])
    async def test_a_legacy_prefix_verifies_and_is_counted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, legacy: int
    ) -> None:
        database = tmp_path / "legacy.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            _rewrite_chain(database, legacy)
            response = await _verify(client)
        assert response == {
            "status": "verified",
            "entries_checked": len(_journal_rows(database)),
            "legacy_entries": legacy,
            "first_invalid_sequence": None,
            "error": None,
            "not_checked": NOT_CHECKED,
        }

    async def test_a_first_format_row_after_a_second_format_row_is_broken(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "late-legacy.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            late = _journal_rows(database)[2][0]
            _rewrite_chain(database, 1, also_legacy=(2,))
            response = await _verify(client)
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == late
        assert response["legacy_entries"] == 1
        assert response["error"] == BROKEN_ERROR.replace("broken:", f"broken at sequence {late}:")

    async def test_a_broken_result_passes_the_stores_count_on(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "broken-count.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            _rewrite_chain(database, 2)
            target = _journal_rows(database)[3][0]
            _change(
                database,
                "UPDATE journal_entry SET mutation_type = 'x' WHERE sequence_number = ?",
                target,
            )
            response = await _verify(client)
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == target
        assert response["legacy_entries"] == 2

    async def test_the_legacy_count_is_passed_through_for_each_status(self) -> None:
        async def verify() -> JournalIntegrityResult:
            return JournalIntegrityResult(
                valid=False,
                entries_checked=5,
                first_invalid_sequence=6,
                error_message="not shown",
                legacy_entries=4,
            )

        store = cast("SqliteEngravaCore", SimpleNamespace(verify_journal=verify))
        response = await verify_journal_impl(store)
        assert response["status"] == "broken"
        assert response["legacy_entries"] == 4
        assert "not shown" not in json.dumps(response)

    @pytest.mark.parametrize(
        ("column", "value"),
        [("entry_id", "replaced"), ("created_at", "2001-01-01T00:00:00+00:00")],
    )
    async def test_the_first_format_does_not_cover_an_identifier_or_a_timestamp(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, column: str, value: str
    ) -> None:
        database = tmp_path / f"legacy-{column}.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            _rewrite_chain(database, 3)
            _change(
                database,
                f"UPDATE journal_entry SET {column} = ? WHERE sequence_number = ?",  # noqa: S608 -- column is a test parameter
                value,
                _journal_rows(database)[1][0],
            )
            response = await _verify(client)
        assert response["status"] == "verified"
        assert response["legacy_entries"] == 3

    async def test_the_first_format_does_not_cover_a_field_boundary(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "legacy-boundary.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            stored = await client.call_tool(
                "store_thought",
                {"essence": "e", "content": "c", "thought_id": "part1|part2"},
            )
            assert not stored.is_error, _text(stored)
            await _write_thoughts(client, 2)
            _rewrite_chain(database, 2)
            with contextlib.closing(sqlite3.connect(database)) as connection:
                row = connection.execute(
                    "SELECT sequence_number, mutation_type FROM journal_entry "
                    "WHERE target_id = 'part1|part2'"
                ).fetchone()
            assert row is not None
            sequence, mutation_type = row
            _change(
                database,
                "UPDATE journal_entry SET mutation_type = ?, target_id = 'part2' "
                "WHERE sequence_number = ?",
                f"{mutation_type}|part1",
                sequence,
            )
            response = await _verify(client)
        assert response["status"] == "verified"
        assert response["legacy_entries"] == 2

    async def test_the_first_format_does_not_cover_the_stored_text_of_a_delta(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "legacy-delta.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            _rewrite_chain(database, 3)
            target, delta = _journal_rows(database)[1]
            _change(
                database,
                "UPDATE journal_entry SET delta = ? WHERE sequence_number = ?",
                json.dumps(json.loads(delta), indent=2),
                target,
            )
            response = await _verify(client)
        assert response["status"] == "verified"
        assert response["legacy_entries"] == 3

    async def test_the_first_format_does_not_tell_an_empty_target_from_a_missing_one(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "legacy-target.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            target = _journal_rows(database)[1][0]
            _rewrite_chain(database, 3, {target: {"target_id": ""}})
            assert _full_rows(database)[1]["target_id"] == ""
            assert (await _verify(client))["status"] == "verified"
            _change(
                database,
                "UPDATE journal_entry SET target_id = NULL WHERE sequence_number = ?",
                target,
            )
            response = await _verify(client)
        assert response["status"] == "verified"
        assert response["legacy_entries"] == 3


class TestUnreadableRows:
    """A row that cannot be read is ``broken`` at its sequence, with nothing stored in the error."""

    @pytest.mark.parametrize(
        ("column", "value"),
        [
            ("delta", "text that is not JSON"),
            ("mutation_type", b"\xff\xfeblob"),
            ("entry_id", b"x"),
        ],
    )
    async def test_an_unreadable_column_is_broken_at_its_row(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        column: str,
        value: str | bytes,
    ) -> None:
        database = tmp_path / f"unreadable-{column}.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            target = _journal_rows(database)[1][0]
            _change(
                database,
                f"UPDATE journal_entry SET {column} = ? WHERE sequence_number = ?",  # noqa: S608 -- column is a test parameter
                value,
                target,
            )
            response = await _verify(client)
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == target
        assert response["error"] == BROKEN_ERROR.replace("broken:", f"broken at sequence {target}:")
        assert "text that is not JSON" not in json.dumps(response)
        assert column not in json.dumps(response)

    async def test_a_text_sequence_number_is_broken_with_nothing_checked(
        self, tmp_path: Path
    ) -> None:
        database = tmp_path / "text-sequence.db"
        config_path = tmp_path / "text-sequence.yaml"
        config_path.write_text(
            f"database:\n  path: {database}\njournal:\n  enabled: true\n", encoding="utf-8"
        )
        store = await SqliteEngravaCore.from_config(str(config_path))
        try:
            server = MCPServer("verify-journal-text-sequence")
            provider = StoreProvider()
            provider.set(store)
            register_tools(server, provider, read_only=False)
            async with connect_client(server) as client:
                await _write_thoughts(client, 3)
                _change(
                    database,
                    "UPDATE journal_entry SET sequence_number = 'abc' WHERE sequence_number = 2",
                )
                before = store._db.total_changes
                response = await _verify(client)
                assert store._db.total_changes == before
        finally:
            await store.close()
        assert response == {
            "status": "broken",
            "entries_checked": 0,
            "legacy_entries": 0,
            "first_invalid_sequence": None,
            "error": BROKEN_ERROR,
            "not_checked": NOT_CHECKED,
        }
        assert "abc" not in json.dumps(response)
        assert "sequence_number" not in json.dumps(response)


class TestConcurrentAppend:
    """The check covers the journal as recorded when it starts."""

    async def test_an_entry_added_while_it_runs_is_left_to_the_next_call(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "concurrent.db"
        _use_journal_config(monkeypatch, database)
        original = JournalWriter._text_codec
        armed = False
        appended: list[int] = []

        async def paused(self: JournalWriter) -> str:
            nonlocal armed
            if armed:
                armed = False
                # The walk has read its upper bound; add an entry and damage it.
                stored = await client.call_tool(
                    "store_thought", {"essence": "late", "content": "late"}
                )
                assert not stored.is_error, _text(stored)
                added = _journal_rows(database)[-1][0]
                appended.append(added)
                _change(
                    database,
                    "UPDATE journal_entry SET delta = 'damaged' WHERE sequence_number = ?",
                    added,
                )
            return await original(self)

        monkeypatch.setattr(JournalWriter, "_text_codec", paused)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 3)
            before = len(_journal_rows(database))
            armed = True
            first = await _verify(client)
            assert appended, "the entry was never added during the walk"
            second = await _verify(client)
        assert first["status"] == "verified"
        assert first["entries_checked"] == before
        assert second["status"] == "broken"
        assert second["first_invalid_sequence"] == appended[0]


class TestAWriteOverAnUnreadableTail:
    """A journaled write over a chain tail whose hash cannot be read is refused by name."""

    async def test_store_thought_reports_a_journal_entry_and_no_stored_text(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "tail.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 2)
            tail = _journal_rows(database)[-1][0]
            _change(
                database,
                "UPDATE journal_entry SET entry_hash = ? WHERE sequence_number = ?",
                b"\xff\xfeplanted",
                tail,
            )
            refused = await client.call_tool(
                "store_thought", {"essence": "after", "content": "after"}
            )
            with contextlib.closing(sqlite3.connect(database)) as connection:
                written = connection.execute(
                    "SELECT COUNT(*) FROM thought WHERE essence = 'after'"
                ).fetchone()
        assert refused.is_error
        text = _text(refused)
        assert "A journal entry could not be read" in text
        assert "planted" not in text
        assert "entry_hash" not in text
        # engrava rolls the whole write back: the thought is not stored either.
        assert written == (0,)


class TestTheDescriptionAndReadme:
    """The description and README state the second format and the limits of the check."""

    FACTS = (
        "including its identifier and timestamp",
        "Entries written before engrava 0.8.0 verify in the earlier format",
        "identifiers, timestamps, field boundaries or the exact stored text of their change",
        (
            "(an equal JSON value written differently, or an empty value in place of a "
            "missing one, still verifies)"
        ),
        "legacy_entries",
        "cannot be read",
        "removed from the end of the journal",
        "rewritten with every hash recomputed",
        "added while it runs is checked by the next call",
    )

    async def test_the_description_states_them(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_bare_route(monkeypatch, tmp_path / "covers.db")
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "verify_journal")
        assert tool.description is not None
        for fact in self.FACTS:
            assert fact in tool.description, fact
        assert "not escaped" not in tool.description
        assert "are not part of the hash" not in tool.description

    def test_the_readme_states_them_too(self) -> None:
        readme = " ".join(README.read_text(encoding="utf-8").split())
        for fact in self.FACTS:
            assert fact.replace("legacy_entries", "`legacy_entries`") in readme, fact
        assert "not escaped" not in readme
        assert "are not part of the hash" not in readme


class TestTheVocabulary:
    """The journal check is described as tamper-evident and as an integrity check."""

    @staticmethod
    def _assert_clean(text: str) -> None:
        lowered = text.lower()
        for word in RESERVED_WORDS:
            assert word not in lowered, f"{word!r} appears at {lowered.index(word)}"

    async def test_the_name_description_and_schema(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_bare_route(monkeypatch, tmp_path / "words.db")
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "verify_journal")
        assert tool.description is not None
        for text in (tool.name, tool.description, json.dumps(tool.input_schema)):
            self._assert_clean(text)
        assert "tamper-evident" in tool.description
        assert "integrity" in tool.description

    async def test_every_message_the_tool_returns(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "messages.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            empty = await _verify(client)
            await _write_thoughts(client, 2)
            verified = await _verify(client)
            target = _journal_rows(database)[0][0]
            _change(
                database,
                "UPDATE journal_entry SET mutation_type = 'x' WHERE sequence_number = ?",
                target,
            )
            broken = await _verify(client)
        for response in (empty, verified, broken):
            self._assert_clean(json.dumps(response))

    @pytest.mark.parametrize("column", ["entry_hash", "parent_hash"])
    async def test_a_corrupted_hash_does_not_reach_the_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, column: str
    ) -> None:
        database = tmp_path / f"corrupt-{column}.db"
        _use_journal_config(monkeypatch, database)
        planted = "audit audited auditable attest compliance retention"
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 3)
            target = _journal_rows(database)[1][0]
            _change(
                database,
                f"UPDATE journal_entry SET {column} = ? WHERE sequence_number = ?",  # noqa: S608 -- column is a test parameter
                planted,
                target,
            )
            response = await _verify(client)
        assert response["status"] == "broken"
        assert response["first_invalid_sequence"] == target
        assert isinstance(response["error"], str)
        assert str(target) in response["error"]
        assert planted not in json.dumps(response)
        self._assert_clean(json.dumps(response))

    def test_the_readme(self) -> None:
        readme = README.read_text(encoding="utf-8")
        self._assert_clean(readme)
        paragraph = re.search(r"`verify_journal` takes no arguments.*?\n\n", readme, re.DOTALL)
        assert paragraph is not None
        assert "tamper-evident" in paragraph.group(0)
        assert "integrity" in paragraph.group(0)

    def test_the_readme_states_the_facts_the_description_does(self) -> None:
        readme = README.read_text(encoding="utf-8")
        for fact in (
            "reads the whole journal, one hash\nper entry",
            "`verified`",
            "`broken`",
            "`empty`",
            "`not_checked`",
            "a journal rewritten with\nevery hash recomputed",
            "not\noffered in read-only mode",
        ):
            assert fact in readme, fact
        assert "`verify_journal`\n  (reads only" in readme
