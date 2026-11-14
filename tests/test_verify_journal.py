"""``verify_journal`` checks the integrity of the journal's hash chain.

What these tests pin, over the wire unless a test says otherwise:

* the tool takes no arguments, carries the read-only hint, and exists only in
  read-write mode;
* ``empty`` on a store with no journal entries, whatever the store says about validity;
* ``verified`` on a journal-enabled store after a few writes, also once the store is
  reopened with journaling off;
* ``broken`` after one journal row is changed in the database, with
  ``first_invalid_sequence`` naming it;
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

#: What no check of a hash chain can cover.
NOT_CHECKED = ["entries removed from the end of the journal", "entry timestamps"]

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
            "first_invalid_sequence": None,
            "error": None,
            "not_checked": NOT_CHECKED,
        }

    @pytest.mark.parametrize("valid", [True, False])
    async def test_zero_entries_is_empty_whatever_the_store_says_about_validity(
        self, valid: bool
    ) -> None:
        async def verify() -> JournalIntegrityResult:
            return JournalIntegrityResult(valid=valid, entries_checked=0)

        store = cast("SqliteEngravaCore", SimpleNamespace(verify_journal=verify))
        response = await verify_journal_impl(store)
        assert response["status"] == "empty"
        assert response["entries_checked"] == 0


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


class TestWhatTheHashCovers:
    """The hash covers content and linkage; an entry identifier is outside it."""

    async def test_changing_only_an_entry_identifier_still_verifies(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        database = tmp_path / "entry-id.db"
        _use_journal_config(monkeypatch, database)
        async with connect_client(build_server()) as client:
            await _write_thoughts(client, 4)
            _change(
                database,
                "UPDATE journal_entry SET entry_id = 'replaced' WHERE sequence_number = 2",
            )
            response = await _verify(client)
        assert response["status"] == "verified"

    async def test_the_description_and_readme_say_so(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _use_bare_route(monkeypatch, tmp_path / "covers.db")
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "verify_journal")
        assert tool.description is not None
        assert "entry identifiers, which are not part of the hash" in tool.description
        assert "that is not escaped, so text moved from one field into the next is not" in (
            tool.description
        )
        readme = README.read_text(encoding="utf-8")
        assert "Entry identifiers and timestamps are not part of the hash." in readme
        assert "separator that is not escaped, so text moved from one field into the next" in readme
        assert "a change to those" not in tool.description
        assert "a change to those" not in readme

    async def test_text_moved_across_a_field_boundary_still_verifies(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The hash joins the fields with a separator that is not escaped, so moving
        # text from the target into the mutation type leaves the joined text alone.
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
        assert response["status"] == "verified"
        assert response["entries_checked"] == len(_journal_rows(database))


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
            "entries removed from the end of the journal, and entry timestamps",
            "not\noffered in read-only mode",
        ):
            assert fact in readme, fact
        assert "`verify_journal`\n  (reads only" in readme
