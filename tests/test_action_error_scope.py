"""The action tools' own error handling stays with the action tools.

* An integrity error ``store_action`` does not recognise (any code but a taken primary key
  or an unknown thought, or no code at all) reaches the caller unchanged, never worded as an
  edge's duplicate.
* ``ActionNotFoundError`` is worded for the action tools only.  A configured thought hook
  that raises it is answered exactly as it was before the action tools existed.
"""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, NoReturn

import pytest
from engrava import ActionNotFoundError, DefaultEngravaHooks, SqliteEngravaCore, ThoughtRecord

from tests.conftest import make_thought
from tests.test_errors import (
    _client_for,
    _error_text,
    _expected_store_residual_message,
    _hooks_store,
    _RaisingHooks,
)

if TYPE_CHECKING:
    from engrava import ActionRecord

ACTION = {"source_thought_id": "t1", "action_type": "TOOL_CALL", "intent": "same intent"}
EDGE_WORDS = ("edge", "(source, target, type)", "already links")


async def _seeded(store: SqliteEngravaCore) -> None:
    await store.create_thought(make_thought("t1", essence="e", content="c"))


class TestAnUnrecognisedIntegrityErrorIsNotWordedAsAnEdge:
    async def test_a_real_unique_index_on_another_column(self) -> None:
        async with _hooks_store(DefaultEngravaHooks()) as store:
            await _seeded(store)
            await store._db.execute("CREATE UNIQUE INDEX ux_action_intent ON action(intent)")
            await store._db.commit()
            async with _client_for(store) as client:
                first = await client.call_tool("store_action", {**ACTION, "action_id": "a1"})
                second = await client.call_tool("store_action", {**ACTION, "action_id": "a2"})
            rows = await store._db.execute_fetchall("SELECT action_id FROM action")
        assert not first.is_error
        assert second.is_error
        text = _error_text(second.content)
        assert text == "Error executing tool store_action"
        assert [row[0] for row in rows] == ["a1"]

    @pytest.mark.parametrize(
        "code", [None, sqlite3.SQLITE_CONSTRAINT_UNIQUE, sqlite3.SQLITE_CONSTRAINT_CHECK]
    )
    async def test_an_error_with_unique_text_and_any_other_code_or_none(
        self, monkeypatch: pytest.MonkeyPatch, code: int | None
    ) -> None:
        failure = sqlite3.IntegrityError("UNIQUE constraint failed: action.intent")
        if code is not None:
            failure.sqlite_errorcode = code

        async def _refuse(self: SqliteEngravaCore, record: ActionRecord) -> NoReturn:
            raise failure

        monkeypatch.setattr(SqliteEngravaCore, "create_action", _refuse)
        async with _hooks_store(DefaultEngravaHooks()) as store:
            await _seeded(store)
            async with _client_for(store) as client:
                result = await client.call_tool("store_action", ACTION)
        assert result.is_error
        text = _error_text(result.content)
        assert text == "Error executing tool store_action"
        assert not any(word in text for word in EDGE_WORDS)

    async def test_link_thoughts_keeps_its_own_wording(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failure = sqlite3.IntegrityError("UNIQUE constraint failed: edge.edge_id")
        failure.sqlite_errorcode = sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY

        async def _refuse(self: SqliteEngravaCore, *args: object) -> NoReturn:
            raise failure

        monkeypatch.setattr(SqliteEngravaCore, "create_edge", _refuse)
        async with (
            _hooks_store(DefaultEngravaHooks()) as store,
            _client_for(store) as client,
        ):
            result = await client.call_tool(
                "link_thoughts",
                {"from_thought_id": "a", "to_thought_id": "b", "edge_type": "ASSOCIATED"},
            )
        assert "edge_id already exists" in _error_text(result.content)


class _RetrievalHooks(DefaultEngravaHooks):
    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        missing = "hook-action"
        raise ActionNotFoundError(missing)


class TestActionNotFoundFromAThoughtHook:
    """Answered as the tools answered it before the action tools existed."""

    async def test_get_thought_with_a_retrieval_hook(self) -> None:
        async with _hooks_store(_RetrievalHooks()) as store:
            await store.create_thought(make_thought("t1", essence="e", content="c"))
            async with _client_for(store) as client:
                result = await client.call_tool("get_thought", {"thought_id": "t1"})
        assert result.is_error
        assert _error_text(result.content) == "Error executing tool get_thought"

    async def test_store_thought_with_a_post_commit_store_hook(self) -> None:
        hooks = _RaisingHooks(trigger_content="boom", raises=ActionNotFoundError("hook-action"))
        async with _hooks_store(hooks) as store:
            async with _client_for(store) as client:
                result = await client.call_tool(
                    "store_thought",
                    {"essence": "e", "content": "boom", "thought_id": "t-hook"},
                )
            stored = await store.get_thought("t-hook")
        assert stored is not None
        assert result.is_error
        assert _error_text(result.content) == (
            "Error executing tool store_thought: " + _expected_store_residual_message("t-hook")
        )

    async def test_update_action_still_words_it(self) -> None:
        async with (
            _hooks_store(DefaultEngravaHooks()) as store,
            _client_for(store) as client,
        ):
            result = await client.call_tool(
                "update_action", {"action_id": "nope", "status": "FAILED"}
            )
        assert _error_text(result.content) == (
            "Error executing tool update_action: No action has the action_id 'nope'. "
            "Find a thought's actions with get_actions."
        )
