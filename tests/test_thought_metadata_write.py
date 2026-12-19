"""``store_thought`` and ``update_thought`` write metadata, visibility and scope.

Every test drives the registered tool over the MCP wire against a real in-memory
store and reads the stored row back with raw SQL, never from the tool's own answer
alone.  Each case that must leave a thought alone seeds a second thought and checks
it did not move.

* **Write side.**  A round trip, the defaults, every refusal (with nothing stored),
  and deduplication inside one scope.
* **``update_thought`` keeps the scope.**  The metadata replaces the stored mapping
  and the stored scope is carried; the carry reads the stored row, not a hook's
  view of it; the write is guarded by the revision read first.
* **A failure after the commit** is answered from one read of the stored row, which
  now compares metadata and visibility.
* **A scope written before the grammar existed** can still be left alone, and a
  change to its metadata gets its own sentence.
* **Size and filter-value refusals** name the thought's metadata and the argument.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

import pytest
from engrava import Priority, ThoughtRecord
from engrava.domain.scope import first_pair_wins
from mcp.server.mcpserver.exceptions import ToolError

from engrava_mcp import errors
from engrava_mcp.errors import _clear_and_value_message, _damaged_record_message
from engrava_mcp.tools import filters
from engrava_mcp.tools.thoughts import list_memory_impl, store_thought_impl
from tests.scope_support import (
    Hooks,
    call,
    count_thoughts,
    error_text,
    fail_after_commit,
    open_store,
    payload,
    put,
    set_metadata_json,
    stored,
)

if TYPE_CHECKING:
    from types import ModuleType

    from engrava import SqliteEngravaCore

#: What a refusal of a scope name says, after the tool prefix.
SCOPE_SENTENCE = (
    "scope must be a name of 1 to 64 characters of lowercase letters, digits and the "
    "characters _ . : -, starting with a letter or a digit."
)

NESTED = {"team": "it", "source": {"kind": "doc", "page": 3}}


class TestStoreThoughtRoundTrip:
    """Metadata, visibility and scope are stored, read back, and echoed."""

    async def test_all_three_are_stored_and_read_back(self) -> None:
        async with open_store() as store:
            result = await call(
                store,
                "store_thought",
                {
                    "essence": "e",
                    "content": "c",
                    "thought_id": "t1",
                    "metadata": NESTED,
                    "visibility": "private",
                    "scope": "role-a",
                },
            )
            summary = payload(result)["thought"]
            row = await stored(store, "t1")
            read_back = payload(await call(store, "get_thought", {"thought_id": "t1"}))["thought"]
        assert row["metadata"] == {**NESTED, "scope": "role-a"}
        assert row["visibility"] == "private"
        assert read_back["metadata"] == {**NESTED, "scope": "role-a"}
        assert read_back["visibility"] == "private"
        assert (summary["scope"], summary["visibility"]) == ("role-a", "private")

    async def test_without_them_the_thought_has_no_metadata_and_the_default_scope(self) -> None:
        async with open_store() as store:
            summary = payload(
                await call(
                    store, "store_thought", {"essence": "e", "content": "c", "thought_id": "t"}
                )
            )["thought"]
            row = await stored(store, "t")
        assert row["metadata"] == {}
        assert row["visibility"] == "selective"
        assert (summary["scope"], summary["visibility"]) == (None, "selective")

    async def test_a_null_for_each_is_the_same_as_leaving_it_out(self) -> None:
        async with open_store() as store:
            await call(
                store,
                "store_thought",
                {
                    "essence": "e",
                    "content": "c",
                    "thought_id": "t",
                    "metadata": None,
                    "visibility": None,
                    "scope": None,
                },
            )
            row = await stored(store, "t")
        assert (row["metadata"], row["visibility"]) == ({}, "selective")


REFUSED_ON_STORE: list[tuple[str, dict[str, Any], str]] = [
    ("scope with a capital and a space", {"scope": "Role A"}, SCOPE_SENTENCE),
    ("an empty scope", {"scope": ""}, SCOPE_SENTENCE),
    ("a scope that starts with a hyphen", {"scope": "-a"}, SCOPE_SENTENCE),
    ("a scope of 65 characters", {"scope": "a" * 65}, SCOPE_SENTENCE),
    (
        "a top-level key outside the pattern",
        {"metadata": {"a-b": 1}},
        "A key in metadata may use letters, digits and underscores only.",
    ),
    (
        "an array at the top level",
        {"metadata": {"a": [1]}},
        "A value in metadata must be text, a number, true, false, null or an object.",
    ),
    (
        "a top-level scope key",
        {"metadata": {"scope": "role-a"}},
        (
            "metadata cannot hold the key 'scope'. Set a thought's scope with the scope "
            "argument of store_thought; update_thought keeps the scope the thought has. "
            "Nothing was changed."
        ),
    ),
    (
        "an array nested one level down",
        {"metadata": {"a": {"b": [1]}}},
        "metadata at 'a.b' is a list, and metadata does not take lists. Nothing was changed.",
    ),
    (
        "a nested key outside the pattern",
        {"metadata": {"a": {"b-c": 1}}},
        (
            "metadata at 'a.b-c' is not a field name: use letters, digits and underscores. "
            "Nothing was changed."
        ),
    ),
    (
        "an array two levels down",
        {"metadata": {"a": {"b": {"c": [{"d": 1}]}}}},
        "metadata at 'a.b.c' is a list, and metadata does not take lists. Nothing was changed.",
    ),
]


class TestStoreThoughtRefusals:
    """Each refusal names the argument or the dotted path, and nothing is stored."""

    @pytest.mark.parametrize(
        ("extra", "sentence"),
        [pytest.param(extra, sentence, id=label) for label, extra, sentence in REFUSED_ON_STORE],
    )
    async def test_the_call_is_refused_and_nothing_is_stored(
        self, extra: dict[str, Any], sentence: str
    ) -> None:
        async with open_store() as store:
            await put(store, "bystander")
            result = await call(
                store,
                "store_thought",
                {"essence": "e", "content": "c", "thought_id": "refused", **extra},
            )
            count = await count_thoughts(store)
            bystander = await stored(store, "bystander")
        assert result.is_error is True
        assert error_text(result) == f"Error executing tool store_thought: {sentence}"
        assert count == 1
        assert bystander["metadata"] == {}

    async def test_a_value_that_is_not_json_is_refused_by_the_body(self) -> None:
        # No JSON document carries a set, so this is only reachable by a direct call.
        async with open_store() as store:
            with pytest.raises(ToolError, match="is not text, a number, true, false, null or an"):
                await store_thought_impl(store, "e", "c", metadata={"a": {1, 2}})
            assert await count_thoughts(store) == 0

    async def test_a_number_that_is_not_finite_is_refused_by_the_body(self) -> None:
        # JSON has no NaN, and the wire carries it as null, so only a direct call reaches this.
        async with open_store() as store:
            with pytest.raises(
                ToolError, match=re.escape("metadata at 'a.b' is not a finite number")
            ):
                await store_thought_impl(store, "e", "c", metadata={"a": {"b": float("nan")}})
            assert await count_thoughts(store) == 0


class TestDeduplicationStaysInsideOneScope:
    """The same content in two scopes is two thoughts, and a hit changes nothing."""

    async def test_two_scopes_two_thoughts_and_a_third_call_returns_the_first(self) -> None:
        arguments = {"essence": "e", "content": "the same content", "deduplicate": True}
        async with open_store() as store:
            first = payload(
                await call(
                    store,
                    "store_thought",
                    {
                        **arguments,
                        "scope": "role-a",
                        "metadata": {"m": 1},
                        "visibility": "private",
                    },
                )
            )["thought"]
            second = payload(await call(store, "store_thought", {**arguments, "scope": "role-b"}))[
                "thought"
            ]
            third = payload(
                await call(
                    store,
                    "store_thought",
                    {
                        **arguments,
                        "scope": "role-a",
                        "metadata": {"m": 2},
                        "visibility": "public",
                    },
                )
            )["thought"]
            row = await stored(store, first["thought_id"])
            count = await count_thoughts(store)
        assert first["thought_id"] != second["thought_id"]
        assert third["thought_id"] == first["thought_id"]
        assert count == 2
        assert row["metadata"] == {"m": 1, "scope": "role-a"}
        assert row["visibility"] == "private"
        assert (third["scope"], third["visibility"]) == ("role-a", "private")


TARGET = "target"
BYSTANDER = "bystander"


async def _seed_pair(store: SqliteEngravaCore) -> None:
    """Seed a target in ``role-a`` and a bystander in ``role-b``, each with metadata."""
    await put(store, TARGET, scope="role-a", metadata={"x": 1})
    await put(store, BYSTANDER, scope="role-b", metadata={"x": 9})


async def _update(store: SqliteEngravaCore, **arguments: Any) -> Any:  # noqa: ANN401 -- a result
    """Call ``update_thought`` on the target over the wire."""
    return await call(store, "update_thought", {"thought_id": TARGET, **arguments})


class TestUpdateThoughtKeepsTheScope:
    """The metadata replaces the stored mapping whole, and the stored scope is carried."""

    async def test_metadata_replaces_the_mapping_and_the_scope_stays(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            result = await _update(store, metadata={"y": 2})
            target = await stored(store, TARGET)
            bystander = await stored(store, BYSTANDER)
        assert target["metadata"] == {"y": 2, "scope": "role-a"}
        assert bystander["metadata"] == {"x": 9, "scope": "role-b"}
        assert payload(result)["thought"]["scope"] == "role-a"

    async def test_clearing_the_metadata_keeps_only_the_scope(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            await _update(store, clear=["metadata"])
            target = await stored(store, TARGET)
            bystander = await stored(store, BYSTANDER)
        assert target["metadata"] == {"scope": "role-a"}
        assert bystander["metadata"] == {"x": 9, "scope": "role-b"}

    async def test_clearing_the_metadata_of_a_default_scope_thought_leaves_nothing(self) -> None:
        async with open_store() as store:
            await put(store, TARGET, metadata={"x": 1})
            await put(store, BYSTANDER, scope="role-b", metadata={"x": 9})
            result = await _update(store, clear=["metadata"])
            target = await stored(store, TARGET)
            bystander = await stored(store, BYSTANDER)
        assert target["metadata"] == {}
        assert bystander["metadata"] == {"x": 9, "scope": "role-b"}
        assert payload(result)["thought"]["scope"] is None

    async def test_an_empty_mapping_empties_the_metadata_apart_from_the_scope(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            await _update(store, metadata={})
            target = await stored(store, TARGET)
        assert target["metadata"] == {"scope": "role-a"}

    async def test_a_scope_key_in_the_metadata_is_refused_and_nothing_changes(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            result = await _update(store, metadata={"scope": "role-b"})
            target = await stored(store, TARGET)
        assert result.is_error is True
        assert "metadata cannot hold the key 'scope'" in error_text(result)
        assert target["metadata"] == {"x": 1, "scope": "role-a"}

    async def test_a_value_and_a_clear_of_the_metadata_are_refused(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            result = await _update(store, metadata={"y": 2}, clear=["metadata"])
            target = await stored(store, TARGET)
        assert result.is_error is True
        assert error_text(result) == (
            f"Error executing tool update_thought: {_clear_and_value_message('metadata')}"
        )
        assert target["metadata"] == {"x": 1, "scope": "role-a"}

    async def test_visibility_changes_the_field_and_null_leaves_it(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            changed = await _update(store, visibility="private")
            after_change = (await stored(store, TARGET))["visibility"]
            kept = await _update(store, visibility=None, priority="P1")
            after_null = await stored(store, TARGET)
            bystander = await stored(store, BYSTANDER)
        assert after_change == "private"
        assert payload(changed)["thought"]["visibility"] == "private"
        assert after_null["visibility"] == "private"
        assert after_null["priority"] == "P1"
        assert payload(kept)["thought"]["visibility"] == "private"
        assert bystander["visibility"] == "selective"
        assert after_null["metadata"] == {"x": 1, "scope": "role-a"}

    async def test_an_unknown_thought_is_the_not_found_message(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            result = await call(
                store, "update_thought", {"thought_id": "nowhere", "metadata": {"y": 2}}
            )
        assert result.is_error is True
        assert "No thought exists with id 'nowhere'" in error_text(result)

    async def test_the_metadata_of_a_thought_deleted_before_the_carry_read_is_not_found(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            real = store.get_thought_versioned

            async def _delete_after_the_token(thought_id: str) -> Any:  # noqa: ANN401 -- engrava's
                versioned = await real(thought_id)
                await store.delete_thought(thought_id)
                return versioned

            monkeypatch.setattr(store, "get_thought_versioned", _delete_after_the_token)
            result = await _update(store, metadata={"y": 2})
        assert result.is_error is True
        assert "No thought exists with id 'target'" in error_text(result)


class TestTheCarriedScopeComesFromTheStoredRow:
    """A hook that rewrites the returned record cannot rewrite the stored scope."""

    @pytest.mark.parametrize(
        "rewrite_name",
        ["replaces the scope", "removes the scope"],
    )
    async def test_the_stored_scope_survives_a_hook_that_changes_what_get_thought_returns(
        self, rewrite_name: str
    ) -> None:
        hooks = Hooks()
        async with open_store(hooks=hooks) as store:
            await _seed_pair(store)

            def replace(thought: ThoughtRecord) -> ThoughtRecord:
                return thought.model_copy(
                    update={"metadata": {**thought.metadata, "scope": "role-b"}}
                )

            def remove(thought: ThoughtRecord) -> ThoughtRecord:
                without = {k: v for k, v in thought.metadata.items() if k != "scope"}
                return thought.model_copy(update={"metadata": without})

            hooks.rewrite = replace if rewrite_name == "replaces the scope" else remove
            versioned = await store.get_thought_versioned(TARGET)
            assert versioned is not None
            assert versioned.record.metadata.get("scope") != "role-a"  # the hook acts
            result = await _update(store, metadata={"y": 2})
            target = await stored(store, TARGET)
        assert result.is_error is False
        assert target["metadata"] == {"y": 2, "scope": "role-a"}
        assert payload(result)["thought"]["scope"] == "role-a"


class TestTheWriteIsGuardedByTheRevisionReadFirst:
    """Another writer between the token and the write makes engrava refuse and write nothing."""

    async def test_a_change_between_the_token_and_the_write_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            real = store.execute_mindql
            calls = {"count": 0}

            async def _another_writer_after_the_carry_read(
                query: Any,  # noqa: ANN401 -- engrava's parsed query
                **kwargs: Any,  # noqa: ANN401 -- forwarded untouched
            ) -> Any:  # noqa: ANN401 -- engrava's result
                result = await real(query, **kwargs)
                calls["count"] += 1
                if calls["count"] == 1:
                    await store.update_thought(TARGET, priority=Priority.P1)
                return result

            monkeypatch.setattr(store, "execute_mindql", _another_writer_after_the_carry_read)
            result = await _update(store, metadata={"y": 2})
            target = await stored(store, TARGET)
        assert result.is_error is True
        assert error_text(result) == (
            "Error executing tool update_thought: A read just now does not show the requested "
            "values for 'target', and whether this call applied them could not be confirmed. "
            "Another write changed the thought. Read the thought with get_thought before retrying."
        )
        assert target["priority"] == "P1"  # the other writer's change stands
        assert target["metadata"] == {"x": 1, "scope": "role-a"}  # this call wrote nothing

    async def test_the_guard_is_not_armed_for_a_call_that_does_not_touch_the_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            seen: list[Any] = []
            real = store.update_thought

            async def _record(thought_id: str, **changes: Any) -> Any:  # noqa: ANN401 -- engrava's
                seen.append(changes.get("expected_revision"))
                return await real(thought_id, **changes)

            monkeypatch.setattr(store, "update_thought", _record)
            await _update(store, priority="P1")
            await _update(store, metadata={"y": 2})
        assert seen[0] is None
        assert seen[1] is not None


class TestAFailureAfterTheCommitIsAnsweredFromTheStoredRow:
    """Metadata and visibility are compared as the stored row holds them."""

    async def test_every_value_in_place(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            fail_after_commit(store, monkeypatch)
            result = await _update(store, metadata={"y": 2}, visibility="public")
            target = await stored(store, TARGET)
        assert target["metadata"] == {"y": 2, "scope": "role-a"}
        assert result.is_error is True
        assert error_text(result) == (
            "Error executing tool update_thought: A read just now found the requested values "
            "in place for 'target', so the call need not be repeated. The call itself still "
            "reported an error."
        )

    async def test_the_metadata_changed_by_another_write_before_the_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)

            async def _another_writer() -> None:
                await set_metadata_json(store, TARGET, json.dumps({"z": 3, "scope": "role-a"}))

            fail_after_commit(store, monkeypatch, before=_another_writer)
            result = await _update(store, metadata={"y": 2})
        assert result.is_error is True
        assert error_text(result) == (
            "Error executing tool update_thought: A read just now does not show the requested "
            "values for 'target', and whether this call applied them could not be confirmed. "
            "Read the thought with get_thought before retrying."
        )

    async def test_the_visibility_changed_by_another_write_before_the_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)

            async def _another_writer() -> None:
                await store._db.execute(
                    "UPDATE thought SET visibility = 'public' WHERE thought_id = ?", (TARGET,)
                )
                await store._db.commit()

            fail_after_commit(store, monkeypatch, before=_another_writer)
            result = await _update(store, visibility="private")
        assert "does not show the requested values" in error_text(result)

    async def test_a_cleared_metadata_in_place(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            fail_after_commit(store, monkeypatch)
            result = await _update(store, clear=["metadata"])
            target = await stored(store, TARGET)
        assert target["metadata"] == {"scope": "role-a"}
        assert "found the requested values in place" in error_text(result)

    async def test_a_cleared_metadata_of_a_default_scope_thought_in_place(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await put(store, TARGET, metadata={"x": 1})
            fail_after_commit(store, monkeypatch)
            result = await _update(store, clear=["metadata"])
            target = await stored(store, TARGET)
        assert target["metadata"] == {}
        assert "found the requested values in place" in error_text(result)

    async def test_a_cleared_metadata_changed_by_another_write_before_the_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)

            async def _another_writer() -> None:
                await set_metadata_json(store, TARGET, json.dumps({"z": 3, "scope": "role-a"}))

            fail_after_commit(store, monkeypatch, before=_another_writer)
            result = await _update(store, clear=["metadata"])
        assert "does not show the requested values" in error_text(result)

    @pytest.mark.parametrize(
        "damage",
        ["{not json", "[1, 2]", "null"],
        ids=["not-json", "an-array", "a-null"],
    )
    async def test_a_metadata_json_that_does_not_decode_is_the_read_failing(
        self, monkeypatch: pytest.MonkeyPatch, damage: str
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)

            async def _damage_the_row() -> None:
                await set_metadata_json(store, TARGET, damage)

            fail_after_commit(store, monkeypatch, before=_damage_the_row)
            result = await _update(store, metadata={"y": 2})
        assert result.is_error is True
        assert error_text(result) == (
            "Error executing tool update_thought: Whether the change to 'target' is in place "
            "could not be confirmed, because the confirming read failed too. Read the thought "
            "back with get_thought before retrying."
        )

    async def test_a_stored_metadata_json_that_does_not_decode_is_the_damaged_record_message(
        self,
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            await set_metadata_json(store, TARGET, "{not json")
            result = await _update(store, metadata={"y": 2})
            row = await store._db.execute_fetchall(
                "SELECT metadata_json FROM thought WHERE thought_id = ?", (TARGET,)
            )
        assert result.is_error is True
        assert error_text(result) == (
            f"Error executing tool update_thought: {_damaged_record_message('thought')}"
        )
        assert row[0][0] == "{not json"

    async def test_a_carry_read_that_finds_the_column_damaged_after_the_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            real = store.get_thought_versioned

            async def _damage_after_the_token(thought_id: str) -> Any:  # noqa: ANN401 -- engrava's
                versioned = await real(thought_id)
                await set_metadata_json(store, thought_id, "{not json")
                return versioned

            monkeypatch.setattr(store, "get_thought_versioned", _damage_after_the_token)
            result = await _update(store, metadata={"y": 2})
            row = await store._db.execute_fetchall(
                "SELECT metadata_json FROM thought WHERE thought_id = ?", (TARGET,)
            )
        assert error_text(result) == (
            f"Error executing tool update_thought: {_damaged_record_message('thought')}"
        )
        assert row[0][0] == "{not json"

    async def test_no_key_error_on_a_failure_that_names_the_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The read-back used to index its columns by the update's field names, and the
        # metadata column is called metadata_json.
        async with open_store() as store:
            await _seed_pair(store)
            fail_after_commit(store, monkeypatch)
            result = await _update(store, metadata={"y": 2})
        assert "KeyError" not in error_text(result)
        assert "found the requested values in place" in error_text(result)


class TestAStoredScopeOutsideTheGrammar:
    """A thought written before 0.8.0 can hold any value at ``scope``."""

    LEGACY = '{"scope": 1}'

    async def test_a_metadata_change_is_answered_with_the_repair_sentence_and_the_row_stays(
        self,
    ) -> None:
        async with open_store() as store:
            await put(store, TARGET)
            await set_metadata_json(store, TARGET, self.LEGACY)
            result = await _update(store, metadata={"y": 2})
            row = await store._db.execute_fetchall(
                "SELECT metadata_json FROM thought WHERE thought_id = ?", (TARGET,)
            )
        assert result.is_error is True
        assert error_text(result) == (
            "Error executing tool update_thought: A read just now does not show the requested "
            "values for 'target', and whether this call applied them could not be confirmed. "
            "The thought's stored scope is not valid in this version, and it can be repaired "
            "only outside this server. Read the thought with get_thought before retrying."
        )
        assert row[0][0] == self.LEGACY

    async def test_clearing_the_metadata_is_refused_by_engrava_and_the_read_finds_the_row_as_asked(
        self,
    ) -> None:
        # The carried scope is the stored one, so the mapping the call asks for is the
        # stored one and the read-back finds it in place, though engrava refused the write.
        async with open_store() as store:
            await put(store, TARGET)
            await set_metadata_json(store, TARGET, self.LEGACY)
            result = await _update(store, clear=["metadata"])
            row = await stored(store, TARGET)
        assert result.is_error is True
        assert "found the requested values in place" in error_text(result)
        assert row["metadata"] == {"scope": 1}

    async def test_a_change_that_does_not_touch_the_metadata_succeeds(self) -> None:
        async with open_store() as store:
            await put(store, TARGET)
            await set_metadata_json(store, TARGET, self.LEGACY)
            result = await _update(store, priority="P1")
            row = await stored(store, TARGET)
        assert result.is_error is False
        assert row["priority"] == "P1"
        assert row["metadata"] == {"scope": 1}

    async def test_the_sentence_is_not_added_to_a_failure_of_a_thought_with_a_valid_scope(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await _seed_pair(store)

            async def _another_writer() -> None:
                await set_metadata_json(store, TARGET, json.dumps({"z": 3}))

            fail_after_commit(store, monkeypatch, before=_another_writer)
            result = await _update(store, metadata={"y": 2})
        assert "not valid in this version" not in error_text(result)


class TestOversizedMetadataNamesTheThoughtsMetadata:
    """The size message names the thought's metadata; an edge keeps its own wording."""

    BIG: ClassVar[dict[str, str]] = {"a": "x" * 70_000}
    SIZE = (
        "Thought metadata is too large: 70009 bytes were supplied, but the maximum is 65536 "
        "bytes. Store less data in metadata, or keep the bulk of it in content or in your own "
        "system and store only a reference here."
    )

    async def test_store_thought(self) -> None:
        async with open_store() as store:
            result = await call(
                store, "store_thought", {"essence": "e", "content": "c", "metadata": self.BIG}
            )
            count = await count_thoughts(store)
        assert error_text(result) == f"Error executing tool store_thought: {self.SIZE}"
        assert count == 0

    async def test_update_thought(self) -> None:
        async with open_store() as store:
            await _seed_pair(store)
            result = await _update(store, metadata=self.BIG)
            target = await stored(store, TARGET)
        assert result.is_error is True
        text = error_text(result)
        assert text.startswith(
            "Error executing tool update_thought: A read just now does not show the requested "
            "values for 'target', and whether this call applied them could not be confirmed. "
            "Thought metadata is too large: "
        )
        # The size is the carried scope's bytes more than the metadata sent.
        assert re.search(
            r"too large: \d+ bytes were supplied, but the maximum is 65536 bytes", text
        )
        assert text.endswith(
            ". Store less data in metadata, or keep the bulk of it in content or in your own "
            "system and store only a reference here. Read the thought with get_thought before "
            "retrying."
        )
        assert target["metadata"] == {"x": 1, "scope": "role-a"}

    async def test_link_thoughts_keeps_the_edge_wording(self) -> None:
        async with open_store() as store:
            await put(store, "a")
            await put(store, "b")
            result = await call(
                store,
                "link_thoughts",
                {
                    "from_thought_id": "a",
                    "to_thought_id": "b",
                    "edge_type": "ASSOCIATED",
                    "metadata": self.BIG,
                },
            )
        assert error_text(result).startswith(
            "Error executing tool link_thoughts: Edge metadata is too large: 70009 bytes"
        )


class TestFilterValueRefusalsNameTheArgumentAndThePath:
    """A value engrava's filter refuses is not blamed on nested paths, which are accepted."""

    @pytest.mark.parametrize("tool", ["list_memory", "search_memory"])
    @pytest.mark.parametrize(
        ("arguments", "sentence"),
        [
            pytest.param(
                {"metadata_equals": {"a.b": 2**63}},
                "metadata_equals has a value that is not accepted, at 'a.b': a whole number "
                "must fit in 64 bits and a number must be finite.",
                id="equals-integer-out-of-range",
            ),
            pytest.param(
                {"metadata_in": {"a.b": [1, 2**63]}},
                "metadata_in has a value that is not accepted, at 'a.b': a whole number must "
                "fit in 64 bits and a number must be finite.",
                id="in-integer-out-of-range",
            ),
            pytest.param(
                {"metadata_equals": {"scope": "role-a"}},
                "metadata_equals cannot filter on scope, at 'scope': use the scopes argument.",
                id="equals-scope",
            ),
            pytest.param(
                {"metadata_in": {"scope.x": ["a"]}},
                "metadata_in cannot filter on scope, at 'scope.x': use the scopes argument.",
                id="in-scope-path",
            ),
        ],
    )
    async def test_the_message_names_the_argument_and_the_path(
        self, tool: str, arguments: dict[str, Any], sentence: str
    ) -> None:
        base = {"query_text": "content"} if tool == "search_memory" else {}
        async with open_store() as store:
            await put(store, "t")
            result = await call(store, tool, {**base, **arguments})
        assert result.is_error is True
        assert error_text(result) == f"Error executing tool {tool}: {sentence}"
        assert "Nested paths" not in error_text(result)

    async def test_list_edges_keeps_its_refusal_of_a_dotted_edge_metadata_key(self) -> None:
        async with open_store() as store:
            result = await call(store, "list_edges", {"metadata_equals": {"a.b": 1}})
        assert result.is_error is True
        assert "Nested paths and structured values are not accepted here." in error_text(result)

    async def test_a_number_that_is_not_finite_is_refused_by_a_direct_call(self) -> None:
        async with open_store() as store:
            with pytest.raises(ToolError) as caught:
                await list_memory_impl(store, metadata_equals={"a": float("nan")})
        assert str(caught.value) == (
            "metadata_equals has a value that is not accepted, at 'a': a whole number must fit "
            "in 64 bits and a number must be finite."
        )

    @pytest.mark.parametrize(
        ("arguments", "argument", "path"),
        [
            ({"metadata_equals": {"a": 2**63}}, "metadata_equals", "a"),
            ({"metadata_in": {"b": [1, 2**63]}}, "metadata_in", "b"),
        ],
    )
    async def test_list_edges_names_the_argument_and_the_path_for_a_refused_value(
        self, arguments: dict[str, Any], argument: str, path: str
    ) -> None:
        async with open_store() as store:
            result = await call(store, "list_edges", arguments)
        assert error_text(result) == (
            f"Error executing tool list_edges: {argument} has a value that is not accepted, "
            f"at {path!r}: a whole number must fit in 64 bits and a number must be finite."
        )
        assert "Nested paths" not in error_text(result)

    async def test_the_cap_on_entries_is_the_stores_and_is_refused_by_name(self) -> None:
        async with open_store() as store:
            await put(store, "t")
            at_the_cap = await call(
                store, "list_memory", {"metadata_equals": {f"k{i}": 1 for i in range(250)}}
            )
            over_the_cap = await call(
                store, "list_memory", {"metadata_equals": {f"k{i}": 1 for i in range(251)}}
            )
            scopes_count_too = await call(
                store,
                "list_memory",
                {"scopes": ["a"], "metadata_equals": {f"k{i}": 1 for i in range(250)}},
            )
        assert at_the_cap.is_error is False
        for result in (over_the_cap, scopes_count_too):
            assert error_text(result) == (
                "Error executing tool list_memory: metadata_equals and metadata_in together "
                "have too many entries: at most 250 are accepted in all, and scopes counts as "
                "one of them."
            )

    async def test_a_path_the_schema_would_refuse_is_also_refused_by_a_direct_call(self) -> None:
        async with open_store() as store:
            with pytest.raises(ToolError, match="not a field name or a dotted path"):
                await list_memory_impl(store, metadata_equals={"a b": 1})


class TestTheDefaultVisibilityIsEngravas:
    """A null visibility stores what engrava's own record defaults to."""

    def test_the_constant_equals_the_model_field_default(self) -> None:
        from engrava_mcp.tools import thoughts

        assert ThoughtRecord.model_fields["visibility"].default == thoughts._DEFAULT_VISIBILITY


class TestARepeatedKeyIsReadAsEngravaReadsIt:
    """A stored metadata_json with a repeated key means its first value, as in engrava."""

    async def test_the_carried_scope_is_the_first_scope(self) -> None:
        async with open_store() as store:
            await put(store, TARGET)
            await set_metadata_json(store, TARGET, '{"scope":"role-a","scope":"role-b","x":1}')
            result = await _update(store, metadata={"y": 2})
            row = await stored(store, TARGET)
        assert result.is_error is False
        assert row["metadata"] == {"y": 2, "scope": "role-a"}

    async def test_the_read_back_compares_the_first_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with open_store() as store:
            await put(store, TARGET)

            async def _another_writer() -> None:
                await set_metadata_json(store, TARGET, '{"x":1,"x":2}')

            fail_after_commit(store, monkeypatch, before=_another_writer)
            result = await _update(store, metadata={"x": 2})
        # engrava reads x as 1, so the requested x=2 is not in place.
        assert "does not show the requested values" in error_text(result)


#: The stored ``metadata_json`` the cases below plant, and the one text the injected decoder
#: failure is raised for.  It is a JSON object with one key of its own and an integer value,
#: so engrava reads the row as healthy.
DECODER_PROBE = '{"decoder_probe":1}'


class _DecoderProbe:
    """Stands in for the JSON module bound in ``engrava_mcp.errors``.

    ``loads`` injects a ``RecursionError`` for :data:`DECODER_PROBE` only.  Every other
    ``loads`` call, and every ``dumps`` call, goes to the real module that was bound before the
    replacement.  Each ``loads`` call is recorded.

    Args:
        real: The JSON module the replaced binding held.

    """

    def __init__(self, real: ModuleType) -> None:
        self.real = real
        self.real_loads = real.loads
        self.calls: list[tuple[object, object]] = []

    def loads(self, s: object, **options: Any) -> Any:  # noqa: ANN401 -- decoded JSON
        """Record the call, inject the failure for the marked text, and decode any other text."""
        self.calls.append((s, options.get("object_pairs_hook")))
        if s == DECODER_PROBE:
            msg = "maximum recursion depth exceeded while decoding a JSON object"
            raise RecursionError(msg)
        return self.real.loads(s, **options)

    def dumps(self, obj: object, **options: Any) -> str:  # noqa: ANN401 -- dumps' own options
        """Encode with the real module."""
        return self.real.dumps(obj, **options)


def _inject_decoder_failure(monkeypatch: pytest.MonkeyPatch) -> _DecoderProbe:
    """Make the metadata decoder of ``engrava_mcp.errors`` fail on :data:`DECODER_PROBE`.

    Only the module's own ``json`` binding is replaced, and only until the test ends.  The
    shared ``json`` module is not touched.

    Returns:
        The replacement, with the record of its ``loads`` calls.

    """
    probe = _DecoderProbe(errors.json)
    monkeypatch.setattr(errors, "json", probe)
    return probe


def _assert_the_injection_was_reached(probe: _DecoderProbe) -> None:
    """Assert that the replacement was in place and met the marked text with the real hook.

    The decoder passes ``first_pair_wins`` as ``object_pairs_hook``, so an equal callable that
    is not that function is not accepted.
    """
    assert errors.json is probe
    assert json.loads is probe.real_loads, "the shared json module was patched"
    hooks = [hook for text, hook in probe.calls if text == DECODER_PROBE]
    assert hooks, f"loads was never called with the marked text; its calls were {probe.calls!r}"
    assert all(hook is first_pair_wins for hook in hooks), (
        f"loads was called with the marked text and the hook {hooks!r}, not first_pair_wins"
    )


class TestAMetadataNestedTooDeeplyToDecode:
    """A stored metadata_json the decoder fails on is damaged, not a crash.

    The failure is injected, not provoked.  Whether a nested value overflows the decoder
    depends on the interpreter build and on the stack of the thread that decodes, so no fixed
    depth overflows it on every Python.  Each case plants :data:`DECODER_PROBE` and replaces
    the JSON module bound in ``engrava_mcp.errors`` with one whose ``loads`` injects a
    ``RecursionError`` for that text.  The store, the hook argument and the tools' own error
    handling are the real ones.
    """

    async def test_the_read_back_after_a_commit_says_the_confirming_read_failed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        probe = _inject_decoder_failure(monkeypatch)
        async with open_store() as store:
            await _seed_pair(store)

            async def _plant_the_marked_text() -> None:
                await set_metadata_json(store, TARGET, DECODER_PROBE)

            fail_after_commit(store, monkeypatch, before=_plant_the_marked_text)
            result = await _update(store, metadata={"y": 2})
        _assert_the_injection_was_reached(probe)
        assert result.is_error is True
        assert error_text(result) == (
            "Error executing tool update_thought: Whether the change to 'target' is in place "
            "could not be confirmed, because the confirming read failed too. Read the thought "
            "back with get_thought before retrying."
        )

    async def test_the_scope_carry_read_gives_the_damaged_record_message_and_writes_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        probe = _inject_decoder_failure(monkeypatch)
        async with open_store() as store:
            await _seed_pair(store)
            real = store.get_thought_versioned

            async def _plant_after_the_token(thought_id: str) -> Any:  # noqa: ANN401 -- engrava's
                versioned = await real(thought_id)
                await set_metadata_json(store, thought_id, DECODER_PROBE)
                return versioned

            monkeypatch.setattr(store, "get_thought_versioned", _plant_after_the_token)
            result = await _update(store, metadata={"y": 2})
            row = await store._db.execute_fetchall(
                "SELECT metadata_json FROM thought WHERE thought_id = ?", (TARGET,)
            )
        _assert_the_injection_was_reached(probe)
        assert error_text(result) == (
            f"Error executing tool update_thought: {_damaged_record_message('thought')}"
        )
        assert row[0][0] == DECODER_PROBE


#: The stored ``metadata_json`` the cases below plant for the encoder failure, and the decoded
#: value :class:`_EncoderProbe` refuses to encode.  Healthy to engrava, and valid JSON.
ENCODER_PROBE = '{"encoder_probe":1}'


class _EncoderProbe:
    """Stands in for the JSON module bound in ``engrava_mcp.errors``.

    ``dumps`` injects a ``RecursionError`` for the value decoded from :data:`ENCODER_PROBE`
    only.  Every other ``dumps`` call, and every ``loads`` call, goes to the real module that
    was bound before the replacement.  Each ``dumps`` call is recorded.

    Args:
        real: The JSON module the replaced binding held.

    """

    def __init__(self, real: ModuleType) -> None:
        self.real = real
        self.real_dumps = real.dumps
        self.dumped: list[object] = []

    def loads(self, s: object, **options: Any) -> Any:  # noqa: ANN401 -- decoded JSON
        """Decode with the real module."""
        return self.real.loads(s, **options)

    def dumps(self, obj: object, **options: Any) -> str:  # noqa: ANN401 -- dumps' own options
        """Record the call, inject the failure for the marked value, and encode any other."""
        self.dumped.append(obj)
        if obj == {"encoder_probe": 1}:
            msg = "maximum recursion depth exceeded while encoding a JSON object"
            raise RecursionError(msg)
        return self.real.dumps(obj, **options)


class TestAMetadataNestedTooDeeplyToEncode:
    """A stored metadata_json that decodes but cannot be encoded again is a read failure.

    CPython 3.14 decodes a document nested deeper than it encodes, so the comparison of the
    stored value with the requested one can overflow after a successful decode.  The failure is
    injected, not provoked, for the reason the decoder cases above give: the depth at which
    encoding overflows depends on the interpreter build and on the stack.  The case plants
    :data:`ENCODER_PROBE` and replaces the JSON module bound in ``engrava_mcp.errors`` with
    one whose ``dumps`` injects a ``RecursionError`` for the value decoded from it.
    """

    async def test_the_read_back_after_a_commit_says_the_confirming_read_failed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        probe = _EncoderProbe(errors.json)
        monkeypatch.setattr(errors, "json", probe)
        async with open_store() as store:
            await _seed_pair(store)

            async def _plant_the_marked_text() -> None:
                await set_metadata_json(store, TARGET, ENCODER_PROBE)

            fail_after_commit(store, monkeypatch, before=_plant_the_marked_text)
            result = await _update(store, metadata={"y": 2})
            row = await store._db.execute_fetchall(
                "SELECT metadata_json FROM thought WHERE thought_id = ?", (TARGET,)
            )
        assert errors.json is probe
        assert json.dumps is probe.real_dumps, "the shared json module was patched"
        assert {"encoder_probe": 1} in probe.dumped, (
            f"dumps was never called with the decoded marked text; its calls were {probe.dumped!r}"
        )
        assert row[0][0] == ENCODER_PROBE
        assert result.is_error is True
        assert error_text(result) == (
            "Error executing tool update_thought: Whether the change to 'target' is in place "
            "could not be confirmed, because the confirming read failed too. Read the thought "
            "back with get_thought before retrying."
        )


#: What a metadata nested too deeply to check is refused with, after the tool prefix.
TOO_DEEP_SENTENCE = "metadata is nested too deeply to be checked. Nothing was changed."


def _overflow_on_walk(*_arguments: object) -> NoReturn:
    """Stand in for the level-by-level check of a metadata, and overflow as a deep one does."""
    msg = "maximum recursion depth exceeded"
    raise RecursionError(msg)


class TestAMetadataNestedTooDeeplyToCheck:
    """A metadata the level-by-level check cannot walk is refused, and nothing is written.

    A JSON string argument is parsed by the SDK before the schema applies, so it can nest
    deeper than a request body can.  The failure is injected, not provoked: the depth at
    which the walk overflows depends on the interpreter, and the depth at which the parser
    itself gives up differs from it, so no fixed depth reaches the walk on every Python.  The
    case replaces the walk with one that raises ``RecursionError``.  The store and the tools'
    own error handling are the real ones.
    """

    async def test_store_thought_refuses_and_stores_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(filters, "_checked_level", _overflow_on_walk)
        async with open_store() as store:
            await put(store, "bystander")
            result = await call(
                store, "store_thought", {"essence": "e", "content": "c", "metadata": {"a": 1}}
            )
            count = await count_thoughts(store)
        assert count == 1
        assert result.is_error is True
        assert error_text(result) == f"Error executing tool store_thought: {TOO_DEEP_SENTENCE}"

    async def test_update_thought_refuses_and_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(filters, "_checked_level", _overflow_on_walk)
        async with open_store() as store:
            await _seed_pair(store)
            result = await _update(store, metadata={"y": 2})
            target = await stored(store, TARGET)
        assert target["metadata"] == {"x": 1, "scope": "role-a"}
        assert result.is_error is True
        assert error_text(result) == f"Error executing tool update_thought: {TOO_DEEP_SENTENCE}"
