"""Bindings for the documented tool, query and resource examples.

Each example is extracted from the README by reference and driven through the registered tools
over an in-process connection against a real in-memory store. Stores are seeded through
engrava's own API, so a test fails at its own assertion whatever the wrapper accepts, and each
fixture holds rows a wrong reading of the example would return (a decoy under another path, a
value of another type, a row of another scope).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from engrava import (
    ActionRecord,
    ActionStatus,
    ActionType,
    EdgeRecord,
    EdgeType,
    KnowledgeSource,
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
    VerificationStatus,
)
from engrava.mindql.executor import mindql_now

from tests.docs.registry import example
from tests.docs.support import (
    json_members,
    use_documents,
    with_span,
)
from tests.scope_support import (
    call,
    client_for,
    error_text,
    ids,
    payload,
    put,
)
from tests.scope_support import open_store as open_memory_store

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore

#: The query clocks the ``valid_now`` cases pin, with the thoughts and edges open at each. The
#: two instants lie on either side of the windows' boundaries, so a predicate that is a fixed date
#: gives the same rows at both and fails one of them.
CLOCKS = (
    ("2026-02-01T00:00:00+00:00", {"closed-early", "always"}, {"edge-closed", "edge-always"}),
    ("2026-05-01T00:00:00+00:00", {"opens-later", "always"}, {"edge-open", "edge-always"}),
)


def _named(ref: str) -> str:
    """The name the README gives, at this occurrence, to the tool, prompt or argument of a call.

    The call is made with the documented occurrence and not with a literal of the test, so a
    sentence that names another tool, prompt or argument sends the call to it.
    """
    found = example(ref)
    assert found.text == found.entry.approved, f"{ref}: {found.text!r} is not the approved name"
    return found.text


def _span_json(ref: str) -> Any:  # noqa: ANN401
    """Parse a documented span as JSON members and require the approved members."""
    return json_members(example(ref))


def _thought(thought_id: str, **fields: Any) -> ThoughtRecord:  # noqa: ANN401
    """Build a thought with a validity window (or none)."""
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence=f"{thought_id} essence",
        content=f"{thought_id} content",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.CREATED,
        source="test",
        **fields,
    )


def _edge(edge_id: str, source: str, target: str, **fields: Any) -> EdgeRecord:  # noqa: ANN401
    """Build an edge with a validity window (or none)."""
    return EdgeRecord(
        edge_id=edge_id,
        from_thought_id=source,
        to_thought_id=target,
        edge_type=EdgeType.ASSOCIATED,
        weight=0.5,
        created_cycle=0,
        source=KnowledgeSource.EXPERIENCE,
        **fields,
    )


#: Thought id to its window; the clocks of the ``valid_now`` cases are :data:`CLOCKS`.
THOUGHT_WINDOWS: dict[str, tuple[str | None, str | None]] = {
    "closed-early": ("2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z"),
    "opens-later": ("2026-04-01T00:00:00Z", None),
    "long-closed": ("2019-01-01T00:00:00Z", "2020-01-01T00:00:00Z"),
    "always": (None, None),
}
#: Edge id to its endpoints and window.
EDGE_WINDOWS: dict[str, tuple[str, str, str | None, str | None]] = {
    "edge-closed": ("always", "closed-early", "2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z"),
    "edge-open": ("always", "opens-later", "2026-04-01T00:00:00Z", None),
    "edge-always": ("always", "long-closed", None, None),
}


async def _seed_windows(store: SqliteEngravaCore) -> None:
    """Seed thoughts, edges and actions whose windows tell the queries apart."""
    for thought_id, (valid_from, valid_until) in THOUGHT_WINDOWS.items():
        await store.create_thought(
            _thought(thought_id, valid_from=valid_from, valid_until=valid_until)
        )
    for edge_id, (source, target, valid_from, valid_until) in EDGE_WINDOWS.items():
        await store.create_edge(
            _edge(edge_id, source, target, valid_from=valid_from, valid_until=valid_until)
        )
    for action_id in ("act-1", "act-2"):
        await store.create_action(
            ActionRecord(
                action_id=action_id,
                source_thought_id="always",
                action_type=ActionType.MESSAGE,
                intent=f"{action_id} intent",
                status=ActionStatus.PLANNED,
                verification_status=VerificationStatus.PENDING,
            )
        )


async def _find(store: SqliteEngravaCore, query: str) -> tuple[set[str], str]:
    """Run a ``FIND`` query and return its row identifiers or the error text."""
    tool = _named("I22.tool")
    async with client_for(store) as client:
        result = await client.call_tool(tool, {"query": query})
    if result.is_error:
        return set(), error_text(result)
    rows = payload(result)["rows"]
    identity = {"thoughts": "thought_id", "edges": "edge_id", "actions": "action_id"}
    table = query.split()[1]
    return {row[identity[table]] for row in rows}, ""


async def test_find_heads_return_their_table_and_the_temporal_predicates_filter_them() -> None:
    """Each head returns its table; ``valid_now`` follows the clock; actions refuse it."""
    heads = {"thoughts": "FIND thoughts", "edges": "FIND edges", "actions": "FIND actions"}
    async with open_memory_store() as store:
        await _seed_windows(store)
        thoughts, _ = await _find(store, heads["thoughts"])
        edges, _ = await _find(store, heads["edges"])
        actions, _ = await _find(store, heads["actions"])
        assert thoughts == set(THOUGHT_WINDOWS)
        assert edges == set(EDGE_WINDOWS)
        assert actions == {"act-1", "act-2"}

        for ref in ("valid_now",):
            predicate = ref
            query = {table: f"{head} WHERE {predicate}" for table, head in heads.items()}
            for clock, open_thoughts, open_edges in CLOCKS:
                token = mindql_now.set(clock)
                try:
                    found_thoughts, _ = await _find(store, query["thoughts"])
                    found_edges, _ = await _find(store, query["edges"])
                    refused, message = await _find(store, query["actions"])
                finally:
                    mindql_now.reset(token)
                assert found_thoughts == open_thoughts, f"{ref} at {clock}"
                assert found_edges == open_edges, f"{ref} at {clock}"
                assert refused == set()
                assert "not supported" in message, message


async def test_the_full_valid_at_query_returns_exactly_the_ids_inside_the_window() -> None:
    """The documented ``valid_at`` query keeps the thoughts valid then, none before or after."""
    query = "FIND thoughts WHERE valid_at '2026-02-01T00:00:00Z'"
    async with open_memory_store() as store:
        await _seed_windows(store)
        inside, _ = await _find(store, query)
        later, _ = await _find(store, query.replace("2026-02-01", "2026-05-01"))
        earlier, _ = await _find(store, query.replace("2026-02-01", "2019-06-01"))
    assert inside == {"closed-early", "always"}
    assert later == {"opens-later", "always"}
    assert earlier == {"long-closed", "always"}


#: Seeds that tell the metadata paths apart: a decoy under another path or of another value.
SOURCE_ROWS: list[tuple[str, dict[str, Any]]] = [
    ("email-1", {"source": {"kind": "email"}}),
    ("email-2", {"source": {"kind": "email"}}),
    ("chat-1", {"source": {"kind": "chat"}}),
    ("note-1", {"source": {"kind": "note"}}),
    ("decoy-top-level", {"kind": "email"}),
    ("decoy-other-field", {"source": {"session": "email"}}),
    ("no-source", {}),
]


@pytest.mark.parametrize("tool_ref", ["I24.tool.search", "I24.tool.list"])
async def test_the_source_kind_path_selects_by_the_nested_field(tool_ref: str) -> None:
    """``source.kind`` filters ``metadata_equals`` and ``metadata_in`` on the nested field only."""
    path = "source.kind"
    tool = _named(tool_ref)
    equals_argument = "metadata_equals"
    in_argument = "metadata_in"
    searching = tool_ref == "I24.tool.search"
    query = {"query_text": "marker"} if searching else {}
    async with open_memory_store() as store:
        for thought_id, metadata in SOURCE_ROWS:
            await put(store, thought_id, content="marker", metadata=metadata)
        equals = await call(store, tool, {**query, equals_argument: {path: "email"}})
        within = await call(store, tool, {**query, in_argument: {path: ["chat", "note"]}})
        unfiltered = await call(store, tool, query)
    key = "results" if searching else "thoughts"
    assert sorted(ids(equals, key)) == ["email-1", "email-2"]
    assert sorted(ids(within, key)) == ["chat-1", "note-1"]
    assert len(ids(unfiltered, key)) == len(SOURCE_ROWS), "the filters must have removed rows"


async def test_the_scope_list_reads_the_named_scopes_and_the_default_and_no_other() -> None:
    """``role-a,_default`` selects ``role-a`` and the default scope, by resource and by prompt."""
    scopes = "role-a,_default"
    template = example("S.res.scopes")
    assert template.text == template.entry.approved == "engrava://recent/{+scopes}"
    uri = template.text.replace("{+scopes}", scopes)
    prompt_name = _named("I26.prompt")
    argument = "scopes"
    async with open_memory_store() as store:
        await put(store, "in-role-a", scope="role-a")
        await put(store, "in-default")
        await put(store, "in-third", scope="role-c")
        async with client_for(store) as client:
            resource = await client.read_resource(uri)
            prompt = await client.get_prompt(prompt_name, {argument: scopes})
    text = resource.contents[0].text  # type: ignore[union-attr]  # a text resource
    resource_ids = {thought["thought_id"] for thought in json.loads(text)["thoughts"]}
    assert resource_ids == {"in-role-a", "in-default"}
    prompt_text = str(prompt.messages[0].content.text)  # type: ignore[union-attr]  # a text message
    assert "in-role-a" in prompt_text
    assert "in-default" in prompt_text
    assert "in-third" not in prompt_text


async def test_the_clear_member_removes_the_confidence() -> None:
    """The documented ``"clear": ["confidence"]`` member, sent to ``update_thought``, clears it."""
    members = {"clear": ["confidence"]}
    tool = _named("I27.tool")
    async with open_memory_store() as store:
        await put(store, "sure")
        await put(store, "also-sure")
        await store._db.execute("UPDATE thought SET confidence = 0.9")
        await store._db.commit()
        result = await call(store, tool, {"thought_id": "sure", **members})
        assert result.is_error is False, error_text(result)
        rows = await store._db.execute_fetchall("SELECT thought_id, confidence FROM thought")
    stored = {row[0]: row[1] for row in rows}
    assert stored["sure"] is None
    assert stored["also-sure"] == pytest.approx(0.9)


async def test_the_resource_templates_are_registered_under_the_documented_names() -> None:
    """Each templated URI in the README, by occurrence, is one the server registers."""
    expected = {
        "S.res.thought": "engrava://thought/{thought_id}",
        "S.res.scopes": "engrava://recent/{+scopes}",
    }
    async with open_memory_store() as store, client_for(store) as client:
        templates = {
            item.uri_template
            for item in (await client.list_resource_templates()).resource_templates
        }
    for ref, uri in expected.items():
        found = example(ref)
        assert found.text == found.entry.approved == uri, f"{ref}: {found.text!r} is not {uri!r}"
        assert found.text in templates, f"{ref}: the server registers no template {found.text!r}"


async def test_a_name_changed_in_the_sentence_fails_the_binding_that_calls_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sentence that names another tool, prompt or argument sends the example's call there.

    Each name below is replaced, in the README held in memory, by one the server does not have
    (``Unknown prompt: summarize_memory``), and the binding that makes the call must fail.
    """
    mutations = [
        (
            "I26.prompt",
            "summarize_memory",
            test_the_scope_list_reads_the_named_scopes_and_the_default_and_no_other,
        ),
        (
            "I22.tool",
            "query_thoughts",
            test_find_heads_return_their_table_and_the_temporal_predicates_filter_them,
        ),
        ("I27.tool", "update_thoughts", test_the_clear_member_removes_the_confidence),
    ]
    for ref, wrong, binding in mutations:
        changed = with_span("README.md", example(ref).item.key, wrong)
        use_documents(monkeypatch, {"README.md": changed})
        with pytest.raises(AssertionError, match="is not the approved name"):
            await binding()
        monkeypatch.undo()
    for ref, wrong in (("I24.tool.search", "search_memories"),):
        changed = with_span("README.md", example(ref).item.key, wrong)
        use_documents(monkeypatch, {"README.md": changed})
        with pytest.raises(AssertionError, match="is not the approved name"):
            await test_the_source_kind_path_selects_by_the_nested_field("I24.tool.search")
        monkeypatch.undo()
    await test_the_scope_list_reads_the_named_scopes_and_the_default_and_no_other()
