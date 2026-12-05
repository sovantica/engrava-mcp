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
    assert_same_block,
    json_members,
    load_json,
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
    heads = {
        "thoughts": example("I22.head.thoughts").text,
        "edges": example("I22.head.edges").text,
        "actions": example("I22.head.actions").text,
    }
    assert heads == {"thoughts": "FIND thoughts", "edges": "FIND edges", "actions": "FIND actions"}
    async with open_memory_store() as store:
        await _seed_windows(store)
        thoughts, _ = await _find(store, heads["thoughts"])
        edges, _ = await _find(store, heads["edges"])
        actions, _ = await _find(store, heads["actions"])
        assert thoughts == set(THOUGHT_WINDOWS)
        assert edges == set(EDGE_WINDOWS)
        assert actions == {"act-1", "act-2"}

        for ref in ("I22.now1", "I22.now2"):
            predicate = example(ref).text
            assert predicate == example(ref).entry.approved == "valid_now", ref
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
    query = example("I22.full").text
    assert query == example("I22.full").entry.approved
    async with open_memory_store() as store:
        await _seed_windows(store)
        inside, _ = await _find(store, query)
        later, _ = await _find(store, query.replace("2026-02-01", "2026-05-01"))
        earlier, _ = await _find(store, query.replace("2026-02-01", "2019-06-01"))
    assert inside == {"closed-early", "always"}
    assert later == {"opens-later", "always"}
    assert earlier == {"long-closed", "always"}


async def test_the_temporal_template_is_the_one_the_query_takes() -> None:
    """The ``valid_at '<ISO-8601 timestamp>'`` template, filled in, is a query the tool runs."""
    template = example("I22.template").text
    assert template == "valid_at '<ISO-8601 timestamp>'"
    filled = template.replace("<ISO-8601 timestamp>", "2026-02-01T00:00:00Z")
    async with open_memory_store() as store:
        await _seed_windows(store)
        found, message = await _find(store, f"{example('I22.head.thoughts').text} WHERE {filled}")
    assert message == ""
    assert found == {"closed-early", "always"}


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
    path = example("I24.kind").text
    assert path == example("I24.kind").entry.approved == "source.kind"
    tool = _named(tool_ref)
    equals_argument = _named("I24.arg.equals")
    in_argument = _named("I24.arg.in")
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


async def test_the_session_path_as_collapse_key_keeps_one_representative_per_session() -> None:
    """``source.session`` as ``collapse_key`` keeps the best row of each session."""
    path = example("I24.session").text
    assert path == example("I24.session").entry.approved == "source.session"
    tool = _named("S.collapse.tool")
    key_argument = _named("S.collapse.key")
    # The rows of one session differ in a sibling field under ``source``, so grouping by the whole
    # ``source`` object (or by any other path) puts every row in a unit of its own.
    rows = [
        ("s1-best", "marker marker marker marker", {"source": {"session": "s1", "turn": 1}}),
        ("s1-next", "marker marker marker plan", {"source": {"session": "s1", "turn": 2}}),
        ("s2-best", "marker marker plan plan", {"source": {"session": "s2", "turn": 1}}),
        ("s2-next", "marker plan plan plan", {"source": {"session": "s2", "turn": 2}}),
        ("loose", "marker plan plan plan plan", {}),
    ]
    async with open_memory_store() as store:
        for thought_id, content, metadata in rows:
            await put(store, thought_id, content=content, metadata=metadata)
        plain = await call(store, tool, {"query_text": "marker"})
        collapsed = await call(store, tool, {"query_text": "marker", key_argument: [path]})
    assert ids(plain, "results") == ["s1-best", "s1-next", "s2-best", "s2-next", "loose"]
    assert ids(collapsed, "results") == ["s1-best", "s2-best", "loose"]
    assert payload(collapsed)["collapse"] == {"key": [path], "max_per_unit": 1}


async def test_true_and_one_are_one_unit_and_the_string_one_is_another() -> None:
    """The three documented values collapse as the README says, under one key."""
    for ref in ("I25.true", "I25.one", "I25.str"):
        assert example(ref).text == example(ref).entry.approved, ref
    values = {ref: load_json(example(ref).text) for ref in ("I25.true", "I25.one", "I25.str")}
    # Python treats True and 1 as equal, so the types are checked, not only the values.
    assert values["I25.true"] is True
    assert type(values["I25.one"]) is int
    assert values["I25.one"] == 1
    assert type(values["I25.str"]) is str
    assert values["I25.str"] == "1"
    rows = [
        ("by-true", "marker marker marker", {"unit": values["I25.true"]}),
        ("by-one", "marker marker plan", {"unit": values["I25.one"]}),
        ("by-string", "marker plan plan", {"unit": values["I25.str"]}),
    ]
    tool = _named("S.collapse.tool")
    key_argument = _named("S.collapse.key")
    depth_argument = _named("S.collapse.depth")
    async with open_memory_store() as store:
        for thought_id, content, metadata in rows:
            await put(store, thought_id, content=content, metadata=metadata)
        plain = await call(store, tool, {"query_text": "marker"})
        collapsed = await call(store, tool, {"query_text": "marker", key_argument: ["unit"]})
        deep = await call(
            store,
            tool,
            {"query_text": "marker", key_argument: ["unit"], depth_argument: 2},
        )
    assert ids(plain, "results") == ["by-true", "by-one", "by-string"]
    assert ids(collapsed, "results") == ["by-true", "by-string"]
    assert ids(deep, "results") == ["by-true", "by-one", "by-string"]


async def test_the_scope_list_reads_the_named_scopes_and_the_default_and_no_other() -> None:
    """``role-a,_default`` selects ``role-a`` and the default scope, by resource and by prompt."""
    scopes = example("I26").text
    assert scopes == example("I26").entry.approved == "role-a,_default"
    template = example("S.res.scopes2")
    assert template.text == template.entry.approved == "engrava://recent/{+scopes}"
    assert_same_block("S.res.scopes2", "I26")
    uri = template.text.replace("{+scopes}", scopes)
    prompt_name = _named("I26.prompt")
    argument = _named("I26.arg")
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
    members = _span_json("I27")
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
        "S.res.scopes2": "engrava://recent/{+scopes}",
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


async def test_scope_names_hold_the_documented_characters() -> None:
    """A scope may hold each documented character after a leading letter; others are refused."""
    documented = example("S.scope_chars").text.split(" ")
    assert documented == ["_", ".", ":", "-"]
    async with open_memory_store() as store:
        for char in documented:
            accepted = await call(
                store, "store_thought", {"essence": "e", "content": "c", "scope": f"a{char}b"}
            )
            assert accepted.is_error is False, f"{char!r}: {error_text(accepted)}"
        for bad in ("a b", "a/b", "Ab", "_a", "a" * 65):
            refused = await call(
                store, "store_thought", {"essence": "e", "content": "c", "scope": bad}
            )
            assert refused.is_error, f"{bad!r} must be refused"
        count = await store._db.execute_fetchall("SELECT COUNT(*) FROM thought")
    assert count[0][0] == len(documented)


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
            "I26.arg",
            "scope",
            test_the_scope_list_reads_the_named_scopes_and_the_default_and_no_other,
        ),
        (
            "I22.tool",
            "query_thoughts",
            test_find_heads_return_their_table_and_the_temporal_predicates_filter_them,
        ),
        (
            "S.collapse.key",
            "collapse_keys",
            test_the_session_path_as_collapse_key_keeps_one_representative_per_session,
        ),
        (
            "S.collapse.depth",
            "collapse_depth",
            test_true_and_one_are_one_unit_and_the_string_one_is_another,
        ),
        ("I27.tool", "update_thoughts", test_the_clear_member_removes_the_confidence),
    ]
    for ref, wrong, binding in mutations:
        changed = with_span("README.md", example(ref).item.key, wrong)
        use_documents(monkeypatch, {"README.md": changed})
        with pytest.raises(AssertionError, match="is not the approved name"):
            await binding()
        monkeypatch.undo()
    for ref, wrong in (("I24.tool.search", "search_memories"), ("I24.arg.in", "metadata_within")):
        changed = with_span("README.md", example(ref).item.key, wrong)
        use_documents(monkeypatch, {"README.md": changed})
        with pytest.raises(AssertionError, match="is not the approved name"):
            await test_the_source_kind_path_selects_by_the_nested_field("I24.tool.search")
        monkeypatch.undo()
    await test_the_scope_list_reads_the_named_scopes_and_the_default_and_no_other()
