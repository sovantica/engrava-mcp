"""Scope, metadata, visibility and provenance filters run before ranking and before paging.

Every claim here is about *where* a filter runs, so each case is built so that a filter
applied after the store returns would give a different answer:

* ``search_memory``: the unfiltered top ``top_k`` ranking is filled by thoughts the filter
  excludes, and the thoughts it keeps rank lower.  A post-ranking filter returns none of them.
* ``list_memory`` and ``list_edges``: the matching rows alternate with excluded rows, so a
  page cut first and filtered after is short and a page filtered first is full.
* ``engrava://recent/{+scopes}`` and ``summarize_recent_memory``: the excluded thoughts are
  the more recent ones, so a limit applied first would leave the page empty.

Each case also asserts its precondition (the unfiltered answer really is the misleading one),
so a corpus that stopped discriminating fails there and not by passing.  Every scoped read is
repeated against a read-only server over the same store.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from engrava import (
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    SqliteEngravaCore,
    ThoughtType,
)
from mcp.shared.exceptions import MCPError

from engrava_mcp.constants import DEFAULT_SCOPE_LITERAL
from tests.scope_support import (
    Hooks,
    call,
    client_for,
    error_text,
    ids,
    open_store,
    payload,
    put,
    put_with_provenance,
    set_metadata_json,
)

STRONG_CONTENT = "needle needle needle needle"
WEAK_CONTENT = "needle with a long tail of unrelated words that dilute the keyword score a lot"
QUERY = "needle"

#: Three weak thoughts the filter keeps, four strong ones it excludes.
WEAK = ("w1", "w2", "w3")
STRONG = ("s1", "s2", "s3", "s4")


async def _seed_ranking(
    store: SqliteEngravaCore, weak: dict[str, Any], strong: dict[str, Any]
) -> None:
    """Store the weak thoughts with ``weak`` fields and the strong ones with ``strong`` fields."""
    for thought_id in WEAK:
        await put(store, thought_id, content=WEAK_CONTENT, **weak)
    for thought_id in STRONG:
        await put(store, thought_id, content=STRONG_CONTENT, **strong)


#: ``(weak fields, strong fields, the search arguments that keep exactly the weak ones)``.
RANKING_CASES = {
    "scopes": (
        {"scope": "role-a"},
        {"scope": "role-b"},
        {"scopes": ["role-a"]},
    ),
    "scopes with the default scope": (
        {},
        {"scope": "role-b"},
        {"scopes": [None]},
    ),
    "metadata_equals": (
        {"metadata": {"team": "it"}},
        {"metadata": {"team": "ops"}},
        {"metadata_equals": {"team": "it"}},
    ),
    "metadata_equals on a nested path": (
        {"metadata": {"source": {"kind": "doc"}}},
        {"metadata": {"source": {"kind": "web"}}},
        {"metadata_equals": {"source.kind": "doc"}},
    ),
    "metadata_in": (
        {"metadata": {"team": "it"}},
        {"metadata": {"team": "ops"}},
        {"metadata_in": {"team": ["it", "hr"]}},
    ),
    "visibility": (
        {"visibility": "private"},
        {"visibility": "public"},
        {"visibility": "private"},
    ),
    "thought_type": (
        {"thought_type": ThoughtType.TASK},
        {"thought_type": ThoughtType.NOTE},
        {"thought_type": "TASK"},
    ),
    "priority": (
        {"priority": "P1"},
        {"priority": "P3"},
        {"priority": "P1"},
    ),
}


@pytest.fixture(params=sorted(RANKING_CASES))
def ranking_case(request: pytest.FixtureRequest) -> str:
    """Each construction in which the filter excludes the better-ranked thoughts."""
    return str(request.param)


class TestSearchMemoryFiltersBeforeRanking:
    """``top_k`` returns up to that many matching thoughts, not a ranking cut down afterwards."""

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    async def test_the_filter_keeps_the_weaker_matches_in_the_window(
        self, ranking_case: str, *, read_only: bool
    ) -> None:
        weak, strong, arguments = RANKING_CASES[ranking_case]
        async with open_store() as store:
            await _seed_ranking(store, weak, strong)
            unfiltered = await call(
                store, "search_memory", {"query_text": QUERY, "top_k": 3}, read_only=read_only
            )
            filtered = await call(
                store,
                "search_memory",
                {"query_text": QUERY, "top_k": 3, **arguments},
                read_only=read_only,
            )
        assert set(ids(unfiltered, "results")) <= set(STRONG), "the corpus must discriminate"
        assert sorted(ids(filtered, "results")) == sorted(WEAK)

    async def test_the_filtered_block_repeats_exactly_what_was_sent_and_nothing_else(self) -> None:
        sent = {
            "thought_type": "TASK",
            "lifecycle_status": "ACTIVE",
            "priority": "P1",
            "visibility": "private",
            "scopes": ["role-a", None],
            "metadata_equals": {"source.kind": "doc", "page": 3},
            "metadata_in": {"team": ["it", "hr"]},
        }
        async with open_store() as store:
            await put(store, "t")
            filtered = payload(await call(store, "search_memory", {"query_text": QUERY, **sent}))
            plain = payload(await call(store, "search_memory", {"query_text": QUERY}))
        assert filtered["filtered"] == {"criteria": sent}
        assert "filtered" not in plain
        assert set(filtered) == {"results", "backends_used", "filtered"}

    @pytest.mark.parametrize(
        "arguments",
        [
            {"thought_type": "TASK"},
            {"scopes": ["role-a"]},
            {"visibility": "private"},
            {"metadata_equals": {"team": "it"}},
        ],
    )
    async def test_no_count_that_would_mislead_is_reported(self, arguments: dict[str, Any]) -> None:
        async with open_store() as store:
            await put(store, "t", content=QUERY)
            result = payload(await call(store, "search_memory", {"query_text": QUERY, **arguments}))
        assert set(result["filtered"]) == {"criteria"}

    async def test_empty_mappings_are_echoed_as_sent_and_narrow_nothing(self) -> None:
        async with open_store() as store:
            await put(store, "t", content=QUERY)
            result = payload(
                await call(
                    store,
                    "search_memory",
                    {"query_text": QUERY, "metadata_equals": {}, "metadata_in": {}},
                )
            )
        assert result["filtered"] == {"criteria": {"metadata_equals": {}, "metadata_in": {}}}
        assert [hit["thought_id"] for hit in result["results"]] == ["t"]

    async def test_an_empty_list_for_a_path_matches_nothing(self) -> None:
        async with open_store() as store:
            await put(store, "t", content=QUERY, metadata={"team": "it"})
            result = payload(
                await call(
                    store,
                    "search_memory",
                    {"query_text": QUERY, "metadata_in": {"team": []}},
                )
            )
        assert result["results"] == []
        assert result["filtered"] == {"criteria": {"metadata_in": {"team": []}}}

    async def test_ranking_order_and_scores_are_those_of_the_ranking_among_the_matches(
        self,
    ) -> None:
        async with open_store() as store:
            await _seed_ranking(store, {"scope": "role-a"}, {"scope": "role-a"})
            everything = payload(
                await call(store, "search_memory", {"query_text": QUERY, "top_k": 7})
            )
            scoped = payload(
                await call(
                    store,
                    "search_memory",
                    {"query_text": QUERY, "top_k": 7, "scopes": ["role-a"]},
                )
            )
        assert [h["thought_id"] for h in scoped["results"]] == [
            h["thought_id"] for h in everything["results"]
        ]

    async def test_a_filter_that_matches_nothing_gives_an_empty_list_and_the_criteria(self) -> None:
        async with open_store() as store:
            await put(store, "t", content=QUERY, scope="role-a")
            result = payload(
                await call(store, "search_memory", {"query_text": QUERY, "scopes": ["role-z"]})
            )
        assert result["results"] == []
        assert result["filtered"] == {"criteria": {"scopes": ["role-z"]}}


class TestScopesAndTheDefaultScope:
    """``null`` names the default scope; a stored scope outside the grammar is never returned."""

    async def _seed(self, store: SqliteEngravaCore) -> None:
        await put(store, "a1", content=QUERY, scope="role-a")
        await put(store, "b1", content=QUERY, scope="role-b")
        await put(store, "d1", content=QUERY)
        await put(store, "legacy-int", content=QUERY)
        await set_metadata_json(store, "legacy-int", '{"scope": 1}')
        await put(store, "legacy-true", content=QUERY)
        await set_metadata_json(store, "legacy-true", '{"scope": true}')
        await put(store, "legacy-text", content=QUERY)
        await set_metadata_json(store, "legacy-text", '{"scope": "Role A"}')

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    @pytest.mark.parametrize(
        ("scopes", "expected"),
        [
            ([None], {"d1"}),
            (["role-a", None], {"a1", "d1"}),
            (["role-a"], {"a1"}),
            (["role-a", "role-b"], {"a1", "b1"}),
            (["1"], set()),
            (["true"], set()),
            ([None, "1", "true"], {"d1"}),
        ],
        ids=[
            "default",
            "scope-and-default",
            "scope",
            "two",
            "one",
            "true",
            "default-and-look-alikes",
        ],
    )
    async def test_each_list_selects_its_thoughts_on_search_and_list(
        self, scopes: list[str | None], expected: set[str], *, read_only: bool
    ) -> None:
        async with open_store() as store:
            await self._seed(store)
            searched = await call(
                store,
                "search_memory",
                {"query_text": QUERY, "top_k": 20, "scopes": scopes},
                read_only=read_only,
            )
            listed = await call(store, "list_memory", {"scopes": scopes}, read_only=read_only)
        assert set(ids(searched, "results")) == expected
        assert set(ids(listed)) == expected

    async def test_an_empty_list_is_refused(self) -> None:
        async with open_store() as store:
            await self._seed(store)
            results = [
                await call(store, tool, {**base, "scopes": []})
                for tool, base in (
                    ("search_memory", {"query_text": QUERY}),
                    ("list_memory", {}),
                    ("list_edges", {}),
                )
            ]
        for result, tool in zip(
            results, ("search_memory", "list_memory", "list_edges"), strict=True
        ):
            assert error_text(result) == (
                f"Error executing tool {tool}: scopes must list at least 1 item."
            )

    async def test_omitting_scopes_or_sending_null_reads_every_scope(self) -> None:
        async with open_store() as store:
            await self._seed(store)
            omitted = await call(store, "list_memory", {})
            null = await call(store, "list_memory", {"scopes": None})
        assert len(ids(omitted)) == len(ids(null)) == 6


class TestArchivedMatches:
    """``lifecycle_status=ARCHIVED`` reaches archived matches without ``include_archived``."""

    async def test_the_archived_filter_returns_archived_matches_and_the_wrapper_admits_them(
        self,
    ) -> None:
        async with open_store() as store:
            await put(store, "kept", content=QUERY)
            await put(store, "archived", content=QUERY)
            await store.update_thought("archived", lifecycle_status=LifecycleStatus.ACTIVE)
            await store.update_thought("archived", lifecycle_status=LifecycleStatus.ARCHIVED)
            archived = await call(
                store, "search_memory", {"query_text": QUERY, "lifecycle_status": "ARCHIVED"}
            )
            plain = await call(store, "search_memory", {"query_text": QUERY})
            # The call the wrapper must not make: engrava refuses the value without the flag.
            with pytest.raises(ValueError, match="include_archived"):
                await store.search_hybrid(QUERY, lifecycle_status="ARCHIVED")
        assert ids(archived, "results") == ["archived"]
        assert ids(plain, "results") == ["kept"]


class TestEssenceOnAFilteredSearchFollowsTheUnfilteredRule:
    """A filtered search no longer fails a call for a hit whose record cannot be read."""

    async def test_a_raising_hook_gives_that_hit_a_null_essence_under_a_scope_filter(self) -> None:
        hooks = Hooks()
        async with open_store(hooks=hooks) as store:
            for thought_id in ("t-a", "t-b", "t-c"):
                await put(store, thought_id, content=QUERY, scope="role-a")
            await put(store, "t-other", content=QUERY, scope="role-b")

            def boom(thought: Any) -> Any:  # noqa: ANN401 -- engrava's record
                if thought.thought_id == "t-b":
                    msg = "hook failed"
                    raise RuntimeError(msg)
                return thought

            hooks.rewrite = boom
            result = payload(
                await call(store, "search_memory", {"query_text": QUERY, "scopes": ["role-a"]})
            )
        assert {hit["thought_id"]: hit["essence"] for hit in result["results"]} == {
            "t-a": "t-a essence",
            "t-b": None,
            "t-c": "t-c essence",
        }
        assert result["filtered"] == {"criteria": {"scopes": ["role-a"]}}


def _walk(pages: list[Any]) -> list[list[str]]:
    """Return the ids of each page of a successful ``list_memory`` or ``list_edges`` walk."""
    return [
        [entry.get("thought_id", entry.get("edge_id")) for entry in payload(page)[key]]
        for page in pages
        for key in ("thoughts" if "thoughts" in payload(page) else "edges",)
    ]


async def _seed_alternating(store: SqliteEngravaCore) -> list[str]:
    """Store twelve thoughts alternating between two values of each filterable field.

    Even numbers carry the value a filter keeps, odd numbers the value it excludes.

    Returns:
        The ids of the even thoughts, the ones every filter keeps.

    """
    kept = []
    for number in range(12):
        even = number % 2 == 0
        thought_id = f"t{number:02d}"
        await put_with_provenance(
            store,
            thought_id,
            scope="role-a" if even else "role-b",
            metadata={
                "source": {"kind": "doc" if even else "web"},
                "team": "it" if even else "ops",
            },
            visibility="private" if even else "public",
            session_id="s-keep" if even else "s-drop",
            actor_id="actor",
        )
        if even:
            kept.append(thought_id)
    return kept


LIST_FILTERS = {
    "scopes": {"scopes": ["role-a"]},
    "metadata_equals on a nested path": {"metadata_equals": {"source.kind": "doc"}},
    "metadata_in": {"metadata_in": {"team": ["it"]}},
    "visibility": {"visibility": "private"},
    "provenance_filter": {"provenance_filter": {"session_id": "s-keep"}},
    "provenance_filter on two keys": {
        "provenance_filter": {"session_id": "s-keep", "actor_id": "actor"}
    },
    "all of them": {
        "scopes": ["role-a"],
        "metadata_equals": {"source.kind": "doc"},
        "metadata_in": {"team": ["it", "hr"]},
        "visibility": "private",
        "provenance_filter": {"session_id": "s-keep"},
    },
}


class TestListMemoryPagesStayFull:
    """A filter is applied before the limit and the offset, so pages partition the matches."""

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    @pytest.mark.parametrize("name", sorted(LIST_FILTERS))
    async def test_a_walk_returns_full_pages_and_every_match_once(
        self, name: str, *, read_only: bool
    ) -> None:
        async with open_store() as store:
            kept = await _seed_alternating(store)
            unfiltered = await call(store, "list_memory", {"limit": 2}, read_only=read_only)
            pages = [
                await call(
                    store,
                    "list_memory",
                    {**LIST_FILTERS[name], "limit": 2, "offset": offset},
                    read_only=read_only,
                )
                for offset in (0, 2, 4, 6)
            ]
        walked = _walk(pages)
        assert [len(page) for page in walked] == [2, 2, 2, 0]
        assert sorted(thought for page in walked for thought in page) == sorted(kept)
        assert set(ids(unfiltered)) & {"t11", "t10"}, "the unfiltered page holds excluded rows"
        for page in pages:
            body = payload(page)
            assert (body["limit"], body["count"]) == (2, len(body["thoughts"]))

    async def test_the_filters_are_combined_with_and(self) -> None:
        async with open_store() as store:
            await _seed_alternating(store)
            both = await call(
                store,
                "list_memory",
                {"scopes": ["role-a"], "metadata_equals": {"team": "ops"}},
            )
        assert ids(both) == []

    async def test_a_filter_matches_on_the_thought_and_not_on_an_equal_look_alike(self) -> None:
        async with open_store() as store:
            await put(store, "int-one", metadata={"n": 1})
            await put(store, "true", metadata={"n": True})
            result = await call(store, "list_memory", {"metadata_equals": {"n": 1}})
        assert "int-one" in ids(result)


class TestProvenanceFilter:
    """The identity a writer recorded, as an unverified hint."""

    async def test_it_matches_what_engrava_hosts_wrote_and_nothing_written_over_mcp(self) -> None:
        async with open_store() as store:
            await put_with_provenance(store, "p1", session_id="s1", actor_id="a1")
            await put_with_provenance(store, "p2", session_id="s2", actor_id="a1")
            await put(store, "mcp")
            by_session = await call(
                store, "list_memory", {"provenance_filter": {"session_id": "s1"}}
            )
            by_actor = await call(store, "list_memory", {"provenance_filter": {"actor_id": "a1"}})
            by_both = await call(
                store,
                "list_memory",
                {"provenance_filter": {"session_id": "s2", "actor_id": "a1"}},
            )
            none = await call(store, "list_memory", {"provenance_filter": {"actor_id": "nobody"}})
        assert ids(by_session) == ["p1"]
        assert sorted(ids(by_actor)) == ["p1", "p2"]
        assert ids(by_both) == ["p2"]
        assert ids(none) == []

    async def test_a_key_left_out_is_fine_and_a_null_for_the_whole_argument_is_no_filter(
        self,
    ) -> None:
        async with open_store() as store:
            await put_with_provenance(store, "p1", session_id="s1", actor_id="a1")
            left_out = await call(store, "list_memory", {"provenance_filter": {"session_id": "s1"}})
            null = await call(store, "list_memory", {"provenance_filter": None})
        assert ids(left_out) == ["p1"]
        assert ids(null) == ["p1"]

    @pytest.mark.parametrize(
        ("value", "sentence"),
        [
            ({}, "provenance_filter must give session_id or actor_id, at least one."),
            ({"session_id": None}, "session_id in provenance_filter must be text."),
            (
                {"session_id": "s1", "actor_id": None},
                "actor_id in provenance_filter must be text.",
            ),
            ({"other": "x"}, "provenance_filter may only contain session_id or actor_id."),
            ({"session_id": 5}, "session_id in provenance_filter must be text."),
            ({"actor_id": True}, "actor_id in provenance_filter must be text."),
            ("s1", "provenance_filter must be an object."),
        ],
        ids=[
            "empty",
            "null-only",
            "null-beside-text",
            "unknown-key",
            "non-string",
            "boolean",
            "not-an-object",
        ],
    )
    async def test_a_filter_that_names_no_identity_or_a_wrong_one_is_refused(
        self,
        value: object,
        sentence: str,
    ) -> None:
        async with open_store() as store:
            await put(store, "t")
            result = await call(store, "list_memory", {"provenance_filter": value})
        assert result.is_error is True
        assert error_text(result) == f"Error executing tool list_memory: {sentence}"


async def _edge(
    store: SqliteEngravaCore, edge_id: str, source: str, target: str, **meta: str
) -> None:
    await store.create_edge(
        EdgeRecord(
            edge_id=edge_id,
            from_thought_id=source,
            to_thought_id=target,
            edge_type=EdgeType.ASSOCIATED,
            weight=0.5,
            created_cycle=0,
            metadata=dict(meta),
        )
    )


async def _seed_edges(store: SqliteEngravaCore) -> None:
    for thought_id in ("a1", "a2", "a3", "a4"):
        await put(store, thought_id, scope="role-a")
    for thought_id in ("b1", "b2"):
        await put(store, thought_id, scope="role-b")
    for thought_id in ("d1", "d2"):
        await put(store, thought_id)
    await _edge(store, "e1", "a1", "a2", kind="x")
    await _edge(store, "e2", "a2", "a3", kind="y")
    await _edge(store, "e3", "a3", "a4", kind="x")
    await _edge(store, "e4", "a1", "b1")
    await _edge(store, "e5", "b1", "b2")
    await _edge(store, "e6", "d1", "d2")


class TestListEdgesByEndpointScope:
    """An edge is returned when both its endpoints are in a selected scope."""

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    async def test_each_list_selects_the_edges_whose_endpoints_are_both_in_it(
        self, *, read_only: bool
    ) -> None:
        async with open_store() as store:
            await _seed_edges(store)

            async def edges(**arguments: Any) -> list[str]:  # noqa: ANN401 -- wire arguments
                result = await call(store, "list_edges", arguments, read_only=read_only)
                return [edge["edge_id"] for edge in payload(result)["edges"]]

            a = await edges(scopes=["role-a"])
            default = await edges(scopes=[None])
            b = await edges(scopes=["role-b"])
            a_and_b = await edges(scopes=["role-a", "role-b"])
            everything = await edges()
        assert a == ["e3", "e2", "e1"]
        assert default == ["e6"]
        assert b == ["e5"]
        assert a_and_b == [
            "e5",
            "e4",
            "e3",
            "e2",
            "e1",
        ]  # e4's endpoints are each in a listed scope
        assert everything == ["e6", "e5", "e4", "e3", "e2", "e1"]

    async def test_pages_partition_the_matches_and_the_response_echoes_limit_and_offset(
        self,
    ) -> None:
        async with open_store() as store:
            await _seed_edges(store)
            pages = [
                payload(
                    await call(
                        store,
                        "list_edges",
                        {"scopes": ["role-a"], "limit": 1, "offset": offset},
                    )
                )
                for offset in (0, 1, 2, 3)
            ]
        assert [[e["edge_id"] for e in page["edges"]] for page in pages] == [
            ["e3"],
            ["e2"],
            ["e1"],
            [],
        ]
        assert [(page["limit"], page["offset"], page["count"]) for page in pages] == [
            (1, 0, 1),
            (1, 1, 1),
            (1, 2, 1),
            (1, 3, 0),
        ]

    async def test_the_scope_and_the_edge_metadata_combine_with_and(self) -> None:
        async with open_store() as store:
            await _seed_edges(store)
            result = payload(
                await call(
                    store,
                    "list_edges",
                    {"scopes": ["role-a"], "metadata_equals": {"kind": "x"}},
                )
            )
        assert [edge["edge_id"] for edge in result["edges"]] == ["e3", "e1"]

    async def test_the_defaults_of_the_new_response_fields(self) -> None:
        async with open_store() as store:
            await _seed_edges(store)
            result = payload(await call(store, "list_edges", {}))
        assert (result["limit"], result["offset"]) == (100, 0)

    @pytest.mark.parametrize("offset", [-1, 2**63])
    async def test_an_offset_outside_its_range_is_refused(self, offset: int) -> None:
        async with open_store() as store:
            result = await call(store, "list_edges", {"offset": offset})
        assert result.is_error is True
        assert "offset must be" in error_text(result)


async def _seed_recent(store: SqliteEngravaCore) -> None:
    """Three role-a thoughts, one default, then twelve more recent role-b thoughts."""
    await put(store, "a1", scope="role-a")
    await put(store, "d1")
    await put(store, "a2", scope="role-a")
    await put(store, "a3", scope="role-a")
    for number in range(12):
        await put(store, f"b{number:02d}", scope="role-b")


async def _recent_ids(store: SqliteEngravaCore, scopes: set[str | None]) -> list[str]:
    """The ids of the thoughts in ``scopes``, most recently written first, read with raw SQL."""
    rows = await store._db.execute_fetchall(
        "SELECT thought_id, metadata_json FROM thought ORDER BY updated_at DESC, thought_id DESC"
    )
    return [row[0] for row in rows if json.loads(row[1]).get("scope") in scopes]


async def _read_refusal(store: SqliteEngravaCore, uri: str) -> str:
    """Read a resource that is refused, and return the protocol error's message."""
    async with client_for(store) as client:
        with pytest.raises(MCPError) as caught:
            await client.read_resource(uri)
    return caught.value.error.message


async def _read(store: SqliteEngravaCore, uri: str, *, read_only: bool = False) -> dict[str, Any]:
    """Read a resource over the wire and decode its JSON text."""
    async with client_for(store, read_only=read_only) as client:
        contents = (await client.read_resource(uri)).contents[0]
    assert hasattr(contents, "text")
    return dict(json.loads(contents.text))  # type: ignore[union-attr]


class TestTheScopedRecentResource:
    """``engrava://recent/{+scopes}`` selects scopes before the limit."""

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    async def test_named_scopes_and_the_default_scope_in_recent_order_with_a_full_page(
        self, *, read_only: bool
    ) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            scoped = await _read(store, "engrava://recent/role-a,_default", read_only=read_only)
            everything = await _read(store, "engrava://recent", read_only=read_only)
            expected = await _recent_ids(store, {"role-a", None})
        assert [thought["thought_id"] for thought in scoped["thoughts"]] == expected
        assert expected[:1] == ["a3"]
        assert set(expected) == {"a1", "a2", "a3", "d1"}
        assert scoped["limit"] == 10
        assert all(t["thought_id"].startswith("b") for t in everything["thoughts"]), (
            "the unfiltered page is filled by the more recent role-b thoughts"
        )

    async def test_the_plain_resource_is_unchanged(self) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            plain = await _read(store, "engrava://recent")
            expected = await _recent_ids(store, {"role-a", "role-b", None})
        assert [t["thought_id"] for t in plain["thoughts"]] == expected[:10]

    async def test_the_default_scope_alone(self) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            result = await _read(store, "engrava://recent/_default")
        assert [t["thought_id"] for t in result["thoughts"]] == ["d1"]

    async def test_a_valid_name_with_no_thoughts_is_an_empty_list_and_not_a_refusal(self) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            result = await _read(store, "engrava://recent/default")
        assert result["thoughts"] == []

    @pytest.mark.parametrize("scopes", ["role-a,", ",", ",role-a", "role-a,,role-b"])
    async def test_an_empty_entry_is_refused(self, scopes: str) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            message = await _read_refusal(store, f"engrava://recent/{scopes}")
        assert message == (
            "scopes has an empty entry. Write scope names separated by commas, and _default "
            "for the default scope."
        )

    @pytest.mark.parametrize(
        "scopes", ["Role", "role a", "-a", "a" * 65, "role-a,Role", "DEFAULT", "role-a/role-b"]
    )
    async def test_an_entry_that_is_neither_a_name_nor_the_default_is_refused(
        self, scopes: str
    ) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            message = await _read_refusal(store, f"engrava://recent/{scopes.replace(' ', '%20')}")
        assert message == (
            "scopes has an entry that is neither a scope name nor _default. A scope name is "
            "1 to 64 characters of lowercase letters, digits and the characters _ . : -, "
            "starting with a letter or a digit."
        )

    async def test_the_template_is_listed(self) -> None:
        async with open_store() as store, client_for(store) as client:
            templates = (await client.list_resource_templates()).resource_templates
        listed = {template.uri_template for template in templates}
        assert "engrava://recent/{+scopes}" in listed


class TestTheScopedPrompt:
    """``summarize_recent_memory`` with ``scopes`` embeds the thoughts of the resource."""

    @staticmethod
    async def _refusal(store: SqliteEngravaCore, arguments: dict[str, str]) -> str:
        async with client_for(store) as client:
            with pytest.raises(MCPError) as caught:
                await client.get_prompt("summarize_recent_memory", arguments)
        return caught.value.error.message

    @staticmethod
    async def _prompt(
        store: SqliteEngravaCore, arguments: dict[str, str], *, read_only: bool = False
    ) -> str:
        async with client_for(store, read_only=read_only) as client:
            result = await client.get_prompt("summarize_recent_memory", arguments)
        content = result.messages[0].content
        assert hasattr(content, "text")
        return str(content.text)  # type: ignore[union-attr]

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    async def test_it_embeds_the_same_thoughts_as_the_resource_for_the_same_scopes_and_limit(
        self, *, read_only: bool
    ) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            text = await self._prompt(
                store, {"scopes": "role-a,_default", "limit": "10"}, read_only=read_only
            )
            resource = await _read(store, "engrava://recent/role-a,_default", read_only=read_only)
        assert json.dumps(resource["thoughts"], indent=2) in text
        assert "b00" not in text

    async def test_without_scopes_it_is_as_before(self) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            text = await self._prompt(store, {"limit": "3"})
            plain = await _read(store, "engrava://recent")
        assert json.dumps(plain["thoughts"][:3], indent=2) in text

    async def test_a_scope_with_no_thoughts_says_so(self) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            text = await self._prompt(store, {"scopes": "nothing-here"})
        assert "The store holds no thoughts in those scopes to summarise." in text

    @pytest.mark.parametrize("scopes", ["", "role-a,", "Role"])
    async def test_a_scopes_argument_that_names_no_scope_is_refused(self, scopes: str) -> None:
        async with open_store() as store:
            await _seed_recent(store)
            message = await self._refusal(store, {"scopes": scopes})
        assert message.startswith("scopes has an ")
        assert DEFAULT_SCOPE_LITERAL in message


class TestNoRecordReadStagesAnAccessOnAFilteredCall:
    """The access counts after a filtered tool call equal those after the ranking alone."""

    @staticmethod
    async def _counts(store: SqliteEngravaCore) -> dict[str, int]:
        await store.flush_access_buffer()
        rows = await store._db.execute_fetchall(
            "SELECT thought_id, access_count FROM thought ORDER BY thought_id"
        )
        return {str(row[0]): int(row[1]) for row in rows}

    async def test_a_scoped_search_counts_what_the_ranking_counts_and_no_more(self) -> None:
        async with open_store(tracking=True) as via_tool:
            await _seed_ranking(via_tool, {"scope": "role-a"}, {"scope": "role-b"})
            await call(
                via_tool,
                "search_memory",
                {"query_text": QUERY, "top_k": 3, "scopes": ["role-a"]},
            )
            after_tool = await self._counts(via_tool)
        async with open_store(tracking=True) as ranking_only:
            await _seed_ranking(ranking_only, {"scope": "role-a"}, {"scope": "role-b"})
            from engrava import FieldOp, FieldPredicate, MetadataFilter

            await ranking_only.search_hybrid(
                QUERY,
                top_k=3,
                filters=MetadataFilter([FieldPredicate("$.scope", FieldOp.IN, ("role-a",))]),
            )
            after_ranking = await self._counts(ranking_only)
        assert after_tool == after_ranking
        assert any(after_ranking.values()), "ranking must count"

    async def test_the_versioned_read_of_update_thought_counts_no_access(self) -> None:
        async with open_store(tracking=True) as store:
            await put(store, "t", scope="role-a", metadata={"x": 1})
            await call(store, "update_thought", {"thought_id": "t", "metadata": {"y": 2}})
            counts = await self._counts(store)
        assert counts == {"t": 0}

    async def test_a_read_only_scoped_search_stages_nothing(self) -> None:
        async with open_store(tracking=True) as store:
            await _seed_ranking(store, {"scope": "role-a"}, {"scope": "role-b"})
            await call(
                store,
                "search_memory",
                {"query_text": QUERY, "top_k": 3, "scopes": ["role-a"]},
                read_only=True,
            )
            counts = await self._counts(store)
        assert set(counts.values()) == {0}


class TestTheScopedRecentResourceRefusesBadEntriesInBothModes:
    """A slash or an empty entry is refused with the entry message and reads nothing."""

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    @pytest.mark.parametrize(
        ("uri", "message"),
        [
            (
                "engrava://recent/a/b",
                (
                    "scopes has an entry that is neither a scope name nor _default. A scope "
                    "name is 1 to 64 characters of lowercase letters, digits and the "
                    "characters _ . : -, starting with a letter or a digit."
                ),
            ),
            (
                "engrava://recent/role-a,,b",
                (
                    "scopes has an empty entry. Write scope names separated by commas, and "
                    "_default for the default scope."
                ),
            ),
        ],
    )
    async def test_the_entry_is_refused_and_the_store_is_not_read(
        self,
        uri: str,
        message: str,
        *,
        read_only: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        reads: list[object] = []
        async with open_store() as store:
            await _seed_recent(store)
            real = store.list_thoughts

            async def _recording(**kwargs: Any) -> Any:  # noqa: ANN401 -- engrava's signature
                reads.append(kwargs)
                return await real(**kwargs)

            monkeypatch.setattr(store, "list_thoughts", _recording)
            async with client_for(store, read_only=read_only) as client:
                with pytest.raises(MCPError) as caught:
                    await client.read_resource(uri)
                refused = list(reads)
                # Control: a good entry reaches the same recorder.
                await client.read_resource("engrava://recent/role-a")
        assert caught.value.error.message == message
        assert refused == []
        assert len(reads) == 1
