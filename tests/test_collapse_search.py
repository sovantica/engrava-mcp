"""``search_memory`` collapse: one row per unit, decided inside engrava, after every filter.

The tests drive the registered tool over an in-process MCP connection against a real
in-memory store, in both modes: the read-write server and the read-only view.  Thoughts
are seeded through engrava's own API, so a test fails at its own assertion whatever the
wrapper accepts.  Ranking is the keyword ranking of a store with no vector backend; each
seed's content repeats the query word fewer times than the one before it, which makes the
order the seeds are listed in the order they rank in, and every test that depends on it
asserts that order first.

* **Collapse.**  One row per unit, the unit's best-ranked row kept, deeper units filling
  the window; a depth; a composite key; a nested path; how a unit is identified.
* **Filters first.**  The best-ranked row of a unit is outside a filter, and the matching
  row is the one returned.
* **The response.**  A ``collapse`` block outside ``filtered``, and the response unchanged
  without a key.
* **Refusals.**  Each names the argument and the rule, and nothing is searched.
* **Limits and damage.**  A bounded pool returns a short list; a damaged unit value is
  answered with the damaged-record message and leaks nothing.
* **Essence and access.**  Collapsed hits carry their essence and stage no access of their
  own.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from engrava import ReadOnlyEngrava, SqliteEngravaCore, open_store

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.errors import OutOfRangeBoundError, _damaged_record_message
from engrava_mcp.server import READ_ONLY_ENV_VAR, search_memory_impl
from tests.inprocess_client import connect_client
from tests.scope_support import (
    call,
    error_text,
    ids,
    payload,
    put,
)
from tests.scope_support import open_store as open_memory_store

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mcp.types import CallToolResult

QUERY = "rollout"

#: ``(id, content, metadata)``.  A unit "A" of three rows that outrank one row of unit "B"
#: and one of unit "C": ``top_k=3`` without collapse is the three rows of unit "A".
UNIT_ROWS: list[tuple[str, str, dict[str, Any]]] = [
    ("a1", "rollout rollout rollout rollout", {"unit": "A"}),
    ("a2", "rollout rollout rollout plan", {"unit": "A"}),
    ("a3", "rollout rollout plan plan", {"unit": "A"}),
    ("b1", "rollout plan plan plan", {"unit": "B"}),
    ("c1", "rollout plan plan plan plan", {"unit": "C"}),
]

#: What ``search_memory`` answered for ``UNIT_ROWS`` with ``top_k=3`` and no collapse
#: argument, as the previous release answered it.
PLAIN_ANSWER: dict[str, Any] = {
    "results": [
        {"thought_id": "a1", "score": 0.9, "essence": "a1 essence"},
        {"thought_id": "a2", "score": 0.7638479663310587, "essence": "a2 essence"},
        {"thought_id": "a3", "score": 0.5418218117315539, "essence": "a3 essence"},
    ],
    "backends_used": ["fts5", "priority"],
}


@pytest.fixture(params=[False, True], ids=["read-write", "read-only"])
def read_only(request: pytest.FixtureRequest) -> bool:
    """Run the test through the read-write server, then through the read-only view."""
    assert isinstance(request.param, bool)
    return request.param


async def _seed(
    store: SqliteEngravaCore, rows: Sequence[tuple[str, str, dict[str, Any]]] = UNIT_ROWS
) -> None:
    """Store each ``(id, content, metadata)`` row through engrava's own API."""
    for thought_id, content, metadata in rows:
        await put(store, thought_id, content=content, metadata=metadata)


async def _search(
    store: SqliteEngravaCore, *, read_only: bool, **arguments: object
) -> CallToolResult:
    """Call ``search_memory`` for the shared query word, in the mode under test."""
    return await call(
        store, "search_memory", {"query_text": QUERY, **arguments}, read_only=read_only
    )


def _units(result: CallToolResult, unit_of: dict[str, str]) -> list[str]:
    """Return the unit of each hit, in ranking order."""
    return [unit_of[thought_id] for thought_id in ids(result, "results")]


class TestCollapse:
    """One row per unit, the best-ranked row kept, deeper units filling the window."""

    async def test_one_row_per_unit_and_deeper_units_fill_the_window(self, read_only: bool) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            # Without collapse the window is the three rows of one unit.
            plain = await _search(store, read_only=read_only, top_k=3)
            collapsed = await _search(store, read_only=read_only, top_k=3, collapse_key=["unit"])
        assert ids(plain, "results") == ["a1", "a2", "a3"]
        assert ids(collapsed, "results") == ["a1", "b1", "c1"]

    async def test_a_depth_keeps_that_many_rows_of_a_unit(self, read_only: bool) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            result = await _search(
                store,
                read_only=read_only,
                top_k=5,
                collapse_key=["unit"],
                collapse_max_per_unit=2,
            )
        assert ids(result, "results") == ["a1", "a2", "b1", "c1"]

    async def test_a_composite_key_collapses_only_rows_equal_on_every_path(
        self, read_only: bool
    ) -> None:
        rows = [
            ("p1", "rollout rollout rollout rollout rollout", {"session": "s1", "turn": 1}),
            ("p2", "rollout rollout rollout rollout plan", {"session": "s1", "turn": 1}),
            ("p3", "rollout rollout rollout plan plan", {"session": "s1", "turn": 2}),
            ("p4", "rollout rollout plan plan plan", {"session": "s1"}),
            ("p5", "rollout plan plan plan plan", {"session": "s1"}),
        ]
        async with open_memory_store() as store:
            await _seed(store, rows)
            plain = await _search(store, read_only=read_only, top_k=5)
            composite = await _search(
                store, read_only=read_only, top_k=5, collapse_key=["session", "turn"]
            )
            single = await _search(store, read_only=read_only, top_k=5, collapse_key=["session"])
        assert ids(plain, "results") == ["p1", "p2", "p3", "p4", "p5"]
        # p2 repeats p1 on both paths; p4 and p5 lack "turn", so each is its own unit.
        assert ids(composite, "results") == ["p1", "p3", "p4", "p5"]
        assert ids(single, "results") == ["p1"]

    async def test_a_nested_path_collapses_by_a_nested_key(self, read_only: bool) -> None:
        rows = [
            ("n1", "rollout rollout rollout", {"source": {"kind": "chat"}}),
            ("n2", "rollout rollout plan", {"source": {"kind": "chat"}}),
            ("n3", "rollout plan plan", {"source": {"kind": "mail"}}),
        ]
        async with open_memory_store() as store:
            await _seed(store, rows)
            plain = await _search(store, read_only=read_only)
            collapsed = await _search(store, read_only=read_only, collapse_key=["source.kind"])
        assert ids(plain, "results") == ["n1", "n2", "n3"]
        assert ids(collapsed, "results") == ["n1", "n3"]

    async def test_the_query_less_fallback_collapses_too(self, read_only: bool) -> None:
        unit_of = {thought_id: metadata["unit"] for thought_id, _c, metadata in UNIT_ROWS}
        async with open_memory_store() as store:
            await _seed(store)
            plain = await call(
                store, "search_memory", {"query_text": "", "top_k": 5}, read_only=read_only
            )
            collapsed = await call(
                store,
                "search_memory",
                {"query_text": "", "top_k": 5, "collapse_key": ["unit"]},
                read_only=read_only,
            )
        assert sorted(_units(plain, unit_of)) == ["A", "A", "A", "B", "C"]
        assert sorted(_units(collapsed, unit_of)) == ["A", "B", "C"]


class TestAUnitIsIdentifiedAsEngravaReadsIt:
    """Values are compared as SQLite extracts them from the stored metadata."""

    async def test_true_and_one_are_one_unit_and_the_string_one_is_another(
        self, read_only: bool
    ) -> None:
        rows = [
            ("t", "rollout rollout rollout", {"unit": True}),
            ("o", "rollout rollout plan", {"unit": 1}),
            ("s", "rollout plan plan", {"unit": "1"}),
        ]
        async with open_memory_store() as store:
            await _seed(store, rows)
            plain = await _search(store, read_only=read_only)
            collapsed = await _search(store, read_only=read_only, collapse_key=["unit"])
        assert ids(plain, "results") == ["t", "o", "s"]
        assert ids(collapsed, "results") == ["t", "s"]

    async def test_the_same_object_in_another_member_order_is_another_unit(
        self, read_only: bool
    ) -> None:
        rows = [
            ("x", "rollout rollout rollout", {"unit": {"x": 1, "y": 2}}),
            ("y", "rollout rollout plan", {"unit": {"y": 2, "x": 1}}),
            ("z", "rollout plan plan", {"unit": {"x": 1, "y": 2}}),
        ]
        async with open_memory_store() as store:
            await _seed(store, rows)
            collapsed = await _search(store, read_only=read_only, collapse_key=["unit"])
        # "z" repeats "x"; "y" is the same members in another order, so another unit.
        assert ids(collapsed, "results") == ["x", "y"]

    async def test_an_object_is_one_unit_with_its_compact_text_and_not_with_spaced_text(
        self, read_only: bool
    ) -> None:
        rows = [
            ("obj", "rollout rollout rollout", {"unit": {"x": 1, "y": 2}}),
            ("compact", "rollout rollout plan", {"unit": '{"x":1,"y":2}'}),
            ("spaced", "rollout plan plan", {"unit": '{"x": 1, "y": 2}'}),
        ]
        async with open_memory_store() as store:
            await _seed(store, rows)
            plain = await _search(store, read_only=read_only)
            collapsed = await _search(store, read_only=read_only, collapse_key=["unit"])
        assert ids(plain, "results") == ["obj", "compact", "spaced"]
        assert ids(collapsed, "results") == ["obj", "spaced"]

    async def test_a_thought_without_the_key_is_never_collapsed(self, read_only: bool) -> None:
        rows = [
            ("k1", "rollout rollout rollout rollout rollout rollout", {"unit": "A"}),
            ("k1b", "rollout rollout rollout rollout rollout plan", {"unit": "A"}),
            ("k2", "rollout rollout rollout rollout plan plan", {"other": 1}),
            ("k3", "rollout rollout rollout plan plan plan", {"other": 1}),
            ("k4", "rollout rollout plan plan plan plan", {}),
            ("k5", "rollout plan plan plan plan plan", {"unit": None}),
            ("k6", "rollout plan plan plan plan plan plan", {"unit": None}),
        ]
        async with open_memory_store() as store:
            await _seed(store, rows)
            plain = await _search(store, read_only=read_only, top_k=10)
            collapsed = await _search(store, read_only=read_only, top_k=10, collapse_key=["unit"])
        assert ids(plain, "results") == ["k1", "k1b", "k2", "k3", "k4", "k5", "k6"]
        # Only "k1b" repeats a unit; a missing key and a null each leave a row on its own.
        assert ids(collapsed, "results") == ["k1", "k2", "k3", "k4", "k5", "k6"]


#: Three rows of one unit "k".  The row named "out" ranks first and each filter excludes it;
#: "in" and "in2" match every filter, and "in2" ranks below "in".
FILTER_ROWS: list[dict[str, Any]] = [
    {
        "thought_id": "out",
        "content": "rollout rollout rollout",
        "thought_type": "NOTE",
        "priority": "P3",
        "visibility": "selective",
        "scope": "a",
        "metadata": {"unit": "k", "team": "x"},
    },
    {
        "thought_id": "in",
        "content": "rollout plan plan",
        "thought_type": "OBSERVATION",
        "priority": "P1",
        "visibility": "private",
        "scope": "b",
        "metadata": {"unit": "k", "team": "y"},
    },
    {
        "thought_id": "in2",
        "content": "rollout plan plan plan",
        "thought_type": "OBSERVATION",
        "priority": "P1",
        "visibility": "private",
        "scope": "b",
        "metadata": {"unit": "k", "team": "y"},
    },
]

FILTERS: list[tuple[str, dict[str, Any]]] = [
    ("thought_type", {"thought_type": "OBSERVATION"}),
    ("priority", {"priority": "P1"}),
    ("visibility", {"visibility": "private"}),
    ("scopes", {"scopes": ["b"]}),
    ("metadata_equals", {"metadata_equals": {"team": "y"}}),
    ("metadata_in", {"metadata_in": {"team": ["y", "z"]}}),
]


class TestCollapseRunsAfterEveryFilter:
    """The unit's representative is chosen among the thoughts that match."""

    async def _seed_filter_rows(self, store: SqliteEngravaCore) -> None:
        for row in FILTER_ROWS:
            await put(store, **row)

    @pytest.mark.parametrize(("name", "filter_"), FILTERS, ids=[name for name, _f in FILTERS])
    async def test_the_matching_row_is_returned_when_the_unit_s_best_row_is_filtered_out(
        self, read_only: bool, name: str, filter_: dict[str, Any]
    ) -> None:
        async with open_memory_store() as store:
            await self._seed_filter_rows(store)
            # The filter alone returns both matching rows.
            filtered = await _search(store, read_only=read_only, **filter_)
            collapsed = await _search(store, read_only=read_only, collapse_key=["unit"])
            both = await _search(store, read_only=read_only, collapse_key=["unit"], **filter_)
        assert ids(filtered, "results") == ["in", "in2"], name
        assert ids(collapsed, "results") == ["out"]
        # A collapse that ran before the filter would keep "out" and then drop it: no row.
        assert ids(both, "results") == ["in"], name

    async def test_a_best_note_and_a_lower_observation_return_the_observation(
        self, read_only: bool
    ) -> None:
        rows = [
            ("note", "rollout rollout rollout", {"unit": "k"}, "NOTE"),
            ("obs", "rollout plan plan", {"unit": "k"}, "OBSERVATION"),
            ("obs2", "rollout plan plan plan", {"unit": "k"}, "OBSERVATION"),
        ]
        async with open_memory_store() as store:
            for thought_id, content, metadata, thought_type in rows:
                await put(
                    store,
                    thought_id,
                    content=content,
                    metadata=metadata,
                    thought_type=thought_type,
                )
            result = await _search(
                store,
                read_only=read_only,
                collapse_key=["unit"],
                thought_type="OBSERVATION",
            )
        assert ids(result, "results") == ["obs"]


#: Twelve rows of unit "A" and one each of "B" and "C", stored after the others so that
#: whichever way the query-less fallback orders them (newest first, or by identifier,
#: descending) the twelve come first.
POOL_ROWS: list[tuple[str, str, dict[str, Any]]] = [
    ("b1", "pool", {"unit": "B"}),
    ("c1", "pool", {"unit": "C"}),
    *[(f"z{index:02d}", "pool", {"unit": "A"}) for index in range(12)],
]


class TestACollapsedSearchCanReturnFewerThanTopK:
    """Freed slots are filled only from engrava's widened pool: the declared limit."""

    async def test_a_pool_holding_one_unit_returns_one_row_though_other_units_match(
        self, read_only: bool
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store, POOL_ROWS)
            everything = await call(
                store, "search_memory", {"query_text": "", "top_k": 14}, read_only=read_only
            )
            others = await call(
                store,
                "search_memory",
                {"query_text": "", "top_k": 14, "metadata_in": {"unit": ["B", "C"]}},
                read_only=read_only,
            )
            collapsed = await call(
                store,
                "search_memory",
                {"query_text": "", "top_k": 3, "collapse_key": ["unit"]},
                read_only=read_only,
            )
        # The other units exist and match, so the short answer is the limit and not a filter.
        assert len(ids(everything, "results")) == 14
        assert sorted(ids(others, "results")) == ["b1", "c1"]
        assert len(ids(collapsed, "results")) < 3


class TestTheCollapseBlock:
    """What ran is echoed outside ``filtered``; without a key the response is unchanged."""

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [
            pytest.param(
                {"collapse_key": ["unit"]}, {"key": ["unit"], "max_per_unit": 1}, id="no-depth"
            ),
            pytest.param(
                {"collapse_key": ["unit"], "collapse_max_per_unit": None},
                {"key": ["unit"], "max_per_unit": 1},
                id="null-depth",
            ),
            pytest.param(
                {"collapse_key": ["source.kind", "turn"], "collapse_max_per_unit": 3},
                {"key": ["source.kind", "turn"], "max_per_unit": 3},
                id="composite-and-depth",
            ),
        ],
    )
    async def test_it_echoes_the_key_as_sent_and_the_depth_that_ran(
        self, read_only: bool, arguments: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            result = await _search(store, read_only=read_only, **arguments)
        assert payload(result)["collapse"] == expected

    async def test_without_a_key_the_response_is_the_one_the_previous_release_gave(
        self, read_only: bool
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            result = payload(await _search(store, read_only=read_only, top_k=3))
        assert set(result) == {"results", "backends_used"}
        assert [hit["thought_id"] for hit in result["results"]] == ["a1", "a2", "a3"]
        assert [hit["essence"] for hit in result["results"]] == [
            hit["essence"] for hit in PLAIN_ANSWER["results"]
        ]
        assert [hit["score"] for hit in result["results"]] == pytest.approx(
            [hit["score"] for hit in PLAIN_ANSWER["results"]]
        )
        assert result["backends_used"] == PLAIN_ANSWER["backends_used"]

    async def test_a_filtered_response_lists_the_filters_and_never_the_collapse(
        self, read_only: bool
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            with_filter = payload(
                await _search(
                    store, read_only=read_only, collapse_key=["unit"], thought_type="NOTE"
                )
            )
            without_filter = payload(
                await _search(store, read_only=read_only, collapse_key=["unit"])
            )
        assert with_filter["filtered"] == {"criteria": {"thought_type": "NOTE"}}
        assert with_filter["collapse"] == {"key": ["unit"], "max_per_unit": 1}
        assert "filtered" not in without_filter


_NEEDS_A_KEY = (
    "collapse_max_per_unit needs collapse_key: it sets how many rows of a unit are "
    "kept, and without a key there are no units. Send collapse_key too, or leave "
    "collapse_max_per_unit out. Nothing was searched."
)
_SCOPE_REASON = (
    "a thought in the default scope has no scope key, so each of them would be a unit of "
    "its own while the named scopes collapsed. Use the scopes argument to choose scopes, "
    "or group by another metadata path. Nothing was searched."
)
_PATH_ITEM = (
    "Each item in collapse_key must be a field name or a dotted path of field names, "
    "using letters, digits and underscores."
)
_WHOLE_NUMBER = "a whole number, not true, false or text"

REFUSAL_CASES: list[tuple[str, dict[str, Any], str]] = [
    ("empty list", {"collapse_key": []}, "collapse_key must list at least 1 item."),
    (
        "nine paths",
        {"collapse_key": [f"p{index}" for index in range(9)]},
        "collapse_key must list at most 8 items.",
    ),
    ("a path off the grammar", {"collapse_key": ["unit", "not a path"]}, _PATH_ITEM),
    ("a path that is not text", {"collapse_key": [5]}, _PATH_ITEM),
    ("a bare string", {"collapse_key": "unit"}, "collapse_key must be a list."),
    (
        "scope",
        {"collapse_key": ["scope"]},
        f"collapse_key cannot group by scope, at 'scope': {_SCOPE_REASON}",
    ),
    (
        "a path under scope",
        {"collapse_key": ["unit", "scope.x"]},
        f"collapse_key cannot group by scope, at 'scope.x': {_SCOPE_REASON}",
    ),
    (
        "depth zero",
        {"collapse_key": ["unit"], "collapse_max_per_unit": 0},
        "collapse_max_per_unit must be at least 1.",
    ),
    (
        "depth over the window",
        {"collapse_key": ["unit"], "collapse_max_per_unit": 1001},
        "collapse_max_per_unit must be at most 1000.",
    ),
    (
        "depth true",
        {"collapse_key": ["unit"], "collapse_max_per_unit": True},
        f"collapse_max_per_unit must be {_WHOLE_NUMBER}.",
    ),
    (
        "depth as text",
        {"collapse_key": ["unit"], "collapse_max_per_unit": "2"},
        f"collapse_max_per_unit must be {_WHOLE_NUMBER}.",
    ),
    (
        "depth fractional",
        {"collapse_key": ["unit"], "collapse_max_per_unit": 2.5},
        f"collapse_max_per_unit must be {_WHOLE_NUMBER}.",
    ),
    (
        "depth without a key",
        {"collapse_max_per_unit": 2},
        _NEEDS_A_KEY,
    ),
    (
        "depth with a null key",
        {"collapse_key": None, "collapse_max_per_unit": 2},
        _NEEDS_A_KEY,
    ),
]


class TestRefusals:
    """Each refusal names the argument and the rule, and nothing is searched."""

    @pytest.mark.parametrize(
        ("arguments", "sentence"),
        [(arguments, sentence) for _name, arguments, sentence in REFUSAL_CASES],
        ids=[name for name, _arguments, _sentence in REFUSAL_CASES],
    )
    async def test_the_refusal_is_the_sentence_and_nothing_is_searched(
        self,
        monkeypatch: pytest.MonkeyPatch,
        read_only: bool,
        arguments: dict[str, Any],
        sentence: str,
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            searches: list[dict[str, Any]] = []
            original = store.search_hybrid

            async def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- engrava's signature
                searches.append(kwargs)
                return await original(*args, **kwargs)

            monkeypatch.setattr(store, "search_hybrid", spy)
            result = await _search(store, read_only=read_only, **arguments)
            assert result.is_error is True
            assert searches == []
            # The spy sees a search when there is one, so the empty list above means none ran.
            control = await _search(store, read_only=read_only, collapse_key=["unit"])
            assert control.is_error is False
            assert len(searches) == 1
        assert error_text(result) == f"Error executing tool search_memory: {sentence}"

    async def test_eight_paths_and_one_path_are_accepted(self, read_only: bool) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            eight = await _search(
                store, read_only=read_only, collapse_key=[f"p{index}" for index in range(8)]
            )
            one = await _search(store, read_only=read_only, collapse_key=["unit"])
        assert eight.is_error is False
        assert one.is_error is False
        # The key was applied, not ignored: the response says what ran.
        assert payload(eight)["collapse"]["key"] == [f"p{index}" for index in range(8)]
        assert payload(one)["collapse"]["key"] == ["unit"]

    async def test_a_scope_prefix_is_a_path_segment_not_a_text_prefix(
        self, read_only: bool
    ) -> None:
        """Only a first segment equal to ``scope`` is refused."""
        async with open_memory_store() as store:
            await _seed(store)
            scoped = await _search(store, read_only=read_only, collapse_key=["scoped"])
            nested = await _search(store, read_only=read_only, collapse_key=["a.scope"])
        assert payload(scoped)["collapse"]["key"] == ["scoped"]
        assert payload(nested)["collapse"]["key"] == ["a.scope"]


class TestWhatReachesEngrava:
    """The wrapper passes collapse through and groups nothing itself."""

    async def test_the_paths_reach_engrava_in_its_form_and_order_with_the_depth(
        self, monkeypatch: pytest.MonkeyPatch, read_only: bool
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            seen: list[dict[str, Any]] = []
            original = store.search_hybrid

            async def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- engrava's signature
                seen.append(kwargs)
                return await original(*args, **kwargs)

            monkeypatch.setattr(store, "search_hybrid", spy)
            await _search(
                store,
                read_only=read_only,
                collapse_key=["b.c", "a"],
                collapse_max_per_unit=4,
            )
            await _search(store, read_only=read_only)
        assert seen[0]["collapse_key"] == ["$.b.c", "$.a"]
        assert seen[0]["collapse_max_per_unit"] == 4
        assert seen[1]["collapse_key"] is None
        assert seen[1]["collapse_max_per_unit"] is None


class TestADamagedUnitValue:
    """A unit value the database cannot decode is a damaged record, and says nothing of it."""

    SENTINEL = "UNITVALUE"

    async def test_the_answer_is_the_damaged_record_message_with_no_id_and_no_value(
        self, read_only: bool
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            await put(store, "d-77", content=QUERY, metadata={"unit": "D"})
            await store._db.execute(
                "UPDATE thought SET metadata_json = CAST(? AS TEXT) WHERE thought_id = 'd-77'",
                (f'{{"unit": "{self.SENTINEL} '.encode() + b'\xff"}',),
            )
            await store._db.commit()
            # Without a key the damaged value is never read.
            control = await _search(store, read_only=read_only, top_k=10)
            result = await _search(store, read_only=read_only, top_k=10, collapse_key=["unit"])
        assert control.is_error is False
        assert result.is_error is True
        text = error_text(result)
        assert text == f"Error executing tool search_memory: {_damaged_record_message('thought')}"
        assert "d-77" not in text
        assert self.SENTINEL not in text


class TestEssenceAndAccess:
    """Collapsed hits carry their essence and stage no access beyond the ranking call's."""

    @staticmethod
    async def _access_counts(store: SqliteEngravaCore) -> dict[str, int]:
        await store.flush_access_buffer()
        rows = await store._db.execute_fetchall(
            "SELECT thought_id, access_count FROM thought ORDER BY thought_id"
        )
        return {str(row[0]): int(row[1]) for row in rows}

    async def test_each_collapsed_hit_has_its_essence(self, read_only: bool) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            result = await _search(store, read_only=read_only, top_k=3, collapse_key=["unit"])
        assert {hit["thought_id"]: hit["essence"] for hit in payload(result)["results"]} == {
            "a1": "a1 essence",
            "b1": "b1 essence",
            "c1": "c1 essence",
        }

    async def test_reading_the_essence_adds_no_access_to_the_collapsed_ranking_call(self) -> None:
        async with open_memory_store(tracking=True) as via_tool:
            await _seed(via_tool)
            await _search(via_tool, read_only=False, top_k=3, collapse_key=["unit"])
            after_tool = await self._access_counts(via_tool)
        async with open_memory_store(tracking=True) as ranking_only:
            await _seed(ranking_only)
            await ranking_only.search_hybrid(
                QUERY, top_k=3, include_reflections=True, collapse_key=["$.unit"]
            )
            after_ranking = await self._access_counts(ranking_only)
        assert after_tool == after_ranking
        assert any(after_ranking.values()), "ranking must count, or the comparison says nothing"

    async def test_read_only_mode_stages_no_access(self) -> None:
        async with open_memory_store(tracking=True) as store:
            await _seed(store)
            result = await _search(store, read_only=True, top_k=3, collapse_key=["unit"])
            after = await self._access_counts(store)
        assert payload(result)["collapse"] == {"key": ["unit"], "max_per_unit": 1}
        assert set(after.values()) == {0}


class TestTheSchema:
    """``tools/list`` publishes both arguments, in both modes."""

    @pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
    async def test_the_arguments_are_published_with_their_bounds_and_defaults(
        self, read_only: bool
    ) -> None:
        from tests.scope_support import client_for

        async with open_memory_store() as store, client_for(store, read_only=read_only) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        properties = tools["search_memory"].input_schema["properties"]
        key = properties["collapse_key"]
        array = next(branch for branch in key["anyOf"] if branch.get("type") == "array")
        assert array["items"]["type"] == "string"
        assert array["items"]["pattern"] == r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$"
        assert (array["minItems"], array["maxItems"]) == (1, 8)
        assert key["default"] is None
        assert "scope is not accepted" in key["description"]
        depth = properties["collapse_max_per_unit"]
        assert depth["default"] is None
        assert "needs collapse_key" in depth["description"]
        assert "collapse_key" not in tools["search_memory"].input_schema.get("required", [])


FILE_CALLS: list[dict[str, Any]] = [
    {"query_text": QUERY, "top_k": 3},
    {"query_text": QUERY, "top_k": 3, "collapse_key": ["unit"]},
    {"query_text": QUERY, "top_k": 5, "collapse_key": ["unit"], "collapse_max_per_unit": 2},
    {"query_text": "", "top_k": 5, "collapse_key": ["unit"]},
    {"query_text": QUERY, "top_k": 3, "collapse_key": ["unit"], "thought_type": "NOTE"},
]


#: Facts the implementation docstring must state, and a client must be able to read.
UNIT_FACTS = [
    "keeps only the best-ranked rows of each unit",
    "after every filter",
    "a thought missing or null at any path of the key is its own unit",
    'true and 1 are one unit, "1" is another',
    "an object is compared by the compact JSON text SQLite extracts, member order kept",
    "groups with a string holding exactly that compact text, not a spaced one",
    "widens the candidate pool and can change the order among units",
    "a bounded pool can return fewer than top_k results while more matching units exist",
]


#: Each fact of :data:`UNIT_FACTS`, and how the description of ``search_memory`` states it.
DESCRIPTION_FACTS = {
    "keeps only the best-ranked rows of each unit": (
        "Set collapse_key to keep only the best-ranked rows of each unit"
    ),
    "after every filter": "Collapse runs after every filter",
    "a thought missing or null at any path of the key is its own unit": (
        "A thought missing any path of the key is its own unit and is never collapsed with "
        "another. A thought with null at any path of the key is its own unit too."
    ),
    'true and 1 are one unit, "1" is another': 'true and 1 are one unit, "1" is another',
    "an object is compared by the compact JSON text SQLite extracts, member order kept": (
        "an object is compared by the compact JSON text SQLite returns when it extracts it "
        "(insignificant whitespace removed, member order kept)"
    ),
    "groups with a string holding exactly that compact text, not a spaced one": (
        "an object is one unit with a string equal to that compact text but not with a string "
        "holding the text with spaces"
    ),
    "widens the candidate pool and can change the order among units": (
        "setting it widens the candidate pool, which can rescale the keyword scores and change "
        "the order among units"
    ),
    "a bounded pool can return fewer than top_k results while more matching units exist": (
        "Collapse fills freed slots only from that bounded pool, so a collapsed search can "
        "return fewer than top_k results while more matching thoughts or distinct units exist"
    ),
}


def _flat(text: str) -> str:
    """Collapse whitespace and drop Markdown and reST backticks."""
    return " ".join(text.replace("`", "").split())


def test_the_description_covers_every_collapse_fact() -> None:
    """No fact is left out of the wordings checked below."""
    assert list(DESCRIPTION_FACTS) == UNIT_FACTS


@pytest.mark.parametrize("read_only", [False, True], ids=["read-write", "read-only"])
@pytest.mark.parametrize("fact", DESCRIPTION_FACTS)
async def test_the_description_states_each_collapse_fact(fact: str, read_only: bool) -> None:
    """The description of ``search_memory`` says it, in both modes."""
    from tests.scope_support import client_for

    async with open_memory_store() as store, client_for(store, read_only=read_only) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert DESCRIPTION_FACTS[fact] in _flat(tools["search_memory"].description or "")


@pytest.mark.parametrize("fact", UNIT_FACTS)
def test_the_implementation_docstring_states_each_collapse_fact(fact: str) -> None:
    """The docstring of ``search_memory_impl`` carries the same facts."""
    assert fact in _flat(search_memory_impl.__doc__ or "")


class TestDirectCallsCheckTheDepthBound:
    """The implementation checks the depth itself, whatever the schema published."""

    @pytest.fixture(params=[False, True], ids=["read-write", "read-only"])
    def view_of(self, request: pytest.FixtureRequest) -> bool:
        """Call through the store itself, then through its read-only view."""
        assert isinstance(request.param, bool)
        return request.param

    @pytest.mark.parametrize("depth", [0, -1, 1001])
    async def test_a_depth_outside_one_to_the_window_is_refused_before_any_search(
        self, monkeypatch: pytest.MonkeyPatch, view_of: bool, depth: int
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            searches: list[object] = []
            original = store.search_hybrid

            async def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- engrava's signature
                searches.append(kwargs)
                return await original(*args, **kwargs)

            monkeypatch.setattr(store, "search_hybrid", spy)
            target = ReadOnlyEngrava(store) if view_of else store
            with pytest.raises(OutOfRangeBoundError) as caught:
                await search_memory_impl(
                    target, QUERY, collapse_key=["unit"], collapse_max_per_unit=depth
                )
            assert searches == []
            # The spy sees a search when there is one, so the empty list means none ran.
            await search_memory_impl(target, QUERY, collapse_key=["unit"])
            assert len(searches) == 1
        assert "collapse_max_per_unit" in str(caught.value)
        assert "1" in str(caught.value)

    @pytest.mark.parametrize("depth", [1, 1000])
    async def test_the_bounds_themselves_are_accepted_and_echoed(
        self, view_of: bool, depth: int
    ) -> None:
        async with open_memory_store() as store:
            await _seed(store)
            target = ReadOnlyEngrava(store) if view_of else store
            result = await search_memory_impl(
                target, QUERY, collapse_key=["unit"], collapse_max_per_unit=depth
            )
        assert result["collapse"]["max_per_unit"] == depth

    async def test_the_bound_is_checked_before_the_missing_key(self) -> None:
        """A depth that is out of range without a key gets the bound failure."""
        async with open_memory_store() as store:
            with pytest.raises(OutOfRangeBoundError):
                await search_memory_impl(store, QUERY, collapse_max_per_unit=0)


class TestTheReadOnlyRouteOverAFile:
    """The normal server and the real read-only route answer alike over the same file."""

    async def test_the_answers_are_equal_and_collapse_acted(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = tmp_path / "collapse.db"
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(path))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
        async with open_store(path) as store:
            await _seed(store)

        async def answers() -> list[Any]:
            async with connect_client(build_server()) as client:
                out = []
                for arguments in FILE_CALLS:
                    result = await client.call_tool("search_memory", arguments)
                    assert result.is_error is False, arguments
                    out.append(json.loads(json.dumps(result.structured_content)))
                return out

        read_write = await answers()
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        async with connect_client(build_server()) as client:
            tools = {tool.name for tool in (await client.list_tools()).tools}
        read_only = await answers()

        assert "store_thought" not in tools, "the second server really is the read-only route"
        assert read_only == read_write
        assert [hit["thought_id"] for hit in read_write[0]["results"]] == ["a1", "a2", "a3"]
        assert [hit["thought_id"] for hit in read_write[1]["results"]] == ["a1", "b1", "c1"]
        assert [hit["thought_id"] for hit in read_write[2]["results"]] == ["a1", "a2", "b1", "c1"]
        assert read_write[1]["collapse"] == {"key": ["unit"], "max_per_unit": 1}
        assert len(read_write[3]["results"]) == 3
