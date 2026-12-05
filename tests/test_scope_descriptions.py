"""The tool descriptions, the README and the schema say the same things about scope.

Each fact below is a sentence a client needs and the contract requires, and the same
sentence must appear in the tool's description on the wire and in the README, so the
two cannot drift apart.  The comparison ignores Markdown backticks and line breaks.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.scope_support import client_for, open_store

REPO_ROOT = Path(__file__).resolve().parent.parent

#: The sentence every description that mentions scope carries.
SCOPE_IS_A_LABEL = (
    "A scope is a label for organising memory, not access control: nothing stops a call "
    "from reading another scope."
)

#: ``(tool, sentence)``: the sentence is in that tool's description and in the README.
FACTS = [
    ("store_thought", SCOPE_IS_A_LABEL),
    ("search_memory", SCOPE_IS_A_LABEL),
    ("list_memory", SCOPE_IS_A_LABEL),
    ("list_edges", SCOPE_IS_A_LABEL),
    ("store_thought", "The same content in two scopes is two thoughts."),
    (
        "store_thought",
        (
            "its metadata and visibility are returned as they are, and the metadata and "
            "visibility you send are ignored too"
        ),
    ),
    ("update_thought", "This tool takes no scope argument and keeps the scope the thought has"),
    (
        "search_memory",
        (
            "Every filter is applied before ranking, so top_k returns up to that many matching "
            "thoughts"
        ),
    ),
    (
        "search_memory",
        (
            "keyword (BM25) scores are computed over the whole store, so a thought a filter "
            "excludes can still change an included thought's keyword score, and with it which "
            "included thoughts are returned and in what order; it never appears in the results"
        ),
    ),
    (
        "search_memory",
        "and without collapse a short list means fewer matching thoughts ranked",
    ),
    (
        "search_memory",
        (
            "Set collapse_key to keep only the best-ranked rows of each unit, a unit being the "
            "thoughts that hold the same value at every path of the key, and "
            "collapse_max_per_unit to keep more than one row per unit (it needs collapse_key)."
        ),
    ),
    (
        "search_memory",
        (
            "Collapse runs after every filter, so a unit's representative is chosen among "
            "matching thoughts only, and a response with collapse_key carries a collapse block "
            "with the key you sent and the depth that ran."
        ),
    ),
    (
        "search_memory",
        (
            "A thought missing any path of the key is its own unit and is never collapsed with "
            "another."
        ),
    ),
    (
        "search_memory",
        (
            'Values are compared as SQLite reads them: true and 1 are one unit, "1" is another, '
            "and an object is compared by the compact JSON text SQLite returns when it extracts "
            "it (insignificant whitespace removed, member order kept), so the same keys in "
            "another order are two units, and an object is one unit with a string equal to that "
            "compact text but not with a string holding the text with spaces."
        ),
    ),
    (
        "search_memory",
        (
            "Collapse is not a filter: it never changes which thoughts are eligible, but setting "
            "it widens the candidate pool, which can rescale the keyword scores and change the "
            "order among units, so a collapsed result is not always a subset of the uncollapsed "
            "one in the same order."
        ),
    ),
    (
        "search_memory",
        (
            "Collapse fills freed slots only from that bounded pool, so a collapsed search can "
            "return fewer than top_k results while more matching thoughts or distinct units "
            "exist."
        ),
    ),
    (
        "list_memory",
        (
            "Every filter is applied before the order, the limit and the offset, so a page is "
            "full whenever enough matching thoughts remain, and consecutive pages select each "
            "matching stored row once while the matching rows and their order do not change "
            "between them."
        ),
    ),
    (
        "list_memory",
        (
            "Provenance is an unverified hint recorded by whoever wrote the thought, not an "
            "identity this server checks, and no tool of this server writes it, so on a store "
            "written only through this server provenance_filter matches nothing"
        ),
    ),
    (
        "list_edges",
        (
            "Every filter is applied before the limit and the offset, so a page is full "
            "whenever enough matching edges remain, and consecutive pages select each matching "
            "stored row once while the matching rows and their order do not change between them."
        ),
    ),
    (
        "query_memory",
        (
            "FIND has no scope or metadata predicate, so it reads every scope; for a scoped read "
            "use list_memory (thoughts) or list_edges (edges)"
        ),
    ),
    (
        "search_keywords",
        (
            "searches every scope and takes no filter; use search_memory with scopes for a "
            "scoped search"
        ),
    ),
]


def _plain(text: str) -> str:
    """Drop Markdown backticks and collapse every run of whitespace to one space."""
    return re.sub(r"\s+", " ", text.replace("`", "")).strip()


async def _descriptions() -> dict[str, str]:
    """Return every tool's description as a client reads it."""
    async with open_store() as store, client_for(store) as client:
        return {tool.name: tool.description or "" for tool in (await client.list_tools()).tools}


@pytest.mark.parametrize(
    ("tool", "sentence"), FACTS, ids=[f"{tool}: {sentence[:40]}" for tool, sentence in FACTS]
)
class TestEachFactIsStatedOnTheWireAndInTheReadme:
    """A sentence the contract requires is in the description and the README."""

    async def test_the_description_states_it(self, tool: str, sentence: str) -> None:
        assert _plain(sentence) in _plain((await _descriptions())[tool])

    def test_the_readme_states_it(self, tool: str, sentence: str) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert _plain(sentence) in _plain(readme)


class TestTheShortListSentenceIsQualified:
    """The sentence that a short list means fewer matching thoughts holds without collapse only."""

    UNQUALIFIED = "and a short list means fewer matching thoughts ranked"

    async def test_the_description_no_longer_says_it_without_the_qualification(self) -> None:
        assert _plain(self.UNQUALIFIED) not in _plain((await _descriptions())["search_memory"])

    def test_the_readme_no_longer_says_it_without_the_qualification(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert _plain(self.UNQUALIFIED) not in _plain(readme)


class TestTheReadmeSurfaceTable:
    """The README lists the new resource template and the arguments by name."""

    def test_the_resource_count_and_the_template_are_listed(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "**Resources (4):**" in readme
        assert "`engrava://recent/{+scopes}`" in readme

    @pytest.mark.parametrize(
        "argument",
        [
            "scopes",
            "metadata_equals",
            "metadata_in",
            "visibility",
            "provenance_filter",
            "offset",
            "collapse_key",
            "collapse_max_per_unit",
        ],
    )
    def test_each_new_argument_is_named(self, argument: str) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert f"`{argument}`" in readme

    async def test_the_scope_grammar_is_described_in_both_places(self) -> None:
        readme = _plain((REPO_ROOT / "README.md").read_text(encoding="utf-8"))
        phrase = "a name of 1 to 64 characters of lowercase letters, digits and _ . : -"
        assert phrase in readme
        async with open_store() as store, client_for(store) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        scope = tools["store_thought"].input_schema["properties"]["scope"]
        assert "1 to 64 characters" in scope["description"]
