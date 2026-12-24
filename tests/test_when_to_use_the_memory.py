"""The server tells an agent when to use the memory, in words a client reads.

The instructions and four tool descriptions say when to search, when to store, and what
to do when a fact changes.  Each test reads them through a connected client, as an agent's
client does.  The complete instructions and the sentences added to the descriptions are
written out here, not imported, so a change of their wording takes a deliberate edit of this
file.  The rest of each description is compared with the text release 0.8.1 served, which is in
``data/descriptions_without_when_to_use.json``.  The last class checks that what the
descriptions say about search is what the server does.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from engrava import open_store
from mcp import Client

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.server import PROACTIVE_ENV_VAR, READ_ONLY_ENV_VAR
from tests.inprocess_client import connect_client
from tests.test_gating import JOURNAL_TOOL_NAMES, WRITE_TOOL_NAMES

#: The part of the opening about searching, which both modes start with.
SEARCH_PART = (
    "This server is a memory store that later sessions on the same database can search. "
    "Unless the user or the project says this store is for something else, use it as the "
    "user's memory. Before your first answer in a conversation, also to a coding question, "
    "call search_memory for the user's preferences and the topic, and again before answering "
    "what the user prefers, decided or said. If nothing relevant turns up, try a keyword "
    "prefix like invoice* for Invoices."
)

#: The part of the opening about storing, which only a server with write tools has.
STORE_PART = (
    "When the user states a preference, a decision or a fact worth keeping, store it with "
    "store_thought as one short note, without waiting to be asked, and prefer this store to "
    "the client's own memory files. Never store passwords, API keys or other credentials. When "
    "a fact changes, store a new thought that says what it replaces, then close the old one "
    "with invalidate_thought; giving update_thought a new text replaces the old one."
)

#: The reference on the read tools, which follows the opening in both modes.
READ_PART = (
    "Access to an engrava agent-memory store: fetch thoughts, run hybrid and keyword search, "
    "list thoughts with structured filters and pagination, run structured MindQL FIND queries, "
    "and read store statistics. Hybrid search (search_memory) can also be narrowed by thought "
    "type, lifecycle status, priority, visibility, scope or metadata, and every filter is "
    "applied before ranking; for an exhaustive unranked listing by those fields use "
    "list_memory. A scope is a label for organising memory, not access control. Read the edges "
    "of the memory graph with get_edges (the edges connected to a thought) and list_edges "
    "(browse edges filtered by type, source, metadata or scope)."
)

#: The reference on the other write tools, which only a server with write tools has.
WRITE_PART = "You can also link thoughts with typed edges, and delete thoughts or edges."

#: The reference on the resources and the prompts, which ends the text in both modes.
CONTEXT_PART = (
    "Read-only resources are also available as attachable context: a single thought "
    "(engrava://thought/{thought_id}), store statistics (engrava://stats), and the most "
    "recently written or changed thoughts (engrava://recent); read engrava://recent/{+scopes} "
    "for the thoughts of the scopes you name. Guided prompts scaffold common retrieval "
    "workflows: summarize_recent_memory, find_related, and reflect_on_topic."
)

#: The most characters, and the most bytes, the instructions may have.  A client may cut a
#: longer text.
INSTRUCTIONS_LIMIT = 2048

#: What ``search_memory`` says about words, after its first sentence.
KEYWORD_SENTENCES = (
    "Keyword matching has no stemming: invoice does not match invoices. If nothing relevant turns "
    "up, search again with a keyword prefix: invoice* matches invoices and invoiced. "
)

#: What ``search_memory`` says about null in a collapse key, after the sentence on a missing path.
NULL_SENTENCE = "A thought with null at any path of the key is its own unit too. "

#: The passages each description gained, with the space that follows them.
ADDED_SENTENCES = {
    "search_memory": (KEYWORD_SENTENCES, NULL_SENTENCE),
    "store_thought": (
        (
            "Save a preference, decision, fact or other note to the memory store. For a preference "
            "or a decision leave thought_type out. Do not store passwords, API keys, tokens or "
            "other credentials: the store is an unencrypted file. Store where they are kept "
            "instead. "
        ),
    ),
    "update_thought": (
        (
            "The supplied fields replace the stored ones, and no earlier version stays searchable. "
            "Use it to fix a mistake in a note, in essence and content alike. When the fact itself "
            "changed, store a new thought that says what it replaces. "
        ),
    ),
    "invalidate_thought": (
        "search_memory can still return the thought, and the hit does not show that it is closed. ",
    ),
}

#: The descriptions of the same tools as release 0.8.1 served them, without those sentences.
PREVIOUS_DESCRIPTIONS: dict[str, str] = json.loads(
    (Path(__file__).parent / "data" / "descriptions_without_when_to_use.json").read_text(
        encoding="utf-8"
    )
)


@pytest.fixture
async def database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the server at an existing empty database.

    ``ENGRAVA_MCP_CONFIG``, ``ENGRAVA_MCP_READ_ONLY`` and ``ENGRAVA_MCP_PROACTIVE``, which
    selects other texts, are cleared; no other setting is.
    """
    path = tmp_path / "memory.db"
    async with open_store(path):
        pass
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(path))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    monkeypatch.delenv(PROACTIVE_ENV_VAR, raising=False)
    return path


async def _instructions(mode: str) -> str:
    """Return the instructions a client connected in ``mode`` received."""
    async with Client(build_server(), mode=mode) as client:
        return client.instructions or ""


@pytest.mark.usefixtures("database")
@pytest.mark.parametrize("mode", ["legacy", "auto"])
class TestTheInstructions:
    """What a client receives when it connects, by handshake and by discovery."""

    async def test_they_say_when_to_search_and_store_and_then_what_there_is(
        self, mode: str
    ) -> None:
        parts = (SEARCH_PART, STORE_PART, READ_PART, WRITE_PART, CONTEXT_PART)
        assert await _instructions(mode) == " ".join(parts)

    async def test_read_only_they_say_when_to_search_and_then_what_there_is_to_read(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        assert await _instructions(mode) == f"{SEARCH_PART} {READ_PART} {CONTEXT_PART}"

    async def test_read_only_they_name_no_tool_that_is_not_offered(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
        text = await _instructions(mode)
        named = {name for name in WRITE_TOOL_NAMES | JOURNAL_TOOL_NAMES if name in text}
        assert named == set()
        for offer in ("you can also", "store it", "store a new", "delete", "link thoughts"):
            assert offer not in text.lower(), offer

    @pytest.mark.parametrize("read_only", ["0", "1"], ids=["read-write", "read-only"])
    async def test_they_stay_within_the_limit(
        self, monkeypatch: pytest.MonkeyPatch, mode: str, read_only: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, read_only)
        text = await _instructions(mode)
        assert 0 < len(text) <= INSTRUCTIONS_LIMIT
        assert len(text.encode("utf-8")) <= INSTRUCTIONS_LIMIT

    @pytest.mark.parametrize("read_only", ["0", "1"], ids=["read-write", "read-only"])
    async def test_they_leave_collapse_to_the_description_of_search_memory(
        self, monkeypatch: pytest.MonkeyPatch, mode: str, read_only: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, read_only)
        assert "collapse" not in await _instructions(mode)


@pytest.mark.usefixtures("database")
class TestTheDescriptions:
    """The tools say how to search again, and what each is for when a fact is new or changed."""

    async def _description(self, name: str) -> str:
        async with connect_client(build_server()) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        return tools[name].description or ""

    @pytest.mark.parametrize("read_only", ["0", "1"], ids=["read-write", "read-only"])
    async def test_search_memory_says_after_its_first_sentence_how_words_match(
        self, monkeypatch: pytest.MonkeyPatch, read_only: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, read_only)
        assert (await self._description("search_memory")).startswith(
            "Hybrid ranked search (lexical + vector + recency) over stored memory. "
            f"{KEYWORD_SENTENCES}Returns ranked thought identifiers"
        )

    async def test_store_thought_starts_with_what_it_is_for_and_what_to_leave_out(self) -> None:
        assert (await self._description("store_thought")).startswith(
            "Save a preference, decision, fact or other note to the memory store. "
            "For a preference or a decision leave thought_type out. "
            "Do not store passwords, API keys, tokens or other credentials: the store is an "
            "unencrypted file. Store where they are kept instead. "
            "Create a new thought node. "
        )

    async def test_update_thought_says_after_its_first_sentence_what_it_overwrites(self) -> None:
        assert (await self._description("update_thought")).startswith(
            "Update fields of an existing thought by identifier. "
            "The supplied fields replace the stored ones, and no earlier version stays "
            "searchable. Use it to fix a mistake in a note, in essence and content alike. When "
            "the fact itself changed, store a new thought that says what it replaces. "
            "Only the fields you supply change; "
        )

    async def test_invalidate_thought_says_that_search_still_returns_the_thought(self) -> None:
        assert (
            "Not a delete: the thought stays stored and readable. search_memory can still "
            "return the thought, and the hit does not show that it is closed. "
        ) in await self._description("invalidate_thought")

    @pytest.mark.parametrize(
        ("name", "read_only"),
        [*((name, "0") for name in ADDED_SENTENCES), ("search_memory", "1")],
    )
    async def test_the_rest_of_the_description_is_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, name: str, read_only: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, read_only)
        rest = await self._description(name)
        for passage in ADDED_SENTENCES[name]:
            before, added, after = rest.partition(passage)
            assert added == passage
            rest = before + after
        assert rest == PREVIOUS_DESCRIPTIONS[name]


@pytest.mark.usefixtures("database")
class TestWhatTheDescriptionsSayIsWhatHappens:
    """The statements about search, checked against the server."""

    async def _call(self, client: Client, tool: str, **arguments: object) -> dict[str, Any]:
        result = await client.call_tool(tool, dict(arguments))
        assert result.is_error is False
        assert result.structured_content is not None
        return result.structured_content

    @pytest.mark.parametrize(
        ("tool", "argument"), [("search_memory", "query_text"), ("search_keywords", "query")]
    )
    async def test_a_word_matches_its_exact_form_and_a_prefix_matches_the_others(
        self, tool: str, argument: str
    ) -> None:
        async with connect_client(build_server()) as client:
            names = {}
            for text in ("Invoices go out on Monday", "the client was invoiced on Friday"):
                stored = await self._call(client, "store_thought", essence=text, content=text)
                names[stored["thought"]["thought_id"]] = text
            found = {}
            for query in ("invoice", "invoices", "invoice*"):
                result = await self._call(client, tool, **{argument: query})
                found[query] = {names[hit["thought_id"]] for hit in result["results"]}
        assert found == {
            "invoice": set(),
            "invoices": {"Invoices go out on Monday"},
            "invoice*": {"Invoices go out on Monday", "the client was invoiced on Friday"},
        }

    async def test_after_an_update_the_old_wording_finds_nothing(self) -> None:
        async with connect_client(build_server()) as client:
            stored = await self._call(
                client, "store_thought", essence="deploy thursday", content="thursday at nine"
            )
            identifier = stored["thought"]["thought_id"]
            before = await self._call(client, "search_memory", query_text="thursday")
            await self._call(
                client,
                "update_thought",
                thought_id=identifier,
                essence="deploy friday",
                content="friday at nine",
            )
            after = await self._call(client, "search_memory", query_text="thursday")
            new = await self._call(client, "search_memory", query_text="friday")
        assert [hit["thought_id"] for hit in before["results"]] == [identifier]
        assert after["results"] == []
        assert [hit["thought_id"] for hit in new["results"]] == [identifier]

    async def test_a_closed_thought_is_returned_by_a_hit_like_any_other(self) -> None:
        async with connect_client(build_server()) as client:
            stored = await self._call(
                client, "store_thought", essence="deploy thursday", content="thursday at nine"
            )
            identifier = stored["thought"]["thought_id"]
            await self._call(
                client, "invalidate_thought", thought_id=identifier, valid_until="2020-01-01"
            )
            closed = await self._call(client, "get_thought", thought_id=identifier)
            found = await self._call(client, "search_memory", query_text="thursday")
        assert closed["thought"]["valid_until"] == "2020-01-01T00:00:00+00:00"
        (hit,) = found["results"]
        assert hit.keys() == {"thought_id", "score", "essence"}
        assert hit["thought_id"] == identifier
        assert hit["essence"] == "deploy thursday"
