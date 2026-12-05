"""``store_thought`` can give a thought an expiry.

The argument is ``expires_after_seconds``.  What these tests pin:

* the schema publishes the range, and the argument exists only in read-write mode;
* a stored thought's summary carries ``expires_at``, ``null`` when there is none;
* a deduplication hit returns the existing thought with its own expiry unchanged;
* the range is checked in the tool body too, and the two ends are stored by engrava;
* the description states what an expiry does and does not do, and an expired thought
  behaves that way on a fresh store;
* a search whose first vector window is full of expired rows still fills ``top_k``.
"""

from __future__ import annotations

import asyncio
import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from engrava import (
    CoreThoughtRecord,
    LifecycleStatus,
    Priority,
    SqliteEngravaCore,
    ThoughtType,
    open_store,
)
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.constants import MAX_EXPIRES_AFTER_SECONDS, MIN_EXPIRES_AFTER_SECONDS
from engrava_mcp.errors import OutOfRangeBoundError
from engrava_mcp.provider import StoreProvider
from engrava_mcp.registration import register_tools
from engrava_mcp.server import READ_ONLY_ENV_VAR, store_thought_impl
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from mcp import Client

#: The longest expiry the schema accepts: 100 years of 365.25 days.
LONGEST = 3_155_760_000

#: The sentence the ``search_memory`` description and the README share about the instant
#: at which search judges expiry.
_SEARCH_SENTENCE = (
    "With `recency_now`, search also judges expiry at that instant: a thought whose expiry "
    "falls after it is not excluded by expiry (the other filters, such as archived exclusion "
    "and the window, still apply), and one whose expiry falls before it is hidden. Without "
    "`recency_now`, expiry is judged on the server's clock."
)

#: Words the surface may not use about an expiry.
RESERVED_WORD = "retention"


@pytest.fixture
def serving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the server at an empty database in a read-write deployment."""
    database = tmp_path / "expiry.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(database))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    return database


def _text(result: Any) -> str:  # noqa: ANN401 -- a call result, only its text block is read
    """Return the text of a result's first block."""
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


async def _store(client: Client, **arguments: Any) -> dict[str, Any]:  # noqa: ANN401 -- JSON arguments
    """Call ``store_thought`` and return its thought summary."""
    result = await client.call_tool("store_thought", {"essence": "e", "content": "c", **arguments})
    assert not result.is_error, _text(result)
    assert result.structured_content is not None
    thought: dict[str, Any] = result.structured_content["thought"]
    return thought


def _seconds_from_now(stamp: str) -> float:
    """Return how many seconds ``stamp`` lies after the present moment."""
    return (
        datetime.datetime.fromisoformat(stamp) - datetime.datetime.now(datetime.UTC)
    ).total_seconds()


class TestTheSchema:
    """``tools/list`` states the range, in read-write mode only."""

    async def test_the_argument_is_an_optional_integer_from_one_to_the_century(
        self, serving: Path
    ) -> None:
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "store_thought")
        prop = tool.input_schema["properties"]["expires_after_seconds"]
        integer = next(branch for branch in prop["anyOf"] if branch["type"] == "integer")
        assert (integer["minimum"], integer["maximum"]) == (1, LONGEST)
        assert {"type": "null"} in prop["anyOf"]
        assert prop["default"] is None
        assert "expires_after_seconds" not in tool.input_schema.get("required", [])

    async def test_the_range_constants_are_the_published_range(self) -> None:
        assert (MIN_EXPIRES_AFTER_SECONDS, MAX_EXPIRES_AFTER_SECONDS) == (1, LONGEST)

    async def test_the_tool_is_absent_in_read_only_mode(
        self, serving: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with connect_client(build_server()):
            pass
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "true")
        async with connect_client(build_server()) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
        assert "store_thought" not in names


class TestTheSummary:
    """The summary carries ``expires_at``, ``null`` when there is none."""

    async def test_a_thought_with_an_expiry_returns_it(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            stored = await _store(client, expires_after_seconds=3600)
            read = await client.call_tool("get_thought", {"thought_id": stored["thought_id"]})
        assert read.structured_content is not None
        assert stored["expires_at"] == read.structured_content["thought"]["expires_at"]
        assert 3590 < _seconds_from_now(stored["expires_at"]) <= 3600

    async def test_a_thought_without_one_returns_null(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            omitted = await _store(client)
            sent_null = await _store(client, expires_after_seconds=None)
        assert omitted["expires_at"] is None
        assert sent_null["expires_at"] is None

    async def test_the_other_summary_fields_are_unchanged(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            stored = await _store(client, expires_after_seconds=60)
        assert set(stored) == {
            "thought_id",
            "essence",
            "thought_type",
            "priority",
            "lifecycle_status",
            "expires_at",
            "scope",
            "visibility",
        }

    async def test_a_whole_number_sent_as_a_float_is_kept(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            stored = await _store(client, expires_after_seconds=60.0)
        assert 50 < _seconds_from_now(stored["expires_at"]) <= 60


class TestADeduplicationHit:
    """A hit returns the existing thought; its expiry is not changed by the new call."""

    async def test_a_hit_keeps_a_missing_expiry(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            first = await _store(client, deduplicate=True)
            second = await _store(client, deduplicate=True, expires_after_seconds=3600)
        assert second["thought_id"] == first["thought_id"]
        assert first["expires_at"] is None
        assert second["expires_at"] is None

    async def test_a_hit_keeps_the_existing_expiry(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            first = await _store(client, deduplicate=True, expires_after_seconds=60)
            second = await _store(client, deduplicate=True, expires_after_seconds=7200)
        assert second["thought_id"] == first["thought_id"]
        assert second["expires_at"] == first["expires_at"]
        assert _seconds_from_now(second["expires_at"]) <= 60

    async def test_without_deduplicate_the_same_content_is_a_new_thought_with_its_own_expiry(
        self, serving: Path
    ) -> None:
        async with connect_client(build_server()) as client:
            first = await _store(client, expires_after_seconds=60)
            second = await _store(client, expires_after_seconds=7200)
        assert second["thought_id"] != first["thought_id"]
        assert _seconds_from_now(second["expires_at"]) > 7000

    async def test_the_description_says_so(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "store_thought")
        description = tool.description or ""
        assert "deduplicate" in description
        assert "may be returned unchanged, its expiry included" in description
        assert "expires_after_seconds is then ignored" in description


class TestTheRange:
    """The schema refuses a value outside the range; the body checks it too."""

    @pytest.mark.parametrize("value", [1, LONGEST])
    async def test_the_two_ends_are_stored_by_engrava(self, serving: Path, value: int) -> None:
        async with connect_client(build_server()) as client:
            stored = await _store(client, expires_after_seconds=value)
        assert value - 10 < _seconds_from_now(stored["expires_at"]) <= value

    @pytest.mark.parametrize(
        ("value", "sentence"),
        [
            (0, "expires_after_seconds must be at least 1."),
            (-5, "expires_after_seconds must be at least 1."),
            (LONGEST + 1, f"expires_after_seconds must be at most {LONGEST}."),
            (10**12, f"expires_after_seconds must be at most {LONGEST}."),
            (True, "expires_after_seconds must be a whole number, not true, false or text."),
            ("60", "expires_after_seconds must be a whole number, not true, false or text."),
            (1.5, "expires_after_seconds must be a whole number, not true, false or text."),
        ],
    )
    async def test_a_value_the_schema_refuses_is_worded_by_the_server(
        self, serving: Path, value: object, sentence: str
    ) -> None:
        async with connect_client(build_server()) as client:
            result = await client.call_tool(
                "store_thought", {"essence": "e", "content": "c", "expires_after_seconds": value}
            )
            listed = await client.call_tool("list_memory", {})
        assert result.is_error
        assert _text(result).endswith(sentence), _text(result)
        assert listed.structured_content is not None
        assert listed.structured_content["thoughts"] == []

    @pytest.mark.parametrize("value", [0, -1, LONGEST + 1, 10**12])
    async def test_the_body_refuses_a_value_outside_the_range_before_the_store(
        self, value: int
    ) -> None:
        # The schema refuses first over the wire, so the in-body check is reached directly.
        # No store is given: a call that got past the check would fail on it, not on the bound.
        with pytest.raises(OutOfRangeBoundError) as refused:
            await store_thought_impl(None, "e", "c", expires_after_seconds=value)  # type: ignore[arg-type]
        assert "expires_after_seconds" in str(refused.value)

    async def test_the_value_reaches_engrava_unchanged(self, store: SqliteEngravaCore) -> None:
        result = await store_thought_impl(store, "e", "c", expires_after_seconds=90)
        direct = await store.get_thought(result["thought"]["thought_id"])
        assert direct is not None
        assert direct.expires_at == result["thought"]["expires_at"]
        assert 80 < _seconds_from_now(result["thought"]["expires_at"]) <= 90


class TestTheDescription:
    """The tool's text says what an expiry does and does not do."""

    async def _description(self, serving: Path) -> tuple[str, str]:
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "store_thought")
        argument = tool.input_schema["properties"]["expires_after_seconds"]["description"]
        return tool.description or "", argument

    async def test_the_four_facts(self, serving: Path) -> None:
        description, _ = await self._description(serving)
        assert (
            "hidden from search_memory, which judges expiry at its recency_now when one is "
            "given and otherwise on the server's clock, and, by default, from list_memory, "
            "which judges it on the server's clock (include_expired shows it)"
        ) in description
        assert "hidden from search_memory and, by default, from list_memory" not in description
        assert "still returned by get_thought and by query_memory FIND" in description
        assert "delete_thought removes it" in description
        assert "cleanup pass of the memory engine" in description
        assert "ttl.check_every_n_operations" in description
        assert "ttl.strategy" in description
        assert "delete removes the thought" in description
        assert "archive, the default, keeps it with lifecycle_status ARCHIVED" in description
        assert "its expiry cleared" in description
        assert "No tool of this server runs the cleanup pass" in description

    async def test_the_word_is_expiry_never_retention(self, serving: Path) -> None:
        description, argument = await self._description(serving)
        assert "expiry" in description
        assert RESERVED_WORD not in description.lower()
        assert RESERVED_WORD not in argument.lower()

    async def test_the_argument_states_its_range(self, serving: Path) -> None:
        _, argument = await self._description(serving)
        assert "from 1 to 3155760000" in argument


class TestAnExpiredThoughtOnAFreshStore:
    """What the description says is what a fresh store does."""

    async def test_hidden_from_search_and_list_visible_by_id_and_find(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            expiring = await _store(
                client,
                essence="Quokka expiring",
                content="quokka expiring",
                expires_after_seconds=1,
            )
            kept = await _store(client, essence="Quokka kept", content="quokka kept")
            await asyncio.sleep(2.0)
            expiring_id = expiring["thought_id"]

            search = await client.call_tool("search_memory", {"query_text": "quokka"})
            listed = await client.call_tool("list_memory", {})
            listed_all = await client.call_tool("list_memory", {"include_expired": True})
            fetched = await client.call_tool("get_thought", {"thought_id": expiring_id})
            found = await client.call_tool(
                "query_memory", {"query": f"FIND thoughts WHERE thought_id = '{expiring_id}'"}
            )

        assert search.structured_content is not None
        assert [hit["thought_id"] for hit in search.structured_content["results"]] == [
            kept["thought_id"]
        ]
        assert listed.structured_content is not None
        assert [t["thought_id"] for t in listed.structured_content["thoughts"]] == [
            kept["thought_id"]
        ]
        assert listed_all.structured_content is not None
        assert {t["thought_id"] for t in listed_all.structured_content["thoughts"]} == {
            expiring_id,
            kept["thought_id"],
        }
        assert fetched.structured_content is not None
        assert fetched.structured_content["found"] is True
        assert found.structured_content is not None
        assert [row["thought_id"] for row in found.structured_content["rows"]] == [expiring_id]

    async def test_a_thought_not_yet_expired_is_visible_everywhere(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            stored = await _store(
                client,
                essence="Quokka waiting",
                content="quokka waiting",
                expires_after_seconds=3600,
            )
            search = await client.call_tool("search_memory", {"query_text": "quokka"})
            listed = await client.call_tool("list_memory", {})
        assert search.structured_content is not None
        assert [h["thought_id"] for h in search.structured_content["results"]] == [
            stored["thought_id"]
        ]
        assert listed.structured_content is not None
        assert [t["thought_id"] for t in listed.structured_content["thoughts"]] == [
            stored["thought_id"]
        ]

    async def test_nothing_in_the_tool_list_runs_a_cleanup(self, serving: Path) -> None:
        async with connect_client(build_server()) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
        assert not {name for name in names if "cleanup" in name or "expire" in name}


class _FixedVectorProvider:
    """An embedding provider that maps every query text to one 4-dimensional vector."""

    dimension = 4
    model_name = "fixed-vector"

    async def embed(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0, 0.0, 0.0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


def _core_thought(thought_id: str, *, expires_at: str | None = None) -> CoreThoughtRecord:
    """Build a thought no word of the search query appears in."""
    return CoreThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.BELIEF,
        essence=f"Note {thought_id}",
        content=f"Body of {thought_id}",
        priority=Priority.P2,
        lifecycle_status=LifecycleStatus.ACTIVE,
        created_cycle=0,
        updated_cycle=0,
        source="test",
        expires_at=expires_at,
    )


class TestTheVectorWindow:
    """Expired rows that fill the first vector window do not shorten the result."""

    #: More than the largest over-fetch the vector arm makes beyond ``top_k``.
    EXPIRED_ROWS = 520
    LIVE_ROWS = 6
    TOP_K = 5

    async def test_top_k_live_results_come_back(self, tmp_path: Path) -> None:
        config_path = tmp_path / "engrava.yaml"
        config_path.write_text(
            f"database:\n  path: {tmp_path / 'vec.db'}\n"
            "extensions:\n  vector:\n    backend: sqlite-vec\n    dimension: 4\n",
            encoding="utf-8",
        )
        store = await SqliteEngravaCore.from_config(str(config_path))
        try:
            # Every expired row is nearer to the query than every live row, so the
            # first vector window holds nothing but expired rows.
            for number in range(self.EXPIRED_ROWS):
                thought_id = f"expired-{number:04d}"
                await store.create_thought(
                    _core_thought(thought_id, expires_at="2020-01-01T00:00:00+00:00")
                )
                await store.store_embedding(thought_id, [1.0, 0.001 * number, 0.0, 0.0])
            for number in range(self.LIVE_ROWS):
                thought_id = f"live-{number}"
                await store.create_thought(_core_thought(thought_id))
                await store.store_embedding(thought_id, [1.0, 1.0 + number, 0.0, 0.0])
            store._embedding_provider = _FixedVectorProvider()  # type: ignore[assignment]

            server = MCPServer("expiry-vector-window")
            provider = StoreProvider()
            provider.set(store)
            register_tools(server, provider, read_only=False)
            async with connect_client(server) as client:
                result = await client.call_tool(
                    "search_memory", {"query_text": "zzqqxx", "top_k": self.TOP_K}
                )
        finally:
            await store.close()

        assert result.structured_content is not None
        ids = [hit["thought_id"] for hit in result.structured_content["results"]]
        assert len(ids) == self.TOP_K
        assert all(thought_id.startswith("live-") for thought_id in ids)


class TestTheReadme:
    """The README states the same facts as the tool's description."""

    def test_the_expiry_paragraph(self) -> None:
        readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
        for fact in (
            "`expires_after_seconds`, a whole number from 1\nto 3155760000",
            "`expires_at`, the stored expiry",
            "its expiry included",
            (
                "hidden from `search_memory`, which judges expiry at\nits `recency_now` when one "
                "is given and otherwise on the server's clock, and, by\ndefault, from "
                "`list_memory`, which judges it on the server's clock\n(`include_expired` "
                "shows it)"
            ),
            "still returned by\n`get_thought` and by `query_memory` `FIND`",
            "`ttl.check_every_n_operations`",
            "`archive`, the default, keeps it with\n`lifecycle_status` `ARCHIVED`",
            "and its expiry cleared, so it no longer counts as\nexpired",
            "No tool of this server runs the cleanup pass",
        ):
            assert fact in readme, fact
        assert RESERVED_WORD not in readme.lower()
        assert "hidden from `search_memory` and, by default," not in readme

    def test_the_search_memory_paragraph_names_the_expiry_instant(self) -> None:
        readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
        assert " ".join(readme.split()).count(_SEARCH_SENTENCE) == 1


class TestTheSearchDescription:
    """``search_memory`` says at which instant it judges expiry."""

    @pytest.mark.parametrize("read_only", [False, True])
    async def test_the_sentence_is_listed_in_both_modes(
        self, serving: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
    ) -> None:
        if read_only:
            await _seed(serving, _NEVER)
            monkeypatch.setenv(READ_ONLY_ENV_VAR, "true")
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "search_memory")
        description = tool.description or ""
        assert _SEARCH_SENTENCE.replace("`", "") in description
        assert "Recency takes part in the ranking only when you pass recency_now" in description


#: Text every seeded thought shares, so one query matches them all.
_SHARED_WORD = "zebra"

#: Identifier, expiry and lifecycle state of the seeded thoughts, in seeding order.
_PAST = ("past", "2020-06-01T00:00:00+00:00", LifecycleStatus.ACTIVE)
_FUTURE = ("future", "2099-01-01T00:00:00+00:00", LifecycleStatus.ACTIVE)
_NEVER = ("never", None, LifecycleStatus.ACTIVE)
_ARCHIVED = ("archived", "2099-01-01T00:00:00+00:00", LifecycleStatus.ARCHIVED)

#: A "now" before the past thought expires, and one after the future thought does.
_BEFORE_PAST = "2020-01-01T00:00:00+00:00"
_AFTER_FUTURE = "2100-01-01T00:00:00+00:00"


async def _seed(database: Path, *rows: tuple[str, str | None, LifecycleStatus]) -> None:
    """Add thoughts that differ only in id, expiry and lifecycle state, through engrava."""
    async with open_store(database) as store:
        for thought_id, expires_at, status in rows:
            record = _core_thought(thought_id, expires_at=expires_at).model_copy(
                update={"lifecycle_status": status, "content": f"{_SHARED_WORD} {thought_id}"}
            )
            await store.create_thought(record)


async def _search_ids(client: Client, **arguments: Any) -> set[str]:  # noqa: ANN401 -- JSON arguments
    result = await client.call_tool("search_memory", {"query_text": _SHARED_WORD, **arguments})
    assert not result.is_error, _text(result)
    assert result.structured_content is not None
    return {hit["thought_id"] for hit in result.structured_content["results"]}


async def _listed_ids(client: Client) -> set[str]:
    result = await client.call_tool("list_memory", {})
    assert not result.is_error, _text(result)
    assert result.structured_content is not None
    return {thought["thought_id"] for thought in result.structured_content["thoughts"]}


class TestSearchJudgesExpiryAtRecencyNow:
    """With ``recency_now`` search judges expiry at that instant; list_memory never does.

    This is the pairing with engrava 0.8's search: it holds against that engrava and
    not against the engrava the pairing replaced, which judged expiry on the host clock.
    """

    @pytest.fixture(params=["read-write", "read-only"])
    def mode(self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
        if request.param == "read-only":
            monkeypatch.setenv(READ_ONLY_ENV_VAR, "true")
        return str(request.param)

    async def test_the_instant_decides_what_expiry_hides(self, serving: Path, mode: str) -> None:
        await _seed(serving, _PAST, _FUTURE, _NEVER)
        async with connect_client(build_server()) as client:
            assert await _search_ids(client) == {"future", "never"}
            assert await _search_ids(client, recency_now=_BEFORE_PAST) == {
                "past",
                "future",
                "never",
            }
            assert await _search_ids(client, recency_now=_AFTER_FUTURE) == {"never"}
            assert await _listed_ids(client) == {"future", "never"}

        await _seed(serving, _ARCHIVED)
        async with connect_client(build_server()) as client:
            for arguments in (
                {},
                {"recency_now": _BEFORE_PAST},
                {"recency_now": _AFTER_FUTURE},
            ):
                assert "archived" not in await _search_ids(client, **arguments)
            assert "archived" in await _search_ids(
                client, include_archived=True, recency_now=_BEFORE_PAST
            )
            assert "archived" not in await _search_ids(
                client, include_archived=True, recency_now=_AFTER_FUTURE
            )
            assert await _listed_ids(client) == {"future", "never", "archived"}


class TestAStoreWithADefaultExpiry:
    """Omitting the argument, or sending null, gives the store's configured default."""

    DEFAULT = 600

    @staticmethod
    def _config(tmp_path: Path, default: int) -> Path:
        config_path = tmp_path / "engrava.yaml"
        config_path.write_text(
            f"database:\n  path: {tmp_path / 'ttl.db'}\nttl:\n  default_ttl_seconds: {default}\n",
            encoding="utf-8",
        )
        return config_path

    @pytest.fixture
    def with_default(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv(CONFIG_ENV_VAR, str(self._config(tmp_path, self.DEFAULT)))
        monkeypatch.delenv(DB_PATH_ENV_VAR, raising=False)
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)

    async def test_omitted_and_null_get_the_default_and_a_value_overrides_it(
        self, with_default: None
    ) -> None:
        async with connect_client(build_server()) as client:
            omitted = await _store(client, content="omitted")
            sent_null = await _store(client, content="null", expires_after_seconds=None)
            explicit = await _store(client, content="explicit", expires_after_seconds=60)
        for stored in (omitted, sent_null):
            assert self.DEFAULT - 10 < _seconds_from_now(stored["expires_at"]) <= self.DEFAULT
        assert 50 < _seconds_from_now(explicit["expires_at"]) <= 60

    async def test_a_hit_returns_the_existing_expiry_not_the_default(
        self, with_default: None
    ) -> None:
        async with connect_client(build_server()) as client:
            first = await _store(client, deduplicate=True, expires_after_seconds=60)
            second = await _store(client, deduplicate=True)
        assert second["thought_id"] == first["thought_id"]
        assert second["expires_at"] == first["expires_at"]

    async def test_the_wording_names_the_default(self, with_default: None) -> None:
        async with connect_client(build_server()) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "store_thought")
        argument = tool.input_schema["properties"]["expires_after_seconds"]["description"]
        assert (
            "to use the store's configured default expiry, or no expiry when the store has none"
            in argument
        )
        assert "no expiry" not in argument.replace("or no expiry when the store has none", "")
        assert "gets the store's configured default expiry, if it has one" in (
            tool.description or ""
        )
        readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
        assert (
            "gives the store's configured default expiry, or no expiry when the"
            in readme.replace("\n", " ").replace("  ", " ")
        )
