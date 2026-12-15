"""Cases for the README claims about what the server does once it is launched.

Each case launches the real console script through the documented variables and reads what the
server answers or leaves on disk. The names it needs (variables, tools, resources, prompts) come
from the README through the registry, so a change of the document changes what is launched.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Self

import pytest

from tests.docs.harness import McpProcess, hermetic_env, resolve_in_environment
from tests.docs.registry import example
from tests.docs.support import READ_TOOLS, WRITE_TOOLS, thought_count

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

pytestmark = pytest.mark.integration

ADVERTISED_RESOURCE_TEMPLATES = "resources/templates/list"


def _server(
    tmp_path: Path, name: str, variables: Mapping[str, str], cwd: Path | None = None
) -> McpProcess:
    """Launch the console script with the given variables over a hermetic home."""
    env = hermetic_env(tmp_path / f"home-{name}", variables)
    return McpProcess(
        [resolve_in_environment("engrava-mcp", env)], env, cwd or (tmp_path / f"cwd-{name}")
    )


def _store(process: McpProcess, essence: str, content: str | None = None) -> str:
    """Store one thought and return its id."""
    result = process.call_tool("store_thought", {"essence": essence, "content": content or essence})
    assert result.get("isError") is not True, result
    return str(result["structuredContent"]["thought"]["thought_id"])


def _found(process: McpProcess, tool: str, key: str, text: str) -> list[str]:
    """The ids a search tool returns for a text."""
    result = process.call_tool(tool, {key: text})
    assert result.get("isError") is not True, result
    return [str(row["thought_id"]) for row in result["structuredContent"]["results"]]


def test_a_stored_note_is_found_again_by_a_server_started_later_on_the_same_database(
    tmp_path: Path,
) -> None:
    """The introduction says the assistant stores what it learns and searches it in later sessions.

    The "Check it works" paragraph says the same of a note the assistant stores and then searches
    for: the documented note is stored by one server and found by the documented search phrase,
    the server is closed, and a new server on the same database finds it again.
    """
    intro = example("I28.persist").text
    assert "search it in later sessions" in intro
    check = example("I37.check").text
    assert "store a note that I prefer concise answers" in check
    assert "search your memory for 'concise answers'" in check
    note, phrase = "I prefer concise answers", "concise answers"
    database = tmp_path / "memory.db"
    variables = {example("I15a.db").text: str(database)}
    with _server(tmp_path, "first", variables) as process:
        process.initialize()
        thought_id = _store(process, note)
        assert _found(process, "search_keywords", "query", phrase) == [thought_id]
        assert process.close() == 0
    with _server(tmp_path, "second", variables) as process:
        process.initialize()
        assert _found(process, "search_keywords", "query", phrase) == [thought_id]
        assert process.close() == 0


def test_the_database_variable_alone_gives_text_search_the_graph_and_find_but_not_meaning(
    tmp_path: Path,
) -> None:
    """``ENGRAVA_DB_PATH`` alone: words match, edges read back, ``FIND`` runs, paraphrase misses."""
    cell = example("I15a.db.file.cell")
    assert "Full-text search, the graph and MindQL `FIND` queries work" in cell.text
    assert "search matches words, not meaning" in cell.text
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    with _server(tmp_path, "db", variables) as process:
        process.initialize()
        first = _store(process, "espresso preference", "likes strong espresso")
        second = _store(process, "coffee shop", "near the station")
        assert _found(process, "search_keywords", "query", "espresso") == [first]
        found = process.call_tool("query_memory", {"query": "FIND thoughts"})
        assert found.get("isError") is not True, found
        rows = found["structuredContent"]["rows"]
        assert {str(row["thought_id"]) for row in rows} == {first, second}
        assert len(rows) == 2
        link = process.call_tool(
            "link_thoughts",
            {"from_thought_id": first, "to_thought_id": second, "edge_type": "ASSOCIATED"},
        )
        assert link.get("isError") is not True, link
        linked_id = link["structuredContent"]["edge"]["edge_id"]
        assert linked_id
        edges = process.call_tool("get_edges", {"thought_id": first})["structuredContent"]
        assert edges["count"] == 1
        edge = edges["edges"][0]
        assert edge["edge_id"] == linked_id
        assert {key: edge[key] for key in ("from_thought_id", "to_thought_id", "edge_type")} == {
            "from_thought_id": first,
            "to_thought_id": second,
            "edge_type": "ASSOCIATED",
        }
        assert _found(process, "search_memory", "query_text", "espresso") == [first]
        assert _found(process, "search_memory", "query_text", "caffeinated beverage") == []
        assert process.close() == 0


def test_the_config_variable_takes_precedence_over_the_database_variable(tmp_path: Path) -> None:
    """With both set, the store is the configuration's and the other database is not created."""
    cell = example("I15a.config.file.cell")
    assert "Takes precedence over `ENGRAVA_DB_PATH`." in cell.text
    from_config = tmp_path / "from-config.db"
    from_variable = tmp_path / "from-variable.db"
    config = tmp_path / "engrava.yaml"
    config.write_text(f"database:\n  path: {from_config}\n", encoding="utf-8")
    variables = {
        example("I15a.config").text: str(config),
        example("I15b.new").text: str(from_variable),
    }
    with _server(tmp_path, "both", variables) as process:
        process.initialize()
        _store(process, "stored once")
        assert process.close() == 0
    assert thought_count(from_config) == 1
    assert not from_variable.exists()


def test_a_relative_database_path_resolves_against_the_working_directory(tmp_path: Path) -> None:
    """The ``yaml`` in one directory, the server started in another: the file appears there."""
    paragraph = example("I33.abspath").text
    assert "A relative path resolves against the server's working directory" in paragraph
    assert "not against the `yaml`'s folder" in paragraph
    yaml_folder = tmp_path / "yaml-folder"
    working = tmp_path / "working"
    yaml_folder.mkdir()
    working.mkdir()
    config = yaml_folder / "engrava.yaml"
    config.write_text("database:\n  path: relative.db\n", encoding="utf-8")
    with _server(tmp_path, "rel", {example("I15a.config").text: str(config)}, working) as process:
        process.initialize()
        _store(process, "relative")
        assert process.close() == 0
    assert (working / "relative.db").is_file()
    assert not (yaml_folder / "relative.db").exists()


# ----- the tools, resources and prompts ----------------------------------------------------------


def _names(text: str) -> list[str]:
    """The backticked names of a sentence, in order."""
    return re.findall(r"`([^`]+)`", text)


def _groups() -> dict[str, set[str]]:
    """The tools of each group, read from the six list items of the README."""
    found = {}
    for ref in ("I34.g1", "I34.g2", "I34.g3", "I34.g4", "I34.g5", "I34.g6"):
        found[ref] = set(_names(example(ref).text)) - {"FIND"}
    return found


#: The groups the README states, held here so a swapped name between two groups fails.
EXPECTED_GROUPS = {
    "I34.g1": {
        "search_memory",
        "search_keywords",
        "get_thought",
        "list_memory",
        "query_memory",
        "memory_stats",
    },
    "I34.g2": {"store_thought", "update_thought", "delete_thought"},
    "I34.g3": {"link_thoughts", "get_edges", "list_edges", "delete_edge"},
    "I34.g4": {"invalidate_thought", "invalidate_edge"},
    "I34.g5": {"store_action", "get_actions", "update_action"},
    "I34.g6": {"verify_journal"},
}

#: The tools read-only mode still offers beyond the first group.
READ_ONLY_EXTRAS = {"get_edges", "list_edges", "get_actions"}


def test_the_six_groups_are_exactly_the_tools_the_server_offers_and_read_only_withholds_ten(
    tmp_path: Path,
) -> None:
    """Each group equals its set, the union is the advertised list, and read-only drops ten."""
    assert example("I34.count").text.startswith("19 tools, by job:")
    groups = _groups()
    assert groups == EXPECTED_GROUPS
    union = set().union(*groups.values())
    assert sum(len(names) for names in groups.values()) == len(union) == 19
    database = tmp_path / "memory.db"
    variables = {example("I15a.db").text: str(database)}
    with _server(tmp_path, "full", variables) as process:
        process.initialize()
        advertised = process.list_tool_names()
        assert len(advertised) == 19, advertised
        full = set(advertised)
        refused = process.call_tool("query_memory", {"query": "DELETE thoughts"})
        assert refused["isError"] is True
        assert "accepts only FIND" in refused["content"][0]["text"]
        assert process.close() == 0
    assert full == union
    with _server(
        tmp_path, "ro", {**variables, example("I15a.readonly").text: example("I15.ro.1").text}
    ) as process:
        process.initialize()
        offered = set(process.list_tool_names())
        assert process.close() == 0
    withheld = union - offered
    assert offered == groups["I34.g1"] | READ_ONLY_EXTRAS
    assert withheld == groups["I34.g2"] | {"link_thoughts", "delete_edge"} | groups["I34.g4"] | {
        "store_action",
        "update_action",
        "verify_journal",
    }
    read_only_sentence = example("I31.surface").text
    assert (
        "Read-only mode leaves out the nine write tools and `verify_journal`" in read_only_sentence
    )
    assert len(withheld - {"verify_journal"}) == 9
    assert offered == READ_TOOLS
    assert withheld == WRITE_TOOLS | {"verify_journal"}


def test_the_resources_and_prompts_are_the_ones_the_server_advertises(tmp_path: Path) -> None:
    """4 resources (static and templates) and 3 prompts, each set equal to the advertised one."""
    sentence = example("I31.surface").text
    resources = {name for name in _names(sentence) if name.startswith("engrava://")}
    prompts = set(_names(sentence.split("3 prompts", 1)[1]))
    assert "4 resources" in sentence
    assert len(resources) == 4
    assert len(prompts) == 3
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    with _server(tmp_path, "surface", variables) as process:
        process.initialize()
        static = process.request("resources/list")["result"]["resources"]
        templates = process.request(ADVERTISED_RESOURCE_TEMPLATES)["result"]["resourceTemplates"]
        offered_prompts = process.request("prompts/list")["result"]["prompts"]
        assert process.close() == 0
    advertised = {str(item["uri"]) for item in static} | {
        str(item["uriTemplate"]) for item in templates
    }
    assert advertised == resources
    assert len(static) + len(templates) == 4
    assert {item["name"] for item in offered_prompts} == prompts
    assert len(offered_prompts) == 3


# ----- the embedding default ---------------------------------------------------------------------


class _FakeEmbeddings:
    """An embeddings endpoint that records the texts it is asked for and answers one vector."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                raw = body.get("input")
                outer.texts.extend([raw] if isinstance(raw, str) else list(raw or []))
                count = 1 if isinstance(raw, str) else len(raw or [])
                data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(count)]
                payload = json.dumps({"data": data}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._server.shutdown()
        self._server.server_close()


def _embedding_config(tmp_path: Path, name: str, url: str, extra: str) -> Path:
    config = tmp_path / f"{name}.yaml"
    config.write_text(
        f"database:\n  path: {tmp_path / (name + '.db')}\n"
        "embeddings:\n  provider: openai-compatible\n  model: stand-in\n"
        f"  base_url: {url}\n  api_key: not-a-key\n{extra}",
        encoding="utf-8",
    )
    return config


def _auto_embed_run(tmp_path: Path, name: str, extra: str) -> tuple[list[str], list[str], str]:
    """Store one thought, search it by a word and by a query sharing none; return what happened."""
    with _FakeEmbeddings() as fake:
        config = _embedding_config(tmp_path, name, fake.url, extra)
        with _server(tmp_path, name, {example("I15a.config").text: str(config)}) as process:
            process.initialize()
            stored = _store(process, "harbour lights", "the harbour lights at night")
            after_store = list(fake.texts)
            keyword = _found(process, "search_keywords", "query", "harbour")
            assert keyword == [stored]
            meaning = _found(process, "search_memory", "query_text", "something unrelated")
            assert process.close() == 0
        return after_store, [*fake.texts], ",".join(meaning) + "|" + stored


def test_auto_embed_is_off_by_default_so_search_by_meaning_cannot_find_a_stored_thought(
    tmp_path: Path,
) -> None:
    """With a provider and ``auto_embed`` unset: no embedding on store, keyword finds, meaning not.

    The control sets ``auto_embed: true`` with the same provider: the store sends the text to the
    provider and the same query returns the thought.
    """
    paragraph = example("I32.auto").text
    assert "`embeddings.auto_embed` is off by default." in paragraph
    assert "gets no embedding, so search by meaning cannot find it" in paragraph
    assert "keyword search still can" in paragraph
    stored_default, all_default, outcome = _auto_embed_run(tmp_path, "default", "")
    meaning, _, thought_id = outcome.partition("|")
    assert stored_default == []
    assert "something unrelated" in all_default
    assert thought_id not in meaning.split(",")
    assert not any("harbour" in text for text in all_default), all_default
    stored_on, _, outcome_on = _auto_embed_run(tmp_path, "on", "  auto_embed: true\n")
    meaning_on, _, thought_on = outcome_on.partition("|")
    assert "the harbour lights at night" in " ".join(stored_on), stored_on
    assert thought_on in meaning_on.split(",")
