"""Cases for the README claims about what the server does once it is launched.

Each case launches the real console script through the documented variables and reads what the
server answers or leaves on disk. The names it needs (variables, tools, resources, prompts) come
from the README through the registry, so a change of the document changes what is launched.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Self

import pytest

from tests.docs.harness import (
    McpProcess,
    hermetic_env,
    resolve_in_environment,
    resolve_system_tool,
    run_to_exit,
)
from tests.docs.registry import example, repo_discoveries
from tests.docs.support import READ_TOOLS, WRITE_TOOLS, thought_count
from tests.test_when_to_use_the_memory import SEARCH_PART, STORE_PART

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.integration

#: The instructions of a server that does not ask, as release 0.8.1 sent them.
OFF_INSTRUCTIONS = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "served_texts"
    / "proactive_off"
    / "read_write"
    / "instructions.txt"
).read_text(encoding="utf-8")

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


def test_other_forms_of_a_word_are_not_matched_and_a_prefix_finds_them(
    tmp_path: Path,
) -> None:
    """Without a provider "deploy" misses "deploys" and "deployments"; ``deploy*`` finds both.

    A word of the same meaning finds nothing either: that needs an embedding provider, and none is
    configured here.
    """
    assert (
        'Other forms of a word are not matched: "deploy" does not find a note that says "deploys" '
        'or "deployments". The prefix `deploy*` does, and so can search by meaning, which needs an '
        "embedding provider."
    ) in example("I15a.db.file.cell").text
    prefix = example("I15a.db.prefix").text
    assert prefix == "deploy*"
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    with _server(tmp_path, "forms", variables) as process:
        process.initialize()
        verb = _store(process, "the team deploys on friday")
        noun = _store(process, "two deployments last week")
        for tool, key in (("search_memory", "query_text"), ("search_keywords", "query")):
            assert _found(process, tool, key, "deploy") == [], tool
            assert _found(process, tool, key, "deploys") == [verb], tool
            assert _found(process, tool, key, "deployments") == [noun], tool
            assert set(_found(process, tool, key, prefix)) == {verb, noun}, tool
            assert _found(process, tool, key, "release") == [], tool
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


# ----- what the assistant is asked to do on its own ----------------------------------------------


def _section_links(text: str) -> list[str]:
    """The sections of the README a text links to; each must be one of its headings."""
    headings = [item for item in repo_discoveries()["README.md"].items if "heading" in item.key]
    anchors = {re.sub(r"[^a-z0-9 -]", "", h.text.lower()).replace(" ", "-") for h in headings}
    links = re.findall(r"\]\(#([^)]+)\)", text)
    assert set(links) <= anchors
    return links


def _asks(instructions: str) -> bool:
    """Whether the instructions ask for the memory to be used; they are one text or the other."""
    if instructions.startswith(f"{SEARCH_PART} {STORE_PART} "):
        return True
    assert instructions == OFF_INSTRUCTIONS
    return False


def test_the_option_added_to_the_claude_code_command_stops_the_server_asking(
    tmp_path: Path,
) -> None:
    """The documented option, put before the ``--`` of the one-liner, reaches the server.

    The commands are not run, as that needs the Claude Code CLI.  The one that removes a server
    has the scope and the name of the one that adds it; the variables are read from the one that
    adds it, and the server is started with them, on a database of the case.
    """
    bullet = example("A1.off").text
    assert _section_links(bullet) == ["connect-your-client"]
    assert (
        " If Claude Code already has the server, first remove it, with the scope it was added with "
        "(`claude mcp remove --scope user engrava`), then add it again. "
    ) in bullet
    variable, value = example("A1.off.var").text, example("A1.off.value").text
    command = example("R10.c1").argv
    separator = command.index("--")
    added = example("A1.off.option").text.split()
    options = [*command[3:separator], *added]
    scope_and_name = options[:3]
    assert example("A1.off.remove").text.split() == ["claude", "mcp", "remove", *scope_and_name]
    given = [options[at + 1] for at, word in enumerate(options) if word == "-e"]
    variables = dict(assignment.split("=", 1) for assignment in given)
    assert variables == {
        example("I15a.db").text: example("R11.path").text,
        variable: value,
    }
    variables[example("I15a.db").text] = str(tmp_path / "memory.db")
    with _server(tmp_path, "off", variables) as process:
        assert not _asks(process.initialize()["instructions"])
        assert set(process.list_tool_names()) == READ_TOOLS | WRITE_TOOLS
        assert process.close() == 0


def test_with_the_setting_off_the_server_says_nothing_about_credentials(tmp_path: Path) -> None:
    """The bullet says what else is lost: the texts no longer forbid storing credentials."""
    assert (
        " The server then does not ask your assistant to use the memory by itself, and no longer "
        "tells it not to store credentials. "
    ) in example("A1.off").text
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    said = {}
    for name, extra in (
        ("on", {}),
        ("off", {example("A1.off.var").text: example("A1.off.value").text}),
    ):
        with _server(tmp_path, name, {**variables, **extra}) as process:
            instructions = process.initialize()["instructions"]
            tools = process.request("tools/list")["result"]["tools"]
            texts = " ".join([instructions, *(tool["description"] for tool in tools)])
            said[name] = "credentials" in texts
            assert process.close() == 0
    assert said == {"on": True, "off": False}


@pytest.mark.parametrize("ref", ["I15.pro.0", "I15.pro.false", "I15.pro.no"])
def test_each_documented_value_stops_the_server_asking(ref: str, tmp_path: Path) -> None:
    """Every value of the table's row does, and without the variable the server asks."""
    cell = example("I15.pro.0.cell").text
    assert ": the server does not ask your assistant to use the memory by itself. " in cell
    assert "On when not set; " in cell
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    chosen = {example("I15a.proactive").text: example(ref).text}
    for name, extra, asks in (("unset", {}, True), ("set", chosen, False)):
        with _server(tmp_path, name, {**variables, **extra}) as process:
            assert _asks(process.initialize()["instructions"]) is asks
            assert process.close() == 0


def test_a_value_the_server_does_not_know_stops_the_start(tmp_path: Path) -> None:
    """``off`` is not one of the values: status 1, the variable named and no database created."""
    assert example("I15.pro.0.cell").text.endswith(
        " a value the server does not know stops the start."
    )
    variable = example("I15a.proactive").text
    database = tmp_path / "memory.db"
    env = hermetic_env(tmp_path / "home", {example("I15a.db").text: str(database), variable: "off"})
    ended = run_to_exit([resolve_in_environment("engrava-mcp", env)], env, tmp_path / "cwd")
    assert not database.exists()
    assert ended.stderr.startswith(f"engrava-mcp: {variable} is set to a value it does not accept.")
    assert ended.returncode == 1


def test_the_server_asks_for_a_search_and_for_notes_and_to_be_preferred(tmp_path: Path) -> None:
    """The section says what a client receives when it connects, whole sentences compared.

    The paragraph for people who upgrade says the same and links to the section by its heading.
    """
    paragraph = example("A1.intro").text
    assert paragraph.startswith(
        "From 0.8.2 the server asks your assistant to search this memory before its first answer "
        "in a conversation, and to store the preferences and decisions you state, and facts worth "
        "keeping, without waiting to be asked. "
    )
    assert (
        " It is also asked to prefer this memory to your client's own memory files, such as Claude "
        "Code's, so new notes may go here instead. "
    ) in paragraph
    upgrade = example("A1.upgrade").text
    assert (
        "from 0.8.2 the server asks your assistant to search this memory and store in it without "
        "waiting to be asked"
    ) in upgrade
    assert " Set `ENGRAVA_MCP_PROACTIVE` to `false` if you do not want that " in upgrade
    assert _section_links(upgrade) == ["what-your-assistant-does-on-its-own"]
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    with _server(tmp_path, "asks", variables) as process:
        instructions = process.initialize()["instructions"]
        assert process.close() == 0
    assert instructions.startswith(f"{SEARCH_PART} {STORE_PART} ")


def test_a_changed_fact_is_a_new_note_and_the_old_one_stays_readable_and_searchable(
    tmp_path: Path,
) -> None:
    """The sequence the instructions ask for: store the new note, then close the old one."""
    assert (
        " When a fact changes, it is asked to store a new note and mark the old one as no longer "
        "valid; the old note stays readable and can still turn up in a search. "
    ) in example("A1.intro").text
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    with _server(tmp_path, "changed", variables) as process:
        assert (
            "When a fact changes, store a new thought that says what it replaces, then close the "
            "old one with invalidate_thought;"
        ) in process.initialize()["instructions"]
        old = _store(process, "deploys run on thursday")
        new = _store(process, "deploys run on friday, not on thursday")
        now = dt.datetime.now(dt.UTC).isoformat()
        closed = process.call_tool("invalidate_thought", {"thought_id": old, "valid_until": now})
        assert closed.get("isError") is not True, closed
        read = process.call_tool("get_thought", {"thought_id": old})["structuredContent"]["thought"]
        assert read["essence"] == "deploys run on thursday"
        assert read["valid_until"] is not None
        assert set(_found(process, "search_memory", "query_text", "thursday")) == {old, new}
        assert process.close() == 0


def test_a_password_is_stored_like_any_note_and_can_be_found_and_deleted(tmp_path: Path) -> None:
    """The instructions forbid credentials; the server takes one, finds it and deletes it."""
    bullet = example("A1.unwanted").text
    assert (
        " The instructions say never to store passwords, API keys or other credentials, but the "
        "server does not check. "
    ) in bullet
    assert ' about ...?", and ask it to delete what should go. ' in bullet
    variables = {example("I15a.db").text: str(tmp_path / "memory.db")}
    with _server(tmp_path, "password", variables) as process:
        instructions = process.initialize()["instructions"]
        assert "Never store passwords, API keys or other credentials." in instructions
        stored = _store(process, "the mail password is not-a-real-one")
        assert _found(process, "search_memory", "query_text", "password") == [stored]
        deleted = process.call_tool("delete_thought", {"thought_id": stored})
        assert deleted["structuredContent"] == {"deleted": True}
        assert _found(process, "search_memory", "query_text", "password") == []
        assert process.close() == 0


def test_the_text_of_a_deleted_note_can_stay_in_the_file(tmp_path: Path) -> None:
    """After a delete and a normal close, search finds nothing and the file still has the word.

    This is one case in which the text stays; it does not say that the text always stays.
    """
    assert (
        " Deleting takes a note out of search, but its text can stay in the file, so change a "
        "password that was stored."
    ) in example("A1.unwanted").text
    word = "kingfisher"
    database = tmp_path / "memory.db"
    variables = {example("I15a.db").text: str(database)}
    with _server(tmp_path, "stores", variables) as process:
        process.initialize()
        stored = _store(process, f"the mail password is {word}")
        assert process.close() == 0
    with _server(tmp_path, "deletes", variables) as process:
        process.initialize()
        assert _found(process, "search_memory", "query_text", word) == [stored]
        deleted = process.call_tool("delete_thought", {"thought_id": stored})
        assert deleted["structuredContent"] == {"deleted": True}
        assert _found(process, "search_memory", "query_text", word) == []
        assert process.close() == 0
    assert set(_beside(database)) == {""}
    assert thought_count(database) == 0
    assert word.encode() in database.read_bytes()


def test_read_only_mode_stops_storing_and_not_searching(tmp_path: Path) -> None:
    """Read-only, the server still asks for the search and answers it, and takes no new note."""
    assert example("A1.readonly").text.endswith(") stops storing, not searching.")
    database = tmp_path / "memory.db"
    variables = {example("I15a.db").text: str(database)}
    with _server(tmp_path, "writer", variables) as process:
        process.initialize()
        stored = _store(process, "I prefer concise answers")
        assert process.close() == 0
    read_only = {**variables, example("A1.readonly.var").text: "1"}
    with _server(tmp_path, "reader", read_only) as process:
        instructions = process.initialize()["instructions"]
        assert instructions.startswith(f"{SEARCH_PART} ")
        assert STORE_PART not in instructions
        assert "store_thought" not in instructions
        assert {"search_memory", "search_keywords"} <= set(process.list_tool_names())
        assert _found(process, "search_memory", "query_text", "concise") == [stored]
        refused = process.call_tool("store_thought", {"essence": "another", "content": "another"})
        assert refused["isError"] is True
        assert process.close() == 0
    assert thought_count(database) == 1


def test_search_memory_sends_its_text_to_the_provider_unless_vector_search_is_off(
    tmp_path: Path,
) -> None:
    """With a vector weight of 0 the words still find the note, and nothing is sent."""
    assert example("A1.provider").text.startswith(
        "**With a remote embedding provider,** `search_memory` sends its search text to that "
        "provider, unless vector search is switched off. "
    )
    tool = example("A1.provider.tool").text
    off = "search:\n  default_vector_weight: 0\n"
    for name, extra, sent in (("weighted", "", ["harbour"]), ("zero", off, [])):
        with _FakeEmbeddings() as fake:
            config = _embedding_config(tmp_path, name, fake.url, extra)
            with _server(tmp_path, name, {example("I15a.config").text: str(config)}) as process:
                process.initialize()
                stored = _store(process, "the harbour lights at night")
                assert _found(process, "search_keywords", "query", "harbour") == [stored]
                assert fake.texts == []
                assert _found(process, tool, "query_text", "harbour") == [stored]
                assert process.close() == 0
            assert fake.texts == sent


def test_each_stored_note_is_sent_to_the_provider_when_auto_embed_is_on(tmp_path: Path) -> None:
    """With the documented setting on, storing sends the note's text; without it, nothing."""
    assert example("A1.provider").text.endswith(
        " With `embeddings.auto_embed` on, each stored note is sent there too."
    )
    section, _, setting = example("A1.provider.auto").text.partition(".")
    assert section == "embeddings"
    notes = ["the harbour lights at night", "the ferry leaves at nine"]
    for name, extra, sent in (("off", "", []), ("on", f"  {setting}: true\n", notes)):
        with _FakeEmbeddings() as fake:
            config = _embedding_config(tmp_path, name, fake.url, extra)
            with _server(tmp_path, name, {example("I15a.config").text: str(config)}) as process:
                process.initialize()
                for note in notes:
                    _store(process, note)
                assert process.close() == 0
            assert fake.texts == sent


# ----- the memory file ---------------------------------------------------------------------------

NOTE = "I prefer concise answers"

#: The sentence of the README on when the main file alone is not enough.
NEWEST_NOTES = (
    " The newest notes can be in the `-wal` file alone: up to 0.8.1 after an ordinary session, "
    "from 0.8.2 still after a read-only session, a killed process or a crash."
)


def _beside(database: Path) -> dict[str, Path]:
    """The database and the files SQLite keeps beside it, by what follows the database's name."""
    return {
        suffix: path
        for suffix in ("", "-wal", "-shm", "-journal")
        if (path := database.with_name(database.name + suffix)).exists()
    }


def _back_up(configured: Path, folder: Path) -> Path:
    """Follow the backup advice of the README and return the copied database.

    The names come from the README: the database's own, which stands for the reader's, and those of
    the side files that may exist.
    """
    assert example("A2.backup").text.startswith(
        "**To back up,** close every session that uses the database. Copy `memory.db`, and any of "
        "`memory.db-wal`, `memory.db-shm` and `memory.db-journal` that exist, together into a new, "
        "empty folder. "
    )
    assert example("A2.file").text.endswith(
        " In both steps below, `memory.db` stands for the name of your own database file. If your "
        "configured path is a symbolic link, use the file it points to: the side files stand "
        "beside that one."
    )
    documented = [example(f"A2.copy.{part}").text for part in ("db", "wal", "shm", "journal")]
    database = configured.resolve()
    folder.mkdir()
    for name in documented:
        file = database.with_name(name.replace(documented[0], database.name))
        if file.exists():
            shutil.copy(file, folder)
    return folder / database.name


def _wildcard_copy(configured: Path, folder: Path) -> Path:
    """The control: copy what begins with the configured name into a folder that may be in use."""
    folder.mkdir(exist_ok=True)
    for file in configured.parent.glob(f"{configured.name}*"):
        shutil.copy(file, folder)
    return folder / configured.name


def _notes(database: Path) -> list[str]:
    """The notes in a copied database."""
    connection = sqlite3.connect(database)
    try:
        tables = connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'thought'").fetchall()
        rows = connection.execute("SELECT essence FROM thought").fetchall() if tables else []
    finally:
        connection.close()
    return [str(row[0]) for row in rows]


def _main_file_alone(database: Path, folder: Path) -> Path:
    """Copy the database file without its side files."""
    folder.mkdir()
    return Path(shutil.copy(database, folder))


def test_the_database_is_an_unencrypted_sqlite_file_with_two_files_beside_it(
    tmp_path: Path,
) -> None:
    """A new note is in the ``-wal`` file while a server runs, and then readable in the main one.

    The control turns the write-ahead log off, which is why the README names the default settings.
    """
    paragraph = example("A2.file").text
    assert paragraph.startswith(
        "The database is an ordinary SQLite file and is not encrypted. With the default settings, "
        "SQLite keeps recent changes beside it while a server runs, in side files with the same "
        "name plus `-wal` and `-shm`. "
    )
    suffixes = {example("A2.wal").text, example("A2.shm").text}
    database = tmp_path / "memory.db"
    with _server(tmp_path, "file", {example("I15a.db").text: str(database)}) as process:
        process.initialize()
        _store(process, NOTE)
        assert set(_beside(database)) == {"", *suffixes}
        assert NOTE.encode() in _beside(database)[example("A2.wal").text].read_bytes()
        assert NOTE.encode() not in database.read_bytes()
        assert process.close() == 0
    content = database.read_bytes()
    assert content.startswith(b"SQLite format 3\x00")
    assert NOTE.encode() in content
    other = tmp_path / "no-wal.db"
    config = tmp_path / "no-wal.yaml"
    config.write_text(f"database:\n  path: {other}\n  wal_mode: false\n", encoding="utf-8")
    with _server(tmp_path, "no-wal", {example("I15a.config").text: str(config)}) as process:
        process.initialize()
        _store(process, NOTE)
        assert set(_beside(other)) == {""}
        assert process.close() == 0


def test_a_backup_has_the_notes_after_a_normal_end_and_after_a_kill(tmp_path: Path) -> None:
    """The documented backup has the note both times; the main file alone only after SIGTERM."""
    assert example("A2.backup").text.endswith(NEWEST_NOTES)
    variable = example("I15a.db").text
    for signum, alone in ((signal.SIGTERM, [NOTE]), (signal.SIGKILL, [])):
        folder = tmp_path / signum.name
        folder.mkdir()
        database = folder / "memory.db"
        with _server(tmp_path, signum.name, {variable: str(database)}) as process:
            process.initialize()
            _store(process, NOTE)
            process.end_by_signal(signum)
        assert set(_beside(database)) == ({""} if alone else {"", "-wal", "-shm"})
        assert _notes(_main_file_alone(database, folder / "alone")) == alone
        assert _notes(_back_up(database, folder / "backup")) == [NOTE]


def test_a_backup_has_the_newest_note_when_a_read_only_session_ended_last(tmp_path: Path) -> None:
    """The last session to end is read-only: the main file alone does not have the note."""
    assert example("A2.backup").text.endswith(NEWEST_NOTES)
    database = tmp_path / "memory.db"
    variables = {example("I15a.db").text: str(database)}
    with _server(tmp_path, "first", variables) as process:
        process.initialize()
        assert process.close() == 0
    read_only = {**variables, example("I15a.readonly").text: "1"}
    with (
        _server(tmp_path, "writer", variables) as writer,
        _server(tmp_path, "reader", read_only) as reader,
    ):
        writer.initialize()
        reader.initialize()
        assert _found(reader, "search_memory", "query_text", "concise") == []
        _store(writer, NOTE)
        assert writer.close() == 0
        assert reader.close() == 0
    assert set(_beside(database)) == {"", "-wal", "-shm"}
    assert _notes(_main_file_alone(database, tmp_path / "alone")) == []
    assert _notes(_back_up(database, tmp_path / "backup")) == [NOTE]


def test_a_second_backup_in_a_new_folder_does_not_bring_back_a_deleted_note(
    tmp_path: Path,
) -> None:
    """The first backup holds side files, and the note in it is then deleted and replaced.

    The control copies into the folder of the first backup, as a restore over old files would:
    the side file left there brings the deleted note back and hides the new one.
    """
    assert (
        " Restore the same way, into a folder without old side files: one left from an older copy "
        "can bring back old data. "
    ) in example("A2.backup").text
    database = tmp_path / "memory.db"
    variables = {example("I15a.db").text: str(database)}
    with _server(tmp_path, "killed", variables) as process:
        process.initialize()
        old = _store(process, NOTE)
        process.end_by_signal(signal.SIGKILL)
    used = tmp_path / "used"
    _wildcard_copy(database, used)
    with _server(tmp_path, "replaces", variables) as process:
        process.initialize()
        process.call_tool("delete_thought", {"thought_id": old})
        _store(process, "I prefer long answers")
        assert process.close() == 0
    assert _notes(_back_up(database, tmp_path / "new")) == ["I prefer long answers"]
    assert _notes(_wildcard_copy(database, used)) == [NOTE]


def test_a_backup_through_a_symbolic_link_has_the_files_beside_the_real_one(
    tmp_path: Path,
) -> None:
    """The configured path is a link; the control copies what stands beside the link."""
    (tmp_path / "real").mkdir()
    database = tmp_path / "real" / "memory.db"
    link = tmp_path / "alias.db"
    link.symlink_to(database)
    with _server(tmp_path, "linked", {example("I15a.db").text: str(link)}) as process:
        process.initialize()
        _store(process, NOTE)
        process.end_by_signal(signal.SIGKILL)
    assert set(_beside(database)) == {"", "-wal", "-shm"}
    assert set(_beside(link)) == {""}
    assert _notes(_back_up(link, tmp_path / "backup")) == [NOTE]
    assert _notes(_wildcard_copy(link, tmp_path / "control")) == []


def test_a_backup_is_of_the_readers_own_database_and_not_of_a_file_named_as_in_the_text(
    tmp_path: Path,
) -> None:
    """The configured database is ``ideas.sqlite`` and an older ``memory.db`` stands beside it.

    The control copies the names as the README prints them and gets the older notes.
    """
    variable = example("I15a.db").text
    printed = tmp_path / example("A2.copy.db").text
    with _server(tmp_path, "older", {variable: str(printed)}) as process:
        process.initialize()
        _store(process, "an older note")
        assert process.close() == 0
    database = tmp_path / "ideas.sqlite"
    with _server(tmp_path, "own", {variable: str(database)}) as process:
        process.initialize()
        _store(process, NOTE)
        process.end_by_signal(signal.SIGKILL)
    assert _notes(_back_up(database, tmp_path / "backup")) == [NOTE]
    assert _notes(_back_up(printed, tmp_path / "control")) == ["an older note"]


def test_the_chmod_command_covers_the_file_and_the_ones_sqlite_creates_later(
    tmp_path: Path,
) -> None:
    """The documented command on the database and on the side files, then the next session's files.

    The side files are those a killed server leaves, which others may read before the command.
    """
    line = example("A2.chmod.line").text
    assert line.startswith("**On Linux and macOS,** with the sessions closed, `chmod 600 ")
    assert line.endswith(
        "` makes the file readable for your user only. Do the same for any side file that is "
        "there; SQLite gives the ones it creates later the same permissions."
    )
    program, *arguments = example("A2.chmod").argv
    assert arguments[-1] == example("R11.path").text
    folder = tmp_path / "store"
    folder.mkdir()
    database = folder / "memory.db"
    variables = {example("I15a.db").text: str(database)}

    def modes() -> dict[str, int]:
        return {name: stat.S_IMODE(file.stat().st_mode) for name, file in _beside(database).items()}

    with _server(tmp_path, "creates", variables) as process:
        process.initialize()
        assert process.close() == 0
    database.chmod(0o644)
    with _server(tmp_path, "killed", variables) as process:
        process.initialize()
        _store(process, NOTE)
        process.end_by_signal(signal.SIGKILL)
    assert modes() == {"": 0o644, "-wal": 0o644, "-shm": 0o644}
    for file in _beside(database).values():
        command = [resolve_system_tool(program), *arguments[:-1], str(file)]
        subprocess.run(command, check=True, timeout=30)  # noqa: S603
    assert modes() == {"": 0o600, "-wal": 0o600, "-shm": 0o600}
    with _server(tmp_path, "empties", variables) as process:
        process.initialize()
        assert process.close() == 0
    assert modes() == {"": 0o600}
    with _server(tmp_path, "after", variables) as process:
        process.initialize()
        _store(process, "another")
        assert modes() == {"": 0o600, "-wal": 0o600, "-shm": 0o600}
        assert process.close() == 0
