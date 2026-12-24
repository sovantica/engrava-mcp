"""Tests that the server's self-description matches its actual behaviour.

None of the source under test here changes behaviour: these tests pin what
the server, the README, ``server.json``, and the runtime warning *say* about
that unchanged behaviour, so a future edit cannot reintroduce a claim the
code does not back up.

Four classes of false self-description are covered:

* The README's ``ENGRAVA_DB_PATH`` row says that route builds no journal;
  neither configuration row nor the no-provider startup warning's text
  calls anything an audit trail.
* ``server.json``'s registry description is pinned exactly: it promises
  storing, searching, and querying memory, each backed by a registered tool,
  and it does not claim audit verification or Action Records.
* ``list_memory`` describes its order honestly: highest cognitive cycle
  first, then descending ``thought_id``, and since every MCP-created thought
  ties at cycle 0, that identifier order says nothing about when a thought
  was written (so no "newest", no "latest", no write-order claim).
  ``engrava://recent`` and ``summarize_recent_memory`` are different: they
  list by the stored ``updated_at`` and say so, truthfully, in one shared
  clause.
* ``delete_thought`` states its cascade, and ``update_thought`` is not
  annotated idempotent.

**A note on what this sweep cannot do.** ``_FORBIDDEN_RECENCY_PATTERNS`` is a
phrase list, and a phrase list finds copies, not paraphrases. It covers
``list_memory``'s description and the README, the two surfaces that must not
claim recency for the cycle order; it does not certify that no rewording of
that claim is possible. What bounds the risk is that the honest wording is
centralised in :data:`~engrava_mcp.server._CYCLE_ORDERING_NOTE` (for
``list_memory``) and :data:`~engrava_mcp.server._RECENT_ORDERING_NOTE` (for the
resource and the prompt) and consumed by reference
(:class:`TestOrderingDescriptionsAgree` pins that the wire descriptions still
contain them verbatim). Reviewing new ordering prose by reading it, not just by
running this file, is still necessary.
"""

from __future__ import annotations

import inspect
import json
import re
import tomllib
from pathlib import Path

import pytest

from engrava_mcp import build_server
from engrava_mcp.config import _NO_PROVIDER_WARNING, CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.server import PROACTIVE_ENV_VAR, READ_ONLY_ENV_VAR
from tests.inprocess_client import connect_client

#: Repository root, located from this test file's path (never hardcoded).
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Phrases that claim wall-clock recency for ``list_memory``'s order, which the
#: server cannot deliver: every MCP-created thought stamps ``created_cycle =
#: updated_cycle = 0``, so ``list_memory`` is ordered by descending
#: ``thought_id`` and nothing about it is "newest" or "most recently updated".
#: Applied to ``list_memory``'s description and to the README text, and not to
#: ``engrava://recent`` and ``summarize_recent_memory``, whose order is the stored
#: ``updated_at`` and which claim recency truthfully. ``latest`` is listed
#: because "stays focused on the latest activity" makes the same claim in words the
#: narrower patterns miss. See the module docstring for why this list can
#: never be complete.
_FORBIDDEN_RECENCY_PATTERNS = (
    re.compile(r"newest[- ]first", re.IGNORECASE),
    re.compile(r"most[- ]recently[- ]updated", re.IGNORECASE),
    re.compile(r"most recently stored", re.IGNORECASE),
    re.compile(r"most recent thought", re.IGNORECASE),
    re.compile(r"\blatest\b", re.IGNORECASE),
)

#: Phrase claiming the MindQL grammar itself lacks ``OFFSET``. It does not.
_FALSE_GRAMMAR_OFFSET_CLAIM = re.compile(r"grammar has no ``?OFFSET``?", re.IGNORECASE)

#: The sentence that said ``query_memory`` takes no ``offset`` argument. It does.
_NO_OFFSET_ARGUMENT_CLAIM = re.compile(r"exposes no separate\s+``?offset``?", re.IGNORECASE)

#: What the resource and the prompt used to be called: the cycle order they no longer
#: have.  Swept over the two modules that define them (``list_memory`` legitimately
#: keeps the phrase, so a package-wide sweep would be wrong).
_STALE_RECENT_ORDER_CLAIM = re.compile(r"cognitive[- ]cycle", re.IGNORECASE)


def _server_source() -> str:
    """Read every module under ``src/engrava_mcp/`` as one concatenated text.

    ``server.py`` used to hold the whole surface this sweeps; the module is
    now split across ``constants.py``, ``errors.py``, ``provider.py``,
    ``tools/``, ``registration.py``, ``resources.py``, ``prompts.py`` and
    ``server.py`` itself, so a sweep reading only ``server.py`` would miss
    whatever moved. Concatenating every ``.py`` file, in sorted path order,
    keeps the forbidden- and required-phrase sweeps below covering the whole
    package regardless of which module a phrase now lives in.

    Returns:
        The concatenated source of every ``.py`` file under
        ``src/engrava_mcp/``, in sorted path order.

    """
    package_dir = REPO_ROOT / "src" / "engrava_mcp"
    paths = sorted(package_dir.rglob("*.py"))
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)


def _readme_text() -> str:
    """Read ``README.md`` as text.

    Returns:
        The full contents of the repository README.

    """
    return (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def _list_memory_source_surface(surface: str) -> str:
    """Return the text of one of ``list_memory``'s source surfaces.

    Args:
        surface: ``impl-docstring`` (``list_memory_impl``'s docstring),
            ``module-docstring`` (the ``list_memory`` entry of ``server.py``'s module
            docstring) or ``note-constant`` (``_CYCLE_ORDERING_NOTE`` with its
            comment block).

    Returns:
        The surface's text.

    """
    if surface == "impl-docstring":
        from engrava_mcp.tools.thoughts import list_memory_impl

        return inspect.getdoc(list_memory_impl) or pytest.fail("list_memory_impl has no docstring")
    if surface == "module-docstring":
        from engrava_mcp import server

        doc = server.__doc__ or ""
        start = doc.index("``list_memory``")
        return doc[start : doc.index("``query_memory``", start)]
    source = (REPO_ROOT / "src" / "engrava_mcp" / "constants.py").read_text(encoding="utf-8")
    end = source.index("_CYCLE_ORDERING_NOTE = (")
    start = source.rindex("\n\n\n", 0, end)
    return source[start : source.index("\n)\n", end)]


async def _wire_descriptions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, str]:
    """Return the descriptions the wire carries, keyed by surface name.

    Args:
        monkeypatch: Used to point the server at a fresh database.
        tmp_path: Where that database lives.

    Returns:
        ``list_memory``, ``query_memory``, ``engrava://recent``, ``summarize_recent_memory``
        and ``instructions`` mapped to their text.

    """
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "ordering.db"))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    monkeypatch.delenv(PROACTIVE_ENV_VAR, raising=False)

    server = build_server()
    async with connect_client(server) as client:
        tools = await client.list_tools()
        resources = await client.list_resources()
        prompts = await client.list_prompts()

    descriptions = {tool.name: tool.description or "" for tool in tools.tools}
    descriptions["engrava://recent"] = next(
        resource.description or ""
        for resource in resources.resources
        if str(resource.uri) == "engrava://recent"
    )
    descriptions["summarize_recent_memory"] = next(
        prompt.description or ""
        for prompt in prompts.prompts
        if prompt.name == "summarize_recent_memory"
    )
    descriptions["instructions"] = server.instructions or ""
    return descriptions


class TestNoRemainingRecencyClaims:
    """Grep-checked (not eyeballed) sweep for stale ordering claims."""

    async def test_list_memory_description_has_no_forbidden_recency_phrase(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Covers list_memory's description only: the recent resource and prompt
        # claim recency truthfully (their order is the stored updated_at).
        description = (await _wire_descriptions(monkeypatch, tmp_path))["list_memory"]
        offenders = [
            pattern.pattern
            for pattern in _FORBIDDEN_RECENCY_PATTERNS
            if pattern.search(description)
        ]
        assert not offenders, f"stale recency claim(s) in list_memory's description: {offenders}"

    @pytest.mark.parametrize("surface", ["impl-docstring", "module-docstring", "note-constant"])
    def test_list_memory_source_surfaces_have_no_forbidden_recency_phrase(
        self, surface: str
    ) -> None:
        # list_memory's other surfaces: its implementation docstring, its entry in
        # server.py's module docstring, and the ordering-note constant with its
        # comment block.
        text = _list_memory_source_surface(surface)
        assert "list_memory" in text or surface in {"impl-docstring", "note-constant"}
        offenders = [
            pattern.pattern for pattern in _FORBIDDEN_RECENCY_PATTERNS if pattern.search(text)
        ]
        assert not offenders, f"stale recency claim(s) in {surface}: {offenders}"

    def test_readme_has_no_forbidden_recency_phrase(self) -> None:
        text = _readme_text()
        offenders = [
            pattern.pattern for pattern in _FORBIDDEN_RECENCY_PATTERNS if pattern.search(text)
        ]
        assert not offenders, f"stale recency claim(s) still present in README: {offenders}"

    def test_server_source_does_not_claim_grammar_lacks_offset(self) -> None:
        source = _server_source()
        assert not _FALSE_GRAMMAR_OFFSET_CLAIM.search(source)
        assert not _NO_OFFSET_ARGUMENT_CLAIM.search(source)
        assert not _NO_OFFSET_ARGUMENT_CLAIM.search(_readme_text())

    @pytest.mark.parametrize("surface", ["source", "readme"])
    def test_no_unspecified_tie_order_remains(self, surface: str) -> None:
        text = _server_source() if surface == "source" else _readme_text()
        assert "unspecified" not in text.lower()

    @pytest.mark.parametrize("module", ["resources.py", "prompts.py"])
    def test_the_cycle_order_is_no_longer_claimed_for_the_recent_surfaces(
        self, module: str
    ) -> None:
        # The resource and the prompt are ordered by updated_at; neither module
        # may still describe them by cognitive cycle.
        source = (REPO_ROOT / "src" / "engrava_mcp" / module).read_text(encoding="utf-8")
        assert not _STALE_RECENT_ORDER_CLAIM.search(source)


class TestListMemoryStatesItsOrder:
    """``list_memory`` names the tiebreak, what it says about time, and the paging caveat."""

    async def test_the_description_states_the_order_the_caveat_and_no_recency(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        description = (await _wire_descriptions(monkeypatch, tmp_path))["list_memory"]
        assert "descending thought_id" in description
        assert "says nothing about when they were written" in description
        assert "expires between two pages shifts the later ones" in description
        assert "include_expired=true" in description
        assert "unspecified" not in description.lower()


class TestOrderingDescriptionsAgree:
    """Each pair of surfaces that describe one order carries one constant."""

    async def test_list_memory_carries_the_cycle_note(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from engrava_mcp.server import _CYCLE_ORDERING_NOTE

        descriptions = await _wire_descriptions(monkeypatch, tmp_path)
        assert _CYCLE_ORDERING_NOTE in descriptions["list_memory"]
        # And only list_memory: the recent surfaces are not cycle-ordered.
        assert _CYCLE_ORDERING_NOTE not in descriptions["engrava://recent"]
        assert _CYCLE_ORDERING_NOTE not in descriptions["summarize_recent_memory"]

    async def test_the_resource_the_prompt_and_the_instructions_carry_the_recent_note(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from engrava_mcp.server import _RECENT_ORDERING_NOTE

        descriptions = await _wire_descriptions(monkeypatch, tmp_path)
        # The resource and the prompt carry the exact same clause, sourced from the
        # same constant, so they cannot drift apart.
        assert _RECENT_ORDERING_NOTE in descriptions["engrava://recent"]
        assert _RECENT_ORDERING_NOTE in descriptions["summarize_recent_memory"]
        # The instructions every client receives describe engrava://recent by the
        # same order, in shorter words, and claim no cycle order for it.
        instructions = " ".join(descriptions["instructions"].split())
        assert "the most recently written or changed thoughts (engrava://recent)" in instructions
        assert "cognitive" not in instructions


class TestQueryMemoryDescribesItsOffset:
    """``query_memory`` names the argument, its precedence, the echo and the paging sentence."""

    async def test_the_description(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        description = (await _wire_descriptions(monkeypatch, tmp_path))["query_memory"]
        assert "offset argument" in description
        assert "always replaces any OFFSET already in the query text" in description
        assert "neither is ever combined" in description
        assert "limit and offset actually executed" in description
        assert "Every FIND has a total order" in description
        assert "fixed valid_at" in description


class TestDeleteThoughtNamesTheCascade:
    """``delete_thought``'s description states what it takes with it."""

    async def test_delete_thought_description_names_the_cascade(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "cascade.db"))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)

        server = build_server()
        async with connect_client(server) as client:
            tools = await client.list_tools()

        delete_thought = next(tool for tool in tools.tools if tool.name == "delete_thought")
        assert delete_thought.description is not None
        for term in ("edges", "embeddings", "action records"):
            assert term in delete_thought.description

    async def test_update_thought_is_not_annotated_idempotent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "not_idempotent.db"))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)

        server = build_server()
        async with connect_client(server) as client:
            tools = await client.list_tools()

        update_thought = next(tool for tool in tools.tools if tool.name == "update_thought")
        assert update_thought.annotations is not None
        assert update_thought.annotations.idempotent_hint is False


class TestReadmeBareRouteCapabilities:
    """The ``ENGRAVA_DB_PATH`` row lists only capabilities that route has."""

    def _db_path_row(self) -> str:
        for line in _readme_text().splitlines():
            if line.startswith("| `ENGRAVA_DB_PATH`"):
                return line
        pytest.fail("README is missing the ENGRAVA_DB_PATH configuration row")

    def test_bare_route_row_does_not_mention_an_audit_trail(self) -> None:
        assert "audit trail" not in self._db_path_row().lower()

    def test_bare_route_row_still_lists_its_real_capabilities(self) -> None:
        row = self._db_path_row()
        assert "full-text search" in row.lower()
        assert "the graph" in row
        assert "MindQL" in row

    def test_config_route_row_names_the_journal(self) -> None:
        for line in _readme_text().splitlines():
            if line.startswith("| `ENGRAVA_MCP_CONFIG`"):
                assert "journal" in line.lower()
                assert "audit trail" not in line.lower()
                return
        pytest.fail("README is missing the ENGRAVA_MCP_CONFIG configuration row")


class TestStartupWarningDoesNotClaimTheAuditTrail:
    """The no-provider startup warning does not mention an audit trail."""

    def test_warning_does_not_mention_the_audit_trail(self) -> None:
        assert "audit trail" not in _NO_PROVIDER_WARNING.lower()

    def test_warning_still_names_what_is_actually_unaffected(self) -> None:
        assert "full-text search" in _NO_PROVIDER_WARNING.lower()
        assert "graph" in _NO_PROVIDER_WARNING.lower()
        assert "mindql" in _NO_PROVIDER_WARNING.lower()


#: The registry rejects a ``server.json`` description longer than this many characters.
_REGISTRY_DESCRIPTION_LIMIT = 100

#: The approved registry description, pinned verbatim. Changing the text of ``server.json``
#: takes a deliberate edit of this constant, so no promise is added to it unnoticed.
_APPROVED_REGISTRY_DESCRIPTION = (
    "The memory database for AI agents. Store, search, and query across sessions."
)

#: The operations that pinned text promises. Each must be a whole word of the description
#: and must remain the leading word of at least one registered tool name (today
#: ``store_thought`` and ``store_action``, ``search_memory`` and ``search_keywords``,
#: ``query_memory``). The check fails only when the last tool with that leading word is
#: renamed or removed; it does not pin any single tool.
_REGISTRY_DESCRIPTION_OPERATIONS = ("store", "search", "query")


class TestServerJsonDescribesTheMcpSurfaceOnly:
    """``server.json``'s registry description matches the MCP surface, not the library."""

    def _server_json(self) -> dict[str, object]:
        return json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))

    def test_description_does_not_claim_audit_or_action_records(self) -> None:
        description = self._server_json()["description"]
        assert isinstance(description, str)
        lowered = description.lower()
        assert "audit" not in lowered
        assert "action record" not in lowered
        assert "tamper-evident" not in lowered

    def test_description_is_the_approved_text(self) -> None:
        assert self._server_json()["description"] == _APPROVED_REGISTRY_DESCRIPTION

    def test_description_is_one_ascii_line_within_the_registry_limit(self) -> None:
        description = self._server_json()["description"]
        assert isinstance(description, str)
        assert description == description.strip()
        assert description.isascii()
        assert description.isprintable()
        assert "\n" not in description
        assert 0 < len(description) <= _REGISTRY_DESCRIPTION_LIMIT

    async def test_description_operations_are_ones_the_registered_tools_perform(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "registry_description.db"))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)

        server = build_server()
        async with connect_client(server) as client:
            tools = await client.list_tools()

        description = self._server_json()["description"]
        assert isinstance(description, str)
        words = set(re.findall(r"\w+", description.lower()))
        tool_verbs = {tool.name.split("_", 1)[0] for tool in tools.tools}
        for operation in _REGISTRY_DESCRIPTION_OPERATIONS:
            assert operation in words, f"the description does not name {operation!r}"
            assert operation in tool_verbs, f"no registered tool performs {operation!r}"

    def test_version_fields_are_untouched_by_the_description_change(self) -> None:
        # The guard job (release.yml) compares the tag against these two
        # version fields; editing the description must never touch them.
        manifest = self._server_json()
        with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
            pyproject = tomllib.load(handle)
        project = pyproject["project"]
        assert isinstance(project, dict)
        assert manifest["version"] == project["version"]
        packages = manifest["packages"]
        assert isinstance(packages, list)
        assert packages[0]["version"] == project["version"]

    def test_description_does_not_label_the_memory_embedded(self) -> None:
        description = self._server_json()["description"]
        assert isinstance(description, str)
        assert "embedded" not in description.lower()

    def test_no_environment_variable_calls_the_journal_an_audit(self) -> None:
        packages = self._server_json()["packages"]
        assert isinstance(packages, list)
        for package in packages:
            assert isinstance(package, dict)
            variables = package["environmentVariables"]
            assert isinstance(variables, list)
            for variable in variables:
                assert isinstance(variable, dict)
                description = variable["description"]
                assert isinstance(description, str)
                assert "audit" not in description.lower()


class TestGetEdgesLimitDescribedHonestly:
    """The ``get_edges`` tool description states ``limit``'s two halves."""

    async def test_tool_description_states_both_halves(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "get_edges_limit.db"))
        monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)

        server = build_server()
        async with connect_client(server) as client:
            tools = await client.list_tools()

        get_edges = next(tool for tool in tools.tools if tool.name == "get_edges")
        assert get_edges.description is not None
        # The exact, condition-linked sentence: a reversed with/without pairing,
        # or a rephrase dropping "at most" or "highest-weight", both fail this —
        # unlike disconnected fragment checks, which either would pass.
        assert (
            "With limit, it returns at most that many edges, the highest-weight "
            "ones first; without it, it returns every edge."
        ) in get_edges.description
