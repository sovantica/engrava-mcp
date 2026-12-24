"""Surface-parity guard for the engrava-mcp server.

This server consumes engrava's *public* API; it must not reach into engrava's
internal modules.  These tests pin the externally observable surface so the
package keeps exposing exactly what an MCP client (and the registry listing)
expects:

* the full **19 tools / 4 resources / 3 prompts** in the default deployment;
* write-gating via ``ENGRAVA_MCP_READ_ONLY`` (the nine write tools and the journal check disappear
  while the nine read tools, resources, and prompts remain);
* runnable entry points for both the console script and ``python -m`` running;
* **no import of an engrava private module** — only the documented public API.
"""

from __future__ import annotations

import ast
import importlib.metadata as importlib_metadata
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from engrava import open_store

import engrava_mcp.server as server_module
from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.server import READ_ONLY_ENV_VAR, main
from tests.inprocess_client import connect_client

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

#: Every name ``engrava_mcp.server`` re-exports, now that its implementation is
#: split across ``constants.py``, ``errors.py``, ``provider.py``, ``tools/``,
#: ``registration.py``, ``resources.py`` and ``prompts.py``. Pinned as a literal
#: rather than derived from the split modules themselves: the split modules are
#: exactly what this list exists to hide the location of, so deriving the
#: expectation from them would make the test agree with whatever the source
#: already does instead of catching a name silently dropped or renamed.
EXPECTED_SERVER_ALL = frozenset(
    {
        "CycleFilterBound",
        "DEBUG_ENV_VAR",
        "DEFAULT_EDGE_LIST_LIMIT",
        "DEFAULT_EDGE_WEIGHT",
        "DEFAULT_LIST_LIMIT",
        "DEFAULT_RECENT_LIMIT",
        "DEFAULT_SUMMARY_LIMIT",
        "DEFAULT_TOP_K",
        "DUPLICATE_EDGE_MESSAGE",
        "EDGE_ID_COLLISION_MESSAGE",
        "EdgeDirection",
        "EmbeddingQueryNotSupportedError",
        "FIND_QUERY_EXAMPLE",
        "INITIAL_CYCLE",
        "JsonScalar",
        "MAX_PAGE_LIMIT",
        "MAX_TOP_K",
        "METADATA_FIELD_NAME_PATTERN",
        "MalformedFindError",
        "OutOfRangeBoundError",
        "PageLimit",
        "PageOffset",
        "PROACTIVE_ENV_VAR",
        "READ_ONLY_ENV_VAR",
        "READ_ONLY_TRUTHY_VALUES",
        "RESOURCE_MIME_TYPE",
        "SERVER_NAME",
        "SQLITE_MAX_BOUND_INT",
        "SQLITE_MIN_BOUND_INT",
        "StoreNotReadyError",
        "StoreProvider",
        "TopK",
        "UnexecutableQueryError",
        "UnsupportedQueryError",
        "_BUSY_ERRORCODES",
        "_CYCLE_ORDERING_NOTE",
        "_DELETE_BUSY_MESSAGE",
        "_DISTRIBUTION_NAME",
        "_EXPLAIN_PREFIX_RE",
        "_FORCED_EXIT_CODE",
        "_FORCED_EXIT_WARNING",
        "_HTTP_CLIENT_LOGGER_NAMES",
        "_LINK_THOUGHTS_BUSY_MESSAGE",
        "_METADATA_SIZE_PATTERN",
        "_PromptBoundError",
        "_READ_ONLY",
        "_RECENT_ORDERING_NOTE",
        "_ResidualWriteError",
        "_SIGNAL_CLOSE_FAILED_WARNING",
        "_SIGNAL_DEADLINE_SECONDS",
        "_SIGNAL_EXIT_BASE",
        "_SignalState",
        "_SQLITE_CONSTRAINT_PRIMARYKEY",
        "_UNKNOWN_VERSION",
        "_WRITE",
        "_WRITE_DESTRUCTIVE",
        "_WRITE_DESTRUCTIVE_REPEATED",
        "_WRITE_IDEMPOTENT",
        "_busy_guard",
        "_check_bound",
        "_check_prompt_bound",
        "_debug_enabled",
        "_enforce_deadline",
        "_filter_criteria",
        "_find_related_prompt",
        "_forced_exit_is_warranted",
        "_is_busy_error",
        "_metadata_filter",
        "_metadata_path",
        "_proactive_enabled",
        "_query_declares_find",
        "_quiet_http_client_logging",
        "_read_only_enabled",
        "_reflect_on_topic_prompt",
        "_residual_write_guard",
        "_on_signal",
        "_server_version",
        "_shutdown_on_signal",
        "_signal_state",
        "_store_thought_busy_message",
        "_summarize_recent_prompt",
        "_tool_errors",
        "_with_limit",
        "build_server",
        "delete_edge_impl",
        "delete_thought_impl",
        "get_actions_impl",
        "get_edges_impl",
        "get_thought_impl",
        "invalidate_edge_impl",
        "invalidate_thought_impl",
        "link_thoughts_impl",
        "list_edges_impl",
        "list_memory_impl",
        "logger",
        "main",
        "memory_stats_impl",
        "query_memory_impl",
        "recent_thoughts_impl",
        "register_prompts",
        "register_resources",
        "register_tools",
        "search_keywords_impl",
        "search_memory_impl",
        "store_action_impl",
        "store_thought_impl",
        "update_action_impl",
        "update_thought_impl",
        "verify_journal_impl",
    }
)

#: Every tool the default deployment must advertise (9 read + 9 write + the journal
#: check = 19).
EXPECTED_READ_TOOLS = frozenset(
    {
        "get_thought",
        "search_memory",
        "search_keywords",
        "list_memory",
        "query_memory",
        "memory_stats",
        "get_edges",
        "list_edges",
        "get_actions",
    }
)
EXPECTED_WRITE_TOOLS = frozenset(
    {
        "store_thought",
        "update_thought",
        "link_thoughts",
        "delete_thought",
        "delete_edge",
        "invalidate_thought",
        "invalidate_edge",
        "store_action",
        "update_action",
    }
)
EXPECTED_JOURNAL_TOOLS = frozenset({"verify_journal"})
EXPECTED_TOOLS = EXPECTED_READ_TOOLS | EXPECTED_WRITE_TOOLS | EXPECTED_JOURNAL_TOOLS

#: Every resource URI the server must advertise (4).
EXPECTED_RESOURCE_URIS = frozenset(
    {"engrava://stats", "engrava://recent"}
)  # plus the templated URIs, asserted separately
EXPECTED_RESOURCE_TEMPLATE_URIS = frozenset(
    {"engrava://thought/{thought_id}", "engrava://recent/{+scopes}"}
)

#: Every prompt the server must advertise (3).
EXPECTED_PROMPTS = frozenset({"summarize_recent_memory", "find_related", "reflect_on_topic"})

#: Engrava import roots this server may use: the top-level ``engrava`` package,
#: which is engrava's public API, and the deep-import roots listed below.  Any
#: ``engrava.<...>`` import that does not start with one of the prefixes below
#: (e.g. ``engrava.infrastructure``) is treated as a private module.
_PUBLIC_ENGRAVA_PREFIXES = (
    "engrava.domain.enums",
    "engrava.domain.models",
    "engrava.domain.scope",
    "engrava.mindql",
)


@pytest.fixture(autouse=True)
def _bare_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the server at a throwaway database and clear config overrides."""
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(tmp_path / "parity.db"))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)


async def test_default_surface_is_nineteen_tools_four_resources_three_prompts() -> None:
    """The default deployment exposes exactly 19 tools, 4 resources, 3 prompts."""
    server = build_server()
    async with connect_client(server) as client:
        tools = await client.list_tools()
        resources = await client.list_resources()
        templates = await client.list_resource_templates()
        prompts = await client.list_prompts()

    tool_names = {tool.name for tool in tools.tools}
    assert tool_names == EXPECTED_TOOLS
    assert len(tool_names) == 19

    static_uris = {str(resource.uri) for resource in resources.resources}
    template_uris = {str(template.uri_template) for template in templates.resource_templates}
    assert static_uris == EXPECTED_RESOURCE_URIS
    assert template_uris == EXPECTED_RESOURCE_TEMPLATE_URIS
    assert len(static_uris) + len(template_uris) == 4

    prompt_names = {prompt.name for prompt in prompts.prompts}
    assert prompt_names == EXPECTED_PROMPTS
    assert len(prompt_names) == 3


#: The ``name`` a client reads for each resource, keyed by its URI or URI template.
EXPECTED_RESOURCE_NAMES = {
    "engrava://thought/{thought_id}": "thought",
    "engrava://stats": "stats",
    "engrava://recent": "recent",
    "engrava://recent/{+scopes}": "recent_in_scopes",
}


async def _advertised_resource_names(server: MCPServer) -> dict[str, str]:
    """Return ``{uri or uri template: name}`` for every resource a client lists."""
    async with connect_client(server) as client:
        resources = await client.list_resources()
        templates = await client.list_resource_templates()
    names = {str(resource.uri): resource.name for resource in resources.resources}
    names.update(
        {str(template.uri_template): template.name for template in templates.resource_templates}
    )
    return names


async def test_default_deployment_advertises_each_resource_name() -> None:
    """A client sees the exact name of each resource in the default deployment."""
    assert await _advertised_resource_names(build_server()) == EXPECTED_RESOURCE_NAMES


async def test_read_only_deployment_advertises_each_resource_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Read-only mode advertises the same four resource names."""
    async with open_store(tmp_path / "parity.db"):
        pass
    monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    assert await _advertised_resource_names(build_server()) == EXPECTED_RESOURCE_NAMES


async def test_read_only_gating_hides_only_write_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Read-only mode drops the write tools and the journal check, keeping resources and prompts."""
    # A read-only open never creates the file, so it has to exist first.
    async with open_store(tmp_path / "parity.db"):
        pass
    monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    server = build_server()
    async with connect_client(server) as client:
        tools = await client.list_tools()
        resources = await client.list_resources()
        templates = await client.list_resource_templates()
        prompts = await client.list_prompts()

    read_tool_names = {tool.name for tool in tools.tools}
    assert read_tool_names == EXPECTED_READ_TOOLS
    # The edge-read and action-read tools are reads, so gating never hides them.
    assert {"get_edges", "list_edges", "get_actions"} <= read_tool_names
    # Resources and prompts are reads by definition, so gating never hides them.
    static_uris = {str(resource.uri) for resource in resources.resources}
    template_uris = {str(template.uri_template) for template in templates.resource_templates}
    assert static_uris == EXPECTED_RESOURCE_URIS
    assert template_uris == EXPECTED_RESOURCE_TEMPLATE_URIS
    assert {prompt.name for prompt in prompts.prompts} == EXPECTED_PROMPTS


def test_console_script_entry_point_targets_server_main() -> None:
    """The packaged ``engrava-mcp`` console script resolves to ``server:main``."""
    scripts = importlib_metadata.entry_points(group="console_scripts")
    entry = {ep.name: ep.value for ep in scripts}
    assert entry.get("engrava-mcp") == "engrava_mcp.server:main"
    # And the target is importable and callable.
    assert callable(main)


def test_module_run_guards_present() -> None:
    """Both ``python -m engrava_mcp`` and ``python -m engrava_mcp.server`` run."""
    package_root = Path(__file__).resolve().parent.parent / "src" / "engrava_mcp"
    for module in ("__main__.py", "server.py"):
        source = (package_root / module).read_text(encoding="utf-8")
        assert 'if __name__ == "__main__":' in source, f"{module} is missing a module-run guard"
        assert "main()" in source


def test_no_private_engrava_imports() -> None:
    """No module under ``engrava_mcp`` imports an engrava private module."""
    package_root = Path(__file__).resolve().parent.parent / "src" / "engrava_mcp"
    offenders: list[str] = []
    for py_file in package_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            for module in modules:
                if module == "engrava" or not module.startswith("engrava."):
                    # The top-level public package and non-engrava imports are fine.
                    continue
                if not module.startswith(_PUBLIC_ENGRAVA_PREFIXES):
                    offenders.append(f"{py_file.name}: {module}")
    assert not offenders, (
        "engrava_mcp must consume only engrava's public API; private-module "
        f"imports found: {offenders}"
    )


def test_server_module_reexports_every_name_its_implementation_used_to_hold() -> None:
    """``engrava_mcp.server`` still re-exports every name it did before the split.

    The implementation moved into ``constants.py``, ``errors.py``,
    ``provider.py``, ``tools/``, ``registration.py``, ``resources.py`` and
    ``prompts.py``, but every name a caller or test could previously reach as
    ``engrava_mcp.server.<name>`` must still resolve there. Two independent
    checks: ``__all__`` itself has not drifted from the pinned set (catching a
    name silently dropped, renamed, or added without updating this pin), and
    every one of those names is actually a live attribute of the module (catching
    a name listed in ``__all__`` whose import was mistyped, removed, or never
    added) -- neither check alone would catch the other's failure mode.
    """
    assert set(server_module.__all__) == EXPECTED_SERVER_ALL
    missing = [name for name in server_module.__all__ if not hasattr(server_module, name)]
    assert not missing, f"listed in __all__ but not a real attribute of the module: {missing}"
