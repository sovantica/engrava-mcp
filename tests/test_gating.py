"""Tests for read-only gating of the MCP write tools, and the debug switch.

The write tools must not be *registered* when the server is in read-only
mode, so a read-only deployment never advertises them to clients.  These
tests build a server under each mode and inspect the registered tool list,
and exercise the truthy parsing of :data:`READ_ONLY_ENV_VAR` directly.
:data:`DEBUG_ENV_VAR` (which governs how much detail a startup failure
prints -- see ``engrava_mcp.config``) shares that same truthy parsing, so its
own values are swept here too rather than in a second copy.
"""

from __future__ import annotations

import pytest

from engrava_mcp.config import StoreResolutionError
from engrava_mcp.server import (
    DEBUG_ENV_VAR,
    READ_ONLY_ENV_VAR,
    _debug_enabled,
    _read_only_enabled,
    build_server,
)

#: Tool names that are always registered.
READ_TOOL_NAMES = frozenset(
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

#: Tool names that are gated behind write access.
WRITE_TOOL_NAMES = frozenset(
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

#: The journal integrity check: it only reads, but needs the full store, so it
#: registers with the write tools.
JOURNAL_TOOL_NAMES = frozenset({"verify_journal"})


async def _registered_tool_names() -> set[str]:
    """Build a server and return the set of its registered tool names.

    Returns:
        The names of every tool the freshly built server advertises.

    """
    server = build_server()
    return {tool.name for tool in await server.list_tools()}


class TestRegistrationGating:
    """Tests for which tools register under each mode."""

    async def test_unset_registers_all_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
        names = await _registered_tool_names()
        assert names == READ_TOOL_NAMES | WRITE_TOOL_NAMES | JOURNAL_TOOL_NAMES

    async def test_read_only_hides_write_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, "true")
        names = await _registered_tool_names()
        # Read tools stay; write tools are absent entirely.
        assert names >= READ_TOOL_NAMES
        assert names.isdisjoint(WRITE_TOOL_NAMES | JOURNAL_TOOL_NAMES)
        assert names == READ_TOOL_NAMES


class TestTruthyParsing:
    """Tests for :func:`_read_only_enabled` truthy parsing."""

    @pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", "Yes", " true "])
    def test_truthy_values_enable_read_only(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, value)
        assert _read_only_enabled() is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "", "  "])
    def test_falsy_values_keep_writes(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, value)
        assert _read_only_enabled() is False

    @pytest.mark.parametrize("value", ["off", "maybe"])
    def test_values_that_are_not_understood_are_refused(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv(READ_ONLY_ENV_VAR, value)
        with pytest.raises(StoreResolutionError):
            _read_only_enabled()

    def test_unset_keeps_writes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
        assert _read_only_enabled() is False


def test_read_only_env_var_is_the_documented_name() -> None:
    # Every other test here reads the constant, so a rename would keep them all
    # green while silently ignoring the variable in every deployed client
    # configuration that names it. The literal is the contract.
    assert READ_ONLY_ENV_VAR == "ENGRAVA_MCP_READ_ONLY"


class TestDebugTruthyParsing:
    """Tests for :func:`_debug_enabled`, sharing :func:`_read_only_enabled`'s parsing."""

    @pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", "Yes", " true "])
    def test_truthy_values_enable_debug(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, value)
        assert _debug_enabled() is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "off", "", "  ", "maybe"])
    def test_falsy_values_keep_debug_off(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv(DEBUG_ENV_VAR, value)
        assert _debug_enabled() is False

    def test_unset_keeps_debug_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(DEBUG_ENV_VAR, raising=False)
        assert _debug_enabled() is False


def test_debug_env_var_is_the_documented_name() -> None:
    # The literal is the contract -- see test_read_only_env_var_is_the_documented_name.
    assert DEBUG_ENV_VAR == "ENGRAVA_MCP_DEBUG"
