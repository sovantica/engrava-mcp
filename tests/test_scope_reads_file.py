"""Scoped reads give the same answers through the read-write server and the read-only server.

The two servers open the same database file: one through the normal launch, one through
the read-only route (``ENGRAVA_MCP_READ_ONLY``, which opens the file ``mode=ro`` and
serves it through engrava's read-only view).  The file is seeded through engrava's own
API, then each scoped tool and the scoped recent resource is read through each server,
paged cases included, and the answers must be equal.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from engrava import open_store

from engrava_mcp import build_server
from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR
from engrava_mcp.server import READ_ONLY_ENV_VAR
from tests.inprocess_client import connect_client
from tests.scope_support import put
from tests.test_scope_reads import QUERY, _seed_edges, _seed_ranking

if TYPE_CHECKING:
    from pathlib import Path

    from mcp import Client

#: Each call is ``(tool, arguments)``.
CALLS: list[tuple[str, dict[str, Any]]] = [
    ("search_memory", {"query_text": QUERY, "top_k": 3, "scopes": ["role-a"]}),
    ("search_memory", {"query_text": QUERY, "top_k": 3, "metadata_equals": {"team": "it"}}),
    ("search_memory", {"query_text": QUERY, "top_k": 3, "visibility": "private"}),
    ("list_memory", {"scopes": ["role-a", None], "limit": 2, "offset": 0}),
    ("list_memory", {"scopes": ["role-a", None], "limit": 2, "offset": 2}),
    ("list_memory", {"scopes": ["role-a", None], "limit": 2, "offset": 4}),
    ("list_memory", {"metadata_equals": {"team": "it"}, "limit": 1, "offset": 1}),
    ("list_edges", {"scopes": ["role-a"], "limit": 1, "offset": 0}),
    ("list_edges", {"scopes": ["role-a"], "limit": 1, "offset": 1}),
    ("list_edges", {"scopes": ["role-a"], "limit": 1, "offset": 2}),
    ("list_edges", {"scopes": [None]}),
]

RESOURCES = ["engrava://recent/role-a,_default", "engrava://recent/_default", "engrava://recent"]


async def _answers(client: Client) -> list[Any]:
    """Run every call and read every resource, returning what each answered."""
    answers: list[Any] = []
    for tool, arguments in CALLS:
        result = await client.call_tool(tool, arguments)
        assert result.is_error is False, (tool, arguments)
        answers.append(result.structured_content)
    for uri in RESOURCES:
        contents = (await client.read_resource(uri)).contents[0]
        answers.append(json.loads(contents.text))  # type: ignore[union-attr]
    return answers


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the server at a file-backed database and clear the other routes."""
    path = tmp_path / "scoped.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(path))
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.delenv(READ_ONLY_ENV_VAR, raising=False)
    return path


async def test_the_read_only_server_answers_as_the_read_write_server_over_the_same_file(
    monkeypatch: pytest.MonkeyPatch, database: Path
) -> None:
    async with open_store(database) as store:
        await _seed_ranking(
            store, {"scope": "role-a", "metadata": {"team": "it"}}, {"scope": "role-b"}
        )
        await put(store, "private-one", content=QUERY, visibility="private", scope="role-a")
        await _seed_edges(store)

    async with connect_client(build_server()) as client:
        read_write = await _answers(client)

    monkeypatch.setenv(READ_ONLY_ENV_VAR, "1")
    async with connect_client(build_server()) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        read_only = await _answers(client)

    assert "store_thought" not in tools, "the second server really is the read-only route"
    assert read_only == read_write
    # The answers are not empty, so equality says something: a paged case and a template.
    assert read_write[3]["count"] == 2
    assert read_write[4]["count"] == 2
    assert [e["edge_id"] for e in read_write[8]["edges"]] == ["e2"]
    assert read_write[-3]["thoughts"], "the scoped recent resource returned thoughts"
