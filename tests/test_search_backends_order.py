"""``search_memory`` lists ``backends_used`` in sorted order.

engrava returns ``backends_used`` as a ``frozenset`` of strings, whose iteration order
depends on the interpreter's hash seed.  The response is a client-visible list, so its
order must not.  The store here returns a ``frozenset`` that iterates in reverse sorted
order, so the sorted response differs from the iteration order whatever the hash seed is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import aiosqlite
from engrava import HybridSearchResult, SqliteEngravaCore

from engrava_mcp.server import search_memory_impl

if TYPE_CHECKING:
    from collections.abc import Iterator

BACKENDS = ("fts5", "graph", "vector")


class _ReverseSortedFrozenset(frozenset[str]):
    """A frozenset that always iterates from the largest member to the smallest."""

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(frozenset.__iter__(self), reverse=True))


class _Store(SqliteEngravaCore):
    """A store whose ranking reports the backends in a fixed, reversed iteration order."""

    async def search_hybrid(
        self,
        *args: Any,  # noqa: ANN401 -- accepts engrava's long signature untouched
        **kwargs: Any,  # noqa: ANN401 -- same
    ) -> HybridSearchResult:
        """Return an empty ranking naming three backends in reverse sorted order."""
        return HybridSearchResult(results=[], backends_used=_ReverseSortedFrozenset(BACKENDS))


async def test_backends_used_is_listed_in_sorted_order() -> None:
    connection = await aiosqlite.connect(":memory:")
    try:
        store = _Store(connection)
        await store.ensure_schema()
        result = await search_memory_impl(store, "notes")
    finally:
        await connection.close()

    assert result["backends_used"] == sorted(BACKENDS)


def test_the_double_iterates_against_sorted_order() -> None:
    # The double must disagree with sorted order, or the test above proves nothing.
    assert list(_ReverseSortedFrozenset(BACKENDS)) == sorted(BACKENDS, reverse=True)
    assert list(_ReverseSortedFrozenset(BACKENDS)) != sorted(BACKENDS)
