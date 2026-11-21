"""Collection filter for the documentation tests.

The Windows case runs only on a Windows host. A filter that leaves the module out of collection
elsewhere is used instead of a skip: a skip reads as a pass, and a check that quietly stops
running is the defect these tests exist to catch. The ``docs-windows`` job names the module on
its command line and the guard test checks that it does.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.docs.harness import leftover_trees, temporary_tree

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Modules that are collected only on Windows.
WINDOWS_ONLY_MODULES = frozenset({"test_docs_windows.py"})


def windows_only_off_windows(path: Path, platform: str) -> bool:
    """Whether a module is one that only Windows collects and ``platform`` is not Windows."""
    return path.name in WINDOWS_ONLY_MODULES and not platform.startswith("win")


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Leave the Windows-only modules out of directory collection on every other platform."""
    return True if windows_only_off_windows(collection_path, sys.platform) else None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect the Windows-only cases on every other platform, even for a module named by path.

    ``pytest_ignore_collect`` is not consulted for a file given explicitly on the command line,
    so ``pytest tests/docs/test_docs_windows.py`` would otherwise collect the case on Linux.
    Deselected cases are reported as deselected, never as skipped.
    """
    dropped = [
        item for item in items if windows_only_off_windows(Path(str(item.path)), sys.platform)
    ]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = [item for item in items if item not in dropped]


@pytest.fixture
def case_tree() -> Iterator[Path]:
    """A temporary directory that belongs to the case and is removed when it ends, pass or fail."""
    with temporary_tree() as root:
        yield root


@pytest.fixture(autouse=True)
def _no_heavy_tree_is_left_under_tmp_path(tmp_path: Path) -> Iterator[None]:
    """Fail a case that leaves a clone's environment, ``node_modules`` or a cache in ``tmp_path``.

    The directory is torn down after the case's own fixtures, so a tree they removed is not found.
    Such a tree belongs in ``case_tree``, which is removed on success and on failure.
    """
    yield
    left = leftover_trees(tmp_path)
    assert not left, f"the case left {left} under its tmp_path: build such trees in case_tree"
