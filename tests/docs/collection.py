"""Which documentation test cases each selection collects, found by collecting them.

The census test compares these with the registry, and ``python -m tests.docs.bind`` compares them
with the report it is asked to bind, so a report of an incomplete run cannot redefine a selection.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from tests.docs.harness import hermetic_env
from tests.docs.registry import REPO_ROOT, Registry

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

#: Test modules that are collected only on Windows.
WINDOWS_MODULES = ("test_docs_windows.py",)

#: Test modules that are collected only on Linux: they read ``/proc`` to find which process runs.
LINUX_MODULES = (
    "test_docs_installer.py",
    "test_docs_installer_collection.py",
    "test_docs_installer_harness.py",
)


def collected_on(name: str, platform: str) -> bool:
    """Whether a documentation test module is collected on a platform.

    The Windows module is collected on Windows only and the Linux modules on Linux only. Nothing is
    skipped: on any other platform the module is left out of collection altogether.
    """
    if name in WINDOWS_MODULES:
        return platform.startswith("win")
    if name in LINUX_MODULES:
        return platform.startswith("linux")
    return True


#: The marker expression that collects each selection (the default selection uses the repository's).
SELECTION_MARKERS = {
    "default": None,
    "external": "external",
    "docs_release": "docs_release",
    "installer": "installer",
}

#: What each job names on its command line, relative to the repository: the install and installer
#: jobs name only their own module, the release job the directory, the default job the directory
#: and the README claims (and the rest of the suite). A case that no job names is run by none.
JOB_PATHS = {
    "default": ("tests/docs", "tests/test_readme_claims.py"),
    "external": ("tests/docs/test_docs_install.py",),
    "docs_release": ("tests/docs",),
    "installer": ("tests/docs/test_docs_installer.py",),
}


def child_argv(paths: Sequence[str], marker: str | None, *, everything: bool) -> list[str]:
    """The command of the child pytest that collects cases, started without bytecode (``-B``)."""
    argv = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
        f"--rootdir={REPO_ROOT}",
        *(str(REPO_ROOT / path) for path in paths),
    ]
    if everything:
        argv += ["-o", "addopts=--strict-markers"]
    elif marker is not None:
        argv += ["-m", marker]
    return argv


def child_env(home: Path) -> dict[str, str]:
    """The environment of that child: hermetic, and it writes no bytecode outside its directory."""
    return hermetic_env(home, {"PYTHONDONTWRITEBYTECODE": "1"})


def _collect(
    paths: Sequence[str], marker: str | None, *, everything: bool = False
) -> frozenset[str]:
    """Collect cases in a child pytest started in a directory of its own."""
    with tempfile.TemporaryDirectory(prefix="docs-census-") as home:
        result = subprocess.run(  # noqa: S603
            child_argv(paths, marker, everything=everything),
            cwd=home,
            env=child_env(Path(home)),
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
    assert result.returncode in {0, 5}, f"collecting failed:\n{result.stdout}\n{result.stderr}"
    return frozenset(
        line.strip()
        for line in result.stdout.splitlines()
        if "::" in line and line.startswith("tests/")
    )


@cache
def collected(selection: str) -> frozenset[str]:
    """Collect the documentation cases the job of a selection runs, as that job names them.

    The directory is collected by pytest's own discovery rules, not from a list of names, so a
    module added to it under any name pytest collects is compared too (the Windows module is left
    out by the directory's own filter off Windows).
    """
    return _collect(JOB_PATHS[selection], SELECTION_MARKERS[selection])


@cache
def collected_everything() -> frozenset[str]:
    """Collect every documentation case there is, whatever its marker."""
    return _collect(("tests/docs", "tests/test_readme_claims.py"), None, everything=True)


def orphan_cases(everything: Iterable[str], jobs: Iterable[Iterable[str]]) -> list[str]:
    """The cases that exist and that no job runs, in order.

    Args:
        everything: Every case collected, whatever its marker.
        jobs: The cases each job runs, the Windows case included.

    """
    run = {case for job in jobs for case in job}
    return sorted(set(everything) - run)


def functions_defined_in(module: str) -> set[str]:
    """The names of the functions a module defines at any level."""
    tree = ast.parse((REPO_ROOT / module).read_text(encoding="utf-8"))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    }


def windows_cases() -> frozenset[str]:
    """The cases of the Windows modules, found in their source: they cannot be collected here."""
    return frozenset(
        f"tests/docs/{name}::{function}"
        for name in WINDOWS_MODULES
        for function in sorted(functions_defined_in(f"tests/docs/{name}"))
        if function.startswith("test_")
    )


def collected_where_they_run(registry: Registry, selection: str) -> frozenset[str]:
    """The cases the job of a selection collects, less the Windows case where a host collects it.

    On Windows the directory also holds the Windows case, which the ``external`` marker selects but
    which another job runs, so that one case, identified by its id, is left to be compared there.
    Nothing else is dropped: a case another module marks ``external`` is a case the install job
    does not name, and stays in the comparison. The ``windows`` selection is found in the source of
    its modules.
    """
    del registry
    if selection == "windows":
        return windows_cases()
    return collected(selection) - windows_cases()
