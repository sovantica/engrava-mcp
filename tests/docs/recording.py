"""Record which registry references each test case reads, and put them in the JUnit report.

A ``TESTED`` registry entry names the test cases that exercise its item. That claim is checked
against what happens: every time a test resolves a registry entry that has a reference (see
:func:`tests.docs.registry.resolve`), the case that is running is noted, however deep in helpers
and fixtures the resolution happens. When the case ends, the references it read, each with the
structural key it resolved to, are written to the report as the ``docs_refs`` property of its
``testcase`` element; reads that only build a fixture are written as ``docs_incidental`` and are
not credited.
``scripts/check_docs_cases.py`` compares those with the registry, and ``python -m tests.docs.bind``
rewrites the registry from them.

``tests/conftest.py`` imports the hook below, so every pytest run of the repository records.
"""

from __future__ import annotations

import os

import pytest

#: The names of the report properties: the references a case read and consumed (credited to it),
#: and the ones it read only to build a fixture. Each is a space separated list of ``ref=key``
#: tokens, the reference with the structural key it resolved to.
PROPERTY = "docs_refs"
INCIDENTAL_PROPERTY = "docs_incidental"

#: Case id to the ``ref=key`` tokens it read so far, credited and incidental.
ACCESSES: dict[str, set[str]] = {}
INCIDENTAL: dict[str, set[str]] = {}


def current_case() -> str | None:
    """The id of the case pytest is running (setup, call or teardown), or ``None`` outside one."""
    current = os.environ.get("PYTEST_CURRENT_TEST")
    if not current:
        return None
    return current.rsplit(" (", 1)[0]


def record(ref: str, key: str, *, incidental: bool = False) -> None:
    """Note that the running case read the entry with this reference, resolved to this key."""
    case = current_case()
    if case is not None:
        reads = INCIDENTAL if incidental else ACCESSES
        reads.setdefault(case, set()).add(f"{ref}={key}")


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Attach what the case read to its report, after its fixtures were torn down."""
    for name, reads in ((PROPERTY, ACCESSES), (INCIDENTAL_PROPERTY, INCIDENTAL)):
        tokens = reads.pop(item.nodeid, None)
        if tokens:
            item.user_properties.append((name, " ".join(sorted(tokens))))
