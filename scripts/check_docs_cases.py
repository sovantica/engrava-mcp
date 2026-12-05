#!/usr/bin/env python3
"""Fail unless the documentation cases the registry names ran and passed.

Usage: python scripts/check_docs_cases.py REPORT.xml SELECTION

REPORT.xml is the JUnit report of one pytest run, and SELECTION is the selection that run was:
``default``, ``external`` (the install layer), ``docs_release``, ``installer`` (the installer
layer) or ``windows``. The registry (``tests/docs/registry.json``) names, for each selection,
every test case that a documented example is tested by and every census and guard test. Each of
them must be present in the report and passed (not skipped, failed or errored); an id the report
does not hold is a failure. For the install, installer, release-docs and Windows selections the
report must hold exactly those cases, so a case that is added to the module but not to the
registry fails too. The default selection is checked for the registered ids only, so unrelated
skips in the suite do not affect it.

The report also says which registry entries each case read and consumed: the ``docs_refs``
property that ``tests/docs/recording.py`` writes into the ``testcase`` element, a list of
``reference=structural key`` tokens (reads that only build a fixture are in another property and
are not compared). For every case of the report those must be exactly the tokens the registry
names the case for, so a case that stops reading an example, reads one the registry does not name
it for, or resolves a reference to another item than the registry's, fails. A reference that names
more than one registry entry is refused.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY = REPO_ROOT / "tests" / "docs" / "registry.json"

#: Selections whose report must hold exactly the registered cases.
EXACT_SELECTIONS = frozenset({"external", "docs_release", "installer", "windows"})

#: The report property that carries the references a case read, space separated.
REFS_PROPERTY = "docs_refs"


def expected_ids(registry: dict[str, object], selection: str) -> set[str]:
    """Return the case ids the registry assigns to a selection."""
    modules: dict[str, str] = registry.get("selections", {})  # type: ignore[assignment]
    entries: list[dict[str, list[str]]] = registry["entries"]  # type: ignore[assignment]
    guards: dict[str, list[str]] = registry.get("guard_tests", {})  # type: ignore[assignment]
    ids: set[str] = set()
    for entry in entries:
        ids.update(entry.get("tests", ()))
    ids.update(guards.get(selection, ()))
    return {case for case in ids if modules.get(case.split("::", 1)[0], "default") == selection}


def case_id(classname: str, name: str) -> str:
    """Rebuild ``module::function[param]`` from a JUnit ``classname`` and ``name``."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        module = "/".join(parts[:end]) + ".py"
        if (REPO_ROOT / module).is_file():
            return "::".join([module, *parts[end:], name])
    return f"{classname}::{name}"


@dataclass
class Report:
    """What a JUnit report says about the cases of a run.

    Attributes:
        results: ``{case id: [passed, ...]}``, one item per testcase element.
        refs: ``{case id: [references read, ...]}``, one set per testcase element.

    """

    results: dict[str, list[bool]] = field(default_factory=dict)
    refs: dict[str, list[frozenset[str]]] = field(default_factory=dict)


def expected_refs(registry: dict[str, object]) -> dict[str, set[str]]:
    """Return, per case id, the ``reference=key`` tokens the registry names the case for."""
    entries: list[dict[str, object]] = registry["entries"]  # type: ignore[assignment]
    named: dict[str, set[str]] = {}
    for entry in entries:
        ref = entry.get("ref")
        if not ref:
            continue
        for case in entry.get("tests", ()):  # type: ignore[attr-defined]
            named.setdefault(case, set()).add(f"{ref}={entry['key']}")
    return named


def read_report(path: Path) -> Report:
    """Read a JUnit report: each case's outcome and the references it read.

    A case that appears twice stays twice, so a report cannot satisfy the checker by repeating a
    passing case.
    """
    root = ET.fromstring(path.read_text(encoding="utf-8"))  # noqa: S314
    report = Report()
    for case in root.iter("testcase"):
        identifier = case_id(case.get("classname", ""), case.get("name", ""))
        bad = any(child.tag in {"failure", "error", "skipped"} for child in case)
        report.results.setdefault(identifier, []).append(not bad)
        refs: set[str] = set()
        for prop in case.iter("property"):
            if prop.get("name") == REFS_PROPERTY:
                refs.update((prop.get("value") or "").split())
        report.refs.setdefault(identifier, []).append(frozenset(refs))
    return report


def check(
    report: Report,
    expected: set[str],
    selection: str,
    claims: Mapping[str, set[str]] | None = None,
) -> list[str]:
    """List what is wrong with a report against the registry's expectation.

    Every registered case must appear exactly once and pass. For the install, release-docs and
    Windows selections the report must hold no other case. For every case of the report that
    passed, the references it read must be the ones ``claims`` names for it (none when it names
    nothing); a case that did not pass is reported as such and may have stopped before it read
    everything.
    """
    results = report.results
    problems = [f"missing from the report: {case}" for case in sorted(expected - results.keys())]
    for case in sorted(expected & results.keys()):
        outcomes = results[case]
        if len(outcomes) != 1:
            problems.append(f"reported {len(outcomes)} times, once is required: {case}")
        if not all(outcomes):
            problems.append(f"did not pass: {case}")
    if selection in EXACT_SELECTIONS:
        problems += [f"not in the registry: {case}" for case in sorted(results.keys() - expected)]
    named = claims or {}
    for case in sorted(report.refs):
        if not all(results.get(case, [True])):
            continue  # a case that did not pass is reported above, and may have stopped early
        wanted = named.get(case, set())
        for read in report.refs[case]:
            if read != wanted:
                problems.append(
                    f"references read differ from the registry: {case}: "
                    f"read and not named {sorted(read - wanted)}, "
                    f"named and not read {sorted(wanted - read)}"
                )
    return problems


def main(argv: list[str], registry_path: Path = REGISTRY) -> int:
    """Check the report named in ``argv`` against the registry file; return the exit code."""
    if len(argv) != 3:  # noqa: PLR2004
        sys.stderr.write(__doc__ or "")
        return 2
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    selection = argv[2]
    entries: list[dict[str, object]] = registry["entries"]
    refs = [str(entry["ref"]) for entry in entries if entry.get("ref")]
    twice = sorted({ref for ref in refs if refs.count(ref) > 1})
    if twice:
        sys.stderr.write(f"error: a reference names more than one registry entry: {twice}\n")
        return 1
    expected = expected_ids(registry, selection)
    if not expected:
        sys.stderr.write(f"error: the registry names no cases for the selection {selection!r}\n")
        return 1
    problems = check(read_report(Path(argv[1])), expected, selection, expected_refs(registry))
    if problems:
        sys.stderr.write("\n".join(f"error: {problem}" for problem in problems) + "\n")
        return 1
    sys.stdout.write(f"{len(expected)} documentation cases ran and passed ({selection})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
