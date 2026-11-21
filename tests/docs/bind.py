"""Rewrite the registry's test lists from the reports of complete runs.

``python -m tests.docs.bind REPORT.xml [REPORT.xml ...]`` reads JUnit reports written by pytest
runs of the repository (they carry, for each case, the registry entries it read and consumed; see
:mod:`tests.docs.recording`) and sets, for every entry that has a reference, the cases that read
it, and for every selection the reports cover, the documentation cases that must run in it.

The reports are validated before anything is written. For each selection a report covers, the
cases it holds must be exactly the cases that selection collects, each once, so a report of an
incomplete run cannot redefine a selection; every entry a case read must be one the registry has,
under the structural key it has; every ``TESTED`` entry must be read by some case; and a case
the registry names that the run no longer collects is an error unless ``--removed CASE`` names it.
On any error nothing is written.

Only the selections a report covers are rewritten: a selection that no report mentions (the
Windows case cannot run elsewhere) keeps what the registry has, and the report checker holds it to
that in the job that runs it. A case that failed keeps the claims the registry has for it: it may
have stopped before it read everything.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tests.docs.collection import collected_where_they_run
from tests.docs.registry import REGISTRY_PATH, Registry
from tests.docs.support import load_checker

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

#: The test modules that are part of the documentation suite.
DOCUMENTATION_MODULES = ("tests/docs/", "tests/test_readme_claims.py")


def is_documentation(case: str) -> bool:
    """Whether a case id belongs to the documentation suite."""
    module = case.split("::", 1)[0]
    return module.startswith(DOCUMENTATION_MODULES)


def covered_selections(registry: Registry, reports: Sequence[Any]) -> set[str]:
    """The selections whose documentation cases the reports hold."""
    return {
        registry.selection_of(case)
        for report in reports
        for case in report.results
        if is_documentation(case)
    }


def _read_tokens(
    registry: Registry, reports: Sequence[Any]
) -> tuple[dict[str, set[str]], set[str], list[str]]:
    """Read what each case read, which cases failed, and what does not match the registry."""
    keys = {entry.ref: entry.key for entry in registry.entries if entry.ref}
    reads: dict[str, set[str]] = {}
    failed: set[str] = set()
    errors: list[str] = []
    for report in reports:
        for case, outcomes in report.results.items():
            if not all(outcomes):
                failed.add(case)
        for case, per_occurrence in report.refs.items():
            for token in set().union(*per_occurrence):
                ref, _, key = token.partition("=")
                if ref not in keys:
                    errors.append(f"{case} read {ref!r}, which no registry entry has")
                elif keys[ref] != key:
                    errors.append(f"{case} resolved {ref!r} to {key}, the registry has {keys[ref]}")
                else:
                    reads.setdefault(case, set()).add(ref)
            reads.setdefault(case, set())
    return reads, failed, errors


def _completeness_errors(
    registry: Registry,
    reports: Sequence[Any],
    collect: Callable[[Registry, str], frozenset[str]],
    removed: Collection[str],
) -> list[str]:
    """Compare, per covered selection, the cases reported, collected and registered.

    The reports must hold exactly the cases the selection's job collects, each once. A case the
    registry names for the selection that is no longer collected is an error unless the command
    line names it as removed on purpose, so a check that disappears from a run is never dropped
    from the registry without being said; a case named as removed that is still collected is an
    error too.
    """
    errors = []
    counts: dict[str, int] = {}
    for report in reports:
        for case, outcomes in report.results.items():
            counts[case] = counts.get(case, 0) + len(outcomes)
    reported = {case for case in counts if is_documentation(case)}
    registered = {case for entry in registry.entries for case in entry.tests}
    registered.update(case for ids in registry.guard_tests.values() for case in ids)
    for selection in sorted(covered_selections(registry, reports)):
        expected = collect(registry, selection)
        held = {case for case in reported if registry.selection_of(case) == selection}
        errors.extend(
            f"the {selection} selection collects {case}, which no report holds"
            for case in sorted(expected - held)
        )
        errors.extend(
            f"a report holds {case}, which the {selection} selection does not collect"
            for case in sorted(held - expected)
        )
        errors.extend(
            f"{case} is reported {counts[case]} times, once is required"
            for case in sorted(held & expected)
            if counts[case] != 1
        )
        named = {case for case in registered if registry.selection_of(case) == selection}
        errors.extend(
            f"{case} is registered for the {selection} selection and is no longer collected; "
            "name it with --removed if its removal is intended"
            for case in sorted(named - expected - set(removed))
        )
        errors.extend(
            f"{case} is named as removed but the {selection} selection still collects it"
            for case in sorted(set(removed) & expected)
        )
    return errors


def bound(
    registry: Registry,
    reports: Sequence[Any],
    collect: Callable[[Registry, str], frozenset[str]] = collected_where_they_run,
    removed: Collection[str] = (),
) -> tuple[Registry, list[str]]:
    """Return the registry with its test lists taken from the reports, and every error found.

    Args:
        registry: The registry to rewrite.
        reports: Reports as the checker reads them.
        collect: Gives the cases a selection collects, to compare with what the reports hold.
        removed: The registered cases whose removal from a run is intended.

    Returns:
        The rewritten registry and the errors: reports that do not hold exactly the cases of a
        selection they cover, entries that do not match the registry, and ``TESTED`` entries no
        case reads. The registry is only worth writing when there is no error.

    """
    duplicates = registry.duplicate_refs()
    errors = [
        f"the reference {ref!r} names more than one entry: {keys}"
        for ref, keys in duplicates.items()
    ]
    errors += _completeness_errors(registry, reports, collect, removed)
    reads, failed, mismatches = _read_tokens(registry, reports)
    errors += mismatches
    documentation = sorted(case for case in reads if is_documentation(case))
    covered = covered_selections(registry, reports)
    guards = dict(registry.guard_tests)
    for selection in covered:
        guards[selection] = [c for c in documentation if registry.selection_of(c) == selection]
    entries = []
    for entry in registry.entries:
        if entry.ref:
            # A case that failed may have stopped before it read everything, and a case of a
            # selection no report covers did not run: both keep the registry's claim.
            kept = {
                case
                for case in entry.tests
                if registry.selection_of(case) not in covered or case in failed
            }
            found = {
                case
                for case, refs in reads.items()
                if entry.ref in refs
                and registry.selection_of(case) in covered
                and case not in failed
            }
            entry = replace(entry, tests=tuple(sorted(kept | found)))  # noqa: PLW2901
        if entry.disposition == "TESTED" and not entry.tests:
            errors.append(f"no case reads {entry.ref}: {entry.key}")
        entries.append(entry)
    return replace(registry, entries=entries, guard_tests=guards), errors


def main(
    argv: Sequence[str],
    *,
    path: Path = REGISTRY_PATH,
    collect: Callable[[Registry, str], frozenset[str]] = collected_where_they_run,
) -> int:
    """Rewrite the registry file from the reports named in ``argv``; write nothing on an error.

    ``--removed CASE`` (repeatable) names a registered case whose removal from the run is intended.
    """
    arguments = list(argv[1:])
    removed: list[str] = []
    while "--removed" in arguments:
        position = arguments.index("--removed")
        removed.append(arguments[position + 1])
        del arguments[position : position + 2]
    if not arguments:
        sys.stderr.write(__doc__ or "")
        return 2
    checker = load_checker()
    reports = [checker.read_report(Path(name)) for name in arguments]
    registry, errors = bound(Registry.load(path), reports, collect, removed)
    if errors:
        sys.stderr.write("\n".join(f"error: {error}" for error in errors) + "\n")
        sys.stderr.write("nothing was written\n")
        return 1
    path.write_text(registry.dumps(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
