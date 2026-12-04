"""The census of the documented examples: every item has exactly one approved disposition.

``README.md``, ``CONTRIBUTING.md`` and ``BRANCHING.md`` are read with a Markdown parser that does
not consult the registry. Every fenced block, every command of a ``bash`` fence, every inline code
span and every block of prose is an item with a structural key, and the registry must hold exactly
one approved entry for each. A document that gains an example in a form the census does not read
(an indented block, a block quote, a link definition, a table cell beyond the header) is refused.
"""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import PurePosixPath, PureWindowsPath

import pytest

from tests.docs import collection
from tests.docs.collection import (
    collected,
    collected_everything,
    collected_on,
    collected_where_they_run,
    functions_defined_in,
    orphan_cases,
    windows_cases,
)
from tests.docs.registry import (
    DOCUMENTS,
    EXEMPT_REASONS,
    REPO_ROOT,
    Entry,
    Failure,
    check_census,
    current_texts,
    posix_id,
    repo_discoveries,
    repo_registry,
)
from tests.docs.support import use_documents

#: The selections whose cases the census compares with the registry on this platform: the installer
#: layer reads ``/proc``, so its module is collected (and compared) on Linux only.
SELECTIONS = (
    "default",
    "external",
    "docs_release",
    *(("installer",) if sys.platform.startswith("linux") else ()),
)

#: How many fenced blocks each document holds.
FENCE_COUNTS = {"README.md": 11, "CONTRIBUTING.md": 5, "BRANCHING.md": 1}

_STRUCTURE_CODES = {"missing entry", "unmatched entry", "duplicate entry", "duplicate item"}


def _failures(*codes: str) -> list[Failure]:
    """The census failures of the repository's documents with one of the given codes."""
    failures = check_census(repo_discoveries(), repo_registry())
    return [failure for failure in failures if failure.code in codes]


def _report(failures: list[Failure]) -> str:
    return "\n".join(str(failure) for failure in failures[:25])


def test_the_census_finds_the_fenced_blocks_each_document_holds() -> None:
    """README.md holds 11 fenced blocks, CONTRIBUTING.md 5 and BRANCHING.md 1."""
    found = {name: len(repo_discoveries()[name].of_kind("fence")) for name in DOCUMENTS}
    assert found == FENCE_COUNTS


def test_the_repository_census_has_no_failure_of_any_kind() -> None:
    """Every check of the census passes for the repository's documents, whatever its code.

    The focused tests below name one kind of failure each, for their diagnostics; a kind none of
    them names (an unapproved table cell, an approved text that no longer matches, a reference that
    names two entries) is still a failure here.
    """
    failures = check_census(repo_discoveries(), repo_registry())
    assert not failures, _report(failures)


def test_every_census_test_reads_the_documents_a_fixture_puts_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A document changed through ``use_documents`` is what the complete census test reads.

    The tests used to import the document readers by name, so a fixture that replaced the readers
    in two modules left these tests on the files: an example added to a README held in memory
    passed the complete census while the census itself reported it missing.
    """
    changed = current_texts()["README.md"] + "\nTry `uvx unknown` too.\n"
    use_documents(monkeypatch, {"README.md": changed})
    direct = check_census(repo_discoveries(), repo_registry())
    assert {failure.code for failure in direct} == {"missing entry"}
    for census_test in (
        test_the_repository_census_has_no_failure_of_any_kind,
        test_every_item_has_exactly_one_entry_and_every_entry_matches_one_item,
    ):
        with pytest.raises(AssertionError, match="missing entry"):
            census_test()
    monkeypatch.undo()
    test_the_repository_census_has_no_failure_of_any_kind()


def test_the_census_refuses_nothing_in_the_documents() -> None:
    """No document holds an example in a form the census cannot read."""
    refusals = [refusal for name in DOCUMENTS for refusal in repo_discoveries()[name].refusals]
    assert not refusals, "\n".join(f"{refusal.key}: {refusal.message}" for refusal in refusals)


def test_every_item_has_exactly_one_entry_and_every_entry_matches_one_item() -> None:
    """A missing, an unmatched and a duplicated entry each fail, naming the item's key."""
    failures = _failures(*_STRUCTURE_CODES)
    assert not failures, _report(failures)


def test_every_digest_matches_so_a_changed_item_is_checked_again() -> None:
    """An item changed since its entry was approved fails until the entry is checked again."""
    failures = _failures("stale digest")
    assert not failures, _report(failures)


def test_every_name_obeys_the_lexical_rule_and_every_other_entry_has_its_reason() -> None:
    """A NAME is an identifier; a LABEL, EXEMPT or PROSE entry has its reason or confirmation."""
    failures = _failures("lexical rule", "disposition")
    assert not failures, _report(failures)


def test_every_item_kind_is_found_in_every_document_that_has_one() -> None:
    """The census reads spans and prose in every document and commands in the bash fences."""
    for name in DOCUMENTS:
        kinds = {item.kind for item in repo_discoveries()[name].items}
        assert {"fence", "span", "prose"} <= kinds, name
    assert repo_discoveries()["README.md"].of_kind("command")
    assert repo_discoveries()["CONTRIBUTING.md"].of_kind("command")
    assert not repo_discoveries()["BRANCHING.md"].of_kind("command")


# ----- the test cases the registry names ------------------------------------------------------


def _case_ids() -> set[str]:
    """Every test case id the registry names, TESTED entries and guard tests alike."""
    registry = repo_registry()
    ids = {case for entry in registry.entries for case in entry.tests}
    for guard in registry.guard_tests.values():
        ids.update(guard)
    return ids


def _expected(selection: str, platform: str | None = None) -> set[str]:
    """The case ids the registry names for a selection, less those of modules a platform leaves out.

    A case of a Linux-only module is neither collected on Windows nor required there, so the
    comparison with what is collected only expects the modules the platform collects.
    """
    where = sys.platform if platform is None else platform
    return {
        case
        for case in _case_ids()
        if repo_registry().selection_of(case) == selection
        and collected_on(PurePosixPath(case.split("::", 1)[0]).name, where)
    }


def _modules_to_collect(platform: str) -> set[str]:
    """The test modules of ``tests/docs`` that a platform collects, as ids."""
    return {
        posix_id(path, REPO_ROOT)
        for pattern in ("test_*.py", "*_test.py")
        for path in (REPO_ROOT / "tests" / "docs").glob(pattern)
        if collected_on(path.name, platform)
    }


def _modules_found(selections: tuple[str, ...]) -> set[str]:
    """The modules the selections collect, and those of the Windows job's cases."""
    found = set().union(*(collected(selection) for selection in selections)) | windows_cases()
    return {case.split("::", 1)[0] for case in found}


def test_every_test_module_of_the_documentation_directory_is_collected() -> None:
    """A module of ``tests/docs`` under any name pytest collects is part of the comparison.

    The Windows module is collected by the Windows job only, so on Windows its cases (found in the
    module's source) are part of the inventory too.
    """
    missing = _modules_to_collect(sys.platform) - _modules_found(SELECTIONS)
    assert not missing, f"not collected: {sorted(missing)}"


def test_the_inventory_follows_the_platform_for_both_directions() -> None:
    """Windows expects its own module and none of the Linux ones; Linux the reverse."""
    windows, linux = _modules_to_collect("win32"), _modules_to_collect("linux")
    assert "tests/docs/test_docs_windows.py" in windows
    assert "tests/docs/test_docs_windows.py" not in linux
    assert "tests/docs/test_docs_installer.py" in linux
    assert "tests/docs/test_docs_installer.py" not in windows
    assert "tests/docs/test_docs_installer_harness.py" not in windows
    assert windows <= _modules_found(("default", "external", "docs_release")), "the Windows set"
    leftover = {
        case
        for case in _expected("default", "win32")
        if case.split("::", 1)[0].rsplit("/", 1)[1] in collection.LINUX_MODULES
    }
    assert not leftover, f"Linux-only cases expected on Windows: {sorted(leftover)}"
    assert _expected("default", "linux") > _expected("default", "win32")


@pytest.mark.integration
@pytest.mark.slow
def test_every_tested_entry_names_cases_that_exist_and_are_collected_where_they_run() -> None:
    """Each named case is collected where it runs; the Windows cases are found statically."""
    registry = repo_registry()
    for selection in SELECTIONS:
        missing = sorted(
            _expected(selection) - collected_where_they_run(repo_registry(), selection)
        )
        assert not missing, (
            f"named cases that the {selection} selection does not collect: {missing}"
        )
    for case in sorted(_expected("windows", "win32")):
        module, _, function = case.partition("::")
        assert function.split("[")[0] in functions_defined_in(module), f"{case} is not defined"
    for entry in registry.entries:
        if entry.disposition == "TESTED":
            assert entry.tests, entry.key


@pytest.mark.integration
@pytest.mark.slow
def test_the_checker_expects_every_collected_documentation_case() -> None:
    """Each selection collects exactly the cases the registry names, and the Windows module its own.

    The comparison covers every documentation test module on disk, so a case that is added to a
    module and not to the registry (and so could skip without the report checker noticing) fails
    here, as does a registered case that no selection collects.
    """
    for selection in SELECTIONS:
        found = collected_where_they_run(repo_registry(), selection)
        expected = _expected(selection)
        assert found == expected, (
            f"{selection}: collected but not registered: {sorted(found - expected)}; "
            f"registered but not collected: {sorted(expected - found)}"
        )
    assert windows_cases() == _expected("windows", "win32")


#: The cases that only take an inventory of a block's commands; they are not what tests a block.
INVENTORY_CASES = frozenset(
    {
        "test_each_fence_holds_exactly_the_commands_it_is_expected_to",
    }
)


def test_every_tested_fence_is_credited_to_a_case_that_launches_or_parses_its_commands() -> None:
    """A fence whose only case counts its commands is not tested: its commands must be used."""
    credited_to_inventory_only = [
        entry.ref
        for entry in repo_registry().entries
        if entry.key.startswith("fence|")
        and entry.disposition == "TESTED"
        and {case.split("::", 1)[1].split("[", 1)[0] for case in entry.tests} <= INVENTORY_CASES
    ]
    assert not credited_to_inventory_only, credited_to_inventory_only


def test_every_documentation_case_that_exists_is_run_by_a_job() -> None:
    """A case that exists but that no job runs, whatever its marker, is a check that never runs."""
    jobs = [collected(selection) for selection in SELECTIONS]
    orphans = orphan_cases(collected_everything(), [*jobs, windows_cases()])
    assert not orphans, f"cases that no job runs: {orphans}"


def test_an_external_case_in_a_module_the_install_job_does_not_name_is_an_orphan() -> None:
    """A case another module marks ``external`` runs in neither the default nor the install job."""
    stray = "tests/docs/test_docs_commands.py::test_marked_external_in_another_module"
    jobs = [collected(selection) for selection in SELECTIONS]
    assert orphan_cases({*collected_everything(), stray}, [*jobs, windows_cases()]) == [stray]
    for selection in SELECTIONS:
        assert stray not in collected_where_they_run(repo_registry(), selection)
    raw_external = {*collected("external"), stray}
    expected_external = _expected("external")
    assert raw_external - windows_cases() != expected_external, "the stray case must show"


def test_no_documentation_test_can_skip() -> None:
    """The documentation tests carry no skip, no expected failure and no import-or-skip."""
    forbidden = re.compile(r"pytest\.(skip|importorskip|xfail)\b|mark\.(skip|skipif|xfail)\b")
    offenders = [
        posix_id(path, REPO_ROOT)
        for path in sorted((REPO_ROOT / "tests" / "docs").glob("*.py"))
        if path.name != "test_docs_census.py" and forbidden.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"skipping constructs in: {offenders}"


def test_an_entry_that_carries_the_removed_installer_reason_is_refused_at_its_key() -> None:
    """A former ``installer-behaviour`` entry, with its note and digest, fails on its reason.

    The entry is otherwise valid: with an allowed reason in its place the census finds nothing, so
    the one failure of the unchanged entry is the diagnostic for an unknown ``EXEMPT`` reason, at
    the entry's own key.
    """
    key = "prose|README.md|1.2|body/b3"
    item = repo_discoveries()["README.md"].by_key()[key]
    former = Entry.from_json(
        {
            "key": key,
            "digest": item.digest,
            "disposition": "EXEMPT",
            "reason": "installer-behaviour",
            "note": "pip install -U engrava can leave the declared range and pip check reports it",
        }
    )
    registry = repo_registry()
    assert key in {entry.key for entry in registry.entries}

    def census_with(entry: Entry) -> list[Failure]:
        entries = [entry if found.key == key else found for found in registry.entries]
        return check_census(repo_discoveries(), replace(registry, entries=entries))

    assert census_with(replace(former, reason="counter-example")) == []
    assert [(f.code, f.key, f.detail) for f in census_with(former)] == [
        ("disposition", key, "unknown EXEMPT reason 'installer-behaviour'")
    ]
    assert "installer-behaviour" not in EXEMPT_REASONS
    assert not [entry for entry in registry.entries if entry.reason == "installer-behaviour"]


@pytest.mark.parametrize("name", DOCUMENTS)
def test_the_documents_are_read_as_utf8_text_with_unix_newlines(name: str) -> None:
    """The census reads the document bytes the repository holds."""
    raw = (REPO_ROOT / name).read_bytes()
    assert b"\r" not in raw
    raw.decode("utf-8")


def test_ids_are_built_with_forward_slashes_whatever_the_platform_writes() -> None:
    """A Windows path gives the id pytest writes, so the on-disk inventory matches collection."""
    root = PureWindowsPath("C:/repo")
    path = PureWindowsPath("C:/repo/tests/docs/test_docs_commands.py")
    assert str(path.relative_to(root)) == "tests\\docs\\test_docs_commands.py"
    assert posix_id(path, root) == "tests/docs/test_docs_commands.py"
    assert posix_id(PurePosixPath("/r/tests/test_readme_claims.py"), PurePosixPath("/r")) == (
        "tests/test_readme_claims.py"
    )
    ids = {posix_id(path, REPO_ROOT) for path in (REPO_ROOT / "tests" / "docs").glob("test_*.py")}
    assert "tests/docs/test_docs_census.py" in ids
    assert not any("\\" in case for case in ids)
