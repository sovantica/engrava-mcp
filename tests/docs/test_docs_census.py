"""The census of the documented examples: every item has exactly one approved disposition.

``README.md``, ``CONTRIBUTING.md`` and ``BRANCHING.md`` are read with a Markdown parser that does
not consult the registry. Every fenced block, every command of a ``bash`` fence, every inline code
span and every block of prose is an item with a structural key, and the registry must hold exactly
one approved entry for each. A document that gains an example in a form the census does not read
(an indented block, a block quote, a link definition, a table cell beyond the header) is refused.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath, PureWindowsPath

import pytest

from tests.docs.collection import (
    WINDOWS_MODULES,
    collected,
    collected_everything,
    collected_where_they_run,
    functions_defined_in,
    orphan_cases,
    windows_cases,
)
from tests.docs.registry import (
    DOCUMENTS,
    REPO_ROOT,
    Failure,
    check_census,
    current_texts,
    posix_id,
    repo_discoveries,
    repo_registry,
)
from tests.docs.support import use_documents

#: How many fenced blocks each document holds.
FENCE_COUNTS = {"README.md": 9, "CONTRIBUTING.md": 5, "BRANCHING.md": 1}

_STRUCTURE_CODES = {"missing entry", "unmatched entry", "duplicate entry", "duplicate item"}


def _failures(*codes: str) -> list[Failure]:
    """The census failures of the repository's documents with one of the given codes."""
    failures = check_census(repo_discoveries(), repo_registry())
    return [failure for failure in failures if failure.code in codes]


def _report(failures: list[Failure]) -> str:
    return "\n".join(str(failure) for failure in failures[:25])


def test_the_census_finds_the_fenced_blocks_each_document_holds() -> None:
    """README.md holds 9 fenced blocks, CONTRIBUTING.md 5 and BRANCHING.md 1."""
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


def _expected(selection: str) -> set[str]:
    return {case for case in _case_ids() if repo_registry().selection_of(case) == selection}


def test_every_test_module_of_the_documentation_directory_is_collected() -> None:
    """A module of ``tests/docs`` under any name pytest collects is part of the comparison."""
    found = set().union(
        *(collected(selection) for selection in ("default", "external", "docs_release"))
    )
    modules = {case.split("::", 1)[0] for case in found}
    on_disk = {
        posix_id(path, REPO_ROOT)
        for pattern in ("test_*.py", "*_test.py")
        for path in (REPO_ROOT / "tests" / "docs").glob(pattern)
        if path.name not in WINDOWS_MODULES
    }
    assert on_disk <= modules, f"not collected: {sorted(on_disk - modules)}"


@pytest.mark.integration
@pytest.mark.slow
def test_every_tested_entry_names_cases_that_exist_and_are_collected_where_they_run() -> None:
    """Each named case is collected where it runs; the Windows cases are found statically."""
    registry = repo_registry()
    for selection in ("default", "external", "docs_release"):
        missing = sorted(
            _expected(selection) - collected_where_they_run(repo_registry(), selection)
        )
        assert not missing, (
            f"named cases that the {selection} selection does not collect: {missing}"
        )
    for case in sorted(_expected("windows")):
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
    for selection in ("default", "external", "docs_release"):
        found = collected_where_they_run(repo_registry(), selection)
        expected = _expected(selection)
        assert found == expected, (
            f"{selection}: collected but not registered: {sorted(found - expected)}; "
            f"registered but not collected: {sorted(expected - found)}"
        )
    assert windows_cases() == _expected("windows")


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
    jobs = [collected(selection) for selection in ("default", "external", "docs_release")]
    orphans = orphan_cases(collected_everything(), [*jobs, windows_cases()])
    assert not orphans, f"cases that no job runs: {orphans}"


def test_an_external_case_in_a_module_the_install_job_does_not_name_is_an_orphan() -> None:
    """A case another module marks ``external`` runs in neither the default nor the install job."""
    stray = "tests/docs/test_docs_commands.py::test_marked_external_in_another_module"
    jobs = [collected(selection) for selection in ("default", "external", "docs_release")]
    assert orphan_cases({*collected_everything(), stray}, [*jobs, windows_cases()]) == [stray]
    for selection in ("default", "external", "docs_release"):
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


def test_the_installer_behaviour_entries_state_the_behaviour() -> None:
    """Every ``installer-behaviour`` entry carries a note that says what the item states."""
    entries = [entry for entry in repo_registry().entries if entry.reason == "installer-behaviour"]
    assert entries
    for entry in entries:
        assert len(entry.note.split()) >= 4, f"{entry.key}: the note does not state the behaviour"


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
