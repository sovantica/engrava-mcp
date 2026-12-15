"""The report checker accepts a report only when each registered case ran once and passed.

It also compares the references each case read, as the report records them, with the registry's
claims, and ``bind`` rewrites the registry's claims from such reports.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from tests.docs.bind import bound
from tests.docs.bind import main as bind_main
from tests.docs.census import digest_of
from tests.docs.harness import hermetic_env
from tests.docs.registry import REPO_ROOT, Entry, Registry, check_census, repo_registry
from tests.docs.support import load_checker

if TYPE_CHECKING:
    from pathlib import Path

CASES = {
    "tests/docs/test_docs_install.py::test_a[uv-floor]",
    "tests/docs/test_docs_install.py::test_a[uv-newest]",
}


def _report(
    tmp_path: Path, cases: list[tuple[str, str]], refs: dict[str, str] | None = None
) -> Path:
    """Write a JUnit report from case ids and outcomes (pass, skip, fail or error).

    ``refs`` gives, for a case, the ``docs_refs`` property its testcase element carries.
    """
    elements = []
    for identifier, outcome in cases:
        module, _, name = identifier.partition("::")
        classname = module.removesuffix(".py").replace("/", ".")
        child = {
            "pass": "",
            "skip": "<skipped/>",
            "fail": "<failure/>",
            "error": "<error/>",
        }[outcome]
        if refs and identifier in refs:
            child += (
                f'<properties><property name="docs_refs" value="{refs[identifier]}"/></properties>'
            )
        elements.append(f'<testcase classname="{classname}" name="{name}">{child}</testcase>')
    path = tmp_path / "report.xml"
    path.write_text(f"<testsuites><testsuite>{''.join(elements)}</testsuite></testsuites>")
    return path


def _problems(
    tmp_path: Path,
    cases: list[tuple[str, str]],
    selection: str = "external",
    *,
    refs: dict[str, str] | None = None,
    claims: dict[str, set[str]] | None = None,
) -> list[str]:
    checker = load_checker()
    report = checker.read_report(_report(tmp_path, cases, refs))
    return list(checker.check(report, set(CASES), selection, claims))


def test_a_report_with_every_case_once_and_passing_has_no_problem(tmp_path: Path) -> None:
    """The accepted shape: one passing testcase per registered case."""
    assert _problems(tmp_path, [(case, "pass") for case in sorted(CASES)]) == []


def test_a_case_reported_twice_is_a_problem_even_when_both_pass(tmp_path: Path) -> None:
    """A duplicated testcase cannot stand in for a case that did not run."""
    first = min(CASES)
    cases = [(case, "pass") for case in sorted(CASES)] + [(first, "pass")]
    assert _problems(tmp_path, cases) == [f"reported 2 times, once is required: {first}"]


def test_a_duplicate_hides_neither_a_skip_nor_a_missing_case(tmp_path: Path) -> None:
    """Two results for one case and none for the other leave the other missing."""
    first, second = sorted(CASES)
    problems = _problems(tmp_path, [(first, "pass"), (first, "pass")])
    assert f"missing from the report: {second}" in problems
    assert f"reported 2 times, once is required: {first}" in problems


@pytest.mark.parametrize("outcome", ["skip", "fail", "error"])
def test_a_case_that_did_not_pass_is_a_problem(tmp_path: Path, outcome: str) -> None:
    """A skipped, failed or errored case is not a pass."""
    first, second = sorted(CASES)
    problems = _problems(tmp_path, [(first, outcome), (second, "pass")])
    assert problems == [f"did not pass: {first}"]


@pytest.mark.parametrize("selection", ["external", "installer", "docs_release", "windows"])
def test_an_unregistered_case_is_a_problem_in_an_exact_selection_only(
    tmp_path: Path, selection: str
) -> None:
    """The install, installer, release and Windows selections hold exactly the registered cases."""
    extra = "tests/docs/test_docs_install.py::test_b"
    cases = [(case, "pass") for case in sorted(CASES)] + [(extra, "pass")]
    assert _problems(tmp_path, cases, selection) == [f"not in the registry: {extra}"]
    assert _problems(tmp_path, cases, "default") == []


def test_a_test_class_is_part_of_the_case_id() -> None:
    """The JUnit class name maps back to ``module::Class::name``."""
    checker = load_checker()
    assert (
        checker.case_id("tests.docs.test_docs_census", "test_x")
        == "tests/docs/test_docs_census.py::test_x"
    )
    assert (
        checker.case_id("tests.docs.test_docs_census.TestK", "test_x")
        == "tests/docs/test_docs_census.py::TestK::test_x"
    )


FIRST, SECOND = sorted(CASES)


def _token(ref: str) -> str:
    """The ``reference=key`` token of a read of the synthetic entry with this reference."""
    return f"{ref}=span|X.md|1|body/b1/{ref}"


def test_the_entries_a_case_read_must_be_the_ones_the_registry_names(tmp_path: Path) -> None:
    """Read and named agree: no problem. Either side alone is a problem, naming the case."""
    cases = [(case, "pass") for case in sorted(CASES)]
    claims = {FIRST: {_token("I1"), _token("I2")}, SECOND: {_token("I1")}}
    read = {FIRST: f"{_token('I2')} {_token('I1')}", SECOND: _token("I1")}
    assert _problems(tmp_path, cases, refs=read, claims=claims) == []
    other = {**read, SECOND: f"{_token('I1')} {_token('I5')}"}
    unnamed = _problems(tmp_path, cases, refs=other, claims=claims)
    assert unnamed == [
        (
            f"references read differ from the registry: {SECOND}: "
            f"read and not named [{_token('I5')!r}], named and not read []"
        )
    ]
    unread = _problems(tmp_path, cases, refs={**read, FIRST: _token("I1")}, claims=claims)
    assert unread == [
        (
            f"references read differ from the registry: {FIRST}: "
            f"read and not named [], named and not read [{_token('I2')!r}]"
        )
    ]


def test_a_reference_resolved_to_another_item_than_the_registrys_is_a_problem(
    tmp_path: Path,
) -> None:
    """The report records the structural key, so the same reference on another item differs."""
    cases = [(case, "pass") for case in sorted(CASES)]
    claims = {FIRST: {_token("I1")}, SECOND: set()}
    moved = "I1=span|README.md|1|body/b5/k5"
    problems = _problems(tmp_path, cases, refs={FIRST: moved}, claims=claims)
    assert problems == [
        (
            f"references read differ from the registry: {FIRST}: "
            f"read and not named [{moved!r}], named and not read [{_token('I1')!r}]"
        )
    ]


def test_a_case_with_no_property_read_nothing(tmp_path: Path) -> None:
    """A report without the property (an old report, a case that read none) is read as none read."""
    cases = [(case, "pass") for case in sorted(CASES)]
    assert _problems(tmp_path, cases) == []
    problems = _problems(tmp_path, cases, claims={FIRST: {_token("I1")}})
    assert problems == [
        (
            f"references read differ from the registry: {FIRST}: "
            f"read and not named [], named and not read [{_token('I1')!r}]"
        )
    ]


def test_a_case_outside_the_registry_that_reads_a_reference_is_a_problem_in_every_selection(
    tmp_path: Path,
) -> None:
    """The comparison covers every case of the report, not only the registered ones."""
    other = "tests/test_readme_claims.py::test_x"
    cases = [(case, "pass") for case in sorted(CASES)] + [(other, "pass")]
    problems = _problems(tmp_path, cases, "default", refs={other: _token("I1")})
    assert problems == [
        (
            f"references read differ from the registry: {other}: "
            f"read and not named [{_token('I1')!r}], named and not read []"
        )
    ]


def test_a_case_that_did_not_pass_is_not_compared_for_what_it_read(tmp_path: Path) -> None:
    """A failed case may have stopped early: it is reported as failed, its reads are not judged."""
    cases = [(FIRST, "fail"), (SECOND, "pass")]
    claims = {FIRST: {_token("I1")}, SECOND: {_token("I1")}}
    problems = _problems(tmp_path, cases, refs={SECOND: _token("I1")}, claims=claims)
    assert problems == [f"did not pass: {FIRST}"]


READER = """\
from tests.docs.registry import example


def _through_a_helper(ref):
    return example(ref).text


def _builds_a_fixture(ref):
    return example(ref, incidental=True).text


def test_reads_in_the_body_and_through_a_helper():
    example("R10.c1")
    _through_a_helper("I2")


def test_reads_only_to_build_a_fixture():
    _builds_a_fixture("I17.span")


def test_reads_nothing():
    pass
"""


def _run_reader(tmp_path: Path) -> Path:
    """Run the reader module in a child pytest with the recorder and return its report."""
    module = tmp_path / "test_reader.py"
    module.write_text(READER, encoding="utf-8")
    report = tmp_path / "report.xml"
    env = hermetic_env(tmp_path / "home", {"PYTHONPATH": str(REPO_ROOT)})
    ran = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tests.docs.recording",
            "-p",
            "no:cacheprovider",
            "-q",
            f"--junitxml={report}",
            str(module),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return report


def test_the_recorder_reports_what_a_case_reads_through_helpers_and_apart_what_it_builds(
    tmp_path: Path,
) -> None:
    """Reads are credited with the key they resolved to; fixture reads are reported apart."""
    report = _run_reader(tmp_path)
    credited = load_checker().read_report(report).refs
    keys = {entry.ref: entry.key for entry in repo_registry().entries if entry.ref}
    token = {ref: f"{ref}={keys[ref]}" for ref in ("R10.c1", "I2", "I17.span")}
    assert credited["test_reader::test_reads_in_the_body_and_through_a_helper"] == [
        frozenset({token["R10.c1"], token["I2"]})
    ]
    assert credited["test_reader::test_reads_only_to_build_a_fixture"] == [frozenset()]
    assert credited["test_reader::test_reads_nothing"] == [frozenset()]
    properties = {
        case.get("name"): {p.get("name"): p.get("value") for p in case.iter("property")}
        for case in ET.fromstring(report.read_text(encoding="utf-8")).iter("testcase")  # noqa: S314
    }
    assert properties["test_reads_only_to_build_a_fixture"] == {
        "docs_incidental": token["I17.span"]
    }


def test_two_entries_with_one_reference_are_refused(tmp_path: Path) -> None:
    """A reference that names two entries would credit one occurrence with testing the other."""
    registry = repo_registry()
    original = next(entry for entry in registry.entries if entry.ref == "R10.c1")
    copy = replace(original, key="span|README.md|1|body/b5/k5")
    doubled = replace(registry, entries=[copy, *registry.entries])
    assert doubled.duplicate_refs() == {"R10.c1": [copy.key, original.key]}
    with pytest.raises(AssertionError, match="names more than one entry"):
        doubled.by_ref()
    assert not [f for f in check_census({}, registry) if f.code == "duplicate ref"]
    failures = [f for f in check_census({}, doubled) if f.code == "duplicate ref"]
    assert [f.key for f in failures] == [f"{copy.key}, {original.key}"]
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(doubled.dumps(), encoding="utf-8")
    checker = load_checker()
    report = _report(tmp_path, [(FIRST, "pass")])
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        status = checker.main(
            ["check_docs_cases.py", str(report), "external"], registry_path=registry_file
        )
    assert status == 1
    assert "names more than one registry entry" in stderr.getvalue()


def _entry(ref: str, tests: tuple[str, ...] = (), disposition: str = "TESTED") -> Entry:
    return Entry(f"span|X.md|1|body/b1/{ref}", digest_of(ref), disposition, ref=ref, tests=tests)


MODULE = "tests/docs/test_docs_census.py"
WINDOWS = "tests/docs/test_docs_windows.py::test_w"
CASE_A, CASE_B, CASE_C, CASE_F = (
    f"{MODULE}::test_a",
    f"{MODULE}::test_b[x]",
    f"{MODULE}::test_c",
    f"{MODULE}::test_f",
)


def _registry() -> Registry:
    return Registry(
        entries=[
            _entry("R1", (CASE_A, CASE_F, WINDOWS)),
            _entry("R2", (CASE_B,)),
            _entry("E1", (), "EXEMPT"),
        ],
        module_selection={"tests/docs/test_docs_windows.py": "windows"},
        guard_tests={"windows": [WINDOWS]},
    )


def _collect(registry: Registry, selection: str) -> frozenset[str]:
    """The cases the default selection collects in these tests; the others collect none."""
    del registry
    return frozenset({CASE_A, CASE_B, CASE_C, CASE_F}) if selection == "default" else frozenset()


def _report_of(tmp_path: Path, cases: list[tuple[str, str]], refs: dict[str, str]) -> object:
    return load_checker().read_report(_report(tmp_path, cases, refs))


def test_bind_takes_each_entrys_cases_from_the_reports_of_the_selections_they_cover(
    tmp_path: Path,
) -> None:
    """The default run's claims are replaced; the Windows claims and a failed case's stay."""
    report = _report_of(
        tmp_path,
        [(CASE_A, "pass"), (CASE_B, "pass"), (CASE_C, "pass"), (CASE_F, "fail")],
        {
            CASE_A: _token("R2"),
            CASE_B: f"{_token('R1')} {_token('R2')} {_token('E1')}",
            CASE_F: _token("R2"),
        },
    )
    rebound, errors = bound(_registry(), [report], _collect)
    assert errors == []
    assert {entry.ref: entry.tests for entry in rebound.entries} == {
        "R1": (CASE_B, CASE_F, WINDOWS),
        "R2": (CASE_A, CASE_B),
        "E1": (CASE_B,),
    }
    assert rebound.guard_tests == {
        "windows": [WINDOWS],
        "default": [CASE_A, CASE_B, CASE_C, CASE_F],
    }


def test_bind_refuses_a_report_that_is_not_the_whole_selection_and_writes_nothing(
    tmp_path: Path,
) -> None:
    """A case missing from the report, one that is not collected, one twice, all refuse."""
    read = {CASE_A: _token("R2"), CASE_B: f"{_token('R1')} {_token('R2')}"}
    complete = [(CASE_A, "pass"), (CASE_B, "pass"), (CASE_C, "pass"), (CASE_F, "pass")]
    assert bound(_registry(), [_report_of(tmp_path, complete, read)], _collect)[1] == []
    missing = _report_of(tmp_path, complete[:3], read)
    assert bound(_registry(), [missing], _collect)[1] == [
        f"the default selection collects {CASE_F}, which no report holds"
    ]
    extra = f"{MODULE}::test_not_collected"
    unknown = _report_of(tmp_path, [*complete, (extra, "pass")], read)
    assert bound(_registry(), [unknown], _collect)[1] == [
        f"a report holds {extra}, which the default selection does not collect"
    ]
    twice = _report_of(tmp_path, [*complete, (CASE_C, "pass")], read)
    assert bound(_registry(), [twice], _collect)[1] == [
        f"{CASE_C} is reported 2 times, once is required"
    ]
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(_registry().dumps(), encoding="utf-8")
    before = registry_file.read_text(encoding="utf-8")
    report_file = _report(tmp_path, complete[:3], read)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        status = bind_main(["bind", str(report_file)], path=registry_file, collect=_collect)
    assert status == 1
    assert "nothing was written" in stderr.getvalue()
    assert registry_file.read_text(encoding="utf-8") == before


def test_bind_refuses_an_entry_that_is_not_the_registrys_and_a_tested_entry_nobody_reads(
    tmp_path: Path,
) -> None:
    """A read of an unknown reference or of another key, and an unbound TESTED entry, are errors."""
    complete = [(CASE_A, "pass"), (CASE_B, "pass"), (CASE_C, "pass"), (CASE_F, "pass")]
    read = {
        CASE_A: "R9=span|X.md|1|body/b1/R9",
        CASE_B: f"R1=span|elsewhere|1|body/b1/R1 {_token('R2')}",
        CASE_C: _token("R1"),
    }
    errors = bound(_registry(), [_report_of(tmp_path, complete, read)], _collect)[1]
    assert f"{CASE_A} read 'R9', which no registry entry has" in errors
    assert f"{CASE_B} resolved 'R1' to span|elsewhere|1|body/b1/R1, the registry has " in "".join(
        errors
    )
    unread = bound(
        _registry(),
        [_report_of(tmp_path, complete, {CASE_A: _token("R1")})],
        _collect,
    )[1]
    assert unread == ["no case reads R2: span|X.md|1|body/b1/R2"]


def test_bind_refuses_a_registered_case_that_a_run_no_longer_collects_unless_it_is_named(
    tmp_path: Path,
) -> None:
    """A guard missing from both the collection and the report is not dropped without being said."""
    read = {CASE_A: _token("R2"), CASE_B: f"{_token('R1')} {_token('R2')}"}
    registry = _registry()
    registry = replace(registry, guard_tests={**registry.guard_tests, "default": [CASE_C]})
    present = [(CASE_A, "pass"), (CASE_B, "pass"), (CASE_F, "pass")]
    report = _report_of(tmp_path, present, read)

    def collect(_registry: Registry, selection: str) -> frozenset[str]:
        return frozenset({CASE_A, CASE_B, CASE_F}) if selection == "default" else frozenset()

    _rebound, errors = bound(registry, [report], collect)
    assert errors == [
        (
            f"{CASE_C} is registered for the default selection and is no longer collected; "
            "name it with --removed if its removal is intended"
        )
    ]
    rebound, intended = bound(registry, [report], collect, removed=[CASE_C])
    assert intended == []
    assert CASE_C not in rebound.guard_tests["default"]
    _again, still = bound(registry, [report], collect, removed=[CASE_A])
    assert still[-1] == f"{CASE_A} is named as removed but the default selection still collects it"
