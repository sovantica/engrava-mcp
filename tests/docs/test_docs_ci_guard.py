"""Guard: the jobs that run the documentation cases are real gates and cannot be bypassed.

A job that never runs, runs on some branches only, may fail without failing the workflow, or
checks a report it does not write would read as enforcement and enforce nothing. This test reads
``.github/workflows/ci.yml`` and requires the documentation jobs and steps to have the form that
makes them run on every branch the workflow covers, and the checker to expect what the registry
names.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from tests.docs.registry import REPO_ROOT, repo_registry
from tests.docs.support import bash_words, load_checker, workflow

#: The branches the workflow's two triggers must list, in this order.
TRIGGER_BRANCHES = ["main", "dev", "release/**"]

#: The jobs that run documentation cases.
GATE_JOBS = ("docs-install", "docs-installer", "docs-windows", "test", "release-notes")

#: Per job, the pytest step and the checker step the documentation adds: the step names and the
#: exact text of each ``run`` (compared as written, so a report path that bash would expand cannot
#: be replaced by one it passes literally), and the report path the pytest step writes.
STEPS: dict[str, dict[str, Any]] = {
    "test": {
        "pytest": ("Run tests", "pytest --cov --cov-fail-under=90 -q"),
        "checker": (
            "Check the documentation cases ran",
            'python scripts/check_docs_cases.py "${RUNNER_TEMP}/docs-default.xml" default',
        ),
        "env": "--junitxml=${{ runner.temp }}/docs-default.xml",
    },
    "release-notes": {
        "pytest": (
            "Run the release documentation cases",
            'pytest tests/docs -m docs_release --junitxml="${RUNNER_TEMP}/docs-release.xml"',
        ),
        "checker": (
            "Check the release documentation cases",
            'python scripts/check_docs_cases.py "${RUNNER_TEMP}/docs-release.xml" docs_release',
        ),
    },
    "docs-install": {
        "pytest": (
            "Run the install cases",
            (
                "pytest tests/docs/test_docs_install.py -m external "
                '--junitxml="${RUNNER_TEMP}/docs-install.xml"'
            ),
        ),
        "checker": (
            "Check the install cases",
            'python scripts/check_docs_cases.py "${RUNNER_TEMP}/docs-install.xml" external',
        ),
    },
    "docs-installer": {
        "pytest": (
            "Run the installer cases",
            (
                "pytest tests/docs/test_docs_installer.py -m installer "
                '--junitxml="${RUNNER_TEMP}/docs-installer.xml"'
            ),
        ),
        "checker": (
            "Check the installer cases",
            'python scripts/check_docs_cases.py "${RUNNER_TEMP}/docs-installer.xml" installer',
        ),
    },
    "docs-windows": {
        "pytest": (
            "Run the Windows case",
            "pytest tests/docs/test_docs_windows.py -m external --junitxml=windows.xml",
        ),
        "checker": (
            "Check the Windows case",
            "python scripts/check_docs_cases.py windows.xml windows",
        ),
    },
}

#: The multi-line steps the documentation adds to a bash job.
MULTILINE_STEPS = {
    "docs-install": ["Provision the pinned uv versions"],
    "docs-installer": ["Provision the pinned uv versions"],
    "release-notes": ["Install commitlint as the commitlint workflow does"],
}


def _step_of(data: dict[str, Any], job: str, name: str) -> dict[str, Any]:
    steps = [step for step in data["jobs"][job]["steps"] if step.get("name") == name]
    assert len(steps) == 1, f"{job} has {len(steps)} steps named {name!r}"
    return steps[0]


def _step(job: str, name: str) -> dict[str, Any]:
    return _step_of(workflow("ci.yml"), job, name)


def standard_shell(job: str) -> str:
    """The shell the runner of a gate job uses for ``run`` when none is named."""
    return "pwsh" if job == "docs-windows" else "bash"


def _effective_shell(data: dict[str, Any], job: str, step: dict[str, Any]) -> str | None:
    """The shell a step is told to use by its own ``shell``, its job's or the workflow's defaults.

    ``None`` means the runner's default shell, which runs the command as written.
    """
    for scope in (
        step,
        data["jobs"][job].get("defaults", {}).get("run", {}),
        data.get("defaults", {}).get("run", {}),
    ):
        if "shell" in scope:
            return str(scope["shell"])
    return None


def _index(data: dict[str, Any], job: str, name: str) -> int:
    return [step.get("name") for step in data["jobs"][job]["steps"]].index(name)


def check_trigger(data: dict[str, Any], trigger: str) -> None:
    """Require a trigger to list main, dev and release/** once each, with no filter of any kind."""
    configured = data["on"][trigger]
    branches = configured["branches"]
    assert len(branches) == len(set(branches)), f"{trigger} lists a branch twice: {branches}"
    assert set(branches) == set(TRIGGER_BRANCHES), f"{trigger} lists {branches}"
    assert set(configured) == {"branches"}, f"{trigger} carries filters: {sorted(configured)}"


def check_gate_job(data: dict[str, Any], job: str) -> None:
    """Require a job that runs documentation cases to be on the right runner and unconditional."""
    configured = data["jobs"][job]
    for key in ("if", "continue-on-error", "needs"):
        assert key not in configured, f"{job} carries {key!r}"
    expected_runner = "windows-latest" if job == "docs-windows" else "ubuntu-latest"
    assert configured["runs-on"] == expected_runner


def check_steps(data: dict[str, Any], job: str) -> None:
    """Require the pytest and checker steps of a job to have their stated form.

    A bash job's commands are compared as bash reads them (see ``bash_words``): spacing and
    equivalent quoting do not matter, whether a word expands does, and a character that bash does
    not take as a blank, a no-break space included, is part of its word. The Windows job's
    commands run in PowerShell, whose quoting and escapes differ, so they are compared as the
    literal single line the workflow must hold. A step may name its runner's standard shell and no
    other, so a template that discards the command is refused.
    """
    spec = STEPS[job]
    pytest_name, pytest_run = spec["pytest"]
    checker_name, checker_run = spec["checker"]
    pytest_step = _step_of(data, job, pytest_name)
    checker_step = _step_of(data, job, checker_name)
    for step, expected in ((pytest_step, pytest_run), (checker_step, checker_run)):
        assert "if" not in step
        assert "continue-on-error" not in step
        assert "\n" not in step["run"].strip(), f"{step['name']} is not a single command"
        shell = _effective_shell(data, job, step)
        assert shell in {None, standard_shell(job)}, (
            f"{step['name']} runs in {shell!r}, not the {standard_shell(job)} of its runner"
        )
        if job == "docs-windows":
            assert step["run"].strip() == expected, f"{step['name']} is not {expected!r}"
        else:
            assert bash_words(step["run"]) == bash_words(expected), (
                f"{step['name']} is not {expected!r}"
            )
    if "env" in spec:
        assert pytest_step["env"]["PYTEST_ADDOPTS"] == spec["env"]
    assert _index(data, job, pytest_name) < _index(data, job, checker_name)


@pytest.mark.parametrize("trigger", ["push", "pull_request"])
def test_the_triggers_list_exactly_the_branches_with_no_filter(trigger: str) -> None:
    """Both triggers cover main, dev and release/**, with no negative pattern and no path filter."""
    check_trigger(workflow("ci.yml"), trigger)
    assert not any(
        str(branch).startswith("!") for branch in workflow("ci.yml")["on"][trigger]["branches"]
    )


@pytest.mark.parametrize("job", GATE_JOBS)
def test_a_gate_job_cannot_be_skipped_or_made_to_pass(job: str) -> None:
    """A job that runs documentation cases has no ``if``, ``continue-on-error`` or ``needs``."""
    check_gate_job(workflow("ci.yml"), job)


@pytest.mark.parametrize("job", sorted(STEPS))
def test_the_pytest_and_checker_steps_have_their_stated_form(job: str) -> None:
    """The steps run the stated commands unconditionally; the checker reads pytest's report."""
    check_steps(workflow("ci.yml"), job)


@pytest.mark.parametrize(("job", "names"), sorted(MULTILINE_STEPS.items()))
def test_a_multiline_bash_step_stops_at_the_first_failure(job: str, names: list[str]) -> None:
    """Each added multi-line step of a bash job begins with ``set -euo pipefail``."""
    for name in names:
        step = _step(job, name)
        assert "\n" in step["run"].strip()
        assert step["run"].strip().splitlines()[0].strip() == "set -euo pipefail", name
        assert step.get("shell", "bash") == "bash"


def test_the_windows_job_names_the_module_that_other_platforms_deselect() -> None:
    """The job names the Windows module; the conftest filter is exercised in the isolation test."""
    run = _step("docs-windows", "Run the Windows case")["run"].split(" ")
    assert "tests/docs/test_docs_windows.py" in run


@pytest.mark.parametrize(
    "selection", ["default", "external", "docs_release", "installer", "windows"]
)
def test_the_checker_expects_the_cases_the_registry_names(selection: str) -> None:
    """The ids the checker requires for a selection are the registry's, and none is missing."""
    registry = repo_registry()
    named = {case for entry in registry.entries for case in entry.tests}
    named.update(case for guard in registry.guard_tests.values() for case in guard)
    expected = {case for case in named if registry.selection_of(case) == selection}
    raw = (REPO_ROOT / "tests" / "docs" / "registry.json").read_text(encoding="utf-8")
    import json

    assert load_checker().expected_ids(json.loads(raw), selection) == expected
    assert expected, f"the registry names no cases for {selection}"


def test_the_windows_job_names_the_powershell_its_case_runs() -> None:
    """The case runs the executable the step names, never a ``pwsh`` that ``PATH`` finds first."""
    step = _step("docs-windows", "Run the Windows case")
    named = step["env"]["ENGRAVA_DOCS_POWERSHELL"]
    assert named == "C:\\Program Files\\PowerShell\\7\\pwsh.exe"
    source = (REPO_ROOT / "tests" / "docs" / "test_docs_windows.py").read_text(encoding="utf-8")
    assert 'POWERSHELL_VARIABLE = "ENGRAVA_DOCS_POWERSHELL"' in source
    assert "shutil.which" not in source


def _report_path(run: str) -> str:
    """The report path a pytest step writes, read from its ``--junitxml=`` word."""
    found = [
        word.removeprefix("--junitxml=")
        for word, _expands in bash_words(run)
        if word.startswith("--junitxml=")
    ]
    assert len(found) == 1, f"{run!r} names {len(found)} reports"
    return found[0]


def test_the_installer_job_mirrors_the_install_job_step_for_step() -> None:
    """Checkout, Python 3.12, the dev install, the uv versions, the cases, then the checker.

    The steps are read from the parsed workflow, not matched as text: the order of the steps, the
    actions the first two use, the interpreter, the provisioning script and the environment of the
    pytest step are the install job's, and the checker reads the report the pytest step writes.
    """
    data = workflow("ci.yml")
    steps = data["jobs"]["docs-installer"]["steps"]
    assert [step.get("name") for step in steps[2:]] == [
        "Install dependencies",
        "Provision the pinned uv versions",
        "Run the installer cases",
        "Check the installer cases",
    ]
    assert str(steps[0]["uses"]).startswith("actions/checkout@")
    assert str(steps[1]["uses"]).startswith("actions/setup-python@")
    assert str(steps[1]["with"]["python-version"]) == "3.12"
    assert steps[1]["with"] == data["jobs"]["docs-install"]["steps"][1]["with"]
    for name in ("Install dependencies", "Provision the pinned uv versions"):
        installer = _step_of(data, "docs-installer", name)
        assert installer["run"] == _step_of(data, "docs-install", name)["run"], name
    installer_cases = _step_of(data, "docs-installer", "Run the installer cases")
    install_cases = _step_of(data, "docs-install", "Run the install cases")
    assert installer_cases["env"] == install_cases["env"]
    checker = _step_of(data, "docs-installer", "Check the installer cases")
    words = [word for word, _expands in bash_words(checker["run"])]
    assert words[2] == _report_path(installer_cases["run"]), "the checker reads another report"
    assert words[3:] == ["installer"]


def test_the_release_job_names_the_directory_of_its_node_before_the_cases_run() -> None:
    """The release cases resolve Node from ``ENGRAVA_DOCS_NODE_DIR``, which a step exports."""
    naming = _step("release-notes", "Name the directory of the job's Node")
    assert "if" not in naming
    assert "continue-on-error" not in naming
    assert naming["run"] == (
        'echo "ENGRAVA_DOCS_NODE_DIR=$(dirname "$(command -v node)")" >> "$GITHUB_ENV"'
    )
    data = workflow("ci.yml")
    assert _index(data, "release-notes", naming["name"]) < _index(
        data, "release-notes", "Run the release documentation cases"
    )


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        ("pytest --cov -q", "pytest  --cov   -q", True),
        ('python c.py "${RUNNER_TEMP}/a.xml" x', "python c.py ${RUNNER_TEMP}/a.xml x", True),
        ('python c.py "${RUNNER_TEMP}/a.xml" x', "python c.py '${RUNNER_TEMP}/a.xml' x", False),
        ("python c.py 'a b'", 'python c.py "a b"', True),
        ("python c.py a\\ b", "python c.py 'a b'", True),
        ("python c.py a b", "python c.py 'a b'", False),
        ("python c.py \\$HOME", "python c.py $HOME", False),
        ("pytest\u00a0--cov", "pytest --cov", False),
        ("pytest\t--cov", "pytest --cov", True),
    ],
)
def test_commands_compare_as_bash_reads_them(left: str, right: str, same: bool) -> None:
    """Spacing and equivalent quoting compare equal; whether the shell expands a word does not."""
    assert (bash_words(left) == bash_words(right)) is same
    assert bash_words("python c.py '${RUNNER_TEMP}/a.xml'")[-1] == ("${RUNNER_TEMP}/a.xml", False)
    assert bash_words('python c.py "${RUNNER_TEMP}/a.xml"')[-1] == ("${RUNNER_TEMP}/a.xml", True)


def test_a_custom_shell_is_found_wherever_the_workflow_sets_it() -> None:
    """A shell template on the step, the job or the workflow is a shell that is not the default."""
    plain = {"jobs": {"test": {"steps": []}}}
    assert _effective_shell(plain, "test", {"run": "pytest"}) is None
    assert (
        _effective_shell(plain, "test", {"run": "pytest", "shell": "bash -c true {0}"})
        == "bash -c true {0}"
    )
    job_level = {
        "jobs": {"test": {"defaults": {"run": {"shell": "bash -c true {0}"}}, "steps": []}}
    }
    assert _effective_shell(job_level, "test", {"run": "pytest"}) == "bash -c true {0}"
    workflow_level = {"defaults": {"run": {"shell": "pwsh"}}, "jobs": {"test": {"steps": []}}}
    assert _effective_shell(workflow_level, "test", {"run": "pytest"}) == "pwsh"


def _changed(change: Any) -> dict[str, Any]:  # noqa: ANN401 - a function of the workflow data
    data = copy.deepcopy(workflow("ci.yml"))
    change(data)
    return data


def _set_run(job: str, name: str, run: str) -> Any:  # noqa: ANN401
    def change(data: dict[str, Any]) -> None:
        _step_of(data, job, name)["run"] = run

    return change


def _set_shell(job: str, name: str, shell: str) -> Any:  # noqa: ANN401
    def change(data: dict[str, Any]) -> None:
        _step_of(data, job, name)["shell"] = shell

    return change


@pytest.mark.parametrize(
    ("job", "step_name", "run"),
    [
        ("test", "Run tests", "pytest\u00a0--cov --cov-fail-under=90 -q"),
        ("test", "Run tests", "pytest --cov --cov-fail-under=90 -q\u00a0"),
        (
            "docs-windows",
            "Run the Windows case",
            "p\\ytest tests/docs/test_docs_windows.py -m external --junitxml=windows.xml",
        ),
        (
            "docs-windows",
            "Run the Windows case",
            "pytest  tests/docs/test_docs_windows.py -m external --junitxml=windows.xml",
        ),
        (
            "docs-windows",
            "Check the Windows case",
            "python scripts/check_docs_cases.py 'windows.xml' windows",
        ),
    ],
)
def test_a_command_the_runner_cannot_run_as_written_is_refused(
    job: str, step_name: str, run: str
) -> None:
    """A no-break space is not a blank to bash, and PowerShell reads quotes and escapes its way."""
    data = _changed(_set_run(job, step_name, run))
    with pytest.raises(AssertionError):
        check_steps(data, job)
    check_steps(workflow("ci.yml"), job)


@pytest.mark.parametrize(
    ("job", "step_name", "shell", "accepted"),
    [
        ("test", "Run tests", "bash", True),
        ("test", "Check the documentation cases ran", "bash", True),
        ("docs-windows", "Run the Windows case", "pwsh", True),
        ("docs-windows", "Check the Windows case", "pwsh", True),
        ("test", "Run tests", "bash -c true {0}", False),
        ("test", "Run tests", "pwsh", False),
        ("docs-windows", "Run the Windows case", "bash", False),
        ("docs-windows", "Run the Windows case", "pwsh -c true {0}", False),
        ("docs-windows", "Run the Windows case", "cmd", False),
    ],
)
def test_a_step_may_name_the_standard_shell_of_its_runner_and_no_other(
    job: str,
    step_name: str,
    shell: str,
    accepted: bool,
) -> None:
    """The standard shell is the same as none; a template or another shell can drop the command."""
    data = _changed(_set_shell(job, step_name, shell))
    if accepted:
        check_steps(data, job)
    else:
        with pytest.raises(AssertionError, match="not the"):
            check_steps(data, job)


@pytest.mark.parametrize("trigger", ["push", "pull_request"])
def test_the_trigger_branches_are_compared_as_a_set_without_a_duplicate(trigger: str) -> None:
    """Reordering the three branches changes nothing; a duplicate, a missing or extra one does."""

    def set_branches(branches: list[str]) -> Any:  # noqa: ANN401
        def change(data: dict[str, Any]) -> None:
            data["on"][trigger]["branches"] = branches

        return change

    for reordered in (["dev", "main", "release/**"], ["release/**", "main", "dev"]):
        check_trigger(_changed(set_branches(reordered)), trigger)
    for bad in (
        ["main", "dev", "dev"],
        ["main", "dev"],
        ["main", "dev", "release/**", "extra"],
        ["main", "dev", "!release/**"],
    ):
        with pytest.raises(AssertionError):
            check_trigger(_changed(set_branches(bad)), trigger)
