"""Bindings for the branch names the contributor documents give as examples.

An example branch name has to be one the branch-name guard accepts: its pattern and its length
limit are read from the guard's workflow, git must accept it as a ref name, and it must be a
work branch of the form ``<type>/<kebab-description>``. In the table of ``BRANCHING.md`` the
branch prefix and the commit subject's type must also match the row's ``Type`` cell, so a row
whose cells were swapped fails.
"""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest
import yaml

from tests.docs.harness import hermetic_env, resolve_system_tool
from tests.docs.registry import REPO_ROOT, example
from tests.docs.support import assert_column, assert_same_row

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

#: The commit type and the branch prefix a row's ``Type`` cell stands for.
TYPE_MAP = {
    "Feature": ("feature", "feat"),
    "Bug fix": ("fix", "fix"),
    "Docs": ("docs", "docs"),
    "Chore": ("chore", "chore"),
}

_KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _guard() -> tuple[re.Pattern[str], int]:
    """Read the branch-name guard's work-branch pattern and its length limit from its workflow."""
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "branch-name-guard.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["check"]["steps"]
    script = next(step["run"] for step in steps if step.get("name") == "Validate shape")
    pattern = re.search(r"KEBAB='([^']+)'", script)
    limit = re.search(r"\$\{#BRANCH\} -gt (\d+)", script)
    assert pattern is not None, "the guard has no KEBAB pattern"
    assert limit is not None, "the guard has no length limit"
    return re.compile(pattern[1]), int(limit[1])


def _check_branch(name: str, tmp_path: Path) -> None:
    """Assert a branch name passes both checks of the guard, git, and the work-branch form."""
    pattern, limit = _guard()
    assert pattern.match(name), (
        f"the branch-name guard refuses {name!r} (pattern {pattern.pattern})"
    )
    assert len(name) <= limit, f"{name!r} is {len(name)} characters, the guard allows {limit}"
    git = resolve_system_tool("git")
    checked = subprocess.run(  # noqa: S603
        [git, "check-ref-format", "--branch", name],
        cwd=tmp_path,
        env=hermetic_env(tmp_path / "home"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert checked.returncode == 0, f"git refuses {name!r}: {checked.stderr}"
    branch_type, _, description = name.partition("/")
    assert branch_type
    assert _KEBAB.match(description), f"{name!r}: the description is not nonempty kebab segments"


@pytest.mark.parametrize(
    "ref", ["CB.branch.1", "CB.branch.2", "B.branch.1", "B.branch.2", "B.branch.3", "B.branch.4"]
)
def test_the_example_branch_name_is_one_the_guard_accepts(ref: str, tmp_path: Path) -> None:
    """Each documented branch name passes the guard's pattern and length and git's ref check."""
    found = example(ref)
    assert found.text == found.entry.approved
    _check_branch(found.text, tmp_path)


#: Per row of the BRANCHING example table: the cell of its type, its branch and its commit subject.
ROWS = {
    1: ("B.type.1", "B.branch.1", "B.subject.1"),
    2: ("B.type.2", "B.branch.2", "B.subject.2"),
    3: ("B.type.3", "B.branch.3", "B.subject.3"),
    4: ("B.type.4", "B.branch.4", "B.subject.4"),
}


@pytest.mark.parametrize("row", [1, 2, 3, 4])
def test_the_branch_and_the_subject_match_the_type_of_their_row(row: int) -> None:
    """In the BRANCHING example table the prefix and the subject type are the row's type."""
    headers = [example("B.h1"), example("B.h2"), example("B.h3")]
    assert [found.text for found in headers] == ["Type", "Branch", "Conventional Commit subject"]
    assert [found.entry.approved for found in headers] == [found.text for found in headers]
    type_ref, branch_ref, subject_ref = ROWS[row]
    row_type = example(type_ref)
    assert row_type.text == row_type.entry.approved
    prefix, commit_type = TYPE_MAP[row_type.text]
    branch = example(branch_ref).text
    subject = example(subject_ref).text
    assert branch.split("/", 1)[0] == prefix
    found = re.match(r"^(?P<type>[a-z]+)(\([a-z-]+\))?!?: ", subject)
    assert found is not None, f"{subject!r} is not a Conventional Commits header"
    assert found["type"] == commit_type
    for ref in ROWS[row]:
        assert f"/r{row + 1}c" in example(ref).item.key


def test_the_check_refuses_a_dot_and_a_double_hyphen(tmp_path: Path) -> None:
    """The checks can fail: a dot is refused by the guard, a double hyphen by the kebab form."""
    pattern, _limit = _guard()
    assert pattern.match("chore/bump-ruff-to-0-8")
    assert not pattern.match("chore/bump-ruff-to-0.8")
    with pytest.raises(AssertionError, match="nonempty kebab segments"):
        _check_branch("fix/empty--config-warning", tmp_path)


def test_the_contributing_table_labels_the_row_that_gives_the_branch_examples() -> None:
    """Branch and Role head their columns, and the examples stand in the work-branch row."""
    headers = [example("CB.h1"), example("CB.h2")]
    assert [found.text for found in headers] == ["Branch", "Role"]
    assert [found.entry.approved for found in headers] == ["Branch", "Role"]
    label = example("CB.label")
    assert label.text == label.entry.approved == "`<type>/<kebab-description>`"
    assert_column(1, "CB.h1", "CB.label")
    assert_column(2, "CB.h2", "CB.branch.1", "CB.branch.2")
    assert_same_row("CB.label", "CB.branch.1", "CB.branch.2")
