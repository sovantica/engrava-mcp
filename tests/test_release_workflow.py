"""Structure of the GitHub Release workflow and of its call from ``release.yml``.

The workflow is a thin wrapper around ``scripts/release_notes.py``, which carries every
refusal (see ``test_release_notes.py``). What stays here is what only the workflow files can
get wrong: the triggers, what the Release job waits for, who may write, and which actions run.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"

#: Owners whose actions the workflows may use: GitHub's own, as in the engrava library.
ALLOWED_ACTION_OWNERS = {"actions", "pypa"}


def _load(name: str) -> dict[str, Any]:
    document = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    # YAML 1.1 reads the key `on` as the boolean True
    if "on" not in document:
        document["on"] = document.pop(True)
    return document


def _steps(name: str) -> list[dict[str, Any]]:
    steps = _load(name)["jobs"]["release"]["steps"]
    assert isinstance(steps, list)
    return steps


def test_release_workflow_has_the_two_triggers_with_a_tag_input() -> None:
    triggers = _load("github-release.yml")["on"]
    assert set(triggers) == {"workflow_call", "workflow_dispatch"}
    for trigger in ("workflow_call", "workflow_dispatch"):
        tag = triggers[trigger]["inputs"]["tag"]
        assert tag["required"] is True
        assert tag["type"] == "string"
    assert set(triggers["workflow_call"]["secrets"]) == {
        "ENGRAVA_RELEASE_APP_PRIVATE_KEY",
        "PUBLISH_DENYLIST",
    }


def test_release_workflow_cannot_write_without_the_app_token() -> None:
    workflow = _load("github-release.yml")
    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in workflow["jobs"]["release"]
    token_steps = [
        step
        for step in _steps("github-release.yml")
        if "create-github-app-token" in step.get("uses", "")
    ]
    assert len(token_steps) == 1
    assert "app-id" not in token_steps[0]["with"]
    assert token_steps[0]["with"]["client-id"] == "${{ vars.ENGRAVA_RELEASE_APP_CLIENT_ID }}"
    assert token_steps[0]["with"]["private-key"] == "${{ secrets.ENGRAVA_RELEASE_APP_PRIVATE_KEY }}"


def test_the_release_is_created_by_the_script_with_the_app_token_and_the_tag_from_the_input() -> (
    None
):
    steps = _steps("github-release.yml")
    create = steps[-1]
    assert create["run"].strip() == 'python scripts/release_notes.py --tag "$TAG"'
    assert create["env"]["GH_TOKEN"] == "${{ steps.app-token.outputs.token }}"  # noqa: S105
    assert create["env"]["TAG"] == "${{ inputs.tag }}"
    assert not create.get("if")


def test_no_run_step_interpolates_an_expression_into_its_script() -> None:
    for name in ("github-release.yml", "release.yml"):
        for job in _load(name)["jobs"].values():
            for step in job.get("steps", []):
                assert "${{" not in step.get("run", ""), (name, step)


def test_the_history_is_fully_fetched_so_every_tag_and_main_can_be_seen() -> None:
    # The tag is checked against its pattern first, so the checkout is the second step.
    steps = _steps("github-release.yml")
    checkouts = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]
    assert len(checkouts) == 1
    checkout = checkouts[0]
    assert steps.index(checkout) == 1
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["ref"] == "refs/tags/${{ inputs.tag }}"
    assert checkout["with"]["persist-credentials"] is False


def test_release_yml_calls_the_workflow_after_verify_only() -> None:
    release = _load("release.yml")
    job = release["jobs"]["github-release"]
    assert job["needs"] == ["verify"]
    assert job["uses"] == "./.github/workflows/github-release.yml"
    assert job["with"] == {"tag": "${{ github.ref_name }}"}
    assert set(job["secrets"]) == {"ENGRAVA_RELEASE_APP_PRIVATE_KEY", "PUBLISH_DENYLIST"}
    for secret, value in job["secrets"].items():
        assert value == f"${{{{ secrets.{secret} }}}}"


def test_release_yml_keeps_contents_read_and_nothing_waits_for_the_release() -> None:
    release = _load("release.yml")
    assert release["permissions"] == {"contents": "read"}
    assert "permissions" not in release["jobs"]["github-release"]
    for name, job in release["jobs"].items():
        assert "github-release" not in (job.get("needs") or []), name


@pytest.mark.parametrize("name", ["release.yml", "github-release.yml"])
def test_only_github_owned_or_verified_publisher_actions_run(name: str) -> None:
    used = re.findall(
        r"^\s*-?\s*uses:\s*([^\s#]+)", (WORKFLOWS / name).read_text(encoding="utf-8"), re.MULTILINE
    )
    assert used
    for action in used:
        if action.startswith("./"):
            continue
        assert action.split("/")[0] in ALLOWED_ACTION_OWNERS, action
        assert re.search(r"@\S+", action), f"{action} names no ref"


def _check_no_skips(tmp_path: Path, attrs: str, minimum: int) -> int:
    import importlib.util

    script = Path(__file__).resolve().parent.parent / "scripts" / "check_no_skips.py"
    spec = importlib.util.spec_from_file_location("check_no_skips", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = tmp_path / "r.xml"
    report.write_text(f"<testsuites><testsuite {attrs}/></testsuites>", encoding="utf-8")
    return int(module.main(["x", str(report), str(minimum)]))


def test_the_skip_check_passes_only_when_enough_tests_ran_and_none_skipped(tmp_path: Path) -> None:
    assert _check_no_skips(tmp_path, 'tests="6" skipped="0"', 6) == 0
    assert _check_no_skips(tmp_path, 'tests="6" skipped="1"', 6) == 1
    assert _check_no_skips(tmp_path, 'tests="5" skipped="0"', 6) == 1


def test_ci_runs_the_generator_tests_with_the_pins_and_the_skip_check() -> None:
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "NODE_PINS" in ci
    assert "ENGRAVA_MCP_NOTES_NODE_DIR" in ci
    assert "-m integration" in ci
    assert "scripts/check_no_skips.py" in ci
    for tool in (
        "ruff check src/ tests/ scripts/",
        "ruff format --check src/ tests/ scripts/",
        "mypy --strict src/ scripts/",
    ):
        assert tool in ci
