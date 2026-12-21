"""Where the publish gate sits in the release workflows and in CI.

A release cannot be rehearsed, so these tests carry the weight. They do three things:

* read the three workflow files (``release.yml``, ``github-release.yml``, ``ci.yml``) and
  assert the job graph, the order of the steps, what each step may carry and where the
  secret is named;
* run the inline steps that guard the publish path as shell, against temporary
  repositories, the way the runner runs them;
* change the workflow text in small ways and require the intended assertion to fail, after
  a baseline in which none does.

Every term is invented (see ``_publish_denylist_support``).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest

from tests._publish_denylist_support import (
    DENYLIST,
    ENV_NAME,
    REPO_ROOT,
    SCRIPT_PATH,
    SCRIPT_RELATIVE,
    SINGLE_TERM,
    assert_no_term,
    clean_environment,
    clean_repo,
    commit,
    git,
    load_module,
    run_gate,
    write_tracked,
)
from tests._shell_command import INTERPRETERS, script_argv
from tests._workflow_yaml import load_workflow_text

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

WORKFLOWS = REPO_ROOT / ".github" / "workflows"
RELEASE = "release.yml"
GITHUB_RELEASE = "github-release.yml"
CI = "ci.yml"
SECRET_REFERENCE = "${{ secrets.PUBLISH_DENYLIST }}"  # noqa: S105
FORWARD_OPTION = "--pass-denylist"
STEP_KEYS = {"name", "env", "run"}
BUILD_MARKERS = ("python -m build", "pip install -e", "pip install --upgrade build")
SHELL = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]

#: The chain of ``release.yml``: every job, with exactly the jobs it waits for.
EDGES: dict[str, list[str]] = {
    "guard": [],
    "denylist": ["guard"],
    "build": ["denylist", "guard"],
    "pypi-publish": ["build"],
    "verify": ["pypi-publish"],
    "registry-publish": ["verify"],
    "github-release": ["verify"],
}

#: Every place where a workflow can reach a secret, as (workflow, job, step, path, text): the
#: workflow, the job and the step it is in (empty when it is not in one), the path of the key
#: below that, and the text found there. A step is named by its index in the job and its name
#: (``3:Build distributions``), so two steps with one name are two places. For a key that is
#: named ``secrets`` the text is the key.
APP_KEY_EXPRESSION = "${{ secrets.ENGRAVA_RELEASE_APP_PRIVATE_KEY }}"
DNS_KEY_EXPRESSION = "${{ secrets.MCP_DNS_PRIVATE_KEY }}"
SECRET_PLACES = {
    # the denylist itself: the scan steps and the two build commands, and the call that passes it on
    (RELEASE, "denylist", "1:Scan the tree and the history", f"env.{ENV_NAME}", SECRET_REFERENCE),
    (RELEASE, "build", "2:Install build backend", f"env.{ENV_NAME}", SECRET_REFERENCE),
    (RELEASE, "build", "3:Build distributions", f"env.{ENV_NAME}", SECRET_REFERENCE),
    (RELEASE, "github-release", "", "secrets", "secrets"),
    (RELEASE, "github-release", "", f"secrets.{ENV_NAME}", SECRET_REFERENCE),
    (GITHUB_RELEASE, "", "", "on.workflow_call.secrets", "secrets"),
    (
        GITHUB_RELEASE,
        "release",
        "3:Scan the tree and the history for private names",
        f"env.{ENV_NAME}",
        SECRET_REFERENCE,
    ),
    (
        CI,
        "private-name-scan",
        "1:Scan the tracked tree for private names",
        f"env.{ENV_NAME}",
        SECRET_REFERENCE,
    ),
    # what the release already used before the gate: the app key and the registry login key
    (RELEASE, "github-release", "", "secrets.ENGRAVA_RELEASE_APP_PRIVATE_KEY", APP_KEY_EXPRESSION),
    (
        RELEASE,
        "registry-publish",
        "2:Authenticate to MCP Registry (DNS)",
        "env.MCP_DNS_PRIVATE_KEY",
        DNS_KEY_EXPRESSION,
    ),
    (
        GITHUB_RELEASE,
        "release",
        "7:Generate release app token",
        "with.private-key",
        APP_KEY_EXPRESSION,
    ),
}

#: ``secrets`` as a word, in any case: ``secrets.X``, ``secrets['X']``, ``secrets["X"]``,
#: ``toJSON(secrets)``, a bare ``secrets``. An underscore or a letter next to it is another word.
SECRETS_WORD = re.compile(r"(?<![0-9A-Za-z_])secrets(?![0-9A-Za-z_])", re.IGNORECASE)

#: The only read of server.json by the version step, whitespace folded: one jq call, over the
#: slurped file, that requires exactly one document and applies every field check to it.
SLURPED_CHECK = (
    'jq -e -s --arg v "$TAG_VERSION" \' length == 1 and (.[0] | type == "object"'
    ' and .version == $v and (.packages | type) == "array" and (.packages | length) > 0'
    " and all(.packages[]; .version == $v)) ' server.json > /dev/null"
)

TAG_PATTERN_STEP = "Check the tag has the form of a release"
PROVENANCE_STEP = "Check the tag is a release commit on main with a plain-text changelog"
SCAN_STEP = "Scan the tree and the history for private names"
ANCESTRY_STEP = "Assert the tagged commit is reachable from main"
VERSION_STEP = "Assert tag version matches pyproject.toml and server.json"
PLAIN_TEXT_STEP = "Assert CHANGELOG.md and server.json are plain text"

Docs = dict[str, dict[Any, Any]]
Check = Callable[[Docs], None]


# ---------------------------------------------------------------------------
# reading the workflows
# ---------------------------------------------------------------------------


def _texts() -> dict[str, str]:
    return {
        name: (WORKFLOWS / name).read_text(encoding="utf-8")
        for name in (RELEASE, GITHUB_RELEASE, CI)
    }


def _parse(texts: Mapping[str, str]) -> Docs:
    return {name: load_workflow_text(text) for name, text in texts.items()}


def _jobs(docs: Docs, name: str) -> dict[str, Any]:
    jobs = docs[name]["jobs"]
    assert isinstance(jobs, dict)
    return jobs


def _steps(job: Mapping[str, Any]) -> list[dict[str, Any]]:
    steps = job["steps"]
    assert isinstance(steps, list)
    return steps


def _index(steps: Sequence[Mapping[str, Any]], name: str) -> int:
    matching = [index for index, step in enumerate(steps) if step.get("name") == name]
    assert len(matching) == 1, f"expected exactly one step named {name!r}"
    return matching[0]


def _uses(step: Mapping[str, Any], action: str) -> bool:
    return str(step.get("uses", "")).startswith(f"{action}@")


def _needs(job: Mapping[str, Any]) -> list[str]:
    needs = job.get("needs", [])
    return sorted([needs] if isinstance(needs, str) else needs)


def _argv(step: Mapping[str, Any]) -> list[str] | None:
    return script_argv(step.get("run"), SCRIPT_RELATIVE)


# ---------------------------------------------------------------------------
# the assertions: each reads parsed workflows and fails with an AssertionError
# ---------------------------------------------------------------------------

CHECKS: dict[str, Check] = {}


def check(function: Check) -> Check:
    """Register an assertion under its function name."""
    CHECKS[function.__name__] = function
    return function


@check
def graph(docs: Docs) -> None:
    jobs = _jobs(docs, RELEASE)
    assert set(jobs) == set(EDGES)
    for name, expected in EDGES.items():
        assert _needs(jobs[name]) == expected, name
    assert len(jobs["build"]["needs"]) == 2


@check
def nothing_can_skip_a_job_of_the_chain(docs: Docs) -> None:
    chain = [
        *_jobs(docs, RELEASE).values(),
        _jobs(docs, GITHUB_RELEASE)["release"],
    ]
    for job in chain:
        assert "if" not in job
        assert "continue-on-error" not in job
        assert not re.search(r"always\(\)|failure\(\)|cancelled\(\)", json.dumps(job))
        for step in job.get("steps", []):
            assert "if" not in step, step
            assert "continue-on-error" not in step, step
            run = str(step.get("run", ""))
            assert not re.search(r"\|\|\s*(true\b|:|exit\s+0\b)", run), step
            assert "set +e" not in run, step


@check
def guard_runs_nothing_from_the_tag_before_it_knows_the_tag_is_on_main(docs: Docs) -> None:
    steps = _steps(_jobs(docs, RELEASE)["guard"])
    checkout = steps[0]
    assert _uses(checkout, "actions/checkout")
    assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}
    ancestry = steps[1]
    assert set(ancestry) == {"name", "run"}
    assert 'git merge-base --is-ancestor "$GITHUB_SHA" refs/remotes/origin/main' in ancestry["run"]
    for step in steps:
        for target in re.findall(
            r"merge-base --is-ancestor \S+ ([^\s;]+)", str(step.get("run", ""))
        ):
            assert target == "refs/remotes/origin/main"
    versions = _index(steps, VERSION_STEP)
    plain_text = _index(steps, PLAIN_TEXT_STEP)
    python = [i for i, step in enumerate(steps) if _uses(step, "actions/setup-python")]
    pip = [i for i, step in enumerate(steps) if "pip install" in str(step.get("run", ""))]
    assert len(python) == 1
    assert len(pip) == 1
    assert 1 < versions < plain_text < python[0] < pip[0]
    for index, step in enumerate(steps[: pip[0]]):
        assert "python" not in str(step.get("run", "")), index


@check
def guard_checks_every_version_and_the_text_of_the_two_files(docs: Docs) -> None:
    steps = _steps(_jobs(docs, RELEASE)["guard"])
    versions = steps[_index(steps, VERSION_STEP)]["run"]
    code = [line for line in versions.splitlines() if not line.lstrip().startswith("#")]
    assert len([line for line in code if re.search(r"\bjq\b", line)]) == 1, "one jq call"
    assert SLURPED_CHECK in " ".join(" ".join(code).split()), "the slurped check"
    plain_text = steps[_index(steps, PLAIN_TEXT_STEP)]["run"]
    for fragment in (
        "grep -qF -- '\\' server.json",
        "for file in CHANGELOG.md server.json; do",
        "tr -cd '\\000' < \"$file\"",
        'iconv -f UTF-8 -t UTF-32LE "$file"',
    ):
        assert fragment in plain_text, fragment


@check
def denylist_job_is_a_checkout_then_the_scan(docs: Docs) -> None:
    job = _jobs(docs, RELEASE)["denylist"]
    assert job["permissions"] == {"contents": "read"}
    steps = _steps(job)
    assert len(steps) == 2
    assert _uses(steps[0], "actions/checkout")
    # no `ref`: the tag that started the run, in full depth, without credentials
    assert steps[0]["with"] == {"fetch-depth": 0, "persist-credentials": False}
    scan = steps[1]
    assert set(scan) <= STEP_KEYS
    assert scan["env"] == {ENV_NAME: SECRET_REFERENCE}
    argv = _argv(scan)
    assert argv is not None
    assert argv[0] in INTERPRETERS
    assert argv[1:] == [SCRIPT_RELATIVE, "--tree", "--history"]


@check
def both_build_commands_run_through_the_wrapper(docs: Docs) -> None:
    steps = _steps(_jobs(docs, RELEASE)["build"])
    wrapped = {
        "Install build backend": ["python", "-m", "pip", "install", "--upgrade", "build"],
        "Build distributions": ["python", "-m", "build"],
    }
    for name, command in wrapped.items():
        step = steps[_index(steps, name)]
        assert set(step) <= STEP_KEYS
        assert step["env"] == {ENV_NAME: SECRET_REFERENCE}
        argv = _argv(step)
        assert argv is not None, name
        assert argv[0] in INTERPRETERS
        assert argv[1:] == [SCRIPT_RELATIVE, "--run", "--", *command]


@check
def the_upload_follows_the_build_scan(docs: Docs) -> None:
    steps = _steps(_jobs(docs, RELEASE)["build"])
    install = _index(steps, "Install build backend")
    build = _index(steps, "Build distributions")
    uploads = [i for i, step in enumerate(steps) if _uses(step, "actions/upload-artifact")]
    assert len(uploads) == 1
    assert install < build < uploads[0]


@check
def nothing_builds_outside_the_wrapper(docs: Docs) -> None:
    for job in _jobs(docs, RELEASE).values():
        for step in job.get("steps", []):
            run = step.get("run")
            if isinstance(run, str) and any(marker in run for marker in BUILD_MARKERS):
                argv = _argv(step)
                assert argv is not None, f"step {step.get('name')!r} builds outside the gate"
                assert argv[2] == "--run"


@check
def no_command_receives_the_list(docs: Docs) -> None:
    for name, document in docs.items():
        assert FORWARD_OPTION not in json.dumps(document), name


@check
def the_registry_publishes_the_committed_server_json(docs: Docs) -> None:
    steps = _steps(_jobs(docs, RELEASE)["registry-publish"])
    assert [step.get("name") for step in steps[1:]] == [
        "Install mcp-publisher",
        "Authenticate to MCP Registry (DNS)",
        "Publish server to MCP Registry",
    ]
    for step in steps:
        run = str(step.get("run", ""))
        for word in ("server.json", "server.tmp", "jq"):
            assert word not in run, (step.get("name"), word)


@check
def release_yml_passes_the_secrets_it_names(docs: Docs) -> None:
    job = _jobs(docs, RELEASE)["github-release"]
    assert job["uses"] == "./.github/workflows/github-release.yml"
    assert job["with"] == {"tag": "${{ github.ref_name }}"}
    assert job["secrets"] == {
        "ENGRAVA_RELEASE_APP_PRIVATE_KEY": "${{ secrets.ENGRAVA_RELEASE_APP_PRIVATE_KEY }}",
        ENV_NAME: SECRET_REFERENCE,
    }


def _mentions_of_secrets(
    node: object, path: tuple[str, ...], where: tuple[str, str, str, str]
) -> set[tuple[str, str, str, str, str]]:
    """Every key and every string below ``node`` in which ``secrets`` is a word."""
    workflow, job, step = where[0], where[1], where[2]
    found: set[tuple[str, str, str, str, str]] = set()
    here = ".".join(path)
    if isinstance(node, dict):
        for key, value in node.items():
            if SECRETS_WORD.search(str(key)):
                found.add((workflow, job, step, ".".join((*path, str(key))), str(key)))
            found |= _mentions_of_secrets(value, (*path, str(key)), where)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            found |= _mentions_of_secrets(item, (*path, f"[{index}]"), where)
    elif isinstance(node, str) and SECRETS_WORD.search(node):
        found.add((workflow, job, step, here, node))
    return found


def _secret_places(docs: Docs) -> set[tuple[str, str, str, str, str]]:
    """Everywhere any workflow can reach a secret, in whatever spelling.

    This reads every key and every string of the parsed files (``env``, ``with``, ``run``,
    ``if``, the job and the workflow level alike), so a spelling does not matter:
    ``secrets.X``, ``secrets['X']``, ``secrets["X"]``, ``secrets.x`` (names are not case
    sensitive), ``toJSON(secrets)`` and a bare ``secrets`` are all found.
    """
    found: set[tuple[str, str, str, str, str]] = set()
    for name, document in docs.items():
        for key, value in document.items():
            if key != "jobs":
                found |= _mentions_of_secrets({key: value}, (), (name, "", "", ""))
                continue
            for job_name, job in value.items():
                for job_key, job_value in job.items():
                    if job_key != "steps":
                        found |= _mentions_of_secrets(
                            {job_key: job_value}, (), (name, job_name, "", "")
                        )
                        continue
                    for index, step in enumerate(job_value):
                        label = f"{index}:{step.get('name', '')}"
                        found |= _mentions_of_secrets(step, (), (name, job_name, label, ""))
    return found


@check
def every_step_is_named_once_in_its_job(docs: Docs) -> None:
    """A step is told apart by its name, so a name is used once, and a step that runs has one.

    A step that only ``uses`` an action may go without a name (the checkouts do).
    """
    for name in docs:
        for job_name, job in _jobs(docs, name).items():
            names = [step["name"] for step in job.get("steps", []) if "name" in step]
            assert len(names) == len(set(names)), (name, job_name, "a name is used twice")
            for index, step in enumerate(job.get("steps", [])):
                if {"run", "env", "if"} & set(step):
                    assert "name" in step, (name, job_name, index, "a step that runs has no name")


@check
def the_secret_is_named_only_in_the_places_that_need_it(docs: Docs) -> None:
    assert _secret_places(docs) == SECRET_PLACES


@check
def github_release_declares_the_secret_it_is_called_with(docs: Docs) -> None:
    secrets = docs[GITHUB_RELEASE]["on"]["workflow_call"]["secrets"]
    assert secrets[ENV_NAME] == {"required": True}


@check
def github_release_gates_before_the_app_token_exists(docs: Docs) -> None:
    steps = _steps(_jobs(docs, GITHUB_RELEASE)["release"])
    pattern = steps[_index(steps, TAG_PATTERN_STEP)]
    provenance = steps[_index(steps, PROVENANCE_STEP)]
    scan = steps[_index(steps, SCAN_STEP)]
    tokens = [i for i, step in enumerate(steps) if _uses(step, "actions/create-github-app-token")]
    assert len(tokens) == 1
    checkouts = [i for i, step in enumerate(steps) if _uses(step, "actions/checkout")]
    assert len(checkouts) == 1
    assert [steps.index(pattern), checkouts[0], steps.index(provenance), steps.index(scan)] == [
        0,
        1,
        2,
        3,
    ]
    assert 3 < tokens[0] < len(steps) - 1
    assert set(scan) <= STEP_KEYS
    assert scan["env"] == {ENV_NAME: SECRET_REFERENCE}
    argv = _argv(scan)
    assert argv is not None
    assert argv[0] in INTERPRETERS
    assert argv[1:] == [SCRIPT_RELATIVE, "--tree", "--history"]


@check
def github_release_checks_out_exactly_the_requested_tag(docs: Docs) -> None:
    steps = _steps(_jobs(docs, GITHUB_RELEASE)["release"])
    assert steps[1]["with"] == {
        "ref": "refs/tags/${{ inputs.tag }}",
        "fetch-depth": 0,
        "persist-credentials": False,
    }


@check
def github_release_takes_the_tag_through_the_environment(docs: Docs) -> None:
    steps = _steps(_jobs(docs, GITHUB_RELEASE)["release"])
    for step in steps:
        assert "${{" not in str(step.get("run", "")), step
    pattern = steps[_index(steps, TAG_PATTERN_STEP)]
    assert pattern["env"] == {"TAG": "${{ inputs.tag }}"}
    assert '[[ ! "$TAG" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]' in pattern["run"]
    provenance = steps[_index(steps, PROVENANCE_STEP)]
    assert provenance["env"] == {"TAG": "${{ inputs.tag }}"}
    for fragment in (
        'git rev-parse --verify "refs/tags/${TAG}^{commit}"',
        'git merge-base --is-ancestor "$head_commit" refs/remotes/origin/main',
        "tr -cd '\\000' < CHANGELOG.md",
        "iconv -f UTF-8 -t UTF-32LE CHANGELOG.md",
    ):
        assert fragment in provenance["run"], fragment


@check
def ci_runs_the_tree_scan_in_its_own_job(docs: Docs) -> None:
    jobs = [
        (name, job)
        for name, job in _jobs(docs, CI).items()
        if any(SCRIPT_RELATIVE in str(step.get("run", "")) for step in job["steps"])
    ]
    assert len(jobs) == 1, "expected exactly one CI job that runs the gate"
    _, job = jobs[0]
    assert "if" not in job
    assert _uses(job["steps"][0], "actions/checkout")
    scans = [step for step in job["steps"] if SCRIPT_RELATIVE in str(step.get("run", ""))]
    assert len(scans) == 1
    assert scans[0]["env"] == {ENV_NAME: SECRET_REFERENCE}
    assert "if" not in scans[0]
    assert "continue-on-error" not in scans[0]
    assert "python3 scripts/check_publish_denylist.py --tree" in scans[0]["run"]


def _failed(texts: Mapping[str, str]) -> set[str]:
    docs = _parse(texts)
    failed = set()
    for name, function in CHECKS.items():
        try:
            function(docs)
        except (AssertionError, KeyError, IndexError, TypeError):
            failed.add(name)
    return failed


class TestTheWorkflowsAsWritten:
    @pytest.mark.parametrize("name", CHECKS)
    def test_the_assertion_holds(self, name: str) -> None:
        CHECKS[name](_parse(_texts()))

    def test_every_job_of_the_chain_is_checked_by_name(self) -> None:
        assert set(_jobs(_parse(_texts()), RELEASE)) == set(EDGES)


# ---------------------------------------------------------------------------
# mutations: each one changes the text the assertions read, and one assertion must fail
# ---------------------------------------------------------------------------

SCAN_RUN = "run: python3 scripts/check_publish_denylist.py --tree --history\n"
SECRET_ENV = f"        env:\n          {ENV_NAME}: {SECRET_REFERENCE}\n"
JQ_STEP = (
    "      - name: Sync server.json version to the release tag\n"
    "        run: |\n"
    '          VERSION="${GITHUB_REF#refs/tags/v}"\n'
    "          jq --arg v \"$VERSION\" '.version = $v | (.packages[] | .version) = $v'"
    " server.json > server.tmp\n"
    "          mv server.tmp server.json\n"
)
RELEASE_SCAN_STEP = "      - name: Scan the tree and the history\n"
GITHUB_SCAN_STEP = (
    f"      - name: Scan the tree and the history for private names\n{SECRET_ENV}        {SCAN_RUN}"
)
UPLOAD_STEP = (
    "      - name: Upload distributions\n"
    "        uses: actions/upload-artifact@v7\n"
    "        with:\n"
    "          name: dist\n"
    "          path: dist/\n"
    "          if-no-files-found: error\n"
)


WRAPPED_INSTALL = (
    "run: python3 scripts/check_publish_denylist.py --run -- python -m pip install --upgrade build"
)
REGISTRY_HEAD = (
    "    needs: [verify]\n    runs-on: ubuntu-latest\n    steps:\n"
    "      - uses: actions/checkout@v7\n      - name: Install mcp-publisher"
)
DENYLIST_CHECKOUT = (
    "          fetch-depth: 0\n          persist-credentials: false\n"
    "      - name: Scan the tree and the history\n"
)
GITHUB_CHECKOUT = (
    "          fetch-depth: 0\n          persist-credentials: false\n"
    "      - name: Check the tag is a release commit"
)
APP_KEY = "ENGRAVA_RELEASE_APP_PRIVATE_KEY"
CALL_SECRETS = (
    "    secrets:\n"
    f"      {APP_KEY}: ${{{{ secrets.{APP_KEY} }}}}\n"
    f"      {ENV_NAME}: {SECRET_REFERENCE}"
)
CI_SCAN_HEAD = (
    f"        env:\n          {ENV_NAME}: {SECRET_REFERENCE}\n        run: |\n          if [ -z"
)


JQ_BLOCK_START = "          if ! jq -e -s --arg v"
JQ_BLOCK_END = '            exit 1\n          fi\n          echo "OK: tag, pyproject.toml'
PLAIN_JQ_CHECKS = (
    "          if ! jq -e --arg v \"$TAG_VERSION\" '.version == $v' server.json > /dev/null; then\n"
    '            echo "::error::server.json version is not ${TAG_VERSION}"\n'
    "            exit 1\n          fi\n"
    "          if ! jq -e '(.packages | type) == \"array\" and (.packages | length) > 0'"
    " server.json > /dev/null; then\n"
    '            echo "::error::server.json packages is not a non-empty array"\n'
    "            exit 1\n          fi\n"
    "          if ! jq -e --arg v \"$TAG_VERSION\" 'all(.packages[]; .version == $v)'"
    " server.json > /dev/null; then\n"
    '            echo "::error::a package version in server.json is not ${TAG_VERSION}"\n'
    "            exit 1\n          fi\n"
    '          echo "OK: tag, pyproject.toml'
)


def _plain_jq_checks(text: str) -> str:
    """The guard as it was before: each field read by its own jq call, without the slurp."""
    start = text.index(JQ_BLOCK_START)
    end = text.index(JQ_BLOCK_END, start) + len(JQ_BLOCK_END)
    return text[:start] + PLAIN_JQ_CHECKS + text[end:]


def _once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"expected one occurrence of {old!r}, found {text.count(old)}"
    return text.replace(old, new)


def _release(edit: Callable[[str], str]) -> Callable[[dict[str, str]], None]:
    def apply(texts: dict[str, str]) -> None:
        texts[RELEASE] = edit(texts[RELEASE])

    return apply


POLL_STEP = "      - name: Poll PyPI for the released version\n"
EXPOSURE_CHECK = "the_secret_is_named_only_in_the_places_that_need_it"
NAMES_CHECK = "every_step_is_named_once_in_its_job"
#: A step of NAME that hands the secret to a command that is not the scan.
DUPLICATE_WITH_SECRET = (
    f"      - name: NAME\n        env:\n          {ENV_NAME}: {SECRET_REFERENCE}\n"
    "        run: python -m pip --version\n"
)


def _poll_step_gets(lines: str) -> Callable[[dict[str, str]], None]:
    """Put ``lines`` (indented as keys of a step) under the PyPI verification step's name."""
    return _release(lambda t: _once(t, POLL_STEP, POLL_STEP + lines))


def _poll_step_env(expression: str, name: str = ENV_NAME) -> Callable[[dict[str, str]], None]:
    return _poll_step_gets(f"        env:\n          {name}: {expression}\n")


def _github(edit: Callable[[str], str]) -> Callable[[dict[str, str]], None]:
    def apply(texts: dict[str, str]) -> None:
        texts[GITHUB_RELEASE] = edit(texts[GITHUB_RELEASE])

    return apply


def _ci(edit: Callable[[str], str]) -> Callable[[dict[str, str]], None]:
    def apply(texts: dict[str, str]) -> None:
        texts[CI] = edit(texts[CI])

    return apply


def _move_upload_before_the_build(text: str) -> str:
    text = _once(text, UPLOAD_STEP, "")
    return _once(
        text,
        "      - name: Install build backend\n",
        UPLOAD_STEP + "      - name: Install build backend\n",
    )


def _move_the_github_scan_after_the_token(text: str) -> str:
    text = _once(text, GITHUB_SCAN_STEP, "")
    marker = "      - name: Create the Release\n"
    return _once(text, marker, GITHUB_SCAN_STEP + marker)


def _pip_before_the_ancestry_check(text: str) -> str:
    marker = f"      - name: {ANCESTRY_STEP}\n"
    return _once(text, marker, "      - run: python -m pip install packaging\n" + marker)


def _drop_the_provenance_step(text: str) -> str:
    start = text.index(f"      - name: {PROVENANCE_STEP}\n")
    end = text.index(f"      - name: {SCAN_STEP}\n")
    return text[:start] + text[end:]


def _drop_the_tag_pattern_step(text: str) -> str:
    start = text.index(f"      - name: {TAG_PATTERN_STEP}\n")
    end = text.index("      # Exactly the requested tag")
    return text[:start] + text[end:]


MUTATIONS: dict[str, tuple[Callable[[dict[str, str]], None], str]] = {
    "the denylist scan loses the secret": (
        _release(lambda t: _once(t, SECRET_ENV + "        " + SCAN_RUN, "        " + SCAN_RUN)),
        "denylist_job_is_a_checkout_then_the_scan",
    ),
    "the denylist scan may fail without failing the job": (
        _release(
            lambda t: _once(
                t,
                RELEASE_SCAN_STEP,
                RELEASE_SCAN_STEP + "        continue-on-error: true\n",
            )
        ),
        "nothing_can_skip_a_job_of_the_chain",
    ),
    "the denylist scan is followed by || true": (
        _release(lambda t: _once(t, "--tree --history\n", "--tree --history || true\n")),
        "nothing_can_skip_a_job_of_the_chain",
    ),
    "a publisher runs always": (
        _release(
            lambda t: _once(
                t,
                "    needs: [build]\n    runs-on: ubuntu-latest\n    environment: pypi\n",
                "    needs: [build]\n    if: always()\n    runs-on: ubuntu-latest\n"
                "    environment: pypi\n",
            )
        ),
        "nothing_can_skip_a_job_of_the_chain",
    ),
    "the registry job has a condition": (
        _release(
            lambda t: _once(
                t,
                REGISTRY_HEAD,
                REGISTRY_HEAD.replace(
                    "    runs-on", "    if: github.event_name == 'push'\n    runs-on"
                ),
            )
        ),
        "nothing_can_skip_a_job_of_the_chain",
    ),
    "build does not wait for the denylist": (
        _release(lambda t: _once(t, "needs: [guard, denylist]", "needs: [guard]")),
        "graph",
    ),
    "the denylist does not wait for the guard": (
        _release(
            lambda t: _once(
                t,
                "    needs: [guard]\n    runs-on: ubuntu-latest\n    permissions:",
                "    runs-on: ubuntu-latest\n    permissions:",
            )
        ),
        "graph",
    ),
    "the install is not wrapped": (
        _release(
            lambda t: _once(
                t,
                WRAPPED_INSTALL,
                "run: python -m pip install --upgrade build",
            )
        ),
        "both_build_commands_run_through_the_wrapper",
    ),
    "the build is not wrapped": (
        _release(
            lambda t: _once(
                t,
                "run: python3 scripts/check_publish_denylist.py --run -- python -m build",
                "run: python -m build",
            )
        ),
        "both_build_commands_run_through_the_wrapper",
    ),
    "the build is not wrapped, seen by the scan for unwrapped builds": (
        _release(
            lambda t: _once(
                t,
                "run: python3 scripts/check_publish_denylist.py --run -- python -m build",
                "run: python -m build",
            )
        ),
        "nothing_builds_outside_the_wrapper",
    ),
    "an editable install appears outside the wrapper": (
        _release(
            lambda t: _once(
                t,
                f"      - name: {ANCESTRY_STEP}\n",
                "      - run: pip install -e .\n" + f"      - name: {ANCESTRY_STEP}\n",
            )
        ),
        "nothing_builds_outside_the_wrapper",
    ),
    "the build passes the list to its command": (
        _release(
            lambda t: _once(
                t,
                "--run -- python -m build",
                "--run --pass-denylist -- python -m build",
            )
        ),
        "no_command_receives_the_list",
    ),
    "the artifact is uploaded before the build is scanned": (
        _release(_move_upload_before_the_build),
        "the_upload_follows_the_build_scan",
    ),
    "the denylist checkout is shallow": (
        _release(
            lambda t: _once(
                t,
                DENYLIST_CHECKOUT,
                DENYLIST_CHECKOUT.replace("          fetch-depth: 0\n", ""),
            )
        ),
        "denylist_job_is_a_checkout_then_the_scan",
    ),
    "the denylist checkout names a ref": (
        _release(
            lambda t: _once(
                t,
                DENYLIST_CHECKOUT,
                DENYLIST_CHECKOUT.replace("      - name", "          ref: main\n      - name"),
            )
        ),
        "denylist_job_is_a_checkout_then_the_scan",
    ),
    "the denylist checkout keeps the credentials": (
        _release(
            lambda t: _once(
                t,
                DENYLIST_CHECKOUT,
                DENYLIST_CHECKOUT.replace("          persist-credentials: false\n", ""),
            )
        ),
        "denylist_job_is_a_checkout_then_the_scan",
    ),
    "the jq rewrite of server.json is restored": (
        _release(
            lambda t: _once(
                t,
                "      - name: Authenticate to MCP Registry (DNS)\n",
                JQ_STEP + "      - name: Authenticate to MCP Registry (DNS)\n",
            )
        ),
        "the_registry_publishes_the_committed_server_json",
    ),
    "the guard installs before it knows the tag is on main": (
        _release(_pip_before_the_ancestry_check),
        "guard_runs_nothing_from_the_tag_before_it_knows_the_tag_is_on_main",
    ),
    "the guard names main without the full ref": (
        _release(
            lambda t: _once(
                t,
                'git merge-base --is-ancestor "$GITHUB_SHA" refs/remotes/origin/main',
                'git merge-base --is-ancestor "$GITHUB_SHA" origin/main',
            )
        ),
        "guard_runs_nothing_from_the_tag_before_it_knows_the_tag_is_on_main",
    ),
    "the guard checkout keeps the credentials": (
        _release(
            lambda t: _once(
                t,
                "          fetch-depth: 0\n          persist-credentials: false\n"
                "      # The ref is spelled in full",
                "          fetch-depth: 0\n      # The ref is spelled in full",
            )
        ),
        "guard_runs_nothing_from_the_tag_before_it_knows_the_tag_is_on_main",
    ),
    "the guard stops checking the second package": (
        _release(
            lambda t: _once(
                t,
                "all(.packages[]; .version == $v))",
                ".packages[0].version == $v)",
            )
        ),
        "guard_checks_every_version_and_the_text_of_the_two_files",
    ),
    "the guard reads server.json with plain jq calls": (
        _release(_plain_jq_checks),
        "guard_checks_every_version_and_the_text_of_the_two_files",
    ),
    "the guard stops slurping server.json": (
        _release(lambda t: _once(t, "jq -e -s --arg v", "jq -e --arg v")),
        "guard_checks_every_version_and_the_text_of_the_two_files",
    ),
    "the guard stops requiring a single document": (
        _release(lambda t: _once(t, "length == 1 and (.[0] | type", "(.[0] | type")),
        "guard_checks_every_version_and_the_text_of_the_two_files",
    ),
    "the guard allows a backslash in server.json": (
        _release(lambda t: _once(t, "grep -qF -- '\\' server.json", "grep -qF -- 'x' server.json")),
        "guard_checks_every_version_and_the_text_of_the_two_files",
    ),
    "the guard stops checking the encoding": (
        _release(
            lambda t: _once(
                t, 'iconv -f UTF-8 -t UTF-32LE "$file"', 'iconv -c -f UTF-8 -t UTF-32LE "$file"'
            )
        ),
        "guard_checks_every_version_and_the_text_of_the_two_files",
    ),
    "the call to the release workflow inherits every secret": (
        _release(
            lambda t: _once(
                t,
                CALL_SECRETS,
                "    secrets: inherit",
            )
        ),
        "release_yml_passes_the_secrets_it_names",
    ),
    "the call to the release workflow does not pass the secret": (
        _release(
            lambda t: _once(
                t, CALL_SECRETS, CALL_SECRETS.replace(f"\n      {ENV_NAME}: {SECRET_REFERENCE}", "")
            )
        ),
        "release_yml_passes_the_secrets_it_names",
    ),
    "the secret reaches a step that does not need it": (
        _release(
            lambda t: _once(
                t,
                "      - name: Poll PyPI for the released version\n",
                "      - name: Poll PyPI for the released version\n"
                f"        env:\n          {ENV_NAME}: {SECRET_REFERENCE}\n",
            )
        ),
        "the_secret_is_named_only_in_the_places_that_need_it",
    ),
    "the secret is read with single-quoted brackets and spaces": (
        _poll_step_env("${{ secrets[ 'PUBLISH_DENYLIST' ] }}"),
        EXPOSURE_CHECK,
    ),
    "the secret is read with double-quoted brackets": (
        _poll_step_env('${{ secrets["PUBLISH_DENYLIST"] }}'),
        EXPOSURE_CHECK,
    ),
    "the secret is read with a lower-case name": (
        _poll_step_env("${{ secrets.publish_denylist }}"),
        EXPOSURE_CHECK,
    ),
    "the secret is read through an upper-case context": (
        _poll_step_env("${{ SECRETS.PUBLISH_DENYLIST }}"),
        EXPOSURE_CHECK,
    ),
    "every secret is read through toJSON": (
        _poll_step_env("${{ toJSON(secrets) }}", "ALL"),
        EXPOSURE_CHECK,
    ),
    "a bare secrets context is read": (_poll_step_env("${{ secrets }}", "ALL"), EXPOSURE_CHECK),
    "a step condition reads the secrets": (
        _poll_step_gets("        if: toJSON(secrets) != ''\n"),
        EXPOSURE_CHECK,
    ),
    "the scan step reads the secret with brackets": (
        _release(
            lambda t: _once(
                t,
                f"{RELEASE_SCAN_STEP}{SECRET_ENV}",
                f"{RELEASE_SCAN_STEP}        env:\n"
                f"          {ENV_NAME}: ${{{{ secrets['PUBLISH_DENYLIST'] }}}}\n",
            )
        ),
        EXPOSURE_CHECK,
    ),
    "a job of the release reads the secrets at job level": (
        _release(
            lambda t: _once(
                t,
                "    name: Build sdist + wheel\n",
                "    name: Build sdist + wheel\n    env:\n      ALL: ${{ toJSON( secrets ) }}\n",
            )
        ),
        EXPOSURE_CHECK,
    ),
    "the release reads the secrets at workflow level": (
        _release(lambda t: _once(t, "\njobs:\n", "\nenv:\n  ALL: ${{ secrets['X'] }}\n\njobs:\n")),
        EXPOSURE_CHECK,
    ),
    "the dispatch workflow reads a bare secrets context": (
        _github(
            lambda t: _once(
                t,
                "      - name: Setup Node\n",
                "      - name: Setup Node\n        env:\n          ALL: ${{ secrets }}\n",
            )
        ),
        EXPOSURE_CHECK,
    ),
    "the CI job reads the secrets at job level": (
        _ci(
            lambda t: _once(
                t,
                "    name: Private-name scan\n",
                '    name: Private-name scan\n    env:\n      ALL: ${{ secrets["A"] }}\n',
            )
        ),
        EXPOSURE_CHECK,
    ),
    "CI has a second step of the scan's name that carries the secret": (
        _ci(
            lambda t: _once(
                t,
                "      - name: Scan the tracked tree for private names\n",
                DUPLICATE_WITH_SECRET.replace("NAME", "Scan the tracked tree for private names")
                + "      - name: Scan the tracked tree for private names\n",
            )
        ),
        EXPOSURE_CHECK,
    ),
    "the build job has a second step of a wrapped step's name that carries the secret": (
        _release(
            lambda t: _once(
                t,
                "      - name: Build distributions\n",
                DUPLICATE_WITH_SECRET.replace("NAME", "Build distributions")
                + "      - name: Build distributions\n",
            )
        ),
        EXPOSURE_CHECK,
    ),
    "the dispatch job has a second step of the scan's name that carries the secret": (
        _github(
            lambda t: _once(
                t,
                "      - name: Setup Node\n",
                DUPLICATE_WITH_SECRET.replace(
                    "NAME", "Scan the tree and the history for private names"
                )
                + "      - name: Setup Node\n",
            )
        ),
        EXPOSURE_CHECK,
    ),
    "CI has a second step of one name without the secret": (
        _ci(
            lambda t: _once(
                t,
                "      - name: Scan the tracked tree for private names\n",
                "      - name: Scan the tracked tree for private names\n"
                "        run: python -m pip --version\n"
                "      - name: Scan the tracked tree for private names\n",
            )
        ),
        NAMES_CHECK,
    ),
    "the build job has a second step of one name without the secret": (
        _release(
            lambda t: _once(
                t,
                "      - name: Upload distributions\n",
                "      - name: Upload distributions\n        run: python -m pip --version\n"
                "      - name: Upload distributions\n",
            )
        ),
        NAMES_CHECK,
    ),
    "the dispatch job has a second step of one name without the secret": (
        _github(
            lambda t: _once(
                t,
                "      - name: Setup Node\n",
                "      - name: Setup Node\n        run: python -m pip --version\n"
                "      - name: Setup Node\n",
            )
        ),
        NAMES_CHECK,
    ),
    "a step that runs has no name": (
        _ci(
            lambda t: _once(
                t,
                "      - name: Scan the tracked tree for private names\n",
                "      - run: python -m pip --version\n"
                "      - name: Scan the tracked tree for private names\n",
            )
        ),
        NAMES_CHECK,
    ),
    "the secret becomes a job-level variable": (
        _release(
            lambda t: _once(
                t,
                "    name: Build sdist + wheel\n",
                f"    name: Build sdist + wheel\n    env:\n      {ENV_NAME}: {SECRET_REFERENCE}\n",
            )
        ),
        "the_secret_is_named_only_in_the_places_that_need_it",
    ),
    "the dispatch path has no scan": (
        _github(lambda t: _once(t, GITHUB_SCAN_STEP, "")),
        "github_release_gates_before_the_app_token_exists",
    ),
    "the dispatch scan runs after the app token": (
        _github(_move_the_github_scan_after_the_token),
        "github_release_gates_before_the_app_token_exists",
    ),
    "the dispatch scan loses the secret": (
        _github(lambda t: _once(t, SECRET_ENV + "        " + SCAN_RUN, "        " + SCAN_RUN)),
        "github_release_gates_before_the_app_token_exists",
    ),
    "the dispatch scan may fail without failing the job": (
        _github(
            lambda t: _once(
                t,
                "      - name: Scan the tree and the history for private names\n",
                "      - name: Scan the tree and the history for private names\n"
                "        continue-on-error: true\n",
            )
        ),
        "nothing_can_skip_a_job_of_the_chain",
    ),
    "the dispatch checkout is not pinned to the tag": (
        _github(lambda t: _once(t, "          ref: refs/tags/${{ inputs.tag }}\n", "")),
        "github_release_checks_out_exactly_the_requested_tag",
    ),
    "the dispatch checkout is shallow": (
        _github(
            lambda t: _once(
                t,
                GITHUB_CHECKOUT,
                GITHUB_CHECKOUT.replace("          fetch-depth: 0\n", ""),
            )
        ),
        "github_release_checks_out_exactly_the_requested_tag",
    ),
    "the dispatch checkout keeps the credentials": (
        _github(
            lambda t: _once(
                t,
                GITHUB_CHECKOUT,
                GITHUB_CHECKOUT.replace("          persist-credentials: false\n", ""),
            )
        ),
        "github_release_checks_out_exactly_the_requested_tag",
    ),
    "the dispatch has no provenance step": (
        _github(_drop_the_provenance_step),
        "github_release_takes_the_tag_through_the_environment",
    ),
    "the dispatch does not validate the tag first": (
        _github(_drop_the_tag_pattern_step),
        "github_release_gates_before_the_app_token_exists",
    ),
    "the dispatch pastes the tag into a script": (
        _github(lambda t: _once(t, '[[ ! "$TAG" =~ ^v', '[[ ! "${{ inputs.tag }}" =~ ^v')),
        "github_release_takes_the_tag_through_the_environment",
    ),
    "the dispatch workflow does not declare the secret": (
        _github(lambda t: _once(t, f"      {ENV_NAME}:\n        required: true\n", "")),
        "github_release_declares_the_secret_it_is_called_with",
    ),
    "the CI job has a condition": (
        _ci(
            lambda t: _once(
                t,
                "    name: Private-name scan\n",
                "    name: Private-name scan\n    if: github.event_name == 'push'\n",
            )
        ),
        "ci_runs_the_tree_scan_in_its_own_job",
    ),
    "the CI scan loses the secret": (
        _ci(
            lambda t: _once(
                t,
                CI_SCAN_HEAD,
                CI_SCAN_HEAD.replace(
                    f"        env:\n          {ENV_NAME}: {SECRET_REFERENCE}\n", ""
                ),
            )
        ),
        "ci_runs_the_tree_scan_in_its_own_job",
    ),
}


class TestMutations:
    def test_the_baseline_has_no_failing_assertion(self) -> None:
        assert _failed(_texts()) == set()

    @pytest.mark.parametrize("name", list(MUTATIONS))
    def test_the_intended_assertion_fails(self, name: str) -> None:
        mutate, expected = MUTATIONS[name]
        assert expected in CHECKS
        texts = _texts()
        mutate(texts)
        assert texts != _texts()
        assert expected in _failed(texts)

    def test_every_assertion_is_exercised_by_a_mutation(self) -> None:
        exercised = {expected for _, expected in MUTATIONS.values()}
        assert set(CHECKS) - exercised == set()


# ---------------------------------------------------------------------------
# behaviour: the inline steps, run as shell against temporary repositories
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """What running a list of steps did: which started, which failed and how."""

    ran: list[str]
    failed: str | None
    status: int
    output: str


@pytest.fixture
def python_shim(tmp_path: Path) -> Path:
    """A directory whose ``python`` and ``python3`` are the interpreter running these tests."""
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python").symlink_to(sys.executable)
    (shim / "python3").symlink_to(sys.executable)
    return shim


@pytest.fixture
def _tools_the_runner_has() -> None:
    for tool in ("bash", "jq", "iconv", "tr", "grep"):
        assert shutil.which(tool), f"the behaviour tests run {tool}, which this machine lacks"


def _environment(shim: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = clean_environment(None)
    env["PATH"] = f"{shim}{os.pathsep}{env.get('PATH', '')}"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_SYSTEM"] = os.devnull
    env.update(extra or {})
    return env


def _expand(value: str, values: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        assert key in values, f"the test does not model the expression {key!r}"
        return values[key]

    return re.sub(r"\$\{\{(.*?)\}\}", replace, value)


def _run_steps(
    steps: Sequence[Mapping[str, Any]],
    cwd: Path,
    shim: Path,
    values: Mapping[str, str],
    extra_env: Mapping[str, str] | None = None,
) -> Outcome:
    """Run the ``run`` steps in order, the way a runner does, and stop at the first failure.

    Steps that use an action are skipped: the test prepares what the action would have.
    """
    ran: list[str] = []
    output = ""
    for step in steps:
        if "run" not in step:
            continue
        env = _environment(shim, extra_env)
        env.update(
            {key: _expand(str(value), values) for key, value in (step.get("env") or {}).items()}
        )
        ran.append(step["name"])
        completed = subprocess.run(  # noqa: S603
            [*SHELL, step["run"]],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        output += completed.stdout + completed.stderr
        if completed.returncode != 0:
            return Outcome(ran, step["name"], completed.returncode, output)
    return Outcome(ran, None, 0, output)


def _server_json(version: str = "0.8.1", **overrides: Any) -> bytes:  # noqa: ANN401
    document: dict[str, Any] = {
        "name": "example/server",
        "description": "A server.",
        "version": version,
        "packages": [{"registryType": "pypi", "identifier": "example", "version": version}],
    }
    document.update(overrides)
    return json.dumps(document, indent=2).encode("utf-8") + b"\n"


CHANGELOG = (
    b"# Changelog\n\n## [0.8.1](https://example.invalid/compare/v0.8.0...v0.8.1) (2026-12-18)\n\n"
    b"### Fixed\n\n* One entry.\n\n"
    b"## [0.8.0](https://example.invalid/releases/v0.8.0) (2026-11-18)\n"
    b"\n### Added\n\n* An older entry.\n"
)


@dataclass(frozen=True)
class ReleaseRepo:
    """A work tree checked out at a release tag, with an origin that holds ``main``."""

    path: Path
    sha: str
    tag: str


def _release_repo(
    tmp_path: Path,
    *,
    tag: str = "v0.8.1",
    on_main: bool = True,
    annotated: bool = False,
    pyproject_version: str = "0.8.1",
    server_json: bytes | None = None,
    changelog: bytes = CHANGELOG,
) -> ReleaseRepo:
    origin = tmp_path / "origin.git"
    origin.mkdir(parents=True)
    git(origin, "init", "--quiet", "--bare", "--initial-branch=main")
    work = clean_repo(tmp_path / "work")
    git(work, "remote", "add", "origin", str(origin))
    git(work, "push", "--quiet", "origin", "main")
    if not on_main:
        git(work, "checkout", "--quiet", "-b", "feature")
    write_tracked(work, "pyproject.toml", f'[project]\nversion = "{pyproject_version}"\n')
    write_tracked(work, "server.json", server_json if server_json is not None else _server_json())
    write_tracked(work, "CHANGELOG.md", changelog)
    sha = commit(work, "chore: prepare the release")
    git(work, "push", "--quiet", "origin", "main" if on_main else "feature")
    if annotated:
        git(work, "tag", "-a", "-m", "a release", tag)
    else:
        git(work, "tag", tag)
    git(work, "push", "--quiet", "origin", f"refs/tags/{tag}")
    git(work, "checkout", "--quiet", "--detach", sha)
    return ReleaseRepo(work, sha, tag)


def _move_head_past_the_tag(repo: ReleaseRepo) -> None:
    """Make HEAD a later commit of ``main``, so that only HEAD and the tag's commit differ."""
    commit(repo.path, "chore: a later commit")
    git(repo.path, "push", "--quiet", "origin", "HEAD:main")
    assert git(repo.path, "rev-parse", "HEAD") != repo.sha


def _guard_steps(texts: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """The guard's steps up to the Python setup: the ones that can run without pip."""
    steps = _steps(_jobs(_parse(_texts() if texts is None else texts), RELEASE)["guard"])
    stop = next(i for i, step in enumerate(steps) if _uses(step, "actions/setup-python"))
    return steps[:stop]


def _run_guard(
    repo: ReleaseRepo, shim: Path, steps: Sequence[Mapping[str, Any]] | None = None
) -> Outcome:
    return _run_steps(
        _guard_steps() if steps is None else steps,
        repo.path,
        shim,
        {},
        {"GITHUB_REF": f"refs/tags/{repo.tag}", "GITHUB_SHA": repo.sha},
    )


@pytest.mark.integration
@pytest.mark.usefixtures("_tools_the_runner_has")
class TestTheGuardAsTheRunnerRunsIt:
    def test_a_release_on_main_with_matching_versions_passes(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        outcome = _run_guard(_release_repo(tmp_path), python_shim)
        assert (outcome.failed, outcome.status) == (None, 0)
        assert outcome.ran == [ANCESTRY_STEP, VERSION_STEP, PLAIN_TEXT_STEP]

    @pytest.mark.parametrize("annotated", [False, True])
    def test_a_tag_that_is_not_on_main_stops_before_anything_else_runs(
        self, tmp_path: Path, python_shim: Path, annotated: bool
    ) -> None:
        repo = _release_repo(tmp_path, on_main=False, annotated=annotated)
        outcome = _run_guard(repo, python_shim)
        assert outcome.ran == [ANCESTRY_STEP]
        assert outcome.failed == ANCESTRY_STEP

    def test_a_tag_named_like_the_main_branch_does_not_change_which_commit_is_main(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path, on_main=False)
        git(repo.path, "tag", "origin/main", repo.sha)
        outcome = _run_guard(repo, python_shim)
        assert outcome.ran == [ANCESTRY_STEP]
        assert outcome.failed == ANCESTRY_STEP

    def test_the_short_spelling_of_main_would_have_been_fooled_by_that_tag(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        # The test above is only worth something if it can fail: with `origin/main` the tag wins.
        steps = [dict(step) for step in _guard_steps()]
        ancestry = steps[1]
        ancestry["run"] = ancestry["run"].replace("refs/remotes/origin/main", "origin/main")
        repo = _release_repo(tmp_path, on_main=False)
        git(repo.path, "tag", "origin/main", repo.sha)
        outcome = _run_guard(repo, python_shim, steps)
        assert outcome.failed is None

    def test_the_step_fetches_main_itself_and_does_not_rely_on_the_checkout(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path)
        git(repo.path, "update-ref", "-d", "refs/remotes/origin/main")
        assert _run_guard(repo, python_shim).failed is None

    @pytest.mark.parametrize(
        ("server_json", "pyproject_version"),
        [
            pytest.param(_server_json("0.8.0"), "0.8.1", id="server-version"),
            pytest.param(
                _server_json(
                    packages=[
                        {"identifier": "a", "version": "0.8.1"},
                        {"identifier": "b", "version": "0.8.0"},
                    ]
                ),
                "0.8.1",
                id="second-package",
            ),
            pytest.param(_server_json(packages=[]), "0.8.1", id="no-packages"),
            pytest.param(
                json.dumps({"name": "x", "version": "0.8.1"}).encode(),
                "0.8.1",
                id="packages-absent",
            ),
            pytest.param(
                _server_json(packages={"a": {"version": "0.8.1"}}), "0.8.1", id="packages-object"
            ),
            pytest.param(
                _server_json(packages=[{"identifier": "a"}]), "0.8.1", id="package-without-version"
            ),
            pytest.param(_server_json(), "0.8.0", id="pyproject-version"),
            pytest.param(b"not json\n", "0.8.1", id="server-not-json"),
        ],
    )
    def test_a_version_that_is_not_the_tags_stops_the_release(
        self, tmp_path: Path, python_shim: Path, server_json: bytes, pyproject_version: str
    ) -> None:
        repo = _release_repo(tmp_path, server_json=server_json, pyproject_version=pyproject_version)
        outcome = _run_guard(repo, python_shim)
        assert outcome.failed == VERSION_STEP

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            pytest.param("0.8.0", "0.8.1", id="wrong-then-right"),
            pytest.param("0.8.1", "0.8.0", id="right-then-wrong"),
            pytest.param("0.8.1", "0.8.1", id="right-twice"),
        ],
    )
    def test_two_documents_in_server_json_stop_the_release(
        self, tmp_path: Path, python_shim: Path, first: str, second: str
    ) -> None:
        raw = _server_json(first) + _server_json(second)
        repo = _release_repo(tmp_path, server_json=raw)
        assert _run_guard(repo, python_shim).failed == VERSION_STEP

    def test_the_plain_jq_calls_would_have_let_a_wrong_document_through(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        # The test above is only worth something if it can fail: with each field read by a
        # plain `jq -e`, only the last document is judged and the wrong first one passes.
        texts = _texts()
        texts[RELEASE] = _plain_jq_checks(texts[RELEASE])
        steps = _guard_steps(texts)
        raw = _server_json("0.8.0") + _server_json("0.8.1")
        repo = _release_repo(tmp_path, server_json=raw)
        assert _run_guard(repo, python_shim, steps).failed is None

    def test_a_json_escape_is_clean_to_the_raw_scan_and_still_stops_the_release(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        escaped = SINGLE_TERM[:4] + "\\u" + f"{ord(SINGLE_TERM[4]):04x}" + SINGLE_TERM[5:]
        raw = _server_json(description="QQQQ").replace(b"QQQQ", f"about {escaped} here".encode())
        assert b"\\u" in raw
        assert SINGLE_TERM in json.loads(raw)["description"]
        repo = _release_repo(tmp_path, server_json=raw)
        # what the registry reads holds the term; the raw bytes the scan reads do not
        assert run_gate(["--tree"], repo.path).returncode == 0
        outcome = _run_guard(repo, python_shim)
        assert outcome.failed == PLAIN_TEXT_STEP
        assert_no_term(outcome.output)

    def test_a_nul_byte_in_the_changelog_stops_the_release(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path, changelog=CHANGELOG + b"\x00\n")
        assert _run_guard(repo, python_shim).failed == PLAIN_TEXT_STEP

    def test_a_nul_byte_in_server_json_stops_the_release(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        raw = _server_json(description="QQQQ").replace(b"QQQQ", b"a\x00b")
        outcome = _run_guard(_release_repo(tmp_path, server_json=raw), python_shim)
        assert outcome.failed is not None
        assert outcome.ran[-1] == outcome.failed

    @pytest.mark.parametrize(
        "bad",
        [
            pytest.param(b"\xff", id="stray-byte"),
            pytest.param(b"\xc0\x80", id="overlong"),
            pytest.param(b"\xed\xa0\x80", id="surrogate"),
            pytest.param(b"\xf4\x90\x80\x80", id="above-the-last-code-point"),
            pytest.param(b"\xe2\x82", id="truncated"),
        ],
    )
    def test_text_that_is_not_utf_8_stops_the_release_in_either_file(
        self, tmp_path: Path, python_shim: Path, bad: bytes
    ) -> None:
        in_json = _server_json(description="QQQQ").replace(b"QQQQ", b"a " + bad + b" b")
        assert b"\\" not in in_json
        assert b"\x00" not in in_json
        repo = _release_repo(tmp_path / "json", server_json=in_json)
        assert _run_guard(repo, python_shim).failed == PLAIN_TEXT_STEP
        repo = _release_repo(tmp_path / "changelog", changelog=CHANGELOG + b"a " + bad + b"\n")
        assert _run_guard(repo, python_shim).failed == PLAIN_TEXT_STEP

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(b"plain\n", id="ascii"),
            pytest.param("café 中文\n".encode(), id="multibyte"),
            pytest.param("\U0010ffff\n".encode(), id="last-code-point"),
            pytest.param("￾\n".encode(), id="noncharacter"),
            pytest.param(b"\xef\xbb\xbfwith a byte order mark\n", id="utf-8-bom"),
            pytest.param(b"a\x00b\n", id="nul"),
            pytest.param(b"\xff\n", id="stray-byte"),
            pytest.param(b"\xc0\x80\n", id="overlong"),
            pytest.param(b"\xed\xa0\x80\n", id="surrogate"),
            pytest.param(b"\xf4\x90\x80\x80\n", id="above-the-last-code-point"),
            pytest.param(b"\xf8\x88\x80\x80\x80\n", id="five-byte-form"),
            pytest.param(b"\xe2\x82\n", id="truncated"),
        ],
    )
    def test_the_plain_text_step_agrees_with_what_the_scanner_calls_text(
        self, tmp_path: Path, python_shim: Path, text: bytes
    ) -> None:
        scanner_reads_text = load_module().decode_text(text) is not None
        repo = _release_repo(tmp_path, changelog=CHANGELOG + text)
        outcome = _run_guard(repo, python_shim)
        assert (outcome.failed is None) == scanner_reads_text


# ---------------------------------------------------------------------------
# behaviour: the dispatch path of github-release.yml
# ---------------------------------------------------------------------------

STUB_SCAN = (
    "import os, pathlib\n"
    "pathlib.Path('scan-ran').write_text(os.environ.get('PUBLISH_DENYLIST', 'unset'))\n"
)


def _dispatch_steps() -> list[dict[str, Any]]:
    """The steps of the dispatch path up to and including the scan, in order."""
    steps = _steps(_jobs(_parse(_texts()), GITHUB_RELEASE)["release"])
    return steps[: _index(steps, SCAN_STEP) + 1]


def _run_dispatch(
    repo: Path, shim: Path, tag: str, denylist: str = DENYLIST, *, real_script: bool = False
) -> Outcome:
    target = repo / SCRIPT_RELATIVE
    target.parent.mkdir(exist_ok=True)
    if real_script:
        shutil.copy(SCRIPT_PATH, target)
    else:
        target.write_text(STUB_SCAN, encoding="utf-8")
    return _run_steps(
        _dispatch_steps(),
        repo,
        shim,
        {"inputs.tag": tag, "secrets.PUBLISH_DENYLIST": denylist},
    )


@pytest.mark.integration
@pytest.mark.usefixtures("_tools_the_runner_has")
class TestTheDispatchPreflight:
    def test_a_tag_on_main_reaches_the_scan_with_the_secret(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag)
        assert (outcome.failed, outcome.status) == (None, 0)
        assert outcome.ran == [TAG_PATTERN_STEP, PROVENANCE_STEP, SCAN_STEP]
        assert (repo.path / "scan-ran").read_text(encoding="utf-8") == DENYLIST

    def test_an_annotated_tag_is_read_through_to_its_commit(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path, annotated=True)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag)
        assert (outcome.failed, outcome.status) == (None, 0)

    @pytest.mark.parametrize(
        "tag",
        [
            "v0.8",
            "0.8.1",
            "v0.8.1-rc1",
            "v0.8.1 ",
            "v0.8.1\nv0.8.2",
            "v0.8.1\n",
            "vx.y.z",
            "main",
            "refs/tags/v0.8.1",
            "v0.8.1; touch injected",
            'v0.8.1" ; touch injected ; "',
            "v0.8.1$(touch injected)",
            "v0.8.1`touch injected`",
            "",
        ],
    )
    def test_a_tag_that_is_not_a_version_is_refused_before_anything_else(
        self, tmp_path: Path, python_shim: Path, tag: str
    ) -> None:
        repo = _release_repo(tmp_path)
        outcome = _run_dispatch(repo.path, python_shim, tag)
        assert outcome.ran == [TAG_PATTERN_STEP]
        assert outcome.failed == TAG_PATTERN_STEP
        assert not (repo.path / "scan-ran").exists()
        assert not (repo.path / "injected").exists()

    def test_a_head_that_is_not_the_tags_commit_is_refused_before_the_scan(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path)
        _move_head_past_the_tag(repo)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag)
        assert outcome.failed == PROVENANCE_STEP
        assert not (repo.path / "scan-ran").exists()

    def test_an_annotated_tag_whose_commit_is_not_head_is_refused_before_the_scan(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path, annotated=True)
        _move_head_past_the_tag(repo)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag)
        assert outcome.failed == PROVENANCE_STEP
        assert not (repo.path / "scan-ran").exists()

    def test_a_tag_that_is_not_on_main_is_refused_before_the_scan(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path, on_main=False)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag)
        assert outcome.failed == PROVENANCE_STEP
        assert not (repo.path / "scan-ran").exists()

    def test_a_tag_that_does_not_exist_is_refused_before_the_scan(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path)
        outcome = _run_dispatch(repo.path, python_shim, "v9.9.9")
        assert outcome.failed == PROVENANCE_STEP
        assert not (repo.path / "scan-ran").exists()

    @pytest.mark.parametrize("bad", [b"\x00", b"\xff", b"\xf4\x90\x80\x80"])
    def test_a_changelog_that_is_not_text_outside_the_selected_section_is_refused(
        self, tmp_path: Path, python_shim: Path, bad: bytes
    ) -> None:
        # the Release body is the 0.8.1 section; the bad byte sits in the older one
        repo = _release_repo(tmp_path, changelog=CHANGELOG + b"older " + bad + b" entry\n")
        outcome = _run_dispatch(repo.path, python_shim, repo.tag)
        assert outcome.failed == PROVENANCE_STEP
        assert not (repo.path / "scan-ran").exists()

    def test_no_step_before_the_scan_can_see_the_secret(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path, on_main=False)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag)
        assert outcome.failed == PROVENANCE_STEP
        assert DENYLIST not in outcome.output
        for step in _dispatch_steps()[:-1]:
            assert ENV_NAME not in (step.get("env") or {})

    def test_the_real_script_stops_a_tagged_tree_that_holds_a_term(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path)
        write_tracked(repo.path, "notes.txt", f"{SINGLE_TERM}\n")
        commit(repo.path, "chore: add notes")
        git(repo.path, "tag", "-f", repo.tag)
        git(repo.path, "push", "--quiet", "--force", "origin", "HEAD:main")
        git(repo.path, "push", "--quiet", "--force", "origin", f"refs/tags/{repo.tag}")
        outcome = _run_dispatch(repo.path, python_shim, repo.tag, real_script=True)
        assert outcome.failed == SCAN_STEP
        assert outcome.status == 1
        assert_no_term(outcome.output)

    @pytest.mark.parametrize("denylist", ["", "\n  \n"])
    def test_without_the_secret_the_scan_fails_and_does_not_pass(
        self, tmp_path: Path, python_shim: Path, denylist: str
    ) -> None:
        repo = _release_repo(tmp_path)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag, denylist, real_script=True)
        assert outcome.failed == SCAN_STEP
        assert outcome.status == 2

    def test_with_the_secret_a_clean_tag_passes_the_real_script(
        self, tmp_path: Path, python_shim: Path
    ) -> None:
        repo = _release_repo(tmp_path)
        outcome = _run_dispatch(repo.path, python_shim, repo.tag, real_script=True)
        assert (outcome.failed, outcome.status) == (None, 0)


# ---------------------------------------------------------------------------
# behaviour: the shell block of ci.yml
# ---------------------------------------------------------------------------


def _ci_scan_step() -> dict[str, Any]:
    jobs = _jobs(_parse(_texts()), CI)
    steps = [
        step
        for step in jobs["private-name-scan"]["steps"]
        if SCRIPT_RELATIVE in str(step.get("run", ""))
    ]
    assert len(steps) == 1
    scan: dict[str, Any] = steps[0]
    return scan


@pytest.mark.integration
class TestTheCiShellBlock:
    @pytest.fixture
    def ci_checkout(self, tmp_path: Path) -> Path:
        repo = clean_repo(tmp_path / "ci-repo")
        (repo / "scripts").mkdir()
        shutil.copy(SCRIPT_PATH, repo / SCRIPT_RELATIVE)
        git(repo, "add", SCRIPT_RELATIVE)
        commit(repo, "chore: add the gate")
        return repo

    def _run_step(
        self, repo: Path, shim: Path, denylist: str | None
    ) -> subprocess.CompletedProcess[str]:
        env = clean_environment(denylist)
        env["PATH"] = f"{shim}{os.pathsep}{env.get('PATH', '')}"
        return subprocess.run(  # noqa: S603
            ["bash", "-e", "-c", _ci_scan_step()["run"]],  # noqa: S607
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    @pytest.mark.parametrize("denylist", [None, ""])
    def test_without_the_secret_the_step_says_so_and_succeeds(
        self, ci_checkout: Path, python_shim: Path, denylist: str | None
    ) -> None:
        write_tracked(ci_checkout, "notes.txt", f"{SINGLE_TERM}\n")
        completed = self._run_step(ci_checkout, python_shim, denylist)
        assert completed.returncode == 0
        assert completed.stdout.startswith("::notice::")
        assert "skipped" in completed.stdout
        assert "clean" not in completed.stdout

    def test_with_the_secret_a_clean_tree_passes(
        self, ci_checkout: Path, python_shim: Path
    ) -> None:
        completed = self._run_step(ci_checkout, python_shim, DENYLIST)
        assert (completed.returncode, completed.stderr) == (0, "")
        assert "clean (tree)" in completed.stdout

    def test_with_the_secret_a_hit_fails_the_step(
        self, ci_checkout: Path, python_shim: Path
    ) -> None:
        write_tracked(ci_checkout, "notes.txt", f"{SINGLE_TERM}\n")
        completed = self._run_step(ci_checkout, python_shim, DENYLIST)
        assert completed.returncode == 1
        assert_no_term(completed.stdout, completed.stderr)

    def test_with_a_blank_secret_the_step_fails_instead_of_passing(
        self, ci_checkout: Path, python_shim: Path
    ) -> None:
        completed = self._run_step(ci_checkout, python_shim, "\n")
        assert completed.returncode == 2
