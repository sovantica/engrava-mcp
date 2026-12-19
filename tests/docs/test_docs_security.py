"""The security policy and the release paragraph of the contributor guide say what they must.

``SECURITY.md`` is the file GitHub shows under "Report a vulnerability", so its scope list is
checked line by line, and the one address a reporter is given lives there and nowhere else:
``CONTRIBUTING.md`` points to the policy and names no second address. The "Releases" section of
``CONTRIBUTING.md`` is the public account of the publish gate: it names the secret and the script
the release workflow runs, is one paragraph, and says the release fails without the secret.

Each rule is a function of the text, so the tests below also put broken text through it and
require the rule to fail, after a baseline in which the real files pass.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pytest
import yaml

from tests._shell_command import script_argv
from tests.docs.registry import REPO_ROOT

SECURITY = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
CONTRIBUTING = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
RELEASE = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

#: The in-scope list of the policy, exactly: the package and its source, and the registry entry.
EXPECTED_IN_SCOPE = [
    "- The `engrava-mcp` Python package on PyPI and its source in this repository.",
    "- Its entry in the MCP Registry.",
]
REPORTING_ADDRESS = "security@engrava.ai"
SECRET = "PUBLISH_DENYLIST"  # noqa: S105
SCRIPT = "scripts/check_publish_denylist.py"
POLICY_LINK = "[SECURITY.md](SECURITY.md)"
ADVISORY_URL = "https://github.com/sovantica/engrava-mcp/security/advisories"
ENGRAVA_POLICY_URL = "https://github.com/sovantica/engrava/blob/main/SECURITY.md"
#: The whole sentence of the Releases paragraph that says the release stops without the secret.
RELEASE_FAILS_SENTENCE = (
    "The release workflow fails when the secret is missing; CI on a pull request from a fork "
    "has no secrets and skips the check with a notice."
)
_INLINE_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_REFERENCE_LINK = re.compile(r"\[([^\]]+)\]\[([^\]]*)\]")
_DEFINITION = re.compile(r"^\[([^\]]+)\]:[ \t]*(\S+)[ \t]*$", re.MULTILINE)
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _section(text: str, heading: str) -> str | None:
    """Return the body of a level-two section, up to the next level-two heading."""
    match = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    return None if match is None else match.group(1)


def links_in(section: str, document: str) -> list[tuple[str, str]]:
    """Return the ``(text, destination)`` of every link in a section, inline or by reference.

    A reference is resolved against the definitions of the whole document, case-insensitively,
    and a collapsed reference (``[text][]``) is looked up by its text. A reference with no
    definition has the destination ``""``.
    """
    definitions = {label.lower(): dest for label, dest in _DEFINITION.findall(document)}
    found = [(match[1], match[2]) for match in _INLINE_LINK.finditer(section)]
    for match in _REFERENCE_LINK.finditer(section):
        label = (match[2] or match[1]).lower()
        found.append((match[1], definitions.get(label, "")))
    return found


def security_problems(text: str) -> list[str]:
    """List what is wrong with a ``SECURITY.md`` text; an empty list means it is right."""
    problems: list[str] = []
    in_scope = _section(text, "In scope")
    if in_scope is None:
        problems.append("there is no 'In scope' section")
    elif [line for line in in_scope.splitlines() if line.strip()] != EXPECTED_IN_SCOPE:
        problems.append("the in-scope list is not exactly the package and its registry entry")
    out_of_scope = _section(text, "Out of scope")
    if out_of_scope is None or not out_of_scope.strip():
        problems.append("the 'Out of scope' section is missing or empty")
    reporting = _section(text, "Reporting")
    if reporting is None or REPORTING_ADDRESS not in reporting:
        problems.append(f"the 'Reporting' section does not name {REPORTING_ADDRESS}")
    channel = _section(text, "Out-of-band channel") or ""
    if ("GitHub Security Advisory", ADVISORY_URL) not in links_in(channel, text):
        problems.append(
            f"the advisory link in 'Out-of-band channel' does not lead to {ADVISORY_URL}"
        )
    exclusion = ("the engrava security policy", ENGRAVA_POLICY_URL)
    if exclusion not in links_in(out_of_scope or "", text):
        problems.append(
            f"the engrava policy link in 'Out of scope' does not lead to {ENGRAVA_POLICY_URL}"
        )
    return problems


def releases_problems(text: str) -> list[str]:
    """List what is wrong with the 'Releases' section of a ``CONTRIBUTING.md`` text."""
    body = _section(text, "Releases")
    if body is None:
        return ["there is no 'Releases' section"]
    problems: list[str] = []
    if f"`{SECRET}`" not in body:
        problems.append(f"the section does not name the secret `{SECRET}`")
    if f"`{SCRIPT}`" not in body:
        problems.append(f"the section does not name the script `{SCRIPT}`")
    if len([part for part in _BLANK_LINE.split(body.strip()) if part.strip()]) != 1:
        problems.append("the section is not one paragraph")
    sentences = re.split(r"(?<=[.!?]) ", " ".join(body.split()))
    if RELEASE_FAILS_SENTENCE not in sentences:
        problems.append(
            "the section does not say, as a whole sentence, that the release workflow "
            "fails when the secret is missing"
        )
    return problems


def gate_problems(workflow_text: str) -> list[str]:
    """List what is wrong with how a ``release.yml`` text runs the check with the secret."""
    workflow = yaml.safe_load(workflow_text)
    steps = workflow["jobs"]["denylist"]["steps"]
    scan = next((step for step in steps if script_argv(step.get("run"), SCRIPT)), None)
    if scan is None:
        return [f"no step of the 'denylist' job runs {SCRIPT} as a command"]
    if scan.get("env", {}).get(SECRET) != "${{ secrets." + SECRET + " }}":
        return [f"the step that runs {SCRIPT} does not read {SECRET} from the repository secret"]
    return []


def pointer_problems(text: str) -> list[str]:
    """List what is wrong with how a ``CONTRIBUTING.md`` text sends a reporter to the policy."""
    problems: list[str] = []
    reporting = _section(text, "Reporting Issues")
    if reporting is None or POLICY_LINK not in reporting:
        problems.append(f"'Reporting Issues' does not link {POLICY_LINK}")
    if _EMAIL.search(text):
        problems.append("the guide names an email address; the address lives in SECURITY.md")
    return problems


def test_the_security_policy_is_what_the_repository_promises() -> None:
    """The real ``SECURITY.md`` has the exact scope list, an out-of-scope list and the address."""
    assert security_problems(SECURITY) == []


def test_the_policy_gives_one_address_for_product_reports_and_one_for_the_rest() -> None:
    """Only the product address and the studio-wide one appear, each in its own section."""
    assert sorted(set(_EMAIL.findall(SECURITY))) == ["security@engrava.ai", "security@sovantica.ai"]
    assert "security@sovantica.ai" in (_section(SECURITY, "Out of scope") or "")
    assert "security@sovantica.ai" not in (_section(SECURITY, "Reporting") or "")


def test_the_policy_names_the_private_advisory_channel_of_this_repository() -> None:
    """A reporter who cannot use email is sent to this repository's own advisories page."""
    channel = _section(SECURITY, "Out-of-band channel")
    assert channel is not None
    assert ("GitHub Security Advisory", ADVISORY_URL) in links_in(channel, SECURITY)
    assert "private" in channel


def test_the_contributor_guide_points_to_the_policy_and_gives_no_address() -> None:
    """``CONTRIBUTING.md`` links ``SECURITY.md`` and carries no email address of its own."""
    assert pointer_problems(CONTRIBUTING) == []
    assert (REPO_ROOT / "SECURITY.md").is_file()


def test_the_releases_section_describes_the_publish_gate() -> None:
    """The section names the secret and the script, is one paragraph, and says it fails."""
    assert releases_problems(CONTRIBUTING) == []


def test_the_secret_and_the_script_the_guide_names_are_the_ones_the_release_runs() -> None:
    """The names in the guide are the ones the release workflow reads and calls, not stale ones."""
    assert (REPO_ROOT / SCRIPT).is_file()
    assert gate_problems(RELEASE) == []


def test_the_testing_section_says_the_release_tests_need_jq_iconv_and_git() -> None:
    """A contributor without ``jq`` is told why the release-workflow tests error."""
    body = _section(CONTRIBUTING, "Quality Standards")
    assert body is not None
    text = " ".join(body.split())
    for tool in ("`jq`", "`iconv`", "`git`"):
        assert tool in text
    assert "fail, not skip" in text


_Break = tuple[str, Callable[[str], str], str]


def _once(old: str, new: str) -> Callable[[str], str]:
    """Make a mutation that replaces one exact occurrence, and fails if there is none."""

    def apply(text: str) -> str:
        assert text.count(old) == 1, f"the mutation target is not unique: {old!r}"
        return text.replace(old, new)

    return apply


SECURITY_BREAKS: list[_Break] = [
    (
        "a third scope line",
        _once(EXPECTED_IN_SCOPE[1], EXPECTED_IN_SCOPE[1] + "\n- The website."),
        "in-scope list",
    ),
    ("a scope line gone", _once(EXPECTED_IN_SCOPE[1] + "\n", ""), "in-scope list"),
    (
        "a scope line reworded",
        _once("source in this repository", "source anywhere"),
        "in-scope list",
    ),
    ("no scope section", _once("## In scope", "## Scope"), "no 'In scope'"),
    (
        "the out-of-scope body emptied",
        lambda t: re.sub(
            r"(## Out of scope\n)(.*?)(?=^## )", r"\1\n", t, flags=re.DOTALL | re.MULTILINE
        ),
        "'Out of scope'",
    ),
    ("no out-of-scope section", _once("## Out of scope", "## Elsewhere"), "'Out of scope'"),
    (
        "the reporting address changed",
        _once("**security@engrava.ai**", "**security@example.org**"),
        "'Reporting'",
    ),
    (
        "the advisory link points to the other product's policy",
        _once(
            "[GitHub Security Advisory][advisories]", "[GitHub Security Advisory][engrava-policy]"
        ),
        "advisory link",
    ),
    (
        "the advisory reference is defined as the other product's policy",
        _once(
            "[advisories]: https://github.com/sovantica/engrava-mcp/security/advisories",
            "[advisories]: https://github.com/sovantica/engrava/blob/main/SECURITY.md",
        ),
        "advisory link",
    ),
    (
        "the advisory link is an inline link elsewhere",
        _once(
            "[GitHub Security Advisory][advisories]",
            "[GitHub Security Advisory](https://github.com/sovantica/engrava/security/advisories)",
        ),
        "advisory link",
    ),
    (
        "the engrava link points to this product's advisories",
        _once(
            "[the engrava security policy][engrava-policy]",
            "[the engrava security policy][advisories]",
        ),
        "engrava policy link",
    ),
    (
        "the engrava link is gone",
        _once("[the engrava security policy][engrava-policy]", "the engrava security policy"),
        "engrava policy link",
    ),
]

CONTRIBUTING_BREAKS: list[_Break] = [
    ("no releases section", _once("## Releases", "## Publishing"), "no 'Releases'"),
    (
        "the secret not named",
        _once("`PUBLISH_DENYLIST`", "the"),
        "the secret",
    ),
    (
        "the script not named",
        _once("`scripts/check_publish_denylist.py`", "the check script"),
        "the script",
    ),
    (
        "a second paragraph",
        _once("with a notice.\n", "with a notice.\n\nAnother paragraph.\n"),
        "one paragraph",
    ),
    (
        "the failure sentence negated",
        _once("The release workflow fails when", "The release workflow never fails when"),
        "fails when the secret",
    ),
    (
        "a second paragraph after a line of spaces",
        _once("with a notice.\n", "with a notice.\n  \t\nAnother paragraph.\n"),
        "one paragraph",
    ),
    (
        "the failure not stated",
        _once("fails when the secret is missing", "may stop"),
        "fails when the secret",
    ),
]

POINTER_BREAKS: list[_Break] = [
    (
        "the link to the policy removed",
        _once("[SECURITY.md](SECURITY.md)", "the policy"),
        "does not link",
    ),
    (
        "a second address added",
        _once("do not file a public issue", "email help@example.org instead of a public issue"),
        "email address",
    ),
]


GATE_RUN = f"python3 {SCRIPT} --tree --history"
GATE_SECRET = "PUBLISH_DENYLIST: ${{ secrets.PUBLISH_DENYLIST }}"  # noqa: S105
GATE_BREAKS: list[_Break] = [
    (
        "a backup copy of the script",
        _once(GATE_RUN, f"python3 {SCRIPT}.bak --tree --history"),
        "as a command",
    ),
    (
        "the script only named by echo",
        _once(GATE_RUN, f"echo {SCRIPT}"),
        "as a command",
    ),
    (
        "the secret read from another name",
        _once(
            f"{GATE_SECRET}\n        run: {GATE_RUN}",
            f"PUBLISH_DENYLIST: x\n        run: {GATE_RUN}",
        ),
        "repository secret",
    ),
]


def _ids(breaks: list[_Break]) -> list[str]:
    return [name for name, _mutate, _expected in breaks]


@pytest.mark.parametrize(("name", "mutate", "expected"), SECURITY_BREAKS, ids=_ids(SECURITY_BREAKS))
def test_a_broken_security_policy_is_refused(
    name: str, mutate: Callable[[str], str], expected: str
) -> None:
    """Each change to the policy fails the rule it breaks (and the real file passes)."""
    assert security_problems(SECURITY) == []
    problems = security_problems(mutate(SECURITY))
    assert any(expected in problem for problem in problems), f"{name}: {problems}"


@pytest.mark.parametrize(
    ("name", "mutate", "expected"), CONTRIBUTING_BREAKS, ids=_ids(CONTRIBUTING_BREAKS)
)
def test_a_broken_releases_section_is_refused(
    name: str, mutate: Callable[[str], str], expected: str
) -> None:
    """Each change to the paragraph fails the rule it breaks (and the real file passes)."""
    assert releases_problems(CONTRIBUTING) == []
    problems = releases_problems(mutate(CONTRIBUTING))
    assert any(expected in problem for problem in problems), f"{name}: {problems}"


@pytest.mark.parametrize(("name", "mutate", "expected"), POINTER_BREAKS, ids=_ids(POINTER_BREAKS))
def test_a_guide_that_does_not_point_to_the_policy_is_refused(
    name: str, mutate: Callable[[str], str], expected: str
) -> None:
    """Dropping the link, or adding an address of its own, fails the pointer rule."""
    assert pointer_problems(CONTRIBUTING) == []
    problems = pointer_problems(mutate(CONTRIBUTING))
    assert any(expected in problem for problem in problems), f"{name}: {problems}"


@pytest.mark.parametrize(("name", "mutate", "expected"), GATE_BREAKS, ids=_ids(GATE_BREAKS))
def test_a_release_step_that_does_not_run_the_check_with_the_secret_is_refused(
    name: str, mutate: Callable[[str], str], expected: str
) -> None:
    """Only a step that runs the exact script, with the secret, is the gate the guide names."""
    assert gate_problems(RELEASE) == []
    problems = gate_problems(mutate(RELEASE))
    assert any(expected in problem for problem in problems), f"{name}: {problems}"
