"""The registry manifest declares every environment variable the server reads.

``server.json`` lists the variables a host fills in. A hand-written list of the
expected ones (``EXPECTED_DECLARATIONS`` in ``test_server_manifest``) cannot notice a
variable nobody remembered to add to it, which is how ``ENGRAVA_MCP_DEBUG`` shipped
undeclared. This guard reads the package itself instead and compares, in both
directions, what it reads with what the manifest declares.

How the guard sees a variable is in ``tests/_environment_reads.py``: it collects names
that appear as literals and names Python bound at import, and never resolves which
name a constant is bound to, so no statement is rejected for its shape.

Limits, stated so that nobody reads more into a green run than it says:

* A name assembled at call time (``"ENGRAVA_" + suffix``, an f-string) is a dynamic
  read and needs an entry in ``ALLOWED_DYNAMIC_READS``, but its value is not seen.
* A name read from a mapping copied out of ``os.environ``, a constant exported only
  through a lazy module ``__getattr__`` that no import materialised, and a variable
  read by a dependency (engrava, the MCP SDK) are outside what the package's own
  source shows. Engrava's own variables are engrava's to declare.
* The guard sees a ``*_ENV_VAR`` name bound by an assignment (unpacking included) and a
  loop variable. It does not see the bindings below, so a function-local read through
  them passes::

      def probe():
          if (X_ENV_VAR := "CI"):  # walrus; augmented assignment is the same gap
              return os.getenv(X_ENV_VAR)

      def probe():
          with nullcontext("CI") as X_ENV_VAR:  # ``import ... as X_ENV_VAR`` too
              return os.getenv(X_ENV_VAR)

* A reviewed table entry reviews one occurrence: a second site that matches it fails as
  ambiguous, so two identical dynamic reads in one function need a restructure, not a
  second entry. A comprehension over a literal tuple is a dynamic read, not expanded.
* The guard is for an honest contributor adding a variable the ordinary ways. It is
  not a sandbox.

Every test here reads the installed package's real files, the repository manifest or
the import system, so the module is marked ``integration``.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from engrava_mcp import config as config_module
from engrava_mcp.config import CONFIG_ENV_VAR
from tests._environment_reads import (
    ALIASED,
    AMBIGUOUS,
    COMPUTED,
    DYNAMIC,
    HELPER_REFERENCE,
    NO_REASON,
    NOT_A_STRING,
    OUTSIDE_MODULE_SCOPE,
    STALE,
    UNDECLARED,
    UNREAD,
    ComputedValue,
    DynamicRead,
    Observation,
    compare_with_manifest,
    package_directory,
    scan_imports,
    scan_source,
)
from tests.test_server_manifest import EXPECTED_DECLARATIONS, REPO_ROOT

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

pytestmark = pytest.mark.integration

PACKAGE = "engrava_mcp"

#: The reads of the environment whose variable name the source does not show, each with
#: why it is allowed. The read helpers are the functions named here: every call to one of
#: them, anywhere in the package, is classified by its argument like a direct read, so a
#: new caller that passes a literal is checked and a new helper that forwards its
#: parameter fails until it is entered. An entry that matches no site, or has no reason,
#: fails.
ALLOWED_DYNAMIC_READS: Mapping[DynamicRead, str] = {
    DynamicRead("provider.py", "_normalised_value", "name"): (
        "the one function that reads a switch from the environment; each caller's argument "
        "is checked at its call site"
    ),
    DynamicRead("provider.py", "_env_var_enabled", "name"): (
        "forwards its parameter to _normalised_value; each caller's argument is checked at "
        "its call site"
    ),
}

#: ``*_ENV_VAR`` assignments whose value is computed, each with why it is allowed. None
#: today. Import sees only the branch this platform takes, so a computed value is
#: reviewed before it is accepted; an entry that matches no site, or has no reason, fails.
ALLOWED_COMPUTED_ENV_VARS: Mapping[ComputedValue, str] = {}


def _declared_names(manifest: Path) -> set[str]:
    """Read the declared variable names off a manifest's first package."""
    document = json.loads(manifest.read_text(encoding="utf-8"))
    return {entry["name"] for entry in document["packages"][0]["environmentVariables"]}


DECLARED = _declared_names(REPO_ROOT / "server.json")


@pytest.fixture(scope="module")
def imported() -> Observation:
    """The import observation of the unmodified real package, taken once.

    Returns:
        The observation, after checking that the source scan, the import observation, the
        manifest and ``EXPECTED_DECLARATIONS`` agree.

    """
    observation = scan_imports(PACKAGE)
    assert observation.problems == []
    combined = scan_source(
        package_directory(PACKAGE), ALLOWED_DYNAMIC_READS, ALLOWED_COMPUTED_ENV_VARS
    ).merge(observation)
    problems = [*combined.problems, *compare_with_manifest(combined.names, DECLARED)]
    assert problems == [], "\n".join(problems)
    assert set(combined.names) == set(EXPECTED_DECLARATIONS)
    return observation


def _problems(
    package_dir: Path,
    imported_baseline: Observation,
    *,
    declared: set[str] | None = None,
    dynamic: Mapping[DynamicRead, str] = ALLOWED_DYNAMIC_READS,
    computed: Mapping[ComputedValue, str] = ALLOWED_COMPUTED_ENV_VARS,
) -> list[str]:
    """Run the source observations over a copy, add the real import observation, compare.

    A copy is not imported, so a source mutation is judged together with the import
    observation of the package it was copied from, the way the real guard judges both.

    Returns:
        Every refusal, then every difference from the declared names.

    """
    observation = scan_source(package_dir, dynamic, computed).merge(imported_baseline)
    names = DECLARED if declared is None else declared
    return [*observation.problems, *compare_with_manifest(observation.names, names)]


def _guard_problems() -> list[str]:
    """Run all three observations over the real package and compare with the manifest.

    Returns:
        Every refusal, then every difference from the declared names.

    """
    observed = scan_source(
        package_directory(PACKAGE), ALLOWED_DYNAMIC_READS, ALLOWED_COMPUTED_ENV_VARS
    ).merge(scan_imports(PACKAGE))
    return [*observed.problems, *compare_with_manifest(observed.names, DECLARED)]


def _assert_problem(problems: list[str], *fragments: str) -> None:
    """Assert that one single problem carries every fragment: category, name, location."""
    assert any(all(fragment in problem for fragment in fragments) for problem in problems), (
        f"no problem carries {fragments}; the problems are:\n" + "\n".join(problems)
    )


def _copy_package(tmp_path: Path, imported_baseline: Observation) -> Path:
    """Copy the package into ``tmp_path`` and check the copy is healthy before any change.

    Returns:
        The copy's directory.

    """
    destination = tmp_path / PACKAGE
    shutil.copytree(
        package_directory(PACKAGE), destination, ignore=shutil.ignore_patterns("__pycache__")
    )
    assert _problems(destination, imported_baseline) == []
    return destination


def _lines(*lines: str) -> str:
    """Join source lines into the text of a module."""
    return "\n".join(lines) + "\n"


def test_baseline_observed_names_equal_the_table_and_the_manifest(imported: Observation) -> None:
    """On the real package every observation agrees with the table and the manifest."""
    observed = scan_source(
        package_directory(PACKAGE), ALLOWED_DYNAMIC_READS, ALLOWED_COMPUTED_ENV_VARS
    ).merge(imported)
    problems = [*observed.problems, *compare_with_manifest(observed.names, DECLARED)]

    assert problems == [], "\n".join(problems)
    assert set(observed.names) == set(EXPECTED_DECLARATIONS)
    assert set(observed.names) == DECLARED


#: A computed value whose branch import cannot see, as the source writes it.
_CONDITIONAL = '"LOCALAPPDATA" if sys.platform == "win32" else "XDG_CACHE_HOME"'

# (what the snippet does, the new module's text, the problems it must produce). A problem
# is asked for by its category, the name (or the offending source) and the location, all
# in the same line, so that a failure for another reason does not pass.
FAILING_SNIPPETS = {
    "literal name in an untaken branch": (
        'if False:\n    LEGACY = "ENGRAVA_X"\n',
        ((UNDECLARED, "ENGRAVA_X", "probe.py:2"),),
    ),
    "literal name in a function": (
        'def probe():\n    return "ENGRAVA_X"\n',
        ((UNDECLARED, "ENGRAVA_X", "probe.py:2"),),
    ),
    "literal names in a tuple argument": (
        'print(("ENGRAVA_T", "ENGRAVA_U"))\n',
        ((UNDECLARED, "ENGRAVA_T", "probe.py:1"), (UNDECLARED, "ENGRAVA_U", "probe.py:1")),
    ),
    "environ.get of a project name": (
        'import os\nos.environ.get("ENGRAVA_X")\n',
        ((UNDECLARED, "ENGRAVA_X", "probe.py:2"),),
    ),
    "environ.get of a name with another prefix": (
        'import os\nos.environ.get("CI")\n',
        ((UNDECLARED, "CI", "probe.py:2"),),
    ),
    "getenv of a name with another prefix": (
        'import os\nos.getenv("OTHER")\n',
        ((UNDECLARED, "OTHER", "probe.py:2"),),
    ),
    "getenv imported by name": (
        'from os import getenv\ngetenv("Y")\n',
        ((UNDECLARED, "Y", "probe.py:2"),),
    ),
    "environ subscript": (
        'import os\nos.environ["Z"]\n',
        ((UNDECLARED, "Z", "probe.py:2"),),
    ),
    "environ.pop": (
        'import os\nos.environ.pop("P", None)\n',
        ((UNDECLARED, "P", "probe.py:2"),),
    ),
    "putenv": (
        'import os\nos.putenv("Q", "1")\n',
        ((UNDECLARED, "Q", "probe.py:2"),),
    ),
    "membership test on environ": (
        'import os\nif "CI" in os.environ:\n    pass\n',
        ((UNDECLARED, "CI", "probe.py:2"),),
    ),
    "negative membership test on environ.keys()": (
        'import os\nx = "CI" not in os.environ.keys()\n',
        ((UNDECLARED, "CI", "probe.py:2"),),
    ),
    "loop over a literal tuple with other names": (
        'import os\nfor name in ("OTHER_A", "OTHER_B"):\n    os.environ.get(name)\n',
        ((UNDECLARED, "OTHER_A", "probe.py:2"), (UNDECLARED, "OTHER_B", "probe.py:2")),
    ),
    "a *_ENV_VAR loop variable over a literal tuple": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    for KEY_ENV_VAR in ("CI",):',
            "        return os.getenv(KEY_ENV_VAR)",
        ),
        ((UNDECLARED, "CI", "probe.py:5"),),
    ),
    "an inner loop over a non-literal rebinding a name an outer literal loop binds": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    for name in ("ENGRAVA_DB_PATH",):',
            '        for name in iter(["CI"]):',
            "            return os.getenv(name)",
        ),
        ((DYNAMIC, "(name) in probe", "probe.py:7"),),
    ),
    "a comprehension target shadowing an outer literal loop variable": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    for name in ("ENGRAVA_DB_PATH",):',
            '        return [os.getenv(name) for name in iter(["CI"])]',
        ),
        ((DYNAMIC, "(name) in probe", "probe.py:6"),),
    ),
    "a *_ENV_VAR loop variable over a non-literal": (
        _lines(
            "import os",
            "",
            "",
            "def probe(pairs):",
            "    for KEY_ENV_VAR, other in pairs:",
            "        return os.getenv(KEY_ENV_VAR)",
        ),
        ((DYNAMIC, "(KEY_ENV_VAR) in probe", "probe.py:6"),),
    ),
    "a loop variable that is itself bound by a literal loop": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    for KEY_ENV_VAR in ("CI",):',
            "        for name in (KEY_ENV_VAR,):",
            "            return os.getenv(name)",
        ),
        ((UNDECLARED, "CI", "probe.py:5"),),
    ),
    "a loop variable that is itself bound by a non-literal loop": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    for KEY_ENV_VAR in iter(["CI"]):',
            "        for name in (KEY_ENV_VAR,):",
            "            return os.getenv(name)",
        ),
        ((DYNAMIC, "(KEY_ENV_VAR) in probe", "probe.py:7"),),
    ),
    "a trailing *_ENV_VAR target after a starred one": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    *rest, A_ENV_VAR = ("ENGRAVA_DB_PATH", "CI")',
            "    return os.getenv(A_ENV_VAR)",
        ),
        ((UNDECLARED, "CI", "probe.py:5"),),
    ),
    "a starred remainder that is a *_ENV_VAR target": (
        'A_ENV_VAR, *B_ENV_VAR = ("ENGRAVA_DB_PATH", "x", "y")\n',
        ((COMPUTED, "B_ENV_VAR", '(A_ENV_VAR, *B_ENV_VAR = ("ENGRAVA_DB_PATH"', "probe.py:1"),),
    ),
    "a read helper called with a literal": (
        'from engrava_mcp.provider import _env_var_enabled\n_env_var_enabled("CI")\n',
        ((UNDECLARED, "CI", "probe.py:2"),),
    ),
    "a read helper imported under another name": (
        _lines(
            "from engrava_mcp.provider import _env_var_enabled as flag",
            "",
            "",
            "def probe():",
            '    return flag("CI")',
        ),
        ((ALIASED, "_env_var_enabled is imported as flag", "probe.py:1"),),
    ),
    "a read helper bound to another name": (
        _lines(
            "from engrava_mcp.provider import _env_var_enabled",
            "",
            "check = _env_var_enabled",
            'check("CI")',
        ),
        ((HELPER_REFERENCE, "_env_var_enabled", "probe.py:3"),),
    ),
    "a name held by a constant that does not follow the naming rule": (
        'import os\nCACHE_KEY = "XDG_CACHE_HOME"\nos.getenv(CACHE_KEY)\n',
        ((DYNAMIC, "(CACHE_KEY) in <module>", "probe.py:3"),),
    ),
    "a name held by a module-level *_ENV_VAR constant": (
        'import os\nCACHE_ENV_VAR = "XDG_CACHE_HOME"\nos.getenv(CACHE_ENV_VAR)\n',
        ((UNDECLARED, "XDG_CACHE_HOME", "probe.py:2"),),
    ),
    "a name held by a function-local *_ENV_VAR constant": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    CACHE_ENV_VAR = "XDG_CACHE_HOME"',
            "    return os.getenv(CACHE_ENV_VAR)",
        ),
        ((UNDECLARED, "XDG_CACHE_HOME", "probe.py:5"),),
    ),
    "names unpacked into function-local *_ENV_VAR constants": (
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    A_ENV_VAR, B_ENV_VAR = "CI", "OTHER"',
            "    return os.getenv(A_ENV_VAR)",
        ),
        ((UNDECLARED, "CI", "probe.py:5"), (UNDECLARED, "OTHER", "probe.py:5")),
    ),
    "names unpacked from a list into *_ENV_VAR constants": (
        'import os\n[A_ENV_VAR, (B_ENV_VAR, C)] = ["CI", ("OTHER", 1)]\nos.getenv(A_ENV_VAR)\n',
        ((UNDECLARED, "CI", "probe.py:2"), (UNDECLARED, "OTHER", "probe.py:2")),
    ),
    "names unpacked from a call into *_ENV_VAR constants": (
        "A_ENV_VAR, B_ENV_VAR = pair()\n",
        (
            (COMPUTED, "A_ENV_VAR", "(A_ENV_VAR, B_ENV_VAR = pair())", "probe.py:1"),
            (COMPUTED, "B_ENV_VAR", "(A_ENV_VAR, B_ENV_VAR = pair())", "probe.py:1"),
        ),
    ),
    "a starred unpacking into a *_ENV_VAR constant": (
        "*A_ENV_VAR, B = pair()\n",
        ((COMPUTED, "A_ENV_VAR", "(*A_ENV_VAR, B = pair())", "probe.py:1"),),
    ),
    "a computed function-local *_ENV_VAR constant": (
        'def probe():\n    CACHE_ENV_VAR = "A" if probe else "B"\n',
        ((COMPUTED, "CACHE_ENV_VAR", "probe.py:2"),),
    ),
    "a computed module-level *_ENV_VAR constant": (
        _lines("import sys", f"CACHE_ENV_VAR = {_CONDITIONAL}"),
        ((COMPUTED, "CACHE_ENV_VAR", "probe.py:2"),),
    ),
    "a *_ENV_VAR forward in a class": (
        _lines(
            "from engrava_mcp.config import CONFIG_ENV_VAR",
            "",
            "",
            "class Probe:",
            "    A_ENV_VAR = CONFIG_ENV_VAR",
        ),
        ((OUTSIDE_MODULE_SCOPE, "A_ENV_VAR", "probe.py:5"),),
    ),
    "bulk read: dict(environ)": (
        "import os\ncopy = dict(os.environ)\n",
        ((DYNAMIC, "(dict(os.environ))", "probe.py:2"),),
    ),
    "bulk read: environ.items()": (
        "import os\npairs = os.environ.items()\n",
        ((DYNAMIC, "(os.environ.items())", "probe.py:2"),),
    ),
    "bulk read: iteration": (
        "import os\nfor name in os.environ:\n    pass\n",
        ((DYNAMIC, "(for name in os.environ)", "probe.py:2"),),
    ),
    "an alias of getenv": (
        'from os import getenv as env\nenv("CI")\n',
        ((ALIASED, "getenv is imported as env", "probe.py:1"),),
    ),
    "an alias of environ": (
        "from os import environ as variables\n",
        ((ALIASED, "environ is imported as variables", "probe.py:1"),),
    ),
    "getenv bound to a name": (
        "import os\nread = os.getenv\n",
        ((DYNAMIC, "(read = os.getenv)", "probe.py:2"),),
    ),
}


@pytest.mark.parametrize("case", FAILING_SNIPPETS)
def test_a_new_read_in_a_new_module_fails_with_its_location(
    case: str, tmp_path: Path, imported: Observation
) -> None:
    """Each listed way of reading a variable fails, in its own category, name and place."""
    snippet, expected = FAILING_SNIPPETS[case]
    package = _copy_package(tmp_path, imported)
    (package / "probe.py").write_text(snippet, encoding="utf-8")

    problems = _problems(package, imported)

    for fragments in expected:
        _assert_problem(problems, *fragments)


def test_a_third_name_in_the_loop_over_the_store_variables_fails(
    tmp_path: Path, imported: Observation
) -> None:
    """The loop in ``server.main`` is read element by element, so a new element is checked."""
    package = _copy_package(tmp_path, imported)
    server = package / "server.py"
    text = server.read_text(encoding="utf-8")
    loop = "for variable in (CONFIG_ENV_VAR, DB_PATH_ENV_VAR):"
    assert text.count(loop) == 1
    server.write_text(
        text.replace(loop, 'for variable in (CONFIG_ENV_VAR, DB_PATH_ENV_VAR, "DATABASE_URL"):'),
        encoding="utf-8",
    )

    _assert_problem(_problems(package, imported), UNDECLARED, "DATABASE_URL", "server.py:")


def test_a_new_dynamic_read_inside_an_approved_function_fails(
    tmp_path: Path, imported: Observation
) -> None:
    """A lambda is a function of its own: it does not inherit the approval around it."""
    package = _copy_package(tmp_path, imported)
    provider = package / "provider.py"
    text = provider.read_text(encoding="utf-8")
    original = '    return os.environ.get(name, "").strip().lower()\n'
    assert text.count(original) == 1
    provider.write_text(
        text.replace(original, "    read = lambda name: os.getenv(name)\n" + original),
        encoding="utf-8",
    )

    _assert_problem(_problems(package, imported), DYNAMIC, "(name) in <lambda>", "provider.py:")


def test_a_constant_that_is_declared_passes(tmp_path: Path, imported: Observation) -> None:
    """The same read through a ``*_ENV_VAR`` constant passes once the manifest declares it."""
    package = _copy_package(tmp_path, imported)
    (package / "probe.py").write_text(
        'import os\nCACHE_ENV_VAR = "XDG_CACHE_HOME"\nos.getenv(CACHE_ENV_VAR)\n',
        encoding="utf-8",
    )

    assert _problems(package, imported, declared={*DECLARED, "XDG_CACHE_HOME"}) == []


def test_a_computed_constant_passes_when_it_is_entered(
    tmp_path: Path, imported: Observation
) -> None:
    """A computed value is accepted once its source, as written, is in the reviewed table."""
    package = _copy_package(tmp_path, imported)
    (package / "probe.py").write_text(
        _lines("import sys", f"CACHE_ENV_VAR = {_CONDITIONAL}"), encoding="utf-8"
    )
    entry = ComputedValue("probe.py", "CACHE_ENV_VAR", _CONDITIONAL)

    assert (
        _problems(package, imported, computed={**ALLOWED_COMPUTED_ENV_VARS, entry: "a reason"})
        == []
    )


def test_a_changed_computed_value_needs_a_new_entry(tmp_path: Path, imported: Observation) -> None:
    """An entry reviews the source it names: the same name with another spelling fails."""
    package = _copy_package(tmp_path, imported)
    (package / "probe.py").write_text('A_ENV_VAR = "C" + "I"\n', encoding="utf-8")
    approved = ComputedValue("probe.py", "A_ENV_VAR", '"C" + "I"')
    changed = ComputedValue("probe.py", "A_ENV_VAR", '"C"+"I"')

    assert (
        _problems(package, imported, computed={**ALLOWED_COMPUTED_ENV_VARS, approved: "a reason"})
        == []
    )
    problems = _problems(
        package, imported, computed={**ALLOWED_COMPUTED_ENV_VARS, changed: "a reason"}
    )
    _assert_problem(problems, COMPUTED, "A_ENV_VAR", "probe.py:1")
    _assert_problem(problems, STALE, "A_ENV_VAR")


def test_an_approved_key_is_matched_as_written(tmp_path: Path, imported: Observation) -> None:
    """A dynamic read is approved by its key's source text, quotes and spacing included."""
    package = _copy_package(tmp_path, imported)
    (package / "probe.py").write_text(
        _lines("import os", "", "", "def probe():", '    return os.getenv("C" + "I")'),
        encoding="utf-8",
    )
    approved = DynamicRead("probe.py", "probe", '"C" + "I"')
    changed = DynamicRead("probe.py", "probe", "'C' + 'I'")
    table = dict(ALLOWED_DYNAMIC_READS)

    assert _problems(package, imported, dynamic={**table, approved: "a reason"}) == []
    problems = _problems(package, imported, dynamic={**table, changed: "a reason"})
    _assert_problem(problems, DYNAMIC, '("C" + "I") in probe', "probe.py:5")


_BULK_OPERATIONS = {
    "copy": "os.environ.copy()",
    "items": "os.environ.items()",
    "get with unpacked arguments": "os.environ.get(*arguments)",
    "keys": "os.environ.keys()",
    "update": "os.environ.update({})",
}


@pytest.mark.parametrize("operation", [name for name in _BULK_OPERATIONS if name != "copy"])
def test_an_approved_bulk_operation_does_not_authorise_another(
    operation: str, tmp_path: Path, imported: Observation
) -> None:
    """An entry for ``os.environ.copy()`` admits that operation and no other on the mapping."""
    package = _copy_package(tmp_path, imported)
    approved = DynamicRead("probe.py", "probe", _BULK_OPERATIONS["copy"])
    dynamic = {**ALLOWED_DYNAMIC_READS, approved: "a reason"}

    def write(call: str) -> None:
        (package / "probe.py").write_text(
            _lines("import os", "", "", "def probe(arguments):", f"    return {call}"),
            encoding="utf-8",
        )

    write(_BULK_OPERATIONS["copy"])
    assert _problems(package, imported, dynamic=dynamic) == []

    write(_BULK_OPERATIONS[operation])
    problems = _problems(package, imported, dynamic=dynamic)
    _assert_problem(problems, DYNAMIC, f"({_BULK_OPERATIONS[operation]}) in probe", "probe.py:5")
    _assert_problem(problems, STALE, approved.key)


def _write_probe(package: Path, *lines: str) -> None:
    """Write ``probe.py`` into a copy of the package."""
    (package / "probe.py").write_text(_lines(*lines), encoding="utf-8")


def test_an_approved_truth_test_does_not_authorise_an_environment_valued_default(
    tmp_path: Path, imported: Observation
) -> None:
    """The key of a bulk use is its enclosing statement as written, not the bare accessor."""
    package = _copy_package(tmp_path, imported)
    approved = DynamicRead("probe.py", "probe", "if os.environ")
    dynamic = {**ALLOWED_DYNAMIC_READS, approved: "a reason"}
    _write_probe(
        package, "import os", "", "", "def probe():", "    if os.environ:", "        return 1"
    )
    assert _problems(package, imported, dynamic=dynamic) == []

    _write_probe(
        package, "import os", "", "", "def probe(env=os.environ):", '    return env.get("CI")'
    )

    problems = _problems(package, imported, dynamic=dynamic)
    _assert_problem(problems, DYNAMIC, "(def probe(env=os.environ) in probe", "probe.py:4")
    _assert_problem(problems, STALE, "if os.environ")


def test_an_iteration_is_approved_by_its_source_as_written(
    tmp_path: Path, imported: Observation
) -> None:
    """``for k  in  os.environ`` matches an entry written the same way, and no other."""
    package = _copy_package(tmp_path, imported)
    _write_probe(
        package, "import os", "", "", "def probe():", "    for k  in  os.environ:", "        pass"
    )
    as_written = DynamicRead("probe.py", "probe", "for k  in  os.environ")
    normalised = DynamicRead("probe.py", "probe", "for k in os.environ")
    table = dict(ALLOWED_DYNAMIC_READS)

    assert _problems(package, imported, dynamic={**table, as_written: "a reason"}) == []
    _assert_problem(
        _problems(package, imported, dynamic={**table, normalised: "a reason"}),
        DYNAMIC,
        "(for k  in  os.environ) in probe",
        "probe.py:5",
    )


def test_a_second_site_cannot_share_an_approved_entry(
    tmp_path: Path, imported: Observation
) -> None:
    """One entry reviews one occurrence: a new read with the same key fails as ambiguous."""
    package = _copy_package(tmp_path, imported)
    provider = package / "provider.py"
    text = provider.read_text(encoding="utf-8")
    original = '    return os.environ.get(name, "").strip().lower()\n'
    assert text.count(original) == 1
    provider.write_text(
        text.replace(original, '    extra = [os.getenv(name) for name in ("CI",)]\n' + original),
        encoding="utf-8",
    )

    problems = _problems(package, imported)

    _assert_problem(
        problems, "ALLOWED_DYNAMIC_READS", AMBIGUOUS, "_normalised_value", "provider.py:"
    )


def test_two_lambdas_with_the_same_key_cannot_share_an_entry(
    tmp_path: Path, imported: Observation
) -> None:
    """Two lambdas read as ``<lambda>``, so one entry for both is ambiguous."""
    package = _copy_package(tmp_path, imported)
    _write_probe(
        package,
        "import os",
        "first = lambda name: os.getenv(name)",
        "second = lambda name: os.getenv(name)",
    )
    entry = DynamicRead("probe.py", "<lambda>", "name")
    table = {**ALLOWED_DYNAMIC_READS, entry: "a reason"}

    problems = _problems(package, imported, dynamic=table)

    _assert_problem(problems, AMBIGUOUS, "<lambda>", "probe.py:2:", "probe.py:3:")


def test_a_starred_remainder_is_approved_with_its_statement(
    tmp_path: Path, imported: Observation
) -> None:
    """A computed remainder is reviewed with the assignment as written, arrangement included."""
    package = _copy_package(tmp_path, imported)
    declared = {*DECLARED, "x"}
    statement = 'A_ENV_VAR, *B_ENV_VAR = ("x", "y", "z")'
    approved = ComputedValue("probe.py", "B_ENV_VAR", statement)
    table = {**ALLOWED_COMPUTED_ENV_VARS, approved: "a reason"}
    _write_probe(package, statement)
    assert _problems(package, imported, declared=declared, computed=table) == []

    _write_probe(package, '*B_ENV_VAR, A_ENV_VAR = ("x", "y", "z")')

    problems = _problems(package, imported, declared={*declared, "z"}, computed=table)
    _assert_problem(problems, COMPUTED, "B_ENV_VAR", "probe.py:1")
    _assert_problem(problems, STALE, "B_ENV_VAR")


@pytest.mark.parametrize(
    "snippet",
    [
        '"""Set ENGRAVA_X to change this."""\n',
        'MESSAGE = "set ENGRAVA_X first"\nOTHER = f"ENGRAVA_{MESSAGE}"\n',
        "from engrava_mcp.config import CONFIG_ENV_VAR\nFORWARD_ENV_VAR = CONFIG_ENV_VAR\n",
        _lines(
            "import os",
            "from engrava_mcp.config import CONFIG_ENV_VAR",
            "os.environ.get(CONFIG_ENV_VAR)",
        ),
        _lines(
            "from os import getenv",
            "from engrava_mcp.config import DB_PATH_ENV_VAR",
            "getenv(DB_PATH_ENV_VAR)",
        ),
        _lines(
            "import os",
            "from engrava_mcp.config import CONFIG_ENV_VAR, DB_PATH_ENV_VAR",
            "",
            "",
            "def probe():",
            "    for variable in (CONFIG_ENV_VAR, DB_PATH_ENV_VAR):",
            "        os.environ.get(variable)",
        ),
        _lines(
            "import os",
            "from engrava_mcp.config import CONFIG_ENV_VAR",
            "",
            "",
            "def probe():",
            "    for name in (CONFIG_ENV_VAR,):",
            "        return [os.getenv(name) for _ in range(2)]",
        ),
        _lines(
            "import os",
            "",
            "",
            "def probe():",
            '    A_ENV_VAR, *rest = ("ENGRAVA_DB_PATH", "CI")',
            "    return os.getenv(A_ENV_VAR)",
        ),
        _lines(
            "import os",
            "from engrava_mcp.config import CONFIG_ENV_VAR",
            "",
            "",
            "def probe():",
            "    for outer in (CONFIG_ENV_VAR,):",
            "        for name in (outer,):",
            "            return os.getenv(name)",
        ),
    ],
    ids=[
        "docstring",
        "message and f-string",
        "forwarded constant",
        "environ.get of a constant",
        "getenv of a constant",
        "loop over constants",
        "comprehension that does not rebind the loop name",
        "leading *_ENV_VAR target before a starred one",
        "loop variable that is a constant of an outer loop",
    ],
)
def test_benign_modules_pass(snippet: str, tmp_path: Path, imported: Observation) -> None:
    """A mention in prose and a read through a declared constant do not fail."""
    package = _copy_package(tmp_path, imported)
    (package / "probe.py").write_text(snippet, encoding="utf-8")

    assert _problems(package, imported) == []


@pytest.mark.parametrize("entry", list(ALLOWED_DYNAMIC_READS), ids=lambda entry: entry.function)
def test_removing_an_allowed_dynamic_read_fails_on_the_real_package(
    entry: DynamicRead, imported: Observation
) -> None:
    """Each dynamic read the package makes is reviewed in the table, and only there."""
    remaining = {key: reason for key, reason in ALLOWED_DYNAMIC_READS.items() if key != entry}

    problems = _problems(package_directory(PACKAGE), imported, dynamic=remaining)

    _assert_problem(problems, DYNAMIC, f"({entry.key}) in {entry.function}", f"{entry.path}:")


def test_a_table_entry_that_matches_no_site_is_stale(imported: Observation) -> None:
    """An entry for a read that no longer exists fails, in either table."""
    package = package_directory(PACKAGE)
    gone = DynamicRead("provider.py", "gone", "name")
    missing = ComputedValue("provider.py", "GONE_ENV_VAR", "x")

    _assert_problem(
        _problems(package, imported, dynamic={**ALLOWED_DYNAMIC_READS, gone: "a reason"}),
        "ALLOWED_DYNAMIC_READS",
        STALE,
        "gone",
    )
    _assert_problem(
        _problems(package, imported, computed={**ALLOWED_COMPUTED_ENV_VARS, missing: "a reason"}),
        "ALLOWED_COMPUTED_ENV_VARS",
        STALE,
        "GONE_ENV_VAR",
    )


@pytest.mark.parametrize("reason", ["", "   \n"], ids=["empty", "whitespace"])
def test_a_dynamic_entry_without_a_reason_fails(reason: str, imported: Observation) -> None:
    """Every reviewed dynamic read carries a reason that says something."""
    entry = next(iter(ALLOWED_DYNAMIC_READS))
    table = {**ALLOWED_DYNAMIC_READS, entry: reason}

    problems = _problems(package_directory(PACKAGE), imported, dynamic=table)

    _assert_problem(problems, "ALLOWED_DYNAMIC_READS", NO_REASON, entry.function)


@pytest.mark.parametrize("reason", ["", "   \n"], ids=["empty", "whitespace"])
def test_a_computed_entry_without_a_reason_fails(
    reason: str, tmp_path: Path, imported: Observation
) -> None:
    """Every reviewed computed value carries a reason that says something."""
    package = _copy_package(tmp_path, imported)
    (package / "probe.py").write_text(
        _lines("import sys", f"CACHE_ENV_VAR = {_CONDITIONAL}"), encoding="utf-8"
    )
    entry = ComputedValue("probe.py", "CACHE_ENV_VAR", _CONDITIONAL)

    problems = _problems(package, imported, computed={**ALLOWED_COMPUTED_ENV_VARS, entry: reason})

    _assert_problem(problems, "ALLOWED_COMPUTED_ENV_VARS", NO_REASON, "CACHE_ENV_VAR")
    assert not any(STALE in problem for problem in problems)


def test_a_variable_the_manifest_declares_but_nothing_reads_fails(
    tmp_path: Path, imported: Observation
) -> None:
    """A copy of the manifest with an extra variable fails as declared and not read."""
    document = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    document["packages"][0]["environmentVariables"].append({"name": "ENGRAVA_EXTRA"})
    manifest = tmp_path / "server.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")

    problems = _problems(package_directory(PACKAGE), imported, declared=_declared_names(manifest))

    assert problems == [f"server.json declares ENGRAVA_EXTRA {UNREAD}"]


def test_a_missing_declaration_fails_as_undeclared(imported: Observation) -> None:
    """The other direction on the real package: drop a declaration and the read fails."""
    problems = _problems(
        package_directory(PACKAGE), imported, declared=DECLARED - {"ENGRAVA_MCP_DEBUG"}
    )

    assert len(problems) == 1
    _assert_problem(problems, UNDECLARED, "ENGRAVA_MCP_DEBUG is read at provider.py:")


def test_a_constant_bound_at_import_that_is_undeclared_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``*_ENV_VAR`` attribute that appears at import joins the set, whoever built it."""
    assert _guard_problems() == []
    monkeypatch.setattr(config_module, "NEW_ENV_VAR", "ENGRAVA_BUILT", raising=False)

    _assert_problem(
        _guard_problems(), UNDECLARED, "ENGRAVA_BUILT", "engrava_mcp.config.NEW_ENV_VAR"
    )


def test_a_constant_hidden_by_a_custom_dir_is_still_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """``dir()`` is what a module advertises; the attribute exists whatever it lists."""
    assert _guard_problems() == []
    monkeypatch.setattr(config_module, "NEW_ENV_VAR", "ENGRAVA_BUILT", raising=False)
    monkeypatch.setattr(config_module, "__dir__", list, raising=False)

    _assert_problem(
        _guard_problems(), UNDECLARED, "ENGRAVA_BUILT", "engrava_mcp.config.NEW_ENV_VAR"
    )


def test_a_non_string_constant_bound_at_import_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``*_ENV_VAR`` attribute that is not a string fails."""
    assert _guard_problems() == []
    monkeypatch.setattr(config_module, "BROKEN_ENV_VAR", 5, raising=False)

    _assert_problem(_guard_problems(), NOT_A_STRING, "engrava_mcp.config.BROKEN_ENV_VAR is a int")


def test_a_forwarded_constant_adds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """An attribute that holds a value already seen in another module changes nothing."""
    assert _guard_problems() == []
    monkeypatch.setattr(config_module, "FORWARDED_ENV_VAR", CONFIG_ENV_VAR, raising=False)

    assert _guard_problems() == []


def _package_state() -> tuple[dict[str, object], list[str]]:
    """Capture every module of the package that is imported, and ``sys.path``."""
    modules: dict[str, object] = {
        name: module
        for name, module in sys.modules.items()
        if name == PACKAGE or name.startswith(f"{PACKAGE}.")
    }
    return modules, list(sys.path)


def _assert_state_restored(before: tuple[dict[str, object], list[str]]) -> None:
    """Assert that the same module objects and the same ``sys.path`` are back."""
    modules, path = _package_state()
    assert modules.keys() == before[0].keys()
    assert all(modules[name] is before[0][name] for name in before[0])
    assert path == before[1]


@contextlib.contextmanager
def _importing_from(root: Path) -> Iterator[None]:
    """Make ``root`` the first place the package is imported from, then restore everything."""
    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == PACKAGE or name.startswith(f"{PACKAGE}.")
    }
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for name in [n for n in sys.modules if n == PACKAGE or n.startswith(f"{PACKAGE}.")]:
            del sys.modules[name]
        sys.modules.update(saved)
        sys.path.remove(str(root))
        importlib.invalidate_caches()


def _fail_inside_the_isolated_import(root: Path) -> None:
    """Import part of the copy and then fail, to leave the context by an exception."""
    with _importing_from(root):
        importlib.import_module(f"{PACKAGE}.server")
        msg = "stop"
        raise RuntimeError(msg)


def test_the_isolated_import_restores_every_module_and_the_path(tmp_path: Path) -> None:
    """After the context, on a normal exit or an exception, nothing of the copy remains."""
    package = tmp_path / PACKAGE
    shutil.copytree(
        package_directory(PACKAGE), package, ignore=shutil.ignore_patterns("__pycache__")
    )
    before = _package_state()

    with _importing_from(tmp_path):
        assert package_directory(PACKAGE) == package
        assert importlib.import_module(f"{PACKAGE}.config") is not config_module
    _assert_state_restored(before)

    with pytest.raises(RuntimeError, match="stop"):
        _fail_inside_the_isolated_import(tmp_path)
    _assert_state_restored(before)


def test_a_constant_built_at_import_in_main_is_found(tmp_path: Path, imported: Observation) -> None:
    """``__main__`` is imported by name, so a constant it builds at import is seen."""
    package = _copy_package(tmp_path, imported)
    before = _package_state()
    with _importing_from(tmp_path):
        healthy = scan_imports(PACKAGE)
    assert healthy.problems == []
    assert healthy.names.keys() == imported.names.keys()
    entry_point = package / "__main__.py"
    entry_point.write_text(
        entry_point.read_text(encoding="utf-8")
        + '\nPREFIX = "ENGRAVA_"\nTRACE_ENV_VAR = PREFIX + "TRACE"\n',
        encoding="utf-8",
    )

    with _importing_from(tmp_path):
        assert package_directory(PACKAGE) == package
        observation = scan_imports(PACKAGE)

    _assert_state_restored(before)
    assert f"{PACKAGE}.__main__" in observation.modules
    assert observation.problems == []
    assert observation.names["ENGRAVA_TRACE"] == [f"{PACKAGE}.__main__.TRACE_ENV_VAR"]
    # The source scan refuses the computed value; the import sees what it evaluates to.
    source = scan_source(package, ALLOWED_DYNAMIC_READS, ALLOWED_COMPUTED_ENV_VARS)
    _assert_problem(source.problems, COMPUTED, "TRACE_ENV_VAR", "__main__.py:")


def test_a_module_under_a_directory_without_an_init_file_is_imported(
    tmp_path: Path, imported: Observation
) -> None:
    """``walk_packages`` skips such a directory, but its modules are importable."""
    package = _copy_package(tmp_path, imported)
    before = _package_state()
    with _importing_from(tmp_path):
        healthy = scan_imports(PACKAGE)
    assert healthy.problems == []
    extensions = package / "extensions"
    extensions.mkdir()
    (extensions / "probe.py").write_text('KEY = "CI"\nX_ENV_VAR = KEY\n', encoding="utf-8")

    with _importing_from(tmp_path):
        observation = scan_imports(PACKAGE)

    _assert_state_restored(before)
    assert observation.problems == []
    assert f"{PACKAGE}.extensions.probe" in observation.modules
    assert observation.names["CI"] == [f"{PACKAGE}.extensions.probe.X_ENV_VAR"]
    # The forward is allowed by the source scan, so only the union sees the name.
    union = scan_source(package, ALLOWED_DYNAMIC_READS, ALLOWED_COMPUTED_ENV_VARS).merge(
        observation
    )
    assert union.problems == []
    _assert_problem(
        compare_with_manifest(union.names, DECLARED),
        UNDECLARED,
        "CI",
        "engrava_mcp.extensions.probe.X_ENV_VAR",
    )
    assert compare_with_manifest(union.names, {*DECLARED, "CI"}) == []


def test_a_module_under_a_directory_without_an_init_file_that_fails_to_import_fails(
    tmp_path: Path, imported: Observation
) -> None:
    """An import that raises in such a module fails the observation, as elsewhere."""
    package = _copy_package(tmp_path, imported)
    before = _package_state()
    extensions = package / "extensions"
    extensions.mkdir()
    (extensions / "probe.py").write_text('raise ImportError("bad module")\n', encoding="utf-8")

    with _importing_from(tmp_path), pytest.raises(ImportError, match="bad module"):
        scan_imports(PACKAGE)

    _assert_state_restored(before)
