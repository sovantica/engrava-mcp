"""The package reports a broken dependency at load without importing ``engrava_mcp.server``.

``python -m engrava_mcp.server`` used to print Python's own ``RuntimeWarning`` because the package
``__init__`` imported ``engrava_mcp.server`` to turn a failing import into an actionable message.
It now imports ``engrava_mcp._preflight``, which repeats the import block of ``server.py``, and
loads ``build_server``, ``main`` and ``server`` when they are first read.  The cases here show:

* the command starts with every warning an error, and a package that imports ``server`` eagerly
  fails that case, so the case really watches the cause;
* the message every way in gives for a broken ``engrava``, ``mcp`` or ``anyio`` is the message of
  the original import error, as it was when ``__init__`` imported ``server`` itself, and a missing
  standard library module or first-party name is still reported;
* ``server`` is not loaded by ``import engrava_mcp`` and is loaded by the first access to each of
  the three names;
* ``_preflight.py`` and ``server.py`` import the same modules in the same order, no import of
  ``server.py`` runs outside that block, and ``_preflight.py`` holds nothing but imports.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import engrava_mcp
from engrava_mcp import server
from tests.docs.harness import hermetic_env
from tests.test_command_line import expected_for

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

PACKAGE_DIRECTORY = Path(engrava_mcp.__file__).parent

#: What Python writes between two errors of a chain: the first caused the second (``raise from``),
#: or the second was raised while the first was handled.
CHAINED = "The above exception was the direct cause of the following exception:"
HANDLING = "During handling of the above exception, another exception occurred:"
CHAIN_SEPARATORS = re.compile(f"^({re.escape(CHAINED)}|{re.escape(HANDLING)})$", re.MULTILINE)

#: What is broken, by the name a case is parametrized with.  Each is a directory put first on
#: ``PYTHONPATH``: an ``engrava`` without ``ReadOnlyEngrava``, an ``mcp`` without ``mcp.server``
#: (an SDK too old), an ``anyio`` that is not there, a ``typing`` without ``TYPE_CHECKING``.
BROKEN_DEPENDENCIES = (
    "engrava-without-public-api",
    "mcp-without-server",
    "anyio-missing",
    "typing-without-type-checking",
)

#: The other two failures the message must still report: a standard library module that cannot be
#: imported, and a first-party name that the package no longer has.
OTHER_FAILURES = ("standard-library-module-missing", "first-party-name-missing")

#: Seven ways to start the code, by the name a case is parametrized with, as ``python`` arguments.
CONSOLE_SCRIPT_CODE = (
    "from importlib.metadata import entry_points\n"
    "(script,) = [e for e in entry_points(group='console_scripts') if e.name == 'engrava-mcp']\n"
    "script.load()()"
)
ENTRIES: dict[str, list[str]] = {
    "import-package": ["-c", "import engrava_mcp"],
    "import-config": ["-c", "import engrava_mcp.config"],
    "import-compat": ["-c", "import engrava_mcp._compat"],
    "from-package-import-build-server": ["-c", "from engrava_mcp import build_server"],
    "python-m-engrava_mcp": ["-m", "engrava_mcp", "--version"],
    "python-m-engrava_mcp.server": ["-m", "engrava_mcp.server", "--version"],
    "console-script": ["-c", CONSOLE_SCRIPT_CODE],
}

#: Run in a child interpreter: loads ``_compat.py`` by path and the runtime imports of ``server.py``
#: under a package object that has no ``__init__``, so the first import that fails raises the
#: original error.  It prints that error as a traceback prints it and what
#: ``incompatible_engrava_message`` says about it, as JSON.  The statements come from ``argv[2]``,
#: the path of a file.
ORACLE = """
import importlib.util
import json
import pathlib
import sys
import types

package_directory = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("oracle_compat", package_directory / "_compat.py")
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)
package = types.ModuleType("engrava_mcp")
package.__path__ = [str(package_directory)]
sys.modules["engrava_mcp"] = package
statements = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
try:
    exec(compile(statements, "server_imports", "exec"), {})
except ImportError as error:
    print(json.dumps({
        "original": f"{type(error).__name__}: {error}",
        "message": compat.incompatible_engrava_message(error),
    }))
else:
    sys.exit("no import failed")
"""

#: What the supported range of a dependency looks like in a message, whatever the numbers are.
RANGE = r">=\d+(?:\.\d+)*,<\d+(?:\.\d+)*"

#: The three forms of the message, written out here and not built by the code under test: a change
#: to the wording of ``incompatible_engrava_message`` fails the cases that compare with them.  The
#: dash in the first two is the one the message has, written as an escape.
MESSAGE_TEMPLATES = {
    "engrava": (
        "engrava-mcp could not load the engrava public API it depends on. "
        "This usually means an incompatible 'engrava' is installed \u2014 engrava-mcp "
        "requires engrava {range}. Reinstall engrava-mcp (which pulls a compatible engrava) "
        "or align your engrava version. Original import error: {text}"
    ),
    "mcp": (
        "engrava-mcp could not load the mcp SDK it depends on. "
        "This usually means an incompatible 'mcp' is installed \u2014 engrava-mcp "
        "requires mcp {range}. Reinstall engrava-mcp (which pulls a compatible mcp) "
        "or align your mcp version. Original import error: {text}"
    ),
    "generic": (
        "engrava-mcp could not load '{name}', which it depends on. "
        "Reinstall engrava-mcp (which pulls the dependencies it declares, within their "
        "supported ranges) or align your environment with those ranges. "
        "Original import error: {text}"
    ),
}


@dataclass(frozen=True)
class Case:
    """One failure: where it is put on the path and what the original code reports for it."""

    path_first: tuple[Path, ...]
    original: str
    message: str
    template: str
    name: str


def top_level_imports(source: str) -> list[ast.Import | ast.ImportFrom]:
    """The ``import`` and ``from`` statements that are direct children of the module body."""
    body = ast.parse(source).body
    return [node for node in body if isinstance(node, ast.Import | ast.ImportFrom)]


#: The names a call can import by: the built-in and the function of ``importlib``.
IMPORTING_CALLS = frozenset({"__import__", "import_module"})


class LoadTimeScan(ast.NodeVisitor):
    """Collect what a module runs when it is imported that loads another module.

    Statements run when they are reached: the bodies of ``if``, ``try``, ``with``, ``for``,
    ``while``, ``match`` and ``class``.  So does every expression a ``def`` or a ``lambda``
    evaluates when it is defined: decorators, defaults and, unless the module has ``from
    __future__ import annotations``, annotations.  The body of a function or lambda is deferred,
    except for a lambda that is called where it stands or is a decorator.  The branch of ``if
    TYPE_CHECKING:`` is skipped, and only when ``TYPE_CHECKING`` is the name the module imports
    from ``typing`` or ``typing.TYPE_CHECKING``: any other name or attribute is an ordinary
    condition, ``not TYPE_CHECKING`` included.

    ``imports`` holds the ``import`` and ``from`` statements found and ``calls`` the calls of
    ``__import__`` and ``import_module``, plain or as an attribute of anything.  A call of a
    function the module defines is not followed, nor is ``exec``, ``eval`` or ``getattr``.
    """

    def __init__(self, tree: ast.Module) -> None:
        self.imports: list[ast.Import | ast.ImportFrom] = []
        self.calls: list[ast.Call] = []
        self.lazy_annotations = False
        self.typing_modules: set[str] = set()
        self.type_checking_names: set[str] = set()
        self.importing_names = set(IMPORTING_CALLS)
        for node in tree.body:
            if isinstance(node, ast.Import):
                self.typing_modules |= {
                    a.asname or a.name for a in node.names if a.name == "typing"
                }
            elif isinstance(node, ast.ImportFrom):
                bound = {a.name: a.asname or a.name for a in node.names}
                if node.module == "__future__" and "annotations" in bound:
                    self.lazy_annotations = True
                if node.module == "typing" and "TYPE_CHECKING" in bound:
                    self.type_checking_names.add(bound["TYPE_CHECKING"])
                if node.module == "importlib" and "import_module" in bound:
                    self.importing_names.add(bound["import_module"])
        self.visit(tree)

    def is_type_checking(self, test: ast.expr) -> bool:
        """Whether ``test`` is the sentinel of ``typing``, by the names this module imported."""
        if isinstance(test, ast.Name):
            return test.id in self.type_checking_names
        return (
            isinstance(test, ast.Attribute)
            and test.attr == "TYPE_CHECKING"
            and isinstance(test.value, ast.Name)
            and test.value.id in self.typing_modules
        )

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.append(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.imports.append(node)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        if not self.is_type_checking(node.test):
            for statement in node.body:
                self.visit(statement)
        for statement in node.orelse:
            self.visit(statement)

    def visit_Call(self, node: ast.Call) -> None:
        function = node.func
        name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
        if name in self.importing_names:
            self.calls.append(node)
        if isinstance(function, ast.Lambda):
            self.visit_Lambda(function)
            self.visit(function.body)
        else:
            self.visit(function)
        for argument in node.args:
            self.visit(argument)
        for keyword in node.keywords:
            self.visit(keyword)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Run what a lambda evaluates when it is defined; its body is deferred."""
        self.visit_defaults(node.args)

    def visit_defaults(self, arguments: ast.arguments) -> None:
        """Visit the default values and, when they are not lazy, the annotations."""
        for default in [*arguments.defaults, *arguments.kw_defaults]:
            if default is not None:
                self.visit(default)
        if not self.lazy_annotations:
            every = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
            every += [a for a in (arguments.vararg, arguments.kwarg) if a is not None]
            for argument in every:
                if argument.annotation is not None:
                    self.visit(argument.annotation)

    def visit_decorators(self, decorators: Sequence[ast.expr]) -> None:
        """Visit decorators; a lambda used as a decorator is called when the definition runs."""
        for decorator in decorators:
            if isinstance(decorator, ast.Lambda):
                self.visit_Lambda(decorator)
                self.visit(decorator.body)
            else:
                self.visit(decorator)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.visit_decorators(node.decorator_list)
        self.visit_defaults(node.args)
        if node.returns is not None and not self.lazy_annotations:
            self.visit(node.returns)

    visit_AsyncFunctionDef = visit_FunctionDef  # noqa: N815

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.visit_decorators(node.decorator_list)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword)
        for statement in node.body:
            self.visit(statement)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)
        if not self.lazy_annotations:
            self.visit(node.annotation)


def loaded_outside_block(source: str) -> list[str]:
    """What ``source`` loads when it is imported, other than the import statements of its block.

    The block is the ``import`` and ``from`` statements that are direct children of the module
    body.  What is returned is each other import statement that runs at load, and each call of
    ``__import__`` or ``import_module`` that does, as the text the problem is reported with.
    """
    tree = ast.parse(source)
    block = [node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom)]
    scan = LoadTimeScan(tree)
    found = [
        f"imports {ast.unparse(node)!r}"
        for node in scan.imports
        if not any(node is member for member in block)
    ]
    return found + [f"calls {ast.unparse(node.func)!r}" for node in scan.calls]


def import_block_problems(server_source: str, preflight_source: str) -> list[str]:
    """What is wrong with ``_preflight.py`` as a copy of the import block of ``server.py``.

    The block is the import statements that are direct children of the module body.  Nothing else
    in ``server.py`` may import at load, by a statement or by a call of ``__import__`` or
    ``import_module`` (see :class:`LoadTimeScan`), because the preflight would not repeat it;
    ``_preflight.py`` may hold a docstring and imports, no other statement; and the two sequences
    of imports, as ``ast.dump`` writes them, must be the same, in the same order.
    """
    problems = [
        f"server.py {what} at load, outside its import block"
        for what in loaded_outside_block(server_source)
    ]
    block = top_level_imports(server_source)
    preflight_body = ast.parse(preflight_source).body
    has_docstring = (
        isinstance(preflight_body[0], ast.Expr)
        and isinstance(preflight_body[0].value, ast.Constant)
        and isinstance(preflight_body[0].value.value, str)
    )
    statements = preflight_body[1:] if has_docstring else preflight_body
    problems += [
        f"_preflight.py holds {type(node).__name__} at line {node.lineno}, not an import"
        for node in statements
        if not isinstance(node, ast.Import | ast.ImportFrom)
    ]
    if [ast.dump(node) for node in block] != [
        ast.dump(node) for node in top_level_imports(preflight_source)
    ]:
        problems.append("the imports of _preflight.py are not those of server.py, in order")
    return problems


def copy_package(destination: Path) -> Path:
    """Copy the package to ``destination / engrava_mcp`` and return ``destination``."""
    shutil.copytree(
        PACKAGE_DIRECTORY,
        destination / "engrava_mcp",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    return destination


def run_python(
    arguments: Iterable[str], tmp_path: Path, *, path_first: Sequence[Path] = ()
) -> subprocess.CompletedProcess[str]:
    """Run this interpreter with ``arguments`` in a hermetic environment and return the result.

    ``path_first`` is put on ``PYTHONPATH``, so what it holds wins over the installed packages.
    """
    extra = {"PYTHONPATH": os.pathsep.join(map(str, path_first))} if path_first else {}
    home = tmp_path / "home"
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return subprocess.run(  # noqa: S603 - this interpreter, arguments written in this file
        [sys.executable, *arguments],
        env=hermetic_env(home, extra),
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def oracle(package_directory: Path, tmp_path: Path, path_first: Sequence[Path]) -> tuple[str, str]:
    """What the first import of ``server.py`` to fail raises, and what the message says of it.

    Returns the original error as a traceback prints it, and the message
    ``incompatible_engrava_message`` of ``package_directory`` builds from it.
    """
    block = top_level_imports((package_directory / "server.py").read_text(encoding="utf-8"))
    statements = tmp_path / "server_imports.py"
    statements.write_text("\n".join(ast.unparse(node) for node in block), encoding="utf-8")
    done = run_python(
        ["-c", ORACLE, str(package_directory), str(statements)], tmp_path, path_first=path_first
    )
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    return answer["original"], answer["message"]


def build_case(kind: str, directory: Path) -> Case:
    """Write what breaks for ``kind`` under ``directory`` and ask the oracle what it makes of it."""
    stub = directory / "stub"
    stub.mkdir(parents=True)
    package_directory = PACKAGE_DIRECTORY
    path_first: tuple[Path, ...] = (stub,)
    template, name = "generic", ""
    if kind == "engrava-without-public-api":
        (stub / "engrava").mkdir()
        (stub / "engrava" / "__init__.py").write_text("", encoding="utf-8")
        template = "engrava"
    elif kind == "mcp-without-server":
        (stub / "mcp").mkdir()
        (stub / "mcp" / "__init__.py").write_text("", encoding="utf-8")
        template = "mcp"
    elif kind == "anyio-missing":
        (stub / "anyio.py").write_text(
            "raise ModuleNotFoundError(\"No module named 'anyio'\", name='anyio')\n",
            encoding="utf-8",
        )
        name = "anyio"
    elif kind == "typing-without-type-checking":
        (stub / "sitecustomize.py").write_text(
            "import typing\n\ndel typing.TYPE_CHECKING\n", encoding="utf-8"
        )
        name = "typing"
    elif kind == "standard-library-module-missing":
        (stub / "argparse.py").write_text(
            "raise ModuleNotFoundError(\"No module named 'argparse'\", name='argparse')\n",
            encoding="utf-8",
        )
        name = "argparse"
    elif kind == "first-party-name-missing":
        copied = copy_package(directory / "copy")
        resources = copied / "engrava_mcp" / "resources.py"
        resources.write_text(resources.read_text(encoding="utf-8") + "\ndel register_resources\n")
        package_directory = copied / "engrava_mcp"
        path_first = (copied,)
        name = "engrava_mcp.resources"
    else:
        pytest.fail(f"unknown failure {kind!r}")
    original, message = oracle(package_directory, directory, path_first)
    return Case(path_first, original, message, template, name)


def template_pattern(case: Case) -> re.Pattern[str]:
    """The message ``case`` must be, from :data:`MESSAGE_TEMPLATES`, as a regular expression."""
    values = {
        "{range}": RANGE,
        "{text}": re.escape(case.original.split(": ", 1)[1]),
        "{name}": re.escape(case.name),
    }
    pieces = re.split(r"(\{range\}|\{text\}|\{name\})", MESSAGE_TEMPLATES[case.template])
    return re.compile("".join(values.get(piece, re.escape(piece)) for piece in pieces))


def assert_translated(done: subprocess.CompletedProcess[str], case: Case) -> None:
    """Assert the run ended as the original code ended for ``case``.

    It exits 1 with ``ImportError: <message>`` as the last line, the message is the oracle's and
    follows its template, and the error it is chained from is the original one.
    """
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    assert done.returncode == 1, done.stderr
    assert lines[-1] == f"ImportError: {case.message}"
    assert template_pattern(case).fullmatch(case.message), (
        f"the message does not follow its template: {case.message}"
    )
    parts = CHAIN_SEPARATORS.split(done.stderr)
    assert len(parts) >= 3, f"the error is not chained from another: {done.stderr}"
    earlier, last_separator = parts[-3], parts[-2]
    assert last_separator == CHAINED, (
        f"the error is not chained directly from another: {last_separator!r}"
    )
    original = [line for line in earlier.splitlines() if line.strip()][-1]
    assert original == case.original, f"the original error is {original!r}, not {case.original!r}"


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Case]:
    """Each failure, built once with what the original code reports for it."""
    return {
        kind: build_case(kind, tmp_path_factory.mktemp(kind))
        for kind in (*BROKEN_DEPENDENCIES, *OTHER_FAILURES)
    }


@pytest.mark.integration
def test_the_module_run_starts_with_every_warning_an_error(tmp_path: Path) -> None:
    done = run_python(["-W", "error", "-m", "engrava_mcp.server", "--version"], tmp_path)

    expected = expected_for("--version")
    assert (done.returncode, done.stdout, done.stderr) == (expected.status, expected.stdout, "")


@pytest.mark.integration
def test_a_package_that_imports_the_server_at_load_fails_that_run(tmp_path: Path) -> None:
    copied = copy_package(tmp_path / "copy")
    init = copied / "engrava_mcp" / "__init__.py"
    text = init.read_text(encoding="utf-8")
    eager = "from engrava_mcp.server import build_server, main  # noqa: F401\n"
    assert "from engrava_mcp import _preflight" in text
    init.write_text(text.replace("from engrava_mcp import _preflight  # noqa: F401", eager.strip()))

    done = run_python(
        ["-W", "error", "-m", "engrava_mcp.server", "--version"], tmp_path, path_first=(copied,)
    )

    assert done.returncode != 0
    assert "'engrava_mcp.server' found in sys.modules after import of package" in done.stderr


@pytest.mark.integration
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("broken", BROKEN_DEPENDENCIES)
def test_every_way_in_reports_a_broken_dependency_with_the_original_errors_message(
    tmp_path: Path, cases: dict[str, Case], broken: str, entry: str
) -> None:
    case = cases[broken]

    done = run_python(ENTRIES[entry], tmp_path, path_first=case.path_first)

    assert_translated(done, case)


@pytest.mark.integration
@pytest.mark.parametrize("entry", ["import-package", "python-m-engrava_mcp.server"])
@pytest.mark.parametrize("failure", OTHER_FAILURES)
def test_a_missing_standard_library_module_or_first_party_name_is_reported(
    tmp_path: Path, cases: dict[str, Case], failure: str, entry: str
) -> None:
    case = cases[failure]

    done = run_python(ENTRIES[entry], tmp_path, path_first=case.path_first)

    assert case.name in case.message
    assert_translated(done, case)


def copy_with_change(tmp_path: Path, relative: str, old: str, new: str) -> Path:
    """Copy the package, change one of its files, and return the root of the copy."""
    copied = copy_package(tmp_path / "mutant")
    path = copied / "engrava_mcp" / relative
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")
    return copied


@pytest.mark.integration
def test_a_message_chained_from_another_error_is_not_accepted(
    tmp_path: Path, cases: dict[str, Case]
) -> None:
    case = cases["anyio-missing"]
    copied = copy_with_change(
        tmp_path,
        "__init__.py",
        "raise ImportError(incompatible_engrava_message(exc)) from exc",
        'raise ImportError(incompatible_engrava_message(exc)) from ImportError("wrong")',
    )

    done = run_python(ENTRIES["import-package"], tmp_path, path_first=(*case.path_first, copied))

    assert done.stderr.rstrip().endswith(f"ImportError: {case.message}")
    with pytest.raises(AssertionError, match="the original error is 'ImportError: wrong'"):
        assert_translated(done, case)


@pytest.mark.integration
def test_a_message_raised_while_another_error_was_handled_is_not_accepted(
    tmp_path: Path, cases: dict[str, Case]
) -> None:
    case = cases["anyio-missing"]
    copied = copy_with_change(
        tmp_path,
        "__init__.py",
        "    raise ImportError(incompatible_engrava_message(exc)) from exc",
        "    try:\n"
        '        raise ValueError("middle") from exc\n'
        "    except ValueError:\n"
        "        raise ImportError(incompatible_engrava_message(exc))",
    )

    done = run_python(ENTRIES["import-package"], tmp_path, path_first=(*case.path_first, copied))

    assert done.stderr.rstrip().endswith(f"ImportError: {case.message}")
    assert "ValueError: middle" in done.stderr
    assert case.original in done.stderr
    with pytest.raises(AssertionError, match="not chained directly from another"):
        assert_translated(done, case)


@pytest.mark.integration
def test_a_changed_wording_of_the_message_is_not_accepted(
    tmp_path: Path, cases: dict[str, Case]
) -> None:
    case = cases["anyio-missing"]
    copied = copy_with_change(tmp_path, "_compat.py", "could not load", "cannot load")
    original, message = oracle(copied / "engrava_mcp", tmp_path, case.path_first)
    reworded = Case(case.path_first, original, message, case.template, case.name)

    done = run_python(ENTRIES["import-package"], tmp_path, path_first=(*case.path_first, copied))

    assert done.stderr.rstrip().endswith(f"ImportError: {message}")
    assert "cannot load 'anyio'" in message
    with pytest.raises(AssertionError, match="does not follow its template"):
        assert_translated(done, reworded)


def run_in_fresh_interpreter(code: str, tmp_path: Path) -> dict[str, object]:
    """Run ``code`` in a new interpreter; it prints one JSON object, which is returned."""
    done = run_python(["-c", textwrap.dedent(code)], tmp_path)
    assert done.returncode == 0, done.stderr
    result: dict[str, object] = json.loads(done.stdout)
    return result


@pytest.mark.integration
def test_importing_the_package_does_not_load_the_server(tmp_path: Path) -> None:
    result = run_in_fresh_interpreter(
        """
        import json, sys
        import engrava_mcp
        print(json.dumps({"loaded": "engrava_mcp.server" in sys.modules}))
        """,
        tmp_path,
    )

    assert result == {"loaded": False}


@pytest.mark.integration
@pytest.mark.parametrize(
    "access",
    [
        "engrava_mcp.server",
        "engrava_mcp.build_server",
        "engrava_mcp.main",
        "from engrava_mcp import build_server, main",
    ],
)
def test_the_first_access_loads_the_server_and_gives_its_objects(
    tmp_path: Path, access: str
) -> None:
    statement = access if access.startswith("from ") else f"accessed = {access}"
    result = run_in_fresh_interpreter(
        f"""
        import json, sys
        import engrava_mcp
        before = "engrava_mcp.server" in sys.modules
        {statement}
        real = sys.modules["engrava_mcp.server"]
        same = {{
            "engrava_mcp.server": lambda: accessed is real,
            "engrava_mcp.build_server": lambda: accessed is real.build_server,
            "engrava_mcp.main": lambda: accessed is real.main,
        }}
        if "{access}" in same:
            identical = same["{access}"]()
        else:
            identical = build_server is real.build_server and main is real.main
        print(json.dumps({{
            "before": before,
            "identical": identical,
            "has_server": hasattr(engrava_mcp, "server"),
            "build_server": engrava_mcp.build_server is real.build_server,
            "main": engrava_mcp.main is real.main,
            "server": engrava_mcp.server is real,
        }}))
        """,
        tmp_path,
    )

    assert result == {
        "before": False,
        "identical": True,
        "has_server": True,
        "build_server": True,
        "main": True,
        "server": True,
    }


@pytest.mark.integration
def test_the_names_of_the_package_are_listed_and_an_unknown_one_is_refused(tmp_path: Path) -> None:
    result = run_in_fresh_interpreter(
        """
        import json, sys
        import engrava_mcp
        namespace = {}
        exec("from engrava_mcp import *", namespace)
        exported = sorted(name for name in namespace if name != "__builtins__")
        try:
            engrava_mcp.not_real
        except AttributeError as error:
            refused = str(error)
        print(json.dumps({
            "exported": exported,
            "all": sorted(engrava_mcp.__all__),
            "listed": all(n in dir(engrava_mcp) for n in ("build_server", "main", "server")),
            "refused": refused,
            "has": hasattr(engrava_mcp, "not_real"),
        }))
        """,
        tmp_path,
    )

    assert result == {
        "exported": ["build_server", "main"],
        "all": ["build_server", "main"],
        "listed": True,
        "refused": "module 'engrava_mcp' has no attribute 'not_real'",
        "has": False,
    }


class TestNamesInProcess:
    """The same names read in this interpreter, where ``server`` is already loaded."""

    def test_the_exports_are_the_objects_of_the_server_module(self) -> None:
        assert engrava_mcp.build_server is server.build_server
        assert engrava_mcp.main is server.main
        assert engrava_mcp.server is server

    def test_an_unknown_name_raises_attribute_error(self) -> None:
        with pytest.raises(AttributeError, match="no attribute 'not_real'"):
            engrava_mcp.__getattr__("not_real")

    def test_the_directory_lists_the_three_names(self) -> None:
        listed = dir(engrava_mcp)

        assert {"build_server", "main", "server"} <= set(listed)
        assert listed == sorted(listed)


class TestImportsMatchTheServer:
    """``_preflight.py`` imports what ``server.py`` imports, in the same order, and nothing else."""

    SERVER = (PACKAGE_DIRECTORY / "server.py").read_text(encoding="utf-8")
    PREFLIGHT = (PACKAGE_DIRECTORY / "_preflight.py").read_text(encoding="utf-8")

    def test_the_two_blocks_are_the_same(self) -> None:
        block = top_level_imports(self.SERVER)

        assert ast.dump(block[0]).startswith("ImportFrom(module='__future__'")
        assert len(block) > 25
        assert import_block_problems(self.SERVER, self.PREFLIGHT) == []

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            pytest.param("import traceback\n", "", id="removed"),
            pytest.param("import os\nimport signal\n", "import signal\nimport os\n", id="swapped"),
            pytest.param("import traceback\n", "import traceback\nimport json\n", id="added"),
        ],
    )
    def test_a_changed_block_in_the_preflight_is_found(self, old: str, new: str) -> None:
        changed = self.PREFLIGHT.replace(old, new, 1)

        assert changed != self.PREFLIGHT
        assert import_block_problems(self.SERVER, changed) == [
            "the imports of _preflight.py are not those of server.py, in order"
        ]

    @pytest.mark.parametrize(
        ("added", "found"),
        [
            pytest.param(
                "if not TYPE_CHECKING:\n    import json\n", "imports 'import json'", id="not-guard"
            ),
            pytest.param(
                "try:\n    import json\nexcept ImportError:\n    pass\n",
                "imports 'import json'",
                id="try",
            ),
            pytest.param(
                "with contextlib.suppress(Exception):\n    import json\n",
                "imports 'import json'",
                id="with",
            ),
            pytest.param("for _ in ():\n    import json\n", "imports 'import json'", id="for"),
            pytest.param(
                "if TYPE_CHECKING:\n    pass\nelse:\n    import json\n",
                "imports 'import json'",
                id="type-checking-else",
            ),
            pytest.param("class C:\n    import json\n", "imports 'import json'", id="class-body"),
            pytest.param(
                "class C:\n    class D:\n        import json\n",
                "imports 'import json'",
                id="nested-class-body",
            ),
            pytest.param(
                "class Flags:\n    TYPE_CHECKING = False\n\n"
                "if Flags.TYPE_CHECKING:\n    import json\n",
                "imports 'import json'",
                id="attribute-of-another-owner",
            ),
            pytest.param("__import__('json')\n", "calls '__import__'", id="dunder-import"),
            pytest.param(
                "importlib.import_module('json')\n",
                "calls 'importlib.import_module'",
                id="import-module-attribute",
            ),
            pytest.param("import_module('json')\n", "calls 'import_module'", id="import-module"),
            pytest.param(
                "loaded = __import__('json') if True else None\n",
                "calls '__import__'",
                id="conditional-expression",
            ),
            pytest.param(
                "@__import__('json').dumps\ndef decorated() -> None: ...\n",
                "calls '__import__'",
                id="decorator",
            ),
            pytest.param(
                "@(lambda function: __import__('json') or function)\n"
                "def decorated() -> None: ...\n",
                "calls '__import__'",
                id="lambda-decorator",
            ),
            pytest.param(
                "class C:\n    @__import__('json').dumps\n    def method(self) -> None: ...\n",
                "calls '__import__'",
                id="method-decorator",
            ),
            pytest.param(
                "def default(value=__import__('json')) -> None: ...\n",
                "calls '__import__'",
                id="function-default",
            ),
            pytest.param(
                "def default(*, value=__import__('json')) -> None: ...\n",
                "calls '__import__'",
                id="keyword-default",
            ),
            pytest.param(
                "handler = lambda value=__import__('json'): value\n",
                "calls '__import__'",
                id="lambda-default",
            ),
            pytest.param(
                "(lambda: __import__('json'))()\n", "calls '__import__'", id="called-lambda"
            ),
            pytest.param(
                "if (loaded := __import__('json')):\n    pass\n",
                "calls '__import__'",
                id="walrus",
            ),
            pytest.param(
                "class C(__import__('json').JSONEncoder):\n    pass\n",
                "calls '__import__'",
                id="base-class",
            ),
            pytest.param(
                "class C(metaclass=__import__('abc').ABCMeta):\n    pass\n",
                "calls '__import__'",
                id="class-keyword",
            ),
            pytest.param(
                "values = [__import__('json') for _ in range(1)]\n",
                "calls '__import__'",
                id="comprehension",
            ),
        ],
    )
    def test_a_load_of_the_server_outside_its_block_is_found(self, added: str, found: str) -> None:
        changed = self.SERVER + "\n" + added

        assert import_block_problems(changed, self.PREFLIGHT) == [
            f"server.py {found} at load, outside its import block"
        ]

    @pytest.mark.parametrize(
        "added",
        [
            pytest.param("if TYPE_CHECKING:\n    import json\n", id="type-checking"),
            pytest.param(
                "if True:\n    if TYPE_CHECKING:\n        import json\n", id="nested-type-checking"
            ),
            pytest.param(
                "try:\n    if TYPE_CHECKING:\n        import json\nexcept ImportError:\n    pass\n",
                id="type-checking-in-try",
            ),
            pytest.param("def later() -> None:\n    import json\n", id="function"),
            pytest.param(
                "def later() -> None:\n"
                "    __import__('json')\n"
                "    importlib.import_module('json')\n",
                id="function-calls",
            ),
            pytest.param(
                "class K:\n"
                "    def method(self) -> None:\n"
                "        import json\n"
                "        __import__('json')\n",
                id="method",
            ),
            pytest.param("deferred = lambda: __import__('json')\n", id="lambda"),
            pytest.param(
                "async def later() -> None:\n    async with contextlib.nullcontext():\n"
                "        import json\n",
                id="async-with-in-async-function",
            ),
            pytest.param("x = 1\n", id="statement"),
        ],
    )
    def test_what_is_deferred_or_never_runs_is_not_found(self, added: str) -> None:
        assert import_block_problems(self.SERVER + "\n" + added, self.PREFLIGHT) == []

    @pytest.mark.parametrize(
        ("source", "found"),
        [
            pytest.param(
                "import typing\nif typing.TYPE_CHECKING:\n    import json\n", [], id="typing-module"
            ),
            pytest.param(
                "import typing as t\nif t.TYPE_CHECKING:\n    import json\n", [], id="typing-alias"
            ),
            pytest.param(
                "from typing import TYPE_CHECKING as CHECKING\nif CHECKING:\n    import json\n",
                [],
                id="name-alias",
            ),
            pytest.param(
                "if TYPE_CHECKING:\n    import json\n",
                ["imports 'import json'"],
                id="name-not-from-typing",
            ),
            pytest.param(
                "import typing\nif typing.TYPE_CHECKING:\n    pass\nelse:\n    import json\n",
                ["imports 'import json'"],
                id="else-branch",
            ),
            pytest.param(
                "from importlib import import_module as load\nload('json')\n",
                ["calls 'load'"],
                id="import-module-alias",
            ),
            pytest.param(
                "def f(value: __import__('json')) -> __import__('json'): ...\n",
                ["calls '__import__'", "calls '__import__'"],
                id="annotations-evaluated",
            ),
            pytest.param(
                "from __future__ import annotations\n"
                "def f(value: __import__('json')) -> __import__('json'): ...\n"
                "x: __import__('json') = 1\n",
                [],
                id="annotations-lazy",
            ),
            pytest.param("x: __import__('json') = 1\n", ["calls '__import__'"], id="variable"),
        ],
    )
    def test_the_scan_follows_the_names_the_module_imports(
        self, source: str, found: list[str]
    ) -> None:
        assert loaded_outside_block(source) == found

    @pytest.mark.parametrize(
        ("added", "kind"),
        [
            pytest.param("\nVALUE = 1\n", "Assign", id="assignment"),
            pytest.param(
                "\ntry:\n    import json\nexcept ImportError:\n    pass\n", "Try", id="try"
            ),
            pytest.param("\nif TYPE_CHECKING:\n    import json\n", "If", id="if"),
        ],
    )
    def test_a_statement_that_is_not_an_import_in_the_preflight_is_found(
        self, added: str, kind: str
    ) -> None:
        problems = import_block_problems(self.SERVER, self.PREFLIGHT + added)

        assert [problem.split(" at line ")[0] for problem in problems] == [
            f"_preflight.py holds {kind}"
        ]
