"""Find the environment variables a package reads, by observing names.

The guard that uses this module (``tests/test_manifest_environment_variables.py``)
compares the variables the package reads with the ones ``server.json`` declares. It
never works out which name a constant is bound to; it collects names that appear as
text and names Python bound at import, and compares the union. Three observations,
each a function of the package:

1. **Literal names** (:func:`scan_source`): every string constant that is, as a whole,
   an ``ENGRAVA_`` name, at any depth of any statement, and every string assigned to a
   name ending in ``_ENV_VAR`` (in a function, a class or a branch, and inside tuple or
   list unpacking, as well as at module level).
2. **Reads of the environment** (:func:`scan_source`): every written use of
   ``environ``, ``getenv``, ``putenv`` or ``unsetenv``, and every call to a read helper,
   classified by its key argument.
3. **Bound at import** (:func:`scan_imports`): every module of the package, found by
   walking packages and from the package's own ``.py`` files (a directory without an
   ``__init__.py`` is not walked), is imported, and every module attribute whose name
   ends in ``_ENV_VAR`` must be a ``str``; its value joins the set.

Nothing here rejects a statement for its shape. A read whose key cannot be seen as a
name (a parameter, an f-string, a bulk read of the mapping) is a dynamic read: it is
allowed only from a table the caller passes in, with a reason, which is the review the
guard exists to force. Table entries are keyed by the source text as written.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import pkgutil
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypeVar

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping
    from types import ModuleType

#: A string that is, as a whole, a variable of this project. Matched with ``fullmatch``,
#: so a docstring or a message that merely mentions a name never counts.
PROJECT_NAME = re.compile(r"ENGRAVA_[A-Z0-9_]+")

#: The repository's naming rule for a constant that holds a variable name.
ENV_VAR_SUFFIX = "_ENV_VAR"

#: The written tails that make a use of the environment (``os.environ``, ``os.getenv``,
#: ``from os import getenv`` and so on).
ENVIRONMENT_TAILS = frozenset({"environ", "getenv", "putenv", "unsetenv"})

#: The tails that are called with the variable's name as first argument.
_CALLED_TAILS = frozenset({"getenv", "putenv", "unsetenv"})

#: The methods of ``os.environ`` whose first argument is the variable's name.
_KEYED_METHODS = frozenset({"get", "pop", "setdefault"})

#: Keyword spellings of the name argument, for a call that passes it by keyword.
_KEY_KEYWORDS = frozenset({"key", "name"})

#: Nodes inside which a statement is no longer at module scope.
_INNER_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)

#: Nodes that bind the names of their generators' targets for their own body.
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)

#: What the entry point of a package is called.
MAIN_MODULE = "__main__"

#: What each refusal says, so that a test can ask for the category it expects.
UNDECLARED = "but server.json does not declare it"
UNREAD = "but the package never reads it"
DYNAMIC = "dynamic read of the environment"
COMPUTED = "is computed"
OUTSIDE_MODULE_SCOPE = "outside module scope"
ALIASED = "which hides its reads"
HELPER_REFERENCE = "is a read helper that is not called"
STALE = "matches no site (stale)"
NO_REASON = "has no reason"
NOT_A_STRING = "must be a str"
NOT_IMPORTED = "was not among the imported modules"
AMBIGUOUS = "matches more than one site"


class DynamicRead(NamedTuple):
    """A read of the environment whose variable name the source does not show.

    Attributes:
        path: The module's path below the package directory, in POSIX form.
        function: The innermost enclosing function or lambda (``<lambda>``), or
            ``<module>``.
        key: The key's source text as written, or, for a bulk read, the source text of
            the operation (``os.environ.copy()``, ``for k in os.environ``).

    """

    path: str
    function: str
    key: str


class ComputedValue(NamedTuple):
    """A ``*_ENV_VAR`` assignment whose value is neither a string nor a forward.

    Attributes:
        path: The module's path below the package directory, in POSIX form.
        target: The assigned name.
        source: The value's source text as written.

    """

    path: str
    target: str
    source: str


@dataclass
class Observation:
    """What an observation saw, and what it refuses.

    Attributes:
        names: Each observed variable name with the places that showed it.
        problems: One line per refusal, each beginning with its location.
        modules: For an import observation, the names of the modules it imported.

    """

    names: dict[str, list[str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)

    def add(self, name: str, where: str) -> None:
        """Record that ``where`` shows the variable ``name``."""
        places = self.names.setdefault(name, [])
        if where not in places:
            places.append(where)

    def merge(self, other: Observation) -> Observation:
        """Combine two observations into a new one.

        Returns:
            An observation holding both sets of names, problems and modules.

        """
        merged = Observation(problems=[*self.problems, *other.problems])
        merged.modules = [*self.modules, *other.modules]
        for source in (self, other):
            for name, places in source.names.items():
                for where in places:
                    merged.add(name, where)
        return merged


def _tail(node: ast.AST) -> str | None:
    """Return the last component of a written name, or ``None`` for any other node."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _listed(key: ast.expr | None) -> list[ast.expr] | None:
    """Wrap a key in a list, keeping ``None`` for a use that shows no key."""
    return None if key is None else [key]


def _call_key(call: ast.Call) -> ast.expr | None:
    """Return the expression a call passes as the variable's name, if it shows one."""
    if call.args:
        first = call.args[0]
        return None if isinstance(first, ast.Starred) else first
    for keyword in call.keywords:
        if keyword.arg in _KEY_KEYWORDS:
            return keyword.value
    return None


def _bound_names(target: ast.AST) -> list[ast.Name]:
    """Return every name a target binds, looking inside tuples, lists and ``*`` targets."""
    if isinstance(target, ast.Name):
        return [target]
    if isinstance(target, ast.Tuple | ast.List):
        return [name for element in target.elts for name in _bound_names(element)]
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    return []


_Entry = TypeVar("_Entry", "DynamicRead", "ComputedValue")


class _Site(NamedTuple):
    """Where a reviewed entry was matched: one occurrence in a module."""

    path: str
    line: int
    column: int

    def __str__(self) -> str:
        return f"{self.path}:{self.line}:{self.column}"


class _Outcome(NamedTuple):
    """One thing a key expression shows: a variable name, or dynamic source text."""

    node: ast.AST
    name: str | None
    text: str


class _Loop(NamedTuple):
    """The loop that binds a name: its literal elements, or ``None`` for any other iterable."""

    elements: list[ast.expr] | None


@dataclass
class _Tables:
    """The caller's reviewed tables and which of their entries a scan used."""

    dynamic: Mapping[DynamicRead, str]
    computed: Mapping[ComputedValue, str]
    helpers: frozenset[str]
    used_dynamic: dict[DynamicRead, set[_Site]] = field(default_factory=dict)
    used_computed: dict[ComputedValue, set[_Site]] = field(default_factory=dict)


class _ModuleScan:
    """The source observations over one parsed module."""

    def __init__(
        self,
        path: str,
        text: str,
        tables: _Tables,
        observation: Observation,
    ) -> None:
        self._path = path
        self._text = text
        self._tree = ast.parse(text, filename=path)
        self._tables = tables
        self._observation = observation
        self._parents: dict[ast.AST, ast.AST] = {
            child: parent
            for parent in ast.walk(self._tree)
            for child in ast.iter_child_nodes(parent)
        }

    def run(self) -> None:
        """Visit every node of the module once."""
        for node in ast.walk(self._tree):
            if isinstance(node, ast.Constant):
                self._literal(node)
            if isinstance(node, ast.Assign | ast.AnnAssign):
                self._assignment(node)
            if isinstance(node, ast.Import | ast.ImportFrom):
                self._import(node)
            if isinstance(node, ast.Name | ast.Attribute):
                self._reference(node)
            if isinstance(node, ast.Call) and _tail(node.func) in self._tables.helpers:
                self._helper_call(node)

    def _where(self, node: ast.AST) -> str:
        """Return ``path:line`` for a node."""
        return f"{self._path}:{getattr(node, 'lineno', 0)}"

    def _problem(self, node: ast.AST, message: str) -> None:
        self._observation.problems.append(f"{self._where(node)}: {message}")

    def _source(self, node: ast.AST) -> str:
        """Return a node's source text as written."""
        return ast.get_source_segment(self._text, node) or ast.unparse(node)

    def _enclosing_function(self, node: ast.AST) -> str:
        """Return the innermost function or lambda around a node, or ``<module>``."""
        current = self._parents.get(node)
        while current is not None:
            if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef):
                return current.name
            if isinstance(current, ast.Lambda):
                return "<lambda>"
            current = self._parents.get(current)
        return "<module>"

    def _at_module_scope(self, node: ast.AST) -> bool:
        """Report whether no function, class or lambda surrounds a node."""
        current = self._parents.get(node)
        while current is not None:
            if isinstance(current, _INNER_SCOPES):
                return False
            current = self._parents.get(current)
        return True

    def _inside(self, node: ast.AST, ancestor: ast.AST) -> bool:
        """Report whether ``node`` is ``ancestor`` or somewhere below it."""
        current: ast.AST | None = node
        while current is not None:
            if current is ancestor:
                return True
            current = self._parents.get(current)
        return False

    def _literal(self, node: ast.Constant) -> None:
        """Observation 1: a string constant that is, as a whole, a project name."""
        value = node.value
        if isinstance(value, str) and PROJECT_NAME.fullmatch(value):
            self._observation.add(value, self._where(node))

    def _assignment(self, node: ast.Assign | ast.AnnAssign) -> None:
        """Observation 1b: a ``*_ENV_VAR`` assignment at any depth, unpacking included."""
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if node.value is None:
            return
        for target in targets:
            self._assign_to(node, target, node.value)

    def _assign_to(self, node: ast.AST, target: ast.expr, value: ast.expr) -> None:
        """Apply the value rules to every ``*_ENV_VAR`` name a target binds."""
        if isinstance(target, ast.Name):
            if target.id.endswith(ENV_VAR_SUFFIX):
                self._bind(node, target.id, value)
        elif isinstance(target, ast.Tuple | ast.List):
            if isinstance(value, ast.Tuple | ast.List) and self._pair(node, target, value):
                return
            # The correspondence is not known: each name is reviewed together with the
            # whole assignment as written, so a change of arrangement is a new source.
            for name in _bound_names(target):
                if name.id.endswith(ENV_VAR_SUFFIX):
                    self._computed(node, name.id, self._source(node))

    def _pair(
        self, node: ast.AST, target: ast.Tuple | ast.List, value: ast.Tuple | ast.List
    ) -> bool:
        """Pair targets with the elements of a literal sequence, if the pairing is known.

        Without a starred target the lengths must match. With one starred target, the
        targets before it pair with the first elements and the targets after it with the
        last ones; the starred remainder is reviewed as a computed value.

        Returns:
            ``True`` when the pairing was applied, ``False`` when it is indeterminate.

        """
        if any(isinstance(item, ast.Starred) for item in value.elts):
            return False
        starred = [i for i, item in enumerate(target.elts) if isinstance(item, ast.Starred)]
        if not starred:
            if len(value.elts) != len(target.elts):
                return False
            for element, element_value in zip(target.elts, value.elts, strict=True):
                self._assign_to(node, element, element_value)
            return True
        position = starred[0]
        trailing = len(target.elts) - position - 1
        if len(starred) > 1 or len(value.elts) < len(target.elts) - 1:
            return False
        before = zip(target.elts[:position], value.elts[:position], strict=True)
        after = zip(
            target.elts[position + 1 :], value.elts[len(value.elts) - trailing :], strict=True
        )
        for element, element_value in [*before, *after]:
            self._assign_to(node, element, element_value)
        for name in _bound_names(target.elts[position]):
            if name.id.endswith(ENV_VAR_SUFFIX):
                self._computed(node, name.id, self._source(node))
        return True

    def _bind(self, node: ast.AST, name: str, value: ast.expr) -> None:
        """Apply the three value rules to one ``*_ENV_VAR`` name."""
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            self._observation.add(value.value, self._where(value))
        elif isinstance(value, ast.Name | ast.Attribute):
            if not self._at_module_scope(node):
                self._problem(
                    node,
                    f"{name} forwards {self._source(value)} {OUTSIDE_MODULE_SCOPE}; "
                    "assign the string itself",
                )
        else:
            self._computed(node, name, self._source(value))

    def _site(self, node: ast.AST) -> _Site:
        """Return the occurrence a node stands for."""
        return _Site(self._path, getattr(node, "lineno", 0), getattr(node, "col_offset", 0))

    def _computed(self, node: ast.AST, target: str, source: str) -> None:
        """Accept a computed ``*_ENV_VAR`` value only from the reviewed table."""
        key = ComputedValue(self._path, target, source)
        if key in self._tables.computed:
            self._tables.used_computed.setdefault(key, set()).add(self._site(node))
            return
        self._problem(
            node,
            f"{target} {COMPUTED} ({source}); import sees one branch only, so add it to "
            "ALLOWED_COMPUTED_ENV_VARS with a reason or assign a string",
        )

    def _import(self, node: ast.Import | ast.ImportFrom) -> None:
        """Refuse an import that gives an environment accessor or a read helper another name."""
        watched = ENVIRONMENT_TAILS | self._tables.helpers
        for alias in node.names:
            base = alias.name.rpartition(".")[2]
            if base in watched and alias.asname not in {None, base}:
                self._problem(
                    node,
                    f"{alias.name} is imported as {alias.asname}, {ALIASED}; "
                    "import it under its own name",
                )

    def _reference(self, node: ast.Name | ast.Attribute) -> None:
        """Classify a written name that is an environment accessor or a read helper."""
        tail = _tail(node)
        if tail in ENVIRONMENT_TAILS:
            self._environment_use(node)
        elif tail in self._tables.helpers:
            parent = self._parents.get(node)
            if not (isinstance(parent, ast.Call) and parent.func is node):
                self._problem(
                    node,
                    f"{self._source(node)} {HELPER_REFERENCE}; a reference could forward "
                    "an unreviewed name",
                )

    def _environment_use(self, use: ast.Name | ast.Attribute) -> None:
        """Observation 2: classify one written use of the environment by its key."""
        keys = self._keys_of_use(use)
        if keys is None:
            self._dynamic(use, self._operation_text(use))
            return
        for key in keys:
            self._classify(key, use)

    def _helper_call(self, call: ast.Call) -> None:
        """Observation 2: a call to a read helper is classified by its argument."""
        key = _call_key(call)
        if key is None:
            self._dynamic(call, self._source(call))
        else:
            self._classify(key, call)

    def _operation_text(self, use: ast.Name | ast.Attribute) -> str:
        """Return the source of the operation a bulk use performs, as written.

        A table entry for ``os.environ.copy()`` must not also admit ``os.environ.items()``
        or ``os.environ.get(*args)``, so the key is the whole operation and not the
        accessor alone. A method call or a call that takes the mapping is that call; any
        other context is the real source of the enclosing statement (up to the use, for
        the header of a compound statement), never a synthesised or shortened text.
        """
        parent = self._parents.get(use)
        if isinstance(parent, ast.Attribute) and parent.value is use:
            call = self._parents.get(parent)
            return self._source(
                call if isinstance(call, ast.Call) and call.func is parent else parent
            )
        if isinstance(parent, ast.keyword):
            parent = self._parents.get(parent)
        if isinstance(parent, ast.Call):
            return self._source(parent)
        return self._statement_text(use)

    def _statement_text(self, use: ast.AST) -> str:
        """Return the enclosing statement as written, or its header up to ``use``."""
        last = use
        node: ast.AST | None = use
        while node is not None and not isinstance(node, ast.stmt):
            if hasattr(node, "end_lineno"):
                last = node
            node = self._parents.get(node)
        if node is None:
            return self._source(use)
        if not hasattr(node, "body"):
            return self._source(node)
        header = ast.Pass()
        header.lineno, header.col_offset = node.lineno, node.col_offset
        header.end_lineno = getattr(last, "end_lineno", None)
        header.end_col_offset = getattr(last, "end_col_offset", None)
        return ast.get_source_segment(self._text, header) or self._source(use)

    def _keys_of_use(self, use: ast.Name | ast.Attribute) -> list[ast.expr] | None:
        """Return the key expressions a use of the environment shows.

        Returns:
            The keys, or ``None`` when the use is not one of the keyed shapes (a bulk
            read: ``.items()``, iteration, an alias, a bare reference).

        """
        parent = self._parents.get(use)
        if isinstance(parent, ast.Call) and parent.func is use:
            return _listed(_call_key(parent) if _tail(use) in _CALLED_TAILS else None)
        if _tail(use) != "environ":
            return None
        if isinstance(parent, ast.Subscript) and parent.value is use:
            return [parent.slice]
        if isinstance(parent, ast.Attribute) and parent.value is use:
            return self._method_keys(parent)
        return _listed(self._membership_key(use))

    def _method_keys(self, method: ast.Attribute) -> list[ast.expr] | None:
        """Return the keys of ``environ.get(...)``, ``.pop``, ``.setdefault`` or ``.keys()``."""
        call = self._parents.get(method)
        if not (isinstance(call, ast.Call) and call.func is method):
            return None
        if method.attr in _KEYED_METHODS:
            return _listed(_call_key(call))
        if method.attr == "keys":
            return _listed(self._membership_key(call))
        return None

    def _membership_key(self, operand: ast.AST) -> ast.expr | None:
        """Return the left operand when ``operand`` is the right side of ``in``/``not in``."""
        compare = self._parents.get(operand)
        if not isinstance(compare, ast.Compare):
            return None
        for index, comparator in enumerate(compare.comparators):
            if comparator is operand and isinstance(compare.ops[index], ast.In | ast.NotIn):
                return compare.left if index == 0 else compare.comparators[index - 1]
        return None

    def _outcomes(self, key: ast.expr) -> list[_Outcome]:
        """Classify a key expression without resolving any name.

        The nearest enclosing loop that binds a bare-name key decides first: a literal
        tuple or list is read element by element, and any other iterable makes the key
        dynamic, whatever the name looks like and whatever an outer loop binds.

        Returns:
            One outcome per name shown or per dynamic piece; none for a ``*_ENV_VAR``
            reference, which observations 1b and 3 cover.

        """
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return [_Outcome(key, key.value, key.value)]
        if isinstance(key, ast.Name):
            loop = self._binding_loop(key)
            if loop is not None:
                if loop.elements is None:
                    return [_Outcome(key, None, self._source(key))]
                # Each element is classified at its own position, so one that is itself
                # a variable of an enclosing loop is resolved by that loop.
                return [outcome for element in loop.elements for outcome in self._outcomes(element)]
        tail = _tail(key)
        if tail is not None and tail.endswith(ENV_VAR_SUFFIX):
            return []
        return [_Outcome(key, None, self._source(key))]

    def _binding_loop(self, name: ast.Name) -> _Loop | None:
        """Return the nearest enclosing loop or comprehension that binds ``name``."""
        child: ast.AST = name
        parent = self._parents.get(child)
        while parent is not None and not isinstance(parent, _INNER_SCOPES):
            loop = self._binds(parent, child, name)
            if loop is not None:
                return loop
            child, parent = parent, self._parents.get(parent)
        return None

    def _binds(self, parent: ast.AST, child: ast.AST, name: ast.Name) -> _Loop | None:
        """Report whether ``parent`` is a loop that binds ``name`` for ``child``."""
        if isinstance(parent, ast.For | ast.AsyncFor):
            if child is parent.iter or name.id not in {n.id for n in _bound_names(parent.target)}:
                return None
            if isinstance(parent.target, ast.Name) and isinstance(
                parent.iter, ast.Tuple | ast.List
            ):
                return _Loop(list(parent.iter.elts))
            return _Loop(None)
        if isinstance(parent, _COMPREHENSIONS):
            bound = {n.id for g in parent.generators for n in _bound_names(g.target)}
            if name.id in bound and not self._inside(name, parent.generators[0].iter):
                return _Loop(None)
        return None

    def _classify(self, key: ast.expr, anchor: ast.AST) -> None:
        """Record what a key shows: a name joins the set, anything else is dynamic."""
        for outcome in self._outcomes(key):
            if outcome.name is not None:
                self._observation.add(outcome.name, self._where(outcome.node))
            else:
                self._dynamic(anchor, outcome.text)

    def _dynamic(self, anchor: ast.AST, text: str) -> None:
        """Accept a dynamic read only from the reviewed table."""
        key = DynamicRead(self._path, self._enclosing_function(anchor), text)
        if key in self._tables.dynamic:
            self._tables.used_dynamic.setdefault(key, set()).add(self._site(anchor))
            return
        self._problem(
            anchor,
            f"{DYNAMIC} ({text}) in {key.function}; use a *_ENV_VAR "
            "constant or add it to ALLOWED_DYNAMIC_READS with a reason",
        )


def package_directory(package_name: str) -> Path:
    """Return the directory of an importable package, as the import system reports it.

    Args:
        package_name: The package's import name.

    Returns:
        The package directory.

    Raises:
        LookupError: If the package cannot be found or has no directory.

    """
    spec = importlib.util.find_spec(package_name)
    locations = None if spec is None else spec.submodule_search_locations
    if not locations:
        msg = f"package {package_name!r} was not found"
        raise LookupError(msg)
    return Path(next(iter(locations)))


def scan_source(
    package_dir: Path,
    allowed_dynamic: Mapping[DynamicRead, str],
    allowed_computed: Mapping[ComputedValue, str],
) -> Observation:
    """Run observations 1, 1b and 2 over every ``.py`` file below a package directory.

    Args:
        package_dir: The package's directory.
        allowed_dynamic: The reviewed dynamic reads, each with its reason. The read
            helpers are the functions it names.
        allowed_computed: The reviewed computed ``*_ENV_VAR`` values, each with its reason.

    Returns:
        The names the source shows and every refusal, including a table entry that
        matched no site and one that has no reason.

    """
    tables = _Tables(
        dynamic=allowed_dynamic,
        computed=allowed_computed,
        helpers=frozenset(entry.function for entry in allowed_dynamic),
    )
    observation = Observation()
    for path in sorted(package_dir.rglob("*.py")):
        relative = path.relative_to(package_dir).as_posix()
        _ModuleScan(relative, path.read_text(encoding="utf-8"), tables, observation).run()
    _audit("ALLOWED_DYNAMIC_READS", allowed_dynamic, tables.used_dynamic, observation)
    _audit("ALLOWED_COMPUTED_ENV_VARS", allowed_computed, tables.used_computed, observation)
    return observation


def _audit(
    label: str,
    table: Mapping[_Entry, str],
    used: Mapping[_Entry, set[_Site]],
    observation: Observation,
) -> None:
    """Refuse a reviewed entry that matched nothing, matched several sites, or has no reason."""
    for entry, reason in table.items():
        sites = used.get(entry, set())
        if not sites:
            observation.problems.append(f"{label} entry {entry} {STALE}")
        elif len(sites) > 1:
            places = ", ".join(str(site) for site in sorted(sites))
            observation.problems.append(
                f"{label} entry {entry} {AMBIGUOUS} ({places}); one entry reviews one occurrence"
            )
        if not isinstance(reason, str) or not reason.strip():
            observation.problems.append(f"{label} entry {entry} {NO_REASON}")


def _reraise(_name: str) -> None:
    """Fail the walk on a package that does not import, instead of skipping it."""
    raise  # noqa: PLE0704 - called from the walker's except clause, where this re-raises


def source_module_names(package_name: str) -> list[str]:
    """Name every module the package's ``.py`` files make importable.

    ``pkgutil.walk_packages`` does not descend into a directory that has no
    ``__init__.py``; the files are still importable, so they are named from the files.

    Args:
        package_name: The package's import name.

    Returns:
        The dotted names, excluding the package itself.

    """
    root = package_directory(package_name)
    names = []
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if parts:
            names.append(".".join([package_name, *parts]))
    return names


def import_modules(package_name: str) -> list[ModuleType]:
    """Import a package and every module below it, ``__main__`` included.

    Args:
        package_name: The package's import name.

    Returns:
        The package followed by each of its modules, as imported.

    """
    package = importlib.import_module(package_name)
    names = [
        info.name
        for info in pkgutil.walk_packages(
            package.__path__, prefix=f"{package_name}.", onerror=_reraise
        )
    ]
    names.extend(name for name in source_module_names(package_name) if name not in names)
    return [package, *(importlib.import_module(name) for name in names)]


def scan_imports(package_name: str) -> Observation:
    """Observation 3: read every ``*_ENV_VAR`` attribute of the imported modules.

    Args:
        package_name: The package's import name.

    Returns:
        The values of the attributes that are strings, a problem for each that is not,
        and the names of the modules imported.

    """
    observation = Observation()
    for module in import_modules(package_name):
        observation.modules.append(module.__name__)
        # vars() holds every attribute that exists; dir() adds what a module advertises
        # (a custom __dir__ can leave a materialised constant out of it).
        for attribute in sorted({*vars(module), *dir(module)}):
            if not attribute.endswith(ENV_VAR_SUFFIX):
                continue
            value = getattr(module, attribute)
            where = f"{module.__name__}.{attribute}"
            if isinstance(value, str):
                observation.add(value, where)
            else:
                observation.problems.append(
                    f"{where} is a {type(value).__name__}; a *_ENV_VAR constant {NOT_A_STRING}"
                )
    expected = [f"{package_name}.{MAIN_MODULE}", *source_module_names(package_name)]
    observation.problems.extend(
        f"{name} {NOT_IMPORTED}" for name in expected if name not in observation.modules
    )
    return observation


def compare_with_manifest(
    observed: Mapping[str, Iterable[str]], declared: Collection[str]
) -> list[str]:
    """Compare the observed names with the declared ones, in both directions.

    Args:
        observed: Each observed name with the places that showed it.
        declared: The names ``server.json`` declares.

    Returns:
        One line per undeclared variable (naming where it is read) and per declared
        variable nothing reads.

    """
    problems = [
        f"{name} is read at {', '.join(places)} {UNDECLARED}"
        for name, places in sorted(observed.items())
        if name not in declared
    ]
    problems.extend(
        f"server.json declares {name} {UNREAD}" for name in sorted(declared) if name not in observed
    )
    return problems
