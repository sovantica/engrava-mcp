"""The registry of documented examples, and the census checks over it.

The registry (``registry.json``) holds one entry per item the census finds, keyed by the item's
structural key and carrying the SHA-256 of the item's text. The key finds the item and the
digest is the change guard: an item whose text changed fails the census until its entry has
been looked at again. The registry stores every approved key explicitly, so a new occurrence of
an approved text has no entry and fails.

A disposition says what the entry stands for:

``TESTED``
    the item is exercised by the named test cases, which read its text from the document by
    reference (see :func:`example`);
``NAME``
    an identifier, not an example (a tool, argument, field, variable, package, file or option
    name, a type or status value, a placeholder);
``LABEL``
    an approved multi-word identifier that is not an example to run;
``EXEMPT``
    with a reason from :data:`EXEMPT_REASONS`;
``PROSE``
    a block of text that was checked and holds no example outside code formatting.

This module also provides the maintenance command ``python -m tests.docs.registry refresh``,
which recomputes the digest of every entry whose key still matches an item and lists the items
without an entry. It never invents a disposition; a changed item must still be checked and approved.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from tests.docs.census import Discovery, Item, digest_of, discover
from tests.docs.recording import record
from tests.docs.shellwords import parse_span_command

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = Path(__file__).with_name("registry.json")

#: The documents the census reads, in report order.
DOCUMENTS = ("README.md", "CONTRIBUTING.md", "BRANCHING.md")

DISPOSITIONS = ("TESTED", "NAME", "LABEL", "EXEMPT", "PROSE")

#: Why an item is exempt from a test of its own.
EXEMPT_REASONS = (
    "counter-example",
    "diagram",
    "placeholder-grammar",
    "style-example",
    "installer-behaviour",
)

#: Dispositions each kind of item may carry.
_ALLOWED = {
    "fence": {"TESTED", "EXEMPT"},
    "command": {"TESTED", "EXEMPT"},
    "span": {"TESTED", "NAME", "LABEL", "EXEMPT"},
    "prose": {"TESTED", "EXEMPT", "PROSE"},
}

_NAME_FORBIDDEN = re.compile(r"[\s{=<>]|:\s")

#: A key of a span that stands in a table cell; the group is the key of the cell's prose item.
_SPAN_IN_CELL = re.compile(r"^span\|(?P<cell>[^|]+\|[^|]+\|body/b[\d.]+/r\d+c\d+)/k\d+$")


@dataclass(frozen=True)
class Entry:
    """One approved registry entry.

    Attributes:
        key: The structural key of the item.
        digest: The SHA-256 of the item's text when its entry was approved.
        disposition: One of :data:`DISPOSITIONS`.
        reason: The ``EXEMPT`` reason, or the one-line reason of a ``LABEL``.
        note: For ``installer-behaviour``, the behaviour the item states.
        ref: A short name a test uses to find the entry.
        tests: The test case ids that exercise the item (``TESTED``).
        argv: The approved argument vector of a command (inline or fenced).
        approved: The approved structured content (members, a mapping), placeholders included.
        text: A short aid for readers of the file; never an identity and never read by a test.

    """

    key: str
    digest: str
    disposition: str
    reason: str = ""
    note: str = ""
    ref: str = ""
    tests: tuple[str, ...] = ()
    argv: tuple[str, ...] | None = None
    approved: Any = None
    text: str = ""
    confirmed: bool = False

    def to_json(self) -> dict[str, Any]:
        """Serialize without the empty fields."""
        data: dict[str, Any] = {"key": self.key, "digest": self.digest}
        data["disposition"] = self.disposition
        if self.reason:
            data["reason"] = self.reason
        if self.note:
            data["note"] = self.note
        if self.ref:
            data["ref"] = self.ref
        if self.tests:
            data["tests"] = list(self.tests)
        if self.argv is not None:
            data["argv"] = list(self.argv)
        if self.approved is not None:
            data["approved"] = self.approved
        if self.text:
            data["text"] = self.text
        if self.confirmed:
            data["confirmed"] = True
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Entry:
        """Read an entry written by :meth:`to_json`."""
        argv = data.get("argv")
        return cls(
            key=data["key"],
            digest=data["digest"],
            disposition=data["disposition"],
            reason=data.get("reason", ""),
            note=data.get("note", ""),
            ref=data.get("ref", ""),
            tests=tuple(data.get("tests", ())),
            argv=None if argv is None else tuple(argv),
            approved=data.get("approved"),
            text=data.get("text", ""),
            confirmed=bool(data.get("confirmed", False)),
        )


@dataclass
class Registry:
    """The entries, the table that assigns test modules to selections and the guard tests.

    A module that ``module_selection`` does not list runs in the ``default`` selection; the other
    selections are ``external`` (the install layer), ``docs_release`` and ``windows``.

    Attributes:
        entries: One approved entry per item.
        module_selection: Test module path to the selection that runs it.
        installer_files: Per uv version, the ``.dist-info`` files uv writes beyond the wheel's.
        guard_tests: Per selection, the census, guard and support cases that must run and pass.

    """

    entries: list[Entry] = field(default_factory=list)
    module_selection: dict[str, str] = field(default_factory=dict)
    installer_files: dict[str, list[str]] = field(default_factory=dict)
    guard_tests: dict[str, list[str]] = field(default_factory=dict)

    def selection_of(self, case_id: str) -> str:
        """Return the selection a test case id belongs to."""
        module = case_id.split("::", 1)[0]
        return self.module_selection.get(module, "default")

    def by_key(self) -> dict[str, Entry]:
        """Map each key to its entry (the first, should a key be duplicated)."""
        found: dict[str, Entry] = {}
        for entry in self.entries:
            found.setdefault(entry.key, entry)
        return found

    def duplicate_refs(self) -> dict[str, list[str]]:
        """Map each reference that names more than one entry to the keys of those entries."""
        keys: dict[str, list[str]] = {}
        for entry in self.entries:
            if entry.ref:
                keys.setdefault(entry.ref, []).append(entry.key)
        return {ref: found for ref, found in keys.items() if len(found) > 1}

    def by_ref(self) -> dict[str, Entry]:
        """Map each reference to its entry.

        Raises:
            AssertionError: When a reference names more than one entry: a dictionary would keep
                one of them and the other occurrence would be credited with testing it.

        """
        duplicates = self.duplicate_refs()
        assert not duplicates, f"a reference names more than one entry: {duplicates}"
        return {entry.ref: entry for entry in self.entries if entry.ref}

    @classmethod
    def load(cls, path: Path = REGISTRY_PATH) -> Registry:
        """Read a registry file."""
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            entries=[Entry.from_json(item) for item in data["entries"]],
            module_selection=dict(data.get("selections", {})),
            installer_files={
                key: list(value) for key, value in data.get("installer_files", {}).items()
            },
            guard_tests={key: list(value) for key, value in data.get("guard_tests", {}).items()},
        )

    def dumps(self) -> str:
        """Write the registry as JSON, one entry per line so a change reads as a line diff."""
        lines = ['{"format": 1,']
        selections = json.dumps(self.module_selection, sort_keys=True)
        lines.append(f'"selections": {selections},')
        installer = json.dumps(self.installer_files, sort_keys=True)
        lines.append(f'"installer_files": {installer},')
        groups = []
        for selection in sorted(self.guard_tests):
            ids = ",\n".join(
                "  " + json.dumps(case) for case in sorted(self.guard_tests[selection])
            )
            groups.append(f"{json.dumps(selection)}: [\n{ids}\n]")
        lines.append('"guard_tests": {' + ",\n".join(groups) + "},")
        lines.append('"entries": [')
        body = [json.dumps(entry.to_json(), ensure_ascii=True) for entry in self.entries]
        lines.append(",\n".join(body))
        lines.append("]}")
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Failure:
    """One census failure; the message names the item's key."""

    code: str
    key: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.detail}"


def discover_all(texts: Mapping[str, str]) -> dict[str, Discovery]:
    """Read several documents.

    Args:
        texts: Document name to text.

    Returns:
        The discovery of each document, by name.

    """
    return {name: discover(name, text) for name, text in texts.items()}


def repo_texts(root: Path = REPO_ROOT) -> dict[str, str]:
    """Read the documents the census covers from a checkout."""
    return {name: (root / name).read_text(encoding="utf-8") for name in DOCUMENTS}


def check_census(discoveries: Mapping[str, Discovery], registry: Registry) -> list[Failure]:
    """Compare what the documents hold with what the registry approves.

    Args:
        discoveries: The discovery of each document.
        registry: The registry under test.

    Returns:
        Every failure; an empty list means every item has exactly one approved disposition.

    """
    failures: list[Failure] = []
    items: dict[str, Item] = {}
    for discovery in discoveries.values():
        failures.extend(Failure("refused", r.key, r.message) for r in discovery.refusals)
        for item in discovery.items:
            if item.key in items:
                failures.append(
                    Failure("duplicate item", item.key, "the census found the key twice")
                )
            items.setdefault(item.key, item)
    failures.extend(
        Failure(
            "duplicate ref", ", ".join(keys), f"the reference {ref!r} names {len(keys)} entries"
        )
        for ref, keys in registry.duplicate_refs().items()
    )
    seen: set[str] = set()
    for entry in registry.entries:
        if entry.key in seen:
            failures.append(Failure("duplicate entry", entry.key, "two entries share this key"))
            continue
        seen.add(entry.key)
        item = items.get(entry.key)
        if item is None:
            failures.append(
                Failure("unmatched entry", entry.key, "no item of the documents has this key")
            )
            continue
        failures.extend(_check_entry(entry, item))
    failures.extend(
        Failure("missing entry", key, f"{item.kind} {item.text[:60]!r} has no registry entry")
        for key, item in items.items()
        if key not in seen
    )
    failures.extend(_cell_failures(registry, items))
    return failures


def cell_key_of(span_key: str) -> str | None:
    """The key of the table cell a span stands in, or ``None`` when it stands in none."""
    found = _SPAN_IN_CELL.match(span_key)
    return None if found is None else f"prose|{found['cell']}"


def _cell_failures(registry: Registry, items: Mapping[str, Item]) -> list[Failure]:
    """Require the whole cell of every tested span to be approved, text included.

    A binding that reads a span of a table cell reads it for what the cell says: a label such as
    ``Every route except `pip``` has the span ``pip`` and the opposite meaning. So the cell of a
    ``TESTED`` span carries its complete rendered text as its approved text (whatever its own
    disposition is), and the approved text must be the cell's text now, which a refreshed digest
    does not change.
    """
    by_key = registry.by_key()
    failures = []
    for entry in registry.entries:
        item = items.get(entry.key)
        if item is None:
            continue
        if entry.disposition == "TESTED" and item.kind == "span":
            cell = cell_key_of(entry.key)
            approved = None if cell is None else by_key.get(cell)
            if cell is not None and (approved is None or not isinstance(approved.approved, str)):
                detail = f"the table cell of {entry.ref} must have its complete text approved"
                failures.append(Failure("unapproved cell", cell, detail))
        elif (
            item.kind == "prose" and isinstance(entry.approved, str) and entry.approved != item.text
        ):
            detail = f"the text {item.text!r} differs from the approved {entry.approved!r}"
            failures.append(Failure("approved text differs", entry.key, detail))
    return failures


def _disposition_problems(entry: Entry, item: Item) -> list[str]:
    """Say what is wrong with an entry's disposition for the item it finds."""
    disposition = entry.disposition
    if disposition not in _ALLOWED[item.kind]:
        return [f"a {item.kind} cannot be {disposition!r}"]
    problems = []
    if disposition == "LABEL" and not entry.reason.strip():
        problems.append("a LABEL needs its one-line reason")
    if disposition == "EXEMPT" and entry.reason not in EXEMPT_REASONS:
        problems.append(f"unknown EXEMPT reason {entry.reason!r}")
    if entry.reason == "installer-behaviour" and not entry.note.strip():
        problems.append("installer-behaviour needs its note")
    if disposition == "PROSE" and not entry.confirmed:
        problems.append("a PROSE entry must be marked confirmed")
    if disposition == "TESTED" and not entry.tests:
        problems.append("a TESTED entry must name its tests")
    if disposition == "TESTED" and not entry.ref:
        problems.append("a TESTED entry needs a ref for its tests")
    return problems


def _check_entry(entry: Entry, item: Item) -> list[Failure]:
    """Check one entry against the item its key finds."""
    failures: list[Failure] = []
    if entry.digest != item.digest:
        detail = "the item changed since its entry was approved; check it and approve it again"
        failures.append(Failure("stale digest", entry.key, detail))
    failures.extend(
        Failure("disposition", entry.key, problem) for problem in _disposition_problems(entry, item)
    )
    if entry.disposition == "NAME" and _NAME_FORBIDDEN.search(item.text):
        detail = f"{item.text!r} is not an identifier (NAME)"
        failures.append(Failure("lexical rule", entry.key, detail))
    return failures


def posix_id(path: PurePath, root: PurePath) -> str:
    """The id of a repository file, as pytest writes it: relative to the root, with ``/`` always.

    ``str`` of a relative path uses the platform's separator, which is not the one test ids and
    the registry use, so ids are never built from ``str(path)``.
    """
    return path.relative_to(root).as_posix()


# ----- the repository's documents, for tests ---------------------------------------------------


@dataclass(frozen=True)
class Source:
    """The documents and the registry the documentation tests read, as one unit.

    Every test reads them through :func:`repo_discoveries`, :func:`repo_registry` and
    :func:`current_texts`, which answer from the active source, so a fixture that replaces the
    source changes what every test reads, including a test that imported those functions by name.
    """

    texts: dict[str, str]
    discoveries: dict[str, Discovery]
    registry: Registry


#: The source a fixture has put in place; ``None`` means the repository's own files.
ACTIVE_SOURCE: Source | None = None


@cache
def _disk_source() -> Source:
    """Read the repository's documents and registry once per process."""
    texts = repo_texts()
    return Source(texts, discover_all(texts), Registry.load())


def current_source() -> Source:
    """The source the tests read now: the fixture's if one is in place, else the files'."""
    return ACTIVE_SOURCE if ACTIVE_SOURCE is not None else _disk_source()


def repo_discoveries() -> dict[str, Discovery]:
    """The discovery of each document, from the active source."""
    return current_source().discoveries


def repo_registry() -> Registry:
    """The registry, from the active source."""
    return current_source().registry


def current_texts() -> dict[str, str]:
    """The text of each document, from the active source."""
    return current_source().texts


def with_documents(texts: Mapping[str, str], extra_entries: Sequence[Entry] = ()) -> Source:
    """Build a source from the active one with some documents replaced.

    The registry's digests are refreshed against the new documents (so a changed item is not
    caught as a stale digest) and ``extra_entries`` are added to it. What the registry approves,
    text and structure included, is untouched. Calling it again on top of an active source layers
    the changes.
    """
    base = current_source()
    merged = {**base.texts, **texts}
    discoveries = discover_all(merged)
    registry, _ = refresh(base.registry, discoveries)
    registry = replace(registry, entries=[*registry.entries, *extra_entries])
    return Source(merged, discoveries, registry)


@dataclass(frozen=True)
class Example:
    """An item resolved through its registry entry's reference."""

    entry: Entry
    item: Item

    @property
    def text(self) -> str:
        """The item's text as the document has it now."""
        return self.item.text

    @property
    def argv(self) -> list[str]:
        """The command's argument vector, checked against the approved one.

        Raises:
            AssertionError: When the documented command differs from the approved argv.

        """
        if self.item.command is not None:
            documented = self.item.command.argv
        else:
            parsed = parse_span_command(self.item.text)
            assert not isinstance(parsed, str), f"{self.entry.ref}: {parsed}"
            documented = parsed
        assert documented is not None, f"{self.entry.ref}: a PowerShell line has no argv"
        assert self.entry.argv is not None, f"{self.entry.ref}: the registry approves no argv"
        assert list(documented) == list(self.entry.argv), (
            f"{self.entry.ref}: the documented command {list(documented)} differs from the "
            f"approved argv {list(self.entry.argv)}"
        )
        self._check_labels()
        return list(documented)

    def _check_labels(self) -> None:
        """Compare the command's trailing comment and the comments above it with the approved."""
        if self.item.command is None:
            return
        approved = self.entry.approved if isinstance(self.entry.approved, dict) else {}
        expected = approved.get("annotation", "")
        assert self.item.command.annotation == expected, (
            f"{self.entry.ref}: the documented annotation {self.item.command.annotation!r} "
            f"differs from the approved {expected!r}"
        )
        expected_lead = approved.get("lead", [])
        assert list(self.item.lead) == expected_lead, (
            f"{self.entry.ref}: the comments above the command {list(self.item.lead)} differ from "
            f"the approved {expected_lead}"
        )

    @property
    def raw(self) -> str:
        """The command as written (comment removed), the only form of a PowerShell line."""
        assert self.item.command is not None, f"{self.entry.ref} is not a command"
        self._check_labels()
        return self.item.command.raw

    @property
    def annotation(self) -> str:
        """The trailing comment of a documented command."""
        assert self.item.command is not None, f"{self.entry.ref} is not a command"
        return self.item.command.annotation

    @property
    def fence_body(self) -> str:
        """The body of a fenced block, without its language line."""
        assert self.item.kind == "fence", f"{self.entry.ref} is not a fence"
        return self.item.text.split("\n", 1)[1]


def example(ref: str, *, incidental: bool = False) -> Example:
    """Find a documented item by the reference of its registry entry.

    Args:
        ref: The entry's ``ref``.
        incidental: Whether the read only builds a fixture and is not a binding of the case (see
            :func:`resolve`).

    Returns:
        The entry and the item its key finds in the document as it is now.

    Raises:
        AssertionError: When the reference or its key matches nothing.

    """
    entry = repo_registry().by_ref().get(ref)
    assert entry is not None, f"no registry entry has the ref {ref!r}"
    return resolve(entry, incidental=incidental)


def resolve(entry: Entry, *, incidental: bool = False) -> Example:
    """Find the item of a registry entry in the documents as they are now.

    The running test case is noted as having read the entry, by its reference and the structural
    key it resolved (see :mod:`tests.docs.recording`). A read that only builds a fixture, such as
    the environment of a case that never inspects the variable, is incidental: it is reported
    apart and is not a claim that the case tests the item.

    Args:
        entry: The entry; its key names the item.
        incidental: Whether the read is incidental.

    Returns:
        The entry and the item its key finds.

    Raises:
        AssertionError: When the key matches no item.

    """
    if entry.ref:
        record(entry.ref, entry.key, incidental=incidental)
    for discovery in repo_discoveries().values():
        found = discovery.by_key().get(entry.key)
        if found is not None:
            if entry.disposition == "TESTED" and found.kind == "span":
                _read_whole_cell(entry, incidental=incidental)
            return Example(entry, found)
    message = f"the key of {entry.ref or entry.key!r} matches no item: {entry.key}"
    raise AssertionError(message)


def _read_whole_cell(span: Entry, *, incidental: bool) -> None:
    """Compare the complete rendered text of a tested span's table cell with its approved text.

    A span read from a table cell is read for what the cell says, so reading it also reads the
    cell: the cell's entry must exist and approve exactly the text the cell has now.

    Raises:
        AssertionError: When the cell is not approved or its text is not the approved one.

    """
    cell_key = cell_key_of(span.key)
    if cell_key is None:
        return
    approved = repo_registry().by_key().get(cell_key)
    assert approved is not None, f"{span.ref}: its table cell {cell_key} has no registry entry"
    assert isinstance(approved.approved, str), f"{span.ref}: its table cell has no approved text"
    cell = resolve(approved, incidental=incidental).item
    assert cell.text == approved.approved, (
        f"{span.ref}: its table cell {cell.text!r} differs from the approved {approved.approved!r}"
    )


def commands_of(fence_ref: str, *, incidental: bool = False) -> list[str]:
    """List the references of the commands that stand inside a fence, in document order.

    Args:
        fence_ref: The fence's reference.
        incidental: Whether the read only takes an inventory (see :func:`resolve`).

    Returns:
        The references of the registered commands of that fence.

    """
    _kind, name, section, where = example(fence_ref, incidental=incidental).item.key.split("|")
    prefix = f"command|{name}|{section}|{where}/L"
    return [entry.ref for entry in repo_registry().entries if entry.key.startswith(prefix)]


# ----- maintenance ----------------------------------------------------------------------------


def refresh(registry: Registry, discoveries: Mapping[str, Discovery]) -> tuple[Registry, list[str]]:
    """Recompute the digest of every entry whose key still matches an item.

    Args:
        registry: The registry to refresh.
        discoveries: The documents as they are now.

    Returns:
        The refreshed registry and a line for each changed digest and each item without an entry.

    """
    items = {item.key: item for d in discoveries.values() for item in d.items}
    report: list[str] = []
    entries: list[Entry] = []
    known = set()
    for entry in registry.entries:
        known.add(entry.key)
        item = items.get(entry.key)
        if item is not None and item.digest != entry.digest:
            report.append(f"digest refreshed: {entry.key}")
            entry = replace(entry, digest=item.digest)  # noqa: PLW2901
        entries.append(entry)
    report.extend(f"no entry: {key}" for key in items if key not in known)
    report.extend(f"entry without item: {entry.key}" for entry in entries if entry.key not in items)
    return replace(registry, entries=entries), report


def digests_of(texts: Iterable[str]) -> list[str]:
    """Return the digest of each text (a convenience for maintainers)."""
    return [digest_of(text) for text in texts]


def main(argv: list[str]) -> int:
    """Run ``refresh`` (rewrite the digests) or ``check`` (list what the census would say)."""
    command = argv[1] if len(argv) > 1 else "check"
    registry = Registry.load()
    discoveries = discover_all(repo_texts())
    if command == "refresh":
        registry, report = refresh(registry, discoveries)
        REGISTRY_PATH.write_text(registry.dumps(), encoding="utf-8")
        sys.stdout.write("\n".join(report) + ("\n" if report else ""))
        return 0
    failures = check_census(discoveries, registry)
    sys.stdout.write("\n".join(str(failure) for failure in failures) + ("\n" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
