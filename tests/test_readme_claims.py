"""Tests that the README's checkable claims match the release it ships with.

Four claims are checked, and the first two went stale once each because nothing tied
them to the code:

* The compatibility table's newest row names the same ``engrava`` range as the dependency
  declared in ``pyproject.toml``. The table is maintained by hand; this test is what notices
  when a range move leaves it a release behind.
* The example ``engrava.yaml`` loads with Engrava's own configuration loader. The example is
  read out of the README through the documentation census (``tests/docs``), which finds it by
  its registered key and requires it to equal the approved mapping, so it is the README that gets
  tested and an edit that moves or changes it is noticed first.
* The paragraph on which writes get embedded agrees with what loading that same example
  through Engrava's own config loader actually yields for ``embeddings.auto_embed`` -- the
  server's own path, not a value read off a dataclass in isolation -- so a change to
  either the loader's default or the example turns this claim red instead of quietly
  going stale.
* The example ``engrava.yaml``'s ``database.path`` is an absolute path.

None of the tests skip or pass vacuously: a table, example, or paragraph that cannot be
found is a failure, because a claim that has gone missing is the same defect as one that
is wrong.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path, PurePosixPath

import pytest
from engrava import ConfigError, load_config
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

from tests.docs.registry import (
    Entry,
    cell_key_of,
    current_texts,
    discover_all,
    example,
)
from tests.docs.support import (
    compatibility_rows,
    load_yaml,
    use_documents,
    with_row_after,
    yaml_text,
)

#: Repository root, located from this test file's path (never hardcoded).
REPO_ROOT = Path(__file__).resolve().parent.parent

#: The canonical (PEP 503-normalized) distribution name of the library this server wraps.
ENGRAVA_CANONICAL_NAME = canonicalize_name("engrava")

#: The heading of the README section that holds the compatibility table.
_COMPATIBILITY_HEADING = re.compile(r"^## Compatibility[ \t]*$", re.MULTILINE)

#: Any Markdown heading line, used to bound a section.
_HEADING = re.compile(r"^#{1,6} ", re.MULTILINE)

#: The heading of the README section that documents store resolution and setup.
_CONFIGURATION_HEADING = re.compile(r"^## Configuration[ \t]*$", re.MULTILINE)

#: The paragraph that follows the **Recommended:** paragraph, captured up to the blank
#: line that ends it. Searched only within the bounded Configuration section, so a
#: **Recommended:** paragraph appearing in some later section could not be matched instead.
_WRITE_EMBEDDING_PARAGRAPH = re.compile(
    r"^\*\*Recommended:\*\*.*?\n\n(?P<paragraph>.*?)\n\n", re.MULTILINE | re.DOTALL
)

#: The heading that introduces the README's example configuration file.
_EXAMPLE_CONFIG_HEADING = re.compile(r"^### Example `engrava\.yaml`[ \t]*$", re.MULTILINE)

#: Value the example's ``${OPENAI_API_KEY}`` reference resolves to under test.
_FAKE_API_KEY = "not-a-real-key"


def _readme_text() -> str:
    """Read ``README.md`` as text.

    Returns:
        The full contents of the repository README.

    """
    return (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def _compatibility_table_rows(readme: str) -> list[tuple[tuple[int, int], str]]:
    """Read the compatibility table through the documentation census.

    Args:
        readme: The full README text, which the census reads from the file itself; the argument
            keeps the heading check below meaningful.

    Returns:
        One ``((major, minor), engrava_range)`` pair per table row, in README order.

    """
    if _COMPATIBILITY_HEADING.search(readme) is None:
        pytest.fail("README has no '## Compatibility' section")
    rows = []
    for version, range_cell in compatibility_rows():
        found = re.fullmatch(r"(?P<major>\d+)\.(?P<minor>\d+)\.x", version.text)
        if found is None:
            pytest.fail(f"README's compatibility table has a row {version.text!r}, not X.Y.x")
        rows.append(((int(found["major"]), int(found["minor"])), range_cell.text))
    return rows


def _declared_engrava_range() -> SpecifierSet:
    """Read the plain ``engrava`` requirement from ``pyproject.toml``.

    The ``engrava[vec]`` and provider-extra requirements are deliberately skipped: the
    compatibility table describes the base dependency.

    Returns:
        The specifier set of the one ``engrava`` entry in ``[project].dependencies`` that
        carries no extras.

    """
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    project = pyproject["project"]
    assert isinstance(project, dict)
    dependencies = project["dependencies"]
    assert isinstance(dependencies, list)

    plain = [
        requirement
        for requirement in map(Requirement, dependencies)
        if canonicalize_name(requirement.name) == ENGRAVA_CANONICAL_NAME and not requirement.extras
    ]
    assert len(plain) == 1, f"expected exactly one plain engrava dependency, found {plain}"
    return plain[0].specifier


def _example_config_yaml(readme: str) -> str:
    """Extract the README's example ``engrava.yaml`` as text.

    The block is found by its registered key in the documentation census and must equal the
    mapping the registry approves before any test below uses it.

    Args:
        readme: The full README text (the census reads the file itself).

    Returns:
        The body of the example block.

    """
    if _EXAMPLE_CONFIG_HEADING.search(readme) is None:
        pytest.fail("README has no '### Example `engrava.yaml`' heading")
    body = yaml_text(example("R3"), "yaml")
    if not body.strip():
        pytest.fail("README's example `engrava.yaml` block is empty")
    return body


def _configuration_section(readme: str) -> str:
    """Extract the README's ``## Configuration`` section.

    Args:
        readme: The full README text.

    Returns:
        The section's text, from just after the ``## Configuration`` heading up to (not
        including) the next heading of any level.

    """
    heading = _CONFIGURATION_HEADING.search(readme)
    if heading is None:
        pytest.fail("README has no '## Configuration' section")
    section = readme[heading.end() :]
    next_heading = _HEADING.search(section)
    if next_heading is not None:
        section = section[: next_heading.start()]
    return section


def _write_embedding_paragraph(readme: str) -> str:
    """Extract the paragraph that follows the Configuration section's **Recommended:** one.

    Args:
        readme: The full README text.

    Returns:
        The paragraph's text, with internal newlines collapsed to single spaces so a
        rewrap that changes nothing but line breaks does not change what a substring
        check sees.

    """
    match = _WRITE_EMBEDDING_PARAGRAPH.search(_configuration_section(readme))
    if match is None:
        pytest.fail(
            "README has no paragraph following '**Recommended:**' in its Configuration section"
        )
    return " ".join(match["paragraph"].split())


def test_compatibility_table_newest_row_matches_the_dependency_range() -> None:
    """The table's newest row names the range ``pyproject.toml`` requires of ``engrava``.

    The newest row is chosen by version, not by position, so a row added out of order is
    still the one compared. Both cells are compared: the range, and the version cell, whose
    minor is the minor of the range's floor (the checkout's own version is still the release
    before, so the floor is the one thing it can be read from).
    """
    version, table_range = max(_compatibility_table_rows(_readme_text()), key=lambda row: row[0])
    declared = _declared_engrava_range()

    assert SpecifierSet(table_range) == declared, (
        f"README compatibility table's newest row is {version[0]}.{version[1]}.x -> "
        f"{table_range!r}, but pyproject.toml requires engrava{declared}"
    )
    floors = [spec.version for spec in declared if spec.operator == ">="]
    assert len(floors) == 1, f"expected one >= floor in {declared}"
    assert tuple(int(part) for part in floors[0].split(".")[:2]) == version, (
        f"README compatibility table's newest row says {version[0]}.{version[1]}.x, but the "
        f"declared range starts at {floors[0]}"
    )


def _versions_of_the_table() -> list[tuple[int, int]]:
    """The (major, minor) of every row of the compatibility table as the documents hold it now."""
    versions = []
    for version, _range in compatibility_rows():
        found = re.fullmatch(r"(\d+)\.(\d+)\.x", version.text)
        assert found is not None, version.text
        versions.append((int(found[1]), int(found[2])))
    return versions


def _table_with_one_more_row(
    monkeypatch: pytest.MonkeyPatch, *, version: tuple[int, int], registered: bool
) -> None:
    """Make the documents hold one more compatibility row, claiming a range nobody declared.

    The row is added below the last row of the table as it is discovered now (so it layers on a
    change already in place), its keys are those that follow from that row's, and its version is
    given by the caller, so nothing depends on how the table happens to be spelled, how many rows
    it has, or which version is the newest.
    """
    last_version, _last_range = compatibility_rows()[-1]
    match = re.search(r"/r(\d+)c1/k1$", last_version.item.key)
    assert match is not None, last_version.item.key
    row = int(match[1]) + 1
    cell = cell_key_of(last_version.item.key)
    assert cell is not None
    label = f"{version[0]}.{version[1]}.x"
    range_text = ">=99,<100"
    changed = with_row_after("README.md", cell, [f"`{label}`", f"`{range_text}`"])
    texts = {"README.md": changed}
    added: list[Entry] = []
    if registered:
        discoveries = discover_all({**current_texts(), **texts})["README.md"]
        stem = last_version.item.key.rsplit(f"/r{row - 1}c1/k1", 1)[0]
        for column, text in ((1, label), (2, range_text)):
            span = discoveries.by_key()[f"{stem}/r{row}c{column}/k1"]
            assert span.text == text, span
            cell_item = discoveries.by_key()[cell_key_of(span.key)]
            added += [
                Entry(key=span.key, digest=span.digest, disposition="TESTED", ref=""),
                Entry(
                    key=cell_item.key,
                    digest=cell_item.digest,
                    disposition="TESTED",
                    ref="",
                    approved=cell_item.text,
                ),
            ]
    use_documents(monkeypatch, texts, added)


def _successor_of_the_newest_row() -> tuple[int, int]:
    """The version after the newest row of the table, whatever the table holds."""
    major, minor = max(_versions_of_the_table())
    return major, minor + 1


def _predecessor_of_the_oldest_row() -> tuple[int, int]:
    """The version before the oldest row of the table, whatever the table holds."""
    major, minor = min(_versions_of_the_table())
    return major, minor - 1


def test_a_row_added_to_the_table_is_a_row_the_binding_finds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer row with a range nobody declared is the newest row, and it fails the comparison."""
    before = len(compatibility_rows())
    newest = _successor_of_the_newest_row()
    _table_with_one_more_row(monkeypatch, version=newest, registered=True)
    assert len(compatibility_rows()) == before + 1
    with pytest.raises(AssertionError, match=rf"newest row is {newest[0]}\.{newest[1]}\.x"):
        test_compatibility_table_newest_row_matches_the_dependency_range()


def test_a_historical_row_changes_neither_the_binding_nor_what_the_regression_finds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a registered historical row added first, the newest row is still the one compared."""
    _table_with_one_more_row(monkeypatch, version=_predecessor_of_the_oldest_row(), registered=True)
    test_compatibility_table_newest_row_matches_the_dependency_range()
    before = len(compatibility_rows())
    newest = _successor_of_the_newest_row()
    _table_with_one_more_row(monkeypatch, version=newest, registered=True)
    assert len(compatibility_rows()) == before + 1
    with pytest.raises(AssertionError, match=rf"newest row is {newest[0]}\.{newest[1]}\.x"):
        test_compatibility_table_newest_row_matches_the_dependency_range()


def test_a_row_without_a_registry_entry_is_refused_by_the_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row that no entry approves cannot be read as the newest row."""
    _table_with_one_more_row(monkeypatch, version=_successor_of_the_newest_row(), registered=False)
    with pytest.raises(AssertionError, match="not registered"):
        compatibility_rows()


def test_example_engrava_yaml_loads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The README's example ``engrava.yaml`` is accepted by Engrava's own loader.

    The loader only parses and validates: no store is opened, no embedding provider is
    built, and nothing touches the network.
    """
    monkeypatch.setenv("OPENAI_API_KEY", _FAKE_API_KEY)
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(_example_config_yaml(_readme_text()), encoding="utf-8")

    try:
        config = load_config(config_path)
    except ConfigError as exc:
        pytest.fail(f"README's example engrava.yaml does not load: {exc}", pytrace=False)

    # The `${OPENAI_API_KEY}` reference resolved, so the embeddings block was really parsed.
    assert config.embeddings is not None
    assert config.embeddings.api_key == _FAKE_API_KEY


def test_readme_says_which_writes_get_embedded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The write-embedding paragraph agrees with what the README's own example loads to.

    Two things are pinned. First, that loading the README's example ``engrava.yaml`` through
    Engrava's own config loader -- the same path the server itself takes, not a value read
    off a dataclass in isolation -- yields ``auto_embed`` off; the example never sets it, so
    this is the default a reader following the README actually gets. If Engrava's loader
    default (or the example) ever makes that ``True``, this goes red instead of leaving the
    README's claim quietly wrong. Second, that the paragraph explaining what that setting
    means still makes every point: which provider embeds the query, that `store_thought`
    gets no embedding while off, that `search_memory`'s vector ranking (not its keyword
    ranking) is what can't match it, that `update_thought` leaves an existing embedding
    unrefreshed, and exactly which writes call the provider once it is on.
    """
    readme = _readme_text()
    example_yaml = _example_config_yaml(readme)

    # Without the check below, an example that set `auto_embed` itself would keep this test
    # green while it stopped testing Engrava's default at all.
    parsed_example = load_yaml(example_yaml)
    assert isinstance(parsed_example, dict)
    embeddings_section = parsed_example.get("embeddings")
    assert isinstance(embeddings_section, dict)
    assert "auto_embed" not in embeddings_section, (
        "README's example engrava.yaml now sets `embeddings.auto_embed` explicitly, so "
        "the assertion below no longer pins Engrava's default -- it pins the example instead"
    )

    monkeypatch.setenv("OPENAI_API_KEY", _FAKE_API_KEY)
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(example_yaml, encoding="utf-8")

    try:
        config = load_config(config_path)
    except ConfigError as exc:
        pytest.fail(f"README's example engrava.yaml does not load: {exc}", pytrace=False)

    # The example never sets `auto_embed`, so this is the loader's real default, on the
    # server's own path -- not a dataclass default read in isolation.
    assert config.embeddings is not None
    assert config.embeddings.auto_embed is False

    paragraph = _write_embedding_paragraph(readme)
    assert (
        "The provider this `yaml` declares is also the one that embeds search queries"
    ) in paragraph
    assert "`embeddings.auto_embed`" in paragraph
    assert "is off by default" in paragraph
    assert "`store_thought` gets no embedding" in paragraph
    assert "`search_memory`'s vector ranking cannot match it" in paragraph
    assert "keyword ranking still can" in paragraph
    assert (
        "an `update_thought` leaves whatever embedding the thought already had "
        "as it was, not refreshed"
    ) in paragraph
    assert (
        "With it on and an embedding provider configured, creating a thought, or changing "
        "its `essence` or `content`, also calls the provider"
    ) in paragraph


def test_example_engrava_yaml_uses_an_absolute_database_path() -> None:
    """The README's example ``engrava.yaml`` gives ``database.path`` as an absolute path.

    A relative path resolves against the server process's working directory, which the
    MCP client chooses, not against the yaml's folder.
    """
    parsed_example = load_yaml(_example_config_yaml(_readme_text()))
    assert isinstance(parsed_example, dict)
    database_section = parsed_example.get("database")
    assert isinstance(database_section, dict)
    path = database_section.get("path")
    assert isinstance(path, str)

    assert PurePosixPath(path).is_absolute(), (
        f"README's example engrava.yaml gives database.path as {path!r}, which is not "
        "an absolute path"
    )
