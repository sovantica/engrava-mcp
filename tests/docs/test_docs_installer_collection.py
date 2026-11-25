"""Collection of the installer layer: the default selection leaves it out, its marker finds it.

The installer cases need provisioned installers, the network and a long time, so the default
selection deselects them through the ``installer`` marker and the ``docs-installer`` job selects
them by it. A case that carried the marker but sat in another module, or a module that lost it,
would run in no job and look covered. Linux only: the module that holds the cases reads ``/proc``.
"""

from __future__ import annotations

from tests.docs.collection import collected, collected_everything, collected_where_they_run
from tests.docs.registry import repo_registry

INSTALLER_MODULE = "tests/docs/test_docs_installer.py"


def _installer_cases() -> frozenset[str]:
    return frozenset(
        case for case in collected_everything() if case.startswith(f"{INSTALLER_MODULE}::")
    )


def test_the_default_selection_leaves_out_only_cases_that_another_selection_collects() -> None:
    """Every case the default selection does not collect is one the installer, install or release
    selection collects: nothing else is lost, and no installer case stays in the default one.
    """
    everything = collected_everything()
    default = collected("default")
    left_out = everything - default
    assert not (default & _installer_cases()), "an installer case is in the default selection"
    assert left_out == (
        collected("installer") | collected("external") | collected("docs_release")
    ), f"cases left out of the default selection that no selection collects: {sorted(left_out)}"


def test_the_installer_marker_collects_every_case_of_the_installer_module_and_no_other() -> None:
    """``-m installer`` collects each installer case, once, and nothing from another module."""
    found = collected("installer")
    assert found == _installer_cases()
    assert found, "the installer module holds no case"


def test_the_checker_expects_exactly_the_installer_cases_the_marker_collects() -> None:
    """The registry names the installer cases the marker collects: none more and none fewer."""
    registry = repo_registry()
    named = {case for entry in registry.entries for case in entry.tests}
    named.update(case for guard in registry.guard_tests.values() for case in guard)
    expected = {case for case in named if registry.selection_of(case) == "installer"}
    assert collected_where_they_run(registry, "installer") == expected
