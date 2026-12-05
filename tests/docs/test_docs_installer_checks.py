"""The oracles of the installer layer, run on evidence that is good and on evidence that is not."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from tests.docs import installer_case, installer_run
from tests.docs.installer_checks import (
    check_relays,
    locked_wheel,
    manylinux_x86_64_platforms,
    missing_requirements,
    nvidia_distributions,
    target_tags,
)
from tests.docs.installer_index import LoggedRequest
from tests.docs.installer_run import remove_existing

BASE = "http://127.0.0.1:1/x2b/"
MANIFEST = ("engrava-mcp", "engrava")


def _record(
    project: str,
    *,
    status: int = 200,
    upstream: str = "200",
    complete: bool = True,
    method: str = "GET",
    sent: int = 10,
    path: str | None = None,
) -> LoggedRequest:
    return LoggedRequest(
        sequence="x2b",
        method=method,
        path=path or f"/x2b/{project}/",
        kind="page",
        conditional=False,
        status=status,
        sent=sent,
        time=1.0,
        project=project,
        upstream=upstream,
        complete=complete,
    )


def _log(*projects: str) -> str:
    return "\n".join(
        f"Getting page {BASE}{p}/\nFetched page {BASE}{p}/ as text/html" for p in projects
    )


GOOD_RECORDS = [_record("sentence-transformers"), _record("httpx"), _record("numpy")]
GOOD_LOG = _log("sentence-transformers", "httpx", "numpy")


def _check(records: list[LoggedRequest], log: str) -> None:
    check_relays(records, log, base_url=BASE, manifest=MANIFEST)


def test_a_step_that_read_every_relayed_page_in_full_passes() -> None:
    """The control: the good evidence is accepted, so the refusals below are about the change."""
    _check(GOOD_RECORDS, GOOD_LOG)


@pytest.mark.parametrize(
    ("extra_log", "message"),
    [
        (
            (
                f"Getting page {BASE}numpy/\nSkipping page {BASE}numpy/ because the GET request"
                " got Content-Type: text/plain"
            ),
            "could not read",
        ),
        (f"Getting page {BASE}torch/", "no result"),
        (f"Getting page {BASE}numpy/\nGetting page {BASE}numpy/", "no result"),
        (
            (
                f"Getting page {BASE}numpy/\nCould not fetch URL {BASE}numpy/: connection error: x"
                " - skipping"
            ),
            "could not read",
        ),
    ],
    ids=["skipped-content-type", "no-result-torch", "double-attempt", "failed-fetch"],
)
def test_a_pip_attempt_that_ends_in_a_skip_or_no_result_fails(extra_log: str, message: str) -> None:
    """A skipped page, a failed fetch and an attempt with no result are not a successful read."""
    with pytest.raises(AssertionError, match=message):
        _check(GOOD_RECORDS, f"{GOOD_LOG}\n{extra_log}")


def test_a_failed_attempt_is_not_undone_by_a_later_successful_one() -> None:
    """Each attempt counts: a skip followed by a good fetch of the same page still fails."""
    log = (
        f"Getting page {BASE}numpy/\nSkipping page {BASE}numpy/ because the GET request got"
        f" Content-Type: text/plain\n{GOOD_LOG}"
    )
    with pytest.raises(AssertionError, match="could not read"):
        _check(GOOD_RECORDS, log)


def test_a_404_that_pip_read_must_be_one_the_proxy_returned_from_upstream() -> None:
    """A 404 attempt passes only with a proxy record whose upstream answer was 404."""
    log = (
        f"{GOOD_LOG}\nGetting page {BASE}missing/\nCould not fetch URL {BASE}missing/: "
        f"404 Client Error: Not Found for url: {BASE}missing/ - skipping"
    )
    with pytest.raises(AssertionError, match="did not return"):
        _check(GOOD_RECORDS, log)
    _check([*GOOD_RECORDS, _record("missing", status=404, upstream="404")], log)


NOT_FOUND_LOG = (
    f"{GOOD_LOG}\nGetting page {BASE}missing/\nCould not fetch URL {BASE}missing/: "
    f"404 Client Error: Not Found for url: {BASE}missing/ - skipping"
)
GOOD_404 = _record("missing", status=404, upstream="404")


@pytest.mark.parametrize(
    "records",
    [
        [_record("missing", status=404, upstream="404", complete=False)],
        [_record("missing", status=404, upstream="404", method="HEAD", sent=0)],
        [_record("missing", status=404, upstream="404", path="/x2b/other/")],
        [_record("missing", status=200, upstream="200")],
        [_record("missing", status=404, upstream="200")],
        [
            _record("missing", status=404, upstream="404", complete=False),
            _record("missing", status=200, upstream="200"),
        ],
    ],
    ids=["cut", "head", "other-path", "proxy-200", "upstream-200", "cut-404-with-complete-200"],
)
def test_a_404_that_pip_read_needs_a_complete_get_relay_of_that_path_with_a_404(
    records: list[LoggedRequest],
) -> None:
    """A cut 404, a HEAD, another path, or a 200 beside a cut 404 does not corroborate the 404."""
    _check([*GOOD_RECORDS, GOOD_404], NOT_FOUND_LOG)
    with pytest.raises(AssertionError, match="did not return"):
        _check([*GOOD_RECORDS, *records], NOT_FOUND_LOG)


@pytest.mark.parametrize(
    "replacement",
    [
        [],
        [_record("numpy", method="HEAD", sent=0)],
        [_record("numpy", method="HEAD", sent=10)],
        [_record("numpy", sent=0)],
        [_record("numpy", path="/x2b/numpy")],
        [_record("numpy", path="/other/numpy/")],
        [_record("numpy", upstream="404", status=404)],
        [_record("numpy", status=304, sent=0)],
        [_record("numpy", complete=False)],
    ],
    ids=[
        "no-record",
        "head-no-bytes",
        "head",
        "no-bytes",
        "path-without-slash",
        "other-prefix",
        "a-404",
        "not-modified",
        "only-cut",
    ],
)
def test_a_page_pip_fetched_needs_a_complete_get_relay_of_its_exact_path(
    replacement: list[LoggedRequest],
) -> None:
    """The page was fetched, but the proxy's evidence is absent, a HEAD, empty or another path's."""
    without_numpy = [r for r in GOOD_RECORDS if r.project != "numpy"]
    _check([*without_numpy, _record("numpy")], GOOD_LOG)
    with pytest.raises(AssertionError, match=r"pip read .* no complete relay of it"):
        _check([*without_numpy, *replacement], GOOD_LOG)


def test_a_cut_and_a_complete_relay_of_a_page_pip_never_read_do_not_stand_for_a_read() -> None:
    """A cut record is excused only when pip's log shows the page read, not by the pair alone."""
    cut = _record("numpy", complete=False)
    without_numpy_log = _log("sentence-transformers", "httpx")
    without_numpy = [r for r in GOOD_RECORDS if r.project != "numpy"]
    _check([*without_numpy, _record("numpy")], without_numpy_log)
    with pytest.raises(AssertionError, match="no complete relay of the page that"):
        _check([*without_numpy, cut, _record("numpy")], without_numpy_log)
    _check([*without_numpy, cut, _record("numpy")], GOOD_LOG)


def test_a_cut_send_of_a_404_is_excused_only_by_a_complete_404_pip_read() -> None:
    """The 404 pip reported excuses a cut record of its path, and nothing else does."""
    cut = _record("missing", status=404, upstream="404", complete=False)
    _check([*GOOD_RECORDS, cut, GOOD_404], NOT_FOUND_LOG)
    with pytest.raises(AssertionError, match="no complete relay of the page that"):
        _check([*GOOD_RECORDS, cut, GOOD_404], GOOD_LOG)


def test_a_502_fails_even_when_a_good_answer_for_the_same_page_follows_it() -> None:
    """Every proxy record is checked, not the last of each project: a 502 is never undone."""
    first = _record("httpx", status=502, upstream="HTTP 503")
    with pytest.raises(AssertionError, match="failed"):
        _check([first, *GOOD_RECORDS], GOOD_LOG)


def test_an_incomplete_send_is_excused_only_by_a_complete_relay_of_the_same_page() -> None:
    """A client that gave up and asked again leaves a cut record; the page was still read."""
    cut = _record("httpx", complete=False)
    _check([cut, *GOOD_RECORDS], GOOD_LOG)
    _check([*GOOD_RECORDS, cut], GOOD_LOG)
    alone = [r for r in GOOD_RECORDS if r.project != "httpx"]
    with pytest.raises(AssertionError, match="no complete relay"):
        _check([cut, *alone], GOOD_LOG)
    other = _record("numpy", complete=False)
    without_numpy = [r for r in GOOD_RECORDS if r.project != "numpy"]
    with pytest.raises(AssertionError, match="no complete relay"):
        _check([other, *without_numpy], GOOD_LOG)


def test_a_page_pip_read_needs_a_complete_200_relay_not_only_a_cut_one() -> None:
    """Pip's log says the page was fetched, but only a cut relay is on record: not enough."""
    only_cut = [r for r in GOOD_RECORDS if r.project != "httpx"] + [
        _record("httpx", complete=False)
    ]
    with pytest.raises(AssertionError, match="no complete relay"):
        _check(only_cut, GOOD_LOG)


def test_the_pages_that_prove_the_step_reached_pypi_are_required() -> None:
    """Without a relayed httpx page, or a torch relay not from an upstream 200, it fails."""
    with pytest.raises(AssertionError, match="never asked for httpx"):
        _check([r for r in GOOD_RECORDS if r.project != "httpx"], GOOD_LOG)
    torch = replace(_record("torch"), upstream="404", status=404)
    with pytest.raises(AssertionError, match="no complete relay"):
        _check([*GOOD_RECORDS, torch], f"{GOOD_LOG}\n{_log('torch')}")
    _check([*GOOD_RECORDS, _record("torch")], f"{GOOD_LOG}\n{_log('torch')}")


INSTALLER_MODULE = Path(__file__).with_name("test_docs_installer.py")


def _provenance_calls(function: str) -> list[set[str]]:
    """The distributions each ``provenance`` call of a function of the installer module names."""
    tree = ast.parse(INSTALLER_MODULE.read_text(encoding="utf-8"))
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function]
    found = []
    for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "provenance"):
            continue
        names: set[str] = set()
        for argument in call.args[1:]:
            for key in argument.keys if isinstance(argument, ast.Dict) else []:
                names.add(key.value if isinstance(key, ast.Constant) else getattr(key, "id", ""))
        found.append(names)
    return found


X2B = "test_x2b_the_cpu_route_ends_with_a_cpu_torch_against_pypis_real_candidates"


def test_the_x2b_sequence_checks_and_reports_one_snapshot_taken_after_its_requests_settled() -> (
    None
):
    """The relay check reads the list the wait for in-flight requests returned, not the raw log."""
    tree = ast.parse(INSTALLER_MODULE.read_text(encoding="utf-8"))
    (node,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == X2B]
    calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
    attributes = [c.func.attr for c in calls if isinstance(c.func, ast.Attribute)]
    assert "requests" not in attributes, "the sequence reads the log without waiting for handlers"
    taken = [
        n.targets[0].id
        for n in ast.walk(node)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "settled"
    ]
    assert len(taken) == 1, f"the sequence takes {len(taken)} settled snapshots, not one"
    (check,) = [c for c in calls if isinstance(c.func, ast.Name) and c.func.id == "check_relays"]
    assert isinstance(check.args[0], ast.Name)
    assert check.args[0].id == taken[0], "the check is not over the settled snapshot"


@pytest.mark.parametrize(
    ("function", "distribution", "calls"),
    [
        ("make_pip_venv", "pip", 1),
        ("pip_start", "httpx", 1),
        ("test_p1_a_plain_upgrade_of_the_server_keeps_the_engrava_that_still_fits", "httpx", 1),
        (
            "test_p2_the_eager_strategy_upgrades_engrava_and_the_other_dependencies_in_their_ranges",
            "httpx",
            1,
        ),
        (
            "test_m1_pip_warns_that_the_removed_extra_is_unknown_and_installs_bare_engrava",
            "LIBRARY",
            2,
        ),
    ],
    ids=["pip-bootstrap", "pip-start-httpx", "p1-httpx", "p2-httpx", "m1-control-and-test"],
)
def test_every_staged_build_a_sequence_installs_gets_the_provenance_check(
    function: str, distribution: str, calls: int
) -> None:
    """The staged pip, both httpx builds and the old engrava of both M1 venvs are checked."""
    found = [names for names in _provenance_calls(function) if distribution in names]
    assert len(found) >= calls, f"{function} checks the provenance of {distribution} {len(found)}x"


@pytest.mark.parametrize(
    ("output", "names"),
    [
        ("ERROR: No matching distribution found for torch", {"torch"}),
        (
            (
                "ERROR: Could not find a version that satisfies the requirement torch>=1.11.0 "
                "(from sentence-transformers) (from versions: none)\n"
                "ERROR: No matching distribution found for torch>=1.11.0"
            ),
            {"torch"},
        ),
        ("ERROR: No matching distribution found for Torch[extra]>=2", {"torch"}),
        ("ERROR: No matching distribution found for torchvision", {"torchvision"}),
        (
            (
                "ERROR: Could not find a version that satisfies the requirement torch>=2.0.0; "
                'python_version >= "3" (from sentence-transformers) (from versions: none)'
            ),
            {"torch"},
        ),
        (
            (
                "ERROR: Could not find a version that satisfies the requirement torch_x\n"
                "ERROR: No matching distribution found for torch_x"
            ),
            {"torch-x"},
        ),
        ("Successfully installed torch-2.0", set()),
    ],
    ids=[
        "plain",
        "specifier",
        "extra-and-case",
        "torchvision",
        "marker",
        "underscore-name",
        "none",
    ],
)
def test_the_missing_requirement_is_read_as_a_name_and_compared_exactly(
    output: str, names: set[str]
) -> None:
    """Only a requirement that is ``torch`` after canonicalisation is ``torch``; others differ."""
    assert missing_requirements(output) == names


def test_an_nvidia_distribution_is_found_under_either_spelling_of_its_name() -> None:
    """The prefix is tested on the canonical name, so an underscore spelling is caught."""
    names = ["torch", "nvidia_cublas_cu12", "NVIDIA-nccl-cu12", "numpy", "invidia"]
    assert nvidia_distributions(names) == ["NVIDIA-nccl-cu12", "nvidia_cublas_cu12"]
    assert nvidia_distributions(["torch", "numpy"]) == []


def _package(*filenames: str) -> dict[str, object]:
    return {
        "name": "demo",
        "wheels": [{"url": f"https://files.example/demo/{name}", "size": 1} for name in filenames],
    }


def _chosen(*filenames: str) -> str:
    return str(locked_wheel(_package(*filenames), target_tags())["url"]).rsplit("/", 1)[-1]


def test_the_platform_list_puts_each_legacy_name_beside_its_glibc_version() -> None:
    """``manylinux2014`` is glibc 2.17 and ``manylinux2010`` is 2.12, so 2014 comes first."""
    platforms = manylinux_x86_64_platforms()
    assert platforms.index("manylinux_2_28_x86_64") == 0
    assert platforms.index("manylinux_2_17_x86_64") + 1 == platforms.index("manylinux2014_x86_64")
    assert platforms.index("manylinux2014_x86_64") < platforms.index("manylinux_2_12_x86_64")
    assert platforms.index("manylinux_2_12_x86_64") + 1 == platforms.index("manylinux2010_x86_64")
    assert platforms[-1] == "linux_x86_64"


def test_the_locked_wheel_is_the_best_by_the_targets_own_tag_order() -> None:
    """A newer glibc beats an older, 2014 beats 2_12, a CPython wheel beats an any-wheel."""
    cp = "cp312-cp312"
    assert (
        _chosen(f"demo-1-{cp}-manylinux_2_12_x86_64.whl", f"demo-1-{cp}-manylinux2014_x86_64.whl")
        == f"demo-1-{cp}-manylinux2014_x86_64.whl"
    )
    assert (
        _chosen(f"demo-1-{cp}-manylinux2014_x86_64.whl", f"demo-1-{cp}-manylinux_2_28_x86_64.whl")
        == f"demo-1-{cp}-manylinux_2_28_x86_64.whl"
    )
    assert (
        _chosen("demo-1-py3-none-any.whl", f"demo-1-{cp}-manylinux_2_17_x86_64.whl")
        == f"demo-1-{cp}-manylinux_2_17_x86_64.whl"
    )


def test_a_higher_build_tag_wins_between_wheels_of_one_rank_and_a_foreign_wheel_never_does() -> (
    None
):
    """The build tag breaks a tie; a wheel for another Python or platform is not a candidate."""
    tag = "cp312-cp312-manylinux_2_28_x86_64"
    assert (
        _chosen(f"demo-1-1-{tag}.whl", f"demo-1-3-{tag}.whl", f"demo-1-{tag}.whl")
        == f"demo-1-3-{tag}.whl"
    )
    assert (
        _chosen("demo-1-cp311-cp311-manylinux_2_28_x86_64.whl", f"demo-1-{tag}.whl")
        == f"demo-1-{tag}.whl"
    )
    with pytest.raises(AssertionError, match="demo has no wheel for the target"):
        _chosen("demo-1-cp311-cp311-manylinux_2_28_x86_64.whl", "demo-1-cp312-cp312-win_amd64.whl")


@pytest.mark.parametrize("module", ["installer_wheels.py", "installer_case.py", "installer_run.py"])
def test_no_removal_of_an_existing_tree_in_the_installer_modules_ignores_its_errors(
    module: str,
) -> None:
    """A removal that fails must fail the run: no ``rmtree`` of these modules ignores errors."""
    tree = ast.parse(Path(__file__).with_name(module).read_text(encoding="utf-8"))
    ignoring = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword)
        and node.arg == "ignore_errors"
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
    ]
    assert not ignoring, f"{module} ignores removal errors at lines {ignoring}"


def test_a_checked_removal_raises_when_the_tree_stays_and_skips_one_that_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent tree is nothing to remove; a present one that cannot be removed is an error."""
    remove_existing(tmp_path / "absent")
    tree = tmp_path / "tree"
    (tree / "inner").mkdir(parents=True)
    remove_existing(tree)
    assert not tree.exists()
    stubborn = tmp_path / "stubborn"
    stubborn.mkdir()

    def refuse(path: object, *args: object, **kwargs: object) -> None:
        message = "busy"
        raise OSError(message)

    monkeypatch.setattr("shutil.rmtree", refuse)
    with pytest.raises(OSError, match="busy"):
        remove_existing(stubborn)


def test_the_teardown_reports_every_failure_together_and_does_not_stop_at_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing server close and a failing root removal both reach the error that is raised."""

    class BrokenIndex:
        def close(self) -> None:
            message = "the index would not close"
            raise RuntimeError(message)

    def refuse(path: object) -> None:
        message = "the root would not go"
        raise OSError(message)

    monkeypatch.setattr(installer_run, "remove_tree", refuse)
    with pytest.raises(ExceptionGroup) as caught:
        installer_case.teardown_run(BrokenIndex(), tmp_path)  # type: ignore[arg-type]
    assert sorted(type(error).__name__ for error in caught.value.exceptions) == [
        "OSError",
        "RuntimeError",
    ]
    monkeypatch.undo()
    installer_case.teardown_run(None, tmp_path / "gone")


def _wheelhouse() -> installer_case.Wheelhouse:
    names = Path("/staged")
    return installer_case.Wheelhouse(
        staged=names,
        mirror=Path("/mirror"),
        version="0.8.0",
        mcp={
            "V": names / "engrava_mcp-0.8.0-py3-none-any.whl",
            "V.post1": names / "engrava_mcp-0.8.0.post1-py3-none-any.whl",
        },
        engrava={
            v: names / f"engrava-{v}-py3-none-any.whl" for v in ("0.8.0", "0.8.1", "0.8.2", "0.9.0")
        },
        httpx={
            "old": names / "httpx-0.27.2-py3-none-any.whl",
            "new": names / "httpx-0.28.1-py3-none-any.whl",
        },
        engrava_old=names / "engrava-0.5.0-py3-none-any.whl",
        torch_fixture=names / "torch-99.0-py3-none-any.whl",
        pip_newest=names / "pip-26.2.1-py3-none-any.whl",
        local_closure=False,
    )


def test_every_sequence_but_the_proxy_one_keeps_all_four_manifest_projects() -> None:
    """X1 and X4 name the four projects too: their empty listings are 404s the step check reads."""
    definitions = installer_case.sequence_defs(_wheelhouse())
    four = {"engrava-mcp", "engrava", "httpx", "torch"}
    for name, definition in definitions.items():
        expected = {"engrava-mcp", "engrava"} if name == "x2b" else four
        assert set(definition.manifest_projects) == expected, name
    for name in ("x1", "x4"):
        step = definitions[name].steps["initial"]
        assert step["httpx"] == () == step["torch"], name
        assert step["engrava"] != () != step["engrava-mcp"], name
        assert not definitions[name].mirror


def test_u1_offers_the_out_of_range_engrava_in_its_page_and_asserts_no_impossible_inequality() -> (
    None
):
    """The index check shows ``0.9.0`` is listed, so U1 needs no assertion that it was not taken.

    The case asserts the version field equals ``0.8.2``; a further ``!= "0.9.0"`` on that same
    field could never fail where it stands.
    """
    newer = installer_case.sequence_defs(_wheelhouse())["u1"].steps["newer"]["engrava"]
    assert "engrava-0.9.0-py3-none-any.whl" in newer
    tree = ast.parse(INSTALLER_MODULE.read_text(encoding="utf-8"))
    (node,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_u1_")
    ]
    inequalities = [
        comparison
        for comparison in (n for n in ast.walk(node) if isinstance(n, ast.Compare))
        if any(isinstance(op, ast.NotEq) for op in comparison.ops)
    ]
    assert not inequalities, "U1 asserts an inequality that its equality assertion implies"
