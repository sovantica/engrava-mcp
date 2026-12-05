"""The installer layer: what the documents say uv and pip do, run for real on a PyPI-like index.

The README gives, for each route, a command and a few statements about what it does with a newer
dependency, an unknown extra or a PyTorch download. Each sequence below runs the documented
commands, unchanged and read from the document by key, against a local index whose pages it
changes between steps, and asserts the outcome the statement relies on, in the environment that
really answered. The index, the staged builds and the identification of the answering process are
in :mod:`tests.docs.installer_index`, :mod:`tests.docs.installer_wheels` and
:mod:`tests.docs.installer_run`.

The layer is Linux only (it reads ``/proc``), runs in the ``installer`` selection and needs the
provisioned uv binaries and the paired engrava; a missing one fails the case, it never skips it.
The X sequences leave the machine and download PyTorch.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tomllib
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urljoin
from urllib.request import Request, urlopen

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

from tests.docs.install_support import UV_VERSIONS, assert_in_environment
from tests.docs.installer_case import (
    LIBRARY,
    PACKAGE,
    Case,
    Prefix,
    Run,
    started_run,
)
from tests.docs.installer_checks import (
    check_relays,
    locked_wheel,
    missing_requirements,
    nvidia_distributions,
    target_tags,
)
from tests.docs.installer_run import EnvReport, run_code, run_command
from tests.docs.installer_wheels import (
    CPU_INDEX,
    LOCAL_EXTRA,
    PYPI_INDEX,
    active_requirements,
    unmet_requirements,
    wheel_version,
)
from tests.docs.registry import example
from tests.docs.support import console_script

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

pytestmark = [pytest.mark.installer, pytest.mark.slow]

#: How long the X sequences may take: they download PyTorch.
HEAVY_TIMEOUT_SECONDS = 7200.0

#: The paired engrava the sequences list first.
PAIRED = "0.8.0"

#: Harness argv that the README does not contain (the module lists them explicitly).
LOCK_COMPILE = [
    "uv",
    "pip",
    "compile",
    "-",
    "--only-binary",
    ":all:",
    "--python-platform",
    "x86_64-manylinux_2_28",
    "--python-version",
    "3.12",
    "--format",
    "pylock.toml",
]
PIP_OLD_ENGRAVA = ["pip", "install", "engrava==0.5.0"]
UV_HELP = (["uv", "help", "tool", "install"], ["uv", "help", "tool", "run"])


# ----- fixtures ------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def run(request: pytest.FixtureRequest) -> Iterator[Run]:
    """The wheelhouse, the index and the manifest check, built once before any case.

    The distributions of ``engrava[embeddings-local]`` are mirrored only when a selected case needs
    them (it asks for ``torch_closure``), so a selection without the PyTorch sequences does not
    download PyTorch to learn what its dependencies are.
    """
    needs_closure = any("torch_closure" in item.fixturenames for item in request.session.items)
    with started_run(local_closure=needs_closure) as running:
        yield running


@pytest.fixture
def record(request: pytest.FixtureRequest) -> Callable[[str, object], None]:
    """Add a named value (a version, a size) to the case's entry in the JUnit report."""

    def add(name: str, value: object) -> None:
        request.node.user_properties.append((name, value))

    return add


@pytest.fixture
def torch_closure() -> None:
    """Marks a case that needs the mirror to hold the dependencies of the local extra."""


def _case(
    run_: Run, case_tree: Path, label: str, uv_label: str, timeout: float | None = None
) -> Iterator[Case]:
    case = Case(
        run_,
        case_tree,
        label=label,
        uv_label=uv_label,
        **({"launch_timeout": timeout, "command_timeout": timeout} if timeout else {}),
    )
    try:
        yield case
    finally:
        for sequence in case.sequences:
            sequence.stop()


@pytest.fixture(params=list(UV_VERSIONS))
def uv_case(request: pytest.FixtureRequest, run: Run, case_tree: Path) -> Iterator[Case]:
    """A case that runs once per uv version: the documented floor and the pinned newest."""
    yield from _case(run, case_tree, str(request.param), str(request.param))


@pytest.fixture(params=["pip-bundled", "pip-newest"])
def pip_case(request: pytest.FixtureRequest, run: Run, case_tree: Path) -> Iterator[Case]:
    """A case that runs once per pip: the venv's own, and the newest."""
    yield from _case(run, case_tree, str(request.param), "uv-newest")


@pytest.fixture(params=["uv-newest"])
def newest_uv_case(request: pytest.FixtureRequest, run: Run, case_tree: Path) -> Iterator[Case]:
    """A case that runs with the pinned newest uv only, with the PyTorch download allowed."""
    yield from _case(run, case_tree, str(request.param), "uv-newest", HEAVY_TIMEOUT_SECONDS)


@pytest.fixture(params=["pip-newest"])
def newest_pip_case(request: pytest.FixtureRequest, run: Run, case_tree: Path) -> Iterator[Case]:
    """A case that runs with the newest pip only, with the PyTorch download allowed."""
    yield from _case(run, case_tree, str(request.param), "uv-newest", HEAVY_TIMEOUT_SECONDS)


@pytest.fixture(params=["pip-newest"])
def staged_torch_case(
    request: pytest.FixtureRequest, run: Run, case_tree: Path, torch_closure: None
) -> Iterator[Case]:
    """The newest pip, with the mirror holding the dependencies of the local extra."""
    del torch_closure
    yield from _case(run, case_tree, str(request.param), "uv-newest", HEAVY_TIMEOUT_SECONDS)


@pytest.fixture(params=list(UV_VERSIONS))
def heavy_uv_case(
    request: pytest.FixtureRequest, run: Run, case_tree: Path, torch_closure: None
) -> Iterator[Case]:
    """A case that runs once per uv version, with the mirror holding the local extra's packages."""
    del torch_closure
    yield from _case(run, case_tree, str(request.param), str(request.param), HEAVY_TIMEOUT_SECONDS)


# ----- reading the documents -----------------------------------------------------------------


def approved_text(ref: str) -> str:
    """Read a prose block or a fence by key, and require its text to equal the approved text.

    Any change to the block fails here, whether or not its registry digest was refreshed: a prefix
    such as "The following is false:" included.
    """
    found = example(ref)
    assert found.entry.approved is not None, f"{ref}: the registry approves no text"
    assert found.text == found.entry.approved, (
        f"{ref}: the documented text {found.text!r} differs from the approved "
        f"{found.entry.approved!r}"
    )
    return found.text


# ----- what an environment holds -------------------------------------------------------------


def wanted_engrava(case: Case, version: str) -> dict[str, str]:
    """The server at ``V`` and engrava at a version: what a sequence expects in an environment."""
    return {PACKAGE: case.run.wheelhouse.version, LIBRARY: version}


def tool_python(case: Case, tools: Path | None = None) -> Path:
    """The absolute path of the installed tool environment's interpreter."""
    return (tools or case.tools) / PACKAGE / "bin" / "python"


def inspect_environment(case: Case, python: Path, env: Mapping[str, str]) -> EnvReport:
    """Ask an environment, by the path of its interpreter, what it holds; require it be its own."""
    report = case.report(python, env)
    assert_in_environment(report, python, (PACKAGE, LIBRARY))  # type: ignore[arg-type]
    return report


def make_pip_venv(
    case: Case,
    sequence: Prefix,
    record: Callable[[str, object], None],
    directory: Path | None = None,
) -> tuple[Path, dict[str, str]]:
    """Create the case venv with the pip the case names and return its ``bin`` and environment.

    ``pip-bundled`` is the pip ``python -m venv`` creates. For ``pip-newest`` the venv first runs
    ``pip install --no-index <the staged pip wheel's path>``, which consults no index. The pip that
    ran is read back from the venv and recorded.
    """
    target = directory or case.venv
    run_command([sys.executable, "-m", "venv", target], case.env(sequence), case.root)
    bin_dir = target / "bin"
    env = case.env(sequence, leading=[bin_dir])
    if case.label == "pip-newest":
        bootstrap = ["pip", "install", "--no-index", str(case.run.wheelhouse.pip_newest)]
        run_command(
            [case.resolve(bootstrap[0], env, bin_dir), *bootstrap[1:]],
            env,
            case.root / "work",
            timeout=case.command_timeout,
        )
    report = case.report(bin_dir / "python", env)
    if case.label == "pip-newest":
        case.provenance(report, {"pip": wheel_version(case.run.wheelhouse.pip_newest)})
    record("pip_version", report.versions["pip"])
    return bin_dir, env


def httpx_version(case: Case, role: str) -> str:
    """The version of the staged ``httpx`` build of a role (``old`` or ``new``)."""
    return wheel_version(case.run.wheelhouse.httpx[role])


def record_versions(record: Callable[[str, object], None], case: Case) -> None:
    """Record the uv and Python versions a case ran with."""
    record("uv_version", UV_VERSIONS[case.uv_label])
    record("python_version", sys.version.split()[0])


def pip_start(
    case: Case, sequence: Prefix, record: Callable[[str, object], None]
) -> tuple[Path, dict[str, str]]:
    """The start of P1 to P3: a fresh venv and ``pip install engrava-mcp`` against the default step.

    Before any publication the venv, probed at its absolute path, has the server, engrava ``0.8.0``
    and the older ``httpx``.
    """
    sequence.publish("initial")
    bin_dir, env = make_pip_venv(case, sequence, record)
    case.installer(sequence, example("I2").argv, env, bin_dir)
    report = inspect_environment(case, bin_dir / "python", env)
    case.provenance(report, {**wanted_engrava(case, PAIRED), "httpx": httpx_version(case, "old")})
    return bin_dir, env


# ----- H1 ------------------------------------------------------------------------------------


def option_entry(help_text: str, option: str) -> str:
    """The text of one option's entry in a long help, whitespace collapsed.

    An entry starts at the line that names the option and runs while the lines that follow are
    blank or indented deeper than it.
    """
    lines = help_text.splitlines()
    start = next(
        (i for i, line in enumerate(lines) if re.match(rf"\s*{re.escape(option)}(\s|=|,|$)", line)),
        None,
    )
    assert start is not None, f"the help has no entry for {option}"
    indent = len(lines[start]) - len(lines[start].lstrip())
    entry = [lines[start]]
    for line in lines[start + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        entry.append(line)
    return " ".join(" ".join(entry).split())


def test_h1_uv_marks_the_torch_backend_option_as_a_preview(
    uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """Both uv versions say, for ``uv tool install`` and ``uv tool run``, it is a preview."""
    case = uv_case
    record_versions(record, case)
    prose = approved_text("R8.preview")
    named = re.search(r"`(--[a-z-]+)`", prose)
    assert named is not None, f"{prose!r} names no option"
    sentence = "This option is in preview and may change in any future release."
    env = case.env(None)
    for argv in UV_HELP:
        shown = run_command(
            [case.resolve(argv[0], env, case.uv.parent), *argv[1:]], env, case.root / "work"
        )
        assert sentence in option_entry(shown.stdout, named[1]), (
            f"{' '.join(argv)}: the {named[1]} entry does not say {sentence!r}"
        )


# ----- U1 ------------------------------------------------------------------------------------


def test_u1_a_refreshed_uvx_run_takes_the_newer_engrava_and_so_does_a_fresh_cache(
    uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """``uvx --refresh`` takes the newer in-range engrava; a plain run in a fresh cache does too."""
    case = uv_case
    record_versions(record, case)
    approved_text("I5.intro")
    plain = example("I1").argv
    refresh = example("I5.uvx").argv
    sequence = case.sequence("u1")
    sequence.publish("initial")
    env = case.env(sequence)
    uv_bin = case.uv.parent

    cold = case.serve(sequence, plain, env, uv_bin, expected_root=case.cache, label="cold")
    case.provenance(cold.report, wanted_engrava(case, PAIRED))

    sequence.publish("newer")
    mark = sequence.mark()
    refreshed = case.serve(
        sequence, refresh, env, uv_bin, expected_root=case.cache, label="refresh"
    )
    asked = [r for r in sequence.requests(mark) if r.kind == "page" and r.project == LIBRARY]
    assert asked, "the refreshed run never asked the index for the engrava page"
    case.provenance(refreshed.report, wanted_engrava(case, "0.8.2"))

    second_cache = case.root / "uv-cache-second"
    control = case.serve(
        sequence,
        plain,
        case.env(sequence, cache=second_cache),
        uv_bin,
        expected_root=second_cache,
        label="control",
    )
    case.provenance(control.report, wanted_engrava(case, "0.8.2"))


# ----- T2 ---------------------------------------------------------------------------------


def test_t2_uv_tool_upgrade_takes_the_newer_engrava_while_the_cached_page_is_fresh(
    uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """The upgrade command asks the index again and the tool environment gets the newer engrava."""
    case = uv_case
    record_versions(record, case)
    approved_text("I5.intro")
    install = example("R1.c1").argv
    launch = example("R1.c2").argv
    upgrade = example("I5.tool").argv
    sequence = case.sequence("t2")
    sequence.publish("initial")
    env = case.env(sequence, leading=[case.tool_bin])
    uv_bin = case.uv.parent

    first = sequence.mark()
    case.installer(sequence, install, env, uv_bin)
    python = tool_python(case)
    case.provenance(inspect_environment(case, python, env), wanted_engrava(case, PAIRED))
    installed_pages = [
        r
        for r in sequence.requests(first)
        if r.kind == "page" and r.project == LIBRARY and r.status == 200
    ]
    assert installed_pages, "the install never read the engrava page"

    sequence.publish("newer")
    mark = sequence.mark()
    case.installer(sequence, upgrade, env, uv_bin)
    asked = [r for r in sequence.requests(mark) if r.kind == "page" and r.project == LIBRARY]
    assert asked, "the upgrade never asked the index for the engrava page"
    freshness = sequence.definition.max_age
    assert asked[0].time - installed_pages[-1].time < freshness, (
        "the old page had expired, so the upgrade did not prove the page was still fresh"
    )

    case.provenance(inspect_environment(case, python, env), wanted_engrava(case, "0.8.2"))
    own = case.serve(
        sequence, launch, env, case.tool_bin, expected_root=case.tools / PACKAGE, label="own"
    )
    case.provenance(own.report, wanted_engrava(case, "0.8.2"))


# ----- P1 to P3 and M1 -----------------------------------------------------------------------


def test_p1_a_plain_upgrade_of_the_server_keeps_the_engrava_that_still_fits(
    pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """``pip install -U engrava-mcp`` takes the new server build and keeps the old engrava."""
    case = pip_case
    record_versions(record, case)
    approved_text("I6.prose")
    upgrade = example("I6.upg").argv
    sequence = case.sequence("p1")
    bin_dir, env = pip_start(case, sequence, record)

    sequence.publish("step1")
    case.installer(sequence, upgrade, env, bin_dir)
    report = inspect_environment(case, bin_dir / "python", env)
    post = f"{case.run.wheelhouse.version}.post1"
    case.provenance(report, {PACKAGE: post, LIBRARY: PAIRED, "httpx": httpx_version(case, "old")})


def test_p2_the_eager_strategy_upgrades_engrava_and_the_other_dependencies_in_their_ranges(
    pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """With ``--upgrade-strategy eager`` a library-only upgrade takes engrava and ``httpx``."""
    case = pip_case
    record_versions(record, case)
    approved_text("I5.intro")
    approved_text("I6.prose")
    upgrade = example("I5.pip").argv
    sequence = case.sequence("p2")
    bin_dir, env = pip_start(case, sequence, record)

    sequence.publish("step1")
    case.installer(sequence, upgrade, env, bin_dir)
    report = inspect_environment(case, bin_dir / "python", env)
    case.provenance(report, {**wanted_engrava(case, "0.8.2"), "httpx": httpx_version(case, "new")})
    served = case.serve(
        sequence, [console_script()], env, bin_dir, expected_root=case.venv, label="console-script"
    )
    assert served.report.prefix == report.prefix


CHECK_LINE = re.compile(
    r"^(?P<owner>\S+) (?P<owner_version>\S+) has requirement (?P<need>.+), "
    r"but you have (?P<found>\S+) (?P<found_version>\S+)\.$"
)


def test_p3_upgrading_engrava_alone_leaves_the_range_and_pip_check_reports_it(
    pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """``pip install -U engrava`` can take a version outside the range, and ``pip check`` fails."""
    case = pip_case
    record_versions(record, case)
    approved_text("I6.prose")
    counter = example("I6.counter").argv
    check = example("I6.check").argv
    sequence = case.sequence("p3")
    bin_dir, env = pip_start(case, sequence, record)

    sequence.publish("step1")
    case.installer(sequence, counter, env, bin_dir)
    report = inspect_environment(case, bin_dir / "python", env)
    case.provenance(report, {LIBRARY: "0.9.0"})
    checked = case.installer(sequence, check, env, bin_dir, check=False)
    assert checked.returncode == 1, f"pip check exited {checked.returncode}:\n{checked.output}"
    conflicts = [
        found
        for line in checked.stdout.splitlines()
        if (found := CHECK_LINE.match(line.strip())) and found["owner"] == PACKAGE
    ]
    assert conflicts, f"pip check does not name {PACKAGE}:\n{checked.output}"
    requirement = Requirement(conflicts[0]["need"])
    assert canonicalize_name(requirement.name) == LIBRARY
    assert requirement.specifier == SpecifierSet(">=0.8,<0.9"), requirement
    assert (conflicts[0]["found"], conflicts[0]["found_version"]) == (LIBRARY, "0.9.0")


def test_m1_pip_warns_that_the_removed_extra_is_unknown_and_installs_bare_engrava(
    pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """Against engrava 0.5, the command installs exactly what the plain install of engrava does."""
    case = pip_case
    record_versions(record, case)
    approved_text("I12.prose")
    command = example("I12").argv
    sequence = case.sequence("m1")
    sequence.publish("initial")
    old = case.run.wheelhouse.engrava_old
    with zipfile.ZipFile(old) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        assert "Provides-Extra: mcp" not in archive.read(name).decode("utf-8")

    control_bin, control_env = make_pip_venv(case, sequence, record, case.root / "control")
    test_bin, test_env = make_pip_venv(case, sequence, record, case.venv)
    baselines = {
        "control": case.report(control_bin / "python", control_env).pairs(),
        "test": case.report(test_bin / "python", test_env).pairs(),
    }
    case.installer(sequence, PIP_OLD_ENGRAVA, control_env, control_bin)
    control_report = case.report(control_bin / "python", control_env)
    case.provenance(control_report, {LIBRARY: "0.5.0"})
    added_control = control_report.pairs() - baselines["control"]
    installed = case.installer(sequence, command, test_env, test_bin)
    warning = re.search(r"engrava 0\.5\.0 does not provide the extra 'mcp'", installed.output)
    assert warning is not None, f"pip did not warn that the extra is unknown:\n{installed.output}"
    after = case.report(test_bin / "python", test_env)
    added_test = after.pairs() - baselines["test"]
    assert (LIBRARY, "0.5.0") in added_control
    assert (LIBRARY, "0.5.0") in added_test
    assert added_test == added_control
    case.provenance(after, {LIBRARY: "0.5.0"})
    assert after.versions[PACKAGE] is None, "the server was installed"
    assert not (test_bin / PACKAGE).exists(), "an engrava-mcp command exists in the venv"


# ----- X1 to X4 ------------------------------------------------------------------------------


def torch_state(case: Case, python: Path, env: Mapping[str, str]) -> dict[str, Any]:
    """Import ``torch`` with an environment's interpreter, in a new process, and describe it."""
    code = (
        "import importlib.metadata as m, json, sys, torch\n"
        "print(json.dumps({'version': torch.__version__, 'cuda': torch.version.cuda,"
        " 'file': torch.__file__, 'distribution': m.version('torch'), 'prefix': sys.prefix}))\n"
    )
    result = run_code(python, code, env, case.root / "probe")
    state = json.loads(result.stdout.strip().splitlines()[-1])
    assert isinstance(state, dict)
    return state


def check_cpu_environment(case: Case, python: Path, env: Mapping[str, str]) -> EnvReport:
    """The CPU-only routes end with a ``+cpu`` torch without CUDA and the extra's packages."""
    report = inspect_environment(case, python, env)
    state = torch_state(case, python, env)
    assert str(state["version"]).endswith("+cpu"), f"torch is {state['version']}"
    assert state["cuda"] is None, f"torch.version.cuda is {state['cuda']}"
    nvidia = nvidia_distributions(report.distributions)
    assert not nvidia, f"NVIDIA distributions are installed: {nvidia}"
    expect_local_extra(case, report)
    case.provenance(report, wanted_engrava(case, PAIRED))
    return report


def expect_local_extra(case: Case, report: EnvReport) -> None:
    """Require every distribution ``engrava[embeddings-local]`` needs, at a satisfying version."""
    required = active_requirements(case.run.wheelhouse.paired_engrava, LOCAL_EXTRA)
    assert required, "the engrava extra requires nothing for this interpreter"
    assert "sentence-transformers" in {canonicalize_name(r.name) for r in required}
    problems = unmet_requirements(report, required)
    assert not problems, f"the local extra's requirements are not met: {problems}"


def has_pytorch(case: Case, python: Path, env: Mapping[str, str]) -> EnvReport:
    """What "has PyTorch" means for the default ``[local]`` install, in one environment.

    ``import torch`` succeeds and its file is inside the environment; the distribution's version
    has no local segment (``torch.__version__`` can carry one such as ``+cu130`` and is not used);
    every requirement of the extra is met; and the server and engrava are the staged builds.
    """
    report = inspect_environment(case, python, env)
    state = torch_state(case, python, env)
    assert Path(state["file"]).is_relative_to(Path(report.prefix)), (
        f"torch is imported from {state['file']}, outside {report.prefix}"
    )
    assert "+" not in str(state["distribution"]), (
        f"the torch distribution is {state['distribution']}"
    )
    expect_local_extra(case, report)
    case.provenance(report, wanted_engrava(case, PAIRED))
    return report


PYPI_ARRANGEMENT = {"UV_DEFAULT_INDEX": PYPI_INDEX}


def pypi_arrangement(sequence: Prefix) -> dict[str, str]:
    """X1 and X4: the fixture prefix is an extra index and PyPI is the default one."""
    return {"UV_INDEX": sequence.url, **PYPI_ARRANGEMENT}


def test_x1_the_complete_local_extra_download_exceeds_two_gigabytes(
    newest_uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """Resolving ``engrava-mcp[local]`` for Linux x86-64 selects over 2 GB of wheels."""
    case = newest_uv_case
    record_versions(record, case)
    approved_text("I21.prose")
    sequence = case.sequence("x1")
    sequence.publish("initial")
    wheelhouse = case.run.wheelhouse
    env = case.env(sequence, extra=pypi_arrangement(sequence))
    resolved = case.installer(
        sequence,
        LOCK_COMPILE,
        env,
        case.uv.parent,
        stdin_text=f"{PACKAGE}[local]\n",
    )
    lock = tomllib.loads(resolved.stdout)
    tags = target_tags()
    staged = {
        PACKAGE: wheelhouse.mcp["V"],
        LIBRARY: wheelhouse.paired_engrava,
    }
    total = 0
    names = set()
    for package in lock["packages"]:
        name = str(canonicalize_name(package["name"]))
        names.add(name)
        wheel = locked_wheel(package, tags)
        if name in staged:
            filename = staged[name].name
            expected_url = f"{sequence.url}files/{filename}"
            assert wheel["url"] == expected_url, (
                f"{name} is locked from {wheel['url']}, not {expected_url}"
            )
            digest = case.run.index.digest(filename)
            assert wheel["hashes"]["sha256"] == digest, f"{name} is locked with another hash"
            total += staged[name].stat().st_size
        else:
            total += int(wheel["size"])
    assert {PACKAGE, LIBRARY} <= names, f"the lock lacks the staged builds: {sorted(names)}"
    assert "torch" in names, "the graph has no torch"
    record("x1_graph_bytes", total)
    assert total > 2_000_000_000, f"the [local] graph is only {total} bytes"


def download_page_links(url: str) -> dict[str, str]:
    """The links of an index page, by absolute URL without its fragment, with their SHA-256."""
    with urlopen(Request(url, headers={"User-Agent": "docs-installer"}), timeout=60) as page:  # noqa: S310
        text = page.read().decode("utf-8")
    links = re.findall(r'href="([^"#]+)#sha256=([0-9a-f]{64})"', text)
    return {unquote(urljoin(url, href)): digest for href, digest in links}


def distribution_identity(report: EnvReport, name: str) -> tuple[Path, bytes, int]:
    """Where a distribution is recorded: its ``.dist-info`` path, its ``RECORD`` and its mtime."""
    (info,) = sorted(report.purelib.glob(f"{name}-*.dist-info"))
    record = info / "RECORD"
    return info, record.read_bytes(), record.stat().st_mtime_ns


def cpu_index_install(
    case: Case,
    sequence: Prefix,
    first: Sequence[str],
    bin_dir: Path,
    env: Mapping[str, str],
) -> tuple[EnvReport, Path]:
    """X2 step 1: the documented CPU-index command installs a CPU torch from a link that host lists.

    The installed ``torch`` ends in ``+cpu`` and reports no CUDA. The report pip writes (through
    ``PIP_REPORT``, so the argv is unchanged) names an artifact URL and SHA-256 that the page of
    ``https://download.pytorch.org/whl/cpu/torch/`` advertises.
    """
    case.installer(sequence, first, env, bin_dir)
    installed = inspect_environment(case, bin_dir / "python", env)
    state = torch_state(case, bin_dir / "python", env)
    assert str(state["version"]).endswith("+cpu"), f"torch is {state['version']}"
    assert state["cuda"] is None, f"torch.version.cuda is {state['cuda']}"
    report = json.loads(Path(env["PIP_REPORT"]).read_text(encoding="utf-8"))
    chosen = [
        item for item in report["install"] if canonicalize_name(item["metadata"]["name"]) == "torch"
    ]
    assert len(chosen) == 1, f"the report names torch {len(chosen)} times"
    url = unquote(chosen[0]["download_info"]["url"])
    digest = chosen[0]["download_info"]["archive_info"]["hashes"]["sha256"]
    advertised = download_page_links(f"{CPU_INDEX}/torch/")
    assert advertised.get(url) == digest, (
        f"torch comes from {url} ({digest}), which the CPU index does not advertise"
    )
    return installed, distribution_identity(installed, "torch")


def extra_install_keeps_torch(
    case: Case,
    sequence: Prefix,
    second: Sequence[str],
    bin_dir: Path,
    env: Mapping[str, str],
    *,
    identity: tuple[Path, bytes, int],
) -> None:
    """X2 step 2: the extra installs around the CPU torch, and the competing build is never fetched.

    The list of the index names ``torch`` 99.0 only. The installation of ``torch`` is unchanged (its
    ``.dist-info`` path, its ``RECORD`` and the modification time of that file), the competing file
    was never requested, no NVIDIA distribution is installed, the server and engrava are the staged
    builds, every requirement of the extra is met, ``pip check`` is clean, and a new interpreter
    process imports the same CPU torch.
    """
    mark = sequence.mark()
    case.installer(sequence, second, env, bin_dir)
    after = inspect_environment(case, bin_dir / "python", env)
    assert distribution_identity(after, "torch") == identity, "the torch installation was replaced"
    competing = [
        r for r in sequence.requests(mark) if r.kind == "file" and r.filename.startswith("torch-99")
    ]
    assert not competing, f"the competing torch file was requested: {competing}"
    assert not nvidia_distributions(after.distributions)
    case.provenance(after, wanted_engrava(case, PAIRED))
    expect_local_extra(case, after)
    checked = case.installer(sequence, example("I6.check").argv, env, bin_dir, check=False)
    assert checked.returncode == 0, f"pip check exited {checked.returncode}:\n{checked.output}"
    final = torch_state(case, bin_dir / "python", env)
    assert str(final["version"]).endswith("+cpu"), f"torch is {final['version']}"
    assert final["cuda"] is None, f"torch.version.cuda is {final['cuda']}"


def test_x2_the_cpu_index_command_keeps_its_torch_and_a_fresh_environment_without_it_fails(
    staged_torch_case: Case, record: Callable[[str, object], None]
) -> None:
    """The CPU torch survives the second command; an environment without it cannot find torch."""
    case = staged_torch_case
    record_versions(record, case)
    approved_text("R8.intro")
    approved_text("R8")
    first = example("R8.c1").argv
    second = example("R8.c2").argv
    sequence = case.sequence("x2")
    sequence.publish("initial")
    bin_dir, _ = make_pip_venv(case, sequence, record)
    env = case.env(sequence, leading=[bin_dir], extra={"PIP_REPORT": str(case.root / "torch.json")})
    _installed, identity = cpu_index_install(case, sequence, first, bin_dir, env)

    sequence.publish("torch99")
    second_env = {**env, "PIP_REPORT": str(case.root / "second.json")}
    extra_install_keeps_torch(case, sequence, second, bin_dir, second_env, identity=identity)

    control = case.sequence("x2-control", "-control")
    control.publish("initial")
    control_bin, _ = make_pip_venv(case, control, record, case.root / "control-venv")
    control_env = case.env(control, leading=[control_bin])
    refused = case.installer(control, second, control_env, control_bin, check=False)
    if refused.returncode == 0:
        found = case.report(control_bin / "python", control_env).versions["torch"]
        message = f"the control installed: torch {found}\n{refused.output}"
        raise AssertionError(message)
    missing = missing_requirements(refused.output)
    assert missing == {"torch"}, f"pip cannot find {sorted(missing)}, not torch:\n{refused.output}"


def test_x2b_the_cpu_route_ends_with_a_cpu_torch_against_pypis_real_candidates(
    newest_pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """The pip route against PyPI's own pages ends with a CPU torch, and every relay is read."""
    case = newest_pip_case
    record_versions(record, case)
    approved_text("R8.intro")
    approved_text("R8")
    first = example("R8.c1").argv
    second = example("R8.c2").argv
    check = example("I6.check").argv
    sequence = case.sequence("x2b")
    sequence.publish("initial")
    bin_dir, _ = make_pip_venv(case, sequence, record)
    log = case.root / "step2-pip.log"
    env = case.env(sequence, leading=[bin_dir])

    case.installer(sequence, first, env, bin_dir)
    mark = sequence.mark()
    step_env = {**env, "PIP_LOG": str(log)}
    case.installer(sequence, second, step_env, bin_dir)
    report = check_cpu_environment(case, bin_dir / "python", step_env)
    assert report.versions["torch"] is not None
    checked = case.installer(sequence, check, step_env, bin_dir, check=False)
    assert checked.returncode == 0, f"pip check exited {checked.returncode}:\n{checked.output}"
    snapshot = sequence.settled(mark)
    relays = [r for r in snapshot if r.kind == "page"]
    record("x2b_relays", len(relays))
    record("x2b_cut_relays", len([r for r in relays if not r.complete]))
    record(
        "x2b_slowest_relay_seconds",
        round(max((r.upstream_seconds for r in relays), default=0.0), 2),
    )
    check_relays(
        snapshot,
        log.read_text(encoding="utf-8", errors="replace"),
        base_url=sequence.url,
        manifest=sequence.definition.manifest_projects,
    )


def test_x3_the_torch_backend_option_gives_a_cpu_torch_in_the_tool_and_in_uvx(
    heavy_uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """``--torch-backend cpu`` installs a CPU torch into the tool, and ``uvx`` runs one."""
    case = heavy_uv_case
    record_versions(record, case)
    approved_text("R8.intro")
    approved_text("R8")
    tool = example("R8.c3").argv
    uvx = example("R8.c4").argv
    sequence = case.sequence("x3")
    sequence.publish("initial")
    uv_bin = case.uv.parent

    tools, bin_dir, cache = case.root / "tools-x", case.root / "bin-x", case.root / "cache-x"
    tool_env = case.env(sequence, cache=cache, tools=tools, tool_bin=bin_dir, leading=[bin_dir])
    case.installer(sequence, tool, tool_env, uv_bin)
    check_cpu_environment(case, tool_python(case, tools), tool_env)
    served = case.serve(
        sequence, [console_script()], tool_env, bin_dir, expected_root=tools / PACKAGE, label="tool"
    )
    assert served.report.prefix == str(tools / PACKAGE)

    cache_b = case.root / "cache-y"
    uvx_env = case.env(
        sequence, cache=cache_b, tools=case.root / "tools-y", tool_bin=case.root / "bin-y"
    )
    answered = case.serve(sequence, uvx, uvx_env, uv_bin, expected_root=cache_b, label="uvx")
    check_cpu_environment(case, answered.answering.python, uvx_env)


def test_x4_the_default_local_extra_commands_install_pytorch(
    newest_uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """Without a torch backend, the uvx and the tool commands for the local extra bring PyTorch."""
    case = newest_uv_case
    record_versions(record, case)
    approved_text("I21.prose")
    uvx = example("R7.c1").argv
    tool = example("I21").argv
    sequence = case.sequence("x4")
    sequence.publish("initial")
    env = case.env(sequence, extra=pypi_arrangement(sequence))
    record("x4_free_disk_bytes", shutil.disk_usage(case.root).free)

    served = case.serve(
        sequence, uvx, env, case.uv.parent, expected_root=case.cache, label="uvx-local"
    )
    has_pytorch(case, served.answering.python, env)

    case.installer(sequence, tool, env, case.uv.parent)
    has_pytorch(case, tool_python(case), env)
