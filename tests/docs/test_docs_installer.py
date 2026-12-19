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
    locked_wheel,
    target_tags,
)
from tests.docs.installer_run import Completed, EnvReport, run_code, run_command
from tests.docs.installer_wheels import (
    LOCAL_EXTRA,
    PYPI_INDEX,
    active_requirements,
    unmet_requirements,
    wheel_version,
)
from tests.docs.registry import example
from tests.docs.support import console_script

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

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


# ----- fixtures ------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def run(request: pytest.FixtureRequest) -> Iterator[Run]:
    """The wheelhouse, the index and the manifest check, built once before any case.

    The distributions of ``engrava[embeddings-local]`` are not mirrored: the remaining cases that
    need PyTorch resolve it against PyPI.
    """
    del request
    with started_run(local_closure=False) as running:
        yield running


@pytest.fixture
def record(request: pytest.FixtureRequest) -> Callable[[str, object], None]:
    """Add a named value (a version, a size) to the case's entry in the JUnit report."""

    def add(name: str, value: object) -> None:
        request.node.user_properties.append((name, value))

    return add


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


@pytest.fixture(params=["pip-bundled"])
def bundled_pip_case(request: pytest.FixtureRequest, run: Run, case_tree: Path) -> Iterator[Case]:
    """A case with the venv's own pip and the newest uv: for the cases that need one venv tool."""
    yield from _case(run, case_tree, str(request.param), "uv-newest")


@pytest.fixture(params=["uv-newest"])
def newest_uv_case(request: pytest.FixtureRequest, run: Run, case_tree: Path) -> Iterator[Case]:
    """A case that runs with the pinned newest uv only, with the PyTorch download allowed."""
    yield from _case(run, case_tree, str(request.param), "uv-newest", HEAVY_TIMEOUT_SECONDS)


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


# ----- U1 ------------------------------------------------------------------------------------


def test_u1_a_refreshed_uvx_run_takes_the_newer_engrava_and_so_does_a_fresh_cache(
    uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """``uvx --refresh`` takes the newer in-range engrava; a plain run in a fresh cache does too."""
    case = uv_case
    record_versions(record, case)
    approved_text("I5.intro")
    plain = example("I9.uvx").argv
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


def test_p2_the_eager_strategy_upgrades_engrava_and_the_other_dependencies_in_their_ranges(
    pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """With ``--upgrade-strategy eager`` a library-only upgrade takes engrava and ``httpx``."""
    case = pip_case
    record_versions(record, case)
    approved_text("I5.intro")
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
    check = ["pip", "check"]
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


#: The range README declares for the paired engrava: what "bare engrava in range" means.
PAIRED_RANGE = SpecifierSet(">=0.8,<0.9")


def m1_arm(
    case: Case,
    record: Callable[[str, object], None],
    *,
    sequence_name: str,
    wheel: Path,
    directories: tuple[Path, Path],
) -> None:
    """One arm of M1: ``pip install "engrava[mcp]"`` next to a plain install of the same engrava.

    The sequence lists exactly ``wheel`` as engrava. A control venv runs ``pip install
    engrava==<version>``; a test venv runs the documented command. pip must print its unknown-extra
    warning for that version, the test venv must hold exactly what the control holds (the bare
    library), and neither the server distribution nor its command may exist.
    """
    version = wheel_version(wheel)
    with zipfile.ZipFile(wheel) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        assert "Provides-Extra: mcp" not in archive.read(name).decode("utf-8")
    sequence = case.sequence(sequence_name)
    sequence.publish("initial")
    control_bin, control_env = make_pip_venv(case, sequence, record, directories[0])
    test_bin, test_env = make_pip_venv(case, sequence, record, directories[1])
    baselines = {
        "control": case.report(control_bin / "python", control_env).pairs(),
        "test": case.report(test_bin / "python", test_env).pairs(),
    }
    case.installer(sequence, ["pip", "install", f"engrava=={version}"], control_env, control_bin)
    control_report = case.report(control_bin / "python", control_env)
    case.provenance(control_report, {LIBRARY: version})
    added_control = control_report.pairs() - baselines["control"]
    installed = case.installer(sequence, example("I12").argv, test_env, test_bin)
    warning = re.search(
        rf"engrava {re.escape(version)} does not provide the extra 'mcp'", installed.output
    )
    assert warning is not None, f"pip did not warn that the extra is unknown:\n{installed.output}"
    after = case.report(test_bin / "python", test_env)
    added_test = after.pairs() - baselines["test"]
    assert (LIBRARY, version) in added_control
    assert (LIBRARY, version) in added_test
    assert added_test == added_control
    case.provenance(after, {LIBRARY: version})
    assert after.versions[PACKAGE] is None, "the server was installed"
    assert not (test_bin / PACKAGE).exists(), "an engrava-mcp command exists in the venv"
    record(f"m1_{sequence_name}_engrava", after.versions[LIBRARY])


def test_m1_pip_warns_that_the_removed_extra_is_unknown_and_installs_bare_engrava(
    pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """The command installs what a plain install of engrava does, against 0.5 and the paired one."""
    case = pip_case
    record_versions(record, case)
    approved_text("I12.prose")
    wheelhouse = case.run.wheelhouse
    m1_arm(
        case,
        record,
        sequence_name="m1",
        wheel=wheelhouse.engrava_old,
        directories=(case.root / "control", case.venv),
    )
    assert wheel_version(wheelhouse.paired_engrava) in PAIRED_RANGE
    m1_arm(
        case,
        record,
        sequence_name="m1_paired",
        wheel=wheelhouse.paired_engrava,
        directories=(case.root / "control-paired", case.root / "venv-paired"),
    )


# ----- M2 ------------------------------------------------------------------------------------

#: What each step of M2 runs in its own venv: open the store, create it first, read the seed.
STORE_CODE = """
import asyncio, importlib.metadata, inspect, pathlib, sys
from engrava import SqliteEngravaCore, ThoughtRecord
from engrava.domain.enums import LifecycleStatus, Priority, ThoughtType

async def main(config, create):
    store = SqliteEngravaCore.from_config(config)
    if inspect.isawaitable(store):
        store = await store
    try:
        await store.ensure_schema()
        if create:
            await store.create_thought(ThoughtRecord(
                thought_id="seed-1", thought_type=ThoughtType.OBSERVATION,
                essence="the seed essence", content="the seed content", priority=Priority.P2,
                lifecycle_status=LifecycleStatus.ACTIVE, source="docs",
            ))
        found = await store.get_thought("seed-1")
        print("engrava", importlib.metadata.version("engrava"), found.essence if found else None)
    finally:
        await store.close()

asyncio.run(main(sys.argv[1], sys.argv[2] == "create"))
"""


def m2_install(
    case: Case,
    sequence: Prefix,
    bin_dir: Path,
    env: Mapping[str, str],
    version: str,
) -> None:
    """Install bare engrava at a version from the sequence's page."""
    case.installer(sequence, ["pip", "install", f"engrava=={version}"], env, bin_dir)


def m2_open(
    case: Case,
    bin_dir: Path,
    env: Mapping[str, str],
    version: str,
    config: Path,
    *,
    create: bool = False,
    expect_open: bool = True,
) -> Completed:
    """Check the venv holds exactly the staged engrava ``version``, then open the store with it."""
    report = case.report(bin_dir / "python", env)
    case.provenance(report, {LIBRARY: version})
    return run_command(
        [bin_dir / "python", "-I", "-B", "-c", STORE_CODE, config, "create" if create else "open"],
        env,
        case.root / "work",
        timeout=case.command_timeout,
        check=expect_open,
    )


def test_m2_engrava_08_migrates_a_07_database_to_a_schema_07_cannot_open(
    bundled_pip_case: Case, record: Callable[[str, object], None]
) -> None:
    """A store made with 0.7 opens with 0.8, and afterwards 0.7 refuses it naming the schema."""
    case = bundled_pip_case
    record_versions(record, case)
    approved_text("I36.prose")
    wheelhouse = case.run.wheelhouse
    old_version = wheel_version(wheelhouse.engrava_0_7)
    assert old_version.startswith("0.7."), old_version
    assert wheel_version(wheelhouse.paired_engrava) == PAIRED
    sequence = case.sequence("m2")
    sequence.publish("initial")
    config = case.root / "engrava.yaml"
    config.write_text(f"database:\n  path: {case.root / 'store.db'}\n", encoding="utf-8")

    old_bin, old_env = make_pip_venv(case, sequence, record, case.root / "venv-07")
    new_bin, new_env = make_pip_venv(case, sequence, record, case.root / "venv-08")
    m2_install(case, sequence, old_bin, old_env, old_version)
    m2_install(case, sequence, new_bin, new_env, PAIRED)

    made = m2_open(case, old_bin, old_env, old_version, config, create=True)
    assert f"engrava {old_version} the seed essence" in made.stdout, made.output
    again = m2_open(case, old_bin, old_env, old_version, config)
    assert f"engrava {old_version} the seed essence" in again.stdout, again.output

    migrated = m2_open(case, new_bin, new_env, PAIRED, config)
    assert f"engrava {PAIRED} the seed essence" in migrated.stdout, migrated.output

    refused = m2_open(case, old_bin, old_env, old_version, config, expect_open=False)
    assert refused.returncode != 0, f"0.7 opened the store 0.8 migrated:\n{refused.output}"
    assert "SchemaVersionError" in refused.output, refused.output
    assert re.search(r"user_version=\d+", refused.output), refused.output
    assert re.search(r"head version \(v\d+\)", refused.output), refused.output
    record("m2_refusal", refused.stderr.strip().splitlines()[-1][:300])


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


def test_x4_the_default_local_extra_commands_install_pytorch(
    newest_uv_case: Case, record: Callable[[str, object], None]
) -> None:
    """Without a torch backend, the uvx command for the local extra brings PyTorch."""
    case = newest_uv_case
    record_versions(record, case)
    approved_text("I21.prose")
    uvx = example("I30.local").argv
    sequence = case.sequence("x4")
    sequence.publish("initial")
    env = case.env(sequence, extra=pypi_arrangement(sequence))
    record("x4_free_disk_bytes", shutil.disk_usage(case.root).free)

    served = case.serve(
        sequence, uvx, env, case.uv.parent, expected_root=case.cache, label="uvx-local"
    )
    has_pytorch(case, served.answering.python, env)
