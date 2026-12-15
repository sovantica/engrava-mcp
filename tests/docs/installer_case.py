"""The run, the sequences and the cases of the installer layer.

One *run* (a session fixture) owns the wheelhouse, the index and the manifest check, all under one
run root. A *sequence* is a prefix of the index with a cache lifetime and a manifest: the files each
manifest project's page lists at each step. A *case* is the working tree and the environment of one
parameter of one sequence; it publishes the steps, checks that each one is what the manifest says
before an installer reads it, runs the documented commands unchanged and asks the environments
they made what they hold.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from packaging.utils import canonicalize_name

from tests.docs.harness import SYSTEM_DIRS, hermetic_env
from tests.docs.install_support import (
    assert_in_environment,
    check_provenance,
    provisioned_uv,
)
from tests.docs.installer_index import IndexServer, LoggedRequest
from tests.docs.installer_run import (
    ANSWER_TIMEOUT_SECONDS,
    COMMAND_TIMEOUT_SECONDS,
    Answering,
    Completed,
    EnvReport,
    ServerProcess,
    find_answering_process,
    remove_existing,
    report_environment,
    run_command,
)
from tests.docs.installer_wheels import (
    MANIFEST_PROJECTS,
    Wheelhouse,
    build_wheelhouse,
    builder_env,
    wheel_version,
)
from tests.docs.registry import example, repo_registry

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

PACKAGE = "engrava-mcp"
LIBRARY = "engrava"

#: The distributions a probe of an environment always asks about.
PROBED = (PACKAGE, LIBRARY, "httpx", "torch", "pip")

#: A listing: for each manifest project, the filenames its page lists (none: the page is a 404).
Listing = dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class SequenceDef:
    """What a sequence's index prefix is like: its cache lifetime, steps and manifest projects."""

    max_age: int
    steps: Mapping[str, Listing]
    manifest_projects: tuple[str, ...] = MANIFEST_PROJECTS
    mirror: bool = True
    proxy: bool = False


def listing(
    wheelhouse: Wheelhouse,
    *,
    mcp: Sequence[str] = ("V",),
    engrava: Sequence[str] = ("0.8.0",),
    httpx: Sequence[str] = ("old",),
    torch: Sequence[Path] = (),
) -> Listing:
    """A manifest step: the staged files each manifest project's page lists."""
    return {
        "engrava-mcp": tuple(wheelhouse.mcp[role].name for role in mcp),
        "engrava": tuple(wheelhouse.engrava[version].name for version in engrava),
        "httpx": tuple(wheelhouse.httpx[role].name for role in httpx),
        "torch": tuple(path.name for path in torch),
    }


NEWER_ENGRAVA = ("0.8.0", "0.8.1", "0.8.2", "0.9.0")


def sequence_defs(wh: Wheelhouse) -> dict[str, SequenceDef]:
    """Every sequence of the layer, by name."""
    initial = listing(wh)
    newer = listing(wh, engrava=NEWER_ENGRAVA)
    fixture = [wh.torch_fixture]
    return {
        "u1": SequenceDef(3600, {"initial": initial, "newer": newer}),
        "t2": SequenceDef(3600, {"initial": initial, "newer": newer}),
        "p1": SequenceDef(
            0,
            {
                "initial": initial,
                "step1": listing(
                    wh, mcp=("V", "V.post1"), engrava=NEWER_ENGRAVA, httpx=("old", "new")
                ),
            },
        ),
        "p2": SequenceDef(
            0,
            {"initial": initial, "step1": listing(wh, engrava=NEWER_ENGRAVA, httpx=("old", "new"))},
        ),
        "p3": SequenceDef(0, {"initial": initial, "step1": newer}),
        "m1": SequenceDef(
            0,
            {"initial": {**initial, "engrava": (wh.engrava_old.name,)}},
        ),
        "m1-paired": SequenceDef(0, {"initial": initial}),
        "m2": SequenceDef(
            0,
            {"initial": {**initial, "engrava": (wh.engrava_0_7.name, wh.paired_engrava.name)}},
        ),
        "x1": SequenceDef(0, {"initial": {**initial, "httpx": (), "torch": ()}}, mirror=False),
        "x2": SequenceDef(0, {"initial": initial, "torch99": listing(wh, torch=fixture)}),
        "x2-control": SequenceDef(0, {"initial": initial}),
        "x2b": SequenceDef(
            0,
            {"initial": {"engrava-mcp": initial["engrava-mcp"], "engrava": initial["engrava"]}},
            manifest_projects=("engrava-mcp", "engrava"),
            proxy=True,
        ),
        "x3": SequenceDef(0, {"initial": initial}),
        "x4": SequenceDef(0, {"initial": {**initial, "httpx": (), "torch": ()}}, mirror=False),
    }


#: The sequences whose page sets the manifest check resolves before any case runs.
CHECKED_SEQUENCES = ("u1", "t2", "p1", "p2", "p3")


def target_version() -> str:
    """``V``: the version the README's last compatibility row targets, as ``0.<minor>.0``."""
    cell = example("I0.r4.version", incidental=True).text
    found = re.fullmatch(r"0\.(\d+)\.x", cell)
    assert found is not None, f"the last compatibility row {cell!r} is not 0.N.x"
    return f"0.{found[1]}.0"


@dataclass
class Run:
    """The session's shared state: the wheelhouse, the index and what has started."""

    root: Path
    wheelhouse: Wheelhouse
    index: IndexServer
    base_interpreter: Path
    defs: dict[str, SequenceDef]
    components: list[str] = field(default_factory=list)
    _uv: dict[str, Path] = field(default_factory=dict)

    def uv(self, label: str) -> Path:
        """The provisioned ``uv`` of a label, checked against its pinned version."""
        if label not in self._uv:
            self._uv[label] = provisioned_uv(
                label, work=self.root / "uv-probe", env=builder_env(self.root)
            )
        return self._uv[label]


@contextlib.contextmanager
def started_run(*, local_closure: bool) -> Iterator[Run]:
    """Build the wheelhouse, start the index and resolve every checked page set; then tear down.

    The fixture records which components started. Teardown runs on success and on failure, every
    step of it is bounded, and a step that fails does not stop the ones after it: the index is
    stopped only if it started serving, its socket is closed, its threads are joined, and the
    root is removed, which fails the session when it cannot be.
    """
    root = Path(tempfile.mkdtemp(prefix="docs-installer-"))
    components: list[str] = []
    index: IndexServer | None = None
    try:
        version = target_version()
        wheelhouse = build_wheelhouse(
            root,
            provisioned_uv("uv-newest", work=root / "uv-probe", env=builder_env(root)),
            version=version,
            local_closure=local_closure,
        )
        components.append("wheelhouse")
        index = IndexServer(wheelhouse.staged, wheelhouse.mirror)
        index.start()
        components.append("index")
        run = Run(
            root=root,
            wheelhouse=wheelhouse,
            index=index,
            base_interpreter=Path(sys._base_executable),
            defs=sequence_defs(wheelhouse),
            components=components,
        )
        check_manifests(run)
        components.append("manifest check")
        yield run
    finally:
        teardown_run(index, root)


def teardown_run(index: IndexServer | None, root: Path) -> None:
    """Stop the index if it started and remove the run root, and report every failure together.

    Each step runs whatever the others did: a server that will not close does not keep the root
    from being removed, and the errors of all steps reach the one that is raised.

    Raises:
        ExceptionGroup: When any step failed, holding every failure.

    """
    failures: list[Exception] = []
    if index is not None:
        try:
            index.close()
        except Exception as error:  # noqa: BLE001 - reported with the others below
            failures.append(error)
    try:
        remove_existing(root)
    except Exception as error:  # noqa: BLE001
        failures.append(error)
    if failures:
        message = "the teardown of the installer run failed"
        raise ExceptionGroup(message, failures)


def _pins(output: str) -> dict[str, str]:
    """The ``name==version`` pins of a compiled requirement list, by normalised name."""
    return {
        str(canonicalize_name(name)): version
        for name, version in re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", output, flags=re.MULTILINE)
    }


def check_manifests(run: Run) -> None:
    """Resolve ``engrava-mcp`` against every page set the checked sequences publish.

    Each sequence and each page set has a prefix of its own (``<sequence>-check<n>``), carrying the
    same manifest step, and a fresh cache. The newest uv runs ``uv pip compile -`` with
    ``engrava-mcp`` on standard input. It must resolve, and to what the page set lists: the newest
    server build, the newest ``engrava`` inside the range, the newest ``httpx``.
    """
    uv = run.uv("uv-newest")
    for name in CHECKED_SEQUENCES:
        definition = run.defs[name]
        seen: list[Listing] = []
        for step, files in definition.steps.items():
            if files in seen:
                continue
            seen.append(files)
            prefix = f"{name}-check{len(seen)}"
            run.index.add_sequence(
                prefix, max_age=definition.max_age, manifest_projects=definition.manifest_projects
            )
            for project, filenames in files.items():
                run.index.publish(prefix, project, filenames)
            cache = run.root / "check-cache" / prefix
            env = builder_env(run.root, uv.parent)
            env["UV_CACHE_DIR"] = str(cache)
            env["UV_DEFAULT_INDEX"] = f"{run.index.url}/{prefix}/"
            result = run_command(
                [uv, "pip", "compile", "--no-header", "--no-annotate", "-"],
                env,
                run.root / "check",
                stdin_text=f"{PACKAGE}\n",
            )
            pins = _pins(result.stdout)
            newest_mcp = max(wheel_version(f) for f in files["engrava-mcp"])
            in_range = [
                wheel_version(f) for f in files["engrava"] if wheel_version(f).startswith("0.8.")
            ]
            newest_httpx = max(wheel_version(f) for f in files["httpx"])
            wanted = {PACKAGE: newest_mcp, LIBRARY: max(in_range), "httpx": newest_httpx}
            assert {key: pins.get(key) for key in wanted} == wanted, (
                f"{name}/{step}: resolved {pins}, the page set lists {wanted}"
            )
            remove_existing(cache)


# ----- a sequence and a case ---------------------------------------------------------------------


class Prefix:
    """One parameter of one sequence: its prefix of the index, and the step that is published."""

    def __init__(self, run: Run, name: str, label: str) -> None:
        self.run = run
        self.definition = run.defs[name]
        self.prefix = f"{name}-{label}"
        self.step: str | None = None
        self._pages: Listing = {}
        run.index.add_sequence(
            self.prefix,
            max_age=self.definition.max_age,
            manifest_projects=self.definition.manifest_projects,
            proxy=self.definition.proxy,
            mirror=self.definition.mirror,
        )

    @property
    def url(self) -> str:
        """The base URL an installer is given as its index."""
        return f"{self.run.index.url}/{self.prefix}/"

    def publish(self, step: str) -> None:
        """Publish a step: replace the pages that differ, each read back before the call returns."""
        files = self.definition.steps[step]
        for project in self.definition.manifest_projects:
            wanted = files.get(project, ())
            if self._pages.get(project) != wanted:
                self.run.index.publish(self.prefix, project, wanted)
        self._pages = {
            project: files.get(project, ()) for project in self.definition.manifest_projects
        }
        self.step = step

    def check(self) -> None:
        """Compare the page of every manifest project with the manifest's listing for the step.

        Run immediately before each installer command, so that a publication left out, for any
        project, fails here and not as an installer's behaviour.
        """
        assert self.step is not None, f"{self.prefix}: nothing is published"
        files = self.definition.steps[self.step]
        for project in self.definition.manifest_projects:
            wanted = self.run.index.listing(files.get(project, ()))
            self.run.index.check_page(self.prefix, project, wanted)

    def mark(self) -> int:
        """The position in this sequence's request log."""
        return self.run.index.mark(self.prefix)

    def requests(self, since: int = 0) -> list[LoggedRequest]:
        """The installers' requests since a mark (the test's own direct reads are left out)."""
        return self.run.index.requests(self.prefix, since=since)

    def settled(self, since: int = 0) -> list[LoggedRequest]:
        """The installers' requests since a mark, once none is still being answered, as one list."""
        return self.run.index.settled_requests(self.prefix, since=since)

    def stop(self) -> None:
        """Make the prefix answer 503, so nothing can read it after the sequence ended."""
        self.run.index.stop(self.prefix)


class Case:
    """The working tree and the environment of one case."""

    def __init__(
        self,
        run: Run,
        root: Path,
        *,
        label: str,
        uv_label: str = "uv-newest",
        launch_timeout: float = ANSWER_TIMEOUT_SECONDS,
        command_timeout: float = COMMAND_TIMEOUT_SECONDS,
    ) -> None:
        self.run = run
        self.root = root
        self.label = label
        self.uv_label = uv_label
        self.uv = run.uv(uv_label)
        self.launch_timeout = launch_timeout
        self.command_timeout = command_timeout
        self.sequences: list[Prefix] = []
        for name in ("home", "tmp"):
            (root / name).mkdir(parents=True, exist_ok=True)

    # ----- the environment ----------------------------------------------------------------------

    @property
    def tools(self) -> Path:
        """The default tool directory (``UV_TOOL_DIR``)."""
        return self.root / "tools"

    @property
    def tool_bin(self) -> Path:
        """The directory ``uv tool`` links its executables into."""
        return self.root / "tool-bin"

    @property
    def cache(self) -> Path:
        """The default uv cache."""
        return self.root / "uv-cache"

    @property
    def venv(self) -> Path:
        """The case's virtual environment (pip routes)."""
        return self.root / "venv"

    @property
    def database(self) -> Path:
        """The absolute path ``ENGRAVA_DB_PATH`` names (the read-write server creates it)."""
        return self.root / "memory.db"

    @property
    def installer_files(self) -> list[str]:
        """The files this case's uv writes into a ``.dist-info`` directory beyond the wheel's."""
        return repo_registry().installer_files.get(self.uv_label, [])

    def sequence(self, name: str, suffix: str = "") -> Prefix:
        """Add a sequence of this case; its prefix is its name, the case label and the suffix."""
        sequence = Prefix(self.run, name, f"{self.label}{suffix}")
        self.sequences.append(sequence)
        return sequence

    def env(
        self,
        sequence: Prefix | None,
        *,
        leading: Iterable[Path] = (),
        cache: Path | None = None,
        tools: Path | None = None,
        tool_bin: Path | None = None,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Build the case environment from the allowlist.

        The package-source settings are replaced, not added to: ``PIP_NO_INDEX``,
        ``PIP_FIND_LINKS``, ``UV_INDEX_URL`` and ``UV_OFFLINE`` are absent, and the case gets only
        ``UV_DEFAULT_INDEX`` and ``PIP_INDEX_URL`` (and what ``extra`` adds).
        """
        home = self.root / "home"
        path = os.pathsep.join(
            [*(str(item) for item in leading), str(self.uv.parent), *SYSTEM_DIRS]
        )
        variables = {
            "PATH": path,
            "XDG_CACHE_HOME": str(home / "xdg-cache"),
            "XDG_CONFIG_HOME": str(home / "xdg-config"),
            "XDG_DATA_HOME": str(home / "xdg-data"),
            "TMPDIR": str(self.root / "tmp"),
            "UV_TOOL_DIR": str(tools or self.tools),
            "UV_TOOL_BIN_DIR": str(tool_bin or self.tool_bin),
            "UV_CACHE_DIR": str(cache or self.cache),
            "UV_PYTHON_INSTALL_DIR": str(self.root / "pythons"),
            "UV_PYTHON_DOWNLOADS": "never",
            "UV_NO_CONFIG": "1",
            "UV_PYTHON": sys.executable,
            "PIP_CACHE_DIR": str(self.root / "pip-cache"),
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            example("I15a.db", incidental=True).text: str(self.database),
        }
        if sequence is not None:
            variables["UV_DEFAULT_INDEX"] = sequence.url
            variables["PIP_INDEX_URL"] = sequence.url
        env = hermetic_env(home)
        env.update(variables)
        env.update(extra or {})
        return env

    # ----- running ------------------------------------------------------------------------------

    def resolve(self, word: str, env: Mapping[str, str], directory: Path) -> str:
        """Resolve a documented command word on the case ``PATH``; require where it resolves to."""
        found = shutil.which(word, path=env["PATH"])
        assert found is not None, f"{word!r} is not on the case PATH {env['PATH']}"
        assert Path(found).parent == directory, (
            f"{word!r} resolves to {found}, not into {directory}"
        )
        return found

    def installer(
        self,
        sequence: Prefix,
        argv: Sequence[str],
        env: Mapping[str, str],
        directory: Path,
        *,
        check: bool = True,
        stdin_text: str | None = None,
    ) -> Completed:
        """Run an installer command unchanged, after the step is checked and the word resolved."""
        sequence.check()
        return run_command(
            [self.resolve(argv[0], env, directory), *argv[1:]],
            env,
            self.root / "work",
            timeout=self.command_timeout,
            check=check,
            stdin_text=stdin_text,
        )

    def serve(
        self,
        sequence: Prefix,
        argv: Sequence[str],
        env: Mapping[str, str],
        directory: Path,
        *,
        expected_root: Path,
        label: str,
    ) -> Served:
        """Launch a documented command as a server and find the environment that answered.

        The step is checked first. After ``initialize`` succeeded the answering process is
        identified (see :func:`tests.docs.installer_run.find_answering_process`), its interpreter
        asked what it is, and the server ended through standard input. The server must report the
        server's version and end with status 0.
        """
        sequence.check()
        command = [self.resolve(argv[0], env, directory), *argv[1:]]
        with ServerProcess(command, env, self.root / f"launch-{label}") as server:
            info = server.initialize(timeout=self.launch_timeout)
            assert info["serverInfo"]["version"] == self.run.wheelhouse.version, info["serverInfo"]
            answering = find_answering_process(
                server, self.run.base_interpreter, PACKAGE, expected_root
            )
            report = self.report(answering.python, env)
            assert_in_environment(report, answering.python, (PACKAGE, LIBRARY))
            status = server.close()
        assert status == 0, f"the server ended with {status}: {server.stderr_text}"
        return Served(info, answering, report)

    def report(self, python: Path, env: Mapping[str, str]) -> EnvReport:
        """Ask an environment's interpreter, by its path, what it holds."""
        return report_environment(python, PROBED, env, self.root / "probe")

    @staticmethod
    def installer_scripts(name: str) -> list[str]:
        """The scripts pip writes beyond the entry points of a wheel: ``pip3.12`` beside ``pip``."""
        if name == "pip":
            return [f"pip{sys.version_info.major}.{sys.version_info.minor}"]
        return []

    def provenance(self, report: EnvReport, expected: Mapping[str, str]) -> None:
        """Require each named distribution to be the staged wheel of that version, content and all.

        The version must be the staged one, ``METADATA`` byte-identical to the staged wheel's, and
        the ``RECORD`` of the installation compared both ways with the staged wheel's. A version
        that matches without provenance fails.
        """
        for name, version in expected.items():
            assert report.versions.get(name) == version, (
                f"{name} is {report.versions.get(name)} in {report.prefix}, expected {version}"
            )
            check_provenance(
                self.run.wheelhouse.wheel_of(name, version),
                report.purelib,
                report.scripts,
                installer_files=self.installer_files,
                installer_scripts=self.installer_scripts(name),
            )


@dataclass(frozen=True)
class Served:
    """A server that answered: what it said, which process answered and what that holds."""

    info: dict[str, object]
    answering: Answering
    report: EnvReport
