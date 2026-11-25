"""The controlled index and the checks of the install layer.

The install layer proves that each install and launch command the documents give is accepted and
does what a first install promises. It runs against one local PEP 503 index that is built once,
before any case, and that no case changes: the checkout's own ``engrava-mcp`` build, one build of
the paired ``engrava`` and a mirror of every other distribution the cases resolve. With no other
index configured, the only ``engrava-mcp`` and ``engrava`` a case can select are the staged ones,
and what a case installed is established by a content check against the staged wheel, not by the
index setting (an index setting selects a source; it is not a network boundary).

``uv`` and ``pip`` read the same wheelhouse: ``uv`` through ``UV_INDEX_URL`` (a ``file://`` index)
with ``UV_OFFLINE``, ``pip`` through ``PIP_NO_INDEX`` and ``PIP_FIND_LINKS``.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tests.docs.harness import SYSTEM_DIRS, hermetic_env
from tests.docs.installer_run import run_command
from tests.docs.registry import example
from tests.docs.support import require_library_import

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The uv versions the install layer runs, by case label: the documented floor and the newest.
UV_VERSIONS = {"uv-floor": "0.9.19", "uv-newest": "0.13.9"}

#: The variables that name the provisioned uv binaries and the paired engrava.
UV_VARIABLES = {"uv-floor": "ENGRAVA_DOCS_UV_FLOOR", "uv-newest": "ENGRAVA_DOCS_UV_NEWEST"}
ENGRAVA_SOURCE_VARIABLE = "ENGRAVA_DOCS_ENGRAVA_SOURCE"

#: Distributions every case may need that no extra of the package adds.
EXTRA_MIRROR = ("setuptools>=77.0.1", "wheel")

#: The extras the cases resolve, mirrored with the development extra.
MIRROR_REQUIREMENT = "engrava-mcp[dev,hf,openai,ollama]"

#: Files the installers write into a ``.dist-info`` directory, whatever the wheel holds.
INSTALLER_FILES = frozenset({"RECORD", "INSTALLER", "REQUESTED", "direct_url.json"})

COMMAND_TIMEOUT_SECONDS = 600

#: How long the ``uv --version`` probe of a provisioned binary may take.
UV_PROBE_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class Index:
    """The staged builds and the local index over them."""

    root: Path
    wheelhouse: Path
    simple_url: str
    mcp_wheel: Path
    engrava_wheel: Path


@dataclass(frozen=True)
class Probe:
    """What an environment's interpreter reports about itself and some distributions."""

    prefix: str
    purelib: Path
    scripts: Path
    versions: dict[str, str | None]
    locations: dict[str, str | None]
    cache_tag: str = ""
    magic: str = ""

    def site_directory(self) -> Path:
        """The ``site-packages`` directory of the environment."""
        return self.purelib


def _run(
    argv: Sequence[str],
    env: Mapping[str, str],
    cwd: Path,
    *,
    timeout: int = COMMAND_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    """Run a setup command, failing with its output when it does not succeed."""
    cwd.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(  # noqa: S603
        [str(word) for word in argv],
        env=dict(env),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"{list(argv)} failed ({result.returncode}):\n{result.stdout}\n{result.stderr}"
    )
    return result


def provisioned_uv(
    label: str, *, work: Path | None = None, env: Mapping[str, str] | None = None
) -> Path:
    """Return the provisioned ``uv`` binary of a case label and check its version.

    The version probe is a bounded command in a session of its own (see
    :func:`tests.docs.installer_run.run_command`): a stalled executable fails the call at its
    deadline and its process group is killed.

    Args:
        label: The case label (``uv-floor`` or ``uv-newest``).
        work: The directory the probe runs in; a run that owns a root gives one inside it, and
            a temporary directory is used (and removed) when none is given.
        env: The environment of the probe; a run gives its builder environment.

    Raises:
        AssertionError: When the variable is unset, the binary is missing, does not answer in
            time, or is not the pinned version.

    """
    variable = UV_VARIABLES[label]
    value = os.environ.get(variable)
    assert value, f"{variable} is unset: provision uv {UV_VERSIONS[label]} and name its binary"
    binary = Path(value)
    assert binary.is_file(), f"{variable}={value} is not a file"
    with tempfile.TemporaryDirectory(prefix="docs-uv-version-") as scratch:
        reported = run_command(
            [binary, "--version"],
            env if env is not None else {"PATH": "/usr/bin:/bin"},
            work if work is not None else Path(scratch),
            timeout=UV_PROBE_TIMEOUT_SECONDS,
        ).stdout.split()[1]
    assert reported == UV_VERSIONS[label], (
        f"{variable} is uv {reported}, the case needs {UV_VERSIONS[label]}"
    )
    return binary


def copy_tree(source: Path, target: Path, names: Sequence[str]) -> None:
    """Copy the named files and directories of a source tree into a build directory."""
    target.mkdir(parents=True)
    for name in names:
        origin = source / name
        if origin.is_dir():
            shutil.copytree(
                origin, target / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
        elif origin.exists():
            shutil.copy2(origin, target / name)


def build_index(root: Path, uv: Path) -> Index:
    """Build the wheelhouse and its ``file://`` index. Nothing is changed after this returns.

    Args:
        root: An empty directory the index lives in.
        uv: The ``uv`` binary used to build the wheels.

    Returns:
        The index.

    """
    source = os.environ.get(ENGRAVA_SOURCE_VARIABLE)
    assert source, (
        f"{ENGRAVA_SOURCE_VARIABLE} is unset: name the paired engrava source tree or requirement"
    )
    wheelhouse = root / "wheels"
    wheelhouse.mkdir(parents=True)
    env = hermetic_env(
        root / "home",
        {"UV_NO_CONFIG": "1", "UV_CACHE_DIR": str(root / "uv-cache"), "PATH": _path(uv.parent)},
    )
    copy_tree(REPO_ROOT, root / "build-mcp", ["src", "pyproject.toml", "README.md", "LICENSE"])
    _run([uv, "build", "--wheel", "--out-dir", wheelhouse, root / "build-mcp"], env, root)
    mcp_wheel = next(wheelhouse.glob("engrava_mcp-*.whl"))

    paired = Path(source)
    if paired.is_dir():
        copy_tree(
            paired,
            root / "build-engrava",
            ["src", "pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"],
        )
        _run([uv, "build", "--wheel", "--out-dir", wheelhouse, root / "build-engrava"], env, root)
    else:
        _download(root, wheelhouse, ["--no-deps", source], staged=())
    engrava_wheel = next(wheelhouse.glob("engrava-*.whl"))

    # The checkout may carry a version that is already published (a pre-release checkout is
    # still 0.7.0), so the mirror is resolved with both staged wheels as direct references: a
    # published engrava-mcp of the same version can then never replace the staged build or
    # change which dependencies are mirrored.
    _download(
        root,
        wheelhouse,
        [
            f"{MIRROR_REQUIREMENT} @ {mcp_wheel.as_uri()}",
            f"engrava @ {engrava_wheel.as_uri()}",
            *EXTRA_MIRROR,
        ],
        staged=(mcp_wheel, engrava_wheel),
    )
    for build in ("build-mcp", "build-engrava", "uv-cache"):
        shutil.rmtree(root / build, ignore_errors=True)
    simple = root / "simple"
    _write_simple_index(wheelhouse, simple)
    return Index(root, wheelhouse, simple.as_uri(), mcp_wheel, engrava_wheel)


def path_of_file_uri(uri: str) -> Path:
    """The path a ``file://`` URI names, with its percent escapes decoded.

    Installers write the URI of a directory with a space as ``file:///a%20b``; stripping the
    scheme leaves the escapes in the text, so the text is decoded before it is compared. A URI
    that names another host is not a path of this machine and is refused.
    """
    parts = urlsplit(uri)
    assert parts.scheme == "file", f"not a file URI: {uri!r}"
    assert parts.netloc in {"", "localhost"}, f"{uri!r} names a path on another host"
    return Path(unquote(parts.path))


def _path(*directories: Path) -> str:
    """Join directories and the system directories into a ``PATH``."""
    return os.pathsep.join([*(str(directory) for directory in directories), *SYSTEM_DIRS])


def _download(
    root: Path, wheelhouse: Path, requirements: Sequence[str], *, staged: Sequence[Path]
) -> None:
    """Download wheels with the pip of a throwaway virtual environment.

    The wheels land in a scratch directory first. Every staged wheel that pip copied there must be
    byte-identical to the staged one, and is dropped; every other wheel joins the wheelhouse.
    """
    download = root / "download-venv"
    landing = root / "mirror-landing"
    env = hermetic_env(
        root / "home", {"PIP_CACHE_DIR": str(root / "pip-cache"), "PIP_CONFIG_FILE": os.devnull}
    )
    _run([sys.executable, "-m", "venv", download], env, root)
    try:
        _run(
            [
                download / "bin" / "python",
                "-m",
                "pip",
                "download",
                "--disable-pip-version-check",
                "--only-binary=:all:",
                "--dest",
                landing,
                *requirements,
            ],
            env,
            root,
        )
        by_name = {wheel.name: wheel for wheel in staged}
        for wheel in sorted(landing.glob("*.whl")):
            if wheel.name in by_name:
                assert wheel.read_bytes() == by_name[wheel.name].read_bytes(), (
                    f"{wheel.name} differs from the staged build"
                )
            else:
                shutil.move(wheel, wheelhouse / wheel.name)
    finally:
        shutil.rmtree(download, ignore_errors=True)
        shutil.rmtree(landing, ignore_errors=True)
        shutil.rmtree(root / "pip-cache", ignore_errors=True)


def _sha256(path: Path) -> str:
    """The hexadecimal SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_simple_index(wheelhouse: Path, simple: Path) -> None:
    """Write a PEP 503 project page for every distribution in the wheelhouse."""
    projects: dict[str, list[Path]] = {}
    for wheel in sorted(wheelhouse.glob("*.whl")):
        projects.setdefault(canonicalize_name(wheel.name.split("-")[0]), []).append(wheel)
    simple.mkdir()
    for name, wheels in projects.items():
        page = simple / name
        page.mkdir()
        links = "\n".join(
            f'<a href="../../wheels/{wheel.name}#sha256={_sha256(wheel)}">{wheel.name}</a><br/>'
            for wheel in wheels
        )
        (page / "index.html").write_text(
            f"<!DOCTYPE html><html><body>\n{links}\n</body></html>\n", encoding="utf-8"
        )
    names = "".join(f'<a href="{name}/">{name}</a><br/>' for name in projects)
    (simple / "index.html").write_text(
        f"<!DOCTYPE html><html><body>{names}</body></html>\n", encoding="utf-8"
    )


# ----- one case's environment -------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """The working tree and the environment of one install case."""

    root: Path
    index: Index
    uv: Path
    label: str

    @property
    def venv(self) -> Path:
        """The case's virtual environment directory (pip routes)."""
        return self.root / "venv"

    @property
    def tool_bin(self) -> Path:
        """The directory ``uv tool`` links its executables into."""
        return self.root / "tool-bin"

    @property
    def cache(self) -> Path:
        """The case's uv cache."""
        return self.root / "uv-cache"

    @property
    def database(self) -> Path:
        """The absolute path ``ENGRAVA_DB_PATH`` names (the read-write server creates it)."""
        return self.root / "memory.db"

    def env(
        self,
        *,
        leading: Sequence[Path] = (),
        offline: bool = True,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Build the case environment from the allowlist.

        Args:
            leading: Directories that lead ``PATH`` (a venv's ``bin``, the tool bin directory).
            offline: Whether uv reads the index without the network (``uv --refresh`` refuses it).
            extra: Variables of the case itself.

        Returns:
            The exact environment of every process of the case.

        """
        home = self.root / "home"
        variables = {
            "PATH": _path(*leading, self.uv.parent),
            "XDG_CACHE_HOME": str(home / "xdg-cache"),
            "XDG_CONFIG_HOME": str(home / "xdg-config"),
            "XDG_DATA_HOME": str(home / "xdg-data"),
            "UV_TOOL_DIR": str(self.root / "tools"),
            "UV_TOOL_BIN_DIR": str(self.tool_bin),
            "UV_CACHE_DIR": str(self.cache),
            "UV_PYTHON_INSTALL_DIR": str(self.root / "pythons"),
            "PIP_CACHE_DIR": str(self.root / "pip-cache"),
            "UV_NO_CONFIG": "1",
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "UV_PYTHON": sys.executable,
            "UV_INDEX_URL": self.index.simple_url,
            "PIP_NO_INDEX": "1",
            "PIP_FIND_LINKS": self.index.wheelhouse.as_uri(),
            example("I15a.db", incidental=True).text: str(self.database),
        }
        if offline:
            variables["UV_OFFLINE"] = "1"
        variables.update(extra or {})
        env = hermetic_env(home)
        env.update(variables)
        return env

    def run(
        self, argv: Sequence[str], env: Mapping[str, str], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        """Run a documented command from the case's working directory with empty stdin."""
        workdir = self.root / "work"
        workdir.mkdir(exist_ok=True)
        result = subprocess.run(  # noqa: S603
            [str(word) for word in argv],
            env=dict(env),
            cwd=workdir,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
        if check:
            assert result.returncode == 0, (
                f"{list(argv)} exited {result.returncode}:\n{result.stdout}\n{result.stderr}"
            )
        return result


def make_venv(case: Case) -> Path:
    """Create the case's virtual environment with the job's interpreter and return its ``bin``."""
    _run([sys.executable, "-m", "venv", case.venv], case.env(), case.root)
    return case.venv / "bin"


# ----- provenance -------------------------------------------------------------------------------

_PROBE = """
import importlib.metadata as md, importlib.util, json, sys, sysconfig
paths = sysconfig.get_paths()
versions = {}
locations = {}
for name in sys.argv[1:]:
    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        versions[name] = None
        locations[name] = None
        continue
    versions[name] = dist.version
    locations[name] = str(dist.locate_file(""))
print(json.dumps({"prefix": sys.prefix, "purelib": paths["purelib"], "scripts": paths["scripts"],
                  "versions": versions, "locations": locations,
                  "cache_tag": sys.implementation.cache_tag,
                  "magic": importlib.util.MAGIC_NUMBER.hex()}))
"""


def probe(python: Path, names: Sequence[str], env: Mapping[str, str], cwd: Path) -> Probe:
    """Run an environment's interpreter, by the path inside it, and read what it reports.

    It runs in ``cwd``, a directory of the case's own, never in the caller's.
    """
    result = subprocess.run(  # noqa: S603
        [str(python), "-I", "-c", _PROBE, *names],
        env=dict(env),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, f"probing {python} failed:\n{result.stderr}"
    data = json.loads(result.stdout)
    return Probe(
        prefix=data["prefix"],
        purelib=Path(data["purelib"]),
        scripts=Path(data["scripts"]),
        versions=data["versions"],
        locations=data["locations"],
        cache_tag=data["cache_tag"],
        magic=data["magic"],
    )


def assert_in_environment(found: Probe, python: Path, names: Sequence[str] = ()) -> None:
    """Require what an interpreter reported to be about the environment it stands in.

    The prefix is the directory above the interpreter's ``bin``, the ``site-packages`` and scripts
    directories lie under it, and each named distribution is located in that ``site-packages``.
    Paths are compared as written, without following symlinks, so a content check made afterwards
    reads the environment the case built and not another one.

    Raises:
        AssertionError: When the report points outside the environment of ``python``.

    """
    prefix = Path(os.path.normpath(python)).parent.parent
    reported = Path(os.path.normpath(found.prefix))
    assert reported == prefix, f"{python} reports the prefix {reported}, not {prefix}"
    site = Path(os.path.normpath(found.purelib))
    for label, path in (
        ("site-packages", site),
        ("scripts", Path(os.path.normpath(found.scripts))),
    ):
        assert prefix in path.parents, f"the {label} directory {path} is outside {prefix}"
    for name in names:
        location = found.locations.get(name)
        if location is not None:
            located = Path(os.path.normpath(location))
            assert located == site, f"{name} is located in {located}, not in {site}"


def import_probe(python: Path, statement: str, env: Mapping[str, str], root: Path) -> None:
    """Run the documented import with an environment's interpreter and check where it came from.

    The module must be the library, and its file, normalised without following symlinks, must lie
    under the prefix of the interpreter's own environment (the directory above its ``bin``), which
    is also the prefix the interpreter must report. The expected prefix is derived from the
    interpreter's path and not from what the interpreter says, so an import through ``..``
    components that leaves the environment is refused whatever the interpreter reports.

    Raises:
        AssertionError: When the import fails, names another module, or is located outside.

    """
    require_library_import(statement)
    code = (
        f"{statement}\nimport sys\n"
        "print(engrava.__spec__.name)\nprint(engrava.__file__)\nprint(sys.prefix)\n"
    )
    result = subprocess.run(  # noqa: S603
        [str(python), "-I", "-c", code],
        env=dict(env),
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    spec_name, location, reported = result.stdout.split("\n")[:3]
    assert spec_name == "engrava"
    prefix = Path(os.path.normpath(python)).parent.parent
    assert Path(os.path.normpath(reported)) == prefix, f"{python} reports the prefix {reported}"
    located = Path(os.path.normpath(location))
    assert located.is_relative_to(prefix), f"{location} lies outside {prefix}"


def wheel_members(wheel: Path) -> tuple[str, dict[str, bytes], list[list[str]], bytes]:
    """Read a wheel: its dist-info name, every file, its RECORD rows and its METADATA."""
    with zipfile.ZipFile(wheel) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    record_name = next(name for name in files if name.endswith(".dist-info/RECORD"))
    dist_info = record_name.rsplit("/", 1)[0]
    rows = list(csv.reader(files[record_name].decode("utf-8").splitlines()))
    return dist_info, files, rows, files[f"{dist_info}/METADATA"]


def record_hash(content: bytes) -> str:
    """The RECORD form of a file's SHA-256."""
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(
        b"="
    ).decode("ascii")


def check_provenance(
    wheel: Path,
    site: Path,
    scripts: Path,
    *,
    installer_files: Sequence[str] = (),
    installer_scripts: Sequence[str] = (),
    editable: bool = False,
) -> None:
    """Check that the installed distribution is the staged wheel, in both directions.

    The installed version is the staged one, ``METADATA`` is byte-identical to the staged wheel's,
    every file the staged ``RECORD`` lists (except ``RECORD``) is installed with the staged hash,
    and every file the installed ``RECORD`` lists is one of those or an installer-written file of a
    closed list. A wheel with one module more or less fails; a recompressed archive with the same
    content passes.

    Args:
        wheel: The staged wheel.
        site: The environment's ``site-packages`` directory.
        scripts: The environment's scripts directory.
        installer_files: The uv-written ``.dist-info`` file names observed for the uv version.
        installer_scripts: Names of scripts the installer writes beyond the wheel's entry points
            (pip writes ``pip3.12`` beside ``pip``).
        editable: Whether the distribution is an editable install (its record, not its files).

    """
    dist_info, files, rows, metadata = wheel_members(wheel)
    installed_info = site / dist_info
    assert installed_info.is_dir(), f"{installed_info} is not installed"
    assert (installed_info / "METADATA").read_bytes() == metadata, (
        f"{dist_info}/METADATA differs from the staged wheel"
    )
    if editable:
        direct = json.loads((installed_info / "direct_url.json").read_text(encoding="utf-8"))
        assert direct["dir_info"]["editable"] is True, direct
        return
    staged = {row[0]: row[1] for row in rows if row and row[0] != f"{dist_info}/RECORD"}
    for name, expected in staged.items():
        installed = site / name
        assert installed.is_file(), f"{name} of the staged wheel is not installed"
        assert record_hash(installed.read_bytes()) == expected, (
            f"{name} differs from the staged wheel"
        )
    installed_rows = list(
        csv.reader((installed_info / "RECORD").read_text(encoding="utf-8").splitlines())
    )
    scripts_listed = _console_scripts(
        files.get(f"{dist_info}/entry_points.txt", b"").decode("utf-8"), scripts
    ) | {scripts / name for name in installer_scripts}
    allowed_info = INSTALLER_FILES | set(installer_files)
    extra = []
    for row in installed_rows:
        if not row:
            continue
        path = row[0]
        if path in staged:
            continue
        resolved = Path(os.path.normpath(site / path))
        if resolved in scripts_listed:
            continue
        if path.startswith(f"{dist_info}/") and path.removeprefix(f"{dist_info}/") in allowed_info:
            continue
        if "/__pycache__/" in f"/{path}" and path.endswith(".pyc") and _source_of(path) in staged:
            continue
        extra.append(path)
    assert not extra, (
        f"{dist_info}: the installed RECORD lists files the staged wheel does not: {extra[:10]}"
    )


def _console_scripts(entry_points: str, scripts: Path) -> set[Path]:
    """The console script paths ``entry_points.txt`` makes the installer write."""
    found: set[Path] = set()
    section = ""
    for line in entry_points.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped
        elif section == "[console_scripts]" and "=" in stripped:
            found.add(scripts / stripped.split("=", 1)[0].strip())
    return found


def _source_of(pyc_path: str) -> str:
    """The module source a ``__pycache__`` entry was compiled from."""
    directory, _, name = pyc_path.rpartition("/__pycache__/")
    module = name.split(".", 1)[0]
    return f"{directory}/{module}.py" if directory else f"{module}.py"


def uvx_environment(cache: Path) -> Path:
    """Find the one environment in a fresh uv cache that holds ``engrava_mcp``.

    Args:
        cache: The case's ``UV_CACHE_DIR``.

    Returns:
        The environment directory (the interpreter lives at ``bin/python`` inside it).

    Raises:
        AssertionError: When the cache holds none or more than one.

    """
    found = [
        entry
        for environments in cache.glob("environments-v*")
        for entry in environments.glob("*/*")
        if any(entry.glob("lib/python*/site-packages/engrava_mcp"))
    ]
    assert len(found) == 1, (
        f"expected exactly one environment with engrava_mcp in {cache}, found {found}"
    )
    return found[0]


def extra_distributions(engrava_wheel: Path, extra: str) -> list[str]:
    """Names of the distributions an engrava extra adds, markers evaluated for this interpreter.

    The interpreter is the job's, which every case passes to uv as ``UV_PYTHON``.

    Args:
        engrava_wheel: The staged engrava wheel.
        extra: The engrava extra (``embeddings-hf``).

    Returns:
        The distribution names the extra requires.

    """
    _info, _files, _rows, metadata = wheel_members(engrava_wheel)
    names = []
    for line in metadata.decode("utf-8").splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        requirement = Requirement(line.split(":", 1)[1].strip())
        marker = requirement.marker
        if (
            marker is not None
            and marker.evaluate({"extra": extra})
            and not marker.evaluate({"extra": ""})
        ):
            names.append(requirement.name)
    return names


def bytecode_modules(
    package_directory: Path, *, cache_tag: str, magic: str
) -> tuple[set[str], set[str]]:
    """Return the module names of a package directory and those with bytecode the interpreter uses.

    A module has usable bytecode when the cache file the target interpreter would look for exists
    (``__pycache__/<name>.<cache tag>.pyc``) and begins with that interpreter's bytecode magic
    number, so a ``.pyc`` another interpreter wrote, or one of another version, is not bytecode
    for this one.

    Args:
        package_directory: The installed package directory.
        cache_tag: The interpreter's cache tag (``cpython-312``), as the interpreter reports it.
        magic: The interpreter's bytecode magic number, hexadecimal.

    Returns:
        The module stems of every ``.py`` file, and the stems of those whose bytecode is usable
        (relative to the package directory, with ``/``).

    """
    sources = {
        path.relative_to(package_directory).with_suffix("").as_posix()
        for path in package_directory.rglob("*.py")
    }
    expected = bytes.fromhex(magic)
    compiled = set()
    for path in package_directory.rglob("*.py"):
        cache = path.parent / "__pycache__" / f"{path.stem}.{cache_tag}.pyc"
        if cache.is_file() and cache.read_bytes()[: len(expected)] == expected:
            compiled.add(path.relative_to(package_directory).with_suffix("").as_posix())
    return sources, compiled


def normalized(name: str) -> str:
    """The canonical distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()
