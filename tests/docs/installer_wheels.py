"""The staged builds and the wheelhouse of the installer layer.

The sequences need versions that PyPI does not have: the checkout's server at the version the
README's last compatibility row targets, a post release of it, and the paired ``engrava`` at four
versions. They are made by rewriting a built wheel (the version in ``METADATA``, the ``.dist-info``
directory name, the filename and a regenerated ``RECORD``; nothing else changes), so what an
installer puts into an environment is the real package under another version.

The wheelhouse is built once, before any case, and no case changes it. It has two directories: the
*staged* one, whose files the manifests list (the builds, two ``httpx`` versions, the competing
``torch`` fixture, an old ``engrava``) and the *mirror*, which holds everything else the cases
resolve, so no case needs PyPI to install the packages under test.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tests.docs.harness import SYSTEM_DIRS, hermetic_env
from tests.docs.install_support import (
    ENGRAVA_SOURCE_VARIABLE,
    EXTRA_MIRROR,
    MIRROR_REQUIREMENT,
    REPO_ROOT,
    copy_tree,
)
from tests.docs.installer_index import distribution_project, file_sha256
from tests.docs.installer_run import remove_existing, run_command

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tests.docs.installer_run import EnvReport

#: The projects whose pages a sequence's manifest controls; their wheels live in the staged
#: directory, and the mirror never lists them.
MANIFEST_PROJECTS = ("engrava", "engrava-mcp", "httpx", "torch")

CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PYPI_INDEX = "https://pypi.org/simple"

#: The engrava extra that holds the local embedding model, and the distributions it adds.
LOCAL_EXTRA = "embeddings-local"


@dataclass(frozen=True)
class Pin:
    """A published wheel, pinned by filename and SHA-256."""

    filename: str
    sha256: str

    @property
    def requirement(self) -> str:
        """The ``name==version`` requirement that selects it."""
        name, version = self.filename.split("-")[:2]
        return f"{name}=={version}"


#: The wheels taken from PyPI as they are: two published ``httpx`` versions inside the declared
#: range of this package, a published ``engrava`` that has no ``mcp`` extra (0.5.0, the release
#: where the server moved out of the library), the newest 0.7 ``engrava`` (0.7.2, the build a
#: reader coming from 0.7 has), and the newest pip.
PINS = {
    "httpx-old": Pin(
        "httpx-0.27.2-py3-none-any.whl",
        "7bb2708e112d8fdd7829cd4243970f0c223274051cb35ee80c03301ee29a3df0",
    ),
    "httpx-new": Pin(
        "httpx-0.28.1-py3-none-any.whl",
        "d909fcccc110f8c7faf814ca82a9a4d816bc5a6dbfea25d6591d6985b8ba59ad",
    ),
    "engrava-0.5.0": Pin(
        "engrava-0.5.0-py3-none-any.whl",
        "d2aaf5bd122d7760d41e35dc19c9b95b1caded5419e353c4fcab763f4bf1f041",
    ),
    "engrava-0.7.2": Pin(
        "engrava-0.7.2-py3-none-any.whl",
        "ed029b1f56336320913933b0d165df8746169e4a43ff1f27ba69e588261bfce7",
    ),
    "pip-newest": Pin(
        "pip-26.2.1-py3-none-any.whl",
        "71138adf1f4ca900cdb7d289c21b7494329f2332b6d85f0e1c42108c0384ed3e",
    ),
}

#: The engrava versions the sequences list; ``0.8.0`` is the paired build itself.
ENGRAVA_VERSIONS = ("0.8.0", "0.8.1", "0.8.2", "0.9.0")


def wheel_version(path: Path | str) -> str:
    """The version a wheel filename carries."""
    return Path(path).name.split("-")[1]


def record_row(name: str, content: bytes) -> list[str]:
    """One ``RECORD`` row: the path, the hash in ``RECORD`` form and the size."""
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
    return [name, f"sha256={digest}", str(len(content))]


def rewrite_wheel(source: Path, version: str, out_dir: Path) -> Path:
    """Write a copy of a wheel under another version and return it.

    The version in ``METADATA``, the ``.dist-info`` directory name, the filename and ``RECORD`` are
    the only things that change; every other member keeps its bytes, its order and its attributes.

    Args:
        source: The built wheel.
        version: The version of the copy.
        out_dir: The directory the copy is written to.

    Returns:
        The path of the new wheel.

    Raises:
        AssertionError: When the wheel has no ``RECORD`` or no ``Version`` header to rewrite.

    """
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        members = {info.filename: archive.read(info.filename) for info in infos}
    record_name = next((name for name in members if name.endswith(".dist-info/RECORD")), "")
    assert record_name, f"{source.name} has no RECORD"
    old_info = record_name.rsplit("/", 1)[0]
    distribution, old_version = old_info.removesuffix(".dist-info").rsplit("-", 1)
    new_info = f"{distribution}-{version}.dist-info"

    def renamed(name: str) -> str:
        return new_info + name.removeprefix(old_info) if name.startswith(f"{old_info}/") else name

    metadata_name = f"{old_info}/METADATA"
    head, separator, body = members[metadata_name].decode("utf-8").partition("\n\n")
    header, count = re.subn(
        rf"^Version: {re.escape(old_version)}$",
        f"Version: {version}",
        head,
        count=1,
        flags=re.MULTILINE,
    )
    assert count == 1, f"{source.name}: no 'Version: {old_version}' header in METADATA"
    members[metadata_name] = (header + separator + body).encode("utf-8")

    rows = [
        record_row(renamed(info.filename), members[info.filename])
        for info in infos
        if info.filename != record_name and not info.filename.endswith("/")
    ]
    rows.append([f"{new_info}/RECORD", "", ""])
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    parts = source.name.removesuffix(".whl").split("-")
    target = out_dir / f"{'-'.join([parts[0], version, *parts[2:]])}.whl"
    with zipfile.ZipFile(target, "w") as written:
        for info in infos:
            clone = zipfile.ZipInfo(renamed(info.filename), date_time=info.date_time)
            clone.compress_type = info.compress_type
            clone.external_attr = info.external_attr
            clone.create_system = info.create_system
            data = buffer.getvalue().encode("utf-8") if info.filename == record_name else None
            written.writestr(clone, members[info.filename] if data is None else data)
    return target


def fixture_wheel(name: str, version: str, out_dir: Path) -> Path:
    """Write a wheel that has metadata and no files: a candidate a resolver can see and not use."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = f"{name}-{version}.dist-info"
    files = {
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode(),
        f"{info}/WHEEL": (
            b"Wheel-Version: 1.0\nGenerator: docs-installer\nRoot-Is-Purelib: true\n"
            b"Tag: py3-none-any\n"
        ),
    }
    rows = [record_row(path, content) for path, content in files.items()]
    rows.append([f"{info}/RECORD", "", ""])
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    target = out_dir / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(target, "w") as written:
        for path, content in files.items():
            written.writestr(path, content)
        written.writestr(f"{info}/RECORD", buffer.getvalue())
    return target


# ----- the requirements of an extra ---------------------------------------------------------------


def active_requirements(engrava_wheel: Path, extra: str) -> list[Requirement]:
    """Every requirement of a wheel that holds with an extra turned on, for this interpreter.

    The staged wheel's ``Requires-Dist`` lines are all read. An unconditional requirement counts,
    and so does one whose marker holds with the extra on, so an environment is held to the whole
    of what ``engrava[<extra>]`` needs and not to the extra's own packages alone.
    """
    with zipfile.ZipFile(engrava_wheel) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = archive.read(name).decode("utf-8")
    found = []
    for line in metadata.split("\n\n", 1)[0].splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        requirement = Requirement(line.split(":", 1)[1].strip())
        if requirement.marker is None or requirement.marker.evaluate({"extra": extra}):
            found.append(requirement)
    return found


def unmet_requirements(report: EnvReport, requirements: Sequence[Requirement]) -> list[str]:
    """Say which requirements an environment does not meet: absent, or at a version outside it."""
    installed = {
        str(canonicalize_name(name)): version for name, version in report.distributions.items()
    }
    problems = []
    for requirement in requirements:
        version = installed.get(str(canonicalize_name(requirement.name)))
        if version is None:
            problems.append(f"{requirement.name}{requirement.specifier} is not installed")
        elif not requirement.specifier.contains(version, prereleases=True):
            wanted = f"{requirement.name}{requirement.specifier}"
            problems.append(f"{requirement.name} {version} does not satisfy {wanted}")
    return problems


# ----- the wheelhouse -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Wheelhouse:
    """The staged builds, the mirror and the names the sequences list.

    Attributes:
        staged: The directory of the staged builds and fixtures.
        mirror: The directory of everything else.
        version: ``V``: the version the README's last compatibility row targets.
        mcp: The server builds by role: ``V`` and ``V.post1``.
        engrava: The paired engrava builds by version.
        httpx: The two ``httpx`` wheels, ``old`` and ``new``.
        engrava_old: A published ``engrava`` (0.5.0) that has no ``mcp`` extra.
        engrava_0_7: The newest published ``engrava`` 0.7 (0.7.2).
        torch_fixture: The metadata-only ``torch`` 99.0.
        pip_newest: The newest pip wheel, installed by path.
        local_closure: Whether the distributions of ``engrava[embeddings-local]`` are in the mirror.

    """

    staged: Path
    mirror: Path
    version: str
    mcp: Mapping[str, Path]
    engrava: Mapping[str, Path]
    httpx: Mapping[str, Path]
    engrava_old: Path
    engrava_0_7: Path
    torch_fixture: Path
    pip_newest: Path
    local_closure: bool

    @property
    def paired_engrava(self) -> Path:
        """The paired engrava build itself, ``0.8.0``."""
        return self.engrava["0.8.0"]

    def wheel_of(self, project: str, version: str) -> Path:
        """The staged wheel of a project at a version, for the provenance check."""
        for path in self.staged.glob("*.whl"):
            if (
                distribution_project(path.name) == canonicalize_name(project)
                and wheel_version(path) == version
            ):
                return path
        message = f"no staged wheel of {project} {version} in {self.staged}"
        raise AssertionError(message)


def builder_env(root: Path, uv_directory: Path | None = None) -> dict[str, str]:
    """The environment of a builder or downloader; its caches and temporary files are inside."""
    path = os.pathsep.join([*([str(uv_directory)] if uv_directory else []), *SYSTEM_DIRS])
    return hermetic_env(
        root / "home",
        {
            "PATH": path,
            "TMPDIR": str(root / "tmp"),
            "UV_NO_CONFIG": "1",
            "UV_CACHE_DIR": str(root / "uv-cache"),
            "PIP_CACHE_DIR": str(root / "pip-cache"),
            "PIP_CONFIG_FILE": os.devnull,
            "UV_PYTHON": sys.executable,
            "UV_PYTHON_DOWNLOADS": "never",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )


class Downloader:
    """``pip download`` with the pip of a throwaway virtual environment inside the run root."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.env = builder_env(root)
        self.venv = root / "download-venv"
        run_command([sys.executable, "-m", "venv", self.venv], self.env, root)

    def download(
        self, destination: Path, requirements: Sequence[str], *arguments: str
    ) -> list[Path]:
        """Download wheels (binary only) and return the ones that landed in ``destination``."""
        destination.mkdir(parents=True, exist_ok=True)
        before = set(destination.glob("*.whl"))
        run_command(
            [
                self.venv / "bin" / "python",
                "-m",
                "pip",
                "download",
                "--only-binary=:all:",
                "--dest",
                destination,
                *arguments,
                *requirements,
            ],
            self.env,
            self.root,
        )
        return sorted(set(destination.glob("*.whl")) - before)


def _place(landing: Path, staged: Path, mirror: Path) -> None:
    """Sort downloaded wheels: the mirror takes everything the manifests do not list.

    A wheel that is also a staged file must be byte-identical to it and is dropped. A wheel of a
    manifest project that is not staged (a version nobody listed, or ``torch``) is dropped too: the
    manifests list those projects from the staged directory only.
    """
    for wheel in sorted(landing.glob("*.whl")):
        twin = staged / wheel.name
        if twin.exists():
            assert file_sha256(twin) == file_sha256(wheel), f"{wheel.name} differs from staged"
        elif distribution_project(wheel.name) not in {*MANIFEST_PROJECTS, "pip"}:
            target = mirror / wheel.name
            if target.exists():
                assert file_sha256(target) == file_sha256(wheel), f"{wheel.name} differs"
            else:
                shutil.move(wheel, target)
    remove_existing(landing)


def build_wheelhouse(root: Path, uv: Path, *, version: str, local_closure: bool) -> Wheelhouse:
    """Build the staged builds and the mirror under ``root``. Nothing changes afterwards.

    Args:
        root: The run root; the builders' temporary files, caches and homes are inside it.
        uv: The ``uv`` binary that builds the wheels.
        version: ``V``, the version the README's last compatibility row targets.
        local_closure: Whether to add the distributions of ``engrava[embeddings-local]``, which
            downloads PyTorch once to learn what it requires and then removes it.

    Raises:
        AssertionError: When the paired engrava source is not named or is not ``0.8.0``.

    """
    source = os.environ.get(ENGRAVA_SOURCE_VARIABLE)
    assert source, (
        f"{ENGRAVA_SOURCE_VARIABLE} is unset: name the paired engrava source tree or requirement"
    )
    for name in ("tmp", "home"):
        (root / name).mkdir(parents=True, exist_ok=True)
    staged, mirror, work = root / "staged", root / "mirror", root / "build"
    for directory in (staged, mirror, work):
        directory.mkdir(parents=True, exist_ok=True)
    env = builder_env(root, uv.parent)

    copy_tree(REPO_ROOT, work / "mcp-source", ["src", "pyproject.toml", "README.md", "LICENSE"])
    run_command([uv, "build", "--wheel", "--out-dir", work / "mcp", work / "mcp-source"], env, root)
    built_mcp = next((work / "mcp").glob("engrava_mcp-*.whl"))

    downloader = Downloader(root)
    paired = Path(source)
    if paired.is_dir():
        copy_tree(
            paired,
            work / "engrava-source",
            ["src", "pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"],
        )
        run_command(
            [uv, "build", "--wheel", "--out-dir", work / "engrava", work / "engrava-source"],
            env,
            root,
        )
    else:
        downloader.download(work / "engrava", [source], "--no-deps")
    built_engrava = next((work / "engrava").glob("engrava-*.whl"))
    assert wheel_version(built_engrava) == "0.8.0", (
        f"the paired engrava is {wheel_version(built_engrava)}, the sequences need 0.8.0"
    )

    mcp = {
        "V": _stage(built_mcp, version, staged),
        "V.post1": _stage(built_mcp, f"{version}.post1", staged),
    }
    engrava = {
        engrava_version: _stage(built_engrava, engrava_version, staged)
        for engrava_version in ENGRAVA_VERSIONS
    }
    torch_fixture = fixture_wheel("torch", "99.0", staged)

    for pin in PINS.values():
        (found,) = downloader.download(root / "pinned", [pin.requirement], "--no-deps")
        assert found.name == pin.filename, f"{found.name} is not the pinned {pin.filename}"
        assert file_sha256(found) == pin.sha256, f"{found.name} is not the pinned build"
        shutil.move(found, staged / found.name)
    remove_existing(root / "pinned")

    for requirements in (
        [
            f"{MIRROR_REQUIREMENT} @ {mcp['V'].as_uri()}",
            f"engrava @ {engrava['0.8.0'].as_uri()}",
            *EXTRA_MIRROR,
        ],
        [PINS["httpx-old"].requirement],
        [PINS["httpx-new"].requirement],
        [PINS["engrava-0.5.0"].requirement],
        [PINS["engrava-0.7.2"].requirement],
    ):
        downloader.download(root / "landing", requirements)
        _place(root / "landing", staged, mirror)
    if local_closure:
        _add_local_closure(downloader, root, staged, mirror, engrava["0.8.0"])
    remove_existing(work)
    remove_existing(root / "download-venv")
    remove_existing(root / "pip-cache")
    remove_existing(root / "uv-cache")
    return Wheelhouse(
        staged=staged,
        mirror=mirror,
        version=version,
        mcp=mcp,
        engrava=engrava,
        httpx={
            "old": staged / PINS["httpx-old"].filename,
            "new": staged / PINS["httpx-new"].filename,
        },
        engrava_old=staged / PINS["engrava-0.5.0"].filename,
        engrava_0_7=staged / PINS["engrava-0.7.2"].filename,
        torch_fixture=torch_fixture,
        pip_newest=staged / PINS["pip-newest"].filename,
        local_closure=local_closure,
    )


def _stage(built: Path, version: str, staged: Path) -> Path:
    """Put a build into the staged directory under a version: the build itself, or a rewrite."""
    if wheel_version(built) == version:
        target = staged / built.name
        shutil.copy2(built, target)
        return target
    return rewrite_wheel(built, version, staged)


def _add_local_closure(
    downloader: Downloader, root: Path, staged: Path, mirror: Path, engrava_wheel: Path
) -> None:
    """Add the distributions ``engrava[embeddings-local]`` needs, without PyTorch itself.

    The newest CPU build of ``torch`` is downloaded from the CPU index (so that the packages that
    need it resolve against a real one), the extra is resolved with that build fixed, and then
    ``torch`` is removed: its own dependencies stay in the mirror, and a sequence that installs
    ``torch`` takes it from the host that serves it.
    """
    torch_directory = root / "torch-cpu"
    (built,) = downloader.download(
        torch_directory, ["torch"], "--no-deps", "--index-url", CPU_INDEX
    )
    constraints = root / "closure-constraints.txt"
    constraints.write_text(f"torch=={unquote(wheel_version(built))}\n", encoding="utf-8")
    downloader.download(
        root / "closure-landing",
        [f"engrava[{LOCAL_EXTRA}] @ {engrava_wheel.as_uri()}"],
        "--find-links",
        str(torch_directory),
        "-c",
        str(constraints),
    )
    remove_existing(torch_directory)
    _place(root / "closure-landing", staged, mirror)
